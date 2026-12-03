"""Utilities for julio."""

# Authors: Synchon Mandal <s.mandal@fz-juelich.de>
# License: AGPL

import datetime as dt
import glob
import io
import pathlib
import re
import shutil
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

import click
import datalad.api as dl
import structlog
from datalad.support.exceptions import IncompleteResultsError
from h5io import write_hdf5
from jinja2 import (
    ChainableUndefined,
    Environment,
    PackageLoader,
    select_autoescape,
)
from jinja2.utils import htmlsafe_json_dumps
from junifer.api import generate_yaml
from junifer.storage import HDF5FeatureStorage
from junifer.utils import yaml
from markupsafe import Markup, escape
from tqdm import tqdm


if TYPE_CHECKING:
    import numpy as np


__all__ = [
    "CI_FILES",
    "PathOrURL",
    "add_ci",
    "build_site",
    "is_julio_registry",
    "process_features",
    "reindex_features",
]

logger = structlog.get_logger()

# The version of the format of the meta YAML of the features; increase it
# when changing _generate_meta_yaml, so that the registries are reindexed
META_VERSION = 1


# The following is taken from:
# https://validators.readthedocs.io/en/latest/_modules/validators/url.html#url
# and based on:
# https://gist.github.com/dperini/729294
ip_middle_octet = r"(?:\.(?:1?\d{1,2}|2[0-4]\d|25[0-5]))"
ip_last_octet = r"(?:\.(?:[1-9]\d?|1\d\d|2[0-4]\d|25[0-4]))"

regex = re.compile(
    "^"
    # protocol identifier
    "(?:(?:https?|ftp)://)"
    # user:pass authentication
    r"(?:\S+(?::\S*)?@)?"
    "(?:"
    "(?P<private_ip>"
    # IP address exclusion
    # private & local networks
    "(?:(?:10|127)" + ip_middle_octet + "{2}" + ip_last_octet + ")|"
    r"(?:(?:169\.254|192\.168)" + ip_middle_octet + ip_last_octet + ")|"
    r"(?:172\.(?:1[6-9]|2\d|3[0-1])" + ip_middle_octet + ip_last_octet + "))"
    "|"
    # IP address dotted notation octets
    # excludes loopback network 0.0.0.0
    # excludes reserved space >= 224.0.0.0
    # excludes network & broadcast addresses
    # (first & last IP address of each class)
    "(?P<public_ip>"
    r"(?:[1-9]\d?|1\d\d|2[01]\d|22[0-3])"
    "" + ip_middle_octet + "{2}"
    "" + ip_last_octet + ")"
    "|"
    # host name
    "(?:(?:[a-z\u00a1-\uffff0-9]-?)*[a-z\u00a1-\uffff0-9]+)"
    # domain name
    r"(?:\.(?:[a-z\u00a1-\uffff0-9]-?)*[a-z\u00a1-\uffff0-9]+)*"
    # TLD identifier
    r"(?:\.(?:[a-z\u00a1-\uffff]{2,}))"
    ")"
    # port number
    r"(?::\d{2,5})?"
    # resource path
    r"(?:/\S*)?"
    # query string
    r"(?:\?\S*)?"
    "$",
    re.UNICODE | re.IGNORECASE,
)

pattern = re.compile(regex)

# Remote URLs that are not HTTP(S), e.g., ssh://host/path, git@host:path or
# ria+ssh://host/path
remote_pattern = re.compile(
    r"^(?:[a-z][a-z0-9+.-]*://\S+|[\w.-]+@[\w.-]+:\S*)$"
)


class PathOrURLParamType(click.ParamType):  # pragma: no cover
    name = "path_or_url"

    def convert(self, value, param, ctx):
        # URL
        if value.startswith("http"):
            if pattern.match(value) is not None:
                return value
            else:
                self.fail(f"{value!r} is not a valid url.", param, ctx)
        if remote_pattern.match(value) is not None:
            return value
        # Path
        try:
            p = click.Path(
                exists=True,
                readable=True,
                writable=True,
                file_okay=False,
                path_type=pathlib.Path,
            ).convert(value, param, ctx)
        except click.BadParameter as e:
            self.fail(f"{e}", param, ctx)
        else:
            return p


PathOrURL = PathOrURLParamType()


# The CI configuration to build the site, by kind: the template in julio and
# its path in the registry
CI_FILES = {
    "github": ("github.yaml", ".github/workflows/julio-site.yaml"),
    "gitlab": ("gitlab.yaml", ".gitlab-ci.yml"),
    "forgejo": ("forgejo.yaml", ".forgejo/workflows/julio-site.yaml"),
}


def add_ci(ds: dl.Dataset, ci: str) -> bool:
    """Add the CI configuration to build the site to the registry.

    The site is built on each push to the current branch of the registry.

    Parameters
    ----------
    ds : dl.Dataset
        Dataset of the registry.
    ci : {"github", "gitlab", "forgejo"}
        The kind of CI.

    Returns
    -------
    bool
        Whether the configuration was added (False if it already was).

    Raises
    ------
    RuntimeError
        If the registry has no current branch or
        if it has another configuration in the same path.

    """
    template, ci_path = CI_FILES[ci]
    branch = ds.repo.get_active_branch()
    if branch is None:
        raise RuntimeError(
            f"Registry at {ds.path} has no current branch to build the site "
            "from"
        )
    content = (
        (Path(__file__).parent / "ci" / template)
        .read_text()
        .replace("__julio_branch__", branch)
    )
    path = ds.pathobj / ci_path
    if path.exists():
        if path.read_text() == content:
            return False
        raise RuntimeError(
            f"{path} already exists: remove it to add the {ci} CI of julio"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    ds.save(
        path=path,
        message=f"[julio] add {ci} CI to build the site",
        on_failure="stop",
        result_renderer="disabled",
    )
    return True


def is_julio_registry(ds: dl.Dataset) -> bool:
    """Check if the dataset is a julio registry.

    Parameters
    ----------
    ds : dl.Dataset
        Dataset to check.

    Returns
    -------
    bool
        True if the dataset is a julio registry, False otherwise.

    """
    if (ds.pathobj / "registry-config.yaml").is_file():
        return True
    return False


def _get_storage_path(yaml_path: Path) -> Path:
    """Get the path of the HDF5 storage of a junifer YAML.

    Parameters
    ----------
    yaml_path : Path
        Path to the junifer YAML.

    Returns
    -------
    Path
        Path to the HDF5 storage, with the features collected.

    Raises
    ------
    RuntimeError
        If the storage is not an existing ``HDF5FeatureStorage``.

    """
    log = logger.bind(cmd="parse_yaml", path=str(yaml_path.resolve()))
    log.debug("Parsing junifer YAML")
    if not yaml_path.is_file():
        raise RuntimeError(f"File does not exist: {yaml_path.resolve()!s}")
    # Read the YAML as is, not with junifer's `parse_yaml`: it imports the
    # modules in `with` (e.g., the package of a custom datagrabber), which
    # are not needed to add the features
    contents = yaml.load(yaml_path) or {}
    storage = dict(contents.get("storage", {}))
    # As junifer, the storage URI is relative to the YAML
    if "uri" in storage:
        storage["uri"] = str((yaml_path.parent / storage["uri"]).resolve())
    if storage.get("kind") != "HDF5FeatureStorage":
        raise RuntimeError(
            f"Unsupported storage kind `{storage.get('kind')}` in "
            f"{yaml_path.resolve()!s}: only `HDF5FeatureStorage` is supported"
        )
    if "uri" not in storage:
        raise RuntimeError(
            f"`uri` missing from `storage` section in {yaml_path.resolve()!s}"
        )
    storage_path = Path(storage["uri"])
    if not storage_path.is_file():
        raise RuntimeError(
            f"Storage file does not exist: {storage_path!s}. If the "
            "features were stored with `single_output: false`, run "
            "`junifer collect` first."
        )
    log.debug("Parsed junifer YAML")
    return storage_path


def _data_info(data: "np.ndarray | list[np.ndarray]") -> dict[str, Any]:
    """Get the shape, size, data type and number of bytes of feature data.

    Parameters
    ----------
    data : np.ndarray or list of np.ndarray
        The feature data: an array for vectors and matrices or a list of
        arrays (one per element) for the others (e.g., timeseries).

    Returns
    -------
    dict
        The information of the data.

    """
    arrays = data if isinstance(data, list) else [data]
    if isinstance(data, list):
        # The shape of the elements, if they are all the same
        shapes = {a.shape for a in arrays}
        shape = [len(arrays), *next(iter(shapes))] if len(shapes) == 1 else []
    else:
        shape = list(data.shape)
    return {
        "shape": [int(x) for x in shape],
        "size": int(sum(a.size for a in arrays)),
        "dtype": str(arrays[0].dtype) if arrays else "",
        "nbytes": int(sum(a.nbytes for a in arrays)),
    }


def _to_python(value: Any) -> Any:
    """Convert NumPy values to plain Python values, in lists and dicts too.

    Parameters
    ----------
    value : Any
        The value to convert.

    Returns
    -------
    Any
        The value, with NumPy scalars and arrays as Python scalars and lists.

    """
    if isinstance(value, dict):
        return {k: _to_python(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_to_python(v) for v in value]
    # NumPy scalars and arrays
    if hasattr(value, "tolist") and hasattr(value, "dtype"):
        return _to_python(value.tolist())
    return value


def _generate_meta_yaml(
    feature_md5: str,
    meta: dict,
    data: dict,
    feature_yaml: dict,
) -> dict:
    """Generate a feature meta YAML from data.

    The meta YAML is a cache of the HDF5 file of the feature, to build the
    site without reading them, so it only has information from it: it can be
    generated again from the HDF5 file (e.g., it does not have the mappings
    of the registry or when the feature was added).

    Parameters
    ----------
    feature_md5 : str
        Feature MD5.
    meta : dict
        Feature metadata as dictionary.
    data : dict
        Feature data as dictionary.
    feature_yaml : dict
        The junifer YAML to compute the feature.

    Returns
    -------
    dict
        Feature meta YAML.

    """
    y: dict[str, Any] = {}
    y["meta_version"] = META_VERSION
    y["md5"] = feature_md5
    y["name"] = meta["name"]
    y["data"] = _data_info(data["data"])
    y["samples"] = len(data["element"])
    # The parameters set in the YAML, as the defaults are not stored
    marker = feature_yaml["markers"][0]
    y["marker_meta"] = {
        k: v for k, v in marker.items() if k not in ("kind", "name")
    }
    # As plain Python values, to write them in YAML (e.g., the column headers
    # of the features on coordinates are NumPy integers)
    y["storage_meta"] = {
        k: _to_python(v)
        for k, v in data.items()
        if k not in ("data", "element")
    }
    # The parameters set in the YAML, to tell apart the datasets read with
    # the same datagrabber (e.g., PatternDataGrabber) in the mappings
    y["dataset_meta"] = {
        k: v for k, v in feature_yaml["datagrabber"].items() if k != "kind"
    }
    y["dependencies"] = dict(meta.get("dependencies", {}))
    # The classes, to get the human-readable names from the mappings of the
    # registry when building the site
    y["dataset"] = {"name": meta["datagrabber"]["class"]}
    y["marker"] = {"name": meta["marker"]["class"]}
    return y


def _write_feature_hdf5(
    path: Path, feature_md5: str, meta: dict, data: dict
) -> None:
    """Write a feature to its own HDF5 file, as junifer stores it.

    The file can be read with :class:`junifer.storage.HDF5FeatureStorage`.

    Parameters
    ----------
    path : Path
        Path to the HDF5 file.
    feature_md5 : str
        Feature MD5.
    meta : dict
        Feature metadata as dictionary.
    data : dict
        Feature data as dictionary.

    """
    write_hdf5(
        fname=str(path),
        data={feature_md5: meta},
        overwrite=True,
        title="meta",
        slash="error",
        use_json=True,
    )
    write_hdf5(
        fname=str(path),
        data=data,
        overwrite="update",
        title=feature_md5,
        slash="error",
        use_json=True,
    )


def _process_hdf5(
    storage_path: Path,
    ds: dl.Dataset,
) -> list[str]:
    """Add the features of an HDF5 storage to the dataset.

    Parameters
    ----------
    storage_path : Path
        Path to the HDF5 storage.
    ds : dl.Dataset
        Dataset to add features to.

    Returns
    -------
    list of str
        The MD5 of the features added.

    Raises
    ------
    RuntimeError
        If the YAML cannot be generated for a feature (e.g., it was computed
        with junifer <= 0.0.8).

    """
    log = logger.bind(cmd="process_hdf5", path=str(storage_path))
    log.debug("Processing HDF5 file")
    storage = HDF5FeatureStorage(uri=storage_path)
    features = storage.list_features()
    # Generate all the YAMLs first, to not add any feature if one fails
    feature_yamls = {}
    for feature_md5, meta in features.items():
        try:
            feature_yamls[feature_md5] = generate_yaml(meta)
        except ValueError as e:
            raise RuntimeError(
                f"Cannot add the features in {storage_path!s}: {e}"
            ) from e
    feature_dir = ds.pathobj / "features"
    feature_dir.mkdir(exist_ok=True)
    added = []
    for feature_md5, meta in tqdm(
        features.items(), desc="Processing features"
    ):
        meta_path = feature_dir / f"feature-{feature_md5}-meta.yaml"
        if meta_path.exists():
            log.info(f"Feature {feature_md5} already in registry, skipping")
            continue
        # YAML
        with (feature_dir / f"feature-{feature_md5}.yaml").open("w") as f:
            yaml.dump(feature_yamls[feature_md5], stream=f)
        # Data
        data = storage.read(feature_md5=feature_md5)
        _write_feature_hdf5(
            path=feature_dir / f"feature-{feature_md5}.hdf5",
            feature_md5=feature_md5,
            meta=meta,
            data=data,
        )
        # Metadata
        meta_data = _generate_meta_yaml(
            feature_md5=feature_md5,
            meta=meta,
            data=data,
            feature_yaml=feature_yamls[feature_md5],
        )
        with meta_path.open("w") as f:
            yaml.dump(meta_data, stream=f)
        added.append(feature_md5)
    log.debug("Processed HDF5 file")
    return added


def process_features(
    yaml_path: Path,
    ds: dl.Dataset,
) -> dl.Dataset:
    """Parse the junifer YAML and add features to the dataset.

    Parameters
    ----------
    yaml_path : Path
        Path to the junifer YAML.
    ds : dl.Dataset
        Dataset to add features to.

    Returns
    -------
    dl.Dataset
        Dataset with features added.

    Raises
    ------
    RuntimeError
        If the storage file does not exist or
        is not a valid format.

    """
    log = logger.bind(cmd="process_features", path=str(yaml_path.resolve()))
    log.debug("Processing features")
    storage_path = _get_storage_path(yaml_path)
    added = _process_hdf5(
        storage_path=storage_path,
        ds=ds,
    )
    if added:
        ds.save(
            path=ds.pathobj / "features",
            message=f"[julio] add features for {yaml_path.name}",
            on_failure="stop",
            result_renderer="disabled",
        )
    log.debug("Processed features", added=len(added))
    return ds


def _as_stored(data: dict) -> dict:
    """Get the data as it is loaded from a YAML file.

    Parameters
    ----------
    data : dict
        The data.

    Returns
    -------
    dict
        The data, dumped to and loaded from YAML.

    """
    stream = io.StringIO()
    yaml.dump(data, stream=stream)
    stream.seek(0)
    return yaml.load(stream)


def reindex_features(ds: dl.Dataset) -> list[str]:
    """Generate the meta YAML of the features again from their HDF5 files.

    The HDF5 files that are not present are fetched, and dropped afterwards.

    Parameters
    ----------
    ds : dl.Dataset
        Dataset of the registry.

    Returns
    -------
    list of str
        The MD5 of the features whose meta YAML changed.

    Raises
    ------
    RuntimeError
        If the YAML cannot be generated for a feature.

    """
    log = logger.bind(cmd="reindex", path=str(ds.pathobj))
    log.debug("Reindexing features")
    feature_dir = ds.pathobj / "features"
    updated = []
    for hdf5_path in tqdm(
        sorted(feature_dir.glob("feature-*.hdf5")), desc="Reindexing features"
    ):
        feature_md5 = hdf5_path.stem.removeprefix("feature-")
        present = ds.repo.file_has_content(str(hdf5_path))
        if not present:
            try:
                ds.get(
                    hdf5_path, result_renderer="disabled", on_failure="stop"
                )
            except IncompleteResultsError as e:
                raise RuntimeError(
                    f"Failed to get the HDF5 file of the feature "
                    f"{feature_md5}: {e.failed}"
                ) from e
        storage = HDF5FeatureStorage(uri=hdf5_path)
        meta = storage.list_features()[feature_md5]
        try:
            feature_yaml = generate_yaml(meta)
        except ValueError as e:
            raise RuntimeError(
                f"Cannot reindex the feature {feature_md5}: {e}"
            ) from e
        meta_data = _as_stored(
            _generate_meta_yaml(
                feature_md5=feature_md5,
                meta=meta,
                data=storage.read(feature_md5=feature_md5),
                feature_yaml=feature_yaml,
            )
        )
        if not present:
            ds.drop(hdf5_path, result_renderer="disabled", on_failure="stop")
        meta_path = feature_dir / f"feature-{feature_md5}-meta.yaml"
        stored = None
        if meta_path.exists():
            with meta_path.open("r") as f:
                stored = yaml.load(f)
        if stored != meta_data:
            with meta_path.open("w") as f:
                yaml.dump(meta_data, stream=f)
            updated.append(feature_md5)
    if updated:
        ds.save(
            path=feature_dir,
            message=f"[julio] reindex {len(updated)} feature(s)",
            on_failure="stop",
            result_renderer="disabled",
        )
    log.debug("Reindexed features", updated=len(updated))
    return updated


def _param(params: Any, path: str) -> Any:
    """Get a parameter by its path, e.g., ``patterns.BOLD.pattern``.

    Parameters
    ----------
    params : Any
        The parameters.
    path : str
        The path of the parameter, with its keys separated by dots.

    Returns
    -------
    Any
        The value, or None if there is no such parameter.

    """
    for key in path.split("."):
        if isinstance(params, dict) and key in params:
            params = params[key]
        elif (
            isinstance(params, list)
            and key.isdigit()
            and int(key) < len(params)
        ):
            params = params[int(key)]
        else:
            return None
    return params


def _matches(mapping: dict, params: dict | None) -> bool:
    """Check whether the parameters of a component match a mapping.

    Parameters
    ----------
    mapping : dict
        The mapping, with the regular expressions of the parameters in
        ``match`` (e.g., ``{"datadir": ".*/tueg/.*"}``), if any.
    params : dict or None
        The parameters of the component.

    Returns
    -------
    bool
        Whether all the parameters in ``match`` match.

    Raises
    ------
    RuntimeError
        If a regular expression is not valid.

    """
    for path, pattern in (mapping.get("match") or {}).items():
        value = _param(params or {}, str(path))
        if value is None:
            return False
        try:
            if re.fullmatch(str(pattern), str(value)) is None:
                return False
        except re.error as err:
            raise RuntimeError(
                f"Invalid pattern of {path} in the mapping of "
                f"{mapping['class']} in registry-config.yaml: {err}"
            ) from err
    return True


def _find_mapping(
    mappings: list[dict], klass: str, params: dict | None = None
) -> dict | None:
    """Find the mapping of a pipeline component.

    The mappings with ``match`` (e.g., to tell apart the datasets read with
    a ``PatternDataGrabber``) are tried first.

    Parameters
    ----------
    mappings : list of dict
        The mappings of a kind of pipeline component.
    klass : str
        The class of the pipeline component.
    params : dict or None, optional
        The parameters of the pipeline component, to match (default None).

    Returns
    -------
    dict or None
        The mapping of the component, if any.

    """
    candidates = [m for m in mappings if m["class"] == klass]
    candidates.sort(key=lambda m: not m.get("match"))
    for mapping in candidates:
        if _matches(mapping, params):
            return mapping
    return None


def _apply_mappings(meta: dict, mappings: dict) -> dict:
    """Add the human-readable names and tags to a feature meta YAML.

    The components that are not in the mappings keep their class name.

    Parameters
    ----------
    meta : dict
        Feature meta YAML.
    mappings : dict
        Registry mappings as dictionary.

    Returns
    -------
    dict
        Feature meta YAML with the names, descriptions and tags, and the
        output of the marker (``output``, from the ``outputs`` of its
        mappings) and what it measures (``measure``).

    """
    out = dict(meta)
    tags = []
    for key, kind in (("dataset", "datagrabbers"), ("marker", "markers")):
        info = dict(meta[key])
        mapping = _find_mapping(
            mappings.get(kind) or [], info["name"], meta.get(f"{key}_meta")
        )
        if mapping is None:
            mapping = {"display_name": info["name"], "description": ""}
        info["display_name"] = mapping["display_name"]
        info["description"] = mapping["description"]
        tags.extend(mapping.get("tags") or [])
        out[key] = info
    # What the feature measures: for the markers with several outputs (e.g.,
    # ALFF and fALFF), the output at the end of the name of the feature, or
    # the marker
    outputs = (
        _find_mapping(
            mappings.get("markers") or [],
            meta["marker"]["name"],
            meta.get("marker_meta"),
        )
        or {}
    ).get("outputs") or {}
    # The longest, e.g., falff and not alff
    out["output"] = next(
        (
            o
            for o in sorted(outputs, key=len, reverse=True)
            if str(meta.get("name", "")).endswith(f"_{o}")
        ),
        None,
    )
    out["measure"] = outputs.get(out["output"], out["marker"]["display_name"])
    out["tags"] = sorted(set(tags))
    return out


JINJA_ENV = Environment(
    loader=PackageLoader("julio", package_path=""),
    autoescape=select_autoescape(),
    # Missing fields (e.g., in outdated meta YAMLs) are shown empty
    undefined=ChainableUndefined,
)
# Let long names (e.g., BOLD_schaefer100x7_functional_connectivity) wrap
# after the underscores
JINJA_ENV.filters["wbr"] = lambda text: escape(str(text)).replace(
    "_", Markup("_<wbr>")
)
# Show the text in backticks (e.g., in the notes of junifer) as code
JINJA_ENV.filters["ticks"] = lambda text: Markup(
    re.sub(r"`([^`]+)`", r"<code>\1</code>", str(escape(str(text))))
)
# The values of the filters of each feature, for the index
JINJA_ENV.filters["facets_json"] = lambda fs: htmlsafe_json_dumps(
    {f["md5"]: f["facets"] for f in fs}
)


def _added_on(ds: dl.Dataset) -> dict[str, str]:
    """Get when the features were added to the registry, from git.

    Parameters
    ----------
    ds : dl.Dataset
        Dataset of the registry.

    Returns
    -------
    dict
        When each feature was added (MD5 -> date in UTC), for the features
        that are committed.

    """
    out = {}
    added = None
    # The newest commits first, with the files they added
    for line in ds.repo.call_git(
        [
            "log",
            "--diff-filter=A",
            "--format=@%at",
            "--name-only",
            "--",
            "features",
        ]
    ).splitlines():
        if line.startswith("@"):
            added = dt.datetime.fromtimestamp(int(line[1:]), tz=dt.UTC)
        elif line.endswith("-meta.yaml") and added is not None:
            md5 = (
                Path(line)
                .name.removeprefix("feature-")
                .removesuffix("-meta.yaml")
            )
            out.setdefault(md5, added.strftime("%Y-%m-%d %H:%M:%S"))
    return out


def _public_url(url: str) -> str:
    """Remove the credentials from a URL.

    E.g., GitLab CI clones with the token of the job in the URL of origin.

    Parameters
    ----------
    url : str
        The URL.

    Returns
    -------
    str
        The URL, without user and password.

    """
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or "@" not in parts.netloc:
        return url
    netloc = parts.netloc.rsplit("@", 1)[1]
    return urlunsplit(parts._replace(netloc=netloc))


def _download_size(path: Path) -> int | None:
    """Get the size of a feature file, without its content.

    Parameters
    ----------
    path : Path
        Path to the HDF5 file of the feature.

    Returns
    -------
    int or None
        The size in bytes, from the git-annex key or from the file, or None
        if unknown.

    """
    if path.is_symlink():
        # E.g., MD5E-s3923397372--ba45aa19f723b81463f367b8dcbbe372.hdf5
        match = re.search(r"-s(\d+)--", Path(path.readlink()).name)
        if match is not None:
            return int(match.group(1))
    if path.is_file():
        return path.stat().st_size
    return None


def _natural_key(text: str) -> list:
    """Get a key to sort the numbers in text by value.

    E.g., Schaefer200x7 before Schaefer1000x7.

    Parameters
    ----------
    text : str
        The text.

    Returns
    -------
    list
        The key to sort by.

    """
    return [
        (0, int(part), "") if part.isdigit() else (1, 0, part.lower())
        for part in re.split(r"(\d+)", text)
        if part
    ]


def _flatten(params: dict, prefix: str = "") -> dict[str, Any]:
    """Flatten nested parameters, e.g., ``estimator.method``.

    Parameters
    ----------
    params : dict
        The parameters.
    prefix : str, optional
        The path of the parameters (default "").

    Returns
    -------
    dict
        The parameters that are not dictionaries, by their path.

    """
    out = {}
    for key, value in params.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            out.update(_flatten(value, f"{path}."))
        else:
            out[path] = value
    return out


def _facet_values(value: Any) -> list[str] | None:
    """Get the values of a parameter to filter the features by.

    Parameters
    ----------
    value : Any
        The value of the parameter of the marker.

    Returns
    -------
    list of str or None
        The values, or None if the parameter can't be used as a filter (e.g.,
        a dictionary).

    """
    if isinstance(value, (str, int, float, bool)):
        return [str(value)]
    if isinstance(value, list) and all(
        isinstance(v, (str, int, float, bool)) for v in value
    ):
        return [str(v) for v in value]
    return None


def _parse_families(families: dict | None) -> dict[str, list[dict]]:
    """Parse the families of the registry configuration.

    Parameters
    ----------
    families : dict or None
        The ``families`` of the registry configuration: for each parameter
        of the markers, its families, with their name (``family``), the
        regular expression of their values (``pattern``) and the names of
        its groups (``variants``).

    Returns
    -------
    dict
        For each parameter, the families with their pattern compiled.

    Raises
    ------
    RuntimeError
        If a family is not valid.

    """
    out = {}
    for param, param_families in (families or {}).items():
        out[param] = []
        for family in param_families or []:
            name = family.get("family")
            try:
                pattern = re.compile(family["pattern"])
            except (KeyError, TypeError, re.error) as err:
                raise RuntimeError(
                    f"Invalid pattern of the family {name} of {param} in "
                    f"registry-config.yaml: {err}"
                ) from err
            variants = list(family.get("variants") or [])
            if name is None or len(variants) != pattern.groups:
                raise RuntimeError(
                    f"The family {name} of {param} in registry-config.yaml "
                    "needs a name (family) and one variant for each group of "
                    f"its pattern ({pattern.groups})"
                )
            out[param].append(
                {"family": str(name), "pattern": pattern, "variants": variants}
            )
    return out


def _family_facets(
    key: str,
    values: list[str],
    families: list[dict],
    filters: dict[str, dict],
    facets: dict[str, list[str]],
) -> None:
    """Get the families and variants of the values of a parameter.

    Parameters
    ----------
    key : str
        The name of the parameter (e.g., parcellation).
    values : list of str
        The values of the parameter of a feature.
    families : list of dict
        The families of the parameter, as parsed by ``_parse_families``.
    filters : dict
        The filters of the site, where the ones of the variants are added.
    facets : dict
        The values of the filters of the feature, where the families and
        the variants are added.

    """
    parent = f"family-{key}"
    for v in values:
        found = next(
            (
                (i, family, match)
                for i, family in enumerate(families)
                if (match := family["pattern"].fullmatch(v)) is not None
            ),
            None,
        )
        if found is None:
            # Not in a family: its own family
            facets.setdefault(parent, []).append(v)
            continue
        i, family, match = found
        facets.setdefault(parent, []).append(family["family"])
        for j, (variant, group) in enumerate(
            zip(family["variants"], match.groups(), strict=True)
        ):
            if group is None:
                continue
            vkey = f"variant-{key}-{i}-{j}"
            filters.setdefault(
                vkey,
                {
                    "label": f"{family['family']} {variant}",
                    "family": family["family"],
                    "parent": parent,
                },
            )
            facets.setdefault(vkey, []).append(group)


def _feature_facets(
    f: dict, families: dict[str, list[dict]], filters: dict[str, dict]
) -> dict[str, list[str]]:
    """Get the values of the filters of a feature.

    Parameters
    ----------
    f : dict
        The meta YAML of the feature, with the mappings applied.
    families : dict
        The families of the parameters, as parsed by ``_parse_families``.
    filters : dict
        The filters of the site, where the ones of the feature are added.

    Returns
    -------
    dict
        The values of each filter.

    """
    facets: dict[str, list[str]] = {
        "dataset": [f["dataset"]["display_name"]],
        "marker": [f["measure"]],
        "tags": list(f["tags"]),
    }
    for key, value in _flatten(f.get("marker_meta") or {}).items():
        values = _facet_values(value)
        if values is None:
            continue
        label = " \u203a ".join(
            k.replace("_", " ").capitalize() for k in key.split(".")
        )
        if key in families:
            filters.setdefault(f"family-{key}", {"label": label})
            _family_facets(key, values, families[key], filters, facets)
        else:
            filters.setdefault(f"param-{key}", {"label": label})
            facets[f"param-{key}"] = values
    return facets


def _site_facets(
    fs: list[dict], families: dict[str, list[dict]] | None = None
) -> list[dict]:
    """Get the filters of the index of the site.

    The features are filtered by dataset, marker and tags, and by the
    parameters of the markers that take different values. The parameters
    with families (e.g., parcellations) are filtered by family and by each
    variant of the family instead.

    Parameters
    ----------
    fs : list of dict
        The meta YAMLs of the features, with the mappings applied. The
        ``facets`` of each feature are set: the values of each filter.
    families : dict or None, optional
        The families of the parameters, as parsed by ``_parse_families``
        (default None).

    Returns
    -------
    list of dict
        The filters: their ``key``, ``label`` and ``values`` (the value and
        the number of features with it), sorted. The filters of the
        variants have the ``family`` and the key of the filter of the
        families (``parent``).

    """
    families = families or {}
    # The filters, in order
    filters: dict[str, dict] = {
        "dataset": {"label": "Dataset"},
        "marker": {"label": "Marker"},
        "tags": {"label": "Tags"},
    }
    for f in fs:
        f["facets"] = _feature_facets(f, families, filters)
    # The variants after the filter of their families, in the order of the
    # families in the configuration
    keys = list(filters)
    order = sorted(
        keys,
        key=lambda k: (
            keys.index(filters[k].get("parent", k)),
            k.startswith("variant-"),
            [int(x) for x in k.split("-")[-2:]]
            if k.startswith("variant-")
            else [],
        ),
    )
    out = []
    for key in order:
        counts: dict[str, int] = {}
        for f in fs:
            for value in dict.fromkeys(f["facets"].get(key, [])):
                counts[value] = counts.get(value, 0) + 1
        # Only the filters that tell the features apart, and not the
        # parameters that only some markers have, with a single value
        if all(n == len(fs) for n in counts.values()) or (
            key.startswith("param-") and len(counts) < 2
        ):
            continue
        out.append(
            {
                "key": key,
                **filters[key],
                "values": sorted(
                    counts.items(), key=lambda x: _natural_key(x[0])
                ),
            }
        )
    # E.g., all the features have Schaefer and Tian: the variants are not
    # under the filter of the families
    shown = {f["key"] for f in out}
    for f in out:
        if f.get("parent") not in shown:
            f.pop("parent", None)
            f.pop("family", None)
    return out


def _set_summaries(fs: list[dict], facets: list[dict]) -> None:
    """Set the summary of the parameters of the features, for the index.

    The parameters that tell the features apart: the ones that are filters.

    Parameters
    ----------
    fs : list of dict
        The meta YAMLs of the features. Their ``summary`` is set: the label
        and the value of each parameter.
    facets : list of dict
        The filters of the site, as returned by ``_site_facets``.

    """
    paths = []
    for facet in facets:
        key = facet["key"]
        if key.startswith(("param-", "family-")):
            path = key.split("-", 1)[1]
        elif key.startswith("variant-"):
            path = key.removeprefix("variant-").rsplit("-", 2)[0]
        else:
            continue
        if path not in paths:
            paths.append(path)
    for f in fs:
        params = _flatten(f.get("marker_meta") or {})
        f["summary"] = []
        for path in paths:
            if path not in params:
                continue
            value = params[path]
            if isinstance(value, list):
                value = ", ".join(map(str, value))
            label = " \u203a ".join(
                k.replace("_", " ").capitalize() for k in path.split(".")
            )
            f["summary"].append((label, str(value)))


def _merge_mappings(parent: dict, child: dict) -> dict:
    """Merge the mappings of a nested registry into the ones of its parent.

    The mappings of the parent win: the ones of the child are only used for
    the classes that the parent does not map.

    Parameters
    ----------
    parent : dict
        Mappings of the parent registry.
    child : dict
        Mappings of the nested registry.

    Returns
    -------
    dict
        The merged mappings.

    """
    out = {}
    for kind in {**parent, **child}:
        mapped = parent.get(kind) or []
        classes = {m["class"] for m in mapped}
        out[kind] = mapped + [
            m for m in child.get(kind) or [] if m["class"] not in classes
        ]
    return out


def _find_registries(
    ds: dl.Dataset, mappings: dict, log: Any
) -> list[tuple[dl.Dataset, dict]]:
    """Find a registry and the registries nested in it (its subdatasets).

    The subdatasets are installed without their data (only git). The ones
    that cannot be installed (e.g., without access) are skipped.

    Parameters
    ----------
    ds : dl.Dataset
        Dataset of the registry.
    mappings : dict
        Mappings of the registries it is nested in, which win over its own.
    log : Any
        Logger.

    Returns
    -------
    list of tuple
        The registries, with the mappings to apply to their features.

    """
    with (ds.pathobj / "registry-config.yaml").open("r") as stream:
        config = yaml.load(stream)
    mappings = _merge_mappings(mappings, config.get("mappings") or {})
    out = [(ds, mappings)]
    for sub in dl.subdatasets(
        dataset=ds,
        state="any",
        on_failure="ignore",
        result_renderer="disabled",
    ):
        if sub.get("status") != "ok":
            continue
        if sub.get("state") == "absent":
            try:
                dl.get(
                    path=sub["path"],
                    dataset=ds,
                    get_data=False,
                    on_failure="stop",
                    result_renderer="disabled",
                )
            except IncompleteResultsError as e:
                log.warning(
                    f"Skipping the subdataset at {sub['path']}: it could not "
                    "be installed",
                    error=str(e),
                )
                continue
        subds = dl.Dataset(sub["path"])
        if is_julio_registry(subds):
            out.extend(_find_registries(subds, mappings, log))
    return out


def _clone_url(ds: dl.Dataset, log: Any) -> str:
    """Get the URL to clone a registry: the one of origin, if any.

    Parameters
    ----------
    ds : dl.Dataset
        Dataset of the registry.
    log : Any
        Logger.

    Returns
    -------
    str
        The URL of origin, or the local path of the registry.

    """
    for s in dl.siblings(dataset=ds, result_renderer="disabled"):
        if s["name"] == "origin":
            return _public_url(s["url"])
    log.warning(
        "Registry has no `origin` sibling, using its local path to clone "
        "it in the download instructions",
        path=str(ds.pathobj),
    )
    return str(ds.pathobj.resolve())


def _yaml_notes(text: str) -> dict[str, list[str]]:
    """Get the notes and issues that junifer writes in the YAML of a feature.

    ``generate_yaml`` writes them in the comment at the start of the YAML
    (e.g., that a component is not built in and needs ``with``).

    Parameters
    ----------
    text : str
        The YAML of the feature, as written by ``generate_yaml``.

    Returns
    -------
    dict
        The items of the sections ``Notes`` and ``Issues`` (``notes`` and
        ``issues``), empty if there are none.

    """
    out: dict[str, list[str]] = {"notes": [], "issues": []}
    section = None
    for line in text.splitlines():
        if not line.startswith("#"):
            # The end of the comment at the start
            if line.strip():
                break
            continue
        content = line[1:].strip()
        # E.g., "# Issues:" (1), "#   - An issue" (3), "#     more" (5)
        indent = len(line[1:]) - len(line[1:].lstrip())
        if indent <= 1:
            # A section (e.g., "Issues:", "Computed with:") or other text
            section = (
                out[content[:-1].lower()]
                if content in ("Notes:", "Issues:")
                else None
            )
        elif section is not None and content.startswith("- "):
            section.append(content[2:])
        elif section is not None and section and content:
            # The continuation of an item over several lines
            section[-1] += f" {content}"
    return out


def build_site(output: Path, ds: dl.Dataset) -> None:
    """Build the static site.

    Parameters
    ----------
    output : Path
        Path to the output directory.
    ds : dl.Dataset
        Dataset of the site.

    """
    log = logger.bind(
        cmd="build_site",
        registry=str(ds.pathobj.resolve()),
        output=str(output.resolve()),
    )
    log.debug("Building static site")
    # The current configuration of the registry
    with (ds.pathobj / "registry-config.yaml").open("r") as stream:
        config = yaml.load(stream)
    # Registries created with older versions of julio have no title
    registry = {
        "title": "Feature registry",
        "description": "",
        **(config.get("registry") or {}),
    }
    # Gather available meta files, of the registry and the nested ones
    fs = []
    # MD5 -> where the files of the feature are, and the URL to clone them
    sources = {}
    for reg, mappings in _find_registries(ds, {}, log):
        feature_dir = reg.pathobj / "features"
        clone_url = _clone_url(reg, log)
        added_on = _added_on(reg)
        for f in sorted(
            glob.iglob(str((feature_dir / "*-meta.yaml").resolve()))
        ):
            with Path(f).open("r") as stream:
                meta = _apply_mappings(yaml.load(stream), mappings)
            md5 = meta["md5"]
            if md5 in sources:
                log.warning(
                    f"Feature {md5} is in several registries, showing the "
                    f"one in {sources[md5][0].parent}",
                    path=str(reg.pathobj),
                )
                continue
            sources[md5] = (feature_dir, clone_url)
            meta["added_on"] = added_on.get(md5, "")
            meta["download_size"] = _download_size(
                feature_dir / f"feature-{md5}.hdf5"
            )
            fs.append(meta)
    outdated = [f["md5"] for f in fs if f.get("meta_version") != META_VERSION]
    if outdated:
        log.warning(
            f"{len(outdated)} feature(s) were indexed with another version of "
            "julio and might not be shown correctly: run `julio reindex`",
            features=outdated,
        )
    facets = _site_facets(fs, _parse_families(config.get("families")))
    _set_summaries(fs, facets)
    # E.g., schaefer200x7 before schaefer1000x7
    fs.sort(key=lambda f: _natural_key(str(f.get("name", ""))))
    # Load templates
    tem_idx = JINJA_ENV.get_template("index.html")
    tem_feature = JINJA_ENV.get_template("feature.html")
    julio_version = version("julio")
    # Write HTML files
    output.mkdir(parents=True, exist_ok=True)
    (output / "index.html").write_text(
        tem_idx.render(
            features=fs,
            facets=facets,
            registry=registry,
            version=julio_version,
        ),
    )
    for f in fs:
        md5 = f["md5"]
        feature_dir, clone_url = sources[md5]
        # As written by generate_yaml, with the comments
        feature_yaml = (feature_dir / f"feature-{md5}.yaml").read_text()
        tem_render = tem_feature.render(
            feature=f,
            yaml=feature_yaml,
            notes=_yaml_notes(feature_yaml),
            registry=registry,
            version=julio_version,
            dataset=clone_url,
        )
        (output / f"{md5}.html").write_text(tem_render)
    # Copy the assets: the site does not use external resources
    for asset in ("julio.js", "julio.css", "logo.png"):
        shutil.copy(Path(__file__).parent / asset, output / asset)
    log.debug("Built static site")
