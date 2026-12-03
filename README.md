# junifer-julio

Junifer feature registry: publish the features computed with
[junifer](https://github.com/juaml/junifer) so that others can find and use
them.

A registry is a [DataLad](https://www.datalad.org) dataset with one file per
feature, the junifer YAML to compute it again and its metadata:

```
registry/
├── features/
│   ├── feature-<md5>.hdf5        # the feature, readable with junifer
│   ├── feature-<md5>.yaml        # the YAML to compute it (generate_yaml)
│   ├── feature-<md5>-meta.yaml   # cache of the HDF5 metadata for the site
│   └── ...
└── registry-config.yaml          # the mappings to human-readable names
```

## Installation

```
pip install julio
```

julio needs [git-annex](https://git-annex.branchable.com) and features
computed with junifer >= 0.0.9. DataLad's scripts (e.g., `datalad` and
`git-annex-remote-ora`, to use RIA stores) must be in `PATH`: install julio
in an environment that is activated, not with tools that only expose its
command (e.g., `pipx`).

## Usage

The commands are available as `julio <command>` and as
`junifer registry <command>`.

Create a registry:

```
julio create my-registry
```

Add the features computed with a junifer YAML (all the features in its
storage, once collected); the registry can be a path or the URL of a remote
registry, which is cloned, updated and pushed:

```
julio add features.yaml --registry my-registry
```

Publish the registry to a sibling, a RIA store (with the data) or a git URL:

```
julio publish --registry my-registry --remote ria+ssh://server/path/to/store
```

To build and deploy the site on each push to the current branch (e.g.,
`main`) of a registry hosted in GitHub, GitLab or Forgejo (e.g., Codeberg), add
the CI configuration when publishing it:

```
julio publish --registry my-registry --remote git@github.com:lab/registry.git --ci github
```

| `--ci`    | Configuration                        | Site                         |
|-----------|--------------------------------------|------------------------------|
| `github`  | `.github/workflows/julio-site.yaml`  | GitHub Pages                 |
| `gitlab`  | `.gitlab-ci.yml`                     | GitLab Pages                 |
| `forgejo` | `.forgejo/workflows/julio-site.yaml` | the `pages` branch           |

- GitHub: set "GitHub Actions" as the source of GitHub Pages in the settings of
  the repository.
- Forgejo: enable Actions in the settings of the repository, and set the label
  of a runner of the instance in `runs-on` (e.g., `codeberg-tiny` in
  Codeberg).
- The CI installs the latest julio release; pin it in the configuration to
  build the site always the same way.

The forges only host the git repository: publish the data (the HDF5 files) to
a RIA store or another special remote too, so that it can be downloaded.

Build the static site to find and download the features:

```
julio build --registry my-registry --output site
```

The download instructions of the site clone the registry from its `origin`
sibling (e.g., the one added by `publish`). The site has no external
dependencies: it can be served from any static host, or opened from the
files. The page of each feature shows the notes and issues that junifer
wrote in its YAML to compute it again (e.g., a component that is not built in
and needs `with`). Its title and description are set in `registry-config.yaml`:

```yaml
registry:
  title: My lab's features
  description: Features computed with junifer by my lab
```

A registry can include other registries as DataLad subdatasets, e.g., to
browse the features of a group whose registries are kept in different storages,
each with its own access rules. Its site shows the features of all of them, and
the download instructions of each feature clone the registry that has it:

```
datalad clone -d group-registry <url-of-a-registry> group-registry/aomic
```

`build` installs the nested registries without their data (only git), and skips
the ones that it cannot install (e.g., without access). Their mappings are used
for the classes that the registry that includes them does not map. To update
them to the latest version of the registries (and save it):

```
datalad update -r --how merge --dataset group-registry
```

The `-meta.yaml` files are a cache of the HDF5 files, so that the site is
built without them. After updating julio, `build` warns if they were
generated with another version: generate them again from the HDF5 files (which
are fetched if needed, and dropped afterwards) with:

```
julio reindex --registry my-registry
```

## Mappings

The site shows human-readable names, descriptions and tags for the datasets
and markers, from the `mappings` in `registry-config.yaml`. `create` writes
the default mappings of julio, and they are part of the registry: updating
julio does not change them, and they can be edited, e.g., to add custom
datagrabbers:

```yaml
mappings:
  datagrabbers:
    - class: MyDataGrabber
      display_name: My Dataset
      tags:
        - My Dataset
      description: The dataset of my lab
  markers:
    - ...
```

The mappings are found by the class of the component. To tell apart the
datasets read with the same datagrabber (e.g., `PatternDataGrabber`), a mapping
can also `match` its parameters, as set in the junifer YAML: the path of each
parameter (with dots, e.g., `patterns.EEG.montage`) and a regular expression
for its whole value. The mappings with `match` are tried first:

```yaml
  datagrabbers:
    - class: PatternDataGrabber
      match:
        datadir: .*/tueg/.*
      display_name: TUH EEG Corpus
      tags:
        - EEG
      description: Temple University Hospital EEG Corpus
```

Some markers compute several features, one for each of their outputs (e.g.,
`ALFFParcels` computes ALFF and fALFF). Their mappings list the outputs, with
the names that the site shows instead of the name of the marker; the output of
a feature is the one at the end of its name (e.g.,
`BOLD_schaefer100x7_falff`), so it works for the markers of any package:

```yaml
  markers:
    - class: ALFFParcels
      display_name: ALFF / fALFF
      outputs:
        alff: ALFF
        falff: fALFF
```

The mappings are applied when building the site, so the changes apply to the
features already in the registry. The components not in the mappings are
shown with their class name.

## Families

The index of the site filters the features by dataset, marker and the
parameters of the markers. Some values of a parameter are variants of a family,
e.g., the parcellations `Schaefer100x7` to `Schaefer1000x17`: the `families`
in `registry-config.yaml` filter them by family (Schaefer) and by each variant
(ROIs and networks) instead. `create` writes the families of the parcellations
and maps of junifer, and they can be edited, e.g., to add the parcellations of
your lab:

```yaml
families:
  parcellation:         # the parameter of the markers
    - family: Schaefer
      pattern: Schaefer(\d+)x(\d+)
      variants: [ROIs, Networks]
    - family: MyAtlas
      pattern: MyAtlas_(\d+)mm
      variants: [Resolution (mm)]
```

The pattern is a regular expression for the whole value, with one group for
each variant. The values not in a family are their own family. Like the
mappings, the families are applied when building the site.
