// The behaviour of the julio site: no dependencies.
"use strict";

// Theme: follows the system until it is switched, then it is remembered
function setupTheme() {
  const button = document.getElementById("theme-toggle");
  if (!button) return;
  button.addEventListener("click", () => {
    const root = document.documentElement;
    const current =
      root.dataset.theme ||
      (window.matchMedia("(prefers-color-scheme: dark)").matches
        ? "dark"
        : "light");
    const next = current === "dark" ? "light" : "dark";
    root.dataset.theme = next;
    try {
      localStorage.setItem("julio-theme", next);
    } catch (e) {}
  });
}

// Show that a button did something, e.g., "Copied"
function flash(button, text) {
  if (!button.dataset.label) button.dataset.label = button.textContent;
  button.textContent = text;
  clearTimeout(button._flash);
  button._flash = setTimeout(() => {
    button.textContent = button.dataset.label;
  }, 1500);
}

// Buttons to copy and download the text of an element
function setupCopy() {
  document.querySelectorAll("[data-copy]").forEach((button) => {
    button.setAttribute("aria-live", "polite");
    button.addEventListener("click", () => {
      let text = document.querySelector(button.dataset.copy).textContent;
      if (button.hasAttribute("data-strip-prompt")) {
        text = text.replace(/^\$ /gm, "");
      }
      navigator.clipboard.writeText(text).then(
        () => flash(button, "Copied"),
        () => flash(button, "Copy failed"),
      );
    });
  });
  document.querySelectorAll("[data-download]").forEach((button) => {
    button.addEventListener("click", () => {
      const text = document.querySelector(button.dataset.download).textContent;
      const url = URL.createObjectURL(
        new Blob([text], { type: "application/yaml" }),
      );
      const a = document.createElement("a");
      a.href = url;
      a.download = button.dataset.filename;
      document.body.append(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    });
  });
}

// Minimal YAML highlighting: comments, keys and quoted strings
function highlightYaml() {
  const code = document.querySelector("code.language-yaml");
  if (!code) return;
  const escape = (s) =>
    s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const span = (kind, s) => `<span class="tok-${kind}">${s}</span>`;
  // Quoted strings of a value, escaped
  const value = (s) =>
    escape(s).replace(/"[^"]*"|'[^']*'/g, (q) => span("string", q));
  code.innerHTML = code.textContent
    .split("\n")
    .map((line) => {
      const comment = line.match(/^(\s*)(#.*)$/);
      if (comment) {
        return escape(comment[1]) + span("comment", escape(comment[2]));
      }
      const pair = line.match(/^(\s*(?:- )?)([^\s:#][^:#]*?)(:)(\s.*|)$/);
      if (pair) {
        return (
          escape(pair[1]) + span("key", escape(pair[2])) + ":" + value(pair[4])
        );
      }
      return value(line);
    })
    .join("\n");
}

// Index: filters, search and sorting, kept in the URL to share them
function setupIndex() {
  const table = document.getElementById("feature-table");
  const data = document.getElementById("feature-facets");
  if (!table || !data) return;
  const facets = JSON.parse(data.textContent);
  const tbody = table.tBodies[0];
  const rows = Array.from(tbody.rows);
  const panel = document.getElementById("facets");
  const search = document.getElementById("search");
  const count = document.getElementById("result-count");
  const empty = document.getElementById("empty");
  const clear = document.getElementById("clear-filters");
  const boxes = Array.from(panel.querySelectorAll("input[type=checkbox]"));
  panel.hidden = boxes.length === 0;
  search.hidden = false;
  let sort = { key: null, dir: 1 };
  // The first rows, until "Show all"
  const LIMIT = 200;
  let showAll = false;
  const showAllBox = document.getElementById("show-all");
  const showAllText = document.getElementById("show-all-text");
  const showAllButton = document.getElementById("show-all-button");
  // The text to search in: the name, the MD5 and the values of the filters
  const searchText = new Map(
    rows.map((row) => {
      const values = Object.values(facets[row.dataset.md5] || {}).flat();
      const text = [row.dataset.name, row.dataset.md5, ...values].join(" ");
      return [row, text.toLowerCase()];
    }),
  );

  // The selected values of each filter
  function selected() {
    const out = {};
    boxes
      .filter((b) => b.checked)
      .forEach((b) => (out[b.name] = out[b.name] || []).push(b.value));
    return out;
  }

  // Values of the same filter are combined with OR, filters with AND
  function matches(row, sel, terms, skip) {
    const values = facets[row.dataset.md5] || {};
    for (const [key, wanted] of Object.entries(sel)) {
      if (key === skip) continue;
      const have = values[key] || [];
      if (!wanted.some((w) => have.includes(w))) return false;
    }
    const text = searchText.get(row);
    return terms.every((t) => text.includes(t));
  }

  // The variants of a family (e.g., Schaefer ROIs) are only shown when the
  // family is selected, or no family is
  function showVariants() {
    const sel = selected();
    panel.querySelectorAll(".facet-variant").forEach((fieldset) => {
      const families = sel[fieldset.dataset.parent];
      fieldset.hidden =
        families !== undefined && !families.includes(fieldset.dataset.family);
      if (fieldset.hidden) {
        fieldset.querySelectorAll("input").forEach((b) => (b.checked = false));
      }
    });
  }

  function update() {
    showVariants();
    const sel = selected();
    const terms = search.value.toLowerCase().split(/\s+/).filter(Boolean);
    let shown = 0;
    rows.forEach((row) => {
      const match = matches(row, sel, terms, null);
      if (match) shown += 1;
      row.hidden = !match || (!showAll && shown > LIMIT);
    });
    showAllBox.hidden = showAll || shown <= LIMIT;
    showAllText.textContent = `Showing the first ${LIMIT} of ${shown} features.`;
    showAllButton.textContent = `Show all ${shown}`;
    // How many features each value would show, given the other filters
    panel.querySelectorAll(".facet").forEach((fieldset) => {
      const key = fieldset.dataset.facet;
      const counts = {};
      rows
        .filter((row) => matches(row, sel, terms, key))
        .forEach((row) => {
          new Set((facets[row.dataset.md5] || {})[key] || []).forEach((v) => {
            counts[v] = (counts[v] || 0) + 1;
          });
        });
      fieldset.querySelectorAll("label").forEach((label) => {
        const box = label.querySelector("input");
        const n = counts[box.value] || 0;
        label.querySelector(".facet-count").textContent = n;
        label.classList.toggle("is-empty", n === 0 && !box.checked);
      });
    });
    count.textContent =
      shown === rows.length
        ? `${rows.length} features`
        : `${shown} of ${rows.length} features`;
    empty.hidden = shown !== 0;
    clear.hidden = Object.keys(sel).length === 0 && terms.length === 0;
    saveState(sel);
  }

  function saveState(sel) {
    const params = new URLSearchParams();
    if (search.value) params.set("q", search.value);
    for (const [key, values] of Object.entries(sel)) {
      values.forEach((v) => params.append(key, v));
    }
    if (sort.key) params.set("sort", (sort.dir < 0 ? "-" : "") + sort.key);
    const query = params.toString();
    history.replaceState(null, "", query ? `?${query}` : location.pathname);
  }

  function loadState() {
    const params = new URLSearchParams(location.search);
    search.value = params.get("q") || "";
    boxes.forEach((b) => {
      b.checked = params.getAll(b.name).includes(b.value);
      // Show the selected values that are hidden under "Show all"
      if (b.checked) b.closest("li").hidden = false;
    });
    const s = params.get("sort");
    if (s) sortBy(s.replace(/^-/, ""), s.startsWith("-") ? -1 : 1);
  }

  const collator = new Intl.Collator(undefined, {
    numeric: true,
    sensitivity: "base",
  });
  const numeric = new Set(["samples", "size"]);

  function sortBy(key, dir) {
    sort = { key, dir };
    rows.sort((a, b) => {
      const x = a.dataset[key];
      const y = b.dataset[key];
      const c = numeric.has(key) ? Number(x) - Number(y) : collator.compare(x, y);
      return c * dir;
    });
    tbody.append(...rows);
    table.querySelectorAll("th[data-sort]").forEach((th) => {
      if (th.dataset.sort === key) {
        th.setAttribute("aria-sort", dir > 0 ? "ascending" : "descending");
      } else {
        th.removeAttribute("aria-sort");
      }
    });
  }

  table.querySelectorAll("th[data-sort]").forEach((th) => {
    th.tabIndex = 0;
    const activate = () => {
      const key = th.dataset.sort;
      sortBy(key, sort.key === key ? -sort.dir : 1);
      update();
    };
    th.addEventListener("click", activate);
    th.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        activate();
      }
    });
  });

  panel.querySelectorAll(".facet-toggle").forEach((button) => {
    button.addEventListener("click", () => {
      const fieldset = button.closest(".facet");
      const more = button.textContent === button.dataset.more;
      fieldset.querySelectorAll(".facet-more").forEach((li) => {
        li.hidden = !more && !li.querySelector("input").checked;
      });
      button.textContent = more ? button.dataset.less : button.dataset.more;
    });
  });

  // Columns: shown or hidden, remembered in the browser
  const columnsMenu = document.getElementById("columns-menu");
  const columnBoxes = Array.from(columnsMenu.querySelectorAll("input"));
  let hiddenColumns = ["added"];
  try {
    const stored = JSON.parse(localStorage.getItem("julio-columns"));
    if (Array.isArray(stored)) hiddenColumns = stored;
  } catch (e) {}
  function showColumns() {
    columnBoxes.forEach((box) => {
      box.checked = !hiddenColumns.includes(box.value);
      table.classList.toggle(`hide-${box.value}`, !box.checked);
    });
  }
  columnBoxes.forEach((box) =>
    box.addEventListener("change", () => {
      hiddenColumns = columnBoxes.filter((b) => !b.checked).map((b) => b.value);
      try {
        localStorage.setItem("julio-columns", JSON.stringify(hiddenColumns));
      } catch (e) {}
      showColumns();
    }),
  );
  // Close the menu when clicking elsewhere
  document.addEventListener("click", (e) => {
    if (!columnsMenu.contains(e.target)) columnsMenu.open = false;
  });
  columnsMenu.hidden = false;
  showColumns();

  showAllButton.addEventListener("click", () => {
    showAll = true;
    update();
  });
  boxes.forEach((b) => b.addEventListener("change", update));
  search.addEventListener("input", update);
  clear.addEventListener("click", () => {
    boxes.forEach((b) => (b.checked = false));
    search.value = "";
    update();
  });

  loadState();
  update();
}

document.addEventListener("DOMContentLoaded", () => {
  setupTheme();
  setupCopy();
  highlightYaml();
  setupIndex();
});
