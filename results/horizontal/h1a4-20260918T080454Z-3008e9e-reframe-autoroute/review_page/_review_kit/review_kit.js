/* review_kit.js — turn <section class="rk-item"> into a persisted verdict form.
 *
 * Markup contract:
 *   <body data-page-id="h0y-20260917T133328Z">
 *   <section class="rk-item" data-item="065-a_cups"
 *            data-options="接受拒收|重跑|单独分析"> ... </section>
 *
 * Storage key: rk:<page-id>:<item>.  Every storage access is wrapped: a page
 * opened from file:// with storage disabled must still be usable, and says so.
 */
(function () {
  "use strict";

  var STORAGE_WARN = "本地保存不可用，请及时导出";
  var pageId = (document.body && document.body.dataset && document.body.dataset.pageId) || "page";
  var prefix = "rk:" + pageId + ":";
  var storageOk = true;
  var items = [];

  function read(store, key) {
    try {
      var raw = store.getItem(key);
      return raw ? JSON.parse(raw) : null;
    } catch (err) {
      storageOk = false;
      return null;
    }
  }

  function write(store, key, value) {
    try {
      store.setItem(key, JSON.stringify(value));
      return true;
    } catch (err) {
      storageOk = false;
      return false;
    }
  }

  function store() {
    try {
      var s = window.localStorage;
      s.getItem(prefix + "__probe");
      return s;
    } catch (err) {
      storageOk = false;
      return null;
    }
  }

  var backend = store();

  function buildStatusBar() {
    var bar = document.createElement("div");
    bar.className = "rk-statusbar";
    bar.innerHTML =
      '<span class="rk-count">已裁决 <b id="rk-done">0</b> / 共 <b id="rk-total">0</b></span>' +
      '<button type="button" id="rk-export">导出裁决 JSON</button>' +
      '<button type="button" id="rk-import">导入</button>' +
      '<input type="file" id="rk-file" accept="application/json" style="display:none">' +
      '<span class="rk-banner" id="rk-banner"></span>';
    document.body.insertBefore(bar, document.body.firstChild);
    return bar;
  }

  function render(entry, itemId, state) {
    entry.querySelectorAll("input[type=radio]").forEach(function (input) {
      input.checked = (input.value === state.choice);
    });
    var note = entry.querySelector("textarea");
    if (note) { note.value = state.note || ""; }
  }

  function refresh(entry) {
    var state = read(backend, prefix + entry.dataset.item) || { choice: null, note: "" };
    render(entry, entry.dataset.item, state);
    return state;
  }

  function updateCount() {
    var done = 0;
    items.forEach(function (entry) {
      var state = read(backend, prefix + entry.dataset.item);
      if (state && state.choice) { done += 1; }
    });
    var d = document.getElementById("rk-done");
    var t = document.getElementById("rk-total");
    if (d) { d.textContent = String(done); }
    if (t) { t.textContent = String(items.length); }
  }

  function decorate(entry) {
    var itemId = entry.dataset.item || ("item-" + items.length);
    entry.dataset.item = itemId;
    var options = (entry.dataset.options || "").split("|").filter(function (s) { return s.trim(); });

    var controls = document.createElement("div");
    controls.className = "rk-controls";

    var optionRow = document.createElement("div");
    optionRow.className = "rk-options";
    var inputName = "rk-choice-" + itemId;
    options.forEach(function (option) {
      var label = document.createElement("label");
      var input = document.createElement("input");
      input.type = "radio";
      input.name = inputName;
      input.value = option;
      input.addEventListener("change", function () {
        var state = read(backend, prefix + itemId) || { choice: null, note: "" };
        state.choice = option;
        write(backend, prefix + itemId, state);
        updateCount();
        stamp(entry);
      });
      label.appendChild(input);
      label.appendChild(document.createTextNode(option));
      optionRow.appendChild(label);
    });
    controls.appendChild(optionRow);

    var note = document.createElement("textarea");
    note.className = "rk-note";
    note.rows = 4;
    note.placeholder = "意见（可写多行）";
    note.addEventListener("input", function () {
      var state = read(backend, prefix + itemId) || { choice: null, note: "" };
      state.note = note.value;
      write(backend, prefix + itemId, state);
      stamp(entry);
    });
    controls.appendChild(note);

    var saved = document.createElement("div");
    saved.className = "rk-saved";
    controls.appendChild(saved);

    entry.appendChild(controls);
    refresh(entry);
  }

  function stamp(entry) {
    var saved = entry.querySelector(".rk-saved");
    if (!saved) { return; }
    saved.textContent = storageOk ? "已保存到本机浏览器" : STORAGE_WARN;
  }

  function exportJson() {
    var payload = { page_id: pageId, exported_at: new Date().toISOString(), items: {} };
    items.forEach(function (entry) {
      var state = read(backend, prefix + entry.dataset.item) || { choice: null, note: "" };
      payload.items[entry.dataset.item] = {
        choice: state.choice || null,
        note: state.note || ""
      };
    });
    var blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    var stampText = payload.exported_at.replace(/[:.]/g, "-");
    a.href = url;
    a.download = "verdicts-" + pageId + "-" + stampText + ".json";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function () { URL.revokeObjectURL(url); }, 2000);
  }

  function importJson(file) {
    var reader = new FileReader();
    reader.onload = function () {
      try {
        var parsed = JSON.parse(String(reader.result));
        var incoming = parsed.items || {};
        items.forEach(function (entry) {
          var value = incoming[entry.dataset.item];
          if (value) {
            write(backend, prefix + entry.dataset.item,
                  { choice: value.choice || null, note: value.note || "" });
            refresh(entry);
          }
        });
        updateCount();
      } catch (err) {
        window.alert("导入失败：不是合法的裁决 JSON");
      }
    };
    reader.readAsText(file);
  }

  document.addEventListener("DOMContentLoaded", function () {
    var bar = buildStatusBar();
    items = Array.prototype.slice.call(document.querySelectorAll(".rk-item"));
    items.forEach(decorate);
    updateCount();
    var banner = document.getElementById("rk-banner");
    if (!storageOk && banner) {
      banner.style.display = "inline-block";
      banner.textContent = STORAGE_WARN;
    }
    document.getElementById("rk-export").addEventListener("click", exportJson);
    document.getElementById("rk-import").addEventListener("click", function () {
      document.getElementById("rk-file").click();
    });
    document.getElementById("rk-file").addEventListener("change", function (event) {
      if (event.target.files && event.target.files[0]) { importJson(event.target.files[0]); }
    });
    document.querySelectorAll(".rk-item .rk-saved").forEach(function (node) {
      if (!storageOk) { node.textContent = STORAGE_WARN; }
    });
  });
})();
