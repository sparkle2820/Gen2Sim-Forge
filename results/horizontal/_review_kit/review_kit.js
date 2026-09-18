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

/* ---- 图片放大（2026-09-18 负责人要求：复核页的图必须能放大看） ----
 * 任意 <img>（含 .rk-image）点击后全屏查看：滚轮缩放、拖拽平移、双击在
 * 「适应窗口」与「1:1 原始像素」之间切换、Esc 或点背景关闭、← → 切换上一张
 * 下一张。叠加图本身是 1920×1524，缩到 760 宽根本看不清细节，所以默认按
 * 「适应窗口」打开，并允许放大到原始像素之上。
 */
(function () {
  "use strict";

  var box = null, stage = null, img = null, caption = null;
  var gallery = [], index = 0;
  var scale = 1, fitScale = 1, tx = 0, ty = 0, dragging = false, lastX = 0, lastY = 0;

  function apply() {
    img.style.transform = "translate(" + tx + "px," + ty + "px) scale(" + scale + ")";
    caption.textContent = (img.dataset.title || "") +
      "　" + Math.round(scale * 100) + "%　（滚轮缩放 · 拖拽平移 · 双击 1:1 · ← → 换图 · Esc 关闭）";
  }

  function fit() {
    var availW = stage.clientWidth - 24, availH = stage.clientHeight - 24;
    var nw = img.naturalWidth || 1, nh = img.naturalHeight || 1;
    fitScale = Math.min(availW / nw, availH / nh, 1);
    scale = fitScale; tx = 0; ty = 0; apply();
  }

  function show(i) {
    index = (i + gallery.length) % gallery.length;
    var src = gallery[index];
    img.dataset.title = src.alt || src.getAttribute("src") || "";
    img.src = src.currentSrc || src.src;
    if (img.complete) { fit(); } else { img.onload = fit; }
  }

  function build() {
    box = document.createElement("div");
    box.className = "rk-lightbox";
    box.innerHTML =
      '<div class="rk-lb-stage"><img class="rk-lb-img" alt=""></div>' +
      '<div class="rk-lb-bar"><button type="button" class="rk-lb-prev">←</button>' +
      '<span class="rk-lb-caption"></span>' +
      '<button type="button" class="rk-lb-next">→</button>' +
      '<button type="button" class="rk-lb-close">关闭</button></div>';
    document.body.appendChild(box);
    stage = box.querySelector(".rk-lb-stage");
    img = box.querySelector(".rk-lb-img");
    caption = box.querySelector(".rk-lb-caption");

    box.addEventListener("click", function (e) {
      if (e.target === box || e.target === stage) { close(); }
    });
    box.querySelector(".rk-lb-close").addEventListener("click", close);
    box.querySelector(".rk-lb-prev").addEventListener("click", function () { show(index - 1); });
    box.querySelector(".rk-lb-next").addEventListener("click", function () { show(index + 1); });

    stage.addEventListener("wheel", function (e) {
      e.preventDefault();
      var factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
      scale = Math.min(Math.max(scale * factor, fitScale * 0.5), 12);
      apply();
    }, { passive: false });

    img.addEventListener("dblclick", function () {
      scale = Math.abs(scale - 1) < 0.01 ? fitScale : 1;
      tx = 0; ty = 0; apply();
    });
    img.addEventListener("mousedown", function (e) {
      dragging = true; lastX = e.clientX; lastY = e.clientY; e.preventDefault();
    });
    window.addEventListener("mousemove", function (e) {
      if (!dragging) { return; }
      tx += e.clientX - lastX; ty += e.clientY - lastY;
      lastX = e.clientX; lastY = e.clientY; apply();
    });
    window.addEventListener("mouseup", function () { dragging = false; });
    window.addEventListener("resize", function () { if (box.classList.contains("rk-open")) { fit(); } });
    window.addEventListener("keydown", function (e) {
      if (!box.classList.contains("rk-open")) { return; }
      if (e.key === "Escape") { close(); }
      else if (e.key === "ArrowLeft") { show(index - 1); }
      else if (e.key === "ArrowRight") { show(index + 1); }
      else if (e.key === "+" || e.key === "=") { scale = Math.min(scale * 1.2, 12); apply(); }
      else if (e.key === "-") { scale = Math.max(scale / 1.2, fitScale * 0.5); apply(); }
    });
  }

  function open(i) {
    if (!box) { build(); }
    box.classList.add("rk-open");
    document.body.classList.add("rk-lb-lock");
    show(i);
  }

  function close() {
    box.classList.remove("rk-open");
    document.body.classList.remove("rk-lb-lock");
  }

  document.addEventListener("DOMContentLoaded", function () {
    gallery = Array.prototype.slice.call(document.querySelectorAll("img")).filter(function (node) {
      return !node.closest(".rk-lightbox");
    });
    gallery.forEach(function (node, i) {
      node.classList.add("rk-zoomable");
      node.title = "点击放大";
      node.addEventListener("click", function () { open(i); });
    });
  });
})();
