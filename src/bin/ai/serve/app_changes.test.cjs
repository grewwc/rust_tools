// Run with: node --test src/bin/ai/serve/app_changes.test.cjs
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { webcrypto } = require("node:crypto");
const html = fs.readFileSync(process.env.ASERVE_TEST_APP_HTML || path.join(__dirname, "app.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
new vm.Script(script);

function between(from, to, source = script) {
  const start = source.indexOf(from), end = source.indexOf(to, start);
  assert.ok(start >= 0 && end > start, "missing source slice: " + from);
  return source.slice(start, end);
}
function dom() {
  const elements = new Map(), captures = new Map();
  function node(tagName) {
    const handlers = new Map();
    const element = {
      tagName, hidden: false, children: [], attributes: {}, dataset: {}, className: "", parent: null,
      style: { setProperty(key, value) { this[key] = value; }, removeProperty(key) { delete this[key]; } },
      clientWidth: 520, clientHeight: 480, offsetWidth: 100, offsetHeight: 44,
      getBoundingClientRect() { return this.bounds ?? { left: 16, top: 48, bottom: 92 }; },
      get parentNode() { return this.parent; },
      get firstElementChild() { return this.children.find((child) => !child.tagName.startsWith("#")) ?? null; },
      set tabIndex(value) { this.setAttribute("tabindex", value); },
      appendChild(child) {
        if (child.tagName === "#fragment") { this.append(...child.children); return child; }
        child.parent = this;
        this.children.push(child);
        return child;
      },
      insertBefore(child, reference) {
        child.parentNode?.removeChild(child);
        if (reference === null) return this.appendChild(child);
        const index = this.children.indexOf(reference);
        assert.ok(index >= 0, "the reference node must belong to this parent");
        child.parent = this;
        this.children.splice(index, 0, child);
        return child;
      },
      removeChild(child) { this.children.splice(this.children.indexOf(child), 1); child.parent = null; },
      append(...children) { for (const child of children) this.appendChild(typeof child === "string" ? document.createTextNode(child) : child); },
      replaceChildren(...children) { this.textContent = ""; this.append(...children); },
      setAttribute(key, value) { this.attributes[key] = String(value); },
      getAttribute(key) { return this.attributes[key] ?? null; },
      contains(other) { return this === other || this.children.some((child) => child.contains(other)); },
      closest(selector) {
        const parts = selector.split(", ");
        assert.ok(parts.every((part) => /^(?:[\w-]+|\.[\w-]+|\[[\w-]+\])$/.test(part)), `unsupported closest selector: ${selector}`);
        const match = (item, part) => {
          if (part === "[hidden]") return item.hidden;
          if (part === "[data-changes-ref]") return Object.hasOwn(item.dataset, "changesRef");
          if (part === "[data-changes-branch]") return Object.hasOwn(item.dataset, "changesBranch");
          if (part.startsWith("[")) return item.getAttribute(part.slice(1, -1)) !== null;
          if (part.startsWith(".")) return item.className.split(/\s+/).includes(part.slice(1));
          return item.tagName === part;
        };
        for (let item = this; item; item = item.parent) if (parts.some((part) => match(item, part))) return item;
        return null;
      },
      querySelectorAll(selector) {
        if (selector === ".msg.md") return [];
        const selectors = selector.split(", ");
        assert.ok(selectors.every((part) => ["button", "input", "select", "textarea", '[tabindex="0"]'].includes(part)));
        return this.children.flatMap((child) => [
          ...(selectors.includes(child.tagName) || child.getAttribute("tabindex") === "0" ? [child] : []),
          ...child.querySelectorAll(selector),
        ]);
      },
      focus() {
        if (this.closest("[hidden]") || document.activeElement === this) return;
        document.activeElement?.blur?.();
        document.activeElement = this;
        this.dispatch("focus");
      },
      blur() {
        if (document.activeElement !== this) return;
        document.activeElement = document.body;
        this.dispatch("blur");
      },
      select() { assert.equal(this.tagName, "textarea"); this.focus(); },
      setSelectionRange(start, end) { this.selectionStart = start; this.selectionEnd = end; },
      setPointerCapture(id) { captures.set(id, this); },
      hasPointerCapture(id) { return captures.get(id) === this; },
      releasePointerCapture(id) {
        if (!this.hasPointerCapture(id)) return;
        captures.delete(id);
        this.dispatch("lostpointercapture", { pointerId: id });
      },
      addEventListener(type, handler, capture = false) {
        if (!handlers.has(type)) handlers.set(type, []);
        handlers.get(type).push({ handler, capture });
      },
      removeEventListener(type, handler, capture = false) {
        const listeners = handlers.get(type);
        const index = listeners?.findIndex((entry) => entry.handler === handler && entry.capture === capture) ?? -1;
        if (index >= 0) listeners.splice(index, 1);
      },
      dispatch(type, fields = {}) {
        const capture = ["pointermove", "pointerup", "pointercancel"].includes(type) && captures.get(fields.pointerId);
        const target = capture || this;
        const event = { target, ...fields,
          preventDefault() { this.defaultPrevented = true; }, stopPropagation() { this.stopped = true; },
        };
        const chain = [];
        for (let item = target; item; item = item.parent) chain.push(item);
        for (const item of [...chain].reverse()) {
          for (const { handler, capture } of item._handlers.get(type) || []) if (capture) handler(event);
          if (event.stopped) return event;
        }
        for (const item of type === "scroll" ? [this] : chain) {
          item["on" + type]?.(event);
          for (const { handler, capture } of item._handlers.get(type) || []) if (!capture) handler(event);
          if (event.stopped) break;
        }
        return event;
      },
      _handlers: handlers,
      get textContent() { return (this.text || "") + this.children.map((child) => child.textContent).join(""); },
      set textContent(text) {
        for (const child of this.children) child.parent = null;
        this.children = [];
        this.text = String(text);
      },
      set innerHTML(_html) { assert.fail("Changes must render dynamic content as text"); },
    };
    if (tagName === "input" || tagName === "textarea") element.value = "";
    element.classList = {
      toggle(name, force) {
        const classes = new Set(element.className.split(/\s+/).filter(Boolean));
        if (force) classes.add(name);
        else classes.delete(name);
        element.className = [...classes].join(" ");
      },
      add(name) { this.toggle(name, true); },
      remove(name) { this.toggle(name, false); },
    };
    return element;
  }
  const document = node("#document");
  document.createElement = node;
  document.createDocumentFragment = () => node("#fragment");
  document.createTextNode = (text) => Object.assign(node("#text"), { text, closest: undefined });
  document.body = document.appendChild(node("body"));
  // Read the static trees so hidden ancestry, focus order, and event propagation match the markup.
  function mount(markup) {
    const stack = [document.body];
    for (const [token, tag, attrs, text] of markup.matchAll(/<\/?([\w-]+)([^>]*?)>|([^<]+)/g)) {
      if (!tag) { stack.at(-1).appendChild(document.createTextNode(text)); continue; }
      if (token.startsWith("</")) { assert.equal(stack.pop().tagName, tag); continue; }
      const element = node(tag);
      for (const [, key, value] of attrs.matchAll(/([\w-]+)(?:="([^"]*)")?/g)) {
        if (key === "id") elements.set(value, element);
        else if (key === "hidden") element.hidden = true;
        else if (key === "disabled") element.disabled = true;
        else if (key === "class") element.className = value;
        else element.setAttribute(key, value ?? "");
      }
      stack.at(-1).appendChild(element);
      if (!token.endsWith("/>")) stack.push(element);
    }
    assert.equal(stack.length, 1);
  }
  mount(between('<div id="sessbar"', '<div id="conn">', html));
  mount(`<div id="composer">${between('<textarea id="prompt"', '<button id="sidenote"', html)}</div>`);
  mount(between('<div id="changes"', '<script>', html));
  for (const id of ["msgs", "info", "save", "base", "token", "conn", "connstat", "sessfilter", "sessiongrouperror"]) elements.set(id, node("div"));
  return { document, node, $: (id) => elements.get(id) ?? null };
}

const base = "https://example.invalid", token = "mock-token";
const defaultId = "s/α+%";
const enabled = { features: { changes: true } };
const commitsEnabled = { features: { changes: true, changes_commits: true } };
const syncEnabled = { features: { changes: true, changes_commits: true, changes_commit: true, changes_sync: true } };
const file = (id, path, overrides = {}) => ({ id, path, old_path: null, status: "modified", additions: 3, deletions: 1, binary: false, ...overrides });
const manifest = (files = [], overrides = {}) => ({ source: "working_tree", git_available: true,
  root_label: "sample repo", revision: "rev/α?= +%", files, truncated: false, reason: null, ...overrides });
const diff = (list, item, overrides = {}) => ({ revision: list.revision, file_id: item.id, path: item.path, status: item.status, format: "unified", diff: "", truncated: false, reason: null, ...overrides });
const scope = (id, label, { current = false, files = 0, updated_at = current ? 2 : 1 } = {}) => ({ id, label, path: "/repo/" + label, current, changed: files > 0, files, updated_at });
const mainScope = scope("current/α+%", "session repo", { current: true });
const scopeInfo = ({ id, label, path, current, branch = null }) => ({ id, label, path, current, branch });
const scopedManifest = (scope, files = [], overrides = {}) => manifest(files, { scope: scopeInfo(scope), ...overrides });
const catalog = (...scopes) => ({ source: "git", git_available: true, scopes, truncated: false, reason: null });
const headCommit = { id: "ab123cd".padEnd(40, "e"), subject: "Fix <README> & keep a literal subject", committed_at: 1761940800 };
const olderCommit = { id: "dfe420a".padEnd(40, "b"), subject: "Add sample file", committed_at: 1761854400 };
const commitHistory = (scope, rows, overrides = {}) => ({ source: "commit_history", scope: scopeInfo(scope), branch: "main",
  head: rows[0]?.id ?? null, rows, next_cursor: null, truncated: false, reason: null, ...overrides });
const commitFile = (id, path, overrides = {}) => file(id, path, { old_mode: 0o100644, new_mode: 0o100644, ...overrides });
const commitFiles = (scope, item, files = [], overrides = {}) => ({ source: "commit_files", scope: scopeInfo(scope), commit_id: item.id,
  base: "first_parent", base_id: olderCommit.id, files, total_files: files.length, next_cursor: null, truncated: false, reason: null, ...overrides });
const commitFileDiff = (scope, commit, file, overrides = {}) => ({ source: "commit_file", scope: scopeInfo(scope), commit_id: commit.id,
  base: "first_parent", base_id: olderCommit.id, file, format: "unified", diff: overrides.format === "none" ? null : "", truncated: false, reason: null, ...overrides });
const listPath = (sid = defaultId) => "/sessions/" + encodeURIComponent(sid) + "/changes";
const scopesPath = (sid = defaultId) => listPath(sid) + "/scopes";
const scopedListPath = (scope, sid) => listPath(sid) + "?scope=" + encodeURIComponent(scope.id);
const detailPath = (list, item) => listPath() + "/" + encodeURIComponent(item.id) + "?revision=" + encodeURIComponent(list.revision)
  + (list.scope ? "&scope=" + encodeURIComponent(list.scope.id) : "");
const commitsPath = (scope, cursor, sid) => listPath(sid) + "/commits?scope=" + encodeURIComponent(scope.id) + "&limit=25"
  + (cursor ? "&before=" + encodeURIComponent(cursor) : "");
const commitPath = (scope, item, sid) => listPath(sid) + "/commits/" + encodeURIComponent(item.id) + "?scope=" + encodeURIComponent(scope.id);
const commitFilesPath = (scope, item, dir = "", after = null, sid) => listPath(sid) + "/commits/" + encodeURIComponent(item.id) +
  "/files?scope=" + encodeURIComponent(scope.id) + (dir ? "&dir=" + encodeURIComponent(dir) : "") + "&limit=200" +
  (after ? "&after=" + encodeURIComponent(after) : "");
const commitFilePath = (scope, commit, file, dir = "", sid) => listPath(sid) + "/commits/" + encodeURIComponent(commit.id) +
  "/files/" + encodeURIComponent(file.id) + "?scope=" + encodeURIComponent(scope.id) + (dir ? "&dir=" + encodeURIComponent(dir) : "");
const commitFileRows = (h) => h.$("changes-commit-files").children.map((item) => item.children[0]);
const reply = (body, status = 200) => ({ ok: status >= 200 && status < 300, status, statusText: "HTTP error", json: async () => body });
function deferred() {
  let resolve;
  const promise = new Promise((yes) => { resolve = yes; });
  return { promise, resolve };
}
async function settle() { await new Promise((resolve) => setImmediate(resolve)); }
function harness({ phone = false, finePointer = !phone, visualViewport, storage = new Map(),
  sid = defaultId, storedConnection = false, list = manifest(), respond, clipboard, execCopy, confirm = () => assert.fail("unexpected confirmation") } = {}) {
  const { document, node, $ } = dom();
  const window = node("#window"), entries = [{ base: true }], travel = [], calls = [], copied = [], notes = [];
  Object.assign(window, { innerWidth: phone ? 390 : 1440, innerHeight: 1000, confirm });
  // The DOM fixture does not resolve CSS, so reflect inline resizing in measured panel bounds.
  const panel = $("changes-panel");
  panel.getBoundingClientRect = () => {
    const width = parseFloat(panel.style["--changes-width"] ?? "1080px");
    const height = parseFloat(panel.style["--changes-height"] ?? "760px");
    return panel.bounds ?? { left: 16, top: 48, bottom: 48 + height, width, height };
  };
  if (visualViewport) window.visualViewport = Object.assign(node("#visual-viewport"), visualViewport);
  Object.defineProperty($("changes-body"), "clientWidth", { get() {
    const viewport = window.visualViewport ?? { width: window.innerWidth, height: window.innerHeight };
    const gap = parseFloat($("changes").style["--changes-viewport-gap"] ?? "24px");
    const grip = Math.min(20, viewport.height / 8);
    return Math.round(Math.min(panel.getBoundingClientRect().width, viewport.width - 2 * gap) - grip - 2);
  } });
  const timers = new Map();
  const navigator = { clipboard: clipboard === undefined ? { writeText: async (text) => { copied.push(text); } } : clipboard };
  if (execCopy) document.execCommand = (command) => execCopy(command, document.activeElement);
  let index = 0, info = enabled, drawerOpens = 0;
  $("sessbar").onclick = () => drawerOpens++;
  const history = {
    get state() { return entries[index]; },
    pushState(state) { entries.splice(++index, entries.length, state); },
    go(delta) { travel.push(delta); },
  };
  const resizeMedia = node("#resize-media");
  Object.defineProperty(resizeMedia, "matches", { get: () => finePointer && window.innerWidth >= 701 });
  window.matchMedia = (query) => {
    if (/^\(max-width:\s*700px\)$/.test(query)) return { matches: window.innerWidth <= 700 };
    assert.equal(query, "(min-width:701px) and (pointer:fine)");
    return resizeMedia;
  };
  const noop = () => {};
  const context = vm.createContext({
    $, document, window, history, navigator, AbortController, crypto: webcrypto, URL, location: { origin: base },
    sessionId: sid, pendingNew: null, pendingCwd: "", store: { base, token },
    setTimeout(fn, delay) { const id = Symbol(); timers.set(id, { fn, delay }); return id; },
    clearTimeout(id) { timers.delete(id); },
    fetch(url, { method = "GET", headers, signal, cache, body }) {
      const activeBase = storedConnection ? vm.runInContext("store.base", context) : context.store.base;
      const request = { url, path: url.slice(activeBase.length), method, headers, signal, cache, body };
      calls.push(request);
      const fallback = request.path === "/info" ? info : request.path.endsWith("/changes/scopes") ? catalog() : list;
      return Promise.resolve(respond?.(request) ?? reply(fallback));
    },
    fillSelect: noop, syncModelTrigger: noop, syncPickTrigger: noop, syncOvrSummary: noop, updateAnswerReference: noop,
    pauseHistoryRetry: noop, abortEvents: noop, updateExecutionModel: noop, ensureTranscriptOwner: noop,
    syncStopButton: noop, restoreDraft: noop, resetQuestionNavigator: noop, restoreSkillPick: noop, restoreTeamPick: noop,
    note(message, { visible } = {}) { notes.push({ message, visible }); },
    localStorage: {
      getItem: (key) => storage.get(key) ?? null,
      setItem: (key, value) => storage.set(key, String(value)),
      removeItem: (key) => storage.delete(key),
    },
    booted: false, infoRetryTimer: null,
  });
  for (const region of [
    ...(storedConnection ? [between("function normalizeServeBase(", "let lastItems =")] :
      [script.includes("const changesMissingSessions")
        ? between("const changesMissingSessions", "const DRAFT_PREFIX")
        : between("// BEGIN session lifecycle", "// END session lifecycle")]),
    between("function headers(json)", "const esc ="),
    between("function copyCodeText(", "let replyReferenceVersion"),
    between("function skillCharBoundary(chars, i)", "function rankSkillMatches("),
    between("// BEGIN working-tree changes", "// END working-tree changes"),
    between("async function loadInfo()", "// The drawer only highlights"),
    between("// BEGIN session switch", "// END session switch"),
    script.slice(script.lastIndexOf("function isPhoneLayout()"), script.indexOf("// Dragging across the drawer")),
  ]) vm.runInContext(region, context);
  context.wireChanges();
  function flushHistory() {
    while (travel.length) {
      index += travel.shift();
      assert.ok(index >= 0 && index < entries.length, "viewer must not navigate away from the app");
      window.dispatch("popstate", { state: history.state });
    }
  }
  return {
    $, context, calls, copied, notes, timers, document, window, history, flushHistory,
    evaluate: (code) => vm.runInContext(code, context),
    rows: () => $("changes-files").children.map((item) => item.children[0]),
    commitRows: () => $("changes-commits").children,
    scopeOptions: () => $("changes-scope-options").children,
    drawerOpens: () => drawerOpens,
    async info(payload = enabled) { info = payload; await context.loadInfo(); },
    click: (id) => $(id).dispatch("click"),
    setScope(scope) {
      if ($("changes-scope-popup").hidden) $("changes-scope").dispatch("click");
      const option = this.scopeOptions().find((option) => option.value === scope.id);
      assert.ok(option, "scope is available in the picker");
      option.dispatch("click");
    },
    key: (key, extra) => document.activeElement.dispatch("keydown", { key, ...extra }),
    back() { history.go(-1); flushHistory(); },
    resize(value) { window.innerWidth = value ? 390 : 1440; window.dispatch("resize"); },
  };
}
async function opened(options, info = enabled) {
  const h = harness(options);
  await h.info(info);
  h.click("changesbtn");
  return h;
}
async function openCommitList(h) {
  h.click("changes-mode-committed");
  await settle();
}
function openRefMenu(h, node, point = { clientX: 100, clientY: 120 }) {
  assert.equal(node.dispatch("contextmenu", point).defaultPrevented, true, "the name opens the app's copy menu");
  const menu = h.$("changes-copy-menu");
  assert.ok(menu, "copy actions share one context menu");
  assert.equal(menu.hidden, false);
  const action = h.$("changes-copy-ref").hidden ? h.$("changes-copy-branch") : h.$("changes-copy-ref");
  assert.equal(h.document.activeElement, action);
  return action;
}
async function copyRef(h, node, anchor = node) {
  const menu = openRefMenu(h, node);
  menu.dispatch("click");
  assert.equal(menu.hidden, true);
  assert.equal(h.document.activeElement, anchor);
  await settle();
}

const changesSizeKey = "serve.changesSize";
const grip = (h, edge = "corner") => h.$("changes-resize-" + edge);
const panelSize = (h) => ["width", "height"].map((axis) => h.$("changes-panel").style["--changes-" + axis]);
function startChangesDrag(h, edge = "corner") {
  const handle = grip(h, edge);
  assert.ok(handle, `the ${edge} grip exists`);
  const pointer = { pointerId: 7, pointerType: "mouse", button: 0, isPrimary: true };
  const send = (type, dx, dy, target = handle) => target.dispatch(type, { ...pointer, clientX: 1200 + dx, clientY: 820 + dy });
  assert.equal(send("pointerdown", 0, 0).defaultPrevented, true);
  assert.equal(handle.hasPointerCapture(pointer.pointerId), true);
  return send;
}

test("Changes resizing: grips appear only on wide fine-pointer layouts", async () => {
  const storage = new Map([[changesSizeKey, JSON.stringify({ width: 820, height: 700 })]]);
  const desktop = await opened({ storage });
  const handles = [["right", "ew-resize"], ["bottom", "ns-resize"], ["corner", "nwse-resize"]];
  for (const [edge] of handles) {
    const handle = grip(desktop, edge);
    assert.ok(handle, `the desktop ${edge} grip exists`);
    assert.equal(handle.closest("[hidden]"), null);
  }
  const css = between('<style id="changes-style">', '</style>', html);
  assert.match(css, /\.changes-resize-grip\s*\{\s*display:none;/);
  const resizeRules = between("@media (min-width:701px) and (pointer:fine)", "@media (max-width:700px)", css);
  for (const [edge, cursor] of handles) {
    assert.match(resizeRules, new RegExp(`#changes-resize-${edge}\\s*\\{[^}]*cursor:${cursor}`));
  }
  const corner = grip(desktop);
  assert.match(corner.getAttribute("aria-label"), /arrow keys.*double-click/i);
  assert.match(corner.getAttribute("title"), /double-click to reset/i);
  assert.equal(corner.dispatch("pointerdown", { pointerId: 1, pointerType: "touch", button: 0 }).defaultPrevented, undefined);
  assert.equal(corner.hasPointerCapture(1), false);
  desktop.$("changes-refresh").focus();
  desktop.key("Tab");
  assert.equal(desktop.document.activeElement, corner);
  desktop.resize(true);
  assert.equal(desktop.document.activeElement, desktop.$("changes-close"));
  assert.equal(corner.hidden, true);
  assert.deepEqual(panelSize(desktop), [undefined, undefined]);
  for (const options of [{ phone: true }, { phone: true, finePointer: true }, { finePointer: false }]) {
    const h = await opened({ ...options, storage });
    for (const [edge] of handles) {
      const handle = grip(h, edge);
      assert.equal(handle.hidden, true);
      assert.equal(handle.dispatch("pointerdown", { pointerId: 1, pointerType: "mouse", button: 0 }).defaultPrevented, undefined);
      assert.equal(handle.hasPointerCapture(1), false);
    }
    assert.deepEqual(panelSize(h), [undefined, undefined]);
  }
});

test("Changes resizing: a captured corner drag changes width and height live", async () => {
  const storage = new Map(), h = await opened({ storage });
  const send = startChangesDrag(h);
  assert.deepEqual(panelSize(h), [undefined, undefined]);
  assert.equal(send("pointermove", -50, -40).defaultPrevented, true);
  assert.deepEqual(panelSize(h), ["980px", "680px"]);
  assert.equal(storage.has(changesSizeKey), false, "live movement does not repeatedly write to storage");
  send("pointerup", -60, -50);
  assert.deepEqual(panelSize(h), ["960px", "660px"]);
  assert.equal(grip(h).hasPointerCapture(7), false);
  startChangesDrag(h)("pointerup", 1200, 820);
  assert.deepEqual(panelSize(h), ["1392px", "952px"], "dragging out cannot overrun the viewport");
});

test("Changes resizing: inward drags stop at the minimum size", async () => {
  const h = await opened();
  const send = startChangesDrag(h);
  send("pointermove", -1200, -820);
  assert.deepEqual(panelSize(h), ["360px", "320px"]);
  send("pointerup", -1200, -820);
  assert.deepEqual(panelSize(h), ["360px", "320px"]);
});

test("Changes resizing: dimensions restore after reopening and double-click resets them", async () => {
  const storage = new Map(), h = await opened({ storage });
  startChangesDrag(h)("pointerup", -90, -60);
  assert.deepEqual(JSON.parse(storage.get(changesSizeKey)), { width: 900, height: 640 });
  h.click("changes-close");
  h.flushHistory();
  h.click("changesbtn");
  assert.deepEqual(panelSize(h), ["900px", "640px"]);
  const reloaded = await opened({ storage });
  assert.deepEqual(panelSize(reloaded), ["900px", "640px"]);
  assert.equal(grip(reloaded).dispatch("dblclick", { detail: 2 }).defaultPrevented, true);
  assert.deepEqual(panelSize(reloaded), [undefined, undefined]);
  assert.equal(storage.has(changesSizeKey), false);
});

test("Changes resizing: releasing over the scrim does not close the dialog", async () => {
  const h = await opened();
  await settle();
  const send = startChangesDrag(h), scrim = h.$("changes-scrim");
  send("pointermove", -70, -80, scrim);
  const release = send("pointerup", -70, -80, scrim);
  assert.equal(release.target, grip(h), "capture retargets an outside release to the grip");
  release.target.dispatch("click", { detail: 1 });
  assert.deepEqual(panelSize(h), ["940px", "600px"]);
  assert.equal(h.$("changes").hidden, false);
  for (const id of ["changes-list-scroll", "changes-detail-scroll"]) {
    assert.equal(h.$(id).dispatch("wheel").defaultPrevented, undefined);
  }
  await copyRef(h, h.$("changes-root"));
  assert.deepEqual(h.copied, ["sample repo"]);
  scrim.dispatch("click", { detail: 1 });
  assert.equal(h.$("changes").hidden, true, "an ordinary scrim click still dismisses the dialog");
});

test("Changes resizing: saved dimensions clamp to the visual viewport before and after resize", async () => {
  const saved = JSON.stringify({ width: 1400, height: 1000 }), storage = new Map([[changesSizeKey, saved]]);
  const h = await opened({ storage, visualViewport: { width: 1000, height: 620, offsetLeft: 200, offsetTop: 130 } });
  const { visualViewport } = h.window, { style } = h.$("changes");
  assert.deepEqual(panelSize(h), ["952px", "572px"]);
  assert.equal(style["--changes-viewport-left"], "200px");
  assert.equal(style["--changes-viewport-top"], "130px");
  Object.assign(visualViewport, { width: 800, height: 440 });
  h.window.dispatch("resize");
  assert.deepEqual(panelSize(h), ["752px", "392px"]);
  Object.assign(visualViewport, { width: 300, height: 280 });
  visualViewport.dispatch("resize");
  assert.deepEqual(panelSize(h), ["252px", "232px"], "available space takes priority over the minimum size");
  visualViewport.offsetLeft = 230;
  visualViewport.dispatch("scroll");
  assert.equal(style["--changes-viewport-left"], "230px");
  assert.equal(storage.get(changesSizeKey), saved);
});

test("Changes resizing: edge drags affect one axis and keyboard resizing respects Shift and Escape", async () => {
  const h = await opened();
  const right = startChangesDrag(h, "right");
  right("pointermove", -50, -100);
  right("pointercancel", -50, -100);
  assert.equal(grip(h, "right").hasPointerCapture(7), false);
  assert.deepEqual(panelSize(h), ["980px", "760px"]);
  startChangesDrag(h, "bottom")("pointerup", -100, -50);
  assert.deepEqual(panelSize(h), ["980px", "660px"]);
  assert.equal(h.document.activeElement, grip(h));
  assert.equal(h.key("ArrowLeft").defaultPrevented, true);
  assert.equal(h.key("ArrowUp", { shiftKey: true }).defaultPrevented, true);
  assert.deepEqual(panelSize(h), ["970px", "620px"]);
  grip(h).dispatch("click", { detail: 0 }); // Native keyboard activation of the reset button.
  assert.deepEqual(panelSize(h), [undefined, undefined]);
  startChangesDrag(h);
  assert.equal(h.key("Escape").defaultPrevented, true);
  assert.equal(h.$("changes").hidden, true);
  assert.equal(grip(h).hasPointerCapture(7), false);
});

const changesPositionKey = "serve.changesPosition";
const changesHeading = (h) => h.$("changes-title").parentNode;
const changesHeader = (h) => changesHeading(h).parentNode;
const panelOffset = (h) => h.$("changes-panel").style["--changes-position"];
function changesMovePointer(target) {
  return (type, dx = 0, dy = 0, hit = target, fields) => hit.dispatch(type, {
    pointerId: 7, pointerType: "mouse", button: 0, isPrimary: true, clientX: 720 + dx, clientY: 150 + dy, ...fields,
  });
}
function startChangesMove(h, target = changesHeading(h)) {
  const send = changesMovePointer(target);
  assert.equal(send("pointerdown").defaultPrevented, undefined);
  assert.equal(changesHeader(h).hasPointerCapture(7), false);
  return send;
}

for (const [surface, targets] of [
  ["the title text", (h) => [h.$("changes-title"), h.$("changes-title").children[0]]],
  ["the subtitle/origin text", (h) => [h.$("changes-origin-label").parentNode, h.$("changes-origin-label")]],
  ["blank header padding", (h) => [changesHeader(h)]],
]) {
  test(`Changes moving: dragging ${surface} moves the dialog and double-clicking recenters`, async () => {
    const storage = new Map(), h = await opened({ storage });
    await settle();
    for (const target of targets(h)) {
      const click = startChangesMove(h, target);
      assert.equal(click("pointermove", 3).defaultPrevented, undefined);
      assert.equal(click("mousemove", 3).defaultPrevented, undefined);
      assert.equal(panelOffset(h), undefined);
      assert.equal(changesHeader(h).hasPointerCapture(7), false);
      assert.equal(click("pointerup", 3).defaultPrevented, undefined);
      assert.equal(storage.has(changesPositionKey), false);

      const drag = startChangesMove(h, target);
      assert.equal(drag("pointermove", 4).defaultPrevented, true);
      assert.equal(panelOffset(h), "4px 0px");
      assert.equal(changesHeader(h).hasPointerCapture(7), true);
      assert.equal(drag("mousemove", 4).defaultPrevented, true);
      drag("pointerup", 24, -12);
      assert.equal(panelOffset(h), "24px -12px");
      assert.equal(drag("mousemove", 24, -12).defaultPrevented, undefined);
      assert.deepEqual(JSON.parse(storage.get(changesPositionKey)), { x: 24, y: -12 });

      assert.equal(target.dispatch("dblclick", { detail: 2 }).defaultPrevented, true);
      assert.equal(panelOffset(h), undefined);
      assert.equal(storage.has(changesPositionKey), false);
    }
  });
}

test("Changes moving: the header drags live and a release over the scrim does not dismiss", async () => {
  const storage = new Map(), h = await opened({ storage });
  const send = startChangesMove(h), scrim = h.$("changes-scrim");
  assert.equal(send("pointermove", 60, -40, scrim).defaultPrevented, true);
  assert.equal(panelOffset(h), "60px -40px");
  assert.equal(storage.has(changesPositionKey), false, "live movement does not write to storage");
  const release = send("pointerup", 70, -50, scrim);
  assert.equal(release.target, changesHeader(h));
  assert.equal(changesHeader(h).hasPointerCapture(7), false);
  release.target.dispatch("click", { detail: 1 });
  assert.equal(h.$("changes").hidden, false);
  assert.deepEqual(JSON.parse(storage.get(changesPositionKey)), { x: 70, y: -50 });
  scrim.dispatch("click", { detail: 1 });
  assert.equal(h.$("changes").hidden, true, "an ordinary scrim click still dismisses the dialog");
});

test("Changes moving: transferring implicit pen capture to the header keeps the drag active", async () => {
  const storage = new Map(), h = await opened({ storage });
  const head = changesHeader(h), title = h.$("changes-title"), send = changesMovePointer(title);
  const pen = { pointerType: "pen" };
  title.setPointerCapture(7); // The browser implicitly captures a direct-manipulation pointer on press.
  send("pointerdown", 0, 0, title, pen);
  send("pointermove", 10, 5, title, pen);
  title.dispatch("lostpointercapture", { pointerId: 7, ...pen });
  assert.equal(head.hasPointerCapture(7), true);
  send("pointermove", 20, 10, h.$("changes-scrim"), pen);
  assert.equal(panelOffset(h), "20px 10px");
  head.releasePointerCapture(7);
  assert.deepEqual(JSON.parse(storage.get(changesPositionKey)), { x: 20, y: 10 });
  assert.equal(send("mousemove", 20, 10).defaultPrevented, undefined);
});

test("Changes moving: controls and selectable text keep their pointer and keyboard behavior", async () => {
  const linked = scope("linked", "linked worktree");
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) =>
    path === scopesPath() ? reply(catalog(mainScope, linked)) : undefined });
  await h.info(commitsEnabled);
  await settle();
  const refresh = h.$("changes-refresh"), close = h.$("changes-close"), before = h.calls.length;
  const controls = [refresh.children[0], close, h.$("changes-mode-committed"), h.$("changes-scope-name")];
  for (const control of controls) {
    const drag = startChangesMove(h);
    drag("pointermove", 15, 10, control);
    const release = drag("pointerup", 15, 10, control);
    assert.equal(release.target, changesHeader(h));
    release.target.dispatch("click", { detail: 1 });
  }
  assert.equal(h.calls.length, before);
  assert.equal(h.$("changes").hidden, false);
  assert.equal(h.$("changes-mode-working").getAttribute("aria-pressed"), "true");
  assert.equal(h.$("changes-scope").getAttribute("aria-expanded"), "false");
  const link = changesHeading(h).appendChild(h.document.createElement("a"));
  const focusable = changesHeading(h).appendChild(h.document.createElement("span"));
  focusable.tabIndex = -1;
  const focusableChild = focusable.appendChild(h.document.createElement("span"));
  const editable = changesHeading(h).appendChild(h.document.createElement("div"));
  editable.setAttribute("contenteditable", "true");
  editable.append("Editable header text");
  const bodyText = h.$("changes-directory-path"), gripTargets = [grip(h, "right"), grip(h, "bottom")];
  for (const target of [...controls, h.$("changes-root"), link, focusableChild, editable.children[0], bodyText]) {
    const send = changesMovePointer(target);
    assert.equal(send("pointerdown").defaultPrevented, undefined);
    assert.equal(send("pointermove", 15, 10).defaultPrevented, undefined);
    assert.equal(send("pointerup", 15, 10).defaultPrevented, undefined);
    assert.equal(changesHeader(h).hasPointerCapture(7), false);
    assert.equal(target.dispatch("dblclick", { detail: 2 }).defaultPrevented, undefined);
  }
  for (const target of gripTargets) assert.equal(target.dispatch("dblclick", { detail: 2 }).defaultPrevented, undefined);
  assert.equal(panelOffset(h), "60px 40px");
  refresh.focus();
  assert.equal(h.key("Tab").defaultPrevented, true);
  assert.equal(h.document.activeElement, grip(h));
  h.key("Tab");
  assert.equal(h.document.activeElement, close);
  assert.equal(h.key(" ").defaultPrevented, undefined);
  refresh.focus();
  assert.equal(h.key("Enter").defaultPrevented, undefined);
  refresh.dispatch("click", { detail: 0 });
  assert.equal(h.calls.at(-1).path, scopedListPath(mainScope));
});

test("Changes moving: Refresh, Back, mode tabs, scope picker, and Close activate without moving", async () => {
  const saved = JSON.stringify({ x: 36, y: 22 });
  const storage = new Map([[changesSizeKey, JSON.stringify({ width: 500, height: 640 })], [changesPositionKey, saved]]);
  const linked = scope("linked", "linked worktree"), item = file("one", "changed.txt");
  const list = scopedManifest(mainScope, [item]);
  const h = await opened({ storage, list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(catalog(mainScope, linked));
    if (path === detailPath(list, item)) return reply(diff(list, item));
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [headCommit]));
  } }, commitsEnabled);
  await settle();
  const unchanged = () => {
    assert.equal(panelOffset(h), "36px 22px");
    assert.equal(storage.get(changesPositionKey), saved);
  };
  const click = (target) => {
    assert.equal(target.closest("[hidden]"), null);
    const send = changesMovePointer(target);
    assert.equal(send("pointerdown").defaultPrevented, undefined);
    assert.equal(send("pointermove", 8, 6).defaultPrevented, undefined);
    const release = send("pointerup", 8, 6);
    assert.equal(release.target, target);
    assert.equal(release.defaultPrevented, undefined);
    unchanged();
    target.dispatch("click", { detail: 1 });
  };

  click(h.$("changes-refresh").children[0]);
  assert.equal(h.calls.at(-1).path, scopedListPath(mainScope));
  await settle();
  h.rows()[0].dispatch("click");
  assert.equal(h.$("changes-listpane").hidden, true);
  click(h.$("changes-back").children[0]);
  assert.equal(h.$("changes-listpane").hidden, false);
  h.flushHistory();

  const picker = h.$("changes-scope"), pickerName = h.$("changes-scope-name");
  click(pickerName);
  assert.equal(picker.getAttribute("aria-expanded"), "true");
  click(pickerName);
  assert.equal(picker.getAttribute("aria-expanded"), "false");
  picker.focus();
  assert.equal(h.key("ArrowDown").defaultPrevented, true);
  assert.equal(picker.getAttribute("aria-expanded"), "true");

  const committed = h.$("changes-mode-committed"), working = h.$("changes-mode-working");
  click(committed);
  assert.equal(h.calls.at(-1).path, commitsPath(mainScope));
  assert.equal(committed.getAttribute("aria-pressed"), "true");
  await settle();
  working.focus();
  assert.equal(h.key("Enter").defaultPrevented, undefined);
  working.dispatch("click", { detail: 0 }); // Native keyboard activation.
  assert.equal(working.getAttribute("aria-pressed"), "true");
  await settle();

  startChangesDrag(h, "right")("pointerup", 10, 0);
  assert.deepEqual(panelSize(h), ["520px", "640px"]);
  unchanged();
  click(h.$("changes-close").children[0]);
  assert.equal(h.$("changes").hidden, true);
  assert.equal(storage.get(changesPositionKey), saved);
});

test("Changes moving: saved position restores independently of size and double-click recenters", async () => {
  const size = JSON.stringify({ width: 820, height: 640 });
  const storage = new Map([[changesSizeKey, size]]), h = await opened({ storage });
  const drag = startChangesMove(h);
  drag("pointermove", -80, 55);
  drag("pointerup", -80, 55);
  h.click("changes-close");
  h.flushHistory();
  h.click("changesbtn");
  assert.equal(panelOffset(h), "-80px 55px");
  const reloaded = await opened({ storage });
  assert.equal(panelOffset(reloaded), "-80px 55px");
  assert.equal(changesHeader(reloaded).dispatch("dblclick", { detail: 2 }).defaultPrevented, true);
  assert.equal(panelOffset(reloaded), undefined);
  assert.deepEqual(panelSize(reloaded), ["820px", "640px"]);
  assert.equal(storage.get(changesSizeKey), size);
  assert.equal(storage.has(changesPositionKey), false);
});

test("Changes moving: restored and dragged positions clamp through viewport and panel resizing", async () => {
  const saved = JSON.stringify({ x: 2000, y: -2000 });
  const storage = new Map([[changesSizeKey, JSON.stringify({ width: 820, height: 600 })], [changesPositionKey, saved]]);
  const h = await opened({ storage, visualViewport: { width: 1440, height: 1000, offsetLeft: 140, offsetTop: 60 } });
  assert.equal(panelOffset(h), "310px -200px");
  assert.equal(storage.get(changesPositionKey), saved);
  const send = startChangesMove(h);
  send("pointermove", -40, 30);
  assert.equal(panelOffset(h), "270px -170px", "movement starts at the displayed position, not the stored preference");
  send("pointerup", 2000, -2000);
  assert.equal(panelOffset(h), "310px -200px");

  const { visualViewport } = h.window;
  Object.assign(visualViewport, { width: 1000, height: 700 });
  h.window.dispatch("resize");
  assert.equal(panelOffset(h), "90px -50px");
  startChangesDrag(h, "right")("pointerup", 40, 0);
  assert.deepEqual(panelSize(h), ["900px", "600px"]);
  assert.equal(panelOffset(h), "50px -50px");
  Object.assign(visualViewport, { width: 960, height: 640 });
  visualViewport.dispatch("resize");
  assert.equal(panelOffset(h), "30px -24px");
  assert.deepEqual(JSON.parse(storage.get(changesPositionKey)), { x: 310, y: -200 });
});

test("Changes moving: narrow or coarse layouts do not attach drag handlers or apply offsets", async () => {
  const storage = new Map([[changesPositionKey, JSON.stringify({ x: 40, y: 35 })]]);
  const desktop = await opened({ storage });
  assert.equal(panelOffset(desktop), "40px 35px");
  assert.equal(typeof changesHeader(desktop).onpointerdown, "function");
  desktop.resize(true);
  const unaffected = (h) => {
    assert.ok(!changesHeader(h).onpointerdown && !changesHeader(h).ondblclick);
    const send = changesMovePointer(h.$("changes-title"));
    assert.equal(send("pointerdown").defaultPrevented, undefined);
    assert.equal(send("pointermove", 40, 30).defaultPrevented, undefined);
    assert.equal(send("pointerup", 40, 30).defaultPrevented, undefined);
    assert.equal(panelOffset(h), undefined);
  };
  unaffected(desktop);
  desktop.resize(false);
  assert.equal(panelOffset(desktop), "40px 35px");
  assert.equal(typeof changesHeader(desktop).onpointerdown, "function");
  for (const options of [{ phone: true }, { phone: true, finePointer: true }, { finePointer: false }]) {
    unaffected(await opened({ ...options, storage }));
  }
  const title = desktop.$("changes-title"), touch = changesMovePointer(title);
  for (const [type, x] of [["pointerdown", 0], ["pointermove", 40], ["pointerup", 40]]) {
    assert.equal(touch(type, x, 0, title, { pointerType: "touch" }).defaultPrevented, undefined);
  }
  assert.equal(panelOffset(desktop), "40px 35px");
});

test("Changes moving: cancelling or closing a drag releases pointer capture", async () => {
  const storage = new Map(), h = await opened({ storage });
  const header = changesHeader(h), send = startChangesMove(h);
  send("pointermove", 40, 20);
  h.window.dispatch("blur");
  assert.equal(header.hasPointerCapture(7), false);
  send("pointerup", 90, 80);
  assert.equal(panelOffset(h), "40px 20px");
  const next = startChangesMove(h);
  next("pointermove", -10, -10);
  next("pointercancel", 90, 80);
  assert.equal(header.hasPointerCapture(7), false);
  assert.deepEqual(JSON.parse(storage.get(changesPositionKey)), { x: 30, y: 10 });
  const pending = startChangesMove(h), scrim = h.$("changes-scrim");
  assert.equal(pending("pointerup", 2, 0, scrim).defaultPrevented, undefined);
  assert.equal(panelOffset(h), "30px 10px");
  startChangesMove(h)("pointermove", 5);
  assert.equal(header.hasPointerCapture(7), true);
  assert.equal(h.key("Escape").defaultPrevented, true);
  assert.equal(h.$("changes").hidden, true);
  assert.equal(header.hasPointerCapture(7), false);
  assert.equal(h.document.activeElement, h.$("changesbtn"));
});

test("worktree search: ranks fuzzy labels, paths and the current marker without changing scope", async () => {
  const fuzzy = { ...scope("fuzzy", "FeatureLong-UserProfile-Identity"), updated_at: 8 };
  const prefixZ = { ...scope("prefix-z", "Fui-z"), updated_at: 7 };
  const prefixA = { ...scope("prefix-a", "fui-a"), updated_at: 5 };
  const inArchive = { ...scope("archive", fuzzy.label + "-archive"), path: "/archive/FUI/" + fuzzy.label + "-archive", updated_at: 6 };
  const accented = { ...scope("accented", "éclat"), updated_at: 4 };
  const branchOnly = { ...scope("branch-only", "wt-clean"), branch: "topic/zz-branch-only", updated_at: 3 };
  const eleven = { ...scope("eleven", "wt-eleven"), branch: "feat/11-release", updated_at: 2 };
  const scattered = { ...scope("scattered", "wt-scattered"), branch: "feat/1-x-1", updated_at: 1 };
  const all = [{ ...mainScope, updated_at: 9 }, fuzzy, prefixZ, inArchive, prefixA, accented, branchOnly, eleven, scattered];
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) =>
    path === scopesPath() ? reply(catalog(...all)) : undefined });
  await settle();
  const before = h.calls.length, picker = h.$("changes-scope");
  h.click("changes-scope");
  const search = h.$("changes-scope-search"), options = h.$("changes-scope-options"), empty = h.$("changes-scope-empty");
  assert.ok(search, "the picker exposes a search input");
  assert.equal(search.getAttribute("aria-label"), "Search branches or worktrees");
  assert.ok(search.getAttribute("placeholder"));
  assert.equal(options.getAttribute("role"), "listbox");
  assert.equal(options.contains(search), false);
  assert.ok(search.parentNode.children.indexOf(search) < search.parentNode.children.indexOf(options));
  assert.equal(options.contains(empty), false);
  assert.equal(h.document.activeElement, search);
  const ids = () => h.scopeOptions().map((option) => option.value);
  const type = (value) => { search.value = value; search.dispatch("input"); };
  assert.deepEqual(ids(), all.map((item) => item.id));
  type("fUi");
  assert.deepEqual(ids(), [prefixZ.id, prefixA.id, inArchive.id], "contiguous prefix hits keep catalog order and exclude scattered-character matches");
  type("/ArCh");
  assert.deepEqual(ids(), [inArchive.id]);
  type("zz-branch");
  assert.deepEqual(ids(), [branchOnly.id], "the picker searches branch names too");
  assert.equal(h.scopeOptions()[0].children[1].textContent, "topic/zz-branch-only");
  type("11");
  assert.deepEqual(ids(), [eleven.id], "a contiguous hit excludes branches with only scattered 1 characters");
  type("CuR");
  assert.deepEqual(ids(), [mainScope.id]);
  type("Eclat");
  assert.deepEqual(ids(), []);
  assert.equal(empty.closest("[hidden]"), null);
  assert.equal(empty.textContent, "No matching branches or worktrees");
  h.key("ArrowDown");
  h.key("Enter");
  assert.equal(h.document.activeElement, search, "there is no selectable option for a miss");
  type(" \t ");
  assert.deepEqual(ids(), all.map((item) => item.id));
  assert.equal(empty.textContent, "");
  assert.equal(picker.value, mainScope.id);
  assert.equal(h.$("changes-scope-name").textContent, mainScope.label + " (current)");
  assert.equal(h.$("changes-directory").title, mainScope.path);
  assert.equal(h.calls.length, before, "typing and navigating matches never send a request");
});

test("worktree search: keyboard selects only visible options and resets on selection, Escape and Tab", async () => {
  const storage = new Map(), first = { ...scope("first", "feature-z"), updated_at: 2 };
  const last = { ...scope("last", "feature-a"), updated_at: 0 };
  const other = { ...scope("other", "unrelated"), updated_at: 1 };
  const files = [file("one", "changed.txt")];
  const h = await opened({ storage, list: scopedManifest(mainScope, files), respond: ({ path }) => {
    if (path === scopesPath()) return reply(catalog(mainScope, first, other, last));
    if (path === scopedListPath(first)) return reply(scopedManifest(first, files));
  } });
  await settle();
  const before = h.calls.length, picker = h.$("changes-scope"), search = h.$("changes-scope-search");
  assert.ok(search, "the picker exposes a search input");
  const popup = h.$("changes-scope-popup");
  picker.focus();
  assert.equal(h.key("ArrowDown").defaultPrevented, true);
  assert.equal(h.document.activeElement, search);
  const type = (value) => { search.value = value; search.dispatch("input"); };
  type("feat");
  const [firstOption, lastOption] = h.scopeOptions();
  assert.deepEqual(h.scopeOptions().map((option) => option.value), [first.id, last.id]);
  for (const modifier of [{ metaKey: true }, { ctrlKey: true }]) {
    assert.equal(h.key("i", modifier).defaultPrevented, undefined);
  }
  h.key("ArrowDown", { isComposing: true });
  assert.equal(h.document.activeElement, search);
  for (const [key, target] of [["ArrowUp", lastOption], ["ArrowDown", lastOption], ["Home", firstOption],
    ["ArrowUp", firstOption], ["ArrowDown", lastOption], ["End", lastOption]]) {
    assert.equal(h.key(key).defaultPrevented, true);
    assert.equal(h.document.activeElement, target);
  }
  search.focus();
  h.key("ArrowDown");
  assert.equal(h.document.activeElement, firstOption);
  assert.equal(h.key("Enter", { isComposing: true }).defaultPrevented, true);
  assert.equal(popup.hidden, false);
  assert.equal(storage.has(changesScopeKey()), false);
  assert.equal(h.calls.length, before);
  assert.equal(h.key("Enter").defaultPrevented, undefined);
  firstOption.dispatch("click"); // Native button activation from Enter.
  await settle();
  assert.equal(popup.hidden, true);
  assert.equal(search.value, "");
  assert.equal(picker.value, first.id);
  assert.equal(storage.get(changesScopeKey()), JSON.stringify(first.id));
  assert.deepEqual(h.calls.slice(before).map((call) => call.path), [scopedListPath(first)]);

  h.key("ArrowDown");
  assert.equal(search.value, "");
  assert.deepEqual(h.scopeOptions().map((option) => option.value), [first.id, mainScope.id, other.id, last.id]);
  type("unrelated");
  assert.equal(h.key("Escape").defaultPrevented, true);
  assert.equal(h.document.activeElement, picker);
  assert.equal(popup.hidden, true);
  assert.equal(search.value, "");
  h.key("ArrowDown");
  type("unrelated");
  assert.equal(h.key("Tab").defaultPrevented, true);
  assert.equal(h.document.activeElement, h.rows()[0]);
  assert.equal(popup.hidden, true);
  assert.equal(search.value, "");
  assert.equal(h.calls.length, before + 1);
});

test("worktree search: stays usable through a phone keyboard resize and resets on session switch", async () => {
  const linked = scope("linked", "feature-notes"), nextId = "other-session";
  const h = await opened({ phone: true, visualViewport: { height: 790, width: 390 }, list: scopedManifest(mainScope),
    respond: ({ path }) => path === scopesPath() || path === scopesPath(nextId) ? reply(catalog(mainScope, linked)) : undefined });
  await settle();
  const search = h.$("changes-scope-search");
  assert.ok(search, "the picker exposes a search input");
  const picker = h.$("changes-scope"), popup = h.$("changes-scope-popup"), panel = h.$("changes-panel");
  assert.match(html, /#changes-scope-popup\s*\{[^}]*overflow-y:auto;\s*overscroll-behavior:contain;/);
  panel.bounds = { top: 0, bottom: 300 };
  h.$("changes-scope-control").bounds = { top: 82, bottom: 126 };
  popup.offsetHeight = 106;
  picker.focus();
  picker.dispatch("click", { detail: 1 });
  assert.equal(h.document.activeElement, picker, "opening by touch does not summon the soft keyboard until the input is tapped");
  assert.equal(popup.className, "");
  search.focus();
  search.value = "feat";
  search.dispatch("input");
  assert.deepEqual(h.scopeOptions().map((option) => option.value), [linked.id]);
  h.window.visualViewport.height = h.window.innerHeight = panel.bounds.bottom = 140;
  h.window.visualViewport.dispatch("resize");
  assert.match(popup.className, /\babove\b/);
  assert.equal(popup.style["--scope-room"], "74px", "the field and results share a scroll container even when they cannot fit together");
  h.window.dispatch("resize");
  assert.equal(popup.hidden, false);
  assert.equal(h.document.activeElement, search);
  assert.equal(search.value, "feat");
  h.context.switchSession(nextId, false);
  assert.equal(h.$("changes").hidden, true);
  assert.equal(popup.hidden, true);
  assert.equal(search.value, "");
  h.flushHistory();
  h.click("changesbtn");
  await settle();
  picker.focus();
  h.key("ArrowDown");
  assert.deepEqual(h.scopeOptions().map((option) => option.value), [mainScope.id, linked.id]);
  assert.equal(h.document.activeElement, search);
  h.window.innerWidth = 410;
  h.window.dispatch("resize");
  assert.equal(popup.hidden, true, "a layout width change still dismisses the popup");
});

test("picker context menu: current and linked worktrees copy name and full branch separately without selecting", async () => {
  const current = { ...mainScope, branch: "wangwenchao.129/fix/" + "long-current-".repeat(30) + "α" };
  const linked = { ...scope("linked", "worktree-".repeat(30) + "<é>"), branch: "topic/" + "long-".repeat(30) + "<end>" };
  const h = await opened({ list: scopedManifest(current), respond: ({ path }) => {
    if (path === scopesPath()) return reply(catalog(current, linked));
    if (path === scopedListPath(linked)) return reply(scopedManifest(linked));
  } });
  await settle();
  const before = h.calls.length, picks = [], pick = h.context.pickChangesScope;
  h.context.pickChangesScope = (view, scope) => { picks.push(scope.id); return pick(view, scope); };
  h.click("changes-scope");
  const search = h.$("changes-scope-search");
  search.value = "long";
  search.dispatch("input");
  const options = h.scopeOptions(), ids = options.map(({ value }) => value), status = h.$("changes-copy-status");
  const menu = h.$("changes-copy-menu"), copyName = h.$("changes-copy-ref"), copyBranch = h.$("changes-copy-branch");
  assert.equal(menu.getAttribute("role"), "menu");
  for (const [index, scope] of [current, linked].entries()) {
    const option = options.find(({ value }) => value === scope.id);
    assert.equal(option.tagName, "button", "picker rows retain their single switch button layout");
    assert.equal(option.parentNode, h.$("changes-scope-options"));
    assert.equal(openRefMenu(h, option.children[1]), copyName, "right-clicking branch text targets its worktree row");
    assert.equal(copyName.hidden, false);
    assert.equal(copyBranch.hidden, false);
    assert.equal(copyName.textContent, "Copy name");
    assert.equal(copyBranch.textContent, "Copy branch");
    assert.equal(copyBranch.getAttribute("role"), "menuitem");
    assert.equal(copyBranch.getAttribute("aria-label"), "Copy branch: " + scope.branch);
    assert.equal(copyBranch.title, copyBranch.getAttribute("aria-label"));
    copyName.dispatch("click");
    await settle();
    assert.equal(h.copied[index * 2], scope.label);
    assert.equal(menu.hidden, true);
    assert.equal(h.document.activeElement, option);
    assert.equal(h.key("ContextMenu").defaultPrevented, true);
    assert.equal(menu.hidden, false);
    assert.equal(h.key("ArrowDown").defaultPrevented, true);
    assert.equal(h.document.activeElement, copyBranch);
    assert.equal(h.key("ArrowUp").defaultPrevented, true);
    assert.equal(h.document.activeElement, copyName);
    assert.equal(h.key("End").defaultPrevented, true);
    assert.equal(h.document.activeElement, copyBranch);
    assert.equal(h.key("Enter").defaultPrevented, undefined);
    copyBranch.dispatch("click"); // Native menu button activation from Enter.
    await settle();
    assert.equal(h.copied[index * 2 + 1], scope.branch);
    assert.equal(menu.hidden, true);
    assert.equal(h.document.activeElement, option);
    assert.equal(status.getAttribute("role"), "status");
    assert.equal(status.textContent, "Copied");
    assert.equal(status.className.split(/\s+/).includes("error"), false);
    assert.equal(h.$("changes-scope-popup").hidden, false);
    assert.equal(h.$("changes-scope").getAttribute("aria-expanded"), "true");
    assert.equal(h.$("changes-scope").value, current.id);
    assert.equal(search.value, "long");
    assert.deepEqual(h.scopeOptions().map(({ value }) => value), ids);
    assert.equal(h.calls.length, before);
    assert.deepEqual(picks, []);
  }
  assert.equal(h.timers.size, 1);
  const [{ fn, delay }] = h.timers.values();
  assert.ok(delay > 0 && delay <= 3000);
  fn();
  assert.equal(status.textContent, "");
  options.find(({ value }) => value === linked.id).firstElementChild.dispatch("click");
  await settle();
  assert.deepEqual(picks, [linked.id], "clicking the row's name still selects its worktree");
  assert.equal(h.$("changes-scope-popup").hidden, true);
  assert.equal(h.$("changes-scope").value, linked.id);
  assert.equal(h.calls.at(-1).path, scopedListPath(linked));
});

test("picker context menu: a branch without a worktree offers Copy branch without switching", async () => {
  const branch = "topic/α+%&<tag>/" + "long-".repeat(30);
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => path === scopesPath()
    ? reply({ ...catalog(mainScope), branches: [{ name: branch, worktree: null, current: false }] }) : undefined });
  await settle();
  const before = h.calls.length;
  h.context.pickChangesScope = () => assert.fail("copying must not invoke the branch switch action");
  h.click("changes-scope");
  const option = h.scopeOptions().find(({ value }) => value === "branch:" + branch), copy = h.$("changes-copy-branch");
  assert.equal(openRefMenu(h, option.firstElementChild), copy);
  assert.equal(h.$("changes-copy-ref").hidden, true, "Copy name is omitted when it would duplicate the branch");
  assert.equal(copy.hidden, false);
  assert.equal(copy.getAttribute("aria-label"), "Copy branch: " + branch);
  assert.equal(h.key(" ").defaultPrevented, undefined);
  copy.dispatch("click"); // Native menu button activation from Space.
  await settle();
  assert.deepEqual(h.copied, [branch]);
  assert.equal(h.$("changes-copy-menu").hidden, true);
  assert.equal(h.document.activeElement, option);
  assert.equal(h.$("changes-copy-status").textContent, "Copied");
  assert.equal(h.$("changes-scope-popup").hidden, false);
  assert.equal(h.$("changes-scope").value, mainScope.id);
  assert.equal(h.calls.length, before);
});

test("picker context menu: Copy branch reports clipboard failure and permits a successful fallback retry", async () => {
  const linked = { ...scope("linked", "worktree/<é>"), branch: "topic/α+%" };
  const attempts = [], fallback = [];
  let supported = false;
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) =>
    path === scopesPath() ? reply(catalog(mainScope, linked)) : undefined,
    clipboard: { async writeText(text) { attempts.push(text); throw new Error("Permission denied"); } },
    execCopy: (command, area) => { fallback.push([command, area.value]); return supported; },
  });
  await settle();
  const before = h.calls.length;
  h.context.pickChangesScope = () => assert.fail("copying must not pick a worktree");
  h.click("changes-scope");
  const option = h.scopeOptions().find(({ value }) => value === linked.id), copy = h.$("changes-copy-branch"), status = h.$("changes-copy-status");
  openRefMenu(h, option.children[1]);
  copy.focus();
  copy.dispatch("click");
  await settle();
  const payload = linked.branch;
  assert.deepEqual(attempts, [payload]);
  assert.deepEqual(fallback, [["copy", payload]]);
  assert.equal(status.textContent, "Could not copy name to clipboard.");
  assert.match(status.className, /\berror\b/);
  assert.equal(h.$("changes-copy-menu").hidden, true);
  assert.equal(h.document.activeElement, option, "clipboard fallback preserves focus restored to the worktree row");
  assert.equal(h.$("changes-scope-popup").hidden, false);
  assert.equal(h.$("changes-scope").value, mainScope.id);
  assert.equal(h.calls.length, before);
  supported = true;
  openRefMenu(h, option.children[1]);
  copy.focus();
  copy.dispatch("click");
  await settle();
  assert.deepEqual(attempts, [payload, payload]);
  assert.deepEqual(fallback, [["copy", payload], ["copy", payload]]);
  assert.equal(status.textContent, "Copied");
  assert.equal(h.$("changes-copy-menu").hidden, true);
  assert.equal(status.className.split(/\s+/).includes("error"), false);
  assert.equal(h.$("changes-scope-popup").hidden, false);
  assert.equal(h.calls.length, before);
});

test("branch copy: worktree options and selected text copy exact names without picking a scope", async () => {
  const long = scope("linked-id", "feature/α-" + "long-".repeat(30) + "<end>");
  const other = scope("other-id", "another-worktree");
  const h = await opened({ respond: ({ path }) =>
    path === scopesPath() ? reply(catalog(mainScope, other, long)) : undefined });
  await settle();
  const before = h.calls.length, picker = h.$("changes-scope");
  assert.equal(picker.getAttribute("aria-haspopup"), "listbox", "options must be reachable by page events rather than a native select");
  assert.equal(h.$("changes-scope-name").textContent, mainScope.label + " (current)");
  await copyRef(h, h.$("changes-scope-name"), picker);
  h.click("changes-scope");
  assert.equal(picker.getAttribute("aria-expanded"), "true");
  const [current, middle, last] = h.scopeOptions();
  assert.deepEqual([current.textContent, middle.textContent, last.textContent], [mainScope.label + " (current)", other.label, long.label]);
  assert.equal(current.getAttribute("aria-selected"), "true");
  assert.equal(last.getAttribute("aria-selected"), "false");
  await copyRef(h, current);
  await copyRef(h, middle);
  await copyRef(h, last);
  assert.deepEqual(h.copied, [mainScope.label, mainScope.label, other.label, long.label]);
  assert.equal(picker.getAttribute("aria-expanded"), "true");
  assert.equal(picker.value, mainScope.id);
  assert.equal(h.calls.length, before, "copying must not fetch a new scope");
  current.dispatch("click");
  assert.equal(picker.getAttribute("aria-expanded"), "false");
  assert.equal(h.calls.length, before, "picking the already selected scope must not refetch it");
  const status = h.$("changes-copy-status");
  assert.equal(status.getAttribute("role"), "status");
  assert.equal(status.textContent, "Copied");
  assert.equal(h.timers.size, 1);
  const [{ fn, delay }] = h.timers.values();
  assert.ok(delay > 0 && delay <= 3000);
  fn();
  assert.equal(status.textContent, "");
});

test("branch copy: stacked menus dismiss independently and phone keyboard selection still refreshes the chosen scope", async () => {
  const linked = { ...scope("linked-id", "feature/notes"), branch: "topic/notes" };
  const files = [file("one", "changed.txt")];
  const h = await opened({ phone: true, list: scopedManifest(mainScope, files), respond: ({ path }) => {
    if (path === scopesPath()) return reply(catalog(mainScope, linked));
    if (path === scopedListPath(linked)) return reply(scopedManifest(linked, files));
  } });
  await settle();
  const picker = h.$("changes-scope"), popup = h.$("changes-scope-popup"), panel = h.$("changes-panel");
  Object.assign(panel, { bounds: { left: 8, top: 10, bottom: 310 }, clientWidth: 320, clientHeight: 300 });
  h.$("changes-scope-control").bounds = { top: 230, bottom: 278 };
  popup.offsetHeight = 132;
  picker.focus();
  assert.equal(h.key("ArrowDown").defaultPrevented, true);
  assert.match(popup.className, /\babove\b/);
  const [current, alternate] = h.scopeOptions();
  assert.equal(h.document.activeElement, h.$("changes-scope-search"));
  h.key("ArrowDown");
  assert.equal(h.document.activeElement, current);
  h.key("End");
  assert.equal(h.document.activeElement, alternate);
  const menu = h.$("changes-copy-menu");
  menu.offsetHeight = 88;
  openRefMenu(h, alternate, { clientX: 320, clientY: 304 });
  assert.equal(menu.style.left, "214px");
  assert.equal(menu.style.top, "206px", "placement clamps the entire two-action menu inside the panel");
  h.key("ArrowDown");
  assert.equal(h.document.activeElement, h.$("changes-copy-branch"));
  assert.equal(h.key("Escape").defaultPrevented, true);
  assert.equal(menu.hidden, true);
  assert.equal(popup.hidden, false);
  assert.equal(h.document.activeElement, alternate);
  openRefMenu(h, alternate);
  popup.dispatch("scroll");
  assert.equal(menu.hidden, true);
  assert.equal(popup.hidden, false);
  openRefMenu(h, alternate);
  h.click("changes-coverage");
  assert.equal(menu.hidden, true);
  assert.equal(popup.hidden, true);
  assert.equal(h.document.activeElement, picker);
  h.key("ArrowUp");
  h.key("ArrowUp");
  assert.equal(h.key("Tab").defaultPrevented, true);
  assert.equal(popup.hidden, true);
  assert.equal(h.document.activeElement, h.rows()[0]);
  picker.focus();
  h.key("ArrowDown");
  h.key("ArrowDown");
  h.key("ArrowDown");
  assert.equal(h.document.activeElement, alternate);
  assert.equal(h.key("Enter").defaultPrevented, undefined);
  alternate.dispatch("click"); // Native button activation from Enter.
  await settle();
  assert.equal(popup.hidden, true);
  assert.equal(picker.value, linked.id);
  assert.equal(h.$("changes").hidden, false);
  assert.equal(h.calls.at(-1).path, scopedListPath(linked));
  const before = h.calls.length;
  h.click("changes-refresh");
  await settle();
  assert.deepEqual(h.calls.slice(before).map((call) => call.path), [scopedListPath(linked), scopesPath()]);
});

test("branch copy: Committed copies its named branch separately from the worktree badge", async () => {
  const branch = "topic/推进-é";
  let detached = false;
  const h = await opened({ list: scopedManifest(mainScope, [], { root_label: "working-tree label" }), respond: ({ path }) =>
    path === commitsPath(mainScope) ? reply(commitHistory(mainScope, [headCommit], { branch: detached ? null : branch })) : undefined,
  }, commitsEnabled);
  await settle();
  await copyRef(h, h.$("changes-root"));
  await openCommitList(h);
  const name = h.$("changes-branch");
  await copyRef(h, h.$("changes-root"));
  await copyRef(h, name);
  assert.equal(h.key("F10", { shiftKey: true }).defaultPrevented, true);
  h.click("changes-copy-ref");
  await settle();
  assert.deepEqual(h.copied, ["working-tree label", mainScope.label, branch, branch]);
  const [id, , meta] = h.commitRows()[0].children;
  assert.equal(id.dispatch("contextmenu").defaultPrevented, undefined);
  assert.equal(meta.children[1].dispatch("contextmenu").defaultPrevented, undefined, "HEAD is a badge, not a branch name");
  detached = true;
  h.click("changes-refresh");
  await settle();
  assert.equal(name.textContent, "detached HEAD");
  assert.equal(name.dispatch("contextmenu").defaultPrevented, undefined);
  assert.equal(h.$("changes-copy-ref").hidden, true);
});

test("branch copy: scope notices copy each literal worktree label", async () => {
  const linked = scope("linked-id", "<feature> & notes", { files: 1 });
  let scopes = [mainScope, linked];
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === scopesPath()) return reply(catalog(...scopes));
    if (path === scopedListPath(linked)) return scopes.includes(linked) ? reply(scopedManifest(linked, [file("one", "changed.txt")]))
      : reply({ error: "unknown changes scope", code: "unknown_scope" }, 400);
  } });
  await settle();
  h.setScope(linked);
  await settle();
  assert.equal(h.$("changes-scope").value, linked.id);
  const labels = () => h.$("changes-scope-note").children.filter((node) => node.tagName === "span");
  scopes = [mainScope];
  h.click("changes-refresh");
  await settle();
  assert.deepEqual(labels().map((node) => node.textContent), [linked.label]);
  await copyRef(h, labels()[0]);
  assert.deepEqual(h.copied, [linked.label]);
});

test("branch copy: the selection fallback copies exact text and both failures report an error", async () => {
  const label = "worktree/é-<notes>", attempts = [];
  let supported = true;
  const h = await opened({ list: manifest([], { root_label: label }), clipboard: null, execCopy: (command, area) => {
    attempts.push([command, area.tagName, area.value, area.selectionStart, area.selectionEnd]);
    return supported;
  } });
  await settle();
  const root = h.$("changes-root"), status = h.$("changes-copy-status");
  await copyRef(h, root);
  assert.deepEqual(attempts, [["copy", "textarea", label, 0, label.length]]);
  assert.equal(status.textContent, "Copied");
  supported = false;
  const denied = [];
  h.context.navigator.clipboard = { async writeText(text) { denied.push(text); throw new Error("Permission denied"); } };
  await copyRef(h, root);
  assert.deepEqual(denied, [label]);
  assert.deepEqual(attempts.at(-1), attempts[0]);
  assert.equal(attempts.length, 2);
  assert.equal(h.document.body.children.some((node) => node.tagName === "textarea"), false);
  assert.equal(status.textContent, "Could not copy name to clipboard.");
  assert.match(status.className, /\berror\b/);
});

test("branch copy: a pending clipboard write cannot announce into a reopened viewer", async () => {
  const pending = deferred();
  const h = await opened({ clipboard: { writeText: () => pending.promise } });
  await settle();
  openRefMenu(h, h.$("changes-root")).dispatch("click");
  h.click("changes-close");
  h.flushHistory();
  h.click("changesbtn");
  await settle();
  pending.resolve();
  await settle();
  assert.equal(h.$("changes-copy-status").textContent, "");
  assert.equal(h.timers.size, 0);
});

test("the selected-session button requires the exact /info capability and stops drawer clicks", async () => {
  const h = harness({ sid: "" });
  assert.equal(h.$("changesbtn").hidden, true);
  await h.info();
  assert.equal(h.$("changesbtn").hidden, true);
  h.context.switchSession(defaultId, false);
  assert.equal(h.$("changesbtn").hidden, false);
  for (const capabilities of [{ changes: true }, { features: {} }, { features: { changes: false } }, { features: { changes: "true" } }]) {
    await h.info(capabilities);
    assert.equal(h.$("changesbtn").hidden, true);
  }
  await h.info();
  assert.equal(h.$("changesbtn").hidden, false);
  assert.equal(h.click("changesbtn").stopped, true);
  assert.equal(h.drawerOpens(), 0);
  assert.equal(h.$("changes").hidden, false);
  assert.equal(h.$("changesbtn").getAttribute("aria-expanded"), "true");
  assert.equal(h.document.activeElement, h.$("changes-close"));
  assert.equal(h.$("changes-list-status").textContent, "Loading changes…");
  h.context.switchSession("", false);
  assert.equal(h.$("changes").hidden, true);
  assert.equal(h.$("changesbtn").hidden, true);
  h.flushHistory();
});

test("a lazy session hides Changes until its first turn persists history", async () => {
  const h = harness();
  await h.info();
  assert.equal(h.$("changesbtn").hidden, false);
  h.context.pendingNew = defaultId;
  h.context.syncChangesSession();
  assert.equal(h.$("changesbtn").hidden, true);
  h.context.pendingNew = null;
  h.context.syncChangesSession();
  assert.equal(h.$("changesbtn").hidden, false);
  h.flushHistory();
});

for (const [modifier, key, flags] of [
  ["Ctrl", "i", { ctrlKey: true }],
  ["Cmd", "I", { metaKey: true }],
]) {
  test(`Changes shortcut: ${modifier}+I opens the dialog in capture`, async () => {
    const h = harness();
    await h.info();
    const target = h.$("questionbtn");
    target.focus();
    let reachedTarget = false;
    target.onkeydown = () => { reachedTarget = true; };
    const event = h.key(key, flags);
    assert.equal(event.defaultPrevented, true);
    assert.equal(reachedTarget, false);
    assert.equal(h.$("changes").hidden, false);
    assert.equal(h.$("changesbtn").getAttribute("aria-expanded"), "true");
    assert.equal(h.document.activeElement, h.$("changes-close"));
    assert.equal(h.calls.at(-1).path, listPath());
  });
}

test("Changes shortcut: hidden button, Shift, Alt, composition, and repeat leave the key alone", async () => {
  const h = harness();
  h.$("questionbtn").focus();
  const ignored = (key, extra) => {
    const event = h.key(key, { ctrlKey: true, ...extra });
    assert.equal(event.defaultPrevented, undefined);
    assert.equal(event.stopped, undefined);
    assert.equal(h.$("changes").hidden, true);
  };
  assert.equal(h.$("changesbtn").hidden, true);
  ignored("i");
  await h.info();
  ignored("I", { shiftKey: true });
  for (const extra of [{ altKey: true }, { isComposing: true }, { repeat: true }]) ignored("i", extra);
  assert.deepEqual(h.calls.map((call) => call.path), ["/info"]);
});

test("Changes shortcut: the composer and other editable controls keep Ctrl+I", async () => {
  const h = harness();
  await h.info();
  const add = (tag) => h.document.body.appendChild(h.document.createElement(tag));
  const editor = add("div");
  editor.setAttribute("contenteditable", "true");
  const child = editor.appendChild(h.document.createElement("span"));
  child.tabIndex = 0;
  for (const target of [h.$("prompt"), add("input"), add("select"), child]) {
    target.focus();
    const event = h.key("i", { ctrlKey: true });
    assert.equal(event.defaultPrevented, undefined);
    assert.equal(event.stopped, undefined);
    assert.equal(h.$("changes").hidden, true);
  }
  assert.deepEqual(h.calls.map((call) => call.path), ["/info"]);
});

test("Changes shortcut: pressing it again leaves the selected diff and history intact", async () => {
  const item = file("one", "first.txt"), list = manifest([item]), raw = "@@ -1 +1 @@\n-old\n+new\n";
  const h = harness({ phone: true, list, respond: ({ path }) => path === detailPath(list, item) ? reply(diff(list, item, { diff: raw })) : undefined });
  await h.info();
  h.$("questionbtn").focus();
  assert.equal(h.key("i", { ctrlKey: true }).defaultPrevented, true);
  await settle();
  h.rows()[0].dispatch("click");
  await settle();
  const requests = h.calls.length, state = h.history.state;
  const event = h.key("i", { ctrlKey: true });
  assert.equal(event.defaultPrevented, undefined);
  assert.equal(event.stopped, undefined);
  await settle();
  assert.equal(h.$("changes").hidden, false);
  assert.equal(h.$("changes-detail").hidden, false);
  assert.equal(h.$("changes-diff").textContent, raw);
  assert.equal(h.document.activeElement, h.$("changes-back"));
  assert.equal(h.history.state, state);
  assert.equal(h.calls.length, requests);
});

test("the file list and unified diff use literal text and the authenticated encoded routes", async () => {
  const hostile = "<img src=x onerror=alert(1)> & 🦊.js";
  const renamed = file("opaque/a?%+", hostile, { old_path: "old/α.js", status: "renamed" });
  const list = manifest([renamed, file("m", "m"), file("a", "a", { status: "added" }), file("d", "d", { status: "deleted" })], { root_label: "<sample> & repo" });
  const raw = "diff --git a/old b/new\n--- a/old\n+++ b/new\n@@ -1,2 +1,2 @@\n-old\n+++ literal code\n+" + hostile + "\n unchanged\n\\ No newline at end of file\n";
  const h = await opened({ list, respond: ({ path }) => path === detailPath(list, renamed) ? reply(diff(list, renamed, { diff: raw })) : undefined });
  await settle();
  assert.equal(h.$("changes-root").textContent, "<sample> & repo");
  assert.match(h.$("changes").textContent, /Working tree · uncommitted/);
  assert.equal(h.$("changes-count").textContent, "4");
  assert.deepEqual(h.rows().map((row) => row.children[0].textContent), ["R", "M", "A", "D"]);
  const row = h.rows()[0];
  assert.equal(row.children[1].textContent, "old/α.js → " + hostile);
  assert.deepEqual(row.children[1].children.map((line) => line.textContent), ["old/α.js", " → " + hostile]);
  assert.equal(row.title, row.children[1].textContent);
  assert.deepEqual(row.children[2].children.map((count) => count.textContent), ["+3", "−1"]);
  row.dispatch("click");
  assert.equal(row.getAttribute("aria-current"), "true");
  assert.equal(h.$("changes-detail-status").textContent, "Loading diff…");
  await settle();
  assert.equal(h.$("changes-diff").textContent, raw);
  assert.deepEqual(h.$("changes-diff").children.filter((line) => line.tagName === "span").map((line) => line.className),
    ["changes-line meta", "changes-line meta", "changes-line meta", "changes-line hunk", "changes-line del", "changes-line add", "changes-line add", "changes-line", "changes-line meta"]);
  assert.deepEqual(h.calls.map((call) => [call.method, call.url, call.headers.Authorization]),
    ["/info", listPath(), scopesPath(), detailPath(list, renamed)].map((route) => ["GET", base + route, "Bearer " + token]));
  assert.deepEqual(h.calls.slice(1).map((call) => call.cache), ["no-store", "no-store", "no-store"]);
});

const changesWrapKey = "serve.changesWrap";
function assertChangesWrap(h, wrapped) {
  const button = h.$("changes-wrap");
  assert.ok(button, "the diff pane has a Wrap button");
  assert.equal(button.getAttribute("aria-pressed"), String(wrapped));
  assert.equal(h.$("changes-detail-scroll").className.split(/\s+/).includes("wrap-diff"), wrapped);
  return button;
}

test("Changes wrap: sits after the path in the non-draggable diff pane header", async () => {
  const saved = JSON.stringify({ x: 36, y: 22 });
  const storage = new Map([[changesPositionKey, saved]]), h = await opened({ storage });
  await settle();
  const button = assertChangesWrap(h, false), path = h.$("changes-path");
  const head = path.closest(".changes-pane-head");
  assert.equal(head.parentNode, h.$("changes-diff-pane"));
  assert.ok(head.contains(button), "Wrap belongs to the diff pane header");
  assert.equal(changesHeader(h).contains(button), false);
  assert.equal(button.parentNode, path.parentNode);
  assert.ok(path.parentNode.children.indexOf(path) < path.parentNode.children.indexOf(button));

  const send = changesMovePointer(head);
  assert.equal(send("pointerdown").defaultPrevented, undefined);
  assert.equal(send("pointermove", 24, 12).defaultPrevented, undefined);
  assert.equal(changesHeader(h).hasPointerCapture(7), false);
  assert.equal(send("pointerup", 24, 12).target, head);
  assert.equal(panelOffset(h), "36px 22px");
  assert.equal(storage.get(changesPositionKey), saved);
});

test("Changes wrap: starts off and toggles without rebuilding diff rows", async () => {
  const item = file("one", "settings.json"), list = manifest([item]);
  const raw = `@@ -1 +1 @@\n-  "description": "${"long phrase ".repeat(40)}"\n+  "description": "${"x".repeat(480)}"\n`;
  const h = await opened({ list, respond: ({ path }) => path === detailPath(list, item) ? reply(diff(list, item, { diff: raw })) : undefined });
  await settle();
  h.rows()[0].dispatch("click");
  await settle();
  const button = assertChangesWrap(h, false), scroll = h.$("changes-detail-scroll"), body = h.$("changes-diff");
  assert.equal(button.textContent, "Wrap");
  assert.equal(button.getAttribute("type"), "button");
  assert.match(button.className, /\bchanges-control\b/);
  assert.equal(button.getAttribute("aria-controls"), "changes-diff");
  assert.equal(button.getAttribute("title"), "Wrap long diff lines");
  const rows = [...body.children], requests = h.calls.length;
  assert.deepEqual(rows.filter((row) => row.tagName === "span").map((row) => row.className),
    ["changes-line hunk", "changes-line del", "changes-line add"]);
  scroll.scrollLeft = 180;
  button.dispatch("click");
  assertChangesWrap(h, true);
  assert.equal(scroll.scrollLeft, 0);
  assert.equal(body.textContent, raw);
  assert.ok(body.children.length === rows.length && body.children.every((row, i) => row === rows[i]));
  button.dispatch("click");
  assertChangesWrap(h, false);
  assert.equal(h.calls.length, requests, "wrapping does not fetch a new diff");
});

test("Changes wrap: only wrapped diff rows constrain horizontal overflow", () => {
  // The DOM fixture does not compute layout; verify the scoped CSS for each state.
  const css = between('<style id="changes-style">', '</style>', html);
  assert.match(css, /\.changes-scroll\s*\{[^}]*overflow:auto/);
  assert.match(css, /#changes-diff\s*\{[^}]*width:max-content;[^}]*white-space:pre;/);
  assert.match(css, /#changes-detail-scroll\.wrap-diff\s*\{[^}]*overflow-x:hidden/);
  assert.match(css, /#changes-detail-scroll\.wrap-diff #changes-diff\s*\{[^}]*width:100%/);
  const rows = css.match(/#changes-detail-scroll\.wrap-diff \.changes-line\s*\{([^}]+)\}/)?.[1] ?? "";
  assert.match(rows, /width:100%/);
  assert.match(rows, /white-space:break-spaces/);
  assert.match(rows, /overflow-wrap:anywhere/);
});

test("Changes wrap: restores both states after reopen, reload, and session switch", async () => {
  const storage = new Map(), h = await opened({ storage });
  assertChangesWrap(h, false).dispatch("click");
  assert.equal(storage.get(changesWrapKey), "true");
  h.click("changes-close");
  h.flushHistory();
  h.click("changesbtn");
  assertChangesWrap(h, true);

  h.context.switchSession("other", false);
  assert.equal(h.$("changes").hidden, true);
  h.flushHistory();
  h.click("changesbtn");
  assert.equal(h.calls.at(-1).path, listPath("other"));
  assertChangesWrap(h, true);

  const reloaded = await opened({ storage, sid: "other" });
  assertChangesWrap(reloaded, true).dispatch("click");
  assertChangesWrap(reloaded, false);
  assert.equal(storage.has(changesWrapKey), false);
  assertChangesWrap(await opened({ storage }), false);
});

test("Changes wrap: the 320px diff header keeps Wrap reachable beside a long path", async () => {
  const item = file("one", "src/" + "long".repeat(80) + "/first.txt", { staged_status: null, worktree_status: "M" });
  const list = manifest([item]);
  const h = harness({ phone: true, list, respond: ({ path }) => path === sideDetailPath(list, item, "worktree")
    ? reply(diff(list, item, { side: "worktree", diff: "+long line\n" })) : undefined });
  h.window.innerWidth = 320;
  await h.info();
  h.click("changesbtn");
  await settle();
  const button = assertChangesWrap(h, false), heading = h.$("changes-path");
  assert.equal(button.closest("[hidden]"), h.$("changes-detail"), "Wrap is hidden in the single-pane file list");
  assert.equal(changesHeader(h).onpointerdown, null);
  for (const edge of ["right", "bottom", "corner"]) assert.equal(grip(h, edge).hidden, true);
  sideRows(h, "unstaged")[0].dispatch("click");
  await settle();
  assert.equal(h.$("changes-back").hidden, false);
  assert.equal(heading.textContent, item.path);
  assert.equal(h.$("changes-diff-side").textContent, "Unstaged");
  assert.equal(button.parentNode, heading.parentNode);
  assert.equal(button.closest("[hidden]"), null);
  button.dispatch("click");
  assertChangesWrap(h, true);

  const css = between('<style id="changes-style">', '</style>', html);
  const mobile = css.slice(css.indexOf("@media (max-width:700px)"));
  assert.match(mobile, /#changes-panel\s*\{[^}]*width:100%/);
  assert.match(mobile, /\.changes-refresh-label\s*\{[^}]*display:none/);
  assert.match(css, /\.changes-head\s*\{[^}]*flex-wrap:wrap/);
  assert.match(css, /\.changes-head-actions\s*\{[^}]*flex-wrap:wrap/);
  assert.match(css, /\.changes-diff-heading\s*\{[^}]*display:flex;[^}]*min-width:0/);
  assert.match(css, /\.changes-pane-head h3\s*\{[^}]*min-width:0/);
  assert.match(css, /#changes-path, \.changes-file-path\s*\{[^}]*-webkit-line-clamp:2;[^}]*overflow:hidden/);
  assert.match(css, /#changes-wrap\s*\{[^}]*flex:none;[^}]*margin-inline-start:auto/);
});

test("Changes wrap: clicks do not move the dialog or disturb Cmd/Ctrl+I", async () => {
  const saved = JSON.stringify({ x: 36, y: 22 });
  const storage = new Map([[changesPositionKey, saved]]), h = await opened({ storage });
  await settle();
  const button = assertChangesWrap(h, false), head = changesHeader(h);
  h.$("changes-detail-scroll").focus();
  assert.equal(h.key("Tab", { shiftKey: true }).defaultPrevented, true);
  assert.equal(h.document.activeElement, button);
  const send = changesMovePointer(button.children[0]);
  send("pointerdown");
  assert.equal(send("pointermove", 15, 10).defaultPrevented, undefined);
  assert.equal(head.hasPointerCapture(7), false);
  assert.equal(send("pointerup", 15, 10).target, button.children[0]);
  button.dispatch("click", { detail: 1 });
  assertChangesWrap(h, true);
  assert.equal(panelOffset(h), "36px 22px");
  assert.equal(storage.get(changesPositionKey), saved);

  const history = h.history.state, requests = h.calls.length;
  for (const flags of [{ ctrlKey: true }, { metaKey: true }]) {
    assert.equal(h.key("i", flags).defaultPrevented, undefined);
    assert.equal(h.history.state, history);
    assert.equal(h.calls.length, requests);
    assertChangesWrap(h, true);
  }
  assert.equal(h.key("Escape").defaultPrevented, true);
  h.flushHistory();
  assert.equal(h.key("i", { metaKey: true }).defaultPrevented, true);
  assertChangesWrap(h, true);
});

test("file row line counts use the API values and leave the path text unchanged", async () => {
  const files = [
    file("changed", "src/bin/ai/serve/<draft> & notes.md", { additions: 14, deletions: 2 }),
    file("empty", "empty.txt", { status: "added", additions: 0, deletions: 0 }),
  ];
  const h = await opened({ phone: true, list: manifest(files) });
  await settle();
  const rows = h.rows();
  assert.deepEqual(rows.map((row) => row.children[1].textContent), files.map((item) => item.path));
  assert.deepEqual(rows.map((row) => row.children[2].children.map((count) => count.textContent)), [["+14", "−2"], ["+0", "−0"]]);
  assert.equal(rows[0].getAttribute("aria-label"), "Modified: " + files[0].path + ". Lines added: 14, lines removed: 2.");
});

test("file row line counts omit missing or partial stats and leave only the binary label for media", async () => {
  const files = [
    file("unknown", "unknown.txt", { additions: null, deletions: null }),
    { id: "omitted", path: "omitted.txt", status: "modified" },
    file("partial", "partial.txt", { deletions: null }),
    file("image", "banner.png", { binary: true, additions: 0, deletions: 0 }),
  ];
  const h = await opened({ list: manifest(files) });
  await settle();
  assert.deepEqual(h.rows().map((row) => row.children.slice(2).map((node) => node.textContent)), [[], [], [], ["Binary"]]);
});

test("rapid picks and refresh abort requests and ignore stale response bodies", async () => {
  const one = file("one", "first.txt"), two = file("two", "second.txt"), list = manifest([one, two]);
  const freshTwo = file("new-id", two.path), freshList = manifest([freshTwo], { revision: "next" });
  const slowBody = deferred(), refreshFlight = deferred();
  let fresh = false, picksOfTwo = 0;
  const h = await opened({ list, respond: ({ path }) => {
    if (path === listPath() && fresh) return reply(freshList);
    if (path === detailPath(list, one)) return { ...reply(null), json: () => slowBody.promise };
    if (path === detailPath(list, two)) return ++picksOfTwo === 1
      ? reply(diff(list, two, { diff: "@@ -1 +1 @@\n+second\n" })) : refreshFlight.promise;
    if (path === detailPath(freshList, freshTwo)) return reply(diff(freshList, freshTwo, { diff: "@@ -1 +1 @@\n+fresh\n" }));
  } });
  await settle();
  h.rows()[0].dispatch("click");
  const oneSignal = h.calls.at(-1).signal;
  await settle();
  h.rows()[1].dispatch("click");
  assert.equal(oneSignal.aborted, true);
  await settle();
  slowBody.resolve(diff(list, one, { diff: "@@ -1 +1 @@\n+stale first\n" }));
  await settle();
  assert.match(h.$("changes-diff").textContent, /\+second/);
  assert.equal(h.rows()[0].getAttribute("aria-current"), "false");
  h.rows()[1].dispatch("click");
  const twoSignal = h.calls.at(-1).signal;
  fresh = true;
  h.click("changes-refresh");
  assert.equal(twoSignal.aborted, true);
  await settle();
  refreshFlight.resolve(reply(diff(list, two, { diff: "@@ -1 +1 @@\n+stale second\n" })));
  await settle();
  assert.deepEqual(h.calls.slice(-3).map((call) => call.path), [listPath(), detailPath(freshList, freshTwo), scopesPath()]);
  assert.equal(h.rows()[0].getAttribute("aria-current"), "true");
  assert.equal(h.$("changes-diff").textContent, "@@ -1 +1 @@\n+fresh\n");
});

test("refresh does not match a lossy display path to a different file ID", async () => {
  const old = file("before", "name\uFFFD.txt"), replacement = file("after", old.path);
  const list = manifest([old]), freshList = manifest([replacement], { revision: "new" });
  let fresh = false;
  const h = await opened({ list, respond: ({ path }) => {
    if (path === listPath() && fresh) return reply(freshList);
    if (path === detailPath(list, old)) return reply(diff(list, old));
  } });
  await settle();
  h.rows()[0].dispatch("click");
  fresh = true;
  h.click("changes-refresh");
  await settle();
  assert.deepEqual(h.calls.slice(-2).map((call) => call.path), [listPath(), scopesPath()]);
  assert.equal(h.rows()[0].getAttribute("aria-current"), "false");
  assert.match(h.$("changes-detail-status").textContent, /Select a file/);
});

test("unavailable list errors stay inline and Retry can reveal the empty state", async () => {
  let unavailable = true;
  const h = await opened({ respond: ({ path }) => path === listPath() && unavailable ? reply({ error: "No repository" }, 404) : undefined });
  await settle();
  assert.match(h.$("changes-list-status").textContent, /Changes are unavailable for this session.*No repository/);
  assert.equal(h.$("changes-list-retry").hidden, false);
  h.$("changes-list-retry").focus();
  unavailable = false;
  h.click("changes-list-retry");
  await settle();
  assert.equal(h.$("changes-list-status").textContent, "No uncommitted changes");
  assert.equal(h.$("changes-list-retry").hidden, true);
  assert.equal(h.document.activeElement, h.$("changes-refresh"));
});

for (const [label, error] of [
  ["the current server message", "session not found"],
  ["different server wording", "No session history exists for this ID."],
]) {
  test(`a session_not_found 404 closes Changes and hides the control with ${label}`, async () => {
    const h = await opened({
      respond: ({ path }) => path === listPath() ? reply({ error, code: "session_not_found" }, 404) : undefined,
    });
    await settle();
    assert.equal(h.$("changes").hidden, true);
    assert.equal(h.$("changesbtn").hidden, true);
    assert.deepEqual(h.notes, [{
      message: "This session has no history yet. Send your first message, then open Changes.",
      visible: true,
    }]);
  });
}

async function openChangesForMissingSession() {
  let sessionExists = false;
  const session = { id: defaultId, summary: "Recovered session" };
  const h = await opened({ respond: ({ path }) => {
    if (path === listPath() && !sessionExists) return reply({ error: "session not found", code: "session_not_found" }, 404);
    if (!path.startsWith("/sessions?")) return;
    const query = new URLSearchParams(path.slice("/sessions?".length)).get("query") || "";
    const items = sessionExists && session.summary.includes(query) ? [session] : [];
    const count = String(items.length);
    return {
      ...reply(items),
      headers: new Map([["x-sessions-total", count], ["x-sessions-page-size", count]]),
    };
  } });
  await settle();
  assert.equal(h.context.pendingNew, null);
  assert.equal(h.$("changes").hidden, true);
  assert.equal(h.$("changesbtn").hidden, true);

  wireSessionPages(h);
  return { ...h, restoreSession() { sessionExists = true; } };
}

const sessionRow = { id: defaultId, summary: "Recovered session", cwd: "/materialized" };
const sessionPage = (rows, total = rows.length) => ({
  ...reply(rows),
  headers: new Map([["x-sessions-total", String(total)], ["x-sessions-page-size", String(rows.length)]]),
});
const sessionMissing = () => reply({ error: "session not found", code: "session_not_found" }, 404);

function wireSessionPages(h, { realSessionBar = false } = {}) {
  Object.assign(h.context, {
    sessFilter: "", sessArchivedOnly: false, lastItems: [], sessionActivityItemsBase: null,
    sessionMarkedFilter: () => false, sessionArchiveFilter: () => "exclude",
    sessionViewMode: "group",
    snapshotSessionActivityRevisions: () => new Map(),
    mergeSessionActivities() {}, renderSessionList() {}, pollSessionActivity() {},
  });
  if (realSessionBar) {
    Object.assign(h.context, {
      PAGE_ID: "test", lastMsgCount: null, sessionGroupDialogSeq: 0,
      syncSessionCreationControls() {}, closeSessionGroupDialog() {},
      setSessionViewMode: (mode) => { h.context.sessionViewMode = mode; },
      paintSessionGroupActivity() {}, pollSwitchRunningState() {}, stopStaleFollow() {},
      hideConfirm() {}, loadHistory: async () => {}, loadSessionConfig() {},
    });
    for (const region of [
      between("function sessionTitle(", "\n}", script) + "\n}",
      between("function sessionMatchesArchive(", "function setSessionArchiveFilter("),
      between("// Global rows and temporary group pages", "let sessionCreationPending"),
      between("function orderedSessionGroups(", "function currentSessionGroupId("),
      between("function sessionGroupTemporaryKey(", "function sessionCreationGroupId("),
      between("function renderSessionBar(", "async function toggleSessionArchive("),
      between("async function openHiddenActiveSession(", "function openSelectedSessionRename("),
      between("function selectSessionListItem(", "// Swap one drawer row title"),
      between("function resetSessionSearch(", "function setSessionSearch("),
    ]) vm.runInContext(region, h.context);
  } else {
    Object.assign(h.context, {
      sessionListItem: () => null, sessionGroupPageKey: (id) => id, sessionGroupPages: new Map(),
      sessionGroupPageEpoch: 0, sessionGroupPageRevealed: () => true, renderSessionBar() {}, orderedSessionGroups: () => [],
    });
  }
  for (const region of [
    between("async function fetchSessionGroupPage(", "function appendSessionGroupPageControl("),
    between("let sessionsLoadSeq = 0;", "function syncSessionSearchVisibility("),
    between("function sessionPageItems(", "// History is append-only"),
  ]) vm.runInContext(region, h.context);
}

const cacheSid = "cached-session";
const workGroup = { id: "work", name: "Work", order: 0, hidden: false };
const cachedRow = (cwd, fields = {}) => ({
  id: cacheSid, summary: "Cached session", size_bytes: 1024, cwd, group_id: "work", marked: false, ...fields,
});
function wireSessionCache(h, group = workGroup) {
  wireSessionPages(h, { realSessionBar: true });
  h.context.executionBase = () => h.evaluate("store.base");
  h.context.groupFixture = group;
  h.evaluate("sessionGroups = [groupFixture]; if (typeof sessionGroupsConnection === 'undefined') sessionGroupsBase = store.base; else sessionGroupsConnection = currentSessionConnection();");
}
function assertSessionCwd(h, cwd) {
  assert.equal(h.$("sesscwd").textContent, cwd ? "📁 " + cwd : "");
  assert.equal(h.$("sesscwd").hidden, !cwd);
}

test("Session cache: a token switch clears old cwd and keeps a new lazy cwd until confirmation", async () => {
  const storage = new Map([["serve.session", cacheSid], ["serve.token", token]]);
  const refresh = deferred();
  const h = harness({ storage, storedConnection: true, respond: ({ path, headers, method }) => {
    if (path === "/sessions" && method === "POST") return reply({ id: cacheSid, cwd: "/new-lazy", group_id: "work" });
    if (path.startsWith("/sessions?")) return headers.Authorization === "Bearer " + token
      ? sessionPage([cachedRow("/old-cwd")]) : refresh.promise;
  } });
  wireSessionCache(h);
  wireConnectionSave(h);
  wireGroupCreation(h);
  h.context.commitExecutionView = () => {};
  h.context.clearDraft = () => {};
  await h.info();
  await h.context.loadSessions({ preserveSelection: true });
  assertSessionCwd(h, "/old-cwd");
  h.$("base").value = base;
  h.$("token").value = "replacement-token";
  await h.$("save").onclick();
  assertSessionCwd(h, "");
  assert.equal(h.context.sessionListItem(cacheSid), null);
  const creation = h.context.createSessionInGroup("work");
  await settle();
  assert.equal(h.evaluate("pendingNew"), cacheSid);
  assert.equal(h.$("changesbtn").hidden, true);
  assertSessionCwd(h, "/new-lazy");
  refresh.resolve(sessionPage([]));
  await creation;
  assert.equal(h.evaluate("pendingNew"), cacheSid);
  assert.equal(h.$("changesbtn").hidden, true);
  assertSessionCwd(h, "/new-lazy");
});

test("Session cache: a late mark response cannot update a same-id row from the new token", async () => {
  const storage = new Map([["serve.session", cacheSid], ["serve.token", token]]);
  const mark = deferred();
  const h = harness({ storage, storedConnection: true, respond: ({ path, headers }) => {
    if (path.endsWith("/mark")) return mark.promise;
    if (path.startsWith("/sessions?")) return sessionPage([cachedRow(headers.Authorization === "Bearer " + token ? "/old" : "/new")]);
  } });
  wireSessionCache(h);
  wireConnectionSave(h);
  await h.info();
  await h.context.loadSessions({ preserveSelection: true });
  const pending = h.context.toggleSessionMark(h.context.sessionListItem(cacheSid));
  h.$("base").value = base;
  h.$("token").value = "replacement-token";
  await h.$("save").onclick();
  await h.context.loadSessions({ preserveSelection: true });
  mark.resolve(reply({ marked: true }));
  await pending;
  assert.equal(h.context.sessionListItem(cacheSid).marked, false);
  assert.equal(h.$("sesstitle").textContent, "Cached session");
  assertSessionCwd(h, "/new");
});

test("Session cache: main list confirmation replaces a stale group cwd for a created session", async () => {
  const groupRefresh = deferred();
  let groupRequests = 0;
  const h = harness({ sid: cacheSid, respond: ({ path, method }) => {
    if (path === "/sessions" && method === "POST") return reply({ id: cacheSid, cwd: "/created", group_id: "work" });
    if (path.includes("group=work")) return groupRequests++ ? groupRefresh.promise : sessionPage([cachedRow("/old-group")]);
    if (path.startsWith("/sessions?")) return sessionPage([cachedRow("/confirmed-main")]);
  } });
  wireSessionCache(h);
  wireGroupCreation(h);
  h.context.commitExecutionView = () => {};
  h.context.clearDraft = () => {};
  await h.info();
  await h.context.loadSessionGroupPage("work");
  h.context.renderSessionBar();
  assertSessionCwd(h, "/old-group");
  const creation = h.context.createSessionInGroup("work");
  await settle();
  assert.equal(groupRequests, 2, "the main list has finished, and the group refresh is pending");
  assert.equal(h.evaluate("pendingNew"), null);
  assert.equal(h.$("changesbtn").hidden, false);
  assert.equal(h.context.sessionListItem(cacheSid).cwd, "/confirmed-main");
  assertSessionCwd(h, "/confirmed-main");
  groupRefresh.resolve(sessionPage([cachedRow("/fresh-group")]));
  await creation;
  assertSessionCwd(h, "/fresh-group");
});

test("Session cache: a group request cannot roll back a newer main cwd and a fresh group page repaints it", async () => {
  const oldGroup = deferred();
  let group = oldGroup.promise;
  const h = harness({ sid: cacheSid, respond: ({ path }) => {
    if (path.startsWith("/sessions?")) return path.includes("group=") ? group : sessionPage([cachedRow("/main")]);
  } });
  wireSessionCache(h);
  const old = h.context.loadSessionGroupPage("work");
  await h.context.loadSessions({ preserveSelection: true });
  oldGroup.resolve(sessionPage([cachedRow("/stale-group")]));
  await old;
  assert.equal(h.context.sessionListItem(cacheSid).cwd, "/main");
  assertSessionCwd(h, "/main");
  group = sessionPage([cachedRow("/fresh-group")]);
  await h.context.loadSessionGroupPage("work");
  assert.equal(h.context.sessionListItem(cacheSid).cwd, "/fresh-group");
  assertSessionCwd(h, "/fresh-group");
});

test("Session cache: opening a hidden active session uses the fresh row and clears the missing confirmation", async () => {
  const h = harness({ sid: cacheSid, respond: ({ path }) => {
    if (path === listPath(cacheSid)) return sessionMissing();
    if (path.startsWith("/sessions?")) return sessionPage([cachedRow(path.includes("group=") ? "/hidden-current" : "/old-main")]);
  } });
  const group = { ...workGroup, hidden: true };
  wireSessionCache(h, group);
  await h.info();
  await h.context.loadSessions({ preserveSelection: true });
  assertSessionCwd(h, "/old-main");
  h.click("changesbtn");
  await settle();
  assert.equal(h.$("changesbtn").hidden, true);
  await h.context.openHiddenActiveSession(group, { id: cacheSid });
  assert.equal(h.calls.at(-1).path.includes("include=" + cacheSid), true);
  assert.equal(h.$("changesbtn").hidden, false);
  assert.equal(h.context.sessionListItem(cacheSid).cwd, "/hidden-current");
  assertSessionCwd(h, "/hidden-current");
});

for (const mainRequestedFirst of [true, false]) {
  test(mainRequestedFirst
    ? "Session selection: an older main omission keeps a lazy session confirmed by a group page"
    : "Session selection: a newer main omission still selects the first listed session", async () => {
    const omission = deferred();
    const unrelated = cachedRow("/unrelated", { id: "unrelated", group_id: null });
    const h = harness({ sid: "", respond: ({ path, method }) => {
      if (path === "/sessions" && method === "POST") return reply({ id: cacheSid, cwd: "/lazy" });
      if (path.startsWith("/sessions?")) {
        return path.includes("group=work") ? sessionPage([cachedRow("/confirmed")]) : omission.promise;
      }
    } });
    wireSessionCache(h);
    wireComposerCreation(h);
    Object.assign(h.context, { composerInUse: () => false, persistDraft() {}, pollConfirm() {} });
    await h.info();
    assert.equal(await h.context.prepareTurnSession("", base), cacheSid);
    assert.equal(h.evaluate("pendingNew"), cacheSid);
    assert.equal(h.$("changesbtn").hidden, true);

    const earlyMain = mainRequestedFirst ? h.context.loadSessions() : null;
    await h.context.loadSessionGroupPage("work");
    assert.equal(h.evaluate("pendingNew"), null);
    assert.equal(h.$("changesbtn").hidden, false);
    assertSessionCwd(h, "/confirmed");

    const main = earlyMain || h.context.loadSessions();
    const sources = h.calls.filter(({ path }) => path.startsWith("/sessions?"))
      .map(({ path }) => path.includes("group=work") ? "group" : "main");
    assert.deepEqual(sources, mainRequestedFirst ? ["main", "group"] : ["group", "main"]);
    omission.resolve(sessionPage([unrelated]));
    assert.equal(await main, true);
    assert.equal(h.context.lastItems[0], unrelated);
    assert.equal(h.evaluate("sessionId"), mainRequestedFirst ? cacheSid : unrelated.id);
    assertSessionCwd(h, mainRequestedFirst ? "/confirmed" : "/unrelated");
  });
}

for (const scenario of ["older main", "newer main", "expired view", "previous connection"]) {
  test("Changes confirmation: " + scenario, async () => {
    const changes = deferred(), omission = deferred();
    const row = cachedRow("/retained");
    const unrelated = cachedRow("/unrelated", { id: "unrelated", group_id: null });
    let omit = false;
    const h = harness({ sid: cacheSid, respond: ({ path }) => {
      if (path === listPath(cacheSid)) return changes.promise;
      if (path.startsWith("/sessions?")) return omit ? omission.promise : sessionPage([row]);
    } });
    wireSessionCache(h);
    Object.assign(h.context, { composerInUse: () => false, persistDraft() {}, pollConfirm() {} });
    await h.info();
    await h.context.loadSessions();
    assertSessionCwd(h, "/retained");

    const mainFirst = scenario === "older main" || scenario === "expired view";
    const newConnection = scenario === "previous connection";
    if (newConnection) {
      // Give the old connection a higher request number than the new one.
      await h.context.loadSessions();
      await h.context.loadSessions();
    }
    omit = !newConnection;
    let main = mainFirst ? h.context.loadSessions() : null;
    h.click("changesbtn");
    const read = h.calls.at(-1);
    assert.equal(read.path, listPath(cacheSid));
    if (scenario === "expired view") h.click("changes-close");
    if (newConnection) {
      h.context.store.token = "replacement-token";
      h.window.dispatch("storage", { key: "serve.token" });
      await h.info();
      await h.context.loadSessions();
      omit = true;
    }
    main ??= h.context.loadSessions();
    assert.equal(read.signal.aborted, scenario === "expired view" || newConnection);

    changes.resolve(reply(manifest([file("confirmed-file", "confirmed.txt")])));
    await settle();
    if (!read.signal.aborted) assert.equal(h.rows()[0].title, "confirmed.txt");
    else assert.equal(h.rows().length, 0);
    omission.resolve(sessionPage([unrelated]));
    assert.equal(await main, true);
    assert.equal(h.context.lastItems[0], unrelated);
    assert.deepEqual({
      id: h.evaluate("sessionId"), cwd: h.$("sesscwd").textContent, panelHidden: h.$("changes").hidden,
    }, scenario === "older main"
      ? { id: cacheSid, cwd: "📁 /retained", panelHidden: false }
      : { id: unrelated.id, cwd: "📁 /unrelated", panelHidden: true });
  });
}

function wireComposerCreation(h) {
  Object.assign(h.context, {
    pendingImages: [], MAX_LIVE_TURNS: 4, isTurnRunning: () => false, executionState: () => ({ liveCount: 0 }),
    commitExecutionView() {}, carrySkillPick() {}, carryTeamPick() {}, persistPicks() {}, ensureTeamConfig: async () => true,
    addMsg() {}, addFold: () => ({ box: { classList: { add() {} } } }), scrollToLatest() {}, shortLine: (line) => line,
    setPromptValue() {}, clearDraft() {},
  });
  for (const name of ["composer cd command", "composer git command", "turn session preparation"]) {
    vm.runInContext(between("// BEGIN " + name, "// END " + name), h.context);
  }
}

function wireConnectionSave(h) {
  Object.assign(h.context, {
    executionBase: () => h.evaluate("store.base"),
    closeSessionGroupDialog() {}, boot: () => h.info(),
  });
  vm.runInContext(between("function showStored()", "// Keep only event metadata"), h.context);
  vm.runInContext(between('  $("save").onclick =', '  $("newbtn").onclick ='), h.context);
}

function wireGroupCreation(h) {
  Object.assign(h.context, {
    sessionCreationPending: null, sessionGroups: [], sessionGroupCollapsed: {}, SESSION_GROUP_COLLAPSED_KEY: "test.groupCollapsed",
    sessionGroupCollapseKey: (id) => id, syncSessionCreationControls() {}, resetTranscript() {}, persistDraft() {},
    syncSessionSearchVisibility() {}, loadSessionConfig() {}, loadSessionGroups: async () => {},
    addMsg(role, message) {
      if (role === "err") assert.fail(message);
      return { dataset: {} };
    },
  });
  h.context.resetSessionSearch ||= () => {};
  vm.runInContext(between("async function createSessionInGroup(", "function sessionListProjection("), h.context);
}

for (const filtered of [false, true]) {
  test("Changes lifecycle: a created lazy session materializes during " + (filtered ? "search" : "a selection-preserving refresh"), async () => {
    let items = [];
    const h = harness({ sid: "", respond: ({ path, method }) => {
      if (path === "/sessions" && method === "POST") return reply({ id: defaultId, cwd: "/created" });
      if (path.startsWith("/sessions?")) return sessionPage(items);
    } });
    wireSessionPages(h);
    wireComposerCreation(h);
    await h.info();
    assert.equal(await h.context.prepareTurnSession("", base), defaultId);
    assert.equal(h.evaluate("pendingNew"), defaultId);
    assert.equal(h.$("changesbtn").hidden, true);
    if (filtered) h.context.sessFilter = "Recovered";
    const options = { preserveSelection: !filtered };
    await h.context.loadSessions(options);
    assert.equal(h.evaluate("pendingNew"), defaultId, "an empty page provides no evidence");
    items = [sessionRow];
    await h.context.loadSessions(options);
    assert.equal(h.evaluate("sessionId"), defaultId);
    assert.equal(h.evaluate("pendingNew"), null);
    assert.equal(h.evaluate("pendingCwd"), "");
    assert.equal(h.$("changesbtn").hidden, false);
  });
}

for (const entry of ["main", "older", "group"]) {
  test("Changes lifecycle: a stale " + entry + " page cannot undo a newer missing response", async () => {
    const oldPage = deferred();
    let nextPage = oldPage.promise;
    const h = harness({ respond: ({ path }) => {
      if (path === listPath()) return sessionMissing();
      if (path.startsWith("/sessions?")) return nextPage;
    } });
    wireSessionPages(h);
    await h.info();
    const load = () => {
      if (entry === "main") return h.context.loadSessions({ preserveSelection: true });
      if (entry === "group") return h.context.loadSessionGroupPage("test-group");
      h.evaluate("sessionsHasMore = true; sessionsPageOffset = 12");
      return h.context.loadOlderSessions();
    };
    const old = load();
    await settle();
    assert.ok(h.calls.at(-1).path.startsWith("/sessions?"));
    h.click("changesbtn");
    await settle();
    assert.equal(h.$("changesbtn").hidden, true);
    oldPage.resolve(sessionPage([sessionRow], 40));
    await old;
    assert.equal(h.$("changesbtn").hidden, true, "the old page was requested before the 404");
    nextPage = sessionPage([sessionRow], 40);
    await load();
    assert.equal(h.$("changesbtn").hidden, false, "a new page can confirm the session");
  });
}

for (const endpoint of ["scopes", "scopes in a plain directory", "commit-message"]) {
  test("Changes lifecycle: " + endpoint + " closes the panel only for a coded missing session", async () => {
    let result;
    const scopes = endpoint !== "commit-message";
    const list = endpoint === "scopes in a plain directory" ? manifest([], { source: "plain", git_available: false })
      : scopedManifest(mainScope, [file("staged", "staged.txt", { staged_status: "modified" })]);
    const h = await opened({ list, respond: ({ path }) => {
      if (path === scopesPath()) return scopes && result ? result() : reply(catalog(mainScope));
      if (path.includes("/commit-message?") && result) return result();
    } }, { features: { changes: true, changes_commit: true } });
    await settle();
    if (!scopes) h.click("changes-commit-toggle");
    const invoke = () => h.click(scopes ? "changes-refresh" : "changes-commit-generate");
    for (const failure of [
      () => reply({ error: "session not found" }, 404),
      () => reply({ message: "Could not read", code: "session_config_unavailable" }, 503),
      () => Promise.reject(new Error("read failed")),
    ]) {
      result = failure;
      invoke();
      await settle();
      assert.equal(h.$("changes").hidden, false);
      assert.equal(h.$("changesbtn").hidden, false);
      if (scopes) assert.equal(h.$("changes-scopes-retry").hidden, false);
      else assert.equal(h.$("changes-commit-generate").disabled, false);
    }
    result = scopes ? sessionMissing
      : () => reply({ message: "session not found", error: "session not found", code: "session_not_found" }, 404);
    invoke();
    await settle();
    assert.equal(h.$("changes").hidden, true);
    assert.equal(h.$("changesbtn").hidden, true);
    assert.equal(h.notes.length, 1);
  });
}

for (const [name, command] of [
  ["cd", (h) => h.context.runCdCommand("/cd")],
  ["git", (h) => h.context.runGitCommand("/git status")],
  ["turn", (h) => h.context.prepareTurnSession("", base)],
]) {
  test("Changes lifecycle: reload preserves the " + name + " creation cwd only on its connection", async () => {
    const storage = new Map([["serve.token", token]]);
    const h = harness({ storedConnection: true, storage, respond: ({ path }) => {
      if (path === "/sessions") return reply({ id: "created", cwd: "/created" });
      return reply({});
    } });
    wireComposerCreation(h);
    await command(h);
    assert.equal(h.evaluate("pendingCwd"), "/created");
    const reloaded = harness({ storedConnection: true, storage });
    await reloaded.info();
    assert.equal(reloaded.evaluate("pendingNew"), "created");
    assert.equal(reloaded.evaluate("pendingCwd"), "/created");
    assert.equal(reloaded.$("changesbtn").hidden, true);
    storage.set("serve.token", "different-token");
    const other = harness({ storedConnection: true, storage });
    await other.info();
    assert.equal(other.evaluate("sessionId"), "created");
    assert.equal(other.evaluate("pendingNew"), null);
    assert.equal(other.evaluate("pendingCwd"), "");
    assert.equal(other.$("changesbtn").hidden, false);
    assert.ok([...storage].every(([key, value]) => key === "serve.token" || !value.includes(token)));
  });
}

for (const changed of ["base", "token"]) {
  test("Changes lifecycle: switching " + changed + " rejects late list and Changes bodies for the same id", async () => {
    const oldPage = deferred(), oldChanges = deferred();
    let page = oldPage.promise, changes = oldChanges.promise;
    const h = harness({ respond: ({ path }) => {
      if (path === listPath()) return changes;
      if (path.startsWith("/sessions?")) return page;
    } });
    wireSessionPages(h);
    await h.info();
    const old = h.context.loadSessions({ preserveSelection: true });
    h.click("changesbtn");
    const oldRequest = h.calls.at(-1);
    h.context.store[changed] += "-new";
    h.window.dispatch("storage", { key: "serve." + changed });
    assert.equal(oldRequest.signal.aborted, true);
    h.flushHistory();
    await h.info();
    assert.equal(h.$("changesbtn").hidden, false);
    changes = sessionMissing();
    h.click("changesbtn");
    await settle();
    assert.equal(h.$("changesbtn").hidden, true);
    oldPage.resolve(sessionPage([sessionRow]));
    oldChanges.resolve(sessionMissing());
    await old;
    assert.equal(h.$("changesbtn").hidden, true);
    assert.equal(h.notes.length, 1);
    h.flushHistory();
    page = sessionPage([sessionRow]);
    await h.context.loadSessions({ preserveSelection: true });
    assert.equal(h.$("changesbtn").hidden, false);
    changes = sessionMissing();
    h.click("changesbtn");
    await settle();
    assert.equal(h.$("changesbtn").hidden, true);
    h.context.store[changed] += "-again";
    h.window.dispatch("storage", { key: "serve." + changed });
    await h.info();
    assert.equal(h.$("changesbtn").hidden, false, "the prior connection's missing id must not stick");
  });

  test("Changes lifecycle: Save invalidates a late group creation when the " + changed + " changes", async () => {
    const first = deferred(), second = deferred(), storage = new Map([["serve.token", token]]);
    let creation = first.promise;
    const h = harness({ storedConnection: true, storage, respond: ({ path, method }) => {
      if (path === "/sessions" && method === "POST") return creation;
      if (path.startsWith("/sessions?")) return sessionPage([]);
    } });
    Object.assign(h.context, { commitExecutionView() {}, clearDraft() {} });
    wireSessionPages(h);
    wireConnectionSave(h);
    wireGroupCreation(h);
    await h.info();
    const old = h.context.createSessionInGroup("work");
    await settle();
    h.$("base").value = changed === "base" ? "https://other.example.invalid" : base;
    h.$("token").value = changed === "token" ? "new-token" : token;
    await h.$("save").onclick();
    const infoRequest = h.calls.at(-1);
    assert.equal(infoRequest.url, h.$("base").value + "/info");
    assert.equal(infoRequest.headers.Authorization, "Bearer " + h.$("token").value);
    assert.equal(h.$("connstat").textContent, "stored token: " + h.$("token").value.length + " chars");
    creation = second.promise;
    const replacement = h.context.createSessionInGroup("work");
    await settle();
    assert.equal(h.calls.filter(({ method }) => method === "POST").length, 2);
    first.resolve(reply({ id: "shared-id", cwd: "/previous", group_id: "work" }));
    await old;
    assert.equal(h.evaluate("pendingNew"), null);
    second.resolve(reply({ id: "shared-id", cwd: "/replacement", group_id: "work" }));
    await replacement;
    assert.equal(h.evaluate("sessionId"), "shared-id");
    assert.equal(h.evaluate("pendingCwd"), "/replacement");
    assert.equal(h.$("changesbtn").hidden, true);
    assert.equal(h.evaluate("selectedSessionMetadata.group_id"), "work");
    const reloaded = harness({ storedConnection: true, storage });
    await reloaded.info();
    assert.equal(reloaded.evaluate("pendingNew"), "shared-id");
    assert.equal(reloaded.evaluate("pendingCwd"), "/replacement");
    assert.equal(reloaded.$("changesbtn").hidden, true);
  });
}

test("Changes reappears when a missing session returns to the list", async () => {
  const h = await openChangesForMissingSession();
  h.restoreSession();
  assert.equal(await h.context.loadSessions(), true);
  assert.equal(h.context.changesAvailable(), true);
  assert.equal(h.$("changesbtn").hidden, false, "the session list refresh should show the Changes button");
});

test("Changes reappears after a selection-preserving refresh lists the session", async () => {
  const h = await openChangesForMissingSession();
  const options = { preserveSelection: true };
  assert.equal(await h.context.loadSessions(options), true);
  assert.equal(h.$("changesbtn").hidden, true, "the session is still missing");

  h.restoreSession();
  assert.equal(await h.context.loadSessions(options), true);
  assert.equal(h.context.sessionId, defaultId);
  assert.equal(h.$("changesbtn").hidden, false, "the selection-preserving refresh should show the Changes button");
});

test("Changes reappears after a filtered refresh lists the session", async () => {
  const h = await openChangesForMissingSession();
  h.restoreSession();
  h.context.sessFilter = "unrelated";
  assert.equal(await h.context.loadSessions(), true);
  assert.equal(h.$("changesbtn").hidden, true, "the filtered list did not confirm this session");

  h.context.sessFilter = "Recovered";
  assert.equal(await h.context.loadSessions(), true);
  assert.equal(h.context.sessionId, defaultId);
  assert.equal(h.$("changesbtn").hidden, false, "the filtered refresh should show the Changes button");
});

test("an uncoded 404 with the old session message stays inline", async () => {
  const h = await opened({
    respond: ({ path }) => path === listPath() ? reply({ error: "session not found" }, 404) : undefined,
  });
  await settle();
  assert.equal(h.$("changes").hidden, false);
  assert.equal(h.$("changesbtn").hidden, false);
  assert.match(h.$("changes-list-status").textContent, /Changes are unavailable for this session.*session not found/);
  assert.equal(h.$("changes-list-retry").hidden, false);
  assert.deepEqual(h.notes, []);
});

test("409 detail retry fetches a fresh revision rather than resending a stale file request", async () => {
  const item = file("before", "changed.txt"), freshItem = file("after", item.path);
  const list = manifest([item]), freshList = manifest([freshItem], { revision: "updated" });
  let changed = false;
  const h = await opened({ list, respond: ({ path }) => {
    if (path === listPath() && changed) return reply(freshList);
    if (path === detailPath(list, item)) return reply({ error: "Working tree changed" }, 409);
    if (path === detailPath(freshList, freshItem)) return reply(diff(freshList, freshItem));
  } });
  await settle();
  h.rows()[0].dispatch("click");
  await settle();
  assert.match(h.$("changes-detail-status").textContent, /Changes are unavailable for this session.*Working tree changed/);
  assert.equal(h.$("changes-detail-retry").hidden, false);
  changed = true;
  h.click("changes-detail-retry");
  await settle();
  assert.deepEqual(h.calls.slice(-3).map((call) => call.path), [listPath(), detailPath(freshList, freshItem), scopesPath()]);
  assert.equal(h.$("changes-detail-status").textContent, "No textual differences.");
  assert.equal(h.$("changes-detail-retry").hidden, true);
});

test("binary, symlink, and truncated responses show the corresponding plain-text notes", async () => {
  const media = file("media", "banner.png", { binary: true, additions: null, deletions: null });
  const link = file("link", "latest", { status: "added", additions: null, deletions: null });
  const text = file("text", "notes.md");
  const list = manifest([media, link, text], { truncated: true, reason: "Only the first matches are shown." });
  const h = await opened({ list, respond: ({ path }) => {
    if (path === detailPath(list, media)) return reply(diff(list, media, { format: "none" }));
    if (path === detailPath(list, link)) return reply(diff(list, link, { format: "none", reason: "Symbolic link." }));
    if (path === detailPath(list, text)) return reply(diff(list, text, { diff: "@@ -1 +1 @@\n+preview", truncated: true, reason: "Size limit reached." }));
  } });
  await settle();
  assert.equal(h.$("changes-count").textContent, "3+");
  assert.match(h.$("changes-list-warning").textContent, /File list truncated.*Only the first/);
  assert.equal(h.rows()[0].children[2].textContent, "Binary");
  h.rows()[0].dispatch("click");
  await settle();
  assert.match(h.$("changes-detail-status").textContent, /Binary file. No text diff/);
  assert.equal(h.$("changes-diff").hidden, true);
  h.rows()[1].dispatch("click");
  await settle();
  assert.match(h.$("changes-detail-status").textContent, /No text diff.*Symbolic link/);
  h.rows()[2].dispatch("click");
  await settle();
  assert.equal(h.$("changes-detail-warning").textContent, "Diff truncated. Size limit reached.");
  assert.match(h.$("changes-diff").textContent, /\+preview/);
});

test("the compact Changes header keeps the title, modes, scope details and controls on mobile", async () => {
  const current = { ...mainScope, path: "/checkout/" + "x".repeat(180) + "/<worktree> & docs" };
  const item = file("one", "first.txt"), list = scopedManifest(current, [item]);
  const h = await opened({ phone: true, list, respond: ({ path }) => {
    if (path === detailPath(list, item)) return reply(diff(list, item));
    if (path === commitsPath(current)) return reply(commitHistory(current, [headCommit]));
  } }, commitsEnabled);
  await settle();
  const title = h.$("changes-title"), modes = h.$("changes-modes"), origin = h.$("changes-origin-label");
  const directory = h.$("changes-directory"), coverage = h.$("changes-coverage");
  assert.equal(modes.parentNode, title.parentNode, "the modes share the title row");
  assert.equal(directory.parentNode, origin.parentNode, "the directory shares the subtitle row");
  assert.equal(h.$("changes-root").parentNode, origin.parentNode);
  assert.match(directory.textContent, /^Directory:/);
  assert.equal(h.$("changes-directory-path").textContent, current.path);
  assert.equal(directory.title, current.path);
  assert.equal(coverage.parentNode.tagName, "footer");
  assert.equal(h.$("changes-panel").getAttribute("aria-describedby"), "changes-coverage");
  assert.match(coverage.textContent, /uncommitted working-tree changes/);
  for (const node of [title, modes, origin, directory, coverage, h.$("changes-root"), h.$("changes-refresh"), h.$("changes-close")]) {
    assert.equal(node.closest("[hidden]"), null);
  }
  assert.equal(h.$("changes-scope-control").hidden, true);

  h.rows()[0].dispatch("click");
  assert.equal(h.$("changes-listpane").hidden, true);
  assert.equal(directory.closest("[hidden]"), null);
  assert.equal(directory.title, current.path);
  assert.equal(coverage.closest("[hidden]"), null);
  assert.equal(h.$("changes-wrap").closest("[hidden]"), null);
  await settle();
  await openCommitList(h);
  h.flushHistory();
  assert.match(origin.textContent, /^Committed/);
  assert.match(coverage.textContent, /first-parent commits/);
  assert.equal(directory.title, current.path);
  assert.equal(h.$("changes-mode-committed").getAttribute("aria-pressed"), "true");
});

for (const phone of [true, false]) test("a 3,740-character " + (phone ? "mobile" : "desktop") + " directory stays on one line with its full title", async () => {
  const path = "/" + "x".repeat(3735) + "/end";
  const h = await opened({ phone, list: scopedManifest({ ...mainScope, path }, [file("one", "first.txt")]) });
  await settle();
  const directory = h.$("changes-directory"), body = h.$("changes-body");
  assert.equal(h.$("changes-directory-path").textContent, path);
  assert.equal(directory.title, path);
  assert.ok(changesHeader(h).contains(directory));
  assert.equal(body.closest("[hidden]"), null);
  const css = between('<style id="changes-style">', '</style>', html);
  const pathRules = css.match(/#changes-directory\s*\{([^}]+)\}/)?.[1] ?? "";
  assert.match(pathRules, /overflow:hidden/);
  assert.match(pathRules, /text-overflow:ellipsis/);
  assert.match(pathRules, /white-space:nowrap/);
  assert.match(pathRules, /monospace/);
  assert.match(css, /#changes-body\s*\{[^}]*flex:1;[^}]*min-height:0/);
  assert.equal(h.key("Tab").defaultPrevented, true);
  assert.equal(h.document.activeElement, h.$("changes-root"));
  assert.equal(h.key("Tab").defaultPrevented, true);
  assert.equal(h.document.activeElement, directory);
});

test("the directory follows scope selection, the returned path and a reopened viewer", async () => {
  const linked = scope("linked", "linked worktree"), pending = deferred();
  const currentFile = file("current", "changed.txt"), currentList = scopedManifest(mainScope, [currentFile]);
  const listed = { ...linked, path: linked.path + "/project" };
  const h = await opened({ list: currentList, respond: ({ path }) => {
    if (path === scopesPath()) return reply(catalog(mainScope, linked));
    if (path === scopedListPath(linked)) return pending.promise;
  } });
  await settle();
  const assertDirectory = (path) => {
    assert.equal(h.$("changes-directory-path").textContent, path);
    assert.equal(h.$("changes-directory").title, path);
  };
  assertDirectory(mainScope.path);
  h.setScope(linked);
  assertDirectory(linked.path);
  pending.resolve(reply(scopedManifest(listed, [currentFile])));
  await settle();
  assertDirectory(listed.path);
  h.click("changes-close");
  h.flushHistory();
  h.click("changesbtn");
  assertDirectory("—");
  await settle();
  assert.deepEqual(h.calls.slice(-2).map((call) => call.path), [scopesPath(), scopedListPath(linked)]);
  assertDirectory(listed.path);
});

const homeScope = { id: "current", label: "home", path: "/workspace/home", current: true };
const repoDir = "rust_tools", literalDir = "资料 <draft> & #?+%";
const repoScope = { ...homeScope, label: repoDir, path: homeScope.path + "/" + repoDir };
const inDirectory = (scope, files, current_path, names, overrides = {}) => scopedManifest(scope, files, {
  root_label: scope.label, current_path, can_go_up: !!current_path, directories_truncated: false,
  directories: names.map((name) => ({ name, dir: current_path ? current_path + "/" + name : name })), ...overrides,
});
const plainDirectory = { source: "plain", git_available: false, reason: "not_a_repository" };
const homeFile = file("home", "notes.txt", { status: "file", additions: null, deletions: null, size: 4 });
const homeList = inDirectory(homeScope, [homeFile], "", [".cargo", repoDir], plainDirectory);
const homeCatalog = { ...plainDirectory, current_path: homeScope.path, truncated: false,
  scopes: [{ id: "current", label: "home", path: homeScope.path, is_current: true, dirty: false, file_count: 1 }] };
const dirParam = (dir, separator = "&") => separator + "dir=" + encodeURIComponent(dir);
const dirListPath = (dir, scope = null) => (scope ? scopedListPath(scope) : listPath()) + dirParam(dir, scope ? "&" : "?");
const directoryButtons = (h) => {
  const toggle = h.$("changes-folders");
  if (toggle && toggle.getAttribute("aria-expanded") !== "true") toggle.dispatch("click");
  return h.$("changes-directories").children.map((item) => item.children[0]);
};
const breadcrumbButtons = (h) => h.$("changes-breadcrumbs").children.filter((item) => item.tagName === "button");
const directoryButton = (h, name) => directoryButtons(h).find((button) => button.title === name);

test("Changes directories: a plain home opens a dirty repo without changing the session", async () => {
  const item = file("changed", "src/main.rs"), repo = inDirectory(repoScope, [item], repoDir, [literalDir]);
  const cargoScope = { ...homeScope, label: ".cargo", path: homeScope.path + "/.cargo" };
  const cargo = inDirectory(cargoScope, [], ".cargo", ["registry"], plainDirectory);
  const registryScope = { ...cargoScope, label: "registry", path: cargoScope.path + "/registry" };
  const registry = inDirectory(registryScope, [{ ...homeFile, id: "registry", path: "CACHEDIR.TAG" }], ".cargo/registry", ["cache"], plainDirectory);
  const h = await opened({ list: homeList, respond: ({ path }) => {
    if (path === scopesPath()) return reply(homeCatalog);
    if (path === dirListPath(repoDir)) return reply(repo);
    if (path === detailPath(repo, item) + dirParam(repoDir)) return reply(diff(repo, item, { diff: "+repo change\n" }));
    if (path === scopedListPath(homeScope)) return reply(homeList);
    if (path === dirListPath(".cargo")) return reply(cargo);
    if (path === dirListPath(".cargo/registry")) return reply(registry);
  } }, commitsEnabled);
  await settle();
  assert.ok(h.$("changes-directories"), "The home listing exposes clickable child directories");
  assert.deepEqual(directoryButtons(h).map((button) => button.title), [repoDir], "dot directories are hidden by default");
  assert.equal(h.$("changes-hidden").textContent, "Show hidden (1)");
  h.click("changes-hidden");
  assert.deepEqual(directoryButtons(h).map((button) => button.title), [".cargo", repoDir]);
  assert.deepEqual(h.$("changes-files").children.map((row) => row.textContent), [homeFile.path]);
  assert.equal(h.$("changes-up").hidden, true);
  h.$("changes-directory").focus();
  h.key("Tab");
  assert.equal(h.document.activeElement, breadcrumbButtons(h)[0]);
  h.key("Tab");
  assert.match(h.document.activeElement.textContent, /^Folders \(/);
  assert.equal(h.document.activeElement.getAttribute("aria-expanded"), "true");
  h.key("Tab");
  assert.match(h.document.activeElement.textContent, /^Hide hidden \(/);
  h.key("Tab");
  assert.equal(h.document.activeElement, directoryButton(h, ".cargo"));
  h.key("Tab");
  assert.equal(h.document.activeElement, directoryButton(h, repoDir));
  h.document.activeElement.dispatch("click", { detail: 0 });
  assert.equal(h.calls.at(-1).path, dirListPath(repoDir));
  await settle();
  assert.equal(h.$("changes-directory-path").textContent, repoScope.path);
  assert.equal(h.$("changes-mode-committed").closest("[hidden]"), null);
  assert.equal(h.rows()[0].title, item.path);
  h.rows()[0].dispatch("click");
  await settle();
  assert.equal(h.$("changes-diff").textContent, "+repo change\n");
  h.click("changes-up");
  await settle();
  assert.deepEqual(directoryButtons(h).map((button) => button.title), [".cargo", repoDir]);
  assert.equal(h.$("changes-up").hidden, true);
  assert.equal(h.$("changes-diff").textContent, "");
  assert.equal(h.$("changes-directory-path").textContent, homeScope.path);
  directoryButton(h, ".cargo").dispatch("click");
  await settle();
  assert.deepEqual(directoryButtons(h).map((button) => button.title), ["registry"]);
  assert.equal(h.$("changes-files").children.length, 0);
  directoryButton(h, "registry").dispatch("click");
  await settle();
  assert.deepEqual(directoryButtons(h).map((button) => button.title), ["cache"]);
  const inventory = h.$("changes-files").children;
  assert.deepEqual(inventory.map((row) => row.textContent), ["CACHEDIR.TAG"]);
  const requests = h.calls.length;
  inventory[0].dispatch("click");
  assert.equal(h.calls.length, requests, "plain files remain inert");
  assert.ok(h.calls.slice(1).every(({ method, path }) => method === "GET" && path.startsWith(listPath())));
  assert.equal(h.context.sessionId, defaultId);
});

test("Changes directories: literal breadcrumbs navigate prefixes and Refresh and Retry preserve the dir", async () => {
  const nestedDir = repoDir + "/" + literalDir, nestedScope = { ...repoScope, label: literalDir, path: homeScope.path + "/" + nestedDir };
  const item = file("nested", "changed.txt"), repo = inDirectory(repoScope, [], repoDir, [literalDir]);
  const nested = inDirectory(nestedScope, [item], nestedDir, [], { directories_truncated: true });
  let fail = false;
  const h = await opened({ list: homeList, respond: ({ path }) => {
    if (path === scopesPath()) return reply(homeCatalog);
    if (path === dirListPath(repoDir) || path === dirListPath(repoDir, homeScope)) return reply(repo);
    if (path === scopedListPath(homeScope)) return reply(homeList);
    if (path === dirListPath(nestedDir, repoScope)) return fail ? reply({ error: "Directory unavailable" }, 400) : reply(nested);
  } });
  await settle();
  directoryButton(h, repoDir).dispatch("click");
  await settle();
  const folder = directoryButton(h, literalDir);
  assert.equal(folder.children[1].textContent, literalDir);
  assert.equal(folder.getAttribute("aria-label"), "Open directory " + literalDir);
  folder.dispatch("click");
  const nestedUrl = dirListPath(nestedDir, repoScope);
  assert.equal(h.calls.at(-1).path, nestedUrl);
  assert.match(nestedUrl, /rust_tools%2F.*%3C.*%26.*%23%3F%2B%25$/);
  await settle();
  assert.equal(h.$("changes-directory").title, nestedScope.path);
  h.click("changes-folders");
  assert.equal(h.$("changes-directories-warning").textContent, "Directory list truncated.");
  assert.deepEqual(breadcrumbButtons(h).map((button) => button.textContent), ["Root", repoDir, literalDir]);
  assert.equal(breadcrumbButtons(h).at(-1).getAttribute("aria-current"), "location");
  assert.equal(h.rows()[0].title, item.path);

  fail = true;
  h.click("changes-refresh");
  assert.equal(h.calls.at(-1).path, nestedUrl);
  await settle();
  assert.equal(h.$("changes-list-retry").hidden, false);
  assert.equal(h.$("changes-up").hidden, false);
  fail = false;
  h.click("changes-list-retry");
  assert.equal(h.calls.at(-1).path, nestedUrl);
  await settle();
  assert.equal(h.rows()[0].title, item.path);
  breadcrumbButtons(h)[1].dispatch("click");
  await settle();
  assert.equal(h.$("changes-directory").title, repoScope.path);
  assert.deepEqual(breadcrumbButtons(h).map((button) => button.textContent), ["Root", repoDir]);
  breadcrumbButtons(h)[0].dispatch("click");
  await settle();
  assert.equal(h.$("changes-directory").title, homeScope.path);
  assert.equal(h.$("changes-up").hidden, true);
});

test("Changes directories: navigation clears selection and rejects late list, diff, and root catalog replies", async () => {
  const item = file("same", "shared.txt", { staged_status: null, worktree_status: "M" });
  const root = inDirectory(homeScope, [item], "", [repoDir]), child = inDirectory(repoScope, [item], repoDir, []);
  const oldDetail = deferred(), oldCatalog = deferred(), oldList = deferred();
  let scans = 0, childReads = 0;
  const h = await opened({ list: root, respond: ({ path }) => {
    if (path === scopedListPath(homeScope)) return reply(root);
    if (path === scopesPath()) return scans++ ? reply(catalog(homeScope)) : oldCatalog.promise;
    if (path === sideDetailPath(root, item, "worktree")) return oldDetail.promise;
    if (path === dirListPath(repoDir, homeScope)) return childReads++ ? oldList.promise : reply(child);
  } }, commitsEnabled);
  await settle();
  const catalogRequest = h.calls.at(-1);
  stageRow(h, "unstaged").row.dispatch("click");
  assert.equal(stageRow(h, "unstaged").check.checked, true);
  const detailRequest = h.calls.at(-1);
  directoryButton(h, repoDir).dispatch("click");
  assert.equal(catalogRequest.signal.aborted, true);
  assert.equal(detailRequest.signal.aborted, true);
  oldDetail.resolve(reply(diff(root, item, { side: "worktree", diff: "+old directory\n" })));
  oldCatalog.resolve(reply(homeCatalog));
  await settle();
  assert.equal(h.$("changes-diff").textContent, "");
  assert.equal(h.$("changes-path").textContent, "File diff");
  assert.equal(h.$("changes-modes").hidden, false);
  assert.equal(stageRow(h, "unstaged").check.checked, false);
  assert.equal(stageRow(h, "unstaged").row.getAttribute("aria-current"), "false");

  h.click("changes-refresh");
  const listRequest = h.calls.at(-1);
  assert.equal(listRequest.path, dirListPath(repoDir, homeScope));
  h.click("changes-up");
  assert.equal(listRequest.signal.aborted, true);
  await settle();
  oldList.resolve(reply(inDirectory(repoScope, [file("late", "wrong.txt")], repoDir, [])));
  await settle();
  assert.equal(h.$("changes-directory").title, homeScope.path);
  assert.equal(stageRow(h, "unstaged").row.title, item.path);
  assert.equal(stageRow(h, "unstaged").check.checked, false);
  assert.equal(directoryButton(h, repoDir).hidden, false);
});

test("Changes directories: a linked worktree and a session switch both reset the dir", async () => {
  const linked = scope("wt-0123456789abcdef", "feature", { files: 1 });
  const root = inDirectory(homeScope, [file("root", "root.txt")], "", [repoDir]);
  const child = inDirectory(repoScope, [file("child", "child.txt")], repoDir, []);
  const worktree = inDirectory(linked, [file("linked", "linked.txt")], "", []);
  const nextId = "other/β";
  const h = await opened({ list: root, respond: ({ path }) => {
    if (path === scopesPath() || path === scopesPath(nextId)) return reply(catalog(homeScope, linked));
    if (path === scopedListPath(linked)) return reply(worktree);
    if (path === dirListPath(repoDir, homeScope)) return reply(child);
  } });
  await settle();
  directoryButton(h, repoDir).dispatch("click");
  await settle();
  assert.equal(h.$("changes-up").hidden, false);
  h.setScope(linked);
  assert.equal(h.calls.at(-1).path, scopedListPath(linked));
  await settle();
  assert.equal(h.$("changes-directory-nav").hidden, true);
  assert.equal(h.$("changes-directories").hidden, true);
  assert.equal(h.rows()[0].title, "linked.txt");
  h.setScope(homeScope);
  await settle();
  assert.equal(h.$("changes-up").hidden, true);
  directoryButton(h, repoDir).dispatch("click");
  await settle();
  assert.equal(h.$("changes-directory").title, repoScope.path);

  h.context.switchSession(nextId, false);
  assert.equal(h.$("changes").hidden, true);
  h.flushHistory();
  h.click("changesbtn");
  assert.equal(h.calls.at(-1).path, listPath(nextId));
  await settle();
  assert.equal(h.$("changes-directory").title, homeScope.path);
  assert.equal(h.$("changes-up").hidden, true);
});

const changesScopeKey = (sid = defaultId) => "serve.changesScope." + encodeURIComponent(sid);

test("Changes scope restores each session's pick before loading files and keeps it across tabs and Refresh", async () => {
  const storage = new Map(), other = "other/β?+%";
  const first = scope("linked/α?= +%", "feature"), second = scope("linked-other", "other feature");
  const available = catalog(mainScope, first, second), list = scopedManifest(mainScope, [file("current", "current.txt")]);
  const respond = ({ path }) => {
    if (path === scopesPath() || path === scopesPath(other)) return reply(available);
    if (path === scopedListPath(first)) return reply(scopedManifest(first, [file("first", "first.txt")]));
    if (path === scopedListPath(second, other)) return reply(scopedManifest(second, [file("second", "second.txt")]));
    if (path === commitsPath(first)) return reply(commitHistory(first, [headCommit], { branch: "feature" }));
  };
  const open = (options = {}) => opened({ storage, list, respond, ...options }, commitsEnabled);
  const h = await open();
  await settle();
  h.setScope(first);
  await settle();
  const otherView = await open({ sid: other });
  await settle();
  assert.equal(otherView.$("changes-scope").value, mainScope.id);
  otherView.setScope(second);
  await settle();

  const pending = deferred();
  let scanned = false;
  const restored = await open({ respond: (request) => {
    if (request.path === scopesPath() && !scanned) { scanned = true; return pending.promise; }
    return respond(request);
  } });
  assert.deepEqual(restored.calls.map((call) => call.path), ["/info", scopesPath()]);
  const initial = restored.calls.at(-1);
  restored.click("changes-refresh");
  assert.equal(initial.signal.aborted, true);
  await settle();
  pending.resolve(reply(catalog(mainScope, second)));
  await settle();
  assert.deepEqual(restored.calls.map((call) => call.path), ["/info", scopesPath(), scopesPath(), scopedListPath(first)]);
  assert.equal(restored.$("changes-scope").value, first.id);
  assert.deepEqual(restored.scopeOptions().map((option) => option.textContent), ["session repo (current)", first.label, second.label]);
  assert.equal(restored.rows()[0].title, "first.txt");
  restored.click("changes-refresh");
  await settle();
  assert.deepEqual(restored.calls.slice(-2).map((call) => call.path), [scopedListPath(first), scopesPath()]);
  await openCommitList(restored);
  assert.equal(restored.calls.at(-1).path, commitsPath(first));
  restored.click("changes-refresh");
  await settle();
  assert.deepEqual(restored.calls.slice(-2).map((call) => call.path), [commitsPath(first), scopesPath()]);
  restored.click("changes-mode-working");
  await settle();
  assert.equal(restored.rows()[0].title, "first.txt");

  const otherRestored = await open({ sid: other });
  await settle();
  assert.deepEqual(otherRestored.calls.map((call) => call.path), ["/info", scopesPath(other), scopedListPath(second, other)]);
  assert.equal(otherRestored.rows()[0].title, "second.txt");
  assert.equal(storage.get(changesScopeKey()), JSON.stringify(first.id));
  assert.equal(storage.get(changesScopeKey(other)), JSON.stringify(second.id));
});

test("Changes scope falls back silently and forgets an absent saved pick only after a complete scan", async () => {
  const saved = scope("remembered", "remembered worktree"), dirty = scope("other-dirty", "other dirty worktree", { files: 1 });
  const incomplete = { ...catalog(mainScope, dirty), truncated: true, reason: "Worktree scan timed out." };
  for (const [scan, keep] of [[reply(catalog(mainScope, dirty)), false], [reply(incomplete), true], [reply({}, 503), true]]) {
    const storage = new Map([[changesScopeKey(), JSON.stringify(saved.id)]]);
    let discovery = scan;
    const options = { storage, list: scopedManifest(mainScope), respond: ({ path }) => {
      if (path === scopesPath()) return discovery;
      if (path === scopedListPath(saved)) return reply(scopedManifest(saved, [file("remembered", "remembered.txt")]));
    } };
    const h = await opened(options);
    await settle();
    assert.deepEqual(h.calls.map((call) => call.path), ["/info", scopesPath(), listPath()]);
    assert.equal(h.$("changes-scope").value, mainScope.id);
    assert.equal(h.$("changes-scope-notice").hidden, true);
    assert.equal(h.$("changes-list-retry").hidden, true);
    assert.equal(storage.has(changesScopeKey()), keep);
    if (keep) {
      discovery = reply(catalog(mainScope, saved));
      const restored = await opened(options);
      await settle();
      assert.equal(restored.rows()[0].title, "remembered.txt");
    } else assert.equal(h.$("changes-scopes-status").hidden, true);
  }
});

test("Changes scope forgets a removed selection on Refresh and preserves the notice", async () => {
  const worktree = scope("linked", "feature");
  for (const unknownScope of [false, true]) {
    const storage = new Map(), list = scopedManifest(mainScope, [file("current", "current.txt")]);
    let removed = false;
    const options = { list, storage, respond: ({ path }) => {
      if (path === scopesPath()) return reply(removed ? catalog(mainScope) : catalog(mainScope, worktree));
      if (path === scopedListPath(worktree)) return removed && unknownScope
        ? reply({ code: "unknown_scope", error: "unknown changes scope" }, 400)
        : reply(scopedManifest(worktree, [file("linked", "linked.txt")]));
    } };
    const h = await opened(options);
    await settle();
    h.setScope(worktree);
    await settle();
    assert.equal(storage.get(changesScopeKey()), JSON.stringify(worktree.id));
    removed = true;
    h.click("changes-refresh");
    await settle();
    assert.equal(h.$("changes-scope").value, mainScope.id);
    assert.match(h.$("changes-scope-note").textContent, /feature is no longer available.*session directory/);
    assert.equal(h.rows()[0].title, "current.txt");
    assert.equal(storage.has(changesScopeKey()), false);
    const reopened = await opened(options);
    await settle();
    assert.deepEqual(reopened.calls.map((call) => call.path), ["/info", listPath(), scopesPath()]);
    assert.equal(reopened.$("changes-scope-notice").hidden, true);
  }
});

test("Changes scope ignores corrupt or empty preferences and replaces them on a pick", async () => {
  const worktree = scope("linked", "feature"), list = scopedManifest(mainScope, [file("current", "current.txt")]);
  for (const value of ["", "broken", '""', '"   "', "null", "17", JSON.stringify({ id: worktree.id }), JSON.stringify([worktree.id])]) {
    const storage = new Map([[changesScopeKey(), value]]);
    const h = await opened({ list, storage, respond: ({ path }) => {
      if (path === scopesPath()) return reply(catalog(mainScope, worktree));
      if (path === scopedListPath(worktree)) return reply(scopedManifest(worktree));
    } });
    await settle();
    assert.deepEqual(h.calls.map((call) => call.path), ["/info", listPath(), scopesPath()]);
    assert.equal(h.$("changes-scope").value, mainScope.id);
    assert.equal(h.$("changes-scope-notice").hidden, true);
    h.setScope(worktree);
    await settle();
    assert.equal(storage.get(changesScopeKey()), JSON.stringify(worktree.id));
  }
});

test("Changes scope remembers explicit current and never saves an automatic pick", async () => {
  const storage = new Map(), worktree = scope("linked", "feature", { files: 1, updated_at: 9 });
  const options = { storage, list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === scopesPath()) return reply(catalog(mainScope, worktree));
    if (path === scopedListPath(worktree)) return reply(scopedManifest(worktree, [file("linked", "linked.txt")]));
  } };
  const h = await opened(options);
  await settle();
  assert.equal(h.$("changes-scope").value, worktree.id);
  assert.equal(storage.has(changesScopeKey()), false);
  const before = h.calls.length;
  h.setScope(worktree);
  assert.equal(h.calls.length, before, "picking an already active scope does not reload it");
  assert.equal(storage.get(changesScopeKey()), JSON.stringify(worktree.id));
  h.click("changes-show-current");
  await settle();
  assert.equal(storage.get(changesScopeKey()), JSON.stringify(mainScope.id));
  const reopened = await opened(options);
  await settle();
  assert.deepEqual(reopened.calls.map((call) => call.path), ["/info", scopesPath(), listPath()]);
  assert.equal(reopened.$("changes-scope").value, mainScope.id);
  assert.equal(reopened.$("changes-scope-notice").hidden, true);
});

test("mobile browser Back aborts the file request, restores the list, then closes", async () => {
  const item = file("one", "first.txt"), list = manifest([item]), pending = deferred();
  const h = await opened({ phone: true, list, respond: ({ path }) => path === detailPath(list, item) ? pending.promise : undefined });
  await settle();
  assert.equal(h.$("changes-detail").hidden, true);
  h.rows()[0].dispatch("click");
  const detail = h.calls.at(-1);
  assert.equal(h.$("changes-listpane").hidden, true);
  assert.equal(h.$("changes-detail").hidden, false);
  assert.equal(h.document.activeElement, h.$("changes-back"));
  h.back();
  assert.equal(detail.signal.aborted, true);
  assert.equal(h.$("changes").hidden, false);
  assert.equal(h.$("changes-detail").hidden, true);
  assert.equal(h.document.activeElement, h.rows()[0]);
  pending.resolve(reply(diff(list, item, { diff: "@@ -1 +1 @@\n+stale\n" })));
  await settle();
  assert.equal(h.$("changes-diff").textContent, "");
  h.back();
  assert.equal(h.$("changes").hidden, true);
  assert.equal(h.document.activeElement, h.$("changesbtn"));
});

test("mobile in-app Back followed by Close consumes only the viewer's history entries", async () => {
  const item = file("one", "first.txt"), list = manifest([item]);
  const h = await opened({ phone: true, list, respond: ({ path }) => path === detailPath(list, item) ? reply(diff(list, item)) : undefined });
  await settle();
  h.rows()[0].dispatch("click");
  h.click("changes-back");
  assert.equal(h.$("changes-listpane").hidden, false);
  h.click("changes-close");
  assert.equal(h.$("changes").hidden, true);
  h.flushHistory();
  assert.equal(h.history.state.base, true);
  assert.equal(h.history.state.changes, undefined);
});

test("mobile refresh returns to the list when the selected file disappears", async () => {
  const item = file("one", "first.txt"), list = manifest([item]);
  let refreshed = false;
  const h = await opened({ phone: true, list, respond: ({ path }) => {
    if (path === detailPath(list, item)) return reply(diff(list, item));
    if (path === listPath() && refreshed) return reply(manifest([], { revision: "fresh" }));
  } });
  await settle();
  h.rows()[0].dispatch("click");
  assert.equal(h.history.state.changes.depth, 2);
  refreshed = true;
  h.click("changes-refresh");
  await settle();
  assert.equal(h.$("changes-listpane").hidden, false);
  assert.equal(h.$("changes-detail").hidden, true);
  assert.equal(h.$("changes-list-status").textContent, "No uncommitted changes");
  h.flushHistory();
  assert.equal(h.history.state.changes.depth, 1);
  h.back();
  assert.equal(h.$("changes").hidden, true);
});

test("Escape from mobile detail and close from loading desktop abort and restore focus", async () => {
  const item = file("one", "first.txt"), list = manifest([item]), pending = deferred();
  const h = await opened({ phone: true, list, respond: ({ path }) => path === detailPath(list, item) ? pending.promise : undefined });
  await settle();
  h.rows()[0].dispatch("click");
  assert.equal(h.key("Escape").defaultPrevented, true);
  assert.equal(h.calls.at(-1).signal.aborted, true);
  assert.equal(h.$("changes").hidden, true);
  assert.equal(h.document.activeElement, h.$("changesbtn"));
  h.flushHistory();
  assert.equal(h.history.state.changes, undefined);
  const laterList = deferred();
  const desktop = await opened({ respond: ({ path }) => path === listPath() ? laterList.promise : undefined });
  assert.equal(desktop.key("Tab").defaultPrevented, true);
  assert.equal(desktop.document.activeElement, desktop.$("changes-directory"));
  assert.equal(desktop.key("Tab").defaultPrevented, true);
  assert.equal(desktop.document.activeElement, desktop.$("changes-wrap"));
  assert.equal(desktop.key("Tab").defaultPrevented, true);
  assert.equal(desktop.document.activeElement, desktop.$("changes-detail-scroll"));
  desktop.click("changes-close");
  assert.equal(desktop.calls.at(-1).signal.aborted, true);
  laterList.resolve(reply(list));
  await settle();
  assert.equal(desktop.rows().length, 0);
  assert.equal(desktop.document.activeElement, desktop.$("changesbtn"));
});

test("session and connection switches abort and prevent stale data or capability", async () => {
  const pending = deferred();
  const h = await opened({ respond: ({ path }) => path === listPath() ? pending.promise : undefined });
  const previousRequest = h.calls.at(-1);
  h.context.switchSession("other", false);
  assert.equal(previousRequest.signal.aborted, true);
  assert.equal(h.$("changes").hidden, true);
  h.flushHistory();
  h.click("changesbtn");
  await settle();
  assert.deepEqual(h.calls.slice(-2).map((call) => call.path), [listPath("other"), scopesPath("other")]);
  pending.resolve(reply(manifest([file("stale", "stale.txt")])));
  await settle();
  assert.equal(h.rows().length, 0);
  h.context.store.base = "https://older.example.invalid";
  h.window.dispatch("storage", { key: "serve.base" });
  assert.equal(h.$("changes").hidden, true);
  assert.equal(h.$("changesbtn").hidden, true);
  await h.info({});
  assert.equal(h.$("changesbtn").hidden, true);
});

test("older /info responses cannot re-enable a capability removed by the latest response", async () => {
  const pending = deferred();
  let calls = 0;
  const h = harness({ respond: ({ path }) => path === "/info" && calls++ === 0 ? pending.promise : undefined });
  const oldInfo = h.info();
  await h.info({ features: { changes: false } });
  pending.resolve(reply(enabled));
  await oldInfo;
  assert.equal(h.$("changesbtn").hidden, true);
});

test("an empty current scope stays put and reports the dirty worktree without naming it", async () => {
  const worktree = scope("evidence-id", "agent-evidence-b68a1a14", { files: 1 });
  const item = file("one", "first.txt"), list = scopedManifest(mainScope);
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(catalog(mainScope, worktree));
    if (path === scopedListPath(worktree)) return reply(scopedManifest(worktree, [item]));
  } });
  await settle();
  assert.deepEqual(h.calls.map((call) => call.path), ["/info", listPath(), scopesPath()]);
  assert.equal(h.$("changes-scope-control").hidden, false);
  assert.equal(h.$("changes-scope").value, mainScope.id);
  assert.equal(h.rows().length, 0);
  assert.equal(h.$("changes-scope-notice").hidden, true);
  assert.equal(h.$("changes-list-status").textContent, "No uncommitted changes in session repo. 1 other worktree has changes.");
  const choices = h.$("changes-scope-choices");
  assert.equal(choices.hidden, true);
  assert.equal(choices.children.length, 0);
  assert.doesNotMatch(choices.textContent, /agent-evidence-b68a1a14/);
  assert.doesNotMatch(h.$("changes-list-scroll").textContent, /agent-evidence-b68a1a14/);
  // The top picker remains the way to reach the dirty worktree.
  h.setScope(worktree);
  await settle();
  assert.equal(h.calls.at(-1).path, scopedListPath(worktree));
  assert.equal(h.$("changes-scope").value, worktree.id);
  assert.equal(h.rows().length, 1);
  assert.equal(choices.hidden, true);
});

test("a generated release-source worktree is offered but not selected by default", async () => {
  const generated = { ...scope("generated", "agent-evidence", { files: 4, updated_at: 99 }), path: "/repo/bin/.release-sources/agent-evidence" };
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) =>
    path === scopesPath() ? reply(catalog(mainScope, generated)) : undefined });
  await settle();
  assert.equal(h.$("changes-scope").value, mainScope.id);
  assert.equal(h.calls.some((call) => call.path === scopedListPath(generated)), false);
});

test("switching worktrees clears the previous commit draft", async () => {
  const info = { features: { changes: true, changes_commits: true, changes_commit: true } };
  const newer = scope("newer", "newer worktree", { files: 1, updated_at: 9 });
  const storage = new Map([["serve.changesScope." + encodeURIComponent(defaultId), JSON.stringify(mainScope.id)]]);
  const h = await opened({ storage, list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === scopesPath()) return reply(catalog(mainScope, newer));
    if (path === scopedListPath(newer)) return reply(scopedManifest(newer, [file("one", "one.txt")]));
  } }, info);
  const message = await openCommitPanel(h);
  setCommitDraft(message, "draft for the current worktree");
  h.setScope(newer);
  await settle();
  assert.equal(h.$("changes-scope").value, newer.id);
  assert.equal(h.$("changes-commit-message").value, "");
  assert.equal(h.$("changes-commit-toggle").getAttribute("aria-expanded"), "false");
});

test("multiple dirty worktrees are summarized without naming them and the picker still switches", async () => {
  const first = scope("first", "first worktree", { files: 1 }), second = scope("second", "second worktree", { files: 2 });
  const clean = scope("clean", "clean worktree");
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === scopesPath()) return reply(catalog(mainScope, first, clean, second));
    if (path === scopedListPath(second)) return reply(scopedManifest(second, [file("chosen", "picked.txt")]));
  } });
  await settle();
  assert.deepEqual(h.calls.map((call) => call.path), ["/info", listPath(), scopesPath()]);
  const choices = h.$("changes-scope-choices");
  assert.equal(choices.hidden, true);
  assert.equal(choices.children.length, 0);
  assert.match(h.$("changes-list-status").textContent, /Choose a worktree with changes/);
  assert.doesNotMatch(h.$("changes-list-scroll").textContent, /first worktree|second worktree/);
  assert.deepEqual(h.scopeOptions().map((option) => option.value), [mainScope.id, clean.id, first.id, second.id]);
  h.setScope(second);
  await settle();
  assert.equal(h.calls.at(-1).path, scopedListPath(second));
  assert.equal(h.$("changes-scope").value, second.id);
  assert.equal(h.rows()[0].title, "picked.txt");
  assert.equal(choices.hidden, true);
  assert.equal(h.document.activeElement, h.$("changes-scope"));
});

test("scope changes abort list and diff requests and cannot retain a shared file ID across scopes", async () => {
  const worktree = scope("feature/α?= +%", "feature", { files: 1 });
  const item = file("same/id", "shared.txt");
  const list = scopedManifest(mainScope, [item]), worktreeList = scopedManifest(worktree, [item]);
  const staleDiff = deferred(), staleList = deferred();
  let currentDiffs = 0;
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(catalog({ ...mainScope, changed: true, files: 1 }, worktree));
    if (path === scopedListPath(worktree)) return reply(worktreeList);
    if (path === scopedListPath(mainScope)) return staleList.promise;
    if (path === detailPath(list, item)) return ++currentDiffs === 1
      ? reply(diff(list, item, { diff: "+current\n" })) : staleDiff.promise;
    if (path === detailPath(worktreeList, item)) return reply(diff(worktreeList, item, { diff: "+worktree\n" }));
  } });
  await settle();
  h.rows()[0].dispatch("click");
  assert.equal(h.calls.at(-1).path, detailPath(list, item));
  await settle();
  assert.equal(h.$("changes-diff").textContent, "+current\n");
  h.rows()[0].dispatch("click");
  const previousDiff = h.calls.at(-1);
  h.setScope(worktree);
  assert.equal(previousDiff.signal.aborted, true);
  assert.equal(h.$("changes").hidden, false);
  assert.equal(h.$("changes-diff").textContent, "");
  assert.equal(h.$("changes-path").textContent, "File diff");
  assert.equal(h.calls.at(-1).path, scopedListPath(worktree));
  await settle();
  assert.equal(h.rows()[0].getAttribute("aria-current"), "false");
  h.rows()[0].dispatch("click");
  assert.equal(h.calls.at(-1).path, detailPath(worktreeList, item));
  staleDiff.resolve(reply(diff(list, item, { diff: "+stale\n" })));
  await settle();
  assert.equal(h.$("changes-diff").textContent, "+worktree\n");
  h.setScope(mainScope);
  const previousList = h.calls.at(-1);
  assert.equal(previousList.path, scopedListPath(mainScope));
  h.setScope(worktree);
  assert.equal(previousList.signal.aborted, true);
  staleList.resolve(reply(scopedManifest(mainScope, [file("stale", "stale.txt")])));
  await settle();
  assert.equal(h.$("changes-scope").value, worktree.id);
  assert.deepEqual(h.rows().map((row) => row.title), [item.path]);
});

test("refresh preserves the worktree and mobile detail until the scope vanishes, then returns to current", async () => {
  const worktree = scope("alternate", "feature", { files: 1, updated_at: 9 });
  const item = file("first-id", "worktree.txt"), nextItem = file("next-id", item.path);
  const worktreeList = scopedManifest(worktree, [item]);
  const refreshed = scopedManifest(worktree, [nextItem], { revision: "next" });
  const currentItem = file("current", "current.txt");
  let vanish = false, worktreeLoads = 0;
  const h = await opened({ phone: true, list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === listPath() && vanish) return reply(scopedManifest(mainScope, [currentItem]));
    if (path === scopesPath()) return reply(vanish ? catalog(mainScope) : catalog(mainScope, worktree));
    if (path === scopedListPath(worktree)) return vanish ? reply({ error: "Unknown scope" }, 400)
      : reply(++worktreeLoads === 1 ? worktreeList : refreshed);
    if (path === detailPath(worktreeList, item)) return reply(diff(worktreeList, item));
    if (path === detailPath(refreshed, nextItem)) return reply(diff(refreshed, nextItem, { diff: "+refreshed\n" }));
  } });
  await settle();
  h.rows()[0].dispatch("click");
  assert.equal(h.history.state.changes.depth, 2);
  h.click("changes-refresh");
  await settle();
  assert.deepEqual(h.calls.slice(-3).map((call) => call.path), [scopedListPath(worktree), detailPath(refreshed, nextItem), scopesPath()]);
  assert.equal(h.$("changes-detail").hidden, false);
  assert.equal(h.$("changes-diff").textContent, "+refreshed\n");
  vanish = true;
  h.click("changes-refresh");
  await settle();
  h.flushHistory();
  assert.deepEqual(h.calls.slice(-3).map((call) => call.path), [scopedListPath(worktree), listPath(), scopesPath()]);
  assert.equal(h.$("changes").hidden, false);
  assert.equal(h.$("changes-detail").hidden, true);
  assert.equal(h.$("changes-scope-control").hidden, true);
  assert.equal(h.$("changes-list-retry").hidden, true);
  assert.equal(h.rows()[0].title, currentItem.path);
  assert.match(h.$("changes-scope-note").textContent, /feature is no longer available.*session directory/);
  assert.equal(h.history.state.changes.depth, 1);
  h.back();
  assert.equal(h.$("changes").hidden, true);
  assert.equal(h.document.activeElement, h.$("changesbtn"));
});

test("the labeled scope picker is in the desktop Tab loop", async () => {
  const worktree = scope("alternate", "another worktree");
  const list = scopedManifest(mainScope, [file("one", "first.txt")]);
  const h = await opened({ list, respond: ({ path }) => path === scopesPath() ? reply(catalog(mainScope, worktree)) : undefined });
  await settle();
  const picker = h.$("changes-scope");
  assert.equal(h.$("changes-scope-label").getAttribute("for"), "changes-scope");
  for (const stop of [h.$("changes-root"), h.$("changes-directory"), picker, h.rows()[0]]) {
    assert.equal(h.key("Tab").defaultPrevented, true);
    assert.equal(h.document.activeElement, stop);
  }
  for (const stop of [picker, h.$("changes-directory"), h.$("changes-root"), h.$("changes-close")]) {
    h.key("Tab", { shiftKey: true });
    assert.equal(h.document.activeElement, stop);
  }
});

test("slow or failed scope discovery does not block a nonempty list or its diff", async () => {
  const item = file("one", "first.txt"), list = scopedManifest(mainScope, [item]);
  const pendingScopes = deferred();
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return pendingScopes.promise;
    if (path === detailPath(list, item)) return reply(diff(list, item, { diff: "+visible\n" }));
  } });
  await settle();
  const lookup = h.calls.at(-1);
  assert.equal(lookup.path, scopesPath());
  assert.equal(h.rows().length, 1);
  h.rows()[0].dispatch("click");
  await settle();
  assert.equal(lookup.signal.aborted, false);
  pendingScopes.resolve(reply({ error: "Scope discovery failed" }, 500));
  await settle();
  assert.equal(h.$("changes-diff").textContent, "+visible\n");
  assert.equal(h.$("changes-list-retry").hidden, true);
  assert.equal(h.$("changes-scope-control").hidden, true);
});

test("an empty truncated file list does not auto-select a dirty worktree", async () => {
  const worktree = scope("alternate", "another worktree", { files: 1 });
  const list = scopedManifest(mainScope, [], { truncated: true, reason: "File list limit reached." });
  const h = await opened({ list, respond: ({ path }) => path === scopesPath() ? reply(catalog(mainScope, worktree)) : undefined });
  await settle();
  assert.deepEqual(h.calls.map((call) => call.path), ["/info", listPath(), scopesPath()]);
  assert.equal(h.$("changes-scope").value, mainScope.id);
  assert.equal(h.$("changes-list-status").textContent, "No files could be listed.");
  assert.equal(h.$("changes-list-warning").textContent, "File list truncated. File list limit reached.");
  assert.equal(h.$("changes-scope-notice").hidden, true);
});

test("a truncated worktree catalog never auto-selects but keeps known worktrees selectable", async () => {
  const worktree = scope("alternate", "another worktree", { files: 1 });
  const item = file("one", "worktree.txt");
  const partial = { ...catalog(mainScope, worktree), truncated: true, reason: "Worktree scan timed out." };
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === scopesPath()) return reply(partial);
    if (path === scopedListPath(worktree)) return reply(scopedManifest(worktree, [item]));
  } });
  await settle();
  assert.deepEqual(h.calls.map((call) => call.path), ["/info", listPath(), scopesPath()]);
  assert.equal(h.$("changes-scope").value, mainScope.id);
  assert.equal(h.$("changes-scope-control").hidden, false);
  assert.equal(h.$("changes-scope-notice").hidden, true);
  assert.match(h.$("changes-scopes-status").textContent, /Worktree scan incomplete.*timed out/);
  h.setScope(worktree);
  await settle();
  assert.equal(h.calls.at(-1).path, scopedListPath(worktree));
  assert.equal(h.$("changes-scope").value, worktree.id);
  assert.equal(h.rows()[0].title, item.path);
});

test("only a complete refreshed catalog missing the selected worktree returns to the session directory", async () => {
  const worktree = scope("alternate", "feature", { files: 1, updated_at: 9 });
  const oldItem = file("alternate-file", "worktree.txt"), currentItem = file("current-file", "current.txt");
  const worktreeList = scopedManifest(worktree, [oldItem]);
  let currentList = scopedManifest(mainScope), nextCatalog = reply(catalog(mainScope, worktree));
  const h = await opened({ phone: true, respond: ({ path }) => {
    if (path === listPath()) return reply(currentList);
    if (path === scopesPath()) return nextCatalog;
    if (path === scopedListPath(worktree)) return reply(worktreeList);
    if (path === detailPath(worktreeList, oldItem)) return reply(diff(worktreeList, oldItem, { diff: "+old\n" }));
  } });
  await settle();
  h.rows()[0].dispatch("click");
  assert.equal(h.history.state.changes.depth, 2);
  const picker = h.$("changes-scope");
  nextCatalog = reply({ ...catalog(mainScope), truncated: true });
  h.click("changes-refresh");
  await settle();
  assert.equal(picker.value, worktree.id);
  assert.ok(h.scopeOptions().some((option) => option.value === worktree.id));
  assert.equal(h.$("changes-detail").hidden, false);
  assert.equal(h.$("changes-diff").textContent, "+old\n");
  assert.doesNotMatch(h.$("changes-scope-note").textContent, /no longer available/);

  const pendingCatalog = deferred(), beforeRefresh = h.calls.length;
  nextCatalog = pendingCatalog.promise;
  currentList = scopedManifest(mainScope, [currentItem]);
  h.click("changes-refresh");
  await settle();
  assert.equal(h.rows()[0].title, oldItem.path);
  assert.equal(h.$("changes-diff").textContent, "+old\n");
  pendingCatalog.resolve(reply(catalog(mainScope)));
  await settle();
  h.flushHistory();
  assert.deepEqual(h.calls.slice(beforeRefresh).map((call) => call.path),
    [scopedListPath(worktree), detailPath(worktreeList, oldItem), scopesPath(), listPath()]);
  assert.equal(picker.value, mainScope.id);
  assert.equal(h.$("changes-scope-control").hidden, true);
  assert.equal(h.$("changes-listpane").hidden, false);
  assert.equal(h.$("changes-detail").hidden, true);
  assert.equal(h.$("changes-diff").textContent, "");
  assert.deepEqual(h.rows().map((row) => row.title), [currentItem.path]);
  assert.match(h.$("changes-scope-note").textContent, /feature is no longer available.*session directory/);
  assert.equal(h.history.state.changes.depth, 1);
});

test("a 503 on refresh collapses the picker and Retry only rediscovers worktrees", async () => {
  const first = scope("first", "first worktree", { files: 1 }), second = scope("second", "second worktree", { files: 2 });
  const fresh = scope("fresh", "fresh worktree", { files: 1 });
  let nextCatalog = reply(catalog(mainScope, first, second));
  const h = await opened({ phone: true, list: scopedManifest(mainScope), respond: ({ path }) => path === scopesPath() ? nextCatalog : undefined });
  await settle();
  const picker = h.$("changes-scope"), choices = h.$("changes-scope-choices");
  assert.equal(choices.hidden, true);
  picker.focus();
  nextCatalog = reply({ error: "Worktree discovery temporarily unavailable." }, 503);
  h.click("changes-refresh");
  await settle();
  assert.deepEqual(h.calls.slice(-2).map((call) => call.path), [scopedListPath(mainScope), scopesPath()]);
  assert.deepEqual(h.scopeOptions().map((option) => option.value), [mainScope.id]);
  assert.equal(h.$("changes-scope-control").hidden, true);
  assert.equal(choices.hidden, true);
  assert.equal(choices.children.length, 0);
  assert.equal(h.$("changes-list-status").textContent, "No uncommitted changes");
  assert.equal(h.$("changes-count").textContent, "0");
  assert.equal(h.$("changes-list-retry").hidden, true);
  assert.equal(h.document.activeElement, h.$("changes-refresh"));

  const status = h.$("changes-scopes-status"), retry = h.$("changes-scopes-retry");
  assert.equal(status.getAttribute("role"), "status");
  assert.match(status.textContent, /Could not discover worktrees.*503.*temporarily unavailable/);
  assert.equal(retry.getAttribute("aria-describedby"), "changes-scopes-status");
  h.$("changes-root").focus();
  assert.equal(h.key("Tab").defaultPrevented, true);
  assert.equal(h.document.activeElement, h.$("changes-directory"));
  assert.equal(h.key("Tab").defaultPrevented, true);
  assert.equal(h.document.activeElement, retry);
  const pendingRetry = deferred(), beforeRetry = h.calls.length;
  nextCatalog = pendingRetry.promise;
  h.click("changes-scopes-retry");
  assert.equal(h.document.activeElement, h.$("changes-refresh"));
  assert.equal(h.$("changes-list-status").textContent, "No uncommitted changes");
  assert.equal(h.$("changes-count").textContent, "0");
  pendingRetry.resolve(reply(catalog(mainScope, fresh)));
  await settle();
  assert.deepEqual(h.calls.slice(beforeRetry).map((call) => call.path), [scopesPath()]);
  assert.equal(status.hidden, true);
  assert.equal(retry.hidden, true);
  assert.equal(h.$("changes-scope-control").hidden, false);
  assert.equal(picker.value, mainScope.id);
  assert.deepEqual(h.scopeOptions().map((option) => option.value), [mainScope.id, fresh.id]);
});

test("a stale scope catalog is aborted on session switch and cannot auto-select in the new session", async () => {
  const pendingScopes = deferred();
  const worktree = scope("stale", "old worktree", { files: 1 });
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => path === scopesPath() ? pendingScopes.promise : undefined });
  await settle();
  const lookup = h.calls.at(-1);
  assert.equal(lookup.path, scopesPath());
  h.context.switchSession("other", false);
  assert.equal(lookup.signal.aborted, true);
  assert.equal(h.$("changes").hidden, true);
  h.flushHistory();
  h.click("changesbtn");
  pendingScopes.resolve(reply(catalog(mainScope, worktree)));
  await settle();
  assert.deepEqual(h.calls.slice(-2).map((call) => call.path), [listPath("other"), scopesPath("other")]);
  assert.equal(h.$("changes-list-status").textContent, "No uncommitted changes");
  assert.equal(h.$("changes-scope-control").hidden, true);
});

test("Committed lists the selected worktree's commits with local times, subject, branch, and HEAD", async () => {
  const worktree = scope("linked/α?+%", "linked worktree", { files: 1 });
  const item = file("one", "working.txt");
  const h = await opened({ list: scopedManifest(mainScope, [item]), respond: ({ path }) => {
    if (path === scopesPath()) return reply(catalog(mainScope, worktree));
    if (path === scopedListPath(worktree)) return reply(scopedManifest(worktree, [item]));
    if (path === commitsPath(worktree)) return reply(commitHistory(worktree, [headCommit, olderCommit], { branch: "feature/notes" }));
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [olderCommit], { branch: null }));
  } }, commitsEnabled);
  await settle();
  assert.equal(h.$("changes-origin-label").textContent, "Working tree · uncommitted");
  assert.equal(h.$("changes-modes").hidden, false);
  h.setScope(worktree);
  await settle();
  h.$("changes-mode-working").focus();
  h.key("Tab");
  const committed = h.$("changes-mode-committed");
  assert.equal(h.document.activeElement, committed);
  assert.equal(committed.getAttribute("type"), "button");
  assert.equal(h.key("Enter").defaultPrevented, undefined);
  await openCommitList(h);
  const request = h.calls.at(-1);
  assert.deepEqual([request.method, request.path, request.headers.Authorization, request.cache],
    ["GET", commitsPath(worktree), "Bearer " + token, "no-store"]);
  assert.equal(committed.getAttribute("aria-pressed"), "true");
  assert.equal(h.$("changes-scope").value, worktree.id);
  assert.equal(h.$("changes-branch").textContent, "feature/notes");
  assert.equal(h.$("changes-root").textContent, worktree.label);
  assert.equal(h.$("changes-files").hidden, true);
  assert.equal(h.rows().length, 0);
  assert.equal(h.$("changes-detail").hidden, true);
  assert.equal(h.commitRows().length, 2);
  const [id, subject, meta] = h.commitRows()[0].children, [time, head] = meta.children;
  assert.deepEqual([id.tagName, id.type, id.textContent, id.title], ["button", "button", "ab123cd", headCommit.id]);
  assert.equal(subject.textContent, headCommit.subject);
  const date = new Date(headCommit.committed_at * 1000);
  assert.deepEqual([time.tagName, time.textContent, time.getAttribute("datetime")], ["time", date.toLocaleString(), date.toISOString()]);
  assert.deepEqual([head.textContent, head.hidden, h.commitRows()[1].children[2].children[1].hidden], ["HEAD", false, true]);
  h.setScope(mainScope);
  await settle();
  assert.equal(h.calls.at(-1).path, commitsPath(mainScope));
  assert.equal(h.$("changes-branch").textContent, "detached HEAD");
  assert.equal(h.commitRows()[0].children[0].title, olderCommit.id);
});

test("a commit ID lists all files, opens one text diff, and Back restores scroll and focus", async () => {
  const raw = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1 +1 @@\n-old\n+<new>\n";
  const second = "diff --git a/b b/b\n--- a/b\n+++ b/b\n@@ -0,0 +1 @@\n+second\n";
  const files = [commitFile("image", "assets/banner.png", { binary: true, additions: null, deletions: null }),
    commitFile("a/α?+%", "a"), commitFile("b", "b", { status: "added" })];
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [headCommit, olderCommit]));
    if (path === commitFilesPath(mainScope, headCommit)) return reply(commitFiles(mainScope, headCommit, files));
    if (path === commitFilePath(mainScope, headCommit, files[1])) return reply(commitFileDiff(mainScope, headCommit, files[1], { diff: raw }));
    if (path === commitFilePath(mainScope, headCommit, files[2])) return reply(commitFileDiff(mainScope, headCommit, files[2], { diff: second }));
  } }, commitsEnabled);
  await settle();
  await openCommitList(h);
  const before = [...h.commitRows()], id = before[0].children[0];
  const title = h.$("changes-list-title"), count = h.$("changes-count");
  assert.equal(title.textContent, "Commits");
  assert.equal(count.textContent, "2");
  assert.equal(h.calls.some((call) => call.path === commitPath(mainScope, headCommit)), false);
  h.$("changes-directory").focus();
  h.key("Tab");
  assert.equal(h.document.activeElement, h.$("changes-branch"));
  h.key("Tab");
  assert.equal(h.document.activeElement, id);
  // Native buttons activate with Space; the fixture dispatches the resulting click.
  assert.equal(h.key(" ").defaultPrevented, undefined);
  const start = h.calls.length;
  h.$("changes-list-scroll").scrollTop = 80;
  id.dispatch("click");
  assert.equal(h.calls.at(-1).path, commitFilesPath(mainScope, headCommit));
  assert.equal(h.$("changes-listpane").hidden, true);
  assert.equal(h.$("changes-detail").hidden, false);
  assert.equal(title.textContent, "Commit files");
  assert.equal(count.hidden, true, "the history count clears while files load");
  assert.equal(h.$("changes-commits-back").textContent, "Back to commits");
  assert.equal(h.document.activeElement, h.$("changes-commits-back"));
  await settle();
  assert.deepEqual(h.calls.slice(start).map(({ path }) => path), [commitFilesPath(mainScope, headCommit), commitFilePath(mainScope, headCommit, files[1])]);
  assert.equal(h.calls.some(({ path }) => path === commitPath(mainScope, headCommit)), false, "the combined endpoint remains unused");
  assert.equal(h.$("changes-commit-id").textContent, "ab123cd");
  assert.equal(h.$("changes-commit-subject").textContent, headCommit.subject);
  assert.equal(h.$("changes-commit-subject").tagName, "strong");
  assert.equal(h.$("changes-commit-base").textContent, "Compared with first parent " + olderCommit.id.slice(0, 7));
  assert.equal(count.textContent, "3");
  const filesPane = h.$("changes-commit-files-pane");
  for (const node of [title, count]) {
    assert.equal(filesPane.contains(node), true);
    assert.equal(node.closest("[hidden]"), null);
  }
  assert.equal(h.$("changes-path").textContent, "a");
  const rows = commitFileRows(h);
  assert.deepEqual(rows.map((row) => row.title), files.map((file) => file.path));
  assert.deepEqual(rows.map((row) => row.getAttribute("aria-current")), ["false", "true", "false"]);
  assert.match(rows[0].textContent, /Binary/);
  assert.doesNotMatch(rows[0].textContent, /null|undefined|\+/);
  assert.equal(h.$("changes-diff").textContent, raw);
  assert.deepEqual(h.$("changes-diff").children.filter((line) => line.tagName === "span").map((line) => line.className),
    ["changes-line meta", "changes-line meta", "changes-line meta", "changes-line hunk", "changes-line del", "changes-line add"]);
  for (const row of rows) {
    h.key("Tab");
    assert.equal(h.document.activeElement, row, "the file list follows Back in the Tab loop");
    assert.equal(row.type, "button");
    assert.equal(h.key("Enter").defaultPrevented, undefined);
    assert.equal(h.key(" ").defaultPrevented, undefined);
  }
  const beforePick = h.calls.length;
  rows[2].dispatch("click");
  await settle();
  assert.deepEqual(h.calls.slice(beforePick).map(({ path }) => path), [commitFilePath(mainScope, headCommit, files[2])]);
  assert.equal(h.$("changes-diff").textContent, second, "selecting another file replaces the patch");
  assert.equal(h.$("changes-path").textContent, "b");
  assert.deepEqual(rows.map((row) => row.getAttribute("aria-current")), ["false", "false", "true"]);
  h.key("Tab");
  assert.equal(h.document.activeElement, h.$("changes-wrap"));
  h.key("Tab");
  assert.equal(h.document.activeElement, h.$("changes-detail-scroll"));
  for (const stop of [h.$("changes-mode-working"), h.$("changes-mode-committed"), h.$("changes-refresh")]) {
    h.key("Tab");
    assert.equal(h.document.activeElement, stop);
  }
  assert.equal(h.$("changes-sync").hidden, true);
  const requests = h.calls.length;
  h.$("changes-list-scroll").scrollTop = 0;
  h.click("changes-commits-back");
  h.flushHistory();
  assert.equal(h.calls.length, requests);
  assert.equal(h.$("changes-listpane").hidden, false);
  assert.equal(h.$("changes-detail").hidden, true);
  assert.equal(title.textContent, "Commits");
  assert.equal(count.textContent, "2");
  for (const node of [title, count]) assert.equal(h.$("changes-listpane").contains(node), true);
  assert.equal(h.$("changes-diff").textContent, "");
  assert.deepEqual(h.commitRows(), before);
  assert.equal(h.$("changes-list-scroll").scrollTop, 80);
  assert.equal(commitFileRows(h).length, 0);
  assert.equal(h.document.activeElement, id);
});

test("commit files: Refresh retains the selected ID and falls back to the first text file when it disappears", async () => {
  const binary = commitFile("image", "image.png", { binary: true, additions: null, deletions: null });
  const first = commitFile("first", "first.txt"), selected = commitFile("selected", "selected.txt");
  let files = [binary, first, selected], scans = 0;
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [headCommit]));
    if (path === commitFilesPath(mainScope, headCommit)) { scans++; return reply(commitFiles(mainScope, headCommit, files)); }
    const item = files.find((file) => path === commitFilePath(mainScope, headCommit, file));
    if (item) return reply(commitFileDiff(mainScope, headCommit, item, { diff: "@@ -0,0 +1 @@\n+" + item.id + " scan " + scans + "\n" }));
  } }, commitsEnabled);
  await settle();
  await openCommitList(h);
  h.commitRows()[0].children[0].dispatch("click");
  await settle();
  commitFileRows(h)[2].dispatch("click");
  await settle();
  commitFileRows(h)[2].focus();
  files = [binary, selected, first].map((item) => ({ ...item }));
  const start = h.calls.length;
  h.click("changes-refresh");
  assert.equal(commitFileRows(h).length, 0);
  assert.equal(h.$("changes-diff").textContent, "");
  await settle();
  assert.deepEqual(h.calls.slice(start).map(({ path }) => path), [commitFilesPath(mainScope, headCommit), commitFilePath(mainScope, headCommit, selected)]);
  assert.equal(commitFileRows(h)[1].getAttribute("aria-current"), "true");
  assert.equal(h.document.activeElement, commitFileRows(h)[1]);
  assert.match(h.$("changes-diff").textContent, /selected scan 2/);
  files = [binary, first];
  const fallback = h.calls.length;
  h.click("changes-refresh");
  await settle();
  assert.deepEqual(h.calls.slice(fallback).map(({ path }) => path), [commitFilesPath(mainScope, headCommit), commitFilePath(mainScope, headCommit, first)]);
  assert.equal(commitFileRows(h)[1].getAttribute("aria-current"), "true");
  assert.match(h.$("changes-diff").textContent, /first scan 3/);
});

test("commit files: opaque manifest cursors load all pages before requesting exactly one text diff", async () => {
  const binary = commitFile("binary", "image.png", { binary: true, additions: null, deletions: null });
  const text = commitFile("text/α+%", "docs/notes.txt"), cursor = "opaque/α?= +%";
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [headCommit]));
    if (path === commitFilesPath(mainScope, headCommit)) return reply(commitFiles(mainScope, headCommit, [binary], { total_files: 2, next_cursor: cursor }));
    if (path === commitFilesPath(mainScope, headCommit, "", cursor)) return reply(commitFiles(mainScope, headCommit, [text], { total_files: 2 }));
    if (path === commitFilePath(mainScope, headCommit, text)) return reply(commitFileDiff(mainScope, headCommit, text, { diff: "+only text\n" }));
  } }, commitsEnabled);
  await settle();
  await openCommitList(h);
  const start = h.calls.length;
  h.commitRows()[0].children[0].dispatch("click");
  await settle();
  assert.deepEqual(h.calls.slice(start).map(({ path }) => path), [commitFilesPath(mainScope, headCommit),
    commitFilesPath(mainScope, headCommit, "", cursor), commitFilePath(mainScope, headCommit, text)]);
  assert.deepEqual(commitFileRows(h).map((row) => row.title), [binary.path, text.path]);
  assert.equal(h.$("changes-count").textContent, "2");
  assert.equal(h.$("changes-diff").textContent, "+only text\n");
});

test("commit files: the truncated total and commit history counts follow detail, Back, and Refresh", async () => {
  const item = commitFile("one", "one.txt");
  let historyLoads = 0;
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === commitsPath(mainScope)) return reply(++historyLoads === 1
      ? commitHistory(mainScope, [headCommit], { truncated: true }) : commitHistory(mainScope, []));
    if (path === commitFilesPath(mainScope, headCommit)) return reply(commitFiles(mainScope, headCommit, [item], { total_files: 207, truncated: true }));
    if (path === commitFilePath(mainScope, headCommit, item)) return reply(commitFileDiff(mainScope, headCommit, item));
  } }, commitsEnabled);
  await settle();
  await openCommitList(h);
  const title = h.$("changes-list-title"), count = h.$("changes-count");
  assert.equal(count.textContent, "1+");
  h.commitRows()[0].children[0].dispatch("click");
  await settle();
  assert.equal(title.textContent, "Commit files");
  assert.equal(count.textContent, "207+");
  assert.equal(commitFileRows(h).length, 1);
  h.click("changes-commits-back");
  h.flushHistory();
  assert.equal(title.textContent, "Commits");
  assert.equal(count.textContent, "1+");
  h.click("changes-refresh");
  assert.equal(title.textContent, "Commits");
  assert.equal(count.hidden, true);
  await settle();
  assert.equal(count.textContent, "0");
  assert.equal(count.hidden, false);
});

for (const changeScope of [false, true]) test("commit files: a late manifest cannot restore the previous " + (changeScope ? "worktree" : "commit"), async () => {
  const pending = deferred(), linked = scope("linked", "linked worktree");
  const target = changeScope ? linked : mainScope, current = commitFile("current", "current.txt");
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === scopesPath()) return reply(catalog(mainScope, linked));
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [headCommit, olderCommit]));
    if (path === commitsPath(linked)) return reply(commitHistory(linked, [olderCommit]));
    if (path === commitFilesPath(mainScope, headCommit)) return { ...reply(null), json: () => pending.promise };
    if (path === commitFilesPath(target, olderCommit)) return reply(commitFiles(target, olderCommit, [current], { base: "root", base_id: null }));
    if (path === commitFilePath(target, olderCommit, current)) return reply(commitFileDiff(target, olderCommit, current,
      { base: "root", base_id: null, diff: "+current\n" }));
  } }, commitsEnabled);
  await settle();
  await openCommitList(h);
  h.commitRows()[0].children[0].dispatch("click");
  const stale = h.calls.at(-1);
  await settle();
  h.click("changes-commits-back");
  h.flushHistory();
  assert.equal(stale.signal.aborted, true);
  if (changeScope) { h.setScope(linked); await settle(); }
  h.commitRows()[changeScope ? 0 : 1].children[0].dispatch("click");
  assert.equal(commitFileRows(h).length, 0);
  assert.equal(h.$("changes-diff").textContent, "");
  await settle();
  const requests = h.calls.length;
  pending.resolve(commitFiles(mainScope, headCommit, [commitFile("stale", "stale.txt")]));
  await settle();
  assert.equal(h.calls.length, requests, "the stale manifest must not start a file request");
  assert.deepEqual(commitFileRows(h).map((row) => row.title), [current.path]);
  assert.equal(h.$("changes-diff").textContent, "+current\n");
  assert.equal(h.$("changes-commit-id").textContent, olderCommit.id.slice(0, 7));
  assert.equal(h.$("changes-commit-base").textContent, "Root commit");
  assert.equal(h.$("changes-scope").value, target.id);
});

test("commit files: file selection and a commit switch abort and ignore late patch bodies", async () => {
  const first = commitFile("first", "first.txt"), second = commitFile("second", "second.txt"), next = commitFile("first", "next.txt");
  const oldFile = deferred(), oldCommit = deferred();
  let firstReads = 0;
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [headCommit, olderCommit]));
    if (path === commitFilesPath(mainScope, headCommit)) return reply(commitFiles(mainScope, headCommit, [first, second]));
    if (path === commitFilePath(mainScope, headCommit, first)) return { ...reply(null), json: () => (++firstReads === 1 ? oldFile : oldCommit).promise };
    if (path === commitFilePath(mainScope, headCommit, second)) return reply(commitFileDiff(mainScope, headCommit, second, { diff: "+second\n" }));
    if (path === commitFilesPath(mainScope, olderCommit)) return reply(commitFiles(mainScope, olderCommit, [next]));
    if (path === commitFilePath(mainScope, olderCommit, next)) return reply(commitFileDiff(mainScope, olderCommit, next, { diff: "+next commit\n" }));
  } }, commitsEnabled);
  await settle();
  await openCommitList(h);
  h.commitRows()[0].children[0].dispatch("click");
  await settle();
  const staleFile = h.calls.at(-1);
  commitFileRows(h)[1].dispatch("click");
  assert.equal(staleFile.signal.aborted, true);
  await settle();
  oldFile.resolve(commitFileDiff(mainScope, headCommit, first, { diff: "+old file\n" }));
  await settle();
  assert.equal(h.$("changes-diff").textContent, "+second\n");
  assert.equal(h.$("changes-path").textContent, second.path);
  commitFileRows(h)[0].dispatch("click");
  await settle();
  const staleCommit = h.calls.at(-1);
  h.click("changes-commits-back");
  h.flushHistory();
  assert.equal(staleCommit.signal.aborted, true);
  h.commitRows()[1].children[0].dispatch("click");
  assert.equal(commitFileRows(h).length, 0);
  assert.equal(h.$("changes-diff").textContent, "");
  await settle();
  oldCommit.resolve(commitFileDiff(mainScope, headCommit, first, { diff: "+old commit\n" }));
  await settle();
  assert.deepEqual(commitFileRows(h).map((row) => row.title), [next.path]);
  assert.equal(h.$("changes-path").textContent, next.path);
  assert.equal(h.$("changes-diff").textContent, "+next commit\n");
});

for (const status of [500, 404]) test("commit files: a file " + status + " keeps the list and Retry requests only that patch", async () => {
  const files = [commitFile("first", "first.txt"), commitFile("second", "second.txt")];
  let reads = 0;
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [headCommit]));
    if (path === commitFilesPath(mainScope, headCommit)) return reply(commitFiles(mainScope, headCommit, files));
    if (path === commitFilePath(mainScope, headCommit, files[0])) return ++reads === 1 ? reply({ error: "file unavailable" }, status)
      : reply(commitFileDiff(mainScope, headCommit, files[0], { diff: "+retried\n" }));
  } }, commitsEnabled);
  await settle();
  await openCommitList(h);
  h.commitRows()[0].children[0].dispatch("click");
  await settle();
  const rows = commitFileRows(h), start = h.calls.length;
  assert.equal(rows.length, 2);
  assert.equal(rows[0].getAttribute("aria-current"), "true");
  assert.equal(h.$("changes-detail-retry").hidden, false);
  assert.equal(h.$("changes-commit-files-retry").hidden, true);
  assert.equal(h.$("changes-detail-status").textContent, status === 404
    ? "Commit file view is unavailable. The serve daemon may need a restart." : "Could not load this commit diff.");
  h.click("changes-detail-retry");
  await settle();
  assert.deepEqual(h.calls.slice(start).map(({ path }) => path), [commitFilePath(mainScope, headCommit, files[0])]);
  assert.deepEqual(commitFileRows(h), rows);
  assert.equal(h.$("changes-detail-retry").hidden, true);
  assert.equal(h.$("changes-diff").textContent, "+retried\n");
});

test("commit files: non-text entries, renames, type changes, and incomplete counts remain visible", async () => {
  const files = [commitFile("binary", "media/image.png", { binary: true, additions: null, deletions: null }),
    commitFile("symlink", "new/link", { status: "renamed", old_path: "old/link", old_mode: "120000", new_mode: "120000", binary: true, additions: 1, deletions: null }),
    commitFile("module", "vendor/module", { status: "type_changed", new_mode: 0o160000, binary: true, additions: null, deletions: null })];
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [headCommit]));
    if (path === commitFilesPath(mainScope, headCommit)) return reply(commitFiles(mainScope, headCommit, files));
    const item = files.find((file) => path === commitFilePath(mainScope, headCommit, file));
    if (item) return reply(commitFileDiff(mainScope, headCommit, item, { format: "none", diff: null, reason: item.id === "module" ? "submodule" : item.id }));
  } }, commitsEnabled);
  await settle();
  await openCommitList(h);
  const start = h.calls.length;
  h.commitRows()[0].children[0].dispatch("click");
  await settle();
  assert.deepEqual(h.calls.slice(start).map(({ path }) => path), [commitFilesPath(mainScope, headCommit), commitFilePath(mainScope, headCommit, files[0])]);
  const rows = commitFileRows(h);
  assert.deepEqual(rows.map((row) => row.children[0].textContent), ["M", "R", "T"]);
  assert.equal(rows[0].getAttribute("aria-current"), "true");
  assert.equal(rows[1].title, "old/link → new/link");
  assert.match(rows[1].textContent, /Symlink/);
  assert.match(rows[2].textContent, /Submodule/);
  assert.ok(rows.every((row) => !/[+−]\d/.test(row.textContent)), "partial or absent counts stay absent");
  assert.equal(h.$("changes-detail-status").textContent, "Binary file. No text diff is available.");
  assert.equal(h.$("changes-diff").hidden, true);
  assert.equal(h.$("changes-detail-status").className.includes("error"), false);
  assert.equal(h.$("changes-detail-retry").hidden, true);
  for (const [index, label] of [[1, "Symlink"], [2, "Submodule"]]) {
    rows[index].dispatch("click");
    await settle();
    assert.equal(h.$("changes-detail-status").textContent, label + " / Binary file. No text diff is available.");
    assert.equal(h.$("changes-detail-status").className.includes("error"), false);
    assert.equal(h.$("changes-detail-retry").hidden, true);
    assert.equal(h.$("changes-diff").hidden, true);
  }
});

for (const [format, type, value] of [
  ["unified", "null", null], ["unified", "array", []], ["unified", "number", 42],
  ["none", "array", []], ["none", "number", 42],
]) test("commit files: diff validation rejects " + type + " for " + format, async () => {
  const item = commitFile("invalid", "invalid.txt");
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [headCommit]));
    if (path === commitFilesPath(mainScope, headCommit)) return reply(commitFiles(mainScope, headCommit, [item]));
    if (path === commitFilePath(mainScope, headCommit, item)) return reply(commitFileDiff(mainScope, headCommit, item, { format, diff: value }));
  } }, commitsEnabled);
  await settle();
  await openCommitList(h);
  h.commitRows()[0].children[0].dispatch("click");
  await settle();
  assert.equal(h.$("changes-detail-status").textContent, "Could not load this commit diff.");
  assert.equal(h.$("changes-detail-status").className.includes("error"), true);
  assert.equal(h.$("changes-detail-retry").hidden, false);
  assert.equal(h.$("changes-diff").textContent, "");
  assert.equal(h.$("changes-diff").hidden, true);
});

test("commit files: the desktop grid collapses on narrow viewports and resized modals", async () => {
  const item = commitFile("long", "very/".repeat(40) + "long.txt");
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [headCommit]));
    if (path === commitFilesPath(mainScope, headCommit)) return reply(commitFiles(mainScope, headCommit, [item]));
    if (path === commitFilePath(mainScope, headCommit, item)) return reply(commitFileDiff(mainScope, headCommit, item, { diff: "+content\n" }));
  } }, commitsEnabled);
  await settle();
  await openCommitList(h);
  h.commitRows()[0].children[0].dispatch("click");
  await settle();
  assert.equal(h.$("changes-commit-content").dataset.columns, "split");
  assert.equal(h.$("changes-commit-files-pane").hidden, false);
  h.resize(true);
  assert.equal(h.$("changes-commit-content").dataset.columns, "stacked");
  assert.equal(h.$("changes-commit-files-pane").hidden, false);
  h.resize(false);
  h.evaluate("applyChangesSize(changesView, { width: 800, height: 760 })");
  assert.equal(h.$("changes-commit-content").dataset.columns, "stacked");
  assert.equal(commitFileRows(h)[0].title, item.path);
  assert.equal(h.$("changes-diff").textContent, "+content\n");
  const css = between('<style id="changes-style">', '</style>', html);
  assert.match(css, /#changes-body\[data-mode="committed"\] #changes-commit-content\s*\{[^}]*grid-template-columns:310px minmax\(0,1fr\)/);
  assert.match(css, /#changes-commit-content\[data-columns="stacked"\] #changes-commit-files-pane\s*\{[^}]*max-height:min\(32vh,240px\)/);
  assert.match(css, /#changes :focus-visible\s*\{[^}]*outline:2px/);
});

test("commit files: repeated Refresh retains selection and ignores a late manifest from the earlier refresh", async () => {
  const first = commitFile("first", "first.txt"), selected = commitFile("selected", "selected.txt"), pending = deferred();
  let scans = 0;
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [headCommit]));
    if (path === commitFilesPath(mainScope, headCommit)) return ++scans === 2 ? { ...reply(null), json: () => pending.promise }
      : reply(commitFiles(mainScope, headCommit, [first, selected]));
    const item = [first, selected].find((file) => path === commitFilePath(mainScope, headCommit, file));
    if (item) return reply(commitFileDiff(mainScope, headCommit, item, { diff: "+" + item.id + " scan " + scans + "\n" }));
  } }, commitsEnabled);
  await settle();
  await openCommitList(h);
  h.commitRows()[0].children[0].dispatch("click");
  await settle();
  commitFileRows(h)[1].dispatch("click");
  await settle();
  h.click("changes-refresh");
  const stale = h.calls.at(-1);
  await settle();
  const start = h.calls.length;
  h.click("changes-refresh");
  assert.equal(stale.signal.aborted, true);
  await settle();
  assert.deepEqual(h.calls.slice(start).map(({ path }) => path), [commitFilesPath(mainScope, headCommit), commitFilePath(mainScope, headCommit, selected)]);
  assert.equal(commitFileRows(h)[1].getAttribute("aria-current"), "true");
  assert.equal(h.$("changes-diff").textContent, "+selected scan 3\n");
  const requests = h.calls.length;
  pending.resolve(commitFiles(mainScope, headCommit, [commitFile("stale", "stale.txt")]));
  await settle();
  assert.equal(h.calls.length, requests);
  assert.deepEqual(commitFileRows(h).map((row) => row.title), [first.path, selected.path]);
  assert.equal(h.$("changes-diff").textContent, "+selected scan 3\n");
});

for (const mismatch of ["commit", "scope", "file"]) test("commit files: a mismatched " + mismatch + " patch never renders and can retry", async () => {
  const item = commitFile("expected", "expected.txt");
  let reads = 0;
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [headCommit]));
    if (path === commitFilesPath(mainScope, headCommit)) return reply(commitFiles(mainScope, headCommit, [item]));
    if (path === commitFilePath(mainScope, headCommit, item)) {
      const valid = commitFileDiff(mainScope, headCommit, item, { diff: "+expected\n" });
      const invalid = mismatch === "commit" ? { commit_id: headCommit.id.slice(0, 7).padEnd(40, "f") }
        : mismatch === "scope" ? { scope: scopeInfo(scope("other", "other worktree")) } : { file: { ...item, id: "other" } };
      return reply(++reads === 1 ? { ...valid, ...invalid, diff: "+wrong\n" } : valid);
    }
  } }, commitsEnabled);
  await settle();
  await openCommitList(h);
  h.commitRows()[0].children[0].dispatch("click");
  await settle();
  assert.equal(h.$("changes-diff").textContent, "");
  assert.equal(h.$("changes-detail-status").textContent, "Could not load this commit diff.");
  assert.equal(h.$("changes-detail-retry").hidden, false);
  assert.equal(commitFileRows(h)[0].getAttribute("aria-current"), "true");
  const start = h.calls.length;
  h.click("changes-detail-retry");
  await settle();
  assert.deepEqual(h.calls.slice(start).map(({ path }) => path), [commitFilePath(mainScope, headCommit, item)]);
  assert.equal(h.$("changes-diff").textContent, "+expected\n");
});

test("Load more uses the full cursor, appends and keeps the existing commit rows", async () => {
  const next = deferred();
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [headCommit], { next_cursor: headCommit.id }));
    if (path === commitsPath(mainScope, headCommit.id)) return next.promise;
  } }, commitsEnabled);
  await settle();
  await openCommitList(h);
  const first = h.commitRows()[0], more = h.$("changes-load-more");
  assert.equal(more.hidden, false);
  more.focus();
  h.click("changes-load-more");
  assert.equal(h.calls.at(-1).path, commitsPath(mainScope, headCommit.id));
  assert.equal(more.getAttribute("aria-disabled"), "true");
  const requests = h.calls.length;
  h.click("changes-load-more");
  assert.equal(h.calls.length, requests);
  next.resolve(reply(commitHistory(mainScope, [olderCommit], { head: headCommit.id })));
  await settle();
  assert.equal(h.commitRows()[0], first);
  assert.deepEqual(h.commitRows().map((row) => row.children[0].title), [headCommit.id, olderCommit.id]);
  assert.equal(h.$("changes-count").textContent, "2");
  assert.equal(more.hidden, true);
  assert.equal(h.document.activeElement, h.commitRows()[1].children[0]);
});

test("changing the worktree drops the list and ignores a late page body", async () => {
  const worktree = scope("linked", "linked worktree"), next = deferred();
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === scopesPath()) return reply(catalog(mainScope, worktree));
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [headCommit], { next_cursor: headCommit.id }));
    if (path === commitsPath(mainScope, headCommit.id)) return { ...reply(null), json: () => next.promise };
    if (path === commitsPath(worktree)) return reply(commitHistory(worktree, [olderCommit], { branch: "linked" }));
  } }, commitsEnabled);
  await settle();
  await openCommitList(h);
  h.click("changes-load-more");
  const previous = h.calls.at(-1);
  await settle();
  h.setScope(worktree);
  assert.equal(previous.signal.aborted, true);
  assert.equal(h.commitRows().length, 0);
  assert.equal(h.$("changes-load-more").hidden, true);
  assert.equal(h.$("changes-diff").textContent, "");
  assert.equal(h.calls.at(-1).path, commitsPath(worktree));
  await settle();
  next.resolve(commitHistory(mainScope, [headCommit]));
  await settle();
  assert.deepEqual(h.commitRows().map((row) => row.children[0].title), [olderCommit.id]);
  assert.equal(h.$("changes-branch").textContent, "linked");
  assert.equal(h.$("changes-scope").value, worktree.id);
});

test("mode and session switches reset commit state and reject old list and manifest bodies", async () => {
  const lateFiles = deferred(), lateList = deferred();
  const nextSession = "other/β";
  let lists = 0;
  const h = await opened({ list: scopedManifest(mainScope, [file("work", "working.txt")]), respond: ({ path }) => {
    if (path === commitsPath(mainScope)) return ++lists === 1 ? reply(commitHistory(mainScope, [headCommit]))
      : { ...reply(null), json: () => lateList.promise };
    if (path === commitsPath(mainScope, null, nextSession)) return reply(commitHistory(mainScope, [olderCommit]));
    if (path === commitFilesPath(mainScope, headCommit)) return { ...reply(null), json: () => lateFiles.promise };
  } }, commitsEnabled);
  await settle();
  await openCommitList(h);
  h.commitRows()[0].children[0].dispatch("click");
  const previousDiff = h.calls.at(-1);
  await settle();
  h.click("changes-mode-working");
  assert.equal(previousDiff.signal.aborted, true);
  assert.equal(h.commitRows().length, 0);
  assert.equal(h.$("changes-diff").textContent, "");
  assert.equal(h.$("changes-path").textContent, "File diff");
  h.flushHistory();
  await settle();
  assert.equal(h.rows()[0].title, "working.txt");
  await openCommitList(h);
  const previousList = h.calls.at(-1);
  assert.equal(previousList.path, commitsPath(mainScope));
  assert.equal(h.commitRows().length, 0);
  h.context.switchSession(nextSession, false);
  assert.equal(previousList.signal.aborted, true);
  assert.equal(h.$("changes").hidden, true);
  h.flushHistory();
  h.click("changesbtn");
  assert.equal(h.$("changes-mode-working").getAttribute("aria-pressed"), "true");
  await settle();
  await openCommitList(h);
  assert.ok(h.calls.some((call) => call.path === commitsPath(mainScope, null, nextSession)));
  lateList.resolve(commitHistory(mainScope, [headCommit]));
  lateFiles.resolve(commitFiles(mainScope, headCommit, [commitFile("stale", "stale.txt")]));
  await settle();
  assert.deepEqual(h.commitRows().map((row) => row.children[0].title), [olderCommit.id]);
  assert.equal(h.$("changes-diff").textContent, "");
  assert.equal(h.$("changes-detail").hidden, true);
});

test("older daemons hide Committed and a revoked capability aborts the active history", async () => {
  const pending = deferred();
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => path === commitsPath(mainScope) ? pending.promise : undefined });
  await settle();
  assert.equal(h.$("changes-mode-committed").closest("[hidden]"), h.$("changes-modes"));
  const before = h.calls.length;
  await openCommitList(h);
  assert.equal(h.calls.length, before);
  await h.info(commitsEnabled);
  h.click("changes-mode-committed");
  const request = h.calls.at(-1);
  assert.equal(request.path, commitsPath(mainScope));
  await h.info({ features: { changes: true, changes_commits: "true" } });
  assert.equal(request.signal.aborted, true);
  assert.equal(h.$("changes-modes").hidden, true);
  assert.equal(h.$("changes").hidden, false);
  assert.equal(h.$("changes-origin-label").textContent, "Working tree · uncommitted");
  pending.resolve(reply(commitHistory(mainScope, [headCommit])));
  await settle();
  assert.equal(h.commitRows().length, 0);
});

test("Committed waits for Git availability but does not wait for the worktree scan", async () => {
  const current = scope("current", "session repo", { current: true });
  const worktree = scope("linked", "linked worktree", { files: 1 }), working = deferred(), lateCatalog = deferred();
  let scans = 0;
  const h = await opened({ respond: ({ path }) => {
    if (path === listPath()) return working.promise;
    if (path === commitsPath(current)) return reply(commitHistory(current, []));
    if (path === scopesPath()) return ++scans === 1 ? lateCatalog.promise : reply(catalog(current, worktree));
  } }, commitsEnabled);
  const first = h.calls.at(-1);
  assert.equal(h.$("changes-modes").hidden, true);
  await openCommitList(h);
  assert.equal(first.signal.aborted, false);
  assert.deepEqual(h.calls.map((call) => call.path), ["/info", listPath()]);
  working.resolve(reply(scopedManifest(current, [file("one", "working.txt")])));
  await settle();
  const scan = h.calls.at(-1);
  assert.equal(scan.path, scopesPath());
  assert.equal(h.$("changes-modes").hidden, false);
  await openCommitList(h);
  assert.equal(scan.signal.aborted, true);
  assert.deepEqual(h.calls.map((call) => call.path), ["/info", listPath(), scopesPath(), commitsPath(current), scopesPath()]);
  assert.equal(h.$("changes-scope-control").hidden, false);
  assert.equal(h.$("changes-scope").value, current.id);
  assert.equal(h.$("changes-commits-status").textContent, "No commits yet");
  lateCatalog.resolve(reply(catalog(current)));
  await settle();
  assert.equal(h.$("changes-scope-control").hidden, false);
  assert.equal(h.rows().length, 0);
});

test("history explains Git errors, retries, and distinguishes the unborn branch", async () => {
  let requests = 0;
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path !== commitsPath(mainScope)) return;
    if (++requests === 1) return reply({ error: "not a Git worktree" }, 409);
    if (requests === 2) return reply({ error: "Git busy" }, 503);
    return reply(commitHistory(mainScope, [], { branch: "unborn" }));
  } }, commitsEnabled);
  await settle();
  await openCommitList(h);
  const status = h.$("changes-commits-status"), retry = h.$("changes-commits-retry");
  assert.equal(status.textContent, "Git history is unavailable for this worktree.");
  assert.equal(retry.hidden, false);
  h.click("changes-commits-retry");
  await settle();
  assert.equal(status.textContent, "Git is unavailable right now.");
  assert.equal(retry.hidden, false);
  h.click("changes-commits-retry");
  await settle();
  assert.equal(requests, 3);
  assert.equal(status.textContent, "No commits yet");
  assert.equal(h.$("changes-branch").textContent, "unborn");
  assert.equal(h.commitRows().length, 0);
  assert.equal(h.$("changes-load-more").hidden, true);
  assert.equal(retry.hidden, true);
});

test("a manifest 404 gives a restart hint and Retry; shallow and empty root commits show their bases", async () => {
  let requests = 0;
  const binary = commitFile("image", "image.png", { binary: true, additions: null, deletions: null });
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [headCommit, olderCommit]));
    if (path === commitFilesPath(mainScope, headCommit)) return ++requests === 1 ? reply({ error: "route missing" }, 404)
      : reply(commitFiles(mainScope, headCommit, [binary], { base: "shallow_boundary", base_id: null }));
    if (path === commitFilePath(mainScope, headCommit, binary)) return reply(commitFileDiff(mainScope, headCommit, binary,
      { base: "shallow_boundary", base_id: null, format: "none", reason: "binary" }));
    if (path === commitFilesPath(mainScope, olderCommit)) return reply(commitFiles(mainScope, olderCommit, [], { base: "root", base_id: null }));
  } }, commitsEnabled);
  await settle();
  await openCommitList(h);
  h.commitRows()[0].children[0].dispatch("click");
  await settle();
  const status = h.$("changes-commit-files-status"), retry = h.$("changes-commit-files-retry");
  assert.equal(status.textContent, "Commit file view is unavailable. The serve daemon may need a restart.");
  assert.equal(retry.hidden, false);
  assert.equal(h.$("changes-diff").textContent, "");
  h.click("changes-commit-files-retry");
  assert.equal(h.calls.at(-1).path, commitFilesPath(mainScope, headCommit));
  await settle();
  assert.equal(h.$("changes-detail-status").textContent, "Binary file. No text diff is available.");
  assert.equal(h.$("changes-commit-base").textContent, "Parent unavailable in shallow clone");
  assert.equal(h.$("changes-diff").hidden, true);
  assert.equal(retry.hidden, true);
  h.click("changes-commits-back");
  h.flushHistory();
  const beforeEmpty = h.calls.length;
  h.commitRows()[1].children[0].dispatch("click");
  await settle();
  assert.equal(h.$("changes-commit-base").textContent, "Root commit");
  assert.equal(status.textContent, "No file changes in the selected scope.");
  assert.equal(h.$("changes-count").textContent, "0");
  assert.equal(commitFileRows(h).length, 0);
  assert.equal(h.$("changes-diff").hidden, true);
  assert.deepEqual(h.calls.slice(beforeEmpty).map(({ path }) => path), [commitFilesPath(mainScope, olderCommit)], "an empty commit never requests a diff");
});

test("phone Back restores commit paging and a failed next page retries the same cursor", async () => {
  const page = deferred(), detail = deferred(), cursorPath = commitsPath(mainScope, headCommit.id);
  let pages = 0;
  const last = commitHistory(mainScope, [olderCommit], { head: headCommit.id });
  const h = await opened({ phone: true, list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [headCommit], { next_cursor: headCommit.id }));
    if (path === cursorPath) {
      if (++pages === 1) return page.promise;
      if (pages === 2) return reply({ error: "Git busy" }, 503);
      return reply(last);
    }
    if (path === commitFilesPath(mainScope, headCommit)) return detail.promise;
  } }, commitsEnabled);
  await settle();
  await openCommitList(h);
  const modes = h.$("changes-modes"), more = h.$("changes-load-more"), scroll = h.$("changes-list-scroll");
  assert.equal(modes.parent, h.$("changes-title").parent);
  assert.match(between('<style id="changes-style">', '</style>', html), /\.changes-heading\s*\{[^}]*flex-wrap:wrap/);
  scroll.scrollTop = 80;
  h.click("changes-load-more");
  const previousPage = h.calls.at(-1), id = h.commitRows()[0].children[0];
  id.dispatch("click");
  const previousDetail = h.calls.at(-1);
  assert.equal(previousPage.signal.aborted, true);
  assert.equal(h.$("changes-commits-back").hidden, false);
  assert.equal(modes.hidden, false);
  scroll.scrollTop = 0;
  h.back();
  assert.equal(previousDetail.signal.aborted, true);
  assert.equal(h.$("changes").hidden, false);
  assert.equal(h.$("changes-detail").hidden, true);
  assert.equal(scroll.scrollTop, 80);
  assert.equal(h.document.activeElement, id);
  assert.equal(more.getAttribute("aria-disabled"), "false");
  page.resolve(reply(last));
  detail.resolve(reply(commitFiles(mainScope, headCommit, [commitFile("stale", "stale.txt")])));
  await settle();
  assert.equal(h.commitRows().length, 1);
  assert.equal(h.$("changes-diff").textContent, "");
  more.focus();
  h.click("changes-load-more");
  assert.equal(h.calls.at(-1).path, cursorPath);
  await settle();
  assert.equal(h.$("changes-commits-status").textContent, "Git is unavailable right now.");
  assert.equal(h.document.activeElement, h.$("changes-commits-retry"));
  h.click("changes-commits-retry");
  assert.equal(h.calls.at(-1).path, cursorPath);
  await settle();
  assert.deepEqual(h.commitRows().map((row) => row.children[0].title), [headCommit.id, olderCommit.id]);
  assert.equal(more.hidden, true);
});

for (const [variant, label, phone] of [
  [{ source: "plain", reason: "not_a_repository" }, "Not a Git repository", true],
  [{ git_available: false, reason: "git_unavailable" }, "Git unavailable", false],
]) {
  test(`${label} renders a read-only file inventory and an empty refresh`, async () => {
    const paths = ["docs/<draft> & notes.md", "assets/banner.png"];
    const files = paths.map((name, i) => file("f" + i, name, { status: "file", additions: 0, deletions: 0, binary: i > 0, size: 29 }));
    const currentPath = "/workspace/plain directory";
    let empty = false;
    const h = await opened({ phone, respond: ({ path }) => {
      if (path === listPath()) return reply({ ...variant, revision: "plain:" + (empty ? "empty" : "files"), files: empty ? [] : files, truncated: false });
      if (path === scopesPath()) return reply({ source: "plain", git_available: false, current_path: currentPath,
        scopes: [{ id: "current", path: currentPath, label: "plain directory", is_current: true, dirty: false, file_count: empty ? 0 : files.length }], truncated: false });
    } }, commitsEnabled);
    await settle();
    assert.equal(h.$("changes-origin-label").textContent, label);
    assert.equal(h.$("changes-directory-path").textContent, currentPath);
    assert.equal(h.$("changes-list-title").textContent, "Files");
    assert.equal(h.$("changes-count").textContent, "2");
    assert.equal(h.$("changes-list-status").hidden, true);
    for (const id of ["changes-detail", "changes-modes", "changes-scope-control", "changes-commits", "changes-back"]) {
      assert.equal(h.$(id).hidden, true);
    }
    const rows = h.$("changes-files").children;
    assert.deepEqual(rows.map((row) => row.textContent), paths);
    for (const row of rows) {
      assert.equal(row.tagName, "li");
      assert.equal(row.getAttribute("aria-current"), null);
      assert.deepEqual(row.children, [], "inventory rows have no buttons, badges, or diff actions");
      row.dispatch("click");
    }
    await settle();
    assert.deepEqual(h.calls.map((call) => call.path), ["/info", listPath(), scopesPath()]);
    empty = true;
    h.click("changes-refresh");
    await settle();
    assert.equal(h.$("changes-files").children.length, 0);
    assert.equal(h.$("changes-list-status").textContent, "No files in this directory.");
    assert.equal(h.$("changes-list-retry").hidden, true);
  });
}

for (const gitAvailable of [false, true]) {
  test(`a ${gitAvailable ? "successful empty" : "Git-unavailable"} catalog updates the current path without refresh`, async () => {
    const pending = deferred(), currentPath = "/workspace/current <directory>";
    const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => path === scopesPath() ? pending.promise : undefined }, commitsEnabled);
    await settle();
    const directory = h.$("changes-directory-path");
    assert.equal(directory.textContent, mainScope.path);
    pending.resolve(reply({ ...catalog(), git_available: gitAvailable, current_path: currentPath, reason: gitAvailable ? null : "not_a_repository" }));
    await settle();
    assert.equal(directory.textContent, currentPath);
    assert.equal(h.$("changes-scope-control").hidden, true);
    assert.deepEqual(h.calls.map((call) => call.path), ["/info", listPath(), scopesPath()]);
  });
}

test("a plain catalog replaces earlier Git rows with the current directory inventory", async () => {
  const pending = deferred(), currentPath = "/workspace/plain";
  const first = scopedManifest(mainScope, [file("changed", "changed.txt")]);
  const inventory = { source: "plain", git_available: false, current_path: currentPath, revision: "plain:files",
    files: [file("f", "notes.txt", { status: "file", additions: 0, deletions: 0, size: 29 })], truncated: false };
  let gone = false;
  const h = await opened({ list: first, respond: ({ path }) => {
    if (path === scopesPath()) return pending.promise;
    if (path === listPath() && gone) return reply(inventory);
  } }, commitsEnabled);
  await settle();
  assert.equal(h.rows()[0].tagName, "button");
  gone = true;
  pending.resolve(reply({ source: "plain", git_available: false, current_path: currentPath,
    scopes: [{ id: "current", path: currentPath, label: "plain", is_current: true, dirty: false, file_count: 1 }], truncated: false }));
  await settle();
  assert.deepEqual(h.calls.map((call) => call.path), ["/info", listPath(), scopesPath(), listPath()]);
  assert.equal(h.$("changes-directory-path").textContent, currentPath);
  assert.equal(h.$("changes-modes").hidden, true);
  assert.deepEqual(h.$("changes-files").children.map((row) => row.textContent), ["notes.txt"]);
});

test("non-Git inventory and a git_unavailable commit error both gate Committed; Retry reads inventory", async () => {
  let available = false;
  const h = await opened({ respond: ({ path }) => {
    if (path === listPath()) return reply(available ? scopedManifest(mainScope)
      : scopedManifest(mainScope, [], { git_available: false, reason: "not_a_repository" }));
    if (path === commitsPath(mainScope)) return reply({ code: "git_unavailable", reason: "git_unavailable" }, 409);
  } }, commitsEnabled);
  await settle();
  assert.equal(h.$("changes-modes").hidden, true);
  assert.match(h.$("changes-list-status").textContent, /Git history is unavailable/);
  assert.equal(h.$("changes-directory-path").textContent, mainScope.path, "the inspected directory is known even without Git");
  assert.equal(h.$("changes-list-retry").hidden, false);
  const before = h.calls.length;
  await openCommitList(h);
  assert.equal(h.calls.length, before);

  available = true;
  h.click("changes-list-retry");
  assert.equal(h.calls.at(-1).path, listPath());
  await settle();
  assert.equal(h.$("changes-modes").hidden, false);
  await openCommitList(h);
  assert.equal(h.calls.at(-1).path, commitsPath(mainScope));
  assert.equal(h.$("changes-modes").hidden, true);
  assert.equal(h.$("changes-mode-working").getAttribute("aria-pressed"), "true");
  assert.match(h.$("changes-list-status").textContent, /Git is unavailable/);
  assert.equal(h.$("changes-list-retry").hidden, false);
  assert.equal(h.commitRows().length, 0);

  available = false;
  h.click("changes-list-retry");
  assert.equal(h.calls.at(-1).path, listPath());
  await settle();
  assert.equal(h.calls.filter((call) => call.path === commitsPath(mainScope)).length, 1);
  assert.equal(h.$("changes-modes").hidden, true);
});

test("a non-Git worktree catalog revokes an earlier inventory confirmation", async () => {
  const response = deferred();
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => path === scopesPath() ? response.promise : undefined }, commitsEnabled);
  await settle();
  assert.equal(h.$("changes-modes").hidden, false);
  response.resolve(reply({ ...catalog(), git_available: false, reason: "not_a_repository" }));
  await settle();
  assert.equal(h.$("changes-modes").hidden, true);
  assert.match(h.$("changes-list-status").textContent, /Git history is unavailable/);
  assert.equal(h.$("changes-list-retry").hidden, false);
});

for (const changed of ["stale cursor", "new head", "moved scope"]) {
  test(`a ${changed} resets pagination to page one without appending the invalid page`, async () => {
    const cursor = headCommit.id, fresh = deferred();
    let paged = false;
    const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
      if (path === commitsPath(mainScope)) return paged ? fresh.promise
        : reply(commitHistory(mainScope, [headCommit], { next_cursor: cursor }));
      if (path !== commitsPath(mainScope, cursor)) return;
      paged = true;
      if (changed === "stale cursor") return reply({ code: "stale_cursor", head: olderCommit.id, reason: "HEAD advanced" }, 409);
      if (changed === "new head") return reply(commitHistory(mainScope, [olderCommit], { branch: "unexpected page" }));
      return reply(commitHistory({ ...mainScope, path: "/repo/moved" }, [olderCommit], { head: headCommit.id, branch: "unexpected page" }));
    } }, commitsEnabled);
    await settle();
    await openCommitList(h);
    assert.equal(h.commitRows()[0].children[0].title, headCommit.id);
    h.click("changes-load-more");
    await settle();
    assert.deepEqual(h.calls.slice(-2).map((call) => call.path), [commitsPath(mainScope, cursor), commitsPath(mainScope)]);
    assert.equal(h.commitRows().length, 0);
    assert.match(h.$("changes-scope-note").textContent, /history changed/i);
    fresh.resolve(reply(commitHistory(mainScope, [olderCommit], { branch: "refreshed" })));
    await settle();
    assert.deepEqual(h.commitRows().map((row) => row.children[0].title), [olderCommit.id]);
    assert.equal(h.$("changes-branch").textContent, "refreshed");
    assert.equal(h.$("changes-load-more").hidden, true);
    assert.equal(h.$("changes-commits-retry").hidden, true);
  });
}

for (const [mode, shape] of ["working", "committed"].flatMap((mode) => [[mode, "coded"], [mode, "legacy"]])) {
  test(`${shape} unknown_scope from a ${mode} diff rediscovers worktrees and makes refresh target current`, async () => {
    const current = scope("current", "session repo", { current: true }), worktree = scope("linked", "linked worktree");
    const item = file("one", "working.txt"), linked = scopedManifest(worktree, [item]);
    const invalid = mode === "working" ? detailPath(linked, item) : commitFilesPath(worktree, headCommit);
    const fallback = mode === "working" ? listPath() : commitsPath(current);
    let removed = false;
    const h = await opened({ phone: true, list: scopedManifest(current, [item]), respond: ({ path }) => {
      if (path === scopesPath()) return reply(removed ? catalog(current) : catalog(current, worktree));
      if (path === scopedListPath(worktree)) return reply(linked);
      if (path === commitsPath(worktree)) return reply(commitHistory(worktree, [headCommit]));
      if (path === commitsPath(current)) return reply(commitHistory(current, [olderCommit]));
      if (path === invalid) {
        const error = { error: "unknown changes scope" };
        return reply(shape === "coded" ? { ...error, code: "unknown_scope" } : error, 400);
      }
    } }, commitsEnabled);
    await settle();
    h.setScope(worktree);
    await settle();
    if (mode === "committed") await openCommitList(h);
    const row = mode === "working" ? h.rows()[0] : h.commitRows()[0].children[0];
    removed = true;
    row.dispatch("click");
    await settle();
    h.flushHistory();
    assert.deepEqual(h.calls.slice(-3).map((call) => call.path), [invalid, fallback, scopesPath()]);
    assert.equal(h.$("changes-listpane").hidden, false);
    assert.equal(h.$("changes-detail").hidden, true);
    assert.equal(h.$("changes-scope").value, current.id);
    assert.deepEqual(h.scopeOptions().map((option) => option.value), [current.id]);
    assert.match(h.$("changes-scope-note").textContent, /linked worktree is no longer available.*session directory/);
    const before = h.calls.length;
    h.click("changes-refresh");
    await settle();
    assert.deepEqual(h.calls.slice(before).map((call) => call.path),
      [mode === "working" ? scopedListPath(current) : commitsPath(current), scopesPath()]);
  });
}

test("commit identity checks reject malformed rows, cross-scope pages and colliding short IDs", async () => {
  const wrongScope = scope("different", "wrong worktree");
  const sha256 = { ...headCommit, id: headCommit.id.padEnd(64, "a") }, cursor = sha256.id;
  const collision = sha256.id.slice(0, 7).padEnd(64, "f");
  const item = commitFile("expected", "expected.txt");
  let lists = 0, details = 0;
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => {
    if (path === commitsPath(mainScope)) {
      if (++lists === 1) return reply(commitHistory(mainScope, [{ ...headCommit, id: headCommit.id.slice(0, 7) }], { head: headCommit.id }));
      return reply(commitHistory(mainScope, [sha256], { next_cursor: lists === 2 ? cursor : null }));
    }
    if (path === commitsPath(mainScope, cursor)) return reply(commitHistory(wrongScope, [sha256]));
    if (path === commitFilesPath(mainScope, sha256)) {
      const valid = commitFiles(mainScope, sha256, [item], { base: "root", base_id: null });
      if (++details === 1) return reply({ ...valid, commit_id: collision });
      if (details === 2) return reply({ ...valid, scope: scopeInfo(wrongScope) });
      return reply(valid);
    }
    if (path === commitFilePath(mainScope, sha256, item)) return reply(commitFileDiff(mainScope, sha256, item,
      { base: "root", base_id: null, diff: "@@ -0,0 +1 @@\n+expected\n" }));
  } }, commitsEnabled);
  await settle();
  await openCommitList(h);
  const listStatus = h.$("changes-commits-status");
  assert.equal(listStatus.textContent, "Could not load commits.");
  assert.equal(h.commitRows().length, 0);
  h.click("changes-commits-retry");
  await settle();
  assert.equal(h.commitRows()[0].children[0].title, sha256.id);
  h.click("changes-load-more");
  await settle();
  assert.equal(h.$("changes-root").textContent, "");
  assert.equal(h.$("changes-scope").value, mainScope.id);
  assert.equal(h.commitRows().length, 0);
  assert.equal(listStatus.textContent, "Could not load commits.");
  h.click("changes-commits-retry");
  assert.equal(h.calls.at(-1).path, commitsPath(mainScope));
  await settle();

  h.commitRows()[0].children[0].dispatch("click");
  assert.equal(h.calls.at(-1).path, commitFilesPath(mainScope, sha256));
  const detailStatus = h.$("changes-commit-files-status");
  for (let i = 0; i < 2; i++) {
    await settle();
    assert.equal(detailStatus.textContent, "Could not load this commit's files.");
    assert.equal(h.$("changes-diff").hidden, true);
    assert.equal(h.$("changes-commit-files-retry").hidden, false);
    h.click("changes-commit-files-retry");
  }
  await settle();
  assert.equal(h.$("changes-diff").textContent, "@@ -0,0 +1 @@\n+expected\n");
});

const changesColumnKey = "serve.changesColumnWidth";
const columnHandle = (h) => h.$("changes-column-resize");
const columnWidth = (h) => h.$("changes-body").style["--changes-file-width"];

test("Changes file column: captured pointer drag saves only the column and double-click restores the default", async () => {
  const modalSize = JSON.stringify({ width: 1080, height: 760 }), modalPosition = JSON.stringify({ x: 20, y: 30 });
  const storage = new Map([[changesSizeKey, modalSize], [changesPositionKey, modalPosition]]);
  const h = await opened({ storage });
  await settle();
  const separator = columnHandle(h), pointer = { pointerId: 5, pointerType: "mouse", button: 0, isPrimary: true };
  const send = (type, x, target = separator) => target.dispatch(type, { ...pointer, clientX: x });
  assert.equal(separator.hidden, false);
  assert.equal(columnWidth(h), "310px");
  assert.equal(send("pointerdown", 490).defaultPrevented, true);
  assert.equal(separator.hasPointerCapture(5), true);
  assert.equal(h.document.activeElement, separator);
  send("pointermove", 580);
  assert.equal(columnWidth(h), "400px");
  assert.equal(storage.has(changesColumnKey), false);
  const release = send("pointerup", 610, h.$("changes-scrim"));
  assert.equal(release.target, separator);
  assert.equal(separator.hasPointerCapture(5), false);
  assert.equal(columnWidth(h), "430px");
  assert.equal(storage.get(changesColumnKey), "430");
  assert.equal(storage.get(changesSizeKey), modalSize);
  assert.equal(storage.get(changesPositionKey), modalPosition);
  const reopened = await opened({ storage });
  await settle();
  assert.equal(columnWidth(reopened), "430px");
  assert.equal(columnHandle(reopened).dispatch("dblclick", { detail: 2 }).defaultPrevented, true);
  assert.equal(columnWidth(reopened), "310px");
  assert.equal(storage.has(changesColumnKey), false);
});

test("Changes file column: keyboard resizing clamps to both limits without losing a wider saved preference", async () => {
  const storage = new Map();
  const h = await opened({ storage, visualViewport: { width: 1440, height: 1000 } });
  await settle();
  const separator = columnHandle(h);
  assert.equal(separator.getAttribute("role"), "separator");
  assert.equal(separator.getAttribute("aria-orientation"), "vertical");
  assert.equal(separator.getAttribute("aria-controls"), "changes-listpane");
  assert.equal(separator.getAttribute("aria-label"), "Resize changed files column");
  h.$("changes-detail-scroll").focus();
  h.key("Tab", { shiftKey: true });
  assert.equal(h.document.activeElement, h.$("changes-wrap"));
  h.key("Tab", { shiftKey: true });
  assert.equal(h.document.activeElement, separator);
  assert.equal(h.key("ArrowRight").defaultPrevented, true);
  assert.equal(columnWidth(h), "326px");
  h.key("ArrowLeft", { shiftKey: true });
  assert.equal(columnWidth(h), "262px");
  h.key("Home");
  h.key("ArrowLeft");
  assert.equal(columnWidth(h), "240px");
  assert.equal(separator.getAttribute("aria-valuemin"), "240");
  h.key("End");
  assert.equal(columnWidth(h), "634px", "at full width, 60 percent is the tighter limit");
  assert.equal(separator.getAttribute("aria-valuenow"), "634");
  assert.equal(storage.get(changesColumnKey), "634");
  const { visualViewport } = h.window;
  visualViewport.width = 580;
  visualViewport.dispatch("resize");
  assert.equal(columnWidth(h), "260px", "at reduced width, the diff still has 240px plus the separator");
  assert.equal(separator.getAttribute("aria-valuemax"), "260");
  assert.equal(storage.get(changesColumnKey), "634");
  visualViewport.width = 1440;
  visualViewport.dispatch("resize");
  assert.equal(columnWidth(h), "634px");
  const reopened = await opened({ storage });
  await settle();
  assert.equal(columnWidth(reopened), "634px");
});

test("Changes file column: phones and coarse pointers have no separator, and very narrow modals use Back", async () => {
  for (const layout of [{ phone: true }, { phone: true, finePointer: true }, { finePointer: false }]) {
    const h = await opened(layout);
    const separator = columnHandle(h);
    assert.equal(separator.hidden, true);
    assert.equal(separator.dispatch("pointerdown", { button: 0, pointerId: 5, clientX: 100 }).defaultPrevented, undefined);
    assert.equal(separator.hasPointerCapture(5), false);
    assert.equal(columnWidth(h), undefined);
  }
  const item = file("one", "changed.txt"), list = manifest([item]);
  const h = await opened({ list, respond: ({ path }) => path === detailPath(list, item) ? reply(diff(list, item)) : undefined });
  await settle();
  startChangesDrag(h, "right")("pointerup", -500, 0);
  assert.equal(columnHandle(h).hidden, true);
  assert.equal(h.$("changes-body").dataset.columns, "single");
  assert.equal(h.$("changes-detail").hidden, true);
  h.rows()[0].dispatch("click");
  assert.equal(h.$("changes-detail").hidden, false);
  assert.equal(h.$("changes-back").hidden, false);
  h.click("changes-back");
  assert.equal(h.$("changes-listpane").hidden, false);
});

const sideRows = (h, side) => h.$(`changes-${side}-files`).children.map((item) => item.children.find((node) => node.className === "changes-file"));
const sideDetailPath = (list, item, side) => listPath() + "/" + encodeURIComponent(item.id) + "?revision="
  + encodeURIComponent(list.revision) + "&side=" + side + (list.scope ? "&scope=" + encodeURIComponent(list.scope.id) : "");
const stagedFile = (id = "both/α", name = "new/name.txt", overrides = {}) => file(id, name, {
  status: "renamed", old_path: "previous/name.txt", staged_status: "R", worktree_status: "M",
  staged_additions: 7, staged_deletions: 2, additions: 3, deletions: 1, ...overrides,
});

test("Changes file sides: grouped rows use their own badges, counts, and diff URLs", async () => {
  const both = stagedFile();
  const stagedOnly = stagedFile("single", "staged.txt", { status: "modified", staged_status: "M", worktree_status: null });
  const untracked = file("loose", "untracked.txt", { status: "added", untracked: true, staged_status: null, worktree_status: "A" });
  const list = scopedManifest(mainScope, [both, stagedOnly, untracked]);
  const h = await opened({ list, respond: ({ path }) => {
    if (path === sideDetailPath(list, both, "staged")) return reply(diff(list, both, { side: "staged", diff: "staged content\n" }));
    if (path === sideDetailPath(list, both, "worktree")) return reply(diff(list, both, { side: "worktree", diff: "unstaged content\n" }));
  } });
  await settle();
  assert.equal(h.$("changes-file-groups").hidden, false);
  assert.equal(h.$("changes-count").textContent, "3", "the header counts unique files, not rows");
  assert.equal(h.$("changes-staged-count").textContent, "2");
  assert.equal(h.$("changes-unstaged-count").textContent, "2");
  assert.equal(h.rows().length, 0);
  const [staged, single] = sideRows(h, "staged"), [worktree, loose] = sideRows(h, "unstaged");
  assert.deepEqual(staged.children.map((node) => node.textContent), ["R", "previous/name.txt → new/name.txt", "+7−2"]);
  assert.deepEqual(worktree.children.map((node) => node.textContent), ["M", "new/name.txt", "+3−1"]);
  assert.equal(single.children[0].textContent, "M");
  assert.equal(single.children[0].className, "changes-badge");
  assert.match(loose.getAttribute("aria-label"), /Unstaged — Untracked: untracked.txt/);
  assert.equal(h.$("changes-commit-toggle").hidden, true, "commit requires its own daemon capability");
  staged.dispatch("click");
  assert.equal(h.calls.at(-1).path, sideDetailPath(list, both, "staged"));
  assert.equal(h.$("changes-diff-side").textContent, "Staged");
  await settle();
  assert.equal(h.$("changes-diff").textContent, "staged content\n");
  worktree.dispatch("click");
  assert.equal(h.calls.at(-1).path, sideDetailPath(list, both, "worktree"));
  assert.equal(h.$("changes-diff-side").textContent, "Unstaged");
  assert.equal(staged.getAttribute("aria-current"), "false");
  assert.equal(worktree.getAttribute("aria-current"), "true");
  await settle();
  assert.equal(h.$("changes-diff").textContent, "unstaged content\n");
});

test("Changes counts: a truncated page keeps the complete staged and unstaged totals", async () => {
  const staged = stagedFile("single", "staged.txt", { status: "modified", staged_status: "M", worktree_status: null });
  const untracked = file("loose", "untracked.txt", { status: "added", untracked: true, staged_status: null, worktree_status: "A" });
  const list = scopedManifest(mainScope, [staged, untracked], {
    truncated: true, reason: "file list limit reached", staged_files: 7, worktree_files: 5,
  });
  const h = await opened({ list }, commitWriteEnabled);
  await settle();
  assert.equal(h.$("changes-staged-count").textContent, "7");
  assert.equal(h.$("changes-unstaged-count").textContent, "5");
  await openCommitPanel(h);
  assert.equal(h.$("changes-staged-summary").textContent, "7 files staged, +7 −2");
});

test("Changes wrap: stays on through file, side, worktree, and Refresh requests", async () => {
  const linked = scope("linked", "linked worktree"), both = stagedFile();
  const other = file("next", "next.txt", { staged_status: null, worktree_status: "M" });
  const main = scopedManifest(mainScope, [both, other]), alternate = scopedManifest(linked, [other]);
  const patches = new Map();
  const h = await opened({ list: main, respond: ({ path }) => {
    if (path === scopesPath()) return reply(catalog(mainScope, linked));
    if (path === scopedListPath(linked)) return reply(alternate);
    return patches.get(path);
  } });
  await settle();
  assertChangesWrap(h, false).dispatch("click");

  async function show(row, list, item, side, line) {
    const path = sideDetailPath(list, item, side), raw = `@@ -0,0 +1 @@\n+${line}\n`;
    patches.set(path, reply(diff(list, item, { side, diff: raw })));
    row.dispatch("click");
    assert.equal(h.calls.at(-1).path, path);
    await settle();
    assert.equal(h.$("changes-diff").textContent, raw);
    assertChangesWrap(h, true);
    return path;
  }
  await show(sideRows(h, "staged")[0], main, both, "staged", "staged change");
  await show(sideRows(h, "unstaged")[0], main, both, "worktree", "unstaged change");
  const selected = await show(sideRows(h, "unstaged")[1], main, other, "worktree", "another file");

  const requests = h.calls.length;
  h.click("changes-refresh");
  await settle();
  assert.ok(h.calls.slice(requests).some(({ path }) => path === selected));
  assert.match(h.$("changes-diff").textContent, /\+another file/);
  assertChangesWrap(h, true);

  h.setScope(linked);
  await settle();
  await show(sideRows(h, "unstaged")[0], alternate, other, "worktree", "linked worktree change");
});

test("Changes file sides: Refresh retains only the selected side across new file IDs", async () => {
  const both = stagedFile();
  const list = manifest([both]), fresh = stagedFile("new-id"), worktreeOnly = { ...fresh, staged_status: null };
  const refreshed = manifest([fresh], { revision: "fresh" });
  const final = manifest([worktreeOnly], { revision: "worktree-only" });
  let load = 0;
  const h = await opened({ respond: ({ path }) => {
    if (path === listPath()) return reply([list, refreshed, final][load++]);
    if (path === sideDetailPath(list, both, "staged")) return reply(diff(list, both));
    if (path === sideDetailPath(refreshed, fresh, "staged")) return reply(diff(refreshed, fresh));
  } });
  await settle();
  sideRows(h, "staged")[0].dispatch("click");
  await settle();
  h.click("changes-refresh");
  await settle();
  assert.ok(h.calls.some(({ path }) => path === sideDetailPath(refreshed, fresh, "staged")));
  assert.equal(sideRows(h, "staged")[0].getAttribute("aria-current"), "true");
  h.click("changes-refresh");
  await settle();
  assert.equal(sideRows(h, "staged").length, 0);
  assert.equal(sideRows(h, "unstaged")[0].getAttribute("aria-current"), "false");
  assert.equal(h.$("changes-diff-side").hidden, true);
  assert.ok(!h.calls.some(({ path }) => path === sideDetailPath(final, worktreeOnly, "worktree")));
});

test("Changes file sides: older manifests stay flat and retain the old diff contract", async () => {
  const item = file("old", "legacy.txt"), partial = file("partial", "legacy-partial.txt", { staged_status: "A" });
  const list = scopedManifest(mainScope, [item, partial]);
  const h = await opened({ list, respond: ({ path }) => path === detailPath(list, item) ? reply(diff(list, item)) : undefined });
  await settle();
  assert.equal(h.$("changes-file-groups").hidden, true);
  assert.equal(h.$("changes-commit-toggle").hidden, true);
  assert.deepEqual(h.rows().map((row) => row.title), [item.path, partial.path]);
  assert.ok(h.rows().every((row) => row.parentNode.children.length === 1), "flat rows have neither a checkbox nor a write action");
  h.rows()[0].dispatch("click");
  assert.equal(h.calls.at(-1).path, detailPath(list, item));
  assert.equal(h.$("changes-diff-side").hidden, true);
});

const stagePath = (action) => listPath() + "/" + action;
const stageAll = (h, section) => h.$(`changes-${section}-select-all`);
const stageBulk = (h, section) => h.$(`changes-${section}-apply`);
function stageRow(h, section, index = 0) {
  const row = sideRows(h, section)[index], [check, , ...controls] = row.parentNode.children;
  return { row, check, revert: controls.length > 1 ? controls[0] : null, action: controls.at(-1) };
}
function checkStageRow(check, value = true) {
  check.checked = value;
  check.dispatch("change");
}
function assertStageRequest(h, operation, body, count = 1) {
  const posts = h.calls.filter(({ method }) => method === "POST");
  assert.equal(posts.length, count);
  const request = posts.at(-1);
  assert.equal(request.url, base + stagePath(operation));
  assert.equal(request.headers.Authorization, "Bearer " + token);
  assert.equal(request.headers["Content-Type"], "application/json");
  assert.deepEqual(JSON.parse(request.body), body);
}

test("Changes directories: staging, unstaging, and committed history use the child dir, but commit writes stay hidden", async () => {
  const nestedScope = { ...homeScope, label: literalDir, path: homeScope.path + "/" + literalDir };
  const root = inDirectory(homeScope, [file("root", "root.txt")], "", [literalDir]);
  const item = file("dirty", "β & changes.txt", { staged_status: null, worktree_status: "M" });
  const staged = { ...item, id: "staged", staged_status: "M", worktree_status: null };
  const ready = inDirectory(nestedScope, [item], literalDir, []);
  const added = inDirectory(nestedScope, [staged], literalDir, [], { revision: "after stage" });
  const reverted = inDirectory(nestedScope, [item], literalDir, [], { revision: "after unstage" });
  const historyUrl = commitsPath(nestedScope) + dirParam(literalDir);
  const commitUrl = commitFilesPath(nestedScope, headCommit, literalDir);
  const committed = commitFile("child", "child.txt");
  const fileUrl = commitFilePath(nestedScope, headCommit, committed, literalDir);
  const h = await opened({ list: root, respond: ({ path }) => {
    if (path === scopesPath()) return reply(catalog(homeScope));
    if (path === dirListPath(literalDir, homeScope)) return reply(ready);
    if (path === stagePath("stage")) return reply(added);
    if (path === stagePath("unstage")) return reply(reverted);
    if (path === historyUrl) return reply(commitHistory(nestedScope, [headCommit]));
    if (path === commitUrl) return reply(commitFiles(nestedScope, headCommit, [committed]));
    if (path === fileUrl) return reply(commitFileDiff(nestedScope, headCommit, committed, { diff: "+child commit\n" }));
  } }, commitWriteEnabled);
  await settle();
  h.click("changes-commit-toggle");
  assert.equal(h.$("changes-commit-generate").closest("[hidden]"), null);
  directoryButton(h, literalDir).dispatch("click");
  await settle();
  const before = h.calls.length;
  for (const id of ["changes-commit-toggle", "changes-commit-generate", "changes-commit-submit"]) {
    assert.ok(h.$(id).closest("[hidden]"));
    h.click(id);
  }
  assert.equal(h.calls.length, before);
  stageRow(h, "unstaged").action.dispatch("click");
  assertStageRequest(h, "stage", { scope: "current", dir: literalDir, revision: ready.revision, ids: [item.id] });
  await settle();
  checkStageRow(stageAll(h, "staged"));
  stageBulk(h, "staged").dispatch("click");
  assertStageRequest(h, "unstage", { scope: "current", dir: literalDir, revision: added.revision, ids: [staged.id] }, 2);
  await settle();
  assert.equal(h.$("changes-directory").title, nestedScope.path);
  assert.equal(stageRow(h, "unstaged").row.title, item.path);

  await openCommitList(h);
  assert.equal(h.calls.at(-1).path, historyUrl);
  const commit = h.commitRows()[0].children[0];
  assert.equal(commit.title, headCommit.id);
  commit.dispatch("click");
  assert.equal(h.calls.at(-1).path, commitUrl);
  await settle();
  assert.equal(h.calls.at(-1).path, fileUrl);
  assert.equal(h.$("changes-diff").textContent, "+child commit\n");
  h.click("changes-mode-working");
  await settle();
  assert.equal(h.calls.at(-1).path, dirListPath(literalDir, homeScope));
  assert.equal(h.$("changes-directory").title, nestedScope.path);
  assert.equal(h.$("changes-up").hidden, false);
});

test("Changes directories: a late child index write cannot replace the root listing", async () => {
  const rootItem = file("root", "root.txt", { staged_status: null, worktree_status: "M" });
  const childItem = { ...rootItem, id: "child", path: "child.txt" };
  const root = inDirectory(homeScope, [rootItem], "", [repoDir]);
  const child = inDirectory(repoScope, [childItem], repoDir, []);
  const result = deferred();
  const h = await opened({ list: root, respond: ({ path }) => {
    if (path === scopesPath()) return reply(catalog(homeScope));
    if (path === dirListPath(repoDir, homeScope)) return reply(child);
    if (path === stagePath("stage")) return result.promise;
  } });
  await settle();
  directoryButton(h, repoDir).dispatch("click");
  await settle();
  stageRow(h, "unstaged").action.dispatch("click");
  assertStageRequest(h, "stage", { scope: "current", dir: repoDir, revision: child.revision, ids: [childItem.id] });
  h.click("changes-up");
  await settle();
  assert.equal(stageRow(h, "unstaged").action.disabled, true);
  const requests = h.calls.length;
  result.resolve(reply(inDirectory(repoScope, [], repoDir, [], { revision: "done" })));
  await settle();
  assert.equal(h.calls.length, requests);
  assert.equal(h.$("changes-directory").title, homeScope.path);
  assert.equal(h.$("changes-stage-status").hidden, true);
  assert.equal(stageRow(h, "unstaged").row.title, rootItem.path);
  assert.equal(stageRow(h, "unstaged").action.disabled, false);
});

test("Changes directories: colliding display paths stage in a single batch by file ID", async () => {
  const display = "omitted-\uFFFD.txt";
  const items = ["raw-fe", "raw-ff"].map((id) => file(id, display, { staged_status: null, worktree_status: "A", untracked: true }));
  const root = inDirectory(homeScope, [], "", [repoDir]);
  const child = inDirectory(repoScope, items, repoDir, []);
  const staged = inDirectory(repoScope, items.map((item) => ({ ...item, staged_status: "A", worktree_status: null })), repoDir, [], { revision: "staged" });
  const h = await opened({ list: root, respond: ({ path }) => {
    if (path === scopesPath()) return reply(catalog(homeScope));
    if (path === dirListPath(repoDir, homeScope)) return reply(child);
    if (path === stagePath("stage")) return reply(staged);
  } });
  await settle();
  directoryButton(h, repoDir).dispatch("click");
  await settle();
  checkStageRow(stageAll(h, "unstaged"));
  assert.equal(stageBulk(h, "unstaged").textContent, "Add (2)");
  const before = h.calls.length;
  stageBulk(h, "unstaged").dispatch("click");
  await settle();
  assertStageRequest(h, "stage", { scope: "current", dir: repoDir, revision: child.revision, ids: ["raw-fe", "raw-ff"] });
  assert.deepEqual(h.calls.slice(before).map(({ method }) => method), ["POST"]);
});

test("Changes staging: a row adds only its selected file and Unstage uses the returned revision", async () => {
  const linked = scope("linked/α?+%", "feature"), other = file("other", "other.txt", { staged_status: null, worktree_status: "M" });
  const item = stagedFile("one", "new/name <α> & docs.txt", { staged_status: null, worktree_status: "R" });
  const listed = scopedManifest(linked, [item, other]);
  const added = scopedManifest(linked, [{ ...item, id: "after stage", staged_status: "R", worktree_status: null }, other], { revision: "after stage" });
  const reverted = scopedManifest(linked, [{ ...item, id: "after unstage" }, other], { revision: "after unstage" });
  const h = await opened({ list: scopedManifest(mainScope, [other]), respond: ({ path, method }) => {
    if (path === scopesPath()) return reply(catalog(mainScope, linked));
    if (path === scopedListPath(linked)) return reply(listed);
    if (method === "POST" && path === stagePath("stage")) return reply(added);
    if (method === "POST" && path === stagePath("unstage")) return reply(reverted);
  } });
  await settle();
  h.setScope(linked);
  await settle();
  const { action, check, row } = stageRow(h, "unstaged");
  assert.equal(action.textContent, "Add");
  assert.equal(action.getAttribute("aria-label"), "Add " + item.path);
  assert.equal(check.type, "checkbox");
  assert.equal(check.getAttribute("aria-label"), "Select unstaged file: " + item.path);
  assert.equal(stageAll(h, "unstaged").getAttribute("aria-label"), "Select all unstaged files");
  checkStageRow(stageRow(h, "unstaged", 1).check);
  stageAll(h, "unstaged").focus();
  for (const stop of [h.$("changes-unstaged-toggle"), stageBulk(h, "unstaged"), check, row, stageRow(h, "unstaged").revert, action]) {
    assert.equal(h.key("Tab").defaultPrevented, true);
    assert.equal(h.document.activeElement, stop);
  }
  assert.equal(h.key("Enter").defaultPrevented, undefined);
  const before = h.calls.length;
  action.dispatch("click", { detail: 0 });
  assertStageRequest(h, "stage", { scope: linked.id, revision: listed.revision, ids: [item.id] });
  await settle();
  assert.deepEqual(h.calls.slice(before).map(({ path }) => path), [stagePath("stage")]);
  assert.deepEqual(sideRows(h, "unstaged").map((row) => row.title), [other.path]);
  assert.equal(stageRow(h, "unstaged").check.checked, false);
  assert.equal(stageBulk(h, "unstaged").textContent, "Add (0)");

  const unstage = stageRow(h, "staged").action;
  assert.equal(unstage.textContent, "Unstage");
  assert.equal(unstage.getAttribute("aria-label"), "Unstage " + item.path);
  unstage.dispatch("click");
  assertStageRequest(h, "unstage", { scope: linked.id, revision: added.revision, ids: [added.files[0].id] }, 2);
  await settle();
  assert.equal(sideRows(h, "staged").length, 0);
  assert.equal(h.$("changes-unstaged-count").textContent, "2");
  assert.equal(h.$("changes-stage-status").hidden, true);
});

test("Changes revert: tracked rows discard worktree changes and untracked rows delete files", async () => {
  const tracked = file("tracked", "tracked.txt", { staged_status: null, worktree_status: "M" });
  const loose = file("loose", "untracked.txt", { status: "added", untracked: true, staged_status: null, worktree_status: "A" });
  const staged = file("staged", "staged.txt", { staged_status: "M", worktree_status: null });
  const list = scopedManifest(mainScope, [tracked, loose, staged]);
  const afterTracked = scopedManifest(mainScope, [loose, staged], { revision: "after tracked revert" });
  const afterLoose = scopedManifest(mainScope, [staged], { revision: "after untracked revert" });
  const prompts = [];
  const h = await opened({ list, confirm: (prompt) => { prompts.push(prompt); return true; }, respond: ({ path, method, body }) => {
    if (path === scopesPath()) return reply(catalog(mainScope));
    if (method === "POST" && path === stagePath("revert")) {
      return reply(JSON.parse(body).ids[0] === tracked.id ? afterTracked : afterLoose);
    }
  } });
  await settle();
  const rowFor = (path) => sideRows(h, "unstaged").find((row) => row.title === path);
  const trackedRow = rowFor(tracked.path), looseRow = rowFor(loose.path);
  const trackedRevert = trackedRow.parentNode.children[2], looseRevert = looseRow.parentNode.children[2];
  assert.equal(trackedRevert.title, "Discard unstaged changes");
  assert.equal(trackedRevert.getAttribute("aria-label"), "Revert " + tracked.path);
  assert.equal(looseRevert.title, "Delete untracked file");
  assert.equal(looseRevert.getAttribute("aria-label"), "Delete " + loose.path);
  assert.equal(stageRow(h, "staged", 0).revert, null, "staged rows keep only the Unstage action");

  trackedRevert.dispatch("click");
  assert.match(prompts.at(-1), /Discard unstaged changes to tracked\.txt/);
  assertStageRequest(h, "revert", { scope: mainScope.id, revision: list.revision, ids: [tracked.id] });
  await settle();
  assert.deepEqual(sideRows(h, "unstaged").map((row) => row.title), [loose.path]);

  const looseRevertAgain = rowFor(loose.path).parentNode.children[2];
  looseRevertAgain.dispatch("click");
  assert.match(prompts.at(-1), /Delete untracked file untracked\.txt/);
  assertStageRequest(h, "revert", { scope: mainScope.id, revision: afterTracked.revision, ids: [loose.id] }, 2);
  await settle();
  assert.equal(sideRows(h, "unstaged").length, 0);
});

test("Changes revert: a row inside a multi-row selection reverts every selected row", async () => {
  const tracked = file("tracked", "tracked.txt", { staged_status: null, worktree_status: "M" });
  const first = file("first", "first.txt", { status: "added", untracked: true, staged_status: null, worktree_status: "A" });
  const second = file("second", "second.txt", { status: "added", untracked: true, staged_status: null, worktree_status: "A" });
  const list = scopedManifest(mainScope, [tracked, first, second]);
  const cleared = scopedManifest(mainScope, [], { revision: "after batch revert" });
  const prompts = [];
  const h = await opened({ list, confirm: (prompt) => { prompts.push(prompt); return true; }, respond: ({ path, method }) => {
    if (path === scopesPath()) return reply(catalog(mainScope));
    if (method === "POST" && path === stagePath("revert")) return reply(cleared);
  } });
  await settle();
  for (const index of [0, 1, 2]) checkStageRow(stageRow(h, "unstaged", index).check);
  assert.equal(stageBulk(h, "unstaged").textContent, "Add (3)");

  // The middle row is part of the selection, so its own trash control discards
  // the whole batch in one request instead of only that file.
  stageRow(h, "unstaged", 1).revert.dispatch("click");
  assert.equal(prompts.length, 1);
  assert.match(prompts[0], /Revert 3 selected files\?/);
  assert.match(prompts[0], /delete 2 untracked files and discard unstaged changes to 1 tracked file/);
  assertStageRequest(h, "revert", { scope: mainScope.id, revision: list.revision, ids: [tracked.id, first.id, second.id] });
  await settle();
  assert.equal(sideRows(h, "unstaged").length, 0);
  assert.equal(stageBulk(h, "unstaged").textContent, "Add (0)");
});

test("Changes revert: a failed batch revert refreshes the list because rows may already be discarded", async () => {
  const tracked = file("tracked", "tracked.txt", { staged_status: null, worktree_status: "M" });
  const first = file("first", "first.txt", { status: "added", untracked: true, staged_status: null, worktree_status: "A" });
  const list = scopedManifest(mainScope, [tracked, first]);
  const partial = scopedManifest(mainScope, [first], { revision: "after partial revert" });
  let posted = false;
  const h = await opened({ list, confirm: () => true, respond: ({ path, method }) => {
    if (path === scopesPath()) return reply(catalog(mainScope));
    if (method === "POST" && path === stagePath("revert")) {
      posted = true;
      return reply({ code: "changes_update_failed", error: "could not delete tracked.txt" }, 500);
    }
    if (method === "GET" && path.split("?")[0].endsWith("/changes")) return reply(posted ? partial : list);
  } });
  await settle();
  for (const index of [0, 1]) checkStageRow(stageRow(h, "unstaged", index).check);
  stageRow(h, "unstaged", 0).revert.dispatch("click");
  await settle();
  // The server applies rows one at a time, so a failure can land after earlier
  // rows were discarded; the panel reloads instead of trusting the old list.
  assert.equal(h.evaluate("changesView.list.revision"), "after partial revert");
  assert.equal(sideRows(h, "unstaged").length, 1);
});

test("Changes stage: a row inside a multi-row selection stages every selected row", async () => {
  const tracked = file("tracked", "tracked.txt", { staged_status: null, worktree_status: "M" });
  const first = file("first", "first.txt", { status: "added", untracked: true, staged_status: null, worktree_status: "A" });
  const second = file("second", "second.txt", { status: "added", untracked: true, staged_status: null, worktree_status: "A" });
  const list = scopedManifest(mainScope, [tracked, first, second]);
  const staged = scopedManifest(mainScope, [
    { ...tracked, staged_status: "M", worktree_status: null },
    { ...first, staged_status: "A", worktree_status: null },
    { ...second, staged_status: "A", worktree_status: null },
  ], { revision: "after batch stage" });
  const h = await opened({ list, respond: ({ path, method }) => {
    if (path === scopesPath()) return reply(catalog(mainScope));
    if (method === "POST" && path === stagePath("stage")) return reply(staged);
  } });
  await settle();
  for (const index of [0, 1, 2]) checkStageRow(stageRow(h, "unstaged", index).check);
  assert.equal(stageBulk(h, "unstaged").textContent, "Add (3)");

  // The middle row's own Add control stages the whole selection, matching the
  // group button, rather than only that file.
  stageRow(h, "unstaged", 1).action.dispatch("click");
  assertStageRequest(h, "stage", { scope: mainScope.id, revision: list.revision, ids: [tracked.id, first.id, second.id] });
  await settle();
  assert.equal(sideRows(h, "unstaged").length, 0);
  assert.equal(sideRows(h, "staged").length, 3);
});

test("Changes file groups: each heading folds its own list, keeps its count, and remembers the choice", async () => {
  const both = stagedFile(), loose = file("loose", "untracked.txt", { status: "added", untracked: true, staged_status: null, worktree_status: "A" });
  const list = manifest([both, loose]), unstaged = manifest([{ ...both, staged_status: null }, loose], { revision: "after unstage" });
  const storage = new Map();
  const h = await opened({ list, storage, respond: ({ path, method }) => {
    if (method === "POST" && path === stagePath("unstage")) return reply(unstaged);
    if (path === sideDetailPath(list, both, "staged")) return reply(diff(list, both, { side: "staged", diff: "staged\n" }));
  } });
  await settle();
  const group = (section) => ({ toggle: h.$(`changes-${section}-toggle`), files: h.$(`changes-${section}-files`) });
  for (const section of ["staged", "unstaged"]) {
    const { toggle, files } = group(section);
    assert.equal(toggle.getAttribute("type"), "button");
    assert.equal(toggle.getAttribute("aria-expanded"), "true", "groups start expanded");
    assert.equal(toggle.getAttribute("aria-controls"), `changes-${section}-files`);
    assert.equal(files.hidden, false);
  }
  // A selected row keeps its diff and selection when its group folds.
  sideRows(h, "staged")[0].dispatch("click");
  await settle();
  assert.equal(h.$("changes-diff").textContent, "staged\n");
  group("staged").toggle.dispatch("click");
  assert.equal(group("staged").toggle.getAttribute("aria-expanded"), "false");
  assert.equal(group("staged").files.hidden, true);
  assert.equal(group("unstaged").files.hidden, false, "the other group is independent");
  assert.equal(h.$("changes-staged-count").textContent, "1", "the count stays visible while folded");
  assert.equal(h.$("changes-diff").textContent, "staged\n", "folding keeps the selected diff");
  assert.equal(stageBulk(h, "staged").textContent, "Unstage (1)", "the selection survives folding");
  assert.deepEqual(JSON.parse(storage.get("serve.changesGroups")), { staged: true });
  // Tab leaves the folded heading for the bulk action, then skips the folded rows.
  group("staged").toggle.focus();
  h.key("Tab");
  assert.equal(h.document.activeElement, stageBulk(h, "staged"));
  h.key("Tab");
  assert.equal(h.document.activeElement, stageAll(h, "unstaged"));
  // The bulk action still writes from a folded group, and the new inventory stays folded.
  stageBulk(h, "staged").dispatch("click");
  assertStageRequest(h, "unstage", { revision: list.revision, ids: [both.id] });
  await settle();
  assert.equal(h.$("changes-staged-count").textContent, "0");
  assert.equal(group("staged").files.hidden, true);
  // Refresh and a reopen both restore the fold; unfolding clears the preference.
  h.click("changes-refresh");
  await settle();
  assert.equal(group("staged").files.hidden, true);
  h.click("changes-close");
  h.flushHistory();
  h.click("changesbtn");
  await settle();
  assert.equal(group("staged").toggle.getAttribute("aria-expanded"), "false");
  assert.equal(group("staged").files.hidden, true);
  group("staged").toggle.dispatch("click");
  assert.equal(group("staged").toggle.getAttribute("aria-expanded"), "true");
  assert.equal(group("staged").files.hidden, false);
  assert.equal(storage.has("serve.changesGroups"), false, "nothing folded removes the preference");
});

for (const [section, otherSection, operation, verb, otherVerb] of [
  ["unstaged", "staged", "stage", "Add", "Unstage"],
  ["staged", "unstaged", "unstage", "Unstage", "Add"],
]) test(`Changes staging: Select all ${section} sends one ${operation} batch and clears selection`, async () => {
  const both = stagedFile("both", "shared.txt", { status: "modified", staged_status: "M" });
  const extra = file("extra", "nested/extra.txt", { staged_status: section === "staged" ? "M" : null,
    worktree_status: section === "unstaged" ? "M" : null });
  const list = inDirectory(homeScope, [both, extra], "", ["nested"]);
  const refreshed = inDirectory(homeScope, [both, extra].map((item) => ({ ...item, staged_status: section === "staged" ? null : "M",
    worktree_status: section === "unstaged" ? null : "M" })), "", ["nested"], { revision: "batch result" });
  const h = await opened({ list, respond: ({ path }) => path === stagePath(operation) ? reply(refreshed) : undefined });
  await settle();
  const all = stageAll(h, section), otherAll = stageAll(h, otherSection), bulk = stageBulk(h, section);
  const other = stageRow(h, otherSection).check;
  assert.equal(bulk.disabled, true);
  assert.equal(stageRow(h, section).action.textContent, verb);
  assert.equal(stageRow(h, otherSection).action.textContent, otherVerb);
  checkStageRow(stageRow(h, section).check);
  assert.equal(all.indeterminate, true);
  assert.equal(all.checked, false);
  assert.equal(other.checked, false, "the same path on the other side is independent");
  checkStageRow(other);
  checkStageRow(all);
  assert.equal(all.indeterminate, false);
  assert.equal(all.checked, true);
  assert.equal(stageRow(h, section, 1).check.checked, true);
  assert.equal(bulk.textContent, `${verb} (2)`);
  assert.equal(otherAll.checked, true);
  assert.equal(stageBulk(h, otherSection).textContent, `${otherVerb} (1)`);
  const before = h.calls.length;
  bulk.dispatch("click");
  assertStageRequest(h, operation, { scope: "current", revision: list.revision, ids: [both.id, extra.id] });
  await settle();
  assert.deepEqual(h.calls.slice(before).map(({ method }) => method), ["POST"]);
  assert.equal(bulk.textContent, `${verb} (0)`);
  assert.equal(stageBulk(h, otherSection).textContent, `${otherVerb} (1)`);
  assert.equal(otherAll.checked, false);
  assert.equal(otherAll.indeterminate, true);
  assert.equal(stageRow(h, otherSection).check.checked, true);
  assert.equal(stageRow(h, otherSection, 1).check.checked, false);
});

test("Changes staging: one in-flight mutation disables both groups and an error preserves selection", async () => {
  const result = deferred(), both = stagedFile(), list = manifest([both]);
  const h = await opened({ list, respond: ({ path }) => path === stagePath("stage") ? result.promise : undefined }, commitWriteEnabled);
  const draft = await openCommitPanel(h);
  setCommitDraft(draft, "Keep this draft");
  const submit = h.$("changes-commit-submit"), generate = h.$("changes-commit-generate");
  h.click("changes-commit-submit");
  assert.equal(submit.textContent, "确认提交？");
  const [unstaged, staged] = [stageRow(h, "unstaged"), stageRow(h, "staged")];
  const add = stageBulk(h, "unstaged"), unstage = stageBulk(h, "staged"), status = h.$("changes-stage-status");
  checkStageRow(unstaged.check);
  checkStageRow(staged.check);
  add.focus();
  add.dispatch("click");
  assert.equal(h.document.activeElement, h.$("changes-refresh"));
  assert.match(status.textContent, /Staging/);
  for (const node of [add, unstage, staged.action, unstaged.action, staged.check, unstaged.check,
    stageAll(h, "staged"), stageAll(h, "unstaged"), submit, generate]) {
    assert.equal(node.disabled, true);
    node.dispatch("click");
  }
  assertStageRequest(h, "stage", { revision: list.revision, ids: [both.id] });
  result.resolve(reply({ message: "The index is busy." }, 503));
  await settle();
  assert.equal(status.hidden, false);
  assert.match(status.textContent, /Could not stage files.*The index is busy/);
  assert.match(status.className, /\berror\b/);
  for (const row of [unstaged, staged]) {
    assert.equal(row.check.checked, true);
    assert.equal(row.check.disabled, false);
    assert.equal(row.action.disabled, false);
  }
  assert.equal(add.disabled, false);
  assert.equal(unstage.disabled, false);
  assert.equal(add.textContent, "Add (1)");
  assert.equal(draft.value, "Keep this draft");
  assert.equal(submit.disabled, false);
  assert.equal(submit.textContent, "提交", "the draft is retained but must be confirmed again");
});

test("Changes staging: 409 reloads the scoped inventory, preserves remaining checks, and never replays the POST", async () => {
  const result = deferred(), reload = deferred();
  const one = file("one", "a.txt", { staged_status: null, worktree_status: "M" });
  const two = file("two", "b.txt", { staged_status: null, worktree_status: "M" });
  const list = scopedManifest(mainScope, [one, two]);
  const fresh = scopedManifest(mainScope, [{ ...two, id: "fresh ID" }], { revision: "fresh revision" });
  const added = scopedManifest(mainScope, [{ ...two, staged_status: "M", worktree_status: null }], { revision: "after retry" });
  let writes = 0;
  const h = await opened({ list, respond: ({ path }) => {
    if (path === stagePath("stage")) return writes++ ? reply(added) : result.promise;
    if (path === scopedListPath(mainScope)) return reload.promise;
  } });
  await settle();
  const all = stageAll(h, "unstaged"), bulk = stageBulk(h, "unstaged"), status = h.$("changes-stage-status");
  checkStageRow(all);
  const before = h.calls.length;
  bulk.dispatch("click");
  result.resolve(reply({ code: "stale_revision" }, 409));
  await settle();
  assert.equal(status.hidden, false);
  assert.match(status.textContent, /working tree changed/i);
  assert.deepEqual(h.calls.slice(before).map(({ method, path }) => [method, path]), [
    ["POST", stagePath("stage")], ["GET", scopedListPath(mainScope)],
  ]);
  assert.equal(bulk.disabled, true);
  reload.resolve(reply(fresh));
  await settle();
  assert.equal(status.hidden, false);
  assert.equal(stageRow(h, "unstaged").check.checked, true);
  assert.equal(bulk.textContent, "Add (1)");
  assert.equal(bulk.disabled, false);
  assertStageRequest(h, "stage", { scope: mainScope.id, revision: list.revision, ids: [one.id, two.id] });
  bulk.dispatch("click");
  assertStageRequest(h, "stage", { scope: mainScope.id, revision: fresh.revision, ids: [fresh.files[0].id] }, 2);
  await settle();
  assert.equal(status.hidden, true);
  assert.equal(bulk.textContent, "Add (0)");
});

test("Changes staging: a cwd conflict shows the server error after reloading", async () => {
  const item = file("one", "note.txt", { staged_status: null, worktree_status: "M" });
  const list = scopedManifest(mainScope, [item]);
  const h = await opened({ list, respond: ({ path, method }) => {
    if (method === "POST" && path === stagePath("stage")) {
      return reply({ code: "cwd_unresolved", message: "Use /cd to set the session directory." }, 409);
    }
    if (path === scopedListPath(mainScope)) return reply(list);
  } });
  await settle();
  const before = h.calls.length;
  stageRow(h, "unstaged").action.dispatch("click");
  await settle();
  assertStageRequest(h, "stage", { scope: mainScope.id, revision: list.revision, ids: [item.id] });
  assert.deepEqual(h.calls.slice(before).map(({ method, path }) => [method, path]), [
    ["POST", stagePath("stage")], ["GET", scopedListPath(mainScope)],
  ]);
  const status = h.$("changes-stage-status");
  assert.match(status.textContent, /Could not stage files.*Use \/cd/);
  assert.match(status.className, /\berror\b/);
  assert.equal(stageRow(h, "unstaged").row.title, item.path);
  assert.equal(stageRow(h, "unstaged").action.disabled, false);
});

test("Changes staging: a late write cannot replace another worktree's inventory", async () => {
  const result = deferred(), linked = scope("other", "other worktree");
  const main = stagedFile(), other = file("other", "only-here.txt", { staged_status: null, worktree_status: "M" });
  const list = scopedManifest(mainScope, [main]), alternate = scopedManifest(linked, [other]);
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(catalog(mainScope, linked));
    if (path === scopedListPath(linked)) return reply(alternate);
    if (path === stagePath("stage")) return result.promise;
  } });
  await settle();
  stageRow(h, "unstaged").action.dispatch("click");
  h.setScope(linked);
  await settle();
  assert.equal(stageRow(h, "unstaged").action.disabled, true);
  const requests = h.calls.length;
  result.resolve(reply(scopedManifest(mainScope, [], { revision: "done" })));
  await settle();
  assert.equal(h.calls.length, requests);
  assert.equal(h.$("changes-directory").title, linked.path);
  assert.equal(stageRow(h, "unstaged").row.title, other.path);
  assert.equal(stageRow(h, "unstaged").action.disabled, false);
  assert.equal(h.$("changes-stage-status").hidden, true);
});

function selectableChangesFiles(section, names) {
  return names.map((name) => file(section + "/" + name, name + ".txt", {
    staged_status: section === "staged" ? "M" : null, worktree_status: section === "unstaged" ? "M" : null,
  }));
}
function clickChangesFileRow(h, section, index, modifiers = {}) {
  return stageRow(h, section, index).row.dispatch("click", modifiers);
}
function selectedChangesPaths(h, section) {
  return sideRows(h, section).filter((row) => row.parentNode.children[0].checked).map((row) => row.title);
}

const changesPickSections = ["staged", "unstaged"];
const changesPickCheck = ".changes-stage-check";
const changesPickStyle = between('<style id="changes-style">', '</style>', html).replace(/\/\*[\s\S]*?\*\//g, "");
// The DOM fixture does not resolve CSS. Check the rules paired with rendered state and focus.
function changesPickRule(selector, css = changesPickStyle.split("@media", 1)[0]) {
  for (const [, selectors, declarations] of css.matchAll(/([^{}]+)\{([^{}]+)\}/g)) {
    if (selectors.split(",").some((item) => item.trim() === selector)) return declarations.trim();
  }
  return "";
}
function assertChangesPickReveal(selector, css) {
  assert.match(changesPickRule(selector, css), /^--changes-stage-pick:\s*1;$/, `${selector} reveals the checkbox without changing layout`);
}
async function openedChangesPick(phone = false) {
  const list = manifest(changesPickSections.flatMap((section) => selectableChangesFiles(section, ["a", "b"])));
  const h = await opened({ phone, list });
  await settle();
  return h;
}

test("Changes pick: idle row and select-all checkboxes are hidden on desktop and phone", async () => {
  for (const phone of [false, true]) {
    const h = await openedChangesPick(phone);
    for (const section of changesPickSections) {
      const rows = sideRows(h, section);
      assert.equal(rows.length, 2);
      for (const check of [stageAll(h, section), ...rows.map((row) => row.parentNode.firstElementChild)]) {
        assert.equal(check.closest(changesPickCheck), check);
        assert.equal(check.closest("[hidden]"), null, "the checkbox is still present in the list");
        assert.equal(check.checked, false);
        assert.notEqual(check.indeterminate, true);
      }
    }
    assert.equal(h.document.activeElement, h.$("changes-close"));
  }
  assert.match(changesPickRule(changesPickCheck), /\bopacity:\s*var\(--changes-stage-pick,\s*0\);/,
    "idle checkboxes are transparent outside media queries");
});

test("Changes pick: hover reveals only the checkbox in the hovered row or header", () => {
  const hover = changesPickStyle.match(/@media\s*\(any-hover:\s*hover\)\s*\{((?:[^{}]|\{[^{}]*\})*)\}/)?.[1] ?? "";
  for (const owner of [".changes-stage-row", ".changes-stage-head"]) {
    assertChangesPickReveal(`${owner}:hover`, hover);
  }
});

test("Changes pick: selected rows and select-all show until the selection clears", async () => {
  const h = await openedChangesPick();
  for (const section of changesPickSections) {
    const all = stageAll(h, section), first = stageRow(h, section).check, second = stageRow(h, section, 1).check;
    clickChangesFileRow(h, section, 0, { ctrlKey: true });
    assert.deepEqual([first.checked, second.checked, all.checked, all.indeterminate], [true, false, false, true]);
    assertChangesPickReveal(`${changesPickCheck}:indeterminate`);
    assertChangesPickReveal(`${changesPickCheck}:indeterminate + *`);
    checkStageRow(all);
    assert.deepEqual([first.checked, second.checked, all.checked, all.indeterminate], [true, true, true, false]);
    assertChangesPickReveal(`${changesPickCheck}:checked`);
    assertChangesPickReveal(`${changesPickCheck}:checked + *`);
    checkStageRow(all, false);
    assert.deepEqual([first.checked, second.checked, all.checked, all.indeterminate], [false, false, false, false]);
  }
  assert.equal(h.document.activeElement, h.$("changes-close"), "nothing is focused within a row or section header");
  assert.match(changesPickRule(changesPickCheck), /\bopacity:\s*var\(--changes-stage-pick,\s*0\);/, "clearing returns to the idle style");
});

test("Changes pick: Tab reaches unchecked checkboxes in order and focus reveals them", async () => {
  for (const phone of [false, true]) {
    const h = await openedChangesPick(phone);
    h.$("changes-directory").focus();
    for (const section of changesPickSections) {
      const all = stageAll(h, section), stops = [all, h.$(`changes-${section}-toggle`)];
      for (const index of sideRows(h, section).keys()) {
        const { check, row, revert, action } = stageRow(h, section, index);
        stops.push(check, row);
        if (revert) stops.push(revert);
        stops.push(action);
      }
      for (const stop of stops) {
        assert.equal(h.key("Tab").defaultPrevented, true);
        assert.equal(h.document.activeElement, stop);
        assert.notEqual(stop.checked, true);
      }
    }
  }
  assertChangesPickReveal(`${changesPickCheck}:focus-visible`);
  for (const owner of [".changes-stage-row", ".changes-stage-head"]) {
    assertChangesPickReveal(`${owner}:focus-within`);
  }
});

test("Changes pick: revealing a checkbox preserves its hit area and sibling positions", async () => {
  const h = await openedChangesPick();
  for (const section of changesPickSections) {
    const all = stageAll(h, section), { check, row, revert, action } = stageRow(h, section);
    for (const selected of [false, true, false]) {
      checkStageRow(all, selected);
      assert.equal(row.dataset.stageSelected, String(selected));
      assert.equal(check.closest(changesPickCheck), check);
      assert.equal(all.closest(changesPickCheck), all);
      assert.deepEqual(check.closest(".changes-stage-row").children, [check, row, revert, action].filter(Boolean));
      assert.deepEqual(all.closest(".changes-stage-head").children.filter((child) => child.tagName !== "#text").slice(0, 3),
        [all, h.$(`changes-${section}-title`), stageBulk(h, section)]);
    }
    assert.ok(check.title, "the status remains available when the checkbox replaces its badge");
    assert.equal(check.title, row.children[0].title);
    assert.equal(all.title, `2 ${section} files`);
  }
  const rule = changesPickRule(changesPickCheck);
  assert.match(rule, /\binline-size:\s*18px;\s*block-size:\s*18px;\s*margin:\s*auto 0;/);
  assert.doesNotMatch(rule, /\b(?:display|visibility|transform|translate|scale|pointer-events)\s*:/);
  assert.match(rule, /\bopacity:\s*var\(--changes-stage-pick,\s*0\);/, "hiding changes paint, not the control box");
  assertChangesPickReveal(`${changesPickCheck}:checked`);
});

test("Changes pick: the checkbox gutter is absent from file and section header layout", () => {
  assert.match(changesPickRule(changesPickCheck), /\bposition:\s*absolute;/, "the checkbox cannot take up an inline track");
  // A row reserves one trailing track per action, so file, revert, and the
  // index action share a single line; the header only has its bulk action.
  const tracks = new Map([
    [".changes-stage-row", /\bgrid-template-columns:\s*minmax\(0,\s*1fr\)\s+auto\s+auto;/],
    [".changes-stage-head", /\bgrid-template-columns:\s*minmax\(0,\s*1fr\)\s+auto;/],
  ]);
  for (const [owner, tracksRule] of tracks) {
    const rule = changesPickRule(owner);
    assert.match(rule, /\bposition:\s*relative;/);
    assert.match(rule, tracksRule, `${owner} lays out its label and trailing actions without a checkbox track`);
  }
  assert.doesNotMatch(changesPickRule(".changes-stage-row"), /\bgrid-row\s*:/, "row actions never move to another line");
});

test("Changes pick: the overlay shares the leading markers and stays above a visible limit note", () => {
  assert.match(changesPickRule(changesPickCheck), /\bgrid-area:\s*1 \/ 1 \/ 2 \/ 2;/, "the checkbox stays on the first grid row");
  assert.match(changesPickRule(".changes-stage-head .changes-stage-limit"), /\bgrid-column:\s*1 \/ -1;/);
  // The arrow leads the count inside the disclosure button, so DOM order places the markers.
  const stagedToggle = between('<button id="changes-staged-toggle"', '</button>', html);
  assert.ok(stagedToggle.indexOf('class="changes-stage-arrow"') < stagedToggle.indexOf('id="changes-staged-count"'), "the arrow precedes the count");
  assert.match(changesPickRule(".changes-stage-toggle > .changes-count"), /\bmin-inline-size:\s*24px;\s*text-align:center;/);
  assert.doesNotMatch(changesPickRule(".changes-stage-toggle > .changes-count"), /\border\s*:/);
  for (const marker of [".changes-stage-row .changes-badge", ".changes-stage-head .changes-count"]) {
    assert.match(changesPickRule(marker), /^opacity:\s*calc\(1 - var\(--changes-stage-pick,\s*0\)\);$/,
      "the leading marker stays in layout but does not paint behind its revealed checkbox");
  }
});

test("Changes row selection: Shift ranges forward and backward in rendered order with a fixed anchor", async () => {
  const files = selectableChangesFiles("unstaged", ["a", "d", "b", "e", "c"]), list = manifest(files);
  const originalDiff = sideDetailPath(list, files[2], "worktree");
  const h = await opened({ list, respond: ({ path }) => path === originalDiff
    ? reply(diff(list, files[2], { side: "worktree", diff: "selected diff\n" })) : undefined });
  await settle();
  checkStageRow(stageAll(h, "unstaged"));
  clickChangesFileRow(h, "unstaged", 2);
  await settle();
  assert.deepEqual(selectedChangesPaths(h, "unstaged"), ["b.txt"]);
  assert.equal(h.calls.at(-1).path, originalDiff);
  assert.equal(h.$("changes-diff").textContent, "selected diff\n");
  const requests = h.calls.length;
  for (const [index, paths] of [[4, ["b", "e", "c"]], [0, ["a", "d", "b"]], [3, ["b", "e"]], [2, ["b"]]]) {
    clickChangesFileRow(h, "unstaged", index, { shiftKey: true });
    assert.deepEqual(selectedChangesPaths(h, "unstaged"), paths.map((path) => path + ".txt"));
    assert.equal(stageBulk(h, "unstaged").textContent, `Add (${paths.length})`);
  }
  assert.equal(h.calls.length, requests, "an anchored range does not open another diff");
});

test("Changes row selection: a cross-section Shift click acts as a plain diff click", async () => {
  const a = selectableChangesFiles("unstaged", ["a", "b", "c"]), b = selectableChangesFiles("staged", ["a", "staged-only"]);
  const list = manifest([{ ...a[0], staged_status: "M" }, ...a.slice(1), b[1]]);
  const h = await opened({ list });
  await settle();
  clickChangesFileRow(h, "unstaged", 0);
  clickChangesFileRow(h, "unstaged", 2, { shiftKey: true });
  clickChangesFileRow(h, "staged", 1, { shiftKey: true });
  assert.deepEqual(selectedChangesPaths(h, "staged"), ["staged-only.txt"]);
  assert.deepEqual(selectedChangesPaths(h, "unstaged"), [], "a cross-section range must not mix rows");
  assert.equal(h.calls.at(-1).path, sideDetailPath(list, b[1], "staged"));
  const requests = h.calls.length;
  clickChangesFileRow(h, "staged", 0, { shiftKey: true });
  assert.deepEqual(selectedChangesPaths(h, "staged"), ["a.txt", "staged-only.txt"]);
  assert.equal(stageAll(h, "staged").checked, true);
  assert.equal(h.calls.length, requests, "the cross-section click set a new anchor");
});

test("Changes row selection: Cmd and Ctrl toggle on and off and update the range anchor", async () => {
  const list = manifest(selectableChangesFiles("unstaged", ["a", "b", "c", "d", "e"]));
  const h = await opened({ list });
  await settle();
  clickChangesFileRow(h, "unstaged", 0);
  const requests = h.calls.length;
  for (const [index, key, names] of [
    [2, "metaKey", ["a", "c"]], [2, "metaKey", ["a"]], [4, "shiftKey", ["c", "d", "e"]],
    [1, "ctrlKey", ["b", "c", "d", "e"]], [3, "ctrlKey", ["b", "c", "e"]], [4, "shiftKey", ["d", "e"]],
  ]) {
    clickChangesFileRow(h, "unstaged", index, { [key]: true });
    assert.deepEqual(selectedChangesPaths(h, "unstaged"), names.map((name) => name + ".txt"));
  }
  assert.equal(h.calls.length, requests);
  assert.equal(stageAll(h, "unstaged").indeterminate, true);
});

test("Changes row selection: select-all keeps a range anchor and clearing all resets it", async () => {
  const files = selectableChangesFiles("unstaged", ["a", "b", "c", "d"]), list = manifest(files);
  const h = await opened({ list });
  await settle();
  const all = stageAll(h, "unstaged");
  clickChangesFileRow(h, "unstaged", 1);
  checkStageRow(all);
  assert.deepEqual(selectedChangesPaths(h, "unstaged"), files.map(({ path }) => path));
  clickChangesFileRow(h, "unstaged", 2, { shiftKey: true });
  assert.deepEqual(selectedChangesPaths(h, "unstaged"), ["b.txt", "c.txt"]);
  assert.equal(all.checked, false);
  assert.equal(all.indeterminate, true);
  checkStageRow(all);
  checkStageRow(all, false);
  assert.deepEqual(selectedChangesPaths(h, "unstaged"), []);
  assert.equal(all.indeterminate, false);
  clickChangesFileRow(h, "unstaged", 3, { shiftKey: true });
  assert.deepEqual(selectedChangesPaths(h, "unstaged"), ["d.txt"]);
  assert.equal(h.calls.at(-1).path, sideDetailPath(list, files[3], "worktree"));
});

test("Changes row selection: Shift+Space extends the range from a focused row", async () => {
  const list = manifest(selectableChangesFiles("unstaged", ["a", "b", "c"]));
  const h = await opened({ list });
  await settle();
  const [first, second, third] = [0, 1, 2].map((index) => stageRow(h, "unstaged", index));
  stageAll(h, "unstaged").focus();
  for (const stop of [h.$("changes-unstaged-toggle"), first.check, first.row]) {
    assert.equal(h.key("Tab").defaultPrevented, true);
    assert.equal(h.document.activeElement, stop);
  }
  assert.equal(h.key("Enter").defaultPrevented, undefined);
  first.row.dispatch("click", { detail: 0 }); // Native Enter activation in the browser.
  for (const stop of [first.revert, first.action, second.check, second.row, second.revert, second.action, third.check, third.row]) {
    h.key("Tab");
    assert.equal(h.document.activeElement, stop);
  }
  const requests = h.calls.length;
  assert.equal(h.key(" ", { shiftKey: true }).defaultPrevented, true);
  assert.equal(third.row.getAttribute("aria-keyshortcuts"), "Shift+Space");
  assert.deepEqual(selectedChangesPaths(h, "unstaged"), ["a.txt", "b.txt", "c.txt"]);
  assert.equal(h.document.activeElement, third.row);
  assert.equal(h.calls.length, requests);
});

test("Changes row selection: Shift-click on a checkbox extends from the anchor row", async () => {
  const list = manifest(selectableChangesFiles("unstaged", ["a", "b", "c"]));
  const h = await opened({ list });
  await settle();
  checkStageRow(stageRow(h, "unstaged", 0).check);
  assert.deepEqual(selectedChangesPaths(h, "unstaged"), ["a.txt"]);
  const box = stageRow(h, "unstaged", 2).check;
  box.dispatch("click", { shiftKey: true });
  checkStageRow(box);
  assert.deepEqual(selectedChangesPaths(h, "unstaged"), ["a.txt", "b.txt", "c.txt"]);
  assert.equal(box.checked, true, "the shift-clicked row itself stays selected");
});

test("Changes row selection: a Shift-click marker never widens a later plain toggle", async () => {
  const list = manifest(selectableChangesFiles("unstaged", ["a", "b", "c"]));
  const h = await opened({ list });
  await settle();
  checkStageRow(stageRow(h, "unstaged", 0).check);
  const third = stageRow(h, "unstaged", 2).check;
  third.dispatch("click", { shiftKey: true });
  checkStageRow(third);
  const middle = stageRow(h, "unstaged", 1).check;
  middle.dispatch("click");
  checkStageRow(middle, false);
  assert.deepEqual(selectedChangesPaths(h, "unstaged"), ["a.txt", "c.txt"]);
});

for (const [section, otherSection, side, operation] of [
  ["unstaged", "staged", "worktree", "stage"],
  ["staged", "unstaged", "staged", "unstage"],
]) test(`Changes row selection: one Shift-range ${operation} clears only its own section and anchor`, async () => {
  const files = selectableChangesFiles(section, ["src/a", "src/b space", "docs/α", "outside"]);
  const [other] = selectableChangesFiles(otherSection, ["already selected"]);
  const list = scopedManifest(mainScope, [...files, other], { revision: "range revision" });
  // Keep the anchor on this side so losing the row cannot hide a stale anchor.
  const fresh = scopedManifest(mainScope, [files[0], files[3], other], { revision: "after range" });
  const h = await opened({ list, respond: ({ path }) => path === stagePath(operation) ? reply(fresh) : undefined });
  await settle();
  clickChangesFileRow(h, section, 0);
  clickChangesFileRow(h, section, 2, { shiftKey: true });
  checkStageRow(stageAll(h, otherSection));
  stageBulk(h, section).dispatch("click");
  assertStageRequest(h, operation, { scope: mainScope.id, revision: list.revision, ids: files.slice(0, 3).map(({ id }) => id) });
  await settle();
  assert.deepEqual(selectedChangesPaths(h, section), []);
  assert.deepEqual(selectedChangesPaths(h, otherSection), [other.path]);
  assert.equal(stageBulk(h, section).disabled, true);
  assert.equal(stageAll(h, section).indeterminate, false);
  assert.ok(!h.calls.some(({ path }) => path === scopedListPath(mainScope)), "the write supplied the fresh inventory");
  clickChangesFileRow(h, section, 1, { shiftKey: true });
  assert.deepEqual(selectedChangesPaths(h, section), [files[3].path]);
  assert.equal(h.calls.at(-1).path, sideDetailPath(fresh, files[3], side));
});

test("Changes row selection: a failed batch freezes gestures during flight and retains selection and anchor", async () => {
  const pending = deferred(), files = selectableChangesFiles("unstaged", ["a", "b", "c", "d"]), list = manifest(files);
  const h = await opened({ list, respond: ({ path }) => path === stagePath("stage") ? pending.promise : undefined });
  await settle();
  clickChangesFileRow(h, "unstaged", 1);
  clickChangesFileRow(h, "unstaged", 3, { shiftKey: true });
  stageBulk(h, "unstaged").dispatch("click");
  assertStageRequest(h, "stage", { revision: list.revision, ids: files.slice(1).map(({ id }) => id) });
  clickChangesFileRow(h, "unstaged", 0, { metaKey: true });
  clickChangesFileRow(h, "unstaged", 3, { ctrlKey: true });
  assert.deepEqual(selectedChangesPaths(h, "unstaged"), ["b.txt", "c.txt", "d.txt"]);
  pending.resolve(reply({ message: "Index busy." }, 503));
  await settle();
  assert.deepEqual(selectedChangesPaths(h, "unstaged"), ["b.txt", "c.txt", "d.txt"]);
  assert.match(h.$("changes-stage-status").textContent, /Index busy/);
  clickChangesFileRow(h, "unstaged", 0, { shiftKey: true });
  assert.deepEqual(selectedChangesPaths(h, "unstaged"), ["a.txt", "b.txt"]);
  assert.equal(h.calls.filter(({ method }) => method === "POST").length, 1);
});

test("Changes row selection: 409 drops moved rows and invalidates their old anchor", async () => {
  const files = selectableChangesFiles("unstaged", ["a", "b", "c", "d"]), list = scopedManifest(mainScope, files);
  const [a, b, c] = files;
  const fresh = scopedManifest(mainScope, [a, { ...b, staged_status: "M", worktree_status: null }, { ...c, id: "changed ID" }], { revision: "fresh after stale" });
  const h = await opened({ list, respond: ({ path }) => {
    if (path === stagePath("stage")) return reply({ code: "stale_revision" }, 409);
    if (path === scopedListPath(mainScope)) return reply(fresh);
  } });
  await settle();
  clickChangesFileRow(h, "unstaged", 1);
  clickChangesFileRow(h, "unstaged", 3, { shiftKey: true });
  stageBulk(h, "unstaged").dispatch("click");
  assertStageRequest(h, "stage", { scope: mainScope.id, revision: list.revision, ids: files.slice(1).map(({ id }) => id) });
  await settle();
  assert.deepEqual(selectedChangesPaths(h, "unstaged"), ["c.txt"]);
  assert.deepEqual(selectedChangesPaths(h, "staged"), []);
  assert.match(h.$("changes-stage-status").textContent, /working tree changed/i);
  clickChangesFileRow(h, "unstaged", 0, { shiftKey: true });
  assert.deepEqual(selectedChangesPaths(h, "unstaged"), ["a.txt"]);
  assert.equal(h.calls.at(-1).path, sideDetailPath(fresh, a, "worktree"));
  assert.equal(h.calls.filter(({ method }) => method === "POST").length, 1);
});

test("Changes row selection: 201 selected files send nothing; exactly 200 send one batch", async () => {
  const files = selectableChangesFiles("unstaged", Array.from({ length: 201 }, (_, index) => `file-${index}`));
  const list = manifest(files), fresh = manifest([], { revision: "after 200" });
  const h = await opened({ list, respond: ({ path }) => path === stagePath("stage") ? reply(fresh) : undefined });
  await settle();
  const bulk = stageBulk(h, "unstaged");
  checkStageRow(stageAll(h, "unstaged"));
  assert.equal(bulk.textContent, "Add (201)");
  assert.equal(bulk.disabled, true);
  const limit = h.$("changes-unstaged-selection-limit");
  assert.equal(limit.hidden, false);
  assert.match(limit.textContent, /200.*201 selected/i);
  assert.equal(stageRow(h, "unstaged").action.disabled, false);
  const requests = h.calls.length;
  bulk.dispatch("click");
  assert.equal(h.calls.length, requests, "even a synthetic click may not bypass the cap");
  clickChangesFileRow(h, "unstaged", 200, { ctrlKey: true });
  assert.equal(limit.hidden, true);
  assert.equal(bulk.disabled, false);
  assert.equal(bulk.textContent, "Add (200)");
  bulk.dispatch("click");
  assertStageRequest(h, "stage", { revision: list.revision, ids: files.slice(0, 200).map(({ id }) => id) });
  await settle();
});

const commitWriteEnabled = { features: { changes: true, changes_commits: true, changes_commit: true } };
const commitSubmitPath = "/sessions/" + encodeURIComponent(defaultId) + "/commit";
const commitMessagePath = (scope) => commitSubmitPath + "-message?scope=" + encodeURIComponent(scope.id);
async function openCommitPanel(h) {
  await settle();
  const toggle = h.$("changes-commit-toggle"), message = h.$("changes-commit-message");
  assert.equal(toggle.hidden, false);
  h.click("changes-commit-toggle");
  assert.equal(toggle.getAttribute("aria-expanded"), "true");
  if (h.evaluate("isPhoneLayout()")) {
    assert.notEqual(h.document.activeElement, message);
    tapCommitMessage(message);
  } else assert.equal(h.document.activeElement, message);
  return message;
}
function tapCommitMessage(message) {
  message.dispatch("pointerdown", { pointerId: 1, pointerType: "touch", detail: 1 });
  message.focus();
  message.dispatch("pointerup", { pointerId: 1, pointerType: "touch", detail: 1 });
  message.dispatch("click", { detail: 1 });
}
function setCommitDraft(message, text) {
  message.value = text;
  message.dispatch("input");
}

test("Changes commit: phone taps keep the keyboard closed until the message is tapped", async () => {
  const h = await opened({ phone: true, list: scopedManifest(mainScope, [stagedFile()]) }, commitWriteEnabled);
  await settle();
  const toggle = h.$("changes-commit-toggle"), message = h.$("changes-commit-message");
  toggle.focus();
  toggle.dispatch("click", { detail: 1 });
  assert.equal(toggle.getAttribute("aria-expanded"), "true");
  assert.equal(h.$("changes-commit-panel").hidden, false);
  assert.equal(h.document.activeElement, toggle, "opening by touch does not summon the soft keyboard");
  assert.equal(message.readOnly, true, "the phone editor is locked until an explicit tap");
  message.focus();
  assert.notEqual(h.document.activeElement, message, "programmatic focus cannot unlock the phone editor");
  tapCommitMessage(message);
  assert.equal(h.document.activeElement, message);
  assert.equal(message.readOnly, false);
  setCommitDraft(message, "Written after an explicit tap");
  assert.equal(message.value, "Written after an explicit tap");
  assert.equal(h.$("changes-commit-submit").disabled, false);
  h.click("changes-commit-toggle");
  assert.equal(toggle.getAttribute("aria-expanded"), "false");
  toggle.dispatch("click", { detail: 0 });
  assert.equal(h.document.activeElement, toggle, "phone keyboard activation also leaves the editor unfocused");
});

test("Changes moving: the commit editor and selectable body text do not move the dialog", async () => {
  const h = await opened({ list: scopedManifest(mainScope, [stagedFile()]) }, commitWriteEnabled);
  const message = await openCommitPanel(h), commitPanel = h.$("changes-commit-panel");
  const input = commitPanel.appendChild(h.document.createElement("input"));
  const editable = commitPanel.appendChild(h.document.createElement("p"));
  editable.setAttribute("contenteditable", "true");
  editable.append("Editable body text");
  for (const target of [message, input, editable.children[0], h.$("changes-commit-scope-note")]) {
    const send = changesMovePointer(target);
    assert.equal(send("pointerdown").defaultPrevented, undefined);
    assert.equal(send("pointermove", 24, 16).defaultPrevented, undefined);
    assert.equal(send("mousemove", 24, 16).defaultPrevented, undefined);
    assert.equal(send("pointerup", 24, 16).defaultPrevented, undefined);
    assert.equal(changesHeader(h).hasPointerCapture(7), false);
    assert.equal(panelOffset(h), undefined);
  }
  setCommitDraft(message, "A draft remains editable");
  assert.equal(message.value, "A draft remains editable");
});

test("Changes conflicts: one group, no diff request, and commits blocked on desktop and phone", async () => {
  const conflict = stagedFile("conflict", "conflict.txt", {
    unmerged: true, status: "unknown", staged_status: "U", worktree_status: "U", old_path: null,
  });
  const staged = stagedFile("staged", "staged.txt", { status: "modified", staged_status: "M", worktree_status: null });
  const unstaged = stagedFile("worktree", "unstaged.txt", { staged_status: null });
  const list = scopedManifest(mainScope, [staged, unstaged, conflict]);
  for (const phone of [false, true]) {
    const h = await opened({ phone, list }, commitWriteEnabled);
    const message = await openCommitPanel(h);
    assert.deepEqual(sideRows(h, "staged").map((row) => row.title), [staged.path]);
    assert.deepEqual(sideRows(h, "unstaged").map((row) => row.title), [unstaged.path]);
    const [conflictRow] = sideRows(h, "conflicts");
    assert.equal(conflictRow.title, conflict.path);
    assert.equal(conflictRow.children[0].textContent, "U");
    assert.equal(sideRows(h, "conflicts").length, 1);
    assert.equal(h.$("changes-conflicts-count").textContent, "1");
    assert.equal(h.$("changes-file-groups").firstElementChild, h.$("changes-conflicts"));
    assert.equal(h.$("changes-count").textContent, "3");
    assert.equal(h.$("changes-staged-summary").textContent, "1 file staged, +7 −2");

    setCommitDraft(message, "Do not commit yet");
    assert.equal(h.$("changes-commit-submit").disabled, true);
    const notice = h.$("changes-commit-conflict-note");
    assert.equal(notice.hidden, false);
    assert.match(notice.textContent, /resolve.*conflicts.*before committing/i);
    h.click("changes-commit-submit");
    h.click("changes-commit-submit");
    assert.equal(h.calls.some(({ method }) => method === "POST"), false);

    const calls = h.calls.length;
    conflictRow.dispatch("click");
    await settle();
    assert.equal(h.calls.length, calls, "a conflict must not request either diff side");
    assert.equal(h.$("changes-diff").hidden, true);
    assert.match(h.$("changes-detail-status").textContent, /unresolved merge conflicts/i);
    assert.equal(h.$("changes-listpane").hidden, phone);
    assert.equal(h.$("changes-detail").hidden, false);
    assert.equal(columnHandle(h).hidden, phone);
    if (phone) {
      h.click("changes-back");
      h.flushHistory();
      assert.equal(h.$("changes-listpane").hidden, false);
      assert.equal(h.document.activeElement, conflictRow);
    }
  }
});

test("Changes conflicts: a clipped list blocks commit until Refresh shows resolution", async () => {
  const staged = stagedFile();
  const list = scopedManifest(mainScope, [staged], { conflict_count: 3, truncated: true });
  const h = await opened({ list, respond: ({ path }) => path === scopedListPath(mainScope)
    ? reply(scopedManifest(mainScope, [staged], { revision: "resolved" })) : undefined }, commitWriteEnabled);
  const message = await openCommitPanel(h), submit = h.$("changes-commit-submit");
  setCommitDraft(message, "Keep the draft while resolving");
  assert.equal(h.$("changes-conflicts-count").textContent, "3");
  assert.equal(sideRows(h, "conflicts").length, 0);
  assert.equal(submit.disabled, true);

  h.click("changes-refresh");
  assert.equal(submit.disabled, true, "submission remains disabled while the list reloads");
  await settle();
  assert.equal(h.$("changes-conflicts").hidden, true);
  assert.equal(h.$("changes-commit-conflict-note").hidden, true);
  assert.equal(submit.disabled, false);
  assert.equal(message.value, "Keep the draft while resolving");
  assert.equal(h.calls.some(({ method }) => method === "POST"), false);
});

test("Changes commit: two-step confirmation posts the exact scoped draft once and opens Committed on success", async () => {
  const item = stagedFile(), list = scopedManifest(mainScope, [item]);
  const result = deferred();
  const h = await opened({ list, respond: ({ path }) => {
    if (path === commitSubmitPath) return result.promise;
    if (path === scopesPath()) return reply(catalog(mainScope));
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [headCommit], { branch: "main" }));
  } }, commitWriteEnabled);
  const message = await openCommitPanel(h), submit = h.$("changes-commit-submit"), generate = h.$("changes-commit-generate");
  const summary = h.$("changes-staged-summary"), postCalls = () => h.calls.filter(({ method }) => method === "POST");
  assert.equal(h.$("changes-commit-label").getAttribute("for"), "changes-commit-message");
  assert.equal(summary.textContent, "1 file staged, +7 −2");
  assert.equal(submit.disabled, true);
  h.key("Tab");
  assert.equal(h.document.activeElement, generate);
  h.key("Tab", { shiftKey: true });
  assert.equal(h.document.activeElement, message);
  h.key("Escape");
  assert.equal(h.$("changes").hidden, false);
  setCommitDraft(message, "Rename sample\n\nDescribe why.");
  h.click("changes-commit-submit");
  assert.equal(postCalls().length, 0);
  assert.equal(submit.textContent, "确认提交？");
  setCommitDraft(message, "Rename sample\n\nUpdated body.");
  assert.equal(submit.textContent, "提交", "edits require a fresh confirmation");
  h.click("changes-commit-submit");
  assert.equal(postCalls().length, 0);
  submit.focus();
  h.click("changes-commit-submit");
  assert.equal(postCalls().length, 1);
  assert.equal(h.document.activeElement, message, "disabling the focused action keeps focus inside the modal");
  const [request] = postCalls();
  assert.equal(request.path, commitSubmitPath);
  assert.equal(request.headers.Authorization, "Bearer " + token);
  assert.equal(request.headers["Content-Type"], "application/json");
  assert.deepEqual(JSON.parse(request.body), { scope: mainScope.id, message: "Rename sample\n\nUpdated body." });
  assert.equal(submit.disabled, true);
  assert.equal(generate.disabled, true);
  assert.equal(message.readOnly, true);
  h.click("changes-commit-submit");
  assert.equal(postCalls().length, 1);
  result.resolve(reply({ commit: { id: headCommit.id, short_id: "ab123cd", branch: "main" } }));
  for (let round = 0; round < 3; round += 1) await settle();
  assert.equal(h.calls.at(-1).path, commitsPath(mainScope));
  assert.equal(h.$("changes-mode-committed").getAttribute("aria-pressed"), "true");
  assert.equal(h.$("changes-mode-working").getAttribute("aria-pressed"), "false");
  assert.equal(h.$("changes-files").hidden, true);
  assert.equal(h.commitRows().length, 1);
  assert.equal(h.$("changes-commit-panel").hidden, true);
  assert.equal(message.value, "");
  assert.equal(postCalls().length, 1);
  h.click("changes-mode-working");
  await settle();
  assert.equal(h.$("changes-commit-panel").hidden, true, "returning to Working tree keeps the editor closed");
});

test("Changes commit: a sync-capable client closes the editor and keeps Sync available after success", async () => {
  const item = stagedFile(), list = scopedManifest(mainScope, [item]);
  const result = deferred(), reload = deferred();
  const h = await opened({ list, respond: ({ path }) => {
    if (path === commitSubmitPath) return result.promise;
    if (path === scopesPath()) return reply(catalog(mainScope));
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [headCommit], { branch: "main" }));
    if (path === scopedListPath(mainScope)) return reload.promise;
  } }, syncEnabled);
  await settle();
  const sync = h.$("changes-sync"), historyCalls = () => h.calls.filter(({ path }) => path === commitsPath(mainScope));
  const panel = h.$("changes-commit-panel"), toggle = h.$("changes-commit-toggle");
  assert.equal(sync.hidden, false);
  assert.equal(sync.disabled, false);
  const message = await openCommitPanel(h);
  setCommitDraft(message, "Commit, then sync");
  h.click("changes-commit-submit");
  h.click("changes-commit-submit");
  result.resolve(reply({ commit: { id: headCommit.id, short_id: "ab123cd", branch: "main" } }));
  await settle();
  assert.equal(h.calls.at(-1).path, scopedListPath(mainScope));
  assert.equal(panel.hidden, true, "the editor closes before the working tree reloads");
  assert.equal(toggle.getAttribute("aria-expanded"), "false");
  assert.equal(h.document.activeElement, toggle);
  assert.equal(message.value, "");
  reload.resolve(reply(scopedManifest(mainScope)));
  await settle();
  assert.equal(panel.hidden, true, "the refreshed working tree keeps the editor closed");
  assert.equal(h.$("changes").hidden, false, "the modal stays open");
  assert.equal(sync.hidden, false, "Sync stays visible once the commit response resolves");
  assert.equal(sync.closest("[hidden]"), null, "no hidden ancestor can collapse Sync");
  assert.equal(sync.disabled, false, "the reloaded working tree re-enables Sync");
  assert.equal(h.$("changes-mode-working").getAttribute("aria-pressed"), "true");
  assert.equal(historyCalls().length, 0, "Committed does not open over the Sync control");
  const notice = h.$("changes-commit-result");
  assert.equal(notice.textContent, "Committed ab123cd");
  assert.equal(notice.closest("[hidden]"), null);
  // Sync still yields to the Committed view and returns with the Working tree.
  h.click("changes-mode-committed");
  assert.equal(sync.hidden, true);
  assert.equal(sync.disabled, true);
  await settle();
  assert.equal(historyCalls().length, 1);
  h.click("changes-mode-working");
  assert.equal(sync.hidden, false);
  await settle();
  assert.equal(sync.disabled, false);
  assert.equal(panel.hidden, true);
  await openCommitPanel(h);
  assert.equal(message.value, "");
  assert.equal(message.readOnly, false);
  assert.equal(h.$("changes-staged-summary").textContent, "0 files staged, +0 −0");
  h.click("changes-commit-submit");
  assert.equal(h.calls.filter(({ path }) => path === commitSubmitPath).length, 1);
});

test("Changes commit: success received in Committed clears the editor for the Working tree", async () => {
  const list = scopedManifest(mainScope, [stagedFile()]), result = deferred();
  const h = await opened({ list, respond: ({ path }) => {
    if (path === commitSubmitPath) return result.promise;
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [olderCommit]));
    if (path === scopedListPath(mainScope)) return reply(scopedManifest(mainScope));
  } }, syncEnabled);
  const message = await openCommitPanel(h);
  setCommitDraft(message, "Commit while viewing history");
  h.click("changes-commit-submit");
  h.click("changes-commit-submit");
  await openCommitList(h);
  result.resolve(reply({ commit: { id: headCommit.id, short_id: "ab123cd", branch: "main" } }));
  await settle();
  assert.equal(h.$("changes-mode-committed").getAttribute("aria-pressed"), "true");
  h.click("changes-mode-working");
  await settle();
  assert.equal(h.$("changes-commit-panel").hidden, true, "a response received in Committed must close the editor");
  assert.equal(message.value, "");
});

test("Changes commit: nothing_staged is inline, leaves the draft, and never resends the commit", async () => {
  const list = scopedManifest(mainScope, [stagedFile()]);
  const h = await opened({ list, respond: ({ path }) => {
    if (path === commitSubmitPath) return reply({ code: "nothing_staged", error: "no changes" }, 409);
    if (path === scopedListPath(mainScope)) return reply(scopedManifest(mainScope));
  } }, commitWriteEnabled);
  const message = await openCommitPanel(h);
  setCommitDraft(message, "This draft stays");
  h.click("changes-commit-submit");
  h.click("changes-commit-submit");
  await settle();
  assert.equal(h.calls.filter(({ method }) => method === "POST").length, 1);
  assert.match(h.$("changes-commit-status").textContent, /^Nothing staged.*nothing_staged/);
  assert.match(h.$("changes-commit-status").className, /\berror\b/);
  assert.equal(h.$("changes-staged-summary").textContent, "0 files staged, +0 −0");
  assert.equal(h.$("changes-commit-panel").hidden, false);
  assert.equal(message.value, "This draft stays");
  assert.equal(h.$("changes-commit-submit").textContent, "提交");
});

test("Changes commit: errors prefer message, then legacy error, and never display undefined", async () => {
  const list = scopedManifest(mainScope, [stagedFile()]);
  for (const [body, text] of [
    [{ code: "cwd_unresolved", message: "Use /cd to set the session directory.", error: "legacy text" }, "Use /cd to set the session directory."],
    [{ code: "cwd_unresolved", error: "legacy text" }, "legacy text"],
    [{ code: "cwd_unresolved" }, "Request failed."],
  ]) {
    const h = await opened({ list, respond: ({ path }) => path === commitSubmitPath
      ? { ...reply(body, 409), statusText: "" } : undefined }, commitWriteEnabled);
    const message = await openCommitPanel(h);
    setCommitDraft(message, "Keep draft after error");
    h.click("changes-commit-submit");
    h.click("changes-commit-submit");
    await settle();
    assert.equal(h.$("changes-commit-status").textContent, "Could not commit. (cwd_unresolved) 409 " + text);
    assert.equal(message.value, "Keep draft after error");
    assert.equal(h.calls.filter(({ method }) => method === "POST").length, 1);
  }
});

test("Changes commit AI: phone generation keeps focus out of the message editor", async () => {
  const pending = deferred(), list = scopedManifest(mainScope, [stagedFile()]);
  const h = await opened({ phone: true, list, respond: ({ path }) =>
    path === commitMessagePath(mainScope) ? pending.promise : undefined }, commitWriteEnabled);
  await settle();
  const toggle = h.$("changes-commit-toggle"), generate = h.$("changes-commit-generate"), message = h.$("changes-commit-message");
  toggle.focus();
  toggle.dispatch("click", { detail: 1 });
  generate.focus();
  generate.dispatch("click", { detail: 1 });
  assert.equal(h.document.activeElement, generate, "starting generation does not summon the soft keyboard");
  assert.equal(generate.disabled, true);
  assert.equal(message.readOnly, true);
  pending.resolve(reply({ message: "Generated without keyboard", model: "m1" }));
  await settle();
  assert.equal(message.value, "Generated without keyboard");
  assert.notEqual(h.document.activeElement, message, "generation completion does not focus the editor");
  assert.equal(message.readOnly, true, "completion leaves the phone editor locked");
  message.focus();
  assert.notEqual(h.document.activeElement, message, "native or programmatic focus restoration is rejected");
  tapCommitMessage(message);
  assert.equal(h.document.activeElement, message);
  assert.equal(message.readOnly, false);
  setCommitDraft(message, "Edited after an explicit tap");
  assert.equal(message.value, "Edited after an explicit tap");
  assert.equal(h.$("changes-commit-submit").disabled, false);
  generate.focus();
  assert.equal(message.readOnly, true, "leaving the editor locks it again");
});

test("Changes commit AI: phone generation errors keep the editor locked", async () => {
  const pending = deferred(), list = scopedManifest(mainScope, [stagedFile()]);
  const h = await opened({ phone: true, list, respond: ({ path }) =>
    path === commitMessagePath(mainScope) ? pending.promise : undefined }, commitWriteEnabled);
  await settle();
  const toggle = h.$("changes-commit-toggle"), generate = h.$("changes-commit-generate"), message = h.$("changes-commit-message");
  toggle.focus();
  toggle.dispatch("click", { detail: 1 });
  generate.focus();
  generate.dispatch("click", { detail: 1 });
  assert.equal(message.readOnly, true);
  pending.resolve(reply({ code: "model_unavailable", error: "no model" }, 503));
  await settle();
  assert.match(h.$("changes-commit-status").textContent, /model_unavailable/);
  assert.equal(message.readOnly, true);
  message.focus();
  assert.notEqual(h.document.activeElement, message, "an error cannot restore focus to the phone editor");
  tapCommitMessage(message);
  assert.equal(h.document.activeElement, message);
  assert.equal(message.readOnly, false);
});

test("Changes commit AI: generated text and model are literal and replacing a draft requires confirmation", async () => {
  const list = scopedManifest(mainScope, [stagedFile()]);
  const confirm = [], replies = ["Generated <first>", "Do not replace", "Accepted generated body"];
  let allow = false;
  const h = await opened({ list, confirm: (question) => { confirm.push(question); return allow; }, respond: ({ path }) => {
    if (path === commitMessagePath(mainScope)) return reply({ message: replies.shift(), model: "source/model<name>" });
  } }, commitWriteEnabled);
  const message = await openCommitPanel(h);
  setCommitDraft(message, "  \n ");
  h.click("changes-commit-generate");
  const request = h.calls.at(-1);
  assert.equal(request.path, commitMessagePath(mainScope));
  assert.equal(request.method, "GET");
  assert.equal(request.cache, "no-store");
  assert.equal(request.body, undefined);
  await settle();
  assert.equal(confirm.length, 0);
  assert.equal(message.value, "Generated <first>");
  assert.equal(h.$("changes-commit-model").textContent, "Generated by source/model<name>");
  setCommitDraft(message, "Keep my own draft unless I agree");
  h.click("changes-commit-generate");
  await settle();
  assert.equal(confirm.length, 1);
  assert.match(confirm[0], /replace the current commit message/i);
  assert.equal(message.value, "Keep my own draft unless I agree");
  assert.equal(h.$("changes-commit-model").hidden, true);
  allow = true;
  h.click("changes-commit-generate");
  await settle();
  assert.equal(confirm.length, 2);
  assert.equal(message.value, "Accepted generated body");
  assert.equal(h.$("changes-commit-model").hidden, false);
  assert.ok(h.calls.every(({ body }) => body === undefined), "AI reads must not send the draft");
});

test("Changes commit AI: a typed failure keeps existing text without asking to replace it", async () => {
  const pending = deferred(), list = scopedManifest(mainScope, [stagedFile()]);
  const h = await opened({ list, respond: ({ path }) => path === commitMessagePath(mainScope) ? pending.promise : undefined }, commitWriteEnabled);
  const message = await openCommitPanel(h);
  setCommitDraft(message, "A retained handwritten message");
  h.click("changes-commit-generate");
  assert.equal(h.$("changes-commit-generate").disabled, true);
  assert.equal(h.$("changes-commit-submit").disabled, true);
  pending.resolve(reply({ code: "model_unavailable", error: "no model" }, 503));
  await settle();
  assert.equal(message.value, "A retained handwritten message");
  assert.equal(h.$("changes-commit-status").textContent, "Could not generate a commit message. (model_unavailable)");
  assert.match(h.$("changes-commit-status").className, /\berror\b/);
  assert.equal(h.$("changes-commit-model").hidden, true);
  assert.equal(h.$("changes-commit-generate").disabled, false);
});

test("Changes commit AI: streamed deltas update the editor and the done event applies the final message", async () => {
  const confirm = [], list = scopedManifest(mainScope, [stagedFile()]);
  let release = null;
  const gate = new Promise((resolve) => { release = resolve; });
  const chunks = [
    "event: answer_pending\ndata: {}\n\n",
    "event: delta\ndata: {\"delta\":\"feat: \"}\n\n",
    "event: delta\ndata: {\"delta\":\"add stream\"}\n\n",
    "event: replace\ndata: {\"text\":\"feat: add stream\"}\n\n",
    "event: done\ndata: {\"message\":\"feat: add stream\\n\\nbody\",\"model\":\"m1\"}\n\n",
  ];
  let index = 0;
  const streamReply = { ok: true, status: 200, statusText: "OK", body: { getReader() { return {
    async read() {
      if (index === 3) await gate;
      if (index >= chunks.length) return { done: true };
      return { done: false, value: chunks[index++] };
    },
  }; } } };
  const h = await opened({ list, confirm: (question) => { confirm.push(question); return true; }, respond: ({ path }) =>
    path === commitMessagePath(mainScope) ? streamReply : undefined }, commitWriteEnabled);
  const message = await openCommitPanel(h);
  h.click("changes-commit-generate");
  await settle();
  assert.equal(message.value, "feat: add stream");
  assert.equal(h.$("changes-commit-generate").disabled, true);
  assert.equal(confirm.length, 0);
  release();
  await settle();
  assert.equal(message.value, "feat: add stream\n\nbody");
  assert.equal(h.$("changes-commit-model").textContent, "Generated by m1");
  assert.equal(confirm.length, 0);
  assert.equal(h.$("changes-commit-generate").disabled, false);
});

test("Changes commit AI: a streamed error event restores an empty editor and reports the error", async () => {
  const list = scopedManifest(mainScope, [stagedFile()]);
  const chunks = [
    "event: delta\ndata: {\"delta\":\"partial\"}\n\n",
    "event: error\ndata: {\"code\":\"timeout\",\"message\":\"timed out\"}\n\n",
  ];
  let index = 0;
  const streamReply = { ok: true, status: 200, statusText: "OK", body: { getReader() { return {
    async read() {
      if (index >= chunks.length) return { done: true };
      return { done: false, value: chunks[index++] };
    },
  }; } } };
  const h = await opened({ list, respond: ({ path }) =>
    path === commitMessagePath(mainScope) ? streamReply : undefined }, commitWriteEnabled);
  const message = await openCommitPanel(h);
  h.click("changes-commit-generate");
  await settle();
  assert.equal(message.value, "");
  assert.equal(h.$("changes-commit-status").textContent, "Could not generate a commit message. (timeout)");
  assert.match(h.$("changes-commit-status").className, /\berror\b/);
  assert.equal(h.$("changes-commit-generate").disabled, false);
});

test("Changes commit AI: a scope switch aborts an old generation and cannot replace another worktree's draft", async () => {
  const other = scope("linked/β", "linked tree"), pending = deferred(), item = stagedFile();
  const h = await opened({ list: scopedManifest(mainScope, [item]), respond: ({ path }) => {
    if (path === scopesPath()) return reply(catalog(mainScope, other));
    if (path === scopedListPath(other)) return reply(scopedManifest(other, [item]));
    if (path === commitMessagePath(mainScope)) return pending.promise;
  } }, commitWriteEnabled);
  await openCommitPanel(h);
  h.click("changes-commit-generate");
  const { signal } = h.calls.at(-1);
  h.setScope(other);
  assert.equal(signal.aborted, true);
  const message = await openCommitPanel(h);
  setCommitDraft(message, "Message in the other worktree");
  pending.resolve(reply({ message: "Wrong worktree", model: "ignored" }));
  await settle();
  assert.equal(message.value, "Message in the other worktree");
  assert.equal(h.$("changes-commit-model").hidden, true);
});

const compareBranch = "topic/α+%&<tag>";
const branchCatalog = (...scopes) => ({ ...catalog(...scopes), branches: [
  { name: "main", worktree: mainScope.path, current: true, updated_at: 2 },
  { name: compareBranch, worktree: null, current: false, updated_at: 1 },
] });
const comparisonList = (list, overrides = {}) => ({ ...list, revision: "comparison/" + list.revision,
  compare: { name: compareBranch, oid: headCommit.id }, ...overrides });
const comparisonListPath = (branch, scope = null, dir = "") => (scope ? scopedListPath(scope) : listPath())
  + (dir ? dirParam(dir, scope ? "&" : "?") : "") + (scope || dir ? "&" : "?") + "compare=" + encodeURIComponent(branch);
const comparisonDetailPath = (list, item, branch, dir = "") => detailPath(list, item)
  + (dir ? dirParam(dir) : "") + "&compare=" + encodeURIComponent(branch);
const comparisonDiff = (list, item, branch, overrides = {}) => diff(list, item, {
  side: "compare", compare: { name: branch, oid: headCommit.id }, ...overrides,
});
function pickCompare(h, branch) {
  const picker = h.$("changes-compare");
  assert.ok(picker, "the Changes panel has a comparison selector");
  picker.value = branch;
  picker.dispatch("change");
}

test("Changes compare: default selection preserves grouped working-tree URLs and controls", async () => {
  const item = stagedFile(), list = scopedManifest(mainScope, [item]);
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(branchCatalog(mainScope));
    if (path === sideDetailPath(list, item, "staged")) return reply(diff(list, item, { side: "staged", diff: "staged\n" }));
  } }, syncEnabled);
  await settle();
  assert.equal(h.$("changes-compare").value, "");
  assert.equal(h.$("changes-file-groups").hidden, false);
  assert.equal(h.rows().length, 0);
  assert.equal(sideRows(h, "staged").length, 1);
  assert.equal(sideRows(h, "unstaged").length, 1);
  assert.equal(h.$("changes-commit-toggle").hidden, false);
  assert.equal(h.$("changes-sync").hidden, false);
  sideRows(h, "staged")[0].dispatch("click");
  await settle();
  assert.deepEqual(h.calls.map(({ path }) => path), ["/info", listPath(), scopesPath(), sideDetailPath(list, item, "staged")]);
  assert.equal(h.$("changes-diff-side").textContent, "Staged");
  assert.equal(h.$("changes-coverage").textContent, "Showing only uncommitted working-tree changes.");
});

test("Changes compare: catalog options include current and checked-out branches without switching", async () => {
  const linked = { ...scope("linked", "linked repo"), branch: "topic/linked" };
  const available = branchCatalog(mainScope, linked);
  available.branches.push({ name: linked.branch, worktree: linked.path, current: false, updated_at: 0 });
  const list = scopedManifest(mainScope, [stagedFile()]);
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(available);
    if (path === comparisonListPath(compareBranch, mainScope)) return reply(comparisonList(list));
    if (path === comparisonListPath(compareBranch, linked)) return reply(comparisonList(scopedManifest(linked)));
  } });
  await settle();
  const picker = h.$("changes-compare");
  assert.deepEqual(picker.children.map(({ value }) => value), ["", ...available.branches.map(({ name }) => name)]);
  assert.deepEqual(picker.children.map(({ textContent }) => textContent), ["Current branch (HEAD)", "main", compareBranch, linked.branch]);
  pickCompare(h, compareBranch);
  await settle();
  assert.equal(h.calls.at(-1).path, comparisonListPath(compareBranch, mainScope));
  const switchOption = h.scopeOptions().find(({ value }) => value === "branch:" + compareBranch);
  assert.equal(switchOption.disabled, true);
  switchOption.dispatch("click");
  assert.equal(h.calls.every(({ method }) => method === "GET"), true);
  h.setScope(linked);
  await settle();
  assert.equal(picker.value, compareBranch);
  assert.equal(h.calls.at(-1).path, comparisonListPath(compareBranch, linked));
  assert.equal(h.calls.some(({ path }) => path.endsWith("/changes/branch")), false);
});

test("Changes compare: encoded branch reaches list and revision-bound detail URLs without a staged side", async () => {
  const item = stagedFile("opaque/a?%+", "src/changed.txt"), list = manifest([item]);
  const compared = comparisonList(list), raw = "@@ -1 +1 @@\n-before\n+working tree\n";
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(branchCatalog(mainScope));
    if (path === comparisonListPath(compareBranch)) return reply(compared);
    if (path === comparisonDetailPath(compared, item, compareBranch)) return reply(comparisonDiff(compared, item, compareBranch, { diff: raw }));
  } });
  await settle();
  pickCompare(h, compareBranch);
  assert.equal(h.calls.at(-1).path, comparisonListPath(compareBranch));
  await settle();
  h.rows()[0].dispatch("click");
  assert.equal(h.calls.at(-1).path, comparisonDetailPath(compared, item, compareBranch));
  const params = new URL(h.calls.at(-1).url).searchParams;
  assert.equal(params.get("compare"), compareBranch);
  assert.equal(params.get("revision"), compared.revision);
  assert.equal(params.has("side"), false);
  await settle();
  assert.equal(h.$("changes-diff").textContent, raw);
  assert.equal(h.$("changes-diff-side").textContent, "vs " + compareBranch);
  assert.equal(h.$("changes-path").title, item.old_path + " → " + item.path);
  assert.equal(h.calls.at(-1).cache, "no-store");
});

for (const [label, response] of [
  ["a missing comparison echo", (list) => list],
  ["an empty list without a comparison echo", () => scopedManifest(mainScope)],
  ["a mismatched comparison echo", (list) => comparisonList(list, { compare: { name: "another branch", oid: headCommit.id } })],
  ["a plain inventory with a comparison echo", (list) => comparisonList(list, { source: "plain", git_available: false })],
]) test("Changes compare: rejects " + label + " without rendering files or falling back", async () => {
  const list = scopedManifest(mainScope, [stagedFile()]);
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(branchCatalog(mainScope));
    if (path === comparisonListPath(compareBranch, mainScope)) return reply(response(list));
  } });
  await settle();
  const requests = h.calls.length;
  pickCompare(h, compareBranch);
  await settle();
  assert.equal(h.rows().length, 0);
  assert.equal(h.$("changes-file-groups").hidden, true);
  assert.equal(h.evaluate("changesView.list"), null);
  assert.equal(h.evaluate("changesView.file"), null);
  for (const id of ["changes-root", "changes-count", "changes-list-warning", "changes-diff"]) assert.equal(h.$(id).textContent, "");
  assert.equal(h.$("changes-path").textContent, "File diff");
  assert.equal(h.$("changes-detail-status").textContent, "Select a file to view its diff.");
  assert.equal(h.$("changes-list-status").hidden, false);
  assert.equal(h.$("changes-list-status").textContent, "Could not compare with " + compareBranch + ": the server did not return comparison data.");
  assert.equal(h.$("changes-list-retry").hidden, false);
  assert.equal(h.$("changes-compare").value, compareBranch);
  assert.equal(h.evaluate("changesView.compare"), compareBranch);
  assert.equal(h.$("changes-compare-status").hidden, true);
  assert.deepEqual(h.calls.slice(requests).map(({ path }) => path), [comparisonListPath(compareBranch, mainScope)]);
});

test("Changes compare: an unconfirmed refresh clears the selected diff and Retry reloads the retained base", async () => {
  const item = stagedFile(), list = scopedManifest(mainScope, [item]), compared = comparisonList(list);
  let unconfirmed = false;
  const h = await opened({ phone: true, list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(branchCatalog(mainScope));
    if (path === comparisonListPath(compareBranch, mainScope)) return reply(unconfirmed ? list : compared);
    if (path === comparisonDetailPath(compared, item, compareBranch)) return reply(comparisonDiff(compared, item, compareBranch, { diff: "+comparison\n" }));
  } });
  await settle();
  pickCompare(h, compareBranch);
  await settle();
  h.rows()[0].dispatch("click");
  await settle();
  assert.equal(h.$("changes-diff").textContent, "+comparison\n");
  unconfirmed = true;
  const requests = h.calls.length;
  h.click("changes-refresh");
  await settle();
  assert.equal(h.rows().length, 0);
  assert.equal(h.evaluate("changesView.list"), null);
  assert.equal(h.evaluate("changesView.file"), null);
  assert.equal(h.evaluate("changesView.lastFile"), null);
  assert.equal(h.evaluate("changesView.detail"), false);
  assert.equal(h.$("changes-path").textContent, "File diff");
  assert.equal(h.$("changes-diff").textContent, "");
  assert.equal(h.$("changes-detail-status").textContent, "Select a file to view its diff.");
  assert.equal(h.$("changes-list-status").hidden, false);
  assert.match(h.$("changes-list-status").textContent, /the server did not return comparison data/);
  assert.equal(h.$("changes-list-retry").hidden, false);
  assert.equal(h.$("changes-compare").value, compareBranch);
  assert.deepEqual(h.calls.slice(requests).map(({ path }) => path), [comparisonListPath(compareBranch, mainScope)]);
  unconfirmed = false;
  h.click("changes-list-retry");
  await settle();
  assert.equal(h.rows().length, 1);
  assert.equal(h.evaluate("changesView.list.revision"), compared.revision);
  assert.equal(h.$("changes-list-status").hidden, true);
  assert.equal(h.$("changes-list-retry").hidden, true);
  assert.equal(h.$("changes-compare").value, compareBranch);
});

test("Changes compare: flat rows hide stage, commit, and sync controls and reject all write actions", async () => {
  const both = stagedFile(), stagedOnly = stagedFile("staged", "staged.txt", { worktree_status: null });
  const untracked = file("loose", "new.txt", { status: "added", untracked: true, staged_status: null, worktree_status: "A" });
  const list = scopedManifest(mainScope, [both, stagedOnly, untracked]), compared = comparisonList(list);
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(branchCatalog(mainScope));
    if (path === comparisonListPath(compareBranch, mainScope)) return reply(compared);
  } }, syncEnabled);
  await settle();
  h.click("changes-commit-toggle");
  h.$("changes-commit-message").value = "a draft";
  stageAll(h, "staged").checked = true;
  stageAll(h, "staged").dispatch("change");
  pickCompare(h, compareBranch);
  await settle();
  assert.equal(h.$("changes-file-groups").hidden, true);
  assert.equal(h.$("changes-files").hidden, false);
  assert.equal(h.rows().length, 3, "each changed file appears once");
  assert.deepEqual(h.rows()[0].children.map(({ textContent }) => textContent), ["R", "previous/name.txt → new/name.txt", "+3−1"]);
  assert.match(h.rows()[0].getAttribute("aria-label"), /^vs topic\/.*Renamed:/);
  for (const section of ["staged", "unstaged"]) {
    assert.ok(stageAll(h, section).closest("[hidden]"));
    assert.ok(stageBulk(h, section).closest("[hidden]"));
    assert.equal(stageAll(h, section).disabled, true);
    assert.equal(stageBulk(h, section).disabled, true);
    assert.equal(h.$(`changes-${section}-files`).children.length, 0);
    stageAll(h, section).checked = true;
    stageAll(h, section).dispatch("change");
    stageBulk(h, section).dispatch("click");
  }
  assert.ok(h.$("changes-files").children.every(({ children }) => children.length === 1 && children[0].tagName === "button"));
  assert.equal(h.$("changes-commit-toggle").hidden, true);
  assert.equal(h.$("changes-commit-panel").hidden, true);
  assert.equal(h.$("changes-commit-message").value, "");
  assert.equal(h.$("changes-sync").hidden, true);
  assert.equal(h.$("changes-count").textContent, "3");
  assert.equal(h.$("changes-diff-side").textContent, "vs " + compareBranch);
  assert.equal(h.$("changes-coverage").textContent, "Comparing the working tree with " + compareBranch + ".");
  for (const id of ["changes-commit-toggle", "changes-commit-generate", "changes-commit-submit", "changes-sync"]) h.click(id);
  await h.context.switchChangesBranch(h.evaluate("changesView"), "main");
  assert.equal(h.calls.every(({ method }) => method === "GET"), true);
});

test("Changes compare: clearing resets the diff and restores default grouping and URLs", async () => {
  const item = stagedFile(), list = scopedManifest(mainScope, [item]), compared = comparisonList(list);
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(branchCatalog(mainScope));
    if (path === comparisonListPath(compareBranch, mainScope)) return reply(compared);
    if (path === comparisonDetailPath(compared, item, compareBranch)) return reply(comparisonDiff(compared, item, compareBranch, { diff: "+compare\n" }));
    if (path === sideDetailPath(list, item, "worktree")) return reply(diff(list, item, { side: "worktree", diff: "+unstaged\n" }));
  } }, syncEnabled);
  await settle();
  pickCompare(h, compareBranch);
  await settle();
  h.rows()[0].dispatch("click");
  await settle();
  pickCompare(h, "");
  assert.equal(h.calls.at(-1).path, scopedListPath(mainScope));
  assert.equal(h.$("changes-diff").textContent, "");
  assert.equal(h.$("changes-path").textContent, "File diff");
  await settle();
  assert.equal(h.$("changes-compare").value, "");
  assert.equal(h.$("changes-file-groups").hidden, false);
  assert.equal(h.rows().length, 0);
  assert.equal(h.$("changes-commit-toggle").hidden, false);
  assert.equal(h.$("changes-sync").hidden, false);
  assert.equal(h.$("changes-diff-side").hidden, true);
  assert.equal(h.$("changes-coverage").textContent, "Showing only uncommitted working-tree changes.");
  sideRows(h, "unstaged")[0].dispatch("click");
  await settle();
  assert.equal(h.calls.at(-1).path, sideDetailPath(list, item, "worktree"));
  assert.equal(h.$("changes-diff").textContent, "+unstaged\n");
});

test("Changes compare: Refresh retains the base and reloads the selected path with a fresh revision", async () => {
  const item = stagedFile(), nextItem = { ...item, id: "fresh file ID" };
  const list = scopedManifest(mainScope, [item]), compared = comparisonList(list);
  const fresh = comparisonList(scopedManifest(mainScope, [nextItem]), { revision: "fresh/α+%" });
  let refresh = false;
  const h = await opened({ phone: true, list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(branchCatalog(mainScope));
    if (path === comparisonListPath(compareBranch, mainScope)) return reply(refresh ? fresh : compared);
    if (path === comparisonDetailPath(compared, item, compareBranch)) return reply(comparisonDiff(compared, item, compareBranch, { diff: "+before refresh\n" }));
    if (path === comparisonDetailPath(fresh, nextItem, compareBranch)) return reply(comparisonDiff(fresh, nextItem, compareBranch, { diff: "+fresh diff\n" }));
  } });
  await settle();
  pickCompare(h, compareBranch);
  await settle();
  h.rows()[0].dispatch("click");
  await settle();
  refresh = true;
  h.click("changes-refresh");
  await settle();
  assert.equal(h.$("changes-compare").value, compareBranch);
  assert.equal(h.$("changes-detail").hidden, false);
  assert.equal(h.$("changes-diff").textContent, "+fresh diff\n");
  assert.deepEqual(h.calls.slice(-3).map(({ path }) => path), [comparisonListPath(compareBranch, mainScope), comparisonDetailPath(fresh, nextItem, compareBranch), scopesPath()]);
});

test("Changes compare: directory browsing, hidden-folder filtering, Refresh, and Retry retain the base", async () => {
  const dir = "src α+%&", childScope = { ...mainScope, path: mainScope.path + "/" + dir };
  const item = stagedFile(), list = inDirectory(mainScope, [item], "", [dir, ".cache"]);
  const compared = comparisonList(list), child = comparisonList(inDirectory(childScope, [item], dir, []));
  let unavailable = false;
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(branchCatalog(mainScope));
    if (path === comparisonListPath(compareBranch, mainScope)) return reply(compared);
    if (path === comparisonListPath(compareBranch, mainScope, dir)) return unavailable ? reply({ code: "invalid_directory", error: "Directory unavailable" }, 400) : reply(child);
    if (path === comparisonDetailPath(child, item, compareBranch, dir)) return reply(comparisonDiff(child, item, compareBranch, { diff: "+child\n" }));
  } });
  await settle();
  pickCompare(h, compareBranch);
  await settle();
  assert.equal(h.$("changes-directory-nav").hidden, false);
  h.click("changes-folders");
  const requests = h.calls.length;
  h.click("changes-hidden");
  assert.equal(h.calls.length, requests, "the existing hidden-folder filter stays local");
  assert.ok(directoryButtons(h).some(({ title }) => title === ".cache"));
  directoryButton(h, dir).dispatch("click");
  assert.equal(h.calls.at(-1).path, comparisonListPath(compareBranch, mainScope, dir));
  await settle();
  assert.deepEqual(breadcrumbButtons(h).map(({ textContent }) => textContent), ["Root", dir]);
  h.rows()[0].dispatch("click");
  await settle();
  assert.equal(h.calls.at(-1).path, comparisonDetailPath(child, item, compareBranch, dir));
  assert.equal(h.$("changes-diff").textContent, "+child\n");
  unavailable = true;
  h.click("changes-refresh");
  await settle();
  assert.equal(h.$("changes-list-retry").hidden, false);
  assert.equal(h.$("changes-compare").value, compareBranch);
  unavailable = false;
  h.click("changes-list-retry");
  await settle();
  assert.equal(h.calls.at(-1).path, comparisonListPath(compareBranch, mainScope, dir));
  assert.equal(h.$("changes-compare").value, compareBranch);
  assert.equal(h.$("changes-up").hidden, false);
});

test("Changes compare: Committed hides the selector and omits compare until returning to Working tree", async () => {
  const list = scopedManifest(mainScope, [stagedFile()]), compared = comparisonList(list);
  const committed = commitFile("committed", "committed.txt");
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(branchCatalog(mainScope));
    if (path === comparisonListPath(compareBranch, mainScope)) return reply(compared);
    if (path === commitsPath(mainScope)) return reply(commitHistory(mainScope, [headCommit]));
    if (path === commitFilesPath(mainScope, headCommit)) return reply(commitFiles(mainScope, headCommit, [committed]));
    if (path === commitFilePath(mainScope, headCommit, committed)) return reply(commitFileDiff(mainScope, headCommit, committed));
  } }, commitsEnabled);
  await settle();
  pickCompare(h, compareBranch);
  await settle();
  await openCommitList(h);
  assert.equal(h.$("changes-compare-control").hidden, true);
  assert.equal(h.calls.at(-1).path, commitsPath(mainScope));
  h.commitRows()[0].firstElementChild.dispatch("click");
  await settle();
  assert.equal(h.calls.at(-1).path, commitFilePath(mainScope, headCommit, committed));
  h.click("changes-mode-working");
  await settle();
  assert.equal(h.$("changes-compare-control").hidden, false);
  assert.equal(h.$("changes-compare").value, compareBranch);
  assert.ok(h.calls.some(({ path }) => path === comparisonListPath(compareBranch, mainScope)));
});

for (const [label, unavailable] of [
  ["an older catalog", catalog(mainScope)],
  ["an empty branch catalog", { ...catalog(mainScope), branches: [] }],
  ["a failed catalog", null],
]) test("Changes compare: " + label + " disables comparison and keeps default requests", async () => {
  const h = await opened({ list: scopedManifest(mainScope), respond: ({ path }) => path === scopesPath()
    ? unavailable ? reply(unavailable) : reply({ error: "Git busy" }, 503) : undefined });
  await settle();
  const picker = h.$("changes-compare"), requests = h.calls.length;
  assert.equal(picker.disabled, true);
  assert.match(picker.title, /unavailable|No local branches/);
  assert.equal(picker.value, "");
  pickCompare(h, compareBranch);
  assert.equal(picker.value, "");
  assert.equal(h.calls.length, requests);
});

for (const incomplete of [true, false]) test("Changes compare: an " + (incomplete ? "incomplete" : "failed") + " catalog refresh preserves the active selection", async () => {
  const list = scopedManifest(mainScope, [stagedFile()]), compared = comparisonList(list);
  let refresh = false;
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return refresh
      ? incomplete ? reply({ ...branchCatalog(mainScope), branches: [], truncated: true, reason: "scan limit" }) : reply({ error: "Git busy" }, 503)
      : reply(branchCatalog(mainScope));
    if (path === comparisonListPath(compareBranch, mainScope)) return reply(compared);
  } });
  await settle();
  pickCompare(h, compareBranch);
  await settle();
  refresh = true;
  h.click("changes-refresh");
  await settle();
  const picker = h.$("changes-compare");
  assert.equal(picker.value, compareBranch);
  assert.ok(picker.children.some(({ value }) => value === compareBranch));
  assert.equal(picker.disabled, !incomplete);
  assert.equal(h.$("changes-file-groups").hidden, true);
  assert.equal(h.evaluate("changesView.compare"), compareBranch);
  refresh = false;
  h.click("changes-scopes-retry");
  await settle();
  assert.equal(picker.disabled, false);
  assert.equal(picker.value, compareBranch);
});

for (const [label, response] of [
  ["invalid branch", reply({ code: "invalid_compare_branch", error: "comparison requires an exact local branch name without refs/heads/" }, 400)],
  ["missing branch (400)", reply({ code: "compare_branch_not_found", error: "comparison branch was not found; select an existing local branch" }, 400)],
  ["missing branch (404)", reply({ code: "compare_branch_not_found", error: "comparison branch was not found; select an existing local branch" }, 404)],
]) test("Changes compare: " + label + " falls back to HEAD, clears the diff, and retains a notice", async () => {
  const list = scopedManifest(mainScope, [stagedFile()]);
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(branchCatalog(mainScope));
    if (path === comparisonListPath(compareBranch, mainScope)) return response;
  } }, syncEnabled);
  await settle();
  pickCompare(h, compareBranch);
  await settle();
  assert.equal(h.$("changes-compare").value, "");
  assert.equal(h.evaluate("changesView.compare"), "");
  assert.equal(h.calls.at(-1).path, scopedListPath(mainScope));
  assert.equal(h.$("changes-file-groups").hidden, false);
  assert.equal(h.$("changes-commit-toggle").hidden, false);
  assert.equal(h.$("changes-diff").textContent, "");
  assert.equal(h.$("changes-path").textContent, "File diff");
  assert.equal(h.$("changes-compare-status").hidden, false);
  assert.match(h.$("changes-compare-status").textContent, /Showing current branch \(HEAD\)/);
  assert.ok(h.$("changes-compare-status").textContent.includes(compareBranch));
  const notice = h.$("changes-compare-status").textContent;
  h.click("changes-refresh");
  await settle();
  assert.equal(h.$("changes-compare-status").textContent, notice);
  assert.equal(h.calls.every(({ method }) => method === "GET"), true);
});

test("Changes compare: changes_stale retains the base and Retry reloads the comparison before requesting a new diff", async () => {
  const item = stagedFile(), nextItem = { ...item, id: "new ID" }, list = scopedManifest(mainScope, [item]);
  const compared = comparisonList(list), fresh = comparisonList(scopedManifest(mainScope, [nextItem]), { revision: "fresh revision" });
  let changed = false;
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(branchCatalog(mainScope));
    if (path === comparisonListPath(compareBranch, mainScope)) return reply(changed ? fresh : compared);
    if (path === comparisonDetailPath(compared, item, compareBranch)) return reply({ code: "changes_stale", error: "changes revision is missing or stale" }, 409);
    if (path === comparisonDetailPath(fresh, nextItem, compareBranch)) return reply(comparisonDiff(fresh, nextItem, compareBranch, { diff: "+fresh\n" }));
  } });
  await settle();
  pickCompare(h, compareBranch);
  await settle();
  h.rows()[0].dispatch("click");
  await settle();
  assert.equal(h.$("changes-detail-status").hidden, false);
  assert.equal(h.$("changes-detail-status").textContent, "Comparison with " + compareBranch + " is stale. Retry to reload the comparison branch and working tree. 409 changes revision is missing or stale");
  assert.equal(h.$("changes-detail-retry").hidden, false);
  assert.equal(h.$("changes-compare").value, compareBranch);
  assert.equal(h.evaluate("changesView.compare"), compareBranch);
  assert.equal(h.$("changes-compare-status").hidden, true);
  assert.equal(h.calls.at(-1).path, comparisonDetailPath(compared, item, compareBranch));
  changed = true;
  h.click("changes-detail-retry");
  await settle();
  assert.deepEqual(h.calls.slice(-3).map(({ path }) => path), [comparisonListPath(compareBranch, mainScope), comparisonDetailPath(fresh, nextItem, compareBranch), scopesPath()]);
  assert.equal(h.$("changes-diff").textContent, "+fresh\n");
  assert.equal(h.$("changes-detail-retry").hidden, true);
  assert.equal(h.$("changes-compare").value, compareBranch);
});

test("Changes compare: a changes_stale list response keeps the comparison selected and offers Retry", async () => {
  const list = scopedManifest(mainScope, [stagedFile()]);
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(branchCatalog(mainScope));
    if (path === comparisonListPath(compareBranch, mainScope)) return reply({ code: "changes_stale", error: "changes revision is missing or stale" }, 409);
  } });
  await settle();
  const requests = h.calls.length;
  pickCompare(h, compareBranch);
  await settle();
  assert.equal(h.rows().length, 0);
  assert.equal(h.evaluate("changesView.list"), null);
  assert.equal(h.$("changes-list-status").hidden, false);
  assert.equal(h.$("changes-list-status").textContent, "Comparison with " + compareBranch + " is stale. Retry to reload the comparison branch and working tree. 409 changes revision is missing or stale");
  assert.equal(h.$("changes-list-retry").hidden, false);
  assert.equal(h.$("changes-compare").value, compareBranch);
  assert.equal(h.evaluate("changesView.compare"), compareBranch);
  assert.equal(h.$("changes-compare-status").hidden, true);
  assert.deepEqual(h.calls.slice(requests).map(({ path }) => path), [comparisonListPath(compareBranch, mainScope)]);
});

test("Changes compare: a complete catalog removing the selected branch restores default behavior", async () => {
  const list = scopedManifest(mainScope, [stagedFile()]), compared = comparisonList(list);
  let removed = false;
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(removed ? { ...branchCatalog(mainScope), branches: [] } : branchCatalog(mainScope));
    if (path === comparisonListPath(compareBranch, mainScope)) return reply(compared);
  } });
  await settle();
  pickCompare(h, compareBranch);
  await settle();
  removed = true;
  h.click("changes-refresh");
  await settle();
  assert.equal(h.$("changes-compare").value, "");
  assert.equal(h.calls.at(-1).path, scopedListPath(mainScope));
  assert.equal(h.$("changes-file-groups").hidden, false);
  assert.match(h.$("changes-compare-status").textContent, /no longer available.*Showing current branch/);
});

test("Changes compare: rapid selections abort old lists and diffs and ignore late responses", async () => {
  const item = stagedFile(), list = scopedManifest(mainScope, [item]), oldDiff = deferred(), oldList = deferred();
  const newest = comparisonList(list, { revision: "main comparison", compare: { name: "main", oid: headCommit.id } });
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(branchCatalog(mainScope));
    if (path === sideDetailPath(list, item, "worktree")) return oldDiff.promise;
    if (path === comparisonListPath(compareBranch, mainScope)) return oldList.promise;
    if (path === comparisonListPath("main", mainScope)) return reply(newest);
  } });
  await settle();
  sideRows(h, "unstaged")[0].dispatch("click");
  const diffRequest = h.calls.at(-1);
  pickCompare(h, compareBranch);
  assert.equal(diffRequest.signal.aborted, true);
  const listRequest = h.calls.at(-1);
  pickCompare(h, "main");
  assert.equal(listRequest.signal.aborted, true);
  oldDiff.resolve(reply(diff(list, item, { side: "worktree", diff: "+old diff\n" })));
  oldList.resolve(reply(comparisonList(scopedManifest(mainScope, [file("late", "wrong.txt")]))));
  await settle();
  assert.equal(h.$("changes-compare").value, "main");
  assert.equal(h.$("changes-diff-side").textContent, "vs main");
  assert.equal(h.$("changes-path").textContent, "File diff");
  assert.equal(h.$("changes-diff").textContent, "");
  assert.equal(h.rows()[0].title, item.old_path + " → " + item.path);
  assert.equal(h.evaluate("changesView.list.revision"), newest.revision);
});

test("Changes compare: clearing a pending diff cannot reapply its late branch error", async () => {
  const item = stagedFile(), list = scopedManifest(mainScope, [item]), compared = comparisonList(list), pending = deferred();
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(branchCatalog(mainScope));
    if (path === comparisonListPath(compareBranch, mainScope)) return reply(compared);
    if (path === comparisonDetailPath(compared, item, compareBranch)) return pending.promise;
  } });
  await settle();
  pickCompare(h, compareBranch);
  await settle();
  h.rows()[0].dispatch("click");
  const detailRequest = h.calls.at(-1);
  pickCompare(h, "");
  assert.equal(detailRequest.signal.aborted, true);
  await settle();
  pending.resolve(reply({ code: "changes_stale", error: "changes revision is missing or stale" }, 409));
  await settle();
  assert.equal(h.$("changes-compare").value, "");
  assert.equal(h.$("changes-compare-status").hidden, true);
  assert.equal(h.$("changes-file-groups").hidden, false);
});

test("Changes compare: mismatched detail base or side never renders as the selected comparison", async () => {
  const item = stagedFile(), list = scopedManifest(mainScope, [item]), compared = comparisonList(list);
  for (const invalid of [{ side: "staged" }, { compare: { name: "another branch", oid: headCommit.id } }]) {
    const h = await opened({ list, respond: ({ path }) => {
      if (path === scopesPath()) return reply(branchCatalog(mainScope));
      if (path === comparisonListPath(compareBranch, mainScope)) return reply(compared);
      if (path === comparisonDetailPath(compared, item, compareBranch)) return reply(comparisonDiff(compared, item, compareBranch, { diff: "+wrong base\n", ...invalid }));
    } });
    await settle();
    pickCompare(h, compareBranch);
    await settle();
    h.rows()[0].dispatch("click");
    await settle();
    assert.equal(h.$("changes-diff").textContent, "");
    assert.equal(h.$("changes-detail-retry").hidden, false);
    assert.equal(h.$("changes-compare").value, compareBranch);
  }
});

test("Changes compare: an earlier stage response cannot replace the read-only comparison inventory", async () => {
  const item = stagedFile(), list = scopedManifest(mainScope, [item]), compared = comparisonList(list), pending = deferred();
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(branchCatalog(mainScope));
    if (path === comparisonListPath(compareBranch, mainScope)) return reply(compared);
    if (path === stagePath("unstage")) return pending.promise;
  } });
  await settle();
  stageAll(h, "staged").checked = true;
  stageAll(h, "staged").dispatch("change");
  stageBulk(h, "staged").dispatch("click");
  assert.equal(h.calls.at(-1).method, "POST");
  pickCompare(h, compareBranch);
  await settle();
  const requests = h.calls.length;
  pending.resolve(reply(scopedManifest(mainScope, [{ ...item, staged_status: null }], { revision: "unstaged response" })));
  await settle();
  assert.equal(h.$("changes-compare").value, compareBranch);
  assert.equal(h.$("changes-file-groups").hidden, true);
  assert.equal(h.evaluate("changesView.list.revision"), compared.revision);
  assert.equal(h.calls.length, requests);
  assert.equal(h.rows().length, 1);
});

test("Changes compare: empty, truncated, binary, and conflict notices keep the read-only presentation", async () => {
  const binary = file("binary", "image.png", { binary: true, additions: null, deletions: null });
  const conflict = file("conflict", "merge.txt", { unmerged: true, staged_status: "U", worktree_status: "U" });
  const list = scopedManifest(mainScope), clipped = comparisonList(scopedManifest(mainScope, [binary, conflict]), { truncated: true, reason: "file limit", conflict_count: 1 });
  let truncated = false;
  const h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(branchCatalog(mainScope));
    if (path === comparisonListPath(compareBranch, mainScope)) return reply(truncated ? clipped : comparisonList(list));
    if (path === comparisonDetailPath(clipped, binary, compareBranch)) return reply(comparisonDiff(clipped, binary, compareBranch, { format: "none", reason: "binary" }));
  } });
  await settle();
  pickCompare(h, compareBranch);
  await settle();
  assert.equal(h.$("changes-list-status").textContent, "No changes compared with " + compareBranch + ".");
  truncated = true;
  h.click("changes-refresh");
  await settle();
  assert.equal(h.$("changes-count").textContent, "2+");
  assert.equal(h.$("changes-list-warning").textContent, "File list truncated. file limit");
  assert.equal(h.$("changes-conflicts").hidden, false);
  assert.ok(stageAll(h, "staged").closest("[hidden]"));
  assert.equal(h.rows()[0].children[2].textContent, "Binary");
  h.rows()[0].dispatch("click");
  await settle();
  assert.match(h.$("changes-detail-status").textContent, /Binary file. No text diff/);
  const requests = h.calls.length;
  sideRows(h, "conflicts")[0].dispatch("click");
  assert.equal(h.calls.length, requests);
  assert.match(h.$("changes-detail-status").textContent, /unresolved merge conflicts/);
  assert.equal(h.$("changes-diff-side").textContent, "vs " + compareBranch);
});

test("Changes compare: the labeled native selector participates in the Tab loop and resets after closing", async () => {
  const list = scopedManifest(mainScope), h = await opened({ list, respond: ({ path }) => {
    if (path === scopesPath()) return reply(branchCatalog(mainScope));
    if (path === comparisonListPath(compareBranch, mainScope)) return reply(comparisonList(list));
  } });
  await settle();
  const picker = h.$("changes-compare");
  assert.equal(picker.tagName, "select");
  assert.ok(picker.parentNode.children.some((node) => node.tagName === "label" && node.getAttribute("for") === "changes-compare" && node.textContent === "Compare with"));
  assert.equal(picker.getAttribute("aria-describedby"), "changes-compare-status");
  assert.match(picker.className, /\bchanges-control\b/);
  for (let index = 0; index < 40 && h.document.activeElement !== picker; index++) h.key("Tab");
  assert.equal(h.document.activeElement, picker);
  assert.equal(h.key("ArrowDown").defaultPrevented, undefined, "native select keyboard handling is preserved");
  pickCompare(h, compareBranch);
  await settle();
  assert.equal(h.document.activeElement, picker);
  h.click("changes-close");
  h.flushHistory();
  h.click("changesbtn");
  await settle();
  assert.equal(picker.value, "");
  assert.equal(h.$("changes-compare-status").hidden, true);
  assert.equal(h.calls.at(-2).path, listPath());
});
