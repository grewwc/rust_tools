// Run with: node --test src/bin/ai/serve/app_desktop.test.cjs
// Exercise the actual sidebar, draft lifecycle and send functions in a small
// DOM. Network responses are controlled; page code owns navigation and payloads.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { loadReplyReferenceHelpers } = require("./app_reply_reference_fixture.cjs");

const html = fs.readFileSync(process.env.ASERVE_TEST_APP_HTML || path.join(__dirname, "app.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const css = html.match(/<style>([\s\S]*?)<\/style>/)[1];
const baseCss = css.slice(0, css.indexOf("@media (min-width:701px)"));
const desktopCss = css.slice(css.indexOf("@media (min-width:701px)"), css.indexOf("/* Keep narrow desktop"));
const phoneStart = css.indexOf("@media (max-width:700px)");
const phoneCss = css.slice(phoneStart, css.indexOf("@media (prefers-reduced-motion:reduce)", phoneStart));
const plain = (value) => JSON.parse(JSON.stringify(value));
function cssRule(source, selector) {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const rules = [...source.matchAll(new RegExp("(?:^|\\n)\\s*" + escaped + "\\s*\\{([^}]*)\\}", "g"))];
  return Object.fromEntries(rules.flatMap((rule) => rule[1].split(";").filter((entry) => entry.includes(":"))
    .map((entry) => {
      const colon = entry.indexOf(":");
      return [entry.slice(0, colon).trim(), entry.slice(colon + 1).trim()];
    })));
}
function responsiveRule(selector, phone = false) {
  return { ...cssRule(baseCss, selector), ...cssRule(phone ? phoneCss : desktopCss, selector) };
}
// This reads transcript ancestry from the source markup; it is not a layout
// engine. The live DOM fixture below separately executes the real send path.
function shellPathTo(id) {
  const source = html.replace(/<script\b[^>]*>[\s\S]*?<\/script>/g, "")
    .replace(/<style\b[^>]*>[\s\S]*?<\/style>/g, "").replace(/<!--[\s\S]*?-->/g, "");
  const stack = [], voidTags = new Set(["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"]);
  for (const match of source.matchAll(/<(\/?)([a-z][\w:-]*)([^>]*)>/gi)) {
    const tag = match[2].toLowerCase(), attrs = match[3];
    if (match[1]) {
      const index = stack.findLastIndex((item) => item.tag === tag);
      if (index >= 0) stack.length = index;
      continue;
    }
    const item = {
      tag, id: /\bid="([^"]*)"/.exec(attrs)?.[1] || "",
      className: /\bclass="([^"]*)"/.exec(attrs)?.[1] || "",
      hidden: /(?:^|\s)hidden(?:\s|=|$)/.test(attrs),
      style: /\bstyle="([^"]*)"/.exec(attrs)?.[1] || "",
    };
    if (item.id === id) return [...stack, item];
    if (!voidTags.has(tag) && !/\/\s*$/.test(attrs)) stack.push(item);
  }
  assert.fail("missing source element " + id);
}
function between(start, end) {
  const a = script.indexOf(start), b = script.indexOf(end, a);
  assert.ok(a >= 0 && b > a, "missing page functions: " + start);
  return script.slice(a, b);
}
function marked(name) {
  return between("// BEGIN " + name, "// END " + name);
}
const response = (body, status = 200, headers = {}) => ({
  ok: status === 200, status, statusText: "Unavailable",
  headers: { get: (name) => headers[name] ?? null }, json: async () => plain(body),
});
const sessions = (marked = false) => [
  { id: "open-session", summary: "Open session", marked: false, size_bytes: 1024, cwd: "/srv/open-session" },
  { id: "target-session", summary: "Target session", marked, size_bytes: 2048, cwd: "/srv/target-session" },
];

function harness({ phone = false, sid = "open-session", marked: isMarked = false, confirmDelete = true, deleteError = "", forkError = "" } = {}) {
  const document = { activeElement: null };
  function node(tag = "div") {
    let text = "", markup = "";
    const classes = new Set();
    const el = {
      tagName: tag, children: [], parentNode: null, attrs: {}, dataset: {}, style: {},
      hidden: false, disabled: false, value: "", title: "", scrollTop: 0,
      get lastElementChild() { return el.children.at(-1) || null; },
      get nextElementSibling() { return el.parentNode?.children[el.parentNode.children.indexOf(el) + 1] || null; },
      get previousElementSibling() { return el.parentNode?.children[el.parentNode.children.indexOf(el) - 1] || null; },
      get className() { return [...classes].join(" "); },
      set className(value) { classes.clear(); value.split(/\s+/).filter(Boolean).forEach((name) => classes.add(name)); },
      classList: {
        add: (...names) => names.forEach((name) => classes.add(name)),
        remove: (...names) => names.forEach((name) => classes.delete(name)),
        contains: (name) => classes.has(name),
        toggle: (name, on) => on ? classes.add(name) : classes.delete(name),
      },
      get textContent() { return text + el.children.map((child) => child.textContent).join(""); },
      set textContent(value) {
        text = String(value);
        markup = "";
        el.children.forEach((child) => { child.parentNode = null; });
        el.children = [];
      },
      get innerHTML() { return markup; },
      set innerHTML(value) {
        markup = String(value);
        text = markup.replace(/<[^>]*>/g, "");
        el.children.forEach((child) => { child.parentNode = null; });
        el.children = [];
      },
      addEventListener(type, listener) { el["on" + type] = listener; },
      setAttribute(key, value) { el.attrs[key] = String(value); },
      removeAttribute(key) { delete el.attrs[key]; },
      getAttribute(key) { return el.attrs[key] ?? null; },
      appendChild(child) { child.remove(); child.parentNode = el; el.children.push(child); return child; },
      prepend(child) { el.insertBefore(child, el.children[0] || null); },
      insertBefore(child, before) {
        if (child === before) return child;
        child.remove();
        const index = before ? el.children.indexOf(before) : el.children.length;
        assert.ok(index >= 0, "the insertion anchor must belong to its parent");
        child.parentNode = el;
        el.children.splice(index, 0, child);
        return child;
      },
      replaceChild(next, current) {
        const index = el.children.indexOf(current);
        assert.ok(index >= 0, "replace an existing transcript child");
        next.remove();
        el.children[index] = next;
        current.parentNode = null;
        next.parentNode = el;
        return current;
      },
      remove() {
        if (el.parentNode) el.parentNode.children = el.parentNode.children.filter((child) => child !== el);
        el.parentNode = null;
      },
      matches(selector) {
        return selector.split(",").some((part) => part.trim().startsWith(".") ? classes.has(part.trim().slice(1)) : tag === part.trim());
      },
      closest(selector) {
        for (let current = el; current; current = current.parentNode) if (current.matches(selector)) return current;
        return null;
      },
      querySelectorAll(selector) {
        const found = [];
        const walk = (parent) => parent.children.forEach((child) => { if (child.matches(selector)) found.push(child); walk(child); });
        walk(el);
        return found;
      },
      querySelector(selector) { return el.querySelectorAll(selector)[0] || null; },
      focus() { if (!el.disabled) document.activeElement = el; },
    };
    return el;
  }
  document.createElement = node;
  const elements = {};
  for (const [id, tag] of [
    ["sesslist", "ul"], ["sesscount", "div"], ["sessall", "button"], ["sessmarked", "button"], ["sesstitle", "div"], ["sessrename", "button"], ["sesscwd", "span"], ["sessmeta", "div"],
    ["prompt", "textarea"], ["msgs", "div"], ["newbtn", "button"], ["fork", "button"],
    ["refresh", "button"], ["del", "button"], ["omodel", "select"], ["oagent", "select"], ["oeffort", "select"],
    ["composer", "div"], ["img", "button"], ["sidenote", "button"], ["send", "button"], ["turnstatus", "div"],
    ["sidequeue", "div"], ["sidequeuecount", "span"], ["sidequeuelist", "ul"],
    ["cmdmenu", "div"], ["cmdoptions", "div"], ["cmdempty", "div"],
  ]) elements[id] = node(tag);
  for (const id of ["img", "prompt", "sidenote", "send"]) elements.composer.appendChild(elements[id]);
  elements.cmdmenu.hidden = true;
  elements.cmdempty.hidden = true;
  elements.cmdmenu.appendChild(elements.cmdoptions);
  elements.cmdmenu.appendChild(elements.cmdempty);
  elements.composer.appendChild(elements.cmdmenu);
  elements.prompt.value = "draft in A";
  for (const match of html.matchAll(/<(div|section|button)[^>]*id="(sessionaction[^"]*)"[^>]*>([^<]*)/g)) {
    const el = elements[match[2]] = node(match[1]);
    el.hidden = /\shidden(?:\s|>)/.test(match[0]);
    el.textContent = match[3];
  }
  for (const [id, tag] of [
    ["sessdel", "div"], ["sessdelscrim", "div"], ["sessdelpanel", "section"],
    ["sessdeltitle", "div"], ["sessdeltext", "div"], ["sessdelbtns", "div"],
    ["sessdelcancel", "button"], ["sessdelconfirm", "button"],
  ]) elements[id] = node(tag);
  elements.sessdel.hidden = true;
  for (const id of ["sessionactionstitle", "sessionactioncopy", "sessionactionarchive", "sessionactiongroup", "sessionactionrename", "sessionactiondelete", "sessionactioncancel"]) {
    elements.sessionactionspanel.appendChild(elements[id]);
  }
  elements.sessionactions.appendChild(elements.sessionactionsscrim);
  elements.sessionactions.appendChild(elements.sessionactionspanel);
  document.querySelectorAll = (selector) => {
    if (selector === "#msgs .turn-interrupted") return elements.msgs.querySelectorAll(".turn-interrupted");
    assert.equal(selector, "#msgs [data-task-states], #msgs [data-task-busy], #msgs [data-task-reset]");
    return [];
  };
  const serverItems = plain(sessions(isMarked)), stored = new Map(), requests = [], confirmations = [], messages = [], notes = [], drawers = [], sideNotes = [];
  const media = { matches: phone, listeners: [], addEventListener: (_, listener) => media.listeners.push(listener) };
  const timers = new Map();
  let nextTimer = 1, now = 1000, historyLoads = 0, configLoads = 0, grows = 0;
  const context = vm.createContext({
    document, $: (id) => elements[id], window: { matchMedia: () => media }, promptHistory: null,
    store: { base: "https://serve.test", token: "test-token" },
    sessionId: sid, lastItems: plain(serverItems), pendingNew: null, pendingCwd: "", lastMsgCount: 5, PAGE_ID: "test-page",
    localStorage: { getItem: (key) => stored.get(key) ?? null, setItem: (key, value) => stored.set(key, value), removeItem: (key) => stored.delete(key) },
    Date: class extends Date { static now() { return now; } }, performance: { now: () => now }, AbortController, TextDecoder,
    setTimeout: (fn, ms) => { const id = nextTimer++; timers.set(id, { fn, at: now + ms }); return id; },
    clearTimeout: (id) => timers.delete(id), setInterval: () => 1, clearInterval() {},
    fetch: async (url, options = {}) => {
      const request = {
        path: new URL(url).pathname, method: options.method || "GET",
        body: options.body ? JSON.parse(options.body) : null,
      };
      requests.push(request);
      if (request.path.endsWith("/side-notes")) {
        if (request.method === "GET") return response({ notes: sideNotes });
        return response({});
      }
      if (request.path.endsWith("/turns/stream")) {
        let read = false;
        return { ...response({}), body: { getReader: () => ({
          read: async () => read ? { done: true } : (read = true, { done: false, value: Buffer.from("event: done\n\n") }),
          cancel() {},
        }) } };
      }
      if (request.path.endsWith("/fork")) {
        if (forkError) return response({ error: forkError }, 503);
        serverItems.push({ id: "forked-session", summary: "Forked session", marked: false, size_bytes: 1024 });
        return response({ id: "forked-session" });
      }
      if (request.path.endsWith("/mark")) {
        const target = serverItems.find((item) => request.path === "/sessions/" + item.id + "/mark");
        assert.ok(target, "unexpected mark target");
        target.marked = request.body.marked;
        return response({ marked: target.marked });
      }
      if (request.method === "DELETE") {
        if (deleteError) return response({ error: deleteError }, 503);
        const index = serverItems.findIndex((item) => request.path === "/sessions/" + item.id);
        assert.ok(index >= 0, "unexpected delete target");
        serverItems.splice(index, 1);
        return response({});
      }
      assert.equal(request.path, "/sessions");
      if (request.method === "POST") return response({ id: "fresh-session" });
      // The list query filters on the server; mirror it so a refresh after a
      // filter change sees the narrowed page instead of every session.
      const visible = new URL(url).searchParams.get("marked") === "true"
        ? serverItems.filter((item) => item.marked)
        : serverItems;
      return response(visible, 200, {
        // The badge pairs the session total with the filtered page size.
        "x-sessions-total": String(serverItems.length),
        "x-sessions-page-size": String(visible.length),
      });
    },
    confirm: (text) => { confirmations.push(text); return confirmDelete; },
    addMsg: (role, text) => { messages.push({ role, text }); return node(); }, note: (text) => notes.push(text),
    loadHistory: async () => { historyLoads++; }, loadSessionConfig: async () => { configLoads++; },
    setDrawer: (open) => drawers.push(open), growPrompt: () => { grows++; },
    promptComposing: false, traceMark() {}, composerInUse: () => false,
    syncStopButton() {}, resetQuestionNavigator() {}, restoreSkillPick() {}, restoreTeamPick() {},
    stopStaleFollow() {}, startStaleFollow() {}, hideConfirm() {}, pollConfirm() {}, resetPicks() {}, abortEvents() {},
    carrySkillPick() {}, carryTeamPick() {}, persistPicks() {}, ensureTeamConfig: async () => true,
    runCdCommand: async () => false, validateSkillInput: () => true,
    captureSkillPick: () => ({ skills: [] }), consumeSkillPick() {},
    sendBusy: false, pendingImages: [], turns: new Map(), MAX_LIVE_TURNS: 4,
    historySession: sid, historyLoadSeq: 0, canonicalHistoryTotal: 0, pendingUserInputs: new Map(),
    questionCache: null, runEpoch: 0, turnRunning: false, confirmPollSeq: 0,
    turnRunningAt: 0, RUNNING_SAMPLE_TTL_MS: 60000,
    turnRunningPid: 0, endedTurnPid: 0,
    eventActive: false, eventSession: "", eventStreamEnded: false, eventStreamFailed: false, staleSession: "", staleDone: false,
    lastHistoryEndsUnanswered: false, LIVE_STALL_MS: Number(/const LIVE_STALL_MS = (\d+)/.exec(script)[1]), STREAM_SILENCE_MS: 60000,
    addLiveUserBubble: () => { const row = node(), bubble = node(); row.appendChild(bubble); elements.msgs.appendChild(row); return bubble; },
    addMsgMd: (text, parent) => {
      const bubble = node(); bubble.className = "msg asst md";
      bubble.dataset.role = "assistant"; bubble.textContent = text;
      return parent.appendChild(bubble);
    },
    createLiveActivity: () => ({ label: () => "Connecting", setPhase() {}, finish() {}, anchor() {} }),
    scrollToLatest() {}, shouldFollowOutput: () => false, followOutput() {}, decorateAndLoad() {},
    formatElapsed: () => "0s", replyPaintDelay: () => 0, renderMarkdown: (text) => text,
    loadInfo: async () => {},
    // Out of scope for this harness: server saves touch the changes capability,
    // whose own wiring is tested elsewhere.
    resetChangesCapability() {},
  });
  loadReplyReferenceHelpers(context, script);
  if (script.includes("// BEGIN subagent backend catalog")) vm.runInContext(marked("subagent backend catalog"), context);
  if (script.includes("// BEGIN session lifecycle")) vm.runInContext(marked("session lifecycle"), context);
  vm.runInContext(marked("execution model"), context);
  vm.runInContext(between("function headers(", "const esc ="), context);
  vm.runInContext(between("// Slash-command completion.", "async function loadInfo()"), context);
  vm.runInContext(between("function sessionTitle(s)", "// Phone drawer floats"), context);
  vm.runInContext(between("function setPromptValue(", "// True while the composer"), context);
  vm.runInContext(between("const DRAFT_PREFIX =", "let questionCache ="), context);
  vm.runInContext(between("const composerDrafts = new Map();", "function closeQuestionPanel("), context);
  vm.runInContext(marked("history retry"), context);
  vm.runInContext(marked("session switch"), context);
  vm.runInContext(between("function renderSessionBar()", "// History is append-only"), context);
  vm.runInContext(marked("composer session adoption"), context);
  vm.runInContext(marked("composer git command"), context);
  vm.runInContext(marked("turn session preparation"), context);
  vm.runInContext(between("function isTurnRunning()", "// The one send/stop button"), context);
  vm.runInContext(between("let switchPollTimer = null;", "// Rebuild a compact progress card"), context);
  vm.runInContext(between("function parseBlock(raw)", "// \u0060/cd\u0060 changes"), context);
  vm.runInContext(between("const RATE_STORAGE =", "function addFold("), context);
  vm.runInContext(between("function setAnswerRate(", "// Only completed answer bubbles"), context);
  vm.runInContext(between("function handleReplayEvent(", "function showEventWarning("), context);
  vm.runInContext(marked("composer send"), context);
  vm.runInContext(between('$("newbtn").onclick =', '$("img").onclick ='), context);
  context.wireSessionActions();
  context.wireSessionMarkedFilter();
  context.renderSessionList(context.lastItems);
  context.renderSessionBar();
  const drafts = vm.runInContext("composerDrafts", context);
  function dispatch(target, type, extra = {}) {
    const event = { target, detail: type === "click" ? 1 : 0, ...extra, stopped: false, prevented: false,
      stopPropagation() { this.stopped = true; }, preventDefault() { this.prevented = true; } };
    const pending = [];
    if (!(type === "click" && target.disabled)) for (let current = target; current; current = current.parentNode) {
      const result = current["on" + type]?.(event);
      if (result && typeof result.then === "function") pending.push(result);
      if (event.stopped) break;
    }
    return { event, done: Promise.all(pending) };
  }
  const row = (id = "target-session") => elements.sesslist.children.find((li) => li.querySelector("small")?.textContent === id.slice(0, 8));
  const title = (id) => row(id).querySelector("span");
  const open = (id) => { const target = title(id); target.focus(); return dispatch(target, "keydown", { key: "F10", shiftKey: true }); };
  const select = (id) => dispatch(phone ? title(id) : row(id), "click").done;
  const advance = (ms) => {
    now += ms;
    for (const [id, timer] of [...timers]) if (timer.at <= now) { timers.delete(id); timer.fn(); }
  };
  return { context, document, elements, drafts, stored, requests, confirmations, messages, notes, drawers, sideNotes, media,
    dispatch, row, title, open, select, advance, historyLoads: () => historyLoads, configLoads: () => configLoads, grows: () => grows };
}

test("desktop double-click opens the shared session action sheet without marking", async () => {
  const h = harness(), title = h.title();
  const click = h.dispatch(title, "click", { detail: 1 });
  assert.equal(h.context.sessionId, "target-session");
  const second = h.dispatch(title, "click", { detail: 2 });
  assert.equal(second.event.stopped, true);
  const double = h.dispatch(title, "dblclick", { detail: 2 });
  assert.equal(double.event.prevented, true);
  assert.equal(double.event.stopped, true);
  assert.equal(h.elements.sessionactions.hidden, false);
  assert.equal(h.elements.sessionactionstitle.textContent, "Target session");
  assert.equal(h.elements.sessionactionmark, undefined);
  assert.equal(h.elements.sessionactionfork, undefined);
  assert.deepEqual(h.elements.sessionactionspanel.querySelectorAll("button").filter((button) => !button.hidden).map((button) => button.textContent),
    ["复制会话 ID", "Archive", "Move to group…", "Rename...", "删除会话", "取消"]);
  assert.equal(h.document.activeElement, h.elements.sessionactionarchive);
  assert.equal(h.historyLoads(), 1, "the first click selects, the second must not select twice");
  h.dispatch(h.document.activeElement, "keydown", { key: "Escape" });
  assert.equal(h.elements.sessionactions.hidden, true);
  assert.equal(h.document.activeElement, title);
  await Promise.all([click.done, second.done, double.done]);
  assert.equal(h.context.sessionId, "target-session");
  assert.equal(h.configLoads(), 1);
  assert.deepEqual(h.requests, []);
});

test("desktop session sheet copies the full id without closing", async () => {
  for (const ok of [true, false]) {
    const h = harness(), copied = [];
    h.context.copyCodeText = (value) => { copied.push(value); return Promise.resolve(ok); };
    h.open();
    assert.match(h.elements.sessionactionmeta.textContent, /^ID: target-session\n/);
    await h.dispatch(h.elements.sessionactioncopy, "click").done;
    assert.deepEqual(copied, ["target-session"], "the sheet copies the untruncated id");
    assert.equal(h.elements.sessionactioncopy.textContent, ok ? "已复制" : "复制失败");
    assert.equal(h.elements.sessionactions.hidden, false, "copy feedback keeps the sheet open");
    h.advance(1200);
    assert.equal(h.elements.sessionactioncopy.textContent, "复制会话 ID");
  }
});

test("desktop right-click opens the shared sheet without switching sessions", async () => {
  const h = harness(), row = h.row();
  const menu = h.dispatch(row, "contextmenu", {});
  assert.equal(menu.event.prevented, true);
  assert.equal(menu.event.stopped, true);
  assert.equal(h.elements.sessionactions.hidden, false);
  assert.equal(h.elements.sessionactionstitle.textContent, "Target session");
  assert.equal(h.elements.sessionactionfork, undefined);
  assert.deepEqual(h.elements.sessionactionspanel.querySelectorAll("button").filter((button) => !button.hidden).map((button) => button.textContent),
    ["复制会话 ID", "Archive", "Move to group…", "Rename...", "删除会话", "取消"]);
  await menu.done;
  assert.equal(h.context.sessionId, "open-session");
  assert.equal(h.historyLoads(), 0);
  assert.deepEqual(h.requests, []);
});

test("desktop single title click selects the session and leaves the mark alone", async () => {
  for (const marked of [false, true]) {
    const h = harness({ marked });
    const click = h.dispatch(h.title(), "click");
    await click.done;
    assert.equal(click.event.stopped, true);
    assert.equal(h.context.sessionId, "target-session");
    assert.equal(h.row().classList.contains("cur"), true);
    assert.equal(h.title().getAttribute("aria-current"), "true");
    assert.equal(h.elements.sesstitle.textContent, marked ? "★ Target session" : "Target session");
    assert.equal(h.row().querySelector(".mk").getAttribute("aria-pressed"), String(marked));
    assert.equal(h.elements.sessionactions.hidden, true);
    assert.deepEqual(h.requests, []);
  }
});

test("desktop single row body click selects the session", async () => {
  const h = harness();
  const click = h.dispatch(h.row(), "click");
  await click.done;
  assert.equal(click.event.stopped, false);
  assert.equal(h.context.sessionId, "target-session");
  assert.equal(h.row().classList.contains("cur"), true);
  assert.equal(h.title().getAttribute("aria-current"), "true");
  assert.equal(h.elements.sessionactions.hidden, true);
  assert.equal(h.historyLoads(), 1);
  assert.equal(h.configLoads(), 1);
  assert.deepEqual(h.drawers, []);
  assert.deepEqual(h.requests, []);
});

test("desktop session pick moves the caret into the composer", async () => {
  const h = harness();
  await h.select();
  assert.equal(h.context.sessionId, "target-session");
  assert.equal(h.document.activeElement, h.elements.prompt, "the picked session is ready for typing");
});

test("desktop re-clicking the open row leaves the caret out of the composer", async () => {
  const h = harness(), title = h.title("open-session");
  title.focus();
  await h.dispatch(title, "click").done;
  assert.equal(h.context.sessionId, "open-session");
  assert.equal(h.document.activeElement, title, "selecting the open row's text must not jump to the composer");
});

test("desktop drag-selection over a session does not pick it or move the caret", async () => {
  const h = harness(), title = h.title(), selected = {};
  h.elements.sessions = { contains: (node) => node === selected };
  h.context.window.getSelection = () => ({ isCollapsed: false, rangeCount: 1, anchorNode: selected, focusNode: selected });
  title.focus();
  await h.select();
  assert.equal(h.context.sessionId, "open-session", "the drag belongs to copying, not to switching sessions");
  assert.equal(h.document.activeElement, title, "the selection keeps focus instead of the composer taking it");
});

test("desktop double-clicking selected title text leaves the action sheet closed", () => {
  const h = harness(), title = h.title();
  h.elements.sessions = { contains: () => true };
  h.context.window.getSelection = () => ({ isCollapsed: false, rangeCount: 1, anchorNode: title, focusNode: title });
  const double = h.dispatch(title, "dblclick", { detail: 2 });
  assert.equal(double.event.prevented, false, "the selected word stays available for copying");
  assert.equal(h.elements.sessionactions.hidden, true);
});

// Focusing the composer on a phone raises the soft keyboard and scrolls the chat
// away from the list the user is still tapping through, so the caret stays put.
test("phone session pick keeps focus off the composer so no keyboard opens", async () => {
  const h = harness({ phone: true });
  const title = h.title();
  title.focus();
  await h.select();
  assert.equal(h.context.sessionId, "target-session");
  assert.equal(h.document.activeElement, title);
  assert.equal(h.drawers.at(-1), false, "the phone drawer still closes over the chat");
});

test("a new session starts with the caret in the composer", async () => {
  const h = harness();
  await h.elements.newbtn.onclick();
  assert.equal(h.context.sessionId, "fresh-session");
  assert.equal(h.document.activeElement, h.elements.prompt);
});

test("desktop star filter keeps the active session, scroll and filter state across refreshes", async () => {
  const h = harness({ marked: true, sid: "target-session" });
  h.elements.sesslist.scrollTop = 64;
  // The filter now reloads the list, so the rebuild lands after the click settles.
  await h.dispatch(h.elements.sessmarked, "click").done;
  // The click starts a refresh; settle it before reading the narrowed page.
  await h.context.loadSessions();
  // Grouped view adds a header row; count session rows, not every child.
  const sessionRows = () => h.elements.sesslist.children.filter((row) => row.dataset.sessionId);
  assert.equal(sessionRows().length, 1);
  assert.equal(h.row().classList.contains("cur"), true);
  assert.equal(h.title().getAttribute("aria-current"), "true");
  assert.equal(h.context.sessionId, "target-session");
  // A filter-driven refresh re-anchors the narrowed list at its top.
  assert.equal(h.elements.sesslist.scrollTop, 0);
  assert.equal(h.elements.sesscount.textContent, "2 sessions · showing 1 loaded");
  assert.equal(h.elements.sessmarked.getAttribute("aria-pressed"), "true");
  assert.equal(h.elements.sessall.getAttribute("aria-pressed"), "false");
  await h.context.loadSessions();
  assert.equal(sessionRows().length, 1);
  assert.equal(h.context.sessionId, "target-session");
  h.dispatch(h.elements.sessall, "click");
  await h.context.loadSessions();
  assert.equal(sessionRows().length, 2);
  assert.equal(h.elements.sesscount.textContent, "2 sessions");
});

test("star filters combine with title search and stay inactive on phones", async () => {
  const h = harness({ marked: true });
  vm.runInContext('sessFilter = "open"', h.context);
  await h.dispatch(h.elements.sessmarked, "click").done;
  assert.equal(h.elements.sesslist.children[0].textContent, "没有匹配的星标会话（已加载范围内）");
  assert.equal(h.context.sessionId, "open-session");
  h.media.matches = true;
  await Promise.all(h.media.listeners.map((listener) => listener()));
  // The media change starts a server-filtered reload; settle that page before
  // reading the rebuilt rows, since the phone layout ignores the star filter.
  await h.context.loadSessions();
  assert.equal(h.elements.sesslist.children.length, 1);
  assert.equal(h.elements.sesslist.children.find((row) => row.dataset.sessionId === "open-session").classList.contains("cur"), true);
  h.media.matches = false;
  await Promise.all(h.media.listeners.map((listener) => listener()));
  await h.context.loadSessions();
  assert.equal(h.elements.sesslist.children[0].textContent, "没有匹配的星标会话（已加载范围内）");
  assert.equal(h.elements.sessmarked.getAttribute("aria-pressed"), "true");
});

test("unmarking a filtered session updates the empty state without changing selection", async () => {
  const h = harness({ marked: true, sid: "target-session" });
  await h.dispatch(h.elements.sessmarked, "click").done;
  await h.dispatch(h.row().querySelector(".mk"), "click").done;
  assert.equal(h.elements.sesslist.children[0].textContent, "暂无星标会话（已加载范围内）");
  assert.equal(h.elements.sesscount.textContent, "2 sessions · showing 0 loaded");
  assert.equal(h.context.sessionId, "target-session");
  // Clearing the star filter reloads the unfiltered page; wait for that rebuild
  // instead of reading the list while the reset has emptied it.
  await h.dispatch(h.elements.sessall, "click").done;
  assert.equal(h.row().classList.contains("cur"), true);
  assert.equal(h.row().querySelector(".mk").getAttribute("aria-pressed"), "false");
});

test("star filter chrome belongs to desktop and keeps the count beside compact buttons", () => {
  // The filter chrome now lives in the base sheet; phones hide it with the
  // `hidden` attribute instead of a display override.
  assert.equal(cssRule(baseCss, "#sessarchivefilter, #sessmarkfilter").display, "flex");
  assert.equal(cssRule(baseCss, "#sessmarkfilter[hidden]").display, "none");
  // The star chrome is nested in the More panel, so the filter row stays a
  // single-line flex row in every layout: the count takes the remaining width
  // and only the desktop sheet tightens the row and its menu buttons.
  assert.match(html, /id="sessmorepanel">[\s\S]*?id="sessmarkfilter"/);
  assert.equal(cssRule(baseCss, "#sessfilterrow").display, "flex");
  assert.equal(cssRule(baseCss, "#sessfilterrow")["flex-wrap"], undefined);
  assert.equal(cssRule(baseCss, "#sessfilterrow > #sesscount").flex, "1");
  assert.equal(cssRule(baseCss, "#sessfilterrow > #sesscount").padding, "0");
  assert.equal(cssRule(desktopCss, "#sessfilterrow").padding, "2px 12px");
  assert.equal(cssRule(desktopCss, "#sessmorepanel button")["min-height"], "28px");
  assert.deepEqual(cssRule(phoneCss, "#sessmarkfilter"), {});
  assert.match(html, /id="sessmarkfilter" role="group" aria-label="Session star filter"/);
  assert.match(html, /id="sessall" type="button" aria-pressed="true">All/);
  assert.match(html, /id="sessmarked" type="button" aria-pressed="false">Starred/);
});

for (const key of ["Enter", " "]) test("desktop focused title " + JSON.stringify(key) + " opens the session without marking", async () => {
  for (const marked of [false, true]) {
    const h = harness({ marked }), title = h.title();
    title.focus();
    const press = h.dispatch(title, "keydown", { key });
    await press.done;
    assert.equal(press.event.prevented, true);
    assert.equal(press.event.stopped, true);
    assert.equal(title.getAttribute("role"), "button");
    assert.equal(title.getAttribute("tabindex"), "0");
    assert.equal(h.context.sessionId, "target-session");
    assert.equal(h.title().getAttribute("aria-current"), "true");
    assert.equal(h.row().querySelector(".mk").getAttribute("aria-pressed"), String(marked));
    assert.equal(h.historyLoads(), 1);
    assert.deepEqual(h.requests.filter((request) => request.path.endsWith("/mark")), []);
    assert.equal(h.elements.sessionactions.hidden, true);
    h.dispatch(title, "dblclick", { detail: 0 });
    assert.equal(h.elements.sessionactions.hidden, true, "a keyboard activation cannot become a double-click action");
  }
});

for (const extra of [{ key: "F10", shiftKey: true }, { key: "ContextMenu" }]) test("desktop title keyboard menu " + extra.key + " opens and Escape restores focus", () => {
  const h = harness({ marked: true }), title = h.title();
  title.focus();
  const press = h.dispatch(title, "keydown", extra);
  assert.equal(press.event.prevented, true);
  assert.equal(press.event.stopped, true);
  assert.equal(title.getAttribute("aria-haspopup"), "dialog");
  assert.equal(title.getAttribute("aria-controls"), "sessionactionspanel");
  assert.equal(title.getAttribute("aria-keyshortcuts"), "Shift+F10");
  assert.equal(h.elements.sessionactionmark, undefined);
  assert.equal(h.context.sessionId, "open-session");
  const escape = h.dispatch(h.document.activeElement, "keydown", { key: "Escape" });
  assert.equal(escape.event.prevented, true);
  assert.equal(h.elements.sessionactions.hidden, true);
  assert.equal(h.document.activeElement, title);
  assert.deepEqual(h.requests, []);
});

test("desktop Tab includes the id copy, Archive, Move and Rename, wraps in both directions, and Cancel or scrim returns focus", () => {
  for (const cancel of ["sessionactioncancel", "sessionactionsscrim"]) {
    const h = harness(), title = h.title();
    h.open();
    for (const id of ["sessionactiongroup", "sessionactionrename", "sessionactiondelete", "sessionactioncancel", "sessionactioncopy", "sessionactionarchive"]) {
      h.dispatch(h.document.activeElement, "keydown", { key: "Tab" });
      assert.equal(h.document.activeElement, h.elements[id]);
    }
    h.dispatch(h.document.activeElement, "keydown", { key: "Tab", shiftKey: true });
    assert.equal(h.document.activeElement, h.elements.sessionactioncopy);
    h.dispatch(h.elements[cancel], "click");
    assert.equal(h.elements.sessionactions.hidden, true);
    assert.equal(h.document.activeElement, title);
  }
});

for (const initiallyMarked of [false, true]) test("desktop card star " + (initiallyMarked ? "unmark" : "mark") + " without switching sessions", async () => {
  for (const sheet of [false]) {
    const h = harness({ marked: initiallyMarked });
    if (sheet) h.open();
    await h.dispatch(h.row().querySelector(".mk"), "click").done;
    assert.deepEqual(h.requests.map((request) => ({ path: request.path, method: request.method, body: request.body })), [
      { path: "/sessions/target-session/mark", method: "POST", body: { marked: !initiallyMarked } },
    ]);
    assert.equal(h.context.sessionId, "open-session");
    assert.equal(h.elements.prompt.value, "draft in A");
    assert.equal(h.row().querySelector(".mk").getAttribute("aria-pressed"), String(!initiallyMarked));
  }
});

test("desktop bottom Fork uses another selected session and restores inherited config", async () => {
  const h = harness();
  h.elements.prompt.value = "stale fork draft";
  h.context.persistDraft("forked-session");
  h.elements.prompt.value = "keep the open session draft";
  await h.select("target-session");
  const previousHistoryLoads = h.historyLoads(), previousConfigLoads = h.configLoads();
  h.requests.length = 0;
  await h.dispatch(h.elements.fork, "click").done;
  assert.deepEqual(h.requests.map((request) => [request.method, request.path]), [
    ["POST", "/sessions/target-session/fork"], ["GET", "/sessions"],
  ]);
  assert.equal(h.context.sessionId, "forked-session");
  assert.equal(h.elements.prompt.value, "");
  assert.equal(h.historyLoads(), previousHistoryLoads + 1);
  assert.equal(h.configLoads(), previousConfigLoads + 1);
  assert.equal(h.drafts.get(h.context.draftKey("open-session")), "keep the open session draft");
  assert.match(between('$("fork").onclick =', '$("del").onclick ='), /forkSession\(sessionId\)/);
});

test("a failed desktop fork keeps selection and the draft", async () => {
  const h = harness({ forkError: "fork unavailable" });
  await h.select("target-session");
  h.elements.prompt.value = "draft in A";
  await h.dispatch(h.elements.fork, "click").done;
  assert.equal(h.context.sessionId, "target-session");
  assert.equal(h.elements.prompt.value, "draft in A");
  assert.match(h.messages.at(-1).text, /fork failed: 503 fork unavailable/);
});

for (const acceptDelete of [false, true]) test("deleting a marked desktop session asks in-app (accept=" + acceptDelete + ")", async () => {
  const h = harness({ marked: true });
  h.elements.prompt.value = "target draft";
  h.context.persistDraft("target-session");
  h.elements.prompt.value = "keep the open draft";
  h.open();
  await h.dispatch(h.elements.sessionactiondelete, "click").done;
  assert.equal(h.elements.sessionactions.hidden, true);
  assert.equal(h.elements.sessdel.hidden, false);
  assert.match(h.elements.sessdeltext.textContent, /Target session/);
  await h.dispatch(acceptDelete ? h.elements.sessdelconfirm : h.elements.sessdelcancel, "click").done;
  assert.equal(h.elements.sessdel.hidden, true);
  assert.equal(h.context.sessionId, "open-session");
  assert.equal(h.elements.prompt.value, "keep the open draft");
  assert.equal(h.requests.some((request) => request.method === "DELETE"), acceptDelete);
  assert.equal(h.drafts.has(h.context.draftKey("target-session")), !acceptDelete);
  assert.equal(h.stored.has(h.context.draftKey("target-session")), !acceptDelete);
  if (acceptDelete) {
    h.context.restoreDraft("target-session");
    assert.equal(h.elements.prompt.value, "");
  } else assert.deepEqual(h.requests, []);
});

test("deleting the selected desktop session cannot re-stash its removed draft", async () => {
  const h = harness({ marked: true });
  h.elements.prompt.value = "A survives deletion";
  await h.select();
  h.elements.prompt.value = "B is deleted";
  h.context.persistDraft();
  h.open();
  await h.dispatch(h.elements.sessionactiondelete, "click").done;
  await h.dispatch(h.elements.sessdelconfirm, "click").done;
  assert.equal(h.context.sessionId, "open-session");
  assert.equal(h.elements.prompt.value, "A survives deletion");
  assert.equal(h.drafts.has(h.context.draftKey("target-session")), false);
  assert.equal(h.stored.has(h.context.draftKey("target-session")), false);
});

test("a failed deletion retains its session draft", async () => {
  const h = harness({ marked: true, deleteError: "delete unavailable" });
  h.context.persistDraft("target-session");
  h.open();
  await h.dispatch(h.elements.sessionactiondelete, "click").done;
  await h.dispatch(h.elements.sessdelconfirm, "click").done;
  assert.equal(h.drafts.get(h.context.draftKey("target-session")), "draft in A");
  assert.equal(h.context.sessionId, "open-session");
  assert.match(h.messages.at(-1).text, /delete failed: 503 delete unavailable/);
});

test("desktop navigation stashes exact drafts and restores each session from memory", async () => {
  const h = harness(), a = "  half typed A\nsecond line  ", b = "unfinished B";
  h.elements.prompt.value = a;
  await h.select();
  assert.equal(h.elements.prompt.value, "");
  h.elements.prompt.value = b;
  h.stored.set(h.context.draftKey("open-session"), "stale storage value");
  await h.select("open-session");
  assert.equal(h.elements.prompt.value, a);
  await h.select();
  assert.equal(h.elements.prompt.value, b);
  assert.equal(h.drafts.get(h.context.draftKey("open-session")), a);
  assert.equal(h.grows(), 3);
  assert.deepEqual(h.requests, []);
});

test("an empty desktop draft suppresses old stored text and sends no request", async () => {
  const h = harness();
  h.elements.prompt.value = "";
  await h.select();
  h.stored.set(h.context.draftKey("open-session"), "old text");
  await h.select("open-session");
  assert.equal(h.elements.prompt.value, "");
  await h.context.send();
  assert.deepEqual(h.requests, []);
});

for (const text of ["  actual message\nwith whitespace  ", "/reset"]) test("desktop successful send clears its draft and preserves payload " + JSON.stringify(text), async () => {
  const h = harness();
  h.elements.prompt.value = text;
  h.context.persistDraft();
  await h.context.send();
  const turn = h.requests.find((request) => request.path.endsWith("/turns/stream"));
  assert.ok(turn, "the actual send must POST a turn");
  assert.equal(turn.path, "/sessions/open-session/turns/stream");
  assert.equal(turn.method, "POST");
  assert.equal(turn.body.prompt, text);
  assert.equal(turn.body.confirm, true);
  assert.equal(Object.hasOwn(turn.body, "skills"), false);
  assert.equal(Object.hasOwn(turn.body, "model"), false);
  assert.equal(h.context.pendingUserInputs.get("open-session")[0].settled, true, "the mock stream must be accepted");
  assert.equal(h.messages.some((message) => message.role === "err"), false);
  assert.equal(h.elements.prompt.value, "");
  assert.equal(h.drafts.has(h.context.draftKey("open-session")), false);
  assert.equal(h.stored.has(h.context.draftKey("open-session")), false);
  await h.select();
  h.elements.prompt.value = "B still owns its draft";
  await h.select("open-session");
  assert.equal(h.elements.prompt.value, "");
  await h.select();
  assert.equal(h.elements.prompt.value, "B still owns its draft");
  assert.equal(h.requests.filter((request) => request.path.endsWith("/turns/stream")).length, 1);
});

test("desktop new-session creation clears a stale returned-id draft and preserves the session left behind", async () => {
  const h = harness();
  h.elements.prompt.value = "stale returned-id draft";
  h.context.persistDraft("fresh-session");
  h.elements.prompt.value = "A should survive a new session";
  await h.elements.newbtn.onclick();
  assert.equal(h.context.sessionId, "fresh-session");
  assert.equal(h.context.pendingNew, "fresh-session");
  assert.equal(h.elements.prompt.value, "");
  assert.equal(h.drafts.has(h.context.draftKey("fresh-session")), false);
  assert.equal(h.stored.has(h.context.draftKey("fresh-session")), false);
  h.context.switchSession("open-session");
  assert.equal(h.elements.prompt.value, "A should survive a new session");
  h.context.switchSession("fresh-session");
  assert.equal(h.elements.prompt.value, "");
});

test("switching from a completed session lets the selected running session control the stop state", () => {
  const h = harness();
  vm.runInContext("eventStreamEnded = true", h.context);
  vm.runInContext("abortEvents = () => { eventStreamEnded = false; }", h.context);

  h.context.switchSession("fresh-session");

  assert.equal(h.context.eventStreamEnded, false);
  vm.runInContext("turnRunning = true; turnRunningAt = Date.now()", h.context);
  assert.equal(h.context.isTurnRunning(), true);
});

test("a picked session retries a dropped running-state sample", async () => {
  const h = harness();
  vm.runInContext("turnRunning = false; turnRunningAt = 0; eventStreamEnded = false; eventStreamFailed = false", h.context);
  let calls = 0;
  h.context.pollConfirm = async () => {
    calls += 1;
    if (calls === 1) return null; // dropped while a newer marker bumped the sequence
    vm.runInContext("turnRunning = true; turnRunningAt = Date.now()", h.context);
    return true;
  };
  h.context.pollSwitchRunningState();
  for (let i = 0; i < 3; i++) await Promise.resolve();
  assert.equal(calls, 1, "the first pick poll is sent");
  h.advance(400);
  for (let i = 0; i < 3; i++) await Promise.resolve();
  assert.equal(calls, 2, "a dropped sample is retried once");
  assert.equal(h.context.isTurnRunning(), true);
});

test("a first desktop send clears both the anonymous and adopted session drafts", async () => {
  const h = harness({ sid: "" });
  h.elements.prompt.value = "stale fresh draft";
  h.context.persistDraft("fresh-session");
  h.elements.prompt.value = "first actual message";
  h.context.persistDraft();
  await h.context.send();
  assert.equal(h.context.sessionId, "fresh-session");
  assert.equal(h.requests.find((request) => request.path === "/sessions/fresh-session/turns/stream").body.prompt, "first actual message");
  for (const id of ["", "fresh-session"]) {
    assert.equal(h.drafts.has(h.context.draftKey(id)), false);
    assert.equal(h.stored.has(h.context.draftKey(id)), false);
  }
  h.context.switchSession("open-session");
  h.context.switchSession("fresh-session");
  assert.equal(h.elements.prompt.value, "");
});

test("phone drafts continue to restore from storage and the phone hold keeps the streamlined action set", async () => {
  const h = harness({ phone: true });
  await h.select();
  h.drafts.set(h.context.draftKey("open-session"), "desktop cache");
  h.stored.set(h.context.draftKey("open-session"), "phone stored draft");
  await h.select("open-session");
  assert.equal(h.elements.prompt.value, "phone stored draft");
  const title = h.title(), star = h.row().querySelector(".mk");
  assert.equal(title.getAttribute("aria-haspopup"), null);
  assert.equal(title.getAttribute("aria-keyshortcuts"), null);
  h.dispatch(title, "dblclick", { detail: 2 });
  assert.equal(h.elements.sessionactions.hidden, true);
  const touch = { pointerType: "touch", isPrimary: true, button: 0, clientX: 10, clientY: 20 };
  h.dispatch(h.row(), "pointerdown", touch);
  h.advance(650);
  h.dispatch(h.row(), "pointerup", touch);
  assert.equal(h.elements.sessionactions.hidden, false);
  assert.equal(h.elements.sessionactionfork, undefined);
  h.dispatch(h.document.activeElement, "keydown", { key: "Tab" });
  assert.equal(h.document.activeElement, h.elements.sessionactiongroup);
  h.dispatch(h.document.activeElement, "keydown", { key: "Escape" });
  assert.equal(h.document.activeElement, star);
});

test("the sheet has desktop placement, modal attributes and unchanged theme-based touch targets", () => {
  const desktop = css.slice(css.indexOf("@media (min-width:701px)"), css.indexOf("/* Keep narrow desktop"));
  assert.match(desktop, /#sessionactionspanel \{[\s\S]*?top:50%; bottom:auto; transform:translateY\(-50%\)/);
  assert.match(desktop, /border-bottom:1px solid var\(--line\); border-radius:var\(--radius-card\)/);
  assert.match(css, /#sessionactionspanel button \{ min-width:44px; min-height:44px;/);
  assert.match(html, /id="sessionactionspanel" role="dialog" aria-modal="true" aria-labelledby="sessionactionstitle"/);
});

for (const phone of [true, false]) test((phone ? "phone" : "desktop") + " session header title stays readable alongside long metadata", () => {
  const h = harness({ phone });
  assert.equal(h.context.isPhoneLayout(), phone);
  const summary = "Investigate mobile session title readability and " + "a_long_unbroken_title_".repeat(8);
  Object.assign(h.context.lastItems[0], { summary, marked: true, size_bytes: 12800000 });
  h.context.lastMsgCount = 123456;
  h.context.renderSessionBar();
  assert.equal(h.elements.sesstitle.textContent, "★ " + summary);
  assert.equal(h.elements.sessmeta.textContent, "open-ses · 12500 KB · 123456 msgs · test-page");
  assert.equal(h.elements.sesscwd.textContent, "📁 /srv/open-session");
  assert.equal(h.elements.sesscwd.title, "当前路径: /srv/open-session");
  assert.equal(h.elements.sesscwd.hidden, false);
  assert.equal(h.elements.sesstitle.hidden, false);
  const titlePath = shellPathTo("sesstitle");
  assert.deepEqual(titlePath.map((item) => item.id).filter(Boolean), ["serve-app", "sessbar", "sesstitle"]);
  assert.ok(titlePath.every((item) => !item.hidden));
  const bar = responsiveRule("#sessbar", phone), title = responsiveRule("#sesstitle", phone);
  const meta = responsiveRule("#sessmeta", phone);
  const cwd = responsiveRule("#sesscwd", phone);
  assert.notEqual(title.display, "none");
  assert.equal(title.overflow, "hidden");
  assert.equal(meta["white-space"], "nowrap");
  if (phone) {
    assert.equal(bar.display, "grid");
    assert.equal(bar["grid-template-columns"], "minmax(0,1fr) auto auto auto");
    assert.equal(bar["flex-shrink"], "0");
    assert.equal(title["grid-column"], "1");
    assert.equal(title["grid-row"], "1");
    assert.equal(title["min-width"], "0");
    assert.equal(title["white-space"], "normal");
    assert.equal(title["overflow-wrap"], "anywhere");
    assert.equal(title.display, "-webkit-box");
    assert.equal(title["-webkit-box-orient"], "vertical");
    assert.equal(title["-webkit-line-clamp"], "2");
    assert.equal(title["line-height"], "1.3");
    assert.equal(title["max-height"], "2.6em");
    assert.equal(cwd["grid-column"], "1 / -1");
    assert.equal(cwd["grid-row"], "2");
    assert.equal(cwd["max-width"], "none");
    assert.deepEqual(cssRule(phoneCss, "#sessmeta"), { display: "none" });
    assert.equal(meta.display, "none");
    const rename = responsiveRule("#sessrename", true);
    assert.equal(rename["grid-column"], "2");
    assert.equal(rename["grid-row"], "1");
    assert.equal(rename["align-self"], "center");
    assert.equal(rename.width, "44px");
    assert.equal(rename.display, undefined);
    assert.equal(responsiveRule("#questionbtn", true)["grid-column"], "3");
    assert.equal(responsiveRule("#questionbtn", true)["grid-row"], "1");
    assert.equal(responsiveRule("#questionbtn.show", true).display, "grid");
  } else {
    assert.equal(bar.display, "flex");
    assert.equal(bar["min-height"], "32px");
    assert.equal(bar.padding, "6px 16px");
    assert.equal(title.flex, "1");
    assert.equal(title["white-space"], "nowrap");
    assert.equal(title["text-overflow"], "ellipsis");
    assert.deepEqual(cssRule(desktopCss, "#sesstitle"), { "min-width": "0", "font-size": "15px" });
    assert.equal(responsiveRule("#questionbtn").display, "none");
  }
});

test("a repaint keeps the session meta text the user holds selected", () => {
  const h = harness({ phone: false });
  h.context.renderSessionBar();
  const held = h.elements.sessmeta.textContent;
  const anchor = { held: true };
  h.elements.sessmeta.contains = (node) => node === anchor;
  h.context.window.getSelection = () => ({ isCollapsed: false, anchorNode: anchor, focusNode: anchor });
  h.context.lastMsgCount = 99;
  h.context.renderSessionBar();
  assert.equal(h.elements.sessmeta.textContent, held, "a held selection keeps the text it is anchored in");
  h.context.window.getSelection = () => ({ isCollapsed: true, anchorNode: anchor, focusNode: anchor });
  h.context.renderSessionBar();
  assert.match(h.elements.sessmeta.textContent, /99 msgs/);
});

test("the mobile cwd wraps without ellipsis and scrolls only vertically", () => {
  const style = cssRule(phoneCss, "#sesscwd");
  assert.equal(style["white-space"], "pre-wrap");
  assert.equal(style["text-overflow"], "clip");
  assert.equal(style["overflow-x"], "hidden");
  assert.equal(style["overflow-y"], "auto");
});

test("the long mobile cwd remains intact in a bounded, keyboard-focusable wrapping chip", () => {
  const h = harness({ phone: true });
  const session = h.context.lastItems[0];
  const path = "/checkout/" + "x".repeat(180) + "/directory with spaces";
  session.cwd = path;
  h.context.renderSessionBar();
  const cwd = h.elements.sesscwd;
  assert.equal(cwd.textContent, "📁 " + path);
  assert.equal(cwd.title, "当前路径: " + path);
  assert.match(html, /<span id="sesscwd"[^>]*\btabindex="0"/);
  const style = responsiveRule("#sesscwd", true);
  assert.equal(style["white-space"], "pre-wrap");
  assert.equal(style["overflow-wrap"], "anywhere");
  assert.equal(style["max-height"], "4.5em");
  assert.equal(style["overflow-y"], "auto");
  assert.notEqual(style["text-overflow"], "ellipsis");
  cwd.scrollTop = 28;
  h.context.renderSessionBar();
  assert.equal(cwd.scrollTop, 28, "an unchanged path keeps its scroll position");
  session.cwd = path + "/new";
  h.context.renderSessionBar();
  assert.equal(cwd.textContent, "📁 " + session.cwd);
  assert.equal(cwd.scrollTop, 0, "a new path starts at the beginning");
});

test("desktop Markdown tables use readable spacing without stretching or clipping wide tables", () => {
  const table = responsiveRule(".msg.md table");
  const wrap = responsiveRule(".msg.md .tablewrap");
  assert.equal(table["font-size"], "15px");
  assert.equal(table["border-collapse"], "collapse");
  assert.equal(wrap.margin, "12px 0");
  assert.equal(wrap["overflow-x"], "auto", "wide tables keep the existing horizontal scroll region");
  for (const rule of [table, wrap]) {
    for (const property of ["width", "min-width", "max-width", "table-layout", "white-space", "overflow", "display"]) {
      assert.equal(rule[property], undefined, property + " must not replace intrinsic sizing or scrolling");
    }
  }
  assert.equal(responsiveRule(".msg")["font-size"], "17px", "body copy is not resized");
});

test("desktop Markdown tables use horizontal separators and a theme-aware header", () => {
  const cells = responsiveRule(".msg.md th, .msg.md td");
  assert.equal(cells.border, "0", "remove the shared full cell grid");
  assert.equal(cells["border-bottom"], "1px solid var(--card-edge)");
  assert.equal(cells.padding, "8px 12px");
  assert.equal(cells["vertical-align"], "top", "multiline cells align at their first line");
  assert.equal(cells["text-align"], "left");
  assert.deepEqual(cssRule(desktopCss, ".msg.md th"), {
    background: "var(--surface-2)", color: "var(--fg)", "font-weight": "600",
    "border-bottom-color": "var(--line)",
  });
});

test("desktop inline code uses borderless fills inside and outside tables", () => {
  assert.deepEqual(cssRule(desktopCss, ".msg.md table code"), {
    "font-size": "14px", background: "var(--tint-2)", border: "0",
    "border-radius": "3px", padding: "1px 3px",
  });
  const code = responsiveRule(".msg.md code");
  assert.equal(code["font-size"], "14px");
  assert.equal(code.background, "var(--code-bg)");
  assert.equal(code.border, "0");
  assert.equal(code.padding, "0 4px");
  assert.equal(code["overflow-wrap"], "anywhere");
  assert.deepEqual(cssRule(desktopCss, ".msg.md pre code"), {}, "code blocks keep their existing rules");
});

test("phone Markdown tables keep compact cells and borderless inline code", () => {
  assert.deepEqual(responsiveRule(".msg.md table", true), { "border-collapse": "collapse", "font-size": "13px" });
  assert.deepEqual(responsiveRule(".msg.md th, .msg.md td", true), {
    border: "1px solid var(--line)", padding: "2px 6px", "text-align": "left",
  });
  assert.deepEqual(responsiveRule(".msg.md .tablewrap", true), { "overflow-x": "auto", margin: "6px 0" });
  const code = responsiveRule(".msg.md code", true);
  assert.equal(code["font-size"], "13px");
  assert.equal(code.background, "var(--code-bg)");
  assert.equal(code.border, "0");
  assert.equal(code["border-radius"], "5px");
  assert.equal(code.padding, "0 4px");
  assert.deepEqual(responsiveRule(".msg.md table code", true), {});
});

test("desktop and phone user bubbles use theme card fills and retain a border and accent rule", () => {
  const desktopBubble = responsiveRule(".msg.user");
  assert.equal(desktopBubble.background, "var(--surface-2)");
  assert.equal(desktopBubble.color, "var(--fg)");
  assert.equal(desktopBubble.border, "1px solid var(--line)");
  assert.equal(responsiveRule(".user-msg-row > .msg.user")["border-left"], "3px solid var(--acc)");
  for (const [selector, background] of [
    [":root", "#2e2e2e"],
    [':root[data-theme="light"]', "#e5e5e5"],
    [':root[data-theme="warm"]', "#e0dfde"],
  ]) {
    assert.equal(responsiveRule(selector)["--surface"], background, selector + " precise theme control fill");
  }
  assert.equal(responsiveRule(':root[data-theme="light"]')["--surface-2"], "#efefef", "light user bubble fill");
  assert.equal(responsiveRule(':root[data-theme="light"]')["--panel"], "#f3f3f3", "light internal notes inherit the baseline panel");
  assert.equal(responsiveRule("#sessions li.cur")["box-shadow"], "inset 3px 0 0 var(--acc)");
  assert.equal(responsiveRule("#sessions li.cur").background, "var(--session-selected-bg)");
  assert.equal(responsiveRule("button.primary").background, "var(--acc)");
  assert.equal(responsiveRule("button.primary").color, "var(--on-acc)");
  const phoneBubble = responsiveRule(".msg.user", true);
  // Phones share the desktop neutral card + accent rule so native --code-bg and
  // --dim/--acc markdown tokens sit on surfaces they were designed for.
  assert.equal(phoneBubble.background, "var(--surface-2)");
  assert.equal(phoneBubble.color, "var(--fg)");
  assert.equal(phoneBubble.border, "1px solid var(--line)");
  assert.equal(phoneBubble["border-left"], "3px solid var(--acc)");
  assert.equal(responsiveRule("#sessions li.cur", true)["box-shadow"], "inset 3px 0 0 var(--acc)");
});

function loadChat(h) {
  Object.assign(h.context, {
    esc: (text) => String(text), updateQuestionButton() {},
    sideNoteBusy: false, turnRunningAt: 1000, RUNNING_SAMPLE_TTL_MS: 30000,
    staleSession: "", staleDone: false, eventActive: false, eventSession: "",
    holdLayout: (_, apply) => apply(),
    foldOpenByKey: new Map(),
  });
  for (const [start, end] of [
    ["function textOf(", "const PHONE_LAYOUT_QUERY"],
    ["function addMsg(", "// Assistant replies render as markdown"],
    ["function historyRowsOf(", "// A session the server reports as running"],
    ["function addFold(", "// Detached cards are kept weakly"],
    ["function attachUserRewind(", "async function rewindTo("],
    ["function isTurnRunning(", "// Transient note through"],
    ["async function sendSideNote(", "async function stopTurn("],
    ['$("send").onclick =', "// The dialog is the only way"],
  ]) vm.runInContext(between(start, end), h.context);
}

const answerCardSelector = ".msg.asst.md:not(.pending):not(.err):not(.git-output)";
const warmAnswerCardSelector = ':root[data-theme="warm"] ' + answerCardSelector;

// Match only the compound class selector under test, without pretending that
// the DOM fixture or the CSS property reader implements the browser cascade.
function matchesAnswerCard(element) {
  const excluded = [...answerCardSelector.matchAll(/:not\(\.([\w-]+)\)/g)].map((match) => match[1]);
  const required = [...answerCardSelector.replace(/:not\([^)]*\)/g, "").matchAll(/\.([\w-]+)/g)].map((match) => match[1]);
  return required.every((name) => element.classList.contains(name)) &&
    excluded.every((name) => !element.classList.contains(name));
}

test("desktop completed Markdown answers have stronger card borders in history and live send", async () => {
  assert.deepEqual(cssRule(desktopCss, answerCardSelector), {
    border: "2px solid var(--control-border)",
    padding: "8px 12px", "border-radius": "var(--radius-card)",
  });
  assert.equal(responsiveRule(".msg.asst").background, "var(--panel)");
  assert.deepEqual(cssRule(desktopCss, warmAnswerCardSelector), {});
  for (const selector of [".msg.asst:not(.git-output)", ':root[data-theme="light"] .msg.asst:not(.git-output)']) {
    assert.ok(desktopCss.indexOf(answerCardSelector + " {") > desktopCss.indexOf(selector + " {"),
      "the answer border follows the passive card edge rules");
  }
  for (const width of [701, 1280]) {
    const h = harness();
    const matchMedia = h.context.window.matchMedia;
    h.context.window.matchMedia = (query) => query === "(min-width:701px)"
      ? { matches: width >= 701 } : matchMedia(query);
    loadChat(h);
    vm.runInContext(between("function addMsgMd(", "// --- server-side media"), h.context);
    h.context.addAnswerCopy = () => {};
    const text = "Rendered Markdown answer";
    const messages = [{ role: "assistant", content: text }];
    for (const row of h.context.historyRowsOf(messages, messages.length, true).rows) {
      h.context.renderHistoryRow(row, h.elements.msgs);
    }
    const historical = Array.from(h.elements.msgs.querySelectorAll(".md")).find((node) => node.classList.contains("asst"));
    assert.equal(historical.textContent, text, "history executes the real Markdown builder at " + width);
    assert.equal(matchesAnswerCard(historical), true);
    const fetch = h.context.fetch;
    h.context.fetch = async (url, options) => {
      if (!new URL(url).pathname.endsWith("/turns/stream")) return fetch(url, options);
      let read = false;
      return { ...response({}), body: { getReader: () => ({
        read: async () => read ? { done: true } : (read = true, {
          done: false, value: Buffer.from('event: delta\ndata: {"delta":"Live Markdown answer"}\n\nevent: done\ndata: \n\n'),
        }), cancel() {},
      }) } };
    };
    h.elements.prompt.value = "show answer";
    await h.context.send();
    const live = h.elements.msgs.querySelectorAll(".md")
      .find((node) => node !== historical && !node.hidden && node.classList.contains("asst"));
    assert.ok(live, "send leaves a visible Markdown answer at " + width);
    assert.equal(live.innerHTML, "Live Markdown answer", "the reply retains its rendered body alongside its rate footer");
    assert.equal(matchesAnswerCard(live), true);
  }
});

test("desktop answer cards exclude pending errors folds git output and recovered progress", () => {
  assert.ok(Object.keys(cssRule(desktopCss, answerCardSelector)).length > 0);
  const h = harness();
  for (const className of [
    "msg asst md pending", "msg asst md err", "msg asst", "msg asst execution-group",
    "msg asst tool-activity git-output", "msg asst md git-output", "prog", "task-output",
  ]) {
    const node = h.document.createElement("div");
    node.className = className;
    assert.equal(matchesAnswerCard(node), false, className + " keeps its existing appearance");
  }
  assert.equal(matchesAnswerCard(h.document.createElement("details")), false);
});

for (const width of [390, 700]) test("phone Markdown answer cards gain no CSS override at " + width + "px", () => {
  for (const selector of [answerCardSelector, warmAnswerCardSelector]) {
    assert.deepEqual(cssRule(baseCss, selector), {});
    assert.deepEqual(cssRule(phoneCss, selector), {});
  }
  assert.equal(responsiveRule(".msg.asst", true).background, "var(--panel)");
});

function sessionFoldHarness(width, savedFolds) {
  const h = harness({ phone: width <= 700 }), pendingToggles = new Set(), historyLoads = [];
  if (savedFolds) h.stored.set("serve.foldopen", savedFolds);
  const createElement = h.document.createElement;
  h.document.createElement = (tag) => {
    const el = createElement(tag);
    if (tag === "details") {
      let open = false;
      Object.defineProperty(el, "isConnected", {
        get() {
          for (let node = el; node; node = node.parentNode) if (node === h.elements.msgs) return true;
          return false;
        },
      });
      Object.defineProperty(el, "open", {
        get: () => open,
        set(value) {
          value = !!value;
          if (value === open) return;
          open = value;
          // Browsers queue and coalesce toggle events independently of clicks.
          pendingToggles.add(el);
        },
      });
    }
    return el;
  };
  const matchMedia = h.context.window.matchMedia;
  h.context.window.matchMedia = (query) => query === "(min-width:701px)"
    ? { matches: width >= 701 } : matchMedia(query);
  loadChat(h);
  vm.runInContext(between("function toolArgsOf(", "const RATE_STORAGE ="), h.context);
  Object.assign(h.context, {
    historySession: "", historyKeys: [], historyLoadSeq: 0,
    AbortController,
    navigator: { onLine: true }, staleKey: "", staleBox: null, recoveredView: null, staleTries: 0,
    histKey: (messages) => JSON.stringify(messages), histEndsTurn: () => true,
    revokePreviews() {},
    console: { error(...args) { assert.fail(args.map(String).join(" ")); } },
  });
  h.document.visibilityState = "visible";
  vm.runInContext(between("function armHistoryFollow()", "// BEGIN history retry"), h.context);
  vm.runInContext(between("async function loadHistory(", "// Scrolling to the top of the transcript"), h.context);
  const messages = [
    { role: "assistant", content: "Finished answer", reasoning_content: "Stored reasoning" },
    { role: "tool", content: "Plain tool output" },
    { role: "tool", content: "Raw task result", task_report: {
      schema: "ai.task-report", version: 1, operation: "task_wait", snapshot: false,
      tasks: [{ task_id: "fold-task", agent: "build", status: "completed", active: false, output: "Delivered output" }],
    } },
    { role: "internal_note", content: "Explicitly expanded control" },
  ];
  const fetch = h.context.fetch;
  h.context.fetch = async (url, options = {}) => {
    const path = new URL(url).pathname;
    if (/^\/sessions\/(open-session|target-session)\/history$/.test(path)) {
      h.requests.push({ path, method: options.method || "GET", body: null });
      return response(plain(messages), 200, { "x-history-total": String(messages.length) });
    }
    return fetch(url, options);
  };
  const loadHistory = h.context.loadHistory;
  h.context.loadHistory = (...args) => {
    const load = loadHistory(...args);
    historyLoads.push(load);
    return load;
  };
  return {
    ...h,
    // Existing fold-state tests still exercise every original disclosure. The
    // outer execution disclosures have their own default/state tests below.
    folds: () => h.elements.msgs.querySelectorAll("details").filter((details) => !details.parentNode.classList.contains("execution-group")),
    async activateSummary(details, detail = 1) {
      const click = h.dispatch(details.querySelector("summary"), "click", { detail });
      if (!click.event.prevented) details.open = !details.open;
      await click.done;
    },
    flushToggles() {
      const queued = [...pendingToggles]; pendingToggles.clear();
      for (const details of queued) h.dispatch(details, "toggle");
    },
    deliverToggle(details) {
      assert.equal(pendingToggles.delete(details), true, "the selected element must have a queued toggle");
      h.dispatch(details, "toggle");
    },
    async selectHistory(id) {
      await h.select(id);
      await Promise.all(historyLoads.splice(0));
      assert.equal(h.context.sessionId, id);
      assert.equal(h.context.historySession, id, "the real sidebar selection must finish the history render");
    },
  };
}

test("completed execution groups add vertical breathing room without changing the shared gutter on both layouts", () => {
  for (const phone of [false, true]) {
    const items = responsiveRule(".execution-group > details > .execution-items", phone);
    assert.equal(items.padding, phone ? "8px" : "16px", "each layout uses the same inset on every side");
    assert.deepEqual([items.background, items.border, items["border-radius"]], [undefined, undefined, undefined],
      "the merged rows keep the shared card surface instead of a nested well");
    const summary = responsiveRule(".msg.asst.execution-group > details > summary", phone);
    assert.deepEqual(summary, {}, "the group header keeps the shared summary inset");
  }
  // The stylesheet has multiple media blocks, so enumerate every gap rule
  // rather than relying on the fixture's slices around the first media block.
  const turnRules = [...css.matchAll(/(?:^|\n)\s*\.turn\s*\{[^}]*\}/g)];
  assert.deepEqual(turnRules.map(([rule]) => cssRule(rule, ".turn").gap), ["8px", "12px", "8px", "4px"],
    "base and desktop spacing stay intact while the phone uses a compact gap");
});

test("desktop light keeps the same composer order as dark and eye-care while preserving light spacing", () => {
  for (const id of ["ovrwrap", "sidequeue", "composer"]) {
    assert.equal(shellPathTo(id).at(-2).id, "chat", id + " remains a direct child of the chat column");
  }
  assert.ok(html.indexOf('<details id="ovrwrap"') < html.indexOf('<div id="composer">'),
    "source and keyboard Tab order stay unchanged");
  const narrowCss = css.slice(css.indexOf("/* Keep narrow desktop"), phoneStart);
  for (const width of [390, 700, 701, 1024, 1148, 1280]) {
    const phone = width <= 700;
    for (const theme of ["light", "dark", "warm"]) {
    const lightDesktop = !phone && theme === "light";
    const rule = (selector) => ({ ...responsiveRule(selector, phone),
      ...(lightDesktop ? cssRule(desktopCss, ':root[data-theme="light"] ' + selector) : {}),
      ...(!phone && width <= 1100 ? cssRule(narrowCss, selector) : {}) });
    assert.equal(rule("#chat").display, "flex");
    assert.equal(rule("#chat")["flex-direction"], "column");
    assert.equal(rule("#ovrwrap").display, phone ? "block" : "grid",
      "override controls form a flex item at " + width + "px");
    assert.equal(rule("#ovrwrap").order, "1", theme + " override order at " + width + "px");
    const sourceOrder = ["ovrwrap", "sidequeue", "composer"];
    const visualOrder = [...sourceOrder].sort((a, b) => Number(rule("#" + a).order || 0) - Number(rule("#" + b).order || 0));
    assert.deepEqual(visualOrder, ["sidequeue", "composer", "ovrwrap"],
      "pending notes remain above the input at " + width + "px");
    if (phone) {
      assert.equal(rule("#composer").padding, "6px 8px");
      assert.equal(rule("#ovrwrap")["padding-bottom"], "env(safe-area-inset-bottom)",
        "the lower controls reserve the phone safe area");
    } else {
      assert.equal(rule("#composer").padding, lightDesktop ? "8px 24px 20px" : "10px 24px 8px");
      assert.equal(rule("#ovrwrap").padding, lightDesktop ? "10px 24px 4px" : "4px 24px 20px");
    }
  }
  }
});

test("proxy status shares the footer row and wraps without taking the mode button's space", () => {
  assert.equal(shellPathTo("proxybadge").at(-2).id, "ovrsummaryline");
  const activeRow = "#ovrsummaryline:has(> #proxybadge:not([hidden]))";
  const activeModel = "#ovrwrap:has(> #ovrsummaryline > #proxybadge:not([hidden])) #modelpickfield";
  const narrowCss = css.slice(css.indexOf("@media (min-width:701px) and (max-width:1100px)"), phoneStart);
  const badge = cssRule(baseCss, "#proxybadge:not([hidden])");
  assert.equal(badge.display, "flex");
  assert.equal(badge["align-items"], "baseline", "the dot stays by the first line when the label wraps");
  assert.equal(badge["min-inline-size"], "0");
  assert.equal(badge["white-space"], "normal");
  assert.equal(badge["overflow-wrap"], "anywhere");
  assert.equal(badge.color, "var(--acc-soft-2)");
  assert.equal(badge["font-size"], "12px");
  assert.equal(badge["font-weight"], "600");
  for (const property of ["border", "background", "text-overflow", "grid-row"]) {
    assert.equal(badge[property], undefined);
  }
  const dot = cssRule(baseCss, "#proxybadge::before");
  assert.equal(dot["inline-size"], "5px");
  assert.equal(dot["block-size"], "5px");
  assert.equal(dot["border-radius"], "50%");
  assert.equal(dot.background, "var(--acc)");
  const controls = cssRule(baseCss, "#ovrsummaryline #teamcontrols");
  assert.equal(controls.flex, "0 0 auto");
  assert.equal(controls["margin-left"], "auto");

  for (const width of [390, 701, 1024, 1100, 1101, 1440]) {
    const phone = width <= 700, narrow = !phone && width <= 1100;
    const responsive = phone ? phoneCss : desktopCss + (narrow ? narrowCss : "");
    const rule = (selector) => cssRule(responsive, selector);
    const row = rule("#ovrwrap > summary");
    assert.equal(row.display, "flex", `footer row at ${width}px`);
    assert.equal(rule(activeRow + " > #ovrsummary").display, phone ? "none" : undefined,
      `proxy replaces the phone settings text at ${width}px`);
    if (phone) {
      assert.equal(rule("#ovrsummary").display, undefined, "hiding the badge restores the summary");
      assert.equal(rule("#teamtrigger")["min-height"], "44px");
      const mode = rule(activeRow + " #teamtrigger");
      assert.equal(mode["padding-inline"], "8px");
      assert.equal(mode.gap, "4px");
    } else {
      assert.equal(row["grid-column"], narrow ? "3" : "2");
      assert.equal(rule(activeRow)["grid-column"], narrow ? "2 / -1" : undefined);
      assert.equal(rule("#modelpickfield")["grid-column"], narrow ? "1 / 3" : undefined);
      assert.equal(rule(activeModel)["grid-column"], narrow ? "1" : undefined);
      assert.equal(rule("#ovrwrap")["grid-template-columns"],
        narrow ? "repeat(3,minmax(0,1fr))" : "minmax(0,1fr) fit-content(40%)");
    }
    assert.equal(rule("#composer")["grid-template-areas"], '"image prompt send"');
    assert.equal(rule("#composer.side-note-ready")["grid-template-areas"], '"image prompt sidenote send"');
  }
});

test("phone chrome and card spacing stay compact with readable text and full touch targets", () => {
  assert.equal(cssRule(phoneCss, "header").padding, "4px 8px");
  assert.equal(cssRule(phoneCss, "header")["padding-top"], "calc(4px + env(safe-area-inset-top))");
  assert.equal(cssRule(phoneCss, "header")["flex-shrink"], "0");
  assert.equal(cssRule(phoneCss, "header").gap, "5px");
  assert.equal(cssRule(phoneCss, "header b")["font-size"], "18px");
  assert.equal(cssRule(phoneCss, "#info")["font-size"], "11px");
  assert.equal(responsiveRule("header button", true)["min-height"], "44px");
  assert.equal(cssRule(phoneCss, "#sessbar").padding, "4px 10px");
  assert.equal(cssRule(phoneCss, "#sessbar")["row-gap"], "2px");
  assert.equal(cssRule(phoneCss, "#sesstitle")["font-size"], "12px");
  assert.equal(cssRule(phoneCss, "#sesscwd")["font-size"], "11px");
  assert.equal(cssRule(phoneCss, "#sesscwd")["line-height"], "1.3");
  assert.equal(cssRule(phoneCss, "#sessmeta").display, "none");
  for (const selector of ["#sessrename", "#questionbtn"]) {
    const control = responsiveRule(selector, true);
    assert.equal(control.width, "44px");
    assert.equal(control["min-width"], "44px");
    assert.equal(control.height, "44px");
    assert.equal(control.padding, "0");
  }
  assert.deepEqual(cssRule(phoneCss, "#msgs"), { padding: "8px", gap: "6px", "scroll-padding-block": "8px" });
  assert.equal(cssRule(phoneCss, "#chat")["min-height"], "0");
  assert.equal(cssRule(phoneCss, ".turn").gap, "4px");
  assert.equal(cssRule(phoneCss, ".msg").padding, "6px 10px");
  assert.equal(cssRule(phoneCss, ".msg")["line-height"], "1.5");
  assert.equal(cssRule(phoneCss, ".msg")["border-radius"], "12px");
  assert.equal(cssRule(phoneCss, ".msg")["scroll-margin-block"], "8px");
  assert.deepEqual(cssRule(phoneCss, ".msg details summary"), { "min-height": "30px", padding: "6px 2px" });
  assert.deepEqual(cssRule(phoneCss, ".message-time"), { "font-size": "12px", "scroll-margin-block": "8px" });
  assert.equal(cssRule(phoneCss, ".msg.md .p").margin, "4px 0");
  assert.equal(cssRule(phoneCss, ".msg.md .h").margin, "8px 0 4px");
  assert.equal(cssRule(phoneCss, "#ovrwrap > summary").padding, "2px 10px");
  assert.equal(cssRule(phoneCss, "#composer").margin, "6px 8px");
  assert.equal(cssRule(phoneCss, "#composer").padding, "6px 8px");
  assert.equal(cssRule(phoneCss, "#ovrwrap")["padding-bottom"], "env(safe-area-inset-bottom)");
  assert.equal(cssRule(phoneCss, "#composer")["border-radius"], "16px");
});

for (const width of [390, 1280]) {
  for (const [backend, label] of [["traecli", "TraeCLI"], ["codex", "codex"]]) test(`${label} activity uses a native disclosure and retains focus as rows arrive at ${width}px`, async () => {
    const h = sessionFoldHarness(width), root = h.elements.msgs;
    vm.runInContext(between("const esc =", "\n"), h.context);
    const makeTurn = () => {
      const parent = h.document.createElement("div"), status = h.document.createElement("div");
      parent.className = "turn";
      root.appendChild(parent);
      parent.appendChild(status);
      return { parent, status };
    };
    const { parent, status } = makeTurn();
    const source = { proxy_input_message_id: 49 };
    const emit = (text) => h.context.appendCommandOutput(parent, status, text, null, source);
    const tag = "[" + backend + "] ";
    const line = tag + "command: Read";
    emit(line);

    const group = parent.querySelector(".traecli-activity-group");
    const details = group.querySelector("details"), summary = details.querySelector("summary");
    const items = details.querySelector(".traecli-activity-items");
    assert.equal(details.children[0], summary, "the native summary is the first child");
    assert.equal(details.open, false);
    assert.equal(summary.textContent, label + " activity · 1");
    assert.equal(responsiveRule(".traecli-activity-group > details > .traecli-activity-items", width <= 700).padding,
      width <= 700 ? "8px" : "16px");

    summary.focus();
    await h.activateSummary(details, width <= 700 ? 1 : 0);
    h.flushToggles();
    assert.equal(details.open, true);
    root.scrollTop = 137;
    emit(tag + "tool Search: <b>literal</b>");
    assert.equal(parent.querySelector(".traecli-activity-group"), group);
    assert.equal(details.open, true);
    assert.equal(h.document.activeElement, summary);
    assert.equal(root.scrollTop, 137);
    assert.equal(summary.textContent, label + " activity · 2");
    assert.equal(items.children[1].innerHTML, tag + "tool Search: &lt;b&gt;literal&lt;/b&gt;");

    const replay = makeTurn();
    h.context.appendCommandOutput(replay.parent, replay.status, line, null, source);
    const replayDetails = replay.parent.querySelector("details");
    assert.equal(replayDetails.dataset.foldKey, details.dataset.foldKey);
    assert.equal(replayDetails.open, true, "rebuilding the same run restores its expansion");
    await h.activateSummary(replayDetails, width <= 700 ? 1 : 0);
    h.flushToggles();
    assert.equal(replayDetails.open, false);
    const rebuilt = makeTurn();
    h.context.appendCommandOutput(rebuilt.parent, rebuilt.status, line, null, source);
    assert.equal(rebuilt.parent.querySelector("details").open, false, "the collapse is remembered on rebuild");
  });

  for (const [backend, label] of [["traecli", "TraeCLI"], ["codex", "codex"]]) test(`stored ${label} activity renders and restores its disclosure across reload at ${width}px`, async () => {
    const tag = "[" + backend + "] ", failure = tag + "Failed — command: sample";
    const messages = [
      { role: "assistant", message_id: 50, content: "saved reply",
        proxy_activity: [tag + "command started", tag + "tool Search: <b>literal</b>", failure] },
      { role: "user", message_id: 51, content: "follow-up", proxy_side_note_from: "user" },
      { role: "assistant", message_id: 52, content: "", proxy_activity: [tag + "command started"] },
    ];
    const mount = async (saved) => {
      const h = sessionFoldHarness(width, saved);
      vm.runInContext(between("const esc =", "\n"), h.context);
      await h.context.loadHistory({ messages, histTotal: 3, showAll: true });
      const groups = h.elements.msgs.querySelectorAll(".traecli-activity-group");
      assert.deepEqual(groups.map((group) => group.parentNode._historyAssistant.messageId), [50, 52]);
      assert.deepEqual(groups.map((group) => group.querySelector("summary").textContent),
        [label + " activity · 3 · 1 failed", label + " activity · 1"]);
      const first = groups[0].querySelector("details"), second = groups[1].querySelector("details");
      assert.equal(groups[0].querySelector(".traecli-activity-items").children[1].innerHTML,
        tag + "tool Search: &lt;b&gt;literal&lt;/b&gt;");
      assert.equal(groups[0].parentNode.querySelectorAll(".live-command-output").length, 3);
      assert.equal(h.elements.msgs.querySelectorAll(".md").filter((node) => node.classList.contains("asst")).length,
        1, "activity-only reply has no empty bubble");
      return { h, first, second };
    };
    const active = await mount();
    assert.equal(active.first.open, false);
    await active.h.activateSummary(active.first, width <= 700 ? 1 : 0);
    active.h.flushToggles();
    assert.equal(active.first.open, true);
    assert.equal(active.first.querySelector(".err").innerHTML, failure);
    const reloaded = await mount(active.h.stored.get("serve.foldopen"));
    assert.equal(reloaded.first.open, true);
    assert.equal(reloaded.second.open, false);
    await reloaded.h.activateSummary(reloaded.first);
    reloaded.h.flushToggles();
    assert.equal((await mount(reloaded.h.stored.get("serve.foldopen"))).first.open, false);
  });

  test(`merged Codex history activity restores an open legacy group at ${width}px`, async () => {
    const steps = ["[codex] command: sample", "[codex] Failed — command: sample", "[codex] command: retry"];
    const messages = [{ role: "assistant", message_id: 50, content: "saved reply", proxy_activity: steps }];
    const legacyKey = 'traecli-activity:["https://serve.test","open-session",50,2]';
    const mergedKey = 'traecli-activity:["https://serve.test","open-session",50,0]';
    const mount = async (saved) => {
      const h = sessionFoldHarness(width, saved);
      await h.context.loadHistory({ messages, histTotal: 1, showAll: true });
      const groups = h.elements.msgs.querySelectorAll(".traecli-activity-group");
      assert.equal(groups.length, 1);
      const details = groups[0].querySelector("details");
      assert.equal(details.querySelector("summary").textContent, "codex activity · 3 · 1 failed");
      assert.deepEqual(details.querySelectorAll(".live-command-output").map((row) => row.textContent), steps);
      return { h, details };
    };

    const { h, details } = await mount(JSON.stringify([legacyKey]));
    assert.equal(details.open, true, "the old second group's preference opens the merged group");
    assert.deepEqual(JSON.parse(h.stored.get("serve.foldopen")), [mergedKey]);
    h.flushToggles();
    await h.activateSummary(details, width <= 700 ? 1 : 0);
    h.flushToggles();
    assert.equal((await mount(h.stored.get("serve.foldopen"))).details.open, false);
  });

  test(`proxy offsets split history at visible prose and restore each fold at ${width}px`, async () => {
    const first = "  🧭 first", second = "\n\n🚀 second", last = "\n\nLast";
    const preview = "[codex] tool read";
    const steps = [preview, "[codex] Failed — tool read", preview];
    const message = { role: "assistant", message_id: 50, content: first + second + last, proxy_activity: steps };
    const offsets = [first.length, first.length, first.length + second.length];
    const mount = async (proxy_activity_offsets, saved) => {
      const h = sessionFoldHarness(width, saved);
      await h.context.loadHistory({ messages: [{ ...message, proxy_activity_offsets }], histTotal: 1, showAll: true });
      const row = h.elements.msgs.children.find((node) => node._historyAssistant?.messageId === 50);
      const folds = row.querySelectorAll(".traecli-activity-group").map((group) => group.querySelector("details"));
      return { h, row, folds };
    };
    const { h, row, folds } = await mount(offsets);
    assert.deepEqual(row.children.map((node) => node.querySelector("summary")?.textContent ?? node.textContent.trim()),
      ["🧭 first", "codex activity · 2 · 1 failed", "🚀 second", "codex activity · 1", "Last"]);
    assert.deepEqual(folds.map((fold) => JSON.parse(fold.dataset.foldKey.slice("traecli-activity:".length)).at(-1)), [0, 2]);
    await h.activateSummary(folds[1], width <= 700 ? 1 : 0);
    h.flushToggles();
    const reopened = await mount(offsets, h.stored.get("serve.foldopen"));
    assert.deepEqual(reopened.folds.map((fold) => !!fold.open), [false, true]);

    const invalid = await mount([3, first.length, offsets[2]]);
    assert.equal(invalid.folds.length, 1, "a position inside the emoji uses the legacy layout");
    assert.equal(invalid.row.children[0].querySelector("summary").textContent, "codex activity · 3 · 1 failed");
    assert.match(invalid.row.children[1].textContent, /🧭 first[\s\S]*🚀 second/);
  });

  for (const stored of [false, true]) test(`completed execution groups collapse only on blank double clicks (${stored ? "history" : "live"}) at ${width}px`, async () => {
    const h = sessionFoldHarness(width), parent = h.document.createElement("div");
    parent.className = "turn"; h.elements.msgs.appendChild(parent);
    const first = h.context.addFold("read_file", "selectable output", parent, "blank:first");
    const second = h.context.addFold("thinking", "reasoning", parent, "blank:second");
    first.box.dataset.executionState = first.box._executionState = second.box.dataset.executionState = second.box._executionState = "completed";
    h.context.addFold("current execution", "running", parent, "blank:current");
    const groups = h.context.executionGroupsFor(parent, stored);
    groups.sync();
    const box = parent.querySelector(".execution-group"), details = box.querySelector("details");
    const items = box.querySelector(".execution-items"), inner = first.box.querySelector("details");
    const key = details.dataset.foldKey;
    const rememberedOpen = () => vm.runInContext(stored ? "foldOpenState" : "foldOpenByKey", h.context).get(key) === true;
    const button = h.document.createElement("button"), text = h.document.createElement("span");
    text.textContent = "copy this text"; first.body.appendChild(text); first.body.appendChild(button);
    let activations = 0;
    button.ondblclick = () => { activations++; };
    await h.activateSummary(inner); h.flushToggles();
    await h.activateSummary(details); h.flushToggles();
    assert.equal(rememberedOpen(), true);
    for (const target of [box, details, items]) {
      h.dispatch(target, "click");
      assert.equal(details.open, true, "single clicks in blank space do not collapse the group");
    }
    for (const target of [details.querySelector("summary"), first.box, inner, inner.querySelector("summary"), first.body, text, button]) {
      const { event } = h.dispatch(target, "dblclick", { detail: 2 });
      assert.equal(details.open, true, "nested cards and summaries do not invoke the outer shortcut");
      assert.equal(event.prevented, false, "text selection and control defaults remain available");
    }
    assert.equal(activations, 1, "an inner control still receives its double click");
    for (const target of [items, details, box]) {
      const { event } = h.dispatch(target, "dblclick", { detail: 2 });
      assert.equal(details.open, false, "double clicking outer padding or a gap closes only this group");
      assert.equal(event.prevented, true);
      assert.equal(event.stopped, true);
      assert.equal(inner.open, true, "closing the outer group retains the inner disclosure");
      h.flushToggles();
      assert.equal(rememberedOpen(), false, "the existing fold cache remembers the collapse");
      // Restoring takes cards out of the group; close the inner disclosure so
      // the existing expanded-card safeguard allows it to be grouped again.
      await h.activateSummary(inner); h.flushToggles();
      groups.restore(); groups.sync(); h.flushToggles();
      assert.equal(parent.querySelector(".execution-group"), box, "regrouping reuses the original group");
      assert.equal(details.open, false, "regrouping does not reopen a collapsed group");
      assert.equal(first.box.parentNode, items);
      await h.activateSummary(inner); h.flushToggles();
      await h.activateSummary(details); h.flushToggles();
    }
    await h.activateSummary(details); h.flushToggles();
    const { event } = h.dispatch(box, "dblclick", { detail: 2 });
    assert.equal(details.open, false, "double clicking a closed group never reopens it");
    assert.equal(event.prevented, false);
  });

  test(`completed execution groups keep current execution outside and retain both disclosures at ${width}px`, async () => {
    const h = sessionFoldHarness(width), root = h.elements.msgs;
    vm.runInContext(between("function createLiveActivity(", "// The three override picks"), h.context);
    const box = h.document.createElement("div"); box.className = "turn"; root.appendChild(box);
    const pending = h.document.createElement("div"); pending.className = "msg asst pending";
    pending.textContent = "Processing…"; box.appendChild(pending);
    const activity = h.context.createLiveActivity(box, pending);
    const first = h.context.createThinkingFold(box, pending);
    first.body.textContent = "first reasoning";
    const inner = first.box.querySelector("details");
    h.context.completeExecution(first, box);
    assert.equal(first.box.parentNode, box, "the latest completed item stays visible until another execution appears");
    assert.equal(box.querySelector(".execution-group"), null);
    activity.tool({ id: "run", name: "execute_command", phase: "started" });
    const outerBox = box.querySelector(".execution-group"), outer = outerBox.querySelector("details");
    assert.equal(outer.open, false, "completed records default closed on both layouts");
    assert.equal(inner.open, false);
    assert.equal(first.box.parentNode, outerBox.querySelector(".execution-items"));
    await h.activateSummary(inner); h.flushToggles();
    assert.equal(inner.open, true);
    h.context.executionGroupsFor(box).sync();
    assert.equal(inner.open, true, "merging leaves an expanded inner disclosure open");
    assert.equal(first.box.parentNode, outerBox.querySelector(".execution-items"), "an expanded record inside a group stays there");
    await h.activateSummary(outer); h.flushToggles(); assert.equal(outer.open, true);
    await h.activateSummary(outer); h.flushToggles(); assert.equal(outer.open, false);

    const activeTool = box.children.find((child) => child.classList.contains("tool-activity"));
    assert.ok(activeTool, "a started tool must be a direct, visible sibling of the completed group");
    assert.equal(activeTool.dataset.running, "true");
    assert.equal(activeTool.dataset.executionState, "running");
    assert.equal(pending.parentNode, box);
    assert.equal(box.classList.contains("execution-empty"), false);
    activity.tool({ id: "run", name: "execute_command", phase: "finished", ok: true, output: "done" });
    assert.equal(activeTool.parentNode, box, "finishing does not hide the latest progress");
    assert.equal(outer.open, false);
    activity.tool({ id: "next", name: "read_file", phase: "started" });
    assert.equal(activeTool.parentNode, outerBox.querySelector(".execution-items"), "a third item merges previous progress with the old group");
    assert.equal(outerBox.querySelector(".execution-items").children.length, 2);
    activity.tool({ id: "run", name: "execute_command", phase: "started" });
    assert.equal(activeTool.parentNode, box, "reactivation extracts the same node from the closed group");
    assert.equal(activeTool.dataset.running, "true");

    const second = h.context.createThinkingFold(box, pending);
    second.body.textContent = "current reasoning";
    h.context.executionGroupsFor(box).sync();
    assert.equal(second.box.parentNode, box, "current reasoning remains outside old execution");
    assert.equal(second.box.dataset.executionState, "running");
    assert.equal(second.body.textContent, "current reasoning");
    assert.equal(pending.parentNode, box);
    assert.equal(outerBox.querySelector(".execution-items").children.length, 1);
    const body = outerBox.querySelector(".execution-items");
    let moves = 0;
    const append = body.appendChild.bind(body), insert = box.insertBefore.bind(box);
    body.appendChild = (...args) => { moves++; return append(...args); };
    box.insertBefore = (...args) => { moves++; return insert(...args); };
    root.scrollTop = 75;
    h.context.executionGroupsFor(box).sync();
    h.context.executionGroupsFor(box).sync();
    assert.equal(moves, 0, "unchanged progress does not detach or remount completed records");
    assert.equal(root.scrollTop, 75, "unchanged progress does not move the reading position");
    activity.finish("interrupted");
    assert.equal(activeTool.parentNode, outerBox.querySelector(".execution-items"), "an interrupted tool joins the completed run once newer progress exists");
    assert.equal(second.box.parentNode, box, "the latest interrupted reasoning stays visible rather than becoming hidden success");
    activity.tool({ id: "after-interrupt", name: "read_file", phase: "started" });
    assert.equal(activeTool.parentNode, outerBox.querySelector(".execution-items"), "newer work advances an interrupted tool into the completed run");
  });

  // Layout chrome carries no transcript record of its own. Treating it as a
  // separator left two "Completed execution" groups mounted side by side until
  // the next full rebuild replaced the tree.
  for (const shape of ["wrapper", "status", "prose", "side-note"]) test(`a ${shape} between completed tools groups per transcript content at ${width}px`, async () => {
    const h = sessionFoldHarness(width), parent = h.document.createElement("div");
    parent.className = "turn"; h.elements.msgs.appendChild(parent);
    const first = h.context.addFold("read_file", "first output", parent, "separator:first");
    const between = h.document.createElement("div");
    between.className = shape === "wrapper" ? "render-marker"
      : shape === "status" ? "status-row"
      : shape === "prose" ? "msg asst"
      : "msg side-note";
    between.textContent = shape === "wrapper" ? "" : "between";
    parent.appendChild(between);
    const second = h.context.addFold("read_file", "second output", parent, "separator:second");
    const current = h.context.addFold("current execution", "running", parent, "separator:current");
    for (const fold of [first, second]) fold.box.dataset.executionState = fold.box._executionState = "completed";
    h.context.executionGroupsFor(parent).sync();
    const groups = parent.querySelectorAll(".execution-group");
    // Chrome renders nothing between the records, so the run stays one group;
    // a rendered record is a real separator and keeps its own group.
    const chrome = shape === "wrapper" || shape === "status";
    assert.equal(groups.length, chrome ? 1 : 2, `${shape} separator`);
    assert.equal(groups[0].querySelector(".execution-items").children.length, chrome ? 2 : 1);
    assert.equal(between.parentNode, parent, "the separator keeps its place in the transcript");
    assert.equal(current.box.parentNode, parent, "the latest execution stays outside the group");
  });

  test(`stored task_wait rows merge into one completed group at ${width}px`, async () => {
    const h = sessionFoldHarness(width), parent = h.document.createElement("div");
    h.elements.msgs.appendChild(parent);
    const report = (id, output) => ({ schema: "ai.task-report", version: 1, operation: "task_wait", snapshot: false,
      tasks: [{ task_id: id, agent: "build", status: "running", active: true, output }] });
    const rows = [
      { role: "assistant", content: "", reasoning_content: "first wait", tool_calls: [{ id: "c1", type: "function", function: { name: "task_wait", arguments: "{}" } }] },
      { role: "tool", content: "wait one", task_report: report("t1", "one") },
      { role: "assistant", content: "", reasoning_content: "second wait", tool_calls: [{ id: "c2", type: "function", function: { name: "task_wait", arguments: "{}" } }] },
      { role: "tool", content: "wait two", task_report: report("t2", "two") },
      { role: "assistant", content: "Final answer" },
    ];
    for (const row of h.context.historyRowsOf(rows, rows.length, true).rows) h.context.renderHistoryRow(row, parent);
    h.context.executionGroupsFor(parent, true).sync();
    assert.deepEqual(parent.querySelectorAll(".execution-group").map((group) => group.querySelector("summary").textContent),
      ["Completed execution · 5"], "consecutive stored task records share one group");
    assert.equal(parent.querySelectorAll(".turn-rate").length, 0);
  });

  test(`stored records keep their place when a live row arrives at ${width}px`, () => {
    const h = sessionFoldHarness(width), parent = h.document.createElement("div");
    h.elements.msgs.appendChild(parent);
    const call = (id, name) => ({ role: "assistant", content: "",
      tool_calls: [{ id, type: "function", function: { name, arguments: "{}" } }] });
    const rows = [
      call("c1", "read_file"), { role: "tool", content: "one" },
      call("c2", "execute_command"), { role: "tool", content: "two" },
      call("c3", "task_wait"), { role: "tool", content: "three" },
      { role: "assistant", content: "Older answer" },
    ];
    for (const row of h.context.historyRowsOf(rows, rows.length, true).rows) h.context.renderHistoryRow(row, parent);
    const groups = h.context.executionGroupsFor(parent, true);
    groups.sync();
    const group = parent.querySelectorAll(".execution-group")[0];
    const items = group.querySelectorAll(".execution-items")[0];
    const order = Array.from(items.children).map((node) => node.textContent.trim().slice(0, 16));
    const live = h.document.createElement("div");
    live.className = "turn";
    live.dataset.canonicalKey = "live";
    const pending = h.document.createElement("div");
    pending.className = "msg asst pending";
    pending.textContent = "Processing…";
    live.appendChild(pending);
    parent.appendChild(live);
    groups.sync();
    // Re-inserting the old members must not fall back to "append at the end":
    // that moved the earliest record below newer rows and dragged the group with it.
    assert.equal(parent.lastElementChild, live, "a new live row stays last");
    assert.deepEqual(Array.from(items.children).map((node) => node.textContent.trim().slice(0, 16)), order,
      "merged records keep their order");
    assert.equal(parent.querySelectorAll(".execution-group")[0], group, "the group keeps its place");
  });

  test(`expanded progress keeps its place until the reader collapses it at ${width}px`, async () => {
    const h = sessionFoldHarness(width), root = h.elements.msgs;
    vm.runInContext(between("function createLiveActivity(", "// The three override picks"), h.context);
    const box = h.document.createElement("div"); box.className = "turn"; root.appendChild(box);
    const pending = h.document.createElement("div"); pending.className = "msg asst pending";
    pending.textContent = "Processing…"; box.appendChild(pending);
    const activity = h.context.createLiveActivity(box, pending);
    const first = h.context.createThinkingFold(box, pending);
    first.body.textContent = "watching";
    h.context.completeExecution(first, box);
    const inner = first.box.querySelector("details");
    await h.activateSummary(inner); h.flushToggles();
    assert.equal(inner.open, true);
    activity.tool({ id: "run", name: "execute_command", phase: "started" });
    assert.equal(first.box.parentNode, box, "an expanded record is not absorbed by the next execution");
    assert.equal(box.querySelector(".execution-group"), null);
    await h.activateSummary(inner); h.flushToggles();
    const outerBox = box.querySelector(".execution-group");
    assert.ok(outerBox, "closing the record lets the deferred merge run");
    assert.equal(first.box.parentNode, outerBox.querySelector(".execution-items"));
  });

  test(`an expanded subagent card is not re-anchored by later progress at ${width}px`, async () => {
    const h = sessionFoldHarness(width), root = h.elements.msgs;
    Object.defineProperty(h.document, "hidden", { value: true, configurable: true });
    h.document.addEventListener = () => {};
    h.context.window.addEventListener = () => {};
    h.context.MutationObserver = class { observe() {} disconnect() {} };
    vm.runInContext(between("const subagentClocks = new WeakMap();", "// The three override picks"), h.context);
    const box = h.document.createElement("div"); box.className = "turn"; root.appendChild(box);
    const pending = h.document.createElement("div"); pending.className = "msg asst pending";
    pending.textContent = "Processing…"; box.appendChild(pending);
    const activity = h.context.createLiveActivity(box, pending);
    const report = { schema: "ai.task-report", version: 1, tasks: [{ task_id: "worker", status: "running", active: true, agent: "build", elapsed_ms: 4000 }] };
    activity.tool({ id: "spawn", name: "task_spawn", phase: "started", task_report: report });
    const card = box.children.find((child) => child.dataset?.subagents === "true"), details = card.querySelector("details");
    assert.equal(details.open, true, "a running report opens the card");
    const index = () => box.children.indexOf(card), before = index();
    activity.tool({ id: "wait", name: "task_wait", phase: "started", task_report: report });
    assert.equal(index(), before, "a later task row does not move an open subagent card");
    await h.activateSummary(details); h.flushToggles();
    assert.equal(details.open, false);
    activity.tool({ id: "wait2", name: "task_wait", phase: "started", task_report: report });
    assert.ok(index() > before, "a collapsed card follows the newest task row again");
  });

  test(`execution merges compensate the reading anchor and ignore detached turns at ${width}px`, () => {
    const h = sessionFoldHarness(width), root = h.elements.msgs;
    const createElement = h.document.createElement;
    h.document.createElement = (tag) => {
      const node = createElement(tag);
      node.getBoundingClientRect = () => node.classList.contains("execution-group")
        ? { top: -30, bottom: 10 } : { top: 20, bottom: 60 };
      return node;
    };
    root.getBoundingClientRect = () => ({ top: 0, bottom: 300 });
    h.context.shouldFollowOutput = () => false;
    const box = h.document.createElement("div"); box.className = "turn"; root.appendChild(box);
    const first = h.context.createThinkingFold(box);
    h.context.completeExecution(first, box);
    root.scrollTop = 100;
    const second = h.context.createThinkingFold(box);
    assert.equal(root.scrollTop, 50, "a 50px upward anchor shift is compensated in the same mutation");
    h.context.completeExecution(second, box);
    h.context.shouldFollowOutput = () => true;
    const frames = [];
    h.context.followOutput = (follow, target) => { if (follow) frames.push(() => { target.scrollTop = target.scrollHeight; }); };
    root.scrollHeight = 1234;
    const third = h.context.createThinkingFold(box);
    assert.equal(root.scrollTop, 50, "a merge does not move the reader before the cancellable follow frame");
    frames.shift()();
    assert.equal(root.scrollTop, 1234, "the follow frame retains the live edge");
    box.remove();
    root.scrollTop = 77;
    h.context.completeExecution(third, box);
    h.context.createThinkingFold(box);
    assert.equal(root.scrollTop, 77, "background updates cannot scroll the mounted session");
    assert.equal(frames.length, 0, "detached updates cannot queue a follow for the mounted session");
  });

  test(`history execution groups preserve boundaries and settle retained task rows at ${width}px`, async () => {
    const h = sessionFoldHarness(width), root = h.elements.msgs;
    let messages = [
      { role: "user", content: "request" },
      { role: "assistant", content: "", reasoning_content: "old reasoning" },
      { role: "tool", content: "old tool output" },
      { role: "assistant", content: "Visible answer" },
      { role: "tool", content: "active task", task_report: {
        schema: "ai.task-report", version: 1, operation: "task_wait", snapshot: false,
        tasks: [{ task_id: "active", agent: "build", status: "running", active: true, output: "still running" }],
      } },
    ];
    const fetch = h.context.fetch;
    h.context.fetch = async (url, options) => new URL(url).pathname.endsWith("/history")
      ? response(plain(messages), 200, { "x-history-total": String(messages.length) }) : fetch(url, options);
    await h.context.loadHistory();
    const outer = root.querySelector(".execution-group"), detail = outer.querySelector("details");
    const records = outer.querySelector(".execution-items").children.slice();
    assert.equal(detail.open, false);
    assert.equal(records.length, 2, "only contiguous old reasoning and tool rows share an outer group");
    const active = root.children.find((node) => node.dataset.canonicalIndex === "4");
    const progress = active.children.find((node) => node.dataset.subagents === "true");
    const task = progress.querySelector(".task-output-body");
    const taskGroup = active.querySelector(".execution-group"), taskItems = taskGroup.querySelector(".execution-items");
    assert.ok(task);
    assert.equal(active.parentNode, root);
    assert.equal(progress.parentNode, active, "active subagent progress stays directly visible");
    assert.equal(progress.dataset.taskBusy, "true");
    assert.equal(taskItems.children.length, 1, "the returned tool folds independently of its active report");
    assert.equal(taskItems.children[0].dataset.taskRawTool, "true");
    assert.equal(taskItems.children[0].querySelector(".prog").textContent, "active task");
    assert.equal(root.children.find((node) => node.dataset.canonicalIndex === "0").textContent.includes("request"), true);
    assert.equal(root.children.find((node) => node.dataset.canonicalIndex === "3").textContent.includes("Visible answer"), true);
    await h.activateSummary(detail); h.flushToggles(); assert.equal(detail.open, true);
    messages = [...messages, { role: "assistant", content: "Final answer" }];
    await h.context.loadHistory();
    assert.equal(root.querySelector(".execution-group"), outer, "unchanged rows keep the original outer node");
    assert.equal(detail.open, true, "an explicit expansion survives an incremental history load");
    assert.deepEqual(outer.querySelector(".execution-items").children, records);
    assert.equal(progress.querySelector(".task-output-body"), task, "settlement never remounts the retained attachment node");
    assert.equal(progress.parentNode, taskItems, "the final answer folds the same progress panel into the existing group");
    assert.equal(taskGroup.querySelector("details").open, false);
    assert.ok(root.textContent.includes("Final answer"));
    let removals = 0;
    const remove = outer.remove.bind(outer);
    const present = new Set();
    const collect = (owner) => {
      for (const node of owner.children) {
        if (node.dataset.canonicalKey !== undefined) present.add(node.dataset.canonicalKey);
        collect(node);
      }
    };
    collect(root);
    assert.equal(vm.runInContext("historyKeys", h.context).every((key) => present.has(key)), true,
      "nested groups retain every canonical row identity");
    outer.remove = () => { removals++; remove(); };
    await h.context.loadHistory();
    assert.equal(removals, 0, "an unchanged history refresh never dismantles the outer disclosure");
    assert.equal(root.querySelector(".execution-group"), outer);
    assert.equal(detail.open, true);
  });
}

for (const width of [390, 1280]) test(`execution merge regression: closing a stored card merges it immediately at ${width}px`, async () => {
  const h = sessionFoldHarness(width), c = h.context, root = h.elements.msgs;
  const messages = [
    { role: "user", content: "Request\n\nSecond line" },
    { role: "tool", content: " \nFirst output\n " },
    { role: "tool", content: "Second output" },
    { role: "assistant", content: "Answer" },
  ];
  for (const row of c.historyRowsOf(messages, messages.length, true).rows) c.renderHistoryRow(row, root);
  const original = Array.from(root.children), first = original[1], details = first.querySelector("details");
  await h.activateSummary(details); h.flushToggles();
  const groups = c.executionGroupsFor(root, true);
  groups.sync();
  assert.equal(first.parentNode, root, "an independently expanded stored card stays outside");
  assert.equal(root.querySelector(".execution-group").querySelector("summary").textContent, "Completed execution · 1");
  const content = first.querySelector(".prog").textContent;
  await h.activateSummary(details); h.flushToggles();
  const group = root.querySelector(".execution-group");
  assert.equal(group.querySelector("summary").textContent, "Completed execution · 2");
  assert.deepEqual(group.querySelector(".execution-items").children, original.slice(1, 3), "merge keeps original cards in canonical order");
  assert.equal(details.open, false);
  assert.equal(first.querySelector(".prog").textContent, content, "collapse retains the rendered output");
  assert.equal(original[0].parentNode, root, "the user remains a turn boundary");
  assert.equal(original[3].parentNode, root, "the assistant body remains a boundary");
  groups.restore();
  assert.deepEqual(root.children, original, "restore retains all original row identities and positions");
});

test("recovered seam restore keeps borrowed cards eligible for the next sync", () => {
  const h = sessionFoldHarness(1280), root = h.elements.msgs;
  const completedCard = (parent, key) => {
    const fold = h.context.addFold("read_file", key + " output", parent, key);
    fold.box.dataset.executionState = fold.box._executionState = "completed";
    fold.box.dataset.running = fold.box._executionRunning = "false";
    return fold.box;
  };
  // Two history cards followed by a recovered turn whose two older cards may
  // continue the stored group; the newest card stays outside by the latest rule.
  const h1 = completedCard(root, "seam:h1"), h2 = completedCard(root, "seam:h2");
  const recovered = h.document.createElement("div");
  recovered.className = "turn recovered";
  root.appendChild(recovered);
  const r1 = completedCard(recovered, "seam:r1"), r2 = completedCard(recovered, "seam:r2"), r3 = completedCard(recovered, "seam:r3");
  h.context.executionGroupsFor(root, true).sync();
  const recoveredGroups = h.context.executionGroupsFor(recovered);
  recoveredGroups.restore();
  recoveredGroups.sync();
  const headers = () => root.querySelectorAll(".execution-group").map((group) => group.querySelector("summary").textContent);
  assert.deepEqual(headers(), ["Completed execution · 4"]);
  assert.deepEqual(Array.from(root.querySelector(".execution-items").children), [h1, h2, r1, r2]);
  // Re-attaching a recovered view restores its borrowed cards, then syncs again.
  // A borrowed flag left set makes visit() skip those cards, collapsing the
  // group and stranding them outside it.
  h.context.executionGroupsFor(root, true).sync();
  recoveredGroups.restore();
  recoveredGroups.sync();
  assert.deepEqual(headers(), ["Completed execution · 4"], "the group neither collapses nor duplicates");
  assert.deepEqual(Array.from(root.querySelector(".execution-items").children), [h1, h2, r1, r2]);
  assert.equal(r3.parentNode, recovered, "the newest card stays outside the continued group");
  assert.equal(recovered.querySelector(".execution-group"), null, "no stranded replacement group remains");
});

for (const width of [701, 1280]) test("execution merge regression: repeated historical reasoning keeps separate turn groups at " + width + "px", async () => {
  const h = sessionFoldHarness(width), root = h.elements.msgs;
  const messages = [1, 2].flatMap((turn) => [
    { role: "user", content: "Request " + turn },
    { role: "assistant", content: "", reasoning_content: "Identical reasoning", tool_calls: [
      { id: "read-" + turn, function: { name: "read_file", arguments: "{}" } },
    ] },
    { role: "tool", tool_call_id: "read-" + turn, content: "Output " + turn },
    { role: "assistant", content: "Answer " + turn },
  ]);
  const fetch = h.context.fetch;
  h.context.fetch = async (url, options) => new URL(url).pathname.endsWith("/history")
    ? response(plain(messages), 200, { "x-history-total": String(messages.length) }) : fetch(url, options);
  await h.context.loadHistory();
  // Before the fix, sync's key map retains only the later identical reasoning
  // group; another history paint moves both turns into it and leaves an empty fold.
  messages.push({ role: "user", content: "Next request" });
  await h.context.loadHistory();
  const groups = root.querySelectorAll(".execution-group");
  assert.deepEqual(groups.map((group) => group.querySelector(".execution-items").children.length), [2, 2],
    "each turn keeps its own two original cards without an empty bubble");
  assert.deepEqual(groups.map((group) => group.querySelector("summary").textContent),
    ["Completed execution · 2", "Completed execution · 2"]);
  groups.forEach((group, index) => {
    assert.ok(group.textContent.includes("Output " + (index + 1)));
    assert.ok(!group.textContent.includes("Output " + (2 - index)));
  });
  const thinkingKeys = groups.map((group) => group.querySelector(".execution-items").children[0]
    .querySelector("details").dataset.foldKey);
  assert.notEqual(thinkingKeys[0], thinkingKeys[1]);
  const rows = h.context.historyRowsOf(messages, messages.length, true).rows;
  const tail = h.context.historyRowsOf(messages.slice(4), messages.length, true).rows;
  assert.equal(rows[5].historyIndex, tail[1].historyIndex, "paging preserves the canonical row index");
  const tailParent = h.document.createElement("div");
  h.context.renderHistoryRow(tail[1], tailParent);
  assert.equal(tailParent.querySelector("details").dataset.foldKey, thinkingKeys[1],
    "the same canonical message keeps its fold identity in a smaller history window");
  const original = groups.slice();
  await h.context.loadHistory();
  assert.deepEqual(root.querySelectorAll(".execution-group"), original, "an unchanged paint keeps the original fold nodes");
});

function sessionScrollHarness(width, withTasks, globalPointerEvents = false) {
  const h = sessionFoldHarness(width), root = h.elements.msgs;
  const frames = new Map(), growth = new Map(), historyGates = new Map();
  const resizeObservers = [], mutationObservers = [], positionSaves = [], lifecycleListeners = new Map();
  let nextFrame = 1, top = 0, scrollQueued = false;
  const listenLifecycle = (type, listener) => {
    const listeners = lifecycleListeners.get(type) || [];
    listeners.push(listener);
    lifecycleListeners.set(type, listeners);
  };
  h.document.hidden = false;
  h.document.addEventListener = listenLifecycle;
  h.context.window.addEventListener = listenLifecycle;
  // Both real transcript scroll listeners run; addEventListener does not replace
  // the direction listener when wire() installs position persistence.
  const addListener = root.addEventListener;
  root.addEventListener = (type, listener) => {
    const previous = root["on" + type];
    addListener(type, (event) => {
      const results = [previous?.(event), listener(event)];
      if (results.some((result) => result?.then)) return Promise.all(results);
    });
  };
  const setTimeout = h.context.setTimeout;
  h.context.setTimeout = (fn, ms) => {
    if (ms === 200) positionSaves.push(fn);
    return setTimeout(fn, ms);
  };
  h.elements.jumpbottom = h.document.createElement("button");
  h.context.requestAnimationFrame = (fn) => {
    const id = nextFrame++;
    frames.set(id, fn);
    return id;
  };
  h.context.cancelAnimationFrame = (id) => frames.delete(id);
  h.context.window.requestAnimationFrame = h.context.requestAnimationFrame;
  const heightOf = (node) => {
    if (node.classList.contains("task-output") && !node.parentNode.querySelector("details").open) return 0;
    if (width >= 701 && node.dataset.taskCurrent === "false" && node.parentNode?.parentNode?.dataset.subagents === "true") return 0;
    let height;
    if (node.tagName === "details") height = heightOf(node.children[0]) +
      (node.open ? node.children.slice(1).reduce((sum, child) => sum + heightOf(child), 0) : 0);
    else if (node.children.length) height = node.children.reduce((sum, child) => sum + heightOf(child), 0) + 12;
    else height = Math.max(24, Math.ceil(node.textContent.length / Math.max(20, Math.floor(width / 12))) * 20);
    return height + (growth.get(node) || 0);
  };
  h.context.ResizeObserver = class {
    constructor(callback) { this.callback = callback; this.targets = new Map(); resizeObservers.push(this); }
    observe(target) { if (!this.targets.has(target)) this.targets.set(target, null); }
    unobserve(target) { this.targets.delete(target); }
    disconnect() { this.targets.clear(); }
  };
  h.context.MutationObserver = class {
    constructor(callback) { this.callback = callback; mutationObservers.push(this); }
    observe(target) { assert.equal(target, root); this.children = root.children.slice(); }
    disconnect() { this.children = null; }
  };
  root.clientHeight = 240;
  root.offsetWidth = width;
  root.clientWidth = width - 16;
  root.clientLeft = 0;
  root.getBoundingClientRect = () => ({ left: 0, right: width });
  const pointerListeners = new Map();
  if (globalPointerEvents) h.context.window.addEventListener = (type, listener) => {
    listenLifecycle(type, listener);
    const listeners = pointerListeners.get(type) || [];
    listeners.push(listener);
    pointerListeners.set(type, listeners);
  };
  Object.defineProperty(root, "scrollHeight", {
    get: () => Math.max(root.clientHeight, 40 + root.children.reduce((sum, child) => sum + heightOf(child), 0)),
  });
  Object.defineProperty(root, "scrollTop", {
    get: () => top,
    set(value) {
      const next = Math.max(0, Math.min(Number(value), root.scrollHeight - root.clientHeight));
      if (top !== next) { top = next; scrollQueued = true; }
    },
  });
  const content = Object.getOwnPropertyDescriptor(root, "textContent");
  Object.defineProperty(root, "textContent", {
    get: content.get,
    set(value) {
      content.set(value);
      growth.clear();
      // Clearing a transcript clamps its old offset and queues a scroll event.
      root.scrollTop = top;
    },
  });
  vm.runInContext(between("const PHONE_LAYOUT_QUERY", "// The desktop composer"), h.context);
  // Jump-button drawing is synchronous here; only transcript-follow callbacks
  // use the frame queue. Persistence still uses the real wire() registration.
  h.context.scheduleJumpButtonUpdate = () => h.context.updateJumpButton();
  vm.runInContext(between("async function loadOlderHistory()", "// Historical user inputs"), h.context);
  vm.runInContext(between('$("msgs").addEventListener("scroll", () => {\n    scheduleJumpButtonUpdate();',
    'window.addEventListener("pagehide"'), h.context);
  h.context.wireTranscriptFollowResume();
  const histories = new Map(["open-session", "target-session"].map((id, sessionIndex) => {
    const messages = [];
    for (let i = 0; i < 8 + sessionIndex * 3; i++) {
      messages.push({ role: "user", content: id + " prompt " + i });
      messages.push({ role: "assistant", content: id + " answer " + i });
    }
    if (withTasks) messages.splice(messages.length - 1, 0, {
      role: "tool", content: "Raw task result", task_report: {
        schema: "ai.task-report", version: 1, operation: "task_wait", snapshot: false,
        tasks: [{ task_id: id + "-task", agent: "build", status: "completed", active: false,
          output: ("Delivered output for " + id + "\n").repeat(12) }],
      },
    });
    return [id, messages];
  }));
  const fetch = h.context.fetch;
  h.context.fetch = async (url, options = {}) => {
    const path = new URL(url).pathname;
    const id = /^\/sessions\/(open-session|target-session)\/history$/.exec(path)?.[1];
    if (!id) return fetch(url, options);
    h.requests.push({ path, method: options.method || "GET", body: null });
    if (historyGates.has(id)) await historyGates.get(id).promise;
    const messages = histories.get(id);
    return response(messages, 200, { "x-history-total": String(messages.length) });
  };
  const flushMutations = () => {
    for (const observer of mutationObservers) {
      if (!observer.children || observer.children.length === root.children.length &&
          observer.children.every((child, index) => child === root.children[index])) continue;
      const previous = observer.children;
      observer.children = root.children.slice();
      observer.callback([{
        target: root,
        addedNodes: root.children.filter((child) => !previous.includes(child)),
        removedNodes: previous.filter((child) => !root.children.includes(child)),
      }]);
    }
  };
  const flushResizes = () => {
    for (const observer of resizeObservers) {
      const entries = [];
      for (const [target, previous] of observer.targets) {
        const height = target === root ? root.clientHeight : heightOf(target);
        if (height === previous) continue;
        observer.targets.set(target, height);
        entries.push({ target, contentRect: { width, height } });
      }
      if (entries.length) observer.callback(entries);
    }
  };
  const flushScroll = () => {
    if (!scrollQueued) return;
    scrollQueued = false;
    h.dispatch(root, "scroll");
  };
  const flushFrame = () => {
    flushMutations();
    // Browser scroll events run before the frame's animation callbacks.
    flushScroll();
    const batch = [...frames];
    for (const [id, fn] of batch) if (frames.delete(id)) fn();
    // ResizeObserver delivers after animation callbacks. Following requested
    // by a resize therefore runs in the next frame, not this one.
    flushResizes();
  };
  return {
    ...h, root, histories, flushFrame, flushScroll,
    pendingFrames: () => frames.size,
    pendingFrameCallback: () => [...frames.values()][0],
    dropPendingFrame() {
      const [id, callback] = [...frames][0] || [];
      if (id !== undefined) frames.delete(id);
      return callback;
    },
    fireLifecycle(type) { for (const listener of lifecycleListeners.get(type) || []) listener(); },
    userScrollUp(value) {
      h.dispatch(root, "wheel", { deltaY: -1 });
      root.scrollTop = value;
      flushScroll();
    },
    dispatchPointer(type, event) {
      if (globalPointerEvents) for (const listener of pointerListeners.get(type) || []) listener(event);
      else h.dispatch(root, type, event);
    },
    growLayout(height, node = root.lastElementChild) { growth.set(node, (growth.get(node) || 0) + height); },
    resizeViewport(height) { root.clientHeight = height; root.scrollTop = top; },
    resizeComposer(height) { h.elements.composer.offsetHeight = height; },
    resizeObservers: () => resizeObservers,
    queuedPositionSave: () => positionSaves.at(-1),
    deferHistory(id) {
      let resolve;
      const promise = new Promise((done) => { resolve = done; });
      historyGates.set(id, { promise });
      const release = () => { historyGates.delete(id); resolve(); };
      release.allowNewRequests = () => historyGates.delete(id);
      return release;
    },
    async selectWhileHistoryPending(id) {
      const loadHistory = h.context.loadHistory;
      let selectedLoad;
      h.context.loadHistory = (...args) => { selectedLoad = loadHistory(...args); return selectedLoad; };
      try { await h.select(id); }
      finally { h.context.loadHistory = loadHistory; }
      assert.ok(selectedLoad, "the sidebar starts the selected session's history load");
      await selectedLoad;
      assert.equal(h.context.sessionId, id);
      assert.equal(h.context.historySession, id, "the selected render finishes independently of an outgoing pager");
    },
    settleLayout() { flushFrame(); flushFrame(); flushScroll(); },
    async openHistory() {
      await h.context.loadHistory();
      flushFrame();
      flushScroll();
      assert.equal(root.scrollTop, root.scrollHeight - root.clientHeight, "the initial history opens at the live edge");
    },
  };
}

for (const width of [390, 700, 701, 1280]) for (const withTasks of [false, true]) {
  const suffix = " at " + width + "px " + (withTasks ? "with task-output bubbles" : "without task-output bubbles");
  test("session-switch scroll A to B to A handles queued layout scrolls" + suffix, async () => {
    const h = sessionScrollHarness(width, withTasks);
    await h.openHistory();
    const oldRows = h.root.children.slice();
    await h.selectHistory("target-session");
    if (withTasks) assert.equal(h.root.querySelectorAll(".task-output").length, 2,
      "the real history renderer mounts the raw task and merged subagent projections");
    assert.equal(h.root.children.includes(oldRows[0]), false);
    // Intrinsic layout can settle after loadHistory, before its follow frame.
    h.growLayout(180);
    h.flushFrame();
    h.flushScroll();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight,
      "every layout follows the fully rendered history");
    await h.selectHistory("open-session");
    h.growLayout(240);
    h.flushFrame();
    h.flushScroll();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight,
      "desktop returns to A's current bottom; mobile keeps its existing return-to-A behavior");
    assert.deepEqual(h.requests.filter((request) => request.path.endsWith("/history")).map((request) => request.path), [
      "/sessions/open-session/history", "/sessions/target-session/history", "/sessions/open-session/history",
    ]);
  });
  test("session-switch scroll opens the live edge despite a saved reading position" + suffix, async () => {
    const h = sessionScrollHarness(width, withTasks);
    await h.openHistory();
    h.userScrollUp(120);
    await h.selectHistory("target-session");
    h.flushFrame();
    h.flushScroll();
    const saved = h.stored.get("serve.scroll.open-session");
    assert.deepEqual(JSON.parse(saved), { top: 120, atBottom: false });
    await h.selectHistory("open-session");
    h.flushFrame();
    h.flushScroll();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight,
      "returning to a session opens its newest message instead of its saved reading offset");
    assert.equal(h.context.shouldFollowOutput(), true, "the outgoing reader's scroll lock is reset");
    h.userScrollUp(120);
    h.histories.get("open-session").push({ role: "assistant", content: "An ordinary in-session update" });
    await h.context.loadHistory();
    h.flushFrame();
    h.flushScroll();
    assert.equal(h.root.scrollTop, 120, "an in-session refresh does not pull a reader to the bottom");
    assert.equal(h.context.shouldFollowOutput(), false, "polling preserves the new upward reader intent");
  });
  test("page reload preserves a saved reading position" + suffix, async () => {
    const h = sessionScrollHarness(width, withTasks);
    h.stored.set("serve.scroll.open-session", JSON.stringify({ top: 120, atBottom: false }));
    await h.context.loadHistory(); h.settleLayout();
    assert.equal(h.root.scrollTop, 120, "a reload without session navigation retains its saved offset");
    assert.equal(h.context.shouldFollowOutput(), false);
  });
}

for (const width of [390, 700, 701, 1280]) {
  test("session-switch scroll mounts a newly created placeholder at the live edge at " + width + "px", async () => {
    const h = sessionScrollHarness(width, true);
    h.elements.sessfilter = h.document.createElement("input");
    const fetch = h.context.fetch;
    h.context.fetch = (url, options) => new URL(url).pathname === "/session-groups"
      ? Promise.resolve(response({ groups: [], assignments: {} })) : fetch(url, options);
    await h.openHistory();
    h.userScrollUp(120);
    await h.context.createSessionInGroup(null);
    assert.equal(h.context.sessionId, "fresh-session");
    assert.ok(h.root.querySelector(".transcript-placeholder"), "creation finishes rendering its placeholder");
    assert.equal(h.root._transcriptScrollLanding, undefined, "the placeholder consumes the navigation intent");
    h.growLayout(400); h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight);
    assert.equal(h.context.shouldFollowOutput(), true);
  });
  test("session-switch scroll opens a fork at the live edge at " + width + "px", async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    h.userScrollUp(120);
    h.stored.set("serve.scroll.forked-session", JSON.stringify({ top: 120, atBottom: false }));
    const fetch = h.context.fetch, messages = h.histories.get("open-session");
    h.context.fetch = (url, options) => new URL(url).pathname === "/sessions/forked-session/history"
      ? Promise.resolve(response(messages, 200, { "x-history-total": String(messages.length) })) : fetch(url, options);
    await h.context.forkSession("open-session"); h.settleLayout();
    assert.equal(h.context.sessionId, "forked-session");
    assert.equal(h.context.historySession, "forked-session");
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight);
    assert.equal(h.context.shouldFollowOutput(), true);
  });
  test("session-switch scroll respects upward input before the follow frame at " + width + "px", async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    await h.selectHistory("target-session");
    h.dispatch(h.root, "wheel", { deltaY: -1 });
    h.flushFrame();
    h.advance(100);
    assert.equal(h.root.scrollTop, 0, "fresh upward reader intent cancels the frame and its timed fallback");
  });
  test("session-switch scroll cancels the outgoing desktop follow frame at " + width + "px", async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    h.context.followOutput(true);
    assert.equal(h.pendingFrames(), 1);
    const switched = h.selectHistory("target-session");
    assert.equal(h.pendingFrames(), 0,
      "the outgoing frame is cancelled while the new history is still fetching");
    await switched;
    h.flushFrame();
    h.flushScroll();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight);
    assert.equal(h.pendingFrames(), 0, "no follow frame remains after the landing");
  });
  test("session-switch scroll repairs a dropped landing frame at " + width + "px", async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    await h.selectHistory("target-session");
    assert.equal(h.pendingFrames(), 1);
    h.dropPendingFrame();
    assert.ok(h.root.scrollTop < h.root.scrollHeight - h.root.clientHeight,
      "the reproduction drops the only callback that would open the live edge");
    h.advance(100);
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight,
      "a timer repairs the landing even when the WebView drops its animation callback");
    assert.equal(h.context.shouldFollowOutput(), true);
    h.growLayout(120); h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight,
      "the repaired landing leaves persistent following enabled");
  });
}

for (const width of [390, 1280]) {
  test("session-switch running subagent repaints keep following at " + width + "px", async () => {
    const h = sessionScrollHarness(width, false), c = h.context;
    await h.openHistory();
    vm.runInContext(between("const subagentClocks = new WeakMap();", "// The three override picks"), c);
    vm.runInContext("subagentTickerWired = true", c);
    c.sessionActivityReady = false;
    const box = h.document.createElement("div"); box.className = "turn";
    const pending = h.document.createElement("div"); pending.className = "msg asst pending"; box.appendChild(pending);
    const activity = c.createLiveActivity(box, pending, "open-session", c.executionBase());
    activity.subagents({ task_report: { schema: "ai.task-report", version: 1, operation: "subagent_progress", snapshot: true,
      tasks: [{ task_id: "live-worker", agent: "build", status: "running", active: true, elapsed_ms: 4000,
        progress: { latest_activity: "working" } }] } });
    c.turns.set("open-session", { box });
    await h.selectHistory("target-session"); h.settleLayout();
    await h.selectHistory("open-session"); h.settleLayout();
    assert.equal(box.parentNode, h.root, "the selected session remounts its live subagent turn");
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight);
    const card = box.querySelectorAll(".task-output")[0].parentNode;
    c.selectedSubagentCard = card;
    h.growLayout(180, card);
    vm.runInContext("subagentClocks.get(selectedSubagentCard).paint(performance.now())", c);
    const follow = h.pendingFrameCallback();
    assert.equal(typeof follow, "function", "the clock repaint explicitly requests a follow before resize delivery");
    follow();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight,
      "the remounted subagent's later paint reaches the live edge");
  });
  test("foreground resume repairs a dropped subagent follow frame at " + width + "px", async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    // A running subagent clock can change its card after the previous follow
    // frame was queued, then the WebView can drop that frame while hidden.
    h.growLayout(180);
    h.context.followOutput(true);
    const late = h.pendingFrameCallback();
    assert.equal(typeof late, "function");
    assert.ok(h.root.scrollTop < h.root.scrollHeight - h.root.clientHeight);
    h.document.hidden = true;
    h.document.visibilityState = "hidden";
    h.fireLifecycle("visibilitychange");
    h.growLayout(90);
    h.document.hidden = false;
    h.document.visibilityState = "visible";
    h.fireLifecycle("visibilitychange");
    h.fireLifecycle("pageshow");
    h.fireLifecycle("focus");
    assert.equal(h.pendingFrames(), 1, "repeated wakes share one replacement frame");
    h.flushFrame();
    const bottom = h.root.scrollHeight - h.root.clientHeight;
    assert.equal(h.root.scrollTop, bottom, "the resumed layout lands at the live edge");
    late();
    assert.equal(h.root.scrollTop, bottom, "a cancelled callback cannot undo the replacement");
    assert.equal(h.pendingFrames(), 0);
  });
  test("foreground resume preserves an upward reader at " + width + "px", async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    h.context.followOutput(true);
    const late = h.pendingFrameCallback();
    h.userScrollUp(120);
    const readingTop = h.root.scrollTop;
    h.document.hidden = true;
    h.document.visibilityState = "hidden";
    h.fireLifecycle("visibilitychange");
    h.document.hidden = false;
    h.document.visibilityState = "visible";
    h.fireLifecycle("visibilitychange");
    h.fireLifecycle("pageshow");
    h.fireLifecycle("focus");
    h.flushFrame();
    late();
    assert.equal(h.root.scrollTop, readingTop, "resume never pulls an intentional reader to the bottom");
    assert.equal(h.context.shouldFollowOutput(), false);
    assert.equal(h.pendingFrames(), 0);
  });
}

test("foreground resume cannot revive an outgoing session follow", async () => {
  const h = sessionScrollHarness(1280, true);
  await h.openHistory();
  h.context.followOutput(true);
  const late = h.pendingFrameCallback();
  const switching = h.selectHistory("target-session");
  h.fireLifecycle("pageshow");
  await switching;
  h.settleLayout();
  const bottom = h.root.scrollHeight - h.root.clientHeight;
  late();
  h.flushFrame();
  assert.equal(h.context.sessionId, "target-session");
  assert.equal(h.root.scrollTop, bottom, "only the selected session owns the resumed follow");
});

async function openOtherTranscriptAtBottom(h, width) {
  await h.selectHistory("target-session");
  h.settleLayout();
  if (width <= 700) { h.context.scrollToLatest(false); h.flushScroll(); }
  assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight);
}

for (const width of [390, 700, 701, 1280]) {
  const desktop = width >= 701, suffix = " at " + width + "px";
  test("desktop transcript ownership ignores outgoing clamps during the history fetch" + suffix, async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    await openOtherTranscriptAtBottom(h, width);
    const release = h.deferHistory("open-session"), selecting = h.selectHistory("open-session");
    assert.equal(h.context.sessionId, "open-session");
    assert.equal(h.context.historySession, "", "B is retired while A is fetching");
    assert.equal(h.root.children.length, 0, "the selected transcript cannot retain another session's rows");
    const before = h.root.scrollTop;
    h.resizeViewport(h.root.clientHeight + 80);
    h.flushScroll();
    assert.equal(h.root.scrollTop, before, "an empty transcript has no outgoing content to clamp");
    release(); await selecting; h.settleLayout();
    assert.equal(h.root.querySelectorAll(".task-output").length, 2);
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight,
      "the selected transcript follows its own bottom without an outgoing clamp");
  });
  test("desktop transcript ownership invalidates pending position saves on navigation" + suffix, async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    await openOtherTranscriptAtBottom(h, width);
    h.advance(200);
    h.userScrollUp(120);
    const pendingSave = h.queuedPositionSave();
    assert.equal(typeof pendingSave, "function", "the real wire listener queues the position save");
    const savedA = h.stored.get("serve.scroll.open-session");
    assert.equal(JSON.parse(savedA).atBottom, true);
    const release = h.deferHistory("open-session"), selecting = h.selectHistory("open-session");
    h.advance(200);
    if (desktop) pendingSave(); // A callback already queued before cancellation must also be harmless.
    assert.equal(h.stored.get("serve.scroll.open-session"), savedA,
      "every layout rejects B's pending offset under A's storage key");
    release(); await selecting; h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight);
    assert.deepEqual(JSON.parse(h.stored.get("serve.scroll.target-session")), { top: 120, atBottom: false },
      "navigation still saves B's intentional reading position under B");
  });
  test("desktop transcript ownership follows child growth after the landing frame" + suffix, async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    await openOtherTranscriptAtBottom(h, width);
    await h.selectHistory("open-session"); h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight);
    const child = h.root.lastElementChild;
    h.growLayout(240, child); h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight,
      "content grows after the first follow callback, while the scrollport keeps the same size");
    assert.equal(h.resizeObservers().some((observer) => observer.targets.has(child)), true,
      "both layouts observe content children for late media and card growth");
    h.context.rememberTranscriptPosition();
    assert.equal(JSON.parse(h.stored.get("serve.scroll.open-session")).atBottom, true,
      "late layout preserves the bottom goal on both layouts");
    assert.equal(h.elements.jumpbottom.classList.contains("show"), false);
  });
  test("transcript ownership follows history appended after landing" + suffix, async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    await openOtherTranscriptAtBottom(h, width);
    const firstRow = h.root.children[0];
    h.histories.get("target-session").push({ role: "assistant", content: "Latest streamed answer" });
    await h.context.loadHistory(); h.settleLayout();
    assert.equal(h.root.children[0], firstRow, "an append preserves the mounted transcript");
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight);
    h.growLayout(180); h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight,
      "later layout growth retains the history append's live-edge goal");
    assert.equal(h.context.ownedTranscriptScroll(h.root).following, true);
  });
  test("picking the current session row resumes persistent following" + suffix, async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    h.userScrollUp(h.root.scrollTop - 80);
    assert.equal(h.context.shouldFollowOutput(), false);
    await h.selectHistory("open-session"); h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight);
    h.growLayout(180); h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight);
    assert.equal(h.elements.jumpbottom.classList.contains("show"), false);
  });
  test("browser clamping to a new bottom preserves persistent following" + suffix, async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    h.resizeViewport(h.root.clientHeight + 80); h.flushScroll();
    assert.equal(h.context.shouldFollowOutput(), true,
      "a viewport expansion clamps scrollTop without an upward gesture");
    h.growLayout(180); h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight);
    assert.equal(h.context.ownedTranscriptScroll(h.root).following, true);
  });
  for (const cause of ["programmatic write", "browser anchoring", "clamp with concurrent growth"]) {
    test("transcript ownership ignores scroll without input: " + cause + suffix, async () => {
      const h = sessionScrollHarness(width, true);
      await h.openHistory();
      await h.selectHistory("target-session"); h.settleLayout();
      const bottom = h.root.scrollTop;
      h.context.canonicalHistoryTotal = h.histories.get("target-session").length + 50;
      let olderLoads = 0;
      h.context.loadOlderHistory = () => { olderLoads++; };
      if (cause === "clamp with concurrent growth") {
        h.resizeViewport(h.root.clientHeight + 80);
        h.growLayout(180);
      } else h.root.scrollTop = cause === "programmatic write" ? 0 : bottom - 60;
      h.flushScroll();
      assert.equal(h.context.shouldFollowOutput(), true, "geometry alone cannot suspend the live-edge goal");
      assert.equal(h.context.ownedTranscriptScroll(h.root).following, true);
      assert.equal(olderLoads, 0, "a scroll event without input cannot start pagination");
      h.growLayout(100); h.settleLayout();
      assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight);
      assert.equal(h.elements.jumpbottom.classList.contains("show"), false);
    });
  }
  test("search shortcut focus and keyboard layout preserve following" + suffix, async () => {
    const h = sessionScrollHarness(width, true), keyListeners = [];
    await h.openHistory();
    h.elements.sessfilter = h.document.createElement("input");
    h.elements.sessfilter.hidden = true;
    h.elements.sesssearch = h.document.createElement("button");
    h.context.sessFilter = "";
    h.context.sessionsFilterComposing = false;
    h.context.closeSessionSidebarMenu = () => {};
    h.document.addEventListener = (type, listener) => { if (type === "keydown") keyListeners.push(listener); };
    h.context.wireSessionSearch();
    h.elements.prompt.focus();
    for (const listener of keyListeners) listener({ key: "f", shiftKey: true, ctrlKey: true,
      preventDefault() {}, stopPropagation() {} });
    assert.equal(h.elements.sessfilter.hidden, false);
    assert.equal(h.document.activeElement, h.elements.sessfilter);
    h.resizeComposer(140); h.resizeViewport(h.root.clientHeight - 80); h.settleLayout();
    assert.equal(h.context.shouldFollowOutput(), true, "focus and keyboard resize preserve reader intent");
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight);
    await h.selectHistory("target-session"); h.settleLayout();
    h.growLayout(180); h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight,
      "switching sessions after opening search keeps following late content");
  });
  test("composer and viewport resize leave an active reader alone" + suffix, async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    h.userScrollUp(h.root.scrollTop - 80);
    const readingTop = h.root.scrollTop;
    h.resizeComposer(140); h.resizeViewport(h.root.clientHeight - 40);
    h.growLayout(100); h.settleLayout();
    assert.equal(h.root.scrollTop, readingTop);
    assert.equal(h.context.shouldFollowOutput(), false);
    assert.equal(h.elements.jumpbottom.classList.contains("show"), true);
    h.context.scrollToLatest(false); h.flushScroll();
    h.growLayout(100); h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight);
    assert.equal(h.context.shouldFollowOutput(), true);
  });
  test("text editing, touch contact and transcript padding do not suspend following" + suffix, async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    const input = h.document.createElement("input"); h.root.appendChild(input);
    h.dispatch(input, "keydown", { key: "PageUp" });
    h.dispatch(h.root, "keydown", { key: "ArrowUp", isComposing: true });
    h.dispatch(h.root, "keydown", { key: "Home", defaultPrevented: true });
    h.dispatch(h.root, "touchstart", { touches: [{ clientY: 100 }] });
    assert.equal(h.context.shouldFollowOutput(), true, "touch contact without a direction is not upward input");
    h.dispatch(h.root, "touchcancel");
    h.dispatch(h.root, "touchmove", { touches: [{ clientY: 120 }] });
    h.dispatch(h.root, "pointerdown", { button: 0, pointerId: 1, clientX: 10, clientY: 100 });
    h.dispatchPointer("pointermove", { pointerId: 1, clientY: 60 });
    h.root.scrollTop -= 40; h.flushScroll();
    assert.equal(h.context.shouldFollowOutput(), true, "padding drags and browser shifts do not claim scrollbar input");
    h.growLayout(100); h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight);
  });
  test("desktop transcript ownership ignores a running-elsewhere status notice" + suffix, async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    h.userScrollUp(0); // A reader paused at an older row before the status note.
    const note = h.document.createElement("div");
    note.className = "msg asst pending remote-turn-note";
    note.textContent = "正在另一个进程中运行（pid 33011）";
    h.root.appendChild(note);
    h.flushFrame();
    assert.equal(h.root.scrollTop, 0,
      "the notice is status, not output: appending it must not follow the live edge");
  });
  test("desktop transcript ownership follows a viewport shrink after landing" + suffix, async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    h.resizeViewport(h.root.clientHeight - 60); h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight);
    assert.equal(h.resizeObservers().some((observer) => observer.targets.has(h.root)), true,
      "the scrollport observer handles viewport changes independently of its children");
  });
  test("composer growth preserves persistent following" + suffix, async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    h.resizeComposer(140);
    h.resizeViewport(h.root.clientHeight - 40); h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight,
      "the composer changes layout without establishing upward reader intent");
    assert.equal(h.context.ownedTranscriptScroll(h.root).following, true);
    assert.equal(h.context.shouldFollowOutput(), true);
    assert.equal(h.elements.jumpbottom.classList.contains("show"), false);
    h.growLayout(100); h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight,
      "later output still follows after the composer resize");
  });
  test("desktop transcript ownership respects upward input during the fetch" + suffix, async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    await openOtherTranscriptAtBottom(h, width);
    const release = h.deferHistory("open-session"), selecting = h.selectHistory("open-session");
    h.resizeViewport(h.root.clientHeight + 80); h.flushScroll();
    h.dispatch(h.root, "wheel", { deltaY: -1 });
    release(); await selecting; h.settleLayout();
    assert.equal(h.root.scrollTop, 0, "explicit upward intent still cancels A's landing");
    assert.equal(h.resizeObservers().every((observer) => observer.targets.size === 0), true);
    assert.equal(h.pendingFrames(), 0);
  });
  test("desktop transcript ownership releases following when the reader scrolls away" + suffix, async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    h.userScrollUp(h.root.scrollTop - 40);
    const readingTop = h.root.scrollTop;
    h.growLayout(180); h.settleLayout();
    for (const observer of h.resizeObservers()) observer.callback([]);
    h.settleLayout();
    assert.equal(h.root.scrollTop, readingTop, "late resize callbacks never move an active reader");
    assert.equal(h.elements.jumpbottom.classList.contains("show"), true);
    assert.equal(h.resizeObservers().every((observer) => observer.targets.size === 0), true);
    h.context.rememberTranscriptPosition();
    assert.deepEqual(JSON.parse(h.stored.get("serve.scroll.open-session")), { top: readingTop, atBottom: false });
    await h.selectHistory("target-session"); h.settleLayout();
    await h.selectHistory("open-session"); h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight,
      "switching back resets the previous reading position");
    h.userScrollUp(readingTop);
    h.growLayout(100); h.settleLayout();
    assert.equal(h.root.scrollTop, readingTop, "new upward input after switching also stays free of resize following");
    assert.equal(h.resizeObservers().every((observer) => observer.targets.size === 0), true);
    h.context.scrollToLatest(false); h.flushScroll();
    h.growLayout(60); h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight,
      "the explicit jump resumes persistent following on both layouts");
  });
  test("a reader's scroll-up during growth is not discarded" + suffix, async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    const bottom = h.root.scrollTop;
    // The reader scrolls up in the same frame that rows arrive below, so the
    // scroll event observes a changed scrollHeight.
    h.growLayout(180);
    h.userScrollUp(bottom - 40);
    const readingTop = h.root.scrollTop;
    h.settleLayout();
    assert.equal(h.root.scrollTop, readingTop, "the growth that preceded the gesture does not outrank it");
    assert.equal(h.context.shouldFollowOutput(), false, "the reader left the live edge");
    h.growLayout(120); h.settleLayout();
    assert.equal(h.root.scrollTop, readingTop, "later growth leaves an active reader alone");
  });
  test("desktop transcript ownership observes new children and rejects obsolete resize callbacks" + suffix, async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    const child = h.document.createElement("div"); child.className = "msg asst"; child.textContent = "Late task output";
    h.root.appendChild(child); h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight);
    assert.equal(h.resizeObservers().some((observer) => observer.targets.has(child)), true);
    const obsolete = h.resizeObservers().slice();
    const release = h.deferHistory("target-session"), selecting = h.selectHistory("target-session");
    h.growLayout(120, child);
    for (const observer of obsolete) observer.callback([]);
    assert.equal(h.pendingFrames(), 0, "the outgoing generation cannot enqueue another follow callback");
    assert.equal(obsolete.every((observer) => observer.targets.size === 0), true);
    release(); await selecting; h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight);
  });
  test("desktop transcript ownership survives A to B to A before B finishes fetching" + suffix, async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory(); h.advance(200);
    h.userScrollUp(120);
    const pendingSave = h.queuedPositionSave(), firstRow = h.root.children[0];
    const release = h.deferHistory("target-session");
    h.context.switchSession("target-session");
    const obsoleteLoad = h.context.loadHistory();
    h.context.switchSession("open-session");
    await h.context.loadHistory(); h.settleLayout();
    if (desktop) pendingSave();
    const restoredRow = h.root.children[0];
    assert.notEqual(restoredRow, firstRow, "A's new transcript generation remounts canonical history");
    assert.equal(restoredRow.dataset.canonicalKey, firstRow.dataset.canonicalKey);
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight,
      "even rapid navigation opens A at its live edge");
    assert.equal(h.stored.get("serve.scroll.target-session"), undefined,
      "no layout saves A's mounted DOM under the unmounted B session");
    release(); await obsoleteLoad; h.settleLayout();
    assert.equal(h.context.historySession, "open-session");
    assert.equal(h.root.children[0], restoredRow, "B's superseded response cannot replace A");
    assert.deepEqual(JSON.parse(h.stored.get("serve.scroll.open-session")), { top: 120, atBottom: false },
      "an obsolete history response does not rewrite A's saved reading offset");
  });
  test("desktop transcript ownership carries lazy session adoption into following" + suffix, async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory();
    h.context.switchSession(""); await h.context.loadHistory(); h.settleLayout();
    h.context.noteTranscriptIntent(-1);
    assert.equal(h.context.adoptComposerSession("created-session", "", "https://serve.test"), true);
    h.growLayout(400); h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight,
      "adoption lands at the live edge on both layouts without an explicit jump");
    assert.equal(h.context.shouldFollowOutput(), true);
    h.growLayout(400); h.settleLayout();
    assert.equal(h.root.scrollTop, h.root.scrollHeight - h.root.clientHeight,
      "first-turn session creation keeps persistent following on both layouts");
    h.context.rememberTranscriptPosition();
    assert.equal(JSON.parse(h.stored.get("serve.scroll.created-session")).atBottom, true);
  });
  test("desktop transcript ownership ignores stale older-history pagination after returning to A" + suffix, async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory(); await openOtherTranscriptAtBottom(h, width);
    // Supply the count of a partial server window so the real upward-scroll
    // listener starts pagination rather than stopping at the loaded tail.
    h.context.canonicalHistoryTotal = h.histories.get("target-session").length + 50;
    const release = h.deferHistory("target-session"), loadOlderHistory = h.context.loadOlderHistory;
    let paging;
    h.context.loadOlderHistory = (...args) => {
      const completion = loadOlderHistory(...args); paging ||= completion; return completion;
    };
    h.userScrollUp(0);
    assert.ok(paging?.then, "scrolling up starts B's deferred older-history request");
    assert.equal(h.root._histOlder, true);
    await h.selectWhileHistoryPending("open-session"); h.settleLayout();
    const bottom = h.root.scrollHeight - h.root.clientHeight;
    assert.equal(h.root.scrollTop, bottom, "A reaches its bottom while B's pager is still pending");
    assert.equal(h.root.querySelectorAll(".task-output").length, 2);
    release(); await paging; h.settleLayout();
    assert.equal(h.context.historySession, "open-session");
    assert.equal(h.root.scrollTop, bottom,
      "every layout rejects the outgoing session's stale pagination compensation");
    assert.equal(h.context.shouldFollowOutput(), true);
    assert.equal(vm.runInContext("outputFollowSuspended", h.context), false);
    assert.equal(h.context.ownedTranscriptScroll(h.root).following, true);
    assert.equal(h.root._histOlder, false);
  });
  test("desktop transcript ownership keeps current older-history pagination compensation" + suffix, async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory(); await openOtherTranscriptAtBottom(h, width);
    h.userScrollUp(120);
    const beforeTop = h.root.scrollTop, beforeHeight = h.root.scrollHeight;
    h.context.canonicalHistoryTotal = h.histories.get("target-session").length + 50;
    const release = h.deferHistory("target-session"), paging = h.context.loadOlderHistory();
    assert.equal(h.root._histOlder, true);
    h.histories.get("target-session").unshift(
      { role: "user", content: "Older prompt" }, { role: "assistant", content: "Older answer" },
    );
    release(); await paging; h.settleLayout();
    assert.ok(h.root.scrollHeight > beforeHeight, "older rows add height above the existing transcript");
    const readingTop = beforeTop + h.root.scrollHeight - beforeHeight;
    assert.equal(h.root.scrollTop, readingTop, "the current owner still compensates for prepended rows");
    assert.equal(h.context.shouldFollowOutput(), false);
    h.context.rememberTranscriptPosition();
    assert.deepEqual(JSON.parse(h.stored.get("serve.scroll.target-session")), { top: readingTop, atBottom: false });
    assert.equal(h.root._histOlder, false);
  });
  test("desktop transcript ownership rejects older-history pagination from an earlier B generation" + suffix, async () => {
    const h = sessionScrollHarness(width, true);
    await h.openHistory(); await openOtherTranscriptAtBottom(h, width);
    h.context.canonicalHistoryTotal = h.histories.get("target-session").length + 50;
    const firstOwner = h.context.ownedTranscriptScroll(h.root);
    const release = h.deferHistory("target-session"), loadOlderHistory = h.context.loadOlderHistory;
    let paging;
    h.context.loadOlderHistory = (...args) => {
      const completion = loadOlderHistory(...args); paging ||= completion; return completion;
    };
    h.userScrollUp(0);
    assert.ok(paging?.then);
    await h.selectWhileHistoryPending("open-session"); h.settleLayout();
    // The outstanding request is already waiting on its gate. Let a fresh B
    // history request run while keeping the original pager promise deferred.
    release.allowNewRequests();
    await h.selectWhileHistoryPending("target-session"); h.settleLayout();
    h.context.scrollToLatest(false); h.flushScroll();
    const bottom = h.root.scrollHeight - h.root.clientHeight;
    assert.notEqual(h.context.ownedTranscriptScroll(h.root).generation, firstOwner.generation);
    release(); await paging; h.settleLayout();
    assert.equal(h.root.scrollTop, bottom, "a pager from an earlier visit cannot move the new transcript");
    assert.equal(h.context.shouldFollowOutput(), true);
  });
}

for (const width of [390, 700, 701, 1280]) for (const input of ["touch", "PageUp", "Home", "ArrowUp", "shift-Space", "scrollbar"]) {
  test("transcript ownership respects " + input + " input before the landing frame at " + width + "px", async () => {
    const h = sessionScrollHarness(width, true, input === "scrollbar");
    await h.openHistory();
    await h.selectHistory("target-session");
    let expected = 0;
    if (input === "touch") {
      h.dispatch(h.root, "touchstart", { touches: [{ clientY: 100 }] });
      h.dispatch(h.root, "touchmove", { touches: [{ clientY: 120 }] });
    } else if (input !== "scrollbar") {
      assert.match(html, /<div\b[^>]*id="msgs"[^>]*tabindex="0"/,
        "the real transcript is reachable by keyboard focus");
      h.root.focus();
      h.dispatch(h.root, "keydown", { key: input === "shift-Space" ? " " : input, shiftKey: input === "shift-Space" });
    }
    else {
      h.root.scrollTop = 100; h.flushScroll();
      h.dispatch(h.root, "pointerdown", { button: 0, pointerId: 1, clientX: width - 8, clientY: 100 });
      h.dispatchPointer("pointermove", { pointerId: 1, clientY: 60 });
      h.root.scrollTop = expected = 60; h.flushScroll();
    }
    h.settleLayout();
    assert.equal(h.root.scrollTop, expected, "reader input wins over the pending landing on both layouts");
    assert.equal(h.resizeObservers().every((observer) => observer.targets.size === 0), true);
  });
}

for (const width of [390, 700, 701, 1280]) {
  for (const queued of [false, true]) test("session A to B to A preserves fold choices with " +
    (queued ? "queued" : "settled") + " toggles at " + width + "px", async () => {
    const h = sessionFoldHarness(width);
    await h.context.loadHistory();
    const original = h.folds();
    assert.equal(original.length, 6, "history must render thinking, tool, raw task, subagent, full task details and control folds");
    assert.deepEqual(original.map((details) => details.open), [false, false, false, false, false, false]);
    for (const details of original) await h.activateSummary(details);
    h.flushToggles();
    for (const details of original.slice(0, -1)) await h.activateSummary(details);
    assert.deepEqual(original.map((details) => details.open), [false, false, false, false, false, true],
      "A is collapsed before the sidebar switch, with one explicitly expanded control");
    if (!queued) h.flushToggles();
    await h.selectHistory("target-session");
    assert.deepEqual(h.folds().map((details) => details.open), [false, false, false, false, false, false],
      "B must not inherit A's fold state even with identical message identities");
    await h.activateSummary(h.folds()[0]);
    await h.selectHistory("open-session");
    const returned = h.folds();
    assert.notEqual(returned[0], original[0], "returning to A must rebuild its canonical rows");
    assert.deepEqual(returned.map((details) => details.dataset.foldKey), original.map((details) => details.dataset.foldKey));
    const expected = queued && width <= 700 ? [true, true, true, true, true, true] : [false, false, false, false, false, true];
    assert.deepEqual(returned.map((details) => details.open), expected,
      "desktop must preserve the collapsed DOM state; mobile keeps its existing queued-toggle behavior");
    assert.equal(returned.at(-1).open, true, "the explicitly expanded control must remain expanded");
    h.flushToggles();
    await h.selectHistory("target-session");
    await h.selectHistory("open-session");
    assert.deepEqual(h.folds().map((details) => details.open), expected,
      "late toggle events from detached rows must not corrupt the next desktop restore");
    assert.deepEqual(h.requests.filter((request) => request.path.endsWith("/history")).map((request) => request.path), [
      "/sessions/open-session/history", "/sessions/target-session/history", "/sessions/open-session/history",
      "/sessions/target-session/history", "/sessions/open-session/history",
    ]);
  });
  test("session A to B to A preserves a queued explicit expansion on desktop at " + width + "px", async () => {
    const h = sessionFoldHarness(width);
    await h.context.loadHistory();
    const control = h.folds().at(-1);
    await h.activateSummary(control, 0);
    assert.equal(control.open, true, "keyboard activation expands A's control before navigation");
    await h.selectHistory("target-session");
    await h.selectHistory("open-session");
    assert.deepEqual(h.folds().map((details) => details.open), [false, false, false, false, false, width >= 701],
      "desktop captures a pending expansion; mobile retains its prior restoration timing");
  });
}

for (const width of [701, 1280]) test("session A to B to A rejects a detached toggle after a conflicting newer collapse at " + width + "px", async () => {
  const h = sessionFoldHarness(width);
  await h.context.loadHistory();
  const obsolete = h.folds();
  for (const details of obsolete) await h.activateSummary(details);
  await h.selectHistory("target-session");
  await h.selectHistory("open-session");
  const current = h.folds();
  assert.deepEqual(current.map((details) => details.open), [true, true, true, true, true, true]);
  assert.notEqual(current[0], obsolete[0], "returning to A creates new fold owners");
  for (const details of current) await h.activateSummary(details);
  assert.deepEqual(current.map((details) => details.open), [false, false, false, false, false, false]);
  await h.selectHistory("target-session");
  const collapsedStorage = h.stored.get("serve.foldopen");
  assert.equal(collapsedStorage, "[]", "navigation snapshots A's newer collapsed choices");
  for (const details of obsolete) {
    assert.equal(details.isConnected, false);
    assert.equal(details.open, true, "the old queued event conflicts with the newer collapsed owner");
    h.deliverToggle(details);
  }
  const afterObsoleteToggle = h.stored.get("serve.foldopen");
  await h.selectHistory("open-session");
  assert.deepEqual(h.folds().map((details) => details.open), [false, false, false, false, false, false],
    "obsolete expanded events must not reopen any of A's newly collapsed folds");
  assert.equal(afterObsoleteToggle, collapsedStorage, "obsolete fold events must not write storage");
});

for (const width of [390, 700, 701, 1280]) test("session A to B to A keeps connected expansion and collapse toggles persistent at " + width + "px", async () => {
  const h = sessionFoldHarness(width);
  await h.context.loadHistory();
  const details = h.folds()[0], key = details.dataset.foldKey;
  assert.equal(details.isConnected, true);
  await h.activateSummary(details);
  h.deliverToggle(details);
  assert.equal(JSON.parse(h.stored.get("serve.foldopen")).includes(key), true,
    "a connected expansion must persist before any navigation snapshot");
  await h.activateSummary(details);
  h.deliverToggle(details);
  assert.equal(JSON.parse(h.stored.get("serve.foldopen")).includes(key), false,
    "a connected collapse must persist before any navigation snapshot");
  await h.selectHistory("target-session");
  await h.selectHistory("open-session");
  assert.equal(h.folds()[0].open, false);
});

for (const width of [390, 700]) test("session A to B to A preserves legacy detached toggle persistence on mobile at " + width + "px", async () => {
  const h = sessionFoldHarness(width);
  await h.context.loadHistory();
  const old = h.folds()[0], key = old.dataset.foldKey;
  await h.activateSummary(old);
  await h.selectHistory("target-session");
  assert.equal(old.isConnected, false);
  h.deliverToggle(old);
  assert.equal(JSON.parse(h.stored.get("serve.foldopen")).includes(key), true,
    "mobile must retain its existing handling of detached toggles");
  await h.selectHistory("open-session");
  assert.equal(h.folds()[0].open, true);
});

test("desktop historical tool folds use canonical roles and preserve report surfaces", () => {
  const selector = String.raw`.msg.asst[data-canonical-identity^='["tool",']:not(.git-output):not([data-subagents]):not(:has(> .task-output)):has(> details[data-fold-key*='\a ["tool",'])`;
  assert.deepEqual(cssRule(desktopCss, selector), {
    background: "transparent", "border-width": "0 0 0 2px", "border-radius": "6px", padding: "4px 12px",
  });
  assert.deepEqual(cssRule(baseCss, selector), {});
  assert.deepEqual(cssRule(phoneCss, selector), {});

  // Opaque session IDs and payload text must not supply the canonical role.
  const h = harness({ sid: 'session\n["tool",prefix' });
  loadChat(h);
  vm.runInContext(between("const PLAN_RESULT_TOOLS", "const TASK_RESULT_TOOLS"), h.context);
  vm.runInContext(between("function taskReportOf(", "function mergeTaskReport("), h.context);
  vm.runInContext(between("const FOLD_ROLE_LABELS", "// Live rates are display-only"), h.context);
  vm.runInContext(between("function taskResultHasException(", "const SUBAGENT_SNAPSHOT_STALE_MS"), h.context);
  const messages = [
    { role: "tool", content: 'output\n["internal_note",text' },
    { role: "internal_note", content: 'note\n["tool",text' },
  ];
  const { rows } = h.context.historyRowsOf(messages, messages.length, true);
  for (const row of rows) h.context.renderHistoryRow(row, h.elements.msgs);
  const [tool, note] = h.elements.msgs.children;
  assert.equal(tool.classList.contains("tool-activity"), false);
  assert.equal(tool.dataset.canonicalIdentity, rows[0].identity);
  assert.equal(note.dataset.canonicalIdentity, rows[1].identity);
  for (const [index, card] of [tool, note].entries()) {
    const key = card.querySelector("details").dataset.foldKey;
    assert.equal(key, h.context.sessionId + "\n" + rows[index].identity + ":" + rows[index].historyIndex);
    assert.ok(key.includes('\n["tool",'), "the key substring alone cannot prove a tool role");
  }
  assert.ok(tool.dataset.canonicalIdentity.startsWith('["tool",'));
  assert.equal(note.dataset.canonicalIdentity.startsWith('["tool",'), false);
});

test("desktop user rows own a nonshrinking layout box for stored and live inputs", () => {
  const h = harness();
  loadChat(h);
  const history = h.context.historyRowsOf([{ role: "user", content: "stored question" }], 12, false);
  h.context.renderHistoryRow(history.rows[0], h.elements.msgs);
  const live = h.context.addLiveUserBubble("live question", "live question", "open-session", 12);
  const rows = h.elements.msgs.children;
  assert.equal(rows.length, 2, "each stored or pending input remains one transcript child");
  assert.ok(rows.every((row) => row.classList.contains("user-msg-row") && !row.hidden));
  assert.equal(rows[0].dataset.canonicalIndex, "11");
  assert.equal(rows[0].children[1].dataset.historyIndex, "11");
  assert.equal(rows[0].children[1].innerHTML, "stored question");
  assert.equal(live.innerHTML, "live question");
  assert.equal(live.parentNode, rows[1]);
  assert.ok([rows[0].children[1], live].every((bubble) => bubble.classList.contains("user") && !bubble.hidden));
  const row = responsiveRule(".user-msg-row");
  assert.equal(row.display, "flex", "display:contents gives the history row no layout box");
  assert.equal(row["flex-shrink"], "0", "long transcripts must scroll instead of shrinking the user row");
  assert.equal(row.width, "100%");
  assert.equal(row["min-width"], "0");
  assert.equal(row["justify-content"], "flex-end");
  const bubble = responsiveRule(".user-msg-row > .msg.user");
  assert.equal(bubble["min-width"], "0");
  assert.equal(bubble["align-self"], "auto");
  assert.equal(responsiveRule(".msg.user")["max-width"], "85%");
});

test("user rewind targets retain desktop bubble clicks and phone action clicks", async () => {
  for (const phone of [false, true]) {
    const h = harness({ phone }), rewinds = [];
    loadChat(h);
    h.context.rewindTo = (...args) => rewinds.push(args);
    const bubble = h.context.addUserBubble("rewind preview", 17);
    await h.dispatch(bubble, "click").done;
    assert.deepEqual(rewinds, [], "a bubble tap never rewinds on either layout");
    {
      const action = bubble.parentNode.children[0];
      assert.equal(action.getAttribute("aria-label"), "rewind to before this message");
      const click = h.dispatch(action, "click");
      await click.done;
      assert.equal(click.event.stopped, true);
      assert.deepEqual(rewinds, [[17, "rewind preview"]]);
    }
  }
  assert.equal(responsiveRule(".rewind-action").display, "inline-flex");
});

test("desktop side-note visibility reserves a grid column only while the turn runs", () => {
  const h = harness();
  loadChat(h);
  const button = h.elements.sidenote, composer = h.elements.composer;
  const buttonStyle = () => ({ ...responsiveRule("#sidenote"), ...(button.classList.contains("show") ? responsiveRule("#sidenote.show") : {}) });
  const composerStyle = () => ({ ...responsiveRule("#composer"), ...(composer.classList.contains("side-note-ready") ? responsiveRule("#composer.side-note-ready") : {}) });
  h.context.syncStopButton();
  assert.equal(buttonStyle().display, "none");
  assert.equal(button.getAttribute("aria-hidden"), "true");
  assert.equal(button.tabIndex, -1);
  assert.equal(composerStyle()["grid-template-columns"], "36px minmax(0,1fr) 36px");
  h.context.turns.set("open-session", {});
  h.context.syncStopButton();
  assert.equal(button.classList.contains("show"), true);
  assert.equal(composer.classList.contains("side-note-ready"), true);
  assert.equal(buttonStyle().display, "inline-flex", "a running desktop turn must expose the side-note action");
  assert.equal(button.getAttribute("aria-hidden"), "false");
  assert.equal(button.tabIndex, 0);
  assert.equal(buttonStyle()["grid-area"], "sidenote");
  assert.equal(buttonStyle().height, "36px");
  assert.equal(composerStyle()["grid-template-columns"], "36px minmax(0,1fr) 58px 36px");
  assert.equal(composerStyle()["grid-template-areas"], '"image prompt sidenote send"');
  assert.equal(responsiveRule("#prompt")["grid-area"], "prompt");
  assert.equal(responsiveRule("#prompt").width, "100%");
  assert.equal(responsiveRule("#prompt")["min-width"], "0");
  assert.equal(responsiveRule("#img")["grid-area"], "image");
  assert.equal(responsiveRule("#send")["grid-area"], "send");
  assert.equal(responsiveRule("#sidenote svg").width, "15px");
  h.context.turns.clear();
  h.context.syncStopButton();
  assert.equal(buttonStyle().display, "none");
  assert.equal(button.getAttribute("aria-hidden"), "true");
  assert.equal(button.tabIndex, -1);
  assert.equal(composerStyle()["grid-template-columns"], "36px minmax(0,1fr) 36px");
  assert.equal(composerStyle()["grid-template-areas"], '"image prompt send"');
});

test("desktop side-note clicks queue the composer text without interrupting the turn", async () => {
  const h = harness();
  loadChat(h);
  h.context.turns.set("open-session", {});
  h.context.syncStopButton();
  h.elements.prompt.value = "  steer left  ";
  h.context.persistDraft();
  const click = h.dispatch(h.elements.sidenote, "click");
  assert.equal(h.elements.sidenote.disabled, true);
  await click.done;
  assert.deepEqual(h.requests, [
    { path: "/sessions/open-session/side-notes", method: "POST", body: { text: "steer left" } },
    // The queued note is read back so the waiting list reflects server state.
    { path: "/sessions/open-session/side-notes", method: "GET", body: null },
  ]);
  assert.equal(h.context.turns.has("open-session"), true);
  assert.equal(h.elements.send.textContent, "⏹");
  assert.equal(h.elements.prompt.value, "");
  assert.equal(h.elements.sidenote.disabled, true);
  assert.equal(h.drafts.has(h.context.draftKey("open-session")), false);
  assert.equal(h.notes.at(-1), "side note queued — applies at the next model request");
});

function loadComposerImages(h, width) {
  h.context.window.innerWidth = width;
  h.context.window.matchMedia = (query) => ({
    matches: /max-width/.test(query) ? width <= 700 : width >= 701,
  });
  const fileInput = h.elements.file = h.document.createElement("input");
  let pickerClicks = 0;
  fileInput.click = () => { pickerClicks++; };
  h.elements.viewer = h.document.createElement("div");
  // Mirror the new feedback markup only when it exists in the page source.
  if (/<details id="attachments"/.test(html)) {
    for (const [id, tag] of [["attachments", "details"], ["attachmentcount", "summary"], ["attachmentnames", "div"]]) {
      h.elements[id] = h.document.createElement(tag);
    }
    h.elements.attachments.hidden = true;
    h.elements.attachments.appendChild(h.elements.attachmentcount);
    h.elements.attachments.appendChild(h.elements.attachmentnames);
    h.elements.composer.appendChild(h.elements.attachments);
  }
  h.context.FileReader = class {
    readAsDataURL(file) {
      this.result = "data:" + file.type + ";base64," + file.data_base64;
      this.onload();
    }
  };
  vm.runInContext(between("function uniqueImageFilename(", "// Entry point for the Android share target."), h.context);
  vm.runInContext(between("function handlePromptPaste(", "function textOf("), h.context);
  vm.runInContext(between('$("img").onclick =', "function registerAppServiceWorker()").replace(/\n}\s*$/, ""), h.context);
  vm.runInContext('$("prompt").addEventListener("paste", handlePromptPaste);', h.context);
  return () => pickerClicks;
}

// FileReader, image decoding, and JPEG encoding are simulated. These tests
// exercise the page's selection, normalization, and POST logic, not a codec.
function mockImageCodec(h, { width = 4032, height = 3024, encodedBytes = () => 4096, decodeError = false, canvasAvailable = true } = {}) {
  const encodes = [], reads = [];
  h.context.FileReader = class {
    readAsDataURL(file) {
      reads.push(file);
      if (file.readError) { this.error = new Error(file.readError); this.onerror(); return; }
      this.result = "data:" + (file.type || "application/octet-stream") + ";base64," + file.data_base64;
      this.onload();
    }
  };
  h.context.Image = class {
    naturalWidth = width;
    naturalHeight = height;
    set src(value) { this.source = value; if (decodeError) this.onerror(); else this.onload(); }
  };
  const create = h.document.createElement;
  h.document.createElement = (tag) => {
    if (tag !== "canvas") return create(tag);
    const canvas = {
      getContext: () => canvasAvailable ? { fillRect() {}, drawImage() {} } : null,
      toBlob(callback, type, quality) {
        const dimensions = { width: canvas.width, height: canvas.height, type, quality };
        encodes.push(dimensions);
        const size = encodedBytes(dimensions);
        callback({ type, size, data_base64: Buffer.alloc(size, 7).toString("base64") });
      },
    };
    return canvas;
  };
  return { encodes, reads };
}

test("390px side-note 400 exposes the filename and reason and retains its draft attachments", async () => {
  const h = harness({ phone: true });
  loadChat(h);
  loadComposerImages(h, 390);
  h.context.turns.set("open-session", {});
  h.context.syncStopButton();
  h.elements.file.files = [{ name: "phone.jpg", type: "image/jpeg", size: 4, data_base64: "cGhvdG8=" }];
  await h.dispatch(h.elements.file, "change").done;
  const draft = h.elements.prompt.value, image = h.context.pendingImages[0];
  h.context.fetch = async (_url, options) => {
    assert.equal(options.method, "POST");
    return response({ error: 'image "phone.jpg" is rejected' }, 400);
  };
  await h.dispatch(h.elements.sidenote, "click").done;
  const error = h.elements.msgs.querySelector(".err");
  assert.ok(error && !error.hidden, "a rejected note needs a visible error bubble");
  assert.match(error.textContent, /side note failed.*phone\.jpg.*400.*rejected/);
  assert.equal(h.elements.prompt.value, draft);
  assert.equal(h.context.pendingImages[0], image);
  assert.equal(h.elements.sidenote.disabled, false);
  assert.equal(h.context.turns.has("open-session"), true);
});

for (const type of ["image/heic", "image/heif", "", "application/octet-stream"]) {
  test(`390px ${type || "empty MIME"} photo becomes a bounded JPEG in the side-note payload`, async () => {
    const h = harness({ phone: true });
    loadChat(h);
    loadComposerImages(h, 390);
    const codec = mockImageCodec(h);
    h.elements.file.files = [{ name: "camera.heic", type, size: 5, data_base64: "cGhvdG8=" }];
    await h.dispatch(h.elements.file, "change").done;
    assert.equal(codec.encodes.length, 1, "unsupported MIME must be re-encoded");
    assert.deepEqual(codec.encodes[0], { width: 2048, height: 1536, type: "image/jpeg", quality: 0.85 });
    const image = h.context.pendingImages[0];
    assert.equal(image.filename, "camera.jpg");
    assert.equal(Buffer.from(image.data_base64, "base64").length, 4096);
    await h.context.sendSideNote();
    const submitted = h.requests.find(({ method, path }) => method === "POST" && path.endsWith("/side-notes"));
    assert.deepEqual(submitted.body.images, [plain(image)]);
    assert.match(submitted.body.text, /\[\[image:camera\.jpg\]\]/);
  });
}

test("390px a synthetic image above 10 MiB is repeatedly downsampled until its JPEG fits", async () => {
  const h = harness({ phone: true });
  loadChat(h);
  loadComposerImages(h, 390);
  const codec = mockImageCodec(h, { width: 8000, height: 6000,
    encodedBytes: ({ width, height }) => width * height * 4 });
  const data = Buffer.alloc(10 * 1024 * 1024 + 1, 9);
  h.elements.file.files = [{ name: "large.png", type: "image/png", size: data.length, data_base64: data.toString("base64") }];
  await h.dispatch(h.elements.file, "change").done;
  assert.ok(codec.encodes.length > 1, "an oversized first JPEG must trigger another smaller encoding");
  for (let i = 0; i < codec.encodes.length; i++) {
    const encoded = codec.encodes[i];
    assert.ok(Math.max(encoded.width, encoded.height) <= 2048);
    assert.equal(encoded.type, "image/jpeg");
    assert.equal(encoded.quality, 0.85);
    if (i) assert.ok(encoded.width < codec.encodes[i - 1].width && encoded.height < codec.encodes[i - 1].height);
  }
  const image = h.context.pendingImages[0];
  assert.equal(image.filename, "large.jpg");
  assert.ok(Buffer.from(image.data_base64, "base64").length <= 10 * 1024 * 1024);
  await h.context.sendSideNote();
  assert.deepEqual(h.requests.find(({ method }) => method === "POST").body.images, [plain(image)]);
});

for (const width of [390, 1280]) {
  test(`${width}px compliant JPEG and PNG keep their bytes and expose filenames in the composer`, async () => {
    const h = harness({ phone: width <= 700 });
    loadChat(h);
    loadComposerImages(h, width);
    const codec = mockImageCodec(h);
    const files = [{ name: "same.jpg", type: "image/jpeg", data_base64: "AQIDBA==", size: 4 },
      { name: "same.png", type: "image/png", data_base64: "BQYHCA==", size: 4 }];
    h.elements.file.files = files;
    await h.dispatch(h.elements.file, "change").done;
    assert.deepEqual(codec.encodes, [], "compliant images must avoid canvas");
    assert.deepEqual(plain(h.context.pendingImages), files.map(({ name, data_base64 }) => ({ filename: name, data_base64 })));
    assert.ok(h.elements.attachments && !h.elements.attachments.hidden, "selected attachments need visible composer feedback");
    assert.match(h.elements.attachmentcount.textContent, /2.*same\.jpg.*same\.png/);
    assert.match(h.elements.attachmentnames.textContent, /same\.jpg/);
    assert.match(h.elements.attachmentnames.textContent, /same\.png/);
    assert.equal(shellPathTo("attachments").at(-2).id, "composer");
    assert.equal(responsiveRule("#attachments", width <= 700).position, "absolute", "feedback must leave the existing composer grid intact");
    await h.context.sendSideNote();
    assert.deepEqual(h.requests.find(({ method }) => method === "POST").body.images,
      files.map(({ name, data_base64 }) => ({ filename: name, data_base64 })));
    assert.equal(h.elements.attachments.hidden, true, "successful sends must clear attachment feedback");
  });
}

test("deleting an image marker detaches the upload and its composer status", async () => {
  const h = harness();
  loadChat(h);
  loadComposerImages(h, 1280);
  mockImageCodec(h);
  h.elements.file.files = [{ name: "one.png", type: "image/png", data_base64: "AQIDBA==", size: 4 },
    { name: "two.png", type: "image/png", data_base64: "BQYHCA==", size: 4 }];
  await h.dispatch(h.elements.file, "change").done;
  assert.match(h.elements.attachmentcount.textContent, /2.*one\.png.*two\.png/);
  // Only the marker keeps an image attached, so deleting that line is a delete
  // gesture the status row and the stored draft must follow.
  h.elements.prompt.value = h.elements.prompt.value.replace("[[image:two.png]]", "").trimEnd();
  // The prompt's input listener runs these two in this order; the harness has
  // no prompt-history recorder, so the delete gesture is applied directly.
  h.context.prunePendingImages();
  h.context.persistDraft();
  assert.deepEqual(plain(h.context.pendingImages).map(({ filename }) => filename), ["one.png"]);
  assert.match(h.elements.attachmentcount.textContent, /^已选 1 张图片 · one\.png$/);
  assert.doesNotMatch(h.elements.attachmentnames.textContent, /two\.png/);
});

for (const failure of ["read", "decode", "canvas", "type", "empty", "limit"]) {
  test(`390px ${failure} attachment failure is visible with its filename and keeps earlier images`, async () => {
    const h = harness({ phone: true });
    loadChat(h);
    loadComposerImages(h, 390);
    mockImageCodec(h, { decodeError: failure === "decode", canvasAvailable: failure !== "canvas" });
    const count = failure === "limit" ? 10 : 1;
    const earlier = Array.from({ length: count }, (_, i) => ({ filename: `old-${i}.png`, data_base64: "b2xk" }));
    h.context.pendingImages = earlier.slice();
    h.elements.file.files = [{ name: failure === "type" ? "bad.txt" : "bad.heic",
      type: failure === "type" ? "text/plain" : "image/heic", size: 4,
      data_base64: failure === "empty" ? "" : "AQIDBA==", readError: failure === "read" ? "file read denied" : "" }];
    await h.dispatch(h.elements.file, "change").done;
    const error = h.elements.msgs.querySelector(".err");
    assert.ok(error && !error.hidden, `${failure} must create a visible error bubble`);
    assert.match(error.textContent, /bad\.(heic|txt)/);
    assert.match(error.textContent, /denied|解码|canvas|图片类型|内容|10/);
    assert.deepEqual(plain(h.context.pendingImages), earlier);
  });
}

for (const width of [390, 700, 1280]) {
  test(`${width}px image selection and paste travel with a side-note without stopping the turn`, async () => {
    const h = harness({ phone: width <= 700 });
    loadChat(h);
    const pickerClicks = loadComposerImages(h, width);
    h.context.turns.set("open-session", {});
    h.context.syncStopButton();
    h.elements.prompt.value = "look at these";
    assert.equal(h.elements.sidenote.classList.contains("show"), true);
    assert.equal(h.elements.img.disabled, false);
    assert.equal(responsiveRule("#img", width <= 700)["grid-area"], "image");
    assert.equal(responsiveRule("#img::before", width <= 700).content, '"+"');
    assert.match(html, /<input id="file" type="file" accept="image\/\*" multiple hidden>/);
    await h.dispatch(h.elements.img, "click").done;
    assert.equal(pickerClicks(), 1);
    h.elements.file.files = [
      { name: "image.png", type: "image/png", data_base64: "Zmlyc3Q=" },
      { name: "second.jpg", type: "image/jpeg", data_base64: "c2Vjb25k" },
    ];
    await h.dispatch(h.elements.file, "change").done;
    assert.equal(h.elements.file.value, "");
    assert.equal(h.context.pendingImages.length, 2);
    assert.equal(h.elements.prompt.value, "look at these\n[[image:image.png]]\n[[image:second.jpg]]");
    const pasted = { name: "image.png", type: "image/png", data_base64: "cGFzdGU=" };
    const paste = h.dispatch(h.elements.prompt, "paste", {
      clipboardData: {
        items: [{ kind: "file", type: "image/png", getAsFile: () => pasted }],
        files: [pasted], getData: () => "",
      },
    });
    await paste.done;
    assert.equal(paste.event.prevented, true);
    const images = [
      { filename: "image.png", data_base64: "Zmlyc3Q=" },
      { filename: "second.jpg", data_base64: "c2Vjb25k" },
      { filename: "image-2.png", data_base64: "cGFzdGU=" },
    ];
    assert.deepEqual(plain(h.context.pendingImages), images);
    assert.equal(h.requests.length, 0, "adding images must not send or stop a turn");
    const text = "look at these\n[[image:image.png]]\n[[image:second.jpg]]\n[[image:image-2.png]]";
    assert.equal(h.elements.prompt.value, text);
    await h.dispatch(h.elements.sidenote, "click").done;
    assert.deepEqual(h.requests, [
      { path: "/sessions/open-session/side-notes", method: "POST", body: { text, images } },
      { path: "/sessions/open-session/side-notes", method: "GET", body: null },
    ]);
    assert.equal(h.context.turns.has("open-session"), true);
    assert.equal(h.elements.send.textContent, "⏹");
    assert.equal(h.elements.prompt.value, "");
    assert.equal(h.context.pendingImages.length, 0);
    assert.equal(h.drafts.has(h.context.draftKey("open-session")), false);
  });
}

test("desktop image selection retains the main composer send payload", async () => {
  const h = harness();
  loadComposerImages(h, 1280);
  h.elements.prompt.value = "look at this";
  h.elements.file.files = [{ name: "shot.png", type: "image/png", data_base64: "c2hvdA==" }];
  await h.dispatch(h.elements.file, "change").done;
  await h.context.send();
  const submitted = h.requests.find(({ path }) => path.endsWith("/turns/stream"));
  assert.deepEqual(submitted.body, {
    prompt: "look at this\n[[image:shot.png]]", confirm: true,
    images: [{ filename: "shot.png", data_base64: "c2hvdA==" }],
  });
  assert.equal(h.elements.prompt.value, "");
  assert.equal(h.context.pendingImages.length, 0);
});

function loadComposerShortcuts(h) {
  Object.assign(h.context, { sideNoteBusy: false, holdLayout: (_, apply) => apply() });
  for (const [start, end] of [
    ["function syncStopButton(", "// Transient note through"],
    ["async function sendSideNote(", "async function stopTurn("],
    ['$("prompt").addEventListener("keydown"', '$("prompt").addEventListener("click"'],
  ]) vm.runInContext(between(start, end), h.context);
  const submissions = [];
  for (const name of ["send", "sendSideNote", "stopTurn", "abortEvents"]) {
    const submit = h.context[name];
    h.context[name] = () => {
      const done = submit();
      submissions.push({ name, done });
      return done;
    };
  }
  return {
    submissions,
    async press(extra) {
      const press = h.dispatch(h.elements.prompt, "keydown", { key: "Enter", ...extra });
      await Promise.all(submissions.map(({ done }) => done));
      return press.event;
    },
  };
}

for (const modifier of ["metaKey", "ctrlKey"]) {
  test(`idle desktop ${modifier}+Enter uses ordinary send and preserves payload bytes`, async () => {
    const h = harness(), keys = loadComposerShortcuts(h);
    const draft = "  send this\nwith whitespace  ";
    h.elements.prompt.value = draft;
    h.context.persistDraft();
    const press = await keys.press({ [modifier]: true });
    assert.equal(press.prevented, true);
    assert.deepEqual(keys.submissions.map(({ name }) => name), ["send", "abortEvents"]);
    const turns = h.requests.filter(({ path }) => path.endsWith("/turns/stream"));
    assert.equal(turns.length, 1);
    assert.equal(turns[0].path, "/sessions/open-session/turns/stream");
    assert.equal(turns[0].method, "POST");
    assert.equal(turns[0].body.prompt, draft);
    assert.equal(h.requests.some(({ path }) => path.endsWith("/side-notes")), false);
    assert.equal(h.elements.prompt.value, "");
    assert.equal(h.drafts.has(h.context.draftKey("open-session")), false);
  });

  for (const state of ["live", "replay", "recovering", "server", "remote", "task"]) {
    test(`running desktop ${modifier}+Enter queues a side note (${state})`, async () => {
      const h = harness(), keys = loadComposerShortcuts(h);
      if (state === "live") h.context.turns.set("open-session", {});
      if (state === "replay") Object.assign(h.context, { eventActive: true, eventSession: "open-session" });
      if (state === "recovering") Object.assign(h.context, { staleSession: "open-session", staleDone: true });
      if (state === "server") Object.assign(h.context, { turnRunning: true, turnRunningAt: 1000 });
      if (state === "remote") Object.assign(h.context, { remoteTurnPid: "123", remoteTurnAt: 1000, REMOTE_RUNNING_TTL_MS: 30000 });
      if (state === "task") {
        const owner = h.context.updateExecutionModel({ kind: "activity" });
        h.context.updateExecutionModel({ kind: "task", owner, slot: "worker", summary: { taskStates: [["worker", true]], busy: null } });
      }
      const before = h.context.executionState();
      assert.equal(h.context.isTurnRunning(), true);
      h.context.syncStopButton();
      assert.equal(h.elements.sidenote.getAttribute("aria-hidden"), "false");
      h.elements.prompt.value = "  steer left  ";
      h.context.persistDraft();
      const press = await keys.press({ [modifier]: true });
      assert.equal(press.prevented, true);
      assert.deepEqual(keys.submissions.map(({ name }) => name), ["sendSideNote"]);
      assert.deepEqual(h.requests, [
        { path: "/sessions/open-session/side-notes", method: "POST", body: { text: "steer left" } },
        { path: "/sessions/open-session/side-notes", method: "GET", body: null },
      ]);
      assert.deepEqual(h.context.executionState(), before, "queuing a note must preserve the active turn");
      assert.equal(h.context.isTurnRunning(), true);
      assert.equal(h.elements.send.textContent, "⏹");
      assert.equal(h.elements.prompt.value, "");
      assert.equal(h.elements.sidenote.disabled, true);
      assert.equal(h.drafts.has(h.context.draftKey("open-session")), false);
      assert.equal(h.notes.at(-1), "side note queued — applies at the next model request");
    });
  }

  for (const running of [false, true]) for (const draft of ["", " \t\n "]) {
    test(`desktop ${modifier}+Enter rejects ${JSON.stringify(draft)} while ${running ? "running" : "idle"}`, async () => {
      const h = harness(), keys = loadComposerShortcuts(h);
      if (running) h.context.turns.set("open-session", {});
      h.elements.prompt.value = draft;
      h.context.persistDraft();
      const press = await keys.press({ [modifier]: true });
      assert.equal(press.prevented, true);
      assert.deepEqual(keys.submissions.map(({ name }) => name), [running ? "sendSideNote" : "send"]);
      assert.deepEqual(h.requests, []);
      assert.equal(h.elements.prompt.value, draft);
      assert.equal(h.drafts.get(h.context.draftKey("open-session")), draft);
      assert.equal(h.context.sideNoteBusy, false);
      assert.equal(h.elements.sidenote.disabled, true);
      assert.equal(h.context.isTurnRunning(), running);
    });
  }

  test(`running desktop ${modifier}+Enter leaves a busy side-note channel untouched`, async () => {
    const h = harness(), keys = loadComposerShortcuts(h);
    h.context.turns.set("open-session", {});
    h.context.sideNoteBusy = true;
    h.context.syncStopButton();
    const images = h.context.pendingImages = [{ filename: "draft.png", data_base64: "image" }];
    h.elements.prompt.value = "keep this draft";
    h.context.persistDraft();
    const before = h.context.executionState();
    const press = await keys.press({ [modifier]: true });
    assert.equal(press.prevented, true);
    assert.deepEqual(keys.submissions.map(({ name }) => name), ["sendSideNote"]);
    assert.deepEqual(h.requests, []);
    assert.deepEqual(h.notes, []);
    assert.deepEqual(h.context.executionState(), before);
    assert.equal(h.elements.prompt.value, "keep this draft");
    assert.equal(h.drafts.get(h.context.draftKey("open-session")), "keep this draft");
    assert.equal(h.context.pendingImages, images);
    assert.equal(h.elements.sidenote.disabled, true);
  });
}

for (const extra of [
  {}, { shiftKey: true }, { key: "Escape" },
  { metaKey: true, isComposing: true }, { ctrlKey: true, keyCode: 229 },
]) for (const running of [false, true]) test(`desktop other keys retain their behavior while ${running ? "running" : "idle"}: ${JSON.stringify(extra)}`, async () => {
  const h = harness(), keys = loadComposerShortcuts(h);
  if (running) h.context.turns.set("open-session", {});
  h.elements.prompt.value = "keep this draft";
  const press = await keys.press(extra);
  assert.equal(press.prevented, false);
  assert.deepEqual(keys.submissions, []);
  assert.deepEqual(h.requests, []);
  assert.equal(h.elements.prompt.value, "keep this draft");
});

test("desktop side-note queue lists waiting notes and clears after drain", async () => {
  const h = harness();
  loadChat(h);
  h.sideNotes.push({ from: "user", content: "steer left", ts: 1 });
  h.sideNotes.push({ from: "lead", content: "check tests", ts: 2 });
  await h.context.refreshSideNotes();
  assert.equal(h.elements.sidequeue.hidden, false);
  assert.equal(h.elements.sidequeuecount.textContent, "2 条 side note 等待发送");
  const rows = h.elements.sidequeuelist.children;
  assert.equal(rows.length, 2);
  assert.equal(rows[0].children[0].textContent, "你");
  assert.equal(rows[0].querySelector(".side-note-text").textContent, "steer left");
  assert.equal(rows[0].querySelector(".message-time").getAttribute("datetime"), "1970-01-01T00:00:01.000Z");
  assert.equal(rows[1].children[0].textContent, "lead");
  assert.equal(rows[1].children[1].textContent, "check tests");
  // The turn child drained the queue: the next sample hides the panel instead
  // of leaving stale "waiting" rows on screen.
  h.sideNotes.length = 0;
  await h.context.refreshSideNotes();
  assert.equal(h.elements.sidequeue.hidden, true);
  assert.equal(h.elements.sidequeuelist.children.length, 0);
});

test("phone user rows and side-note CSS retain their geometry and state rules", () => {
  const row = responsiveRule(".user-msg-row", true);
  assert.equal(row.display, "flex");
  assert.equal(row["align-self"], "flex-end");
  assert.equal(row["max-width"], "94%");
  assert.equal(row.gap, "7px");
  const bubble = responsiveRule(".user-msg-row > .msg.rewindable", true);
  assert.equal(bubble["max-width"], "none");
  assert.equal(bubble["min-width"], "0");
  assert.equal(bubble.cursor, "default");
  const rewind = responsiveRule(".user-msg-row > .rewind-action", true);
  assert.equal(rewind.display, "inline-flex");
  assert.equal(rewind.width, "34px");
  assert.equal(rewind.height, "34px");
  assert.equal(responsiveRule("#composer", true)["grid-template-columns"], "42px minmax(0,1fr) 42px");
  assert.equal(responsiveRule("#composer", true)["grid-template-areas"], '"image prompt send"');
  const ready = responsiveRule("#composer.side-note-ready", true);
  assert.equal(ready["grid-template-columns"], "42px minmax(0,1fr) 58px 42px");
  assert.equal(ready["grid-template-areas"], '"image prompt sidenote send"');
  assert.equal(responsiveRule("#sidenote", true).display, "none");
  const note = responsiveRule("#sidenote.show", true);
  assert.equal(note.display, "inline-flex");
  assert.equal(note["grid-area"], "sidenote");
  assert.equal(note.height, "42px");
  assert.equal(note["border-radius"], "999px");
  const prompt = responsiveRule("#prompt", true);
  assert.equal(prompt["min-height"], "40px");
  assert.equal(prompt["font-size"], "16px");
  assert.equal(prompt["max-height"], "calc(var(--app-height, 100vh) * .38)");
});

test("short-thinking early repaint: real send paints and saves its first chunk's 250ms rate before thinking_done", async () => {
  const thought = "The status bar rate removal worker (task_03504bdf97f1481fba03b62252ab9ef4) is completed. Let me collect it with task_wait.";
  const h = harness({ phone: true });
  loadChat(h);
  vm.runInContext(between("function toolArgsOf(", "const FOLD_ROLE_LABELS"), h.context);
  vm.runInContext(between("function createLiveActivity(", "// The three override picks"), h.context);
  let pendingRead = null;
  const fetch = h.context.fetch;
  h.context.fetch = async (url, options) => {
    if (!new URL(url).pathname.endsWith("/turns/stream")) return fetch(url, options);
    return { ...response({}), body: { getReader: () => ({
      read: () => new Promise((resolve) => { pendingRead = resolve; }), cancel() {},
    }) } };
  };
  h.context.addAnswerCopy = () => {};
  const settle = async () => { for (let i = 0; i < 24; i++) await Promise.resolve(); };
  const frame = async (text) => {
    assert.ok(pendingRead, "the real send path did not reach its SSE reader");
    const resolve = pendingRead;
    pendingRead = null;
    resolve({ done: false, value: Buffer.from(text) });
    await settle();
  };
  assert.equal(h.stored.get("serve.rates"), undefined);
  h.elements.prompt.value = "show thinking rate";
  const pending = h.context.send();
  await settle();
  await frame('event: thinking_start\ndata: \n\nevent: thinking\ndata: ' + JSON.stringify({ text: thought }) + '\n\n');
  h.advance(50);
  const summary = h.elements.msgs.querySelector("summary");
  assert.equal(summary.textContent, "thinking… · ~31 tok @ 124 tok/s");
  h.advance(200);
  assert.equal(summary.textContent, "thinking… · ~31 tok @ 124 tok/s", "the first chunk waited for phase completion or another chunk");
  assert.equal(h.context.turns.has(h.context.sessionId), true);
  assert.doesNotMatch(h.elements.msgs.querySelector(".pending").textContent, /tok/);
  const serialized = h.stored.get("serve.rates");
  assert.ok(serialized);
  await frame('event: thinking_done\ndata: \n\n');
  assert.equal(summary.textContent, "thinking · ~31 tok @ 124 tok/s");
  assert.equal(h.stored.get("serve.rates"), serialized);
  const legacyThought = "Legacy thinking with no timing sample.";
  await frame('event: thinking_start\ndata: \n\nevent: thinking\ndata: ' + JSON.stringify({ text: legacyThought }) + '\n\nevent: thinking_done\ndata: \n\n');
  h.advance(250);
  assert.deepEqual(h.elements.msgs.querySelectorAll("summary").filter((item) => item.textContent.startsWith("thinking")).map((item) => item.textContent), [
    "thinking · ~31 tok @ 124 tok/s", "thinking · ~10 tok @ 40.0 tok/s",
  ], "a completed same-tick phase lost its 250ms rate");
  await frame('event: done\ndata: \n\n');
  await pending;
  const phase2Key = Object.keys(JSON.parse(h.stored.get("serve.rates")))
    .find((key) => !Object.hasOwn(JSON.parse(serialized), key));
  const serializedPhases = JSON.stringify({
    ...JSON.parse(serialized),
    [phase2Key]: { structured: true, textKey: h.context.rateTextKey(legacyThought), rate: "~10 tok @ 40.0 tok/s" },
  });
  assert.equal(h.stored.get("serve.rates"), serializedPhases);
  const messages = [
    { role: "assistant", content: "", reasoning_content: thought },
    { role: "assistant", content: "", reasoning_content: legacyThought },
  ];
  const refreshed = h.document.createElement("div");
  for (const row of h.context.historyRowsOf(messages, messages.length, false).rows) h.context.renderHistoryRow(row, refreshed);
  const labels = ["thinking · ~31 tok @ 124 tok/s", "thinking · ~10 tok @ 40.0 tok/s"];
  assert.deepEqual(refreshed.querySelectorAll("summary").map((item) => item.textContent), labels);
  const cold = harness({ phone: true });
  loadChat(cold);
  cold.stored.set("serve.rates", serializedPhases);
  cold.context.Date = { now() { assert.fail("cold history must not invent a timing sample"); } };
  for (const row of cold.context.historyRowsOf(messages, messages.length, false).rows) cold.context.renderHistoryRow(row, cold.elements.msgs);
  assert.deepEqual(cold.elements.msgs.querySelectorAll("summary").map((item) => item.textContent), labels);
  assert.equal(cold.stored.get("serve.rates"), serializedPhases);
});

for (const [phone, width] of [[true, 320], [true, 375], [true, 700], [false, 1280]]) {
  test((phone ? "phone" : "desktop") + " width " + width + " omits speed metadata during live output, completion and history", async () => {
    const h = harness({ phone });
    loadChat(h);
    vm.runInContext(between("function toolArgsOf(", "const FOLD_ROLE_LABELS"), h.context);
    vm.runInContext(between("function createLiveActivity(", "// The three override picks"), h.context);
    h.context.window.innerWidth = width;
    let parent = null;
    for (const info of shellPathTo("msgs")) {
      const element = info.id === "msgs" ? h.elements.msgs : h.document.createElement(info.tag);
      element.id = info.id; element.className = info.className; element.hidden = info.hidden;
      for (const entry of info.style.split(";")) {
        const index = entry.indexOf(":");
        if (index >= 0) element.style[entry.slice(0, index).trim()] = entry.slice(index + 1).trim();
      }
      if (parent) parent.appendChild(element);
      if (info.tag === "body") h.document.body = element;
      parent = element;
    }
    let pendingRead = null;
    const fetch = h.context.fetch;
    h.context.fetch = async (url, options) => {
      if (!new URL(url).pathname.endsWith("/turns/stream")) return fetch(url, options);
      return { ...response({}), body: { getReader: () => ({
        read: () => new Promise((resolve) => { pendingRead = resolve; }),
        cancel() {},
      }) } };
    };
    h.context.addAnswerCopy = () => {};
    h.context.startStaleFollow = () => assert.fail("unexpected stale stream: " +
      JSON.stringify(h.elements.msgs.querySelectorAll(".err").map((element) => element.textContent)));
    const settle = async () => { for (let i = 0; i < 24; i++) await Promise.resolve(); };
    const frame = async (text) => {
      assert.ok(pendingRead, "the real send path did not reach its SSE reader");
      const resolve = pendingRead;
      pendingRead = null;
      resolve({ done: false, value: Buffer.from(text) });
      await settle();
    };
    h.elements.prompt.value = "phone prompt";
    const pending = h.context.send();
    await settle();
    // Several phases can share one network read before a browser paint.
    await frame('event: thinking_start\ndata: \n\nevent: thinking\ndata: {"text":"first thought"}\n\nevent: thinking_done\ndata: \n\nevent: thinking_start\ndata: \n\nevent: thinking\ndata: {"text":"second thought"}\n\nevent: thinking_done\ndata: \n\nevent: delta\ndata: {"delta":"live answer"}\n\n');
    await frame('event: rate\ndata: {"phase":"output","tokens":40,"elapsed_ms":2000}\n\n');
    // The fixture queues browser paint timers until its clock is advanced.
    h.advance(1000);
    assert.equal(h.elements.msgs.querySelectorAll(".turn-rate").length, 0);
    const thoughts = h.elements.msgs.querySelectorAll(".prog");
    assert.deepEqual(thoughts.map((thought) => thought.textContent), ["first thought", "second thought"]);
    h.elements.turnstatus.hidden = true;
    const status = h.elements.msgs.querySelector(".pending");
    assert.ok(status);
    assert.equal(status.textContent, "◌ Responding… · 0:01");
    assert.doesNotMatch(status.textContent, /tok/);
    assert.ok(status.classList.contains("msg") && status.classList.contains("asst"));
    const ancestors = [];
    for (let element = status; element; element = element.parentNode) {
      ancestors.push(element);
      assert.equal(element.hidden, false, "a hidden ancestor contains the processing status");
      assert.notEqual(element.id, "turnstatus");
      const selectors = [element.tagName, element.id ? "#" + element.id : "",
        ...element.className.split(/\s+/).filter(Boolean).map((name) => "." + name)].filter(Boolean);
      for (const selector of selectors) {
        const style = responsiveRule(selector, phone);
        assert.notEqual(style.display, "none", selector + " hides processing status");
        assert.notEqual(style.visibility, "hidden", selector + " hides processing status");
      }
      assert.notEqual(element.style.display, "none");
      assert.notEqual(element.style.visibility, "hidden");
    }
    assert.ok(ancestors.includes(h.elements.msgs));
    assert.ok(ancestors.includes(h.document.body));
    assert.equal(responsiveRule(".msg.asst", phone).background, "var(--panel)");
    assert.equal(responsiveRule(".msg.asst", phone).border, "1px solid var(--line)");
    assert.equal(responsiveRule(".turn", phone)["min-width"], "0");
    assert.equal(responsiveRule("#msgs", phone)["overflow-y"], "auto");
    await frame("event: done\ndata: \n\n");
    await pending;
    assert.equal(h.elements.msgs.querySelectorAll(".turn-rate").length, 0);
    const answer = Array.from(h.elements.msgs.querySelectorAll(".md")).find((node) => node.classList.contains("asst"));
    assert.equal(answer.textContent, "live answer");
    assert.ok(!answer.classList.contains("pending"));
    assert.equal(h.elements.msgs.querySelectorAll(".pending").length, 0);
    assert.deepEqual(h.elements.msgs.querySelectorAll(".prog"), thoughts, "completion lost a thinking body");

    // Rebuild canonical history from the same cache a refreshed page reads.
    const savedRates = h.stored.get("serve.rates");
    const history = h.document.createElement("div");
    for (const [index, content, reasoning] of [[0, "", "first thought"], [1, "live answer", "second thought"]]) {
      h.context.renderHistoryRow({
        message: { role: "assistant", content }, text: content, reasoning,
        historyIndex: index, identity: "answer-" + index, key: "canonical-" + index,
      }, history);
    }
    assert.equal(history.querySelectorAll(".turn-rate").length, 0);
    assert.equal(Array.from(history.querySelectorAll(".md")).find((node) => node.classList.contains("asst")).textContent, "live answer");
    assert.deepEqual(history.querySelectorAll(".prog").map((thought) => thought.textContent), ["first thought", "second thought"]);
    assert.doesNotMatch(history.textContent, /— tok\/s/);
    assert.equal(h.stored.get("serve.rates"), savedRates, "history rendering changed cached metrics");
  });
}

for (const [phone, width] of [[true, 320], [true, 375], [true, 700], [false, 1280]]) {
  test((phone ? "phone" : "desktop") + " width " + width + " displays thinking samples through the real send path and final SSE read", async () => {
    const h = harness({ phone });
    loadChat(h);
    vm.runInContext(between("function toolArgsOf(", "const FOLD_ROLE_LABELS"), h.context);
    vm.runInContext(between("function createLiveActivity(", "// The three override picks"), h.context);
    h.context.window.innerWidth = width;
    let pendingRead = null;
    const fetch = h.context.fetch;
    h.context.fetch = async (url, options) => {
      if (!new URL(url).pathname.endsWith("/turns/stream")) return fetch(url, options);
      return { ...response({}), body: { getReader: () => ({
        read: () => new Promise((resolve) => { pendingRead = resolve; }), cancel() {},
      }) } };
    };
    h.context.addAnswerCopy = () => {};
    const settle = async () => { for (let i = 0; i < 24; i++) await Promise.resolve(); };
    const frame = async (text) => {
      assert.ok(pendingRead, "the real send path did not reach its SSE reader");
      const resolve = pendingRead;
      pendingRead = null;
      resolve({ done: false, value: Buffer.from(text) });
      await settle();
    };
    h.elements.prompt.value = "phone thinking prompt";
    const pending = h.context.send();
    await settle();
    await frame('event: thinking_start\ndata: \n\nevent: thinking\ndata: {"text":"first thought","rate":{"phase":"reasoning","tokens":1647,"elapsed_ms":19107,"approximate":true}}\n\n');
    h.advance(100);
    const status = h.elements.msgs.querySelector(".pending");
    assert.equal(status.hidden, false);
    assert.equal(status.textContent, "◌ Thinking… · 0:00");
    assert.doesNotMatch(status.textContent, /tok/);
    assert.ok(status.classList.contains("msg") && status.classList.contains("asst"));
    assert.equal(h.elements.msgs.querySelector("summary").textContent, "thinking… · ~1647 tok @ 86.2 tok/s");
    // The next round ends in one network read with a terminal server sample.
    // No later thinking event or phase-clock tick can rescue its header.
    await frame('event: thinking_done\ndata: \n\nevent: tool\ndata: {"id":"lookup","name":"web_search","phase":"finished","ok":true}\n\nevent: thinking_start\ndata: \n\nevent: thinking\ndata: {"text":"second thought","rate":{"phase":"reasoning","tokens":431,"elapsed_ms":null,"approximate":true}}\n\nevent: thinking_done\ndata: \n\nevent: rate\ndata: {"phase":"reasoning","tokens":431,"elapsed_ms":7066}\n\nevent: done\ndata: \n\n');
    await pending;
    const labels = ["thinking · ~1647 tok @ 86.2 tok/s", "thinking · ~431 tok @ 61 tok/s"];
    const summaries = h.elements.msgs.querySelectorAll("summary").filter((summary) => summary.textContent.startsWith("thinking"));
    assert.deepEqual(summaries.map((summary) => summary.textContent), labels);
    for (const summary of summaries) {
      assert.equal(summary.hidden, false);
      assert.equal(summary.parentNode.parentNode.hidden, false);
      assert.notEqual(responsiveRule("summary", phone).display, "none");
      assert.ok(summary.parentNode.parentNode.classList.contains("msg"));
    }
    const history = h.document.createElement("div");
    for (const [index, reasoning] of ["first thought", "second thought"].entries()) {
      h.context.renderHistoryRow({
        message: { role: "assistant", content: "" }, text: "", reasoning,
        historyIndex: index, identity: "thought-" + index, key: "canonical-" + index,
      }, history);
    }
    assert.deepEqual(history.querySelectorAll("summary").map((summary) => summary.textContent), labels);
    assert.deepEqual(history.querySelectorAll(".prog").map((thought) => thought.textContent), ["first thought", "second thought"]);
    assert.doesNotMatch(history.textContent, /— tok\/s/);
  });
}
