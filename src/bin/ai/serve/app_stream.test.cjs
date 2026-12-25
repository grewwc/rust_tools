// Run with: node --test src/bin/ai/serve/app_stream.test.cjs
// Execute the embedded stream state and dispatch, rather than a second renderer.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { loadReplyReferenceHelpers } = require("./app_reply_reference_fixture.cjs");
const html = fs.readFileSync(process.env.ASERVE_TEST_APP_HTML || path.join(__dirname, "app.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

function loadProxyBackendCatalog(context) {
  const start = script.indexOf("// BEGIN subagent backend catalog");
  if (start < 0) return;
  context.store ??= { base: "" };
  vm.runInContext(script.slice(start, script.indexOf("// END subagent backend catalog", start)), context);
}

function rateNodes(root) {
  const found = [];
  const visit = (parent) => {
    for (const child of parent.children || []) {
      if (child.dataset?.turnRate && !child.hidden) found.push(child);
      visit(child);
    }
  };
  visit(root);
  return found;
}

function nodeList(nodes = []) {
  const list = {
    ...nodes, length: nodes.length,
    item(index) { return this[index] ?? null; },
    forEach(callback, thisArg) { nodes.forEach((node, index) => callback.call(thisArg, node, index, list)); },
    [Symbol.iterator]() { return nodes[Symbol.iterator](); },
  };
  return list;
}

function structuredSubagents(tasks, text = "raw backend progress") {
  return { text, task_report: { schema: "ai.task-report", version: 1, operation: "subagent_progress", snapshot: true, tasks } };
}
function structuredTask(task_id, elapsed_ms, overrides = {}) {
  return { task_id, agent: task_id, model: "model", description: "task " + task_id, status: "running", active: true,
    elapsed_ms, progress: { phase: "working", latest_activity: "reading files", stale_for_ms: 0, sequence: 1 }, ...overrides };
}
function structuredIdentityRows(h) {
  return h.box.children.flatMap((card) => [...card.querySelectorAll(".task-block")]
    .map((block) => block.querySelector(".task-identity").textContent + " · " + block.querySelector(".task-status").textContent));
}
function assertTerminalTaskCards(root, task, failure, reason) {
  const cards = executionRecords(root).filter((card) => card.dataset.taskOutput === "true");
  assert.equal(cards.length, 2, "both the raw tool preview and dedicated task card are rendered");
  for (const card of cards) {
    const block = card.querySelector(".task-block"), status = block.querySelector(".task-status");
    assert.equal(status.textContent, task.status + " 12s", "the terminal header retains its status and duration");
    assert.equal(block.dataset.state, failure ? "failed" : "cancelled");
    assert.equal(status.dataset.state, block.dataset.state);
    assert.equal(card.dataset.executionException, String(failure));
    const reasonRow = block.querySelector(failure ? ".task-error" : ".task-cancel-reason");
    if (reason) assert.equal(reasonRow?.textContent, (failure ? "Failure reason: " : "Cancellation reason: ") + reason);
    else assert.equal(reasonRow, null);
    if (failure) assert.equal(block.querySelector(".task-cancel-reason"), null);
    else {
      assert.equal(block.querySelector(".task-error"), null);
      assert.ok(!block.textContent.includes("Failure reason:"));
      assert.ok([block, ...descendants(block)].every((node) => node.dataset.state !== "failed"
        && !node.classList.contains("failed") && !node.classList.contains("error") && !node.classList.contains("err")));
    }
  }
}

// Most fixtures predate the typed rate frame. Translate only their fixture
// input at the test boundary so the renderer is exercised through the current
// structured protocol, never through the retired terminal-footer parser.
function legacyRateNumber(text) {
  const value = String(text).trim().replace(/^~/, "");
  const suffix = value.at(-1)?.toLowerCase();
  const multiplier = suffix === "k" ? 1_000 : suffix === "m" ? 1_000_000 : 1;
  const number = Number(multiplier === 1 ? value : value.slice(0, -1));
  return Number.isFinite(number) && number > 0 ? number * multiplier : null;
}
function legacyRateSamples(value) {
  const clean = String(value).replace(/\x1b\[[0-?]*[ -/]*[@-~]/g, "").trim();
  const prefix = "↳ speed";
  if (!clean.startsWith(prefix)) return [];
  const payload = clean.slice(prefix.length).trim().replace(/^·\s*/, "");
  return payload.split(" · ").flatMap((segment) => {
    const first = segment.indexOf(" ");
    const marker = segment.indexOf(" tok @ ");
    if (first < 1 || marker < first) return [];
    const phase = segment.slice(0, first);
    if (phase !== "reasoning" && phase !== "output" && phase !== "generation") return [];
    const tokensText = segment.slice(first + 1, marker);
    const tokens = legacyRateNumber(tokensText);
    if (!tokens) return [];
    const rate = legacyRateNumber(segment.slice(marker + " tok @ ".length).replace(" tok/s", ""));
    return [{ phase, tokens, elapsed_ms: rate ? Math.round(tokens * 1000 / rate) : null,
      approximate: tokensText.startsWith("~") }];
  });
}
function structuredFixtureEvents(kind, value) {
  if ((kind === "" || kind === "progress") && typeof value === "string") {
    const samples = legacyRateSamples(value);
    return samples.length ? samples.map((sample) => ["rate", sample]) : [[kind, value]];
  }
  if (kind === "thinking" && value && typeof value === "object" && typeof value.rate === "string") {
    const sample = legacyRateSamples("↳ speed · reasoning " + value.rate)[0];
    return [[kind, { ...value, rate: sample || null }]];
  }
  return [[kind, value]];
}
function structuredFixtureFrame(frame) {
  return String(frame).split("\n\n").flatMap((block) => {
    const lines = block.split("\n");
    const event = lines.find((line) => line.startsWith("event: "))?.slice(7) || "";
    const dataIndex = lines.findIndex((line) => line.startsWith("data: "));
    if (dataIndex < 0) return [block];
    const data = lines[dataIndex].slice(6);
    const rates = event ? [] : legacyRateSamples(data);
    if (rates.length) return rates.map((rate) => "event: rate\ndata: " + JSON.stringify(rate));
    if (event === "thinking") {
      try {
        const value = JSON.parse(data);
        if (typeof value.rate === "string") {
          const sample = legacyRateSamples("↳ speed · reasoning " + value.rate)[0];
          lines[dataIndex] = "data: " + JSON.stringify({ ...value, rate: sample || null });
        }
      } catch (_) {}
    }
    return [lines.join("\n")];
  }).join("\n\n");
}

function descendants(parent) {
  return (parent.children || []).flatMap((child) => [child, ...descendants(child)]);
}

// Phase assertions still inspect the original inner records after grouping.
function executionRecords(parent) {
  return descendants(parent).filter((child) => child.summary && !child.classList.contains("execution-group"));
}

function fixtureFold(createNode, title, text, parent, key) {
  const box = createNode(), details = createNode(), summary = createNode(), body = createNode();
  box.className = "msg asst";
  details.tagName = "DETAILS"; details.open = false; details.dataset.foldKey = key || "fixture:" + descendants(parent).length;
  summary.tagName = "SUMMARY"; summary.textContent = title;
  body.className = "prog"; body.textContent = text;
  details.appendChild(summary); details.appendChild(body); box.appendChild(details); parent.appendChild(box);
  box.summary = summary; box.body = body; box.details = details;
  return { box, body, set(label, value) { summary.textContent = label; body.textContent = value; } };
}

function streamHarness({ activityOnly = false, phone = false, storage = new Map(), realThinking = false, phaseClock = false, clockStart = 1000 } = {}) {
  const timers = [];
  const box = {
    children: [], isConnected: true, scrollTop: 0, scrollHeight: 0,
    appendChild(node) { if (!this.children.includes(node)) this.children.push(node); node.parentNode = this; return node; },
    insertBefore(node, before) {
      if (before && before.parentNode !== this) throw new Error("foreign insertion anchor");
      if (node.parentNode && node.parentNode !== this) node.remove();
      this.children = this.children.filter((child) => child !== node);
      const index = this.children.indexOf(before);
      this.children.splice(index < 0 ? this.children.length : index, 0, node);
      node.parentNode = this;
    },
    querySelectorAll(selector) { return nodeList(descendants(this).filter((child) => child.matches?.(selector))); },
    querySelector(selector) { return this.querySelectorAll(selector).item(0); },
  };
  function node() {
    const classes = new Set();
    let text = "", markup = "";
    const clearChildren = () => {
      for (const child of item.children) child.parentNode = null;
      item.children = [];
    };
    const item = { children: [], dataset: {}, hidden: false,
      get className() { return [...classes].join(" "); },
      set className(value) { classes.clear(); value.split(/\s+/).filter(Boolean).forEach((name) => classes.add(name)); },
      get textContent() { return text + markup + item.children.map((child) => child.textContent).join(""); },
      set textContent(value) { clearChildren(); text = String(value); markup = ""; },
      get innerHTML() { return markup; },
      set innerHTML(value) { clearChildren(); markup = String(value); text = ""; },
      get lastElementChild() { return item.children.at(-1) || null; },
      get previousElementSibling() { return item.parentNode?.children[item.parentNode.children.indexOf(item) - 1] || null; },
      get nextElementSibling() { return item.parentNode?.children[item.parentNode.children.indexOf(item) + 1] || null; },
      appendChild(child) { child.remove(); item.children.push(child); child.parentNode = item; return child; },
      insertBefore(child, before) {
        if (child === before) return child;
        if (before && before.parentNode !== item) throw new Error("foreign insertion anchor");
        child.remove();
        const index = before ? item.children.indexOf(before) : item.children.length;
        item.children.splice(index, 0, child); child.parentNode = item;
        return child;
      },
      addEventListener() {},
      matches(selector) { return selector.startsWith(".")
        ? selector.slice(1).split(".").every((name) => classes.has(name))
        : item.tagName === selector.toUpperCase(); },
      querySelector(selector) { return item.querySelectorAll(selector)[0] || null; },
      querySelectorAll(selector) { return descendants(item).filter((child) => child.matches?.(selector)); }, classList: {
      add: (name) => classes.add(name), remove: (name) => classes.delete(name), contains: (name) => classes.has(name),
    }, get isConnected() {
      for (let owner = item; owner; owner = owner.parentNode) if (owner === box) return box.isConnected;
      return false;
    },
    remove() {
      if (item.parentNode) item.parentNode.children = item.parentNode.children.filter((child) => child !== item);
      item.parentNode = null;
    } };
    return item;
  }
  const clock = { now: clockStart }, intervals = new Map(), listeners = new Map(), observers = [];
  let intervalId = 0;
  const listen = (type, fn) => listeners.set(type, (listeners.get(type) || []).concat(fn));
  const document = { hidden: false, body: box, addEventListener: listen, createElement: () => node() };
  const context = vm.createContext({
    box, sid: "s", sessionId: "s", sendBase: "", finished: false, turnError: false, document, $: () => box,
    historyLoadSeq: 0,
    turns: new Map(), liveEntry: {},
    Date: { now: () => clock.now }, performance: { now: () => clock.now }, isPhoneLayout: () => phone,
    localStorage: {
      getItem: (key) => storage.get(key) || null,
      setItem: (key, value) => storage.set(key, value),
    },
    LIVE_STALL_MS: Number(/const LIVE_STALL_MS = (\d+)/.exec(script)[1]),
    stallDelay: () => context.LIVE_STALL_MS, stallReason: () => "stream stalled",
    REPLAY_TAIL_EVENTS: Number(/const REPLAY_TAIL_EVENTS = (\d+)/.exec(script)[1]),
    runEpoch: 0, eventFailures: 0, confirmPollSeq: 0, eventStreamEnded: false, eventStreamFailed: false,
    turnRunningPid: 0, endedTurnPid: 0,
    remoteTurnPid: "", remoteTurnAt: 0, REMOTE_RUNNING_TTL_MS: 30000,
    setTimeout: (fn, delay) => { timers.push(delay); return timers.length; }, clearTimeout() {},
    // Extracted slices may arm timers; the assertions drive them directly.
    setInterval(fn, delay) {
      if (!phaseClock) return 0;
      const id = ++intervalId; intervals.set(id, { fn, delay }); return id;
    },
    clearInterval(id) { intervals.delete(id); },
    shouldFollowOutput: () => false, followOutput() {}, reconcileTranscriptFollow() {}, closeProgressPhase() {},
    mutateTranscript(mutation) { mutation(); },
    renderMarkdown: (text) => text, decorateMath() {}, decorateAndLoad() {}, addAnswerCopy() {}, setAnswerDuration() {},
    showConfirm() {}, hideConfirm() {}, confirmShown: null, stopStaleFollow() {},
    addMsgMd(text, parent = box) {
      const item = context.document.createElement("div");
      item.className = "msg asst md"; item.innerHTML = text;
      return parent.appendChild(item);
    },
    addFold(title, text, parent = box, key) { return fixtureFold(node, title, text, parent, key); },
    window: { addEventListener: listen, matchMedia: () => ({ matches: !phone }) },
    MutationObserver: class { constructor(fn) { observers.push(fn); } observe() {} },
    ...(activityOnly ? {
      Date: { now: () => clock.now }, document,
      setInterval(fn, delay) { const id = ++intervalId; intervals.set(id, { fn, delay }); return id; },
      clearInterval(id) { intervals.delete(id); },
    } : {}),
  });
  context.addMsg = (role, text, cls, parent = box) => {
    const item = context.document.createElement("div");
    item.className = "msg " + cls;
    item.dataset.role = role;
    item.textContent = text;
    return parent.appendChild(item);
  };
  loadReplyReferenceHelpers(context, script);
  loadProxyBackendCatalog(context);
  vm.runInContext(script.slice(script.indexOf("// BEGIN execution model"), script.indexOf("// END execution model")), context);
  context.turns.set("s", context.liveEntry);
  vm.runInContext(script.slice(script.indexOf("function toolArgsOf("), script.indexOf("const FOLD_ROLE_LABELS")), context);
  vm.runInContext(script.slice(script.indexOf("function createThinkingFold("), script.indexOf("// The three override picks")), context);
  // Activity tests reuse the fold DOM without executing the transport slices.
  if (activityOnly) {
    const activity = context.createLiveActivity(box, null);
    const mutate = (addedNodes = []) => observers.forEach((fn) => fn([{ addedNodes }]));
    return {
      context, box, intervals,
      progress: (text) => activity.subagents(text), finish: (reason) => activity.finish(reason),
      newActivity: () => context.createLiveActivity(box, null),
      step(ms = 1000) { clock.now += ms; for (const { fn } of [...intervals.values()]) fn(); },
      shiftWallClock(ms) {
        const now = context.Date.now;
        context.Date.now = () => now() + ms;
      },
      visible(value) { document.hidden = !value; this.fire("visibilitychange"); },
      fire(type) { for (const fn of listeners.get(type) || []) fn(); },
      detach() { box.isConnected = false; mutate(); },
      attach() { box.isConnected = true; mutate([box]); },
      remove(item) { item.remove(); mutate(); },
      titles: () => executionRecords(box).map((item) => item.summary.textContent),
      bodies: () => executionRecords(box).map((item) => item.body.textContent),
    };
  }
  vm.runInContext(script.slice(script.indexOf("function replyPaintDelay("), script.indexOf("function sessionTitle(")), context);
  vm.runInContext(script.slice(script.indexOf("const foldOpenState ="), script.indexOf("function addFold(")), context);
  // Phase-only fixtures leave unspecified reasoning rates blank. Rate tests
  // execute the real estimator, storage and output counter from the page.
  if (!realThinking) {
    context.estimateTextTokens = () => 1;
    context.measuredRateText = () => "";
  }
  vm.runInContext(script.slice(script.indexOf("function setAnswerRate("), script.indexOf("// Only completed answer bubbles")), context);
  vm.runInContext(script.slice(script.indexOf("function handleReplayEvent("), script.indexOf("function showEventWarning(")), context);
  const start = script.indexOf('  let bubble = addMsgMd("", box);');
  assert.ok(start > 0);
  vm.runInContext(script.slice(start, script.indexOf("  // END live event view", start)), context);
  // The watchdogs are `const` in the real script, so they are script-scoped
  // there. As globals here they are reachable from the block loop, which is
  // what arms them for every event, keep-alive comments included.
  const wdStart = script.indexOf("  const STREAM_SILENCE_MS");
  const wdEnd = script.indexOf("  const goStale", wdStart);
  assert.ok(wdStart > 0 && wdEnd > wdStart);
  vm.runInContext(
    script.slice(wdStart, wdEnd)
      .replace(/\b(const|let) (STREAM_STALL_MS|STREAM_SILENCE_MS|armStall|armProgress|stalled|stallTimer|silenceTimer|reader|wentStale)\b/g, "var $2"),
    context,
  );
  // The projection fixture delivers each event in one nonempty read. The
  // transport arms its no-byte watchdog before dispatching the decoded block.
  const dispatchStart = script.indexOf('        if (kind !== "" || payload) armProgress();', start);
  const dispatchEnd = script.indexOf("      if (finished) break;", dispatchStart);
  // Remove the SSE block loop's closing brace and supply a loop for done's break.
  const dispatch = script.slice(dispatchStart, dispatchEnd).replace(/\s*}\s*$/, "");
  return {
    context,
    box,
    storage,
    timers,
    connect() {
      const begin = script.indexOf("  // END live event view", start);
      const end = script.indexOf("  // BEGIN turn HTTP acceptance", begin);
      assert.ok(begin >= 0 && end > begin);
      vm.runInContext(
        script.slice(begin, end)
          .replace(/\b(const|let) (STREAM_STALL_MS|STREAM_SILENCE_MS|armStall|armProgress|stalled|stallTimer|silenceTimer|reader|wentStale)\b/g, "var $2"),
        context,
      );
    },
    emit(kind, value, { paint = true } = {}) {
      for (const [eventKind, eventValue] of structuredFixtureEvents(kind, value)) {
        context.kind = eventKind;
        context.payload = typeof eventValue === "string" ? eventValue : JSON.stringify(eventValue ?? {});
        vm.runInContext("armStall(); for (;;) { " + dispatch + "\nbreak; }" + (paint ? " flushPaint();" : ""), context);
      }
    },
    flush: () => vm.runInContext("flushPaint();", context),
    finishEmpty() {
      context.finished = true;
      context.turnError = false;
      const finishStart = script.indexOf("    if (!finished && !turnError)", start);
      const finishEnd = script.indexOf("  } catch (e)", finishStart);
      assert.ok(finishStart > 0 && finishEnd > finishStart, "missing live completion block");
      vm.runInContext(script.slice(finishStart, finishEnd), context);
    },
    titles: () => executionRecords(box).map((item) => item.summary.textContent),
    bodies: () => executionRecords(box).map((item) => item.body.textContent),
    pending: () => vm.runInContext("phaseBubble.textContent", context),
    pendingVisible: () => vm.runInContext("box.children.includes(phaseBubble)", context),
    answerRate: () => vm.runInContext("(bubble || answerBubbles.at(-1)).dataset.tokenRate || ''", context),
    mainRate: () => rateNodes(box)[0]?.textContent || "",
    ageOutput: (ms) => { clock.now += ms; },
    step(ms = 1000) { clock.now += ms; for (const { fn } of [...intervals.values()]) fn(); },
    fail: () => vm.runInContext('fail("turn failed")', context),
    reply: () => vm.runInContext("(bubble || answerBubbles.at(-1)).innerHTML", context),
    // Assistant throughput must not create a separate transcript row.
    metrics: () => box.children.filter((item) => item.dataset.turnRate).map((item) => item.textContent),
    answerCount: () => vm.runInContext("answerBubbles.filter((b) => b.innerHTML).length", context),
  };
}

// Replay coalesces answer paints on one timer (paintAnswerBubble in
// recoveredProgressView), and no harness clock advances on its own. Run one
// replay dispatch with the context's timer stubs swapped for capturing ones,
// then fire the answer paint it armed, so assertions observe the bubble where
// the synchronous paint used to render it. Every other timer keeps its stub.
function settleReplayPaint(context, run) {
  const held = [], schedule = context.setTimeout, cancel = context.clearTimeout;
  context.setTimeout = (fn, delay) => {
    const id = schedule(fn, delay);
    if (fn.name === "paintAnswerBubble") held.push({ id, fn });
    return id;
  };
  context.clearTimeout = (id) => {
    const index = held.findIndex((timer) => timer.id === id);
    if (index >= 0) held.splice(index, 1);
    cancel(id);
  };
  try { return run(); } finally {
    context.setTimeout = schedule; context.clearTimeout = cancel;
    for (const { id, fn } of held) { cancel(id); fn(); }
  }
}

// Fire the answer paint after every replay event dispatched in `context`.
function flushReplayPaintOn(context) {
  const dispatch = context.handleReplayEvent;
  context.handleReplayEvent = (...args) => settleReplayPaint(context, () => dispatch(...args));
}

function replayHarness(options) {
  const live = streamHarness(options), { context, storage } = live;
  function node() {
    let text = "", markup = "";
    const style = {
      display: "", displayPriority: "",
      getPropertyValue(name) { return name === "display" ? this.display : ""; },
      getPropertyPriority(name) { return name === "display" ? this.displayPriority : ""; },
      setProperty(name, value, priority = "") {
        if (name === "display") { this.display = String(value); this.displayPriority = priority; }
      },
      removeProperty(name) {
        if (name !== "display") return "";
        const value = this.display; this.display = ""; this.displayPriority = ""; return value;
      },
    };
    const item = {
      children: [], dataset: {}, hidden: false, scrollTop: 0, style, className: "", classList: {
        add(name) { if (!this.contains(name)) item.className = (item.className + " " + name).trim(); },
        remove(name) { item.className = item.className.split(/\s+/).filter((part) => part !== name).join(" "); },
        contains(name) { return item.className.split(/\s+/).includes(name); },
      },
      get textContent() { return text + markup + this.children.map((child) => child.textContent).join(""); },
      set textContent(value) {
        text = String(value);
        markup = "";
        this.children.forEach((child) => { child.parentNode = null; });
        this.children = [];
      },
      get innerHTML() { return markup; },
      set innerHTML(value) {
        this.textContent = "";
        markup = String(value);
      },
      get lastElementChild() { return this.children.at(-1) || null; },
      get previousElementSibling() { return this.parentNode?.children[this.parentNode.children.indexOf(this) - 1] || null; },
      get nextElementSibling() { return this.parentNode?.children[this.parentNode.children.indexOf(this) + 1] || null; },
      appendChild(child) { child.remove(); this.children.push(child); child.parentNode = this; return child; },
      insertBefore(child, before) {
        if (child === before) return child;
        if (before && before.parentNode !== this) throw new Error("foreign insertion anchor");
        child.remove();
        const index = this.children.indexOf(before);
        this.children.splice(index < 0 ? this.children.length : index, 0, child); child.parentNode = this;
        return child;
      },
      remove() {
        if (this.parentNode) this.parentNode.children = this.parentNode.children.filter((c) => c !== this);
        this.parentNode = null;
      },
      addEventListener() {},
      matches(selector) {
        if (selector === "[data-canonical-index]") return this.dataset.canonicalIndex !== undefined;
        return selector.startsWith(".") ? selector.slice(1).split(".").every((name) => this.classList.contains(name))
          : this.tagName === selector.toUpperCase();
      },
      querySelector(selector) { return this.querySelectorAll(selector)[0] || null; },
      querySelectorAll(selector) {
        const found = [];
        const visit = (parent) => parent.children.forEach((child) => {
          if (child.matches?.(selector)) found.push(child);
          visit(child);
        });
        visit(this);
        return found;
      },
    };
    return item;
  }
  const msgs = node();
  context.$ = () => msgs;
  context.document = { ...context.document, body: msgs, createElement: node };
  context.addFold = (title, text, parent, key) => fixtureFold(node, title, text, parent, key);
  context.NATIVE_PREFIX = "@@aserve-native ";
  const requests = [];
  context.handleNativeRequest = (...args) => requests.push(args);
  vm.runInContext(script.slice(script.indexOf("function recoveredProgressView("), script.indexOf("function handleReplayEvent(")), context);
  vm.runInContext(script.slice(script.indexOf("function showEventWarning("), script.indexOf("async function pollConfirm(")), context);
  // A test that drives the paint clock itself keeps browser timing instead.
  if (!options?.deferReplayPaint) flushReplayPaintOn(context);
  const view = context.recoveredProgressView();
  return {
    context, msgs, view, requests, storage, ageOutput: live.ageOutput, step: live.step,
    emit(kind, payload) {
      for (const [eventKind, eventValue] of structuredFixtureEvents(kind, payload)) {
        context.handleReplayEvent("s", eventKind, typeof eventValue === "string" ? eventValue : JSON.stringify(eventValue ?? {}), view);
      }
    },
    status: () => view.box.children.at(-1).textContent,
    reply: () => view.box.children.filter((item) => !item.summary && item.matches(".msg.asst.md") && !item.hidden).at(-1)?.textContent || "",
    mainRate: () => rateNodes(view.box)[0]?.textContent || "",
    titles: () => executionRecords(view.box).map((item) => item.summary.textContent),
  };
}

function loadNetworkReadHelpers(context) {
  const from = script.indexOf("const NETWORK_READ_TIMEOUT_MS");
  if (from >= 0) vm.runInContext(script.slice(from, script.indexOf("const esc =", from)), context);
}

function attachmentHarness(headersOnly = false, options) {
  const h = replayHarness(options), c = h.context, timers = new Map(), requests = [];
  h.view.remove();
  let timerId = 0, polls = 0, loads = 0;
  Object.assign(c, {
    eventActive: false, eventAbort: null, eventSession: "", recoveredView: null,
    eventStreamEnded: false, eventStreamFailed: false, turns: new Map(), store: { base: "https://server" },
    staleSession: "", staleDone: false, staleTimer: null, staleBox: null, staleTries: 0,
    staleSkip: 0, STALE_FOLLOW_MAX_SKIP: 7,
    turnRunning: true, turnRunningAt: Date.now(), RUNNING_SAMPLE_TTL_MS: 60000,
    turnRunningPid: 0, endedTurnPid: 0,
    remoteTurnPid: "", remoteTurnAt: 0, REMOTE_RUNNING_TTL_MS: 30000,
    AbortController, TextDecoder, headers: () => ({}), syncStopButton() {},
    refreshSideNotes() {},
    ensureConfirmPoll() { polls++; }, stopConfirmPoll() {},
    addMsg(role, text, cls, parent) {
      const row = c.document.createElement("div");
      row.className = "msg " + cls; row.dataset.role = role; row.textContent = text;
      return (parent || h.msgs).appendChild(row);
    },
    loadHistory() { loads++; }, loadSessionConfig() {},
    setTimeout(fn, ms) { const id = ++timerId; timers.set(id, { fn, ms, at: c.Date.now() + ms }); return id; },
    clearTimeout(id) { timers.delete(id); },
    async fetch(url, { signal }) {
      const request = { url, signal }; requests.push(request);
      if (headersOnly) return new Promise((resolve, reject) => {
        signal.addEventListener("abort", () => reject(new Error("aborted")), { once: true });
      });
      return { ok: true, body: { getReader: () => ({ read: () => new Promise((resolve, reject) => {
        request.frame = (frame) => resolve({ value: new TextEncoder().encode(structuredFixtureFrame(frame)), done: false });
        request.end = () => resolve({ done: true });
        signal.addEventListener("abort", () => reject(new Error("aborted")), { once: true });
      }) }) } };
    },
  });
  vm.runInContext(script.slice(script.indexOf("function messageTimestampOf("), script.indexOf("function createPlainMessageNode(")), c);
  c.commitExecutionView(c.sessionId, c.executionBase());
  c.$("msgs")._transcriptOwner = { sessionId: c.sessionId, base: c.executionBase() };
  vm.runInContext(script.slice(script.indexOf("function parseBlock("), script.indexOf("async function send()")), c);
  vm.runInContext(script.slice(script.indexOf("function stopStaleFollow()"), script.indexOf("function startStaleFollow()")), c);
  loadNetworkReadHelpers(c);
  const settle = async () => { for (let i = 0; i < 8; i++) await Promise.resolve(); };
  return {
    c, requests, timers, settle, storage: h.storage, polls: () => polls, loads: () => loads,
    elapse: h.ageOutput,
    advance(ms) {
      h.ageOutput(ms);
      for (const [id, timer] of [...timers]) if (timer.at <= c.Date.now()) { timers.delete(id); timer.fn(); }
    },
    fire(ms) {
      const timer = [...timers].find(([, item]) => item.ms === ms);
      assert.ok(timer, `missing ${ms}ms timer`);
      timers.delete(timer[0]); timer[1].fn();
    },
    async frame(text) { requests.at(-1).frame(text); await settle(); },
  };
}

function runningComposer(c) {
  const lookup = c.$;
  const elements = Object.fromEntries(["send", "sidenote", "composer", "turnstatus", "prompt"].map((id) => [id, {
    textContent: "", hidden: true, dataset: {}, classList: { toggle() {} }, setAttribute() {},
  }]));
  elements.prompt.value = "follow-up draft";
  Object.assign(c, {
    $: (id) => elements[id] || lookup(id), sideNoteBusy: false,
    promptComposing: false, pendingImages: [], MAX_LIVE_TURNS: 4,
    holdLayout: (_, apply) => apply(),
  });
  vm.runInContext(script.slice(script.indexOf("function isRemoteTurn()"), script.indexOf("function note(")), c);
  return elements;
}

function loadAttachmentPoll(c) {
  Object.assign(c, { confirmBusy: false, confirmPollSeq: 0, armHistoryFollow() {} });
  vm.runInContext(script.slice(script.indexOf("async function pollConfirm()"), script.indexOf("function isTurnRunning()")), c);
}

function historyRateHarness(storage, content, reasoning = "", phone = false) {
  const h = replayHarness({ storage, phone });
  h.view.remove();
  h.context.textOf = (text) => text;
  h.context.addMsgMd = (text, parent) => {
    const bubble = h.context.document.createElement("div");
    bubble.className = "msg asst md";
    bubble.textContent = text;
    return parent.appendChild(bubble);
  };
  const start = script.indexOf("function renderHistoryRow(");
  vm.runInContext(script.slice(start, script.indexOf("// A session the server reports", start)), h.context);
  h.context.renderHistoryRow({
    message: { role: "assistant", content, reasoning_content: reasoning },
    text: content.trim(), reasoning, identity: "answer", key: "canonical-answer", historyIndex: 1,
  }, h.msgs);
  const group = h.msgs.lastElementChild;
  return {
    ...h, group,
    restoredRate: () => rateNodes(group)[0]?.textContent || "",
    restoredThinking: () => group.children.find((item) => item.summary)?.summary.textContent || "",
  };
}

function coldHistoryHarness(savedRates, { phone = true } = {}) {
  function element(tag = "div") {
    let text = "";
    const item = {
      tagName: tag.toUpperCase(), className: "", dataset: {}, children: [], hidden: false, attributes: {},
      setAttribute(name, value) { this.attributes[name] = String(value); },
      getAttribute(name) { return this.attributes[name] ?? null; },
      get textContent() { return text + this.children.map((child) => child.textContent).join(""); },
      set textContent(value) {
        for (const child of this.children) child.parentNode = null;
        this.children = []; text = String(value);
      },
      set innerHTML(value) { this.textContent = String(value).replace(/<[^>]*>/g, ""); },
      get lastElementChild() { return this.children.at(-1) || null; },
      get nextElementSibling() { return this.parentNode?.children[this.parentNode.children.indexOf(this) + 1] || null; },
      appendChild(child) { child.remove(); this.children.push(child); child.parentNode = this; return child; },
      insertBefore(child, before) {
        if (child === before) return child;
        assert.ok(!before || before.parentNode === this, "the insertion anchor must belong to its card");
        child.remove();
        const index = before ? this.children.indexOf(before) : this.children.length;
        this.children.splice(index, 0, child); child.parentNode = this;
        return child;
      },
      remove() {
        if (this.parentNode) this.parentNode.children = this.parentNode.children.filter((child) => child !== this);
        this.parentNode = null;
      },
      addEventListener() {},
      matches(selector) {
        const attr = /^\[([\w-]+)\]$/.exec(selector);
        if (attr) return this.getAttribute(attr[1]) !== null;
        return selector.startsWith(".")
          ? selector.slice(1).split(".").every((name) => this.classList.contains(name))
          : this.tagName === selector.toUpperCase();
      },
      querySelectorAll(selector) {
        return this.children.flatMap((child) => [
          ...(child.matches(selector) ? [child] : []), ...child.querySelectorAll(selector),
        ]);
      },
      querySelector(selector) { return this.querySelectorAll(selector)[0] || null; },
    };
    item.classList = { contains: (name) => item.className.split(/\s+/).includes(name) };
    return item;
  }
  const root = element(), storage = new Map([["serve.rates", savedRates]]);
  // A new document receives only serialized storage. It never constructs a
  // live/recovered view or measures the arrival time of history bodies.
  const context = vm.createContext({
    sessionId: "s", transcriptRoot: root, isPhoneLayout: () => phone,
    document: { createElement: element }, $: (id) => id === "msgs" ? root : null,
    localStorage: {
      getItem: (key) => storage.get(key) || null,
      setItem() { assert.fail("cold history must not write a live rate sample"); },
    },
    Date: { now() { assert.fail("cold history must not measure replay timing"); } },
    setInterval() { assert.fail("cold history must not create a running clock"); },
    setTimeout() { assert.fail("cold history must not schedule live paint"); },
    esc: (text) => String(text), textOf: (text) => String(text), isRuntimeSyntheticUser: () => false,
    renderMarkdown: (text) => text, decorateAndLoad() {}, addAnswerCopy() {}, attachUserRewind: (bubble) => bubble,
  });
  loadReplyReferenceHelpers(context, script);
  loadProxyBackendCatalog(context);
  for (const [start, end] of [
    ["// BEGIN execution model", "function bindExecutionModel()"],
    ["const RATE_STORAGE =", "function addFold("],
    ["function addMsg(", "// --- server-side media"],
    ["function addFold(", "function createThinkingFold("],
    ["function addUserBubble(", "function findUserHistoryIndex("],
    ["const userInputStarts =", "function baseNameOf("],
    ["// BEGIN execution event dispatcher", "// END execution event dispatcher"],
    ["function historyRowsOf(", "// A session the server reports as running"],
  ]) {
    const from = script.indexOf(start), to = script.indexOf(end, from);
    assert.ok(from >= 0 && to > from, "missing cold history source: " + start);
    vm.runInContext(script.slice(from, to), context);
  }
  vm.runInContext(script.slice(script.indexOf("function sideNoteInfo("),
    script.indexOf("function sideNoteText(")), context);
  return {
    context, root, storage,
    mount(historyPayload, showAll = true) {
      context.historyPayload = historyPayload;
      context.historyShowAll = showAll;
      vm.runInContext("const coldMessages = JSON.parse(historyPayload);" +
        "const coldRows = historyRowsOf(coldMessages, coldMessages.length, historyShowAll);" +
        "for (const row of coldRows.rows) renderHistoryRow(row, transcriptRoot);", context);
    },
  };
}

function retainedHistoryHarness(messages, options = {}) {
  const h = attachmentHarness(false, { realThinking: true, ...options }), c = h.c;
  const root = c.$("msgs"), historyCalls = [];
  const addMsg = c.addMsg;
  Object.assign(c, {
    $: (id) => id === "msgs" ? root : null,
    navigator: { onLine: true },
    historySession: "", historyKeys: [], historyLoadSeq: 0, lastMsgCount: null,
    canonicalHistoryTotal: 0, pendingUserInputs: new Map(),
    staleSession: "", staleDone: false, staleTries: 0,
    isRuntimeSyntheticUser: () => false, isTurnRunning: () => false,
    FOLD_ROLE_LABELS: { tool: "tool" },
    histKey: (rows) => JSON.stringify(rows), histEndsTurn: () => true, historyEndsUnanswered: () => false,
    revokePreviews() {}, renderSessionBar() {}, updateQuestionButton() {}, startStaleFollow() {},
    addUserBubble(text, index, parent) {
      const bubble = c.document.createElement("div");
      bubble.className = "msg user"; bubble.textContent = text;
      return parent.appendChild(bubble);
    },
    addMsgMd(text, parent) {
      const bubble = c.document.createElement("div");
      bubble.className = "msg asst md"; bubble.textContent = text;
      return parent.appendChild(bubble);
    },
    addMsg(role, text, ...args) {
      if (role === "command") return addMsg(role, text, ...args);
      assert.fail(text);
    },
    note() {},
    async api(url) {
      assert.match(url, /^\/sessions\/s\/history\?limit=/);
      historyCalls.push(url);
      return { headers: { get: () => String(messages.length) }, json: async () => messages };
    },
    console: { error(...args) { assert.fail(args.map(String).join(" ")); } },
  });
  c.document.visibilityState = "visible";
  const start = script.indexOf("function historyRowsOf(");
  vm.runInContext(script.slice(start, script.indexOf("// Scrolling to the top of the transcript", start)), c);
  // `historyRowsOf` calls these runtime-metadata helpers, which live earlier in
  // the page than the history slice. Evaluate the real source so a future
  // side-note history fixture keeps exercising the page logic.
  vm.runInContext(script.slice(script.indexOf("function sideNoteInfo("),
    script.indexOf("function sideNoteText(")), c);
  return {
    ...h, root, historyCalls,
    visibleRates() {
      const found = [];
      const visit = (parent) => parent.children.forEach((child) => {
        if (child.dataset.turnRate && !child.hidden) found.push(child);
        visit(child);
      });
      visit(root);
      return found;
    },
  };
}

for (const phone of [false, true]) for (const live of [false, true]) {
  test(`thinking seam folds the canonical tail as the next phase arrives (phone=${phone}, live=${live})`, async () => {
    const calls = Array.from({ length: 17 }, (_, i) => ({
      id: "tool-" + i, type: "function", function: { name: "read_file", arguments: "{}" },
    }));
    const messages = [
      { role: "user", content: "review the comments" },
      { role: "assistant", content: "", tool_calls: calls },
      ...calls.map((call) => ({ role: "tool", tool_call_id: call.id, content: "ok" })),
      { role: "assistant", content: "", reasoning_content: "first finished thought" },
    ];
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    await c.loadHistory();
    const group = h.root.querySelector(".execution-group");
    assert.equal(group.querySelector("summary").textContent, "Completed execution · 17");
    const first = executionRecords(h.root).find((card) => card.querySelector(".prog")?.textContent === "first finished thought");
    assert.ok(first);
    const view = c.recoveredProgressView("s");
    view.box.className = live ? "turn" : "recovered";
    h.root.appendChild(view.box);
    const emit = (kind, value = {}) => c.handleReplayEvent("s", kind, JSON.stringify(value), view);
    emit("thinking_start");
    emit("thinking", { text: "second finished thought" });
    emit("thinking_done", { status: "completed" });
    emit("thinking_start");
    const second = executionRecords(view.box).find((card) => card.dataset.thinkingPhase === "true");
    assert.ok(second);
    assert.equal(first.parentNode, group.querySelector(".execution-items"), "the persisted old thought joins the existing group without waiting for another tool or answer");
    assert.equal(second.parentNode, view.box, "the latest finished card remains outside while the next model is waiting");
    assert.equal(group.querySelector("summary").textContent, "Completed execution · 18");
    emit("thinking", { text: "current thought" });
    assert.equal(second.parentNode, group.querySelector(".execution-items"));
    assert.equal(group.querySelector("summary").textContent, "Completed execution · 19");
    assert.equal(executionRecords(h.root).length, 20, "moving cards must not duplicate or drop them");
    assert.equal(view.box.lastElementChild.classList.contains("pending"), true, "the activity status remains at the end");
    if (live) c.turns.set("s", { box: view.box });
    else { c.eventSession = "s"; c.recoveredView = view; }
    await c.loadHistory();
    assert.equal(executionRecords(h.root).length, 20, "a history refresh restores borrowed cards before remounting the feed");
    assert.equal(h.root.querySelector(".execution-group").querySelector("summary").textContent, "Completed execution · 19");
    assert.equal(second.parentNode, h.root.querySelector(".execution-items"));
    view.remove();
  });
}

for (const phone of [false, true]) for (const live of [false, true]) {
  for (const boundary of ["empty", "user", "expanded", "interrupted", "cancelled", "truncated", "frame_loss"]) {
    test(`thinking seam preserves its ${boundary} boundary (phone=${phone}, live=${live})`, async () => {
      const calls = [0, 1].map((i) => ({ id: "tool-" + i, type: "function", function: { name: "read_file", arguments: "{}" } }));
      const h = retainedHistoryHarness([
        { role: "user", content: "review" },
        { role: "assistant", content: "", tool_calls: calls },
        ...calls.map((call) => ({ role: "tool", tool_call_id: call.id, content: "ok" })),
        { role: "assistant", content: "", reasoning_content: "previous thought" },
      ], { phone }), c = h.c;
      await c.loadHistory();
      const group = h.root.querySelector(".execution-group"), body = group.querySelector(".execution-items");
      const previous = executionRecords(h.root).find((card) => card.querySelector(".prog")?.textContent === "previous thought");
      const view = c.recoveredProgressView("s");
      view.box.className = live ? "turn" : "recovered";
      if (boundary === "user") {
        const user = c.document.createElement("div"); user.className = "msg user"; user.textContent = "new turn";
        h.root.appendChild(user);
      } else if (boundary === "expanded") previous.querySelector("details").open = true;
      else if (boundary !== "empty") c.markThinkingOutcome({ box: previous }, boundary);
      h.root.appendChild(view.box);
      if (boundary === "empty") c.executionGroupsFor(view.box).sync();
      else c.handleReplayEvent("s", "thinking", JSON.stringify({ text: "current thought" }), view);
      assert.notEqual(previous.parentNode, body, "empty views, new users, expanded cards and unsuccessful reasoning must not be swallowed");
      assert.equal(group.querySelector("summary").textContent, "Completed execution · 2");
      if (boundary === "empty") c.handleReplayEvent("s", "thinking", JSON.stringify({ text: "current thought" }), view);
      else if (boundary === "expanded") { previous.querySelector("details").open = false; c.executionGroupsFor(h.root, true).sync(); }
      if (boundary === "empty" || boundary === "expanded") {
        assert.equal(previous.parentNode, body, "the settled tail merges when real progress arrives or the reader collapses it");
        assert.equal(group.querySelector("summary").textContent, "Completed execution · 3");
      }
      view.remove();
    });
  }
}

function sessionIsolationHarness(messages, phone) {
  const h = retainedHistoryHarness(messages, { phone }), c = h.c;
  const newButton = {}, prompt = { value: "", style: {}, focus() {} }, lookup = c.$;
  Object.assign(c, {
    $: (id) => id === "newbtn" ? newButton : id === "prompt" ? prompt
      : id === "sessfilter" ? { value: "" } : lookup(id),
    promptComposing: false, pendingImages: [], MAX_LIVE_TURNS: 4,
    persistDraft() {}, restoreDraft() {}, resetQuestionNavigator() {}, restoreSkillPick() {}, restoreTeamPick() {},
    clearDraft() {}, loadSessions: async () => {}, loadSessionConfig() {},
    sessionCreationPending: false, sessionViewMode: "list", sessFilter: "",
    syncSessionCreationControls() {}, syncSessionSearchVisibility() {}, resetSessionSearch() {},
    loadSessionGroups: async () => {},
    outputFollowSuspended: false, jumpingToBottom: false,
    addMsg(role, text, cls, parent = h.root) {
      const row = c.document.createElement("div"); row.className = "msg " + cls; row.textContent = text;
      return parent.appendChild(row);
    },
  });
  vm.runInContext(script.slice(script.indexOf("function canSend()"), script.indexOf("// The one send/stop button")), c);
  c.localStorage.removeItem = (key) => h.storage.delete(key);
  for (const [start, end] of [["// BEGIN session lifecycle", "// END session lifecycle"],
    ["// BEGIN session switch", "// END session switch"],
    ['  $("newbtn").onclick =', '  $("refresh").onclick =']]) {
    vm.runInContext(script.slice(script.indexOf(start), script.indexOf(end, script.indexOf(start))), c);
  }
  vm.runInContext(script.slice(script.indexOf("async function createSessionInGroup("),
    script.indexOf("function sessionListProjection(")), c);
  vm.runInContext(script.slice(script.indexOf("function sessionCreationGroupId("),
    script.indexOf("function syncSessionCreationControls(")), c);
  return { ...h, newButton, prompt };
}

function promptWindowHarness(messages, phone = true) {
  const h = sessionIsolationHarness(messages, phone), { c, root } = h;
  const sessions = new Map([["s", messages]]);
  const textStart = script.indexOf("function textOf(");
  vm.runInContext(script.slice(textStart, script.indexOf("// Token boundaries", textStart)), c);
  const originStart = script.indexOf("function isRuntimeSyntheticUser(");
  vm.runInContext(script.slice(originStart, script.indexOf("// History is the only durable trace", originStart)), c);
  c.addUserBubble = (text, index, parent, message) => {
    const row = c.document.createElement("div");
    row.className = "msg user";
    row.textContent = text;
    row.dataset.historyIndex = String(index);
    row.dataset.messageId = String(message.message_id);
    return parent.appendChild(row);
  };
  c.api = async (path) => {
    const url = new URL(path, "https://server");
    const [, sid] = /^\/sessions\/([^/]+)\/history$/.exec(url.pathname);
    const rows = sessions.get(sid);
    const limit = Number(url.searchParams.get("limit") ?? rows.length);
    const start = Math.max(0, rows.length - limit);
    const tail = rows.slice(start);
    if (start && url.searchParams.get("meta") === "transcript") {
      const canonical_index = rows.findLastIndex((row) => row.role === "user" && !c.isRuntimeSyntheticUser(row));
      if (canonical_index >= 0 && canonical_index < start) tail.unshift({ ...rows[canonical_index], canonical_index });
    }
    h.historyCalls.push(path);
    return { headers: new Headers({ "x-history-total": String(rows.length) }), json: async () => tail };
  };
  return {
    ...h, sessions,
    assertPrompt(message, index, olderReplay = null) {
      const bubbles = root.querySelectorAll(".msg.user");
      assert.deepEqual(bubbles.map((row) => row.dataset.messageId), [String(message.message_id)]);
      const [bubble] = bubbles;
      assert.equal(bubble.dataset.historyIndex, String(index));
      assert.equal(bubble.dataset.canonicalIndex, String(index));
      assert.equal(olderReplay ? olderReplay.nextElementSibling : root.children[0], bubble,
        "the prompt precedes the turn's execution");
      return bubble;
    },
  };
}

function promptWindowMessages(steps, content = [{ type: "reference", kind: "image", name: "screen.png" }]) {
  return [
    { role: "user", content: "Earlier question", message_id: 1 },
    { role: "assistant", content: "Earlier answer", message_id: 4 },
    { role: "user", content, message_id: 8 },
    ...Array.from({ length: steps }, (_, i) => ({ role: "tool", content: "Step " + i, message_id: i + 9 })),
  ];
}

for (const phone of [true, false]) test(`prompt window cold load keeps the image-only prompt (phone=${phone})`, async () => {
  const window = phone ? 200 : 800, messages = promptWindowMessages(window + 37);
  const h = promptWindowHarness(messages, phone);
  await h.c.loadHistory();
  assert.equal(h.assertPrompt(messages[2], 2).textContent, "[image: screen.png]");
  assert.equal(h.c.lastMsgCount, window, "paging counts only the contiguous window");
  assert.equal(h.root._histSnapshot.length, window + 1, "the tool-call lookbehind remains part of the contiguous tail");
  const execution = executionRecords(h.root);
  assert.equal(execution[0].dataset.canonicalIndex, String(messages.length - window));
  assert.equal(execution.length, window);
  assert.equal(h.root.querySelector(".execution-group").querySelector("summary").textContent,
    "Completed execution · " + (window - 1), "the newest execution record stays outside the fold");
});

for (const steps of [200, 236]) test(`prompt window append-only refresh keeps one prompt (${steps} initial steps)`, async () => {
  const messages = promptWindowMessages(steps, "Long-running request");
  const h = promptWindowHarness(messages);
  await h.c.loadHistory();
  const before = h.root.querySelector(".msg.user");
  for (let i = 0; i < 5; i++) {
    messages.push({ role: "tool", content: "New result " + i, message_id: messages.at(-1).message_id + 1 });
  }
  await h.c.loadHistory({ appendOnly: true });
  assert.equal(h.assertPrompt(messages[2], 2), before, "the mounted prompt survives the tail sliding past it");
});

for (const historyInFlight of [false, true]) test(`prompt window replay retains a newer off-window prompt on reconnect (loading=${historyInFlight})`, async () => {
  const messages = promptWindowMessages(236, "Current request");
  const h = promptWindowHarness(messages.slice(0, 2)), { c, root } = h, fetch = c.fetch;
  let releaseHistory, loading;
  if (historyInFlight) {
    const api = c.api;
    c.api = async (...args) => {
      const response = await api(...args);
      c.api = api;
      return { ...response, json: () => new Promise((resolve) => {
        releaseHistory = () => resolve(response.json());
      }) };
    };
    loading = c.loadHistory();
    await h.settle();
    assert.ok(releaseHistory, "the first read captured history before the new turn");
  } else {
    await c.loadHistory();
  }
  h.sessions.set("s", messages);
  c.fetch = async (...args) => ({
    ...await fetch(...args), headers: new Headers({ "x-replay-user-message-id": "8" }),
  });
  let attaching = c.attachEvents();
  try {
    await h.settle();
    await h.frame('id: 15\nevent: thinking\ndata: {"text":"Still working"}\n\n');
    if (loading) { releaseHistory(); await loading; }
    await new Promise(setImmediate);
    const prompt = h.assertPrompt(messages[2], 2);
    const box = c.recoveredView.box;
    assert.ok(root.children.indexOf(box) > root.children.indexOf(prompt));
    h.requests.at(-1).end();
    await attaching;
    const historyReads = h.historyCalls.length;
    attaching = c.attachEvents();
    await h.settle();
    assert.match(h.requests.at(-1).url, /[?]after=15&/);
    assert.equal(h.assertPrompt(messages[2], 2), prompt);
    assert.equal(h.historyCalls.length, historyReads, "the replayed ID is already in mounted history");
  } finally {
    if (loading) { releaseHistory(); await loading; }
    c.abortEvents();
    await attaching;
  }
});

test("prompt window keeps the existing in-window prompt once", async () => {
  const messages = promptWindowMessages(199, "In-window request");
  const h = promptWindowHarness(messages);
  await h.c.loadHistory();
  assert.equal(h.assertPrompt(messages[2], 2).textContent, "In-window request");
});

test("prompt window acknowledges a pending input from the mounted off-window prompt", async () => {
  const messages = promptWindowMessages(236, "Committed request");
  const h = promptWindowHarness(messages), { c, root } = h;
  const row = c.addUserBubble("Optimistic input", null, root, { message_id: 8 });
  delete row.dataset.messageId;
  const input = { row, prompt: "Optimistic input", minIndex: 2 };
  c.pendingUserInputs.set("s", [input]);
  await c.loadHistory();
  assert.equal(root.querySelectorAll(".msg.user").length, 2, "the local input is still awaiting its canonical ID");

  row.dataset.messageId = "8";
  c.reconcileLoadedUserInput(input, "s", c.executionBase(), 8);
  await h.settle();
  assert.equal(input.historyIndex, 2);
  assert.equal(h.assertPrompt(messages[2], 2).textContent, "Committed request");
  assert.equal(h.historyCalls.length, 1, "the mounted history already contains the committed input");
});

test("prompt window replaces the detached prompt on session switch and rewind", async () => {
  const messages = promptWindowMessages(236, "Prompt to rewind");
  const other = [{ role: "user", content: "Another session's prompt", message_id: 19 }];
  const h = promptWindowHarness(messages), { c } = h;
  h.sessions.set("other", other);
  await c.loadHistory();
  h.assertPrompt(messages[2], 2);
  c.switchSession("other", false);
  await c.loadHistory();
  h.assertPrompt(other[0], 0);
  c.switchSession("s", false);
  await c.loadHistory();
  h.assertPrompt(messages[2], 2);
  messages.splice(2);
  await c.loadHistory({ appendOnly: true });
  h.assertPrompt(messages[0], 0);
});

test("prompt window rework loads a prompt learned from an SSE frame before the reconnect header", async () => {
  const messages = promptWindowMessages(236, "Current request");
  const h = promptWindowHarness(messages.slice(0, 2)), { c, root } = h, fetch = c.fetch;
  await c.loadHistory();
  const before = h.historyCalls.length;
  c.fetch = async (...args) => {
    const response = await fetch(...args);
    return h.requests.length === 1 ? response : {
      ...response, headers: new Headers({ "x-replay-user-message-id": "8" }),
    };
  };
  let attaching = c.attachEvents();
  try {
    await h.settle();
    h.sessions.set("s", messages);
    await h.frame('id: 17\nevent: input_committed\ndata: {"user_message":{"message_id":8}}\n\n');
    await new Promise(setImmediate);
    const view = c.recoveredView;
    assert.equal(view.userMessageId, 8);
    const promptFromFrame = root.querySelector(".msg.user");
    h.requests.at(-1).end();
    await attaching;

    attaching = c.attachEvents();
    await h.settle();
    await new Promise(setImmediate);
    assert.match(h.requests.at(-1).url, /[?]after=17&/);
    assert.equal(c.recoveredView, view);
    assert.equal(h.assertPrompt(messages[2], 2), promptFromFrame, "the frame already loaded the prompt");
    assert.equal(h.historyCalls.length, before + 1, "the matching reconnect header needs no second refresh");
  } finally {
    c.abortEvents();
    await attaching;
  }
});

test("prompt window rework loads a replay prompt confirmed during the gap recovery read", async () => {
  const gap = promptWindowMessages(236, "First new request");
  const h = promptWindowHarness(gap.slice(0, 2)), { c, root } = h, fetch = c.fetch;
  await c.loadHistory();
  h.sessions.set("s", gap);
  const api = c.api;
  let enterGap, releaseGap;
  const entered = new Promise((resolve) => { enterGap = resolve; });
  const held = new Promise((resolve) => { releaseGap = resolve; });
  c.api = async (url, ...args) => {
    const response = await api(url, ...args);
    if (!url.includes("?limit=438&")) return response;
    c.api = api;
    return { ...response, async json() { enterGap(); await held; return response.json(); } };
  };
  const refreshing = c.loadHistory({ appendOnly: true });
  let attaching;
  try {
    await Promise.race([entered, refreshing.then(() => assert.fail("the gap read never started"))]);
    const prompt = { role: "user", content: "Request committed during gap recovery", message_id: 900 };
    const results = Array.from({ length: 236 }, (_, i) => ({ role: "tool", content: "New result " + i, message_id: 901 + i }));
    h.sessions.set("s", [...gap, prompt, ...results]);
    c.fetch = async (...args) => ({
      ...await fetch(...args), headers: new Headers({ "x-replay-user-message-id": "900" }),
    });
    attaching = c.attachEvents();
    await h.settle();
    assert.equal(c.recoveredView.userMessageId, 900);
    assert.equal(h.historyCalls.length, 3, "the header leaves the in-flight gap read in charge");
    releaseGap();
    await refreshing;
    await new Promise(setImmediate);
    const bubbles = root.querySelectorAll(".msg.user").filter((row) => row.dataset.messageId === "900");
    assert.deepEqual(bubbles.map((row) => row.dataset.historyIndex), [String(gap.length)]);
    assert.equal(h.historyCalls.length, 4, "one bounded read catches up to replay");
  } finally {
    releaseGap();
    c.abortEvents();
    await Promise.all([refreshing, attaching]);
  }
});

test("prompt window rework replaces stale history after an 805-row gap", async () => {
  const messages = promptWindowMessages(236, "Old request");
  const h = promptWindowHarness(messages), { c, root } = h;
  await c.loadHistory();
  root.scrollTop = 40;
  const index = messages.length, prompt = { role: "user", content: "New request after a burst", message_id: 300 };
  messages.push(prompt, ...Array.from({ length: 804 }, (_, i) => ({ role: "tool", content: "Burst " + i, message_id: 301 + i })));

  await c.loadHistory({ appendOnly: true });
  h.assertPrompt(prompt, index);
  assert.equal(c.canonicalHistoryTotal, messages.length);
  assert.equal(root.scrollTop, 40, "the history rebuild preserves the reading offset");
  assert.ok(h.historyCalls.every((url) => Number(new URL(url, "https://server").searchParams.get("limit")) <= 801));
});

test("prompt window rework replaces a prompt after an external rewind and regrowth to the same count", async () => {
  const messages = promptWindowMessages(236, "Rewound request");
  const h = promptWindowHarness(messages), { c, root } = h;
  await c.loadHistory();
  h.assertPrompt(messages[2], 2);
  const count = messages.length;
  const prompt = { role: "user", content: "Replacement request", message_id: 1008 };
  messages.splice(2, count - 2, prompt, ...Array.from({ length: 236 }, (_, i) => ({
    role: "tool", content: "Replacement result " + i, message_id: 1009 + i,
  })));

  await c.loadHistory({ appendOnly: true });
  h.assertPrompt(prompt, 2);
  assert.equal(c.canonicalHistoryTotal, count);
  assert.equal(root._histSnapshot.at(-1).message_id, messages.at(-1).message_id);
});

test("prompt window keeps the retained replay when its history load finishes during a disconnect", async () => {
  const messages = promptWindowMessages(236, "Request before disconnect");
  const h = promptWindowHarness(messages.slice(0, 2)), { c, root } = h;
  await c.loadHistory();
  h.sessions.set("s", messages);
  const api = c.api;
  let reading, release;
  const entered = new Promise((resolve) => { reading = resolve; });
  const held = new Promise((resolve) => { release = resolve; });
  c.api = async (...args) => {
    const response = await api(...args);
    return { ...response, async json() { reading(); await held; return response.json(); } };
  };
  let attaching = c.attachEvents();
  try {
    await h.settle();
    await h.frame('id: 18\nevent: input_committed\ndata: {"user_message":{"message_id":8}}\n\n');
    await Promise.race([entered, new Promise((_, reject) => setImmediate(() => reject(new Error("history was not requested"))))]);
    const view = c.recoveredView;
    h.requests.at(-1).end();
    await attaching;
    release();
    await new Promise(setImmediate);
    const prompt = h.assertPrompt(messages[2], 2);
    assert.equal(view.box.parentNode, root, "a refresh must preserve the resumable progress card");

    attaching = c.attachEvents();
    await h.settle();
    assert.match(h.requests.at(-1).url, /[?]after=18&/);
    assert.equal(c.recoveredView, view);
    assert.equal(h.assertPrompt(messages[2], 2), prompt);
    assert.equal(h.historyCalls.length, 2, "retained prompt identity does not repeat the read");
  } finally {
    release();
    c.abortEvents();
    await attaching;
  }
});

test("prompt window checks a missing replay ID once after a transcript replacement", async () => {
  const messages = promptWindowMessages(236, "Rewound request");
  const h = promptWindowHarness(messages), { c } = h, fetch = c.fetch;
  await c.loadHistory();
  c.fetch = async (...args) => ({
    ...await fetch(...args), headers: new Headers({ "x-replay-user-message-id": "8" }),
  });
  let attaching = c.attachEvents();
  try {
    await h.settle();
    h.assertPrompt(messages[2], 2);
    const prompt = { role: "user", content: "Replacement request", message_id: 1008 };
    messages.splice(2, messages.length - 2, prompt, ...Array.from({ length: 236 }, (_, i) => ({
      role: "tool", content: "Replacement result " + i, message_id: 1009 + i,
    })));
    await c.loadHistory({ appendOnly: true });
    await new Promise(setImmediate);
    const view = c.recoveredView;
    assert.equal(view.box.querySelector(".pending").hidden, true, "the older replay no longer reports progress");
    h.assertPrompt(prompt, 2, view.box);
    assert.equal(h.historyCalls.length, 3, "the committed view rechecks its missing replay ID once");

    await h.frame('id: 19\nevent: input_committed\ndata: {"user_message":{"message_id":8}}\n\n');
    h.requests.at(-1).end();
    await attaching;
    attaching = c.attachEvents();
    await h.settle();
    assert.match(h.requests.at(-1).url, /[?]after=19&/);
    h.assertPrompt(prompt, 2, view.box);
    assert.equal(h.historyCalls.length, 3, "reconnecting with the rewound ID does not loop");
    h.requests.at(-1).end();
    await attaching;
    assert.equal(c.recoveredView, view, "an empty reconnect keeps progress already replayed for this turn");
  } finally {
    c.abortEvents();
    await attaching;
  }
});

test("prompt window round 2 commits history across repeated SSE EOF before the first frame", async () => {
  const messages = promptWindowMessages(236, "Request found after EOF");
  const h = promptWindowHarness(messages.slice(0, 2)), { c } = h;
  await c.loadHistory();
  h.sessions.set("s", messages);
  const api = c.api, releases = [];
  c.api = async (...args) => {
    const response = await api(...args);
    return {
      ...response,
      json: () => new Promise((resolve) => releases.push(() => resolve(response.json()))),
    };
  };
  let attachments = 0;
  c.fetch = async () => {
    attachments++;
    return {
      ok: true, headers: new Headers({ "x-replay-user-message-id": "8" }),
      body: { getReader: () => ({ async read() { return { done: true }; } }) },
    };
  };
  try {
    for (let attempt = 0; attempt < 6; attempt++) {
      await c.attachEvents();
      await new Promise(setImmediate);
      assert.equal(c.recoveredView, null, "an attachment with no frames retires its empty view");
      if (attempt < 2) assert.equal(h.historyCalls.length, 2, "reconnect shares the pending history read");
      if (attempt > 0) {
        for (const release of releases.splice(0)) release();
        await new Promise(setImmediate);
      }
    }
    assert.equal(attachments, 6);
    assert.equal(h.assertPrompt(messages[2], 2).textContent, "Request found after EOF");
    assert.equal(h.historyCalls.length, 2, "a mounted prompt ends the history recovery");
  } finally {
    for (const release of releases.splice(0)) release();
    c.abortEvents();
  }
});

test("prompt window spends one recovery read across header-only reconnects for a missing ID", async () => {
  const messages = promptWindowMessages(236, "Current request");
  const h = promptWindowHarness(messages), { c } = h;
  await c.loadHistory();
  const initialReads = h.historyCalls.length;
  let promptId = 7, attachments = 0;
  c.fetch = async () => {
    attachments++;
    return {
      ok: true, headers: new Headers({ "x-replay-user-message-id": String(promptId) }),
      body: { getReader: () => ({ async read() { return { done: true }; } }) },
    };
  };
  const retryScheduled = () => [...h.timers.values()].some(({ ms }) => ms === 2000);
  try {
    await c.attachEvents();
    await new Promise(setImmediate);
    for (let i = 0; i < 7 && retryScheduled(); i++) {
      h.fire(2000);
      await new Promise(setImmediate);
      assert.equal(c.recoveredView, null, "each EOF retires its empty view");
    }
    assert.ok(attachments >= 2, "the recovery budget spans distinct views");
    assert.equal(h.historyCalls.length - initialReads, 1);
    assert.equal(retryScheduled(), false, "an empty reconnect for the same missing ID ends the automatic retry chain");
    h.assertPrompt(messages[2], 2);

    await c.attachEvents();
    await new Promise(setImmediate);
    assert.equal(h.historyCalls.length - initialReads, 1, "a later status poll can attach without rereading history");

    const next = promptWindowMessages(236, "Next request");
    promptId = 1008;
    next[2].message_id = promptId;
    next.slice(3).forEach((row) => { row.message_id += 1000; });
    h.sessions.set("s", next);
    await c.attachEvents();
    await new Promise(setImmediate);
    assert.equal(h.historyCalls.length - initialReads, 2, "a new prompt ID gets its own recovery read");
    h.assertPrompt(next[2], 2);
  } finally {
    c.abortEvents();
  }
});

test("prompt window round 2 detects a rewritten prompt when a legacy message ID is reused", async () => {
  const messages = promptWindowMessages(236, "Original request");
  const h = promptWindowHarness(messages), { c, root } = h;
  await c.loadHistory({ showAll: true });
  const bubbles = () => root.querySelectorAll(".msg.user").map((row) => row.textContent);
  assert.deepEqual(bubbles(), ["Earlier question", "Original request"]);

  // The older table can reuse every ID after a rewind. Even the newest
  // result can be identical, while the refreshed prompt has changed.
  messages[2] = { ...messages[2], content: "Replacement request" };
  await c.loadHistory({ appendOnly: true });
  assert.deepEqual(bubbles(), ["Earlier question", "Replacement request"]);
});

test("prompt window checks several overlapping rows before retaining a Show All prefix with reused IDs", async () => {
  const messages = promptWindowMessages(236, "Removed request");
  messages[messages.length - 3] = { ...messages.at(-3), role: "user", content: "Latest request" };
  const h = promptWindowHarness(messages), { c, root } = h;
  const bubbles = () => root.querySelectorAll(".msg.user").map((row) => row.textContent);
  await c.loadHistory({ showAll: true });
  assert.deepEqual(bubbles(), ["Earlier question", "Removed request", "Latest request"]);
  await c.loadHistory({ appendOnly: true });
  assert.deepEqual(bubbles(), ["Earlier question", "Removed request", "Latest request"], "an unchanged tail keeps the expanded prefix");

  messages[2] = { ...messages[2], role: "assistant", content: "Earlier turn continued" };
  messages[messages.length - 2] = { ...messages.at(-2), content: "Rewritten prior row" };
  await c.loadHistory({ appendOnly: true });
  assert.deepEqual(bubbles(), ["Earlier question", "Latest request"]);
});

function visibleTranscriptText(root) {
  const text = [];
  const visit = (node) => {
    const display = node.style?.getPropertyValue ? node.style.getPropertyValue("display") : node.style?.display;
    if (node.hidden || display === "none") return;
    if (!node.children?.length) { text.push(node.textContent || ""); return; }
    for (const child of node.children) visit(child);
  };
  visit(root);
  return text.join("\n");
}

function assertTranscriptVisibility(root, visible = [], concealed = []) {
  const text = visibleTranscriptText(root);
  for (const expected of visible) assert.ok(text.includes(expected), `expected visible transcript row: ${expected}`);
  for (const expected of concealed) assert.ok(!text.includes(expected), `expected concealed transcript row: ${expected}`);
}

test("live command output renders plain rows and suppresses only its empty trailing bubble", () => {
  const h = streamHarness();
  const first = "Skills selected for next turn: s1\n/task status\n<b>not markup</b>";
  h.emit("command_output", { text: first });
  h.emit("command_output", { text: "[task] This session owns no task rooms yet." });
  h.emit("", "kindless child stdout must stay invisible");
  h.emit("done", "");
  h.finishEmpty();

  const rows = h.box.querySelectorAll(".live-command-output");
  assert.equal(rows.length, 2, "combined skills and status output both render");
  assert.equal(rows[0].textContent, first);
  assert.equal(rows[0].innerHTML, "", "HTML-looking command text stays text content");
  assert.equal(rows[0].classList.contains("err"), false);
  assert.equal(rows[1].textContent, "[task] This session owns no task rooms yet.");
  const visibleText = h.box.children.map((child) => child.textContent || "").join("\n");
  assert.doesNotMatch(visibleText, /\(empty reply\)|kindless child stdout/);

  const empty = streamHarness();
  empty.emit("done", "");
  empty.finishEmpty();
  assert.match(empty.reply(), /\(empty reply\)/, "a genuinely empty model response keeps its placeholder");
});

test("replay command output renders escaped multiline text and ignores kindless stdout", () => {
  const h = replayHarness();
  const text = "/discuss status\n房间 <b>alpha</b>\n状态: 完成";
  h.emit("command_output", { text });
  h.emit("", "arbitrary child diagnostic");
  const rows = h.view.box.querySelectorAll(".live-command-output");
  assert.equal(rows.length, 1);
  assert.equal(rows[0].textContent, text);
  assert.equal(rows[0].innerHTML, "");
  assert.doesNotMatch(h.view.box.textContent, /arbitrary child diagnostic/);
});

for (const replay of [false, true]) {
  test(`${replay ? "replay" : "live"} marks an accepted proxy side note while its reply is buffered`, async () => {
    const h = replay ? replayHarness() : streamHarness();
    const box = replay ? h.view.box : h.box;
    const c = h.context;
    const start = script.indexOf("function isRuntimeSyntheticUser(");
    vm.runInContext(script.slice(start, script.indexOf("// History is the only durable trace", start)), c);
    vm.runInContext(script.slice(script.indexOf("function addUserBubble("), script.indexOf("function userBubbleSkills(")), c);
    c.textOf = (text) => String(text);
    c.setMessageTimestamp = (node, source) => { if (source) node.dataset.messageId = String(source.message_id); };
    const queue = { sidequeue: c.document.createElement("div"), sidequeuelist: c.document.createElement("ul"),
      sidequeuecount: c.document.createElement("span") };
    const lookup = c.$;
    c.$ = (id) => queue[id] ?? lookup(id);
    const queueStart = script.indexOf("let sideNotesSeq = 0;");
    vm.runInContext(script.slice(queueStart, script.indexOf("async function stopTurn(", queueStart)), c);
    const noteText = "@skills:raw\n<b>原样</b>";
    const notes = [
      { content: noteText, from: "user", delivery_id: "first-delivery" },
      { content: noteText, from: "user", delivery_id: "second-delivery" },
    ];
    let queued = notes;
    c.api = async () => ({ json: async () => ({ notes: queued }) });
    let queueRefreshes = 0;
    const refreshSideNotes = c.refreshSideNotes;
    let refreshed;
    c.refreshSideNotes = () => { queueRefreshes++; return refreshed = refreshSideNotes(); };
    const addMsg = c.addMsg;
    c.addMsg = (...args) => {
      const row = addMsg(...args);
      if (args[4]) c.setMessageTimestamp(row, args[4]);
      row.prepend = (badge) => row.insertBefore(badge, row.children[0] || null);
      return row;
    };
    box.replaceChild = (row, old) => { box.insertBefore(row, old); old.remove(); };

    await c.refreshSideNotes();
    assert.match(queue.sidequeuecount.textContent, /^2 .*等待发送/);
    queued = [{ ...notes[0], delivery_unconfirmed: true }, notes[1]];
    await c.refreshSideNotes();
    assert.match(queue.sidequeuelist.children[0].textContent, /投递待确认/);
    assert.match(queue.sidequeuecount.textContent, /^1 .*等待发送/);
    queued = notes;
    await c.refreshSideNotes();
    h.emit("delta", { delta: "first provisional reply" });
    h.emit("replace", { text: "first reply", message_id: 11 });
    h.emit("proxy_side_note_started", { delivery_id: "first-delivery" });
    assert.match(queue.sidequeuecount.textContent, /^1 .*等待发送/);
    assert.match(queue.sidequeuelist.children[0].textContent, /已发送 · 回复中/);
    assert.doesNotMatch(queue.sidequeuelist.children[1].textContent, /已发送/);
    assert.equal(box.querySelector(".side-note"), null, "start is status only while the reply is buffered");
    await refreshed;

    queued = [notes[1]];
    const beforeCommit = queueRefreshes;
    h.emit("proxy_side_note", {
      role: "user", content: noteText, message_id: 12, proxy_side_note_from: "user",
    });
    h.emit("delta", { delta: "second reply" });
    h.emit("replace", { text: "second reply", message_id: 13 });
    const note = box.querySelector(".side-note");
    assert.match(note.textContent, /@skills:raw\n<b>原样<\/b>/);
    assert.equal(note.innerHTML, "");
    assert.equal(note.dataset.messageId, "12");
    assert.equal(queueRefreshes, beforeCommit + 1);
    await refreshed;
    assert.equal(queue.sidequeuelist.children.length, 1);
    assert.doesNotMatch(queue.sidequeuelist.textContent, /已发送/);
    assert.equal(box.querySelectorAll(".side-note").length, 1);
    const messages = box.children.filter((row) => row === note.parentNode
      || row.matches(".msg.asst.md") && !row.hidden && !row.classList.contains("pending"));
    assert.deepEqual(messages.map((row) => row === note.parentNode ? "note" : row.innerHTML), ["first reply", "note", "second reply"]);

    h.emit("proxy_side_note_started", { delivery_id: "second-delivery" });
    assert.match(queue.sidequeuelist.textContent, /已发送 · 回复中/);
    h.emit("request_error", { error: "TraeCLI lost its connection" });
    await refreshed;
    assert.match(queue.sidequeuecount.textContent, /^1 .*等待发送/);
    assert.doesNotMatch(queue.sidequeuelist.textContent, /已发送/);
    assert.equal(box.querySelectorAll(".side-note").length, 1, "the failed delivery stays in the queue");

    if (replay) {
      const saved = c.document.createElement("div");
      saved._historyProxySideNoteId = 12;
      h.msgs.insertBefore(saved, box);
      h.view.reconcileHistory();
      assert.equal(box.querySelector(".side-note"), null);
    }
  });
}

for (const replay of [false, true]) {
  const source = replay ? "replay" : "live";
  test(`${source} folds consecutive TraeCLI activities while keeping other output visible`, () => {
    const h = replay ? replayHarness() : streamHarness();
    const box = replay ? h.view.box : h.box;
    const emit = (text) => h.emit("command_output", { text });
    const groups = () => Array.from(box.querySelectorAll(".traecli-activity-group"));
    const read = "[traecli] command: Read";
    const glob = "[traecli] command: Glob";
    const tool = "[traecli] tool Search: <b>literal</b>\nsecond line";
    emit(read);
    const [group] = groups();
    const details = group.querySelector("details"), summary = group.querySelector("summary");
    assert.equal(details.open, false);
    assert.equal(summary.textContent, "TraeCLI activity · 1");

    h.emit("rate", { phase: "generation", tokens: 4, elapsed_ms: 1000 });
    emit(glob);
    assert.deepEqual(groups(), [group], "rate updates do not split consecutive rows");
    assert.equal(details.open, false);
    assert.equal(summary.textContent, "TraeCLI activity · 2");
    details.open = true;
    emit(tool);
    assert.equal(group.querySelector("details"), details);
    assert.equal(group.querySelector("summary"), summary);
    assert.equal(details.open, true);
    assert.equal(summary.textContent, "TraeCLI activity · 3");
    assert.deepEqual(group.querySelectorAll(".live-command-output").map((row) => row.textContent), [read, glob, tool]);
    assert.equal(group.querySelectorAll(".live-command-output")[2].innerHTML, "");

    const failure = "[traecli] Failed — command: Read";
    const started = "[traecli] command started";
    emit(failure);
    emit(started);
    const separators = ["Skills selected: example", "[traecli] retrying"];
    for (const text of separators) {
      emit(text);
      emit(started);
    }
    assert.deepEqual(groups().map((card) => card.querySelector("summary").textContent),
      ["TraeCLI activity · 5 · 1 failed", "TraeCLI activity · 1", "TraeCLI activity · 1"]);
    assert.deepEqual(group.querySelectorAll(".live-command-output").map((row) => row.textContent), [read, glob, tool, failure, started]);
    assert.deepEqual(box.children.filter((row) => row.classList.contains("live-command-output")).map((row) => row.textContent),
      separators, "slash-command output and other TraeCLI messages stay at the transcript level");
    assert.equal(groups()[1].querySelector("details").open, false);
    assert.equal(box.querySelector(".execution-group"), null);
  });

  for (const phone of [false, true]) test(`${source} folds a Codex failed command and preserves the committed output (phone=${phone})`, () => {
    const h = replay ? replayHarness({ phone }) : streamHarness({ phone });
    const box = replay ? h.view.box : h.box;
    h.context.setMessageTimestamp ??= () => {};
    const command = "/usr/bin/zsh -lc 'cargo test --bin a token_usage_test_store_is_in_memory -- --nocapture'";
    const preview = command.slice(0, 80) + "...";
    const steps = ["[codex] command: " + preview, "[codex] Failed — command: " + preview];
    const inputId = 17;
    for (const [index, text] of steps.entries()) {
      h.emit("command_output", { text, proxy_input_message_id: inputId, proxy_activity_index: index });
    }

    const group = box.querySelector(".traecli-activity-group");
    const details = group.querySelector("details");
    assert.equal(details.open, false);
    assert.equal(details.querySelector("summary").textContent, "codex activity · 2 · 1 failed");
    details.open = true;
    const verifyActivity = () => {
      const rows = [...details.querySelectorAll(".live-command-output")];
      assert.deepEqual(rows.map((row) => row.textContent), steps);
      assert.equal(rows[1].classList.contains("err"), true);
      assert.deepEqual([...box.querySelectorAll(".live-command-output")], rows);
    };
    verifyActivity();

    const reply = "The command failed. I reran the check.";
    const meta = { message_id: 18 };
    h.emit("delta", { delta: reply });
    h.emit("replace", { ...meta, text: reply, proxy_input_message_id: inputId, proxy_activity: steps });
    if (replay) h.view.finish("ended", meta);
    else { h.emit("done", meta); h.finishEmpty(); }
    assert.equal(box.querySelector(".traecli-activity-group"), group);
    assert.equal(details.open, true);
    assert.deepEqual(visibleAssistantAnswers(box).map((row) => row.textContent), [reply]);
    verifyActivity();
  });

  test(`${source} starts new TraeCLI runs at assistant, tool, and thinking events`, () => {
    const h = replay ? replayHarness() : streamHarness();
    const box = replay ? h.view.box : h.box;
    const emit = (text) => h.emit("command_output", { text: "[traecli] command: " + text });
    emit("Read");
    h.emit("delta", { delta: "Partial answer" });
    assert.match(replay ? h.status() : h.pending(), /Responding…/);
    assert.equal(h.reply(), "Partial answer");
    emit("Glob");
    h.emit("tool", { id: "native", name: "read_file", phase: "started" });
    h.emit("tool", { id: "native", name: "read_file", phase: "finished", ok: true, output: "Native result" });
    emit("Find");
    h.emit("thinking", { text: "Thinking between activity runs" });
    emit("Search");
    assert.deepEqual(Array.from(box.querySelectorAll(".traecli-activity-group"), (card) => card.querySelector("summary").textContent),
      Array(4).fill("TraeCLI activity · 1"));
    assert.match(box.querySelector(".tool-activity").textContent, /Native result/);
    assert.ok(executionRecords(box).some((card) => card.body.textContent === "Thinking between activity runs"));
  });

  for (const phone of [false, true]) test(`${source} interleaves TraeCLI runs and prose through the committed answer (phone=${phone})`, () => {
    const h = replay ? replayHarness({ phone }) : streamHarness({ phone });
    const box = replay ? h.view.box : h.box;
    const phase = box.children.at(-1);
    const output = (text) => h.emit("command_output", { text: "[traecli] " + text });
    const transcript = () => box.children.filter((row) => row !== phase).map((row) =>
      row.classList.contains("traecli-activity-group") ? row.querySelector("summary").textContent : row.innerHTML);

    h.emit("delta", { delta: "First reply" }, { paint: false });
    output("command: Read");
    h.emit("delta", { delta: " \n" });
    assert.equal(box.children.at(-2).hidden, true, "whitespace stays invisible while its paint is pending or complete");
    output("tool Glob");
    assert.deepEqual(transcript(), ["First reply", "TraeCLI activity · 2"],
      "sealing whitespace removes the blank bubble and keeps the same run");
    h.emit("delta", { delta: "\n\nSecond reply" });
    output("command started");
    assert.deepEqual(transcript(), ["First reply", "TraeCLI activity · 2", "\n\nSecond reply", "TraeCLI activity · 1"]);
    assert.ok(Array.from(box.querySelectorAll(".traecli-activity-group")).every((row) => !row.querySelector("details").open));

    h.emit("delta", { delta: "\n\nFinal reply" }, { paint: false });
    h.emit("replace", { text: "First reply \n\n\nSecond reply\n\nFinal reply", message_id: 71 });
    assert.equal(box.children.at(-1), phase);
    assert.match(phase.textContent, /Responding…/);
    assert.deepEqual(transcript(), [
      "First reply", "TraeCLI activity · 2", "\n\nSecond reply", "TraeCLI activity · 1", "\n\nFinal reply",
    ], "the committed full answer updates only the tail");
  });

  test(`${source} seals prose before a TraeCLI failure and keeps ordinary output inline`, () => {
    const h = replay ? replayHarness() : streamHarness();
    const box = replay ? h.view.box : h.box, phase = box.children.at(-1);
    const failure = "[traecli] Failed — command: Read", notice = "[proxy] TraeCLI interrupted.";
    const output = (text) => h.emit("command_output", { text });
    h.emit("delta", { delta: "Before" });
    output("Ordinary command output");
    output(notice);
    h.emit("delta", { delta: " failure" });
    output(failure);
    h.emit("delta", { delta: "After failure" });
    const rows = box.children.filter((row) => row !== phase);
    assert.deepEqual(rows.map((row) => row.querySelector("summary")?.textContent ?? row.textContent), [
      "Before failure", "Ordinary command output", notice, "TraeCLI activity · 1 · 1 failed", "After failure",
    ]);
    assert.equal(rows[3].querySelector(".live-command-output").textContent, failure);
  });

  test(`${source} reuses the last sealed bubble when the commit ends before the final activity`, () => {
    const h = replay ? replayHarness() : streamHarness();
    const box = replay ? h.view.box : h.box;
    const meta = { message_id: 45 };
    h.context.setMessageTimestamp = (row, meta) => { row.dataset.messageId = String(meta.message_id); };
    h.emit("delta", { delta: "Already sealed" });
    h.emit("command_output", { text: "[traecli] command: Read" });
    h.emit("replace", { ...meta, text: "Already sealed" });
    if (replay) h.view.finish("ended", meta);
    else { h.emit("done", meta); h.finishEmpty(); }

    assert.equal(box.children.length, 2, "the commit does not add a trailing placeholder or duplicate reply");
    assert.equal(box.children[0].innerHTML, "Already sealed");
    assert.equal(box.children[0].dataset.messageId, "45");
    assert.equal(box.children[1].querySelector("summary").textContent, "TraeCLI activity · 1");
  });

  for (const [backend, label] of [["traecli", "TraeCLI"], ["codex", "codex"]]) test(`${source} shows ${label} proxy before any activity or answer`, () => {
    const h = replay ? replayHarness() : streamHarness();
    h.context.syncTeamTrigger = () => {};
    h.context.teamDraft = null;
    const lookup = h.context.$;
    h.context.$ = (id) => id === "cmdmenu" ? null : lookup(id);
    h.context.hydrateSubagentBackends([{ id: backend, label, supports_proxy: true }, { id: "other", label: "Other" }]);
    const status = () => replay ? h.status() : h.pending();
    const expectPhase = (label) => assert.ok(status().startsWith((replay ? "" : "◌ ") + label + " · "), status());
    h.emit("thinking_start");
    expectPhase("Waiting for model…");
    h.emit("proxy_backend", { backend: "unknown" });
    expectPhase("Waiting for model…");
    h.emit("proxy_backend", { backend: "other" });
    expectPhase("Waiting for model…");
    h.emit("proxy_backend", { backend });
    expectPhase("Waiting for " + label + "…");
    h.emit("thinking_start");
    expectPhase("Waiting for " + label + "…");
    h.emit("delta", { delta: "answer without activity" });
    expectPhase("Responding…");
  });

  test(`${source} starts a new TraeCLI reply at a delivered proxy side note`, () => {
    const h = replay ? replayHarness() : streamHarness();
    const box = replay ? h.view.box : h.box, phase = box.children.at(-1), c = h.context;
    c.setMessageTimestamp = () => {};
    c.refreshSideNotes = () => {};
    c.addUserBubble = (text, _, parent) => {
      const row = c.document.createElement("div");
      const bubble = c.addMsg("user", text, "user", row);
      parent.appendChild(row);
      return bubble;
    };

    h.emit("proxy_backend", { backend: "traecli" });
    h.emit("delta", { delta: "first" });
    h.emit("command_output", { text: "[traecli] command: Read" });
    h.emit("replace", { text: "first", message_id: 71 });
    h.emit("proxy_side_note", { role: "user", content: "follow up", message_id: 72, proxy_side_note_from: "user" });
    assert.equal(phase.textContent, (replay ? "" : "◌ ") + "Waiting for TraeCLI… · 0:00");
    h.emit("delta", { delta: "second" });
    h.emit("command_output", { text: "[traecli] command: Glob" });
    h.emit("replace", { text: "second", message_id: 73 });

    const records = box.children.filter((row) => row !== phase);
    assert.deepEqual(records.map((row) => row.querySelector("summary")?.textContent || row.textContent), [
      "first", "TraeCLI activity · 1", "follow up", "second", "TraeCLI activity · 1",
    ]);
  });
}

test("clipped TraeCLI replay restores the omitted prefix and cancels the sealed bubble's pending paint", () => {
  const h = deferredReplayPaintHarness(), box = h.view.box;
  h.context.setMessageTimestamp = () => {};
  h.emit("delta", { delta: "retained reply" });
  assert.equal(h.timers.size, 1);
  h.emit("command_output", { text: "[traecli] tool Glob" });
  assert.equal(h.timers.size, 0);
  assert.equal(box.children[0].innerHTML, "retained reply");
  h.emit("delta", { delta: "\n\nfinal reply" });
  h.emit("replace", { text: "omitted reply\n\nretained reply\n\nfinal reply", message_id: 51 });
  h.view.finish("ended", { message_id: 51 });
  assert.equal(box.children.length, 3);
  assert.equal(box.children[0].innerHTML, "omitted reply\n\nretained reply");
  assert.equal(box.children[1].querySelector("summary").textContent, "TraeCLI activity · 1");
  assert.equal(box.children[2].innerHTML, "\n\nfinal reply");
});

test("replay merges adjacent TraeCLI folds when stored history takes over the split reply", async () => {
  const messages = [{ role: "user", message_id: 70, content: "question" }];
  const h = retainedHistoryHarness(messages), c = h.c;
  c.setMessageTimestamp ??= () => {};
  c.addMsg = (role, text, cls, parent) => {
    assert.equal(role, "command");
    const row = c.document.createElement("div");
    row.className = "msg " + cls;
    row.textContent = text;
    return parent.appendChild(row);
  };
  await c.loadHistory();
  const pending = c.attachEvents();
  await h.settle();
  const frame = (kind, data) => "event: " + kind + "\ndata: " + JSON.stringify(data) + "\n\n";
  const body = "one reply\n\nlast reply";
  const steps = ["[traecli] command: Read", "[traecli] Failed — command: Read"];
  await h.frame(frame("command_output", { text: steps[0] })
    + frame("delta", { delta: "one reply", user_message: { message_id: 70 } })
    + frame("command_output", { text: steps[1] })
    + frame("delta", { delta: "\n\nlast reply" })
    + frame("replace", { text: body, message_id: 71 }));
  const box = c.recoveredView.box;
  const groups = () => Array.from(box.querySelectorAll(".traecli-activity-group"));
  const [first, second] = groups();
  assert.deepEqual(visibleAssistantAnswers(box).map((row) => row.textContent), ["one reply", "\n\nlast reply"]);
  second.querySelector("details").open = true;

  messages.push({ role: "assistant", message_id: 71, content: body });
  await c.loadHistory();
  assert.deepEqual(visibleAssistantAnswers(h.root).map((row) => row.textContent), [body]);
  assert.deepEqual(Array.from(h.root.querySelectorAll(".traecli-activity-group")), [first]);
  assert.equal(first.nextElementSibling._historyAssistant.messageId, 71);
  assert.equal(first.querySelector("details").open, true);
  assert.equal(first.querySelector("summary").textContent, "TraeCLI activity · 2 · 1 failed");
  assert.deepEqual(first.querySelectorAll(".live-command-output").map((row) => row.textContent), steps);
  await c.loadHistory();
  assert.deepEqual(Array.from(h.root.querySelectorAll(".traecli-activity-group")), [first]);
  assert.equal(first.querySelector("summary").textContent, "TraeCLI activity · 2 · 1 failed");
  await h.frame(frame("done", { message_id: 71 }));
  await pending;
});

for (const notice of ["", "[traecli] Waiting to compact context."]) test(
  `replay keeps TraeCLI activity around a canonical proxy side note (notice=${!!notice})`, async () => {
  const messages = [{ role: "user", message_id: 70, content: "question" }];
  const h = retainedHistoryHarness(messages), c = h.c;
  c.setMessageTimestamp ??= () => {};
  c.refreshSideNotes = () => {};
  c.addUserBubble = (text, _index, parent, source) => {
    const row = c.document.createElement("div");
    const bubble = c.document.createElement("div");
    bubble.className = "msg user" + (source?.proxy_side_note_from ? " side-note" : "");
    bubble.textContent = text;
    row.appendChild(bubble);
    parent.appendChild(row);
    return bubble;
  };
  c.addMsg = (role, text, cls, parent) => {
    assert.equal(role, "command");
    const row = c.document.createElement("div");
    row.className = "msg " + cls;
    row.textContent = text;
    return parent.appendChild(row);
  };
  await c.loadHistory();
  const pending = c.attachEvents();
  await h.settle();
  const frame = (kind, data) => "event: " + kind + "\ndata: " + JSON.stringify(data) + "\n\n";
  const note = { role: "user", message_id: 72, content: "follow up", proxy_side_note_from: "user" };
  const firstReply = { role: "assistant", message_id: 71, content: "reply one" };
  const secondReply = { role: "assistant", message_id: 73, content: "reply two" };
  await h.frame(frame("delta", { delta: firstReply.content, user_message: { message_id: 70 } })
    + frame("command_output", { text: "[traecli] command: Read" })
    + (notice ? frame("command_output", { text: notice }) : "")
    + frame("replace", { text: firstReply.content, message_id: 71 })
    + frame("proxy_side_note", note)
    + frame("command_output", { text: "[traecli] command: Glob" })
    + frame("delta", { delta: secondReply.content })
    + frame("replace", { text: secondReply.content, message_id: 73 }));
  const box = c.recoveredView.box;
  const [first, second] = box.querySelectorAll(".traecli-activity-group");
  const beforeNote = notice ? first.nextElementSibling : first;
  if (notice) assert.equal(beforeNote.textContent, notice);
  const label = (row) => row.querySelector(".live-command-output")?.textContent || row.textContent;
  const names = ["reply one", "[traecli] command: Read", ...(notice ? [notice] : []),
    "follow up", "[traecli] command: Glob", "reply two"];
  assert.deepEqual(box.children.slice(0, -1).map(label), names);
  second.querySelector("details").open = true;

  messages.push(firstReply, note);
  await c.loadHistory();
  if (notice) assert.equal(first.nextElementSibling, beforeNote);
  assert.equal(beforeNote.nextElementSibling._historyProxySideNoteId, 72);
  assert.equal(second.parentNode, box, "the uncommitted reply and its activity still belong to replay");
  messages.push(secondReply);
  await c.loadHistory();
  assert.deepEqual(h.root.children.filter((row) => row !== box).slice(1).map(label), names);
  assert.deepEqual(Array.from(h.root.querySelectorAll(".traecli-activity-group")), [first, second]);
  assert.equal(first.querySelector("summary").textContent, "TraeCLI activity · 1");
  assert.equal(second.querySelector("summary").textContent, "TraeCLI activity · 1");
  assert.equal(second.querySelector("details").open, true);
  if (notice) assert.equal(first.nextElementSibling, beforeNote);
  await h.frame(frame("done", { message_id: 73 }));
  await pending;
});

test("a live turn containing only folded TraeCLI activity suppresses the empty reply", () => {
  const h = streamHarness();
  h.emit("command_output", { text: "[traecli] command: Read" });
  h.emit("command_output", { text: "[traecli] tool Glob" });
  h.emit("done", "");
  h.finishEmpty();

  assert.deepEqual(h.box.children.map((row) => row.className), ["msg asst traecli-activity-group"]);
  assert.equal(h.box.querySelector("summary").textContent, "TraeCLI activity · 2");
  assert.equal(h.box.querySelector("details").open, false);
});

test("a live proxy commit restores steps when no activity frames reached the client", () => {
  const h = streamHarness();
  const steps = ["[traecli] command started", "[traecli] Failed — tool read", "[traecli] tool glob"];
  h.emit("replace", { text: "", message_id: 41, proxy_activity: steps });
  h.emit("done", { message_id: 41 });
  h.finishEmpty();
  assert.deepEqual(Array.from(h.box.querySelectorAll(".live-command-output"), (row) => row.textContent), steps);
  const groups = h.box.querySelectorAll(".traecli-activity-group");
  assert.deepEqual(Array.from(groups, (group) => group._proxyActivityReplyId), [41]);
  assert.equal(visibleAssistantAnswers(h.box).length, 0);
  const details = groups[0].querySelector("details");
  assert.equal(details.open, false);
  assert.equal(details.querySelector("summary").textContent, "TraeCLI activity · 3 · 1 failed");
  assert.equal(details.querySelector(".live-command-output.err").textContent, steps[1]);
});

function proxyTranscript(root) {
  return Array.from(root.children).flatMap((row) => {
    if (row.hidden || row.classList.contains("pending")) return [];
    if (row.matches(".traecli-activity-group")) {
      return [[row.querySelector("summary").textContent,
        ...Array.from(row.querySelectorAll(".live-command-output"), (line) => line.textContent)]];
    }
    if (row.matches(".msg.asst.md") || row.matches(".msg.user")) return [row.textContent.trim()];
    return proxyTranscript(row);
  });
}

function proxySideNoteHarness(replay, phone) {
  const h = replay ? replayHarness({ phone }) : streamHarness({ phone });
  const c = h.context;
  c.setMessageTimestamp = () => {};
  c.refreshSideNotes = () => {};
  c.addUserBubble = (text, _, parent) => {
    const row = c.document.createElement("div");
    const bubble = c.addMsg("user", text, "user", row);
    parent.appendChild(row);
    return bubble;
  };
  return h;
}

for (const replay of [false, true]) for (const phone of [false, true]) {
  test(`${replay ? "replay" : "live"} replaces provisional commands that all belong to the side note (phone=${phone})`, () => {
    const h = proxySideNoteHarness(replay, phone);
    const box = replay ? h.view.box : h.box;

    const first = { message_id: 71, proxy_input_message_id: 70, text: "Before admission" };
    const note = { role: "user", message_id: 72, content: "Follow up", proxy_side_note_from: "user" };
    const steps = ["[codex] command: read", "[codex] command: verify"];
    const reply = { message_id: 73, proxy_input_message_id: note.message_id, text: "After steer 🚀",
      proxy_activity: steps, proxy_activity_offsets: [0, 0] };
    const commands = () => Array.from(box.querySelectorAll(".live-command-output"), (row) => row.textContent);

    h.emit("delta", { delta: first.text, proxy_input_message_id: first.proxy_input_message_id });
    steps.forEach((text, index) => h.emit("command_output", {
      text, proxy_input_message_id: first.proxy_input_message_id, proxy_activity_index: index,
    }));
    h.emit("delta", { delta: "\n\n" + reply.text, proxy_input_message_id: first.proxy_input_message_id });
    assert.deepEqual(commands(), steps, "the live previews start under the original input");

    h.emit("replace", first);
    h.emit("proxy_side_note", note);
    h.emit("replace", reply);
    if (replay) h.view.finish("ended", reply);
    else { h.emit("done", reply); h.finishEmpty(); }

    assert.deepEqual(commands(), steps);
    assert.deepEqual(proxyTranscript(box), [first.text, note.content, ["codex activity · 2", ...steps], reply.text]);
  });

  test(`${replay ? "replay" : "live"} moves a command-only recovery under the side note (phone=${phone})`, () => {
    const h = proxySideNoteHarness(replay, phone);
    const box = replay ? h.view.box : h.box;
    const command = "[codex] command: printf after";
    const note = { role: "user", message_id: 72, content: "Follow up", proxy_side_note_from: "user" };
    const reply = { message_id: 73, proxy_input_message_id: note.message_id, text: "",
      proxy_activity: [command], proxy_activity_offsets: [0] };
    const commands = () => Array.from(box.querySelectorAll(".live-command-output"), (row) => row.textContent);

    h.emit("command_output", { text: command, proxy_input_message_id: 70, proxy_activity_index: 0 });
    assert.deepEqual(commands(), [command]);
    h.emit("replace", { text: "", message_id: 71, proxy_input_message_id: 70 });
    h.emit("proxy_side_note", note);
    h.emit("replace", reply);
    if (replay) h.view.finish("ended", reply);
    else { h.emit("done", reply); h.finishEmpty(); }

    assert.deepEqual(commands(), [command]);
    assert.deepEqual(proxyTranscript(box), [note.content, ["codex activity · 1", command]]);
  });
}

for (const replay of [false, true]) {
  test(`${replay ? "replay" : "live"} refreshes history for a recovered reply without replacing the current answer`, () => {
    const h = proxySideNoteHarness(replay, false);
    const box = replay ? h.view.box : h.box;
    let refreshes = 0;
    h.context.loadHistory = () => { refreshes++; };
    h.emit("delta", { delta: "Current reply", proxy_input_message_id: 74 });
    h.emit("replace", { text: "Recovered reply", message_id: 73, proxy_input_message_id: 72,
      proxy_before_input: true, proxy_activity: ["[codex] command: printf after"], proxy_activity_offsets: [15] });
    if (replay) h.view.finish("ended", {});
    else { h.emit("done", {}); h.finishEmpty(); }

    assert.equal(refreshes, 1);
    assert.deepEqual(proxyTranscript(box), ["Current reply"]);
  });
}

for (const replay of [false, true]) for (const [backend, label] of [["codex", "codex"], ["traecli", "TraeCLI"]]) {
  for (const missing of ["none", "activity", "prose", "all"]) {
    test(`${replay ? "replay" : "live"} preserves ${backend} proxy offsets with missing ${missing}`, () => {
      const h = replay ? replayHarness() : streamHarness();
      h.context.setMessageTimestamp ??= () => {};
      const box = replay ? h.view.box : h.box;
      const steps = [`[${backend}] tool read`, `[${backend}] Failed — command: read`, `[${backend}] tool read`];
      const prose = ["  Opening 🧭", " \n", "\n\nInterim 🚀", "\n\nConclusion"];
      const text = prose.join("");
      const offsets = steps.map((_, index) => prose.slice(0, index + 1).join("").length);
      const source = { proxy_input_message_id: 17 };
      const reply = { ...source, text, message_id: 18, proxy_activity: steps, proxy_activity_offsets: offsets };
      const expected = ["Opening 🧭", [`${label} activity · 2 · 1 failed`, ...steps.slice(0, 2)],
        "Interim 🚀", [`${label} activity · 1`, steps[2]], "Conclusion"];
      const groups = () => Array.from(box.querySelectorAll(".traecli-activity-group"));
      if (missing !== "all") {
        for (const [index, delta] of prose.entries()) {
          if (missing !== "prose" || index !== 2) h.emit("delta", { ...source, delta });
          if (steps[index] && (missing !== "activity" || index === 2)) {
            h.emit("command_output", { ...source, text: steps[index], proxy_activity_index: index });
          }
        }
        if (missing !== "prose") groups().at(-1).querySelector("details").open = true;
      }
      const originalGroup = groups()[0];
      if (missing === "none") assert.deepEqual(proxyTranscript(box), expected);
      h.emit("replace", reply);
      if (replay) h.view.finish("ended", reply);
      else { h.emit("done", reply); h.finishEmpty(); }
      assert.deepEqual(proxyTranscript(box), expected);
      assert.deepEqual(groups().map((group) => !!group.querySelector("details").open),
        [false, missing === "none" || missing === "activity"]);
      if (missing === "none") assert.equal(groups()[0], originalGroup, "the complete stream keeps its existing folds");
    });
  }
}

test("a complete Codex activity commit restores an open legacy group", () => {
  const legacyKey = 'traecli-activity:["","s",41,2]';
  const mergedKey = 'traecli-activity:["","s",41,0]';
  const storage = new Map([["serve.foldopen", JSON.stringify([legacyKey])]]);
  const h = streamHarness({ storage });
  const steps = ["[codex] command: sample", "[codex] Failed — command: sample", "[codex] command: retry"];
  for (const [index, text] of steps.entries()) {
    h.emit("command_output", { text, proxy_input_message_id: 40, proxy_activity_index: index });
  }
  const group = h.box.querySelector(".traecli-activity-group");
  const details = group.querySelector("details");
  assert.equal(details.open, false);

  h.emit("replace", { text: "", message_id: 41, proxy_input_message_id: 40, proxy_activity: steps });
  assert.equal(h.box.querySelector(".traecli-activity-group"), group);
  assert.equal(details.open, true);
  assert.deepEqual(JSON.parse(storage.get("serve.foldopen")), [mergedKey]);
});

for (const phone of [false, true]) for (const historyFirst of [false, true]) {
  test(`proxy activity hands off before replace during a side-note resume (phone=${phone}, historyFirst=${historyFirst})`, async () => {
    const preview = "[traecli] command: read";
    const messages = [{ role: "user", message_id: 70, content: "question" }];
    const intro = "Opening 🧭";
    const reply = { role: "assistant", message_id: 71, content: intro + "\n\nfirst reply",
      proxy_activity: [preview], proxy_activity_offsets: [intro.length], proxy_input_message_id: 70 };
    if (historyFirst) messages.push(reply);
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    c.setMessageTimestamp ??= () => {};
    const frame = (kind, data) => "event: " + kind + "\ndata: " + JSON.stringify(data) + "\n\n";
    const groups = () => Array.from(h.root.querySelectorAll(".traecli-activity-group"));
    await c.loadHistory();
    const pending = c.attachEvents();
    await h.settle();
    await h.frame(frame("delta", { delta: intro, proxy_input_message_id: 70, user_message: { message_id: 70 } })
      + frame("command_output", {
      text: preview, proxy_input_message_id: 70, proxy_activity_index: 0, user_message: { message_id: 70 },
    }) + frame("delta", { delta: "\n\nfirst reply", proxy_input_message_id: 70 }));
    assert.equal(groups().length, 1, "the replay of a mounted reply does not create a second fold");
    groups()[0].querySelector("details").open = true;
    if (!historyFirst) {
      messages.push(reply);
      await c.loadHistory();
    }
    const verify = () => {
      const [group] = groups();
      assert.equal(groups().length, 1);
      assert.equal(group.parentNode._historyAssistant.messageId, 71);
      assert.equal(group.querySelector("details").open, true);
      assert.equal(group.querySelector(".traecli-activity-items").textContent, preview);
      assert.deepEqual(proxyTranscript(h.root), ["question", intro, ["TraeCLI activity · 1", preview], "first reply"]);
    };
    verify();
    const proxyActivity = historyFirst ? { proxy_activity_in_history: true } : {
      proxy_activity: [preview], proxy_activity_offsets: [intro.length],
    };
    await h.frame(frame("replace", { text: reply.content, message_id: 71, proxy_input_message_id: 70, ...proxyActivity }));
    verify();
    await h.frame(frame("done", { message_id: 71 }));
    await pending;
    verify();
  });
}

for (const phone of [false, true]) test(`proxy offsets keep a clipped history reply and side note ordered while paging (phone=${phone})`, async () => {
  const frame = (kind, data) => `event: ${kind}\ndata: ${JSON.stringify(data)}\n\n`;
  const preview = "[codex] tool read";
  const user = { role: "user", message_id: 70, content: "question" };
  const note = { role: "user", message_id: 72, content: "follow up", proxy_side_note_from: "user" };
  const replyFor = (input, first, last) => ({
    role: "assistant", message_id: input.message_id + 1, content: first + "\n\n" + last,
    proxy_input_message_id: input.message_id, proxy_activity: [preview], proxy_activity_offsets: [first.length],
  });
  const reply = replyFor(user, "First 🧭", "Answer"), followUp = replyFor(note, "Next 🚀", "Result");
  const messages = [user, reply, note, followUp];
  const h = retainedHistoryHarness(messages, { phone }), c = h.c;
  c.setMessageTimestamp ??= () => {};
  c.refreshSideNotes = () => {};
  const add = c.addUserBubble;
  c.addUserBubble = (text, index, parent, source) => {
    const bubble = add(text, index, parent, source);
    if (source?.proxy_side_note_from) bubble.classList.add("side-note");
    return bubble;
  };
  vm.runInContext(script.slice(script.indexOf("async function loadOlderHistory()"),
    script.indexOf("// Minimal DOM harnesses mount the transcript")), c);
  const group = ["codex activity · 1", preview];
  const expected = ["First 🧭", group, "Answer", "follow up", "Next 🚀", group, "Result"];
  await c.loadHistory({ messages: messages.slice(1), histTotal: messages.length });
  assert.deepEqual(proxyTranscript(h.root), expected, "the initial window has no input row");
  const history = delayReplayHistory(c, messages);
  const paging = c.loadOlderHistory();
  await history.reading;
  const pending = c.attachEvents();
  await h.settle();
  const emitProseAndActivity = (reply, delta, extra) =>
    frame("delta", { proxy_input_message_id: reply.proxy_input_message_id, delta, ...extra })
    + frame("command_output", { proxy_input_message_id: reply.proxy_input_message_id, proxy_activity_index: 0, text: preview });
  await h.frame(emitProseAndActivity(reply, "First 🧭", { user_message: { message_id: 70 } }));
  assert.deepEqual(proxyTranscript(h.root), expected, "scoped prose and activity do not replay over mounted history before replace");
  await h.frame(frame("replace", { ...reply, text: reply.content }) + frame("proxy_side_note", note)
    + emitProseAndActivity(followUp, "Next 🚀"));
  assert.deepEqual(proxyTranscript(h.root), expected, "the identical preview belongs to each of its own replies");
  history.release();
  await paging;
  assert.deepEqual(proxyTranscript(h.root), ["question", ...expected]);
  await h.frame(frame("replace", { ...followUp, text: followUp.content }) + frame("done", { message_id: 73 }));
  await pending;
  assert.deepEqual(proxyTranscript(h.root), ["question", ...expected]);
});

test("proxy offsets hand a recovered reply to history with independent fold state", async () => {
  const messages = [{ role: "user", message_id: 40, content: "question" }];
  const h = retainedHistoryHarness(messages), c = h.c;
  c.setMessageTimestamp ??= () => {};
  const frame = (kind, data) => `event: ${kind}\ndata: ${JSON.stringify(data)}\n\n`;
  const preview = "[codex] tool read", opening = "Opening 🧭", interim = "\n\nInterim";
  const reply = { role: "assistant", message_id: 41, proxy_input_message_id: 40, content: opening + interim + "\n\nConclusion",
    proxy_activity: [preview, preview], proxy_activity_offsets: [opening.length, opening.length + interim.length] };
  const group = ["codex activity · 1", preview];
  const expected = ["question", opening, group, interim.trim(), group, "Conclusion"];
  const groups = () => Array.from(h.root.querySelectorAll(".traecli-activity-group"));
  const verify = () => {
    assert.deepEqual(proxyTranscript(h.root), expected);
    assert.deepEqual(groups().map((group) => !!group.querySelector("details").open), [false, true]);
  };
  await c.loadHistory();
  const pending = c.attachEvents();
  await h.settle();
  await h.frame(frame("command_output", { text: preview, proxy_input_message_id: 40, proxy_activity_index: 1,
    user_message: { message_id: 40 } }));
  groups()[0].querySelector("details").open = true;
  await h.frame(frame("replace", { ...reply, text: reply.content }));
  verify();
  assert.equal(groups()[0].parentNode._proxyActivityReplyId, 41);
  messages.push(reply);
  await c.loadHistory();
  verify();
  assert.ok(groups().every((group) => group.parentNode._historyAssistant.messageId === 41));
  await h.frame(frame("done", { message_id: 41 }));
  await pending;
  verify();
});

for (const phone of [false, true]) test(`incomplete activity maps repeated previews to their own folds (phone=${phone})`, () => {
  const preview = "[traecli] tool read";
  const steps = [preview, "[traecli] Waiting to compact context.", preview];
  for (const index of [null, 0, 2]) {
    const h = streamHarness({ phone });
    h.emit("command_output", { text: preview, ...(index === null ? {} : { proxy_input_message_id: 17, proxy_activity_index: index }) });
    h.box.querySelector(".traecli-activity-group").querySelector("details").open = true;
    h.emit("replace", { text: "reply", message_id: 18, proxy_input_message_id: 17, proxy_activity: steps });
    const groups = h.box.querySelectorAll(".traecli-activity-group");
    assert.deepEqual(Array.from(groups, (group) => !!group.querySelector("details").open), [index !== 2, index === 2]);
  }
});

for (const phone of [false, true]) test(`clipped proxy replay hands off activity by reply ID (phone=${phone})`, async () => {
  const messages = [{ role: "user", message_id: 70, content: "question" }];
  const h = retainedHistoryHarness(messages, { phone }), c = h.c;
  c.setMessageTimestamp ??= () => {};
  c.refreshSideNotes = () => {};
  c.addUserBubble = (text, _index, parent, source) => {
    const row = c.document.createElement("div");
    const bubble = c.document.createElement("div");
    bubble.className = "msg user" + (source?.proxy_side_note_from ? " side-note" : "");
    bubble.textContent = text;
    row.appendChild(bubble);
    parent.appendChild(row);
    return bubble;
  };
  const frame = (kind, data) => "event: " + kind + "\ndata: " + JSON.stringify(data) + "\n\n";
  const failure = "[traecli] Failed — command: test";
  const sharedStep = "[traecli] tool read";
  const first = { role: "assistant", message_id: 71, content: "merged answer",
    proxy_activity: ["[traecli] command: omitted", failure, sharedStep] };
  const note = { role: "user", message_id: 72, content: "follow up", proxy_side_note_from: "user" };
  const continuation = { role: "assistant", message_id: 73, content: "", proxy_activity: [sharedStep] };
  await c.loadHistory();
  const pending = c.attachEvents();
  await h.settle();
  await h.frame(frame("command_output", { text: sharedStep, user_message: { message_id: 70 } }));
  const { box } = c.recoveredView;
  box.querySelector(".traecli-activity-group").querySelector("details").open = true;
  await h.frame(frame("replace", { ...first, text: first.content }) + frame("proxy_side_note", note)
    + frame("command_output", { text: sharedStep }) + frame("replace", { ...continuation, text: "" }));
  const steps = (root) => Array.from(root.querySelectorAll(".live-command-output"), (row) => row.textContent);
  assert.deepEqual(steps(box), [...first.proxy_activity, ...continuation.proxy_activity]);

  messages.push(first, note, continuation);
  const verify = () => {
    const stored = h.root.children.filter((row) => row._historyAssistant?.hasProxyActivity);
    assert.deepEqual(stored.map((row) => row._historyAssistant.messageId), [71, 73]);
    assert.deepEqual(steps(h.root), [...first.proxy_activity, ...continuation.proxy_activity]);
    assert.deepEqual(Array.from(stored[0].querySelectorAll("details"), (fold) => !!fold.open), [true]);
    assert.equal(!!stored[1].querySelector("details").open, false, "equal previews belong to different replies");
    assert.equal(stored[0].querySelector("summary").textContent, "TraeCLI activity · 3 · 1 failed");
    assert.equal(stored[0].querySelector("details").querySelector(".err").textContent, failure);
    assert.deepEqual(visibleAssistantAnswers(h.root).map((row) => row.textContent), [first.content]);
  };
  if (!phone) {
    await c.loadHistory();
    assert.deepEqual(steps(box), [], "all matching transient rows have been retired");
    verify();
  }
  await h.frame(frame("done", { message_id: 73 }));
  await pending;
  verify();
});

test("request error detail survives replay completion and history reload", async () => {
  const detail = "request failed: 502 Bad Gateway upstream reset";
  const messages = [{ role: "assistant", content: "[Request failed this round; please retry or rephrase]", request_error: detail }];
  const h = retainedHistoryHarness(messages), c = h.c;
  c.addMsg = (role, text, cls, parent = h.root) => {
    const row = c.document.createElement("div");
    row.className = "msg " + cls; row.dataset.role = role; row.textContent = text;
    return parent.appendChild(row);
  };
  const pending = c.attachEvents();
  await h.settle();
  await h.frame("event: request_error\ndata: " + JSON.stringify({ error: detail }) + "\n\n");
  assert.match(h.root.textContent, /502 Bad Gateway upstream reset/);
  await h.frame("event: done\ndata: \n\n");
  await pending;
  assert.equal(c.eventStreamEnded, true);
  assert.equal(h.historyCalls.length, 1);
  assert.equal(h.root.querySelectorAll(".live-request-error").length, 0);
  assert.equal(h.root.querySelectorAll(".request-error").length, 1);
  assert.match(h.root.textContent, /502 Bad Gateway upstream reset/);
  await c.loadHistory();
  assert.equal(h.root.querySelectorAll(".request-error").length, 1, "refresh must retain exactly one diagnostic");
});

test("request error detail is recovered by a new page from history alone", () => {
  const detail = "request failed: 400 invalid tool arguments";
  const h = coldHistoryHarness("");
  h.mount(JSON.stringify([{ role: "assistant", content: "[Request failed this round; please retry or rephrase]", request_error: detail }]));
  assert.equal(h.root.querySelectorAll(".request-error").length, 1);
  assert.match(h.root.textContent, /400 invalid tool arguments/);
  assert.match(h.root.textContent, /Request failed this round/);
});

for (const phone of [false, true]) {
  test(`session isolation regression: folded nodes cannot revive in a new transcript (phone=${phone})`, async () => {
    const h = sessionIsolationHarness([{ role: "tool", content: "A tool" }, { role: "assistant", content: "A answer" }], phone), c = h.c;
    await c.loadHistory();
    assert.equal(h.root.querySelectorAll(".execution-group").length, 1, "the reproduction must retain real grouped nodes");
    const oldGroups = h.root._executionGroups;
    c.api = async () => ({ json: async () => ({ id: "b" }) });
    await h.newButton.onclick();
    c.addMsg("user", "B user", "user");
    c.pendingInputAnchor(h.root);
    assert.doesNotMatch(h.root.textContent, /A tool|A answer/, "send must not resurrect the previous session's cached nodes");
    oldGroups.restore(); oldGroups.sync();
    assert.doesNotMatch(h.root.textContent, /A tool|A answer/, "an obsolete group callback must remain inert");
  });

  test(`session isolation regression: first input removes the new-session placeholder (phone=${phone})`, async () => {
    const h = sessionIsolationHarness([], phone), c = h.c;
    c.api = async () => ({ json: async () => ({ id: "b" }) });
    await h.newButton.onclick();
    assert.match(h.root.textContent, /new session — type below to start\./);
    Object.assign(c, {
      canSend: () => true, validateSkillInput: () => true, closeCommandMenu() {},
      dispatchComposerCommands: function* () {}, prepareTurnSession: async () => "b",
      captureSkillPick: () => ({ skills: [] }), setPromptValue: (value) => { h.prompt.value = value; },
      addLiveUserBubble(text) { const row = c.addMsg("user", text, "user"); return { parentNode: row }; },
      pendingImages: [], promptComposing: false, lastHistoryEndsUnanswered: false,
    });
    const lookup = c.$;
    c.$ = (id) => ["omodel", "oagent", "oeffort"].includes(id) ? { value: "" } : lookup(id);
    c.document.querySelectorAll = () => [];
    h.prompt.value = "B question";
    const start = script.indexOf("async function send()"), end = script.indexOf("  stopStaleFollow(); // this turn", start);
    vm.runInContext(script.slice(start, end) + "\n}", c);
    await c.send();
    assert.match(h.root.textContent, /B question/);
    assert.doesNotMatch(h.root.textContent, /new session — type below to start\./, "the first submitted input replaces the empty state");
    const view = c.recoveredProgressView("b");
    try {
      c.handleReplayEvent("b", "thinking", JSON.stringify({ text: "B thought" }), view);
      assert.match(h.root.textContent, /B thought/);
      assert.doesNotMatch(h.root.textContent, /new session — type below to start\./);
    } finally { view.remove(); }
  });

  test(`session isolation regression: navigation and failed history never mix replay with old rows (phone=${phone})`, async () => {
    const h = sessionIsolationHarness([{ role: "assistant", content: "A answer" }], phone), c = h.c;
    await c.loadHistory();
    c.switchSession("b", false);
    assert.doesNotMatch(h.root.textContent, /A answer/, "selection must immediately leave the old transcript");
    let rejectHistory;
    c.api = () => new Promise((_, reject) => { rejectHistory = reject; });
    const history = c.loadHistory(), events = c.attachEvents();
    await h.settle();
    try {
      await h.frame('event: thinking\ndata: {"text":"B thought"}\n\n');
      assert.match(h.root.textContent, /B thought/);
      assert.doesNotMatch(h.root.textContent, /A answer/);
      rejectHistory(new Error("B history unavailable"));
      await history;
      assert.match(h.root.textContent, /history failed: B history unavailable/);
      assert.doesNotMatch(h.root.textContent, /A answer/, "history failure must retain only the selected owner's replay");
      assert.equal(c.recoveredView.box.parentNode, h.root);
    } finally {
      c.pauseHistoryRetry("b"); c.abortEvents(); await events;
    }
  });

  test(`session isolation regression: same sid on another server has independent history and pending input (phone=${phone})`, async () => {
    const h = sessionIsolationHarness([{ role: "assistant", content: "A answer" }], phone), c = h.c;
    await c.loadHistory();
    const row = c.addMsg("user", "A pending", "user"), inputsA = c.pendingUserInputs;
    inputsA.set("s", [{ row, prompt: "A pending", minIndex: 1 }]);
    c.store.base = "https://server-b";
    await c.loadHistory({ sessionId: "s", messages: [{ role: "assistant", content: "B answer" }], histTotal: 1 });
    assert.match(h.root.textContent, /B answer/);
    assert.doesNotMatch(h.root.textContent, /A answer|A pending/, "another server cannot carry pending rows for an equal sid");
    assert.equal(inputsA.get("s")[0].row, row, "the original server keeps its unacknowledged input");
    c.store.base = "https://server";
    await c.loadHistory({ sessionId: "s", messages: [{ role: "assistant", content: "A answer" }], histTotal: 1 });
    assert.match(h.root.textContent, /A pending/);
    assert.doesNotMatch(h.root.textContent, /B answer/);
  });

  for (const outcome of ["failed", "accepted"]) test(`session isolation regression: side-note ${outcome} result cannot touch another owner (phone=${phone})`, async () => {
    const h = sessionIsolationHarness([], phone), c = h.c, button = { disabled: false }, lookup = c.$;
    let finish;
    const errors = [], cleared = [];
    Object.assign(c, {
      $: (id) => id === "sidenote" ? button : lookup(id), pendingImages: [],
      note() {}, scrollToLatest() {}, clearDraft: (sid) => cleared.push(sid),
      setPromptValue: (value) => { h.prompt.value = value; },
      api: () => new Promise((resolve, reject) => { finish = outcome === "failed" ? reject : resolve; }),
      addMsg: (...args) => errors.push(args),
    });
    const start = script.indexOf("async function sendSideNote(");
    vm.runInContext(script.slice(start, script.indexOf("async function stopTurn(", start)), c);
    h.prompt.value = "A side note";
    const sending = c.sendSideNote();
    c.store.base = "https://server-b";
    finish(outcome === "failed" ? new Error("A transport failed") : undefined);
    await sending;
    assert.equal(errors.length, 0, "a late failure must not append an error to another server's transcript");
    assert.equal(h.prompt.value, "A side note", "an acknowledgment for the previous server must not erase the shown draft");
    assert.deepEqual(cleared, []);
    assert.equal(button.disabled, false);
  });

  test(`session isolation regression: side-note queue response belongs to its server and sid (phone=${phone})`, async () => {
    const h = sessionIsolationHarness([], phone), c = h.c;
    let finish;
    const rendered = [];
    c.api = () => new Promise((resolve) => { finish = (notes) => resolve({ json: async () => ({ notes }) }); });
    const start = script.indexOf("let sideNotesSeq = 0;");
    vm.runInContext(script.slice(start, script.indexOf("async function stopTurn(", start)), c);
    c.renderSideNotes = (notes) => rendered.push(notes);
    const queue = c.refreshSideNotes();
    c.store.base = "https://server-b";
    finish([{ content: "A queued note" }]);
    await queue;
    assert.equal(rendered.length, 0, "the old server's queue must not render for an equal sid");
    const current = c.refreshSideNotes();
    finish([{ content: "B queued note" }]);
    await current;
    assert.equal(rendered.length, 1);
    assert.equal(rendered[0][0].content, "B queued note");
  });

  test(`session isolation regression: history response stays retired after server ABA (phone=${phone})`, async () => {
    const h = sessionIsolationHarness([], phone), c = h.c;
    let finish;
    c.api = () => new Promise((resolve) => { finish = () => resolve({ headers: { get: () => "1" },
      json: async () => [{ role: "assistant", content: "obsolete A body" }] }); });
    const loading = c.loadHistory();
    c.store.base = "https://server-b"; c.ensureTranscriptOwner();
    c.store.base = "https://server"; c.ensureTranscriptOwner();
    finish(); await loading;
    assert.doesNotMatch(h.root.textContent, /obsolete A body/, "returning to the server must not revive a retired request");
    assert.equal(c.historySession, "");
    assert.equal(c.canonicalHistoryTotal, 0);
  });

  test(`session isolation regression: rewind response clears pending inputs only on its server (phone=${phone})`, async () => {
    const h = sessionIsolationHarness([], phone), c = h.c;
    let finish;
    const errors = [];
    c.askRewind = async () => true;
    c.loadHistory = async () => {};
    c.api = () => new Promise((resolve) => { finish = () => resolve({ json: async () => ({ removed: 1 }) }); });
    c.addMsg = (...args) => errors.push(args);
    const rowA = c.document.createElement("div"), inputsA = c.pendingUserInputs;
    inputsA.set("s", [{ row: rowA }]);
    const start = script.indexOf("function retireRewoundView(");
    vm.runInContext(script.slice(start, script.indexOf("// The reply to a turn", start)), c);
    const rewinding = c.rewindTo(0, "A prompt"); await h.settle();
    c.store.base = "https://server-b"; c.ensureTranscriptOwner();
    const rowB = c.document.createElement("div"), inputsB = c.pendingUserInputs;
    inputsB.set("s", [{ row: rowB }]);
    finish(); await rewinding;
    assert.equal(inputsB.get("s")?.[0].row, rowB, "A's response cannot remove B's pending input");
    assert.equal(inputsA.has("s"), false, "A's accepted rewind retires A's pending input");
    assert.deepEqual(errors, [], "A's response cannot append a notice to B's transcript");
  });

  test(`rewind drops the erased turn's live view (phone=${phone})`, async () => {
    const messages = [
      { role: "user", content: "keep this" },
      { role: "assistant", content: "kept answer" },
      { role: "user", content: "rewind here" },
      { role: "tool", content: "erased tool row" },
      { role: "assistant", content: "erased answer" },
    ];
    const h = sessionIsolationHarness(messages, phone), c = h.c;
    await c.loadHistory();
    assert.match(h.root.textContent, /erased answer/);
    const box = c.document.createElement("div");
    box.className = "turn";
    fixtureFold(() => c.document.createElement("div"), "thinking", "unfinished feed trace", box);
    h.root.appendChild(box);
    const input = { row: c.document.createElement("div"), prompt: "rewind here", minIndex: 2, settled: true };
    c.pendingUserInputs.set("s", [input]);
    c.turns.set("s", { box, userInput: input, lastEventAt: Date.now() });
    c.removeDisplayedNode = (node) => node.remove();
    c.revokePreviews = () => {};
    c.askRewind = async () => true;
    c.loadSessions = async () => {};
    const kept = messages.slice(0, 2);
    c.api = async (url) => {
      if (url.endsWith("/rewind")) return { json: async () => ({ removed: 3 }) };
      assert.match(url, /\/history\?limit=/);
      return { headers: { get: () => String(kept.length) }, json: async () => kept };
    };
    const notices = [];
    c.addMsg = (role, text, cls) => { notices.push([role, text, cls]); };
    const start = script.indexOf("function retireRewoundView(");
    vm.runInContext(script.slice(start, script.indexOf("// The reply to a turn", start)), c);
    await c.rewindTo(2, "rewind here");
    assert.equal(c.turns.has("s"), false, "the rewound turn must stop being live");
    assert.equal(box.parentNode, null, "the erased turn's box must not be re-attached");
    assertTranscriptVisibility(h.root, ["kept answer"], ["rewind here", "erased answer", "unfinished feed trace"]);
    assert.deepEqual(notices, [["ok", "rewound: removed 3 message(s).", "asst"]]);
    assert.equal(c.pendingUserInputs.has("s"), false);
  });

  test(`rewind retires a finished turn's box outside the loaded history (phone=${phone})`, async () => {
    const messages = [
      { role: "user", content: "keep this" },
      { role: "assistant", content: "kept answer" },
    ];
    const h = sessionIsolationHarness(messages, phone), c = h.c;
    await c.loadHistory();
    // The turn completed in this page: its turn card stays mounted with no
    // canonical row and no live entry until history covers it.
    const inputRow = c.document.createElement("div");
    inputRow.className = "user-msg-row";
    const bubble = c.document.createElement("div");
    bubble.className = "msg user";
    bubble.textContent = "rewind here";
    inputRow.appendChild(bubble);
    h.root.appendChild(inputRow);
    const box = c.document.createElement("div");
    box.className = "turn";
    c.addMsg("assistant", "finished last model output", "asst md", box);
    h.root.appendChild(box);
    const input = { row: inputRow, prompt: "rewind here", minIndex: 2, settled: true };
    c.pendingUserInputs.set("s", [input]);
    let finishRewind;
    c.askRewind = async () => true;
    c.loadSessions = async () => {};
    c.removeDisplayedNode = (node) => node.remove();
    c.revokePreviews = () => {};
    c.api = (url) => {
      if (url.endsWith("/rewind")) return new Promise((resolve) => {
        finishRewind = () => resolve({ json: async () => ({ removed: 2 }) });
      });
      assert.match(url, /\/history\?limit=/);
      // The truncated server history matches the last loaded snapshot, so
      // loadHistory takes its unchanged path.
      return Promise.resolve({ headers: { get: () => String(messages.length) }, json: async () => messages });
    };
    const start = script.indexOf("function retireRewoundView(");
    vm.runInContext(script.slice(start, script.indexOf("// The reply to a turn", start)), c);
    const rewinding = c.rewindTo(2, "rewind here");
    await h.settle();
    assert.ok(finishRewind, "the rewind request is pending");
    assert.equal(box.hidden, true, "the finished answer is concealed with the pending tail");
    assert.equal(box.style.getPropertyValue("display"), "none");
    finishRewind();
    await rewinding;
    assert.equal(box.parentNode, null, "the finished answer is retired with the truncated turn");
    assert.equal(inputRow.parentNode, null, "the pending input is removed");
    assertTranscriptVisibility(h.root, ["kept answer"], ["rewind here", "finished last model output"]);
  });

  test(`rewind conceals the target tail before the response arrives (phone=${phone})`, async () => {
    const messages = [
      { role: "user", content: "keep this" },
      { role: "assistant", content: "kept answer" },
      { role: "user", content: "rewind here" },
      { role: "tool", content: "erased tool row" },
      { role: "assistant", content: "erased answer" },
    ];
    const h = sessionIsolationHarness(messages, phone), c = h.c;
    await c.loadHistory();
    const box = c.document.createElement("div");
    box.className = "turn";
    fixtureFold(() => c.document.createElement("div"), "thinking", "unfinished feed trace", box);
    h.root.appendChild(box);
    const input = { row: c.document.createElement("div"), prompt: "rewind here", minIndex: 2, settled: true };
    input.row.className = "msg user pending";
    input.row.textContent = "pending rewind input";
    h.root.appendChild(input.row);
    c.pendingUserInputs.set("s", [input]);
    c.turns.set("s", { box, userInput: input, lastEventAt: Date.now() });
    c.removeDisplayedNode = (node) => node.remove();
    c.revokePreviews = () => {};
    c.askRewind = async () => true;
    c.loadSessions = async () => {};
    let finish;
    c.api = (url) => {
      if (url.endsWith("/rewind")) return new Promise((resolve) => {
        finish = () => resolve({ json: async () => ({ removed: 3 }) });
      });
      assert.match(url, /\/history\?limit=/);
      const kept = messages.slice(0, 2);
      return Promise.resolve({ headers: { get: () => String(kept.length) }, json: async () => kept });
    };
    const start = script.indexOf("function retireRewoundView(");
    vm.runInContext(script.slice(start, script.indexOf("// The reply to a turn", start)), c);
    const rewinding = c.rewindTo(2, "rewind here");
    await h.settle();
    assert.ok(finish, "the rewind request is still pending");
    const targetRow = h.root.children.find((row) => row.textContent.includes("rewind here"));
    assert.ok(targetRow, "the target row is mounted before concealment");
    for (const row of [targetRow, box, input.row]) {
      assert.equal(row.hidden, true, "the row is hidden while the request is pending");
      assert.equal(row.style.getPropertyValue("display"), "none", "inline display wins the transcript CSS");
      assert.equal(row.style.getPropertyPriority("display"), "important");
    }
    assertTranscriptVisibility(h.root, ["kept answer"],
      ["rewind here", "erased tool row", "erased answer", "unfinished feed trace", "pending rewind input"]);
    finish();
    await rewinding;
    assertTranscriptVisibility(h.root, ["kept answer"],
      ["rewind here", "erased tool row", "erased answer", "unfinished feed trace", "pending rewind input"]);
    assert.equal(input.row.parentNode, null, "a successful rewind retires the pending input row");
    assert.equal(c.pendingUserInputs.has("s"), false);
    assert.equal(c.turns.has("s"), false);
  });

  test(`rewind reconciles history before a slow session refresh (phone=${phone})`, async () => {
    const messages = [
      { role: "user", content: "keep this" },
      { role: "assistant", content: "kept answer" },
      { role: "user", content: "rewind here" },
      { role: "assistant", content: "erased answer" },
    ];
    const h = sessionIsolationHarness(messages, phone), c = h.c;
    await c.loadHistory();
    c.askRewind = async () => true;
    let releaseSessions, sessionsStarted = false, historyReads = 0;
    c.loadSessions = () => {
      sessionsStarted = true;
      return new Promise((resolve) => { releaseSessions = resolve; });
    };
    c.api = async (url) => {
      if (url.endsWith("/rewind")) return { json: async () => ({ removed: 2 }) };
      assert.match(url, /\/history\?limit=/);
      historyReads++;
      const kept = messages.slice(0, 2);
      return { headers: { get: () => String(kept.length) }, json: async () => kept };
    };
    const start = script.indexOf("function retireRewoundView(");
    vm.runInContext(script.slice(start, script.indexOf("// The reply to a turn", start)), c);
    let completed = false;
    const rewinding = c.rewindTo(2, "rewind here").then(() => { completed = true; });
    for (let i = 0; i < 8 && !completed; i++) await h.settle();
    assert.equal(historyReads, 1, "canonical history is refreshed before the session list");
    assert.equal(sessionsStarted, true, "the nonessential session refresh starts after history");
    assert.equal(completed, true, "rewind completion does not wait for the session list");
    assertTranscriptVisibility(h.root, ["kept answer"], ["rewind here", "erased answer"]);
    releaseSessions();
    await rewinding;
  });

  test(`failed rewind restores the concealed transcript and reloads history (phone=${phone})`, async () => {
    const messages = [
      { role: "user", content: "keep this" },
      { role: "assistant", content: "kept answer" },
      { role: "user", content: "rewind here" },
      { role: "assistant", content: "erased answer" },
    ];
    const h = sessionIsolationHarness(messages, phone), c = h.c;
    await c.loadHistory();
    const box = c.document.createElement("div");
    box.className = "turn";
    fixtureFold(() => c.document.createElement("div"), "thinking", "unfinished feed trace", box);
    h.root.appendChild(box);
    const input = { row: c.document.createElement("div"), prompt: "pending draft", minIndex: 2, settled: true };
    input.row.className = "msg user pending";
    input.row.textContent = "pending rewind input";
    h.root.appendChild(input.row);
    const styledRow = c.document.createElement("div");
    styledRow.className = "turn";
    styledRow.textContent = "styled tail";
    styledRow.hidden = true;
    styledRow.style.setProperty("display", "flex", "important");
    h.root.appendChild(styledRow);
    c.pendingUserInputs.set("s", [input]);
    const entry = { box, userInput: input, lastEventAt: Date.now() };
    c.turns.set("s", entry);
    c.askRewind = async () => true;
    c.loadSessions = async () => {};
    let rejectRewind, historyReads = 0;
    c.api = (url) => {
      if (url.endsWith("/rewind")) return new Promise((_, reject) => { rejectRewind = reject; });
      assert.match(url, /\/history\?limit=/);
      historyReads++;
      return Promise.resolve({ headers: { get: () => String(messages.length) }, json: async () => messages });
    };
    const notices = [];
    c.addMsg = (role, text, cls) => { notices.push([role, text, cls]); };
    const start = script.indexOf("function retireRewoundView(");
    vm.runInContext(script.slice(start, script.indexOf("// The reply to a turn", start)), c);
    const rewinding = c.rewindTo(2, "rewind here");
    await h.settle();
    assert.equal(input.row.hidden, true, "the mounted pending input is concealed");
    assert.equal(input.row.style.getPropertyValue("display"), "none");
    assert.equal(styledRow.style.getPropertyValue("display"), "none");
    assertTranscriptVisibility(h.root, ["kept answer"],
      ["rewind here", "erased answer", "unfinished feed trace", "pending rewind input"]);
    rejectRewind(new Error("network down"));
    await rewinding;
    assert.equal(historyReads, 1, "failure reloads the canonical transcript");
    assertTranscriptVisibility(h.root,
      ["kept answer", "rewind here", "erased answer", "unfinished feed trace", "pending rewind input"]);
    assert.equal(input.row.parentNode, h.root, "a failed rewind restores the pending input row");
    assert.equal(input.row.hidden, false);
    assert.equal(input.row.style.getPropertyValue("display"), "");
    assert.equal(input.row.style.getPropertyPriority("display"), "");
    assert.equal(styledRow.hidden, true, "the original non-default hidden state is restored");
    assert.equal(styledRow.style.getPropertyValue("display"), "flex");
    assert.equal(styledRow.style.getPropertyPriority("display"), "important");
    assert.equal(c.turns.get("s"), entry, "a failed rewind keeps the original live turn");
    assert.equal(box.parentNode, h.root);
    assert.deepEqual(notices, [["err", "rewind failed: network down", "asst err"]]);
  });

  test(`failed rewind restores its rows after a newer send (phone=${phone})`, async () => {
    const messages = [
      { role: "user", content: "keep this" },
      { role: "assistant", content: "kept answer" },
      { role: "user", content: "rewind here" },
      { role: "assistant", content: "erased answer" },
    ];
    const h = sessionIsolationHarness(messages, phone), c = h.c;
    await c.loadHistory();
    const targetRow = h.root.children.find((row) => row.textContent.includes("rewind here"));
    const answerRow = h.root.children.find((row) => row.textContent.includes("erased answer"));
    assert.ok(targetRow && answerRow, "the saved tail is mounted before the rewind");
    c.askRewind = async () => true;
    c.loadSessions = async () => {};
    let rejectRewind, historyReads = 0;
    c.api = (url) => {
      if (url.endsWith("/rewind")) return new Promise((_, reject) => { rejectRewind = reject; });
      assert.match(url, /\/history\?limit=/);
      historyReads++;
      return Promise.resolve({ headers: { get: () => String(messages.length) }, json: async () => messages });
    };
    const notices = [];
    const addMsg = c.addMsg;
    c.addMsg = (role, text, cls, parent) => {
      notices.push([role, text, cls]);
      return addMsg(role, text, cls, parent);
    };
    const start = script.indexOf("function retireRewoundView(");
    vm.runInContext(script.slice(start, script.indexOf("// The reply to a turn", start)), c);
    const rewinding = c.rewindTo(2, "rewind here");
    await h.settle();
    assert.ok(rejectRewind, "the rewind request is still pending");
    assertTranscriptVisibility(h.root, ["keep this", "kept answer"], ["rewind here", "erased answer"]);

    // Model a new send's later rows and epoch advance; none belong to the
    // pending rewind's restoration set.
    const newInput = { row: c.document.createElement("div"), prompt: "new turn prompt", minIndex: 4, settled: false };
    newInput.row.className = "msg user pending";
    newInput.row.textContent = "new turn prompt";
    const newBox = c.document.createElement("div");
    newBox.className = "turn";
    const newAnswer = c.document.createElement("div");
    newAnswer.className = "msg asst md";
    newAnswer.textContent = "new turn answer";
    newBox.appendChild(newAnswer);
    h.root.appendChild(newInput.row);
    h.root.appendChild(newBox);
    const newEntry = { box: newBox, userInput: newInput, lastEventAt: Date.now() };
    c.turns.set("s", newEntry);
    c.pendingUserInputs.set("s", [newInput]);
    c.runEpoch++;
    assertTranscriptVisibility(h.root, ["keep this", "kept answer", "new turn prompt", "new turn answer"],
      ["rewind here", "erased answer"]);

    rejectRewind(new Error("network down"));
    await rewinding;
    assert.equal(historyReads, 1, "failure reloads the canonical transcript");
    assertTranscriptVisibility(h.root,
      ["keep this", "kept answer", "rewind here", "erased answer", "new turn prompt", "new turn answer", "rewind failed: network down"]);
    assert.equal(targetRow.hidden, false, "the original target row is visible again");
    assert.equal(answerRow.hidden, false, "the original answer row is visible again");
    assert.equal(targetRow.style.getPropertyValue("display"), "");
    assert.equal(targetRow.style.getPropertyPriority("display"), "");
    assert.equal(answerRow.style.getPropertyValue("display"), "");
    assert.equal(answerRow.style.getPropertyPriority("display"), "");
    assert.equal(newBox.parentNode, h.root, "the newer turn remains mounted");
    assert.equal(newInput.row.parentNode, h.root, "the newer input remains mounted");
    assert.equal(c.turns.get("s"), newEntry, "the newer turn remains live");
    assert.equal(c.pendingUserInputs.get("s")?.[0], newInput, "the newer input remains pending");
    assert.deepEqual(notices, [["err", "rewind failed: network down", "asst err"]]);
  });

  test(`successful rewind stays concealed when history refresh fails (phone=${phone})`, async () => {
    const messages = [
      { role: "user", content: "keep this" },
      { role: "assistant", content: "kept answer" },
      { role: "user", content: "rewind here" },
      { role: "assistant", content: "erased answer" },
    ];
    const h = sessionIsolationHarness(messages, phone), c = h.c;
    await c.loadHistory();
    const box = c.document.createElement("div");
    box.className = "turn";
    fixtureFold(() => c.document.createElement("div"), "thinking", "unfinished feed trace", box);
    h.root.appendChild(box);
    const input = { row: c.document.createElement("div"), prompt: "rewind here", minIndex: 2, settled: true };
    input.row.className = "msg user pending";
    input.row.textContent = "pending rewind input";
    h.root.appendChild(input.row);
    c.pendingUserInputs.set("s", [input]);
    c.turns.set("s", { box, userInput: input, lastEventAt: Date.now() });
    c.removeDisplayedNode = (node) => node.remove();
    c.revokePreviews = () => {};
    c.askRewind = async () => true;
    c.loadSessions = async () => {};
    c.api = async (url) => {
      if (url.endsWith("/rewind")) return { json: async () => ({ removed: 2 }) };
      assert.match(url, /\/history\?limit=/);
      throw new Error("history offline");
    };
    const start = script.indexOf("function retireRewoundView(");
    vm.runInContext(script.slice(start, script.indexOf("// The reply to a turn", start)), c);
    await c.rewindTo(2, "rewind here");
    assertTranscriptVisibility(h.root, ["kept answer", "history failed: history offline"],
      ["rewind here", "erased answer", "unfinished feed trace", "pending rewind input"]);
    assert.equal(input.row.parentNode, null, "success retires the pending input even when history refresh fails");
    assert.equal(c.pendingUserInputs.has("s"), false);
    assert.equal(box.parentNode, null, "a failed history refresh cannot reattach the retired live view");
    assert.equal(c.turns.has("s"), false);
    c.pauseHistoryRetry("s");
  });

  test(`overlapping rewind is rejected without restoring the active mask (phone=${phone})`, async () => {
    const messages = [
      { role: "user", content: "keep this" },
      { role: "assistant", content: "kept answer" },
      { role: "user", content: "rewind here" },
      { role: "assistant", content: "erased answer" },
    ];
    const h = sessionIsolationHarness(messages, phone), c = h.c;
    await c.loadHistory();
    c.askRewind = async () => true;
    c.loadSessions = async () => {};
    const notes = [], errors = [];
    c.note = (text) => notes.push(text);
    c.addMsg = (role, text, cls) => errors.push([role, text, cls]);
    let rejectFirst, rewindRequests = 0, historyReads = 0;
    c.api = (url) => {
      if (url.endsWith("/rewind")) {
        rewindRequests++;
        return new Promise((_, reject) => { rejectFirst = reject; });
      }
      assert.match(url, /\/history\?limit=/);
      historyReads++;
      return Promise.resolve({ headers: { get: () => String(messages.length) }, json: async () => messages });
    };
    const start = script.indexOf("function retireRewoundView(");
    vm.runInContext(script.slice(start, script.indexOf("// The reply to a turn", start)), c);
    const first = c.rewindTo(2, "rewind here");
    await h.settle();
    assert.equal(rewindRequests, 1);
    const targetRow = h.root.children.find((row) => row.textContent.includes("rewind here"));
    assert.ok(targetRow);
    await c.rewindTo(2, "rewind here");
    assert.equal(rewindRequests, 1, "the second attempt cannot replace the active request");
    assert.deepEqual(notes, ["正在撤回…", "rewind already pending for this session"]);
    assert.equal(targetRow.style.getPropertyValue("display"), "none", "the active mask stays concealed");
    rejectFirst(new Error("first failed"));
    await first;
    assert.equal(historyReads, 1, "the failed owner reloads canonical history");
    assertTranscriptVisibility(h.root, ["kept answer", "rewind here", "erased answer"]);
    assert.deepEqual(errors, [["err", "rewind failed: first failed", "asst err"]]);
  });

  test(`rewind aborts when confirmation survives a session switch (phone=${phone})`, async () => {
    const messages = [
      { role: "user", content: "keep this" },
      { role: "assistant", content: "kept answer" },
      { role: "user", content: "rewind here" },
      { role: "assistant", content: "erased answer" },
    ];
    const h = sessionIsolationHarness(messages, phone), c = h.c;
    await c.loadHistory();
    let confirm, rewindRequests = 0;
    c.askRewind = () => new Promise((resolve) => { confirm = () => resolve(true); });
    c.loadSessions = async () => {};
    c.api = async (url) => {
      if (url.endsWith("/rewind")) {
        rewindRequests++;
        return { json: async () => ({ removed: 2 }) };
      }
      assert.match(url, /\/history\?limit=/);
      const rows = url.includes("/sessions/b/") ? [{ role: "assistant", content: "B answer" }] : messages;
      return { headers: { get: () => String(rows.length) }, json: async () => rows };
    };
    const start = script.indexOf("function retireRewoundView(");
    vm.runInContext(script.slice(start, script.indexOf("// The reply to a turn", start)), c);
    const rewinding = c.rewindTo(2, "rewind here");
    await h.settle();
    assert.ok(confirm, "confirmation is still open");
    c.switchSession("b", false);
    await c.loadHistory();
    assert.equal(c.sessionId, "b");
    assertTranscriptVisibility(h.root, ["B answer"], ["kept answer", "rewind here", "erased answer"]);
    confirm();
    await rewinding;
    assert.equal(rewindRequests, 0, "a session switch prevents the rewind POST");
    assertTranscriptVisibility(h.root, ["B answer"], ["kept answer", "rewind here", "erased answer"]);
    const rowB = h.root.children.find((row) => row.textContent.includes("B answer"));
    assert.ok(rowB);
    assert.equal(rowB.hidden, false, "the new session was never concealed");
    assert.notEqual(rowB.style.getPropertyValue("display"), "none");
  });

  test(`rewind aborts when the epoch changes during confirmation (phone=${phone})`, async () => {
    const messages = [
      { role: "user", content: "keep this" },
      { role: "assistant", content: "kept answer" },
      { role: "user", content: "rewind here" },
      { role: "assistant", content: "erased answer" },
    ];
    const h = sessionIsolationHarness(messages, phone), c = h.c;
    await c.loadHistory();
    let confirm, rewindRequests = 0;
    c.askRewind = () => new Promise((resolve) => { confirm = () => resolve(true); });
    c.loadSessions = async () => {};
    c.api = async (url) => {
      if (url.endsWith("/rewind")) {
        rewindRequests++;
        return { json: async () => ({ removed: 2 }) };
      }
      assert.match(url, /\/history\?limit=/);
      return { headers: { get: () => String(messages.length) }, json: async () => messages };
    };
    const start = script.indexOf("function retireRewoundView(");
    vm.runInContext(script.slice(start, script.indexOf("// The reply to a turn", start)), c);
    const rewinding = c.rewindTo(2, "rewind here");
    await h.settle();
    assert.ok(confirm, "confirmation is still open");
    c.runEpoch++;
    confirm();
    await rewinding;
    assert.equal(rewindRequests, 0, "an epoch change prevents the rewind POST");
    assertTranscriptVisibility(h.root, ["kept answer", "rewind here", "erased answer"]);
    const targetRow = h.root.children.find((row) => row.textContent.includes("rewind here"));
    assert.equal(targetRow.style.getPropertyValue("display"), "", "the existing transcript was never concealed");
  });

  test(`a late rewind response cannot retire a newer turn (phone=${phone})`, async () => {
    const h = sessionIsolationHarness([], phone), c = h.c;
    let finish;
    c.askRewind = async () => true;
    c.loadHistory = async () => {};
    c.loadSessions = async () => {};
    c.addMsg = () => {};
    c.removeDisplayedNode = (node) => node.remove();
    c.revokePreviews = () => {};
    c.api = () => new Promise((resolve) => { finish = () => resolve({ json: async () => ({ removed: 1 }) }); });

    const oldBox = c.document.createElement("div");
    const oldEntry = { box: oldBox, userInput: {}, lastEventAt: c.Date.now() };
    h.root.appendChild(oldBox); c.turns.set("s", oldEntry);
    const oldInput = { row: c.document.createElement("div") };
    c.pendingUserInputs.set("s", [oldInput]);

    const start = script.indexOf("function retireRewoundView(");
    vm.runInContext(script.slice(start, script.indexOf("// The reply to a turn", start)), c);
    const rewinding = c.rewindTo(0, "old prompt"); await h.settle();

    const newBox = c.document.createElement("div"), newInput = { row: c.document.createElement("div") };
    const newEntry = { box: newBox, userInput: newInput, lastEventAt: c.Date.now() };
    h.root.appendChild(newBox); c.turns.set("s", newEntry);
    c.pendingUserInputs.set("s", [newInput]);
    c.runEpoch++;

    finish(); await rewinding;
    assert.equal(c.turns.get("s"), newEntry, "the newer turn stays live");
    assert.equal(newBox.parentNode, h.root, "the newer turn's card stays mounted");
    assert.equal(c.pendingUserInputs.get("s")?.[0], newInput, "the newer turn's pending input stays");
  });
}

function progressPositionHarness(replay, width = 1280) {
  const h = replay ? replayHarness({ realThinking: true, phone: width <= 700 })
    : streamHarness({ realThinking: true, phone: width <= 700 });
  h.context.window.matchMedia = (query) => ({ matches: query === "(min-width:701px)" && width > 700 });
  h.context.commitExecutionView();
  const box = replay ? h.view.box : h.box;
  const worker = structuredTask("position-worker", 5000);
  h.emit("tool", { id: "position-spawn", name: "task_spawn", phase: "finished", ok: true,
    output: "Spawn bytes", task_report: { ...structuredSubagents([worker]).task_report, operation: "task_spawn", snapshot: false } });
  const card = executionRecords(box).find((item) => item.dataset.subagents === "true");
  for (const [index, text] of ["Body A", "Body B"].entries()) {
    h.emit("delta", { delta: text });
    h.emit("tool", { id: "position-command-" + index, name: "execute_command", phase: "started" });
    h.emit("tool", { id: "position-command-" + index, name: "execute_command", phase: "finished", ok: true, output: "Command " + index });
  }
  const progress = (sequence = 2, overrides = {}) => h.emit("subagent_progress",
    structuredSubagents([{ ...worker, ...overrides, progress: { ...worker.progress, sequence, latest_activity: "Latest progress " + sequence } }]));
  const records = () => {
    const visit = (parent) => parent.children.flatMap((item) => item.classList?.contains("execution-group")
      ? visit(item.querySelector(".execution-items")) : [item]);
    return visit(box).filter((item) => !item.hidden && !item.classList?.contains("pending") && !item.dataset.turnRate);
  };
  return { ...h, box, card, worker, progress, records };
}

for (const replay of [false, true]) for (const width of [700, 701, 1280]) {
  test(`desktop latest subagent progress follows prose and completed tools (${replay ? "replay" : "live"}, ${width}px)`, () => {
    const h = progressPositionHarness(replay, width), { card, context } = h;
    const details = card.querySelector("details"), key = details.dataset.foldKey;
    const previous = h.records(), source = [...context.executionState().activities.values()].at(-1);
    const slots = [...source.slots.keys()], body = card.body;
    assert.notEqual(previous.at(-1), card, "spawn is initially above both prose rounds");
    assert.equal(details.open, true);
    h.progress();
    assert.equal(h.records().at(-1) === card, width > 700, "the latest busy desktop progress must be the last real card");
    assert.equal(card.body, body); assert.equal(card.querySelector("details"), details);
    assert.equal(details.open, true); assert.equal(details.dataset.foldKey, key);
    assert.equal(executionRecords(h.box).filter((item) => item.dataset.subagents === "true").length, 1);
    assert.deepEqual([...source.slots.keys()], slots, "display movement cannot reorder producer observations");
    assert.deepEqual(h.records().filter((item) => item !== card), previous.filter((item) => item !== card), "prose and original execution records keep their order");
    details.open = false;
    h.emit("delta", { delta: "Body C" });
    const beforeRepeat = h.records();
    h.progress();
    assert.deepEqual(h.records(), beforeRepeat, "repeated progress must not re-anchor a card");
    h.emit("subagent_progress", structuredSubagents([{ ...h.worker, elapsed_ms: 6000,
      progress: { ...h.worker.progress, sequence: 2, latest_activity: "Latest progress 2", elapsed_ms: 6000, stale_for_ms: 1000 } }]));
    assert.deepEqual(h.records(), beforeRepeat, "elapsed/age-only snapshots are not new progress");
    h.progress(3);
    assert.equal(details.open, false, "new progress preserves the reader's collapse choice");
    assert.equal(h.records().at(-1) === card, width > 700);
    assert.equal(h.records().find((item) => item.textContent === "Body A").textContent, "Body A");
  });
}

for (const replay of [false, true]) {
  test(`desktop latest subagent progress leaves completed history in place (${replay ? "replay" : "live"})`, () => {
    const h = progressPositionHarness(replay);
    h.progress(2, { active: false, status: "completed", output: "Original delivered bytes\n" });
    h.emit("delta", { delta: "Later answer" });
    const before = h.records();
    h.progress(3, { active: true, status: "running" });
    assert.deepEqual(h.records(), before, "late active snapshots cannot advance a delivered completion");
    assert.equal(h.card._taskResult.busy, false);
    assert.ok(h.card.textContent.includes("Original delivered bytes\n"));
  });
  for (const boundary of ["turn", "session", "server", "displayed", "generation", "mount", "unmount", "removed", "interrupted"]) {
    test(`desktop latest subagent progress rejects an obsolete ${boundary} owner (${replay ? "replay" : "live"})`, () => {
      const h = progressPositionHarness(replay), c = h.context;
      const source = [...c.executionState().activities.values()].at(-1);
      if (boundary === "turn") c.updateExecutionModel({ kind: "begin" });
      if (boundary === "session") c.sessionId = "other-session";
      if (boundary === "server") c.store = { base: "other-server" };
      if (boundary === "displayed") c.commitExecutionView("other-session");
      if (boundary === "generation") c.clearDisplayedSources();
      if (boundary === "mount") c.mountDisplayedSource(source.sourceToken, {}, source.origin, [...source.slots.values()]);
      if (boundary === "unmount") c.unmountDisplayedSource(source.sourceToken, source.mountToken);
      if (boundary === "removed" || boundary === "interrupted") {
        if (replay) boundary === "removed" ? h.view.remove() : h.view.finish("interrupted");
        else vm.runInContext(boundary === "removed" ? "activity.remove()" : 'activity.finish("interrupted")', c);
      }
      const before = h.records();
      // Invoke the retained view directly, including the replay callback whose
      // outer dispatcher would normally reject a different selected session.
      const payload = JSON.stringify(structuredSubagents([structuredTask("position-worker", 6000,
        { progress: { sequence: 9, phase: "working", latest_activity: "Late progress" } })]));
      if (replay) h.view.subagents(payload);
      else { c.lateProgressPayload = payload; vm.runInContext("activity.subagents(lateProgressPayload)", c); }
      assert.deepEqual(h.records(), before, "an obsolete producer cannot move transcript nodes");
    });
  }
  test(`desktop latest subagent progress advances a new batch without moving completed turns (${replay ? "replay" : "live"})`, () => {
    const h = progressPositionHarness(replay);
    h.progress(2, { active: false, status: "completed", output: "First batch bytes" });
    h.emit("delta", { delta: "Batch boundary answer" });
    const before = h.records().filter((item) => item !== h.card);
    h.emit("tool", { id: "position-next-spawn", name: "task_spawn", phase: "finished", ok: true, output: "Next spawn bytes",
      task_report: { ...structuredSubagents([structuredTask("next-worker", 1000)]).task_report, operation: "task_spawn", snapshot: false } });
    assert.equal(h.records().at(-1), h.card);
    assert.equal(h.card._taskResult.busy, true);
    assert.ok(h.card.textContent.includes("First batch bytes"), "the prior delivered result remains intact in the same card");
    assert.deepEqual(h.records().filter((item) => before.includes(item)), before, "earlier records keep their order");
  });
  for (const nativeMove of [false, true]) {
    test(`desktop latest subagent progress preserves a backward selection (${replay ? "replay" : "live"}, ${nativeMove ? "moveBefore" : "insertBefore"})`, () => {
      const h = progressPositionHarness(replay);
      h.progress(); h.emit("delta", { delta: "Text after first progress" });
      const selectedBody = h.card.body, details = h.card.querySelector("details");
      const selection = { anchorNode: selectedBody, anchorOffset: 1, focusNode: selectedBody, focusOffset: 0,
        setBaseAndExtent(anchorNode, anchorOffset, focusNode, focusOffset) {
          Object.assign(this, { anchorNode, anchorOffset, focusNode, focusOffset });
        } };
      h.context.window.getSelection = () => selection;
      let moves = 0;
      const insert = h.box.insertBefore.bind(h.box);
      const move = (node, before) => {
        if (node === h.card) {
          moves++;
          if (!nativeMove) Object.assign(selection, { anchorNode: h.box, anchorOffset: 0, focusNode: h.box, focusOffset: 0 });
        }
        return insert(node, before);
      };
      if (nativeMove) h.box.moveBefore = move;
      else h.box.insertBefore = move;
      const raw = selectedBody.textContent;
      h.progress(3);
      assert.equal(moves, 1);
      assert.equal(h.card.body, selectedBody); assert.equal(selectedBody.textContent, raw);
      assert.equal(selection.anchorNode, selectedBody); assert.equal(selection.anchorOffset, 1);
      assert.equal(selection.focusNode, selectedBody); assert.equal(selection.focusOffset, 0);
      assert.equal(h.card.querySelector("details"), details); assert.equal(details.open, true);
    });
  }
  test(`desktop latest subagent progress preserves reading position and existing bottom following (${replay ? "replay" : "live"})`, () => {
    const h = progressPositionHarness(replay), root = replay ? h.msgs : h.box;
    if (!h.box.classList) h.box.classList = { contains: () => false };
    const answer = h.records().find((item) => item.classList?.contains("md") && item.textContent.startsWith("Body B")), frames = [];
    root.scrollTop = h.records().indexOf(answer) * 40 - 20; root.scrollHeight = 999;
    const readingTop = root.scrollTop;
    root.getBoundingClientRect = () => ({ top: 0, bottom: 120 });
    answer.getBoundingClientRect = () => {
      const top = h.records().indexOf(answer) * 40 - root.scrollTop;
      return { top, bottom: top + 40 };
    };
    h.context.shouldFollowOutput = () => false;
    h.context.followOutput = (follow, target = root) => { if (follow) frames.push(() => { target.scrollTop = target.scrollHeight; }); };
    const top = answer.getBoundingClientRect().top;
    h.progress();
    assert.equal(answer.getBoundingClientRect().top, top, "the same old prose stays at the same viewport position");
    assert.equal(root.scrollTop, readingTop - 40, "removing 40px above the reading anchor is compensated");
    assert.equal(frames.length, 0, "reading old output does not request a bottom jump");
    h.context.shouldFollowOutput = () => true;
    h.emit("delta", { delta: "Text at the live edge" });
    h.progress(3);
    assert.equal(root.scrollTop, readingTop - 40, "following stays in the existing scheduled paint");
    assert.ok(frames.length > 0);
    frames[0]();
    assert.equal(root.scrollTop, 999, "the existing follow callback can still reach the latest progress");
  });
}

for (const replay of [false, true]) for (const phone of [false, true]) for (const event of ["delta", "replace"]) {
  test(`execution merge regression: ${event} answer paint merges completed tools (${replay ? "replay" : "live"}, ${phone ? "phone" : "desktop"})`, () => {
    const h = replay ? replayHarness({ realThinking: true, phone }) : streamHarness({ realThinking: true, phone });
    const root = replay ? h.view.box : h.box;
    const output = " \nOriginal output\n \n", answer = " \nVisible answer\n\nSecond paragraph\n ";
    h.emit("tool", { id: "paint-first", name: "read_file", phase: "finished", ok: true, output });
    const original = executionRecords(root)[0];
    assert.equal(root.querySelectorAll(".execution-group")[0], undefined, "latest execution remains visible before an answer");
    h.emit(event, event === "delta" ? { delta: answer } : { text: answer });
    const group = root.querySelectorAll(".execution-group")[0];
    assert.ok(group, "the answer paint immediately advances the merge boundary");
    assert.equal(group.querySelector("summary").textContent, "Completed execution · 1");
    assert.equal(original.parentNode, group.querySelector(".execution-items"));
    assert.equal(original.body.textContent, output, "merging preserves exact tool output bytes");
    assert.equal(h.reply(), answer, "answer paint preserves raw whitespace and line breaks");
    h.context.executionGroupsFor(root).sync();
    assert.equal(root.querySelectorAll(".execution-group")[0], group, "an unchanged sync reuses the same group");
  });
}

for (const phone of [false, true]) test(`execution merge regression: final delta and done share one paint (${phone ? "phone" : "desktop"})`, () => {
  const h = streamHarness({ realThinking: true, phone });
  h.emit("tool", { id: "paint-tail", name: "read_file", phase: "finished", ok: true, output: "Original output" });
  const original = executionRecords(h.box)[0];
  h.emit("delta", { delta: "Final answer" }, { paint: false });
  h.emit("done", {});
  assert.equal(h.reply(), "Final answer", "the done tail paint flushes the final answer without another event");
  const group = h.box.querySelectorAll(".execution-group")[0];
  assert.ok(group, "the final paint merges tools after finish ran with a hidden answer");
  assert.equal(group.querySelector("summary").textContent, "Completed execution · 1");
  assert.equal(original.parentNode, group.querySelector(".execution-items"));
});

for (const replay of [false, true]) test("execution merge regression: failed tool cards join completed execution (replay=" + replay + ")", () => {
  const h = replay ? replayHarness({ realThinking: true }) : streamHarness({ realThinking: true });
  const root = replay ? h.view.box : h.box;
  h.emit("tool", { id: "first-tool", name: "read_file", phase: "finished", ok: true, output: "one" });
  const first = executionRecords(root).find((card) => card.summary.textContent.includes("read_file"));
  assert.equal(first.parentNode, root, "the latest record stays outside before newer work arrives");
  h.emit("tool", { id: "failed-tool", name: "command_session", phase: "finished", ok: false, output: "Error: not running" });
  const failed = executionRecords(root).find((card) => card.summary.textContent.includes("command_session"));
  assert.equal(failed.dataset.executionException, "true");
  assert.equal(failed.parentNode, root, "the latest record stays outside before newer work arrives");
  const groupBefore = root.querySelectorAll(".execution-group")[0];
  assert.ok(groupBefore, "the first completed record starts a group");
  assert.deepEqual(groupBefore.querySelector(".execution-items").children, [first]);
  h.emit("tool", { id: "next-tool", name: "read_file", phase: "finished", ok: true, output: "Output" });
  const group = root.querySelectorAll(".execution-group")[0];
  assert.ok(group, "a failed record no longer splits the completed run");
  assert.equal(group, groupBefore, "the failed record merges into the existing group");
  assert.equal(failed.parentNode, group.querySelector(".execution-items"));
  assert.deepEqual(group.querySelector(".execution-items").children, [first, failed]);
  assert.equal(group.querySelector("summary").textContent, "Completed execution · 2");
});

for (const replay of [false, true]) for (const phone of [false, true]) {
  test(`execution merge regression: completed task calls fold during active subagent progress (${replay ? "replay" : "live"}, ${phone ? "phone" : "desktop"})`, () => {
    const h = replay ? replayHarness({ realThinking: true, phone }) : streamHarness({ realThinking: true, phone });
    const box = replay ? h.view.box : h.box;
    h.context.commitExecutionView();
    const first = structuredTask("first-worker", 84000), running = structuredTask("running-worker", 59000);
    const done = { ...first, active: false, status: "completed", output: "First result" };
    const tool = (id, name = "execute_command", tasks = null) => h.emit("tool", {
      id, name, phase: "finished", ok: true, output: id,
      ...(tasks ? { task_report: { ...structuredSubagents(tasks).task_report, operation: name, snapshot: false } } : {}),
    });
    const prefix = Array.from({ length: 21 }, (_, i) => `prefix-${i}`);
    const tail = Array.from({ length: 4 }, (_, i) => `tail-${i}`);
    prefix.forEach((id) => tool(id));
    tool("spawn", "task_spawn", [first, running]);
    tool("between");
    tool("wait", "task_wait", [done, running]);
    tail.forEach((id) => tool(id));
    h.emit("subagent_progress", structuredSubagents([done, { ...running,
      progress: { ...running.progress, latest_activity: "command: cargo test --bin a example" } }]));

    const groups = [...box.querySelectorAll(".execution-group")];
    const expectedRuns = [[...prefix, "spawn", "between", "wait", ...(phone ? tail.slice(0, -1) : tail)]];
    assert.deepEqual(groups.map((group) => group.querySelector("summary").textContent),
      expectedRuns.map((run) => `Completed execution · ${run.length}`));
    assert.deepEqual(groups.map((group) => group.querySelector(".execution-items").children.map((node) => node.body.textContent)),
      expectedRuns, "folded records retain transcript order and exact raw output");

    const records = executionRecords(box);
    const raw = records.filter((card) => card.dataset.taskRawTool === "true");
    assert.deepEqual(raw.map((card) => card.summary.textContent), ["✓ task_spawn · raw", "✓ task_wait · raw"]);
    assert.ok(raw.every((card) => card._taskResult.busy && card.dataset.running === "false"),
      "each completed call retains its original active-task observation");
    const progress = records.filter((card) => card.dataset.subagents === "true");
    assert.equal(progress.length, 1);
    assert.equal(progress[0].parentNode, box);
    assert.equal(progress[0].details.open, true);
    assert.equal(progress[0].dataset.executionState, "running");
    assert.deepEqual(progress[0].querySelectorAll(".task-header").map((header) => header.querySelector(".task-status").textContent),
      ["done 1m24s", "running 59s"]);
    assert.match(progress[0].summary.textContent, /subagents · 2 tasks · 1 active · command: /);
    assert.equal(records.at(-1).parentNode, box, "the latest card stays at the top level");
    assert.equal(phone ? records.at(-1).body.textContent : records.at(-1), phone ? tail.at(-1) : progress[0]);
  });
}

function taskPollingRounds() {
  const worker = structuredTask("polling-worker", 59000);
  const round = (name, id, reasoning, tasks) => {
    const call = { id, function: { name, arguments: "{}" } };
    const tool = { id, ...call.function, phase: "finished", ok: true, output: id };
    if (tasks) tool.task_report = { ...structuredSubagents(tasks).task_report, operation: name, snapshot: false };
    const messages = [
      { role: "assistant", content: "", reasoning_content: reasoning, tool_calls: [call] },
      { role: "tool", tool_call_id: id, content: id, task_report: tool.task_report },
    ];
    return { tool, reasoning, messages };
  };
  const rounds = [
    ...Array.from({ length: 4 }, (_, i) => round("execute_command", `setup-${i}`, "")),
    round("task_wait", "wait-1", "", [worker]),
    round("task_wait", "wait-2", "Poll again", [worker]),
    round("task_status", "status", "Check progress", [worker]),
    round("task_wait", "wait-3", "Wait again", [worker]),
  ];
  return { rounds, worker };
}

function emitTaskPollingRound(emit, { tool, reasoning }) {
  if (reasoning) {
    emit("thinking_start", {});
    emit("thinking", { text: reasoning });
    emit("thinking_done", { status: "completed" });
  }
  emit("tool", { id: tool.id, name: tool.name, phase: "started" });
  emit("tool", tool);
}

for (const phone of [true, false]) {
  for (const replay of [false, true]) for (const progressFirst of [true, false]) {
    test(`repeated raw task polling shares one running execution group (phone=${phone}, replay=${replay}, progressFirst=${progressFirst})`, () => {
      const h = replay ? replayHarness({ realThinking: true, phone }) : streamHarness({ realThinking: true, phone });
      const box = replay ? h.view.box : h.box;
      h.context.commitExecutionView();
      const { rounds, worker } = taskPollingRounds();
      const emit = h.emit;
      if (progressFirst) emit("subagent_progress", structuredSubagents([worker]));
      for (const round of rounds) emitTaskPollingRound(emit, round);

      const groups = [...box.querySelectorAll(".execution-group")];
      const visible = box.children.filter((card) => card.dataset.subagents !== "true" && card.querySelector("summary"));
      assert.deepEqual(visible.map((card) => card.querySelector("summary").textContent), ["Completed execution · 10", "✓ task_wait · raw"]);
      const items = groups[0].querySelector(".execution-items");
      assert.deepEqual(items.children.map((card) => card.body.textContent), rounds.slice(0, -1).flatMap(({ tool, reasoning }) => [
        ...(reasoning ? [reasoning] : []), `Arguments\n${tool.arguments}\n\n${tool.output}`,
      ]).concat(rounds.at(-1).reasoning));
      const records = executionRecords(box);
      const raw = records.filter((card) => card.dataset.taskRawTool === "true");
      assert.deepEqual(raw.map((card) => card.summary.textContent), [
        "✓ task_wait · raw", "✓ task_wait · raw", "✓ task_status · raw", "✓ task_wait · raw",
      ]);
      assert.ok(raw.every((card) => card._taskResult.busy && card.dataset.running === "false"));
      assert.equal(raw.at(-1).parentNode, box, "only the newest raw card remains outside the group");
      const progress = records.find((card) => card.dataset.subagents === "true");
      assert.equal(progress.parentNode, box);
      assert.equal(progress.details.open, true);
      assert.equal(progress.dataset.taskBusy, "true");
      assert.match(replay ? box.querySelector(".pending").textContent : h.pending(), /^(?:◌ )?Processing… · /);
    });
  }

  test(`repeated raw task polling shares one group across the history replay seam (phone=${phone})`, async () => {
    const { rounds } = taskPollingRounds();
    const prefix = rounds.slice(0, 6);
    const messages = [{ role: "user", content: "Check the worker", message_id: 1 }, ...prefix.flatMap((round) => round.messages)];
    const h = retainedHistoryHarness(messages, { phone }), { c, root } = h;
    await c.loadHistory();
    const group = root.querySelector(".execution-group"), items = group.querySelector(".execution-items");
    assert.equal(items.children.length, 7);
    const attaching = c.attachEvents();
    try {
      await h.settle();
      await h.frame(replaySeamFrame("thinking_start", { user_message: { message_id: 1 } }));
      for (const round of rounds.slice(6)) {
        const frames = [];
        emitTaskPollingRound((kind, data) => frames.push(replaySeamFrame(kind, data)), round);
        await h.frame(frames.join(""));
      }
      assert.deepEqual(root.querySelectorAll(".execution-group"), [group], "replay extends the stored group past active progress");
      assert.equal(items.children.length, 10);
      const raw = executionRecords(root).filter((card) => card.dataset.taskRawTool === "true");
      assert.deepEqual(raw.map((card) => card.body.textContent), ["wait-1", "wait-2", "Arguments\n{}\n\nstatus", "Arguments\n{}\n\nwait-3"]);
      assert.equal(raw.at(-1).parentNode, c.recoveredView.box);
      assert.match(c.recoveredView.box.querySelector(".pending").textContent, /^Processing/);
      messages.push(...rounds.slice(6).flatMap((round) => round.messages));
      await c.loadHistory();
      assert.deepEqual(root.querySelectorAll(".execution-group").map((node) => node.querySelector("summary").textContent),
        ["Completed execution · 11"], "the stored results replace replayed cards in the same run");
      const committedRaw = executionRecords(root).filter((card) => card.dataset.taskRawTool === "true");
      assert.deepEqual(committedRaw.map((card) => card._historyToolCall?.id), ["wait-1", "wait-2", "status", "wait-3"]);
    } finally {
      c.abortEvents();
      await attaching;
    }
    const cold = retainedHistoryHarness([messages[0], ...rounds.flatMap((round) => round.messages)], { phone });
    await cold.c.loadHistory();
    assert.deepEqual(cold.root.querySelectorAll(".execution-group").map((node) => node.querySelector("summary").textContent),
      ["Completed execution · 11"], "cold history adds the final raw call beside its latest progress panel");
    const progress = executionRecords(cold.root).find((card) => card.dataset.subagents === "true");
    assert.equal(progress.dataset.taskBusy, "true");
    assert.equal(progress.parentNode.classList.contains("execution-items"), false);
  });

  test(`repeated raw task polling retains the group on unchanged history refresh (phone=${phone})`, async () => {
    const { rounds } = taskPollingRounds();
    const messages = [
      { role: "user", content: "Check the worker" },
      ...rounds.slice(0, 6).flatMap((round) => round.messages),
      { role: "tool", content: "Result after progress" },
      { role: "tool", content: "Latest result" },
    ];
    const h = retainedHistoryHarness(messages, { phone }), { root, c } = h;
    await c.loadHistory();

    const group = root.querySelector(".execution-group");
    const details = group.querySelector("details");
    details.open = true;
    const removeGroup = group.remove.bind(group);
    let detached = false;
    group.remove = () => { detached = true; removeGroup(); };
    await c.loadHistory();

    assert.equal(detached, false, "retained history keeps the open group mounted for its reader");
    assert.equal(root.querySelector(".execution-group"), group);
    assert.equal(details.open, true);
    assert.deepEqual(root.querySelectorAll(".execution-group").map((node) => node.querySelector("summary").textContent),
      ["Completed execution · 8"]);
  });
}

for (const replay of [false, true]) test("execution merge regression: an earlier task_wait stays grouped through completion and the final answer (replay=" + replay + ")", () => {
  const h = replay ? replayHarness({ realThinking: true }) : streamHarness({ realThinking: true });
  const box = replay ? h.view.box : h.box;
  const worker = structuredTask("merge-worker", 5000);
  const report = (task) => ({ ...structuredSubagents([task]).task_report, operation: "task_wait", snapshot: false });
  h.emit("tool", { id: "wait-early", name: "task_wait", phase: "finished", ok: true,
    output: "Early wait raw bytes", task_report: report(worker) });
  const early = executionRecords(box).find((card) => card.summary.textContent.includes("task_wait"));
  assert.equal(early._taskResult.busy, true);
  assert.equal(early.parentNode.classList.contains("execution-items"), true, "the shared progress card lets the completed call fold immediately");
  h.emit("tool", { id: "wait-final", name: "task_wait", phase: "finished", ok: true,
    output: "Final wait raw bytes", task_report: report({ ...worker, active: false, status: "completed", output: "Worker result" }) });
  assert.equal(executionRecords(box).find((card) => card.dataset.subagents === "true")._taskResult.busy, false);
  h.emit("delta", { delta: "Final answer" });
  if (replay) h.view.finish(); else h.emit("done", {});
  assert.equal(early.parentNode.classList?.contains("execution-items") === true, true,
    "the earlier raw card stays grouped after the final answer");
  assert.equal(early._taskResult.busy, true, "the original task observation remains intact");
  assert.equal(early.body.textContent, "Early wait raw bytes");
  for (const group of box.querySelectorAll(".execution-group")) {
    assert.equal(group.querySelector("summary").textContent,
      "Completed execution · " + group.querySelector(".execution-items").children.length);
  }
  const answer = descendants(box).find((card) => card.classList?.contains("md") && card.textContent.startsWith("Final answer"));
  assert.equal(answer.parentNode, box, "the latest answer stays outside the execution group");
});

for (const replay of [false, true]) test("execution merge regression: ending without an answer keeps active subagent progress independent (replay=" + replay + ")", () => {
  const h = replay ? replayHarness({ realThinking: true }) : streamHarness({ realThinking: true });
  const box = replay ? h.view.box : h.box;
  h.emit("tool", { id: "wait-active", name: "task_wait", phase: "finished", ok: true,
    output: "Active wait", task_report: { ...structuredSubagents([structuredTask("active-worker", 5000)]).task_report,
      operation: "task_wait", snapshot: false } });
  const raw = executionRecords(box).find((card) => card.summary.textContent.includes("task_wait"));
  const progress = executionRecords(box).find((card) => card.dataset.subagents === "true");
  assert.equal(progress.details.open, true);
  if (replay) h.view.finish(); else h.emit("done", {});
  assert.equal(raw._taskResult.busy, true);
  assert.equal(raw.parentNode.classList.contains("execution-items"), true);
  assert.equal(progress._taskResult.busy, true);
  assert.equal(progress.dataset.executionState, "running", "a terminal marker without a final answer cannot settle active work");
  assert.equal(progress.parentNode, box);
  assert.match(progress.summary.textContent, /subagents · 1 task · 1 active/);
});

for (const replay of [false, true]) for (const phone of [false, true]) {
  test(`execution merge regression: a final answer settles active subagent progress (${replay ? "replay" : "live"}, ${phone ? "phone" : "desktop"})`, async () => {
    const prompt = "Check the worker", answer = "The worker is still active", output = "Active wait";
    const progressEvent = structuredSubagents([structuredTask("active-worker", 5000)]);
    const taskReport = { ...progressEvent.task_report, operation: "task_wait", snapshot: false };
    const call = { id: "active-wait", function: { name: "task_wait", arguments: "{}" } };
    const tool = { id: call.id, ...call.function, phase: "finished", ok: true, output, task_report: taskReport };
    const progressIn = (root) => descendants(root).find((node) => node.dataset.subagents === "true");
    const assertActive = (box) => {
      const card = progressIn(box);
      assert.equal(card.dataset.executionState, "running");
      assert.equal(card.dataset.taskBusy, "true");
      assert.equal(card.querySelector("details").open, true);
      assert.equal(card.parentNode, box, "active progress stays visible before the final answer");
    };
    const projection = (root) => {
      const card = progressIn(root);
      const raw = descendants(root).find((node) => node.dataset.taskRawTool === "true");
      const group = root.querySelector(".execution-group");
      const reply = root.querySelector(".md"), tail = root.lastElementChild;
      return {
        state: card.dataset.executionState, settled: card.dataset.executionSettled,
        busy: card.dataset.taskBusy, rawBusy: raw.dataset.taskBusy,
        progressOpen: Boolean(card.querySelector("details").open),
        groupOpen: Boolean(group?.querySelector("details").open),
        grouped: Array.from(group?.querySelector(".execution-items").children || [],
          (node) => node === raw ? "raw" : node === card ? "progress" : node.className),
        answer: reply?.hidden ? null : reply?.textContent,
        answerAtTail: tail === reply || (tail?.dataset.canonicalIndex !== undefined && reply?.parentNode === tail),
      };
    };
    const history = retainedHistoryHarness([
      { role: "user", content: prompt },
      { role: "assistant", content: "", tool_calls: [call] },
      { role: "tool", content: output, tool_call_id: call.id, task_report: taskReport },
      { role: "assistant", content: answer },
    ], { phone });
    await history.c.loadHistory();
    const expected = projection(history.root);
    assert.deepEqual(expected, {
      state: "completed", settled: "true", busy: "true", rawBusy: "true", progressOpen: false,
      groupOpen: false, grouped: ["raw", "progress"], answer, answerAtTail: true,
    });

    const finalFrames = replaySeamFrame("delta", { delta: answer }) + replaySeamFrame("done");
    let streamed;
    if (replay) {
      const h = attachmentHarness(false, { realThinking: true, deferReplayPaint: true, phone });
      const attached = h.c.attachEvents();
      await h.settle();
      const view = h.c.recoveredView, finish = view.finish;
      // Capture the mounted replay before the done handler removes it and loads history.
      view.finish = (...args) => { finish(...args); streamed = projection(view.box); };
      await h.frame(replaySeamFrame("tool", tool) + replaySeamFrame("subagent_progress", progressEvent));
      assertActive(view.box);
      await h.frame(finalFrames);
      await attached;
      assert.equal(h.loads(), 1);
    } else {
      const h = realSendHarness({ phone });
      await h.start(prompt);
      await h.accept();
      await h.frame("tool", tool);
      await h.frame("subagent_progress", progressEvent);
      assertActive(h.liveBox());
      await h.finish(() => h.reader.frame(finalFrames));
      streamed = projection(h.liveBox());
      await h.dispose();
    }
    assert.deepEqual(streamed, expected, "the streamed result matches history before a reload");
  });
}

test("execution merge regression: a final answer preserves an explicitly opened subagent card", async () => {
  const h = realSendHarness();
  await h.start();
  await h.accept();
  await h.frame("subagent_progress", structuredSubagents([structuredTask("active-worker", 5000)]));
  const box = h.liveBox(), card = box.querySelector(".task-output").parentNode;
  const details = card.querySelector("details");
  assert.equal(details.open, true);
  h.dispatch(details, "toggle");
  details.open = false;
  h.dispatch(details, "toggle");
  details.open = true;
  h.dispatch(details, "toggle");

  const tail = replaySeamFrame("delta", { delta: "Final answer" }) + replaySeamFrame("done");
  await h.finish(() => h.reader.frame(tail));
  assert.equal(card.dataset.executionSettled, "true");
  assert.equal(card.parentNode, box);
  assert.equal(details.open, true, "the reader's expansion survives settlement");
  assert.equal(box.lastElementChild.textContent, "Final answer");
  await h.dispose();
});

for (const task of [false, true]) test("execution merge regression: recovered tool replay skips a result already grouped in history (task=" + task + ")", async () => {
  const output = "Persisted tool result", name = task ? "task_wait" : "read_file";
  const report = task ? { ...structuredSubagents([structuredTask("finished-worker", 5000,
    { active: false, status: "completed", output: "Delivered worker result" })]).task_report, operation: name, snapshot: false } : undefined;
  const messages = [
    { role: "user", content: "Read the result" },
    { role: "assistant", content: "", reasoning_content: "Read the result", tool_calls: [
      { id: "history-tool", function: { name, arguments: "{}" } },
    ] },
    { role: "tool", tool_call_id: "history-tool", content: output, task_report: report },
    { role: "assistant", content: "Historical answer" },
  ];
  const h = retainedHistoryHarness(messages), c = h.c;
  await c.loadHistory();
  const original = executionRecords(h.root).find((card) => card.body.textContent === output);
  assert.ok(original.parentNode.classList.contains("execution-items"));
  const pending = c.attachEvents();
  await h.settle();
  try {
    for (const phase of ["started", "finished"]) {
      await h.frame("event: tool\ndata: " + JSON.stringify({ id: "history-tool", name, phase, ok: true, output, task_report: report }) + "\n\n");
      assert.equal(c.recoveredView.box.querySelectorAll(".tool-activity").length, 0,
        "a persisted tool_call_id cannot create a duplicate recovered card before done");
      assert.equal(executionRecords(h.root).filter((card) => card.body.textContent === output).length, 1);
    }
    await h.frame("event: tool\ndata: " + JSON.stringify({ id: "new-tool", name, phase: "finished", ok: true, output }) + "\n\n");
    const newCards = c.recoveredView.box.querySelectorAll(".tool-activity");
    assert.equal(newCards.length, 1, "a different call ID with equal text still renders");
    assert.equal(newCards[0].body.textContent, output);
  } finally {
    await h.frame("event: done\ndata: {}\n\n");
    await pending;
  }
  assert.ok(executionRecords(h.root).includes(original), "replay leaves the original historical result mounted");
});

for (const otherServer of [false, true]) test("execution merge regression: a historical call ID from another " + (otherServer ? "server" : "session") + " still renders in recovery", async () => {
  const h = retainedHistoryHarness([
    { role: "tool", tool_call_id: "shared-id", content: "Other owner's result" },
  ]), c = h.c;
  await c.loadHistory();
  if (otherServer) c.store.base = "https://other-server";
  const view = c.recoveredProgressView(otherServer ? "s" : "other-session");
  try {
    view.tool({ id: "shared-id", name: "read_file", phase: "finished", ok: true, output: "Current result" });
    const cards = view.box.querySelectorAll(".tool-activity");
    assert.equal(cards.length, 1, "history owned by another session or server cannot suppress a current result");
    assert.equal(cards[0].body.textContent, "Current result");
  } finally { view.remove(); }
});

for (const reasoning of ["", "saved thought"]) {
  test("retained canonical history preserves replay " + (reasoning ? "thinking and output metrics" : "output metrics") + " without remounting or speed metadata", async () => {
    const h = retainedHistoryHarness([
      { role: "user", content: "question" },
      { role: "tool", content: "tool result" },
      { role: "assistant", content: "saved answer", reasoning_content: reasoning },
    ]);
    await h.c.loadHistory();
    const original = [...h.root.children], canonical = original.at(-1);
  assert.equal(canonical.dataset.taskReset, "true", "a canonical final answer must terminate earlier task state");
    const answer = canonical.children.find((child) => child.className === "msg asst md");
    const thinking = canonical.children.find((child) => child.summary);
    if (thinking) thinking.details.open = true;
    assert.equal(h.visibleRates().length, 0);
    const rate = reasoning ? "reasoning 20 tok @ 10 tok/s · output 40 tok @ 20 tok/s" : "output 40 tok @ 20 tok/s";
    const pending = h.c.attachEvents();
    await h.settle();
    if (reasoning) {
      await h.frame('event: thinking\ndata: {"text":"saved thought","rate":"~10 tok @ 5 tok/s"}\n\n');
      await h.frame("event: thinking_done\ndata: \n\n");
    }
    await h.frame('event: delta\ndata: {"delta":"saved answer"}\n\n');
    await h.frame("data: ↳ speed · " + rate + "\n\n");
    await h.frame("event: done\ndata: \n\n");
    await pending;
    assert.equal(h.c.eventFailures, 0);
    assert.equal(h.c.eventStreamEnded, true);
    assert.equal(h.historyCalls.length, 2, "completion must run the real loader again");
    assert.deepEqual(h.root.children, original, "answers and tool rows must retain their nodes and order");
    assert.equal(canonical.children.find((child) => child.className === "msg asst md"), answer);
    assert.equal(h.c.storedRate("turn", "s", "saved answer"), rate);
    const visible = h.visibleRates();
    assert.equal(visible.length, 0, "retained canonical history displayed the newly cached rate");
    if (thinking) {
      assert.equal(thinking.summary.textContent, "thinking · ~20 tok @ 10 tok/s");
      assert.equal(thinking.details.open, true, "rate refresh collapsed a retained thinking fold");
    }
    await h.c.loadHistory();
    assert.deepEqual(h.root.children, original);
    assert.deepEqual(h.visibleRates(), visible, "another retained load added speed metadata");
    const updated = rate.replace("40 tok @ 20 tok/s", "60 tok @ 30 tok/s");
    h.c.rememberRate("turn", "s", "saved answer", updated);
    if (reasoning) h.c.rememberRate("thinking", "s", reasoning, "~20 tok @ 10 tok/s");
    await h.c.loadHistory();
    assert.deepEqual(h.root.children, original);
    assert.deepEqual(h.visibleRates(), visible);
    assert.equal(h.c.storedRate("turn", "s", "saved answer"), updated);
    if (thinking) assert.equal(thinking.summary.textContent, "thinking · ~20 tok @ 10 tok/s");
    h.storage.delete("serve.rates");
    await h.c.loadHistory();
    assert.deepEqual(h.root.children, original);
    assert.equal(h.visibleRates().length, 0, "retained history displayed throughput after the cached metric was removed");
    if (thinking) assert.equal(thinking.summary.textContent, "thinking · ~4 tok");
  });
}

for (const retire of ["completed", "stale"]) test("owned live turn reconciles history without duplicate input or execution before " + retire, async () => {
  const messages = [
    { role: "user", content: "question" },
    { role: "assistant", content: "previous answer" },
    { role: "user", content: "question" },
    { role: "tool", content: "current tool result" },
  ];
  const h = retainedHistoryHarness(messages), c = h.c;
  await c.loadHistory({ messages: messages.slice(0, 2), histTotal: 2 });
  const anchor = h.root.lastElementChild.dataset;
  const optimistic = c.document.createElement("div");
  optimistic.className = "msg user"; optimistic.textContent = "question";
  h.root.appendChild(optimistic);
  const box = c.document.createElement("div"); box.className = "turn";
  h.root.appendChild(box);
  fixtureFold(() => c.document.createElement("div"), "tool", "current tool result", box);
  const input = {
    row: optimistic, prompt: "question", minIndex: 2, submittedIndex: 2, settled: false,
    afterHistoryKey: anchor.canonicalIdentity, afterHistoryIndex: Number(anchor.canonicalIndex),
  };
  c.pendingUserInputs.set("s", [input]);
  c.turns.set("s", { box, userInput: input });
  const assertOwned = () => {
    assert.equal(h.root.querySelectorAll(".user").length, 2, "an earlier identical question remains, but this submission appears once");
    assert.equal(executionRecords(h.root).filter((row) => row.body.textContent === "current tool result").length, 1,
      "the same running turn must not be rendered by history and its original stream");
    assert.equal(box.parentNode, h.root);
    assert.equal(c.canonicalHistoryTotal, messages.length, "projection ownership does not change the canonical count");
  };
  await c.loadHistory();
  assert.equal(c.pendingUserInputs.has("s"), false);
  assert.equal(input.historyIndex, 2, "acknowledgment belongs to this submission, not the older identical input");
  assertOwned();
  await c.loadHistory(); assertOwned();
  // Navigation rebuilds the canonical prefix and reattaches the same live box.
  c.sessionId = "other";
  await c.loadHistory({ sessionId: "other", messages: [], histTotal: 0 });
  c.sessionId = "s";
  await c.loadHistory(); assertOwned();
  if (retire === "completed") {
    c.turns.delete("s"); box.remove();
    messages.push({ role: "assistant", content: "finished answer" });
  } else {
    c.staleBox = box;
  }
  await c.loadHistory();
  assert.equal(box.parentNode, null, "a retired original stream is not reattached");
  assert.equal(h.root.querySelectorAll(".user").length, 2);
  assert.equal(executionRecords(h.root).filter((row) => row.body.textContent === "current tool result").length, 1);
  assert.equal(c.historyKeys.length, messages.length, "completion or feed failure restores all canonical rows");
});

test("phone history window keeps an owned live turn from rendering its tools twice", async () => {
  const messages = [
    { role: "user", content: "long turn" },
    { role: "tool", tool_call_id: "call-1", content: "current tool result" },
  ];
  const h = retainedHistoryHarness(messages, { phone: true }), c = h.c;
  // The real endpoint applies ?limit=; the shared harness returns every message,
  // which would fake an expanded history window.
  c.api = async (url) => {
    const limit = Number((/limit=(\d+)/.exec(url) || [])[1] || 0);
    return {
      headers: { get: () => String(messages.length) },
      json: async () => limit ? messages.slice(-limit) : messages,
    };
  };
  const optimistic = c.document.createElement("div");
  optimistic.className = "msg user"; optimistic.textContent = "long turn";
  h.root.appendChild(optimistic);
  const box = c.document.createElement("div"); box.className = "turn";
  h.root.appendChild(box);
  fixtureFold(() => c.document.createElement("div"), "show_changes", "current tool result", box);
  const input = { row: optimistic, prompt: "long turn", minIndex: 0, newSession: true, settled: false };
  c.pendingUserInputs.set("s", [input]);
  c.turns.set("s", { box, userInput: input });
  const count = () => executionRecords(h.root).filter((row) => row.body.textContent === "current tool result").length;
  await c.loadHistory();
  assert.equal(input.historyIndex, 0);
  assert.equal(count(), 1, "the live card is the only copy of its tool result");
  // The phone window keeps 200 rows. Push this turn's prompt out of the window
  // while its tool result stays inside, as a long tool loop does.
  messages.splice(1, 1);
  for (let i = 0; i < 201; i++) messages.push({ role: "assistant", content: "step " + i });
  messages.push({ role: "tool", tool_call_id: "call-1", content: "current tool result" });
  await c.loadHistory();
  assert.equal(count(), 1, "a window that lost the prompt must not re-render the live turn");
});

for (const phone of [false, true]) for (const first of [false, true]) {
  test(`history window keeps an unacknowledged live turn from rendering twice (${phone ? "phone" : "desktop"}, ${first ? "first prompt" : "later prompt"})`, async () => {
    const rows = phone ? 201 : 801;
    const messages = first ? [] : [{ role: "user", content: "earlier" }, { role: "assistant", content: "old answer" }];
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    // The real endpoint applies ?limit=; the shared harness returns every message.
    c.api = async (url) => {
      const limit = Number((/limit=(\d+)/.exec(url) || [])[1] || 0);
      return {
        headers: { get: () => String(messages.length) },
        json: async () => limit ? messages.slice(-limit) : messages,
      };
    };
    await c.loadHistory();
    // send() records the submission anchor: the last canonical row before the prompt.
    const last = h.root.lastElementChild;
    const input = {
      row: null, prompt: "long turn", minIndex: c.canonicalHistoryTotal, settled: false,
      submittedIndex: c.canonicalHistoryTotal,
      afterHistoryKey: last?.dataset.canonicalIdentity || "", afterHistoryIndex: Number(last?.dataset.canonicalIndex),
    };
    const optimistic = c.document.createElement("div");
    optimistic.className = "msg user"; optimistic.textContent = "long turn";
    h.root.appendChild(optimistic);
    input.row = optimistic;
    const box = c.document.createElement("div"); box.className = "turn";
    h.root.appendChild(box);
    fixtureFold(() => c.document.createElement("div"), "show_changes", "current tool result", box);
    c.pendingUserInputs.set("s", [input]);
    c.turns.set("s", { box, userInput: input });
    // No reload ran before this one, so the prompt was never acknowledged: the
    // turn wrote a full window of rows first, as a long tool loop does.
    messages.push({ role: "user", content: "long turn" });
    for (let i = 0; i < rows; i++) messages.push({ role: "assistant", content: "step " + i });
    messages.push({ role: "tool", tool_call_id: "call-1", content: "current tool result" });
    await c.loadHistory();
    assert.equal(input.historyIndex, undefined, "the prompt is outside the loaded window");
    assert.equal(executionRecords(h.root).filter((row) => row.body.textContent === "current tool result").length, 1,
      "the live card is the only copy of its tool result");
    assert.equal(c.historyKeys.length, 0, "every row in the window belongs to the live turn");
    assert.equal(optimistic.parentNode, h.root, "an unacknowledged prompt keeps its local row");
    assert.equal(h.root.querySelectorAll(".user").length, 1);
  });
}

test("retained canonical history does not create rates without cached metrics", async () => {
  const h = retainedHistoryHarness([{ role: "assistant", content: "old answer", reasoning_content: "old thought" }]);
  await h.c.loadHistory();
  const canonical = h.root.lastElementChild;
  await h.c.loadHistory();
  assert.equal(h.root.lastElementChild, canonical);
  assert.equal(h.visibleRates().length, 0);
  assert.equal(executionRecords(canonical)[0].summary.textContent, "thinking · ~3 tok");
});

test("replayed phases paint visible status and separate thinking across tools", () => {
  const h = replayHarness();
  assert.equal(h.status(), "Connecting… · 0:00");
  h.emit("thinking", { text: "first phase" });
  assert.equal(h.status(), "Thinking… · 0:00");
  h.emit("thinking_done");
  h.emit("tool", { id: "alarm", name: "phone_action", phase: "started", arguments: "{}" });
  assert.equal(h.status(), "Running phone_action… · 0:00");
  h.emit("input_request", { id: 7, token: "t", prompt: '@@aserve-native {"action":"alarm","hour":9,"minute":30}' });
  assert.equal(h.requests.length, 1);
  assert.equal(h.status(), "正在手机上执行… · 0:00");
  h.emit("input_done", { id: 7 });
  assert.equal(h.status(), "Running phone_action… · 0:00");
  h.emit("tool", { id: "alarm", name: "phone_action", phase: "finished", ok: true });
  assert.equal(h.status(), "Processing… · 0:00");
  h.emit("thinking", { text: "second phase" });
  assert.equal(h.titles().filter((title) => title === "thinking").length, 2);
  h.emit("delta", { delta: "answer" });
  assert.equal(h.reply(), "answer");
  assert.equal(h.status(), "Responding… · 0:00");
});

for (const [backend, label] of [["traecli", "TraeCLI"], ["codex", "codex"]]) test(`a trimmed ${label} replay restores its waiting phase from attachment metadata`, async () => {
  const h = attachmentHarness(), fetch = h.c.fetch, loads = [];
  h.c.fetch = async (...args) => ({
    ...await fetch(...args), headers: new Headers({ "x-replay-proxy-backend": backend }),
  });
  h.c.loadSessionConfig = (options) => loads.push(options.teamOnly);
  const attaching = h.c.attachEvents();
  await h.settle();
  const phase = h.c.recoveredView.box.lastElementChild;
  assert.ok(phase.textContent.startsWith("Waiting for " + label + "…"));
  await h.frame("id: 37\nevent: thinking_start\ndata: {}\n\n");
  assert.ok(phase.textContent.startsWith("Waiting for " + label + "…"));
  await h.frame("id: 38\nevent: done\ndata: {}\n\n");
  await attaching;
  assert.deepEqual(loads, [true]);
});

for (const backendOnFirstAttach of [true, false]) {
  test(`reattach preserves a proxy response phase before new events (initial backend=${backendOnFirstAttach})`, async () => {
    const h = attachmentHarness(), fetch = h.c.fetch;
    h.c.fetch = async (...args) => {
      const response = await fetch(...args);
      const headers = new Headers({ "x-replay-user-message-id": "12" });
      if (backendOnFirstAttach || h.requests.length > 1) headers.set("x-replay-proxy-backend", "traecli");
      return { ...response, headers };
    };
    const first = h.c.attachEvents();
    await h.settle();
    const view = h.c.recoveredView, phase = view.box.lastElementChild;
    await h.frame('id: 41\nevent: delta\ndata: {"delta":"first part"}\n\n');
    assert.match(phase.textContent, /^Responding…/);
    h.requests[0].end();
    await first;
    assert.match(phase.textContent, /^Reconnecting…/);

    const resumed = h.c.attachEvents();
    await h.settle();
    assert.equal(h.c.recoveredView, view);
    assert.match(h.requests[1].url, /after=41&/);
    assert.match(phase.textContent, /^Responding…/);
    await h.frame('id: 42\nevent: proxy_backend\ndata: {"backend":"traecli"}\n\n');
    assert.match(phase.textContent, /^Responding…/);
    await h.frame("id: 43\nevent: done\ndata: {}\n\n");
    await resumed;
  });
}

test("a reattach resumes from the last seen event and keeps the progress card", async () => {
  const h = replayHarness();
  h.view.remove();
  const urls = [], statuses = [];
  const c = h.context;
  Object.assign(c, {
    eventActive: false, eventAbort: null, eventSession: "", recoveredView: null,
    turns: new Map(), store: { base: "https://server" },
    turnRunning: true, turnRunningAt: Date.now(), RUNNING_SAMPLE_TTL_MS: 60000,
    AbortController, TextDecoder, headers: () => ({}),
    syncStopButton() {}, stopConfirmPoll() {}, ensureConfirmPoll() {},
    setTimeout() {}, addMsg() {}, loadHistory() { assert.fail("must keep following the active turn"); },
    async fetch(url) {
      urls.push(url);
      let read = false;
      return { ok: true, body: { getReader: () => ({ async read() {
        if (!read) {
          read = true;
          const events = url.includes("/events?after=0&tail=200&client=") ? 'id: 41\nevent: thinking\ndata: {"text":"restored"}\n\n'
            : url.includes("/events?after=41&tail=200&client=") ? 'id: 42\nevent: thinking\ndata: {"text":"resumed"}\n\n' : "";
          return { value: new TextEncoder().encode(events), done: false };
        }
        statuses.push(h.msgs.children.at(-1).children.at(-1).textContent);
        return { done: true };
      } }) } };
    },
  });
  vm.runInContext(script.slice(script.indexOf("function parseBlock("), script.indexOf("async function send()")), c);
  await c.attachEvents();
  const first = c.recoveredView;
  await c.attachEvents();
  assert.equal(c.recoveredView, first, "a transient drop keeps the progress card instead of rebuilding it");
  assert.deepEqual(statuses, ["Thinking… · 0:00", "Thinking… · 0:00"]);
  assert.equal(urls.length, 2);
  assert.ok(urls[0].includes("/events?after=0&tail=200&client="), "the first attach replays the recent tail under this client");
  assert.ok(urls[1].includes("/events?after=41&tail=200&client="), "a reconnect resumes after the last seen sequence");
  c.abortEvents();
  await c.attachEvents();
  assert.ok(urls[2].includes("/events?after=0&tail=200&client="), "a fresh attach replays the tail again");
});

test("a resumed progress card without a prompt id rebuilds for the server's turn", async () => {
  const h = replayHarness();
  h.view.remove();
  const urls = [];
  const c = h.context;
  let calls = 0;
  Object.assign(c, {
    eventActive: false, eventAbort: null, eventSession: "", recoveredView: null,
    turns: new Map(), store: { base: "https://server" },
    turnRunning: true, turnRunningAt: Date.now(), RUNNING_SAMPLE_TTL_MS: 60000,
    AbortController, TextDecoder, headers: () => ({}),
    syncStopButton() {}, stopConfirmPoll() {}, ensureConfirmPoll() {},
    setTimeout() {}, addMsg() {}, loadHistory() { assert.fail("must keep following the active turn"); },
    async fetch(url) {
      urls.push(url);
      const call = ++calls;
      let read = false;
      return {
        ok: true,
        headers: new Headers(call === 2 ? { "x-replay-user-message-id": "7" } : {}),
        body: { getReader: () => ({ async read() {
          if (!read) {
            read = true;
            const events = call === 1 ? 'id: 41\nevent: thinking\ndata: {"text":"restored"}\n\n' : "";
            return { value: new TextEncoder().encode(events), done: false };
          }
          return { done: true };
        } }) },
      };
    },
  });
  vm.runInContext(script.slice(script.indexOf("function parseBlock("), script.indexOf("async function send()")), c);
  await c.attachEvents();
  const first = c.recoveredView;
  const carried = vm.runInContext("replayResume", c);
  assert.equal(carried?.view, first, "the dropped stream carries the progress card");
  await c.attachEvents();
  for (let i = 0; i < 8; i++) await Promise.resolve();
  assert.notEqual(c.recoveredView, first, "a card with no recorded prompt id cannot adopt the server's turn");
  assert.ok(urls.length >= 3 && urls[2].includes("/events?after=0&tail=200&client="), "the rebuilt view starts from the tail");
});

for (const headersOnly of [true, false]) test(`a stalled event stream reconnects without switching screens (headers=${headersOnly})`, async () => {
  const h = attachmentHarness(headersOnly), pending = h.c.attachEvents();
  await h.settle();
  assert.ok(h.polls() > 0, "state fallback stays enabled while events are attached");
  h.fire(25000);
  await pending;
  assert.equal(h.requests[0].signal.aborted, true);
  h.fire(2000);
  await h.settle();
  assert.equal(h.requests.length, 2);
  assert.ok(h.requests.every((r) => r.url.includes("/events?after=0&tail=200&client=")), "only GET replay is retried, never the user POST");
  assert.equal(
    new URL(h.requests[0].url).searchParams.get("client"),
    new URL(h.requests[1].url).searchParams.get("client"),
    "a reconnect reattaches as the same client instead of a new anonymous one",
  );
  h.c.abortEvents();
  await h.settle();
  assert.equal(h.timers.size, 0);
});

test("a reattached page names the same client so the stream is not refused", async () => {
  const h = attachmentHarness();
  const pending = h.c.attachEvents();
  await h.settle();
  const first = new URL(h.requests.at(-1).url).searchParams.get("client");
  assert.ok(first && first.length > 3, "the attach names its client");
  h.c.abortEvents();
  await h.settle();
  h.c.attachEvents();
  await h.settle();
  assert.equal(
    new URL(h.requests.at(-1).url).searchParams.get("client"),
    first,
    "the second attach keeps the identity the server already granted",
  );
  h.c.abortEvents();
  await pending;
});

test("replay heartbeats renew liveness without timing out a pending confirmation", async () => {
  const h = attachmentHarness(), pending = h.c.attachEvents();
  await h.settle();
  const first = [...h.timers].find(([, t]) => t.ms === 25000)[0];
  await h.frame(': keepalive\n\n');
  assert.equal(h.timers.has(first), false);
  await h.frame('event: confirm_request\ndata: {"id":1,"token":"wait","prompt":"continue?"}\n\n');
  h.fire(300000);
  assert.equal(h.requests[0].signal.aborted, false);
  await h.frame('event: confirm_done\ndata: {}\n\n');
  h.fire(300000);
  await pending;
  assert.equal(h.requests[0].signal.aborted, true);
});

test("replay transport failures fall back to history after a bounded retry budget", async () => {
  const h = attachmentHarness(true);
  h.c.eventFailures = 4;
  const pending = h.c.attachEvents();
  await h.settle(); h.fire(25000); await pending;
  assert.equal(h.c.eventFailures, 5);
  await h.c.attachEvents();
  assert.equal(h.requests.length, 1);
  assert.equal(h.loads(), 1);
  assert.ok(h.polls() > 0);
});

for (const phone of [false, true]) test(`network failures retry automatically and clear the latest warning (phone=${phone})`, async () => {
  const h = attachmentHarness(false, { phone }), c = h.c, fetch = c.fetch;
  const root = c.$("msgs");
  let attempts = 0;
  c.fetch = (url, options) => {
    attempts++;
    if (attempts <= 2) return Promise.reject(new Error(attempts === 1 ? "network error" : "Failed to fetch"));
    return fetch(url, options);
  };
  await c.attachEvents();
  const warning = root.querySelectorAll(".err")[0];
  assert.match(warning.textContent, /network error/);
  h.fire(2000); await h.settle();
  assert.equal(attempts, 2);
  assert.equal(root.querySelectorAll(".err").length, 1);
  assert.equal(root.querySelectorAll(".err")[0], warning);
  assert.equal(warning.textContent, "live progress unavailable: Failed to fetch (2 failures)");
  h.fire(2000); await h.settle();
  assert.equal(attempts, 3);
  assert.equal(warning.parentNode, null);
  assert.equal(c.eventFailures, 0);
  await h.frame('event: done\ndata: {}\n\n');
  assert.equal(root.querySelectorAll(".err").length, 0);
  assert.equal(h.timers.size, 0);
});

test("a successful running poll reopens the exhausted event retry budget", async () => {
  const h = attachmentHarness(), c = h.c, fetch = c.fetch, root = c.$("msgs");
  loadAttachmentPoll(c);
  let attempts = 0;
  c.fetch = (url, options) => ++attempts === 1
    ? Promise.reject(new Error("Failed to fetch")) : fetch(url, options);
  c.eventFailures = 4;
  await c.attachEvents();
  assert.equal(c.eventFailures, 5);
  const warning = root.querySelectorAll(".err")[0];
  await c.attachEvents();
  assert.equal(attempts, 1, "the automatic burst stays bounded");
  c.api = async () => ({ json: async () => ({ running: true, turn: 17, pending: null }) });
  assert.equal(await c.pollConfirm(), true);
  await h.settle();
  assert.equal(attempts, 2, "a reachable server permits recovery without refreshing the page");
  assert.equal(warning.parentNode, null);
  assert.equal(c.eventFailures, 0);
  await h.frame('event: done\ndata: {}\n\n');
  await c.attachEvents();
  assert.equal(attempts, 2, "a terminal turn cannot be replayed by an obsolete retry");
});

test("an idle poll clears a failed attachment and suppresses its queued retry", async () => {
  const h = attachmentHarness(), c = h.c, root = c.$("msgs");
  loadAttachmentPoll(c);
  let attempts = 0;
  c.fetch = async () => { attempts++; throw new Error("network error"); };
  await c.attachEvents();
  const warning = root.querySelectorAll(".err")[0];
  const loads = h.loads();
  c.api = async () => ({ json: async () => ({ running: false, turn: 0, pending: null }) });
  assert.equal(await c.pollConfirm(), false);
  assert.equal(warning.parentNode, null);
  assert.equal(c.eventFailures, 0);
  assert.equal(h.loads(), loads + 1, "the completed turn refreshes its canonical history");
  h.fire(2000); await h.settle();
  assert.equal(attempts, 1);
  assert.equal(root.querySelectorAll(".err").length, 0);
  assert.equal(h.timers.size, 0);
});

for (const phone of [false, true]) test(`event attach conflicts reuse one warning and clear it on recovery (phone=${phone})`, async () => {
  const h = attachmentHarness(false, { phone }), c = h.c, fetch = c.fetch;
  const root = c.$("msgs"), warnings = () => root.querySelectorAll(".err");
  let attempts = 0;
  c.fetch = (url, options) => ++attempts <= 2
    ? Promise.resolve({ ok: false, status: 409 }) : fetch(url, options);
  await c.attachEvents();
  assert.equal(warnings().length, 1);
  const row = warnings()[0];
  assert.equal(row.textContent, "live progress unavailable: event stream 409");
  h.fire(2000);
  await h.settle();
  assert.equal(attempts, 2);
  assert.equal(warnings().length, 1, "a retry must update the existing warning");
  assert.equal(warnings()[0], row);
  assert.equal(row.textContent, "live progress unavailable: event stream 409 (2 failures)");
  h.fire(2000);
  await h.settle();
  assert.equal(attempts, 3);
  assert.equal(warnings().length, 0, "successful response headers clear the warning before the stream ends");
  assert.equal(row.parentNode, null);
  await h.frame('event: done\ndata: {}\n\n');
  assert.equal(c.eventStreamEnded, true);
  assert.equal(h.timers.size, 0);
});

test("event attach warnings distinguish sessions and epochs while updating error kinds", async () => {
  const h = attachmentHarness(), c = h.c, root = c.$("msgs");
  c.fetch = async () => ({ ok: false, status: 409 });
  await c.attachEvents();
  c.runEpoch++;
  await c.attachEvents();
  const previousRows = root.querySelectorAll(".live-progress-warning");
  assert.equal(previousRows.length, 2);
  c.sessionId = "other";
  await c.attachEvents();
  c.fetch = async () => { throw new Error("event stream 409: lease expired"); };
  await c.attachEvents();
  const rows = root.querySelectorAll(".live-progress-warning");
  assert.equal(rows.length, 1, "only one warning for the selected session and epoch remains mounted");
  assert.ok(previousRows.every((row) => row.parentNode === null));
  assert.equal(new Set([...previousRows, ...rows].map((row) => row.dataset.eventWarningKey)).size, 3);
  assert.ok(previousRows.every((row) => row.dataset.eventWarningFailures === "1"));
  assert.equal(rows[0].dataset.eventWarningFailures, "2");
  assert.equal(rows[0].textContent, "live progress unavailable: event stream 409: lease expired (2 failures)");
  c.fetch = async () => ({ ok: true, body: { getReader: () => ({ read: async () => ({ done: true }) }) } });
  await c.attachEvents();
  assert.deepEqual(root.querySelectorAll(".live-progress-warning"), [],
    "recovery clears only warnings belonging to the attached session and epoch");
});

test("event attach conflicts and server failures share one recoverable warning", async () => {
  const h = attachmentHarness(), c = h.c, root = c.$("msgs");
  let status = 409;
  c.fetch = async () => ({ ok: false, status });
  await c.attachEvents();
  status = 500;
  await c.attachEvents();
  await c.attachEvents();
  const rows = root.querySelectorAll(".err");
  assert.equal(rows.length, 1);
  assert.deepEqual(rows.map((row) => row.textContent), [
    "live progress unavailable: event stream 500 (3 failures)",
  ]);
  assert.equal(root.querySelectorAll(".live-progress-warning").length, 1);
});

test("event attach warnings stay silent for missing, aborted and superseded streams", async () => {
  for (const reason of ["404", "aborted", "session", "epoch", "controller"]) {
    const h = attachmentHarness(), c = h.c, root = c.$("msgs");
    let respond;
    c.fetch = () => new Promise((resolve) => { respond = resolve; });
    const pending = c.attachEvents();
    await h.settle();
    if (reason === "aborted") c.abortEvents();
    else if (reason === "session") c.sessionId = "other";
    else if (reason === "epoch") c.runEpoch++;
    else if (reason === "controller") c.eventAbort = new AbortController();
    respond({ ok: false, status: reason === "404" ? 404 : 409 });
    await pending;
    assert.equal(root.querySelectorAll(".err").length, 0, reason + " must remain silent");
  }
});

test("live phases remain visible after an early assistant answer", () => {
  const h = streamHarness();
  h.connect();
  h.emit("delta", { delta: "I will check that." });
  h.emit("tool", { id: "read", name: "read_file", phase: "started" });
  assert.match(h.pending(), /Running read_file/);
  assert.equal(h.reply(), "I will check that.");
  h.emit("tool", { id: "read", name: "read_file", phase: "finished", ok: true });
  assert.match(h.pending(), /Processing/);
  h.emit("thinking", { text: "next step" });
  assert.match(h.pending(), /Thinking/);
  assert.equal(h.reply(), "I will check that.");
});

for (const replay of [false, true]) {
  test(`later subagent report follows a checkpoint-like answer (${replay ? "replay" : "live"})`, () => {
    const h = replay ? replayHarness() : streamHarness();
    if (!replay) h.connect();
    const box = replay ? h.view.box : h.box;
    const checkpoint = "<context_checkpoint>\nsummary: Saved progress\nContinue with the findings above.\n</context_checkpoint>";
    h.emit("delta", { delta: checkpoint });
    const answer = box.children.find((item) => item.matches?.(".msg.asst.md") && !item.hidden);
    assert.ok(answer, "the checkpoint-like answer must be visible before the report");
    assert.ok(answer.textContent.includes(checkpoint));
    h.emit("subagent_progress", structuredSubagents([structuredTask("later-worker", 5000,
      { active: false, status: "completed", output: "Delivered findings" })]));
    const card = executionRecords(box).find((item) => item.dataset.subagents === "true");
    assert.ok(card, "the later report must create a subagent activity");
    const order = descendants(box);
    assert.ok(order.indexOf(answer) < order.indexOf(card), "the later subagent event must follow the earlier answer in DOM order");
    assert.equal(answer.hidden, false);
    assert.ok(answer.textContent.includes(checkpoint));
  });
}

test("prose split by a tool round renders as separate answer bubbles", () => {
  const h = streamHarness();
  h.connect();
  h.emit("delta", { delta: "first segment." });
  h.emit("answer_pending");
  h.emit("tool", { id: "read", name: "read_file", phase: "started" });
  h.emit("tool", { id: "read", name: "read_file", phase: "finished", ok: true });
  h.emit("delta", { delta: "second segment." });
  h.flush && h.flush();
  assert.equal(h.answerCount(), 2);
  const answers = h.box.children.filter((item) => item.classList && !item.summary && !item.body);
  const texts = answers.map((item) => item.innerHTML).filter(Boolean);
  assert.deepEqual(texts, ["first segment.", "second segment."]);
  assert.equal(rateNodes(h.box).length, 0);
  const shape = h.box.children.map((item) => (item.summary ? "fold" : item.dataset.turnRate ? "rate" : item.innerHTML || "status"));
  assert.deepEqual(shape, ["first segment.", "fold", "second segment.", "status"]);
});

test("replayed phases remain visible after an early assistant answer", () => {
  const h = replayHarness();
  h.emit("delta", { delta: "I will check that." });
  h.emit("tool", { id: "read", name: "read_file", phase: "started" });
  assert.equal(h.status(), "Running read_file… · 0:00");
  h.emit("tool", { id: "read", name: "read_file", phase: "finished", ok: true });
  assert.equal(h.status(), "Processing… · 0:00");
  h.emit("thinking", { text: "next step" });
  assert.equal(h.status(), "Thinking… · 0:00");
});

test("turn throughput stays absent from thinking and answer cards", () => {
  const h = streamHarness({ realThinking: true });
  h.connect();
  h.emit("thinking", { text: "reasoning" });
  h.emit("", "↳ speed · reasoning 22 tok · output 82 tok @ 151 tok/s");
  assert.equal(rateNodes(h.box).length, 0,
    "turn throughput must not attach below a thinking fold");
  h.emit("delta", { delta: "answer" });
  h.emit("", "↳ speed · reasoning 22 tok · output 82 tok @ 151 tok/s");
  assert.equal(rateNodes(h.box).length, 0);
  assert.equal(h.reply(), "answer");
});

test("pending HTTP request paints a connection indicator before any SSE event", () => {
  const h = streamHarness();
  h.connect();
  assert.equal(h.pending(), "◌ Connecting… · 0:00");
  assert.deepEqual(h.titles(), []);
  h.emit("thinking", { text: "reasoning" });
  assert.match(h.pending(), /Thinking/);
});

test("status strip regression: restored sessions keep stop and busy state without a hint row", () => {
  const elements = Object.fromEntries(["send", "sidenote", "composer", "prompt"].map((id) => [id, {
    textContent: "", hidden: true, attrs: {}, classList: { toggle() {} },
    setAttribute(name, value) { this.attrs[name] = value; },
  }]));
  elements.prompt.value = "follow-up draft";
  const context = vm.createContext({
    $: (id) => { assert.notEqual(id, "turnstatus", "the removed strip is still accessed"); return elements[id]; },
    sessionId: "a", turns: new Map(),
    pendingImages: [], MAX_LIVE_TURNS: 4,
    eventActive: false, eventSession: "", eventStreamEnded: false, eventStreamFailed: false,
    staleSession: "", staleDone: false, sideNoteBusy: false,
    turnRunning: true, turnRunningAt: 100000, RUNNING_SAMPLE_TTL_MS: 60000,
    remoteTurnPid: "", remoteTurnAt: 0, REMOTE_RUNNING_TTL_MS: 30000,
    Date: { now: () => 100001 },
  });
  vm.runInContext(script.slice(script.indexOf("let promptComposing = false;"), script.indexOf("function composerBox()")), context);
  vm.runInContext(script.slice(script.indexOf("// BEGIN execution model"), script.indexOf("// END execution model")), context);
  vm.runInContext(script.slice(script.indexOf("function isRemoteTurn()"), script.indexOf("function note(")), context);
  context.syncStopButton();
  assert.equal(elements.send.title, "stop this turn");
  assert.equal(elements.composer.attrs["aria-busy"], "true");
  // A reattached event stream is a live source even though it is not in `turns`.
  context.eventActive = true; context.eventSession = "a";
  context.syncStopButton();
  assert.equal(elements.composer.attrs["aria-busy"], "false");
  context.eventActive = false; context.eventSession = "";
  assert.equal(elements.send.title, "stop this turn");
  context.turns.set("a", {});
  context.syncStopButton();
  assert.equal(elements.composer.attrs["aria-busy"], "false");
  context.turns.clear(); context.turnRunningAt = 100000; context.staleSession = "a";
  context.syncStopButton();
  assert.equal(elements.composer.attrs["aria-busy"], "true");
  context.turnRunningAt = 0;
  context.syncStopButton();
  assert.equal(context.isTurnRunning(), true, "an unresolved stale follow remains active after its running sample expires");
  assert.equal(elements.composer.attrs["aria-busy"], "true");
  assert.equal(elements.send.title, "stop this turn");
  context.turnRunning = false; context.staleSession = "";
  context.syncStopButton();
  assert.equal(elements.composer.attrs["aria-busy"], "false");
  assert.equal(elements.send.title, "send");
  context.sessionId = "b"; context.commitExecutionView("b", context.executionBase()); context.staleSession = "a";
  context.syncStopButton();
  assert.equal(elements.composer.attrs["aria-busy"], "false");
});

test("status strip regression: phone transcript directly meets model controls without dot, hint, or divider row", () => {
  const markup = html.replace(/<script\b[^>]*>[\s\S]*?<\/script>/g, "")
    .replace(/<style\b[^>]*>[\s\S]*?<\/style>/g, "");
  const css = html.match(/<style>([\s\S]*?)<\/style>/)[1];
  assert.doesNotMatch(markup, /\bid="turnstatus"/);
  assert.doesNotMatch(css, /#turnstatus\b|\bturnpulse\b/);
  assert.doesNotMatch(script, /\$\("turnstatus"\)|server is still running the previous turn|Live connection lost ·/);
  const transcriptEnd = markup.indexOf('<section id="questionpanel"');
  const settingsStart = markup.indexOf('<details id="ovrwrap"');
  assert.ok(transcriptEnd > 0 && settingsStart > transcriptEnd);
  assert.match(markup.slice(transcriptEnd, settingsStart), /<\/section>\s*<\/div>\s*$/,
    "a separate empty row remains between the transcript and model controls");
  assert.match(markup, /id="ovrsummary"/);
  assert.match(markup, /id="teamtrigger"/);
  assert.match(markup, /id="composer"/);
  const phoneStart = css.indexOf("@media (max-width:700px)");
  const phone = css.slice(phoneStart, css.indexOf("@media (prefers-reduced-motion:reduce)", phoneStart));
  assert.match(phone, /#ovrwrap\s*\{[^}]*display:block/);
  assert.match(phone, /#ovrwrap > summary\s*\{[^}]*min-height:48px/);
});

test("live tools separate real thinking phases, while logs cannot split tokens", () => {
  const h = streamHarness();
  h.emit("thinking_start");
  h.emit("thinking", { text: "The" });
  h.emit("progress", "request diagnostic");
  h.emit("thinking", { text: " user asks" });
  h.emit("thinking_done");
  h.emit("answer_pending");
  h.emit("tool", { id: "t1", name: "web_search", phase: "started", arguments: '{"query":"DeepSeek"}' });
  assert.match(h.pending(), /Running web_search/);
  assert.match(h.titles().join("\n"), /web_search DeepSeek/);
  h.emit("answer_pending");
  assert.match(h.pending(), /Running web_search/);
  h.emit("tool", { id: "t1", name: "web_search", phase: "finished", output: "search results" });
  h.emit("thinking_start");
  h.emit("thinking", { text: "Next thought" });
  h.emit("progress", "another diagnostic");
  assert.deepEqual(h.titles().filter((title) => title.startsWith("thinking")), ["thinking", "thinking…"]);
  // Plain child stdout (diagnostics included) is not transcript content; tool
  // work is rendered from structured `tool` events instead.
  assert.equal(h.titles().filter((title) => title.startsWith("activity log")).length, 0);
  assert.ok(h.bodies().includes("The user asks"));
  assert.ok(h.bodies().some((text) => text.includes("search results")));
  assert.ok(h.titles().findIndex((title) => title.includes("web_search")) < h.titles().lastIndexOf("thinking…"));
  h.emit("delta", { delta: "Final answer" });
  h.emit("done");
  assert.equal(h.reply(), "Final answer");
  assert.equal(h.pendingVisible(), false, "a completed turn must not retain a running indicator");
});

test("desktop status keeps only phase and elapsed without assistant speed metadata", () => {
  const h = streamHarness({ phaseClock: true });
  h.emit("progress", "request diagnostic");
  h.emit("thinking_done");
  h.emit("progress", "↳ speed · reasoning 18 tok @ — tok/s · output 122 tok @ — tok/s");
  assert.deepEqual(h.metrics(), []);
  assert.equal(h.pending(), "◌ Processing… · 0:00");
  assert.doesNotMatch(h.pending(), /tok/);
  assert.equal(h.mainRate(), "");
  h.emit("thinking", { text: "brief thought", rate: "~10 tok @ — tok/s" });
  assert.ok(h.titles().includes("thinking… · ~10 tok"));
  h.emit("thinking_done");
  h.emit("delta", { delta: "Final answer" });
  h.emit("progress", "  \x1b[2m↳ speed · reasoning 800 tok @ 400 tok/s · output 400 tok @ 400 tok/s\x1b[0m");
  assert.deepEqual(h.metrics(), []);
  assert.equal(h.pending(), "◌ Responding… · 0:00");
  assert.doesNotMatch(h.pending(), /tok/);
  assert.equal(h.mainRate(), "");
  h.step(88000);
  assert.equal(h.pending(), "◌ Responding… · 1:28");
  assert.equal(h.mainRate(), "");
  assert.equal(h.titles().filter((title) => title.startsWith("activity log")).length, 0);
  assert.doesNotMatch(h.bodies().join("\n"), /400 tok\/s/);
  h.emit("done");
  assert.equal(h.metrics().length, 0, "throughput never creates its own message");
  assert.equal(h.answerRate(), "reasoning 800 tok @ 400 tok/s · output 400 tok @ 400 tok/s");
  assert.ok(h.titles().includes("thinking · ~800 tok @ 400 tok/s"));
  assert.doesNotMatch(h.mainRate() + h.titles().join("\n"), /— tok\/s/);
});

test("typed rate events preserve producer metrics without assistant speed metadata", () => {
  const h = streamHarness({ phone: true, realThinking: true });
  h.emit("thinking_start");
  h.emit("thinking", { text: "brief thought", rate: {
    phase: "reasoning", tokens: 4, elapsed_ms: 500, approximate: true,
  } });
  assert.ok(h.titles().includes("thinking… · ~4 tok @ 8 tok/s"));
  h.emit("delta", { delta: "Final answer" });
  h.emit("rate", { phase: "reasoning", tokens: 8, elapsed_ms: 1_000, approximate: false });
  h.emit("rate", { phase: "output", tokens: 40, elapsed_ms: 2_000, approximate: false });
  assert.equal(h.mainRate(), "");
  // Plain terminal stdout is not a rate event and cannot change the metrics.
  h.context.kind = "";
  h.context.payload = "↳ speed · output 999 tok @ 999 tok/s";
  vm.runInContext('dispatchExecutionEvent(kind, payload, liveView, "live"); flushPaint();', h.context);
  assert.equal(h.mainRate(), "");
  h.emit("done");
  assert.equal(h.context.storedRate("turn", "s", "Final answer"), "reasoning 8 tok @ 8 tok/s · output 40 tok @ 20 tok/s");
});

test("rate merge is pure and leaves the previous phase map and sample intact", () => {
  const h = streamHarness({ realThinking: true });
  const entries = (rates) => Array.from(rates, ([phase, text]) => [phase, text]);
  const rates = new Map([
    ["reasoning", "reasoning 8 tok @ 8 tok/s"],
    ["output", "output 40 tok @ 20 tok/s"],
  ]);
  const original = [...rates];
  const sample = Object.freeze({ phase: "generation", tokens: 90, elapsed_ms: 1000, approximate: false });
  const merged = h.context.mergeTokenRateSample(rates, sample);
  assert.notEqual(merged.rates, rates);
  assert.deepEqual([...rates], original);
  assert.deepEqual(entries(merged.rates), [["generation", "generation 90 tok @ 90 tok/s"]]);
  assert.equal(merged.text, "generation 90 tok @ 90 tok/s");
  const next = h.context.mergeTokenRateSample(merged.rates,
    Object.freeze({ phase: "output", tokens: 5, elapsed_ms: null, approximate: true }));
  assert.notEqual(next.rates, merged.rates);
  assert.deepEqual(entries(merged.rates), [["generation", "generation 90 tok @ 90 tok/s"]]);
  assert.deepEqual(entries(next.rates), [["output", "output ~5 tok"]]);
  assert.equal(next.text, "output ~5 tok");
  assert.deepEqual(sample, { phase: "generation", tokens: 90, elapsed_ms: 1000, approximate: false });
});

for (const recovered of [false, true]) for (const phone of [false, true]) {
  const name = (recovered ? "replayed" : "live") + (phone ? " phone" : " desktop");
  test(name + " rate stages preserve cached metrics without assistant speed metadata", () => {
    const options = { phone, realThinking: true };
    const h = recovered ? replayHarness(options) : streamHarness(options);
    const box = recovered ? h.view.box : h.box;
    h.emit("delta", { delta: "answer" });
    const stages = [
      ["output", 40, "output 40 tok @ 40 tok/s"],
      ["reasoning", 8, "reasoning 8 tok @ 8 tok/s · output 40 tok @ 40 tok/s"],
      ["output", 60, "reasoning 8 tok @ 8 tok/s · output 60 tok @ 60 tok/s"],
      ["generation", 90, "generation 90 tok @ 90 tok/s"],
      ["generation", 120, "generation 120 tok @ 120 tok/s"],
      ["reasoning", 20, "reasoning 20 tok @ 20 tok/s"],
      ["output", 10, "reasoning 20 tok @ 20 tok/s · output 10 tok @ 10 tok/s"],
      ["reasoning", 4, "reasoning 4 tok @ 4 tok/s · output 10 tok @ 10 tok/s"],
    ];
    for (const [phase, tokens] of stages) {
      h.emit("rate", { phase, tokens, elapsed_ms: 1000, approximate: false });
      assert.equal(h.mainRate(), "");
      assert.equal(recovered ? h.status() : h.pending(), (recovered ? "" : "◌ ") + "Responding… · 0:00");
      assert.equal(rateNodes(box).length, 0);
    }
    if (recovered) h.view.finish();
    else h.emit("done");
    assert.equal(rateNodes(box).length, 0);
    assert.equal(h.context.storedRate("turn", "s", "answer"), stages.at(-1)[2]);
  });

  test(name + " rate stages retain number formatting and prior phases across prose and tool seals", () => {
    const options = { phone, realThinking: true };
    const h = recovered ? replayHarness(options) : streamHarness(options);
    h.emit("delta", { delta: "first answer" });
    h.emit("rate", { phase: "output", tokens: 8, elapsed_ms: 6667, approximate: true });
    h.emit("rate", { phase: "reasoning", tokens: 22, elapsed_ms: null });
    const first = "reasoning 22 tok · output ~8 tok @ 1.2 tok/s";
    assert.equal(h.mainRate(), "");
    h.emit("tool", { id: "rate-tool", name: "read_file", phase: "finished", ok: true });
    h.emit("delta", { delta: "next answer" });
    assert.equal(h.context.storedRate("turn", "s", "first answer"), first);
    assert.equal(h.mainRate(), "");
    h.emit("rate", { phase: "output", tokens: 21, elapsed_ms: 499 });
    assert.equal(h.mainRate(), "");
    h.emit("rate", { phase: "generation", tokens: 123.5, elapsed_ms: 1235, approximate: true });
    assert.equal(h.mainRate(), "");
    h.emit("rate", { phase: "output", tokens: 2, elapsed_ms: 500 });
    assert.equal(h.mainRate(), "");
    for (const sample of [
      { phase: "unknown", tokens: 100, elapsed_ms: 1000 },
      { phase: "generation", tokens: 0, elapsed_ms: 1000 },
      { phase: "reasoning", tokens: 4, elapsed_ms: 0 },
      { phase: "output", tokens: "NaN", elapsed_ms: null },
    ]) {
      h.emit("rate", sample);
      assert.equal(h.mainRate(), "", "invalid samples cannot add speed metadata");
    }
    if (recovered) h.view.finish();
    else h.emit("done");
    assert.equal(h.context.storedRate("turn", "s", "first answer"), first);
    assert.equal(h.context.storedRate("turn", "s", "next answer"), "output 2 tok @ 4 tok/s");
  });
}

test("ordinary streamed output omits speed metadata and keeps a final estimate", () => {
  const h = streamHarness();
  h.emit("delta", { delta: "abcdefgh" });
  h.ageOutput(1000);
  h.emit("delta", { delta: "ijkl" });
  assert.equal(h.pending(), "◌ Responding… · 0:01");
  assert.doesNotMatch(h.pending(), /tok/);
  assert.equal(h.mainRate(), "");
  h.emit("done");
  assert.equal(h.metrics().length, 0);
  assert.match(h.answerRate(), /output ~3 tok @ [\d.]+ tok\/s/);
});

for (const phone of [true, false]) {
  test((phone ? "phone" : "desktop") + " output and refreshed history omit speed metadata while preserving cached metrics", () => {
    const h = streamHarness({ phone });
    h.emit("delta", { delta: "abcdefgh" });
    h.ageOutput(1000);
    h.emit("delta", { delta: "ijkl" });
    assert.doesNotMatch(h.pending(), /tok/, "the status bar must stay compact");
    assert.equal(rateNodes(h.box).length, 0);
    h.emit("done");
    assert.equal(rateNodes(h.box).length, 0);
    assert.equal(h.context.storedRate("turn", "s", "abcdefghijkl"), "output ~3 tok @ 3.00 tok/s");
    const refreshed = historyRateHarness(h.storage, "abcdefghijkl", "", phone);
    assert.equal(refreshed.restoredRate(), "");
    assert.equal(refreshed.group.querySelector(".msg.asst.md").textContent, "abcdefghijkl");
    assert.equal(refreshed.msgs.children.length, 1, "the rate must not add a canonical reconciliation row");
    assert.equal(refreshed.group.dataset.canonicalKey, "canonical-answer");
  });
}

test("completion after a tool round caches the sealed answer instead of empty raw text", () => {
  const h = streamHarness();
  h.emit("delta", { delta: "answer before a tool" });
  h.ageOutput(1000);
  h.emit("tool", { phase: "start", name: "read_file", call_id: "r" });
  h.emit("", "↳ speed · output 20 tok @ 10 tok/s");
  h.emit("done");
  assert.equal(h.context.storedRate("turn", "s", "answer before a tool"), "output 20 tok @ 10 tok/s");
  assert.equal(historyRateHarness(h.storage, "answer before a tool").restoredRate(), "");
});

test("desktop speed metadata stays absent across answer and tool rounds", () => {
  const h = streamHarness();
  h.emit("delta", { delta: "first answer" });
  h.emit("", "↳ speed · output 40 tok @ 20 tok/s");
  h.emit("tool", { phase: "started", name: "read_file", id: "r" });
  h.emit("delta", { delta: "next answer" });
  h.emit("", "↳ speed · output 60 tok @ 30 tok/s");
  assert.equal(rateNodes(h.box).length, 0);
  assert.equal(h.context.storedRate("turn", "s", "first answer"), "output 40 tok @ 20 tok/s");
  h.emit("done");
  assert.equal(rateNodes(h.box).length, 0);
  assert.equal(h.context.storedRate("turn", "s", "next answer"), "output 60 tok @ 30 tok/s");
});

test("a display replacement does not attach a rate to a different canonical body", () => {
  const notice = "[audit report · machine-checked JSON hidden from the terminal; full text stays in session history]";
  const canonical = 'answer<<<IMAGE_DIGEST>>>image metadata<<<END_IMAGE_DIGEST>>>\n<audit_report>{"findings":[]}</audit_report>\n\n[Runtime warning]\ninternal warning';
  const displayed = "answer\n" + notice;
  const h = streamHarness();
  h.emit("delta", { delta: canonical });
  h.ageOutput(1000);
  h.emit("replace", { text: displayed });
  h.emit("", "↳ speed · output 40 tok @ 20 tok/s");
  h.emit("done");
  const refreshed = historyRateHarness(h.storage, canonical);
  assert.equal(refreshed.restoredRate(), "");
  assert.equal(refreshed.group.children.find((item) => item.className === "msg asst md").textContent.slice(0, canonical.length), canonical,
    "rate normalization must not rewrite canonical history rendering");
});

test("uncached history stays empty while a replacement starts a local timing window", () => {
  assert.equal(historyRateHarness(new Map(), "old answer").restoredRate(), "");
  const h = streamHarness();
  h.emit("replace", { text: "buffered answer" });
  h.ageOutput(1000);
  h.emit("done");
  assert.equal(h.mainRate(), "");
  assert.match(h.context.storedRate("turn", "s", "buffered answer"), /^output ~4 tok @ [\d.]+ tok\/s$/);
});

test("typed replay rate events are dispatched while comment heartbeats stay separate", async () => {
  const h = attachmentHarness();
  const seen = [];
  const handle = h.c.handleReplayEvent;
  h.c.handleReplayEvent = (...args) => { seen.push(args[1]); return handle(...args); };
  const pending = h.c.attachEvents();
  await h.settle();
  await h.frame(": keep-alive\n\n");
  assert.deepEqual(seen, []);
  await h.frame("data: ↳ speed · reasoning 6.7k tok @ 86.2 tok/s · output 415 tok @ 167 tok/s\n\n");
  assert.deepEqual(seen, ["rate", "rate"]);
  const box = h.c.recoveredView.box;
  assert.equal(rateNodes(box).length, 0);
  assert.equal(box.lastElementChild.textContent, "Reconnecting… · 0:00");
  assert.doesNotMatch(box.lastElementChild.textContent, /tok/);
  await h.frame("event: done\ndata: \n\n");
  await pending;
});

test("replayed completion preserves reasoning and output caches before teardown", async () => {
  const h = attachmentHarness(false, { phone: true, realThinking: true });
  const pending = h.c.attachEvents();
  await h.settle();
  await h.frame('event: thinking\ndata: {"text":"saved thought","rate":"~10 tok @ 5 tok/s"}\n\n');
  await h.frame("event: thinking_done\ndata: \n\n");
  await h.frame('event: delta\ndata: {"delta":"saved answer"}\n\n');
  await h.frame("data: ↳ speed · output 40 tok @ 20 tok/s\n\n");
  await h.frame("event: done\ndata: \n\n");
  await pending;
  assert.equal(h.c.recoveredView, null);
  assert.equal(h.loads(), 1);
  const refreshed = historyRateHarness(h.storage, "saved answer", "saved thought", true);
  assert.equal(refreshed.restoredThinking(), "thinking · ~10 tok @ 5 tok/s");
  assert.equal(refreshed.restoredRate(), "");
  assert.equal(refreshed.context.storedRate("turn", "s", "saved answer"), "output 40 tok @ 20 tok/s");
  assert.equal(refreshed.msgs.children.length, 1);
});

test("recovered output rates share live measurement while desktop status stays compact", () => {
  const h = replayHarness();
  h.emit("delta", { delta: "abcdefgh" });
  h.ageOutput(1000);
  h.emit("delta", { delta: "ijkl" });
  assert.equal(h.mainRate(), "");
  assert.equal(h.status(), "Responding… · 0:01");
  assert.doesNotMatch(h.status(), /tok/);
  h.view.finish();
  assert.equal(historyRateHarness(h.storage, "abcdefghijkl").restoredRate(), "");
  assert.equal(h.context.storedRate("turn", "s", "abcdefghijkl"), "output ~3 tok @ 3.00 tok/s");
});

for (const recovered of [false, true]) {
  test((recovered ? "replayed" : "live") + " phone omits assistant speed metadata during generation and history rendering", () => {
    const h = recovered ? replayHarness({ phone: true }) : streamHarness({ phone: true });
    h.emit("delta", { delta: "answer" });
    h.emit("progress", "↳ speed · reasoning 328 tok @ 55.7 tok/s · output 132 tok @ — tok/s");
    const status = recovered ? h.status() : h.pending();
    assert.doesNotMatch(status, /tok/, "the phone status bar must not own throughput");
    assert.equal(h.mainRate(), "");
    const box = recovered ? h.view.box : h.box;
    assert.equal(rateNodes(box).length, 0);
    if (recovered) h.view.finish();
    else h.emit("done");
    assert.equal(rateNodes(box).length, 0, "completion added speed metadata");
    assert.equal(h.context.storedRate("turn", "s", "answer"), "reasoning 328 tok @ 55.7 tok/s · output 132 tok");
    const refreshed = historyRateHarness(h.storage, "answer", "", true);
    assert.equal(refreshed.restoredRate(), "");
    assert.equal(refreshed.group.querySelector(".msg.asst.md").textContent, "answer");
  });

  test((recovered ? "replayed" : "live") + " first thinking content and its completed timing survive later phases", () => {
    const h = recovered ? replayHarness({ phone: true, realThinking: true }) : streamHarness({ phone: true, realThinking: true });
    h.emit("thinking_start");
    h.emit("thinking", { text: "first thought" });
    h.ageOutput(1000);
    h.emit("thinking_done");
    assert.ok(h.titles().includes("thinking · ~4 tok @ 4.00 tok/s"), "the first timing sample was left unmeasured");
    h.emit("tool", { id: "spawn", name: "task_spawn", phase: "started" });
    h.emit("tool", { id: "spawn", name: "task_spawn", phase: "finished", ok: true });
    h.emit("thinking_start");
    h.emit("thinking", { text: "second thought", rate: "~4 tok @ 8 tok/s" });
    h.emit("thinking_done");
    const box = recovered ? h.view.box : h.box;
    const thinking = executionRecords(box).filter((child) => child.summary.textContent.startsWith("thinking"));
    assert.deepEqual(thinking.map((child) => child.body.textContent), ["first thought", "second thought"]);
    assert.ok(thinking.every((child) => !child.hidden));
    assert.equal(thinking[0].parentNode.classList.contains("execution-items"), true);
    assert.equal(thinking[0].parentNode.parentNode.open, false, "old phases default closed but remain expandable");
    assert.equal(thinking[1].parentNode, box, "the latest completed phase stays separately visible until another item arrives");
    if (recovered) h.view.finish();
    else h.emit("done");
    const refreshed = historyRateHarness(h.storage, "", "first thought", true);
    assert.equal(refreshed.restoredThinking(), "thinking · ~4 tok @ 4.00 tok/s");
    assert.equal(refreshed.group.children.find((child) => child.summary).body.textContent, "first thought");
  });
}

for (const recovered of [false, true]) {
  test((recovered ? "replayed" : "live") + " phone status shows the current thinking rate before output exists", () => {
    const h = recovered ? replayHarness({ phone: true, realThinking: true }) : streamHarness({ phone: true, realThinking: true });
    h.emit("thinking", { text: "current thought", rate: "~1647 tok @ 86.2 tok/s" });
    assert.doesNotMatch(recovered ? h.status() : h.pending(), /tok/);
    assert.ok(h.titles().includes((recovered ? "thinking" : "thinking…") + " · ~1647 tok @ 86.2 tok/s"));
    h.emit("thinking_done");
    assert.ok(h.titles().includes("thinking · ~1647 tok @ 86.2 tok/s"));
    assert.doesNotMatch(recovered ? h.status() : h.pending(), /reasoning ~1647/,
      "a closed thinking phase must not remain the active status rate");
    h.emit("delta", { delta: "early answer" });
    h.emit("progress", "↳ speed · output 40 tok @ 20 tok/s");
    h.emit("thinking", { text: "next thought", rate: "~431 tok @ 61 tok/s" });
    assert.doesNotMatch(recovered ? h.status() : h.pending(), /tok/);
    assert.ok(h.titles().includes((recovered ? "thinking" : "thinking…") + " · ~431 tok @ 61 tok/s"));
    assert.doesNotMatch(recovered ? h.status() : h.pending(), /output 40/,
      "the previous answer's rate hid the current thinking measurement");
    h.emit("thinking_done");
    if (recovered) h.view.finish();
    else h.emit("done");
    const cold = coldHistoryHarness(h.storage.get("serve.rates"));
    cold.mount(JSON.stringify([{ role: "assistant", content: "", reasoning_content: "current thought" }]));
    assert.equal(cold.root.querySelector("summary").textContent, "thinking · ~1647 tok @ 86.2 tok/s");
    assert.equal(cold.root.querySelector(".prog").textContent, "current thought");
  });

  test((recovered ? "replayed" : "live") + " phone clock persists measured thinking before refresh and instant replay", () => {
    const options = { phone: true, realThinking: true, phaseClock: true };
    const h = recovered ? replayHarness(options) : streamHarness(options);
    h.emit("thinking", { text: "first thought" });
    h.step();
    assert.equal(h.context.storedRate("thinking", "s", "first thought"), "~4 tok @ 4.00 tok/s",
      "the clock displayed a measurement without persisting it for refresh");
    assert.doesNotMatch(recovered ? h.status() : h.pending(), /tok/);
    assert.ok(h.titles().includes((recovered ? "thinking" : "thinking…") + " · ~4 tok @ 4.00 tok/s"));
    const refreshed = replayHarness({ phone: true, realThinking: true, storage: h.storage });
    refreshed.emit("thinking", { text: "first thought" });
    refreshed.emit("thinking_done");
    refreshed.view.finish();
    const cold = coldHistoryHarness(refreshed.storage.get("serve.rates"));
    cold.mount(JSON.stringify([{ role: "assistant", content: "", reasoning_content: "first thought" }]));
    assert.equal(cold.root.querySelector("summary").textContent, "thinking · ~4 tok @ 4.00 tok/s");
    assert.equal(cold.root.querySelector(".prog").textContent, "first thought");
  });
}

for (const recovered of [false, true]) {
  test((recovered ? "replayed" : "live") + " desktop thinking throughput appears once in its fold while status retains elapsed time", () => {
    const options = { realThinking: true, phaseClock: true };
    const h = recovered ? replayHarness(options) : streamHarness(options);
    const status = () => recovered ? h.status() : h.pending();
    const prefix = recovered ? "" : "◌ ";
    h.emit("thinking", { text: "current thought", rate: "~1647 tok @ 86.2 tok/s" });
    h.emit("progress", "↳ speed · reasoning 1647 tok @ 86.2 tok/s");
    assert.equal(status(), prefix + "Thinking… · 0:00");
    assert.doesNotMatch(status(), /tok/);
    assert.ok(h.titles().includes((recovered ? "thinking" : "thinking…") + " · ~1647 tok @ 86.2 tok/s"));
    h.step(88000);
    assert.equal(status(), prefix + "Thinking… · 1:28");
    assert.equal(h.mainRate(), "", "turn throughput duplicated the measured thinking rate");
    h.emit("thinking_done");
    assert.equal(status(), prefix + "Processing… · 1:28");
    assert.ok(h.titles().includes("thinking · ~1647 tok @ 86.2 tok/s"));
    if (recovered) h.view.finish();
    else h.emit("done");
    const refreshed = historyRateHarness(h.storage, "", "current thought");
    assert.equal(refreshed.restoredThinking(), "thinking · ~1647 tok @ 86.2 tok/s");
    assert.equal(refreshed.restoredRate(), "", "cold history duplicated the measured thinking rate");
  });
}

test("replayed elapsed clock counts from the user input that opened the turn", () => {
  const h = replayHarness({ phaseClock: true });
  // A reattached stream replays a turn that started before this view mounted;
  // the clock must report that turn's age, not the time since the attach.
  h.step(90000);
  vm.runInContext("noteUserInputStart(sessionId, Date.now() - 90000)", h.context);
  h.emit("thinking", { text: "current thought" });
  assert.equal(h.status(), "Thinking… · 1:30");
  h.step(5000);
  assert.equal(h.status(), "Thinking… · 1:35");
  h.emit("thinking_done");
  assert.equal(h.status(), "Processing… · 1:35");
  h.view.finish();
});

for (const recovered of [false, true]) {
  test((recovered ? "replayed" : "live") + " phone thinking folds receive late server samples across model rounds and cold reopen", () => {
    const h = recovered ? replayHarness({ phone: true, realThinking: true }) : streamHarness({ phone: true, realThinking: true });
    h.emit("thinking_start");
    h.emit("thinking", { text: "first thought", rate: "~4 tok @ — tok/s" });
    h.emit("thinking_done");
    h.emit("delta", { delta: "first answer" });
    h.emit("progress", "↳ speed · reasoning 4 tok @ 8 tok/s · output 3 tok @ 6 tok/s");
    assert.ok(h.titles().includes("thinking · ~4 tok @ 8 tok/s"),
      "the final server reasoning sample never reached the closed thinking fold");
    h.emit("tool", { id: "lookup", name: "web_search", phase: "finished", ok: true });
    h.emit("thinking_start");
    h.emit("thinking", { text: "second thought", rate: "~4 tok @ — tok/s" });
    h.emit("thinking_done");
    h.emit("progress", "↳ speed · reasoning 4 tok @ 16 tok/s");
    // The last thinking phase finishes in the same read, without a later chunk
    // or a clock tick to repair its label and persisted measurement.
    if (recovered) h.view.finish();
    else h.emit("done");
    assert.deepEqual(h.titles().filter((title) => title.startsWith("thinking")), [
      "thinking · ~4 tok @ 8 tok/s", "thinking · ~4 tok",
    ]);
    const cold = coldHistoryHarness(h.storage.get("serve.rates"));
    cold.mount(JSON.stringify([
      { role: "assistant", content: "first answer", reasoning_content: "first thought" },
      { role: "assistant", content: "", reasoning_content: "second thought" },
    ]));
    assert.deepEqual(cold.root.querySelectorAll("summary").map((summary) => summary.textContent), [
      "thinking · ~4 tok @ 8 tok/s", "thinking · ~4 tok",
    ]);
  });

  test((recovered ? "replayed" : "live") + " phone persists the first measured thinking sample in every phase without another event", () => {
    const h = recovered ? replayHarness({ phone: true, realThinking: true }) : streamHarness({ phone: true, realThinking: true });
    h.ageOutput(100);
    h.emit("thinking", { text: "first thought", rate: "~4 tok @ 8 tok/s" });
    h.emit("thinking_done");
    h.ageOutput(100);
    h.emit("thinking_start");
    h.emit("thinking", { text: "second thought", rate: "~4 tok @ 16 tok/s" });
    assert.doesNotMatch(recovered ? h.status() : h.pending(), /tok/);
    // The fixture's 16 tok/s implies a 250 ms window, below the 500 ms display
    // gate, so the timed sample renders tokens only and stays authoritative.
    assert.ok(h.titles().includes((recovered ? "thinking" : "thinking…") + " · ~4 tok"));
    assert.equal(h.context.storedRate("thinking", "s", "second thought"), "~4 tok",
      "the current phase's valid sample was throttled behind an earlier phase");
    const refreshed = replayHarness({ phone: true, realThinking: true, storage: h.storage });
    refreshed.emit("thinking", { text: "second thought" });
    refreshed.emit("thinking_done");
    refreshed.view.finish();
    const cold = coldHistoryHarness(refreshed.storage.get("serve.rates"));
    cold.mount(JSON.stringify([{ role: "assistant", content: "", reasoning_content: "second thought" }]));
    assert.equal(cold.root.querySelector("summary").textContent, "thinking · ~4 tok");
  });

  test((recovered ? "replayed" : "live") + " phone thinking uses generation throughput when reasoning usage is unavailable", () => {
    const h = recovered ? replayHarness({ phone: true, realThinking: true }) : streamHarness({ phone: true, realThinking: true });
    const thought = "中".repeat(129);
    h.emit("thinking_start");
    h.emit("thinking", { text: thought });
    h.emit("thinking_done");
    h.emit("progress", "↳ speed · generation 180 tok @ 86.2 tok/s");
    if (recovered) h.view.finish();
    else h.emit("done");
    assert.ok(h.titles().includes("thinking · ~129 tok @ 86.2 tok/s"));
    assert.equal(h.context.storedRate("thinking", "s", thought), "~129 tok @ 86.2 tok/s");

    const cold = coldHistoryHarness(h.storage.get("serve.rates"), { phone: true });
    cold.mount(JSON.stringify([{ role: "assistant", content: "", reasoning_content: thought }]));
    assert.equal(cold.root.querySelector("summary").textContent, "thinking · ~129 tok @ 86.2 tok/s");
  });

  test((recovered ? "replayed" : "live") + " phone thinking excludes unrelated and unmeasured terminal speeds", () => {
    const h = recovered ? replayHarness({ phone: true, realThinking: true }) : streamHarness({ phone: true, realThinking: true });
    h.emit("thinking_start");
    h.emit("thinking", { text: "first thought", rate: "~4 tok @ — tok/s" });
    h.emit("thinking_done");
    for (const speed of ["output 4 tok @ 8 tok/s", "reasoning 4 tok @ — tok/s", "reasoning 4 tok @ Infinity tok/s", "reasoning 4 tok @ -1 tok/s"]) {
      h.emit("progress", "↳ speed · " + speed);
      assert.ok(h.titles().some((title) => title.includes("~4 tok")));
      assert.equal(h.context.storedRate("thinking", "s", "first thought"), "~4 tok @ 16.0 tok/s",
        "unrelated or invalid server rates must preserve the bounded arrival estimate");
    }
    h.emit("thinking_start");
    // A new response without displayed reasoning cannot lend its terminal
    // reasoning measurement to the preceding response's fold.
    h.emit("progress", "↳ speed · reasoning 4 tok @ 8 tok/s");
    if (recovered) h.view.finish();
    else h.emit("done");
    assert.ok(h.titles().some((title) => title.includes("~4 tok")));
    const cold = coldHistoryHarness(h.storage.get("serve.rates"));
    cold.mount(JSON.stringify([{ role: "assistant", content: "", reasoning_content: "first thought" }]));
    assert.equal(cold.root.querySelector("summary").textContent, "thinking · ~4 tok @ 16.0 tok/s");
  });
}

test("phone screenshot-sized history distinguishes persisted throughput from missing timing", () => {
  const first = "x".repeat(1647 * 4), second = "y".repeat(431 * 4);
  const h = coldHistoryHarness("{}");
  const key = "thinking|s|phase:fixture";
  h.storage.set("serve.rates", JSON.stringify({ [key]: {
    structured: true, textKey: h.context.rateTextKey(first, true), rate: "~1647 tok @ 86.2 tok/s",
  } }));
  const messages = Array.from({ length: 198 }, (_, i) => ({ role: "user", content: "question " + i }));
  messages.push({ role: "assistant", content: "", reasoning_content: first },
    { role: "assistant", content: "", reasoning_content: second });
  h.mount(JSON.stringify(messages), false);
  assert.equal(h.root.children.length, 200);
  const summaries = h.root.querySelectorAll("summary");
  assert.deepEqual(summaries.map((item) => item.textContent), [
    "thinking · ~1647 tok @ 86.2 tok/s", "thinking · ~431 tok",
  ]);
  assert.deepEqual(h.root.querySelectorAll(".prog").map((item) => item.textContent), [first, second]);
});

const screenshotThought = "The status bar rate removal worker (task_03504bdf97f1481fba03b62252ab9ef4) is completed. Let me collect it with task_wait.";

test("thinking rate floor covers zero and short elapsed time without changing output debounce", () => {
  const h = streamHarness({ realThinking: true });
  for (const elapsed of [0, 1, 50, 249, 250]) {
    assert.equal(h.context.measuredRateText(31, 0, elapsed), "~31 tok @ 124 tok/s");
    assert.equal(h.context.formatRateText(31, 0, elapsed), "~31 tok");
  }
  assert.equal(h.context.measuredRateText(31, 0, 1000), "~31 tok @ 31.0 tok/s");
  assert.equal(h.context.formatRateText(31, 0, 500), "~31 tok @ 62.0 tok/s");
  assert.equal(h.context.measuredRateText(31, null, 0), "");
  assert.equal(h.context.measuredRateText(0, 0, 0), "");
  assert.equal(h.context.rateTextFromSample({ phase: "output", tokens: 8, elapsed_ms: 6_667 }), "8 tok @ 1.2 tok/s");
  assert.equal(h.context.rateTextFromSample({ phase: "output", tokens: 8, elapsed_ms: null }), "8 tok");
});

for (const recovered of [false, true]) {
  for (const phone of [false, true]) {
    test(`same-tick thinking rate: ${recovered ? "recovered" : "live"} ${phone ? "phone" : "desktop"} survives canonical and cold history`, () => {
      const options = { phone, realThinking: true, clockStart: 0 };
      const h = recovered ? replayHarness(options) : streamHarness(options);
      h.emit("thinking_start");
      h.emit("thinking", { text: screenshotThought });
      h.emit("thinking_done");
      const title = h.titles().find((value) => value.startsWith("thinking"));
      assert.equal(title, "thinking · ~31 tok @ 124 tok/s");
      const rate = /@\s+(\S+)\s+tok\/s/.exec(title);
      assert.ok(rate && Number.isFinite(Number(rate[1])), "same-tick throughput must be finite");
      assert.equal(h.context.storedRate("thinking", "s", screenshotThought), "~31 tok @ 124 tok/s");
      if (recovered) h.view.finish();
      else h.emit("done");
      assert.equal(historyRateHarness(h.storage, "", screenshotThought, phone).restoredThinking(), title);
      const cold = coldHistoryHarness(h.storage.get("serve.rates"), { phone });
      cold.mount(JSON.stringify([{ role: "assistant", content: "", reasoning_content: screenshotThought }]));
      assert.equal(cold.root.querySelector("summary").textContent, title);
    });
  }
}

for (const recovered of [false, true]) {
  for (const completionDelay of [0, 10]) {
    test(`thinking phase-start timestamp: ${recovered ? "replay" : "live"} single chunk completes at ${50 + completionDelay}ms`, () => {
      const options = { phone: true, realThinking: true, clockStart: 0 };
      const h = recovered ? replayHarness(options) : streamHarness(options);
      h.emit("thinking_start");
      h.ageOutput(50);
      h.emit("thinking", { text: screenshotThought });
      assert.ok(h.titles().includes((recovered ? "thinking" : "thinking…") + " · ~31 tok @ 124 tok/s"),
        "the first sample must use the floor for a phase shorter than 250ms");
      h.ageOutput(completionDelay);
      h.emit("thinking_done");
      const title = h.titles().find((value) => value.startsWith("thinking"));
      assert.equal(title, "thinking · ~31 tok @ 124 tok/s",
        "completion must retain the minimum thinking window");
      if (recovered) h.view.finish();
      else h.emit("done");
    });
  }

  for (const emptyPhase of [false, true]) {
    test(`thinking phase-start timestamp: ${recovered ? "replay" : "live"} single chunk ${emptyPhase ? "after an empty phase" : "without a start"} starts an arrival window`, () => {
      const options = { phone: true, realThinking: true, clockStart: 0 };
      const h = recovered ? replayHarness(options) : streamHarness(options);
      if (emptyPhase) {
        h.emit("thinking_start");
        h.ageOutput(40);
        h.emit("thinking_done");
      }
      h.ageOutput(emptyPhase ? 10 : 50);
      h.emit("thinking", { text: screenshotThought });
      h.emit("thinking_done");
      const title = h.titles().find((value) => value.startsWith("thinking"));
      assert.equal(title, "thinking · ~31 tok @ 124 tok/s");
      assert.equal(h.context.storedRate("thinking", "s", screenshotThought), "~31 tok @ 124 tok/s");
      if (recovered) h.view.finish();
      else h.emit("done");
    });
  }
}

test("thinking rate regression: a short measured phase survives completion, refresh, and a 200-row cold reopen", () => {
  const h = streamHarness({ phone: true, realThinking: true });
  h.emit("thinking_start");
  h.emit("thinking", { text: screenshotThought });
  h.ageOutput(250);
  h.emit("thinking_done");
  const title = h.titles().find((value) => value.startsWith("thinking"));
  assert.equal(title, "thinking · ~31 tok @ 124 tok/s");
  h.emit("done");
  const refreshed = historyRateHarness(h.storage, "", screenshotThought, true);
  assert.equal(refreshed.restoredThinking(), title);
  const cold = coldHistoryHarness(h.storage.get("serve.rates"));
  const messages = Array.from({ length: 198 }, (_, i) => ({ role: "user", content: "question " + i }));
  messages.push({ role: "assistant", content: "", reasoning_content: "\n" + screenshotThought + "\n" },
    { role: "assistant", content: "", reasoning_content: "Legacy thinking with no timing sample." });
  cold.mount(JSON.stringify(messages), false);
  assert.equal(cold.root.children.length, 200);
  assert.deepEqual(cold.root.querySelectorAll("summary").map((summary) => summary.textContent), [
    title, "thinking · ~10 tok",
  ]);
  assert.equal(cold.root.querySelector(".prog").textContent, screenshotThought);
  const replay = replayHarness({ phone: true, realThinking: true });
  replay.emit("thinking", { text: screenshotThought, rate: "~31 tok" });
  replay.emit("thinking_done");
  assert.ok(replay.titles().includes("thinking · ~31 tok @ 124 tok/s"), "same-tick replay must retain its bounded arrival estimate");
  replay.view.finish();
});

test("short-thinking arrival floor: recovered SSE saves a rate immediately before phase completion", async () => {
  const h = attachmentHarness(false, { phone: true, realThinking: true });
  const pending = h.c.attachEvents();
  await h.settle();
  await h.frame('event: thinking_start\ndata: \n\nevent: thinking\ndata: ' + JSON.stringify({ text: screenshotThought }) + '\n\n');
  const view = h.c.recoveredView;
  const caption = () => executionRecords(view.box)[0].summary.textContent;
  assert.equal(caption(), "thinking · ~31 tok @ 124 tok/s");
  h.advance(250);
  assert.equal(caption(), "thinking · ~31 tok @ 124 tok/s", "the running recovered fold waited for thinking_done");
  assert.equal(h.c.eventActive, true);
  const serialized = h.storage.get("serve.rates");
  const cold = coldHistoryHarness(serialized);
  cold.mount(JSON.stringify([
    { role: "assistant", content: "", reasoning_content: screenshotThought },
    { role: "assistant", content: "", reasoning_content: "Legacy thinking with no timing sample." },
  ]));
  assert.deepEqual(cold.root.querySelectorAll("summary").map((summary) => summary.textContent), [
    "thinking · ~31 tok @ 124 tok/s", "thinking · ~10 tok",
  ]);
  await h.frame('event: thinking_done\ndata: \n\n');
  assert.equal(caption(), "thinking · ~31 tok @ 124 tok/s");
  assert.equal(h.storage.get("serve.rates"), serialized);
  await h.frame('event: done\ndata: \n\n');
  await pending;
  assert.equal(historyRateHarness(h.storage, "", screenshotThought, true).restoredThinking(), "thinking · ~31 tok @ 124 tok/s");
  assert.equal(h.timers.size, 0, "completion left an early sampling timer alive");
  h.advance(1000);
  assert.equal(caption(), "thinking · ~31 tok @ 124 tok/s");
});

for (const recovered of [false, true]) {
  test(`short-thinking early repaint: ${recovered ? "recovered" : "live"} zero-start clock survives phase end and cold restore`, () => {
    const options = { phone: true, realThinking: true, clockStart: 0 };
    const h = recovered ? replayHarness(options) : streamHarness(options);
    h.emit("thinking_start");
    h.emit("thinking", { text: screenshotThought });
    assert.ok(h.titles().includes((recovered ? "thinking" : "thinking…") + " · ~31 tok @ 124 tok/s"));
    h.ageOutput(250);
    h.emit("thinking_done");
    assert.ok(h.titles().includes("thinking · ~31 tok @ 124 tok/s"));
    if (recovered) h.view.finish();
    else h.emit("done");
    const cold = coldHistoryHarness(h.storage.get("serve.rates"));
    cold.mount(JSON.stringify([{ role: "assistant", content: "", reasoning_content: screenshotThought }]));
    assert.equal(cold.root.querySelector("summary").textContent, "thinking · ~31 tok @ 124 tok/s");
  });
}

for (const recovered of [false, true]) {
  test(`thinking rate regression: ${recovered ? "replay" : "live"} keeps a real sample with the complete body during the write throttle`, () => {
    const options = { phone: true, realThinking: true };
    const h = recovered ? replayHarness(options) : streamHarness(options);
    h.emit("thinking_start");
    h.emit("thinking", { text: screenshotThought.slice(0, 70), rate: "~31 tok @ 62 tok/s" });
    h.ageOutput(100);
    h.emit("thinking", { text: screenshotThought.slice(70), rate: "~31 tok" });
    const reopen = () => {
      const cold = coldHistoryHarness(h.storage.get("serve.rates"));
      cold.mount(JSON.stringify([
        { role: "assistant", content: "", reasoning_content: screenshotThought },
        { role: "assistant", content: "", reasoning_content: screenshotThought + " No sample for this separate phase." },
      ]));
      const summaries = cold.root.querySelectorAll("summary");
      assert.equal(summaries[0].textContent, "thinking · ~31 tok @ 62 tok/s");
      assert.doesNotMatch(summaries[1].textContent, /tok\/s/);
      assert.equal(cold.root.querySelector(".prog").textContent, screenshotThought);
    };
    reopen(); // Refresh may happen before the phase's closing event is read.
    h.emit("thinking_done");
    if (recovered) h.view.finish();
    else h.emit("done");
    reopen();
    assert.equal(Object.keys(JSON.parse(h.storage.get("serve.rates"))).filter((key) => key.startsWith("thinking|")).length, 1,
      "intermediate bodies must not consume historical cache entries");
  });
}

test("thinking rate regression: growing phases do not evict completed samples at the 1000-entry cap", () => {
  const h = streamHarness({ phone: true, realThinking: true });
  h.emit("thinking", { text: screenshotThought, rate: "~31 tok @ 62 tok/s" });
  h.emit("thinking_done");
  h.emit("thinking_start");
  h.emit("thinking", { text: " \n", rate: "~1 tok @ 2 tok/s" });
  for (let i = 0; i < 1001; i++) {
    h.ageOutput(1000);
    h.emit("thinking", { text: "abcd", rate: "~1001 tok @ 42 tok/s" });
  }
  h.emit("thinking_done");
  const cold = coldHistoryHarness(h.storage.get("serve.rates"));
  cold.mount(JSON.stringify([{ role: "assistant", content: "", reasoning_content: screenshotThought }]));
  assert.equal(cold.root.querySelector("summary").textContent, "thinking · ~31 tok @ 62 tok/s");
  assert.equal(Object.keys(JSON.parse(h.storage.get("serve.rates"))).length, 2);
});

test("thinking rate regression: full-body keys distinguish sample-less rows with identical heads and tails", () => {
  const h = streamHarness({ realThinking: true });
  const head = "a".repeat(512), tail = "z".repeat(512);
  const measured = head + "measured" + tail, unmeasured = head + "untimed!" + tail;
  h.context.rememberRate("thinking", "s", measured, "~258 tok @ 86 tok/s");
  const cold = coldHistoryHarness(h.storage.get("serve.rates"));
  cold.mount(JSON.stringify([
    { role: "assistant", content: "", reasoning_content: measured },
    { role: "assistant", content: "", reasoning_content: unmeasured },
  ]));
  assert.deepEqual(cold.root.querySelectorAll("summary").map((summary) => summary.textContent), [
    "thinking · ~258 tok @ 86 tok/s", "thinking · ~258 tok",
  ]);
  const legacyKey = "thinking|s|" + h.context.rateTextKey(measured);
  const legacy = coldHistoryHarness(JSON.stringify({ [legacyKey]: "~258 tok @ 86 tok/s" }));
  legacy.mount(JSON.stringify([{ role: "assistant", content: "", reasoning_content: measured }]));
  assert.equal(legacy.root.querySelector("summary").textContent, "thinking · ~258 tok");
});

test("thinking rate regression: a new phase cannot replace a completed sample merely by sharing its prefix", () => {
  const h = streamHarness({ realThinking: true });
  h.emit("thinking", { text: "first thought", rate: "~4 tok @ 8 tok/s" });
  h.emit("thinking_done");
  h.emit("thinking_start");
  h.emit("thinking", { text: "first thought", rate: "~4 tok @ 16 tok/s" });
  h.ageOutput(100);
  h.emit("thinking", { text: " continues in another phase", rate: "~10 tok @ 20 tok/s" });
  h.emit("thinking_done");
  const cold = coldHistoryHarness(h.storage.get("serve.rates"));
  cold.mount(JSON.stringify([
    { role: "assistant", content: "", reasoning_content: "first thought" },
    { role: "assistant", content: "", reasoning_content: "first thought continues in another phase" },
  ]));
  assert.deepEqual(cold.root.querySelectorAll("summary").map((summary) => summary.textContent), [
    "thinking · ~4 tok @ 8 tok/s", "thinking · ~10 tok @ 20 tok/s",
  ]);
  assert.equal(Object.keys(JSON.parse(h.storage.get("serve.rates"))).length, 2);
});

test("instant thinking replay preserves an existing measured rate and fold body", () => {
  const cached = streamHarness({ realThinking: true });
  cached.context.rememberRate("thinking", "s", "first thought", "~4 tok @ 8 tok/s");
  const h = replayHarness({ phone: true, realThinking: true, storage: cached.storage });
  h.emit("thinking", { text: "first thought" });
  h.emit("thinking_done");
  assert.ok(h.titles().includes("thinking · ~4 tok @ 8 tok/s"));
  assert.equal(h.context.storedRate("thinking", "s", "first thought"), "~4 tok @ 8 tok/s");
  assert.equal(h.view.box.children.find((child) => child.summary).body.textContent, "first thought");
  h.view.finish();
  assert.equal(historyRateHarness(h.storage, "", "first thought", true).restoredThinking(), "thinking · ~4 tok @ 8 tok/s");
});

test("unmeasured structured samples never render a dash rate", () => {
  const h = streamHarness({ realThinking: true });
  assert.equal(h.context.formatRateText(10, 1000, 1100), "~10 tok");
  const thoughtKey = "thinking|s|phase:fixture";
  const answerKey = "turn|s|" + h.context.rateTextKey("old answer");
  h.storage.set("serve.rates", JSON.stringify({
    [thoughtKey]: { structured: true, textKey: h.context.rateTextKey("old thought", true), rate: "~10 tok" },
    [answerKey]: { structured: true, rate: "reasoning 67 tok @ 69.6 tok/s · output 148 tok" },
  }));
  for (const phone of [false, true]) {
    const refreshed = historyRateHarness(h.storage, "old answer", "old thought", phone);
    assert.equal(refreshed.restoredThinking(), "thinking · ~10 tok");
    assert.equal(refreshed.restoredRate(), "");
    assert.doesNotMatch(refreshed.restoredRate() + refreshed.restoredThinking(), /— tok\/s/);
  }
});

const encryptedHistoryPrefix = "\u001eaios:reasoning-encrypted-replay:v1\u001f";
function encryptedHistoryReasoning(summary = []) {
  return encryptedHistoryPrefix + JSON.stringify({
    model: "synthetic-responses-model", endpoint: "non-secret-resource",
    items: [{ type: "reasoning", encrypted_content: "OPAQUE_PAYLOAD".repeat(500), summary }],
  });
}

for (const phone of [false, true]) {
  test(`history reasoning display restores plaintext replay content after reload (phone=${phone})`, () => {
    const h = coldHistoryHarness("{}", { phone }), counted = [];
    const marker = encryptedHistoryPrefix + JSON.stringify({
      model: "synthetic-responses-model", endpoint: "non-secret-resource",
      items: [
        {
          type: "reasoning", id: "rs_plaintext",
          content: [
            { type: "reasoning_text", text: " Keep the chosen tag. " },
            { type: "reasoning_text", text: "Continue after the tool." },
            { type: "output_text", text: "wrong content type" },
            { type: "reasoning_text", text: 42 },
          ],
          summary: [{ type: "summary_text", text: "duplicate summary" }],
        },
        { type: "reasoning", content: [{ type: "reasoning_text", text: " " }],
          summary: [{ type: "summary_text", text: "Fallback summary." }] },
        { type: "message", content: [{ type: "reasoning_text", text: "wrong item type" }] },
      ],
    });
    const payload = JSON.stringify([{ role: "assistant", content: "saved answer", reasoning_content: marker }]);
    const thought = "Keep the chosen tag.\n\nContinue after the tool.\n\nFallback summary.";
    const estimate = h.context.estimateTextTokens;
    h.context.estimateTextTokens = (text) => { counted.push(text); return estimate(text); };
    h.mount(payload);
    assert.equal(h.root.querySelector(".prog").textContent, thought);
    assert.deepEqual(counted, [thought]);
    assert.doesNotMatch(h.root.textContent, /wrong content|wrong item|duplicate summary|aios:|non-secret-resource/);
    assert.equal(vm.runInContext("JSON.stringify(coldMessages)", h.context), payload);
  });

  test(`history reasoning display preserves ordinary plaintext and canonical bytes (phone=${phone})`, () => {
    const h = coldHistoryHarness("{}", { phone });
    const payload = JSON.stringify([{ role: "assistant", content: "saved answer", reasoning_content: "\n readable thought \n" }]);
    h.mount(payload);
    assert.equal(h.root.querySelector(".prog").textContent, "readable thought");
    assert.match(h.root.querySelector("summary").textContent, /^thinking · ~\d+ tok$/);
    assert.equal(vm.runInContext("JSON.stringify(coldMessages)", h.context), payload);
  });

  test(`history reasoning display hides encrypted replay without counting it (phone=${phone})`, () => {
    const h = coldHistoryHarness("{}", { phone }), opaque = encryptedHistoryReasoning();
    const payload = JSON.stringify([
      { role: "assistant", content: "", reasoning_content: opaque },
      { role: "assistant", content: "saved answer", reasoning_content: opaque },
    ]);
    h.context.estimateTextTokens = () => assert.fail("opaque replay must not be token-counted");
    const storedRate = h.context.storedRate;
    h.context.storedRate = (kind, sid, text) => {
      assert.notEqual(text, opaque, "opaque replay must not supply thinking metadata");
      return storedRate(kind, sid, text);
    };
    h.mount(payload);
    assert.equal(h.root.children.length, 1, "an empty replay-only message has no display row");
    assert.equal(h.root.querySelector("summary"), null);
    assert.equal(h.root.textContent, "saved answer");
    assert.equal(rateNodes(h.root).length, 0);
    assert.equal(vm.runInContext("coldRows.rows[0].historyIndex", h.context), 1);
    assert.equal(vm.runInContext("coldRows.shownCount", h.context), 2);
    assert.equal(vm.runInContext("JSON.stringify(coldMessages)", h.context), payload);
  });

  test(`history reasoning display shows only typed plaintext summaries from encrypted replay (phone=${phone})`, () => {
    const h = coldHistoryHarness("{}", { phone }), counted = [];
    const opaque = encryptedHistoryReasoning([
      { type: "summary_text", text: " First step. " },
      { type: "summary_text", text: "" },
      { type: "encrypted_content", text: "OPAQUE_SUMMARY" },
      { type: "summary_text", text: 42 },
      { type: "summary_text", text: "Next step." },
    ]);
    const payload = JSON.stringify([{ role: "assistant", content: "saved answer", reasoning_content: opaque }]);
    const estimate = h.context.estimateTextTokens;
    h.context.estimateTextTokens = (text) => { counted.push(text); return estimate(text); };
    h.mount(payload);
    assert.equal(h.root.querySelector(".prog").textContent, "First step.\n\nNext step.");
    assert.deepEqual(counted, ["First step.\n\nNext step."]);
    assert.equal(h.root.querySelector("summary").textContent, "thinking · ~6 tok");
    assert.doesNotMatch(h.root.textContent, /OPAQUE|aios:|non-secret-resource/);
    assert.equal(vm.runInContext("JSON.stringify(coldMessages)", h.context), payload);
  });
}

test("history reasoning display hides malformed and unsupported encrypted replay summaries", () => {
  const wrappers = [
    encryptedHistoryPrefix + "{", encryptedHistoryPrefix + "null",
    encryptedHistoryPrefix + JSON.stringify({ items: {} }),
    encryptedHistoryPrefix + JSON.stringify({ items: [null, { type: "message", summary: [{ type: "summary_text", text: "wrong item" }] }] }),
    encryptedHistoryReasoning(["untyped summary", { text: "missing type" }, { type: "summary_text", text: "  " }]),
  ];
  for (const reasoning of wrappers) {
    const h = coldHistoryHarness("{}");
    h.context.estimateTextTokens = () => assert.fail("invalid replay must not be token-counted");
    h.mount(JSON.stringify([{ role: "assistant", content: "saved answer", reasoning_content: reasoning }]));
    assert.equal(h.root.querySelector("summary"), null);
    assert.equal(h.root.textContent, "saved answer");
  }
});

test("history reasoning display filtering leaves live SSE thinking unchanged", () => {
  const h = streamHarness({ realThinking: true });
  h.emit("thinking_start");
  h.emit("thinking", { text: "Live ", rate: "~3 tok @ 6 tok/s" });
  h.emit("thinking", { text: "summary.", rate: "~3 tok @ 6 tok/s" });
  h.emit("thinking_done");
  assert.ok(h.bodies().includes("Live summary."));
  assert.ok(h.titles().includes("thinking · ~3 tok @ 6 tok/s"));
  h.emit("delta", { delta: "Final answer" });
  h.emit("done");
  assert.equal(h.reply(), "Final answer");
});

test("desktop cold reload restores thinking rates and counts across a 316-message history", () => {
  const uncachedThought = "x".repeat(312);
  const messages = Array.from({ length: 158 }, (_, i) => [
    { role: "user", content: "question " + i },
    { role: "assistant", content: i === 0 ? "saved answer" : "answer " + i,
      reasoning_content: i === 0 ? "\n saved  thought \n" : i === 1 ? uncachedThought : "thought " + i },
  ]).flat();
  const seed = coldHistoryHarness("{}");
  const savedRates = JSON.stringify({
    "thinking|s|phase:fixture": { structured: true, textKey: seed.context.rateTextKey(messages[1].reasoning_content, true), rate: "~4 tok @ 8 tok/s" },
    ["turn|s|" + seed.context.rateTextKey("saved answer")]: { structured: true, rate: "output 40 tok @ 20 tok/s" },
  });
  const h = coldHistoryHarness(savedRates, { phone: false });
  assert.equal(h.context.storedRate("thinking", "s", messages[1].reasoning_content), "~4 tok @ 8 tok/s");
  assert.equal(h.context.storedRate("thinking", "s", uncachedThought), "");
  h.mount(JSON.stringify(messages), false);
  assert.equal(h.root.children.length, 316, "desktop history lost rows beyond the phone window");
  const summaries = h.root.querySelectorAll("summary");
  assert.equal(summaries.length, 158);
  assert.equal(summaries[0].textContent, "thinking · ~4 tok @ 8 tok/s");
  assert.equal(summaries[1].textContent, "thinking · ~78 tok");
  assert.ok(summaries.every((summary) => summary.textContent.startsWith("thinking · ")));
  assert.equal(h.root.children[3].querySelector(".prog").textContent, uncachedThought);
  assert.equal(rateNodes(h.root).length, 0);
  assert.equal(h.root.children[1].querySelector(".msg.asst.md").textContent, "saved answer");
  assert.doesNotMatch(h.root.textContent, /— tok\/s/);
  assert.equal(h.root.querySelector(".pending"), null);
  assert.equal(h.storage.get("serve.rates"), savedRates);
});

test("phone cold reopen preserves thinking rates and omits assistant speed metadata without live turn state", () => {
  const seed = coldHistoryHarness("{}");
  const savedRates = JSON.stringify({
    "thinking|s|phase:fixture": { structured: true, textKey: seed.context.rateTextKey("saved thought", true), rate: "~4 tok @ 8 tok/s" },
    ["turn|s|" + seed.context.rateTextKey("saved answer")]: { structured: true, rate: "reasoning 67 tok @ 69.6 tok/s · output 148 tok @ 20 tok/s" },
  });
  const h = coldHistoryHarness(savedRates);
  assert.equal(h.root.children.length, 0, "a cold document already contains a turn");
  assert.equal(h.context.$("turnstatus"), null);
  assert.equal(vm.runInContext("[typeof turns, typeof phaseBubble, typeof tokenRate, typeof recoveredView].join(',')", h.context),
    "undefined,undefined,undefined,undefined");
  h.mount(JSON.stringify([{ role: "assistant", content: "saved answer", reasoning_content: "saved thought" }]));
  assert.equal(h.root.children.length, 1, "rate restoration added a canonical history row");
  const group = h.root.lastElementChild;
  assert.equal(rateNodes(h.root).length, 0, "the reopened phone added speed metadata");
  assert.equal(group.querySelector(".msg.asst.md").textContent, "saved answer");
  assert.equal(group.querySelector("summary").textContent, "thinking · ~4 tok @ 8 tok/s");
  assert.equal(group.querySelector(".prog").textContent, "saved thought");
  assert.equal(h.root.querySelector(".pending"), null, "cold history depends on a live status bubble");
  assert.equal(h.storage.get("serve.rates"), savedRates, "history replay rewrote persisted timing");
});

test("phone cold reopen omits rate text when structured samples lack timing", () => {
  const seed = coldHistoryHarness("{}");
  const savedRates = JSON.stringify({
    "thinking|s|phase:fixture": { structured: true, textKey: seed.context.rateTextKey("saved thought", true), rate: "~4 tok" },
    ["turn|s|" + seed.context.rateTextKey("saved answer")]: { structured: true, rate: "reasoning 67 tok @ 69.6 tok/s · output 148 tok" },
  });
  const h = coldHistoryHarness(savedRates);
  h.mount(JSON.stringify([{ role: "assistant", content: "saved answer", reasoning_content: "saved thought" }]));
  assert.equal(rateNodes(h.root).length, 0);
  assert.equal(h.root.querySelector(".msg.asst.md").textContent, "saved answer");
  assert.equal(h.root.querySelector("summary").textContent, "thinking · ~4 tok");
  assert.equal(h.root.querySelector(".prog").textContent, "saved thought");
  assert.doesNotMatch(h.root.textContent, /— tok\/s/);
  assert.equal(h.root.querySelector(".pending"), null);
  assert.equal(h.storage.get("serve.rates"), savedRates);
});

test("a thinking-only turn restores one rate inside its fold", () => {
  const h = streamHarness({ realThinking: true });
  h.emit("thinking", { text: "tool reasoning", rate: "~10 tok @ 5 tok/s" });
  h.emit("tool", { phase: "start", name: "read_file", call_id: "r" });
  h.emit("", "↳ speed · reasoning 20 tok @ 10 tok/s");
  h.emit("done");
  const refreshed = historyRateHarness(h.storage, "", "tool reasoning");
  assert.equal(refreshed.restoredThinking(), "thinking · ~20 tok @ 10 tok/s");
  assert.equal(refreshed.restoredRate(), "");
});

test("a recovered single output chunk caches its rate without rendering speed metadata and stops ticking at completion", () => {
  const h = replayHarness(), intervals = new Map();
  h.view.remove();
  h.context.setInterval = (fn, ms) => { intervals.set(1, { fn, ms }); return 1; };
  h.context.clearInterval = (id) => intervals.delete(id);
  const view = h.context.recoveredProgressView();
  view.delta("abcdefgh");
  assert.equal(rateNodes(view.box).length, 0);
  const tick = intervals.get(1);
  assert.equal(tick.ms, 1000);
  h.ageOutput(1000);
  tick.fn();
  assert.equal(rateNodes(view.box).length, 0);
  assert.equal(view.box.lastElementChild.textContent, "Responding… · 0:01");
  assert.doesNotMatch(view.box.lastElementChild.textContent, /tok/);
  view.finish();
  assert.equal(intervals.size, 0);
  assert.equal(h.context.storedRate("turn", "s", "abcdefgh"), "output ~2 tok @ 2.00 tok/s");
  h.ageOutput(1000);
  tick.fn();
  assert.equal(rateNodes(view.box).length, 0);
  assert.equal(h.context.storedRate("turn", "s", "abcdefgh"), "output ~2 tok @ 2.00 tok/s", "a queued clock tick changed completed throughput");
});

test("untyped legacy rate cache entries are ignored", () => {
  const h = streamHarness(), canonical = "answer\n\n[Runtime warning]\nold warning";
  const key = "turn|s|" + h.context.rateTextKey(canonical);
  h.storage.set("serve.rates", JSON.stringify({ [key]: "output 40 tok @ 20 tok/s" }));
  assert.equal(historyRateHarness(h.storage, canonical).restoredRate(), "");
});

test("an invalid cache container is replaced by newly recorded throughput", () => {
  for (const cache of ["true", "[]"]) {
    const h = streamHarness({ storage: new Map([["serve.rates", cache]]) });
    h.emit("delta", { delta: "answer" });
    h.emit("", "↳ speed · output 40 tok @ 20 tok/s");
    h.emit("done");
    assert.equal(historyRateHarness(h.storage, "answer").restoredRate(), "");
    assert.equal(h.context.storedRate("turn", "s", "answer"), "output 40 tok @ 20 tok/s");
  }
});

test("parallel tool completion and confirmation preserve the remaining active status", () => {
  const h = streamHarness();
  for (const id of ["a", "b"]) h.emit("tool", { id, name: "read_file", phase: "started", arguments: JSON.stringify({ file_path: id }) });
  h.emit("confirm_request", { id: "confirm", prompt: "approve?" });
  assert.match(h.pending(), /Waiting for confirmation/);
  h.emit("confirm_done", { id: "confirm" });
  h.emit("tool", { id: "b", name: "read_file", phase: "finished", output: "B" });
  assert.match(h.pending(), /Running read_file…/);
  h.emit("tool", { id: "b", name: "read_file", phase: "finished", output: "B" });
  assert.equal(h.titles().length, 2);
  h.emit("", "↳ speed · output 40 tok @ 20 tok/s");
  h.fail();
  assert.ok(h.titles().some((title) => title.includes("interrupted")));
  assert.ok(h.bodies().some((text) => text.includes("B")));
  assert.equal(h.mainRate(), "");
});

for (const recovered of [false, true]) {
  for (const phone of [false, true]) {
    test(`active subagent progress: ${recovered ? "recovered" : "live"} ${phone ? "phone" : "desktop"} opens details and summarizes the latest command`, () => {
      const h = recovered ? replayHarness({ phone }) : streamHarness({ phone });
      h.emit("tool", { id: "wait", name: "task_wait", phase: "started" });
      const header = "subagents · 1 active\n└─ worker · running 5s · task: inspect thinking rates\n";
      const command = "execute_command rg -n thinking app.html";
      h.emit("subagent_progress", structuredSubagents([structuredTask("worker", 5000, { progress: { phase: "working", latest_activity: command } })], header));
      const box = recovered ? h.view.box : h.box;
      const card = box.children.find((item) => item.summary?.textContent.startsWith("subagents"));
      const details = card.querySelector("details");
      assert.equal(details.open, true, "active child progress must be visible without opening task_wait");
      assert.ok(card.summary.textContent.includes(command), "the summary omitted the current command");
      const latest = "read_file Cargo.toml";
      h.emit("subagent_progress", structuredSubagents([structuredTask("worker", 5000, { progress: { phase: "working", latest_activity: latest } })], header));
      assert.equal(details.open, true);
      assert.ok(card.summary.textContent.includes(latest));
      assert.ok(!card.summary.textContent.includes(command));
      h.emit("subagent_progress", structuredSubagents([]));
      assert.equal(details.open, false, "completed subagents must leave a collapsed card");
      h.emit("subagent_progress", structuredSubagents([structuredTask("worker", 5000, { progress: { phase: "working", latest_activity: latest } })], header));
      assert.equal(details.open, true);
      if (recovered) h.view.finish();
      else h.emit("done");
      assert.equal(details.open, false, "turn completion must collapse the progress card");
    });
  }
}

for (const phone of [false, true]) {
  test(`reader collapse survives streaming subagent progress ${phone ? "phone" : "desktop"}`, () => {
    const h = streamHarness({ phone });
    const header = "subagents · 1 active\n└─ worker · running 5s · task: inspect\n";
    const active = (command) => structuredSubagents(
      [structuredTask("worker", 5000, { progress: { phase: "working", latest_activity: command } })], header);
    h.emit("subagent_progress", active("execute_command ls"));
    const card = h.box.children.find((item) => item.summary?.textContent.startsWith("subagents"));
    const details = card.querySelector("details");
    assert.equal(details.open, true, "a run opens the card once");
    details.open = false;
    h.emit("subagent_progress", active("read_file a"));
    assert.equal(details.open, false, "streaming progress must not re-open a card the reader collapsed");
    h.emit("subagent_progress", active("read_file b"));
    assert.equal(details.open, false);
  });
}

test("a subagent fold does not leak the turn rate as a separate bubble", () => {
  const h = streamHarness();
  h.emit("subagent_progress", "worker: running");
  h.emit("rate", { phase: "output", tokens: 40, elapsed_ms: 2000, approximate: false });
  assert.equal(rateNodes(h.box).length, 0, "a rate must not mount under a subagent fold");
  h.emit("delta", { delta: "Final answer" });
  assert.equal(rateNodes(h.box).length, 0, "the answer must not render speed metadata");
});

test("subagent snapshots stay distinct from logs and empty thinking markers", () => {
  const h = streamHarness();
  h.emit("thinking_start"); h.emit("thinking_done");
  const scheduled = h.timers.length;
  h.emit("subagent_progress", "worker: running");
  assert.ok(h.timers.length > scheduled, "subagent progress must schedule a paint");
  h.emit("subagent_progress", "worker: finished");
  assert.equal(h.titles().length, 1);
  assert.match(h.titles()[0], /subagents/);
  assert.equal(h.bodies()[0], "worker: finished");
});

test("subagent elapsed ticker advances explicit numeric fields and reanchors to server snapshots", () => {
  const h = streamHarness({ activityOnly: true });
  const snapshot = structuredSubagents([
    structuredTask("alpha", 59000, { description: "audit" }),
    structuredTask("beta", 119000, { description: "implement" }),
    structuredTask("gamma", 423000, { status: "completed", active: false, description: "running 5s", output: "exact output\n" }),
  ], "raw terminal text containing running 999s");
  h.progress(snapshot); const card = h.box.children[0]; h.step();
  let identities = structuredIdentityRows(h);
  assert.ok(identities.some((text) => text.includes("alpha") && text.includes("running 1m0s")));
  assert.ok(identities.some((text) => text.includes("beta") && text.includes("running 2m0s")));
  assert.ok(identities.some((text) => text.includes("gamma") && text.includes("done 7m3s")));
  assert.equal(h.bodies()[0], snapshot.text, "raw backend text is never rewritten by the clock");
  assert.equal(h.intervals.size, 1); assert.equal([...h.intervals.values()][0].delay, 1000);
  assert.equal(h.box.children[0], card); assert.equal(card.dataset.subagents, "true");
  h.step(5000);
  assert.ok(structuredIdentityRows(h).some((text) => text.includes("alpha") && text.includes("running 1m5s")));
  // A newer producer sample still reanchors the clock if the client estimate is ahead of it.
  h.progress(structuredSubagents([structuredTask("alpha", 62000)]));
  h.step(2000);
  assert.ok(structuredIdentityRows(h).some((text) => text.includes("alpha") && text.includes("running 1m4s")));
  h.newActivity().subagents(structuredSubagents([structuredTask("other", 42000)])); h.step();
  assert.equal(h.intervals.size, 1, "all activity cards share one interval");
  assert.ok(structuredIdentityRows(h).some((text) => text.includes("other") && text.includes("running 43s")));
});

test("subagent elapsed ticker uses stable task ids across row and progress updates", () => {
  const h = streamHarness({ activityOnly: true });
  h.progress(structuredSubagents([structuredTask("worker", 0), structuredTask("peer", 3000)]));
  h.step(4000);
  h.progress(structuredSubagents([structuredTask("worker", 4000, { progress: { phase: "working", latest_activity: "reading files" } })]));
  h.step(2000);
  assert.ok(structuredIdentityRows(h).some((text) => text.includes("worker") && text.includes("running 6s")));
  h.progress(structuredSubagents([structuredTask("worker", 6000, { progress: { phase: "working", latest_activity: "editing files" } })]));
  h.step(2000);
  assert.ok(structuredIdentityRows(h).some((text) => text.includes("worker") && text.includes("running 8s")));
  assert.ok(h.titles()[0].includes("editing files"));
  h.progress(structuredSubagents([])); assert.equal(h.intervals.size, 0);
  h.progress("worker: running"); h.step();
  assert.equal(h.bodies()[0], "worker: running", "legacy text does not invent an elapsed clock");
});

test("subagent elapsed ticker preserves terminal text and stops on explicit completion", () => {
  const h = streamHarness({ activityOnly: true });
  h.progress(structuredSubagents([structuredTask("worker", 3660000)])); h.step();
  assert.ok(structuredIdentityRows(h)[0].includes("running 1h1m1s"));
  const terminal = "worker: completed · 1h1m7s\n   ↳ final: running 42s\n";
  h.progress(structuredSubagents([structuredTask("worker", 3667000, { status: "completed", active: false, output: "raw output\n" })], terminal));
  const title = h.titles()[0]; const identities = structuredIdentityRows(h);
  assert.equal(h.intervals.size, 0); h.step(30000);
  assert.equal(h.bodies()[0], terminal); assert.equal(h.titles()[0], title);
  assert.deepEqual(structuredIdentityRows(h), identities);
  h.progress(structuredSubagents([structuredTask("new-worker", 9000)])); h.step(); h.finish("ended");
  const frozen = structuredIdentityRows(h);
  assert.equal(h.intervals.size, 0); h.step(3000); assert.deepEqual(structuredIdentityRows(h), frozen);
});

for (const scenario of [
  { name: "cancellation with legacy error", fields: { status: "cancelled", error: "Parent stopped this task" }, reason: "Parent stopped this task" },
  { name: "cancellation prefers cancel_reason", fields: { status: "cancelled", cancel_reason: "Parent superseded this task", error: "Legacy reason" }, reason: "Parent superseded this task" },
  { name: "cancellation with cancel_reason only", fields: { status: "cancelled", cancel_reason: "No longer needed" }, reason: "No longer needed" },
  { name: "cancellation accepts canceled spelling", fields: { status: "canceled", error: "Parent stopped this task" }, reason: "Parent stopped this task" },
  ...["failed", "error", "timeout"].flatMap((status) => [
    { name: "failure reason for " + status, fields: { status, error: "Worker execution failed" }, failure: true, reason: "Worker execution failed" },
    { name: "failure state for " + status + " without error text", fields: { status }, failure: true },
  ]),
]) {
  test(`task report ${scenario.name} in live task cards`, () => {
    const task = structuredTask("terminal_task", 12000, { active: false, progress: null, ...scenario.fields });
    const report = { ...structuredSubagents([task]).task_report, operation: "task_wait", snapshot: false };
    for (const phone of [false, true]) {
      const h = streamHarness({ phone });
      h.emit("tool", { id: "wait", name: "task_wait", phase: "finished", ok: true, output: "raw task result\n", task_report: report });
      assertTerminalTaskCards(h.box, task, scenario.failure === true, scenario.reason);
    }
  });

  test(`task report ${scenario.name} in canonical task cards`, async () => {
    const task = structuredTask("terminal_task", 12000, { active: false, progress: null, ...scenario.fields });
    const report = { ...structuredSubagents([task]).task_report, operation: "task_wait", snapshot: false };
    const messages = [
      { role: "assistant", content: "", tool_calls: [{ id: "wait", function: { name: "task_wait", arguments: "{}" } }] },
      { role: "tool", tool_call_id: "wait", content: "raw task result\n", task_report: report },
    ];
    for (const phone of [false, true]) {
      const h = retainedHistoryHarness(messages, { phone });
      await h.c.loadHistory();
      assertTerminalTaskCards(h.root, task, scenario.failure === true, scenario.reason);
    }
  });
}

test("subagent elapsed ticker pauses while hidden or detached and resumes one interval", () => {
  const h = streamHarness({ activityOnly: true });
  h.progress(structuredSubagents([structuredTask("worker", 42000)])); h.step(); h.visible(false);
  assert.equal(h.intervals.size, 0); h.step(5000);
  assert.ok(structuredIdentityRows(h)[0].includes("running 43s")); h.visible(true);
  assert.ok(structuredIdentityRows(h)[0].includes("running 48s")); h.visible(true); assert.equal(h.intervals.size, 1);
  h.fire("pagehide"); assert.equal(h.intervals.size, 0); h.step(3000);
  assert.ok(structuredIdentityRows(h)[0].includes("running 48s")); h.fire("pageshow");
  assert.ok(structuredIdentityRows(h)[0].includes("running 51s")); h.detach(); assert.equal(h.intervals.size, 0); h.step(4000);
  assert.ok(structuredIdentityRows(h)[0].includes("running 51s")); h.attach();
  assert.ok(structuredIdentityRows(h)[0].includes("running 55s")); assert.equal(h.intervals.size, 1);
  h.remove(h.box.children[0]); assert.equal(h.intervals.size, 0); assert.deepEqual(h.bodies(), []);
});

test("subagent clock and reattachment paints preserve transcript following", () => {
  const h = streamHarness({ activityOnly: true }), c = h.context, follows = [];
  h.progress(structuredSubagents([structuredTask("worker", 42000)]));
  c.shouldFollowOutput = () => true;
  c.followOutput = (follow, root) => follows.push([follow, root]);
  h.step();
  assert.deepEqual(follows, [[true, h.box]], "a clock repaint follows an already-following transcript");
  h.detach();
  h.attach();
  assert.equal(follows.length, 2, "reattaching a running card repaints through the same follow path");
  assert.deepEqual(follows[1], [true, h.box]);
  c.shouldFollowOutput = () => false;
  h.step();
  assert.equal(follows.length, 2, "clock paints never pull an intentional reader back down");
});

test("subagent resume repaints elapsed state before reconciling transcript follow", () => {
  const h = streamHarness({ activityOnly: true });
  const observed = [];
  h.context.reconcileTranscriptFollow = () => observed.push(structuredIdentityRows(h)[0]);
  h.progress(structuredSubagents([structuredTask("worker", 42000)]));
  h.step();
  h.visible(false);
  h.step(5000);
  assert.deepEqual(observed, [], "hidden resumes do not request a scroll");
  h.visible(true);
  assert.equal(observed.length, 1);
  assert.match(observed[0], /running 48s/, "follow sees the repainted clock, not the hidden snapshot");
  h.fire("pageshow");
  assert.equal(observed.length, 2, "pageshow also reconciles after the clock repaint");
});

test("subagent elapsed ticker ignores wall-clock changes and catches up on visibility", () => {
  const h = streamHarness({ activityOnly: true, clockStart: 0 });
  const status = () => h.box.querySelectorAll(".task-status")[0].textContent;
  h.progress(structuredSubagents([structuredTask("worker", 59000)]));
  h.step(3000);
  assert.equal(status(), "running 1m2s");
  h.visible(false);
  h.shiftWallClock(-60000);
  h.step(10000);
  h.visible(true);
  assert.equal(status(), "running 1m12s");
  assert.match(h.titles()[0], /snapshot 13s old/);
  h.shiftWallClock(3600000);
  h.step();
  assert.equal(status(), "running 1m13s");
});

test("a final replace supersedes provisional streaming text", () => {
  const h = streamHarness();
  h.emit("answer_pending");
  h.emit("delta", { delta: "provisional" });
  h.emit("replace", { text: "authoritative" });
  assert.equal(h.reply(), "authoritative");
});

test("replayed final text replaces provisional deltas", () => {
  const h = replayHarness();
  h.emit("delta", { delta: "provisional" });
  h.emit("replace", { text: "authoritative" });
  assert.equal(h.reply(), "authoritative");
  assert.equal(h.status(), "Responding… · 0:00");
  h.emit("replace", { text: "" });
  assert.equal(h.reply(), "");
  assert.equal(h.status(), "Processing… · 0:00");
});

// Browser timing for the replay answer paint: it waits on a clock that only
// advances when the test fires it, and each markdown render is recorded with
// its `previews` argument.
function deferredReplayPaintHarness() {
  const h = replayHarness({ deferReplayPaint: true }), c = h.context, timers = new Map(), renders = [];
  let timerId = 0;
  const render = c.renderMarkdown;
  c.renderMarkdown = (text, previews) => { renders.push(previews); return render(text, previews); };
  c.setTimeout = (fn, ms) => { const id = ++timerId; timers.set(id, { fn, ms }); return id; };
  c.clearTimeout = (id) => timers.delete(id);
  return { ...h, timers, renders };
}

test("replay coalesces a delta burst into one paint and finish flushes the pending paint once", () => {
  const h = deferredReplayPaintHarness(), bubble = h.view.box.children[0];
  for (const text of ["first ", "second ", "third"]) h.emit("delta", { delta: text });
  assert.deepEqual([...h.timers.values()].map((timer) => timer.ms), [50], "a delta burst arms one paint at the throttle delay");
  assert.deepEqual(h.renders, [], "no delta paints before the timer fires");
  assert.equal(h.status(), "Responding… · 0:00", "state still updates per event");
  const [[id, timer]] = [...h.timers];
  h.timers.delete(id); timer.fn();
  assert.deepEqual(h.renders, [false], "the burst paints once");
  assert.equal(h.reply(), "first second third");
  // The last delta and done arrive in one chunk, so their paint is pending.
  h.emit("delta", { delta: "fourth" });
  assert.equal(h.timers.size, 1);
  h.view.finish();
  assert.equal(h.timers.size, 0, "finish settles the pending paint");
  assert.deepEqual(h.renders, [false, false, undefined], "finish flushes the pending paint once, then renders the final body");
  assert.equal(bubble.hidden, false, "the flushed paint leaves the final bubble visible");
  assert.equal(bubble.innerHTML, "first second thirdfourth");
});

test("replay remove cancels a pending paint without repainting", () => {
  const h = deferredReplayPaintHarness();
  h.emit("delta", { delta: "draft" });
  assert.equal(h.timers.size, 1);
  h.view.remove();
  assert.equal(h.timers.size, 0, "remove settles the pending paint");
  assert.deepEqual(h.renders, [], "a removed view paints nothing");
});

function visibleAssistantAnswers(root) {
  return [...root.querySelectorAll(".msg.asst.md")].filter((node) => !node.hidden && node.textContent);
}

for (const phone of [false, true]) {
  test(`replay answer ownership: committed tool narration belongs to canonical history (phone=${phone})`, async () => {
    const text = "I will implement the two recommended changes";
    const call = { id: "call_narration", function: { name: "exec", arguments: "{}" } };
    const messages = [
      { role: "assistant", message_id: 51, content: text, tool_calls: [call] },
      { role: "tool", message_id: 52, content: "done", tool_call_id: call.id },
    ];
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    await c.loadHistory();
    const pending = c.attachEvents();
    await h.settle();
    await h.frame("event: tool\ndata: " + JSON.stringify({ id: call.id, name: "exec", phase: "started" }) + "\n\n"
      + "event: tool\ndata: " + JSON.stringify({ id: call.id, phase: "finished", output: "done", ok: true }) + "\n\n"
      + "event: replace\ndata: " + JSON.stringify({ text }) + "\n\n");
    assert.equal(visibleAssistantAnswers(h.root).length, 1, "history and replay must share the assistant owner");
    assert.equal(c.recoveredView.box.querySelectorAll(".md").filter((node) => !node.hidden).length, 0);
    assert.equal(h.root.querySelectorAll("details").length, 1, "canonical tool card must remain singular");
    await h.frame("event: replace\ndata: " + JSON.stringify({ text }) + "\n\n");
    assert.equal(visibleAssistantAnswers(h.root).length, 1, "repeated commits retain their owner");
    await h.frame("event: answer_pending\ndata: \n\n"
      + "event: replace\ndata: " + JSON.stringify({ text }) + "\n\n");
    assert.equal(visibleAssistantAnswers(h.root).length, 2, "a round without thinking may repeat the same text");
    await h.frame("event: thinking_start\ndata: \n\n"
      + "event: replace\ndata: " + JSON.stringify({ text }) + "\n\n");
    assert.equal(visibleAssistantAnswers(h.root).length, 3, "thinking also releases the previous tool owner");
    await h.frame("event: done\ndata: \n\n");
    await pending;
    assert.equal(c.recoveredView, null);
    assert.equal(h.root.querySelectorAll(".recovered").length, 0);
    assert.equal(visibleAssistantAnswers(h.root).length, 1);
  });

  test(`replay answer ownership: message IDs work without timestamps or text comparison (phone=${phone})`, async () => {
    const messages = [{ role: "assistant", message_id: 61, content: "canonical body" }];
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    await c.loadHistory();
    const pending = c.attachEvents();
    await h.settle();
    await h.frame("event: replace\ndata: " + JSON.stringify({ text: "projected body", message_id: 61 }) + "\n\n");
    assert.equal(visibleAssistantAnswers(h.root).length, 1, "body projections must not break identity ownership");
    await h.frame("event: delta\ndata: " + JSON.stringify({ delta: "canonical body", message_id: 62 }) + "\n\n");
    assert.equal(visibleAssistantAnswers(h.root).length, 2, "a new message ID releases the provisional bubble");
    assert.equal(visibleAssistantAnswers(h.root).at(-1).textContent, "canonical body", "another message must not inherit prior prose");
    await h.frame("event: replace\ndata: " + JSON.stringify({ text: "canonical body", message_id: 62 }) + "\n\n");
    assert.equal(visibleAssistantAnswers(h.root).length, 2, "equal text with another message ID is a new answer");
    await h.frame("event: replace\ndata: " + JSON.stringify({ text: "canonical body", message_id: 62 }) + "\n\n");
    assert.equal(visibleAssistantAnswers(h.root).length, 2, "consecutive replaces share one replay bubble");
    await h.frame("event: done\ndata: \n\n");
    await pending;
  });

  test(`replay answer ownership: canonical history takes over an already visible commit (phone=${phone})`, async () => {
    const messages = [], text = "current partial answer";
    const call = { id: "call_late", function: { name: "exec", arguments: "{}" } };
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    await c.loadHistory();
    const pending = c.attachEvents();
    await h.settle();
    await h.frame("event: tool\ndata: " + JSON.stringify({ id: call.id, name: "exec", phase: "finished", output: "done", ok: true }) + "\n\n"
      + "event: replace\ndata: " + JSON.stringify({ text }) + "\n\n");
    assert.equal(visibleAssistantAnswers(h.root).length, 1, "an unpersisted commit must remain visible");
    messages.push({ role: "assistant", message_id: 71, content: text, tool_calls: [call] },
      { role: "tool", message_id: 72, content: "done", tool_call_id: call.id });
    await c.loadHistory();
    assert.equal(visibleAssistantAnswers(h.root).length, 1, "history refresh must retire the replay answer immediately");
    assert.equal(c.recoveredView.box.querySelectorAll(".md").filter((node) => !node.hidden).length, 0);
    await h.frame("event: done\ndata: \n\n");
    await pending;
  });

  test(`replay answer ownership: a persisted final answer retires the replay copy before done (phone=${phone})`, async () => {
    const text = "persisted final answer";
    const messages = [
      { role: "user", message_id: 70, content: "question" },
      { role: "assistant", message_id: 71, content: text },
    ];
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    await c.loadHistory();
    const pending = c.attachEvents();
    await h.settle();
    await h.frame("event: answer_pending\ndata: {}\n\n"
      + "event: replace\ndata: " + JSON.stringify({ text }) + "\n\n");
    assert.equal(visibleAssistantAnswers(h.root).length, 1,
      "canonical history must retire a replay answer that has no message or tool-call identity");
    assert.equal(c.recoveredView.box.querySelectorAll(".md").filter((node) => !node.hidden).length, 0);
    await h.frame("event: done\ndata: \n\n");
    await pending;
  });
}

test("EOF without the done event follows server history instead of declaring completion", async () => {
  const h = originatingPostHarness(true);
  await h.start();
  await h.accept();
  await h.finish(() => h.reader.eof());
  assert.equal(h.c.executionState().recovering, true);
  assert.equal(h.c.executionState().ended, false);
  assert.equal(h.c.executionState().attached, true);
  assert.equal(h.liveBox().parentNode, null, "reattachment replaces the old view");
  assert.equal(h.requests.filter(({ method }) => method === "POST").length, 1);
  await h.dispose();
});

test("a finished event stream is not re-attached on every poll, but a new turn is", async () => {
  let attachCalls = 0;
  const context = vm.createContext({
    sessionId: "s", confirmBusy: false, runEpoch: 0, confirmPollSeq: 0,
    eventActive: false, eventSession: "", eventFailures: 0,
    turnRunning: false, turnRunningAt: 0, turns: new Map(), staleSession: "",
    turnRunningPid: 0, endedTurnPid: 0,
    remoteTurnPid: "", remoteTurnAt: 0, REMOTE_RUNNING_TTL_MS: 30000,
    AbortController, setTimeout, clearTimeout,
    confirmShown: null, eventStreamEnded: false, NATIVE_PREFIX: "@@",
    api: async () => ({ json: async () => ({ running: true, turn: 1, pending: null }) }),
    armHistoryFollow() {}, ensureConfirmPoll() {}, stopConfirmPoll() {},
    attachEvents() { attachCalls++; },
    syncStopButton() {}, refreshSideNotes() {}, showConfirm() {}, hideConfirm() {}, handleNativeRequest() {},
  });
  const start = script.indexOf("async function pollConfirm()");
  const end = script.indexOf("function isTurnRunning()", start);
  assert.ok(start > 0 && end > start);
  vm.runInContext(script.slice(script.indexOf("// BEGIN execution model"), script.indexOf("// END execution model")), context);
  loadNetworkReadHelpers(context);
  vm.runInContext(script.slice(start, end), context);
  // The server reports a running turn: the page attaches to the event stream.
  await vm.runInContext("pollConfirm()", context);
  assert.equal(attachCalls, 1);
  // The stream closed with the server's terminal marker, so the turn it
  // belonged to is over. Polling again must not re-attach: that would rebuild
  // the progress view and re-render the transcript on every poll.
  vm.runInContext("eventStreamEnded = true; endedTurnPid = turnRunningPid", context);
  await vm.runInContext("pollConfirm()", context);
  assert.equal(attachCalls, 1);
  // A different child pid proves a new turn even before an idle poll.
  context.api = async () => ({ json: async () => ({ running: true, turn: 2, pending: null }) });
  await vm.runInContext("pollConfirm()", context);
  assert.equal(attachCalls, 2);
});

test("the terminal marker ends the reattach loop instead of rescheduling it", () => {
  const start = script.indexOf('if (block.kind === "done") {');
  const end = script.indexOf('if (block.kind === "error") {', start);
  const terminal = script.slice(start, end);
  assert.match(terminal, /source = JSON.parse\(block.payload\)/);
  assert.match(terminal, /view\.finish\("ended", source\);\s+endedTurnPid = turnRunningPid;\s+finished = true; eventStreamEnded = true; eventFailures = 0; confirmPollSeq\+\+;\s+stopStaleFollow\(\);\s+break;\s+\}/);
  assert.doesNotMatch(terminal, /attachEvents\(/);
  assert.match(script, /if \(!eventStreamEnded\) void attachEvents\((?:\{ replaceOverdue: true \})?\);/);
});

test("a terminal replay leaves no running view or retry timers", async () => {
  const h = attachmentHarness(), elements = runningComposer(h.c);
  h.c.staleSession = "s";
  const pending = h.c.attachEvents();
  await h.settle();
  await h.frame('event: done\ndata: {}\n\n');
  await pending;
  assert.equal(h.c.eventStreamEnded, true);
  assert.equal(h.c.eventActive, false);
  assert.equal(h.c.recoveredView, null);
  assert.equal(h.c.staleSession, "");
  assert.equal(h.c.isTurnRunning(), false);
  assert.equal(elements.send.title, "send");
  assert.equal(h.timers.size, 0);
  assert.equal(h.loads(), 1);
});

for (const phone of [false, true]) {
  test(`confirmed live failure clears structured task activity and composer busy state (phone=${phone})`, () => {
    const h = streamHarness({ phone, phaseClock: true }), c = h.context;
    Object.assign(c, { eventActive: false, eventSession: "", staleSession: "s", turnRunning: true,
      turnRunningAt: c.Date.now(), RUNNING_SAMPLE_TTL_MS: 60000 });
    c.document.querySelectorAll = () => h.box.children.filter((card) =>
      card.dataset.taskStates || card.dataset.taskBusy || card.dataset.taskReset);
    const elements = runningComposer(c);
    elements.composer.setAttribute = (name, value) => { elements.composer[name] = value; };
    const active = structuredTask("task_failure", 5000);
    h.emit("tool", { id: "spawn", name: "task_spawn", phase: "finished", output: "raw spawn\n",
      task_report: { ...structuredSubagents([active]).task_report, operation: "task_spawn", snapshot: false } });
    h.emit("subagent_progress", structuredSubagents([active], "raw backend says completed, but active is true\n"));
    const card = h.box.children.find((node) => node.dataset.subagents === "true");
    assert.equal(card.dataset.taskBusy, "true");
    assert.throws(() => h.emit("error", { error: "confirmed turn failure" }), /confirmed turn failure/);
    h.fail();
    c.turns.clear();
    c.syncStopButton();
    assert.equal(c.isTurnRunning(), false);
    assert.equal(elements.send.title, "send");
    assert.equal(elements.composer["aria-busy"], "false");
    assert.notEqual(card.dataset.taskBusy, "true", "a terminal interruption must clear active task metadata");
    assert.ok(JSON.parse(card.dataset.taskStates || "[]").every(([, active]) => active !== true));
    assert.equal(c.eventStreamEnded, true);
    assert.equal(c.eventStreamFailed, true);
    assert.equal(h.bodies().find((text) => text.startsWith("raw backend")), "raw backend says completed, but active is true\n");
    assert.equal(executionRecords(h.box).find((node) => node.summary?.textContent.includes("task_spawn")).body.textContent, "raw spawn\n");
  });

  test(`confirmed replay error overrides active canonical task state after history refresh (phone=${phone})`, async () => {
    const report = structuredSubagents([structuredTask("task_replay_failure", 5000)]).task_report;
    const h = retainedHistoryHarness([{ role: "tool", content: "canonical active task", task_report: report }], { phone }), c = h.c;
    const elements = runningComposer(c);
    elements.composer.setAttribute = (name, value) => { elements.composer[name] = value; };
    c.addMsg = (role, text, cls) => {
      const row = c.document.createElement("div");
      row.className = "msg " + cls; row.textContent = text;
      return h.root.appendChild(row);
    };
    await c.loadHistory();
    assert.equal(c.displayedExecutionState().taskBusy, true, "the real canonical producer is mounted before replay");
    c.staleSession = "s";
    const pending = c.attachEvents();
    await h.settle();
    await h.frame("event: subagent_progress\ndata: " + JSON.stringify(structuredSubagents([structuredTask("task_replay_failure", 5000)]))
      + '\n\nevent: error\ndata: {"error":"confirmed interruption"}\n\nevent: done\ndata: {}\n\n');
    await pending;
    assert.equal(c.eventStreamFailed, true);
    assert.equal(c.eventStreamEnded, true);
    assert.equal(c.eventActive, false);
    assert.equal(c.staleSession, "");
    assert.equal(c.isTurnRunning(), false, "confirmed failure must take precedence over a stale canonical active report");
    assert.equal(c.displayedExecutionState().taskBusy, true, "the unchanged canonical task remains mounted after replay exits");
    assert.equal(elements.send.title, "send");
    assert.equal(elements.composer["aria-busy"], "false");
    assert.equal(h.timers.size, 0);
    assert.equal(h.historyCalls.length, 2);
    c.abortEvents();
    assert.equal(c.eventStreamFailed, false, "a new attachment/session lifecycle must clear the old failure marker");
  });
}

test("a parked active task keeps the composer stopped after output complete", () => {
  const h = attachmentHarness(), c = h.c, elements = runningComposer(c);
  Object.assign(c, {
    sessionId: "s", turns: new Map(), eventStreamEnded: true,
    eventActive: false, eventSession: "", staleSession: "",
    turnRunning: false, turnRunningAt: 0,
  });
  const box = c.document.createElement("div");
  c.$("msgs").appendChild(box);
  const activity = c.createLiveActivity(box, null);
  activity.subagents({ task_report: { ...structuredSubagents([structuredTask("task_demo", 5000)]).task_report, snapshot: false } });
  const progress = box.children.find((node) => node.dataset.subagents === "true");
  c.syncStopButton();
  assert.equal(elements.send.textContent, "⏹");
  assert.equal(elements.send.title, "stop this turn");

  const [sourceToken, mounted] = [...c.displayedExecutionState().sources][0];
  c.removeDisplayedNode(box);
  assert.equal(c.displayedExecutionState().sources.size, 0);
  c.$("msgs").appendChild(box);
  c.restoreDisplayedSources(box);
  const restored = c.displayedExecutionState().sources.get(sourceToken);
  assert.notEqual(restored.mountToken, mounted.mountToken, "reattaching the same producer owns a new mount");
  c.unmountDisplayedSource(sourceToken, mounted.mountToken);
  assert.equal(c.displayedExecutionState().taskBusy, true, "an old unmount cannot erase the restored task observation");

  activity.finish("ended", true);
  c.syncStopButton();
  assert.equal(c.isTurnRunning(), false, "a final answer after the task must clear stale running metadata");
  assert.equal(progress.dataset.executionSettled, "true");
  assert.equal(elements.send.textContent, "➤");
  assert.equal(elements.send.title, "send");

  activity.subagents({ task_report: { ...structuredSubagents([structuredTask("task_demo", 5000,
    { status: "completed", active: false })]).task_report, snapshot: false } });
  c.syncStopButton();
  assert.equal(progress.dataset.executionSettled, "false", "a later report clears the answer's display override");
  assert.equal(progress.dataset.taskBusy, "false");
  assert.equal(elements.send.textContent, "➤");
  assert.equal(elements.send.title, "send");
});

test("a confirmed failure stays authoritative through an idle poll and resets for the next remote turn", async () => {
  const h = attachmentHarness(), c = h.c;
  c.updateExecutionModel({ kind: "history", summaries: [
    { taskStates: [["old_task", true]], busy: true, resetTasks: false },
  ] });
  const elements = runningComposer(c);
  Object.assign(c, { confirmBusy: false, confirmShown: null, armHistoryFollow() {},
    api: async () => ({ json: async () => ({ running: false, pending: null }) }),
  });
  vm.runInContext(script.slice(script.indexOf("async function pollConfirm()"), script.indexOf("function isTurnRunning()")), c);
  const pending = c.attachEvents();
  await h.settle();
  await h.frame('event: error\ndata: {"error":"confirmed failure"}\n\nevent: done\ndata: {}\n\n');
  await pending;
  await c.pollConfirm();
  assert.equal(c.eventStreamEnded, false, "an idle poll permits the next remote turn to attach");
  assert.equal(c.eventStreamFailed, true, "idle history may still contain a superseded active task report");
  assert.equal(elements.send.title, "send");
  c.api = async () => ({ json: async () => ({ running: true, pending: null }) });
  await c.pollConfirm();
  await h.settle();
  assert.equal(c.eventStreamFailed, false);
  assert.equal(h.requests.length, 2);
  assert.equal(elements.send.title, "stop this turn");
  c.abortEvents();
  await h.settle();
});

test("retained canonical task history moves merged details when a later wait is appended", async () => {
  const spawned = structuredTask("task_retained", 5000);
  const spawnReport = { ...structuredSubagents([spawned]).task_report, operation: "task_spawn", snapshot: false };
  const messages = [
    { role: "assistant", content: "", tool_calls: [{ id: "spawn", function: { name: "task_spawn", arguments: "{}" } }] },
    { role: "tool", tool_call_id: "spawn", content: "raw spawn\n", task_report: spawnReport },
  ];
  const h = retainedHistoryHarness(messages);
  await h.c.loadHistory();
  assert.equal(h.root.querySelectorAll(".task-output").filter((panel) => panel.parentNode.classList.contains("msg")).length, 2);
  const done = { ...spawned, status: "completed", active: false, output: "  delivered exact bytes\n" };
  messages.push(
    { role: "assistant", content: "", tool_calls: [{ id: "wait", function: { name: "task_wait", arguments: "{}" } }] },
    { role: "tool", tool_call_id: "wait", content: "raw wait\n", task_report: { ...spawnReport, operation: "task_wait", tasks: [done] } },
  );
  await h.c.loadHistory();
  const cards = h.root.querySelectorAll(".task-output").filter((panel) => panel.parentNode.dataset.subagents === "true");
  assert.equal(cards.length, 1);
  assert.equal(h.root.children.length, 2, "task display must retain one root child per canonical display row");
  assert.equal(h.root.children[0].children.filter((child) => child.dataset.subagents === "true").length, 0);
  const waitRow = h.root.children[1];
  const waitFold = executionRecords(h.root).find((card) => card.body.textContent === "raw wait\n");
  const subagents = executionRecords(waitRow).find((card) => card.dataset.subagents === "true");
  assert.equal(waitFold.body.textContent, "raw wait\n");
  const execution = waitFold.parentNode.parentNode.parentNode;
  assert.equal(execution.querySelector("summary").textContent, "Completed execution · 2");
  assert.equal(execution.parentNode.nextElementSibling, waitRow);
  assert.equal(waitRow.children[0], subagents, "the shared card follows the completed run across canonical wrappers");
  assert.equal(subagents.dataset.subagents, "true");
  assert.equal(subagents.querySelectorAll(".task-output-body")[0].textContent, done.output);
  assert.equal(h.root.children[0].dataset.canonicalIndex, "1");
  assert.equal(waitRow.dataset.canonicalIndex, "3");
});

test("active replay remains stopped after assistant-ending history and an expired running sample", async () => {
  const h = retainedHistoryHarness([{ role: "assistant", content: "[Request failed this round; please retry or rephrase]" }]);
  const c = h.c, elements = runningComposer(c);
  c.document.addEventListener = () => {};
  vm.runInContext(script.slice(script.indexOf("function histEndsTurn("), script.indexOf("// The prompt rail outlives individual transcript nodes:")), c);
  const pending = c.attachEvents();
  await h.settle();
  await h.frame('event: subagent_progress\ndata: worker: running\n\n');
  c.turnRunningAt = c.Date.now() - c.RUNNING_SAMPLE_TTL_MS - 1;
  await c.loadHistory();
  assert.equal(c.staleDone, true, "history still records its assistant-ending snapshot");
  assert.equal(c.eventActive, true);
  assert.equal(c.isTurnRunning(), true);
  assert.equal(elements.send.textContent, "⏹");
  assert.equal(elements.send.title, "stop this turn");
  assert.equal(elements.turnstatus.hidden, true, "attached replay needs no disconnected status");
  c.eventSession = "other"; c.staleSession = "";
  c.syncStopButton();
  assert.equal(elements.send.title, "send", "another session's replay must not block this composer");
  c.eventSession = "s";
  await h.frame('event: done\ndata: {}\n\n');
  await pending;
  assert.equal(elements.send.title, "send");
});

test("terminal replay ignores child reap lag until an idle poll acknowledges completion", async () => {
  const h = attachmentHarness(), c = h.c, elements = runningComposer(c);
  Object.assign(c, { confirmBusy: false, confirmShown: null, armHistoryFollow() {},
    api: async () => ({ json: async () => ({ running: true, pending: null }) }),
  });
  vm.runInContext(script.slice(script.indexOf("async function pollConfirm()"), script.indexOf("function isTurnRunning()")), c);
  const pending = c.attachEvents();
  await h.settle();
  await h.frame('event: done\ndata: {}\n\n');
  await pending;
  c.turnRunning = false; // Live-feed completion also clears the previous sample.
  await c.pollConfirm();
  assert.equal(c.turnRunning, true, "the child can still be registered after output completion");
  assert.equal(c.eventStreamEnded, true);
  assert.equal(elements.send.title, "send");
  assert.equal(h.requests.length, 1, "reap lag must not restart the finished replay");
  c.api = async () => ({ json: async () => ({ running: false, pending: null }) });
  await c.pollConfirm();
  assert.equal(c.eventStreamEnded, false);
  c.api = async () => ({ json: async () => ({ running: true, pending: null }) });
  await c.pollConfirm();
  await h.settle();
  assert.equal(h.requests.length, 2);
  assert.equal(elements.send.title, "stop this turn");
  await h.frame('event: done\ndata: {}\n\n');
  await h.settle();
});

test("a different child pid after a terminal event shows the stop button", async () => {
  const h = attachmentHarness(), c = h.c, elements = runningComposer(c);
  Object.assign(c, { confirmBusy: false, confirmShown: null, armHistoryFollow() {},
    api: async () => ({ json: async () => ({ running: true, turn: 1, pending: null }) }),
  });
  vm.runInContext(script.slice(script.indexOf("async function pollConfirm()"), script.indexOf("function isTurnRunning()")), c);
  const pending = c.attachEvents();
  await h.settle();
  c.turnRunningPid = 1;
  await h.frame('event: done\ndata: {}\n\n');
  await pending;
  assert.equal(c.endedTurnPid, 1, "the terminal event records the child it ended in");
  assert.equal(elements.send.title, "send");
  await c.pollConfirm();
  assert.equal(c.eventStreamEnded, true, "the same child is only reap lag");
  assert.equal(elements.send.title, "send");
  c.api = async () => ({ json: async () => ({ running: true, turn: 2, pending: null }) });
  await c.pollConfirm();
  await h.settle();
  assert.equal(c.eventStreamEnded, false, "a different child starts a new turn");
  assert.equal(elements.send.title, "stop this turn");
});

function loadHistoryReader(c) {
  const from = script.indexOf("// BEGIN history retry");
  vm.runInContext(script.slice(from, script.indexOf("const HISTORY_RETRY_DELAYS_MS", from)), c);
}

function loadStaleReload(c) {
  if (typeof c.readHistorySnapshot !== "function") loadHistoryReader(c);
  vm.runInContext(script.slice(script.indexOf("async function reloadStale()"), script.indexOf("// A restart can end a turn")), c);
}

for (const paged of [false, true]) test(`stale poll keeps the original desktop prompt (${paged ? "older history loaded" : "202 rows"})`, async () => {
  const messages = [{ role: "user", content: "Original question", message_id: 1 }];
  for (let i = 1; i < (paged ? 820 : 202); i++) {
    messages.push({ role: "tool", content: "step " + i, message_id: i + 1 });
  }
  const h = retainedHistoryHarness(messages, { phone: false }), c = h.c, responses = [];
  Object.assign(c, {
    staleSession: "s", staleBusy: false, STALE_FOLLOW_TRIES: 300,
    pollConfirm: async () => true,
    async api(url) {
      const limit = Number(new URL(url, "https://server").searchParams.get("limit"));
      const rows = messages.slice(-limit);
      responses.push(rows.length);
      return { headers: { get: () => String(messages.length) }, json: async () => rows };
    },
  });
  vm.runInContext(script.slice(script.indexOf("function histKey("), script.indexOf("// The prompt rail outlives individual transcript nodes:")), c);
  vm.runInContext(script.slice(script.indexOf("async function loadOlderHistory()"), script.indexOf("// Minimal DOM harnesses mount the transcript")), c);
  loadStaleReload(c);
  await c.loadHistory();
  if (paged) {
    assert.equal(h.root.querySelector(".msg.user"), null, "the initial window excludes row 0");
    await c.loadOlderHistory();
  }
  const prompt = h.root.querySelector(".msg.user");
  assert.equal(prompt?.textContent, "Original question");
  const keys = [...c.historyKeys];
  assert.equal(keys.length, messages.length);

  await c.reloadStale();
  assert.equal(responses.at(-1), 41, "the first stale snapshot only carries the newest delta");
  assert.equal(h.root.querySelector(".msg.user"), prompt, "a shorter poll must keep the mounted prompt");
  assert.deepEqual([...c.historyKeys], keys);

  // The paged case also covers a burst that leaves no overlap in the probe.
  if (paged) for (let i = 0; i < 201; i++) {
    messages.push({ role: "tool", content: "new step " + i, message_id: messages.length + 1 });
  }
  messages.push({ role: "assistant", content: "Final answer", message_id: messages.length + 1 });
  const before = responses.length;
  await c.reloadStale();
  assert.deepEqual(responses.slice(before), paged ? [41, 403] : [41]);
  assert.equal(h.root.querySelector(".msg.user"), prompt);
  assert.deepEqual([...c.historyKeys.slice(0, keys.length)], keys);
  assert.equal(c.historyKeys.length, messages.length);
  assert.equal(c.lastMsgCount, messages.length);
  assert.equal(h.root.querySelector(".msg.asst.md")?.textContent, "Final answer");
});

for (const running of [true, null, false]) test(`assistant-ending stale history resolves only on an idle server poll (running=${running})`, async () => {
  const h = attachmentHarness(), c = h.c, elements = runningComposer(c);
  Object.assign(c, {
    staleSession: "s", staleDone: true, staleBusy: false, staleKey: "same",
    STALE_FOLLOW_TRIES: 300, historyLoadSeq: 0, historyLoadStates: new Map(),
    turnRunning: false, pollConfirm: async () => running, histKey: () => "same",
    api: async () => ({ headers: { get: () => "1" }, json: async () => [{ role: "assistant", content: "early answer" }] }),
  });
  c.document.visibilityState = "visible";
  loadStaleReload(c);
  await c.reloadStale();
  c.syncStopButton();
  assert.equal(c.staleSession, running === false ? "" : "s");
  assert.equal(elements.send.title, running === false ? "send" : "stop this turn");
});

test("a finished remote turn keeps following history for its final body", async () => {
  const h = attachmentHarness(), c = h.c, elements = runningComposer(c);
  Object.assign(c, {
    staleSession: "s", staleDone: false, staleBusy: false, staleKey: "same",
    STALE_FOLLOW_TRIES: 300, STALE_IDLE_TRIES: 1, staleIdleTries: 0,
    historyLoadSeq: 0, historyLoadStates: new Map(), turnRunning: false,
    note: () => {}, checkInterruptedTurn: () => {},
    pollConfirm: async () => false, histKey: () => "same",
    api: async () => ({ headers: { get: () => "1" }, json: async () => [{ role: "user", content: "question" }] }),
  });
  c.document.visibilityState = "visible";
  loadStaleReload(c);
  await c.reloadStale();
  assert.equal(c.staleSession, "s", "an idle sample must not end history follow before the final row lands");
  assert.equal(c.staleIdleTries, 1);
  await c.reloadStale();
  assert.equal(c.staleSession, "", "the bounded grace ends when history never gains a reply");
  c.syncStopButton();
  assert.equal(elements.send.title, "send");
});

test("a final assistant row landing during the idle grace ends the follow", async () => {
  const h = attachmentHarness(), c = h.c;
  const replies = [
    [{ role: "user", content: "question" }],
    [{ role: "user", content: "question" }, { role: "assistant", content: "answer" }],
  ];
  Object.assign(c, {
    staleSession: "s", staleDone: false, staleBusy: false, staleKey: "same",
    STALE_FOLLOW_TRIES: 300, STALE_IDLE_TRIES: 4, staleIdleTries: 0,
    historyLoadSeq: 0, historyLoadStates: new Map(), turnRunning: false,
    note: () => {}, checkInterruptedTurn: () => {},
    pollConfirm: async () => false,
    histKey: (msgs) => msgs.length === 1 ? "same" : "answer",
    api: async () => ({ headers: { get: () => "2" }, json: async () => replies.shift() }),
    loadHistory: async () => { c.staleDone = true; },
  });
  c.document.visibilityState = "visible";
  loadStaleReload(c);
  await c.reloadStale();
  assert.equal(c.staleSession, "s", "the first idle sample only starts the grace");
  await c.reloadStale();
  assert.equal(c.staleDone, true);
  assert.equal(c.staleSession, "", "the landed assistant row resolves the follow");
});

test("re-targeting the follow for another session resets the idle grace", () => {
  const h = attachmentHarness(), c = h.c;
  Object.assign(c, {
    sessionId: "b", staleSession: "a", staleTries: 5, staleDone: true, staleIdleTries: 8,
    turns: new Map(), isTurnRunning: () => true, startStaleFollow: () => {},
  });
  vm.runInContext(script.slice(script.indexOf("function armHistoryFollow()"), script.indexOf("function attachLiveBox(")), c);
  c.armHistoryFollow();
  assert.equal(c.staleSession, "b");
  assert.equal(c.staleTries, 0);
  assert.equal(c.staleDone, false);
  assert.equal(c.staleIdleTries, 0, "a new follow target must not inherit the previous grace budget");
});

test("a stale running sample cannot undo a newer idle sample", async () => {
  const h = attachmentHarness(), c = h.c, responses = [];
  Object.assign(c, { confirmBusy: false, staleSession: "", confirmShown: null,
    api: () => new Promise((resolve) => responses.push((body) => resolve({ json: async () => body }))),
  });
  vm.runInContext(script.slice(script.indexOf("async function pollConfirm()"), script.indexOf("function isTurnRunning()")), c);
  const old = c.pollConfirm();
  c.runEpoch++; // The prior turn's request must not suppress a sample for this one.
  const fresh = c.pollConfirm();
  responses[1]({ running: false, pending: null });
  await fresh;
  responses[0]({ running: true, pending: null });
  assert.equal(await old, null);
  assert.equal(c.turnRunning, false);
  assert.equal(h.requests.length, 0);
});

test("reconnect does not bind input listeners twice and diagnostics never contain typed text", () => {
  const listeners = [];
  const prompt = { value: "中文 secret", style: { height: "44px" }, addEventListener: (type, fn) => listeners.push({ type, fn }) };
  const elements = { prompt, base: {}, token: {}, inputdiagnostics: {}, inputtrace: { focus() {}, select() {} } };
  elements.inputtraceclear = {};
  const context = vm.createContext({
    $: (id) => elements[id], localStorage: { getItem: () => "" }, showStored() {}, syncStopButton() {},
    store: { token: "" },
    // `wire()` now installs the composer undo history; this test exercises the
    // input trace, so a no-op history keeps the wiring dependency satisfied.
    createPromptHistory: () => ({
      reset() {}, capture() { return null; }, record() {},
      beginComposition() {}, commitComposition() {}, beforeInput() {},
      recordInput() {}, replay() {},
    }),
    document: { activeElement: prompt, addEventListener() {} },
    window: { innerHeight: 600, addEventListener() {} }, navigator: { userAgent: "WebView-test" },
  });
  const start = script.indexOf("function createInputTrace(");
  const end = script.indexOf('  $("send").onclick', start);
  vm.runInContext(script.slice(start, end) + "}\nwire(); wire();", context);
  assert.equal(listeners.filter((item) => item.type === "input").length, 1);
  const input = listeners.find((item) => item.type === "input").fn;
  for (let i = 0; i < 100; i++) input({ type: "input", data: "secret", key: "中", isComposing: true, inputType: "insertCompositionText" });
  elements.inputdiagnostics.onclick();
  const report = JSON.parse(elements.inputtrace.value);
  assert.equal(report.events.length, 100);
  assert.equal(report.ime.compositionInputs, 100);
  assert.equal(report.ime.hint, "");
  assert.equal(report.events[0].composing, true);
  assert.equal(report.events[0].focused, true);
  assert.equal(report.events[0].length, prompt.value.length);
  assert.doesNotMatch(elements.inputtrace.value, /secret|中文/);
});

test("failed cached tool result is not displayed as success and truncated previews are labeled", () => {
  const h = streamHarness();
  h.emit("tool", { id: "t", name: "read_file", phase: "started", arguments: "{", arguments_truncated: true });
  h.emit("tool", { id: "t", name: "read_file", phase: "finished", ok: false, cached: true, output: "failed", output_truncated: true });
  assert.match(h.titles()[0], /^! read_file · cached$/);
  assert.match(h.bodies()[0], /full output in history/);
  assert.doesNotMatch(h.pending(), /Running/);
});

test("a keep-alive comment proves the connection is alive, and only a real event counts as progress", () => {
  const h = streamHarness();
  h.connect();
  const stall = h.context.LIVE_STALL_MS;
  const silence = Number(/const STREAM_SILENCE_MS = (\d+)/.exec(script)[1]);
  assert.ok(silence > stall, "a quiet turn must get more room than a dead connection");
  h.timers.length = 0;
  h.emit("", ""); // the keep-alive comment the server sends every 15s
  assert.ok(h.timers.includes(stall), "a keep-alive must re-arm the transport watchdog");
  assert.ok(!h.timers.includes(silence), "a keep-alive is not progress");
  h.timers.length = 0;
  h.emit("delta", { text: "hi" });
  assert.ok(h.timers.includes(stall));
  assert.ok(h.timers.includes(silence), "a real event is progress");
});

function realSendHarness(options) {
  // Reuse the existing real-send fixture; load it only in these tests because
  // it also imports the projection helpers above.
  const filename = path.join(__dirname, "app_phase2_baseline.test.cjs");
  const sendHarness = new vm.Script(fs.readFileSync(filename, "utf8") + "\n;sendHarness;", { filename }).runInNewContext({
    require: (name) => name === "node:test" ? { test() {} } : require(name),
    __dirname, console, Buffer, process, AbortController, TextEncoder, TextDecoder, URL, URLSearchParams,
    setTimeout, clearTimeout, setInterval, clearInterval, setImmediate,
  });
  return sendHarness(options);
}

function optimisticHistoryHarness(options) {
  const h = realSendHarness(options), { c } = h, root = h.elements.msgs, sid = c.sessionId;
  let rows = [];
  Object.assign(c, {
    Date: class extends Date { static now() { return 1000; } },
    historySession: "", historyKeys: [], navigator: { onLine: true }, staleKey: "", revokePreviews() {},
    console: { error(...args) { assert.fail(args.map(String).join(" ")); } },
    readHistorySnapshot: async () => ({ messages: rows, histTotal: rows.length }),
  });
  for (const [from, to] of [
    ["function histKey(", "// The prompt rail outlives individual transcript nodes:"],
    ["function armHistoryFollow()", "function attachLiveBox("],
    ["async function loadHistory(", "// Scrolling to the top of the transcript"],
  ]) vm.runInContext(script.slice(script.indexOf(from), script.indexOf(to, script.indexOf(from))), c);
  return {
    ...h, root, sid,
    users: () => Array.from(root.querySelectorAll(".user")),
    load(messages) {
      rows = messages;
      return c.loadHistory({ sessionId: sid, messages, histTotal: messages.length });
    },
  };
}

for (const width of [390, 700, 701, 1280]) test(`history-first acknowledgment keeps live thinking after its prompt (${width}px)`, async () => {
  const open = () => {
    const h = optimisticHistoryHarness({ phone: width <= 700 });
    const matchMedia = h.c.window.matchMedia;
    h.c.window.matchMedia = (query) => query === "(min-width:701px)" ? { matches: width >= 701 } : matchMedia(query);
    return h;
  };
  const h = open(), { root, users, load } = h;
  const prior = { role: "assistant", content: "Previous answer", message_id: 69 };
  const user = { role: "user", content: "Audit the result", message_id: 70, created_at: 1700000000 };
  const reasoning = "Checking the result against the task requirements.";
  const reply = { role: "assistant", content: "The audit is complete.", reasoning_content: reasoning, message_id: 71 };
  const userMessage = { message_id: user.message_id, created_at: user.created_at };
  const order = (transcript) => Array.from(descendants(transcript)).flatMap((node) => {
    if (node.classList.contains("user")) return ["prompt"];
    if (node.tagName === "summary" && /^thinking/.test(node.textContent)) return ["thinking"];
    if (node.classList.contains("pending") && /Thinking…/.test(node.textContent)) return ["status"];
    if (node.classList.contains("md") && !node.hidden && node.textContent === reply.content) return ["reply"];
    return [];
  });

  await load([prior]);
  const { box, userInput } = await h.start(user.content);
  await h.accept();
  try {
    await h.frame("thinking_start", {});
    await h.frame("thinking", { text: reasoning, rate: { phase: "reasoning", tokens: 598, elapsed_ms: 3378 } });
    const summary = box.querySelector("summary"), status = box.querySelector(".pending");
    assert.match(summary.textContent, /^thinking….*tok\/s$/);
    assert.match(status.textContent, /Thinking…/);
    assert.deepEqual(order(root), ["prompt", "thinking", "status"]);

    await load([prior, user]);
    assert.equal(users().length, 2, "the stored row arrived before the stream identified the submission");
    await h.frame("thinking", { text: " ", user_message: userMessage });
    assert.equal(userInput.row.parentNode, null);
    assert.deepEqual(users().map((node) => node.dataset.messageId), ["70"]);
    assert.deepEqual(order(root), ["prompt", "thinking", "status"]);
    assert.equal(box.querySelector("summary"), summary);
    assert.equal(box.querySelector(".pending"), status);

    await h.frame("thinking_done", { status: "completed" });
    await h.frame("replace", { text: reply.content, message_id: reply.message_id });
    await h.finish(() => h.reader.frame(replaySeamFrame("done", { user_message: userMessage })));
    assert.deepEqual(order(root), ["prompt", "thinking", "reply"]);

    const reopened = open();
    await reopened.load([prior, user, reply]);
    assert.deepEqual(order(reopened.root), order(root));
    assert.deepEqual(reopened.users().map((node) => node.dataset.messageId), ["70"]);
    await reopened.dispose();
  } finally {
    if (h.reader.pending()) await h.finish(() => h.reader.frame(replaySeamFrame("done")));
    await h.dispose();
  }
});

test("proxy image prompt replaces its optimistic row when history arrives", async (t) => {
  const caption = "Review this image";
  const prompt = caption + "\n[[image:image.png]]";
  for (const { name, historyFirst, changedText, noStreamId, noHistoryId, repeated, sameSecondOlder } of [
    { name: "SSE first with a different stored body", changedText: true },
    { name: "history first", historyFirst: true },
    { name: "SSE without a message ID", noStreamId: true },
    { name: "history without a message ID", noHistoryId: true },
    { name: "legacy SSE and history without message IDs", noStreamId: true, noHistoryId: true },
    { name: "identical prompts with distinct IDs", repeated: true },
    { name: "SSE without an ID after an identical older prompt", noStreamId: true, repeated: true },
    { name: "same-second older identical ID-bearing row cannot claim the optimistic prompt",
      noStreamId: true, repeated: true, sameSecondOlder: true },
  ]) await t.test(name, async () => {
    const h = optimisticHistoryHarness(), { c, root, sid, users, load } = h;
    const createdAt = 1700000000;
    const user = { role: "user", content: changedText ? caption + " (stored)" : prompt, created_at: createdAt };
    if (!noHistoryId) user.message_id = 70;
    const metadata = { created_at: createdAt };
    if (!noStreamId) metadata.message_id = 70;
    const sse = () => h.frame("proxy_backend", { backend: "traecli", user_message: metadata });
    const earlier = { role: "user", content: prompt, message_id: 69 };
    if (sameSecondOlder) earlier.created_at = createdAt;
    const baseline = noHistoryId ? [{ role: "assistant", content: "Previous reply" }] : [];
    const rows = repeated ? [earlier, user] : [...baseline, user];
    const expectedIds = rows.filter((row) => row.role === "user")
      .map((row) => row.message_id == null ? undefined : String(row.message_id));

    await load(baseline);
    c.pendingImages = [{ filename: "image.png", data_base64: "AA==" }];
    const { userInput } = await h.start(caption);
    await h.accept();
    try {
      const optimistic = userInput.row.querySelector(".user");
      assert.deepEqual(users(), [optimistic]);
      assert.equal(h.requests[0].body.prompt, prompt);
      if (changedText) c.sessionId = "target-session";
      if (!historyFirst) await sse();
      c.sessionId = sid;
      if (repeated) {
        // This snapshot was captured before the current prompt reached history.
        await load([earlier]);
        assert.equal(users().length, 2, "the older ID cannot acknowledge the local prompt");
        assert.equal(userInput.row.parentNode, root);
        assert.equal(userInput.historyIndex, undefined);
        assert.equal(userInput.historyIdentity, undefined);
      }
      if (historyFirst) {
        await load(rows);
        assert.equal(users().length, rows.length + 1, "an ID-bearing row waits for stream identity evidence");
        assert.equal(userInput.row.parentNode, root);
        await sse();
      } else if (noStreamId && !noHistoryId) {
        assert.equal(optimistic.dataset.messageId, undefined);
        assert.equal(optimistic.querySelector(".message-time").getAttribute("datetime"), new Date(createdAt * 1000).toISOString());
        await h.frame("answer_pending", { user_message: { message_id: 70 } });
      }
      await load(rows);
      assert.equal(users().length, expectedIds.length, "history replaces the optimistic bubble during the live turn");
      assert.equal(userInput.row.parentNode, null);
      assert.equal(userInput.historyIndex, rows.length - 1);
      const legacy = noStreamId && noHistoryId;
      assert.equal(optimistic.dataset.messageId, legacy ? undefined : "70");
      assert.equal(optimistic.dataset.messageSession, legacy ? undefined : sid);
      assert.equal(optimistic.querySelector(".message-time").getAttribute("datetime"), new Date(createdAt * 1000).toISOString());

      const assertCanonicalUsers = () => assert.deepEqual(users().map((bubble) => bubble.dataset.messageId), expectedIds);
      assertCanonicalUsers();
      await h.finish(() => h.reader.frame("event: done\n\n"));
      await load(rows);
      assertCanonicalUsers();
    } finally {
      if (h.reader.pending()) await h.finish(() => h.reader.frame("event: done\n\n"));
      c.stopConfirmPoll();
      c.stopStaleFollow();
    }
  });
});

test("live recovered proxy note precedes the current prompt and matches canonical reload order", async () => {
  const h = optimisticHistoryHarness(), { users, root, load } = h;
  h.c.refreshSideNotes = () => {};
  const previous = { role: "user", content: "Previous prompt", message_id: 69 };
  const note = { role: "user", content: "Recovered guidance", message_id: 70, proxy_side_note_from: "user" };
  const current = { role: "user", content: "Current prompt", message_id: 71 };
  await load([previous]);
  const { box, userInput } = await h.start(current.content);
  await h.accept();
  try {
    const recovered = { ...note, proxy_before_input: true };
    await h.frame("proxy_side_note", recovered);
    await h.frame("proxy_backend", { backend: "codex", user_message: { message_id: current.message_id } });
    const assertOrder = () => assert.deepEqual(users().map((node) => node.dataset.messageId), ["69", "70", "71"]);
    assertOrder();
    assert.equal(box.querySelector(".side-note"), null);
    assert.equal(userInput.row.previousElementSibling._proxySideNoteId, 70);
    assert.equal(userInput.row.parentNode, root);

    await load([previous, note, current]);
    await h.frame("proxy_side_note", recovered);
    assertOrder();
    await h.finish(() => h.reader.frame("event: done\n\n"));
    await load([previous, note, current]);
    assertOrder();
  } finally {
    if (h.reader.pending()) await h.finish(() => h.reader.frame("event: done\n\n"));
    await h.dispose();
  }
});

test("native input_committed replaces an already-loaded history prompt", async () => {
  const h = optimisticHistoryHarness(), { users, load } = h;
  const createdAt = 1700000000;
  const prior = { role: "assistant", content: "Previous answer", message_id: 69 };
  const user = { role: "user", content: "Audit the result", message_id: 70, created_at: createdAt };
  await load([prior]);
  const { userInput } = await h.start(user.content);
  await h.accept();
  await load([prior, user]);
  assert.equal(users().length, 2, "history arrived before the native turn reported its persisted input");
  await h.frame("input_committed", { user_message: { message_id: user.message_id, created_at: createdAt } });
  assert.equal(userInput.row.parentNode, null);
  assert.deepEqual(users().map((node) => node.dataset.messageId), ["70"]);
  assert.equal(users()[0].querySelector(".message-time").getAttribute("datetime"), new Date(createdAt * 1000).toISOString());
  await h.finish(() => h.reader.frame("event: done\n\n"));
  await h.dispose();
});

for (const idSource of ["header", "done"]) test(`replay ${idSource} confirms the disconnected POST's prompt`, async () => {
  const h = optimisticHistoryHarness(), { c, root, sid, users, load } = h;
  const earlier = { role: "user", content: "Earlier question", message_id: 69 };
  const user = { role: "user", content: "Canonical prompt body", message_id: 70 };
  const fetch = c.fetch;
  c.fetch = async (url, options) => {
    const response = await fetch(url, options);
    if (idSource !== "header" || !new URL(url).pathname.endsWith("/events")) return response;
    return { ...response, headers: new Headers({ "x-replay-user-message-id": "70" }) };
  };
  await load([earlier]);
  const { userInput } = await h.start("Optimistic prompt body");
  await h.accept();
  await h.finish(() => h.reader.reject("POST disconnected"));
  try {
    const replay = h.replays[0];
    assert.ok(replay?.pending(), "the accepted POST hands off to replay");
    await load([earlier, user]);
    if (idSource === "done") {
      assert.equal(userInput.row.parentNode, root);
      replay.frame(replaySeamFrame("done", { user_message: { message_id: 70 } }));
      await new Promise(setImmediate);
    }
    const bubble = userInput.row.querySelector(".user");
    assert.equal(bubble.dataset.messageId, "70");
    assert.equal(bubble.dataset.messageSession, sid);
    assert.equal(userInput.historyIndex, 1);
    assert.deepEqual(users().map((node) => node.dataset.messageId), ["69", "70"]);
  } finally {
    await h.dispose();
  }
});

for (const refreshPending of [false, true]) test(`POST done confirms its already-mounted history prompt (refresh pending=${refreshPending})`, async () => {
  const h = optimisticHistoryHarness(), { c, users, load } = h;
  const prompt = "History first";
  const user = { role: "user", content: prompt, message_id: 70 };
  await load([]);
  const { userInput } = await h.start(prompt);
  await h.accept();
  await load([user]);
  assert.equal(users().length, 2, "history arrived before the POST supplied the ID");
  let refresh, release;
  if (refreshPending) {
    c.readHistorySnapshot = () => new Promise((resolve) => { release = resolve; });
    refresh = c.loadHistory();
  }
  await h.finish(() => h.reader.frame(replaySeamFrame("done", { user_message: { message_id: 70 } })));
  assert.equal(userInput.historyIndex, 0);
  assert.deepEqual(users().map((node) => node.dataset.messageId), ["70"]);
  if (refresh) {
    release({ messages: [user, { role: "user", content: "Later prompt", message_id: 71 }], histTotal: 2 });
    await refresh;
    assert.deepEqual(users().map((node) => node.dataset.messageId), ["70", "71"], "the in-flight refresh still commits");
  }
  await h.dispose();
});

test("a completed POST without an SSE ID matches the new ID after its submission boundary", async () => {
  const h = optimisticHistoryHarness(), { users, load } = h;
  const prompt = "Repeated question";
  const earlier = { role: "user", content: prompt, message_id: 69, created_at: 1700000000 };
  const current = { ...earlier, message_id: 70 };
  await load([earlier]);
  const { userInput } = await h.start(prompt);
  await h.accept();
  await h.frame("proxy_backend", { backend: "traecli", user_message: { created_at: 1700000000 } });
  await load([earlier]);
  assert.equal(userInput.historyIndex, undefined, "a known pre-submission ID cannot confirm the prompt");
  await load([earlier, current]);
  await h.finish(() => h.reader.frame(replaySeamFrame("done")));
  assert.equal(userInput.historyIndex, 1);
  assert.deepEqual(users().map((node) => node.dataset.messageId), ["69", "70"]);
  await h.dispose();
});

const replacementCaption = "Repeated request";
const replacementImage = (name) => ({ type: "reference", kind: "image", name, asset: "attachments/" + name });
const replacementOcr = (name) => `${replacementCaption}\n\n[Attached Image Content via mcp_ocr_extract]\n<!-- OCR_IMAGE: ${name} -->\nRecognized text\n<!-- /OCR_IMAGE -->`;
const replacementPromptCases = [
  { name: "the saved submission", index: 2, acknowledged: true },
  { name: "the saved submission shifted by late prior output", index: 3, acknowledged: true },
  { name: "earlier identical text", index: 1 },
  { name: "later identical text after a different off-window prompt", index: 3, interveningPrompt: true },
  { name: "different text at the same index", index: 2, content: "Someone else's request" },
  { name: "a duplicate pending submission index", index: 2, duplicate: true },
  { name: "the same structured image and OCR text", index: 2, images: ["local.png"], acknowledged: true,
    content: [replacementImage("local.png"), { type: "text", text: replacementOcr("local.png") }] },
  { name: "the same attachment names in a different order", index: 2, images: ["local.png", "extra.png"], acknowledged: true,
    content: replacementCaption + "\n[[image:extra.png]]\n[[image:local.png]]" },
  { name: "the same image named in OCR", index: 2, images: ["local.png"], acknowledged: true,
    content: replacementOcr("local.png") },
  { name: "the same caption with a different structured image", index: 2, images: ["local.png"],
    content: [replacementImage("other.png"), { type: "text", text: replacementCaption }] },
  { name: "the same caption with an extra structured image", index: 2, images: ["local.png"],
    content: [replacementImage("local.png"), replacementImage("other.png"), { type: "text", text: replacementCaption }] },
  { name: "the same caption with a different image named in OCR", index: 2, images: ["local.png"],
    content: replacementOcr("other.png") + "\n[[image:local.png]]" },
];
for (const scenario of replacementPromptCases) {
  const label = scenario.acknowledged ? "reconciles" : "preserves a pending input alongside";
  test(`prompt window ${label} ${scenario.name} after disconnect and replacement`, async () => {
    const h = optimisticHistoryHarness({ phone: true }), { c, root, sid } = h;
    const before = [
      { role: "user", content: "Prior request", message_id: 1 },
      { role: "assistant", content: "Prior answer", message_id: 4 },
    ];
    const saved = { role: "user", content: scenario.content ?? replacementCaption, message_id: 8 };
    c.startStaleFollow = () => {};
    await h.load(before);
    c.pendingImages = (scenario.images || []).map((filename) => ({ filename, data_base64: "AA==" }));
    const { userInput } = await h.start(replacementCaption);
    await h.accept();
    await h.finish(() => h.reader.reject("POST disconnected before the input confirmation"));
    try {
      assert.equal(userInput.submittedIndex, 2);
      assert.equal(userInput.afterMessageId, 4);
      assert.equal(userInput.awaitingReplay, true);
      assert.equal(userInput.completed, undefined);
      assert.equal(userInput.row.querySelector(".user").dataset.messageId, undefined);
      const pending = [userInput];
      if (scenario.duplicate) {
        const row = c.addMsg("user", replacementCaption, "user");
        const duplicate = { ...userInput, row };
        c.pendingUserInputs.get(sid).push(duplicate);
        pending.push(duplicate);
      }
      const prefix = before.slice(0, scenario.index);
      if (scenario.index > prefix.length) prefix.push(scenario.interveningPrompt
        ? { role: "user", content: "Someone else's intervening request", message_id: 6 }
        : { role: "assistant", content: "Late prior output", message_id: 6 });
      const messages = [...prefix, saved,
        ...Array.from({ length: 804 }, (_, i) => ({ role: "tool", content: "Result " + i, message_id: i + 9 }))];
      c.readHistorySnapshot = async (_path, limit) => {
        assert.ok(limit <= 801, "a replacement uses bounded history");
        return {
          messages: messages.slice(-limit), histTotal: messages.length,
          precedingPrompt: { ...saved, canonical_index: scenario.index },
        };
      };
      c.api = async (path) => {
        const query = new URL(path, c.executionBase()).searchParams;
        assert.equal(query.get("role"), "user");
        assert.equal(query.get("count"), "2", "the clipped interval check only needs the last two real prompts");
        const prompts = messages.flatMap((message, canonical_index) => message.role === "user"
          ? [{ ...message, canonical_index }] : []);
        return { json: async () => prompts.map((message, i) => ({ ...message, user_ordinal: i + 1 })).slice(-2) };
      };
      await c.loadHistory({ appendOnly: true });

      const stored = h.users().filter((row) => row.dataset.messageId === "8");
      assert.deepEqual(stored.map((row) => row.dataset.historyIndex), [String(scenario.index)]);
      if (scenario.acknowledged) {
        assert.equal(userInput.historyIndex, scenario.index);
        assert.equal(userInput.row.parentNode, null);
        assert.equal(c.pendingUserInputs.has(sid), false);
        assert.deepEqual(h.users(), stored);
      } else {
        for (const input of pending) {
          assert.equal(input.historyIndex, undefined);
          assert.equal(input.row.parentNode, root, "the other canonical row cannot retire this submission");
        }
        assert.deepEqual([...(c.pendingUserInputs.get(sid) || [])], pending);
      }
    } finally {
      await h.dispose();
    }
  });
}

for (const rewound of [false, true]) test(`legacy text cannot claim an old prompt (${rewound ? "rewound anchor" : "unseen history"})`, async () => {
  const h = optimisticHistoryHarness(), { root, users, load } = h;
  const old = { role: "user", content: "Repeated legacy prompt" };
  await load(rewound ? [old, { role: "assistant", content: "Removed anchor" }] : []);
  const { userInput } = await h.start(old.content);
  await h.accept();
  await load([old]);
  assert.equal(userInput.row.parentNode, root, "the old history row cannot retire the in-flight prompt");
  await h.finish(() => h.reader.frame(replaySeamFrame("done")));
  await load([old]);
  assert.equal(userInput.historyIndex, undefined);
  assert.equal(users().length, 2, "the settled input still needs a valid boundary");
  await h.dispose();
});

function originatingPostHarness(running) {
  const h = realSendHarness({ phone: true }), c = h.c;
  const requests = [], history = [], fetch = c.fetch;
  const settle = async () => { for (let i = 0; i < 48; i++) await Promise.resolve(); };
  let now = 1000;
  Object.assign(c, {
    Date: { now: () => now }, booted: true, bootComplete: true, resumeBusy: false,
    resumeAgain: false, resumeRefresh: false, resumeReloadInfo: false, confirmBusy: false,
    retryPickConfig: () => false,
    LIVE_STALL_MS: Number(/const LIVE_STALL_MS = (\d+)/.exec(script)[1]), staleKey: "",
    REPLAY_TAIL_EVENTS: Number(/const REPLAY_TAIL_EVENTS = (\d+)/.exec(script)[1]),
    refreshSideNotes() {},
    async loadHistory(snapshot) { history.push(snapshot); c.staleDone = true; },
    fetch(url, options = {}) {
      const pathname = new URL(url).pathname;
      requests.push({ path: pathname, method: options.method || "GET", signal: options.signal });
      if (pathname.endsWith("/confirm")) return Promise.resolve({ ok: true, json: async () => ({ running, turn: running ? 17 : 0 }) });
      if (pathname.endsWith("/history")) return Promise.resolve({
        ok: true, headers: { get: () => "2" }, json: async () => [
          { role: "user", content: "run characterization" }, { role: "assistant", content: "Saved reply" },
        ],
      });
      const response = fetch(url, options);
      if (!pathname.endsWith("/turns/stream")) return response;
      return new Promise((resolve, reject) => {
        options.signal?.addEventListener("abort", () => {
          if (h.reader.pending()) h.reader.reject("POST aborted");
          reject(new Error("POST aborted"));
        }, { once: true });
        response.then(resolve, reject);
      });
    },
  });
  for (const [from, to] of [
    ["async function pollConfirm()", "// Live streams, replay streams"],
    ["function armHistoryFollow()", "// A turn streaming in this session"],
    ["function histKey(", "// The prompt rail outlives individual transcript nodes:"],
  ]) vm.runInContext(script.slice(script.indexOf(from), script.indexOf(to)), c);
  const deadline = (ms) => [...h.timers].find(([, timer]) => timer.type === "timeout" && timer.delay === ms);
  return {
    ...h, requests, history, deadline, settle,
    signal: () => requests.find(({ path }) => path.endsWith("/turns/stream")).signal,
    elapse(ms) { now += ms; },
    async expire(ms) {
      const timer = deadline(ms);
      assert.ok(timer, `the originating stream must arm a ${ms} ms watchdog`);
      now += ms;
      await h.finish(() => { h.timers.delete(timer[0]); timer[1].fn(); });
    },
    recoveryRequests: () => requests.filter(({ path }) => /\/(turns\/stream|confirm|events|history)$/.test(path))
      .map(({ method, path }) => method + " " + path.slice(path.indexOf("/", "/sessions/".length))),
  };
}

test("originating POST header timeout aborts without a resend and checks state before replay", async () => {
  const h = originatingPostHarness(true);
  const entry = await h.start();
  assert.equal(h.reader.reads(), 0);
  await h.expire(10000);
  assert.equal(h.signal().aborted, true);
  assert.equal(h.reader.reads(), 0);
  assert.equal(entry.userInput.settled, false, "timeout before headers does not prove acceptance");
  assert.equal(h.liveBox().parentNode, null, "the replay replaces the dead originating view");
  assert.deepEqual(h.recoveryRequests(), ["POST /turns/stream", "GET /confirm", "GET /events"]);
  assert.equal(h.replays.length, 1);
  assert.equal(h.c.executionState().attached, true);
  const replay = h.replays[0], box = h.c.recoveredView.box;
  replay.frame('event: answer_pending\ndata: {"text":"unpublished draft"}\n\n'
    + 'event: tool\ndata: {"id":"tool","name":"read_file","phase":"started"}\n\n'
    + 'event: tool\ndata: {"id":"tool","name":"read_file","phase":"finished","ok":true,"output":"Recovered tool output"}\n\n');
  await h.settle();
  assert.doesNotMatch(box.textContent, /unpublished draft/);
  assert.match(box.textContent, /Recovered tool output/);
  replay.frame('event: replace\ndata: {"text":"Accepted reply"}\n\n');
  await h.settle();
  assert.match(box.textContent, /Accepted reply/);
  await h.dispose();
});

test("originating POST no-byte timeout aborts after 25 seconds and loads persisted history if idle", async () => {
  const h = originatingPostHarness(false);
  await h.start();
  await h.accept();
  assert.equal(h.deadline(10000), undefined, "headers clear the short acceptance deadline");
  await h.expire(25000);
  assert.equal(h.signal().aborted, true);
  assert.equal(h.reader.pending(), false);
  assert.equal(h.replays.length, 0);
  assert.deepEqual(h.recoveryRequests(), ["POST /turns/stream", "GET /confirm", "GET /history"]);
  assert.equal(h.history[0].messages.at(-1).content, "Saved reply");
  await h.dispose();
});

test("originating POST foreground resume enforces the byte deadline even when timers were suspended", async () => {
  const h = originatingPostHarness(true);
  await h.start();
  await h.accept();
  const first = h.deadline(25000);
  h.elapse(24000);
  h.reader.frame(": incomplete heartbeat");
  await h.settle();
  assert.ok(first && !h.timers.has(first[0]), "any bytes, even an incomplete frame, reset the watchdog");
  const renewed = h.deadline(25000);
  h.elapse(24999);
  h.reader.frame("");
  await h.settle();
  await h.c.resumeSync();
  assert.equal(h.signal().aborted, false);
  assert.equal(h.deadline(25000)?.[0], renewed[0], "an empty read does not renew the byte deadline");
  h.elapse(1);
  await h.finish(() => { void h.c.resumeSync(); });
  assert.equal(h.signal().aborted, true);
  assert.deepEqual(h.recoveryRequests(), ["POST /turns/stream", "GET /confirm", "GET /confirm", "GET /events"]);
  await h.dispose();
});

function weakNetworkHarness({ cold = false, headersOnly = false, realHistory = false, realConfig = false } = {}) {
  const h = realHistory ? retainedHistoryHarness([]) : attachmentHarness(headersOnly), c = h.c, eventFetch = c.fetch;
  const calls = [], intervals = new Map(), listeners = new Map(), routes = new Map();
  const histories = [], questions = [], effects = [], info = {}, refresh = {};
  const picks = Object.fromEntries(["omodel", "oagent", "oeffort"].map((id) => [id, { value: "", options: [] }]));
  const lookup = c.$;
  const reply = (body) => ({ ok: true, headers: { get: () => String(body.length || 0) }, json: async () => body });
  const saved = [{ role: "user", content: "saved question" }, { role: "assistant", content: "saved answer" }];
  let intervalId = 0;
  const listen = (type, fn) => listeners.set(type, [...(listeners.get(type) || []), fn]);
  c.document.visibilityState = "visible";
  c.document.addEventListener = c.window.addEventListener = listen;
  Object.assign(c, {
    booted: !cold, bootComplete: !cold, bootProbeSeq: 0, infoReady: !cold,
    resumeBusy: false, resumeAgain: false, resumeRefresh: false, resumeReloadInfo: false,
    infoRetryTimer: null, infoRetryPending: false, changesInfoSeq: 0,
    confirmBusy: false, confirmPollTimer: null, staleBusy: false, staleIdleTries: 0, staleKey: "", historySession: "",
    STALE_FOLLOW_TRIES: 800, STALE_FOLLOW_MS: 1500, STALE_IDLE_TRIES: 8, historyLoadStates: new Map(),
    replyReferenceVersion: 0, lastHistoryEndsUnanswered: false, turnRunningAt: c.Date.now(),
    navigator: { onLine: true },
    $: (id) => id === "info" ? info : id === "refresh" ? refresh : picks[id] || lookup(id),
    setInterval(fn, delay) { const id = ++intervalId; intervals.set(id, { fn, delay }); return id; },
    clearInterval(id) { intervals.delete(id); },
    fetch(url, options = {}) {
      const { pathname, search } = new URL(url);
      const call = { path: pathname, search, method: options.method || "GET", signal: options.signal, cache: options.cache,
        body: options.body && JSON.parse(options.body) };
      calls.push(call);
      if (routes.has(pathname)) return routes.get(pathname)(call);
      if (pathname.endsWith("/events")) return eventFetch(url, options);
      const data = { "/healthz": { ok: true }, "/info": { model: "reachable" },
        "/sessions/s/confirm": { running: true, turn: 17 }, "/sessions/s/history": saved };
      assert.ok(Object.hasOwn(data, pathname), `unexpected request: ${pathname}`);
      return Promise.resolve(reply(data[pathname]));
    },
    ...(!realHistory ? {
      async loadHistory(snapshot) {
        const limit = 201; // the first window and append-only probes share the light tail
        histories.push(Array.isArray(snapshot?.messages) ? snapshot : await c.readHistorySnapshot("/sessions/s/history", limit));
        c.historySession = c.sessionId;
      },
      armHistoryFollow() {},
    } : { isTurnRunning: () => c.turnRunning || c.isRemoteTurn() }),
    histKey: JSON.stringify,
    showConfirm(id, prompt, token) { c.confirmShown = { id, prompt, token }; questions.push(token); },
    hideConfirm() { c.confirmShown = null; },
    loadSessionGroups() { effects.push("groups"); return Promise.resolve(true); },
    loadSessions() { effects.push("sessions"); return Promise.resolve(true); },
    loadSkills() { effects.push("skills"); }, loadCommands() { effects.push("commands"); },
    resetTemporarySessionGroups() { effects.push("refresh"); },
    registerAppServiceWorker() {}, wire() {}, invalidateDesktopCompletion() {}, restoreTeamPick() {},
    stopSessionMetadataStream() {}, restartSessionMetadataStream() {},
    applyChangesInfo() {}, updateAnswerReference() {}, hydrateSessionSkills() {}, note() {},
    fillSelect(sel, entries) { sel.options = [{ value: "" }, ...entries.map(([value]) => ({ value }))]; },
    syncModelTrigger() {}, syncPickTrigger() {}, syncOvrSummary() {},
    holdLayout: (_key, fn) => fn(),
  });
  if (!realHistory) loadHistoryReader(c);
  for (const [start, end] of [
    ["// BEGIN session lifecycle", "// END session lifecycle"],
    ["// END subagent backend catalog", "async function ensureTeamConfig("],
    ["// BEGIN session config hydration", "// END session config hydration"],
    ["async function persistPicks()", "function fillSelect("],
    ["async function api(", script.includes("const NETWORK_READ_TIMEOUT_MS") ? "const NETWORK_READ_TIMEOUT_MS" : "const esc ="],
    ["async function pollConfirm()", "// Live streams, replay streams"],
    ["function isRemoteTurn()", "function isTurnRunning()"],
    ["async function reloadStale()", "// --- turn confirmation"],
    ["function ensureConfirmPoll()", "// A pick is the moment"],
    ["async function loadInfo()", "// The drawer only highlights"],
    ["async function boot()", "\nboot();"],
    ["// BEGIN history resume events", "// END history resume events"],
    ['$("refresh").onclick =', '$("fork").onclick ='],
  ]) {
    const from = script.indexOf(start), to = script.indexOf(end, from);
    assert.ok(from >= 0 && to > from, `missing page slice: ${start}`);
    vm.runInContext(script.slice(from, to), c);
  }
  c.syncTeamTrigger = () => {};
  if (!realConfig) c.loadSessionConfig = (options) => { effects.push(options?.teamOnly ? "team" : "picks"); };
  return { ...h, reply, histories, questions, effects, info, refresh, calls, picks,
    defer() { let resolve; const promise = new Promise((yes) => { resolve = yes; }); return { resolve, promise }; },
    route(path, fn) { routes.set(path, fn); },
    reads(path) { return calls.filter((call) => call.path === path); },
    fireEvent(type) { for (const fn of listeners.get(type) || []) fn(); },
    confirmTick() {
      const timer = [...intervals.values()].find(({ delay }) => delay === 2000);
      assert.ok(timer, "the foreground status poll is armed");
      return timer.fn();
    },
    settle: () => new Promise(setImmediate),
  };
}

for (const mode of ["idle autosync", "paged idle autosync", "remote completion"]) {
  test(`automatic history preserves the mounted prompt (${mode})`, async () => {
    const h = weakNetworkHarness({ realHistory: true }), c = h.c;
    const paged = mode === "paged idle autosync", completion = mode === "remote completion";
    const messages = [{ role: "user", content: "Original question", message_id: 1 }];
    const push = (role, content) => messages.push({ role, content, message_id: messages.length + 1 });
    while (messages.length < (paged ? 820 : 800)) push("tool", "step " + messages.length);
    let remote = "";
    c.isPhoneLayout = () => false;
    c.startStaleFollow = () => {}; // Isolate completion from the concurrent stale poll.
    h.route("/sessions/s/confirm", () => h.reply({ running: false, remote }));
    h.route("/sessions/s/history", ({ search }) => {
      const limit = Number(new URLSearchParams(search).get("limit"));
      assert.ok(limit > 0);
      return { ...h.reply(messages.slice(-limit)), headers: { get: () => String(messages.length) } };
    });
    assert.equal(await c.pollConfirm(), false);
    await c.loadHistory();
    if (paged) {
      assert.equal(h.root.querySelector(".msg.user"), null);
      const start = script.indexOf("async function loadOlderHistory()");
      vm.runInContext(script.slice(start, script.indexOf("// Minimal DOM harnesses mount the transcript", start)), c);
      await c.loadOlderHistory();
    }
    const prompt = h.root.querySelector(".msg.user"), keys = [...c.historyKeys];
    assert.equal(prompt?.textContent, "Original question");
    assert.equal(keys.length, messages.length);
    const before = h.reads("/sessions/s/history").length;

    // With no observed running sample, only the idle foreground wake sees the turn.
    // For observed completions, two small turns and a burst exercise both limits.
    for (const [i, added] of (completion ? [2, 2, 650] : [2]).entries()) {
      if (completion) {
        remote = "42";
        assert.equal(await c.pollConfirm(), true);
      }
      push("user", "Follow-up " + i);
      for (let j = 0; j < added - 2; j++) push("tool", "new step " + j);
      const answer = "Final answer " + i;
      push("assistant", answer);
      remote = "";
      if (completion) assert.equal(await c.pollConfirm(), false);
      else await c.resumeSync(false, false);
      assert.ok(h.root.querySelector(".msg.user") === prompt, "the original prompt node survives");
      assert.deepEqual([...c.historyKeys.slice(0, keys.length)], keys);
      assert.equal(c.historyKeys.length, messages.length);
      assert.equal(h.root.querySelectorAll(".msg.asst.md").at(-1)?.textContent, answer);
    }
    assert.deepEqual(h.reads("/sessions/s/history").slice(before).map(({ search }) => search),
      (completion ? [201, 201, 201, 801] : [201]).map((limit) => "?limit=" + limit + "&meta=transcript"));
  });
}

for (const size of [4, 800]) test(`idle autosync applies an authoritative external rewind (${size} mounted rows)`, async () => {
  const h = weakNetworkHarness({ realHistory: true }), c = h.c;
  const messages = Array.from({ length: size }, (_, i) => ({
    role: i % 2 ? "assistant" : "user", content: "message " + i, message_id: i + 1,
  }));
  let hasTotal = true;
  c.isPhoneLayout = () => false;
  h.route("/sessions/s/confirm", () => h.reply({ running: false }));
  h.route("/sessions/s/history", ({ search }) => {
    const limit = Number(new URLSearchParams(search).get("limit"));
    return { ...h.reply(messages.slice(-limit)), headers: { get: () => hasTotal ? String(messages.length) : null } };
  });
  assert.equal(await c.pollConfirm(), false);
  await c.loadHistory();
  if (c.historyKeys.length < size) {
    const start = script.indexOf("async function loadOlderHistory()");
    vm.runInContext(script.slice(start, script.indexOf("// Minimal DOM harnesses mount the transcript", start)), c);
    while (c.historyKeys.length < size) await c.loadOlderHistory();
  }
  const keys = [...c.historyKeys], prompt = h.root.querySelector(".msg.user");
  assert.equal(keys.length, size);
  const before = h.reads("/sessions/s/history").length;

  const remaining = size === 4 ? 2 : size - 1;
  messages.length = remaining;
  if (size === 4) {
    hasTotal = false;
    await c.resumeSync(false, false);
    assert.deepEqual([...c.historyKeys], keys, "a shorter uncounted tail does not prove a rewind");
    hasTotal = true;
  }
  await c.resumeSync(false, false);
  assert.equal(c.canonicalHistoryTotal, remaining);
  assert.deepEqual([...c.historyKeys], keys.slice(0, remaining));
  assert.ok(h.root.querySelector(".msg.user") === prompt, "the surviving prompt node remains mounted");

  if (size === 4) {
    messages.length = 0;
    await c.resumeSync(false, false);
    assert.equal(c.canonicalHistoryTotal, 0, "a reported zero is authoritative, not a missing total");
    assert.deepEqual([...c.historyKeys], []);
    assert.equal(h.root.querySelector(".msg.user"), null);
  }
  assert.deepEqual(h.reads("/sessions/s/history").slice(before).map(({ search }) => search),
    (size === 4 ? [201, 201, 201] : [201, 799]).map((limit) => "?limit=" + limit + "&meta=transcript"));
});

test("loadOlderHistory stops retrying once the server returns a capped tail", async () => {
  const h = weakNetworkHarness({ realHistory: true }), c = h.c;
  const messages = Array.from({ length: 830 }, (_, i) => ({
    role: i % 2 ? "assistant" : "user", content: "message " + i, message_id: i + 1,
  }));
  c.isPhoneLayout = () => false;
  h.route("/sessions/s/confirm", () => h.reply({ running: false }));
  h.route("/sessions/s/history", ({ search }) => {
    const asked = Number(new URLSearchParams(search).get("limit")) || 805;
    const limit = Math.min(805, asked);
    return { ...h.reply(messages.slice(-limit)), headers: { get: () => String(messages.length) } };
  });
  assert.equal(await c.pollConfirm(), false);
  await c.loadHistory();
  const start = script.indexOf("async function loadOlderHistory()");
  vm.runInContext(script.slice(start, script.indexOf("// Minimal DOM harnesses mount the transcript", start)), c);
  await c.loadOlderHistory();
  const reads = h.reads("/sessions/s/history").length;
  await c.loadOlderHistory();
  assert.equal(h.reads("/sessions/s/history").length, reads, "a capped tail is not re-requested on every scroll");
});

test("weak-network: slow confirm shares one sample across foreground ticks", async () => {
  const h = weakNetworkHarness(), delayed = h.defer();
  h.route("/sessions/s/confirm", () => delayed.promise);
  const first = h.c.pollConfirm();
  h.elapse(2000);
  const tick = h.confirmTick();
  h.elapse(2000);
  const nextTick = h.confirmTick(), joined = h.c.pollConfirm();
  assert.equal(h.reads("/sessions/s/confirm").length, 1, "two interval ticks cannot supersede a slow read");
  assert.equal(joined, first, "direct callers share the same promise too");
  assert.equal(h.reads("/sessions/s/confirm")[0].cache, "no-store", "a sample must prove current reachability");
  delayed.resolve(h.reply({ running: true, turn: 17, pending: { id: 1, prompt: "Allow this?", token: "shared" } }));
  assert.equal(await first, true);
  await Promise.all([tick, nextTick]);
  assert.deepEqual(h.questions, ["shared"]);
  assert.equal(h.requests.length, 1);
  h.c.abortEvents();
});

for (const stage of ["headers", "JSON body"]) {
  test(`weak-network: confirm ${stage} timeout is unknown, not idle`, async () => {
    const h = weakNetworkHarness(), late = h.defer();
    h.route("/sessions/s/confirm", () => stage === "headers" ? late.promise : { ...h.reply({}), json: () => late.promise });
    const replay = h.c.attachEvents();
    h.c.confirmShown = { id: 1, token: "keep" };
    let running = "pending";
    void h.c.pollConfirm().then((value) => { running = value; });
    await h.settle();
    h.advance(7000);
    await h.settle();
    assert.equal(running, null, "a hung read must settle without publishing idle");
    assert.equal(h.reads("/sessions/s/confirm")[0].signal.aborted, true);
    assert.equal(h.requests[0].signal.aborted, false);
    assert.equal(h.c.confirmShown.token, "keep");
    assert.equal(h.c.turnRunning, true);
    assert.equal(h.reads("/sessions/s/history").length, 0);
    const idle = { running: false };
    late.resolve(stage === "headers" ? h.reply(idle) : idle);
    await h.settle();
    assert.equal(h.c.turnRunning, true, "a late body cannot publish the timed-out result");
    h.route("/sessions/s/confirm", () => h.reply({ running: true }));
    assert.equal(await h.c.pollConfirm(), true, "a fresh read can take the freed slot");
    h.c.abortEvents();
    await replay;
  });
}

test("weak-network: stale history timeout wakes one queued follow-up", async () => {
  const h = weakNetworkHarness(), previous = h.defer();
  let attempts = 0;
  h.route("/sessions/s/confirm", () => h.reply({ remote: "42", running: false }));
  h.route("/sessions/s/history", () => ++attempts === 1
    ? { ...h.reply([]), json: () => previous.promise }
    : h.reply([{ role: "assistant", content: "recovered history" }]));
  h.c.staleSession = "s";
  h.c.startStaleFollow();
  await h.settle();
  assert.equal(attempts, 1);
  assert.equal(h.c.staleBusy, true);
  await h.c.reloadStale(); // ordinary timer ticks do not queue an eager retry
  h.fireEvent("online");
  h.fireEvent("pageshow");
  await h.settle();
  h.advance(7999);
  assert.equal(attempts, 1, "a wake cannot start a competing history read");
  h.advance(1);
  await h.settle();
  assert.equal(attempts, 2, "one queued wake retries as soon as the old read gives up");
  const [first, second] = h.reads("/sessions/s/history");
  assert.equal(first.signal.aborted, true);
  assert.equal(first.search, "?limit=41&meta=transcript");
  assert.equal(second.search, first.search);
  assert.equal(h.c.staleTries, 2);
  assert.equal(h.c.staleBusy, false);
  previous.resolve([{ role: "assistant", content: "expired history" }]);
  await h.settle();
  assert.deepEqual(h.histories.map(({ messages }) => messages[0].content), ["recovered history"]);
  h.c.stopStaleFollow();
});

test("weak-network: a slow history body keeps reading while bytes arrive", async () => {
  const h = attachmentHarness(), c = h.c;
  loadHistoryReader(c);
  const reads = [];
  c.api = async () => ({ headers: { get: () => "2" }, body: { getReader: () => ({ read: () => new Promise((resolve) => reads.push(resolve)) }) } });
  const loading = c.readHistorySnapshot("/sessions/s/history", 201);
  await h.settle();
  assert.equal(reads.length, 1, "the body reader is waiting for the first chunk");
  h.advance(7999);
  reads.shift()({ value: new TextEncoder().encode('[{"role":"user","content":"one"},'), done: false });
  await h.settle();
  // The chunk reset the idle deadline; the old 8s timer must not fire.
  h.advance(7000);
  reads.shift()({ value: new TextEncoder().encode('{"role":"assistant","content":"two"}]'), done: false });
  await h.settle();
  reads.shift()({ done: true });
  const snapshot = await loading;
  assert.equal(snapshot.messages.length, 2);
  assert.equal(snapshot.histTotal, 2);
  assert.equal(h.timers.size, 0, "the deadline is cleared once the body settles");
});

test("weak-network: stale follow backs off while running and a wake resets it", () => {
  const h = weakNetworkHarness(), c = h.c;
  let probes = 0;
  c.staleSession = "s";
  c.staleTimer = null;
  c.reloadStale = () => { probes++; };
  c.startStaleFollow();
  assert.equal(probes, 1, "starting the follow probes immediately");
  c.staleSkip = 2;
  c.staleFollowTick(); c.staleFollowTick();
  assert.equal(probes, 1, "backed-off ticks skip the request");
  c.staleFollowTick();
  assert.equal(probes, 2, "the tick after the backoff probes again");
  c.staleSkip = 3;
  c.wakeStaleFollow();
  assert.equal(probes, 3, "a lifecycle wake probes immediately");
  assert.equal(c.staleSkip, 0, "a wake resets the backoff");
  c.stopStaleFollow();
});

test("weak-network: a running turn samples confirm every tick while an idle page backs off", async () => {
  const h = weakNetworkHarness(), c = h.c;
  h.route("/sessions/s/confirm", () => h.reply({ running: true, turn: 9, pending: null }));
  c.ensureConfirmPoll();
  await h.confirmTick();
  await h.settle();
  await h.confirmTick();
  await h.settle();
  assert.equal(h.reads("/sessions/s/confirm").length, 2, "a running turn keeps the two-second cadence");
  h.route("/sessions/s/confirm", () => h.reply({ running: false }));
  await h.confirmTick(); // observes idle
  await h.settle();
  const idleReads = h.reads("/sessions/s/confirm").length;
  await h.confirmTick(); // skipped tick
  await h.settle();
  assert.equal(h.reads("/sessions/s/confirm").length, idleReads, "an idle page skips ticks");
  await h.confirmTick(); // next scheduled sample
  await h.settle();
  assert.equal(h.reads("/sessions/s/confirm").length, idleReads + 1, "the idle sample resumes after the skipped tick");
  c.stopConfirmPoll();
});

test("idle confirm discovery refreshes the proxy badge when another client finishes between polls", async () => {
  const h = weakNetworkHarness({ realConfig: true }), c = h.c;
  const badge = { textContent: "", hidden: true }, lookup = c.$;
  c.$ = (id) => id === "proxybadge" ? badge : lookup(id);
  let cfg = { proxy: { backend: "traecli", model: "direct-model" } };
  h.route("/sessions/s/config", () => h.reply(cfg));
  h.route("/sessions/s/confirm", () => h.reply({ running: false }));
  await c.loadSessionConfig({ teamOnly: true });
  assert.equal(badge.textContent, "proxy 模式 · traecli · direct-model");
  assert.equal(badge.hidden, false);

  c.ensureConfirmPoll();
  await h.confirmTick();
  await h.settle();
  assert.equal(h.reads("/sessions/s/config").length, 2);
  cfg = {};
  await h.confirmTick();
  assert.equal(h.reads("/sessions/s/config").length, 2, "the skipped idle tick sends no request");
  await h.confirmTick();
  await h.settle();
  assert.equal(h.reads("/sessions/s/config").length, 3);
  assert.equal(badge.textContent, "");
  assert.ok(badge.hidden);
  c.stopConfirmPoll();
});

test("weak-network: an active stale follow no longer pins confirm polling to every tick", async () => {
  const h = weakNetworkHarness(), c = h.c;
  h.route("/sessions/s/confirm", () => h.reply({ running: false }));
  c.staleSession = "s";
  c.ensureConfirmPoll();
  await h.confirmTick();
  await h.settle();
  const reads = h.reads("/sessions/s/confirm").length;
  assert.equal(reads, 1);
  await h.confirmTick();
  await h.settle();
  assert.equal(h.reads("/sessions/s/confirm").length, reads, "a black-holed stale follow backs off with the idle page");
  c.stopConfirmPoll();
});

test("weak-network: resume retires overdue replay headers before the running sample", async () => {
  const h = weakNetworkHarness({ headersOnly: true }), status = h.defer();
  h.route("/sessions/s/confirm", () => status.promise);
  const first = h.c.attachEvents();
  h.elapse(25000); // Suspend watchdog callbacks, as a backgrounded page can.
  const resume = h.c.resumeSync();
  assert.equal(h.requests[0].signal.aborted, true, "resume enforces wall time before entering the network wait");
  assert.equal(h.requests.length, 1, "do not reattach before a fresh running sample");
  status.resolve(h.reply({ running: true, turn: 17 }));
  await Promise.all([first, resume]);
  assert.equal(h.requests.length, 2);
  assert.equal(h.c.eventAbort.signal, h.requests[1].signal, "obsolete cleanup cannot clear the replacement");
  assert.equal(h.requests[1].signal.aborted, false);
  h.c.abortEvents();
});

test("weak-network: busy resume coalesces online, pageshow and Refresh into one rerun", async () => {
  const h = weakNetworkHarness(), first = h.defer();
  let confirms = 0;
  h.route("/sessions/s/confirm", () => ++confirms === 1 ? first.promise : h.reply({ running: true, turn: 17 }));
  h.fireEvent("online");
  h.fireEvent("pageshow");
  h.refresh.onclick();
  h.fireEvent("online");
  first.resolve(h.reply({ running: true, turn: 17 }));
  await h.settle();
  assert.equal(confirms, 2, "events arriving after the first pass starts request one subsequent pass");
  assert.equal(h.effects.filter((effect) => effect === "refresh").length, 1);
  assert.equal(h.effects.filter((effect) => effect === "groups").length, 1);
  assert.equal(h.requests.length, 1, "both samples share the healthy replacement replay");
  assert.equal(h.c.resumeBusy, false);
  h.c.abortEvents();
});

test("weak-network: a queued lifecycle wake survives a confirm deadline", async () => {
  const h = weakNetworkHarness(), stalled = h.defer();
  let confirms = 0;
  h.route("/sessions/s/confirm", () => ++confirms === 1 ? stalled.promise : h.reply({ running: true, turn: 17 }));
  h.fireEvent("online");
  h.fireEvent("pageshow");
  assert.equal(h.c.resumeBusy, true);
  assert.equal(confirms, 1);
  h.advance(7000);
  await h.settle();
  assert.equal(confirms, 2, "the queued pass samples the recovered route without another event");
  assert.equal(h.reads("/sessions/s/confirm")[0].signal.aborted, true);
  assert.equal(h.c.resumeBusy, false);
  assert.equal(h.requests.length, 1);
  h.c.abortEvents();
});

test("weak-network: resume restores picks so a model changed on another device appears", async () => {
  const h = weakNetworkHarness();
  h.route("/sessions/s/confirm", () => h.reply({ running: false }));
  await h.c.resumeSync();
  assert.ok(
    h.effects.includes("picks"),
    "a foreground wake must re-read the model/agent/effort picks, not only team fields",
  );
  h.c.abortEvents();
});

test("weak-network: cold boot recovers the saved session after healthz timeout", async () => {
  const h = weakNetworkHarness({ cold: true }), health = h.defer(), status = h.defer();
  h.route("/healthz", () => health.promise);
  h.route("/sessions/s/confirm", () => status.promise);
  const boot = h.c.boot();
  h.advance(5000);
  await h.settle();
  assert.equal(h.c.booted, true, "a silent liveness probe cannot strand cold boot");
  assert.equal(h.reads("/healthz")[0].signal.aborted, true);
  assert.equal(h.reads("/sessions/s/history").length, 1);
  assert.equal(h.reads("/sessions/s/confirm").length, 1);
  assert.ok(!h.effects.includes("skills") && !h.effects.includes("groups"), "catalogs cannot precede current-session recovery");
  status.resolve(h.reply({ running: true, turn: 17 }));
  await boot;
  assert.equal(h.c.bootComplete, true);
  assert.equal(h.requests.length, 1);
  assert.ok(h.effects.includes("groups") && h.effects.includes("skills"));
  h.c.abortEvents();
});

test("weak-network: cold info body timeout retries in ten seconds without holding resume", async () => {
  const h = weakNetworkHarness({ cold: true }), oldInfo = h.defer();
  let infos = 0;
  h.route("/info", () => ++infos === 1
    ? { ...h.reply({}), json: () => oldInfo.promise }
    : h.reply({ model: "recovered metadata" }));
  const boot = h.c.boot();
  await h.settle();
  assert.equal(h.requests.length, 1, "the session reattaches before the initial info body arrives");
  await boot;
  assert.equal(h.c.resumeBusy, false);
  assert.ok(!h.effects.includes("picks"), "picks still depend on the options from info");
  h.advance(5000);
  await h.settle();
  assert.equal(h.reads("/info")[0].signal.aborted, true);
  assert.equal(h.info.textContent, "offline — retrying…");
  h.advance(9999);
  assert.equal(infos, 1);
  h.advance(1);
  await h.settle();
  assert.equal(infos, 2);
  assert.match(h.info.textContent, /recovered metadata/);
  assert.ok(h.effects.includes("picks"));
  oldInfo.resolve({ model: "expired metadata" });
  await h.settle();
  assert.match(h.info.textContent, /recovered metadata/);
  assert.equal(h.requests.length, 1);
  h.c.abortEvents();
});

test("weak-network: successful status reattaches silent replay without a lifecycle event", async () => {
  const h = weakNetworkHarness(), first = h.c.attachEvents();
  await h.settle();
  h.elapse(15000);
  await h.frame(": keep-alive\n\n");
  h.elapse(24999);
  await h.confirmTick();
  assert.equal(h.requests.length, 1, "a recent heartbeat keeps the old attachment healthy");
  assert.equal(h.requests[0].signal.aborted, false);
  await h.frame(""); // An empty read is not a heartbeat.
  h.elapse(1);
  await h.confirmTick();
  await h.settle();
  assert.equal(h.requests[0].signal.aborted, true);
  assert.equal(h.requests.length, 2, "foreground status alone triggers a replacement");
  assert.equal(h.c.eventAbort.signal, h.requests[1].signal);
  assert.ok(h.calls.every(({ method }) => method === "GET"), "recovery never retries a write");
  h.c.abortEvents();
  await first;
});

for (const wake of ["online", "visibilitychange"]) {
  test(`weak-network audit P2-1: ${wake} retires the status read from before a drop`, async () => {
    const h = weakNetworkHarness(), oldStatus = h.defer();
    let attempts = 0;
    h.route("/sessions/s/confirm", () => ++attempts === 1 ? oldStatus.promise : h.reply({ running: false }));
    const replay = h.c.attachEvents();
    await h.settle();
    const priorResume = h.c.resumeSync();
    assert.equal(attempts, 1);
    if (wake === "online") {
      h.c.navigator.onLine = false;
      h.fireEvent("offline");
      h.c.navigator.onLine = true;
    } else {
      h.c.document.visibilityState = "hidden";
      h.fireEvent(wake);
      h.c.document.visibilityState = "visible";
    }
    h.fireEvent(wake);
    await h.settle();
    assert.equal(attempts, 2, "the fresh route is sampled before the old read's deadline");
    assert.equal(h.reads("/sessions/s/confirm")[0].signal.aborted, true);
    assert.equal(h.c.turnRunning, false);
    assert.equal(h.requests[0].signal.aborted, true, "the fresh idle sample retires the old replay");
    assert.equal(h.histories.at(-1)?.messages.at(-1).content, "saved answer");
    await Promise.all([priorResume, replay]);
    oldStatus.resolve(h.reply({ running: true, pending: { id: 1, prompt: "obsolete", token: "old" } }));
    await h.settle();
    assert.equal(h.c.turnRunning, false, "an old response cannot revive the finished turn");
    assert.deepEqual(h.questions, []);
  });
}

test("weak-network audit P2-2: timed-out config cannot clear picks and retries the full config", async () => {
  const h = weakNetworkHarness({ cold: true, realConfig: true }), oldConfig = h.defer();
  const path = "/sessions/s/config", saved = { model: "saved-model", agent: "saved-agent", reasoning_effort: "high" };
  let reads = 0;
  h.route("/info", () => h.reply({ models: [{ id: "saved-model" }], agents: ["saved-agent", "new-agent"], efforts: ["high"] }));
  h.route(path, ({ method }) => {
    if (method === "POST") return h.reply(saved);
    if (++reads === 1) return { ...h.reply(saved), json: () => oldConfig.promise };
    if (reads === 2) return Promise.reject(new Error("still disconnected"));
    return h.reply(saved);
  });
  const writes = () => h.reads(path).filter(({ method }) => method === "POST");
  await h.c.boot();
  assert.equal(reads, 1);
  h.advance(5000);
  await h.settle();
  assert.equal(h.reads(path)[0].signal.aborted, true);
  h.picks.oagent.value = "new-agent";
  h.c.savePick();
  assert.equal(writes().length, 0, "a change cannot post blank model or effort before the full config is known");
  h.advance(999);
  assert.equal(reads, 1, "the config failure backs off instead of spinning");
  h.advance(1);
  await h.settle();
  assert.equal(reads, 2, "the full read automatically retries in the foreground");
  h.c.document.visibilityState = "hidden";
  h.fireEvent("visibilitychange");
  h.advance(8000);
  await h.settle();
  assert.equal(reads, 2, "hidden retries are paused");
  h.c.navigator.onLine = false;
  h.fireEvent("offline");
  h.c.document.visibilityState = "visible";
  h.fireEvent("visibilitychange");
  await h.settle();
  assert.equal(reads, 2, "a visible but offline page does not retry");
  h.c.navigator.onLine = true;
  h.fireEvent("online");
  await h.settle();
  assert.equal(reads, 3, "reconnect immediately retries the full read once");
  oldConfig.resolve({ model: "", agent: "", reasoning_effort: "" });
  await h.settle();
  assert.deepEqual(Object.values(h.picks).map(({ value }) => value), Object.values(saved));
  h.picks.oagent.value = "new-agent";
  h.c.savePick();
  assert.deepEqual(writes().map(({ body }) => body), [{ ...saved, agent: "new-agent" }]);
  h.c.abortEvents();
});

test("weak-network audit P3-1: cold history still commits when the stale follow starts", async () => {
  const h = weakNetworkHarness({ cold: true, realHistory: true }), history = h.defer(), follow = h.defer();
  h.route("/sessions/s/confirm", () => h.reply({ remote: "42", running: false }));
  h.route("/sessions/s/history", ({ search }) => search === "?limit=41&meta=transcript" ? follow.promise : history.promise);
  const boot = h.c.boot();
  await h.settle();
  assert.equal(h.reads("/sessions/s/history")[0]?.search, "?limit=801&meta=transcript");
  assert.equal(h.c.staleSession, "s", "the status read started the stale follower before history arrived");
  history.resolve(h.reply([{ role: "assistant", content: "cold snapshot answer" }]));
  await boot;
  assert.equal(h.root.querySelector(".msg.asst.md")?.textContent, "cold snapshot answer");
  assert.equal(h.reads("/sessions/s/history").length, 1, "the follower leaves the pending transcript read in charge");
  h.c.stopStaleFollow();
});

test("weak-network audit P3-2: Refresh shares a pending cold-start history read", async () => {
  const h = weakNetworkHarness({ cold: true }), history = h.defer();
  h.route("/sessions/s/confirm", () => h.reply({ running: false }));
  h.route("/sessions/s/history", () => history.promise);
  const boot = h.c.boot();
  await h.settle();
  assert.equal(h.reads("/sessions/s/history").length, 1);
  h.refresh.onclick();
  history.resolve(h.reply([{ role: "assistant", content: "cold snapshot answer" }]));
  await boot;
  await h.settle();
  assert.equal(h.reads("/sessions/s/history").length, 1, "initial sync already fetched the requested transcript");
  assert.equal(h.effects.filter((effect) => effect === "refresh").length, 1);
  await h.refresh.onclick();
  assert.equal(h.reads("/sessions/s/history").length, 2, "a later Refresh still reads the transcript again");
});

test("weak-network audit P3-3: info retry pauses hidden or offline and wakes promptly", async () => {
  const h = weakNetworkHarness();
  let attempts = 0;
  h.route("/info", () => ++attempts < 3 ? Promise.reject(new Error("unreachable")) : h.reply({ model: "recovered" }));
  await h.c.loadInfo();
  assert.equal(h.info.textContent, "offline — retrying…");
  h.c.document.visibilityState = "hidden";
  h.fireEvent("visibilitychange");
  h.advance(10000);
  await h.settle();
  assert.equal(attempts, 1, "an already-armed retry cannot read while hidden");
  h.c.navigator.onLine = false;
  h.fireEvent("offline");
  h.c.document.visibilityState = "visible";
  h.fireEvent("visibilitychange");
  h.advance(10000);
  await h.settle();
  assert.equal(attempts, 1, "becoming visible offline cannot read info");
  h.c.navigator.onLine = true;
  h.fireEvent("online");
  await h.settle();
  assert.equal(attempts, 2, "online retries without waiting for the next timer");
  h.c.navigator.onLine = false; // The timer also checks when no offline event arrives.
  h.advance(10000);
  await h.settle();
  assert.equal(attempts, 2, "an already-armed retry cannot read while offline");
  h.c.document.visibilityState = "hidden";
  h.fireEvent("visibilitychange");
  h.c.navigator.onLine = true;
  h.c.document.visibilityState = "visible";
  h.fireEvent("visibilitychange");
  await h.settle();
  assert.equal(attempts, 3, "foregrounding also retries without waiting for the next timer");
  assert.match(h.info.textContent, /recovered/);
  h.c.abortEvents();
});

test("a collapsed fold hides its task rows even though they set their own display", () => {
  // The task row list carries `display:flex` so rows stay readable while the
  // fold is open. An author display also beats the engine's collapsed-content
  // default, which left the subagent card looking uncollapsible. The rows are
  // siblings of <details> inside the message card, so the rule needs the
  // general sibling combinator rather than a child one.
  assert.match(html, /\.msg details:not\(\[open\]\) ~ \.task-output \{ display:none; \}/);
  // The turn rate footer lives inside the same fold on restored turns, so the
  // narrowing above must not be widened into a blanket child rule.
  assert.doesNotMatch(html, /details:not\(\[open\]\) > \*:not\(summary\)/);
});

test("the desktop settings row wraps instead of collapsing its inputs", () => {
  // Both inputs carry min-width:0 and every button refuses to shrink, so on a
  // narrow desktop window the token field used to collapse to a sliver and
  // could not be filled in; wrapping keeps the pair usable.
  assert.match(html, /#conn\.open \{ flex-wrap:wrap; \}/);
  assert.match(html, /#conn input \{ flex:1 1 260px; \}/);
  // Phones keep the single-line row: the override lives in the desktop query.
  const desktopStart = html.indexOf("@media (min-width:701px) {");
  assert.ok(desktopStart > 0, "desktop media query is present");
  assert.ok(html.indexOf("#conn.open { flex-wrap:wrap; }") > desktopStart,
    "the wrap rule sits inside the desktop media query");
});

for (const phone of [false, true]) for (const replay of [false, true]) {
  for (const status of ["cancelled", "truncated", "frame_loss", "interrupted"]) {
    test(`reasoning interruption survives phase completion and late rate updates (phone=${phone}, replay=${replay}, status=${status})`, () => {
      const h = replay ? replayHarness({ phone, realThinking: true }) : streamHarness({ phone, realThinking: true });
      const root = replay ? h.view.box : h.box;
      const text = "partial reasoning ending with `";
      h.emit("thinking", { text });
      h.emit("thinking_done", { status });
      const fold = executionRecords(root).find((card) => card.dataset.thinkingPhase === "true");
      assert.equal(fold.body.textContent, text);
      assert.equal(fold.dataset.thinkingStatus, status);
      assert.equal(fold.dataset.executionState, "interrupted");
      assert.match(fold.summary.textContent, /thinking · interrupted/);
      assert.equal(Boolean(fold.parentNode.classList?.contains("execution-items")), false);
      h.emit("rate", { phase: "reasoning", tokens: 12, elapsed_ms: 2000, approximate: true });
      assert.match(fold.summary.textContent, /thinking · interrupted/);
      assert.match(fold.summary.textContent, /tok/);
      assert.equal(fold.body.textContent, text);
    });
  }
  test(`reasoning loss creates an explicit empty interruption card (phone=${phone}, replay=${replay})`, () => {
    const h = replay ? replayHarness({ phone, realThinking: true }) : streamHarness({ phone, realThinking: true });
    const root = replay ? h.view.box : h.box;
    h.emit("thinking_done", { status: "frame_loss", dropped_frames: 3 });
    const folds = executionRecords(root).filter((card) => card.dataset.thinkingPhase === "true");
    assert.equal(folds.length, 1);
    assert.equal(folds[0].body.textContent, "");
    assert.equal(folds[0].dataset.executionState, "interrupted");
    assert.match(folds[0].summary.textContent, /interrupted \(text missing\)/);
  });
  test(`reasoning legacy empty close still completes normally (phone=${phone}, replay=${replay})`, () => {
    const h = replay ? replayHarness({ phone, realThinking: true }) : streamHarness({ phone, realThinking: true });
    const root = replay ? h.view.box : h.box;
    h.emit("thinking", { text: "complete reasoning" });
    h.emit("thinking_done", "");
    const fold = executionRecords(root).find((card) => card.dataset.thinkingPhase === "true");
    assert.equal(fold.dataset.executionState, "completed");
    assert.doesNotMatch(fold.summary.textContent, /interrupted/);
  });
}

test("reasoning interruption flushes the complete pending live tail", () => {
  const h = streamHarness({ realThinking: true });
  const first = "first reasoning line\n";
  const tail = "tail with unicode é🙂 and an unfinished `".repeat(300);
  h.emit("thinking", { text: first }, { paint: false });
  h.emit("thinking", { text: tail }, { paint: false });
  h.emit("thinking_done", { status: "truncated" });
  const fold = executionRecords(h.box).find((card) => card.dataset.thinkingPhase === "true");
  assert.equal(fold.body.textContent, first + tail);
  assert.match(fold.summary.textContent, /interrupted \(truncated\)/);
});

test("reasoning without a completion event stays interrupted before the next tool", () => {
  const h = streamHarness();
  h.emit("thinking", { text: "partial" });
  h.emit("tool", { id: "next", name: "read_file", phase: "started", arguments: "{}" });
  const fold = executionRecords(h.box).find((card) => card.dataset.thinkingPhase === "true");
  assert.equal(fold.dataset.executionState, "interrupted");
  assert.match(fold.summary.textContent, /thinking · interrupted/);
});

test("a finished thinking card restores its known completion after phase binding is lost", () => {
  const h = streamHarness();
  const cards = () => executionRecords(h.box);
  h.emit("thinking", { text: "one" });
  h.emit("thinking_done");
  const think = cards().find((card) => card.dataset.thinkingPhase === "true");
  assert.ok(think, "a reasoning phase renders a thinking card");
  // The close outcome is known even if a recovered phase binding is stale.
  // Preserve it when newer tool records prove this card is no longer running.
  think.dataset.executionState = think._executionState = "running";
  h.emit("tool", { id: "t1", name: "task_wait", phase: "started", arguments: "{}" });
  h.emit("tool", { id: "t1", name: "task_wait", phase: "finished", output: "ok" });
  assert.equal(think.dataset.executionState, "completed", "a later tool record proves the reasoning ended");
  assert.ok(think.parentNode.classList.contains("execution-items"),
    "the settled card joins the completed run instead of splitting it");
});

for (const phone of [false, true]) test(`completed tools merge in the event that finishes them without a paint (phone=${phone})`, () => {
  const h = streamHarness({ phone });
  for (let i = 0; i < 6; i++) {
    h.emit("tool", { id: "instant-" + i, name: "read_file", phase: "started", arguments: "{}" }, { paint: false });
    h.emit("tool", { id: "instant-" + i, name: "read_file", phase: "finished", ok: true, output: "source " + i }, { paint: false });
    const cards = executionRecords(h.box);
    assert.equal(cards.length, i + 1);
    assert.equal(cards.filter((card) => !card.parentNode.classList?.contains("execution-items")).length, 1,
      "all older finished tools merge before any paint, timer, next event or history refresh");
  }
  assert.deepEqual(Array.from(h.box.querySelectorAll(".execution-group"), (group) => group.querySelector("summary").textContent),
    ["Completed execution · 5"]);
});

for (const phone of [false, true]) for (const live of [false, true]) {
  test(`completed tools merge across a retained history seam without another event (phone=${phone}, live=${live})`, async () => {
    const calls = Array.from({ length: 5 }, (_, i) => ({
      id: "stored-" + i, type: "function", function: { name: "read_file", arguments: "{}" },
    }));
    const messages = [
      { role: "user", content: "review the comments" },
      { role: "assistant", content: "", tool_calls: calls },
      ...calls.map((call) => ({ role: "tool", tool_call_id: call.id, content: "source" })),
    ];
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    await c.loadHistory();
    const view = c.recoveredProgressView("s");
    view.box.className = live ? "turn" : "recovered";
    h.root.appendChild(view.box);
    if (live) c.turns.set("s", { box: view.box });
    else { c.eventSession = "s"; c.recoveredView = view; }
    for (let i = 0; i < 6; i++) {
      const event = { id: "fresh-" + i, name: "read_file", phase: "finished", arguments: "{}", output: "source " + i, ok: true };
      for (const [kind, value] of structuredFixtureEvents("tool", event)) {
        c.handleReplayEvent("s", kind, JSON.stringify(value), view);
      }
      const cards = executionRecords(h.root);
      assert.equal(cards.length, calls.length + i + 1, "no completed record is lost");
      assert.equal(cards.filter((card) => !card.parentNode.classList.contains("execution-items")).length, 1,
        "the finished event alone must merge every older completed card");
      await c.loadHistory();
      assert.equal(executionRecords(h.root).filter((card) => !card.parentNode.classList.contains("execution-items")).length, 1,
        "history refresh cannot expose previously merged cards");
    }
    const laterInput = c.document.createElement("div");
    laterInput.className = "msg user";
    laterInput.textContent = "a later request";
    h.root.appendChild(laterInput);
    c.attachLiveBox();
    assert.ok(h.root.children.indexOf(view.box) < h.root.children.indexOf(laterInput),
      "reattaching an already mounted older turn cannot move it below a later input");
    view.remove();
  });
}

for (const phone of [false, true]) for (const replay of [false, true]) {
  test(`mixed completed tools and thinking leave only the newest card outside (phone=${phone}, replay=${replay})`, () => {
    const h = replay ? replayHarness({ phone, realThinking: true }) : streamHarness({ phone, realThinking: true });
    const root = replay ? h.view.box : h.box;
    for (let i = 0; i < 14; i++) {
      h.emit("tool", { id: "read-" + i, name: "read_file", phase: "started", arguments: "{}" });
      h.emit("tool", { id: "read-" + i, name: "read_file", phase: "finished", ok: true, output: "source " + i });
    }
    h.emit("thinking", { text: "checking the sources" });
    h.emit("thinking_done", { status: "completed" });
    const cards = executionRecords(root);
    assert.equal(cards.length, 15, "folding preserves every original card");
    const ungrouped = cards.filter((card) => !String(card.parentNode.className || "").split(/\s+/).includes("execution-items"));
    assert.equal(ungrouped.length, 1, "tools and thinking share one latest-card boundary");
    assert.equal(ungrouped[0].dataset.thinkingPhase, "true");
    assert.deepEqual(Array.from(root.querySelectorAll(".execution-group"), (group) => group.querySelector("summary").textContent),
      ["Completed execution · 14"]);
  });
}

for (const phone of [false, true]) test(`a single recovered thinking card advances the stored execution tail (phone=${phone})`, async () => {
  const messages = [{ role: "user", content: "repair the findings" }];
  for (let i = 0; i < 14; i++) {
    messages.push({ role: "assistant", content: "", tool_calls: [{ id: "stored-" + i, function: { name: "read_file", arguments: "{}" } }] });
    messages.push({ role: "tool", tool_call_id: "stored-" + i, content: "source " + i, ok: true });
  }
  const h = retainedHistoryHarness(messages, { phone }), c = h.c;
  await c.loadHistory();
  const original = executionRecords(h.root);
  const pending = c.attachEvents();
  await h.settle();
  try {
    await h.frame('event: thinking\ndata: {"text":"checking the sources"}\n\n');
    await h.frame('event: thinking_done\ndata: {"status":"completed"}\n\n');
    const cards = executionRecords(h.root);
    assert.equal(cards.length, 15);
    const ungrouped = cards.filter((card) => !card.parentNode.classList.contains("execution-items"));
    assert.equal(ungrouped.length, 1, "the stored tail must not retain a second latest card at the recovery seam: "
      + JSON.stringify(Array.from(h.root.children, (node) => ({ cls: node.className, state: node._executionState,
        children: Array.from(node.children || [], (child) => ({ cls: child.className, state: child._executionState, hidden: child.hidden })) }))));
    assert.equal(ungrouped[0].dataset.thinkingPhase, "true");
    assert.ok(original.every((card) => cards.includes(card)), "recovery preserves the canonical card nodes");
    await c.loadHistory();
    const refreshed = executionRecords(h.root);
    assert.equal(refreshed.filter((card) => !card.parentNode.classList.contains("execution-items")).length, 1,
      "an identical history refresh cannot reopen the older stored tail");
    // History can arrive after the replay has already advanced to thinking.
    messages.push({ role: "assistant", content: "", tool_calls: [{ id: "late-stored", function: { name: "read_file", arguments: "{}" } }] });
    messages.push({ role: "tool", tool_call_id: "late-stored", content: "delayed source", ok: true });
    await c.loadHistory();
    const appended = executionRecords(h.root);
    assert.equal(appended.length, 16, "a delayed history append preserves both stored and recovered cards");
    assert.ok(original.every((card) => appended.includes(card)), "delayed refreshes retain the original canonical nodes");
    assert.equal(appended.filter((card) => !card.parentNode.classList.contains("execution-items")).length, 1,
      "a late persisted tool cannot reopen an older tail beside the recovered thinking");
  } finally {
    await h.frame("event: done\ndata: {}\n\n");
    await pending;
  }
});

for (const phone of [false, true]) {
  test(`recovered replay before history merges on the first refresh (phone=${phone})`, async () => {
    const calls = Array.from({ length: 27 }, (_, i) => ({
      id: "stored-" + i, type: "function", function: { name: "read_file", arguments: "{}" },
    }));
    const messages = [
      { role: "user", content: "review the comments" },
      { role: "assistant", content: "", tool_calls: calls },
      ...calls.map((call) => ({ role: "tool", tool_call_id: call.id, content: "ok" })),
      { role: "assistant", content: "", reasoning_content: "stored thought" },
    ];
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    c.eventSession = "s";
    const view = c.recoveredProgressView("s");
    c.recoveredView = view;
    const emit = (kind, value = {}) => c.handleReplayEvent("s", kind, JSON.stringify(value), view);
    emit("thinking_start");
    emit("thinking", { text: "recovered thought one" });
    emit("thinking_done", { status: "completed" });
    emit("tool", { id: "run-1", name: "execute_command", phase: "started", arguments: "{}" });
    emit("tool", { id: "run-1", name: "execute_command", phase: "finished", ok: true, output: "ok" });
    emit("thinking_start");
    emit("thinking", { text: "recovered thought two" });
    emit("thinking_done", { status: "completed" });
    emit("tool", { id: "run-2", name: "execute_command", phase: "started", arguments: "{}" });
    await c.loadHistory();
    const summaries = () => Array.from(h.root.querySelectorAll(".execution-group"),
      (group) => group.querySelector("summary").textContent);
    assert.deepEqual(summaries(), ["Completed execution · 31"],
      "loadHistory must merge every completed recovered record into the stored group on its first refresh");
    assert.equal(view.box.querySelectorAll(".execution-group").length, 0,
      "the recovered box must not expose a second execution group");
    const outside = executionRecords(view.box);
    assert.equal(outside.length, 1, "only the running recovered tool remains outside the stored group");
    assert.equal(outside[0].dataset.executionState, "running");
    assert.equal(view.box.querySelectorAll(".pending").length, 1, "the recovered activity status stays in the box");
    c.executionGroupsFor(h.root, true).sync();
    assert.deepEqual(summaries(), ["Completed execution · 31"],
      "a later root sync must not unmerge recovered completed records");
    assert.equal(executionRecords(view.box).length, 1);
    view.remove();
  });
}

for (const phone of [false, true]) {
  test(`history commit merges replay groups when it hides duplicate prose (phone=${phone})`, async () => {
    const prompt = "Review the logs";
    const narration = "I found a consistent pattern.";
    const messages = [{ role: "user", content: prompt }];
    const h = retainedHistoryHarness(messages, { phone, deferReplayPaint: true }), c = h.c;
    const fetchHistory = c.api;
    let resolveHistory;
    const historyBody = new Promise((resolve) => { resolveHistory = resolve; });
    c.api = async (url) => ({ ...await fetchHistory(url), json: () => historyBody });
    const loading = c.loadHistory(), attaching = c.attachEvents();
    const frame = (kind, value) => "event: " + kind + "\ndata: " + JSON.stringify(value) + "\n\n";
    const tool = (id, phase = "finished") => frame("tool", {
      id, name: "execute_command", phase, ok: true, output: id,
    });
    const summaries = () => Array.from(h.root.querySelectorAll(".execution-group"),
      (group) => group.querySelector("summary").textContent);
    await h.settle();
    try {
      const prose = frame("replace", { text: narration });
      await h.frame(tool("first") + tool("second") + prose.slice(0, -1));
      await h.frame("\n");
      h.fire(50);
      await h.frame(tool("third") + tool("fourth") + tool("latest", "started"));

      const { box } = c.recoveredView;
      const reply = box.querySelector(".msg.asst.md");
      const pending = box.querySelector(".pending");
      const records = executionRecords(box);
      const latest = records.at(-1);
      assert.equal(reply.hidden, false);
      assert.deepEqual(summaries(), ["Completed execution · 2", "Completed execution · 2"]);
      assert.equal(latest.dataset.executionState, "running");

      await h.frame(": keep-alive\n");
      messages.push({ role: "assistant", content: narration, message_id: 42 });
      resolveHistory(messages);
      await loading;

      assert.equal(reply.hidden, true, "the first history commit hides the replay copy");
      assert.deepEqual(summaries(), ["Completed execution · 4"],
        "the same history commit merges the two runs without another SSE frame or paint");
      const items = box.querySelector(".execution-items");
      assert.deepEqual(Array.from(items.children), records.slice(0, -1));
      assert.equal(latest.parentNode, box, "the running tool stays outside the merged group");
      assert.equal(pending.parentNode, box, "the activity status stays with the running tool");
      const user = h.root.querySelector(".msg.user");
      assert.equal(user.parentNode, h.root);
      assert.equal(user.textContent, prompt);
      const canonical = user.nextElementSibling;
      assert.equal(canonical.querySelector(".msg.asst.md").textContent, narration);
      assert.equal(canonical.nextElementSibling, box, "the persisted reply remains a transcript boundary");
    } finally {
      resolveHistory(messages);
      c.abortEvents();
      await Promise.all([loading, attaching]);
    }
  });
}

test("hidden replay answers do not split completed execution groups", () => {
  const h = streamHarness();
  for (let i = 1; i <= 8; i++) {
    h.emit("thinking", { text: "round " + i });
    h.emit("thinking_done");
    h.emit("tool", { id: "t" + i, name: "read_file", phase: "started", arguments: "{}" });
    h.emit("tool", { id: "t" + i, name: "read_file", phase: "finished", ok: true, output: "out" + i });
    if (i < 8) {
      // `reconcileHistory` hides a replay answer owned by canonical history but
      // leaves it mounted; invisible nodes must not separate completed work.
      const hidden = h.context.document.createElement("div");
      hidden.className = "msg asst md";
      hidden.hidden = true;
      const pending = Array.from(h.box.children).find((node) => node.classList?.contains("pending"));
      h.box.insertBefore(hidden, pending || h.box.lastElementChild);
    }
  }
  const groups = h.box.querySelectorAll(".execution-group");
  assert.deepEqual(Array.from(groups, (group) => group.querySelector("summary").textContent),
    ["Completed execution · 15"]);
});

function replaySeamMessages() {
  const calls = ["old-1", "old-2", "old-3"].map((id) => ({
    id, type: "function", function: { name: "read_file", arguments: "{}" },
  }));
  return [
    { role: "user", content: "Previous prompt" },
    { role: "assistant", content: "", tool_calls: calls },
    ...calls.map(({ id }) => ({ role: "tool", tool_call_id: id, content: id })),
  ];
}

function replaySeamFrame(kind, value = {}) {
  return "event: " + kind + "\ndata: " + JSON.stringify(value) + "\n\n";
}

function replaySeamTool(id, phase = "finished") {
  return replaySeamFrame("tool", { id, name: "execute_command", phase, ok: true, output: id });
}

for (const phone of [false, true]) test(`replay continues stored execution across an empty turn (phone=${phone})`, async () => {
  const h = retainedHistoryHarness(replaySeamMessages(), { phone }), { c, root } = h;
  await c.loadHistory();
  const stored = executionRecords(root);
  const group = root.querySelector(".execution-group"), body = group.querySelector(".execution-items");
  assert.deepEqual(Array.from(body.children), stored.slice(0, -1), "the stored tail starts outside the group");
  const empty = c.document.createElement("div");
  empty.className = "turn";
  root.appendChild(empty);

  const attaching = c.attachEvents();
  try {
    await h.settle();
    await h.frame(replaySeamTool("first-replayed"));
    const { box } = c.recoveredView;
    const [first] = executionRecords(box);
    await h.frame(replaySeamTool("latest-replayed"));

    assert.deepEqual(root.querySelectorAll(".execution-group").map((node) => node.querySelector("summary").textContent),
      ["Completed execution · 4"], "the replay extends the stored group before another history load");
    assert.equal(root.querySelector(".execution-group"), group);
    assert.deepEqual(Array.from(body.children), [...stored, first], "the stored tail and older replay card join in order");
    assert.deepEqual(executionRecords(box).map((card) => card.body.textContent), ["latest-replayed"]);
    assert.equal(empty.parentNode, root, "skipping the empty wrapper keeps its DOM slot");
    assert.equal(h.historyCalls.length, 1);
  } finally {
    c.abortEvents();
    await attaching;
  }
});

function delayReplayHistory(c, messages) {
  let startRead, release;
  const reading = new Promise((resolve) => { startRead = resolve; });
  const body = new Promise((resolve) => { release = () => resolve(messages); });
  c.api = async (url) => {
    assert.match(url, /^\/sessions\/s\/history\?limit=/);
    return { headers: { get: () => String(messages.length) }, json() { startRead(); return body; } };
  };
  return { reading, release };
}

for (const phone of [false, true]) for (const ending of ["abort", "done"]) {
  test(`replay ${ending} restores the last history card in order before the history body arrives (phone=${phone})`, async () => {
    const calls = ["A", "B"].map((id) => ({ id, function: { name: "read_file", arguments: "{}" } }));
    const messages = [
      { role: "user", content: "Question" },
      { role: "assistant", content: "", reasoning_content: "Thinking", tool_calls: calls },
      ...calls.map(({ id }) => ({ role: "tool", tool_call_id: id, content: id })),
    ];
    const completed = [...messages, { role: "assistant", content: "Final answer" }];
    const h = retainedHistoryHarness(messages, { phone }), { c, root } = h;
    await c.loadHistory();
    const cards = executionRecords(root);
    const order = () => descendants(root).flatMap((node) => {
      if (node.hidden || node.classList.contains("execution-group")) return [];
      if (node.body) return [node.body.textContent];
      return node.matches(".msg.user") || node.matches(".msg.asst.md") ? [node.textContent] : [];
    });
    const groups = () => root.querySelectorAll(".execution-items").map((items) =>
      items.children.map((card) => card.body.textContent));
    const initial = ["Question", "Thinking", "A", "B"];
    assert.deepEqual(order(), initial);
    assert.deepEqual(groups(), [["Thinking", "A"]]);

    let readBody, releaseBody;
    const reading = new Promise((resolve) => { readBody = resolve; });
    const body = new Promise((resolve) => { releaseBody = resolve; });
    const fetchHistory = c.api;
    c.api = async (url) => ({
      ...await fetchHistory(url), headers: { get: () => String(completed.length) },
      json() { readBody(); return body; },
    });
    const attaching = c.attachEvents();
    let loading;
    try {
      await h.settle();
      const { box } = c.recoveredView;
      await h.frame(replaySeamTool("replay-only") + replaySeamTool("running", "started"));
      assert.deepEqual(order(), [...initial, "replay-only", "running"]);
      assert.deepEqual(groups(), [["Thinking", "A", "B", "replay-only"]]);

      if (ending === "done") {
        await h.frame(replaySeamFrame("done"));
        loading = attaching;
      } else loading = c.loadHistory();
      await Promise.race([reading, loading.then(() => assert.fail("history did not wait for its response body"))]);
      if (ending === "abort") {
        c.abortEvents();
        await attaching;
      }
      assert.equal(box.parentNode, null);
      assert.deepEqual(order(), initial, "retiring replay preserves the order of the original history cards");
      assert.deepEqual(groups(), [["Thinking", "A"]], "B returns to the latest slot outside the group");

      releaseBody(completed);
      await loading;
      assert.deepEqual(order(), [...initial, "Final answer"]);
      assert.deepEqual(groups(), [["Thinking", "A", "B"]], "the persisted answer makes B eligible to fold again");
      assert.ok(executionRecords(root).every((card, index) => card === cards[index]), "the delayed append retains the canonical card nodes");
    } finally {
      releaseBody(completed);
      c.abortEvents();
      await attaching;
      await loading;
    }
  });
}

for (const phone of [false, true]) for (const [scenario, clippedPrompt, attachmentId] of [
  ["the retained tail lost its prompt metadata", false, true],
  ["the owning prompt was clipped from history", true, false],
  ["both the prompt and its replay frame were clipped", true, true],
]) {
  test(`replay stays before the next canonical prompt when ${scenario} (phone=${phone})`, async () => {
    const beforeNext = replaySeamMessages();
    const narration = "Reading the file.";
    beforeNext[1].content = narration;
    const call = beforeNext[1].tool_calls.at(-1);
    const nextPrompt = "Next prompt", nextResult = "New turn result";
    const messages = [...beforeNext,
      { role: "user", content: nextPrompt },
      { role: "assistant", content: narration, tool_calls: [call] },
      { role: "tool", tool_call_id: call.id, content: nextResult },
    ];
    const windowLimit = (phone ? 200 : 800) + 1;
    if (clippedPrompt) {
      // Fill the fetched window so it contains the first prompt while the
      // mounted window starts after it.
      messages.splice(1, 0, ...Array.from({ length: windowLimit - messages.length }, () => ({
        role: "internal_note", content: "",
      })));
    }
    messages.forEach((message, index) => { message.message_id = index + 1; });
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    const fetchHistory = c.api;
    c.api = async (url) => ({
      ...await fetchHistory(url), json: async () => messages.slice(-Number(new URL(url, "https://server").searchParams.get("limit"))),
    });
    if (attachmentId) {
      const fetchEvents = c.fetch;
      c.fetch = async (...args) => ({
        ...await fetchEvents(...args), headers: new Headers({ "x-replay-user-message-id": "1" }),
      });
    }
    const timeline = () => descendants(h.root).flatMap((node) => {
      if (node.matches(".msg.user")) return [node.textContent];
      return node.body && !node.classList.contains("execution-group") ? [node.body.textContent] : [];
    });
    const previous = [...(clippedPrompt ? [] : [beforeNext[0].content]), "old-1", "old-2", "old-3"];
    const later = [nextPrompt, nextResult];
    const replay = replaySeamFrame("tool", { id: call.id, name: call.function.name, phase: "finished", ok: true, output: call.id });
    const assertTimeline = (replayOnly = []) => {
      assert.deepEqual(timeline(), [...previous, ...replayOnly, ...later]);
      assert.deepEqual(visibleAssistantAnswers(h.root).map((node) => node.textContent), [narration, narration]);
      const records = executionRecords(h.root);
      assert.equal(records[2]._historyToolCall?.id, call.id, "the prior canonical row owns the replayed result");
      assert.equal(records.at(-1).parentNode, h.root, "the latest canonical result stays outside Completed execution");
      const group = h.root.querySelector(".execution-group");
      assert.deepEqual(Array.from(group.querySelector(".execution-items").children, (node) => node.body.textContent),
        ["old-1", "old-2", "old-3", ...replayOnly.slice(0, -1)]);
      assert.equal(group.summary.textContent, `Completed execution · ${replayOnly.length ? 4 : 3}`);
    };

    await c.loadHistory();
    assert.equal(h.root.querySelectorAll(".msg.user").length, clippedPrompt ? 1 : 2);
    const attaching = c.attachEvents();
    try {
      await h.settle();
      await h.frame(replaySeamFrame("delta", { delta: narration }) + replay);
      if (!attachmentId) await h.frame(replaySeamFrame("thinking_done", { status: "completed", user_message: { message_id: 1 } }));
      assertTimeline();
      const { box } = c.recoveredView;
      assert.equal(executionRecords(box).length, 0);
      assert.equal(box.nextElementSibling.textContent, nextPrompt);

      const replayOnly = ["replay-only-1", "replay-only-2"];
      await h.frame(replayOnly.map((id) => replaySeamTool(id)).join(""));
      assertTimeline(replayOnly);
      assert.equal(executionRecords(box).at(-1).parentNode, box, "the newest replay card also stays outside the group");

      messages.push({ role: "tool", tool_call_id: call.id, content: "Another new result", message_id: messages.length + 1 });
      later.push("Another new result");
      await c.loadHistory();
      await h.frame(replay);
      assertTimeline(replayOnly);
      assert.equal(box.nextElementSibling.textContent, nextPrompt);

      await h.frame(replaySeamFrame("done"));
      await attaching;
      assert.equal(box.parentNode, null);
      assertTimeline();
    } finally {
      c.abortEvents();
      await attaching;
    }
  });
}

for (const phone of [false, true]) for (const historyFirst of [true, false]) {
  const layout = `phone=${phone}, historyFirst=${historyFirst}`;

  test(`replay audit uses the canonical premise binding result and narration (${layout})`, async () => {
    const call = { id: "call_00000000000040008000000000000001", function: { name: "critical_premises", arguments: "{}" } };
    const narration = "I checked the evidence.";
    const bindingError = "Error: critical_premises binding failed: evidence must come from a completed earlier batch";
    const messages = [
      { role: "user", message_id: 1, content: "Check the premise" },
      { role: "assistant", message_id: 2, content: narration, tool_calls: [call] },
      { role: "tool", message_id: 3, tool_call_id: call.id, content: bindingError },
    ];
    const h = retainedHistoryHarness(messages, { phone }), { c, root } = h;
    const history = historyFirst ? null : delayReplayHistory(c, messages);
    const loading = c.loadHistory();
    if (historyFirst) await loading;
    const attaching = c.attachEvents();
    const cards = () => executionRecords(root).map((node) => [node._historyToolCall?.id, node.body.textContent]);
    const answers = () => visibleAssistantAnswers(root).map((node) => node.textContent);
    const output = '{"ok":true}';
    try {
      if (history) await Promise.race([history.reading, loading.then(() => assert.fail("history was not delayed"))]);
      await h.settle();
      await h.frame(replaySeamFrame("thinking_start", { user_message: { message_id: 1 } })
        + replaySeamFrame("tool", { id: call.id, ...call.function, phase: "started" })
        + replaySeamFrame("tool", { id: call.id, name: call.function.name, phase: "finished", ok: true, output })
        + replaySeamFrame("replace", { text: narration }));
      if (history) {
        assert.deepEqual(cards(), [[undefined, "Arguments\n{}\n\n" + output]], "replay shows the only available result");
        assert.deepEqual(answers(), [narration]);
        history.release();
        await loading;
      }
      assert.deepEqual({ cards: cards(), answers: answers() }, { cards: [[call.id, bindingError]], answers: [narration] });
      await c.loadHistory();
      assert.deepEqual({ cards: cards(), answers: answers() }, { cards: [[call.id, bindingError]], answers: [narration] });
    } finally {
      history?.release();
      c.abortEvents();
      await Promise.all([loading, attaching]);
    }
  });

  test(`replay audit preserves a terminal error through delayed history (${layout})`, async () => {
    const prompt = { role: "user", ...(historyFirst ? {} : { message_id: 1 }), content: "Failed prompt" };
    const saved = { role: "assistant", message_id: 2, content: "Saved before the failure." };
    const next = { role: "user", message_id: 3, content: "Next prompt" };
    const message = "Child terminated unexpectedly";
    const h = sessionIsolationHarness([prompt], phone), { c, root } = h;
    c.switchSession("other");
    c.switchSession("s");
    if (historyFirst) await c.loadHistory();
    else {
      const fetchEvents = c.fetch;
      c.fetch = async (...args) => ({
        ...await fetchEvents(...args), headers: new Headers({ "x-replay-user-message-id": "1" }),
      });
    }
    c.turnRunning = true;
    const history = delayReplayHistory(c, [prompt, saved, next]);
    const loading = historyFirst ? null : c.loadHistory();
    const attaching = c.attachEvents();
    const timeline = () => root.querySelectorAll(".msg").filter((node) => !node.hidden).map((node) => node.textContent);
    try {
      if (loading) await Promise.race([history.reading, loading.then(() => assert.fail("history was not delayed"))]);
      await h.settle();
      await h.frame(replaySeamFrame("error", { error: message }));
      await Promise.race([history.reading, attaching.then(() => assert.fail("terminal history was not delayed"))]);
      const error = root.querySelector(".msg.err");
      assert.equal(error?.textContent, message, "the failure arrives before the history body");
      assert.equal(c.eventStreamFailed, true);

      history.release();
      await Promise.all([loading, attaching]);
      const expected = [prompt.content, saved.content, message, next.content];
      assert.deepEqual(timeline(), expected);
      assert.equal(root.querySelector(".msg.err"), error);
      assert.equal(error.dataset.taskReset, "true");
      assert.equal(c.eventStreamFailed, true);
      await c.loadHistory();
      assert.deepEqual(timeline(), expected, "a refresh leaves one diagnostic before the next prompt");
      c.switchSession("other");
      assert.equal(root.querySelector(".msg.err"), null, "the diagnostic belongs to the previous transcript");
    } finally {
      history.release();
      c.abortEvents();
      await Promise.all([loading, attaching]);
    }
  });

  test(`replay audit aligns a clipped thought before identical legacy calls (${layout})`, async () => {
    const call = { id: "shared-call", function: { name: "read_file", arguments: "{}" } };
    const output = "Same file contents";
    const first = "Use the file to check the first assumption.";
    const tail = "check the first assumption.";
    const second = "Re-read the file to check a second assumption.";
    const messages = [{ role: "user", content: "Check both assumptions" }];
    for (const reasoning of [first, second]) messages.push(
      { role: "assistant", content: "", reasoning_content: reasoning, tool_calls: [call] },
      { role: "tool", tool_call_id: call.id, content: output },
    );
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    if (historyFirst) await c.loadHistory();
    const attaching = c.attachEvents();
    const round = (text) => replaySeamFrame("thinking", { text })
      + replaySeamFrame("thinking_done", { status: "completed" })
      + replaySeamFrame("tool", { id: call.id, ...call.function, phase: "started" })
      + replaySeamFrame("tool", { id: call.id, name: call.function.name, phase: "finished", ok: true, output });
    const records = () => executionRecords(h.root).map((node) => node.body.textContent);
    try {
      await h.settle();
      await h.frame(round(tail));
      await h.frame(replaySeamFrame("thinking_start") + round(second));
      if (!historyFirst) await c.loadHistory();
      const beforeRefresh = records();
      await c.loadHistory();
      const canonical = [first, output, second, output];
      assert.deepEqual({ beforeRefresh, afterRefresh: records() }, { beforeRefresh: canonical, afterRefresh: canonical });
      assert.equal(executionRecords(c.recoveredView.box).length, 0);
    } finally {
      c.abortEvents();
      await attaching;
    }
  });

  test(`replay ownership keeps an earlier result before the next prompt (${layout})`, async () => {
    const call = { id: "first-result", function: { name: "read_file", arguments: "{}" } };
    const messages = [{ role: "user", message_id: 1, content: "First prompt" }];
    const later = [
      { role: "assistant", message_id: 2, content: "", tool_calls: [call] },
      { role: "tool", message_id: 3, tool_call_id: call.id, content: call.id },
      { role: "user", message_id: 4, content: "Next prompt" },
    ];
    if (historyFirst) messages.push(...later);
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    await c.loadHistory();
    const attaching = c.attachEvents();
    const order = () => descendants(h.root).flatMap((node) => {
      if (node.classList.contains("user")) return [node.textContent];
      return node.body && !node.classList.contains("execution-group") ? [node.body.textContent] : [];
    });
    try {
      await h.settle();
      await h.frame(replaySeamFrame("thinking_start", { user_message: { message_id: 1 } })
        + replaySeamFrame("tool", { id: call.id, name: call.function.name, phase: "finished", ok: true, output: call.id }));
      if (!historyFirst) {
        assert.deepEqual(order(), ["First prompt", "first-result"]);
        messages.push(...later);
        await c.loadHistory();
      }
      assert.deepEqual(order(), ["First prompt", "first-result", "Next prompt"]);
      assert.equal(c.recoveredView.box.nextElementSibling, h.root.querySelectorAll(".msg.user")[1]);
      assert.equal(executionRecords(c.recoveredView.box).length, 0);
      assert.equal(executionRecords(h.root)[0]._historyToolCall?.messageId, 3);
    } finally {
      c.abortEvents();
      await attaching;
    }
  });

  test(`replayed error stays with its prompt (${layout})`, async () => {
    const messages = [{ role: "user", message_id: 1, content: "Old prompt" }];
    const next = { role: "user", message_id: 2, content: "Next prompt" };
    if (historyFirst) messages.push(next);
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    const fetchEvents = c.fetch;
    c.fetch = async (...args) => ({
      ...await fetchEvents(...args), headers: new Headers({ "x-replay-user-message-id": "1" }),
    });
    c.addMsg = (role, text, cls, parent = h.root) => {
      const row = c.document.createElement("div");
      row.className = "msg " + cls; row.textContent = text;
      return parent.appendChild(row);
    };
    await c.loadHistory();
    const attaching = c.attachEvents();
    try {
      await h.settle();
      if (!historyFirst) {
        messages.push(next);
        await c.loadHistory();
      }
      const { box } = c.recoveredView;
      const nextPrompt = h.root.querySelectorAll(".msg.user")[1];
      assert.equal(box.nextElementSibling, nextPrompt, "the response header anchors the recovered turn");
      await h.frame(replaySeamFrame("error", { error: "Old turn failed" }));
      await attaching;
      assert.deepEqual(h.root.querySelectorAll(".msg").map((node) => node.textContent),
        ["Old prompt", "Old turn failed", "Next prompt"]);
      assert.equal(h.root.querySelector(".msg.err").dataset.taskReset, "true");
      assert.equal(c.eventStreamFailed, true);
      assert.equal(box.parentNode, null);
    } finally {
      c.abortEvents();
      await attaching;
    }
  });

  test(`replay ownership deduplicates thinking for a tool-free answer (${layout})`, async () => {
    const suffix = "The second explanation is sufficient.";
    const reasoning = "Compare the two explanations. " + suffix;
    const messages = [
      { role: "user", message_id: 1, content: "Explain the result" },
      { role: "assistant", message_id: 2, content: "Here is the explanation.", reasoning_content: reasoning },
    ];
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    if (historyFirst) await c.loadHistory();
    const attaching = c.attachEvents();
    const thoughts = () => executionRecords(h.root).map((node) => node.body.textContent);
    try {
      await h.settle();
      await h.frame(replaySeamFrame("thinking", { text: suffix })
        + replaySeamFrame("thinking_done", { status: "completed" }));
      if (!historyFirst) {
        assert.deepEqual(thoughts(), [suffix]);
        await c.loadHistory();
      }
      assert.deepEqual(thoughts(), [reasoning], "the stored answer keeps the full thinking body");
      assert.equal(executionRecords(c.recoveredView.box).length, 0);

      await h.frame(replaySeamFrame("thinking_start", { user_message: { message_id: 3 } }));
      assert.deepEqual(thoughts(), [reasoning, suffix], "later prompt metadata restores provisionally matched thinking");
    } finally {
      c.abortEvents();
      await attaching;
    }
  });

  test(`replay reconciliation leaves the newest completed card visible (${layout})`, async () => {
    const h = retainedHistoryHarness(replaySeamMessages(), { phone }), c = h.c;
    if (historyFirst) await c.loadHistory();
    const attaching = c.attachEvents();
    try {
      await h.settle();
      await h.frame(replaySeamTool("replayed-result"));
      if (!historyFirst) await c.loadHistory();

      const records = () => executionRecords(h.root);
      const groups = () => Array.from(h.root.querySelectorAll(".execution-group"));
      const [group] = groups();
      assert.deepEqual(groups().map((node) => node.querySelector("summary").textContent), ["Completed execution · 3"]);
      assert.deepEqual(records().map((node) => node.body.textContent), ["old-1", "old-2", "old-3", "replayed-result"]);
      assert.deepEqual(Array.from(group.querySelector(".execution-items").children), records().slice(0, -1));
      const latest = records().at(-1);
      assert.equal(latest.parentNode, c.recoveredView.box);
      await c.loadHistory();
      assert.equal(latest.parentNode, c.recoveredView.box, "refresh preserves the latest visible card");

      await h.frame(replaySeamTool("next-result"));
      assert.deepEqual(groups().map((node) => node.querySelector("summary").textContent), ["Completed execution · 4"]);
      assert.equal(latest.parentNode, groups()[0].querySelector(".execution-items"));
      assert.equal(records().at(-1).parentNode, c.recoveredView.box);
    } finally {
      c.abortEvents();
      await attaching;
    }
  });

  test(`replay reconciliation shows persisted tool-round thinking once (${layout})`, async () => {
    const reasoning = "Check the cached result.";
    const call = { id: "cached-file", function: { name: "read_file", arguments: "{}" } };
    const messages = [
      { role: "user", message_id: 1, content: "Check the file" },
      { role: "assistant", message_id: 2, content: "", reasoning_content: reasoning, tool_calls: [call] },
      { role: "tool", message_id: 3, tool_call_id: call.id, content: "File contents" },
    ];
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    if (historyFirst) await c.loadHistory();
    const attaching = c.attachEvents();
    const think = replaySeamFrame("thinking", { text: "Check the " })
      + replaySeamFrame("thinking", { text: "cached result." })
      + replaySeamFrame("thinking_done", { status: "completed" });
    const result = (id, output) => replaySeamFrame("tool", {
      id, name: call.function.name, phase: "started", arguments: call.function.arguments,
    }) + replaySeamFrame("tool", { id, name: call.function.name, phase: "finished", ok: true, output });
    const bodies = () => executionRecords(h.root).map((node) => node.body.textContent);
    try {
      await h.settle();
      await h.frame(replaySeamFrame("thinking_start", { user_message: { message_id: 1 } })
        + think + result(call.id, "File contents"));
      if (!historyFirst) await c.loadHistory();
      assert.deepEqual(bodies(), [reasoning, "File contents"], "canonical history owns the thought and the result");
      assert.equal(executionRecords(c.recoveredView.box).length, 0);
      const storedThinking = executionRecords(h.root)[0];

      await h.frame(replaySeamFrame("thinking_start") + think + result("next-file", "Next file"));
      assert.deepEqual(bodies(), [reasoning, "File contents", reasoning, "Arguments\n{}\n\nNext file"],
        "a later round can produce the same thought while history is stale");
      messages.push(
        { role: "assistant", message_id: 4, content: "", reasoning_content: reasoning, tool_calls: [{ ...call, id: "next-file" }] },
        { role: "tool", message_id: 5, tool_call_id: "next-file", content: "Next file" },
      );
      await c.loadHistory();
      assert.deepEqual(bodies(), [reasoning, "File contents", reasoning, "Next file"]);
      assert.equal(executionRecords(h.root)[0], storedThinking, "an append preserves the canonical thinking node");
      assert.equal(executionRecords(c.recoveredView.box).length, 0);
    } finally {
      c.abortEvents();
      await attaching;
    }
  });

  test(`retained replay reconciles a thinking suffix with its full history (${layout})`, async () => {
    const prefix = "To avoid opening the wrong file, ";
    const suffix = "read the cached result first.";
    const call = { id: "cached-file", function: { name: "read_file", arguments: "{}" } };
    const output = "File contents";
    const messages = [
      { role: "user", content: "Check the file" },
      { role: "assistant", content: "", reasoning_content: prefix + suffix, tool_calls: [call] },
      { role: "tool", tool_call_id: call.id, content: output },
    ];
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    if (historyFirst) await c.loadHistory();
    const attaching = c.attachEvents();
    const records = () => executionRecords(h.root);
    const bodies = () => records().map((node) => node.body.textContent);
    try {
      await h.settle();
      await h.frame(replaySeamFrame("thinking", { text: "read the " })
        + replaySeamFrame("thinking", { text: "cached result first." })
        + replaySeamFrame("thinking_done", { status: "completed" })
        + replaySeamFrame("tool", { id: call.id, name: call.function.name, phase: "finished", ok: true, output }));
      if (!historyFirst) {
        assert.deepEqual(bodies(), [suffix, output], "the retained thought is visible while history is loading");
        await c.loadHistory();
      }
      assert.deepEqual(bodies(), [prefix + suffix, output], "history preserves the full thought and owns the result");
      assert.equal(executionRecords(c.recoveredView.box).length, 0);
      assert.equal(records().at(-1).parentNode.classList.contains("execution-items"), false);
    } finally {
      c.abortEvents();
      await attaching;
    }
  });

  test(`retained replay reconciles a thinking suffix after an older task finish (${layout})`, async () => {
    const suffix = "read the cached result first.";
    const reasoning = "To avoid opening the wrong file, " + suffix;
    const taskCall = { id: "finished-task", function: { name: "task_wait", arguments: "{}" } };
    const taskPreview = "Worker result:";
    const taskOutput = taskPreview + " Cache updated.";
    const task = structuredTask("finished-worker", 5000, { active: false, status: "completed", output: "Cache updated." });
    const taskReport = { ...structuredSubagents([task]).task_report, operation: "task_wait", snapshot: false };
    const call = { id: "cached-file", function: { name: "read_file", arguments: "{}" } };
    const output = "File contents";
    const messages = [
      { role: "user", message_id: 1, content: "Check the file" },
      { role: "assistant", message_id: 2, content: "", tool_calls: [taskCall] },
      { role: "tool", message_id: 3, tool_call_id: taskCall.id, content: taskOutput, task_report: taskReport },
      { role: "assistant", message_id: 4, content: "", reasoning_content: reasoning, tool_calls: [call] },
      { role: "tool", message_id: 5, tool_call_id: call.id, content: output },
    ];
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    const fetchEvents = c.fetch;
    c.fetch = async (...args) => ({
      ...await fetchEvents(...args), headers: new Headers({ "x-replay-user-message-id": "1" }),
    });
    const history = historyFirst ? null : delayReplayHistory(c, messages);
    const loading = c.loadHistory();
    if (history) await history.reading;
    else await loading;
    const attaching = c.attachEvents();
    // The task report also renders a separate subagent progress card.
    const records = (root = h.root) => executionRecords(root).filter((node) => node.dataset.subagents !== "true");
    const bodies = () => records().map((node) => node.body.textContent);
    const expected = [taskOutput, reasoning, output];
    try {
      await h.settle();
      // The task preview survives before the regular tail, which lost thinking_start and the prefix.
      await h.frame(replaySeamFrame("tool", {
        id: taskCall.id, name: taskCall.function.name, phase: "finished", ok: true,
        output: taskPreview, output_truncated: true, task_report: taskReport,
      }) + replaySeamFrame("thinking", { text: "read the " })
        + replaySeamFrame("thinking", { text: "cached result first." })
        + replaySeamFrame("thinking_done", { status: "completed" })
        + replaySeamFrame("tool", { id: call.id, name: call.function.name, phase: "finished", ok: true, output }));
      if (!historyFirst) {
        assert.deepEqual(bodies(), [taskPreview + "\n[preview truncated; full output in history]", suffix, output],
          "the retained thought is visible while history is loading");
        history.release();
        await loading;
      }
      const beforeRefresh = bodies();
      const canonicalThought = records()[1];
      await c.loadHistory();
      assert.deepEqual({ beforeRefresh, afterRefresh: bodies() }, { beforeRefresh: expected, afterRefresh: expected },
        "only the canonical thought appears between the two results, including after refresh");
      assert.equal(records(c.recoveredView.box).length, 0);
      assert.equal(records()[0]._historyToolCall?.messageId, 3);
      assert.equal(records().at(-1)._historyToolCall?.messageId, 5);
      assert.equal(records()[1], canonicalThought);
    } finally {
      history?.release();
      c.abortEvents();
      await attaching;
    }
  });

  test(`retained replay keeps a new call after identical stored rounds (${layout})`, async () => {
    const call = { id: "shared-call", function: { name: "read_file", arguments: "{}" } };
    const output = "File contents";
    const round = [
      { role: "assistant", content: "", tool_calls: [call] },
      { role: "tool", tool_call_id: call.id, content: output },
    ];
    const messages = [{ role: "user", content: "Check the file again" }, ...round, ...round];
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    if (historyFirst) await c.loadHistory();
    const attaching = c.attachEvents();
    const finished = replaySeamFrame("tool", { id: call.id, name: call.function.name, phase: "finished", ok: true, output });
    const started = replaySeamFrame("tool", { id: call.id, ...call.function, phase: "started" });
    const records = () => executionRecords(h.root);
    const recovered = () => executionRecords(c.recoveredView.box);
    try {
      await h.settle();
      await h.frame(finished);
      if (!historyFirst) await c.loadHistory();
      const stored = records();
      assert.deepEqual(stored.map((node) => node.body.textContent), [output, output]);
      assert.equal(recovered().length, 0, "the retained result is already in history");

      await h.frame(started);
      const [running] = recovered();
      const runningState = recovered().map((node) => node.dataset.executionState);
      await h.frame(finished);
      assert.deepEqual({ running: runningState, finished: recovered().map((node) => node.dataset.executionState) },
        { running: ["running"], finished: ["completed"] }, "a later call stays visible before history catches up");
      assert.deepEqual(records(), [...stored, running]);
      assert.equal(running.body.textContent, "Arguments\n{}\n\n" + output);
      assert.equal(running.parentNode, c.recoveredView.box, "the last completed card stays outside the group");

      messages.push(...round);
      await c.loadHistory();
      assert.deepEqual(records().map((node) => node.body.textContent), [output, output, output]);
      assert.deepEqual(records().slice(0, 2), stored);
      assert.equal(recovered().length, 0, "the new history row owns exactly one result");
    } finally {
      c.abortEvents();
      await attaching;
    }
  });

  test(`clipped replay reconciles a batch before a reused tool ID (${layout})`, async () => {
    const read = (id, path) => ({ id, function: { name: "read_file", arguments: JSON.stringify({ path }) } });
    const first = read("shared-call", "first.txt"), sibling = read("sibling-call", "other.txt");
    const later = read(first.id, "later.txt");
    const preview = "File contents: ";
    const outputs = [preview + "first file", "Other file contents", preview + "later file"];
    const messages = [
      { role: "user", message_id: 1, content: "Read the files" },
      { role: "assistant", message_id: 2, content: "", tool_calls: [first, sibling] },
      { role: "tool", message_id: 3, tool_call_id: first.id, content: outputs[0] },
      { role: "tool", message_id: 4, tool_call_id: sibling.id, content: outputs[1] },
      { role: "assistant", message_id: 5, content: "", tool_calls: [later] },
      { role: "tool", message_id: 6, tool_call_id: later.id, content: outputs[2] },
    ];
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    const fetchEvents = c.fetch;
    c.fetch = async (...args) => ({
      ...await fetchEvents(...args), headers: new Headers({ "x-replay-user-message-id": "1" }),
    });
    if (historyFirst) await c.loadHistory();
    const attaching = c.attachEvents();
    const finished = (call, output, output_truncated = false) => replaySeamFrame("tool", {
      id: call.id, name: call.function.name, phase: "finished", ok: true, output, output_truncated,
    });
    const records = () => executionRecords(h.root);
    const results = () => records().map((node) => [node._historyToolCall?.messageId, node.body.textContent]);
    const expected = [[3, outputs[0]], [4, outputs[1]], [6, outputs[2]]];
    try {
      await h.settle();
      // The retained stream lost the first batch's starts. Its first finish
      // has no arguments and both stored calls match the output preview.
      await h.frame(finished(first, preview, true));
      await h.frame(finished(sibling, outputs[1]));
      await h.frame(replaySeamFrame("tool", { id: later.id, ...later.function, phase: "started" })
        + finished(later, preview, true));
      if (!historyFirst) await c.loadHistory();
      const beforeRefresh = results();
      await c.loadHistory();
      assert.deepEqual(results(), expected, "history refresh keeps one card per canonical result");
      assert.deepEqual(beforeRefresh, expected, "replay and history reconcile as soon as both are present");
      assert.deepEqual(Array.from(h.root.querySelector(".execution-items").children), records().slice(0, -1));
      assert.equal(records().at(-1).parentNode, h.root, "the newest completed card stays outside the group");
    } finally {
      c.abortEvents();
      await attaching;
    }
  });

  test(`clipped replay reconciles two batches with reused tool IDs and shared previews (${layout})`, async () => {
    const calls = (batch) => ["left", "right"].map((id) => ({
      id, function: { name: "read_file", arguments: JSON.stringify({ path: `${batch}-${id}.txt` }) },
    }));
    const first = calls("first"), second = calls("second");
    const preview = (call) => `${call.id} file contents: `;
    const historyBatch = (batch, label) => [
      { role: "assistant", content: "", tool_calls: batch },
      ...batch.map((call) => ({ role: "tool", tool_call_id: call.id, content: preview(call) + label })),
    ];
    const messages = [{ role: "user", content: "Read both sets of files" },
      ...historyBatch(first, "first set"), ...historyBatch(second, "second set")];
    messages.forEach((message, index) => { message.message_id = index + 1; });
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    const fetchEvents = c.fetch;
    c.fetch = async (...args) => ({
      ...await fetchEvents(...args), headers: new Headers({ "x-replay-user-message-id": "1" }),
    });
    if (historyFirst) await c.loadHistory();
    const attaching = c.attachEvents();
    const start = (call) => replaySeamFrame("tool", { id: call.id, ...call.function, phase: "started" });
    const finish = (call) => replaySeamFrame("tool", {
      id: call.id, name: call.function.name, phase: "finished", ok: true,
      output: preview(call), output_truncated: true,
    });
    const records = () => executionRecords(h.root);
    const results = () => records().map((node) => [node._historyToolCall?.messageId, node.body.textContent]);
    const expected = messages.filter((message) => message.role === "tool").map((message) => [message.message_id, message.content]);
    try {
      await h.settle();
      await h.frame(first.map(finish).join(""));
      if (historyFirst) assert.deepEqual(results(), expected, "each clipped finish already has a canonical result");
      // The later starts are the first frames with arguments that distinguish
      // the two batches. The finishes alone match either batch.
      await h.frame(second.map(start).join(""));
      await h.frame(second.map(finish).join(""));
      if (!historyFirst) await c.loadHistory();
      assert.deepEqual(results(), expected, "each completed call shares its canonical card");
      await c.loadHistory();
      assert.deepEqual(results(), expected, "history refresh keeps the four canonical results in order");
      assert.deepEqual(Array.from(h.root.querySelector(".execution-items").children), records().slice(0, -1));
      assert.equal(records().at(-1).parentNode, h.root, "the newest completed card stays outside the group");
    } finally {
      c.abortEvents();
      await attaching;
    }
  });

  for (const [scenario, firstPath, middleIsStored] of [
    ["reconciles three stored rounds", "first.txt", true],
    ["reconciles three stored rounds with identical arguments", "last.txt", true],
    ["keeps new calls after the last stored round", "first.txt", false],
  ]) {
    test(`legacy clipped replay ${scenario} (${layout})`, async () => {
      const read = (id, path) => ({ id, function: { name: "read_file", arguments: JSON.stringify({ path }) } });
      const first = read("shared-call", firstPath), middle = read("middle-call", "middle.txt");
      const last = read(first.id, "last.txt");
      const sharedOutput = "Shared file contents", middleOutput = "Middle file contents";
      const messages = [
        { role: "user", message_id: 1, content: "Read the files" },
        { role: "assistant", message_id: 2, content: "", tool_calls: [first] },
        { role: "tool", message_id: 3, tool_call_id: first.id, content: sharedOutput },
        { role: "assistant", message_id: 4, content: "", tool_calls: [middle] },
        { role: "tool", message_id: 5, tool_call_id: middle.id, content: middleOutput },
        { role: "assistant", message_id: 6, content: "", tool_calls: [last] },
        { role: "tool", message_id: 7, tool_call_id: last.id, content: sharedOutput },
      ];
      const h = retainedHistoryHarness(messages, { phone }), c = h.c;
      if (historyFirst) await c.loadHistory();
      const attaching = c.attachEvents();
      const start = (call) => replaySeamFrame("thinking_start")
        + replaySeamFrame("tool", { id: call.id, ...call.function, phase: "started" });
      const finish = (call, output) => replaySeamFrame("tool", {
        id: call.id, name: call.function.name, phase: "finished", ok: true, output,
      });
      const results = () => executionRecords(h.root).map((node) => [node._historyToolCall?.messageId, node.body.textContent]);
      const expected = [[3, sharedOutput], [5, middleOutput], [7, sharedOutput]];
      const replayedMiddle = middleIsStored ? middleOutput : "New contents from the middle file";
      if (!middleIsStored) expected.push(
        [undefined, `Arguments\n${middle.function.arguments}\n\n${replayedMiddle}`],
        [undefined, `Arguments\n${last.function.arguments}\n\n${sharedOutput}`],
      );
      try {
        await h.settle();
        // The leading start and prompt ID were clipped. Only the middle round
        // distinguishes the two possible sequences when the arguments also match.
        await h.frame(finish(middleIsStored ? first : last, sharedOutput));
        await h.frame(start(middle) + finish(middle, replayedMiddle));
        await h.frame(start(last));
        if (historyFirst && !middleIsStored) {
          const replayed = executionRecords(h.root).filter((node) => !node._historyToolCall);
          assert.deepEqual(replayed.map((node) => node.dataset.executionState),
            ["completed", "running"], "a new middle result cannot make the following call reuse history");
        }
        await h.frame(finish(last, sharedOutput));
        if (!historyFirst) {
          assert.equal(executionRecords(h.root).length, 3, "all replay results appear while history is absent");
          await c.loadHistory();
        }
        const beforeRefresh = results();
        await c.loadHistory();
        assert.deepEqual({ beforeRefresh, afterRefresh: results() }, { beforeRefresh: expected, afterRefresh: expected },
          "each result appears in order when both sources are present and after history refresh");
      } finally {
        c.abortEvents();
        await attaching;
      }
    });
  }

  test(`replay reconciliation keeps canonical tool labels when turns reuse an ID (${layout})`, async () => {
    const id = "shared-call";
    const narration = "The working tree is clean.";
    const read = { id, function: { name: "read_file", arguments: '{"path":"first.txt"}' } };
    const exec = { id, function: { name: "execute_command", arguments: '{"command":"git status"}' } };
    const messages = [
      { role: "user", message_id: 1, content: "Read the file" },
      { role: "assistant", message_id: 2, content: "", tool_calls: [read] },
      { role: "tool", message_id: 3, tool_call_id: id, content: "File contents" },
      { role: "assistant", message_id: 4, content: "File read" },
      { role: "user", message_id: 5, content: "Check the working tree" },
      { role: "assistant", message_id: 6, content: narration, tool_calls: [exec] },
      { role: "tool", message_id: 7, tool_call_id: id, content: "Working tree clean" },
    ];
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    if (historyFirst) await c.loadHistory();
    const attaching = c.attachEvents();
    const cards = () => executionRecords(h.root).map((node) => [node.summary.textContent, node.body.textContent]);
    const started = replaySeamFrame("tool", { id, ...exec.function, phase: "started" });
    const finished = replaySeamFrame("tool", {
      id, name: exec.function.name, phase: "finished", ok: true, output: "Working tree clean",
    });
    const toolRound = started + finished + replaySeamFrame("replace", { text: narration });
    const answers = () => visibleAssistantAnswers(h.root).map((node) => node.textContent);
    try {
      await h.settle();
      await h.frame(replaySeamFrame("thinking_start", { user_message: { message_id: 5 } }) + toolRound);
      if (!historyFirst) await c.loadHistory();
      const expected = [
        ["read_file first.txt", "File contents"],
        ["execute_command git status", "Working tree clean"],
      ];
      assert.deepEqual(cards(), expected);
      assert.deepEqual(answers(), ["File read", narration]);
      assert.equal(executionRecords(c.recoveredView.box).length, 0, "replay claims only the current turn's result");
      const [earlier, latest] = executionRecords(h.root);

      await h.frame(toolRound);
      assert.deepEqual(cards(), [...expected, ["✓ execute_command git status", "Arguments\n" + exec.function.arguments
        + "\n\nWorking tree clean"]], "an identical call in the next round still renders its own result");
      assert.deepEqual(answers(), ["File read", narration, narration], "the next round also owns its narration");
      messages.push(
        { role: "assistant", message_id: 8, content: narration, tool_calls: [exec] },
        { role: "tool", message_id: 9, tool_call_id: id, content: "Working tree clean" },
      );
      await c.loadHistory();
      assert.deepEqual(cards(), [...expected, expected[1]]);
      assert.deepEqual(answers(), ["File read", narration, narration]);
      assert.deepEqual(executionRecords(h.root).slice(0, 2), [earlier, latest], "each canonical result keeps its node");
      assert.equal(executionRecords(c.recoveredView.box).length, 0);
    } finally {
      c.abortEvents();
      await attaching;
    }
  });
}

for (const phone of [false, true]) {
  test(`replay reconciliation claims consecutive tool-only rounds (phone=${phone})`, async () => {
    const messages = [{ role: "user", content: "Run both checks" }];
    const outputs = ["earlier-check", "first-check", "second-check"];
    for (const id of outputs) messages.push(
      { role: "assistant", content: "", tool_calls: [{ id, function: { name: "execute_command", arguments: "{}" } }] },
      { role: "tool", tool_call_id: id, content: id },
    );
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    await c.loadHistory();
    const attaching = c.attachEvents();
    try {
      await h.settle();
      const results = () => executionRecords(h.root).map((node) => node.body.textContent);
      await h.frame(outputs.slice(1).map((id) => replaySeamTool(id)).join(""));
      assert.deepEqual(results(), outputs);
      assert.equal(executionRecords(c.recoveredView.box).length, 0, "each result can be claimed without a thinking marker");
      await h.frame(replaySeamTool(outputs[0], "started") + replaySeamTool(outputs[0]));
      assert.deepEqual(results(), [...outputs, outputs[0]], "a result cannot claim a round earlier than the retained tail");
      messages.push(...messages.slice(1, 3));
      await c.loadHistory();
      assert.deepEqual(results(), [...outputs, outputs[0]]);
      assert.equal(executionRecords(c.recoveredView.box).length, 0);
    } finally {
      c.abortEvents();
      await attaching;
    }
  });

  test(`replay reconciliation restores a thought when the prompt rules out its provisional owner (phone=${phone})`, async () => {
    const reasoning = "Recheck the file.";
    const call = { id: "read", function: { name: "read_file", arguments: "{}" } };
    const messages = [
      { role: "user", message_id: 1, content: "Read the file" },
      { role: "assistant", message_id: 2, content: "", reasoning_content: reasoning, tool_calls: [call] },
      { role: "tool", message_id: 3, tool_call_id: call.id, content: "File contents" },
    ];
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    await c.loadHistory();
    const attaching = c.attachEvents();
    const records = () => executionRecords(h.root).map((node) => node.body.textContent);
    const stored = [reasoning, "File contents"];
    try {
      await h.settle();
      await h.frame(replaySeamFrame("thinking", { text: reasoning })
        + replaySeamFrame("thinking_done", { status: "completed" })
        + replaySeamFrame("tool", { id: call.id, name: call.function.name, phase: "finished", ok: true, output: stored[1] }));
      assert.deepEqual(records(), stored, "an unidentified replay can share the visible round");

      await h.frame(replaySeamFrame("thinking_start", { user_message: { message_id: 4 } }));
      assert.deepEqual(records(), [...stored, ...stored], "a different prompt restores the thought before its replayed result");
      messages.push(
        { role: "user", message_id: 4, content: "Read it again" },
        { role: "assistant", message_id: 5, content: "", reasoning_content: reasoning, tool_calls: [call] },
        { role: "tool", message_id: 6, tool_call_id: call.id, content: stored[1] },
      );
      await c.loadHistory();
      assert.deepEqual(records(), [...stored, ...stored], "each persisted turn owns one thought and one result");
      assert.equal(executionRecords(c.recoveredView.box).length, 0);
    } finally {
      c.abortEvents();
      await attaching;
    }
  });

  for (const grouped of [false, true]) {
    test(`delayed history claims a replayed tool result (phone=${phone}, grouped=${grouped})`, async () => {
      const messages = replaySeamMessages();
      const h = retainedHistoryHarness(messages, { phone }), c = h.c;
      const fetchHistory = c.api;
      let startHistoryBody, resolveHistory;
      const historyBodyRead = new Promise((resolve) => { startHistoryBody = resolve; });
      const historyBody = new Promise((resolve) => { resolveHistory = resolve; });
      c.api = async (url) => ({
        ...await fetchHistory(url),
        json() { startHistoryBody(); return historyBody; },
      });
      const loading = c.loadHistory(), attaching = c.attachEvents();
      const records = () => executionRecords(h.root);
      const results = () => records().map((node) => node.body.textContent);
      const replay = replaySeamFrame("tool", { id: "old-3", name: "read_file", phase: "finished", ok: true, output: "old-3" });
      try {
        await Promise.race([historyBodyRead, loading.then(() => assert.fail("history did not wait for its response body"))]);
        await h.settle();
        await h.frame(replay);
        const [duplicate] = records();
        assert.deepEqual(results(), ["old-3"]);
        const { box } = c.recoveredView;
        let running;
        if (grouped) {
          await h.frame(replaySeamTool("new-tool", "started"));
          running = records().at(-1);
          assert.ok(duplicate.parentNode.classList.contains("execution-items"));
        }
        assert.equal(h.root.querySelector(".msg.user"), null, "the history body is still pending");

        resolveHistory(messages);
        await loading;

        assert.equal(results().filter((text) => text === "old-3").length, 1, "history and replay must share one card for old-3");
        const expected = grouped ? ["old-1", "old-2", "old-3", "new-tool"] : ["old-1", "old-2", "old-3"];
        assert.deepEqual(results(), expected);
        assert.equal(records()[2]._historyToolCall?.id, "old-3", "the canonical row owns the result");
        const groups = h.root.querySelectorAll(".execution-group");
        assert.equal(groups.length, 1);
        const items = groups[0].querySelector(".execution-items");
        assert.deepEqual(Array.from(items.children, (node) => node._historyToolCall?.id), expected.slice(0, -1));
        const latest = records().at(-1);
        assert.ok(!latest.parentNode.classList.contains("execution-items"), "the newest card stays outside the group");
        if (grouped) assert.ok(latest === running && latest.parentNode === box, "the running card keeps its place in the replay");

        await h.frame(replay);
        await c.loadHistory();
        assert.deepEqual(results(), expected, "a later frame and history refresh cannot resurrect the replay copy");
      } finally {
        resolveHistory(messages);
        c.abortEvents();
        await Promise.all([loading, attaching]);
      }
    });
  }

  test(`replay keeps results for tool IDs reused across turns (phone=${phone})`, async () => {
    const messages = [...replaySeamMessages(),
      { role: "assistant", content: "Previous reply" },
      { role: "user", content: "Current prompt" },
    ];
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    const attaching = c.attachEvents();
    const records = () => executionRecords(h.root);
    const results = () => records().map((node) => node.body.textContent);
    const playResult = (id, output) => h.frame(replaySeamFrame("tool", {
      id, name: "read_file", phase: "finished", ok: true, output,
    }));
    try {
      await h.settle();
      await playResult("old-3", "new turn result");
      const [replayed] = records();
      assert.deepEqual(results(), ["new turn result"]);

      await c.loadHistory();
      const expected = ["old-1", "old-2", "old-3", "new turn result"];
      assert.deepEqual(results(), expected, "history keeps the earlier result and this turn's replayed result");
      assert.ok(records().at(-1) === replayed, "the replay still owns the uncommitted result");

      await playResult("old-2", "another new turn result");
      expected.push("another new turn result");
      assert.deepEqual(results(), expected, "an earlier result cannot suppress a new replay frame");

      const currentCalls = messages[1].tool_calls.slice(1).reverse();
      messages.push({ role: "assistant", content: "", tool_calls: currentCalls },
        ...currentCalls.map(({ id }, index) => ({ role: "tool", tool_call_id: id, content: expected[index + 3] })));
      await c.loadHistory();
      assert.deepEqual(results(), expected, "same-turn history claims its results without duplicating them");
      assert.deepEqual(records().slice(-2).map((node) => node._historyToolCall?.id), ["old-3", "old-2"]);
    } finally {
      c.abortEvents();
      await attaching;
    }
  });

  test(`replay retains narration with reused tool IDs across turns (phone=${phone})`, async () => {
    const call = { id: "shared-call", function: { name: "read_file", arguments: "{}" } };
    const previous = "Previous narration", current = "Current narration";
    const messages = [
      { role: "user", message_id: 1, content: "Previous prompt" },
      { role: "assistant", message_id: 2, content: previous, tool_calls: [call] },
      { role: "tool", message_id: 3, tool_call_id: call.id, content: "Previous result" },
      { role: "assistant", message_id: 4, content: "Previous reply" },
      { role: "user", message_id: 5, content: "Current prompt" },
    ];
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    const answers = () => visibleAssistantAnswers(h.root).map((node) => node.textContent);
    const expected = [previous, "Previous reply", current];
    await c.loadHistory();
    const attaching = c.attachEvents();
    try {
      await h.settle();
      await h.frame(replaySeamFrame("delta", { delta: current, user_message: { message_id: 5 } }));
      assert.deepEqual(answers(), expected);
      await h.frame(replaySeamFrame("tool", {
        id: call.id, name: "read_file", phase: "finished", ok: true, output: "Current result",
      }));
      assert.deepEqual(answers(), expected, "a tool ID from an earlier turn cannot claim this narration");

      messages.push({ role: "assistant", message_id: 6, content: current, tool_calls: [call] },
        { role: "tool", message_id: 7, tool_call_id: call.id, content: "Current result" });
      await c.loadHistory();
      assert.deepEqual(answers(), expected, "canonical history claims only the current narration");
      assert.equal(visibleAssistantAnswers(c.recoveredView.box).length, 0);
      assert.deepEqual(executionRecords(h.root).map((node) => node.body.textContent), ["Previous result", "Current result"]);
    } finally {
      c.abortEvents();
      await attaching;
    }
  });

  test(`replay retains results with reused tool IDs before the next prompt loads (phone=${phone})`, async () => {
    const messages = [...replaySeamMessages(), { role: "assistant", content: "Previous reply" }]
      .map((message, index) => ({ ...message, message_id: index + 1 }));
    const narration = "Reading the result";
    messages[1].content = narration;
    const [, equalCall, changedCall] = messages[1].tool_calls;
    const nextCall = { id: "follow-up", function: { name: "read_file", arguments: "{}" } };
    const promptId = messages.length + 1;
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    const results = () => executionRecords(h.root).map((node) => node.body.textContent);
    const answers = () => visibleAssistantAnswers(h.root).map((node) => node.textContent);
    const previous = ["old-1", "old-2", "old-3"], changed = [...previous, "Current result"];
    const tool = (call, output) => replaySeamFrame("tool", {
      id: call.id, name: "read_file", phase: "finished", ok: true, output,
    });
    const result = tool(changedCall, "Current result");
    await c.loadHistory();
    const attaching = c.attachEvents();
    try {
      await h.settle();
      assert.deepEqual(results(), previous);
      await h.frame(result);
      assert.deepEqual(results(), changed, "replay must show the result while history still ends at the previous turn");
      await c.loadHistory();
      assert.deepEqual(results(), changed, "another stale history commit must leave the result visible");

      const equal = tool(equalCall, "old-2");
      await h.frame(replaySeamFrame("delta", { delta: narration }) + equal + tool(nextCall, "Follow-up result"));
      assert.deepEqual(results(), [...changed, "Follow-up result"], "an ambiguous result shares the visible card");
      assert.deepEqual(answers(), [narration, "Previous reply"], "an ambiguous narration shares the visible bubble");
      await h.frame(replaySeamFrame("thinking_start", { user_message: { message_id: promptId } }));
      const expected = [...changed, "old-2", "Follow-up result"];
      assert.deepEqual(results(), expected, "the new prompt ID reveals the deferred result in replay order");
      assert.deepEqual(answers(), [narration, "Previous reply", narration], "the prompt ID also restores the sealed narration");
      messages.push({ role: "user", message_id: promptId, content: "Current prompt" });
      await c.loadHistory();
      assert.deepEqual(results(), expected);
      const prompt = [...h.root.querySelectorAll(".msg.user")].at(-1);
      assert.equal(prompt.textContent, "Current prompt");
      const order = descendants(h.root);
      assert.ok(order.indexOf(prompt) < order.indexOf(executionRecords(h.root).at(-1)));

      const calls = [changedCall, equalCall, nextCall];
      messages.push({ role: "assistant", message_id: promptId + 1, content: narration, tool_calls: calls },
        ...calls.map(({ id }, i) => ({ role: "tool", message_id: promptId + 2 + i,
          tool_call_id: id, content: expected[previous.length + i] })),
        { role: "assistant", message_id: promptId + 5, content: "Current reply" });
      await c.loadHistory();
      assert.deepEqual(results(), expected, "matching history replaces only this turn's replay card");
      assert.deepEqual(answers(), [narration, "Previous reply", narration, "Current reply"]);
      assert.deepEqual(executionRecords(h.root).slice(-3).map((record) => record._historyToolCall?.id),
        calls.map(({ id }) => id));
      await h.frame(result + equal);
      assert.deepEqual(results(), expected, "the confirmed prompt also scopes repeated replay frames");
    } finally {
      c.abortEvents();
      await attaching;
    }
  });

  test(`replay seam retains elapsed when restoring an older tool report (phone=${phone})`, async () => {
    const call = { id: "worker-status", function: { name: "task_status", arguments: "{}" } };
    const old = structuredSubagents([structuredTask("same-worker", 12000)]).task_report;
    const output = "Worker is still active";
    const messages = [
      { role: "user", message_id: 1, content: "Check the worker" },
      { role: "assistant", message_id: 2, content: "", tool_calls: [call] },
      { role: "tool", message_id: 3, tool_call_id: call.id, content: output, task_report: old },
    ];
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    await c.loadHistory();
    const attaching = c.attachEvents();
    try {
      await h.settle();
      await h.frame(replaySeamFrame("tool", { id: call.id, name: call.function.name, phase: "finished", ok: true,
        output, task_report: old }));
      const { box } = c.recoveredView;
      const rawTool = () => executionRecords(box).find((card) => card.classList.contains("tool-activity"));
      assert.equal(rawTool(), undefined, "history provisionally owns the tool report");
      await h.frame(replaySeamFrame("subagent_progress", structuredSubagents([structuredTask("same-worker", 59000)])));
      const badge = box.querySelector(".task-status");
      assert.equal(badge.textContent, "running 59s");
      h.elapse(4000);
      await h.frame(replaySeamFrame("thinking_start", { user_message: { message_id: 4 } }));
      assert.ok(rawTool(), "the new prompt restores the older tool report");
      assert.equal(badge.textContent, "running 1m3s");
      assert.equal(rawTool().querySelector(".task-status").textContent, "running 12s", "raw cards retain the reported sample");
    } finally {
      c.abortEvents();
      await attaching;
    }
  });

  test(`replay seam returns a borrowed subagent card when work resumes (phone=${phone})`, async () => {
    const h = retainedHistoryHarness(replaySeamMessages(), { phone }), c = h.c;
    const attaching = c.attachEvents();
    await h.settle();
    try {
      const settled = structuredTask("first-worker", 1000, { status: "completed", active: false });
      const report = (...tasks) => replaySeamFrame("subagent_progress", structuredSubagents(tasks));
      await h.frame(report(settled));
      const { box } = c.recoveredView;
      const card = executionRecords(box)[0];
      await c.loadHistory();
      await h.frame(replaySeamTool("first-result") + replaySeamTool("second-result"));
      assert.ok(card.parentNode.classList.contains("execution-items"), "the completed card joins the stored run");
      await h.frame(report(settled, structuredTask("new-worker", 1000)));
      assert.equal(card.dataset.executionState, "running");
      assert.equal(card.parentNode, box, "new work must be visible outside Completed execution");
      assert.equal(card.querySelector("details").open, true);
    } finally {
      c.abortEvents();
      await attaching;
    }
  });

  test(`replay seam keeps the newest subagent card visible when its new work completes (phone=${phone})`, async () => {
    const messages = replaySeamMessages();
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    const attaching = c.attachEvents();
    await h.settle();
    try {
      const done = { status: "completed", active: false };
      const first = structuredTask("first-worker", 1000, done);
      const second = structuredTask("second-worker", 1000);
      const report = (...tasks) => replaySeamFrame("subagent_progress", structuredSubagents(tasks));
      await h.frame(report(first));
      const { box } = c.recoveredView;
      const card = executionRecords(box)[0];
      await h.frame(replaySeamTool("following-result"));
      await c.loadHistory();
      assert.ok(card.parentNode.classList.contains("execution-items"));
      await h.frame(report(first, second));
      assert.equal(card.parentNode, box, "the running card returns to the recovery view");
      // Persist the later tool so the resumed card becomes the latest replay record.
      messages.push({ role: "assistant", content: "", tool_calls: [
        { id: "following-result", function: { name: "execute_command", arguments: "{}" } },
      ] }, { role: "tool", tool_call_id: "following-result", content: "following-result" });
      await c.loadHistory();
      assert.deepEqual(executionRecords(box), [card]);
      await h.frame(report(first, { ...second, ...done }));
      assert.equal(card.dataset.executionState, "completed");
      assert.equal(card.parentNode, box, "a new completion must wait for another record to advance the latest boundary");
    } finally {
      c.abortEvents();
      await attaching;
    }
  });

  test(`replay audit merges a completed task report from delayed history (phone=${phone})`, async () => {
    const task = structuredTask("finished-worker", 5000, { active: false, status: "completed", output: "Worker result" });
    const taskReport = { ...structuredSubagents([task]).task_report, operation: "task_wait", snapshot: false };
    const call = { id: "wait-for-worker", function: { name: "task_wait", arguments: "{}" } };
    const output = "Worker completed";
    const messages = [
      { role: "user", message_id: 1, content: "Wait for the worker" },
      { role: "assistant", message_id: 2, content: "", tool_calls: [call] },
      { role: "tool", message_id: 3, tool_call_id: call.id, content: output, task_report: taskReport },
    ];
    const h = retainedHistoryHarness(messages, { phone }), { c, root } = h;
    const history = delayReplayHistory(c, messages);
    const loading = c.loadHistory(), attaching = c.attachEvents();
    const cards = () => executionRecords(root).filter((node) => node.dataset.subagents === "true");
    const titles = () => cards().map((card) => card.summary.textContent);
    try {
      await Promise.race([history.reading, loading.then(() => assert.fail("history was not delayed"))]);
      await h.settle();
      await h.frame(replaySeamFrame("thinking_start", { user_message: { message_id: 1 } })
        + replaySeamFrame("tool", { id: call.id, ...call.function, phase: "finished", ok: true, output, task_report: taskReport }));
      const completed = "subagents · 1 task · complete";
      assert.deepEqual(titles(), [completed]);
      assert.equal(executionRecords(root).length, 2, "replay renders a raw tool and a dedicated report");
      const [replayed] = cards();

      history.release();
      await loading;
      assert.deepEqual(titles(), [completed]);
      const [canonical] = cards();
      assert.notEqual(canonical, replayed);
      assert.equal(executionRecords(root).length, 2, "history owns both the raw tool and the dedicated report");
      assert.equal(executionRecords(root)[0]._historyToolCall?.id, call.id);
      await c.loadHistory();
      assert.deepEqual(cards(), [canonical]);

      await h.frame(replaySeamFrame("subagent_progress", structuredSubagents([task, structuredTask("next-worker", 1000)])));
      assert.deepEqual(titles(), [completed, "subagents · 2 tasks · 1 active · reading files"]);
      assert.equal(cards().at(-1).dataset.executionState, "running", "distinct live progress stays visible");
    } finally {
      history.release();
      c.abortEvents();
      await Promise.all([loading, attaching]);
    }
  });

  test(`delayed history keeps a re-completed subagent card visible (phone=${phone})`, async () => {
    const messages = replaySeamMessages();
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    const fetchHistory = c.api;
    let startHistoryBody, resolveHistory;
    const historyBodyRead = new Promise((resolve) => { startHistoryBody = resolve; });
    const historyBody = new Promise((resolve) => { resolveHistory = resolve; });
    c.api = async (url) => ({
      ...await fetchHistory(url),
      json() { startHistoryBody(); return historyBody; },
    });
    const loading = c.loadHistory(), attaching = c.attachEvents();
    try {
      await Promise.race([historyBodyRead, loading.then(() => assert.fail("history did not wait for its response body"))]);
      await h.settle();
      const done = { status: "completed", active: false };
      const first = structuredTask("first-worker", 1000, done);
      const second = structuredTask("second-worker", 1000);
      const report = (...tasks) => replaySeamFrame("subagent_progress", structuredSubagents(tasks));
      await h.frame(replaySeamTool("recovered-result") + report(first));
      const { box } = c.recoveredView;
      const [replayed, card] = executionRecords(box);
      assert.equal(replayed.body.textContent, "recovered-result");
      assert.equal(card.dataset.subagents, "true");
      assert.equal(card.dataset.executionState, "completed");

      await h.frame(report(first, second));
      assert.equal(card.dataset.executionState, "running");
      await h.frame(report(first, { ...second, ...done }));
      assert.equal(card.dataset.executionState, "completed");
      await h.frame(report(first, { ...second, ...done, elapsed_ms: 2000 }));
      assert.equal(h.root.querySelector(".msg.user"), null, "the history body is still pending");

      resolveHistory(messages);
      await loading;

      assert.ok(card.parentNode === box, "the newest completed subagent card must stay outside Completed execution");
      const groups = h.root.querySelectorAll(".execution-group");
      assert.equal(groups.length, 1);
      const group = groups[0], items = group.querySelector(".execution-items");
      assert.equal(group.querySelector("summary").textContent, "Completed execution · 4");
      const grouped = Array.from(items.children);
      assert.deepEqual(grouped.slice(0, -1).map((node) => node._historyToolCall?.id), ["old-1", "old-2", "old-3"]);
      assert.equal(grouped.at(-1), replayed);
      assert.deepEqual(executionRecords(h.root), [...grouped, card], "the records stay in order without duplicates");

      await h.frame(replaySeamTool("next-tool", "started"));
      assert.equal(card.parentNode, items, "the next record advances the boundary and lets the completed card fold");
      assert.deepEqual(Array.from(items.children), [...grouped, card]);
    } finally {
      resolveHistory(messages);
      c.abortEvents();
      await Promise.all([loading, attaching]);
    }
  });

  test(`replay seam discards borrowed cards before a watchdog reconnect (phone=${phone})`, async () => {
    const h = retainedHistoryHarness(replaySeamMessages(), { phone }), c = h.c;
    const attaching = c.attachEvents();
    await h.settle();
    const result = replaySeamTool("replayed-result");
    const records = () => executionRecords(h.root);
    const results = () => records().map((node) => node.body.textContent);
    const canonical = ["old-1", "old-2", "old-3"];
    try {
      await h.frame(result + replaySeamFrame("replace", { text: "Processing the result." }));
      await c.loadHistory();
      assert.deepEqual(results(), [...canonical, "replayed-result"]);
      assert.equal(visibleAssistantAnswers(c.recoveredView.box).length, 1, "the reply advances the execution boundary");
      const latest = records()[2];
      assert.ok(latest.parentNode.classList.contains("execution-items"));
      assert.ok(records().at(-1).parentNode.classList.contains("execution-items"));
      h.fire(c.LIVE_STALL_MS);
      await attaching;
      assert.deepEqual(results(), canonical, "view teardown removes its cards from the stored run");
      assert.ok(latest.parentNode === h.root, "the newest canonical result stays outside Completed execution");
      h.fire(2000);
      await h.settle();
      assert.equal(h.requests.length, 2, "the watchdog attaches a fresh event reader");
      assert.deepEqual(results(), canonical);
      assert.ok(latest.parentNode === h.root, "a status-only reconnect does not advance the latest record");
      await h.frame(result);
      assert.deepEqual(results(), [...canonical, "replayed-result"], "receiving the same event on reconnect shows one result");
      assert.ok(latest.parentNode.classList.contains("execution-items"), "new progress lets the previous result fold");
    } finally {
      c.abortEvents();
      await attaching;
      await h.settle();
    }
  });

  for (const separator of ["visible reply", "running tool"]) {
    test(`replay seam respects a ${separator} (phone=${phone})`, async () => {
      const h = retainedHistoryHarness(replaySeamMessages(), { phone, deferReplayPaint: true }), c = h.c;
      const attaching = c.attachEvents();
      await h.settle();
      try {
        const { box } = c.recoveredView;
        let first, last;
        if (separator === "visible reply") {
          await h.frame(replaySeamFrame("replace", { text: "This prose is still visible." }));
          h.fire(50);
          first = box.querySelector(".msg.asst.md");
          await h.frame(replaySeamFrame("thinking", { text: "Latest recovered reasoning" })
            + replaySeamFrame("thinking_done", { status: "completed" }));
          last = executionRecords(box)[0];
        } else {
          await h.frame(replaySeamTool("still-running", "started") + replaySeamTool("parallel-result"));
          [first, last] = executionRecords(box);
        }
        await c.loadHistory();
        const rendered = descendants(h.root);
        assert.ok(rendered.indexOf(first) >= 0 && rendered.indexOf(last) > rendered.indexOf(first),
          "the replay keeps both sides of its visible boundary in order");
        assert.equal(first.hidden, false);
        assert.equal(last.parentNode, box, "the newest result after a boundary remains visible");
        assert.equal(box.lastElementChild.classList.contains("pending"), true);
      } finally {
        c.abortEvents();
        await attaching;
      }
    });
  }

  test(`replay seam keeps earlier reasoning before subsequently completed tools (phone=${phone})`, async () => {
    const h = retainedHistoryHarness(replaySeamMessages(), { phone }), c = h.c;
    const attaching = c.attachEvents();
    await h.settle();
    try {
      await h.frame(replaySeamFrame("thinking", { text: "Earlier recovered reasoning" })
        + replaySeamFrame("thinking_done", { status: "completed" }));
      const { box } = c.recoveredView;
      const earlier = executionRecords(box)[0];
      await c.loadHistory();
      await h.frame(replaySeamTool("later-result") + replaySeamTool("current-tool", "started"));
      const cards = executionRecords(h.root);
      assert.deepEqual(cards.filter((node) => node === earlier || node.body.textContent === "later-result")
        .map((node) => node.body.textContent), ["Earlier recovered reasoning", "later-result"]);
      assert.equal(earlier.body.textContent, "Earlier recovered reasoning");
      assert.equal(box.querySelector(".pending").parentNode, box);
      assert.equal(executionRecords(box)[0].dataset.executionState, "running");
    } finally {
      c.abortEvents();
      await attaching;
    }
  });

  test(`a next-turn bubble follows previous execution through delayed replay history (phone=${phone})`, async () => {
    const h = realSendHarness({ phone, sid: "s" }), { c } = h, root = h.elements.msgs;
    const settle = async () => { for (let i = 0; i < 16; i++) await Promise.resolve(); };
    Object.assign(c, {
      historySession: "", historyKeys: [], navigator: { onLine: true }, staleKey: "", revokePreviews() {},
      console: { error(...args) { assert.fail(args.map(String).join(" ")); } },
    });
    const historyKey = script.indexOf("function histKey(");
    vm.runInContext(script.slice(historyKey, script.indexOf("// The prompt rail outlives individual transcript nodes:", historyKey)), c);
    const follow = script.indexOf("function armHistoryFollow()");
    vm.runInContext(script.slice(follow, script.indexOf("function attachLiveBox(", follow)), c);
    const historyStart = script.indexOf("async function loadHistory(");
    vm.runInContext(script.slice(historyStart, script.indexOf("// Scrolling to the top of the transcript", historyStart)), c);
    const oldRows = replaySeamMessages();
    const oldReasoning = "Previous turn reasoning";
    const filledRows = [...oldRows, { role: "assistant", content: "", reasoning_content: oldReasoning }];
    const prompt = "New prompt", answer = "New output", laterPrompt = "Later canonical prompt";
    let reads = 0, releaseHistory, readingHistory;
    const delayedHistory = new Promise((resolve) => { releaseHistory = resolve; });
    const terminalRead = new Promise((resolve) => { readingHistory = resolve; });
    const api = c.api;
    c.api = async (url, ...args) => {
      if (!url.startsWith("/sessions/s/history?")) return api(url, ...args);
      const delayed = ++reads === 2;
      const rows = reads === 1 ? oldRows : filledRows;
      return { headers: { get: () => String(rows.length) },
        json() {
          if (!delayed) return Promise.resolve(rows);
          readingHistory();
          return delayedHistory;
        } };
    };
    const order = () => Array.from(descendants(root)).flatMap((node) => {
      if (node._historyToolCall) return [node._historyToolCall.id];
      if (node.classList?.contains("user")) return [node.dataset.question || node.textContent];
      if (node.classList?.contains("asst") && !node.hidden && !node.classList.contains("pending")) {
        if (node.querySelector(".prog")?.textContent === oldReasoning && !node.classList.contains("execution-group")) return [oldReasoning];
        if (node.classList.contains("md") && node.textContent.includes(answer)) return [answer];
      }
      return [];
    });
    await c.loadHistory();
    const attaching = c.attachEvents();
    try {
      await settle();
      h.replays[0].frame(replaySeamFrame("thinking", { text: oldReasoning })
        + replaySeamFrame("thinking_done", { status: "completed" }));
      await settle();
      assert.equal(root.querySelector(".execution-items").children.length, 3, "the replay advances the three old tool rows into their group");
      h.replays[0].frame(replaySeamFrame("done"));
      await Promise.race([terminalRead, attaching.then(() => assert.fail("terminal replay did not request history"))]);
      assert.equal(reads, 2, "the terminal replay is waiting for its history body");
      const entry = await h.start(prompt);
      await h.accept();
      await h.frame("replace", { text: answer });
      const prior = ["Previous prompt", "old-1", "old-2", "old-3"];
      assert.deepEqual(order().filter((row) => row !== oldReasoning), [...prior, prompt, answer],
        "sending during the old history read keeps the old tool cards above the new prompt");

      releaseHistory(filledRows);
      await attaching;
      assert.deepEqual(order(), [...prior, oldReasoning, prompt, answer],
        "late history adds the old reasoning above the pending user bubble");
      assert.equal(entry.userInput.row.parentNode, root, "this history response cannot acknowledge the unsaved prompt");

      const messages = [...filledRows, { role: "user", content: prompt },
        { role: "assistant", content: answer }, { role: "user", content: laterPrompt }];
      await c.loadHistory({ sessionId: "s", messages, histTotal: messages.length });
      assert.deepEqual(order(), [...prior, oldReasoning, prompt, answer, laterPrompt],
        "history acknowledgment mounts the live output behind its own prompt and ahead of the later turn");
      assert.equal(entry.userInput.row.parentNode, null);
      assert.equal(entry.box.dataset.canonicalIndex, undefined, "the live turn uses its input's position");

      await h.finish(() => h.reader.frame(replaySeamFrame("done")));
    } finally {
      releaseHistory(filledRows);
      c.abortEvents();
      await attaching;
      if (h.reader.pending()) await h.finish(() => h.reader.frame(replaySeamFrame("done")));
      c.stopConfirmPoll();
      c.stopStaleFollow();
    }
  });

  test(`a history refresh keeps completed cards before an unindexed user bubble (phone=${phone})`, async () => {
    const messages = replaySeamMessages(), command = "/subagent traecli";
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    await c.loadHistory();
    const last = executionRecords(h.root).at(-1);
    const row = c.addUserBubble(command, undefined, h.root);
    c.pendingUserInputs.set("s", [{
      row, prompt: command, settled: true, minIndex: messages.length, submittedIndex: messages.length,
      afterHistoryKey: last.dataset.canonicalIdentity, afterHistoryIndex: Number(last.dataset.canonicalIndex),
    }]);
    messages.push({ role: "assistant", content: "Command output" });
    await c.loadHistory();

    const rendered = descendants(h.root);
    const cards = executionRecords(h.root);
    assert.deepEqual(cards.map((card) => card.body.textContent), ["old-1", "old-2", "old-3"]);
    assert.ok(cards.every((card) => rendered.indexOf(card) < rendered.indexOf(row)),
      "a stored group must stay above the pending input even though the next canonical row follows it");
    assert.equal(row.nextElementSibling.querySelector(".msg.asst.md").textContent, "Command output");
  });

  test(`a recovery refresh keeps replay below its unacknowledged input (phone=${phone})`, async () => {
    const messages = [...replaySeamMessages(), { role: "assistant", content: "Previous answer" }]
      .map((message, index) => ({ ...message, message_id: index + 1 }));
    const h = retainedHistoryHarness(messages, { phone }), { c, root } = h;
    await c.loadHistory();
    const prompt = { role: "user", content: "Fix and audit the result", message_id: messages.length + 1 };
    const row = c.addUserBubble(prompt.content, undefined, root);
    // The original stream obtained the input ID before history caught up.
    row.dataset.messageId = String(prompt.message_id);
    const previous = row.previousElementSibling;
    c.pendingUserInputs.set("s", [{
      row, prompt: prompt.content, settled: true, minIndex: messages.length, submittedIndex: messages.length,
      afterHistoryKey: previous.dataset.canonicalIdentity, afterHistoryIndex: Number(previous.dataset.canonicalIndex),
    }]);
    const attaching = c.attachEvents();
    try {
      await h.settle();
      const call = { id: "audit-read", function: { name: "read_file", arguments: "{}" } };
      await h.frame(replaySeamFrame("tool", { id: call.id, name: call.function.name, phase: "finished", ok: true,
        output: "Audit result", user_message: { message_id: prompt.message_id },
      })
        + replaySeamFrame("thinking", { text: "Reviewing the audit" }));
      const { box } = c.recoveredView;
      const status = box.querySelector(".msg.pending");
      assert.equal(row.nextElementSibling, box);
      await c.loadHistory();
      assert.equal(row.nextElementSibling, box, "an unchanged history response keeps the input above replay");
      assert.equal(status, box.lastElementChild);
      assert.equal(status.hidden, false);
      assert.match(status.textContent, /^Thinking…/);

      messages.push(prompt, { role: "assistant", content: "", message_id: prompt.message_id + 1, tool_calls: [call] },
        { role: "tool", content: "Audit result", message_id: prompt.message_id + 2, tool_call_id: call.id });
      await c.loadHistory();
      assert.equal(row.parentNode, null);
      const rendered = descendants(root), inputs = root.querySelectorAll(".msg.user");
      const cards = executionRecords(root).slice(-2);
      assert.deepEqual(cards.map((node) => node.body.textContent), ["Audit result", "Reviewing the audit"]);
      assert.ok(rendered.indexOf(inputs[1]) < rendered.indexOf(cards[0]));
      assert.ok(rendered.indexOf(cards[1]) < rendered.indexOf(status));
    } finally {
      c.abortEvents();
      await attaching;
    }
  });

  test(`delayed replay stays ahead of its saved answer and yields status to the next prompt (phone=${phone})`, async () => {
    const messages = replaySeamMessages().map((message, index) => ({ ...message, message_id: index + 1 }));
    const h = retainedHistoryHarness(messages, { phone }), { c, root } = h;
    await c.loadHistory();
    const attaching = c.attachEvents();
    const timeline = () => descendants(root).flatMap((node) => {
      if (node.hidden) return [];
      if (node.matches(".msg.pending")) return ["status"];
      if (node.matches(".msg.user") || node.matches(".msg.asst.md") || node.matches(".msg.err")) return [node.textContent];
      return node.body && !node.classList.contains("execution-group") ? [node.body.textContent] : [];
    });
    const previous = ["Previous prompt", "old-1", "old-2", "old-3", "Replay-only result", "Replay-only reasoning"];
    try {
      await h.settle();
      await h.frame(replaySeamFrame("tool", {
        id: "replay-only", name: "read_file", phase: "finished", ok: true, output: "Replay-only result",
        user_message: { message_id: 1 },
      }) + replaySeamFrame("thinking", { text: "Replay-only reasoning" }));
      assert.deepEqual(timeline(), [...previous, "status"]);

      const nextCall = { id: "next", function: { name: "read_file", arguments: "{}" } };
      messages.push({ role: "assistant", message_id: 6, content: "Previous answer" },
        { role: "user", message_id: 7, content: "Fix and audit the result" },
        { role: "assistant", message_id: 8, content: "", tool_calls: [nextCall] },
        { role: "tool", message_id: 9, content: "Next turn result", tool_call_id: nextCall.id });
      const expected = [...previous, "Previous answer", "Fix and audit the result", "Next turn result"];
      await c.loadHistory();
      assert.deepEqual(timeline(), expected, "history can reach the next turn before replay sees its terminal frame");
      await c.loadHistory();
      assert.deepEqual(timeline(), expected, "an unchanged history response preserves both turn boundaries");
      await h.frame(replaySeamFrame("replace", { text: "Previous answer", message_id: 6 }));
      assert.deepEqual(timeline(), expected, "the moved replay still recognizes its persisted answer");

      c.addMsg = (role, text, cls) => {
        assert.equal(role, "err");
        const node = c.document.createElement("div");
        node.className = "msg " + cls;
        node.textContent = text;
        return root.appendChild(node);
      };
      await h.frame(replaySeamFrame("error", { error: "Previous turn failed after saving its answer" }));
      await attaching;
      assert.deepEqual(timeline(), [...previous.slice(0, 4), "Previous answer",
        "Previous turn failed after saving its answer", "Fix and audit the result", "Next turn result"]);
    } finally {
      c.abortEvents();
      await attaching;
    }
  });
}

for (const phone of [false, true]) {
  test(`a group stranded behind a newer reply returns to its run position (phone=${phone})`, async () => {
    const call = { id: "t1", type: "function", function: { name: "read_file", arguments: "{}" } };
    const messages = [
      { role: "user", content: "first" },
      { role: "assistant", content: "", tool_calls: [call] },
      { role: "tool", tool_call_id: "t1", content: "ok" },
      { role: "assistant", content: "answer after the tools" },
    ];
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    await c.loadHistory();
    const group = h.root.querySelector(".execution-group");
    assert.ok(group, "the completed card must be grouped");
    const cards = Array.from(group.querySelector(".execution-items").children);
    assert.ok(cards.length, "the group holds cards");
    // The harness builds rows without canonical indices, so give every card one
    // and keep the run contiguous; only the relative order is under test.
    cards.forEach((card, i) => { card.dataset.canonicalIndex = String(10 + i); });
    const minIndex = Math.min(...cards.map((card) => Number(card.dataset.canonicalIndex)));
    const reply = c.document.createElement("div");
    reply.className = "msg asst md";
    reply.dataset.canonicalIndex = String(minIndex + 1);
    reply.dataset.canonicalIdentity = "later-reply";
    reply.textContent = "answer after the tools";
    h.root.appendChild(reply);
    h.root.appendChild(group);
    const offset = () => Array.from(h.root.children).indexOf(group) - Array.from(h.root.children).indexOf(reply);
    assert.ok(offset() > 0, "the reproduction must strand the group behind the reply");
    c.executionGroupsFor(h.root).sync();
    assert.ok(offset() < 0, "one sync re-anchors the stranded group without a reload");
    const anchored = Array.from(h.root.children).indexOf(group);
    c.executionGroupsFor(h.root).sync();
    assert.equal(Array.from(h.root.children).indexOf(group), anchored, "a re-anchored group stays put");
    assert.equal(group.querySelector("summary").textContent, "Completed execution · " + cards.length, "cards stay in the group");
  });
}

test("a detached turn reattaches at its own position and settles older blocks", () => {
  const h = attachmentHarness(), c = h.c, root = c.$("msgs");
  const row = (index) => {
    const node = c.document.createElement("div");
    node.dataset.canonicalIndex = String(index);
    return node;
  };
  root.appendChild(row(1));
  const box = row(10);
  root.appendChild(box);
  root.appendChild(row(20));
  // History rebuilding the prefix takes the streaming turn out of the transcript.
  box.remove();
  const synced = [];
  Object.assign(c, {
    sessionId: "s", eventSession: "s", recoveredView: null, staleBox: null,
    turns: new Map([["s", { box }]]),
    ensureTranscriptOwner() {},
    shouldFollowOutput: () => true,
    attachPendingInputs() {},
    executionGroupsFor(node) { synced.push(node); return { restore() {}, sync() {} }; },
    displayedExecutionState: () => ({
      sessionId: "s", base: c.executionBase(), taskBusy: false, taskStates: new Map(),
    }),
    removeTranscriptPlaceholder() {},
    restoreDisplayedSources() {},
    followOutput() {},
    armHistoryFollow() {},
    syncStopButton() {},
  });
  const start = script.indexOf("function attachLiveBox(");
  vm.runInContext(script.slice(start, script.indexOf("\nfunction ", start)), c);
  c.attachLiveBox();
  const kids = Array.from(root.children);
  assert.equal(kids.indexOf(box), 1,
    "the detached turn returns between its own rows instead of after a later user row");
  assert.deepEqual(synced.map((node) => (node === root ? "root" : "box")), ["root", "box", "root"],
    "mounting the newest block settles the older blocks without waiting for another event");
});

for (const phone of [false, true]) {
  test(`recovered replay merges its final completed card into a side-note-split stored tail (phone=${phone})`, async () => {
  const first = Array.from({ length: 8 }, (_, i) => ({
    id: "stored-a-" + i, type: "function", function: { name: "read_file", arguments: "{}" },
  }));
  const second = Array.from({ length: 62 }, (_, i) => ({
    id: "stored-b-" + i, type: "function", function: { name: "read_file", arguments: "{}" },
  }));
  const sideNote = {
    role: "user",
    reasoning_content: "runtime-origin:synthetic-user:v1",
    content: "[side-note from=user ts=1700000000] Live guidance (side-note) from user:\n\n或者是不是overflow导致的?",
  };
  const messages = [
    { role: "user", content: "构造出的内容（没有落库）" },
    { role: "assistant", content: "构造出的内容（没有落库）", tool_calls: first },
    ...first.map((call) => ({ role: "tool", tool_call_id: call.id, content: "ok" })),
    sideNote,
    { role: "assistant", content: "", tool_calls: second },
    ...second.map((call) => ({ role: "tool", tool_call_id: call.id, content: "ok" })),
  ];
  const h = retainedHistoryHarness(messages, { phone }), c = h.c;
  const view = c.recoveredProgressView("s");
  c.eventSession = "s";
  c.recoveredView = view;
  const emit = (kind, value = {}) => c.handleReplayEvent("s", kind, JSON.stringify(value), view);
  emit("thinking_start");
  emit("thinking", { text: "first thought" });
  emit("thinking_done", { status: "completed" });
  emit("tool", { id: "run-1", name: "execute_command", phase: "started", arguments: "{}" });
  emit("tool", { id: "run-1", name: "execute_command", phase: "finished", ok: true, output: "ok" });
  emit("thinking_start");
  emit("thinking", { text: "second thought" });
  emit("thinking_done", { status: "completed" });
  emit("replace", { text: "Processing the recovered results." });
  await c.loadHistory();
    const summaries = () => Array.from(h.root.querySelectorAll(".execution-group"),
      (group) => group.querySelector("summary").textContent);
    assert.deepEqual(summaries(), ["Completed execution · 8", "Completed execution · 65"],
      "the recovered cards must merge into the stored group after the side-note boundary");
    assert.equal(executionRecords(h.root).length, 73, "every stored and recovered card is preserved");
    assert.equal(view.box.querySelectorAll(".execution-group").length, 0,
      "the recovered box must not expose a second execution group");
    assert.equal(executionRecords(view.box).length, 0,
      "no completed recovered card remains outside the stored group");
    assert.equal(visibleAssistantAnswers(view.box).length, 1, "the reply advances the execution boundary");
    assert.equal(view.box.querySelectorAll(".pending").length, 1,
      "the recovered activity status stays in the box");
    c.executionGroupsFor(h.root, true).sync();
    assert.deepEqual(summaries(), ["Completed execution · 8", "Completed execution · 65"],
      "a later root sync must not unmerge the recovered final card");
    assert.equal(executionRecords(view.box).length, 0);
    view.remove();
  });
}

for (const phone of [false, true]) {
  test(`recovered replay merges a single completed card into a side-note-split stored tail (phone=${phone})`, async () => {
    const first = Array.from({ length: 8 }, (_, i) => ({
      id: "stored-a-" + i, type: "function", function: { name: "read_file", arguments: "{}" },
    }));
    const second = Array.from({ length: 62 }, (_, i) => ({
      id: "stored-b-" + i, type: "function", function: { name: "read_file", arguments: "{}" },
    }));
    const sideNote = {
      role: "user",
      reasoning_content: "runtime-origin:synthetic-user:v1",
      content: "[side-note from=user ts=1700000000] Live guidance (side-note) from user:\n\n或者是不是overflow导致的?",
    };
    const messages = [
      { role: "user", content: "构造出的内容（没有落库）" },
      { role: "assistant", content: "构造出的内容（没有落库）", tool_calls: first },
      ...first.map((call) => ({ role: "tool", tool_call_id: call.id, content: "ok" })),
      sideNote,
      { role: "assistant", content: "", tool_calls: second },
      ...second.map((call) => ({ role: "tool", tool_call_id: call.id, content: "ok" })),
    ];
    const h = retainedHistoryHarness(messages, { phone }), c = h.c;
    const view = c.recoveredProgressView("s");
    c.eventSession = "s";
    c.recoveredView = view;
    const emit = (kind, value = {}) => c.handleReplayEvent("s", kind, JSON.stringify(value), view);
    emit("thinking_start");
    emit("thinking", { text: "only recovered thought" });
    emit("thinking_done", { status: "completed" });
    assert.equal(view.box.querySelectorAll(".execution-group").length, 0,
      "a single completed recovered card forms no recovered execution group");
    emit("replace", { text: "Processing the recovered results." });
    await c.loadHistory();
    const summaries = () => Array.from(h.root.querySelectorAll(".execution-group"),
      (group) => group.querySelector("summary").textContent);
    assert.deepEqual(summaries(), ["Completed execution · 8", "Completed execution · 63"],
      "the single recovered completed card must merge into the stored group after the side-note boundary");
    assert.equal(executionRecords(h.root).length, 71, "every stored and recovered card is preserved");
    assert.equal(view.box.querySelectorAll(".execution-group").length, 0,
      "the recovered box must not expose a second execution group");
    assert.equal(executionRecords(view.box).length, 0,
      "no completed recovered card remains outside the stored group");
    assert.equal(visibleAssistantAnswers(view.box).length, 1, "the reply advances the execution boundary");
    assert.equal(view.box.querySelectorAll(".pending").length, 1,
      "the recovered activity status stays in the box");
    c.executionGroupsFor(h.root, true).sync();
    assert.deepEqual(summaries(), ["Completed execution · 8", "Completed execution · 63"],
      "a later root sync must not unmerge the single recovered completed card");
    assert.equal(executionRecords(view.box).length, 0);
    assert.equal(view.box.querySelectorAll(".pending").length, 1,
      "the recovered activity status remains after a root sync");
    view.remove();
  });
}
