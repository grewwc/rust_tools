// Run with: node --test src/bin/ai/serve/app_promptrail.test.cjs
// Exercise the desktop prompt rail: tick build, active tracking, hover card,
// click jump, phone suppression, and the markup/CSS contract.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { test } = require("node:test");

const html = fs.readFileSync(process.env.ASERVE_PROMPTRAIL_APP || path.join(__dirname, "app.html"), "utf8");
const style = html.match(/<style>([\s\S]*?)<\/style>/)[1];
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

function between(start, end) {
  const a = script.indexOf(start), b = script.indexOf(end, a);
  assert.ok(a >= 0 && b > a, "missing prompt rail source: " + start);
  return script.slice(a, b);
}

function node(tag, className = "") {
  const classes = new Set(className ? className.split(/\s+/).filter(Boolean) : []);
  const listeners = new Map();
  const scrolls = [];
  let text = "";
  const el = {
    tagName: tag.toUpperCase(),
    nodeType: 1,
    children: [],
    parentNode: null,
    dataset: {},
    style: {},
    hidden: false,
    offsetTop: 0,
    offsetHeight: 0,
    scrollTop: 0,
    scrollHeight: 0,
    clientHeight: 0,
    attributes: {},
    onclick: null,
    get className() { return [...classes].join(" "); },
    set className(value) {
      classes.clear();
      String(value).split(/\s+/).filter(Boolean).forEach((name) => classes.add(name));
    },
    classList: {
      add: (...names) => names.forEach((name) => classes.add(name)),
      remove: (...names) => names.forEach((name) => classes.delete(name)),
      contains: (name) => classes.has(name),
      toggle: (name, on) => on ? classes.add(name) : classes.delete(name),
    },
    get textContent() { return text + el.children.map((child) => child.textContent).join(""); },
    set textContent(value) {
      text = String(value);
      el.children.forEach((child) => { child.parentNode = null; });
      el.children = [];
    },
    get nextElementSibling() {
      if (!el.parentNode) return null;
      const index = el.parentNode.children.indexOf(el);
      return index >= 0 ? el.parentNode.children[index + 1] || null : null;
    },
    appendChild(child) {
      child.parentNode = el;
      el.children.push(child);
      return child;
    },
    setAttribute(name, value) { el.attributes[name] = String(value); },
    addEventListener(type, listener) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(listener);
    },
    dispatch(type, event = {}) {
      for (const listener of listeners.get(type) || []) listener(event);
    },
    matches(selector) {
      return selector.split(",").some((part) => {
        const match = part.trim().match(/^(\w+)?((?:\.[\w-]+)*)$/);
        if (!match) return false;
        if (match[1] && match[1].toUpperCase() !== el.tagName) return false;
        const names = (match[2] || "").split(".").filter(Boolean);
        return names.every((name) => classes.has(name));
      });
    },
    querySelectorAll(selector) {
      const result = [];
      const visit = (parent) => parent.children.forEach((child) => {
        if (child.matches(selector)) result.push(child);
        visit(child);
      });
      visit(el);
      return result;
    },
    querySelector(selector) { return el.querySelectorAll(selector)[0] || null; },
    scrollIntoView(options) { scrolls.push({ node: el, options }); },
  };
  if (className) el.className = className;
  el._scrolls = scrolls;
  return el;
}

function harness({ phone = false, turns = [] } = {}) {
  const msgs = node("div");
  const rail = node("nav");
  rail.hidden = true;
  const card = node("div");
  card.hidden = true;
  const title = node("div", "ptitle");
  const excerpt = node("div", "pexcerpt");
  card.appendChild(title);
  card.appendChild(excerpt);
  const msgwrap = node("div");
  const elements = { msgs, promptrail: rail, promptrailcard: card, msgwrap };

  turns.forEach((turn, i) => {
    const row = node("div", "user-msg-row");
    const bubble = node("div", "msg user" + (turn.sideNote ? " side-note" : ""));
    bubble.dataset.question = turn.prompt;
    bubble.dataset.historyIndex = String(i * 2);
    if (turn.sideNote) bubble.dataset.sideNote = "true";
    bubble.textContent = turn.prompt;
    row.appendChild(bubble);
    row.offsetTop = i * 500;
    row.offsetHeight = 40;
    msgs.appendChild(row);
    if (turn.answer) {
      const group = node("div", "turn");
      const answer = node("div", "msg asst md");
      const body = node("div", "answer-body");
      body.textContent = turn.answer;
      answer.appendChild(body);
      const actions = node("div", "answer-actions");
      actions.textContent = "copy";
      answer.appendChild(actions);
      group.appendChild(answer);
      msgs.appendChild(group);
    }
  });

  let isPhone = phone;
  const timers = [];
  const windowListeners = [];
  const context = vm.createContext({
    document: { createElement: (tag) => node(tag) },
    $: (id) => elements[id] || null,
    window: {
      innerHeight: 900,
      addEventListener: (type, listener) => windowListeners.push({ type, listener }),
    },
    isPhoneLayout: () => isPhone,
    setTimeout: (fn) => { timers.push(fn); return timers.length; },
    clearTimeout() {},
    outputFollowSuspended: false,
  });
  vm.runInContext(between("function promptRailRow(", "function historyRowsOf("), context);
  return {
    context, elements, msgs, rail, card, title, excerpt, timers, windowListeners,
    buttons: () => rail.children,
    setPhone(value) { isPhone = value; },
    flushTimers() { while (timers.length) timers.shift()(); },
  };
}

test("desktop rail builds one tick per mounted prompt and follows the reading position", () => {
  const h = harness({ turns: [
    { prompt: "first prompt", answer: "first answer" },
    { prompt: "second prompt", answer: "second answer" },
    { prompt: "third prompt", answer: "third answer" },
    { prompt: "fourth prompt" },
  ] });
  h.msgs.scrollHeight = 2000;
  h.msgs.clientHeight = 800;
  h.msgs.scrollTop = 500;
  h.context.syncPromptRail();
  assert.equal(h.rail.hidden, false);
  assert.equal(h.buttons().length, 4);
  assert.equal(h.rail.style.gap, "6px", "default rhythm keeps the screenshot's 20px tick spacing");
  assert.equal(h.buttons()[0].attributes["aria-label"], "first prompt");
  assert.equal(h.buttons()[1].classList.contains("cur"), true, "middle reading position is active");
  assert.equal(h.buttons()[0].classList.contains("near1"), true);
  assert.equal(h.buttons()[2].classList.contains("near1"), true);
  assert.equal(h.buttons()[3].classList.contains("near2"), true);

  h.msgs.scrollTop = 1200; // at the bottom: the newest prompt is active
  h.msgs.dispatch("scroll");
  assert.equal(h.buttons()[3].classList.contains("cur"), true);
  assert.equal(h.buttons()[1].classList.contains("near2"), true);
  assert.equal(h.buttons()[0].classList.contains("near2"), false);
});

test("hover and keyboard focus preview the prompt with its final answer", () => {
  const h = harness({ turns: [
    { prompt: "first prompt", answer: "first answer" },
    { prompt: "second prompt" },
  ] });
  h.context.syncPromptRail();
  h.buttons()[0].dispatch("mouseenter");
  assert.equal(h.card.hidden, false);
  assert.equal(h.title.textContent, "first prompt");
  assert.equal(h.excerpt.textContent, "first answer", "preview reads the answer body without the copy chrome");
  assert.equal(h.excerpt.hidden, false);
  h.buttons()[0].dispatch("mouseleave");
  assert.equal(h.card.hidden, true);

  h.buttons()[1].dispatch("focus");
  assert.equal(h.card.hidden, false);
  assert.equal(h.title.textContent, "second prompt");
  assert.equal(h.excerpt.textContent, "");
  assert.equal(h.excerpt.hidden, true, "a pending turn shows only its prompt");
  h.buttons()[1].dispatch("blur");
  assert.equal(h.card.hidden, true);
});

test("clicking a tick jumps to the row, suspends output follow, and flashes the target", () => {
  const h = harness({ turns: [
    { prompt: "first prompt", answer: "first answer" },
    { prompt: "second prompt", answer: "second answer" },
  ] });
  h.msgs.scrollHeight = 1000;
  h.msgs.clientHeight = 800;
  h.msgs.scrollTop = 0;
  h.context.syncPromptRail();
  let stopped = false;
  h.buttons()[1].onclick({ stopPropagation() { stopped = true; } });
  assert.equal(stopped, true);
  const row = h.msgs.children[2];
  assert.equal(row._scrolls.length, 1);
  assert.equal(row._scrolls[0].options.behavior, "instant");
  assert.equal(row._scrolls[0].options.block, "center");
  assert.equal(row.classList.contains("flash"), true);
  assert.equal(h.context.outputFollowSuspended, true);
  assert.equal(h.buttons()[1].classList.contains("cur"), true);
  h.flushTimers();
  assert.equal(row.classList.contains("flash"), false);
});

test("wheel over the rail scrolls the transcript and updates the active tick", () => {
  const h = harness({ turns: [
    { prompt: "one", answer: "a" },
    { prompt: "two", answer: "b" },
    { prompt: "three", answer: "c" },
    { prompt: "four", answer: "d" },
  ] });
  h.msgs.scrollHeight = 2000;
  h.msgs.clientHeight = 800;
  h.msgs.scrollTop = 500;
  h.context.syncPromptRail();
  assert.equal(h.buttons()[1].classList.contains("cur"), true);

  let prevented = false;
  h.rail.dispatch("wheel", { deltaY: 300, deltaMode: 0, preventDefault() { prevented = true; } });
  assert.equal(prevented, true);
  assert.equal(h.msgs.scrollTop, 800);
  assert.equal(h.buttons()[2].classList.contains("cur"), true);

  h.rail.dispatch("wheel", { deltaY: -10, deltaMode: 1, preventDefault() {} });
  assert.equal(h.msgs.scrollTop, 620, "line-mode deltas convert to pixels");
  assert.equal(h.buttons()[1].classList.contains("cur"), true);

  let zeroPrevented = false;
  h.rail.dispatch("wheel", { deltaY: 0, deltaMode: 0, preventDefault() { zeroPrevented = true; } });
  assert.equal(zeroPrevented, false, "a horizontal-only wheel event stays untouched");
});

test("a tick still reaches the remounted row after a transcript rebuild", () => {
  const h = harness({ turns: [{ prompt: "only prompt", answer: "answer" }] });
  h.context.syncPromptRail();
  const tick = h.buttons()[0];
  // A history refresh replaces every mounted row before the next animation
  // frame rebuilds the ticks; the click must resolve the row mounted now.
  h.msgs.textContent = "";
  const row = h.context.document.createElement("div");
  row.className = "user-msg-row";
  const bubble = h.context.document.createElement("div");
  bubble.className = "msg user";
  bubble.dataset.question = "only prompt";
  bubble.dataset.historyIndex = "0";
  bubble.textContent = "only prompt";
  row.appendChild(bubble);
  h.msgs.appendChild(row);
  tick.onclick({ stopPropagation() {} });
  assert.equal(row._scrolls.length, 1);
  assert.equal(row.classList.contains("flash"), true);
});

test("phone layout hides the rail and switching back to desktop rebuilds it", () => {
  const h = harness({ phone: true, turns: [{ prompt: "phone prompt", answer: "phone answer" }] });
  h.context.syncPromptRail();
  assert.equal(h.rail.hidden, true);
  assert.equal(h.buttons().length, 0);
  assert.equal(h.card.hidden, true);

  h.setPhone(false);
  h.context.syncPromptRail();
  assert.equal(h.rail.hidden, false);
  assert.equal(h.buttons().length, 1);
  h.buttons()[0].dispatch("mouseenter");
  assert.equal(h.card.hidden, false);
});

test("an empty transcript keeps the rail hidden and side notes are marked", () => {
  const empty = harness({ turns: [] });
  empty.context.syncPromptRail();
  assert.equal(empty.rail.hidden, true);
  assert.equal(empty.buttons().length, 0);

  const side = harness({ turns: [{ prompt: "live guidance", sideNote: true, answer: "handled" }] });
  side.context.syncPromptRail();
  assert.equal(side.buttons()[0].classList.contains("side-note"), true);
});

test("prompt rail markup sits inside #msgwrap before #msgs and its CSS is desktop-only", () => {
  const msgwrap = html.indexOf('<div id="msgwrap">');
  const msgs = html.indexOf('<div id="msgs"');
  const rail = html.indexOf('<nav id="promptrail"');
  const card = html.indexOf('<div id="promptrailcard"');
  assert.ok(msgwrap > 0 && rail > msgwrap && card > rail && msgs > card,
    "rail and card precede the transcript so the question panel keeps its layout");

  const shared = style.slice(0, style.indexOf("@media (min-width:701px)"));
  assert.doesNotMatch(shared, /#promptrail/, "phone-applicable CSS must not carry the desktop rail");
  const desktop = style.slice(style.indexOf("@media (min-width:701px)"), style.indexOf("@media (min-width:701px) and (max-width:1100px)"));
  assert.match(desktop, /#promptrail \{/);
  assert.match(desktop, /#promptrail\[hidden\] \{ display:none; \}/);
  assert.match(desktop, /#promptrail \{[^}]*left:max\(-18px, calc\(4px - 2\.0833%\)\)/,
    "ticks sit near the sidebar edge instead of hugging the message column");
  assert.match(desktop, /#promptrailcard \{/);
  assert.match(desktop, /#promptrailcard \{[^}]*left:max\(14px, calc\(36px - 2\.0833%\)\)/);
  assert.match(desktop, /#promptrailcard \.ptitle \{/);
  assert.match(desktop, /#promptrailcard \.pexcerpt \{/);
  assert.match(script, /if \(typeof syncPromptRail === "function"\) syncPromptRail\(\);/,
    "transcript mutations refresh the rail");
  assert.doesNotMatch(html, /id="promptnav"|id="promptlist"/,
    "the sidebar prompt index is gone: the rail replaces it");
});
