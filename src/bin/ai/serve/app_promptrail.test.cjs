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
  const frames = [];
  let rafNow = 0;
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
    requestAnimationFrame: (fn) => { frames.push(fn); return frames.length; },
    cancelAnimationFrame() {},
    performance: { now: () => rafNow },
    outputFollowSuspended: false,
  });
  vm.runInContext(between("function promptRailRow(", "function historyRowsOf("), context);
  return {
    context, elements, msgs, rail, card, title, excerpt, timers, frames, windowListeners,
    buttons: () => rail.children,
    setPhone(value) { isPhone = value; },
    flushTimers() { while (timers.length) timers.shift()(); },
    advanceFrame(step = 16) { rafNow += step; const fn = frames.shift(); if (fn) fn(rafNow); return frames.length; },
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
  assert.equal(h.rail.style.gap, "2px", "default rhythm keeps tick spacing tight");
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

test("wheel over the rail rolls its own ticks under the pointer without scrolling the page", () => {
  const turns = Array.from({ length: 60 }, (_, i) => ({ prompt: "prompt " + i }));
  const h = harness({ turns });
  h.msgs.scrollHeight = 2000;
  h.msgs.clientHeight = 800;
  h.msgs.scrollTop = 0;
  h.rail.clientHeight = 200;
  h.rail.scrollHeight = 60 * 12;
  h.rail.scrollTop = 0;
  h.context.syncPromptRail();
  assert.equal(h.buttons().length, 60, "every prompt keeps its own tick inside the scrollable rail");
  assert.equal(h.rail.style.gap, "2px");
  h.buttons().forEach((button, index) => {
    button.getBoundingClientRect = () => {
      const top = 100 + index * 12 - h.rail.scrollTop;
      return { top, bottom: top + 10, height: 10, width: 22 };
    };
  });
  const clientY = 100 + 5 * 12 + 5; // pointer sits on tick 5
  h.rail.dispatch("mousemove", { clientY });
  assert.equal(h.buttons()[5].classList.contains("railpick"), true);
  assert.equal(h.title.textContent, "prompt 5");

  let prevented = false;
  h.rail.dispatch("wheel", { deltaY: 40, deltaMode: 0, clientY, preventDefault() { prevented = true; } });
  assert.equal(prevented, true, "wheel over the rail never falls through to page scroll");
  assert.equal(h.rail.scrollTop, 40, "the rail's own tick viewport scrolls");
  assert.equal(h.msgs.scrollTop, 0, "the transcript page stays put");
  const picked = h.buttons().filter((button) => button.classList.contains("railpick"));
  assert.equal(picked.length, 1);
  assert.equal(picked[0]._railIndex, 8, "the tick now under the pointer becomes the selected one");
  assert.equal(h.title.textContent, "prompt 8");
  assert.equal(h.card.hidden, false, "the preview follows the hovered tick");

  h.rail.dispatch("wheel", { deltaY: 5000, deltaMode: 0, clientY, preventDefault() {} });
  assert.equal(h.rail.scrollTop, h.rail.scrollHeight - h.rail.clientHeight,
    "rail scrolling clamps to its own tick list");
  let zeroPrevented = false;
  h.rail.dispatch("wheel", { deltaY: 0, deltaMode: 0, preventDefault() { zeroPrevented = true; } });
  assert.equal(zeroPrevented, true, "even a zero wheel is consumed by the rail");
  assert.equal(h.msgs.scrollTop, 0);
});

test("wheel up over the rail asks for older history when it reaches the top", () => {
  const turns = Array.from({ length: 60 }, (_, i) => ({ prompt: "prompt " + i }));
  const h = harness({ turns });
  h.msgs.scrollHeight = 2000;
  h.msgs.clientHeight = 800;
  h.rail.clientHeight = 200;
  h.rail.scrollHeight = 60 * 12;
  h.context.syncPromptRail();
  h.buttons().forEach((button, index) => {
    button.getBoundingClientRect = () => {
      const top = 100 + index * 12 - h.rail.scrollTop;
      return { top, bottom: top + 10, height: 10, width: 22 };
    };
  });
  let olderLoads = 0;
  h.context.loadOlderHistory = () => { olderLoads++; };
  h.rail.scrollTop = 40;
  h.rail.dispatch("wheel", { deltaY: -40, deltaMode: 0, clientY: 160, preventDefault() {} });
  assert.equal(h.rail.scrollTop, 0);
  assert.equal(olderLoads, 1, "reaching the top while wheeling up requests older history");
  h.rail.dispatch("wheel", { deltaY: -40, deltaMode: 0, clientY: 160, preventDefault() {} });
  assert.equal(olderLoads, 2, "overscrolling past the top keeps requesting the next older page");
  h.rail.dispatch("wheel", { deltaY: 40, deltaMode: 0, clientY: 160, preventDefault() {} });
  assert.equal(olderLoads, 2, "wheeling down never requests older history");
  h.rail.scrollTop = h.rail.scrollHeight - h.rail.clientHeight;
  h.rail.dispatch("wheel", { deltaY: 40, deltaMode: 0, clientY: 160, preventDefault() {} });
  assert.equal(olderLoads, 2, "pushing down at the bottom leaves older loading untouched");

  const short = harness({ turns: [{ prompt: "one" }] });
  short.msgs.scrollHeight = 400;
  short.msgs.clientHeight = 400;
  short.rail.clientHeight = 200;
  short.rail.scrollHeight = 200;
  short.context.syncPromptRail();
  let shortLoads = 0;
  short.context.loadOlderHistory = () => { shortLoads++; };
  short.rail.dispatch("wheel", { deltaY: -40, deltaMode: 0, preventDefault() {} });
  assert.equal(shortLoads, 1, "an unscrollable rail also forwards upward wheel to older history");
  short.rail.dispatch("wheel", { deltaY: 40, deltaMode: 0, preventDefault() {} });
  assert.equal(shortLoads, 1, "downward wheel on a short rail stays local");
});

test("wheel over a short rail drives a continuous squeeze-and-spring on the rail column", () => {
  const h = harness({ turns: [{ prompt: "one" }, { prompt: "two" }, { prompt: "three" }, { prompt: "four" }] });
  h.msgs.scrollHeight = 400;
  h.msgs.clientHeight = 400;
  h.msgs.scrollTop = 0;
  h.rail.clientHeight = 200;
  h.rail.scrollHeight = 200;
  h.context.syncPromptRail();
  // Hover the second tick; the hovered tick is the selected cursor.
  h.buttons()[1].dispatch("mouseenter", {});
  let prevented = false;
  h.rail.dispatch("wheel", { deltaY: 40, deltaMode: 0, preventDefault() { prevented = true; } });
  assert.equal(prevented, true);
  assert.equal(String(h.rail.style.transform || ""), "",
    "a fresh squeeze starts from the resting transform without an instant jump");
  h.advanceFrame(16);
  assert.match(String(h.rail.style.transform || ""), /scale\(/,
    "the first frame eases the whole rail column into the squeeze");
  assert.equal(h.buttons()[1].classList.contains("railpick"), true,
    "the hovered/selected tick keeps its own appearance");
  assert.equal(h.buttons()[1].style.transform, undefined,
    "the selected tick is not animated individually");
  assert.equal(h.rail.scrollTop, 0, "a rail that fits does not scroll");
  assert.equal(h.msgs.scrollTop, 0, "and the page stays put");
  const first = h.rail.style.transform;
  h.advanceFrame(16);
  assert.notEqual(h.rail.style.transform, first, "the spring advances every animation frame");
  h.rail.dispatch("wheel", { deltaY: -40, deltaMode: 0, preventDefault() {} });
  assert.match(String(h.rail.style.transform || ""), /scale\(/,
    "pushing the other way blends smoothly into the same spring instead of restarting");
  for (let i = 0; i < 240 && h.frames.length; i++) h.advanceFrame(16);
  assert.equal(String(h.rail.style.transform || ""), "",
    "the spring settles back to the resting transform");
});

test("loading more rail entries keeps the rail's scroll anchored to the visible ticks", () => {
  const turns = Array.from({ length: 30 }, (_, i) => ({ prompt: "prompt " + i }));
  const h = harness({ turns });
  h.msgs.scrollHeight = 2000;
  h.msgs.clientHeight = 800;
  h.msgs.scrollTop = 1000;
  h.rail.clientHeight = 200;
  h.rail.scrollHeight = 30 * 12;
  h.context.syncPromptRail();
  assert.equal(h.buttons().length, 30);
  h.buttons().forEach((button, index) => { button.offsetTop = index * 12; button.offsetHeight = 10; });
  h.rail.scrollTop = 84; // first fully visible tick is prompt 7
  h.buttons()[7].dispatch("mouseenter");
  assert.equal(h.buttons()[7].classList.contains("railpick"), true);
  assert.equal(h.title.textContent, "prompt 7");

  const older = 5;
  for (let i = older - 1; i >= 0; i--) {
    const row = node("div", "user-msg-row");
    const bubble = node("div", "msg user");
    bubble.dataset.question = "older " + i;
    bubble.dataset.historyIndex = "old-" + i;
    bubble.textContent = "older " + i;
    row.appendChild(bubble);
    h.msgs.children.unshift(row);
    row.parentNode = h.msgs;
  }
  h.msgs.children.forEach((row, index) => { row.offsetTop = index * 500; });
  h.msgs.scrollHeight = 17500;
  h.msgs.scrollTop = 1000 + older * 500;
  h.context.syncPromptRail();

  assert.equal(h.buttons().length, 35, "loading older prompts adds ticks to the same fixed-height rail");
  assert.equal(h.rail.scrollTop, 144, "the visible ticks stay anchored while older prompts prepend");
  const picked = h.buttons().filter((button) => button.classList.contains("railpick"));
  assert.equal(picked.length, 1);
  assert.equal(picked[0]._railIndex, 12);
  assert.equal(h.title.textContent, "prompt 7", "the hovered tick survives the rebuild");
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
  assert.match(desktop, /#promptrail \{[^}]*position:fixed;[^}]*top:50%; transform:translateY\(-50%\);/,
    "rail keeps one fixed box centered on the screen instead of drifting with the message area");
  assert.match(desktop, /#promptrail \{[^}]*height:320px; max-height:calc\(100vh - 220px\); min-height:160px;/,
    "rail stays a short fixed-length strip while extra ticks cycle through it");
  assert.match(desktop, /#promptrail \{[^}]*overflow-y:auto/,
    "the rail scrolls its own ticks instead of moving the page");
  assert.match(desktop, /#promptrail \{[^}]*will-change:transform;/,
    "the short-rail squeeze is driven as a continuous transform spring");
  assert.doesNotMatch(desktop, /@keyframes rail-squeeze/,
    "the squeeze is not restarted as a CSS keyframe on every wheel tick");
  assert.match(desktop, /#promptrailcard \{/);
  assert.match(desktop, /#promptrailcard \{[^}]*left:max\(14px, calc\(36px - 2\.0833%\)\)/);
  assert.match(desktop, /#promptrailcard \.ptitle \{/);
  assert.match(desktop, /#promptrailcard \.pexcerpt \{/);
  assert.match(script, /if \(typeof syncPromptRail === "function"\) syncPromptRail\(\);/,
    "transcript mutations refresh the rail");
  assert.doesNotMatch(html, /id="promptnav"|id="promptlist"/,
    "the sidebar prompt index is gone: the rail replaces it");
});
