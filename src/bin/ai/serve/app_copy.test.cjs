// Run with: node --test src/bin/ai/serve/app_copy.test.cjs
// Exercise the page's renderer, delegated clicks and completion hooks without
// network access or a browser dependency.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const html = fs.readFileSync(process.env.ASERVE_TEST_APP_HTML || path.join(__dirname, "app.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
function between(start, end) {
  const first = script.indexOf(start), last = script.indexOf(end, first);
  assert.ok(first >= 0 && last > first, `${start} through ${end}`);
  return script.slice(first, last);
}

function harness({ clipboard, fallback = true, phone = false } = {}) {
  const copied = [], areas = [], focusCalls = [];
  const document = { activeElement: null, listeners: {}, addEventListener(type, listener) { this.listeners[type] = listener; } };
  class Element {
    constructor(tag) {
      this.tagName = tag.toUpperCase();
      this.children = [];
      this.parentNode = null;
      this.dataset = {};
      this.style = {};
      this.attributes = {};
      this.className = "";
      this.disabled = false;
      this.listeners = {};
      this.classList = {
        contains: (name) => this.className.split(/\s+/).includes(name),
        add: (...names) => { this.className = [...new Set(this.className.split(/\s+/).filter(Boolean).concat(names))].join(" "); },
        remove: (...names) => { this.className = this.className.split(/\s+/).filter((name) => !names.includes(name)).join(" "); },
      };
    }
    get firstChild() { return this.children[0] || null; }
    get nodeType() { return this.tagName === "#TEXT" ? 3 : 1; }
    get parentElement() { return this.parentNode; }
    contains(child) { for (; child; child = child.parentNode) if (child === this) return true; return false; }
    addEventListener(type, listener) { this.listeners[type] = listener; }
    get lastElementChild() { return this.children.at(-1) || null; }
    get nextElementSibling() { return this.parentNode?.children[this.parentNode.children.indexOf(this) + 1] || null; }
    get isConnected() { return this === document.body || !!this.parentNode?.isConnected; }
    appendChild(child) {
      child.remove();
      child.parentNode = this;
      this.children.push(child);
      return child;
    }
    insertBefore(child, before) {
      if (before === null) return this.appendChild(child);
      child.remove();
      const index = this.children.indexOf(before);
      assert.ok(index >= 0, "the insertion anchor is a child");
      this.children.splice(index, 0, child);
      child.parentNode = this;
      return child;
    }
    removeChild(child) {
      assert.ok(this.children.includes(child));
      this.children.splice(this.children.indexOf(child), 1);
      child.parentNode = null;
      return child;
    }
    replaceChild(next, current) {
      const index = this.children.indexOf(current);
      assert.ok(index >= 0, "the replaced node is a child");
      next.remove();
      this.children[index] = next;
      current.parentNode = null;
      next.parentNode = this;
      return current;
    }
    remove() { if (this.parentNode) this.parentNode.removeChild(this); }
    after(...nodes) {
      const anchor = this.nextElementSibling;
      for (const node of nodes) this.parentNode.insertBefore(node, anchor);
    }
    setAttribute(name, value) { this.attributes[name] = String(value); }
    getAttribute(name) { return this.attributes[name] ?? null; }
    matches(selector) {
      if (selector.startsWith("#")) return this.id === selector.slice(1);
      const attr = /^\[([\w-]+)\]$/.exec(selector);
      if (attr) return this.getAttribute(attr[1]) !== null;
      const tag = /^[\w-]+/.exec(selector);
      const classes = [...selector.matchAll(/\.([\w-]+)/g)].map((match) => match[1]);
      return (!tag || this.tagName === tag[0].toUpperCase()) && classes.every((name) => this.classList.contains(name));
    }
    closest(selector) {
      for (let node = this; node; node = node.parentNode) {
        if (selector.split(",").some((part) => node.matches(part.trim()))) return node;
      }
      return null;
    }
    querySelectorAll(selector) {
      return this.children.flatMap((child) => [
        ...(selector.split(",").some((part) => child.matches(part.trim())) ? [child] : []),
        ...child.querySelectorAll(selector),
      ]);
    }
    querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
    set innerHTML(markup) {
      while (this.firstChild) this.firstChild.remove();
      this.text = undefined;
      if (markup) {
        const fragment = new Element("#text");
        fragment.markup = String(markup);
        this.appendChild(fragment);
      }
    }
    get innerHTML() { return this.markup ?? this.children.map((child) => child.innerHTML).join(""); }
    set textContent(value) {
      while (this.firstChild) this.firstChild.remove();
      this.markup = undefined;
      this.text = String(value);
    }
    get textContent() {
      if (this.text !== undefined) return this.text;
      if (this.markup !== undefined) return this.markup.replace(/<[^>]*>/g, "").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&");
      return this.children.map((child) => child.textContent).join("");
    }
    get innerText() { return this.renderedText ?? this.textContent; }
    focus(options) { document.activeElement = this; focusCalls.push({ element: this, options }); }
    select() { this.focus(); this.setSelectionRange(0, this.value.length); }
    setSelectionRange(start, end) { this.selectionStart = start; this.selectionEnd = end; }
  }
  document.createElement = (tag) => {
    const node = new Element(tag);
    if (tag === "textarea") areas.push(node);
    return node;
  };
  document.body = new Element("body");
  document.execCommand = (command) => {
    assert.equal(command, "copy");
    const area = document.activeElement;
    copied.push(area.value);
    if (fallback instanceof Error) throw fallback;
    return fallback;
  };
  const msgs = document.createElement("div");
  document.body.appendChild(msgs);
  const prompt = new Element("textarea");
  prompt.value = "";
  document.body.appendChild(prompt);
  const rates = new Map();
  const context = vm.createContext({
    document, window: {}, $: (id) => id === "prompt" ? prompt : msgs,
    promptComposing: false, promptHistory: null, traceMark() {}, growPrompt() {}, persistDraft() {},
    sessionId: "s", isPhoneLayout: () => phone,
    localStorage: { getItem: (key) => rates.get(key) || null, setItem: (key, value) => rates.set(key, value) },
    shouldFollowOutput: () => false, followOutput() {}, updateQuestionButton() {}, decorateAndLoad() {},
    setTimeout: () => 1, clearTimeout() {}, setInterval: () => 1, clearInterval() {},
    formatElapsed: () => "0:00",
    createLiveActivity: () => ({
      label: () => "Processing…", setPhase() {}, anchor() {}, finish() {}, tool() {}, subagents() {},
      reconcileSubagents: () => false,
    }),
    ...(clipboard === undefined ? {} : { navigator: { clipboard } }),
  });
  vm.runInContext(between("// BEGIN execution model", "// END execution model"), context);
  vm.runInContext(between("const esc =", "function sessionTitle("), context);
  vm.runInContext(between("function textOf(", "// Persisted runtime origin sidecar"), context);
  vm.runInContext(between("function insertPromptText(", "// --- native phone actions"), context);
  vm.runInContext(between("function addMsg(", "// --- server-side media"), context);
  vm.runInContext(between("const RATE_STORAGE =", "function addFold("), context);
  // History rows and the replay view call these page-level helpers, so load
  // their real definitions instead of reimplementing them in the harness.
  vm.runInContext(between("function isRuntimeSyntheticUser(", "// History is the only durable trace"), context);
  vm.runInContext(between("const userInputStarts =", "function baseNameOf("), context);
  return {
    context, document, msgs, prompt, copied, areas, focusCalls,
    answer: (text, parent = msgs) => context.addMsgMd(text, parent),
    tap: (target) => context.handlePreviewClick({ target }),
  };
}

function streamHarness(options) {
  const h = harness(options);
  const box = h.document.createElement("div"), liveEntry = { box };
  h.msgs.appendChild(box);
  Object.assign(h.context, {
    box, sid: "s", sessionId: "s", sendBase: "", liveEntry, turns: new Map([["s", liveEntry]]),
    turnRunningPid: 0, endedTurnPid: 0,
    finished: false, turnError: false, finishFollow: false, confirmPollSeq: 0, stopStaleFollow() {},
  });
  vm.runInContext(between("function handleReplayEvent(", "function showEventWarning("), h.context);
  // Declarations and live view of the page's sendMessage body. The slice ends
  // before the HTTP block so evaluating it only mounts the initial turn view.
  vm.runInContext(between('  let bubble = addMsgMd("", box);', "  // END live event view"), h.context);
  const dispatch = between('        if (kind === "done") {', '      if (finished) break;').replace(/\s*}\s*$/, "");
  const completion = between("    flushPaint(); // flush the tail before final decoration or stale recovery", "    if (!finished && !turnError) {");
  return {
    ...h, box,
    emit(kind, value) {
      h.context.kind = kind;
      h.context.payload = typeof value === "string" ? value : JSON.stringify(value || {});
      vm.runInContext(`for (;;) { ${dispatch}\nbreak; } flushPaint();`, h.context);
      if (kind === "done") vm.runInContext(completion, h.context);
    },
    seal: () => vm.runInContext("sealAnswerSegment();", h.context),
  };
}

test("completed assistant answers have exactly one copy control and other rows have none", () => {
  const h = harness();
  const first = h.answer("第一条结论"), second = h.answer("第二条结论");
  const user = h.context.addMsg("user", "问题", "user", h.msgs);
  const tool = h.context.addMsg("tool", "tool output", "asst", h.msgs);
  const pending = h.context.addMsg("assistant", "Responding…", "asst md pending", h.msgs);
  const empty = h.answer("\n ");
  const body = first.querySelector(".answer-body"), rendered = body.firstChild;
  h.context.addAnswerCopy(first, "第一条结论");
  for (const row of [user, tool, pending]) h.context.addAnswerCopy(row, row.textContent);
  assert.equal(h.msgs.querySelectorAll("[data-copy-answer]").length, 2);
  for (const row of [first, second]) assert.equal(row.querySelectorAll("[data-copy-answer]").length, 1);
  for (const row of [user, tool, pending, empty]) assert.equal(row.querySelectorAll("[data-copy-answer]").length, 0);
  assert.equal(first.children[0], body);
  assert.equal(body.firstChild, rendered, "the rendered nodes survive footer attachment");
  assert.equal(first.children[1].className, "answer-actions", "the footer follows the text in normal flow");
  assert.equal(first.querySelector("[data-copy-answer]").type, "button");
  assert.equal(first.querySelector("[data-copy-answer]").getAttribute("aria-label"), "复制");
  assert.equal(first.querySelector(".answer-copy-status").getAttribute("role"), "status");
  assert.match(html, /\.msg\.md \.answer-copy \{[^}]*min-width:52px;[^}]*min-height:32px;/);
  assert.match(html, /\.msg\.md \.answer-copy::after \{[^}]*inset:-6px;/);
  assert.doesNotMatch(html.match(/\.msg\.md \.answer-actions \{([^}]*)\}/)[1], /position:\s*absolute/);
});

test("tapping the answer control copies raw markdown with its line breaks through the clipboard", async () => {
  const copied = [];
  const h = harness({ clipboard: { writeText: async (text) => { copied.push(text); } } });
  const raw = "# 结论\n\n第一行。\n第二行。\n\n- 保留 Markdown\n";
  const answer = h.answer(raw), button = answer.querySelector("[data-copy-answer]");
  const icon = h.document.createElement("span");
  button.appendChild(icon);
  assert.equal(await h.tap(icon), true, "delegation also handles a nested tap target");
  assert.deepEqual(copied, [raw]);
  assert.equal(h.areas.length, 0);
  assert.equal(answer.querySelector(".answer-copy-status").textContent, "已复制");
  assert.equal(button.disabled, false);
});

test("an unavailable clipboard copies through a readonly textarea and restores focus", async () => {
  const h = harness();
  const raw = "结论一\n\n结论二\n", answer = h.answer(raw);
  const prompt = h.document.createElement("textarea");
  h.document.body.appendChild(prompt);
  prompt.focus();
  assert.equal(await h.tap(answer.querySelector("[data-copy-answer]")), true);
  assert.deepEqual(h.copied, [raw]);
  const area = h.areas.at(-1);
  assert.equal(area.getAttribute("readonly"), "");
  assert.equal(area.getAttribute("aria-hidden"), "true");
  assert.equal(area.style.opacity, "0");
  assert.equal(area.selectionStart, 0);
  assert.equal(area.selectionEnd, raw.length);
  assert.equal(area.parentNode, null, "the temporary textarea is removed");
  assert.equal(h.document.activeElement, prompt);
  assert.equal(h.focusCalls.at(-1).options.preventScroll, true);
  assert.equal(answer.querySelector(".answer-copy-status").textContent, "已复制");
});

test("a rejected clipboard promise falls back to selection copy", async () => {
  const attempts = [];
  const h = harness({ clipboard: { writeText: async (text) => { attempts.push(text); throw new Error("denied"); } } });
  const raw = "第一行\n第二行", answer = h.answer(raw);
  assert.equal(await h.tap(answer.querySelector("[data-copy-answer]")), true);
  assert.deepEqual(attempts, [raw]);
  assert.deepEqual(h.copied, [raw]);
  assert.equal(answer.querySelector(".answer-copy-status").textContent, "已复制");
});

for (const fallback of [false, new Error("selection copy denied")]) {
  test(`both copy paths failing reports an inline status (fallback ${fallback === false ? "returns false" : "throws"})`, async () => {
    const h = harness({ clipboard: { writeText: async () => { throw new Error("clipboard denied"); } }, fallback });
    const answer = h.answer("无法复制的结论"), button = answer.querySelector("[data-copy-answer]");
    assert.equal(await h.tap(button), false);
    assert.deepEqual(h.copied, ["无法复制的结论"]);
    assert.equal(answer.querySelector(".answer-copy-status").textContent, "复制失败");
    assert.equal(button.disabled, false, "the user can retry");
    assert.equal(h.areas[0].parentNode, null, "failure also removes the temporary textarea");
  });
}

test("without stored source the copy uses rendered body text and excludes the footer", async () => {
  const copied = [];
  const h = harness({ clipboard: { writeText: async (text) => { copied.push(text); } } });
  const answer = h.answer("原始文本"), body = answer.querySelector(".answer-body");
  body.renderedText = "第一行\n\n第二行\n";
  answer.querySelector(".answer-copy-status").textContent = "已复制";
  h.context.answer = answer;
  vm.runInContext("answerCopyTexts.delete(answer);", h.context);
  assert.equal(await h.tap(answer.querySelector("[data-copy-answer]")), true);
  assert.deepEqual(copied, ["第一行\n\n第二行\n"]);
});

test("history answers copy the original message including surrounding line breaks", async () => {
  const copied = [];
  const h = harness({ clipboard: { writeText: async (text) => { copied.push(text); } } });
  h.context.textOf = (content) => content;
  vm.runInContext(between("// BEGIN execution event dispatcher", "// END execution event dispatcher"), h.context);
  vm.runInContext(between("function renderHistoryRow(", "// A session the server reports"), h.context);
  const raw = "\n# 结论\n\n完整的回答\n\n";
  h.context.renderHistoryRow({ message: { role: "assistant", content: raw }, text: raw.trim(), historyIndex: 2 }, h.msgs);
  const answer = h.msgs.lastElementChild;
  assert.equal(answer.querySelector(".answer-body").innerHTML, h.context.renderMarkdown(raw.trim()));
  assert.equal(await h.tap(answer.querySelector("[data-copy-answer]")), true);
  assert.deepEqual(copied, [raw]);
  assert.equal(answer.dataset.canonicalIndex, "2", "history indexing remains on the answer wrapper");
});

test("timestamp parsing uses storage seconds or explicit wire times and never invents missing values", () => {
  const h = harness(), c = h.context;
  const instant = new Date(2026, 10, 13, 9, 5).getTime();
  assert.equal(c.messageTimestampOf({ created_at: instant / 1000, timestamp: instant + 60000 }), instant);
  assert.equal(c.messageTimestampOf({ timestamp: instant }), instant);
  assert.equal(c.messageTimestampOf({ timestamp: new Date(instant).toISOString() }), instant);
  for (const source of [null, {}, [], { timestamp: "" }, { timestamp: false }, { timestamp: "09:05" },
    { timestamp: "2026-11-13T09:05:00" }, { timestamp: "2026-02-30T09:05:00Z" },
    { created_at: Infinity }, { timestamp: NaN }, { timestamp: 1e20 }]) {
    assert.equal(c.messageTimestampOf(source), null);
  }
  assert.equal(c.messageTimestampOf({ created_at: "bad", timestamp: instant }), instant);
  assert.equal(c.formatMessageTime(instant, new Date(2026, 10, 13, 23, 59).getTime()), "09:05");
  assert.equal(c.formatMessageTime(instant, new Date(2026, 10, 14).getTime()), "11/13 09:05");
  assert.equal(c.formatMessageTime(instant, new Date(2027, 0, 1).getTime()), "2026/11/13 09:05");
  assert.equal(c.formatMessageTime(null, instant), "");
});

for (const phone of [false, true]) test(`history user and answer timestamps stay outside body and copy text (phone=${phone})`, async () => {
  const copied = [], h = harness({ phone, clipboard: { writeText: async (text) => { copied.push(text); } } });
  const instant = new Date(2026, 10, 13, 9, 5).getTime();
  h.context.textOf = (content) => content;
  vm.runInContext(between("// BEGIN execution event dispatcher", "// END execution event dispatcher"), h.context);
  vm.runInContext(between("function attachUserRewind(", "function findUserHistoryIndex("), h.context);
  vm.runInContext(between("function renderHistoryRow(", "// A session the server reports"), h.context);
  const user = { role: "user", content: "问题\n原文", created_at: instant / 1000 };
  const answer = { role: "assistant", content: "\n# 最终结论\n", timestamp: instant + 60000 };
  for (const [index, message] of [user, answer].entries()) {
    h.context.renderHistoryRow({ message, text: message.content.trim(), historyIndex: index }, h.msgs);
  }
  const userBubble = h.msgs.querySelector(".msg.user"), answerBubble = h.msgs.querySelector(".msg.asst.md");
  assert.equal(userBubble.dataset.question, user.content);
  assert.equal(userBubble.dataset.historyIndex, "0");
  assert.equal(userBubble.querySelectorAll(".message-time").length, 1);
  assert.equal(userBubble.querySelector(".message-time").getAttribute("datetime"), new Date(instant).toISOString());
  assert.equal(answerBubble.querySelectorAll(".message-time").length, 1);
  assert.equal(answerBubble.querySelector(".message-time").parentNode, answerBubble.querySelector(".answer-actions"));
  assert.equal(answerBubble.querySelector(".answer-body").querySelector(".message-time"), null);
  h.context.setMessageTimestamp(answerBubble, { timestamp: instant + 120000 });
  assert.equal(answerBubble.querySelectorAll(".message-time").length, 1, "metadata updates cannot duplicate the label");
  assert.equal(answerBubble.querySelectorAll("[data-copy-answer]").length, 1);
  assert.equal(await h.tap(answerBubble.querySelector("[data-copy-answer]")), true);
  assert.deepEqual(copied, [answer.content]);
  h.context.answerBubble = answerBubble;
  vm.runInContext("answerCopyTexts.delete(answerBubble)", h.context);
  await h.tap(answerBubble.querySelector("[data-copy-answer]"));
  assert.deepEqual(copied, [answer.content, answerBubble.querySelector(".answer-body").innerText]);
});

test("missing message metadata leaves timestamps absent from user and assistant layouts", () => {
  const h = harness();
  const user = h.context.addMsg("user", "问题", "user", h.msgs, {});
  const answer = h.context.addMsgMd("回答", h.msgs, "回答", {});
  const tool = h.context.addMsg("tool", "结果", "asst", h.msgs, { timestamp: Date.now() });
  const pending = h.context.addMsgMd("", h.msgs, "", { timestamp: Date.now() });
  assert.equal(h.msgs.querySelectorAll(".message-time").length, 0);
  assert.equal(user.firstChild.innerHTML, "问题");
  assert.equal(user.querySelectorAll(".message-actions").length, 1);
  assert.equal(user.querySelectorAll("[data-copy-user]").length, 1);
  assert.equal(answer.children.length, 2);
  assert.equal(tool.querySelector(".message-time"), null);
  assert.equal(pending.querySelector(".answer-actions"), null);
});

test("timestamp metadata refreshes history render keys without changing fold or message identity", () => {
  const h = harness();
  h.context.textOf = (content) => content;
  h.context.isRuntimeSyntheticUser = () => false;
  vm.runInContext(between("function proxyReplySegments(", "function proxyActivityFoldKeys("), h.context);
  vm.runInContext(between("function historyRowsOf(", "function historyExecutionOf("), h.context);
  const before = { role: "assistant", content: "最终回答" };
  const after = { ...before, created_at: 1700000000 };
  const first = h.context.historyRowsOf([before], 1, true).rows[0];
  const second = h.context.historyRowsOf([after], 1, true).rows[0];
  assert.notEqual(first.key, second.key, "new metadata cannot be lost by retaining the old DOM row");
  assert.equal(first.identity, second.identity, "timestamps must not change stored disclosure identities");
  assert.equal(first.historyIndex, second.historyIndex);
  assert.equal(first.text, second.text);
});

test("a stored turn's elapsed time runs from its prompt to the terminal answer", () => {
  const h = harness();
  h.context.textOf = (content) => content;
  h.context.isRuntimeSyntheticUser = (m) => m?.runtime_synthetic === true;
  vm.runInContext(between("function proxyReplySegments(", "function proxyActivityFoldKeys("), h.context);
  vm.runInContext(between("function historyRowsOf(", "function historyExecutionOf("), h.context);
  const prompt = { role: "user", content: "问题", created_at: 1000 };
  const note = { role: "user", content: "运行提示", runtime_synthetic: true, created_at: 1010 };
  const narration = { role: "assistant", content: "先看文件", tool_calls: [{ id: "c1" }], created_at: 1020 };
  const answer = { role: "assistant", content: "回答", created_at: 1065 };
  const rows = h.context.historyRowsOf([prompt, note, narration, answer], 4, true).rows;
  assert.equal(rows.at(-1).turnElapsedMs, 65000, "the answer closes the turn opened by the prompt");
  assert.equal(rows.find((row) => row.message === narration).turnElapsedMs, null,
    "tool narration belongs to the turn but is not its terminal answer");
  assert.equal(rows[0].turnElapsedMs, null);
  const orphan = h.context.historyRowsOf([answer], 1, true).rows[0];
  assert.equal(orphan.turnElapsedMs, null, "without a fetched prompt there is no start anchor");
});

test("live timestamp metadata appears once only on the finished answer and resets between segments", async () => {
  const copied = [], h = streamHarness({ clipboard: { writeText: async (text) => { copied.push(text); } } });
  const instant = new Date(2026, 10, 13, 9, 5).getTime();
  h.emit("delta", { delta: "前序正文", timestamp: instant });
  assert.equal(h.box.querySelectorAll(".message-time").length, 0);
  h.seal();
  h.emit("delta", { delta: "最终", timestamp: instant + 60000 });
  h.emit("replace", { text: "最终回答", timestamp: instant + 120000 });
  assert.equal(h.box.querySelectorAll(".message-time").length, 0);
  h.emit("done", { timestamp: instant + 180000 });
  const final = h.box.querySelectorAll(".msg.md").at(-1);
  assert.equal(h.box.querySelectorAll(".message-time").length, 1);
  assert.equal(final.querySelector(".message-time").getAttribute("datetime"), new Date(instant + 180000).toISOString());
  await h.tap(final.querySelector("[data-copy-answer]"));
  assert.deepEqual(copied, ["最终回答"]);
});

for (const phone of [false, true]) test(`canonical done metadata timestamps the matching live input and final answer (phone=${phone})`, async () => {
  const copied = [], h = streamHarness({ phone, clipboard: { writeText: async (text) => { copied.push(text); } } });
  const row = h.document.createElement("div");
  h.msgs.appendChild(row);
  const user = h.context.addMsg("user", "同一个问题", "user", row);
  h.context.liveEntry.userInput = { row };
  h.emit("delta", { delta: "最终回答" });
  h.emit("replace", { text: "最终回答" });
  assert.equal(h.msgs.querySelectorAll(".message-time").length, 0);
  h.emit("done", { message_id: 14, created_at: 1700000004, user_message: { message_id: 13, created_at: 1700000003 } });
  const answer = h.box.querySelectorAll(".msg.md").at(-1);
  assert.equal(user.querySelectorAll(".message-time").length, 1);
  assert.equal(answer.querySelectorAll(".message-time").length, 1);
  assert.equal(user.querySelector(".message-time").getAttribute("datetime"), "2023-11-14T22:13:23.000Z");
  assert.equal(answer.querySelector(".message-time").getAttribute("datetime"), "2023-11-14T22:13:24.000Z");
  await h.tap(answer.querySelector("[data-copy-answer]"));
  assert.deepEqual(copied, ["最终回答"]);
});

test("timezone-qualified wire timestamps align with canonical Unix seconds", () => {
  const h = harness();
  const c = h.context;
  const ms = Date.parse("2026-11-13T01:05:00Z");
  assert.equal(c.messageTimestampOf({ timestamp: "2026-11-13T09:05:00+08:00" }), ms);
  assert.equal(c.messageTimestampOf({ created_at: ms / 1000 }), ms);
  assert.equal(c.formatMessageTime(ms, ms), String(new Date(ms).getHours()).padStart(2, "0") + ":05");
});

test("user and side-note timestamps share the assistant footer geometry on both layouts", () => {
  assert.match(html, /\.message-time \{[^}]*color:var\(--dim\);[^}]*font-size:11px;[^}]*font-variant-numeric:tabular-nums/);
  const assistant = html.match(/\.msg\.md \.answer-actions \{([^}]*)\}/)[1];
  const user = html.match(/\.msg\.user > \.message-actions, #sidequeuelist \.message-actions \{([^}]*)\}/);
  assert.ok(user, "user and queued side-note time use the shared footer layout");
  assert.equal(user[1], assistant, "footer geometry must match the assistant without changing its CSS");
  assert.doesNotMatch(html, /\.msg\.user > \.message-time/);
  assert.match(html, /\.message-actions > \.message-time \{ margin-right:auto;/);
  assert.match(html, /\.answer-actions > \.message-time \{ margin-right:auto;/);
  const phone = html.slice(html.indexOf("@media (max-width:700px)"));
  assert.match(phone, /\.message-time \{ font-size:12px;/);
  assert.doesNotMatch(html.match(/\.message-time \{([^}]*)\}/)[1], /(?:^|;)\s*(?:position|height):/);
});

test("a finished answer's footer keeps one quiet turn-duration hint", () => {
  const h = harness();
  const answer = h.answer("结论");
  const actions = answer.querySelector(".answer-actions");
  const stamp = h.document.createElement("span");
  stamp.className = "message-time";
  actions.insertBefore(stamp, actions.firstChild);
  h.context.setAnswerDuration(answer, 5000);
  assert.equal(answer.querySelectorAll(".turn-duration").length, 1);
  assert.equal(answer.querySelector(".turn-duration").textContent, "(耗时 0:00)");
  assert.equal(answer.querySelector(".turn-duration").parentNode, actions);
  assert.equal(stamp.nextElementSibling, answer.querySelector(".turn-duration"),
    "the hint follows the timestamp instead of sitting beside the buttons");
  h.context.formatElapsed = (ms) => "x" + ms;
  h.context.setAnswerDuration(answer, 65000);
  assert.equal(answer.querySelectorAll(".turn-duration").length, 1, "repeated completions cannot duplicate the hint");
  assert.equal(answer.querySelector(".turn-duration").textContent, "(耗时 x65000)");
  // The live footer can paint the duration before the timestamp exists; the
  // timestamp must then land directly before it, not after the status span.
  const late = h.answer("晚到的结论");
  h.context.setAnswerDuration(late, 7000);
  h.context.setMessageTimestamp(late, { created_at: 1700000000 });
  const lateStamp = late.querySelector(".message-time");
  assert.equal(lateStamp.nextElementSibling, late.querySelector(".turn-duration"),
    "a timestamp added after the hint still sits directly before it");
  assert.equal(lateStamp.style.marginRight, "0", "the timestamp yields the leading auto margin to the hint");
  const pending = h.context.addMsg("assistant", "…", "asst md pending", h.msgs);
  h.context.setAnswerDuration(pending, 1000);
  assert.equal(pending.querySelector(".turn-duration"), null, "an unfinished answer carries no duration");
  assert.match(html, /\.turn-duration \{[^}]*color:var\(--dim\);[^}]*font-size:11px;[^}]*font-variant-numeric:tabular-nums/);
  const phone = html.slice(html.indexOf("@media (max-width:700px)"));
  assert.match(phone, /\.turn-duration \{ font-size:12px; \}/, "phone metadata keeps the larger footer size");
});

for (const phone of [false, true]) test(`live user timestamp is visible before the answer completes (phone=${phone})`, () => {
  const h = streamHarness({ phone });
  const row = h.document.createElement("div");
  h.msgs.appendChild(row);
  const user = h.context.addMsg("user", "live input", "user", row);
  h.context.liveEntry.userInput = { row };
  h.emit("delta", { delta: "working", user_message: { message_id: 13, created_at: 1700000003 } });
  const time = user.querySelector(".message-time");
  assert.ok(time, "persisted input metadata must appear while the model is still running");
  assert.equal(time.getAttribute("datetime"), "2023-11-14T22:13:23.000Z");
  assert.equal(time.parentNode.className, "message-actions");
  assert.equal(user.dataset.question, "live input");
  assert.equal(h.box.querySelectorAll(".message-time").length, 0, "the partial answer still has no timestamp");
  h.emit("done", { user_message: { message_id: 13, created_at: 1700000003 } });
  assert.equal(user.querySelectorAll(".message-time").length, 1);
});

for (const phone of [false, true]) test(`queued side-note time comes from durable queue seconds (phone=${phone})`, () => {
  const h = harness({ phone });
  const elements = Object.fromEntries(["sidequeue", "sidequeuelist", "sidequeuecount"].map((id) => [id, h.document.createElement("div")]));
  Object.assign(h.context, { $: (id) => elements[id], setInterval: () => 1, clearInterval() {} });
  vm.runInContext(between("let sideNotesSeq = 0;", "// The queue is server-side"), h.context);
  h.context.renderSideNotes([{ from: "user", content: "steer left", ts: 1700000003 }, { from: "user", content: "legacy" }]);
  const first = elements.sidequeuelist.children[0];
  const time = first.querySelector(".message-time");
  assert.ok(time, "queued user guidance must display its stored enqueue time");
  assert.equal(time.getAttribute("datetime"), "2023-11-14T22:13:23.000Z");
  assert.equal(time.parentNode.className, "message-actions");
  assert.equal(first.querySelector(".side-note-text").textContent, "steer left");
  assert.equal(elements.sidequeuelist.children[1].querySelector(".message-time"), null, "missing queue metadata cannot use render time");
});

test("partial and pending answers expose no copy control until the stream finishes", async () => {
  const copied = [];
  const h = streamHarness({ clipboard: { writeText: async (text) => { copied.push(text); } } });
  assert.equal(h.box.querySelectorAll("[data-copy-answer]").length, 0);
  h.emit("delta", { delta: "尚未完成" });
  h.emit("answer_pending");
  assert.equal(h.box.querySelectorAll("[data-copy-answer]").length, 0);
  h.emit("replace", { text: "最终结论\n第二行" });
  assert.equal(h.box.querySelectorAll("[data-copy-answer]").length, 0);
  h.emit("done");
  assert.equal(h.box.querySelectorAll("[data-copy-answer]").length, 1);
  assert.equal(await h.tap(h.box.querySelector("[data-copy-answer]")), true);
  assert.deepEqual(copied, ["最终结论\n第二行"]);
});

test("sealed answer rounds copy independently while the next round is still streaming", async () => {
  const copied = [];
  const h = streamHarness({ clipboard: { writeText: async (text) => { copied.push(text); } } });
  h.emit("delta", { delta: "工具前的结论\n" });
  h.seal();
  const first = h.box.children[0];
  h.emit("delta", { delta: "工具后的结论\n" });
  assert.equal(h.box.querySelectorAll("[data-copy-answer]").length, 1);
  assert.equal(await h.tap(first.querySelector("[data-copy-answer]")), true);
  h.emit("done");
  assert.equal(h.box.querySelectorAll("[data-copy-answer]").length, 2);
  assert.equal(h.box.children[0], first, "completion preserves answer order and nodes");
  assert.equal(await h.tap(h.box.children[1].querySelector("[data-copy-answer]")), true);
  assert.deepEqual(copied, ["工具前的结论\n", "工具后的结论\n"]);
});

test("recovered partial answers do not expose a copy control", () => {
  const h = harness();
  vm.runInContext(between("// BEGIN execution event dispatcher", "// END execution event dispatcher"), h.context);
  vm.runInContext(between("function recoveredProgressView(", "function handleReplayEvent("), h.context);
  const view = h.context.recoveredProgressView();
  view.delta("未完成的回答\n");
  view.replace("仍在输出");
  assert.equal(view.box.querySelectorAll("[data-copy-answer]").length, 0);
});

// Replay coalesces answer paints on one timer (paintAnswerBubble in
// recoveredProgressView), and this harness clock never advances. Hold that
// timer apart from the stubs and fire it as each view call returns, so
// assertions observe the bubble where the synchronous paint used to render it.
function flushReplayPaintOn(view, context) {
  let timerId = 0, held = null;
  context.setTimeout = (fn) => {
    const id = ++timerId;
    if (fn.name === "paintAnswerBubble") held = { id, fn };
    return id;
  };
  context.clearTimeout = (id) => { if (held?.id === id) held = null; };
  for (const [name, method] of Object.entries(view)) {
    if (typeof method !== "function") continue;
    view[name] = (...args) => {
      const result = method(...args), paint = held;
      held = null;
      paint?.fn();
      return result;
    };
  }
}

function replayHarness(options) {
  const h = harness(options), renders = [], decorations = [];
  const render = h.context.renderMarkdown;
  h.context.renderMarkdown = (text, previews) => {
    renders.push({ text, previews });
    return render(text, previews);
  };
  h.context.decorateAndLoad = (node) => decorations.push(node);
  vm.runInContext(between("// BEGIN execution event dispatcher", "// END execution event dispatcher"), h.context);
  vm.runInContext(between("function recoveredProgressView(", "function handleReplayEvent("), h.context);
  const view = h.context.recoveredProgressView();
  flushReplayPaintOn(view, h.context);
  return { ...h, renders, decorations, view };
}

for (const phone of [false, true]) test(`user copy preserves exact source and excludes references and metadata (phone=${phone})`, async () => {
  const copied = [], h = harness({ phone, clipboard: { writeText: async (text) => copied.push(text) } });
  vm.runInContext(between("function isRuntimeSyntheticUser(", "// History is the only durable trace"), h.context);
  vm.runInContext(between("function attachUserRewind(", "// A rewind deletes the quoted input"), h.context);
  vm.runInContext(between("// BEGIN execution event dispatcher", "// END execution event dispatcher"), h.context);
  vm.runInContext(between("function renderHistoryRow(", "// A session the server reports"), h.context);
  const raw = "\n  用户 <tag> & \"引号\" '单引号' 😀\r\n第二行\n\n ";
  const content = [{ type: "text", text: raw }, { type: "reference", kind: "message", text: "不要复制的模型引用", source_message_id: 42 }];
  h.context.renderHistoryRow({ message: { role: "user", content, created_at: 1700000003 }, text: raw.trim(), historyIndex: 7 }, h.msgs);
  const history = h.msgs.querySelector(".msg.user");
  assert.equal(history.dataset.question, raw.trim(), "question navigation keeps its existing display text");
  assert.equal(h.msgs.children.length, 1, "copy preserves the one-row rewind invariant");
  assert.equal(history.dataset.historyIndex, "7");
  assert.equal(history.parentNode.querySelectorAll(".rewind-action").length, 1);
  assert.equal(history.querySelectorAll(".reply-reference").length, 1);
  assert.equal(history.lastElementChild.className, "message-actions", "the action footer follows reference blocks");
  assert.equal(history.querySelector(".answer-copy-status").getAttribute("aria-live"), "polite");
  assert.equal(history.querySelector("[data-copy-user]").getAttribute("aria-label"), "复制");
  const icon = h.document.createElement("span");
  history.querySelector("[data-copy-user]").appendChild(icon);
  assert.equal(await h.tap(icon), true);
  assert.equal(history.querySelector(".answer-copy-status").textContent, "已复制");
  const live = h.context.addLiveUserBubble(raw, raw, "s", 8);
  const command = h.context.addMsg("user", "/retry\n<special> & tail\n", "user rewindable");
  for (const bubble of [history, live, command]) {
    h.context.addUserCopy(bubble);
    h.context.setMessageTimestamp(bubble, { timestamp: 1700000004000 });
    h.context.addUserCopy(bubble);
    h.context.setMessageTimestamp(bubble, { timestamp: 1700000005000 });
    assert.equal(bubble.querySelectorAll(".message-actions").length, 1);
    assert.equal(bubble.querySelectorAll("[data-copy-user]").length, 1);
    assert.equal(bubble.querySelectorAll(".answer-copy-status").length, 1);
    assert.equal(bubble.querySelectorAll(".message-time").length, 1);
  }
  assert.equal(await h.tap(live.querySelector("[data-copy-user]")), true);
  command.dataset.question = "updated\n\t<&>\n";
  h.context.addUserCopy(command);
  assert.equal(await h.tap(command.querySelector("[data-copy-user]")), true);
  const updatedHistory = "\n  canonical update\n<&>\t\n";
  h.context.addUserCopy(history, updatedHistory);
  h.context.addUserCopy(history, updatedHistory);
  assert.equal(history.querySelectorAll("[data-copy-user]").length, 1);
  assert.equal(await h.tap(history.querySelector("[data-copy-user]")), true);
  assert.deepEqual(copied, [raw, raw, command.dataset.question, updatedHistory]);
  assert.equal(h.msgs.children.length, 3, "metadata and copies cannot append transcript rows");
});

for (const fallback of [true, false, new Error("copy denied")]) test(`user clipboard rejection falls back with accurate feedback (${String(fallback)})`, async () => {
  const attempts = [], raw = "\n user\n<&>\t\n";
  const h = harness({ phone: true, clipboard: { writeText: async (text) => { attempts.push(text); throw new Error("denied"); } }, fallback });
  const bubble = h.context.addMsg("user", raw, "user"), button = bubble.querySelector("[data-copy-user]");
  h.prompt.focus();
  assert.equal(await h.tap(button), fallback === true);
  assert.deepEqual(attempts, [raw]);
  assert.deepEqual(h.copied, [raw]);
  assert.equal(bubble.querySelector(".answer-copy-status").textContent, fallback === true ? "已复制" : "复制失败");
  assert.equal(button.disabled, false);
  assert.equal(h.areas[0].parentNode, null);
  assert.equal(h.document.activeElement, h.prompt);
});

test("user copy ignores repeated taps while the clipboard is pending and permits retry", async () => {
  let finish, attempts = 0;
  const h = harness({ clipboard: { writeText: () => { attempts++; return new Promise((resolve) => { finish = resolve; }); } } });
  const bubble = h.context.addMsg("user", "question", "user"), button = bubble.querySelector("[data-copy-user]");
  const pending = h.tap(button);
  assert.equal(button.disabled, true);
  assert.equal(h.tap(button), undefined);
  assert.equal(attempts, 1);
  finish();
  assert.equal(await pending, true);
  assert.equal(button.disabled, false);
});

test("skill references render on user bubbles without changing text or copy output", async () => {
  const copied = [], h = harness({ clipboard: { writeText: async (text) => copied.push(text) } });
  for (const [start, end] of [
    ["function isRuntimeSyntheticUser(", "// History is the only durable trace"],
    ["function attachUserRewind(", "// A rewind deletes the quoted input"],
    ["// BEGIN execution event dispatcher", "// END execution event dispatcher"],
    ["function renderHistoryRow(", "// A session the server reports"],
  ]) vm.runInContext(between(start, end), h.context);

  const raw = "review this document";
  const content = [
    { type: "text", text: raw },
    { type: "reference", kind: "skill", name: "review" },
    { type: "reference", kind: "skill", name: "build" },
  ];
  h.context.renderHistoryRow({
    message: { role: "user", content, created_at: 1700000003 },
    text: h.context.textOf(content, true).trim(),
    historyIndex: 7,
  }, h.msgs);
  const bubble = h.msgs.querySelector(".msg.user");
  assert.ok(bubble);
  assert.equal(bubble.dataset.question, raw);
  assert.deepEqual(
    Array.from(bubble.querySelectorAll(".user-skill-chip")).map((chip) => chip.textContent),
    ["skill: review", "skill: build"],
  );
  assert.equal(bubble.querySelector(".user-skills").getAttribute("aria-label"), "Skills");
  assert.equal(h.context.textOf(content), raw);
  assert.equal(await h.tap(bubble.querySelector("[data-copy-user]")), true);
  assert.deepEqual(copied, [raw]);

  const live = h.context.addLiveUserBubble(raw, raw, "s", 8, [], ["review", "draft"]);
  assert.deepEqual(
    Array.from(live.querySelectorAll(".user-skill-chip")).map((chip) => chip.textContent),
    ["skill: review", "skill: draft"],
  );
  assert.equal(await h.tap(live.querySelector("[data-copy-user]")), true);
  assert.deepEqual(copied, [raw, raw]);

  const plain = h.context.addUserBubble("plain", 9, h.msgs, { role: "user", content: "plain" });
  assert.equal(plain.querySelector(".user-skills"), null);

  const legacy = h.context.addUserBubble("legacy question", 10, h.msgs, {
    role: "user",
    content: "legacy question",
    reasoning_content: "runtime-origin:request-reminder:v1:<system-reminder>\n"
      + "Active skill at turn start: legacy-skill.\n"
      + "Treat its instructions in the system prompt's <skill_instructions> section as the primary behavior contract for this turn.\n"
      + "</system-reminder>",
  });
  assert.deepEqual(
    Array.from(legacy.querySelectorAll(".user-skill-chip")).map((chip) => chip.textContent),
    ["skill: legacy-skill"],
  );
  assert.equal(legacy.dataset.question, "legacy question");
});

test("skill history prefers structured names and parses legacy and snapshot pointers", () => {
  const h = harness();
  for (const [start, end] of [
    ["function isRuntimeSyntheticUser(", "// History is the only durable trace"],
    ["function attachUserRewind(", "// A rewind deletes the quoted input"],
    ["// BEGIN execution event dispatcher", "// END execution event dispatcher"],
    ["function renderHistoryRow(", "// A session the server reports"],
  ]) vm.runInContext(between(start, end), h.context);

  const origin = "runtime-origin:request-reminder:v1:";
  const reminder = (body) => origin + "<system-reminder>\n" + body + "\n</system-reminder>";
  const single = (name) => "Active skill at turn start: " + name + ".\n"
    + "Treat its instructions in the system prompt's <skill_instructions> section as the primary behavior contract for this turn.";
  const singleSnapshot = (name) => "Active skill at turn start: " + name + " (snapshot only).";
  const multiple = (names) => "Active skills at turn start (in activation order):\n"
    + names.map((name, index) => "  " + (index + 1) + ". " + name).join("\n")
    + "\nTreat their instructions in the system prompt's <skill_instructions> section as the primary behavior contract for this turn.";
  const multipleSnapshot = (names) => "Active skills at turn start (snapshot only; activation order):\n"
    + names.map((name, index) => "  " + (index + 1) + ". " + name).join("\n");
  const chips = (bubble) => Array.from(bubble.querySelectorAll(".user-skill-chip")).map((chip) => chip.textContent);
  let historyIndex = 20;
  const addLegacy = (body) => h.context.addUserBubble("legacy", historyIndex++, h.msgs, {
    role: "user", content: "legacy", reasoning_content: reminder(body),
  });

  const structuredName = "structured.\nname";
  const structured = h.context.addUserBubble("structured", historyIndex++, h.msgs, {
    role: "user",
    content: [
      { type: "text", text: "structured" },
      { type: "reference", kind: "skill", name: structuredName },
    ],
    reasoning_content: reminder(single("legacy-name")),
  });
  assert.deepEqual(chips(structured), ["skill: " + structuredName]);

  for (const name of ["plain", "punct,semi;paren(test)", "trailing.", "multi.line", "line\nbreak", "line.\nbreak", "foo (snapshot only).\nbar"]) {
    assert.deepEqual(chips(addLegacy(single(name))), ["skill: " + name], name);
    assert.deepEqual(chips(addLegacy(singleSnapshot(name))), ["skill: " + name], name + " snapshot");
  }

  const twoBlocks = h.context.addUserBubble("two reminder blocks", historyIndex++, h.msgs, {
    role: "user",
    content: "two reminder blocks",
    reasoning_content: reminder(singleSnapshot("solo"))
      + "\n\n<system-reminder>\n## runtime\nignored fact\n</system-reminder>",
  });
  assert.deepEqual(chips(twoBlocks), ["skill: solo"]);

  const ordinaryMultiple = ["alpha", "punct,semi;paren(test)", "trailing.", "multi.line"];
  assert.deepEqual(
    chips(addLegacy(multiple(ordinaryMultiple))),
    ordinaryMultiple.map((name) => "skill: " + name),
  );
  assert.deepEqual(
    chips(addLegacy(multipleSnapshot(ordinaryMultiple))),
    ordinaryMultiple.map((name) => "skill: " + name),
  );

  // Multi-skill legacy text has no escaping: an embedded newline is still
  // interpreted as a row boundary rather than recovered as part of the name.
  assert.deepEqual(chips(addLegacy(multiple(["line\nbreak", "second"]))), ["skill: line", "skill: second"]);
  assert.deepEqual(chips(addLegacy(multiple(["line.\nbreak", "second"]))), ["skill: line.", "skill: second"]);
  // The outer reminder bounds the fallback: a closing-tag line inside one name
  // must not discard the skills that follow it.
  assert.deepEqual(
    chips(addLegacy(multipleSnapshot(["foo\n</system-reminder>\nbar", "second"]))),
    ["skill: foo", "skill: second"],
  );
});

test("user copy uses the assistant geometry and mobile chrome has explicit selection boundaries", () => {
  const css = html.match(/<style>([\s\S]*?)<\/style>/)[1];
  assert.match(css, /\.msg\.user \.answer-copy,\s*\.msg\.md \.answer-copy \{[^}]*min-width:52px;[^}]*min-height:32px;/);
  assert.match(css, /\.msg\.user \.answer-copy::after,\s*\.msg\.md \.answer-copy::after \{[^}]*inset:-6px;/);
  const rules = [...css.matchAll(/([^{}]+)\{([^{}]*)\}/g)];
  for (const selector of ["header", "#sessbar", "#conn", "#connstat", "#ovrwrap", "#sidequeue", "#composer",
    ".answer-actions", ".message-actions", ".rewind-action", ".rewind-confirm", ".side-note-badge", "#jumpbottom", "#questionhead"]) {
    const rule = rules.find((entry) => entry[1].replace(/\/\*[\s\S]*?\*\//g, "").split(",").map((part) => part.trim()).includes(selector)
      && /user-select:none/.test(entry[2]));
    assert.ok(rule, `${selector} excludes native selection`);
    assert.match(rule[2], /-webkit-user-select:none/);
  }
  assert.match(css, /input, textarea, \[contenteditable="true"\] \{[^}]*-webkit-user-select:text; user-select:text;/);
  assert.match(css, /\.msg \{[^}]*-webkit-user-select:text; user-select:text;/);
  assert.match(css, /#sessmeta \{[^}]*-webkit-user-select:text; user-select:text;/,
    "the session id stays selectable inside the non-selectable bar");
  assert.match(script, /initTranscriptSelectionBoundary\(\);/);
});

function selectionHarness(phone = true) {
  const h = harness({ phone }), restored = [];
  const selection = { rangeCount: 1, isCollapsed: false,
    setBaseAndExtent(anchorNode, anchorOffset, focusNode, focusOffset) {
      restored.push([anchorNode, anchorOffset, focusNode, focusOffset]);
      Object.assign(this, { anchorNode, anchorOffset, focusNode, focusOffset });
    } };
  h.context.window.getSelection = () => selection;
  h.context.initTranscriptSelectionBoundary();
  const answer = h.answer("answer text"), body = answer.querySelector(".answer-body"), text = body.firstChild;
  const header = h.document.createElement("header");
  h.document.body.appendChild(header);
  const select = (anchorNode = text, focusNode = text, anchorOffset = 1, focusOffset = 5) => {
    Object.assign(selection, { anchorNode, focusNode, anchorOffset, focusOffset, isCollapsed: false });
    h.document.listeners.selectionchange();
  };
  return { ...h, selection, restored, answer, body, text, header, select };
}

test("mobile selection restores only answer ranges that drift into chrome on selectionchange or scroll", () => {
  const h = selectionHarness();
  h.select();
  h.msgs.listeners.scroll();
  assert.equal(h.restored.length, 0, "a legitimate answer selection survives scrolling untouched");
  h.select(h.text, h.header);
  assert.deepEqual(h.restored.at(-1), [h.text, 1, h.text, 5]);
  h.select(h.text, h.text, 5, 1);
  Object.assign(h.selection, { anchorNode: h.header, anchorOffset: 0 });
  h.msgs.listeners.scroll();
  assert.deepEqual(h.restored.at(-1), [h.text, 5, h.text, 1], "backward selection retains its direction");
  h.select(h.text, h.answer.querySelector(".answer-copy-status"));
  assert.deepEqual(h.restored.at(-1), [h.text, 5, h.text, 1]);
});

test("selection boundaries preserve desktop, form editing, cross-message and subagent selections", () => {
  const desktop = selectionHarness(false);
  desktop.select(); desktop.select(desktop.text, desktop.header);
  assert.equal(desktop.restored.length, 0);
  const h = selectionHarness(), other = h.context.addMsgMd("other answer").querySelector(".answer-body").firstChild;
  h.select(); h.select(h.text, other); h.msgs.listeners.scroll();
  assert.equal(h.restored.length, 0, "cross-message content selection stays native");
  const progress = h.document.createElement("div");
  progress.className = "subagent-progress";
  h.msgs.appendChild(progress);
  h.select(progress, progress); h.msgs.listeners.scroll();
  assert.equal(h.restored.length, 0, "programmatically restored progress selections stay native");
  h.select(); h.prompt.focus(); h.select(h.text, h.header);
  assert.equal(h.restored.length, 0, "focused textarea editing and clipboard fallback stay native");
  h.document.activeElement = null;
  h.select(); h.select(h.prompt, h.prompt); h.msgs.listeners.scroll();
  assert.equal(h.restored.length, 0, "input selection is never rewritten");
});

test("selection boundaries discard collapsed or detached ranges and tolerate a stale offset", () => {
  const h = selectionHarness();
  h.select(); h.selection.isCollapsed = true; h.document.listeners.selectionchange();
  h.select(h.text, h.header);
  assert.equal(h.restored.length, 0, "a collapsed selection retires the cached range");
  h.select(); h.answer.remove(); h.select(h.text, h.header);
  assert.equal(h.restored.length, 0, "session changes cannot restore detached history");
  const current = selectionHarness();
  current.select();
  current.selection.setBaseAndExtent = () => { throw new Error("stale DOM offset"); };
  assert.doesNotThrow(() => current.select(current.text, current.header));
  current.msgs.listeners.scroll();
  assert.equal(current.restored.length, 0);
});

test("replay streams real Markdown and replaces unfinished fences without exposing unsafe HTML", () => {
  const h = replayHarness(), view = h.view, answer = view.box.children[0];
  view.delta("## Heading\n\n**bold** and `code`\n\n<script>alert(1)</script>\n\n```js\nconst x = 1;");
  assert.match(answer.innerHTML, /<div class="h lv2">Heading<\/div>/);
  assert.match(answer.innerHTML, /<b>bold<\/b> and <code>code<\/code>/);
  assert.match(answer.innerHTML, /&lt;script&gt;alert\(1\)&lt;\/script&gt;/);
  assert.doesNotMatch(answer.innerHTML, /<script\b/);
  assert.match(answer.innerHTML, /<pre data-lang="js"><code>const x = 1;/);
  view.delta("\n```\n\n- trailing item");
  assert.match(answer.innerHTML, /class="li"/);
  view.replace("## Replacement\n\n**final** [unsafe](javascript:alert)");
  assert.equal(view.box.children[0], answer, "replacement preserves the answer node and its position");
  assert.match(answer.innerHTML, /<div class="h lv2">Replacement<\/div>/);
  assert.match(answer.innerHTML, /<b>final<\/b>/);
  assert.doesNotMatch(answer.innerHTML, /Heading|const x|href="javascript:/);
  assert.ok(answer.classList.contains("msg") && answer.classList.contains("asst") && answer.classList.contains("md"));
  assert.equal(answer.dataset.role, "assistant");
  assert.equal(answer.hidden, false);
  assert.equal(view.box.className, "turn recovered");
  assert.deepEqual(h.renders.map((call) => call.previews), [false, false, false]);
  assert.equal(h.decorations.length, 0, "streaming does not reload previews or typeset math");
  assert.equal(answer.querySelector("[data-copy-answer]"), null);
});

test("replay seals separate Markdown rounds with raw copy text and stored timestamps", async () => {
  const copied = [], h = replayHarness({ clipboard: { writeText: async (text) => copied.push(text) } });
  const firstRaw = "## First\n\n**before tool**\n", secondRaw = "`after tool`\n";
  const first = h.view.box.children[0];
  h.view.delta(firstRaw, { created_at: 1700000000 });
  h.view.tool({ id: "read", name: "read_file", phase: "started" });
  assert.equal(first.dataset.segmentSealed, "1");
  assert.match(first.querySelector(".answer-body")?.innerHTML || "", /<b>before tool<\/b>/);
  assert.equal(first.querySelectorAll("[data-copy-answer]").length, 1);
  assert.equal(first.querySelector(".message-time")?.getAttribute("datetime"), "2023-11-14T22:13:20.000Z");
  assert.equal(await h.tap(first.querySelector("[data-copy-answer]")), true);
  h.view.delta(secondRaw);
  const second = h.view.box.children.find((row) => row !== first && row.classList.contains("md"));
  assert.ok(second && second !== first);
  assert.equal(second.querySelector("[data-copy-answer]"), null, "the next round remains partial");
  h.view.finish();
  assert.equal(h.view.box.children[0], first, "sealing and completion preserve round order");
  assert.equal(h.view.box.querySelectorAll("[data-copy-answer]").length, 2);
  assert.equal(second.querySelector(".message-time"), null, "missing metadata cannot invent a timestamp");
  assert.equal(await h.tap(second.querySelector("[data-copy-answer]")), true);
  assert.deepEqual(copied, [firstRaw, secondRaw]);
  assert.deepEqual(h.renders.map((call) => call.previews), [false, false, false, undefined]);
  assert.deepEqual(h.decorations, [first, second]);
});

for (const reason of ["ended", "interrupted"]) {
  test("replay " + reason + " finalizes sanitized previews and preserves copy and time without speed metadata", async () => {
    const copied = [], h = replayHarness({ clipboard: { writeText: async (text) => copied.push(text) } });
    const raw = '## Final\n\n**bold** and `code`\n\n```html\n<div onclick="bad()">preview<script>bad()</script></div>\n```';
    h.view.delta(raw, { timestamp: 1700000000123 });
    const answer = h.view.box.children[0];
    assert.doesNotMatch(answer.innerHTML, /class="code-preview/);
    h.view.rate({ phase: "output", tokens: 40, elapsed_ms: 2000 });
    h.view.finish(reason);
    assert.match(answer.querySelector(".answer-body")?.innerHTML || "", /class="code-preview/);
    assert.match(answer.innerHTML, /<iframe sandbox referrerpolicy="no-referrer"/);
    const srcdoc = answer.innerHTML.match(/srcdoc="([^"]*)"/)[1]
      .replace(/&(amp|lt|gt|quot);/g, (_, key) => ({ amp: "&", lt: "<", gt: ">", quot: '"' })[key]);
    assert.doesNotMatch(srcdoc, /<script\b/);
    assert.match(srcdoc, /script-src 'none'/);
    assert.doesNotMatch(answer.innerHTML, /<script\b|<div onclick=/);
    assert.equal(answer.querySelectorAll("[data-copy-answer]").length, 1);
    assert.equal(answer.querySelectorAll(".message-time").length, 1);
    assert.equal(answer.querySelector(".message-time").getAttribute("datetime"), "2023-11-14T22:13:20.123Z");
    assert.equal(answer.querySelector(".turn-rate"), null);
    assert.equal(h.view.box.querySelectorAll(".turn-rate").length, 0);
    assert.equal(h.view.box.querySelector(".pending"), null);
    assert.equal(h.view.box.className, "turn recovered");
    assert.equal(await h.tap(answer.querySelector("[data-copy-answer]")), true);
    assert.deepEqual(copied, [raw]);
    assert.deepEqual(h.renders.map((call) => call.previews), [false, undefined]);
    assert.deepEqual(h.decorations, [answer]);
  });
}

for (const phone of [true, false]) {
  test((phone ? "phone" : "desktop") + " final rendering preserves copied answer text without speed metadata", async () => {
    const copied = [];
    const h = streamHarness({ phone, clipboard: { writeText: async (text) => copied.push(text) } });
    h.emit("delta", { delta: "provisional answer" });
    h.emit("rate", { phase: "output", tokens: 40, elapsed_ms: 2000 });
    assert.equal(h.box.querySelectorAll(".turn-rate").length, 0);
    const raw = "Final answer\nNext line";
    h.emit("replace", { text: raw });
    h.emit("done");
    assert.equal(h.box.querySelectorAll(".turn-rate").length, 0, "final markdown rendering added speed metadata");
    const answer = h.box.children.find((row) => row.classList.contains("asst") && row.classList.contains("md")
      && !row.classList.contains("pending"));
    assert.ok(answer.classList.contains("msg") && answer.classList.contains("asst"));
    assert.doesNotMatch(answer.querySelector(".answer-body").textContent, /speed|tok\/s/);
    assert.equal(h.box.querySelectorAll("[data-copy-answer]").length, 1);
    assert.equal(await h.tap(answer.querySelector("[data-copy-answer]")), true);
    assert.deepEqual(copied, [raw], "copy did not preserve the final markdown");
    answer.querySelector(".answer-body").renderedText = raw;
    h.context.answer = answer;
    vm.runInContext("answerCopyTexts.delete(answer);", h.context);
    assert.equal(await h.tap(answer.querySelector("[data-copy-answer]")), true);
    assert.deepEqual(copied, [raw, raw], "rendered-text copy changed the answer");
  });
}


test("reply_reference_button_inserts_at_cursor_preserves_draft_and_focus", () => {
  const h = harness();
  vm.runInContext("replyReferenceVersion = 1", h.context);
  const answer = h.answer("committed body");
  h.context.setMessageTimestamp(answer, { message_id: 42 });
  const button = answer.querySelector("[data-reference-answer]");
  assert.ok(button, "identity alone is enough without a timestamp");
  h.prompt.value = "Explain this";
  h.prompt.setSelectionRange(7, 7);
  h.tap(button);
  assert.equal(h.prompt.value, "Explain @reply:m42 this");
  assert.equal(h.document.activeElement, h.prompt);
  assert.equal(h.prompt.selectionStart, "Explain @reply:m42".length);
  assert.equal(answer.querySelectorAll("[data-reference-answer]").length, 1);
});

test("reply_reference_buttons_require_capability_identity_session_and_completion", () => {
  const h = harness();
  const answer = h.answer("body");
  h.context.setMessageTimestamp(answer, { message_id: 4 });
  assert.equal(answer.querySelector("[data-reference-answer]"), null, "old server has no capability");
  vm.runInContext("replyReferenceVersion = 1", h.context);
  h.context.updateAnswerReference(answer);
  assert.ok(answer.querySelector("[data-reference-answer]"));
  const missing = h.answer("missing ID"), pending = h.answer("pending"), tool = h.answer("tool narration");
  pending.classList.add("pending");
  h.context.setMessageTimestamp(pending, { message_id: 5 });
  h.context.setMessageTimestamp(tool, { message_id: 6, tool_calls: [{ id: "call" }] });
  assert.equal(pending.querySelector("[data-reference-answer]"), null);
  assert.equal(missing.querySelector("[data-reference-answer]"), null);
  assert.equal(tool.querySelector("[data-reference-answer]"), null);
  h.context.sessionId = "another-session";
  h.context.updateAnswerReference(answer);
  assert.equal(answer.querySelector("[data-reference-answer]"), null);
});

test("reply_reference_done_binds_committed_identity_without_timestamp", () => {
  const h = streamHarness();
  vm.runInContext("replyReferenceVersion = 1", h.context);
  h.emit("delta", { delta: "committed body" });
  assert.equal(h.box.querySelector("[data-reference-answer]"), null);
  h.emit("done", { message_id: 42 });
  const button = h.box.querySelector("[data-reference-answer]");
  assert.ok(button);
  assert.equal(button.closest(".msg.md").dataset.messageId, "42");
});

test("reply_reference_frozen_history_has_boundary_and_pending_matches_pure_question", () => {
  const h = harness();
  const content = [
    { type: "reference", kind: "message", source_message_id: 42, text: "assistant snapshot with <script>" },
    { type: "text", text: "Explain this" },
  ];
  assert.equal(h.context.textOf(content), "Explain this");
  assert.equal(h.context.replyQuestionText("@reply:m42 Explain this"), "Explain this");
  for (const literal of ["\\@reply:m42", "`@reply:m42`", "```\n@reply:m42\n```", "email@reply:m42"]) {
    assert.equal(h.context.replyQuestionText(literal), literal);
  }
  const row = h.context.addMsg("user", h.context.textOf(content), "user", h.msgs, { message_id: 43, content });
  assert.equal(row.dataset.question, "Explain this");
  const reference = row.querySelector(".reply-reference");
  assert.ok(reference);
  assert.equal(reference.querySelector("summary").textContent, "Referenced assistant reply: m42");
  assert.equal(reference.querySelector("pre").textContent, "assistant snapshot with <script>");
});


test("reply_reference_replay_completion_binds_identity_without_timestamp", () => {
  const h = replayHarness();
  vm.runInContext("replyReferenceVersion = 1", h.context);
  h.view.delta("committed body");
  h.view.finish("ended", { message_id: 48 });
  assert.equal(h.view.box.querySelector("[data-reference-answer]").closest(".msg.md").dataset.messageId, "48");
});

test("reply_reference_rejection_restores_draft_and_clears_pending_input", () => {
  const h = harness();
  const input = { prompt: "@reply:m42 Explain", settled: true };
  h.context.pendingUserInputs = new Map([["s", [input]]]);
  h.context.executionBase = () => "";
  h.context.setPromptValue = (text) => { h.prompt.value = text; return true; };
  h.context.renderComposerAttachments = () => {};
  h.context.pendingImages = [];
  assert.equal(h.context.recoverRejectedReplyInput("Reply reference Message(42) is unavailable", input, "s", "", input.prompt, []), true);
  assert.equal(h.prompt.value, input.prompt);
  assert.equal(input.settled, false);
  assert.equal(input.referenceRejected, true);
  assert.equal(h.context.pendingUserInputs.has("s"), false);
  h.prompt.value = "a new draft";
  h.context.recoverRejectedReplyInput("Invalid reply reference @reply:m0", input, "s", "", "@reply:m0 question", []);
  assert.equal(h.prompt.value, "a new draft");
});

test("reply_reference_normal_server_error_keeps_input_eligible_for_settlement", () => {
  const h = harness();
  const input = { prompt: "Explain", settled: true };
  h.context.pendingUserInputs = new Map([["s", [input]]]);
  assert.equal(h.context.recoverRejectedReplyInput("server rejected the turn", input, "s", "", input.prompt, []), false);
  assert.equal(input.settled, true);
  assert.equal(input.referenceRejected, undefined);
  assert.equal(h.context.pendingUserInputs.get("s")[0], input);
});


test("reply_reference_fence_closers_require_whitespace_tail_and_matching_length", () => {
  const h = harness();
  for (const literal of [
    "```text\n```not-a-closing-fence\n@reply:m42\n```",
    "~~~text\n~~~not-a-closing-fence\n@reply:m42\n~~~~ \t",
    "````\n```\n@reply:m42\n`````",
    "~~~\n```\n@reply:m42\n~~~",
    "```\n```\u0085\n@reply:m42\n```",
    "```\n```\ufeff\n@reply:m42\n```",
    "`@reply:m42`",
  ]) {
    assert.equal(h.context.replyQuestionText(literal + "\n@reply:m7"), literal.trimEnd());
  }
  assert.equal(h.context.replyQuestionText("```\n@reply:m42\n``` \t\n@reply:last"), "```\n@reply:m42\n```");
});


test("reply_reference_token_whitespace_follows_unicode_white_space", () => {
  const h = harness();
  for (const space of [" ", "\t", "\n", "\r", "\u0085", "\u00a0", "\u3000"]) {
    assert.equal(h.context.replyQuestionText(space + "@reply:m42" + space + "Explain" + space), "Explain");
  }
  for (const literal of ["\ufeff@reply:m42 Explain", "@reply:m42\ufeff Explain"]) {
    assert.equal(h.context.replyQuestionText(literal), literal);
  }
  assert.equal(h.context.replyQuestionText("@reply:m42 \ufeffExplain\ufeff"), "\ufeffExplain\ufeff");
});

test("reply_reference_button_uses_unicode_token_boundaries", () => {
  const h = harness();
  vm.runInContext("replyReferenceVersion = 1", h.context);
  const answer = h.answer("committed body");
  h.context.setMessageTimestamp(answer, { message_id: 42 });
  h.prompt.value = "left\ufeffright";
  h.prompt.setSelectionRange(5, 5);
  h.tap(answer.querySelector("[data-reference-answer]"));
  assert.equal(h.prompt.value, "left\ufeff @reply:m42 right");
});
