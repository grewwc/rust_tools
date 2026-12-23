// Run with: node --test src/bin/ai/serve/app_ime.test.cjs
// IME contract of the embedded client: nothing the page does on its own may
// write the composer's value or resize it while the user is assembling a
// word. On Android WebView both cancel the composition, so the pinyin the
// user typed never reaches the field and the keyboard stops committing.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { test } = require("node:test");

const html = fs.readFileSync(path.join(__dirname, "app.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

// The composer helpers, in source order: the composition flag, the guarded
// value write, the focus probe and the resize.
const imeSrc = script.slice(
  script.indexOf("let promptComposing = false;"),
  script.indexOf("function insertPromptText("),
);
const restoreSrc = script.slice(
  script.indexOf("function restoreDraft("),
  script.indexOf("function clearDraft("),
);
const loadSessionsSrc = script.slice(
  script.indexOf("// BEGIN session lifecycle"),
  script.indexOf("// END session lifecycle"),
) + script.slice(
  script.indexOf("let sessMarkedOnly = false;"),
  script.indexOf("function setSessionMarkedFilter("),
) + script.slice(
  script.indexOf("let sessArchivedOnly = false;"),
  script.indexOf("function setSessionArchiveFilter("),
) + script.slice(
  script.indexOf("let sessionsLoadSeq = 0;"),
  script.indexOf("// History is append-only"),
);
const traceSrc = script.slice(
  script.indexOf("function createInputTrace("),
  script.indexOf("let uiWired = false;"),
);
// The IME re-attach after a return to the app: armed on every return, fired
// once when the keyboard opens again.
const imeRebindSrc = script.slice(
  script.indexOf("let imeRebindArmed = true;"),
  script.indexOf("let uiWired = false;"),
);
// The commit path: the input handler that carries a committed word, the
// composition handler that ends a word, and the turn state that resizes the
// composer around the focused field.
const inputHandlerSrc = script.slice(
  script.indexOf('$("prompt").addEventListener("input"'),
  script.indexOf('$("prompt").addEventListener("paste"'),
);
// Include the real command helpers invoked by input and composition-end events.
const commandsSrc = script.slice(
  script.indexOf("// Slash-command completion."),
  script.indexOf("async function loadInfo()"),
);
const compositionEndSrc = script.slice(
  script.indexOf('$("prompt").addEventListener("compositionend"'),
  script.indexOf('$("prompt").addEventListener("input"'),
);
// The earlier pointerdown listener (skill picker) shares its opening text, so
// the end anchor is searched from the focus-out listener's own offset.
const focusoutAt = script.indexOf('$("prompt").addEventListener("focusout"');
const focusoutSrc = script.slice(
  focusoutAt,
  script.indexOf('document.addEventListener("pointerdown"', focusoutAt),
);
const syncStopSrc = script.slice(
  script.indexOf("function canSend()"),
  script.indexOf("// Transient note through the existing #connstat line"),
);
const noteSrc = script.slice(
  script.indexOf("// Transient note through the existing #connstat line"),
  script.indexOf("async function sendSideNote("),
);

function makeContext(extra) {
  const listeners = new Map();
  function node(tag = "div") {
    let text = "";
    return {
      tagName: tag, attrs: {}, children: [], hidden: false,
      setAttribute(name, value) { this.attrs[name] = String(value); },
      removeAttribute(name) { delete this.attrs[name]; },
      appendChild(child) { this.children.push(child); return child; },
      get textContent() { return text + this.children.map((child) => child.textContent).join(""); },
      set textContent(value) { text = String(value); this.children = []; },
    };
  }
  const prompt = Object.assign(node("textarea"), {
    value: "",
    style: { height: "44px" },
    scrollHeight: 120,
    selectionStart: 0,
    selectionEnd: 0,
    setRangeText(text, start, end) {
      this.value = this.value.slice(0, start) + text + this.value.slice(end);
      this.selectionStart = this.selectionEnd = start + text.length;
    },
    setSelectionRange(start, end) {
      this.selectionStart = start;
      this.selectionEnd = end;
    },
    addEventListener(type, handler) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(handler);
    },
    dispatch(type, event) {
      for (const handler of listeners.get(type) || []) handler(event || {});
    },
    getBoundingClientRect() { return { top: 0, left: 0, width: 320, height: 44 }; },
  });
  const elements = { prompt, cmdmenu: node(), cmdoptions: node(), cmdempty: node() };
  elements.cmdmenu.hidden = true;
  elements.cmdempty.hidden = true;
  elements.cmdmenu.appendChild(elements.cmdoptions);
  elements.cmdmenu.appendChild(elements.cmdempty);
  const document = { activeElement: null, createElement: node };
  const context = vm.createContext(Object.assign({
    document,
    sessionId: "",
    window: { matchMedia: () => ({ matches: false }), innerHeight: 800 },
    isPhoneLayout: () => false,
    requestAnimationFrame: (fn) => { context.frames.push(fn); return context.frames.length; },
    setTimeout: (fn) => { context.timers.push(fn); return context.timers.length; },
    localStorage: {
      store: new Map(),
      getItem(k) { return this.store.has(k) ? this.store.get(k) : null; },
      setItem(k, v) { this.store.set(k, v); },
      removeItem(k) { this.store.delete(k); },
    },
    $: (id) => elements[id] || null,
    draftKey: (id) => "draft:" + id,
    composerDrafts: new Map(),
    composerImageDrafts: new Map(),
    pendingImages: [],
    refreshComposerControls() {}, MAX_LIVE_TURNS: 4,
    isPhoneLayout: () => false,
  }, extra || {}));
  context.frames = [];
  context.timers = [];
  context.prompt = prompt;
  context.marks = [];
  vm.runInContext(imeSrc, context);
  vm.runInContext(commandsSrc, context);
  // Mirror wire() before any composition or input handler is registered.
  vm.runInContext("promptHistory = createPromptHistory(prompt);", context);
  return context;
}

function wireSessionLoader(context, sid) {
  Object.assign(context, {
    lastItems: [], pendingNew: null, pendingCwd: "", sessionId: sid, turnRunning: false, sessFilter: "",
    sessionGroupPages: new Map(),
    sessionListItem: () => null, snapshotSessionActivityRevisions: () => new Map(),
    mergeSessionActivities() {}, pollSessionActivity() {},
  });
  vm.runInContext(loadSessionsSrc, context);
}

function run(context, code) {
  return vm.runInContext(code, context);
}

test("the composer is not resized while a word is being composed", () => {
  const context = makeContext();
  context.prompt.style.height = "44px";
  run(context, "promptComposing = true;");
  run(context, "growPrompt();");
  assert.equal(context.prompt.style.height, "44px", "the composer was resized mid-composition");
  // Once the word is committed the composer grows again.
  run(context, "promptComposing = false;");
  context.prompt.value = "hello";
  run(context, "growPrompt();");
  assert.notEqual(context.prompt.style.height, "44px");
});

test("the composer's value is not written while a word is being composed", () => {
  const context = makeContext();
  context.prompt.value = "ni";
  run(context, "promptComposing = true;");
  assert.equal(run(context, "setPromptValue('overwritten')"), false);
  assert.equal(context.prompt.value, "ni", "the value was written mid-composition");
  run(context, "promptComposing = false;");
  assert.equal(run(context, "setPromptValue('written')"), true);
  assert.equal(context.prompt.value, "written");
});

test("a draft restore does not overwrite the text being typed", () => {
  const context = makeContext();
  vm.runInContext(restoreSrc, context);
  context.localStorage.store.set("draft:old", "stored draft");
  const currentImage = { filename: "current.png", data_base64: "Y3VycmVudA==" };
  const restoredImage = { filename: "old.png", data_base64: "b2xk" };
  context.pendingImages.push(currentImage);
  context.composerImageDrafts.set("draft:old", [restoredImage]);
  context.prompt.value = "正在输入";
  run(context, "promptComposing = true;");
  run(context, "restoreDraft('old');");
  assert.equal(context.prompt.value, "正在输入", "the restore replaced the text being typed");
  assert.equal(context.pendingImages[0], currentImage, "the blocked restore replaced the current attachment");
  // With the composer free the draft is restored as before.
  run(context, "promptComposing = false;");
  run(context, "restoreDraft('old');");
  assert.equal(context.prompt.value, "stored draft");
  assert.equal(context.pendingImages[0], restoredImage);
});

for (const phone of [false, true]) {
  test((phone ? "phone" : "desktop") + " image drafts isolate sessions and delayed file reads", async () => {
    const readers = [];
    const context = makeContext({
      DRAFT_PREFIX: "draft:", sessionId: "old", pendingAppend: "",
      isPhoneLayout: () => phone,
      note: (text) => assert.fail(text),
      FileReader: class {
        readAsDataURL() { readers.push(this); }
      },
    });
    run(context, script.slice(script.indexOf("const composerDrafts = new Map();"), script.indexOf("function closeQuestionPanel(")));
    run(context, script.slice(script.indexOf("function uniqueImageFilename("), script.indexOf("// Entry point for the Android share target.")));
    const oldImage = { filename: "old.png", data_base64: "b2xk" };
    const newImage = { filename: "new.png", data_base64: "bmV3" };
    context.prompt.value = "old draft";
    context.pendingImages.push(oldImage);
    run(context, "persistDraft(); sessionId = 'new'; restoreDraft();");
    assert.equal(context.prompt.value, "");
    assert.equal(context.pendingImages.length, 0);
    context.prompt.value = "new draft";
    context.pendingImages.push(newImage);
    run(context, "persistDraft(); sessionId = 'old'; restoreDraft();");
    assert.equal(context.prompt.value, "old draft");
    assert.equal(context.pendingImages[0], oldImage);

    const upload = run(context, "queueImageFiles([{name: 'late.png', type: 'image/png'}]);");
    assert.equal(readers.length, 1);
    run(context, "persistDraft(); sessionId = 'new'; restoreDraft();");
    readers[0].result = "data:image/png;base64,bGF0ZQ==";
    readers[0].onload();
    await upload;
    assert.equal(context.prompt.value, "new draft");
    assert.deepEqual(Array.from(context.pendingImages), [newImage]);
    run(context, "persistDraft(); sessionId = 'old'; restoreDraft();");
    assert.equal(context.prompt.value, "old draft\n[[image:late.png]]");
    assert.equal(context.pendingImages[0], oldImage);
    assert.equal(context.pendingImages[1].filename, "late.png");
    assert.equal(context.pendingImages[1].data_base64, "bGF0ZQ==");
    run(context, "pendingImages = []; clearDraft('old'); sessionId = 'new'; restoreDraft();");
    assert.deepEqual(Array.from(context.pendingImages), [newImage]);
    run(context, "sessionId = 'old'; restoreDraft();");
    assert.equal(context.prompt.value, "");
    assert.equal(context.pendingImages.length, 0);
  });
}

test("an image paste waits for composition and inserts at the committed caret", async () => {
  const readers = [], notes = [];
  const context = makeContext({
    DRAFT_PREFIX: "draft:", sessionId: "old", pendingAppend: "",
    note: (text) => notes.push(text),
    FileReader: class { readAsDataURL() { readers.push(this); } },
  });
  run(context, script.slice(script.indexOf("const composerDrafts = new Map();"), script.indexOf("function closeQuestionPanel(")));
  run(context, script.slice(script.indexOf("function uniqueImageFilename("), script.indexOf("// Entry point for the Android share target.")));
  run(context, script.slice(
    script.indexOf('$("prompt").addEventListener("compositionstart"'),
    script.indexOf('$("prompt").addEventListener("input"'),
  ));
  context.prompt.value = "ab";
  context.prompt.selectionStart = context.prompt.selectionEnd = 1;
  context.prompt.dispatch("compositionstart");
  const upload = run(context, "queueImageFiles([{name: 'ime.png', type: 'image/png'}], {start: 1, end: 1, value: 'ab'});");
  readers[0].result = "data:image/png;base64,aW1l";
  readers[0].onload();
  await upload;
  assert.equal(context.prompt.value, "ab", "decoding must not write during composition");
  assert.equal(run(context, "pendingAppend.start"), 1);

  context.prompt.value = "a你b";
  context.prompt.selectionStart = context.prompt.selectionEnd = 2;
  context.prompt.dispatch("compositionend");
  context.timers.shift()();
  assert.equal(context.prompt.value, "a你\n[[image:ime.png]]\nb");
  assert.equal(context.prompt.selectionStart, context.prompt.value.indexOf("b"));
  assert.equal(run(context, "pendingAppend"), "");
  assert.deepEqual(notes, ["图片已附上，请先完成当前输入"]);
});

test("an automatic session switch does not replace the composer's text", async () => {
  const switched = [];
  const notes = [];
  const context = makeContext({
    store: { base: "https://serve.test" },
    api: async () => ({ json: async () => [{ id: "new", title: "new" }] }),
    switchSession: (id) => { switched.push(id); },
    note: (text) => { notes.push(text); },
    renderSessionList: () => {},
    renderSessionBar: () => {},
    pollConfirm: () => {},
    loadHistory: async () => {},
    loadSessionConfig: async () => {},
    resetPicks: () => {},
  });
  wireSessionLoader(context, "gone");

  // The composer has focus: the user is typing, so no automatic switch.
  context.document.activeElement = context.prompt;
  await run(context, "loadSessions()");
  assert.deepEqual(switched, [], "the page switched sessions while the composer was in use");
  assert.equal(notes.length, 1);

  // With the composer idle the switch still happens.
  context.document.activeElement = null;
  await run(context, "loadSessions()");
  assert.deepEqual(switched, ["new"]);
});

test("desktop session loading fetches only the bounded newest page", async () => {
  const sourceItems = Array.from({ length: 52 }, (_, index) => ({ id: `s-${51 - index}` }));
  const urls = [];
  const renders = [];
  const context = makeContext({
    store: { base: "https://serve.test" },
    api: async (url) => {
      urls.push(url);
      const offset = Number(url.match(/offset=(\d+)/)?.[1] || 0);
      return {
        json: async () => sourceItems.slice(offset, offset + 12),
        headers: { get: (name) => name === "x-sessions-total" ? "52" : name === "x-sessions-page-size" ? "12" : null },
      };
    },
    switchSession: () => {},
    note: () => {},
    renderSessionList: (items) => renders.push(Array.from(items, (item) => item.id)),
    renderSessionBar: () => {},
    pollConfirm: () => {},
    loadHistory: async () => {},
    loadSessionConfig: async () => {},
    resetPicks: () => {},
  });
  wireSessionLoader(context, "s-51");

  await run(context, "loadSessions()");

  assert.deepEqual(urls, [
    "/sessions?newest=true&limit=12&offset=0&include=s-51&archived=exclude",
  ]);
  assert.equal(renders[0].length, 12, "the first bounded batch was not rendered immediately");
  assert.deepEqual(renders.at(-1), sourceItems.slice(0, 12).map((item) => item.id));
});

test("desktop session loading falls back when an older daemon ignores offset", async () => {
  const sourceItems = Array.from({ length: 52 }, (_, index) => ({ id: `s-${index}` }));
  const urls = [];
  const renders = [];
  const context = makeContext({
    store: { base: "https://serve.test" },
    api: async (url) => {
      urls.push(url);
      const items = url === "/sessions?archived=exclude" ? sourceItems.slice() : sourceItems.slice(0, 50);
      return { json: async () => items };
    },
    switchSession: () => {},
    note: () => {},
    renderSessionList: (items) => renders.push(Array.from(items, (item) => item.id)),
    renderSessionBar: () => {},
    pollConfirm: () => {},
    loadHistory: async () => {},
    loadSessionConfig: async () => {},
    resetPicks: () => {},
  });
  wireSessionLoader(context, "s-51");

  await run(context, "loadSessions()");

  assert.deepEqual(urls, [
    "/sessions?newest=true&limit=12&offset=0&include=s-51&archived=exclude",
    "/sessions?archived=exclude",
  ]);
  assert.deepEqual(renders.at(-1), sourceItems.map((item) => item.id).reverse());
});

test("programmatic writes and resizes are marked for the input trace", () => {
  const context = makeContext();
  run(context, "traceMark = (what) => { marks.push(what); };");
  run(context, "promptComposing = true;");
  run(context, "setPromptValue('x');");
  assert.deepEqual(context.marks, [], "a refused write was still marked");
  run(context, "promptComposing = false;");
  run(context, "setPromptValue('x');");
  run(context, "growPrompt();");
  assert.ok(context.marks.includes("valueWrite"), "the value write was not marked");
  assert.ok(context.marks.includes("resize"), "the resize was not marked");
});

test("the resize after a composition is deferred out of the IME commit", () => {
  const context = makeContext();
  context.prompt.value = "你好";
  run(context, "scheduleGrow();");
  assert.equal(context.frames.length, 1, "the resize was not deferred to a frame");
  const before = context.prompt.style.height;
  context.frames[0]();
  assert.notEqual(context.prompt.style.height, before, "the deferred resize did not run");
});

test("the composer box is not rewritten when its height does not change", () => {
  const context = makeContext();
  run(context, "traceMark = (what) => { marks.push(what); };");
  context.prompt.value = "hello";
  run(context, "growPrompt();");
  const height = context.prompt.style.height;
  assert.equal(height, "120px");
  const marks = context.marks.length;
  // Another character on the same line does not change the content height, so
  // the box must not be written again: a layout change on the focused field
  // is what turns into a lost Chinese word.
  context.prompt.value = "hello!";
  run(context, "growPrompt();");
  assert.equal(context.prompt.style.height, height, "the composer box was rewritten without a height change");
  assert.equal(context.marks.length, marks, "a no-op resize was still marked");
});

test("the composer box gives its height back when the text is deleted", () => {
  const context = makeContext();
  context.prompt.value = "hello";
  run(context, "growPrompt();");
  assert.equal(context.prompt.style.height, "120px");
  context.prompt.scrollHeight = 40;
  context.prompt.value = "hi";
  run(context, "growPrompt();");
  assert.equal(context.prompt.style.height, "40px", "the composer box kept the height of the deleted line");
});

test("native field-sizing engines never get a scripted height write", () => {
  const context = makeContext({ CSS: { supports: (_prop, _value) => true } });
  context.prompt.value = "multi\nline\ntext";
  run(context, "traceMark = (what) => { marks.push(what); };");
  run(context, "growPrompt();");
  assert.equal(context.prompt.style.height, "44px", "the focused field's geometry was rewritten");
  assert.deepEqual(context.marks, [], "a resize mark fired on a native-sizing engine");
});

test("the input trace reports DOM observations without inferring keyboard mode", () => {
  const prompt = { value: "", style: { height: "44px" } };
  const context = vm.createContext({
    document: { activeElement: prompt },
    window: { innerHeight: 600 },
    navigator: { userAgent: "WebView-test" },
  });
  vm.runInContext(traceSrc, context);

  // insertText can carry Chinese without DOM composition events; it cannot
  // identify an input language or a native keyboard mode.
  const direct = context.createInputTrace(prompt);
  prompt.value = "中文";
  direct.record({ type: "input", inputType: "insertText", isComposing: false });
  const directReport = JSON.parse(direct.export());
  assert.equal(directReport.ime.compositionEvents, 0);
  assert.equal(directReport.ime.directInputs, 1);
  assert.equal(directReport.ime.hint,
    "no DOM composition events observed; insertText alone does not identify the input language or keyboard mode");
  assert.ok(!direct.export().includes("中文"), "diagnostics leaked the input text");

  // Recorded composition events remain visible in the summary.
  const composed = context.createInputTrace(prompt);
  composed.record({ type: "compositionstart" });
  composed.record({ type: "input", inputType: "insertCompositionText", isComposing: true });
  composed.record({ type: "compositionend" });
  const composedReport = JSON.parse(composed.export());
  assert.equal(composedReport.ime.compositionEvents, 2);
  assert.equal(composedReport.ime.compositionInputs, 1);
  assert.equal(composedReport.ime.hint, "");

  // The buffer stays bounded, and clearing it isolates a fresh reproduction.
  for (let i = 0; i < 400; i++) composed.record({ type: "input", inputType: "insertText" });
  assert.equal(JSON.parse(composed.export()).events.length, 300);
  composed.clear();
  const clearedReport = JSON.parse(composed.export());
  assert.equal(clearedReport.events.length, 0);
  assert.deepEqual(clearedReport.ime,
    { compositionEvents: 0, compositionInputs: 0, directInputs: 0, hint: "" });
  composed.record({ type: "input", inputType: "insertText" });
  assert.deepEqual(JSON.parse(composed.export()).ime, directReport.ime);
});

test("the committed word is not resized inside the commit task", () => {
  const context = makeContext({ persistDraft: () => {} });
  vm.runInContext(inputHandlerSrc, context);
  context.prompt.value = "你好";
  context.prompt.scrollHeight = 200;
  context.prompt.style.height = "44px";
  // An IME word arrives as an input event. Resizing the focused field inside
  // that task is what makes the keyboard drop the word.
  context.prompt.dispatch("input", { isComposing: false, inputType: "insertText" });
  assert.equal(context.prompt.style.height, "44px", "the composer was resized inside the commit task");
  assert.equal(context.frames.length, 1, "the resize was not deferred to a frame");
  context.frames[0]();
  assert.notEqual(context.prompt.style.height, "44px", "the deferred resize did not run");
});

test("a layout change waits for the composition to end", () => {
  const context = makeContext();
  run(context, "promptComposing = true;");
  run(context, "holdLayout('sideNote', () => { marks.push('sideNote'); });");
  assert.deepEqual(context.marks, [], "the page changed while a word was being composed");
  run(context, "promptComposing = false;");
  run(context, "flushLayout();");
  assert.deepEqual(context.marks, ["sideNote"], "the held change was not applied afterwards");
});

test("flushing layout cannot bypass an active composition", () => {
  const context = makeContext();
  run(context, "promptComposing = true; holdLayout('status', () => marks.push('status'));");
  run(context, "flushLayout();");
  assert.deepEqual(context.marks, [], "a direct flush bypassed the composition guard");
  run(context, "promptComposing = false; flushLayout();");
  assert.deepEqual(context.marks, ["status"], "the deferred update was discarded");
});

test("a previous commit callback preserves work queued during the next composition", () => {
  const context = makeContext({ persistDraft: () => {}, note: () => {} });
  vm.runInContext(script.slice(
    script.indexOf('$("prompt").addEventListener("compositionstart"'),
    script.indexOf('$("prompt").addEventListener("input"'),
  ), context);
  context.document.activeElement = context.prompt;
  context.prompt.dispatch("compositionstart");
  context.prompt.value = "你";
  context.prompt.dispatch("compositionend", { data: "你" });
  const previousCommit = context.timers.shift();

  context.prompt.dispatch("compositionstart");
  run(context, "pendingShare = ' share'; pendingAppend = ' image';");
  run(context, "holdLayout('status', () => marks.push('old'));");
  run(context, "holdLayout('status', () => marks.push('latest'));");
  previousCommit();
  assert.deepEqual(context.marks, [], "the earlier commit changed the next composition's layout");
  assert.equal(context.prompt.value, "你");
  assert.equal(run(context, "pendingShare"), " share", "queued share was lost");
  assert.equal(run(context, "pendingAppend"), " image", "queued attachment was lost");

  context.prompt.value = "你好";
  context.prompt.dispatch("compositionend", { data: "好" });
  context.timers.shift()();
  assert.deepEqual(context.marks, ["latest"]);
  assert.equal(context.prompt.value, "你好 share image");
  assert.equal(run(context, "pendingShare + pendingAppend"), "");
});

test("a dropped compositionend cannot leave the composer locked after focus leaves", () => {
  const context = makeContext({ persistDraft: () => {}, note: () => {}, closeCommandMenu: () => {} });
  vm.runInContext(script.slice(
    script.indexOf('$("prompt").addEventListener("compositionstart"'),
    script.indexOf('$("prompt").addEventListener("input"'),
  ), context);
  vm.runInContext(focusoutSrc, context);
  context.document.activeElement = context.prompt;
  context.prompt.dispatch("compositionstart");
  context.prompt.value = "你好";
  assert.equal(run(context, "promptComposing"), true);
  // No compositionend ever arrives (window switch, a click that ends the word):
  // only focus leaves the field, and the send guard must clear with it.
  context.prompt.dispatch("focusout", {});
  assert.equal(run(context, "promptComposing"), false, "the send guard stayed set after focus left the composer");
});

test("a non-composing committed input clears a dropped composition flag", () => {
  const context = makeContext({ persistDraft: () => {}, note: () => {}, closeCommandMenu: () => {} });
  vm.runInContext(inputHandlerSrc, context);
  context.prompt.value = "仔细对比这个分支";
  run(context, "promptComposing = true;");
  context.prompt.dispatch("input", { isComposing: false, inputType: "insertText", data: "支" });
  assert.equal(run(context, "promptComposing"), false, "the send guard stayed set after a committed input");
});

test("a transient note never reserves layout or schedules a timer", () => {
  const classes = new Set();
  const connstat = {
    textContent: "",
    classList: {
      add(...names) { names.forEach((name) => classes.add(name)); },
      remove(...names) { names.forEach((name) => classes.delete(name)); },
    },
  };
  const warnings = [];
  const context = makeContext({
    $: (id) => (id === "connstat" ? connstat : null),
    console: { warn: (msg) => warnings.push(msg) },
  });
  run(context, "let noteTimer = null;");
  vm.runInContext(noteSrc, context);
  run(context, "promptComposing = true;");
  run(context, "note('working');");
  run(context, "promptComposing = false;");
  run(context, "flushLayout();");
  assert.equal(connstat.textContent, "", "the note wrote to the status element");
  assert.ok(!classes.has("show") && !classes.has("note"), "the note classed the status element");
  assert.equal(context.timers.length, 0, "the note scheduled a timer");
  assert.deepEqual(warnings, ["status: working"]);
});

test("the side note column does not resize the composer during a composition", () => {
  const toggles = [];
  const composer = { classList: { toggle: (name, on) => toggles.push("composer." + name + "=" + on) } };
  const sidenote = {
    classList: { toggle: (name, on) => toggles.push("sidenote." + name + "=" + on) },
    disabled: false,
    setAttribute() {},
    tabIndex: -1,
  };
  const send = { textContent: "", classList: { toggle() {} }, setAttribute() {}, title: "" };
  const status = { textContent: "", hidden: true };
  const context = makeContext({
    $: (id) => ({ send, sidenote, composer, prompt: context.prompt, turnstatus: status })[id] || null,
    isTurnRunning: () => true,
    note: () => {},
  });
  vm.runInContext(
    "let sessionId = 's1'; const RUNNING_SAMPLE_TTL_MS = 1000;",
    context,
  );
  vm.runInContext(script.slice(script.indexOf("// BEGIN execution model"), script.indexOf("// END execution model")), context);
  vm.runInContext(syncStopSrc, context);
  run(context, "promptComposing = true;");
  vm.runInContext("syncStopButton();", context);
  assert.deepEqual(toggles, [], "the composer grid changed during the composition");
  run(context, "promptComposing = false;");
  vm.runInContext("flushLayout();", context);
  assert.ok(toggles.includes("composer.side-note-ready=true"), "the side note column was not applied afterwards");
});

test("a live view keeps the note affordance when the running latch is stale", () => {
  const toggles = [];
  const composer = { classList: { toggle: (name, on) => toggles.push("composer." + name + "=" + on) } };
  const sidenote = {
    classList: { toggle: (name, on) => toggles.push("sidenote." + name + "=" + on) },
    disabled: false,
    setAttribute() {},
    tabIndex: -1,
  };
  const send = { textContent: "", classList: { toggle() {} }, setAttribute() {}, title: "" };
  const context = makeContext({
    $: (id) => ({ send, sidenote, composer, prompt: context.prompt })[id] || null,
    isTurnRunning: () => false,
    note: () => {},
  });
  vm.runInContext(
    "let sessionId = 's1'; const RUNNING_SAMPLE_TTL_MS = 1000;",
    context,
  );
  vm.runInContext(script.slice(script.indexOf("// BEGIN execution model"), script.indexOf("// END execution model")), context);
  vm.runInContext("eventActive = true; eventSession = 's1';", context);
  vm.runInContext(syncStopSrc, context);
  vm.runInContext("syncStopButton();", context);
  assert.ok(toggles.includes("sidenote.show=true"), "the live view lost its note affordance");
  toggles.length = 0;
  run(context, "eventActive = false; eventSession = '';");
  vm.runInContext("syncStopButton();", context);
  assert.ok(toggles.includes("sidenote.show=false"), "the note affordance outlived its live view");
});

test("an empty composition end does not resurrect the previous candidate", () => {
  const notes = [];
  const context = makeContext({
    persistDraft: () => {},
    note: (text) => { notes.push(text); },
  });
  vm.runInContext(compositionEndSrc, context);
  context.document.activeElement = context.prompt;
  context.prompt.value = "";
  run(context, "promptComposing = true; composingText = \"pu'sh\";");
  // Empty composition data also represents cancellation and deleted preedit.
  context.prompt.dispatch("compositionend", { data: "" });
  assert.equal(context.prompt.value, "");
  assert.equal(run(context, "composingText"), "");
  assert.equal(run(context, "promptComposing"), false);
  assert.ok(context.timers.length >= 1, "the deferred composition work was not scheduled");
  context.timers.shift()();
  assert.deepEqual(notes, [], "cancellation must not be reported as lost input");
});

for (const action of ["cancel", "delete"]) {
  for (const [position, original, caret] of [["middle", "中文末尾", 2], ["end", "中文", 2], ["empty", "", 0]]) {
    test(action + " preedit at the " + position + " keeps the browser value and caret", () => {
      const context = makeContext({ persistDraft() {}, note() {} });
      vm.runInContext(script.slice(
        script.indexOf('$("prompt").addEventListener("compositionstart"'),
        script.indexOf('$("prompt").addEventListener("paste"'),
      ), context);
      context.document.activeElement = context.prompt;
      context.prompt.value = original;
      context.prompt.selectionStart = context.prompt.selectionEnd = caret;
      context.prompt.dispatch("compositionstart");
      context.prompt.value = original.slice(0, caret) + "zdd" + original.slice(caret);
      context.prompt.dispatch("compositionupdate", { data: "zdd" });
      context.prompt.value = original;
      context.prompt.selectionStart = context.prompt.selectionEnd = caret;
      if (action === "delete") {
        context.prompt.dispatch("compositionupdate", { data: "" });
        assert.equal(run(context, "composingText"), "", "an empty update retained stale preedit");
        context.prompt.dispatch("input", { isComposing: true, inputType: "deleteCompositionText", data: null });
      }
      run(context, "traceMark = (what) => marks.push(what);");
      context.prompt.dispatch("compositionend", { data: "" });
      context.timers.shift()();
      assert.equal(context.prompt.value, original);
      assert.equal(context.prompt.selectionStart, caret);
      assert.equal(context.prompt.selectionEnd, caret);
      assert.equal(run(context, "composingText"), "");
      assert.ok(!context.marks.includes("valueWrite"), "the app wrote the cancelled preedit back");
    });
  }
}

test("a composition deletion input clears stale preedit without an update event", () => {
  const context = makeContext({ persistDraft() {} });
  vm.runInContext(inputHandlerSrc, context);
  context.prompt.value = "中文";
  run(context, "promptComposing = true; composingText = 'zdd';");
  context.prompt.dispatch("input", { isComposing: true, inputType: "deleteContentBackward", data: null });
  assert.equal(run(context, "composingText"), "");
  assert.equal(context.prompt.value, "中文");
  assert.equal(context.frames.length, 0, "the active composition was resized");
});

for (const inputType of ["deleteContentBackward", "deleteContentForward"]) {
  test(inputType + " keeps committed Chinese deletion and persists the empty draft", () => {
    const saved = [];
    const context = makeContext({ persistDraft() { saved.push(context.prompt.value); } });
    vm.runInContext(inputHandlerSrc, context);
    context.prompt.value = "文";
    context.prompt.dispatch("input", { isComposing: false, inputType, data: null });
    context.prompt.value = "";
    context.prompt.dispatch("input", { isComposing: false, inputType, data: null });
    assert.equal(context.prompt.value, "");
    assert.deepEqual(saved, ["文", ""]);
  });
}

test("a committed word is not put back into the field", () => {
  const context = makeContext({ persistDraft: () => {}, note: () => {} });
  vm.runInContext(compositionEndSrc, context);
  context.document.activeElement = context.prompt;
  context.prompt.value = "朴实";
  run(context, "promptComposing = true; composingText = \"pu'sh\";");
  context.prompt.dispatch("compositionend", { data: "朴实" });
  assert.equal(context.prompt.value, "朴实", "the committed word was replaced");
});

test("the keyboard that opens after a return asks native to re-attach the IME", () => {
  const calls = [];
  const context = makeContext({});
  context.window.AServeNative = { perform: (...args) => { calls.push(args); } };
  vm.runInContext(imeRebindSrc, context);
  context.window.innerHeight = 800;
  run(context, "watchKeyboardViewport();");
  assert.deepEqual(calls, [], "a closed keyboard must not call native");
  context.window.innerHeight = 430; // the resize the page sees when the keyboard opens
  run(context, "watchKeyboardViewport();");
  assert.equal(calls.length, 1, "the keyboard opening did not ask for a re-attach");
  assert.equal(calls[0][1], "rebind_ime");
  assert.equal(calls[0][2], "{}");
  run(context, "watchKeyboardViewport();");
  assert.equal(calls.length, 1, "one keyboard opening asked twice");
});

test("a later keyboard only re-attaches after the app was entered again", () => {
  const calls = [];
  const context = makeContext({});
  context.window.AServeNative = { perform: (...args) => { calls.push(args); } };
  vm.runInContext(imeRebindSrc, context);
  context.window.innerHeight = 800;
  run(context, "watchKeyboardViewport();");
  context.window.innerHeight = 430;
  run(context, "watchKeyboardViewport();");
  assert.equal(calls.length, 1, "the first keyboard was not re-attached");
  context.window.innerHeight = 800;
  run(context, "watchKeyboardViewport();");
  context.window.innerHeight = 430; // a keyboard inside the same visit stays untouched
  run(context, "watchKeyboardViewport();");
  assert.equal(calls.length, 1, "a keyboard inside one visit asked again");
  context.window.innerHeight = 800;
  run(context, "watchKeyboardViewport(); armImeRebind();");
  context.window.innerHeight = 430; // the keyboard after coming back to the app
  run(context, "watchKeyboardViewport();");
  assert.equal(calls.length, 2, "the keyboard after a return was not re-attached");
});

test("a shell without the action leaves the page quiet", () => {
  const context = makeContext({});
  vm.runInContext(imeRebindSrc, context);
  context.window.innerHeight = 800;
  run(context, "watchKeyboardViewport();");
  context.window.innerHeight = 430;
  assert.doesNotThrow(() => run(context, "watchKeyboardViewport();"), "a missing bridge must not throw");
  assert.equal(run(context, "rebindImeForKeyboard();"), false, "no bridge must report no request");
});

test("a bridge that rejects the call keeps the page alive", () => {
  const context = makeContext({});
  context.window.AServeNative = { perform: () => { throw new Error("unknown action"); } };
  vm.runInContext(imeRebindSrc, context);
  context.window.innerHeight = 800;
  run(context, "watchKeyboardViewport();");
  context.window.innerHeight = 430;
  assert.doesNotThrow(() => run(context, "watchKeyboardViewport();"), "a rejected action must not throw");
});

test("the first resize a fresh page sees can already be the keyboard", () => {
  const calls = [];
  const context = makeContext({});
  context.window.AServeNative = { perform: (...args) => { calls.push(args); } };
  vm.runInContext(imeRebindSrc, context);
  // No resize at load: the keyboard opening is the first resize this page sees.
  context.window.innerHeight = 430;
  run(context, "watchKeyboardViewport();");
  assert.equal(calls.length, 1, "the keyboard opening was mistaken for the baseline");
});
