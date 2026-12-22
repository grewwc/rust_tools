// Run with: node --test src/bin/ai/serve/app_composer_preview.test.cjs
// The live composer editor renders markdown and pasted-image thumbnails in
// the input slot, editing through source offsets mapped onto the rendered DOM.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { test } = require("node:test");

const html = fs.readFileSync(path.join(__dirname, "app.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

const editorSrc = (() => {
  const from = script.indexOf("const PROMPT_PREVIEW_MARKER =");
  const to = script.indexOf("function readImageDataUrl(", from);
  assert.ok(from >= 0 && to > from, "missing live composer editor slice");
  return script.slice(from, to);
})();

function editorHarness({ value = "", images = [], renderer } = {}) {
  const rendered = [];
  const prompt = {
    value,
    selectionStart: value.length,
    selectionEnd: value.length,
    setSelectionRange(start, end) { this.selectionStart = start; this.selectionEnd = end; },
  };
  const box = { innerHTML: "", textContent: "", childNodes: [] };
  const context = vm.createContext({
    $: (id) => ({ prompt, promptedit: box, cmdmenu: null })[id] || null,
    document: { activeElement: null },
    pendingImages: images,
    traceMark() {},
    Event: class { constructor(type, init) { this.type = type; this.bubbles = !!(init && init.bubbles); } },
    renderMarkdown: renderer || ((text, previews, fenceNeedsBreak) => {
      rendered.push({ text, previews, fenceNeedsBreak });
      return '<div class="p">' + text + "</div>";
    }),
  });
  vm.runInContext(editorSrc, context);
  return { context, prompt, box, rendered };
}

test("the composer field is a live contenteditable editor with a hidden textarea source", () => {
  assert.match(html, /<div id="promptedit" class="msg md" contenteditable="true" role="textbox" aria-multiline="true"/);
  assert.match(html, /<textarea id="prompt" class="prompt-source"/);
  assert.match(html, /#promptedit \{[^}]*grid-area:prompt;/);
  assert.match(html, /#prompt\.prompt-source \{[^}]*position:absolute;/);
  assert.match(html, /#promptedit:empty::before/);
  assert.doesNotMatch(html, /#promptpreview/);
  assert.match(html, /editBox\.addEventListener\("beforeinput"/);
  assert.match(html, /editBox\.addEventListener\("compositionend"/);
  assert.match(html, /editBox\.addEventListener\("paste"/);
});

test("source and rendered text align across markdown syntax and edited runs", () => {
  const h = editorHarness();
  const heading = h.context.promptEditorAlign("# Title", "Title");
  assert.equal(heading.toRendered[0], 0);
  assert.equal(heading.toRendered[2], 0, "the '# ' marker shares the start of the heading text");
  assert.equal(heading.toRendered[3], 1);
  assert.equal(heading.toRendered[7], 5);
  assert.equal(heading.toSource[1], 3);

  const bold = h.context.promptEditorAlign("**bold**", "bold");
  assert.equal(bold.toRendered[2], 0);
  assert.equal(bold.toRendered[3], 1);
  assert.equal(bold.toRendered[8], 4);
  assert.equal(bold.toSource[1], 3);
  assert.equal(bold.toSource[4], 8, "a caret after the rendered bold text lands after its closing markers");

  const image = h.context.promptEditorAlign("see [[image:a.png]]", "see ");
  assert.equal(image.toRendered[4], 4);
  assert.equal(image.toRendered[19], 4);
});

test("Enter at a rendered line start keeps hidden Markdown prefixes intact", () => {
  const h = editorHarness();
  const applyAtRenderedOffset = (source, rendered, offset, type, data) => {
    const map = h.context.promptEditorAlign(source, rendered);
    h.prompt.value = source;
    h.box._aserveEditorMap = { text: rendered, ...map };
    const caret = map.toSource[offset];
    h.prompt.setSelectionRange(caret, caret);
    h.context.promptEditorApplyEdit(type, data);
  };

  applyAtRenderedOffset("## abc", "abc", 0, "insertLineBreak", null);
  assert.equal(h.prompt.value, "\n## abc", "Enter before a heading inserts a blank line above it");
  assert.deepEqual([h.prompt.selectionStart, h.prompt.selectionEnd], [1, 1]);

  applyAtRenderedOffset("intro\n## abc", "intro\nabc", 6, "insertParagraph", null);
  assert.equal(h.prompt.value, "intro\n\n## abc", "a later heading keeps its line prefix too");
  assert.deepEqual([h.prompt.selectionStart, h.prompt.selectionEnd], [7, 7]);

  applyAtRenderedOffset("**bold**", "bold", 0, "insertLineBreak", null);
  assert.equal(h.prompt.value, "\n**bold**", "inline hidden prefixes stay with their text");

  applyAtRenderedOffset("[label](https://example.com)", "label", 0, "insertLineBreak", null);
  assert.equal(h.prompt.value, "\n[label](https://example.com)", "a line-start link stays intact");

  applyAtRenderedOffset("## abc", "abc", 0, "insertText", "x");
  assert.equal(h.prompt.value, "## xabc", "ordinary text still goes after the hidden heading prefix");
  assert.deepEqual([h.prompt.selectionStart, h.prompt.selectionEnd], [4, 4]);

  applyAtRenderedOffset("## abc", "abc", 1, "insertLineBreak", null);
  assert.equal(h.prompt.value, "## a\nbc", "Enter inside heading text still splits the text");
  applyAtRenderedOffset("## abc", "abc", 3, "insertLineBreak", null);
  assert.equal(h.prompt.value, "## abc\n", "Enter at the heading end still appends a line");
  applyAtRenderedOffset("abc", "abc", 0, "insertLineBreak", null);
  assert.equal(h.prompt.value, "\nabc", "a plain paragraph keeps the same block-start behavior");
});

test("Enter after an image-only draft appends a line instead of moving before the image", () => {
  const image = { filename: "shot.png", data_base64: "YWJj" };
  const source = "[[image:shot.png]]";
  const h = editorHarness({ value: source, images: [image] });
  h.context.renderPromptPreview();
  const map = h.box._aserveEditorMap;
  assert.equal(map.nodes.length, 0, "the thumbnail contributes no editable text");
  const caret = map.toSource[0];
  assert.equal(caret, source.length, "the only rendered caret maps to the source end");
  h.prompt.setSelectionRange(caret, caret);
  h.context.promptEditorApplyEdit("insertLineBreak", null);
  assert.equal(h.prompt.value, source + "\n");
  assert.deepEqual([h.prompt.selectionStart, h.prompt.selectionEnd], [source.length + 1, source.length + 1]);
});

test("Enter after a leading thumbnail stays after the image marker", () => {
  const h = editorHarness();
  const source = "[[image:shot.png]] text";
  const thumb = {
    nodeType: 1, tagName: "SPAN", className: "prompt-thumb", childNodes: [],
    matches(selector) {
      return selector.split(",").map((part) => part.trim()).includes(".prompt-thumb");
    },
  };
  const text = { nodeType: 3, nodeValue: " text", childNodes: [] };
  const paragraph = { nodeType: 1, tagName: "DIV", className: "p", childNodes: [thumb, text], matches() { return false; } };
  const root = { nodeType: 1, tagName: "DIV", className: "md", childNodes: [paragraph], matches() { return false; } };
  thumb.parentNode = text.parentNode = paragraph;
  paragraph.parentNode = root;
  const collected = h.context.promptEditorCollectText(root);
  assert.equal(collected.text, " text");
  const aligned = h.context.promptEditorAlign(source, collected.text);
  h.prompt.value = source;
  h.box._aserveEditorMap = { root, nodes: collected.nodes, widgets: collected.widgets,
    text: collected.text, ...aligned };
  const caret = aligned.toSource[0];
  assert.equal(caret, "[[image:shot.png]]".length);
  h.prompt.setSelectionRange(caret, caret);
  h.context.promptEditorApplyEdit("insertLineBreak", null);
  assert.equal(h.prompt.value, "[[image:shot.png]]\n text");
  assert.deepEqual([h.prompt.selectionStart, h.prompt.selectionEnd], [caret + 1, caret + 1]);
});

test("Enter stays at the source end for lines without visible rendered text", () => {
  const h = editorHarness();
  const applyAtEnd = (source, rendered) => {
    const map = h.context.promptEditorAlign(source, rendered);
    h.prompt.value = source;
    h.box._aserveEditorMap = { text: rendered, ...map };
    h.prompt.setSelectionRange(source.length, source.length);
    h.context.promptEditorApplyEdit("insertParagraph", null);
    assert.equal(h.prompt.value, source + "\n");
    assert.deepEqual([h.prompt.selectionStart, h.prompt.selectionEnd], [source.length + 1, source.length + 1]);
  };

  applyAtEnd("---", "");
  applyAtEnd("intro\n---", "intro");
  applyAtEnd("intro\n   ", "intro");
});

test("long Markdown links keep line-end typing at the rendered caret", () => {
  const h = editorHarness();
  const url = "https://code.byted.org/xiahaitao/Conciliator/merge_requests/131";
  const first = "我用这个 [需求文档](" + url + ")，同时生成了5个coding 任务。但是，我发现，大多数都是重复的。";
  const renderedFirst = "我用这个 需求文档，同时生成了5个coding 任务。但是，我发现，大多数都是重复的。";
  const source = first + "\n" + url;
  const rendered = renderedFirst + "\n" + url;
  const map = h.context.promptEditorAlign(source, rendered);
  const renderedCaret = rendered.indexOf("\n");
  const sourceCaret = source.indexOf("\n");
  assert.equal(map.toSource[renderedCaret], sourceCaret,
    "the rendered line-end caret must map after the link destination and first-line prose");

  h.prompt.value = source;
  h.prompt.setSelectionRange(map.toSource[renderedCaret], map.toSource[renderedCaret]);
  h.context.promptEditorApplyEdit("insertText", "X");
  assert.equal(h.prompt.value, first + "X\n" + url,
    "beforeinput inserts at the source offset represented by the visible caret");

  const bracketSource = "[需求文档](" + url + ")] 尾部";
  const bracketMap = h.context.promptEditorAlign(bracketSource, "需求文档] 尾部");
  assert.equal(bracketMap.toSource["需求文档".length], bracketSource.indexOf(")") + 1,
    "a literal bracket after a link cannot be mistaken for the link's closing bracket");

  const codeSource = "`[需求文档](" + url + ")`";
  const codeRendered = "[需求文档](" + url + ")";
  const codeMap = h.context.promptEditorAlign(codeSource, codeRendered);
  assert.equal(codeMap.toSource[codeRendered.indexOf("]")], codeSource.indexOf("]"),
    "literal link syntax inside code remains visible and editable");
});

test("beforeinput edit kinds update the textarea source and caret", () => {
  const h = editorHarness();
  const apply = (value, start, end, type, data) => {
    h.prompt.value = value;
    h.prompt.setSelectionRange(start, end);
    return h.context.promptEditorApplyEdit(type, data);
  };

  let result = apply("hello world", 5, 5, "insertText", ",");
  assert.equal(h.prompt.value, "hello, world");
  assert.deepEqual([h.prompt.selectionStart, h.prompt.selectionEnd], [6, 6]);
  assert.deepEqual({ ...result }, { inputType: "insertText", data: "," });

  result = apply("abc", 1, 2, "insertText", "XY");
  assert.equal(h.prompt.value, "aXYc");
  assert.deepEqual([h.prompt.selectionStart, h.prompt.selectionEnd], [3, 3]);

  result = apply("ab", 2, 2, "insertParagraph", null);
  assert.equal(h.prompt.value, "ab\n");
  assert.deepEqual([h.prompt.selectionStart, h.prompt.selectionEnd], [3, 3]);
  assert.equal(result.data, "\n");

  result = apply("ab\u{1F600}", 4, 4, "deleteContentBackward", null);
  assert.equal(h.prompt.value, "ab", "a surrogate pair deletes as one character");
  assert.deepEqual([h.prompt.selectionStart, h.prompt.selectionEnd], [2, 2]);

  result = apply("hello big world", 15, 15, "deleteWordBackward", null);
  assert.equal(h.prompt.value, "hello big ");
  assert.deepEqual([h.prompt.selectionStart, h.prompt.selectionEnd], [10, 10]);

  result = apply("abc", 0, 0, "deleteContentForward", null);
  assert.equal(h.prompt.value, "bc");
  assert.deepEqual([h.prompt.selectionStart, h.prompt.selectionEnd], [0, 0]);

  result = apply("abcd", 1, 3, "deleteByCut", null);
  assert.equal(h.prompt.value, "ad");
  assert.deepEqual([h.prompt.selectionStart, h.prompt.selectionEnd], [1, 1]);

  assert.equal(apply("abc", 0, 0, "deleteContentBackward", null), null, "a no-op edit leaves the draft untouched");
  assert.equal(h.prompt.value, "abc");
});

test("rendered markdown replaces image markers with thumbnails before mapping", () => {
  const image = { filename: "shot.png", data_base64: "YWJj" };
  const h = editorHarness({ value: "see [[image:shot.png]]", images: [image] });
  h.context.renderPromptPreview();
  assert.equal(h.rendered.length, 1);
  assert.equal(h.rendered[0].text, "see \uE012ASERVEIMG0\uE013");
  assert.equal(h.rendered[0].previews, false, "previews stay off inside the composer draft");
  assert.equal(h.rendered[0].fenceNeedsBreak, true, "the composer only fences after a space or newline");
  assert.ok(h.box._aserveEditorMap, "the rendered draft keeps a source/rendered offset map");

  h.context.renderPromptPreview();
  assert.equal(h.rendered.length, 1, "unchanged draft and images reuse the painted view");

  h.prompt.value = "";
  h.context.renderPromptPreview();
  assert.equal(h.box.textContent, "", "an empty draft clears the rendered field");
});

test("rendered text collection skips toolbar chrome, keeps bullets and counts line breaks", () => {
  const h = editorHarness();
  const textNode = (value) => ({ nodeType: 3, nodeValue: value, childNodes: [] });
  const element = (className, children) => ({
    nodeType: 1,
    className,
    childNodes: children,
    matches(selector) {
      return selector.split(",").map((part) => part.trim().replace(/^\./, "")).includes(className);
    },
  });
  const lineBreak = { nodeType: 1, tagName: "BR", childNodes: [] };
  const paragraph = element("p", [
    textNode("Hi "),
    element("bullet", [textNode("\u2022")]),
    textNode("there"),
    element("code-block-toolbar", [textNode("copy")]),
    element("math", [textNode("x^2")]),
    lineBreak,
    textNode("next"),
  ]);
  const root = element("md", [paragraph]);
  lineBreak.parentNode = paragraph;
  const collected = h.context.promptEditorCollectText(root);
  assert.equal(collected.text, "Hi \u2022therex^2\nnext");
  assert.deepEqual(Array.from(collected.nodes, (entry) => [entry.kind, entry.start, entry.end]),
    [["text", 0, 3], ["text", 3, 4], ["text", 4, 9], ["text", 9, 12], ["br", 12, 13], ["text", 13, 17]]);
  assert.equal(collected.nodes[4].parent, paragraph);
  assert.equal(collected.nodes[4].index, 5);
});

test("top-level blocks carry a virtual break so boundary carets stay in the right block", () => {
  const h = editorHarness();
  const textNode = (value) => ({ nodeType: 3, nodeValue: value, childNodes: [] });
  const block = (children) => ({
    nodeType: 1, tagName: "DIV", className: "p", childNodes: children,
    matches() { return false; },
  });
  const first = block([textNode("ab")]);
  const second = block([textNode("cd")]);
  const third = block([textNode("ef")]);
  const root = {
    nodeType: 1, tagName: "DIV", className: "md", childNodes: [first, second, third],
    matches() { return false; },
  };
  for (const owner of [first, second, third]) for (const child of owner.childNodes) child.parentNode = owner;
  const collected = h.context.promptEditorCollectText(root);
  assert.equal(collected.text, "ab\ncd\nef");
  assert.deepEqual(Array.from(collected.nodes, (entry) => [entry.kind, entry.start, entry.end]),
    [["text", 0, 2], ["boundary", 2, 3], ["text", 3, 5], ["boundary", 5, 6], ["text", 6, 8]]);
  assert.deepEqual({ ...h.context.promptEditorPoint(collected.nodes, 2) },
    { node: first.childNodes[0], offset: 2 });
  assert.deepEqual({ ...h.context.promptEditorPoint(collected.nodes, 3) },
    { node: second.childNodes[0], offset: 0 });
  const map = { root };
  assert.equal(h.context.promptEditorDomOffset(map, first.childNodes[0], 2), 2);
  assert.equal(h.context.promptEditorDomOffset(map, second.childNodes[0], 0), 3,
    "a caret in the second block includes the boundary newline");
});

test("line breaks map caret points to either side of the rendered break", () => {
  const h = editorHarness();
  const parent = { childNodes: [] };
  const first = { nodeValue: "a" }, second = { nodeValue: "b" };
  const nodes = [
    { kind: "text", node: first, start: 0, end: 1 },
    { kind: "br", node: {}, parent, index: 1, start: 1, end: 2 },
    { kind: "text", node: second, start: 2, end: 3 },
  ];
  assert.deepEqual({ ...h.context.promptEditorPoint(nodes, 1) }, { node: first, offset: 1 });
  assert.deepEqual({ ...h.context.promptEditorPoint(nodes, 2) }, { node: parent, offset: 2 });
  assert.deepEqual({ ...h.context.promptEditorPoint(nodes, 0) }, { node: first, offset: 0 });
  assert.deepEqual({ ...h.context.promptEditorPoint(nodes, 3) }, { node: second, offset: 1 });
});

test("DOM offsets count rendered line breaks like the source does", () => {
  const h = editorHarness();
  const textA = { nodeType: 3, nodeValue: "ab" };
  const br = { nodeType: 1, tagName: "BR", childNodes: [] };
  const textB = { nodeType: 3, nodeValue: "cd" };
  const paragraph = { nodeType: 1, tagName: "DIV", childNodes: [textA, br, textB] };
  const root = { nodeType: 1, tagName: "DIV", childNodes: [paragraph] };
  const map = { root };
  assert.equal(h.context.promptEditorDomOffset(map, textB, 0), 3, "the break adds one character before 'cd'");
  assert.equal(h.context.promptEditorDomOffset(map, paragraph, 1), 2, "a caret before the break stays on line one");
  assert.equal(h.context.promptEditorDomOffset(map, paragraph, 2), 3, "a caret after the break moves to line two");
});

test("edge newlines keep a visible blank line so Enter moves the rendered caret", () => {
  const trailing = editorHarness({ value: "hi\n" });
  trailing.context.renderPromptPreview();
  assert.equal(trailing.rendered[0].text, "hi\n\u200B");
  const leading = editorHarness({ value: "\nhi" });
  leading.context.renderPromptPreview();
  assert.equal(leading.rendered[0].text, "\u200B\nhi");
  const plain = editorHarness({ value: "hi" });
  plain.context.renderPromptPreview();
  assert.equal(plain.rendered[0].text, "hi");
});

test("synthetic input events carry the edit kind back to the textarea pipeline", () => {
  const h = editorHarness();
  const events = [];
  h.prompt.dispatchEvent = (event) => {
    events.push({ type: event.type, inputType: event.inputType, data: event.data });
    return true;
  };
  h.context.promptEditorInputEvent("insertText", "x");
  assert.deepEqual(events, [{ type: "input", inputType: "insertText", data: "x" }]);
});

test("typing after a committed fence opener starts the code block on a new line", () => {
  const h = editorHarness();
  const apply = (value, type, data) => {
    h.prompt.value = value;
    h.prompt.setSelectionRange(value.length, value.length);
    return h.context.promptEditorApplyEdit(type, data);
  };

  apply("```python ", "insertText", "x");
  assert.equal(h.prompt.value, "```python \nx");
  assert.deepEqual([h.prompt.selectionStart, h.prompt.selectionEnd], [12, 12]);

  apply("```python ", "insertText", " ");
  assert.equal(h.prompt.value, "```python  ", "spaces keep extending the fence line");

  apply("```python", "insertText", "x");
  assert.equal(h.prompt.value, "```pythonx", "an uncommitted fence still takes literal text");

  apply("```python ", "insertLineBreak", null);
  assert.equal(h.prompt.value, "```python \n");
});

const userBubbleSrc = (() => {
  const from = script.indexOf("function userImageDataUrl(");
  const to = script.indexOf("function addUserBubble(", from);
  assert.ok(from >= 0 && to > from, "user bubble image helpers are present");
  return script.slice(from, to);
})();

function bubbleHarness() {
  const nodes = [];
  const appendInto = (parent, child, anchor) => {
    if (child && child.nodeType === 11) {
      for (const part of child.childNodes.slice()) appendInto(parent, part, anchor);
      child.childNodes.length = 0;
      return child;
    }
    child.parentNode = parent;
    const index = anchor ? parent.childNodes.indexOf(anchor) : -1;
    if (index >= 0) parent.childNodes.splice(index, 0, child);
    else parent.childNodes.push(child);
    return child;
  };
  const createElement = (tag) => {
    const el = {
      nodeType: 1,
      tagName: String(tag).toUpperCase(),
      className: "",
      title: "",
      textContent: "",
      src: "",
      alt: "",
      childNodes: [],
      parentNode: null,
      classList: {
        add(name) {
          const set = new Set(String(el.className).split(/\s+/).filter(Boolean));
          set.add(name);
          el.className = Array.from(set).join(" ");
        },
      },
      appendChild(child) { return appendInto(el, child, null); },
      insertBefore(child, anchor) { return appendInto(el, child, anchor); },
      removeChild(child) {
        const index = el.childNodes.indexOf(child);
        if (index >= 0) el.childNodes.splice(index, 1);
        child.parentNode = null;
        return child;
      },
      replaceChild(child, old) {
        const index = el.childNodes.indexOf(old);
        if (index < 0) return old;
        const parts = child && child.nodeType === 11 ? child.childNodes.slice() : [child];
        if (child && child.nodeType === 11) child.childNodes.length = 0;
        el.childNodes.splice(index, 1);
        for (let i = 0; i < parts.length; i++) {
          parts[i].parentNode = el;
          el.childNodes.splice(index + i, 0, parts[i]);
        }
        old.parentNode = null;
        return old;
      },
    };
    Object.defineProperty(el, "nextSibling", {
      get() {
        const parent = el.parentNode;
        if (!parent || !parent.childNodes) return null;
        const index = parent.childNodes.indexOf(el);
        return index >= 0 ? parent.childNodes[index + 1] || null : null;
      },
    });
    nodes.push(el);
    return el;
  };
  const document = {
    createElement,
    createTextNode(value) {
      const node = { nodeType: 3, nodeValue: String(value), parentNode: null };
      Object.defineProperty(node, "nextSibling", {
        get() {
          const parent = node.parentNode;
          if (!parent || !parent.childNodes) return null;
          const index = parent.childNodes.indexOf(node);
          return index >= 0 ? parent.childNodes[index + 1] || null : null;
        },
      });
      return node;
    },
    createDocumentFragment() {
      return {
        nodeType: 11,
        childNodes: [],
        appendChild(child) { this.childNodes.push(child); return child; },
      };
    },
  };
  const context = vm.createContext({ document, window: {}, URL: { createObjectURL: () => "" } });
  vm.runInContext(userBubbleSrc, context);
  return { context, document, nodes };
}

test("live and history user bubbles turn image markers into thumbnails", () => {
  const h = bubbleHarness();
  const liveRefs = h.context.userBubbleImageRefs(null, [{ filename: "a.png", data_base64: "YWJj" }]);
  assert.deepEqual([...liveRefs].map(({ name, dataUrl }) => ({ name, dataUrl })),
    [{ name: "a.png", dataUrl: "data:image/png;base64,YWJj" }]);
  const historyRefs = h.context.userBubbleImageRefs({ content: [
    { type: "reference", kind: "image", name: "shot.png", asset: "attachments/x/shot.png" },
    { type: "text", text: "look" },
  ] }, null);
  assert.deepEqual([...historyRefs].map(({ name, asset }) => ({ name, asset })),
    [{ name: "shot.png", asset: "attachments/x/shot.png" }]);

  const bubble = h.document.createElement("div");
  const text = h.document.createTextNode("hi\n[[image:a.png]]\nbye");
  const actions = h.document.createElement("div");
  bubble.appendChild(text);
  bubble.appendChild(actions);
  h.context.applyUserBubbleImages(bubble, liveRefs, "s");
  assert.equal(bubble.childNodes[0].nodeType, 3);
  assert.equal(bubble.childNodes[0].nodeValue, "hi\n");
  assert.equal(bubble.childNodes[1].className, "user-thumb");
  assert.equal(bubble.childNodes[1].childNodes[0].src, "data:image/png;base64,YWJj");
  assert.equal(bubble.childNodes[2].nodeValue, "\nbye");
  assert.equal(bubble.childNodes[3], actions);

  const historyBubble = h.document.createElement("div");
  historyBubble.appendChild(h.document.createTextNode("[image: shot.png]\nlook"));
  h.context.applyUserBubbleImages(historyBubble,
    [{ name: "shot.png", asset: "data:image/png,<image data redacted>" }], "s");
  assert.equal(historyBubble.childNodes[0].className, "user-thumb chip");
  assert.equal(historyBubble.childNodes[0].textContent, "shot.png");
  assert.equal(historyBubble.childNodes[1].nodeValue, "\nlook");
});

test("shift+enter exits open and closed code blocks from any caret position", () => {
  const h = editorHarness();
  const exit = (value, caret) => {
    h.prompt.value = value;
    h.prompt.setSelectionRange(caret, caret);
    return h.context.promptEditorExitCodeBlock();
  };

  assert.equal(exit("hello", 5), false, "plain text keeps shift+enter as a line break");
  assert.equal(h.context.promptEditorFenceBlockAt("```python", 9), null,
    "a pending opener without a space or newline is still text");

  assert.equal(exit("``` ", 4), true);
  assert.equal(h.prompt.value, "``` \n```\n");
  assert.deepEqual([h.prompt.selectionStart, h.prompt.selectionEnd], [9, 9]);

  assert.equal(exit("```python\na = 20\nb = 3", 22), true);
  assert.equal(h.prompt.value, "```python\na = 20\nb = 3\n```\n");
  assert.equal(h.prompt.selectionStart, h.prompt.value.length);

  const closed = "```\ncode\n```\nafter";
  assert.equal(exit(closed, 6), true, "caret inside a closed block leaves the text alone");
  assert.equal(h.prompt.value, closed);
  assert.equal(h.prompt.selectionStart, closed.indexOf("after"));

  const trailing = "```\ncode\n```";
  assert.equal(exit(trailing, 6), true);
  assert.equal(h.prompt.value, trailing + "\n");
  assert.equal(h.prompt.selectionStart, trailing.length + 1);
});

test("arrow-up after an exited fence re-enters at the end of the code body", () => {
  const h = editorHarness();
  assert.equal(h.context.promptEditorFenceBlockAt("``` \nosmd\nsdf\n```\n", 18), null);
  assert.equal(h.context.promptEditorClosedFenceContentEnd("``` \nosmd\nsdf\n```\n", 18), 13);
  assert.equal(h.context.promptEditorClosedFenceContentEnd("``` \nosmd\nsdf\n```\n", 17), -1);
  assert.equal(h.context.promptEditorClosedFenceContentEnd("plain\nline", 6), -1);
});
