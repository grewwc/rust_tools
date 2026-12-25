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

const markdownHelpersSrc = (() => {
  const from = script.indexOf("function markdownIndentWidth(");
  const to = script.indexOf("// Whole-reply renderer", from);
  assert.ok(from >= 0 && to > from, "missing shared Markdown fence helpers");
  return script.slice(from, to);
})();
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
  vm.runInContext(markdownHelpersSrc, context);
  vm.runInContext(editorSrc, context);
  return { context, prompt, box, rendered };
}

function parseComposerNodes(markup) {
  const decode = (text) => text.replace(/&(amp|lt|gt|quot);/g, (_, name) => ({
    amp: "&", lt: "<", gt: ">", quot: '"',
  })[name]);
  const root = { nodeType: 1, tagName: "DIV", childNodes: [] };
  const stack = [root];
  for (const match of markup.matchAll(/<[^>]*>|[^<]+/g)) {
    const token = match[0], parent = stack[stack.length - 1];
    if (token.startsWith("</")) {
      stack.pop();
      continue;
    }
    if (token.startsWith("<")) {
      const tagName = /^<\s*([^\s/>]+)/.exec(token)[1].toUpperCase();
      const className = /\bclass="([^"]*)"/.exec(token)?.[1] || "";
      const node = {
        nodeType: 1, tagName, className, childNodes: [], parentNode: parent,
        matches(selector) {
          return selector.split(",").some((part) => {
            const query = part.trim();
            return query.startsWith(".")
              ? this.className.split(/\s+/).includes(query.slice(1))
              : this.tagName.toLowerCase() === query.toLowerCase();
          });
        },
      };
      parent.childNodes.push(node);
      if (!["BR", "HR", "IMG"].includes(tagName) && !token.endsWith("/>")) stack.push(node);
    } else {
      parent.childNodes.push({ nodeType: 3, nodeValue: decode(token), childNodes: [], parentNode: parent });
    }
  }
  return root.childNodes;
}

function realComposerHarness(value) {
  const h = editorHarness({ value });
  h.context.window = { matchMedia: () => ({ matches: true }) };
  h.context.document.documentElement = { getAttribute: () => null };
  vm.runInContext(script.slice(script.indexOf("const esc ="), script.indexOf("function sessionTitle(")), h.context);
  let markup = "";
  Object.defineProperty(h.box, "innerHTML", {
    configurable: true,
    get() { return markup; },
    set(value) {
      markup = String(value);
      h.box.childNodes = parseComposerNodes(markup);
    },
  });
  return h;
}

function navigationHarness(value) {
  const h = realComposerHarness(value);
  h.context.renderPromptPreview();
  h.context.renderPromptPreview = () => {};
  return h;
}

function pressEditorKey(h, key, options = {}) {
  const event = {
    key, keyCode: 0, shiftKey: false, altKey: false, ctrlKey: false, metaKey: false,
    isComposing: false, prevented: false,
    ...options,
    preventDefault() { this.prevented = true; },
  };
  event.handled = h.context.promptEditorNavigate(event);
  return event;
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
  assert.equal(collected.text, "\uFFFC text", "the thumbnail is one atomic rendered object");
  const aligned = h.context.promptEditorAlign(source, collected.text);
  h.prompt.value = source;
  h.box._aserveEditorMap = { root, nodes: collected.nodes, widgets: collected.widgets,
    text: collected.text, ...aligned };
  const caret = aligned.toSource[1];
  assert.equal(caret, "[[image:shot.png]]".length, "the object end maps after the complete image marker");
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

test("Tab and Shift+Tab indent list items as atomic source plans", () => {
  const h = editorHarness();
  const plan = (value, start, end, outdent) => h.context.promptEditorIndentPlan(value, start, end, outdent);

  let next = plan("- item", 0, 0, false);
  assert.deepEqual({ ...next }, { value: "  - item", start: 2, end: 2 });
  next = plan(next.value, next.value.length, next.value.length, true);
  assert.deepEqual({ ...next }, { value: "- item", start: 6, end: 6 });

  next = plan("1. item", 2, 2, false);
  assert.deepEqual({ ...next }, { value: "  1. item", start: 4, end: 4 });
  next = plan("- ", 2, 2, false);
  assert.deepEqual({ ...next }, { value: "  - ", start: 4, end: 4 }, "an empty list item can start a nested level");

  assert.equal(plan("plain", 2, 2, false), null, "prose keeps native Tab focus traversal");
  assert.equal(plan("-", 1, 1, false), null, "a marker without its whitespace is not a rendered list item");
  assert.equal(plan("- item", 3, 3, true), null, "outdent never goes below zero");
});

test("list outdent handles tabs and odd indentation without losing columns", () => {
  const h = editorHarness();
  let next = h.context.promptEditorIndentPlan("\t- item", 2, 2, true);
  assert.deepEqual({ ...next }, { value: "- item", start: 1, end: 1 });
  next = h.context.promptEditorIndentPlan(" \t- item", 2, 2, true);
  assert.deepEqual({ ...next }, { value: " - item", start: 1, end: 1 });
  next = h.context.promptEditorIndentPlan(" - item", 1, 1, true);
  assert.deepEqual({ ...next }, { value: "- item", start: 0, end: 0 });
});

test("multi-line list indentation preserves mixed content and partial selections", () => {
  const h = editorHarness();
  const source = "intro\n- one\n  2. two\nplain\n\t- three\nnext";
  const start = source.indexOf("- one"), end = source.indexOf("three") + 2;
  const next = h.context.promptEditorIndentPlan(source, start, end, false);
  const expected = "intro\n  - one\n    2. two\nplain\n  \t- three\nnext";
  assert.equal(next.value, expected);
  assert.equal(next.start, start, "a selection starting at line start includes the inserted indentation");
  assert.equal(next.end, expected.indexOf("three") + 2);

  const restored = h.context.promptEditorIndentPlan(next.value, next.start, next.end, true);
  assert.equal(restored.value, source);
  assert.equal(restored.start, start);
  assert.equal(restored.end, end);

  const firstOnly = h.context.promptEditorIndentPlan("- one\n- two", 0, 6, false);
  assert.deepEqual({ ...firstOnly }, { value: "  - one\n- two", start: 0, end: 8 },
    "a selection ending at the next line start leaves that next line unchanged");
});

test("list indentation moves continuations and descendants as one rendered region", () => {
  const h = editorHarness();
  const plan = (value, start, end, outdent) => h.context.promptEditorIndentPlan(value, start, end, outdent);
  const structure = (value) => {
    const rendered = realComposerHarness(value);
    rendered.context.renderPromptPreview();
    return rendered.box.childNodes.map((block) => ({
      kind: block.className,
      indent: block.className === "li"
        ? block.childNodes[0].childNodes.map((node) => node.nodeValue || "").join("")
        : null,
    }));
  };

  const continuation = "- parent\n  continuation";
  assert.deepEqual(structure(continuation).map((block) => block.kind), ["li"]);
  let next = plan(continuation, 0, 0, false);
  assert.equal(next.value, "  - parent\n    continuation");
  assert.deepEqual(structure(next.value).map((block) => block.kind), ["li"],
    "the shifted continuation remains inside the parent's rendered list block");
  assert.equal(plan(continuation, continuation.indexOf("continuation"), continuation.indexOf("continuation"), false).value,
    next.value, "a caret on a continuation moves its owning item region");
  assert.equal(plan(next.value, 0, 0, true).value, continuation);

  const nested = "- parent\n  - child";
  assert.deepEqual(structure(nested).map((block) => block.indent), ["", "  "]);
  next = plan(nested, 0, 0, false);
  assert.equal(next.value, "  - parent\n    - child");
  assert.deepEqual(structure(next.value).map((block) => block.indent), ["  ", "    "],
    "the child remains one level deeper than its parent");
  assert.equal(plan(next.value, 0, 0, true).value, nested);
  assert.deepEqual(structure(plan(next.value, 0, 0, true).value).map((block) => block.indent), ["", "  "]);
  assert.equal(plan(nested, 0, 0, true), null, "outermost outdent leaves the whole subtree untouched");

  const selected = "- parent\n  - child\n    - grand\n- sibling";
  next = plan(selected, 0, selected.indexOf("- sibling"), false);
  assert.equal(next.value, "  - parent\n    - child\n      - grand\n- sibling",
    "selecting a parent and its descendants shifts the subtree only once");

  const proseAfterChild = "- parent\n  - child\n  separate";
  assert.equal(plan(proseAfterChild, 0, 0, false).value,
    "  - parent\n    - child\n  separate",
    "a separate prose block after a child is not pulled into the parent's edit");
});

test("list indentation excludes list-shaped lines inside backtick and tilde fences", () => {
  const h = editorHarness();
  for (const marker of ["```", "~~~"]) {
    const source = marker + "\n- literal\n  1. also code\n" + marker;
    for (const outdent of [false, true]) {
      const caret = source.indexOf("- literal");
      assert.equal(h.context.promptEditorIndentPlan(source, caret, caret, outdent), null,
        marker + " code must not become a list indentation target");
    }
    const start = source.indexOf("- literal"), end = source.indexOf("also code") + 4;
    assert.equal(h.context.promptEditorIndentPlan(source, start, end, false), null,
      "a selection containing only fenced code is a native no-op");

    const nested = "- parent\n  " + marker + "\n  - literal\n  " + marker;
    const codeCaret = nested.indexOf("- literal");
    assert.equal(h.context.promptEditorIndentPlan(nested, codeCaret, codeCaret, false), null,
      "a fence nested in a list still protects its code lines");
  }
});

test("nested fences release owner-indent list items without changing their rendered grouping", () => {
  const h = editorHarness();
  const plan = (value, start, end, outdent) => h.context.promptEditorIndentPlan(value, start, end, outdent);
  const kinds = (value) => {
    const rendered = realComposerHarness(value);
    rendered.context.renderPromptPreview();
    return rendered.box.childNodes.map((block) => block.className);
  };

  for (const marker of ["```", "~~~"]) {
    // The owner-indent line terminates an unclosed nested fence, even when the
    // opener is deeper, oddly indented, or followed by a blank code line.
    for (const indent of ["  ", "   ", "    "]) {
      for (const gap of ["", "\n"]) {
        const source = "- parent\n" + indent + marker + "\n" + indent + "code\n" + gap + "- outside";
        const caret = source.lastIndexOf("- outside");
        assert.deepEqual(kinds(source), ["li", "li"], marker + " releases the outer item");
        const next = plan(source, caret, caret, false);
        assert.equal(next.value, source.slice(0, caret) + "  " + source.slice(caret));
      }
    }

    const nested = "  - parent\n    " + marker + "\n    code\n  - outside";
    const nestedCaret = nested.lastIndexOf("- outside");
    const outdented = plan(nested, nestedCaret, nestedCaret, true);
    assert.equal(outdented.value, "  - parent\n    " + marker + "\n    code\n- outside");
    assert.deepEqual(kinds(outdented.value), ["li", "li"]);
  }
});

test("over-indented nested closers keep following list-shaped lines in code", () => {
  const h = editorHarness();
  const plan = (value, start, end, outdent) => h.context.promptEditorIndentPlan(value, start, end, outdent);
  const kinds = (value) => {
    const rendered = realComposerHarness(value);
    rendered.context.renderPromptPreview();
    return rendered.box.childNodes.map((block) => block.className);
  };

  for (const marker of ["```", "~~~"]) {
    const exact = "- parent\n  " + marker + "\n  - code\n    " + marker + "\n  - after";
    const exactCaret = exact.lastIndexOf("- after");
    assert.deepEqual(kinds(exact), ["li"], "the exact over-indented closer stays in the code block");
    assert.equal(plan(exact, exactCaret, exactCaret, false), null);
    assert.equal(plan(exact, exactCaret, exactCaret, true), null);

    for (const openerIndent of ["  ", "   ", "    "]) {
      // One extra column is enough to make the closer code after dedenting;
      // the deeper variant checks the same rule at a larger opener base.
      for (const extra of [1, 2]) {
        const source = "- parent\n" + openerIndent + marker + "\n" + openerIndent + "- code\n"
          + " ".repeat(openerIndent.length + extra) + marker + "\n\n" + openerIndent + "- after";
        const caret = source.lastIndexOf("- after");
        assert.deepEqual(kinds(source), ["li"], "the over-indented closer remains code");
        assert.equal(plan(source, caret, caret, false), null,
          marker + " must not indent a list-shaped code line");
        assert.equal(plan(source, caret, caret, true), null,
          marker + " must not outdent a list-shaped code line");
      }
    }

    const closed = "- parent\n  " + marker + "\n  - code\n  " + marker + "\n- after";
    const closedCaret = closed.lastIndexOf("- after");
    const next = plan(closed, closedCaret, closedCaret, false);
    assert.equal(next.value, closed.slice(0, closedCaret) + "  " + closed.slice(closedCaret),
      "an exact nested closer still releases the following list item");
    assert.deepEqual(kinds(next.value), ["li", "li"]);

    const topLevel = marker + "\n- literal\n  - still code";
    const topCaret = topLevel.indexOf("- literal");
    assert.equal(plan(topLevel, topCaret, topCaret, false), null,
      "an unclosed top-level fence protects list-shaped lines through EOF");
  }
});

test("list indentation participates in the composer undo and redo history", () => {
  const h = editorHarness({ value: "- item" });
  const saved = [];
  Object.assign(h.context, {
    sessionId: "indent-history", promptComposing: false,
    growPrompt() {}, persistDraft() { saved.push(h.prompt.value); },
  });
  vm.runInContext(script.slice(
    script.indexOf("function createPromptHistory("), script.indexOf("function setPromptValue("),
  ), h.context);
  vm.runInContext("promptHistory = createPromptHistory($('prompt'));", h.context);
  h.prompt.dispatchEvent = (event) => {
    h.context.promptHistory.recordInput(event);
    h.context.persistDraft();
  };

  assert.equal(h.context.promptEditorApplyIndent(false), true);
  assert.equal(h.prompt.value, "  - item");
  assert.equal(h.context.promptEditorApplyIndent(true), true);
  assert.equal(h.prompt.value, "- item");
  h.context.promptHistory.replay(false);
  assert.equal(h.prompt.value, "  - item", "one undo reverses only the outdent");
  h.context.promptHistory.replay(false);
  assert.equal(h.prompt.value, "- item", "the second undo reverses the indent");
  h.context.promptHistory.replay(true);
  assert.equal(h.prompt.value, "  - item");
  assert.deepEqual(saved, ["  - item", "- item", "  - item", "- item", "  - item"]);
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

test("rendered text collection skips generated chrome and counts line breaks", () => {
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
  assert.equal(collected.text, "Hi therex^2\nnext");
  assert.deepEqual(Array.from(collected.nodes, (entry) => [entry.kind, entry.start, entry.end]),
    [["text", 0, 3], ["text", 3, 8], ["text", 8, 11], ["br", 11, 12], ["text", 12, 16]]);
  assert.equal(collected.nodes[3].parent, paragraph);
  assert.equal(collected.nodes[3].index, 5);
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

test("stress whitespace keeps the real renderer, DOM offsets, and source carets aligned", () => {
  const source = "  lead  \n\t\n\n-   first  \n    continued  \n  \t2.  second\n\n\t- \nend   \n \t\n\n";
  const h = realComposerHarness(source);
  h.context.renderPromptPreview();
  const map = h.box._aserveEditorMap;
  const expected = "  lead  \n\t\n\n   first  \n    continued  \n  \t  second\n\u200B\n\t \nend   \n \t\n\n\u200B";
  assert.equal(map.text, expected, "blank blocks and list whitespace survive DOM collection");

  for (let offset = 0; offset <= map.text.length; offset++) {
    const point = h.context.promptEditorPoint(map.nodes, offset);
    assert.ok(point, "every rendered caret has a DOM host at " + offset);
    assert.equal(h.context.promptEditorDomOffset(map, point.node, point.offset), offset,
      "DOM point round-trips at rendered offset " + offset);
  }
  assert.equal(map.toSource[0], 0, "the first leading space is editable at source offset zero");
  const nested = map.text.indexOf("  \t  second");
  assert.equal(map.toSource[nested], source.indexOf("  \t2.  second"),
    "a nested list's visible indentation maps before its hidden marker");

  h.prompt.setSelectionRange(map.toSource[0], map.toSource[0]);
  h.context.promptEditorApplyEdit("insertText", " ");
  assert.equal(h.prompt.value, " " + source, "typing a leading space changes only the source prefix");

  const nestedHarness = realComposerHarness(source);
  nestedHarness.context.renderPromptPreview();
  const nestedMap = nestedHarness.box._aserveEditorMap;
  const nestedCaret = nestedMap.toSource[nestedMap.text.indexOf("  \t  second")];
  nestedHarness.prompt.setSelectionRange(nestedCaret, nestedCaret);
  nestedHarness.context.promptEditorApplyEdit("insertText", " ");
  assert.equal(nestedHarness.prompt.value,
    source.replace("  \t2.  second", "   \t2.  second"),
    "typing at a nested list's line start adds source indentation without moving other text");
});

test("hierarchical ordered markers stay display-only in composer caret mapping", () => {
  const source = "1. parent\n   1. child\n      1. grand\n1. sibling\n   1. restarted";
  const h = realComposerHarness(source);
  h.context.renderPromptPreview();
  const markers = [];
  const collectMarkers = (node) => {
    if (node.className === "bullet") markers.push(node.childNodes.map((child) => child.nodeValue || "").join(""));
    for (const child of node.childNodes || []) collectMarkers(child);
  };
  for (const node of h.box.childNodes) collectMarkers(node);
  assert.deepEqual(markers, ["1.", "a.", "i.", "2.", "a."]);
  assert.equal(h.prompt.value, source, "rendered labels never rewrite the hidden textarea source");

  const map = h.box._aserveEditorMap;
  for (const word of ["parent", "child", "grand", "sibling", "restarted"]) {
    const renderedOffset = map.text.indexOf(word);
    assert.ok(renderedOffset >= 0, word + " remains visible");
    assert.equal(map.toSource[renderedOffset], source.indexOf(word), word + " maps to its source text");
    const point = h.context.promptEditorPoint(map.nodes, renderedOffset);
    assert.ok(point, word + " has a DOM caret host");
    assert.equal(h.context.promptEditorDomOffset(map, point.node, point.offset), renderedOffset,
      word + " DOM caret round-trips");
  }
});

test("thumbnails are atomic rendered objects with distinct source caret edges", () => {
  const h = editorHarness();
  const marker = "[[image:shot.png]]";
  const source = "a" + marker + "b";
  const thumb = {
    nodeType: 1, tagName: "SPAN", className: "prompt-thumb", childNodes: [],
    matches(selector) {
      return selector.split(",").map((part) => part.trim()).includes(".prompt-thumb");
    },
  };
  const before = { nodeType: 3, nodeValue: "a", childNodes: [] };
  const after = { nodeType: 3, nodeValue: "b", childNodes: [] };
  const paragraph = { nodeType: 1, tagName: "DIV", className: "p", childNodes: [before, thumb, after], matches() { return false; } };
  const root = { nodeType: 1, tagName: "DIV", className: "md", childNodes: [paragraph], matches() { return false; } };
  before.parentNode = thumb.parentNode = after.parentNode = paragraph;
  paragraph.parentNode = root;

  const collected = h.context.promptEditorCollectText(root);
  assert.equal(collected.text, "a\uFFFCb");
  assert.deepEqual(Array.from(collected.nodes, (entry) => entry.kind), ["text", "thumb", "text"]);
  const aligned = h.context.promptEditorAlign(source, collected.text);
  assert.equal(aligned.toSource[1], 1, "the object start is before the source marker");
  assert.equal(aligned.toSource[2], 1 + marker.length, "the object end is after the source marker");
  const map = { root, nodes: collected.nodes, widgets: collected.widgets, text: collected.text, ...aligned };
  h.box._aserveEditorMap = map;
  h.prompt.value = source;
  h.context.renderPromptPreview = () => {};

  assert.equal(h.context.promptEditorDomOffset(map, paragraph, 1), 1, "parent caret before the thumbnail");
  assert.equal(h.context.promptEditorDomOffset(map, paragraph, 2), 2, "parent caret after the thumbnail");
  for (let offset = 0; offset <= map.text.length; offset++) {
    const point = h.context.promptEditorPoint(map.nodes, offset);
    assert.equal(h.context.promptEditorDomOffset(map, point.node, point.offset), offset,
      "atomic DOM point round-trips at rendered offset " + offset);
  }

  h.prompt.setSelectionRange(1, 1);
  let event = pressEditorKey(h, "ArrowRight");
  assert.equal(event.handled, true);
  assert.equal(event.prevented, true);
  assert.deepEqual([h.prompt.selectionStart, h.prompt.selectionEnd], [1 + marker.length, 1 + marker.length],
    "Right crosses the whole thumbnail and source marker");
  event = pressEditorKey(h, "ArrowLeft");
  assert.equal(event.handled, true);
  assert.deepEqual([h.prompt.selectionStart, h.prompt.selectionEnd], [1, 1],
    "Left crosses back without entering the source marker");
});

test("horizontal arrows cross ordered-list boundaries without entering generated markers", () => {
  const source = "1. one\n2. two";
  const h = navigationHarness(source);
  const map = h.box._aserveEditorMap;
  const two = source.indexOf("two"), newline = source.indexOf("\n");
  const twoLineStart = map.text.lastIndexOf("\n", map.text.indexOf("two") - 1) + 1;
  const twoBoundary = map.toSource[twoLineStart];
  h.prompt.setSelectionRange(twoBoundary, twoBoundary);
  let event = pressEditorKey(h, "ArrowLeft");
  assert.equal(event.handled, true);
  assert.equal(h.prompt.selectionStart, newline, "Left lands at the preceding visible line end");
  event = pressEditorKey(h, "ArrowRight");
  assert.equal(event.handled, true);
  assert.equal(h.prompt.selectionStart, twoBoundary, "Right skips the hidden ordered marker");

  const start = source.indexOf("one") + 1, end = two + 1;
  for (const [key, expected] of [["ArrowLeft", start], ["ArrowUp", start], ["ArrowRight", end], ["ArrowDown", end]]) {
    h.prompt.setSelectionRange(start, end);
    event = pressEditorKey(h, key);
    assert.equal(event.handled, true);
    assert.deepEqual([h.prompt.selectionStart, h.prompt.selectionEnd], [expected, expected],
      key + " collapses a non-collapsed selection without an extra movement");
  }

  h.prompt.setSelectionRange(two, two);
  for (const options of [{ shiftKey: true }, { isComposing: true }, { keyCode: 229 }, { altKey: true }, { ctrlKey: true }]) {
    event = pressEditorKey(h, "ArrowLeft", options);
    assert.equal(event.handled, false, "native or IME handling remains untouched");
    assert.equal(event.prevented, false);
    assert.equal(h.prompt.selectionStart, two);
  }
});

test("Home End and Cmd arrows use rendered line and document boundaries", () => {
  const source = "1. alpha\n   1. beta\nplain line";
  const h = navigationHarness(source);
  const map = h.box._aserveEditorMap;
  const beta = source.indexOf("beta"), betaCaret = beta + 2;
  const betaRendered = map.toRendered[betaCaret];
  const lineStart = map.text.lastIndexOf("\n", betaRendered - 1) + 1;
  const expectedHome = map.toSource[lineStart];

  for (const [key, options] of [["Home", {}], ["ArrowLeft", { metaKey: true }]]) {
    h.prompt.setSelectionRange(betaCaret, betaCaret);
    const event = pressEditorKey(h, key, options);
    assert.equal(event.handled, true);
    assert.equal(h.prompt.selectionStart, expectedHome, key + " reaches the rendered list-line start");
  }
  for (const [key, options] of [["End", {}], ["ArrowRight", { metaKey: true }]]) {
    h.prompt.setSelectionRange(betaCaret, betaCaret);
    const event = pressEditorKey(h, key, options);
    assert.equal(event.handled, true);
    assert.equal(h.prompt.selectionStart, beta + "beta".length, key + " reaches the rendered list-line end");
  }

  const plain = source.indexOf("plain line");
  h.prompt.setSelectionRange(plain + 3, plain + 3);
  pressEditorKey(h, "Home");
  assert.equal(h.prompt.selectionStart, plain);
  pressEditorKey(h, "End");
  assert.equal(h.prompt.selectionStart, source.length);
  h.prompt.setSelectionRange(betaCaret, betaCaret);
  pressEditorKey(h, "ArrowUp", { metaKey: true });
  assert.deepEqual([h.prompt.selectionStart, h.prompt.selectionEnd], [0, 0], "Cmd+Up reaches the document start");
  h.prompt.setSelectionRange(betaCaret, betaCaret);
  pressEditorKey(h, "ArrowDown", { metaKey: true });
  assert.deepEqual([h.prompt.selectionStart, h.prompt.selectionEnd], [source.length, source.length],
    "Cmd+Down reaches the document end");
});

test("vertical arrows preserve rendered columns across list and prose lines", () => {
  const source = "- alphabet\nprose line\n   1. omega\nlast";
  const h = navigationHarness(source);
  const map = h.box._aserveEditorMap;
  const prose = source.indexOf("prose line");
  const alphabetTarget = map.toSource[4];
  h.prompt.setSelectionRange(prose + 4, prose + 4);
  let event = pressEditorKey(h, "ArrowUp");
  assert.equal(event.handled, true);
  assert.equal(h.prompt.selectionStart, alphabetTarget, "Up keeps the rendered column in the list text");
  event = pressEditorKey(h, "ArrowDown");
  assert.equal(event.handled, true);
  assert.equal(h.prompt.selectionStart, prose + 4, "Down returns to the same prose column");

  const omegaLineStart = map.text.indexOf("\n", map.text.indexOf("prose line")) + 1;
  const omegaTarget = map.toSource[omegaLineStart + 4];
  event = pressEditorKey(h, "ArrowDown");
  assert.equal(event.handled, true);
  assert.equal(h.prompt.selectionStart, omegaTarget, "Down keeps the rendered column in the nested list");
  assert.ok(h.prompt.selectionStart >= source.indexOf("omega"), "the target skips hidden ordered syntax");
  event = pressEditorKey(h, "ArrowDown");
  assert.equal(event.handled, true);
  assert.equal(h.prompt.selectionStart, source.length, "a shorter final line clamps to its rendered end");
  event = pressEditorKey(h, "ArrowUp");
  assert.equal(event.handled, true);
  assert.equal(h.prompt.selectionStart, omegaTarget, "Up preserves the column back into the list line");
});

test("rendered keydown keeps IME command and fence handling ahead of navigation", () => {
  const from = script.indexOf('editBox.addEventListener("keydown"');
  const to = script.indexOf('editBox.addEventListener("paste"', from);
  assert.ok(from >= 0 && to > from, "missing rendered editor keydown handler");
  const handler = script.slice(from, to);
  const ime = handler.indexOf("promptComposing");
  const command = handler.indexOf("commandKeydown(event)");
  const fence = handler.indexOf("promptEditorEnterCodeBlockAbove()");
  const navigate = handler.indexOf("promptEditorNavigate(event)");
  assert.ok(ime >= 0 && ime < command, "IME handling stays first");
  assert.ok(command < fence, "the command menu keeps arrow priority");
  assert.ok(fence < navigate, "the fenced-code ArrowUp special case keeps priority");
  assert.ok(navigate >= 0, "rendered navigation is wired into keydown");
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

test("proxy history uses the captured assets for same-name upload markers", async () => {
  const h = bubbleHarness();
  const paths = [];
  h.context.api = async (path) => {
    paths.push(path);
    return { ok: true, blob: async () => "captured-" + paths.length };
  };
  h.context.URL.createObjectURL = (data) => "blob:" + data;
  const source = {
    content: "Review [[image:shot.png]] then [[image:shot.png]]",
    proxy_input_images: [
      { name: "shot.png", asset: "attachments/capture/0.png" },
      { name: "shot.png", asset: "attachments/capture/1.png" },
    ],
  };
  const bubble = h.document.createElement("div");
  bubble.appendChild(h.document.createTextNode(source.content));
  h.context.applyUserBubbleImages(bubble, h.context.userBubbleImageRefs(source, null), "s");
  await new Promise(setImmediate);
  assert.deepEqual(paths, [
    "/sessions/s/file?path=attachments%2Fcapture%2F0.png&asset=true",
    "/sessions/s/file?path=attachments%2Fcapture%2F1.png&asset=true",
  ]);
  assert.deepEqual(bubble.childNodes.filter((node) => node.className === "user-thumb")
    .map((node) => node.childNodes[0].alt), ["shot.png", "shot.png"]);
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
