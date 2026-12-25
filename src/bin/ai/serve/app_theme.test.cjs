// Run with: node --test src/bin/ai/serve/app_theme.test.cjs
// Theme contract of the embedded client: three palettes (dark, light, warm)
// driven by a stored preference that may also be "auto", a header button that
// cycles the palettes, a picker in the settings panel, and a choice that
// survives a reload. Desktop light uses white surfaces, one green accent and
// purple side-note borders; warm keeps its eye-care surface scale.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { createHash } = require("node:crypto");
const vm = require("node:vm");
const { test } = require("node:test");

const html = fs.readFileSync(path.join(__dirname, "app.html"), "utf8");
const style = html.match(/<style>([\s\S]*?)<\/style>/)[1];
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

// The token blocks are the only place a literal palette value may appear.
function styleWithoutTokens() {
  return style.replace(/:root(?:\[[^\]]*\])?\s*\{[^}]*\}/g, "");
}

function tokenBlock(selector, source = style) {
  const at = source.indexOf(selector);
  assert.ok(at >= 0, "missing token block: " + selector);
  const open = source.indexOf("{", at);
  const close = source.indexOf("}", open);
  return source.slice(open + 1, close);
}

const PALETTES = {
  dark: ":root {",
  light: ':root[data-theme="light"] {',
  warm: ':root[data-theme="warm"] {',
};
const TOKENS = ["--bg", "--panel", "--line", "--fg", "--dim", "--acc", "--surface", "--code-bg"];

function tokenValue(block, name) {
  const m = block.match(new RegExp(name + ":([^;]+);"));
  return m ? m[1].trim() : null;
}

// WCAG relative luminance, for the contrast and the glare checks.
function relativeLuminance(hex) {
  const m = String(hex).match(/^#([0-9a-f]{6})$/i);
  if (!m) return null;
  const n = parseInt(m[1], 16);
  const [r, g, b] = [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((v) => {
    const c = v / 255;
    return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrast(a, b) {
  const la = relativeLuminance(a);
  const lb = relativeLuminance(b);
  if (la === null || lb === null) return null;
  const hi = Math.max(la, lb);
  const lo = Math.min(la, lb);
  return (hi + 0.05) / (lo + 0.05);
}

test("three palettes sit side by side and each overrides the surfaces", () => {
  for (const [name, selector] of Object.entries(PALETTES)) {
    const block = tokenBlock(selector);
    for (const t of TOKENS) {
      assert.ok(block.includes(t), name + " palette is missing " + t);
      assert.ok(tokenValue(block, t), name + " palette has no value for " + t);
    }
  }
  const dark = tokenBlock(PALETTES.dark);
  for (const [name, selector] of Object.entries(PALETTES)) {
    if (name === "dark") continue;
    const block = tokenBlock(selector);
    for (const t of TOKENS) {
      assert.notEqual(tokenValue(block, t), tokenValue(dark, t), t + " is identical in dark and " + name);
    }
  }
});

test("the light palettes stay below paper white so the screen does not glare", () => {
  for (const name of ["light", "warm"]) {
    const block = tokenBlock(PALETTES[name]);
    const bg = relativeLuminance(tokenValue(block, "--bg"));
    const panel = relativeLuminance(tokenValue(block, "--panel"));
    assert.ok(bg !== null && panel !== null, name + " palette has an unparsable surface colour");
    // Light enough to read as a light theme, dark enough not to be a lamp.
    assert.ok(bg >= 0.6 && bg <= 0.9, name + " background luminance " + bg.toFixed(3) + " is out of range");
    // The light panels were deliberately brightened so the grey no longer
    // reads yellow; they still stop short of paper white (1.0).
    assert.ok(panel <= 0.95, name + " panel luminance " + panel.toFixed(3) + " is too bright");
    // The card still reads as a raised surface.
    assert.ok(panel > bg, name + " panel is not lighter than its background");
  }
  // The old near-white surfaces must be gone from the whole stylesheet.
  assert.ok(!style.includes("#fbfcfd"), "the near-white panel colour is still in the stylesheet");
});

test("text stays readable in every palette", () => {
  for (const [name, selector] of Object.entries(PALETTES)) {
    const block = tokenBlock(selector);
    const bg = tokenValue(block, "--bg");
    const body = contrast(tokenValue(block, "--fg"), bg);
    const dim = contrast(tokenValue(block, "--dim"), bg);
    const acc = contrast(tokenValue(block, "--acc"), bg);
    assert.ok(body >= 7, name + " body text contrast " + body.toFixed(2) + " is too low");
    assert.ok(dim >= 4.5, name + " secondary text contrast " + dim.toFixed(2) + " is too low");
    assert.ok(acc >= 3, name + " accent contrast " + acc.toFixed(2) + " is too low");
  }
});

test("no palette literal survives outside the token blocks", () => {
  const rest = styleWithoutTokens();
  for (const selector of Object.values(PALETTES)) {
    const block = tokenBlock(selector);
    for (const m of block.matchAll(/(--[a-z0-9-]+):(#[0-9a-f]{3,8});/gi)) {
      assert.ok(!rest.includes(m[2]), "palette literal " + m[2] + " left in the stylesheet");
    }
  }
});

function desktopMediaQueries() {
  const blocks = [];
  for (const match of style.matchAll(/@media \(min-width:701px\)[^{]*\{/g)) {
    const open = match.index + match[0].length;
    let depth = 1, end = open;
    while (end < style.length && depth) {
      if (style[end] === "{") depth++;
      if (style[end] === "}") depth--;
      end++;
    }
    assert.equal(depth, 0, "unclosed desktop media query");
    blocks.push({ css: style.slice(match.index, end), body: style.slice(open, end - 1) });
  }
  return blocks;
}

function tokenValues(block) {
  return Object.fromEntries([...block.matchAll(/(--[a-z0-9-]+):([^;]+);/g)]
    .map((match) => [match[1], match[2].trim()]));
}

function ruleValues(source, selector) {
  const values = {};
  for (const match of source.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    const header = match[1].replace(/\/\*[\s\S]*?\*\//g, "").trim();
    const selectors = [];
    let start = 0, depth = 0, quote = "";
    for (let i = 0; i < header.length; i++) {
      const char = header[i];
      if (quote) { if (char === quote && header[i - 1] !== "\\") quote = ""; }
      else if (char === "'" || char === '"') quote = char;
      else if (char === "(" || char === "[") depth++;
      else if (char === ")" || char === "]") depth--;
      else if (char === "," && depth === 0) { selectors.push(header.slice(start, i).trim()); start = i + 1; }
    }
    selectors.push(header.slice(start).trim());
    if (!selectors.includes(selector)) continue;
    for (const entry of match[2].split(";")) {
      const colon = entry.indexOf(":");
      if (colon >= 0) values[entry.slice(0, colon).trim()] = entry.slice(colon + 1).trim();
    }
  }
  return values;
}

test("RUNNING labels meet 4.5:1 after compositing every theme and selected row", (t) => {
  const shared = style.slice(0, style.indexOf("@media (min-width:701px)"));
  const desktop = desktopMediaQueries().map((block) => block.body).join("\n");
  function color(value, palette) {
    const token = /^var\((--[\w-]+)\)$/.exec(value)?.[1];
    if (token) return color(palette[token], palette);
    if (value === undefined || value === "transparent") return [0, 0, 0, 0];
    const hex = /^#([0-9a-f]{6})$/i.exec(value);
    if (hex) return [...hex[1].match(/../g).map((channel) => parseInt(channel, 16)), 1];
    const rgba = /^rgba\((\d+),(\d+),(\d+),([\d.]+)\)$/.exec(value);
    assert.ok(rgba, "unsupported contrast color: " + value);
    return rgba.slice(1).map(Number);
  }
  function composite(front, back) {
    const alpha = front[3] + back[3] * (1 - front[3]);
    return [...front.slice(0, 3).map((channel, index) =>
      (channel * front[3] + back[index] * back[3] * (1 - front[3])) / alpha), alpha];
  }
  function luminance(rgb) {
    const linear = rgb.slice(0, 3).map((channel) => {
      const value = channel / 255;
      return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
    });
    return linear[0] * 0.2126 + linear[1] * 0.7152 + linear[2] * 0.0722;
  }
  const hex = (rgb) => "#" + rgb.slice(0, 3).map((channel) => Math.round(channel).toString(16).padStart(2, "0")).join("");
  const rows = [];
  for (const layout of ["phone", "desktop"]) for (const [theme, root] of Object.entries(PALETTES)) {
    const overrides = layout === "desktop" ? desktop : "";
    const rootSelector = root.replace(/\s*\{$/, "");
    const palette = { ...tokenValues(tokenBlock(PALETTES.dark, shared)), ...tokenValues(tokenBlock(root, shared)),
      ...ruleValues(overrides, ":root"), ...ruleValues(overrides, rootSelector) };
    const values = (selector) => ({ ...ruleValues(shared, selector), ...ruleValues(shared, rootSelector + " " + selector),
      ...ruleValues(overrides, selector), ...ruleValues(overrides, rootSelector + " " + selector) });
    const page = color(palette["--bg"], palette);
    const panel = composite(color(values("#sessions").background, palette), page);
    const badge = values("#sessions li .session-running-badge");
    for (const selected of [false, true]) {
      const row = { ...values("#sessions li"), ...values("#sessions li.session-running"),
        ...(selected ? values("#sessions li.cur") : {}) };
      const rowBackground = composite(color(row.background, palette), panel);
      const background = composite(color(badge.background, palette), rowBackground);
      const foreground = composite(color(badge.color, palette), background);
      const high = Math.max(luminance(foreground), luminance(background));
      const low = Math.min(luminance(foreground), luminance(background));
      rows.push({ layout, theme, selected, foreground: hex(foreground), background: hex(background), ratio: (high + 0.05) / (low + 0.05) });
      assert.equal(badge["font-size"], "11px", "the badge keeps its normal-text size");
    }
  }
  assert.equal(rows.length, 12);
  t.diagnostic(rows.map((row) => [row.layout, row.theme, row.selected ? "selected+running" : "running",
    row.foreground, row.background, row.ratio.toFixed(2) + ":1"].join(" | ")).join("\n"));
  for (const row of rows) assert.ok(row.ratio >= 4.5,
    row.layout + " " + row.theme + " selected=" + row.selected + " RUNNING contrast " + row.ratio.toFixed(2) + " is below 4.5:1");
});

test("mobile user timestamps meet 4.5:1 and stay softer than body text on the shared card surface", () => {
  const media = "@media (max-width:700px) {";
  const start = style.indexOf(media);
  assert.ok(start >= 0, "missing phone media query");
  const open = start + media.length;
  let depth = 1, end = open;
  while (end < style.length && depth) {
    if (style[end] === "{") depth++;
    if (style[end] === "}") depth--;
    end++;
  }
  assert.equal(depth, 0, "unclosed phone media query");
  const phone = style.slice(open, end - 1);
  const shared = style.slice(0, style.indexOf("@media (min-width:701px)"));
  const bubble = ruleValues(phone, ".msg.user");
  assert.equal(bubble.background, "var(--surface-2)");
  assert.equal(bubble.color, "var(--fg)");
  assert.equal(bubble.border, "1px solid var(--line)");
  assert.equal(bubble["border-left"], "3px solid var(--acc)");
  assert.doesNotMatch(style, /--on-user-dim/, "dark-bubble timestamp token is removed with the dark card");
  assert.equal(ruleValues(shared, ".message-time").color, "var(--dim)",
    "user timestamps inherit the shared secondary color");
  assert.deepEqual(ruleValues(phone, ".message-time"), { "font-size": "12px", "scroll-margin-block": "8px" });
  for (const theme of ["dark", "warm", "light"]) {
    const palette = tokenValues(tokenBlock(PALETTES[theme], shared));
    const ratio = contrast(palette["--dim"], palette["--surface-2"]);
    const bodyRatio = contrast(palette["--fg"], palette["--surface-2"]);
    assert.ok(ratio >= 4.5, theme + " user timestamp contrast " + ratio.toFixed(2) + " is too low");
    assert.ok(ratio <= bodyRatio * 0.9, theme + " timestamp contrast must stay softer than body text");
  }
});

test("phone user bubbles use native card tokens so markdown children stay legible in every theme", (t) => {
  // Minimal cascade evaluator for static (non-hover) phone rules at width 390px:
  // honours media preludes, selector specificity, source order, custom-property
  // inheritance, var() substitution and rgba compositing over the bubble fill.
  const clean = style.replace(/\/\*[\s\S]*?\*\//g, "");
  const rules = [];
  function scanBlock(source, mediaStack) {
    let i = 0;
    while (i < source.length) {
      const open = source.indexOf("{", i);
      if (open < 0) break;
      const header = source.slice(i, open).trim();
      let depth = 1, close = open + 1, quote = "";
      while (close < source.length && depth) {
        const ch = source[close];
        if (quote) {
          if (ch === quote && source[close - 1] !== "\\") quote = "";
        } else if (ch === "'" || ch === '"') {
          quote = ch;
        } else if (ch === "{") {
          depth++;
        } else if (ch === "}") depth--;
        close++;
      }
      const body = source.slice(open + 1, close - 1);
      if (header.startsWith("@media")) {
        scanBlock(body, [...mediaStack, header]);
      } else if (!header.startsWith("@")) {
        const order = rules.length;
        const declarations = [];
        for (const part of body.split(";")) {
          const colon = part.indexOf(":");
          if (colon >= 0) declarations.push([part.slice(0, colon).trim(), part.slice(colon + 1).trim()]);
        }
        const selectors = [];
        let start = 0, d = 0, quote = "";
        for (let k = 0; k < header.length; k++) {
          const ch = header[k];
          if (quote) { if (ch === quote && header[k - 1] !== "\\") quote = ""; }
          else if (ch === "'" || ch === '"') quote = ch;
          else if (ch === "(" || ch === "[") d++;
          else if (ch === ")" || ch === "]") d--;
          else if (ch === "," && d === 0) { selectors.push(header.slice(start, k).trim()); start = k + 1; }
        }
        selectors.push(header.slice(start).trim());
        rules.push({ selectors: selectors.map(parseSelector).filter(Boolean), declarations,
          phone: mediaStack.every((m) => m === "@media (max-width:700px)"), order });
      }
      i = close;
    }
  }
  scanBlock(clean, []);

  function parseSelector(selector) {
    if (selector.includes("::")) return null;
    const compounds = [], combinators = [];
    let cur = "", depth = 0, quote = "", pendingComb = null;
    const flush = () => {
      if (!cur.trim()) return;
      if (compounds.length) combinators.push(pendingComb || " ");
      compounds.push(parseCompound(cur.trim()));
      cur = ""; pendingComb = null;
    };
    for (let i = 0; i < selector.length; i++) {
      const ch = selector[i];
      if (quote) { cur += ch; if (ch === quote && selector[i - 1] !== "\\") quote = ""; continue; }
      if (ch === "'" || ch === '"') { quote = ch; cur += ch; continue; }
      if (ch === "(" || ch === "[") { depth++; cur += ch; continue; }
      if (ch === ")" || ch === "]") { depth--; cur += ch; continue; }
      if (depth === 0 && (ch === " " || ch === ">")) {
        flush();
        if (ch === ">") pendingComb = ">";
        continue;
      }
      cur += ch;
    }
    flush();
    if (!compounds.length || compounds.some((c) => c.bad)) return null;
    const spec = compounds.reduce((acc, c) => [acc[0] + c.spec[0], acc[1] + c.spec[1], acc[2] + c.spec[2]], [0, 0, 0]);
    return { compounds, combinators, spec };
  }
  function parseCompound(text) {
    const checks = [];
    const spec = [0, 0, 0];
    let bad = false;
    const re = /(?:([a-zA-Z][\w-]*|\*)|\.([\w-]+)|#([\w-]+)|\[([^\]]+)\]|:([\w-]+)(?:\(([^()]*(?:\([^()]*\)[^()]*)*)\))?)/y;
    let pos = 0;
    while (pos < text.length) {
      re.lastIndex = pos;
      const m = re.exec(text);
      if (!m) { bad = true; break; }
      pos = re.lastIndex;
      const [, tag, cls, id, attr, pseudo, arg] = m;
      if (tag) {
        if (tag !== "*") { checks.push((el) => el.tag === tag.toLowerCase()); spec[2]++; }
      } else if (cls) {
        checks.push((el) => el.classes.has(cls)); spec[1]++;
      } else if (id) {
        checks.push((el) => el.attrs.id === id); spec[0]++;
      } else if (attr !== undefined) {
        spec[1]++;
        const eq = attr.match(/^([\w-]+)\s*(?:=\s*(?:"([^"]*)"|'([^']*)'|([^\s]+)))?$/);
        if (!eq) checks.push(() => false);
        else {
          const [, name, v1, v2, v3] = eq;
          const val = v1 ?? v2 ?? v3;
          checks.push((el) => val === undefined ? Object.hasOwn(el.attrs, name) : el.attrs[name] === val);
        }
      } else if (pseudo === "root") {
        checks.push((el) => el.tag === "html"); spec[1]++;
      } else if (pseudo === "not" && arg) {
        const inner = parseCompound(arg);
        spec[1] += inner.spec[1]; spec[2] += inner.spec[2];
        if (inner.bad || !arg.trim()) checks.push(() => false);
        else checks.push((el) => !inner.checks.every((fn) => fn(el)));
      } else {
        spec[1]++;
        checks.push(() => false);
      }
    }
    return { spec, bad, checks: checks.length ? checks : [() => true] };
  }
  function matchSelector(sel, el) {
    function walk(node, index) {
      if (!node || !sel.compounds[index].checks.every((fn) => fn(node))) return false;
      if (index === 0) return true;
      if (sel.combinators[index - 1] === ">") return walk(node.parent, index - 1);
      for (let anc = node.parent; anc; anc = anc.parent) if (walk(anc, index - 1)) return true;
      return false;
    }
    return walk(el, sel.compounds.length - 1);
  }
  function compareSpec(a, b) { return a[0] - b[0] || a[1] - b[1] || a[2] - b[2]; }
  function resolveVars(value, computed) {
    let out = value;
    for (let pass = 0; pass < 8 && /var\(/.test(out); pass++) {
      out = out.replace(/var\((--[\w-]+)\)/g, (_, name) => computed[name] ?? "");
    }
    return out;
  }
  function computeStyles(root) {
    const cache = new Map();
    function styleOf(node) {
      if (cache.has(node)) return cache.get(node);
      const parent = node.parent ? styleOf(node.parent) : {};
      const out = {};
      for (const [k, v] of Object.entries(parent)) if (k.startsWith("--")) out[k] = v;
      const matched = [];
      for (const rule of rules) {
        if (!rule.phone) continue;
        let best = null;
        for (const sel of rule.selectors) {
          if (matchSelector(sel, node) && (!best || compareSpec(sel.spec, best.spec) > 0)) best = sel;
        }
        if (best) matched.push({ rule, spec: best.spec });
      }
      matched.sort((a, b) => compareSpec(a.spec, b.spec) || a.rule.order - b.rule.order);
      for (const { rule } of matched) {
        for (const [prop, value] of rule.declarations) {
          if (prop === "border") {
            out.border = value;
            if (value === "0" || value === "none") {
              out["border-width"] = "0";
              out["border-left"] = "0";
            }
            else {
              out["border-width"] = value.split(/\s+/)[0];
              const parts = value.split(/\s+/);
              if (parts.includes("solid")) out["border-color"] = parts[parts.length - 1];
              out["border-left"] = value;
            }
          } else if (prop === "border-left") {
            out["border-left"] = value;
            const parts = value.split(/\s+/);
            if (parts.includes("solid")) out["border-left-color"] = parts[parts.length - 1];
          } else {
            out[prop] = value;
          }
        }
      }
      cache.set(node, out);
      return out;
    }
    function parseColor(value, computed, node) {
      value = resolveVars(String(value || "transparent").trim(), computed);
      if (value === "transparent" || value === "none") return [0, 0, 0, 0];
      if (value === "currentColor" || value === "inherit") return colorOf(node);
      const m = /^#([0-9a-f]{6})$/i.exec(value);
      if (m) {
        const n = parseInt(m[1], 16);
        return [(n >> 16) & 255, (n >> 8) & 255, n & 255, 1];
      }
      const rgba = /^rgba\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\)$/.exec(value);
      assert.ok(rgba, "unsupported color value in phone cascade: " + value);
      return rgba.slice(1).map(Number);
    }
    function colorOf(node) {
      const computed = styleOf(node);
      const raw = computed.color;
      if (!raw || raw === "inherit") return node.parent ? colorOf(node.parent) : computed["--fg"];
      return parseColor(raw, computed, node);
    }
    function bgOf(node) {
      const computed = styleOf(node);
      const own = parseColor(computed.background, computed, node);
      if (own[3] === 0) return node.parent ? bgOf(node.parent) : parseColor("var(--bg)", styleOf(root), root);
      if (own[3] === 1 || !node.parent) return own;
      const back = bgOf(node.parent), a = own[3];
      return own.slice(0, 3).map((c, i) => c * a + back[i] * (1 - a));
    }
    function ratio(node) {
      const toHex = (rgb) => "#" + rgb.slice(0, 3).map((c) => Math.round(c).toString(16).padStart(2, "0")).join("");
      return contrast(toHex(colorOf(node)), toHex(bgOf(node)));
    }
    return { styleOf, bgOf, ratio };
  }
  function el(tag, classes = [], attrs = {}, children = []) {
    const node = { tag, classes: new Set(classes), attrs: { ...attrs }, parent: null, children };
    for (const child of children) child.parent = node;
    return node;
  }

  for (const theme of ["dark", "warm", "light"]) {
    const refs = {};
    const root = el("html", [], { "data-theme": theme }, [
      refs.bubble = el("div", ["msg", "user", "md", "rewindable"], { "data-role": "user" }, [
        el("div", ["code-block"], {}, [
          el("div", ["code-block-toolbar"], {}, [
            refs.codeLang = el("span", ["code-lang"]),
            refs.copyButton = el("button", [], { "data-copy-code": "" }),
          ]),
          refs.pre = el("pre", [], { "data-lang": "text" }, [ refs.preCode = el("code") ]),
        ]),
        refs.inlineCode = el("code"),
        el("div", ["li"], {}, [ refs.bullet = el("span", ["bullet"]) ]),
        refs.blockquote = el("blockquote"),
        refs.link = el("a", [], { href: "https://example.com" }),
        refs.mediaCaption = el("span", ["media-caption"]),
        refs.previewNote = el("div", ["code-preview-note"]),
        el("div", ["code-preview", "code-preview-html"], {}, [
          el("div", ["code-preview-toolbar"], {}, [
            refs.pressedPreviewButton = el("button", [], { "aria-pressed": "true" }),
          ]),
        ]),
        refs.thumbChip = el("span", ["user-thumb", "chip"]),
        el("div", ["message-actions"], {}, [ refs.messageTime = el("time", ["message-time"]) ]),
      ]),
    ]);
    const view = computeStyles(root);
    const ratio = (node) => view.ratio(node);
    const label = (name) => "phone " + theme + " user bubble " + name;
    assert.equal(view.styleOf(refs.bubble).background, "var(--surface-2)");
    assert.equal(view.styleOf(refs.bubble).color, "var(--fg)");
    assert.equal(view.styleOf(refs.bubble)["border-left"], "3px solid var(--acc)");
    assert.equal(view.styleOf(refs.inlineCode).background, "var(--code-bg)");
    assert.equal(view.styleOf(refs.pre).background, "var(--code-bg)");
    assert.equal(view.styleOf(refs.preCode).background, "none");
    assert.equal(view.styleOf(refs.codeLang).color, "var(--dim)");
    assert.equal(view.styleOf(refs.blockquote).color, "var(--fg)");
    assert.equal(view.styleOf(refs.link).color, "var(--acc)");
    assert.equal(view.styleOf(refs.messageTime).color, "var(--dim)");
    assert.equal(view.styleOf(refs.pressedPreviewButton).background, "var(--tint)");
    assert.equal(view.styleOf(refs.pressedPreviewButton).color, "var(--fg)");
    assert.equal(view.styleOf(refs.pressedPreviewButton)["border-color"], "var(--acc)");
    for (const key of ["bubble", "inlineCode", "pre", "preCode", "codeLang", "copyButton", "bullet", "blockquote",
      "link", "mediaCaption", "previewNote", "pressedPreviewButton", "thumbChip", "messageTime"]) {
      const value = ratio(refs[key]);
      assert.ok(value >= 4.5, label(key + " contrast " + value.toFixed(2) + ":1"));
    }
    t.diagnostic([label("ratios: body=" + ratio(refs.bubble).toFixed(2)),
      "inline=" + ratio(refs.inlineCode).toFixed(2), "pre=" + ratio(refs.preCode).toFixed(2),
      "lang=" + ratio(refs.codeLang).toFixed(2), "copy=" + ratio(refs.copyButton).toFixed(2),
      "selected=" + ratio(refs.pressedPreviewButton).toFixed(2),
      "link=" + ratio(refs.link).toFixed(2), "time=" + ratio(refs.messageTime).toFixed(2)].join(" "));
  }

  // Side-note bubbles keep their own tint surface and accent-line border even if
  // markdown elements are ever placed inside them.
  for (const theme of ["dark", "warm", "light"]) {
    const sideRefs = {};
    const sideRoot = el("html", [], { "data-theme": theme }, [
      sideRefs.bubble = el("div", ["msg", "user", "side-note", "md"], { "data-role": "user" }, [
        sideRefs.inlineCode = el("code"),
        el("div", ["code-block-toolbar"], {}, [ sideRefs.codeLang = el("span", ["code-lang"]) ]),
        el("div", ["message-actions"], {}, [ sideRefs.messageTime = el("time", ["message-time"]) ]),
      ]),
    ]);
    const sideView = computeStyles(sideRoot);
    // Light theme's `:root[data-theme="light"] .msg.user` (0,4,0) already sets
    // --surface-2 on side-note backgrounds; dark/warm keep side-note --tint-2.
    assert.equal(sideView.styleOf(sideRefs.bubble).background, theme === "light" ? "var(--surface-2)" : "var(--tint-2)");
    assert.equal(sideView.styleOf(sideRefs.bubble)["border-left"], "1px solid var(--acc-line-soft)");
    assert.equal(sideView.styleOf(sideRefs.inlineCode).background, "var(--code-bg)");
    const metadataColor = theme === "warm" ? "var(--acc-soft)" : "var(--dim)";
    assert.equal(sideView.styleOf(sideRefs.codeLang).color, metadataColor);
    assert.equal(sideView.styleOf(sideRefs.messageTime).color, metadataColor);
    const bodyRatio = sideView.ratio(sideRefs.bubble);
    for (const key of ["inlineCode", "codeLang", "messageTime"]) {
      const value = sideView.ratio(sideRefs[key]);
      assert.ok(value >= 4.5, "phone " + theme + " side-note " + key + " contrast " + value.toFixed(2) + ":1");
      if (key !== "inlineCode") {
        assert.ok(value < bodyRatio, "phone " + theme + " side-note " + key + " must stay softer than body text");
      }
    }
  }
});

test("desktop Markdown answers inherit panel backgrounds and retain stronger borders in all three themes", () => {
  const desktop = desktopMediaQueries().map((block) => block.body).join("\n");
  const selector = ".msg.asst.md:not(.pending):not(.err):not(.git-output)";
  const body = ruleValues(desktop, selector);
  assert.equal(body.background, undefined);
  assert.equal(body.border, "2px solid var(--control-border)");
  const expected = {
    dark: { page: "#1b1b1b", surface: "#2e2e2e", answer: "#242424", border: "#858585" },
    light: { page: "#f1f1f1", surface: "#e5e5e5", answer: "#f3f3f3", border: "#737373" },
    warm: { page: "#e9e8e7", surface: "#e0dfde", answer: "#efeeed", border: "#6f6a5b" },
  };
  for (const [name, root] of Object.entries(PALETTES)) {
    const palette = { ...tokenValues(tokenBlock(PALETTES.dark)),
      ...tokenValues(tokenBlock(root)), ...tokenValues(tokenBlock(PALETTES.dark, desktop)),
      ...tokenValues(tokenBlock(root, desktop)) };
    // The helper reads exact selectors; resolve the unchanged assistant base
    // background and verify that no answer-specific theme overrides remain.
    const themed = name === "dark" ? {} : ruleValues(desktop, root.replace(/\s*\{$/, "") + " " + selector);
    assert.deepEqual(themed, name === "light" ? { border: "1px solid var(--card-edge)" } : {});
    const background = ruleValues(style, ".msg.asst").background;
    assert.equal(background, "var(--panel)");
    const token = /^var\((--[\w-]+)\)$/.exec(background)?.[1];
    assert.ok(token, name + " answer uses a theme token");
    assert.deepEqual({ page: palette["--bg"], surface: palette["--surface"],
      answer: palette[token], border: palette["--control-border"] }, expected[name]);
    assert.equal(palette[token], palette["--panel"], name + " answer keeps its original background");
    assert.ok(contrast(palette["--control-border"], palette[token]) >= 3,
      name + " answer boundary contrast is at least 3:1");
  }
});

function brightnessColor(hex, factor) {
  return "#" + hex.slice(1).match(/../g).map((channel) => Math.round(parseInt(channel, 16) * factor)
    .toString(16).padStart(2, "0")).join("");
}

test("desktop palette overrides use low-saturation surfaces and preserve action accents", () => {
  const expected = {
    "dark": {
      "--bg": "#1b1b1b",
      "--card-edge": "rgba(231,231,231,.12)",
      "--card-shadow": "0 2px 8px rgba(0,0,0,.12)",
      "--code-bg": "#1f1f1f",
      "--code-toolbar": "#292929",
      "--control-border": "#858585",
      "--dim": "#c4c4c4",
      "--edge": "rgba(231,231,231,.20)",
      "--fg": "#e9e9e9",
      "--fg-bold": "#ffffff",
      "--field": "#292929",
      "--fw-bold": "800",
      "--glass": "rgba(36,36,36,.95)",
      "--glass-strong": "rgba(36,36,36,.98)",
      "--line": "#3e3e3e",
      "--line-2": "#5c5c5c",
      "--media-bg": "#161616",
      "--panel": "#242424",
      "--surface": "#2e2e2e",
      "--surface-2": "#292929",
      "--surface-hover": "#383838",
      "--tint": "rgba(231,231,231,.08)",
      "--tint-2": "rgba(231,231,231,.05)",
      "--tint-3": "rgba(231,231,231,.10)",
      "--tint-4": "rgba(231,231,231,.11)"
    },
    "light": {
      "--bg": "#f1f1f1",
      "--panel": "#f3f3f3",
      "--line": "#9a9a9a",
      "--fg": "#242424",
      "--dim": "#3e3e3e",
      "--surface": "#e5e5e5",
      "--surface-hover": "#d9d9d9",
      "--surface-2": "#efefef",
      "--line-2": "#858585",
      "--control-border": "#737373",
      "--danger-text": "#9f3029",
      "--fw-meta": "450",
      "--field": "#f3f3f3",
      "--code-bg": "#e8e8e8",
      "--media-bg": "#e0e0e0",
      "--code-toolbar": "#efefef",
      "--glass": "rgba(243,243,243,.95)",
      "--glass-strong": "rgba(243,243,243,.98)",
      "--tint": "rgba(46,46,46,.06)",
      "--tint-2": "rgba(46,46,46,.04)",
      "--tint-3": "rgba(46,46,46,.14)",
      "--tint-4": "rgba(46,46,46,.13)",
      "--edge": "rgba(46,46,46,.18)",
      "--shadow-sm": "0 2px 8px rgba(46,46,46,.05)",
      "--shadow-panel": "0 8px 28px rgba(46,46,46,.10)",
      "--card-edge": "rgba(46,46,46,.12)",
      "--card-shadow": "0 2px 4px rgba(46,46,46,.03), 0 10px 28px rgba(46,46,46,.05)"
},
    "warm": {
      "--bg": "#e9e8e7",
      "--card-edge": "rgba(72,66,52,.12)",
      "--card-shadow": "0 2px 8px rgba(64,60,46,.06)",
      "--code-bg": "#e2e1e0",
      "--code-toolbar": "#e7e6e5",
      "--control-border": "#6f6a5b",
      "--dim": "#5b5d51",
      "--edge": "rgba(52,54,45,.18)",
      "--fg": "#34362b",
      "--field": "#e7e6e5",
      "--glass": "rgba(239,238,237,.95)",
      "--glass-strong": "rgba(239,238,237,.98)",
      "--line": "#d9d2c2",
      "--line-2": "#c8c0ae",
      "--media-bg": "#dbdad9",
      "--panel": "#efeeed",
      "--shadow-panel": "0 8px 28px rgba(64,60,46,.10)",
      "--shadow-sm": "0 2px 8px rgba(64,60,46,.05)",
      "--surface": "#e0dfde",
      "--surface-2": "#e7e6e5",
      "--surface-hover": "#d7d6d5",
      "--tint": "rgba(53,105,93,.10)",
      "--tint-2": "rgba(53,105,93,.06)",
      "--tint-3": "rgba(53,105,93,.13)",
      "--tint-4": "rgba(53,105,93,.18)"
    }
  };
  const desktop = desktopMediaQueries()[0].body;
  for (const [name, selector] of Object.entries(PALETTES)) {
    const shared = tokenValues(tokenBlock(selector));
    const overrides = tokenValues(tokenBlock(selector, desktop));
    assert.deepEqual(overrides, expected[name], name + " desktop palette changed");
    const effective = { ...shared, ...overrides };
    for (const token of ["--acc", "--acc-soft", "--acc-soft-2", "--acc-line", "--acc-line-soft",
      "--acc-solid", "--acc-focus", "--on-acc", "--ok", "--err", "--mark", "--focus-ring", "--glow"]) {
      assert.equal(effective[token], shared[token], name + " changed the accent token " + token);
    }
  }
});

test("light surfaces keep their page, panel and readable field hierarchy at every width", () => {
  const shared = style.slice(0, style.indexOf("@media (min-width:701px)"));
  const expected = {
    "--bg": "#f2f0ee", "--panel": "#faf9f7", "--line": "#e3dfdb",
    "--surface": "#f1eeeb", "--surface-2": "#eae6e2",
    "--field": "#fdfdfc", "--code-bg": "#f0ece8",
    "--code-toolbar": "#f5f2ef", "--glass": "rgba(250,249,247,.95)",
    "--glass-strong": "rgba(250,249,247,.98)",
    "--composer-a": "#faf9f7", "--composer-b": "#f2f0ee"
  };
  const base = tokenValues(tokenBlock(PALETTES.light));
  const desktop = { ...base, ...tokenValues(tokenBlock(PALETTES.light, desktopMediaQueries()[0].body)) };
  for (const [name, palette] of [["shared", base], ["desktop", desktop]]) {
    const scale = name === "shared" ? { ...expected, "--surface-hover": "#eae6e2", "--media-bg": "#eae6e2" }
      : { ...expected, "--bg": "#f1f1f1", "--panel": "#f3f3f3", "--line": "#9a9a9a",
        "--surface": "#e5e5e5", "--surface-2": "#efefef", "--field": "#f3f3f3",
        "--code-bg": "#e8e8e8", "--code-toolbar": "#efefef", "--glass": "rgba(243,243,243,.95)",
        "--glass-strong": "rgba(243,243,243,.98)", "--surface-hover": "#d9d9d9", "--media-bg": "#e0e0e0" };
    for (const [token, value] of Object.entries(scale)) {
      assert.equal(palette[token], value, name + " light " + token);
    }
    if (name === "desktop") {
      assert.equal(palette["--field"], palette["--panel"], "white fields and panels share the reading surface");
      assert.equal(palette["--surface-2"], "#efefef", "user cards restore the baseline neutral fill");
      const channels = palette["--surface-2"].slice(1).match(/../g).map((channel) => parseInt(channel, 16));
      const spread = Math.max(...channels) - Math.min(...channels);
      assert.equal(spread, 0, "user fill has no independent tint");
      assert.ok(contrast(palette["--fg"], palette["--surface-2"]) >= 4.5, "user text remains readable");
    } else {
      assert.ok(relativeLuminance(palette["--field"]) > relativeLuminance(palette["--panel"]));
      assert.ok(relativeLuminance(palette["--bg"]) > relativeLuminance(palette["--surface-2"]));
    }
    assert.ok(relativeLuminance(palette["--panel"]) > relativeLuminance(palette["--bg"]), name + " page/panel hierarchy");
    for (const surface of ["--bg", "--panel", "--surface", "--surface-hover", "--surface-2", "--field", "--code-bg", "--code-toolbar", "--media-bg"]) {
      for (const text of ["--fg", "--dim"]) {
        assert.ok(contrast(palette[text], palette[surface]) >= 4.5, name + " " + text + " on " + surface);
      }
    }
  }
  assert.deepEqual(ruleValues(shared, ':root[data-theme="light"] .msg.user'), {
    background: "var(--surface-2)", color: "var(--fg)"
  });
  assert.deepEqual(ruleValues(shared, ':root[data-theme="light"] #prompt'), {
    background: "var(--field)"
  });
});

test("light keeps the composer footer below the prompt like dark and eye-care", () => {
  const shared = style.slice(0, style.indexOf("@media (min-width:701px)"));
  assert.equal(ruleValues(shared, "#ovrwrap").order, "1", "the footer follows the composer in the shared shell");
  assert.equal(ruleValues(shared, ':root[data-theme="light"] #ovrwrap').order, undefined,
    "light must not move the model controls above the composer");
});

test("desktop light surfaces have low saturation and a distinct canvas from eye-care", () => {
  const desktop = desktopMediaQueries()[0].body;
  const light = { ...tokenValues(tokenBlock(PALETTES.light)), ...tokenValues(tokenBlock(PALETTES.light, desktop)) };
  const warm = { ...tokenValues(tokenBlock(PALETTES.warm)), ...tokenValues(tokenBlock(PALETTES.warm, desktop)) };
  for (const token of ["--bg", "--panel", "--surface", "--surface-hover", "--surface-2", "--field",
    "--code-bg", "--code-toolbar", "--media-bg", "--glass", "--glass-strong", "--line", "--line-2",
    "--tint", "--tint-2", "--tint-3", "--tint-4"]) {
    const color = light[token].match(/#([a-f0-9]{6})(?![a-f0-9])|rgba\((\d+),(\d+),(\d+),[.\d]+\)/i);
    assert.ok(color, token + " has no parsable low-saturation color");
    const [r, g, b] = color[1] ? color[1].match(/../g).map((channel) => parseInt(channel, 16)) : color.slice(2).map(Number);
    const neutral = ["--panel", "--surface", "--surface-2", "--field", "--code-bg", "--code-toolbar",
      "--media-bg", "--glass", "--glass-strong", "--success-bg", "--pending-bg", "--error-bg"];
    const spread = Math.max(r, g, b) - Math.min(r, g, b);
    assert.ok(spread <= (neutral.includes(token) ? 0 : token === "--bg" ? 6 : 24), token + " exceeds its neutral or accent channel spread");
  }
  assert.equal(relativeLuminance(light["--bg"]), relativeLuminance("#f1f1f1"),
    "the desktop canvas stays near white without reaching paper white");
  assert.equal(relativeLuminance(light["--bg"]) - relativeLuminance(warm["--bg"]), relativeLuminance("#f1f1f1") - relativeLuminance("#e9e8e7"),
    "the light canvas must remain visibly brighter than eye-care");
  assert.equal(relativeLuminance(light["--field"]) - relativeLuminance(warm["--field"]), relativeLuminance("#f3f3f3") - relativeLuminance("#e7e6e5"),
    "light fields must remain distinct from eye-care fields");
  for (const selector of ["header", "#sessbar"]) {
    assert.equal(ruleValues(desktop, ':root[data-theme="light"] ' + selector)["border-bottom-color"], "#d8d8d8",
      selector + " separator uses a precise low-saturation mint tint");
  }
});

test("desktop light text and control boundaries retain contrast on a brighter pastel canvas", () => {
  const desktop = desktopMediaQueries()[0].body;
  const palette = { ...tokenValues(tokenBlock(PALETTES.light)), ...tokenValues(tokenBlock(PALETTES.light, desktop)) };
  for (const token of ["--bg", "--panel", "--surface", "--surface-hover", "--surface-2", "--field", "--code-bg", "--code-toolbar", "--media-bg"]) {
    assert.ok(contrast(palette["--dim"], palette[token]) >= 7, "muted text on " + token);
    assert.ok(contrast(palette["--fg"], palette[token]) >= 7, "body text on " + token);
  }
  assert.equal(palette["--bg"], "#f1f1f1");
  assert.equal(palette["--panel"], "#f3f3f3");
  assert.ok(relativeLuminance(palette["--bg"]) > relativeLuminance("#e9e9e9"));
  assert.equal(palette["--panel"], palette["--field"], "reading panel uses the existing white body surface");
  assert.ok(contrast(palette["--line-2"], palette["--bg"]) >= 3, "folded tool boundary");
  for (const token of ["--bg", "--panel", "--field", "--surface-hover"]) {
    assert.ok(contrast(palette["--control-border"], palette[token]) >= 3, "control boundary on " + token);
  }
  const rgba = palette["--tint-3"].match(/^rgba\((\d+),(\d+),(\d+),([.\d]+)\)$/);
  assert.ok(rgba);
  const selected = "#" + palette["--panel"].slice(1).match(/../g).map((channel, index) =>
    Math.round(parseInt(channel, 16) * (1 - Number(rgba[4])) + Number(rgba[index + 1]) * Number(rgba[4]))
      .toString(16).padStart(2, "0")).join("");
  assert.ok(contrast(selected, palette["--panel"]) >= 1.2, "selected row differs from its panel");
  assert.ok(contrast(palette["--dim"], selected) >= 7, "selected row metadata remains readable");
  assert.ok(contrast(palette["--acc"], palette["--field"]) >= 4.5, "side-note text and boundary");
});

test("desktop light chrome keeps metadata weight and retains hover and focus cues", () => {
  const desktop = desktopMediaQueries()[0].body;
  const light = ':root[data-theme="light"] ';
  assert.deepEqual(ruleValues(desktop, light + "body"), {
    "--radius-card": "16px", "--radius-control": "10px", "font-weight": "400"
  });
  assert.equal(tokenValues(tokenBlock(PALETTES.light, desktop))["--fw-meta"], "450");
  const shared = style.slice(0, style.indexOf("@media (min-width:701px)"));
  for (const selector of ["#info", "#sessmeta", "#sessions li small", ".msg details", ".msg .prog"]) {
    assert.equal(ruleValues(shared, selector)["font-weight"], "var(--fw-meta)", selector + " uses the light metadata weight override");
  }
  for (const selector of ["input::placeholder", "textarea::placeholder"]) {
    assert.deepEqual(ruleValues(desktop, light + selector), { color: "var(--dim)", opacity: "1" });
  }
  for (const selector of ["#ovr select", "#omodelbtn", "#oagentbtn", "#oeffortbtn", "#oskill"]) {
    assert.deepEqual(ruleValues(desktop, light + selector), {
      "background-color": "var(--field)", "border-color": "var(--control-border)", "font-weight": "450"
    });
    const hover = selector + (selector === "#ovr select" ? ":hover" : ":hover:not(:disabled)");
    assert.equal(ruleValues(desktop, light + hover)["background-color"], "var(--surface-hover)");
    assert.equal(ruleValues(desktop, light + selector + ":focus-visible")["border-color"], "var(--acc-focus)");
  }
  assert.deepEqual(ruleValues(desktop, light + "#sidenote.show"), {
    background: "var(--field)", "border-color": "var(--acc)", color: "var(--acc)"
  });
  for (const selector of [
    '.msg.asst.tool-activity:not(.git-output):not(:has(> .task-output)):not([data-running="true"])',
    '.msg.asst:has(> details[data-fold-key^="thinking:"])',
    '.msg.asst:has(> details[data-fold-key$=":thinking"])'
  ]) {
    assert.deepEqual(ruleValues(desktop, light + selector), {
      "border-color": "var(--card-edge)", "box-shadow": "none"
    });
  }
});

test("desktop dark inline emphasis stands out while prose and headings keep their shared weights", () => {
  const desktop = desktopMediaQueries()[0].body;
  const dark = ':root:not([data-theme="light"]):not([data-theme="warm"]) ';
  const palette = { ...tokenValues(tokenBlock(PALETTES.dark)), ...tokenValues(tokenBlock(PALETTES.dark, desktop)) };
  for (const tag of ["strong", "b"]) {
    assert.deepEqual(ruleValues(desktop, dark + ".msg.asst.md " + tag + ":not(.h *)"), {
      "font-weight": "var(--fw-bold)", color: "var(--fg-bold)"
    });
  }
  assert.ok(Number(palette["--fw-bold"]) > 700, "dark emphasis is heavier than the browser's usual bold weight");
  assert.ok(
    contrast(palette["--fg-bold"], palette["--panel"]) > contrast(palette["--fg"], palette["--panel"]),
    "dark emphasis has more contrast than surrounding prose"
  );
  for (const selector of ["body", ".msg.md .h"]) {
    assert.deepEqual(
      ruleValues(style, dark + selector),
      {},
      "dark body copy and headings keep their shared weights"
    );
  }
  assert.equal(ruleValues(desktop, "#composer")["padding"], "10px 24px 8px");
});

test("eye-care desktop copy keeps the shared prose weight", () => {
  const desktop = desktopMediaQueries()[0].body, warm = ':root[data-theme="warm"] ';
  assert.deepEqual(ruleValues(desktop, warm + ".msg.md"), {}, "warm body copy keeps the shared weight");
  assert.deepEqual(
    ruleValues(desktop, ':root[data-theme="light"] body'),
    { "--radius-card": "16px", "--radius-control": "10px", "font-weight": "400" },
    "light body only carries the card shape"
  );
});

test("desktop sidebar and cards share soft shapes across all three palettes", () => {
  const desktop = desktopMediaQueries()[0].body;
  for (const selector of Object.values(PALETTES)) {
    const palette = { ...tokenValues(tokenBlock(selector)), ...tokenValues(tokenBlock(selector, desktop)) };
    const alpha = "12";
    assert.match(palette["--card-edge"], new RegExp("^rgba\\([\\d,]+,\\." + alpha + "\\)$"));
    assert.ok(palette["--card-shadow"] && palette["--card-shadow"] !== "none");
  }
  assert.equal(ruleValues(desktop, '.msg.asst:not(.git-output)')["border-color"], "var(--card-edge)");
  assert.equal(ruleValues(desktop, '.msg.asst:not(.git-output)')["border-radius"], "var(--radius-card)");
  assert.equal(ruleValues(desktop, '.msg.asst.tool-activity[data-running="true"]')["border-color"], "var(--acc-line)");
  assert.equal(ruleValues(desktop, '#sessfilter')["border-radius"], "12px");
  assert.equal(ruleValues(desktop, '#sessions li')["border-radius"], "12px");
  assert.equal(ruleValues(desktop, '#sessions li.cur')["box-shadow"], "inset 3px 0 0 var(--acc)");
  const actions = ruleValues(desktop, '#sessions .rowbtns');
  assert.equal(actions.display, "flex");
  assert.equal(actions.gap, "6px");
  const button = ruleValues(desktop, '#sessions .rowbtns button');
  assert.equal(button.flex, "1");
  assert.equal(button["min-width"], "0");
  assert.equal(button["min-height"], "34px");
  assert.equal(button.background, "var(--field)");
  assert.equal(button["border-radius"], "10px");
  assert.equal(ruleValues(desktop, '#sessions .rowbtns button:hover:not(:disabled)').background, "var(--surface-hover)");
  assert.equal(ruleValues(desktop, '#sessions .rowbtns button.danger').color, "var(--danger-text, var(--err))");
  assert.equal(ruleValues(desktop, '#sessions button:focus-visible').outline, "2px solid var(--acc-focus)");
  assert.equal(ruleValues(desktop, '#sessions span[role="button"]:focus-visible').outline, "2px solid var(--acc-focus)");
  assert.equal(ruleValues(desktop, '#skillhint').display, "none");
});

test("desktop light surfaces soften without losing activity and keyboard focus cues", () => {
  const desktop = desktopMediaQueries()[0].body, light = ':root[data-theme="light"] ';
  assert.deepEqual(ruleValues(desktop, light + '.msg.asst:not(.git-output)'), {
    "border-color": "var(--card-edge)", "border-radius": "var(--radius-card)",
    "box-shadow": "var(--card-shadow)"
  });
  assert.deepEqual(ruleValues(desktop, light + '.msg.asst.tool-activity[data-running="true"]'), {
    "border-color": "var(--acc-line)"
  });
  assert.deepEqual(ruleValues(desktop, light + '#sessions'), { "border-right-color": "var(--card-edge)" });
  assert.deepEqual(ruleValues(desktop, light + '#ovrwrap'), {
    "border-top-color": "var(--card-edge)", padding: "10px 24px 4px"
  });
  assert.deepEqual(ruleValues(desktop, light + '#prompt'), {
    background: "var(--field)", "border-radius": "12px", "box-shadow": "var(--shadow-sm)"
  });
  assert.deepEqual(ruleValues(desktop, light + '.execution-group > details > summary:focus-visible'), {
    outline: "2px solid var(--acc-focus)", "outline-offset": "2px"
  });
  const palette = { ...tokenValues(tokenBlock(PALETTES.light)), ...tokenValues(tokenBlock(PALETTES.light, desktop)) };
  const rgba = palette["--card-edge"].match(/^rgba\((\d+),(\d+),(\d+),([.\d]+)\)$/);
  const edge = "#" + palette["--panel"].slice(1).match(/../g).map((channel, index) =>
    Math.round(parseInt(channel, 16) * (1 - Number(rgba[4])) + Number(rgba[index + 1]) * Number(rgba[4]))
      .toString(16).padStart(2, "0")).join("");
  assert.ok(contrast(edge, palette["--panel"]) < contrast(palette["--line"], palette["--panel"]), "passive card edges recede");
});

test("desktop themes share a lightly inset content width and light top separators stay subtle", () => {
  const blocks = desktopMediaQueries();
  const desktop = blocks[0].body, narrow = blocks[1].body;
  const light = ':root[data-theme="light"] ';
  const palette = { ...tokenValues(tokenBlock(PALETTES.light)), ...tokenValues(tokenBlock(PALETTES.light, desktop)) };
  for (const selector of ["header", "#sessbar"]) {
    const rule = ruleValues(desktop, light + selector);
    assert.deepEqual(rule, { "border-bottom-color": "#d8d8d8" });
    assert.ok(contrast(rule["border-bottom-color"], palette["--panel"]) < contrast(palette["--line"], palette["--panel"]), "quiet top separator");
  }
  for (const selector of ["#msgwrap", "#ovrwrap", "#sidequeue", "#composer"]) {
    for (const [theme, root] of Object.entries(PALETTES)) {
      const expected = theme === "light" ? (selector === "#ovrwrap"
        ? { "border-top-color": "var(--card-edge)", padding: "10px 24px 4px" }
        : selector === "#composer" ? { padding: "8px 24px 20px" } : {}) : {};
      const scope = root.replace(/\s*\{$/, "");
      assert.deepEqual(ruleValues(desktop, scope + " " + selector), expected, theme + " inherits the shared content width");
    }
    const outer = ruleValues(desktop, selector);
    assert.equal(outer.width, "96%", selector + " retains a small percentage gutter inside the chat column");
    assert.equal(outer["align-self"], "center", selector + " retains shared alignment");
    assert.equal(outer["max-width"], "1280px", "all desktop themes share the wider capped content area");
    assert.equal(ruleValues(narrow, selector).width, undefined, "narrow desktop must not replace the percentage width");
    assert.equal(ruleValues(narrow, selector)["min-width"], undefined, "no fixed minimum can force horizontal overflow");
  }
  const shared = style.slice(0, style.indexOf("@media (min-width:701px)"));
  assert.equal(ruleValues(shared, "*")["box-sizing"], "border-box");
  assert.equal(ruleValues(shared, "#chat")["min-width"], "0");
  for (const edge of ["top", "right", "bottom", "left"]) {
    assert.equal(ruleValues(shared, "#msgs")[edge], "0", "transcript fills its wrapper on " + edge);
  }
  assert.equal(
    ruleValues(desktop, "#msgs").padding,
    "18px 24px 24px",
    "the transcript gutter matches the composer's 24px inset so the reading column starts closer to the sidebar, and the bottom band only separates the last row from the composer"
  );
  assert.equal(ruleValues(narrow, "#ovrwrap")["grid-template-columns"], "repeat(3,minmax(0,1fr))", "narrow desktop keeps shrinkable picker columns");
});

test("desktop dark stays neutral, light keeps low-saturation pastel fills and eye-care keeps its warm band", () => {
  const desktop = desktopMediaQueries()[0].body;
  const tokens = ["--bg", "--panel", "--surface", "--surface-hover", "--surface-2", "--field",
    "--code-toolbar", "--code-bg", "--media-bg", "--glass", "--glass-strong", "--tint", "--tint-2",
    "--tint-3", "--tint-4", "--edge", "--line", "--line-2", "--control-border", "--fg", "--dim", "--shadow-sm", "--shadow-panel"];
  for (const [name, selector] of Object.entries(PALETTES)) {
    const palette = { ...tokenValues(tokenBlock(selector)), ...tokenValues(tokenBlock(selector, desktop)) };
    for (const token of tokens) {
      const color = palette[token].match(/#([a-f0-9]{6})(?![a-f0-9])|rgba\((\d+),(\d+),(\d+),[.\d]+\)/i);
      assert.ok(color, name + " " + token + " has no parsable color");
      const [r, g, b] = color[1] ? color[1].match(/../g).map((channel) => parseInt(channel, 16)) : color.slice(2).map(Number);
      const high = Math.max(r, g, b), low = Math.min(r, g, b), chroma = high - low;
      if (chroma === 0) continue;
      const sector = high === r ? ((g - b) / chroma + 6) % 6 : high === g ? (b - r) / chroma + 2 : (r - g) / chroma + 4;
      const hue = sector * 60;
      if (name === "warm" && token.startsWith("--tint")) {
        // Selection and hover washes stay on the teal accent, not on a second hue.
        assert.ok(hue > 140 && hue < 210, name + " " + token + " left the accent hue at " + hue);
        continue;
      }
      if (name === "warm") {
        // Eye-care is warm on purpose, but only inside a paper band: no orange
        // and no saturated cream that would compete with the accent.
        assert.ok(chroma <= 26, name + " " + token + " channel spread " + chroma + " is too saturated for paper");
        assert.ok(hue > 25 && hue < 75, name + " " + token + " has a hue " + hue + " outside the warm paper band");
        continue;
      }
      if (name === "light") {
        const pastel = ["--bg", "--surface", "--surface-hover", "--surface-2", "--code-bg", "--line", "--line-2"];
        if (pastel.includes(token)) {
          assert.ok(chroma <= 24, token + " exceeds the pastel channel spread");
        } else {
          assert.ok(chroma <= 8, token + " changed the existing neutral token");
          assert.ok(r >= g && g >= b, token + " changed the existing neutral direction");
        }
        continue;
      }
      assert.ok(chroma <= 6, name + " " + token + " channel spread " + chroma + " is not neutral");
      assert.ok(hue < 20 || hue > 80, name + " " + token + " has a yellow/orange hue " + hue);
      assert.ok(hue < 140 || hue > 210, name + " " + token + " has a teal hue " + hue);
    }
  }
});

test("desktop eye-care surfaces keep only a subtle warm paper tint", () => {
  const desktop = desktopMediaQueries()[0].body;
  const palette = tokenValues(tokenBlock(PALETTES.warm, desktop));
  const surfaces = ["--bg", "--panel", "--surface", "--surface-hover", "--surface-2", "--field",
    "--code-toolbar", "--code-bg", "--media-bg", "--glass", "--glass-strong"];
  for (const token of surfaces) {
    const color = palette[token].match(/#([a-f0-9]{6})(?![a-f0-9])|rgba\((\d+),(\d+),(\d+),[.\d]+\)/i);
    assert.ok(color, token + " has no parsable paper color");
    const [r, g, b] = color[1] ? color[1].match(/../g).map((channel) => parseInt(channel, 16)) : color.slice(2).map(Number);
    assert.ok(r > g && g > b, token + " lost its gentle warm tint");
    assert.ok(r - b <= 11, token + " has too much yellow: channel spread " + (r - b));
  }
});

test("desktop text and selected rows stay readable on their theme surfaces", () => {
  const desktop = desktopMediaQueries()[0].body;
  for (const [name, selector] of Object.entries(PALETTES)) {
    const palette = { ...tokenValues(tokenBlock(selector)), ...tokenValues(tokenBlock(selector, desktop)) };
    const surfaces = ["--bg", "--panel", "--surface", "--surface-hover", "--surface-2", "--code-bg", "--media-bg"];
    for (const token of surfaces) {
      const background = palette[token];
      assert.ok(contrast(palette["--fg"], background) >= 7, name + " body text contrast on " + token);
      assert.ok(contrast(palette["--dim"], background) >= 4.5, name + " muted text contrast on " + token);
    }
    for (const token of ["--tint", "--tint-2", "--tint-3", "--tint-4"]) {
      const rgba = palette[token].match(/^rgba\((\d+),(\d+),(\d+),([.\d]+)\)$/);
      assert.ok(rgba, name + " " + token + " is not an rgba fill");
      const base = palette["--panel"].slice(1).match(/../g).map((channel) => parseInt(channel, 16));
      const alpha = Number(rgba[4]);
      const background = "#" + base.map((channel, index) => Math.round(channel * (1 - alpha) + Number(rgba[index + 1]) * alpha)
        .toString(16).padStart(2, "0")).join("");
      assert.ok(contrast(palette["--fg"], background) >= 7, name + " selected text contrast on " + token);
      assert.ok(contrast(palette["--dim"], background) >= 4.5, name + " selected muted text contrast on " + token);
    }
    if (name === "light") {
      assert.equal(palette["--bg"], "#f1f1f1", "the canvas stays below paper white");
      assert.equal(palette["--panel"], "#f3f3f3", "the panel uses the existing white body surface");
    } else if (name === "warm") {
      assert.ok(relativeLuminance(palette["--panel"]) <= 0.9, name + " desktop panel is too bright");
    }
    assert.ok(relativeLuminance(palette["--panel"]) > relativeLuminance(palette["--bg"]), name + " page/panel hierarchy");
    assert.ok(contrast(palette["--acc"], palette["--panel"]) >= 4.5, name + " link contrast");
    assert.ok(contrast(palette["--on-acc"], palette["--acc"]) >= 4.5, name + " primary button contrast");
  }
});

test("desktop rewind confirmation text stays readable through hover and pressed filters", () => {
  const desktop = desktopMediaQueries().map((block) => block.body).join("\n");
  const shared = style.slice(0, style.indexOf("@media (min-width:701px)"));
  const ok = ruleValues(desktop, ".rewind-confirm-ok");
  assert.equal(ok.color, "var(--on-acc)");
  assert.equal(ok.background, "var(--acc)");
  assert.equal(ok["border-color"], "var(--acc)");
  assert.deepEqual(ruleValues(desktop, ".rewind-confirm-ok:hover"), { filter: "brightness(.94)", color: "var(--fg)" });
  assert.equal(ruleValues(shared, "button:hover:not(:disabled):not(.primary):not(.stop)")["background-color"], "var(--surface-hover)");
  assert.equal(ruleValues(shared, "button:active:not(:disabled)").filter, "brightness(.96)");
  for (const [name, selector] of Object.entries(PALETTES)) {
    const palette = { ...tokenValues(tokenBlock(selector)), ...tokenValues(tokenBlock(selector, desktop)) };
    for (const factor of [1, .96]) {
      assert.ok(contrast(brightnessColor(palette["--on-acc"], factor), brightnessColor(palette["--acc"], factor)) >= 4.5,
        name + " rewind confirmation contrast at brightness " + factor);
    }
    for (const factor of [.94, .96]) {
      assert.ok(contrast(brightnessColor(palette["--fg"], factor), brightnessColor(palette["--surface-hover"], factor)) >= 4.5,
        name + " rewind confirmation hover contrast at brightness " + factor);
    }
  }
});

test("desktop rewind confirmation retains accent text without hover capability", () => {
  function withoutHoverCapability(source) {
    const ranges = [];
    for (const match of source.matchAll(/@media \(hover:hover\)\s*\{/g)) {
      let end = match.index + match[0].length, depth = 1;
      while (end < source.length && depth) {
        if (source[end] === "{") depth++;
        if (source[end] === "}") depth--;
        end++;
      }
      assert.equal(depth, 0, "unclosed hover capability media query");
      ranges.push([match.index, end]);
    }
    for (const [start, end] of ranges.reverse()) source = source.slice(0, start) + source.slice(end);
    return source;
  }
  const desktop = withoutHoverCapability(desktopMediaQueries().map((block) => block.body).join("\n"));
  const shared = withoutHoverCapability(style.slice(0, style.indexOf("@media (min-width:701px)")));
  const idle = ruleValues(desktop, ".rewind-confirm-ok"), hover = ruleValues(desktop, ".rewind-confirm-ok:hover");
  assert.deepEqual(hover, { filter: "brightness(.94)" });
  const effective = { ...idle, ...hover };
  assert.equal(effective.color, "var(--on-acc)");
  assert.equal(effective.background, "var(--acc)");
  assert.equal(ruleValues(shared, "button:hover:not(:disabled):not(.primary):not(.stop)")["background-color"], undefined);
  for (const [name, selector] of Object.entries(PALETTES)) {
    const palette = { ...tokenValues(tokenBlock(selector)), ...tokenValues(tokenBlock(selector, desktop)) };
    for (const factor of [.94, .96]) {
      assert.ok(contrast(brightnessColor(palette["--on-acc"], factor), brightnessColor(palette["--acc"], factor)) >= 4.5,
        name + " rewind confirmation without hover capability at brightness " + factor);
    }
  }
});

test("desktop danger text is light-only and readable on idle, hover and pressed fills", () => {
  const desktop = desktopMediaQueries()[0].body;
  const palette = { ...tokenValues(tokenBlock(PALETTES.light)), ...tokenValues(tokenBlock(PALETTES.light, desktop)) };
  for (const selector of ["#sessionactiondelete", "#sessdelconfirm", "#del", '#teamtrigger[data-state="error"] #teamstatus']) {
    assert.deepEqual(ruleValues(desktop, ':root[data-theme="light"] ' + selector), { color: "var(--danger-text)" });
  }
  assert.equal(palette["--err"], "#b53e36");
  assert.equal(ruleValues(style, "#sessdelconfirm")["border-color"], "var(--err)");
  for (const name of ["dark", "warm"]) assert.equal(tokenValue(tokenBlock(PALETTES[name], desktop), "--danger-text"), null);
  for (const token of ["--panel", "--surface", "--surface-hover", "--surface-2"]) {
    for (const factor of [1, .96]) {
      assert.ok(contrast(brightnessColor(palette["--danger-text"], factor), brightnessColor(palette[token], factor)) >= 4.5,
        "light danger text contrast on " + token + " at brightness " + factor);
    }
  }
});

test("desktop default control borders meet 3:1 and preserve selected accents and focus outlines", () => {
  const desktop = desktopMediaQueries()[0].body;
  const shared = style.slice(0, style.indexOf("@media (min-width:701px)"));
  for (const selector of ["#prompt", "#sessfilter", ".modelrowcheck"]) {
    assert.equal(ruleValues(desktop, selector)["border-color"], "var(--control-border)");
    assert.equal(ruleValues(desktop, selector).outline, undefined);
  }
  assert.equal(ruleValues(shared, "input").border, "1px solid var(--line)");
  assert.equal(ruleValues(shared, ".modelrowcheck").border, "1.5px solid var(--line-2)");
  for (const selector of ['.modelrow[aria-selected="true"] .modelrowcheck', '.teamchoice[aria-checked="true"] .modelrowcheck']) {
    assert.deepEqual(ruleValues(shared, selector), { background: "var(--acc)", "border-color": "var(--acc)" });
    assert.deepEqual(ruleValues(desktop, selector), {});
  }
  for (const selector of ["input:focus-visible", "textarea:focus-visible", "#modelpicklist .modelrow:focus-visible"]) {
    assert.equal(ruleValues(shared, selector).outline, "2px solid var(--acc-focus)");
  }
  for (const [name, selector] of Object.entries(PALETTES)) {
    const palette = { ...tokenValues(tokenBlock(selector)), ...tokenValues(tokenBlock(selector, desktop)) };
    for (const token of ["--bg", "--panel", "--field", "--surface", "--surface-hover", "--surface-2"]) {
      for (const factor of [1, .96]) {
        assert.ok(contrast(brightnessColor(palette["--control-border"], factor), brightnessColor(palette[token], factor)) >= 3,
          name + " control border contrast on " + token + " at brightness " + factor);
      }
    }
  }
});

test("desktop rewind opacity and light metadata retain readable foregrounds", () => {
  const desktop = desktopMediaQueries()[0].body;
  const shared = style.slice(0, style.indexOf("@media (min-width:701px)"));
  assert.deepEqual(ruleValues(desktop, ".rewind-action"), { opacity: "1" });
  assert.equal(ruleValues(shared, ".rewind-action").opacity, ".62");
  for (const [name, selector] of Object.entries(PALETTES)) {
    const palette = { ...tokenValues(tokenBlock(selector)), ...tokenValues(tokenBlock(selector, desktop)) };
    const rgba = palette["--glass"].match(/^rgba\((\d+),(\d+),(\d+),([.\d]+)\)$/);
    const base = palette["--bg"].slice(1).match(/../g).map((channel) => parseInt(channel, 16));
    const alpha = Number(rgba[4]);
    const background = "#" + base.map((channel, index) => Math.round(channel * (1 - alpha) + Number(rgba[index + 1]) * alpha)
      .toString(16).padStart(2, "0")).join("");
    assert.ok(contrast(palette["--dim"], background) >= 4.5, name + " opaque rewind action contrast");
    if (name === "light") {
      assert.equal(palette["--dim"], "#3e3e3e");
      for (const token of ["--panel", "--surface-hover"]) {
        assert.ok(contrast(palette["--dim"], palette[token]) > contrast("#575757", palette[token]), "light metadata contrast on " + token);
      }
    }
  }
});

// Pin shared and phone CSS, including the compact mobile spacing and the
// user/queued-note footer matching the existing assistant footer declarations.
// The snapshot includes the shared attachment summary and the intentional
// paragraph-sized KaTeX rule with automatic overflow on both axes, plus the
// warm side-note metadata color, token-based plan/task cards, and the
// opaque sidebar running badges and rails, compact Manage groups rows, and
// dividers above group headers that follow another list row.
// The session id keeps native selection inside the otherwise non-selectable bar,
// and the finished-turn footer carries its quiet elapsed-time hint. The desktop
// prompt rail replaced the sidebar prompt index, so its shared rule is gone.
// The live composer editor adds shared and phone styles, and sent user bubbles
// retain their skill chips in the shared surface. Static SVG chrome, tokenized
// menu elevation, and the more open shared prose rhythm are pinned as well.
// TraeCLI activity uses the execution card gutters and a visible summary focus.
// The proxy status takes the phone summary's place and wraps beside the mode button.
// Team backend columns fit the width available on both form factors.
// Inline code keeps its fill with no border.
test("desktop contrast rules preserve the current shared and mobile CSS bytes", () => {
  const phoneApplicable = desktopMediaQueries().reduce((source, block) => source.replace(block.css, ""), style);
  assert.doesNotMatch(phoneApplicable, /--(?:control-border|danger-text)/);
  assert.equal(createHash("sha256").update(phoneApplicable).digest("hex"),
    "ddc18265cffe1dcc92128e41ede46ffa007088300ebd34f70f31787e651a73d8",
    "desktop contrast changed shared or mobile CSS");
});

test("desktop overrides leave all phone-applicable CSS byte-identical", () => {
  const desktop = desktopMediaQueries();
  assert.equal(desktop.length, 3, "expected the desktop layout, narrow desktop layout, and width tuning media queries");
  let phoneApplicable = style;
  for (const block of desktop) phoneApplicable = phoneApplicable.replace(block.css, "");
  assert.equal(createHash("sha256").update(phoneApplicable).digest("hex"),
    "ddc18265cffe1dcc92128e41ede46ffa007088300ebd34f70f31787e651a73d8",
    "shared or phone CSS changed outside the desktop queries");
});

// Exact-selector declarations from 37000ed6 with borderless inline code
// and the completion menu's command-row fills. The phone and non-light
// hashes also pin the shared rules, so no live Git lookup is needed.
const restoredLightDeclarations = {
  ".msg.asst": {
    "align-self": "stretch",
    "background": "var(--panel)",
    "border": "1px solid var(--line)",
    "box-shadow": "none",
    "border-top-left-radius": "6px"
  },
  ".msg.user": {
    "align-self": "flex-end",
    "background": "var(--surface-2)",
    "color": "var(--fg)",
    "border-bottom-right-radius": "6px",
    "max-width": "85%",
    "border": "1px solid var(--line)",
    "box-shadow": "0 1px 2px rgba(15,23,42,.05)"
  },
  ".user-msg-row > .msg.user": {
    "border-left": "3px solid var(--acc)",
    "min-width": "0",
    "align-self": "auto"
  },
  ".msg.md blockquote": {
    "font-weight": "var(--fw-meta)",
    "margin": "4px 0",
    "padding": "6px 12px",
    "border-left": "3px solid var(--line)",
    "color": "var(--dim)",
    "border-color": "var(--acc-line)",
    "background": "var(--tint-2)",
    "border-radius": "0 10px 10px 0"
  },
  ".msg.md code": {
    "letter-spacing": "normal",
    "font-family": "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
    "font-size": "14px",
    "background": "var(--code-bg)",
    "border": "0",
    "border-radius": "5px",
    "padding": "0 4px",
    "overflow-wrap": "anywhere"
  },
  ".msg.md pre": {
    "letter-spacing": "normal",
    "margin": "6px 0",
    "padding": "12px",
    "background": "var(--code-bg)",
    "border": "1px solid var(--line)",
    "border-radius": "var(--radius-control)",
    "overflow-x": "auto"
  },
  ".msg.md pre code": {
    "background": "none",
    "border": "0",
    "padding": "0",
    "white-space": "pre-wrap",
    "overflow-wrap": "anywhere"
  },
  ".msg.md .code-block": {
    "margin": "6px 0"
  },
  ".msg.md .code-block-toolbar": {
    "display": "flex",
    "justify-content": "space-between",
    "align-items": "center",
    "gap": "8px",
    "margin-bottom": "8px"
  },
  ".msg.md .tablewrap": {
    "overflow-x": "auto",
    "margin": "12px 0"
  },
  ".msg.md table": {
    "border-collapse": "collapse",
    "font-size": "15px"
  },
  ".msg.md th": {
    "border": "0",
    "padding": "8px 12px",
    "text-align": "left",
    "border-bottom": "1px solid var(--card-edge)",
    "vertical-align": "top",
    "background": "var(--surface-2)",
    "color": "var(--fg)",
    "font-weight": "600",
    "border-bottom-color": "var(--line)"
  },
  ".msg.md td": {
    "border": "0",
    "padding": "8px 12px",
    "text-align": "left",
    "border-bottom": "1px solid var(--card-edge)",
    "vertical-align": "top"
  },
  ".msg.md table code": {
    "font-size": "14px",
    "background": "var(--tint-2)",
    "border": "0",
    "border-radius": "3px",
    "padding": "1px 3px"
  },
  ".msg.md .code-preview iframe": {
    "display": "block",
    "width": "100%",
    "max-height": "min(70dvh,720px)",
    "border": "1px solid var(--line)",
    "border-radius": "var(--radius-control)",
    "background": "var(--code-bg)"
  },
  ".msg.md .media-image img": {
    "display": "block",
    "width": "auto",
    "max-width": "100%",
    "max-height": "min(70dvh,720px)",
    "border": "1px solid var(--line)",
    "border-radius": "var(--radius-control)",
    "background": "var(--media-bg)"
  },
  ".msg.md .media-video video": {
    "display": "block",
    "width": "100%",
    "max-width": "100%",
    "max-height": "min(70dvh,720px)",
    "border": "1px solid var(--line)",
    "border-radius": "var(--radius-control)",
    "background": "var(--media-bg)",
    "aspect-ratio": "16/9"
  },
  ".msg.phone-frame img": {
    "display": "block",
    "width": "auto",
    "max-width": "100%",
    "max-height": "min(30dvh,260px)",
    "object-fit": "contain",
    "margin": "0 auto",
    "border": "1px solid var(--line)",
    "border-radius": "var(--radius-control)",
    "background": "var(--media-bg)"
  },
  "#sidequeuelist li": {
    "display": "flex",
    "align-items": "flex-start",
    "gap": "6px",
    "padding": "6px 8px",
    "border": "1px solid var(--line)",
    "border-radius": "8px",
    "background": "var(--tint-2)",
    "font-size": "12px",
    "line-height": "1.4"
  },
  "#sessions li.cur": {
    "background": "var(--session-selected-bg)",
    "box-shadow": "inset 3px 0 0 var(--acc)"
  },
  "#sessions li.cur:hover": {
    "background": "var(--session-selected-bg)",
    "box-shadow": "inset 3px 0 0 var(--acc)"
  },
  "#sessions li:hover": {
    "background": "var(--surface-2)"
  },
  ".modelrow:hover": {
    "background": "var(--surface-2)"
  },
  ".cmdrow:hover": { "background": "var(--surface-2)" },
  ".cmdrow[data-active=\"true\"]": {
    "background": "var(--surface-2)", "box-shadow": "inset 3px 0 0 var(--acc)"
  },
  "#jumpbottom:hover": {
    "background": "var(--surface-2)"
  },
  "#img:hover:not(:disabled)": {
    "background": "var(--surface-2)",
    "color": "var(--fg)"
  },
  "#img:focus-visible": {
    "background": "var(--surface-2)",
    "color": "var(--fg)"
  },
  ".msg.asst > details > summary:hover": {},
  ".msg.pending": {
    "font-weight": "var(--fw-meta)",
    "color": "var(--dim)",
    "font-style": "italic"
  },
  ".msg.err": {
    "border-color": "var(--err)",
    "color": "var(--err)"
  },
  ".turn .tool-activity[data-running=\"true\"]": {
    "border-color": "var(--acc-line)"
  }
};
function assertRestoredLightDeclarations(selectors) {
  const shared = style.slice(0, style.indexOf("@media (min-width:701px)"));
  const desktop = desktopMediaQueries()[0].body;
  for (const selector of selectors) {
    assert.deepEqual({ ...ruleValues(shared, selector), ...ruleValues(desktop, selector) },
      restoredLightDeclarations[selector], selector + " restores the baseline declarations");
    assert.deepEqual(ruleValues(desktop, ':root[data-theme="light"] ' + selector),
      [".msg.md pre", ".msg.md pre code"].includes(selector)
        ? { "white-space":"pre", "word-break":"normal", "overflow-wrap":"normal" } : {},
      selector + " retains only its desktop code whitespace protection");
  }
}

test("desktop light restores the neutral reading palette and original accent", () => {
  const palette = { ...tokenValues(tokenBlock(PALETTES.light)), ...tokenValues(tokenBlock(PALETTES.light, desktopMediaQueries()[0].body)) };
  const expected = { "--bg":"#f1f1f1", "--panel":"#f3f3f3", "--field":"#f3f3f3", "--surface":"#e5e5e5", "--surface-2":"#efefef", "--surface-hover":"#d9d9d9", "--code-bg":"#e8e8e8", "--code-toolbar":"#efefef", "--media-bg":"#e0e0e0", "--acc":"#246b60" };
  for (const [token, value] of Object.entries(expected)) assert.equal(palette[token], value, token);
  for (const token of ["--bg", "--panel", "--field", "--surface-2", "--code-bg", "--media-bg"]) {
    assert.ok(contrast(palette["--fg"], palette[token]) >= 7, "body contrast on " + token);
    assert.ok(contrast(palette["--acc"], palette[token]) >= 4.5, "link contrast on " + token);
    assert.ok(contrast(palette["--control-border"], palette[token]) >= 3, "control boundary on " + token);
  }
  assertRestoredLightDeclarations([".msg.asst", ".msg.user"]);
});

test("desktop light notes restore the original panel and queued-note tint", () => {
  const desktop = desktopMediaQueries()[0].body, light = ':root[data-theme="light"] ';
  assertRestoredLightDeclarations([".msg.asst", "#sidequeuelist li"]);
  for (const suffix of ["", " > details", " > details > summary"]) {
    assert.deepEqual(ruleValues(desktop, light + `.msg.asst[data-canonical-identity^='["internal_note",']` + suffix), {});
  }
  assert.deepEqual(ruleValues(desktop, light + "#sidenote.show"), { background:"var(--field)", "border-color":"var(--acc)", color:"var(--acc)" });
  assert.equal(tokenValues(tokenBlock(PALETTES.light, desktop))["--panel"], "#f3f3f3");
});

test("desktop light Markdown tables restore intrinsic layout and baseline horizontal rules", () => {
  assertRestoredLightDeclarations([".msg.md .tablewrap", ".msg.md table", ".msg.md th", ".msg.md td", ".msg.md table code"]);
  const desktop = desktopMediaQueries()[0].body;
  assert.equal(ruleValues(desktop, ".msg.md th").display, undefined, "native table columns remain intact");
  assert.doesNotMatch(desktop, /:root\[data-theme="light"\][^{}]*(?:tbody|tr):nth-child\([^)]*\)\s*\{/);
});

test("desktop light cards and user accents restore their baseline outlines", () => {
  const desktop = desktopMediaQueries()[0].body, light = ':root[data-theme="light"] ';
  assert.deepEqual(ruleValues(desktop, light + ".msg.asst:not(.git-output)"), { "border-color":"var(--card-edge)", "border-radius":"var(--radius-card)", "box-shadow":"var(--card-shadow)" });
  assertRestoredLightDeclarations([".user-msg-row > .msg.user", ".msg.asst > details > summary:hover"]);
  for (const selector of ['.msg.asst:has(> details[data-fold-key^="thinking:"])', '.msg.asst:has(> details[data-fold-key$=":thinking"])']) {
    assert.deepEqual(ruleValues(desktop, light + selector), { "border-color":"var(--card-edge)", "box-shadow":"none" });
  }
});

test("desktop light quotations, code and media keep their fills with borderless inline code", () => {
  assertRestoredLightDeclarations([".msg.md blockquote", ".msg.md code", ".msg.md pre", ".msg.md pre code", ".msg.md .code-block", ".msg.md .code-block-toolbar", ".msg.md table code", ".msg.md .code-preview iframe", ".msg.md .media-image img", ".msg.md .media-video video", ".msg.phone-frame img"]);
});

test("desktop light status and hover visuals restore the existing baseline rules", () => {
  const desktop = desktopMediaQueries()[0].body, light = ':root[data-theme="light"] ';
  assert.deepEqual(ruleValues(desktop, light + '.msg.asst.tool-activity[data-running="true"]'), { "border-color":"var(--acc-line)" });
  for (const selector of ['.msg.asst[data-execution-state="completed"]', '.msg.asst.pending', '.msg.asst[data-execution-state="running"]', '.msg.asst.err', '.msg.asst[data-execution-exception="true"]', '.msg.asst:has(> .task-output > .task-error)']) {
    assert.deepEqual(ruleValues(desktop, light + selector), {}, selector + " uses its original status surface");
  }
  assertRestoredLightDeclarations([".msg.pending", ".msg.err", '.turn .tool-activity[data-running="true"]', ".modelrow:hover", ".cmdrow:hover", '.cmdrow[data-active="true"]', "#jumpbottom:hover", "#img:hover:not(:disabled)", "#img:focus-visible"]);
});

test("desktop light session selection and hover restore neutral fills and readable metadata", () => {
  assertRestoredLightDeclarations(["#sessions li.cur", "#sessions li.cur:hover", "#sessions li:hover"]);
  const palette = { ...tokenValues(tokenBlock(PALETTES.light)), ...tokenValues(tokenBlock(PALETTES.light, desktopMediaQueries()[0].body)) };
  assert.equal(palette["--tint-3"], "rgba(46,46,46,.14)");
  assert.equal(palette["--surface-2"], "#efefef");
  // Every palette carries its own selection fill; the light one must stay a pale
  // surface that the row title and metadata still read against.
  assert.equal(palette["--session-selected-bg"], "#cceee6");
  assert.equal(palette["--session-selected-edge"], "#527b70");
  for (const [label, token, floor] of [["title", "--fg", 7], ["metadata", "--dim", 4.5]]) {
    assert.ok(contrast(palette[token], palette["--session-selected-bg"]) >= floor,
      "selected row " + label + " contrast");
  }
  for (const color of ["#f3f3f3", "#efefef", "#d7d7d7"]) {
    assert.ok(contrast(palette["--fg"], color) >= 7, "session title contrast on " + color);
    assert.ok(contrast(palette["--dim"], color) >= 7, "metadata contrast on " + color);
  }
});

test("desktop near-white changes preserve dark and warm token blocks byte for byte", () => {
  const sources = { shared: style.slice(0, style.indexOf("@media (min-width:701px)")), desktop: desktopMediaQueries()[0].body };
  const hashes = {
    shared_dark: "3eab95ce22939ed05f11dbf972ea07ca69b885a292103755b22895f056fb105b",
    shared_warm: "88725eb6740f88924b518544017efb05707ca1016ffa0138c5b103680a84c3c6",
    desktop_dark: "8c298e38bc187003be269b1394f42f24d1c608a579c3b005c16be2d88c25f592",
    desktop_warm: "2d255eafaeedb07824714821d8454aa1fc03dce573baccd04ba7f305c765ed84",
  };
  for (const [scope, source] of Object.entries(sources)) {
    for (const name of ["dark", "warm"]) {
      const start = source.indexOf(PALETTES[name]);
      assert.ok(start >= 0);
      const block = source.slice(start, source.indexOf("}", start) + 1);
      assert.equal(createHash("sha256").update(block).digest("hex"), hashes[scope + "_" + name]);
    }
  }
});

test("desktop pastel, math, plan/task cards and warm side-note metadata pin every non-light rule and declaration", () => {
  const protectedCss = style.replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/:root\[data-theme="light"\][^{]*\{[^{}]*\}/g, "")
    .replace(/\s+/g, "");
  assert.equal(createHash("sha256").update(protectedCss).digest("hex"),
    // Includes sidebar group dividers, phone user cards, warm side-note metadata,
    // proxy activity and footer, Team backend columns, and borderless inline code.
    "c767b3612f40d47d2a3fc45f8c6b510833ce46aca5d85bdcd12b2d45dfafac6b",
    "dark or warm CSS changed beyond the pinned baseline");
});

test("the header carries a theme toggle with one icon per palette", () => {
  const button = html.match(/<button id="themebtn"[^>]*>/);
  assert.ok(button, "the header has no #themebtn");
  assert.match(button[0], /aria-label="[^"]+"/);
  const svg = html.slice(html.indexOf('<button id="themebtn"'), html.indexOf('</button>', html.indexOf('<button id="themebtn"')));
  assert.match(svg, /class="sun"/);
  assert.match(svg, /class="moon"/);
  assert.match(svg, /class="leaf"/);
  // Each palette shows exactly one icon.
  for (const theme of ["light", "warm"]) {
    const shown = style.match(new RegExp(':root\\[data-theme="' + theme + '"\\] #themebtn \\.(\\w+) \\{ opacity:1', "g")) || [];
    assert.equal(shown.length, 1, theme + " must show exactly one icon");
  }
});

test("the settings panel can pick a theme directly", () => {
  const pick = html.match(/<div id="themepick"[\s\S]*?<\/div>/);
  assert.ok(pick, "the settings panel has no #themepick");
  for (const choice of ["auto", "dark", "light", "warm"]) {
    assert.ok(pick[0].includes('data-theme-choice="' + choice + '"'), "the picker is missing " + choice);
  }
});

test("the stored theme is applied before the first paint", () => {
  const boot = html.match(/<script id="theme-boot">([\s\S]*?)<\/script>/);
  assert.ok(boot, "the theme boot script is missing");
  assert.match(boot[1], /localStorage\.getItem\("serve\.theme"\)/);
  assert.match(boot[1], /documentElement\.setAttribute\("data-theme"/);
  // It has to sit in <head>, before the stylesheet and the body.
  assert.ok(html.indexOf('id="theme-boot"') < html.indexOf("<style>"), "the theme boot script must precede the stylesheet");
  // "auto" and "warm" both have to survive the boot script.
  assert.match(boot[1], /"auto"/);
  assert.match(boot[1], /"warm"/);
});

function themeContext(systemLight) {
  const attrs = new Map([["data-theme", "dark"]]);
  const store = new Map();
  const meta = { attrs: {}, setAttribute(k, v) { this.attrs[k] = v; } };
  const btn = { attrs: {}, title: "", setAttribute(k, v) { this.attrs[k] = v; } };
  const pickButtons = ["auto", "dark", "light", "warm"].map((choice) => ({
    choice,
    attrs: {},
    getAttribute: (k) => (k === "data-theme-choice" ? choice : null),
    setAttribute(k, v) { this.attrs[k] = v; },
  }));
  const document = {
    documentElement: {
      getAttribute: (k) => (attrs.has(k) ? attrs.get(k) : null),
      setAttribute: (k, v) => attrs.set(k, v),
    },
    querySelector: (sel) => (sel === 'meta[name="theme-color"]' ? meta : null),
    querySelectorAll: (sel) => (sel === "#themepick button" ? pickButtons : []),
  };
  const localStorage = {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, v),
  };
  const mq = { matches: !!systemLight, addEventListener() {} };
  const context = vm.createContext({
    document,
    localStorage,
    window: { matchMedia: () => mq },
    $: (id) => (id === "themebtn" ? btn : null),
  });
  const themeSrc = script.slice(script.indexOf("const THEME_KEY"), script.indexOf("function normalizeServeBase("));
  assert.ok(themeSrc.length > 0, "the theme helpers are missing from the client script");
  vm.runInContext(themeSrc, context);
  return { context, attrs, store, meta, btn, pickButtons };
}

test("the theme helpers paint the palette, the label and the status bar", () => {
  const { context, attrs, store, meta, btn } = themeContext(false);
  assert.equal(context.activeTheme(), "dark");
  context.applyTheme("light", true);
  assert.equal(attrs.get("data-theme"), "light");
  assert.equal(attrs.get("data-theme-pref"), "light");
  assert.equal(store.get("serve.theme"), "light");
  assert.equal(meta.attrs.content, "#e4e8ed");
  assert.match(btn.attrs["aria-label"], /浅色/);
  assert.equal(context.activeTheme(), "light");

  context.applyTheme("warm", true);
  assert.equal(attrs.get("data-theme"), "warm");
  assert.equal(store.get("serve.theme"), "warm");
  assert.equal(meta.attrs.content, "#e6dfd0");

  // A non-persisting call repaints but keeps the stored choice.
  context.applyTheme("dark", false);
  assert.equal(attrs.get("data-theme"), "dark");
  assert.equal(store.get("serve.theme"), "warm");
  assert.equal(meta.attrs.content, "#0d1117");
});

test("the header button cycles through the three palettes", () => {
  const { context } = themeContext(false);
  assert.equal(context.nextTheme(), "light");
  context.applyTheme("light", true);
  assert.equal(context.nextTheme(), "warm");
  context.applyTheme("warm", true);
  assert.equal(context.nextTheme(), "dark");
});

test("auto follows the system and keeps its own preference", () => {
  const light = themeContext(true);
  light.context.applyTheme("auto", true);
  assert.equal(light.attrs.get("data-theme"), "light");
  assert.equal(light.attrs.get("data-theme-pref"), "auto");
  assert.equal(light.store.get("serve.theme"), "auto");

  const dark = themeContext(false);
  dark.context.applyTheme("auto", true);
  assert.equal(dark.attrs.get("data-theme"), "dark");
  assert.equal(dark.attrs.get("data-theme-pref"), "auto");
});

test("the picker marks the stored preference as pressed", () => {
  const { context, pickButtons } = themeContext(false);
  context.applyTheme("warm", true);
  const pressed = pickButtons.filter((b) => b.attrs["aria-pressed"] === "true").map((b) => b.choice);
  assert.deepEqual(pressed, ["warm"]);
});
