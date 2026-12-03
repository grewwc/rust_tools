// Run with: node --test src/bin/ai/serve/app_plugin.test.cjs
// `/plugin` must reach the daemon's plugin store. Sent as a turn it would run
// inside the turn child, which prints the listing and exits without an
// assistant message, so the page showed an empty reply. The page answers the
// command through `POST /plugins` and never opens a stream. The store is
// global, so no session is created. Everything else still goes to the model.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const html = fs.readFileSync(path.join(__dirname, "app.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

function between(from, to) {
  const a = script.indexOf(from), b = script.indexOf(to, a);
  assert.ok(a >= 0 && b > a, "missing slice: " + from);
  return script.slice(a, b);
}

function harness({ sessionId = "s1", images = [], respond, bridge = true } = {}) {
  const calls = [], cards = [];
  const context = vm.createContext({
    sessionId,
    pendingNew: null,
    store: { base: "https://a.test" },
    pendingImages: images,
    isDesktopCommandCompletion: () => false,
    api: async (url, opts) => {
      calls.push({ url, opts });
      return respond
        ? respond(url, opts)
        : { ok: true, status: 200, statusText: "OK", json: async () => ({ stdout: "demo 0.1.0 [enabled]\n  2 skills, 1 mcp\n", stderr: "" }) };
    },
    addMsg: (role, text, cls) => { cards.push({ role, text, cls }); return {}; },
    addFold: (title, body) => {
      const card = { fold: title, body, cls: [], details: { open: false } };
      cards.push(card);
      return {
        box: {
          classList: { add: (...names) => card.cls.push(...names) },
          querySelector: (selector) => selector === "details" ? card.details : null,
        },
      };
    },
    $: () => ({ style: {}, value: "" }),
    setPromptValue: () => {},
    clearDraft: (sid) => { cards.push({ cleared: sid }); },
    shortLine: (text) => text.slice(0, 80),
    scrollToLatest: () => {},
  });
  vm.runInContext(between("// BEGIN composer cd command", "// END composer cd command"), context);
  vm.runInContext(between("// BEGIN composer git command", "// END composer git command"), context);
  if (bridge) vm.runInContext(between("// BEGIN composer plugin command", "// END composer plugin command"), context);
  vm.runInContext(between("// BEGIN composer send", "// END composer send"), context);
  return {
    calls,
    cards,
    context,
    run: (text) => vm.runInContext(`runPluginCommand(${JSON.stringify(text)})`, context),
    line: (text) => vm.runInContext(`pluginCommandLine(${JSON.stringify(text)})`, context),
    // Objects built inside the realm carry its prototypes; compare plain data.
    dispatch: () => JSON.parse(vm.runInContext(
      "JSON.stringify([...dispatchComposerCommands()].map((entry) => ({ name: entry.handler?.name, owner: entry.withOwner })))", context)),
  };
}

test("a plugin line posts to the plugin endpoint instead of starting a turn", async () => {
  const h = harness();
  assert.equal(await h.run("/plugin list"), true);
  assert.equal(h.calls.length, 1, "one request, and it is not a turn");
  assert.equal(h.calls[0].url, "/plugins");
  assert.equal(h.calls[0].opts.method, "POST");
  assert.deepEqual(JSON.parse(h.calls[0].opts.body), { command: "/plugin list" });
  assert.ok(h.cards.some((c) => c.role === "user" && c.text === "/plugin list"));
  const fold = h.cards.find((c) => c.fold);
  assert.equal(fold.fold, "plugin (1) · /plugin list", "the command names the card");
  assert.match(fold.body, /demo 0\.1\.0 \[enabled\]\n {2}2 skills, 1 mcp/);
  assert.deepEqual(fold.cls, ["tool-activity", "plugin-output"]);
  assert.equal(fold.details.open, true, "the listing shows without a click");
  assert.equal(h.cards.some((c) => c.cls && c.cls.includes("err")), false);
});

test("the /plugins alias, the :plugin spelling and a bare /plugin are all handled", async () => {
  for (const [text, command] of [["/plugins list", "/plugins list"], [":plugin info demo", ":plugin info demo"], ["/plugin", "/plugin"]]) {
    const h = harness();
    assert.equal(await h.run(text), true, text);
    assert.equal(h.calls[0].url, "/plugins");
    assert.deepEqual(JSON.parse(h.calls[0].opts.body), { command });
  }
});

test("no session is needed: the store is global, so none is created", async () => {
  const h = harness({ sessionId: "" });
  assert.equal(await h.run("/plugins list"), true);
  assert.deepEqual(h.calls.map((c) => c.url), ["/plugins"]);
  assert.ok(h.cards.some((c) => c.cleared === ""), "the draft is cleared under the current, empty session id");
});

test("a subcommand failure on stderr is shown as an error line, without an empty card", async () => {
  const h = harness({ respond: () => ({ ok: true, status: 200, statusText: "OK", json: async () => ({ stdout: "", stderr: "[plugin] demo is not installed\n" }) }) });
  assert.equal(await h.run("/plugin remove demo"), true);
  assert.equal(h.cards.some((c) => c.fold), false, "nothing succeeded, so there is no output card");
  const err = h.cards.find((c) => c.cls && c.cls.includes("err"));
  assert.ok(err, "the failure must be visible");
  assert.equal(err.text, "[plugin] demo is not installed");
});

test("a rejected request shows the server error and no output card", async () => {
  const h = harness({
    respond: () => ({
      ok: false, status: 400, statusText: "Bad Request",
      json: async () => ({ error: "not a /plugin command" }),
    }),
  });
  assert.equal(await h.run("/plugin list"), true);
  const err = h.cards.find((c) => c.cls && c.cls.includes("err"));
  assert.ok(err, "the rejection must be visible");
  assert.equal(err.text, "plugin failed: 400 not a /plugin command");
  assert.equal(h.cards.some((c) => c.fold), false);
});

test("multi-line text, other prompts, look-alikes and pending images still go to the model", async () => {
  for (const text of ["/plugin list\nand also explain", "list my plugins", "/pluginx list", "/plug", "/plugin-name:cmd"]) {
    const h = harness();
    assert.equal(await h.run(text), false, JSON.stringify(text));
    assert.equal(h.calls.length, 0);
  }
  const withImage = harness({ images: [{ data: "x" }] });
  assert.equal(await withImage.run("/plugin list"), false, "an image cannot ride along with a plugin command");
  assert.equal(withImage.calls.length, 0);
});

test("the composer registry routes /plugin and /plugins to the bridge after cd and git", async () => {
  const h = harness();
  assert.deepEqual(h.dispatch(), [
    { name: "runCdCommand", owner: true },
    { name: "runGitCommand", owner: true },
    { name: "runPluginCommand", owner: true },
  ]);
  for (const text of ["/plugin list", "/plugins info demo", ":plugin help"]) {
    assert.equal(h.line(text), text.trim(), text);
    const handled = [];
    for (const entry of vm.runInContext("[...dispatchComposerCommands()]", h.context)) {
      if (entry.withOwner && await entry.handler(text)) handled.push(entry.handler.name);
    }
    assert.deepEqual(handled, ["runPluginCommand"], text);
  }
  assert.equal(h.calls.length, 3, "each line reached the plugin endpoint once");
});

test("a build without the plugin bridge skips the registry entry instead of failing the turn", () => {
  const h = harness({ bridge: false });
  assert.deepEqual(h.dispatch(), [
    { name: "runCdCommand", owner: true },
    { name: "runGitCommand", owner: true },
  ]);
});

test("send() consults the registry before preparing a turn", () => {
  const send = script.indexOf("async function send()");
  const dispatch = script.indexOf("for (const command of dispatchComposerCommands())", send);
  assert.ok(dispatch > 0, "send() must walk the composer registry");
  assert.ok(dispatch < script.indexOf("sid = await prepareTurnSession(draftSession, sendBase);", send), "the registry runs before the turn request");
});

test("the plugin output card keeps a monospace body", () => {
  assert.match(html, /\.msg\.plugin-output \.prog \{[^}]*font-family:ui-monospace/);
});
