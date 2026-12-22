// Run with: env NODE_OPTIONS= node --test src/bin/ai/serve/app_plan_card.test.cjs
// Exercise the shared renderer through live, replay and canonical adapters.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const html = fs.readFileSync(process.env.ASERVE_TEST_APP_HTML || path.join(__dirname, "app.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const css = html.match(/<style>([\s\S]*?)<\/style>/)[1];

function source(first, last) {
  const start = script.indexOf(first), end = script.indexOf(last, start);
  assert.ok(start >= 0 && end > start, "missing page source: " + first);
  return script.slice(start, end);
}
function harness({ phone = false, storage = new Map() } = {}) {
  function element(tag = "div") {
    let text = "";
    const listeners = new Map();
    const el = {
      tagName: tag.toUpperCase(), children: [], parentNode: null, className: "", dataset: {}, style: {}, hidden: false, open: false,
      get innerHTML() { throw new Error("plan content must use textContent"); },
      set innerHTML(_) { throw new Error("plan content must use textContent"); },
      get isConnected() {
        for (let node = this; node; node = node.parentNode) if (node === root) return true;
        return false;
      },
      get textContent() { return text + this.children.map((child) => child.textContent).join(""); },
      set textContent(value) { text = String(value); this.children.forEach((child) => { child.parentNode = null; }); this.children = []; },
      get lastElementChild() { return this.children.at(-1) || null; },
      get previousElementSibling() { return this.parentNode?.children[this.parentNode.children.indexOf(this) - 1] || null; },
      get nextElementSibling() { return this.parentNode?.children[this.parentNode.children.indexOf(this) + 1] || null; },
      appendChild(child) { return this.insertBefore(child, null); },
      insertBefore(child, anchor) {
        if (child === anchor) return child;
        for (let ancestor = this; ancestor; ancestor = ancestor.parentNode) assert.notEqual(ancestor, child, "DOM placement cannot create a cycle");
        assert.ok(!anchor || anchor.parentNode === this, "insertion anchor belongs to this owner");
        child.remove();
        const index = anchor ? this.children.indexOf(anchor) : this.children.length;
        this.children.splice(index, 0, child); child.parentNode = this; return child;
      },
      remove() { if (this.parentNode) this.parentNode.children = this.parentNode.children.filter((child) => child !== this); this.parentNode = null; },
      matches(selector) {
        if (selector.includes(",")) return selector.split(",").some((part) => this.matches(part.trim()));
        const tag = /^[\w-]+/.exec(selector)?.[0];
        return (!tag || this.tagName === tag.toUpperCase()) && [...selector.matchAll(/\.([\w-]+)/g)].every((match) => this.classList.contains(match[1]));
      },
      querySelectorAll(selector) { return this.children.flatMap((child) => [...(child.matches(selector) ? [child] : []), ...child.querySelectorAll(selector)]); },
      querySelector(selector) { return this.querySelectorAll(selector)[0] || null; },
      closest(selector) { for (let node = this; node; node = node.parentNode) if (node.matches(selector)) return node; return null; },
      addEventListener(type, fn) { listeners.set(type, (listeners.get(type) || []).concat(fn)); },
      fire(type) { for (const fn of listeners.get(type) || []) fn({ target: this }); },
    };
    el.classList = {
      contains: (name) => el.className.split(/\s+/).includes(name),
      add: (name) => { if (!el.classList.contains(name)) el.className = (el.className + " " + name).trim(); },
      remove: (name) => { el.className = el.className.split(/\s+/).filter((part) => part !== name).join(" "); },
    };
    return el;
  }
  const root = element(), context = vm.createContext({
    document: { createElement: element, hidden: false, body: root, addEventListener() {} },
    window: { addEventListener() {}, matchMedia: () => ({ matches: !phone }) }, MutationObserver: class { observe() {} },
    $: () => root, sessionId: "s", isPhoneLayout: () => phone,
    localStorage: { getItem: (key) => storage.get(key) || null, setItem: (key, value) => storage.set(key, value) },
    textOf: (text) => typeof text === "string" ? text : "", isRuntimeSyntheticUser: () => false,
    Date: { now: () => 1000 }, setInterval: () => 1, clearInterval() {},
    createTurnRateLine: () => () => {}, createOutputRateCounter: () => ({ text: () => "", counts: () => "", reset() {} }),
    createThinkingRateRecorder: () => ({ start() {}, close() {} }), statusRateText: (text) => text,
    closeThinkingPhase() {}, sealAnswerSegment() {}, mutateTranscript: (fn) => fn(), schedulePaint() {},
  });
  for (const [first, last] of [
    ["// BEGIN execution model", "// END execution model"], ["let lastFoldTap", "// The agent sends a phone action"],
    ["function toolArgsOf(", "const RATE_STORAGE ="], ["function addFold(", "// The three override picks"],
    ["function historyRowsOf(", "// A session the server reports as running"], ["function recoveredProgressView(", "function showEventWarning("],
  ]) vm.runInContext(source(first, last), context);
  vm.runInContext(source("  // BEGIN live event view", "  // END live event view")
    + '\nfunction liveTool(payload) { dispatchExecutionEvent("tool", payload, liveView, "live"); }', context);
  const messages = [];
  function emit(mode, name, args, output, extra = {}) {
    const argumentsText = typeof args === "string" ? args : JSON.stringify(args);
    const event = { id: "plan-call", name, arguments: argumentsText, output, phase: "finished", ok: true, ...extra };
    if (mode === "live") {
      context.activity ||= context.createLiveActivity(root, null); context.liveTool(JSON.stringify(event));
    } else if (mode === "replay") {
      context.view ||= context.recoveredProgressView("s"); context.handleReplayEvent("s", "tool", JSON.stringify(event), context.view);
    } else {
      messages.push({ role: "assistant", content: "", tool_calls: [{ id: event.id, function: { name, arguments: argumentsText } }] },
        { role: "tool", tool_call_id: event.id, content: output, ok: event.ok,
          output_truncated: event.output_truncated, arguments_truncated: event.arguments_truncated });
      root.textContent = "";
      const canonical = JSON.parse(JSON.stringify(messages));
      for (const row of context.historyRowsOf(canonical, canonical.length, true).rows) context.renderHistoryRow(row, root);
    }
    return root.querySelectorAll(".plan-card").at(-1);
  }
  return { root, context, emit, storage };
}
function row(step, action, status = "pending", extra = {}) { return { step, action, status, tool: "read_file", reason: "Reason for " + step, ...extra }; }
function headline(step) {
  const note = step.note?.trim();
  const suffix = step.status === "pending" ? note ? " (" + note + ")" : ""
    : " (" + step.status + (note ? ", note: " + note : "") + ")";
  return (step.parallelizable ? "  || " : "") + "Step " + step.step + ". [" + (step.tool ?? "unspecified") + "]"
    + (step.delegate ? " [delegate]" : "") + " " + step.action + suffix + "\n" + (step.reason ? "  Reason: " + step.reason + "\n" : "");
}
function progress(total, extra = {}) {
  const counts = { done: 0, running: 0, failed: 0, skipped: 0, ...extra };
  return "Progress: " + counts.done + "/" + total + " steps done"
    + ["running", "failed", "skipped"].filter((status) => counts[status]).map((status) => ", " + counts[status] + " " + status).join("") + ".\n";
}
function fullPlan(steps, summary = "Review the change") {
  const counts = Object.fromEntries(["done", "running", "failed", "skipped"].map((status) => [status, steps.filter((step) => step.status === status).length]));
  return (summary ? "Plan: " + summary + "\n" : "") + (Object.values(counts).some(Boolean) ? progress(steps.length, counts) : "")
    + "\n" + steps.map(headline).join("") + "\n---\n" + steps.length + " step(s) planned. Proceed to execute.\n";
}
function inputOf(steps, summary = "Review the change") { return { summary, steps: steps.map(({ status, note, ...step }) => step) }; }
function delta(steps, changed, summary = "Review the change") {
  const counts = Object.fromEntries(["done", "running", "failed", "skipped"].map((status) => [status, steps.filter((step) => step.status === status).length]));
  const failed = steps.filter((step) => step.status === "failed"), remaining = steps.filter((step) => ["pending", "running"].includes(step.status));
  return (summary ? "Plan: " + summary + "\n" : "") + (changed && ["done", "skipped"].includes(changed.status) ? headline(changed) : "")
    + progress(steps.length, counts) + (failed.length ? "Failed steps:\n" + failed.map(headline).join("") : "")
    + (remaining.length ? "Remaining steps:\n" + remaining.map(headline).join("") : "Remaining steps: none.\n");
}
function metadataLine(entries) { return "Plan metadata (caller-reported): " + JSON.stringify(entries) + "\n"; }
function updateSnapshot(steps, updates, { prefix = true, metadata = [] } = {}) {
  const counts = Object.fromEntries(["done", "running", "failed", "skipped"].map((status) => [status, steps.filter((step) => step.status === status).length]));
  const terminal = steps.filter((step) => ["done", "skipped"].includes(step.status)
    && (updates.some((update) => update.step === step.step) || metadata.some((entry) => entry.step === step.step && entry.verification?.gap?.trim())));
  const failed = steps.filter((step) => step.status === "failed"), remaining = steps.filter((step) => ["pending", "running"].includes(step.status));
  return "Plan: Review the change\n" + (prefix ? "Batch update: " + updates.length + " steps.\n" : "")
    + terminal.map(headline).join("") + progress(steps.length, counts)
    + (failed.length ? "Failed steps:\n" + failed.map(headline).join("") : "")
    + (remaining.length ? "Remaining steps:\n" + remaining.map(headline).join("") : "Remaining steps: none.\n")
    + (metadata.length ? metadataLine(metadata) : "");
}
function assertFallback(card, output) {
  assert.equal(card.dataset.state, "attention");
  assert.equal(card.querySelector(".plan-count"), null); assert.equal(card.querySelector(".plan-progress"), null);
  assert.equal(card.querySelectorAll(".plan-step").length, 0); assertRaw(card, output, true);
}
function assertRaw(card, output, open = false) {
  const details = card.parentNode.querySelector(".plan-raw");
  assert.equal(details.querySelector("summary").textContent, "Raw");
  assert.equal(details.open, open);
  assert.ok(details.querySelector(".prog").textContent.endsWith(output));
}

for (const phone of [false, true]) for (const mode of ["live", "replay", "history"]) {
  const label = mode + " phone=" + phone;
  test("complete persisted plan output uses the real tool footer, " + label, () => {
    const { args, output } = require("./fixtures/persisted_plan.json");
    const card = harness({ phone }).emit(mode, "plan", args, output);
    assert.equal(card.dataset.state, "pending");
    assert.equal(card.querySelector(".plan-count").textContent, "0/2");
    const rows = card.querySelectorAll(".plan-step");
    assert.deepEqual(rows.map((row) => row.dataset.step), ["1", "2"]);
    assert.equal(rows[0].querySelector(".plan-step-action").textContent, args.steps[0].action);
    assert.equal(rows[0].querySelector(".plan-step-acceptance").textContent, "Acceptance (caller-reported): Label located");
    assertRaw(card, output);
    const note = output.trimEnd().split("\n").at(-1);
    for (const invalid of [output.replace(note, note + " Extra text."), output + note + "\n", output + "Unknown footer\n",
      output.replace("\n\n" + note, "\nUnsupported footer\n\n" + note)]) {
      assertFallback(harness({ phone }).emit(mode, "plan", args, invalid), invalid);
    }
  });
  test("batch updates keep each target once, exact counts and caller-reported metadata, " + label, () => {
    const steps = [row(1, "Read", "done"), row(2, "Check", "failed"), row(3, "Inspect", "running"), row(4, "Report"), row(5, "Optional", "skipped")];
    const updates = [steps[2], steps[0], steps[1], steps[4]].map(({ step, status }) => ({ step, status }));
    const metadata = [
      { step: 1, acceptance: "Source read", verification: { status: "verified", evidence: "Inspected source" } },
      { step: 2, verification: { status: "partial", gap: "Test failed" } },
      { step: 3, verification: { status: "unverified" } },
      { step: 5, verification: { status: "not_applicable", gap: "Not executed" } },
    ];
    for (const prefix of [true, false]) {
      const h = harness({ phone }), output = updateSnapshot(steps, updates, { prefix, metadata });
      const card = h.emit(mode, "plan_update", { updates }, output), rows = card.querySelectorAll(".plan-step");
      assert.equal(card.querySelector(".plan-title").textContent, "Plan batch update");
      assert.equal(card.dataset.state, "failed"); assert.equal(card.querySelector(".plan-count").textContent, "1/5");
      assert.equal(card.querySelector(".plan-counts").textContent, "1 done · 1 running · 1 failed · 1 skipped");
      assert.equal(card.querySelector(".plan-hero").dataset.step, "3");
      assert.deepEqual(rows.map((line) => line.dataset.step), ["3", "1", "2", "5", "4"]);
      for (const entry of metadata) {
        const line = rows.find((line) => line.dataset.step === String(entry.step));
        assert.equal(line.querySelector(".plan-step-verification").textContent, "Verification (caller-reported): " + entry.verification.status);
        assert.equal(line.querySelector(".plan-step-verification").dataset.state, undefined, "verification must not acquire execution-success styling");
      }
      assert.equal(rows.find((line) => line.dataset.step === "1").querySelector(".plan-step-acceptance").textContent, "Acceptance (caller-reported): Source read");
      assert.equal(card.querySelector(".plan-hint").textContent, "Execution status is separate from caller-reported verification.");
      assertRaw(card, output);
    }
  });
  test("one-element batch preserves legacy single-step results without synthesizing metadata, " + label, () => {
    const changed = row(1, "Read", "done", { note: "Finished" }), steps = [changed, row(2, "Report")];
    const args = { step: 1, status: "done", note: "Finished", verification: { status: "verified", evidence: "Only arguments" } };
    const single = harness({ phone }).emit(mode, "plan_update", args, delta(steps, changed));
    const batch = harness({ phone }).emit(mode, "plan_update", { updates: [args] }, updateSnapshot(steps, [args]));
    for (const card of [single, batch]) {
      assert.equal(card.dataset.state, "pending"); assert.equal(card.querySelector(".plan-count").textContent, "1/2");
      assert.equal(card.querySelector(".plan-hero").dataset.step, "1");
      assert.equal(card.querySelector(".plan-step-note").textContent, "Finished");
      assert.equal(card.querySelector(".plan-step-metadata"), null, "arguments alone cannot establish returned verification");
      assert.deepEqual(card.querySelectorAll(".plan-step").map((line) => line.dataset.step), ["1", "2"]);
    }
  });
  test("completed and skipped verification gaps remain visible after all execution ends, " + label, () => {
    const steps = [row(1, "Earlier completion", "done"), row(2, "Skipped check", "skipped"), row(3, "Finish", "done")];
    const updates = [{ step: 3, status: "done" }], metadata = [
      { step: 1, verification: { status: "partial", gap: "Original symptom not reproduced" } },
      { step: 2, verification: { status: "not_applicable", gap: "Requires user confirmation" } },
      { step: 3, verification: { status: "verified", evidence: "Named local test passed" } },
    ];
    for (const batch of [false, true]) {
      const h = harness({ phone }), output = updateSnapshot(steps, updates, { prefix: batch, metadata });
      const card = h.emit(mode, "plan_update", batch ? { updates } : updates[0], output);
      assert.equal(card.dataset.state, "done"); assert.equal(card.querySelector(".plan-count").textContent, "2/3");
      assert.deepEqual(card.querySelectorAll(".plan-step").map((line) => line.dataset.step), ["3", "1", "2"]);
      assert.deepEqual(card.querySelectorAll(".plan-step-gap").map((line) => line.textContent), [
        "Verification gap (caller-reported): Original symptom not reproduced", "Verification gap (caller-reported): Requires user confirmation",
      ]);
      assert.equal(card.querySelector(".plan-message").textContent, "No remaining steps.");
      assert.ok(card.querySelector(".plan-hint").textContent.includes("separate")); assertRaw(card, output);
    }
  });
  test("update metadata preserves colliding note suffixes, " + label, async (t) => {
    for (const batch of [false, true]) for (const field of ["acceptance", "evidence", "gap"]) {
      await t.test((batch ? "batch" : "single") + " " + field, () => {
        const changed = row(1, "Read", "done", { note: "checked" });
        const companion = row(2, "Report", batch ? "running" : "pending", { note: batch ? "still checking" : "" });
        const updates = (batch ? [changed, companion] : [changed]).map(({ step, status, note }) => ({ step, status, note }));
        const value = 'Observed (done, note: checked)\n"quoted" \\ <img src=x onerror=alert(1)>';
        const entry = field === "acceptance" ? { step: 1, acceptance: value }
          : { step: 1, verification: { status: "partial", [field]: value } };
        const output = updateSnapshot([changed, companion], updates, { prefix: batch, metadata: [entry] });
        const h = harness({ phone }), card = h.emit(mode, "plan_update", batch ? { updates } : updates[0], output);
        assert.equal(card.dataset.state, batch ? "running" : "pending");
        assert.equal(card.querySelector(".plan-count").textContent, "1/2");
        assert.deepEqual(card.querySelectorAll(".plan-step").map((line) => line.dataset.step), ["1", "2"]);
        const hero = card.querySelector(".plan-hero");
        assert.equal(hero.dataset.state, "done"); assert.equal(hero.querySelector(".plan-step-note").textContent, "checked");
        const prefix = { acceptance: "Acceptance", evidence: "Evidence", gap: "Verification gap" }[field];
        assert.equal(hero.querySelector(".plan-step-" + field).textContent, prefix + " (caller-reported): " + value);
        if (field !== "acceptance") assert.equal(hero.querySelector(".plan-step-verification").textContent, "Verification (caller-reported): partial");
        assert.equal(h.root.querySelectorAll("img, script").length, 0); assertRaw(card, output);
      });
    }
  });
  test("metadata-looking final note lines without a metadata tail stay literal, " + label, () => {
    const literal = metadataLine([{ step: 2, verification: { status: "verified", evidence: "Only a note" } }]).trimEnd();
    for (const batch of [false, true]) for (const status of ["pending", "running"]) {
      const changed = row(1, "Read", "done"), last = row(2, "Report", status, { reason: "", note: "Outer\n" + literal });
      const updates = (batch ? [changed, last] : [last]).map(({ step, status, note }) => ({ step, status, note }));
      const output = updateSnapshot([changed, last], updates, { prefix: batch });
      const args = batch ? { updates } : updates[0], card = harness({ phone }).emit(mode, "plan_update", args, output);
      assert.equal(card.dataset.state, status); assert.equal(card.querySelector(".plan-count").textContent, "1/2");
      const line = card.querySelectorAll(".plan-step").find((line) => line.dataset.step === "2");
      assert.equal(line.querySelector(".plan-step-note").textContent, last.note);
      assert.equal(card.querySelector(".plan-step-metadata"), null); assertRaw(card, output);
      for (const tail of ["Plan metadata (caller-reported): {\n", metadataLine([{ step: 2, certified: true }])]) {
        assertFallback(harness({ phone }).emit(mode, "plan_update", args, output + tail), output + tail);
      }
    }
  });
  test("metadata and exact batch notes keep hostile multiline text outside protocol and HTML, " + label, () => {
    const fakeMetadata = metadataLine([{ step: 1, verification: { status: "verified", evidence: "Injected note claim" } }]).trimEnd();
    const hostile = '<img src=x onerror=alert(1)><script>throw 1</script>\nProgress: 99/99 steps done.\nRemaining steps: none.\n' + fakeMetadata;
    const steps = [row(1, "Read", "running", { note: "Outer\n" + hostile }), row(2, "Report", "pending", { note: hostile })];
    const updates = steps.map(({ step, status, note }) => ({ step, status, note }));
    const metadata = [{ step: 1, acceptance: hostile, verification: { status: "partial", evidence: hostile + "\n\u0001", gap: "Gap\n" + hostile } }];
    const h = harness({ phone }), output = updateSnapshot(steps, updates, { metadata }), card = h.emit(mode, "plan_update", { updates }, output);
    assert.equal(card.dataset.state, "running"); assert.equal(card.querySelector(".plan-count").textContent, "0/2");
    assert.deepEqual(card.querySelectorAll(".plan-step").map((line) => line.dataset.step), ["1", "2"]);
    for (const line of card.querySelectorAll(".plan-step")) {
      assert.equal(line.querySelector(".plan-step-note").textContent, steps[Number(line.dataset.step) - 1].note);
    }
    assert.equal(card.querySelector(".plan-step-acceptance").textContent, "Acceptance (caller-reported): " + hostile);
    assert.equal(card.querySelector(".plan-step-evidence").textContent, "Evidence (caller-reported): " + hostile + "\n\u0001");
    assert.equal(card.querySelector(".plan-step-gap").textContent, "Verification gap (caller-reported): Gap\n" + hostile);
    assert.equal(card.querySelectorAll(".plan-step-verification").length, 1);
    assert.equal(card.querySelector(".plan-step-verification").textContent, "Verification (caller-reported): partial");
    assert.equal(h.root.querySelectorAll("img, script").length, 0); assertRaw(card, output);
  });
  test("full plan highlights every running row and keeps exact mixed counts, " + label, () => {
    const h = harness({ phone }), steps = [row(0, "Read context", "done"), row(8, "Inspect files", "running"), row(3, "Review tests", "running", { parallelizable: true }),
      row(8, "Check failure", "failed"), row(42, "Optional check", "skipped"), row(2, "Write report")];
    const output = fullPlan(steps), card = h.emit(mode, "plan", inputOf(steps), output);
    assert.equal(card.querySelector(".plan-count").textContent, "1/6");
    assert.equal(card.dataset.state, "failed");
    const rows = card.querySelectorAll(".plan-step");
    assert.deepEqual(rows.map((line) => line.dataset.state), steps.map((step) => step.status));
    assert.equal(rows.filter((line) => line.dataset.state === "running").length, 2);
    for (const [index, line] of rows.entries()) {
      assert.equal(line.querySelector(".plan-step-action").textContent, steps[index].action);
      assert.equal(Boolean(line.querySelector(".plan-step-reason")), ["running", "failed"].includes(steps[index].status));
      if (line.dataset.state === "running") assert.equal(line.querySelector(".work-status").textContent, "running");
    }
    const segments = card.querySelectorAll(".plan-progress-segment");
    assert.deepEqual(segments.map((segment) => segment.dataset.state), ["done", "running", "failed", "skipped"]);
    for (const [index, expected] of [100 / 6, 100 / 3, 100 / 6, 100 / 6].entries()) {
      assert.ok(Math.abs(Number.parseFloat(segments[index].style.width) - expected) < 1e-10, "progress segment must match the result count");
    }
    assert.equal(card.querySelector(".plan-counts").textContent, "1 done · 2 running · 1 failed · 1 skipped · 1 pending");
    assertRaw(card, output);
  });
  test("full plan metadata matches exact acceptance while control-looking prose stays literal, " + label, () => {
    const literal = metadataLine([{ step: 2, acceptance: "Literal, not metadata" }]).trimEnd();
    const acceptance = '<svg onload=alert(1)>Acceptance</svg>\nStep 8. [none] literal\n' + literal;
    const steps = [row(1, "Inspect\n" + literal, "running", { acceptance, reason: "Why\n" + literal, note: "Note\n" + literal }), row(2, "Finish")];
    const metadata = [{ step: 1, acceptance, verification: { status: "unverified", gap: "No runtime test\n" + literal } }];
    const h = harness({ phone }), output = fullPlan(steps) + metadataLine(metadata), card = h.emit(mode, "plan", inputOf(steps), output);
    assert.equal(card.dataset.state, "running"); assert.equal(card.querySelector(".plan-count").textContent, "0/2");
    assert.equal(card.querySelectorAll(".plan-step").length, 2);
    assert.equal(card.querySelector(".plan-step-action").textContent, steps[0].action);
    assert.equal(card.querySelector(".plan-step-note").textContent, steps[0].note);
    assert.equal(card.querySelector(".plan-step-reason").textContent, "Reason: " + steps[0].reason);
    assert.equal(card.querySelector(".plan-step-acceptance").textContent, "Acceptance (caller-reported): " + acceptance);
    assert.equal(card.querySelector(".plan-step-gap").textContent, "Verification gap (caller-reported): No runtime test\n" + literal);
    assert.equal(h.root.querySelectorAll("svg, img, script").length, 0); assertRaw(card, output);
    const legacyOutput = fullPlan(steps), legacy = harness({ phone }).emit(mode, "plan", inputOf(steps), legacyOutput);
    assert.equal(legacy.querySelector(".plan-step-metadata"), null, "a legacy result must not invent an acceptance confirmation");
    assert.equal(legacy.querySelector(".plan-count").textContent, "0/2"); assertRaw(legacy, legacyOutput);
  });
  test("invalid, duplicate and mixed-shape batch targets stay raw without speculative status, " + label, () => {
    const steps = [row(1, "Read", "done")], valid = [{ step: 1, status: "done" }], output = updateSnapshot(steps, valid);
    const invalidArgs = [
      { updates: [] }, { updates: null }, { updates: {} }, { updates: [null] },
      { updates: [valid[0], valid[0]] }, { updates: [{ step: -1, status: "done" }] },
      { updates: [{ step: Number.MAX_SAFE_INTEGER + 1, status: "done" }] }, { updates: [{ step: "1", status: "done" }] },
      { updates: [{ step: 9, status: "done" }] }, { updates: [{ step: 1, status: "certified" }] },
      { updates: [{ step: 1, status: "done", note: 7 }] },
      { updates: [{ step: 1, status: "done", verification: { status: "verified", certified: true } }] },
      ...["step", "status", "note", "verification"].map((key) => ({ updates: valid, [key]: { step: 1, status: "done", note: "", verification: { status: "verified" } }[key] })),
      { updates: Array.from({ length: 21 }, (_, index) => ({ step: index + 1, status: "done" })) },
    ];
    for (const args of invalidArgs) assertFallback(harness({ phone }).emit(mode, "plan_update", args, output), output);
    for (const badOutput of [
      output.replace("Batch update: 1", "Batch update: 2"),
      output.replace("Progress: 1/1", "Progress: 2/1"),
      output.replace("Progress:", headline(steps[0]) + "Progress:"),
    ]) assertFallback(harness({ phone }).emit(mode, "plan_update", { updates: valid }, badOutput), badOutput);
    assertFallback(harness({ phone }).emit(mode, "plan_update", valid[0], output), output);
  });
  test("malformed, duplicate and unmatched metadata never creates rich progress or certified claims, " + label, () => {
    const changed = row(1, "Read", "done"), args = { updates: [{ step: 1, status: "done" }] }, output = updateSnapshot([changed], args.updates);
    const invalidMetadata = ["{", "[]", "{}", "[null]", JSON.stringify([{ step: -1 }]), JSON.stringify([{ step: 9 }]),
      JSON.stringify([{ step: 1 }, { step: 1 }]), JSON.stringify([{ step: 1, acceptance: 7 }]),
      JSON.stringify([{ step: 1, verification: { status: "certified" } }]),
      JSON.stringify([{ step: 1, verification: { status: "verified", certified: true } }]),
      JSON.stringify([{ step: 1, verification: { status: "verified", evidence: 7 } }]),
      JSON.stringify([{ step: 1, verification: [] }]), JSON.stringify([{ step: 1, certified: true }]),
    ];
    for (const value of invalidMetadata) {
      const badOutput = output + "Plan metadata (caller-reported): " + value + "\n";
      assertFallback(harness({ phone }).emit(mode, "plan_update", args, badOutput), badOutput);
    }
    const line = metadataLine([{ step: 1, verification: { status: "verified" } }]);
    for (const badOutput of [output + line + line, output.replace("Progress:", line + "Progress:")]) {
      assertFallback(harness({ phone }).emit(mode, "plan_update", args, badOutput), badOutput);
    }
    const omitted = updateSnapshot([changed, row(2, "Omitted completion", "done")], args.updates)
      + metadataLine([{ step: 2, verification: { status: "verified" } }]);
    assertFallback(harness({ phone }).emit(mode, "plan_update", args, omitted), omitted);
  });
  test("plan metadata rejects mismatched acceptance, ambiguous targets and malformed footer boundaries, " + label, () => {
    const steps = [row(1, "Read", "pending", { acceptance: "Expected acceptance" })], output = fullPlan(steps);
    for (const suffix of [metadataLine([{ step: 1, acceptance: "Different acceptance" }]),
      metadataLine([{ step: 9, acceptance: "Expected acceptance" }]), "Plan metadata (caller-reported): {\n", "Plan metadata (caller-reported):\n",
      metadataLine([{ step: 1, acceptance: "Expected acceptance" }]).repeat(2)]) {
      assertFallback(harness({ phone }).emit(mode, "plan", inputOf(steps), output + suffix), output + suffix);
    }
    const duplicate = [steps[0], row(1, "Duplicate legacy number", "pending", { acceptance: "Expected acceptance" })];
    const ambiguous = fullPlan(duplicate) + metadataLine([{ step: 1, acceptance: "Expected acceptance" }]);
    assertFallback(harness({ phone }).emit(mode, "plan", inputOf(duplicate), ambiguous), ambiguous);
  });
  test("all-pending full plan uses array length and keeps status-looking action prose, " + label, () => {
    const h = harness({ phone }), steps = [row(9, "Read the file (running)"), row(9, "A second step"), row(0, "Finish")];
    const card = h.emit(mode, "plan", inputOf(steps), fullPlan(steps));
    assert.equal(card.dataset.state, "pending"); assert.equal(card.querySelector(".plan-count").textContent, "0/3");
    assert.ok(card.querySelectorAll(".plan-step").every((line) => line.dataset.state === "pending"));
    assert.equal(card.querySelector(".plan-step-action").textContent, steps[0].action);
    assert.equal(card.querySelectorAll(".plan-progress-segment").length, 0);
  });
  test("running delta promotes the changed step and never invents completed rows or pending counts, " + label, () => {
    const h = harness({ phone }), changed = row(3, "Inspect the implementation", "running", { note: "Use the full source (including notes)" });
    const steps = [row(1, "An omitted completion", "done"), row(2, "Another omitted completion", "done"), changed, row(4, "Write report")];
    const output = delta(steps, changed), card = h.emit(mode, "plan_update", { step: 3, status: "running", note: changed.note }, output);
    assert.equal(card.dataset.state, "running"); assert.equal(card.querySelector(".plan-count").textContent, "2/4");
    assert.equal(card.querySelector(".plan-hero").dataset.state, "running");
    assert.equal(card.querySelector(".plan-hero").querySelector(".plan-step-note").textContent, changed.note);
    assert.deepEqual(card.querySelectorAll(".plan-step").map((line) => line.dataset.step), ["3", "4"]);
    assert.equal(card.querySelector(".plan-counts").textContent, "2 done · 1 running");
    assert.ok(!card.textContent.includes("omitted completion")); assertRaw(card, output);
  });
  test("failed delta keeps failed and remaining work distinct with a transition warning, " + label, () => {
    const h = harness({ phone }), changed = row(1, "Retry the read", "running"), failed = row(2, "Check the failed command", "failed", { note: "Exit code 1" });
    const steps = [changed, failed, row(3, "Report")], warning = "Warning: step 1 was marked done, and is now running — this overrides a terminal status.";
    const card = h.emit(mode, "plan_update", { step: 1, status: "running" }, warning + "\n" + delta(steps, changed));
    assert.equal(card.dataset.state, "failed"); assert.equal(card.querySelector(".plan-warning").textContent, warning);
    assert.equal(card.querySelectorAll(".plan-group").length, 2);
    const failure = card.querySelectorAll(".plan-group").find((group) => group.dataset.state === "failed");
    assert.equal(failure.querySelector(".plan-step").dataset.state, "failed");
    assert.equal(failure.querySelector(".plan-step-reason").textContent, "Reason: " + failed.reason);
    assert.equal(card.querySelectorAll(".plan-step").filter((line) => line.dataset.step === "1").length, 1);
  });
  test("none remaining with failed work never claims success, " + label, () => {
    const h = harness({ phone }), changed = row(1, "Completed read", "done"), failed = row(2, "Still failed", "failed");
    const card = h.emit(mode, "plan_update", { step: 1, status: "done" }, delta([changed, failed], changed));
    assert.equal(card.dataset.state, "failed"); assert.equal(card.querySelector(".plan-count").textContent, "1/2");
    assert.equal(card.querySelector(".plan-message").textContent, "No remaining steps · failed steps need attention.");
    assert.equal(card.querySelector(".plan-hero").dataset.state, "done");
    assert.equal(card.querySelectorAll(".plan-step").filter((line) => line.dataset.state === "running").length, 0);
  });
  test("a changed failed step is a failed hero even with no remaining work, " + label, () => {
    const h = harness({ phone }), changed = row(1, "Read failed", "failed", { note: "Permission denied" });
    const card = h.emit(mode, "plan_update", { step: 1, status: "failed", note: changed.note }, delta([changed], changed));
    assert.equal(card.dataset.state, "failed"); assert.equal(card.querySelector(".plan-hero").dataset.state, "failed");
    assert.equal(card.querySelector(".plan-hero").querySelector(".plan-step-note").textContent, changed.note);
    assert.equal(card.querySelector(".plan-message").textContent, "No remaining steps · failed steps need attention.");
    assert.equal(card.querySelectorAll(".plan-step").length, 1);
  });
  test("all-complete delta displays a done hero without inventing old completions, " + label, () => {
    const h = harness({ phone }), changed = row(2, "Finish report", "done", { note: "Verified" });
    const card = h.emit(mode, "plan_update", { step: 2, status: "done", note: "Verified" }, delta([row(1, "Old completion", "done"), changed], changed));
    assert.equal(card.dataset.state, "done"); assert.equal(card.querySelector(".plan-count").textContent, "2/2");
    assert.equal(card.querySelectorAll(".plan-step").length, 1); assertRaw(card, delta([row(1, "Old completion", "done"), changed], changed));
  });
  for (const output of ["Error: bad request", "No active plan in this session. Call `plan` first.", "Step 7 not found in the active plan.\n" + fullPlan([row(1, "Done", "done")]), "Unknown result format", "Progress: 9/2 steps done.\nRemaining steps: none."]) {
    test("plan fallback retains visible raw bytes and no speculative progress, " + label + " " + output.split("\n")[0], () => {
      const h = harness({ phone }), card = h.emit(mode, "plan_update", { step: 7, status: "done" }, output);
      assert.ok(["attention", "failed"].includes(card.dataset.state));
      assert.equal(card.querySelector(".plan-count"), null); assert.equal(card.querySelector(".plan-progress"), null);
      assert.equal(card.querySelectorAll(".plan-step").length, 0); assertRaw(card, output, true);
    });
  }
  for (const flag of ["output_truncated", "arguments_truncated"]) test("truncated flags suppress totals and completion claims, " + label + " " + flag, () => {
    const h = harness({ phone }), steps = [row(1, "Done", "done")], output = fullPlan(steps);
    const card = h.emit(mode, "plan", inputOf(steps), output, { [flag]: true });
    assert.equal(card.querySelector(".plan-count"), null); assert.equal(card.querySelector(".plan-progress"), null);
    assert.ok(card.querySelector(".plan-hint").textContent.includes("truncated")); assert.notEqual(card.dataset.state, "done");
  });
  test("long CJK actions and multiline field-looking prose stay exact and cannot inject HTML, " + label, () => {
    const h = harness({ phone }), action = "审查文档读取流程并核对当前进度".repeat(180)
      + '\nStep 2. [read_file] Literal inside the action (running)\nReason: Literal reason\n<img src=x onerror=alert(1)><script>throw 1</script>';
    const steps = [row(1, action, "running", { reason: "检查原始内容\nStep 2. [none] Literal reason line", note: "运行中\nRemaining steps: none." }), row(2, "Finish")];
    const output = fullPlan(steps), card = h.emit(mode, "plan", inputOf(steps), output);
    assert.equal(card.querySelector(".plan-count").textContent, "0/2");
    assert.equal(card.querySelector(".plan-step-action").textContent, action);
    assert.equal(card.querySelectorAll(".plan-step").length, 2);
    assert.equal(h.root.querySelectorAll("img, script").length, 0); assertRaw(card, output);
    assert.equal(Boolean(card.querySelector(".plan-hint")), false, "full history is parsed before the ordinary output cap");
  });
  test("exact delta notes protect embedded structural markers, " + label, () => {
    const h = harness({ phone }), changed = row(1, "Review the source", "running", { note: "第一行\nStep 5. [none] literal\nProgress: 9/9 steps done.\nRemaining steps: none." });
    const card = h.emit(mode, "plan_update", { step: 1, status: "running", note: changed.note }, delta([changed, row(2, "Report")], changed));
    assert.equal(card.dataset.state, "running"); assert.equal(card.querySelector(".plan-step-note").textContent, changed.note);
    assert.equal(card.querySelectorAll(".plan-step").length, 2);
  });
  test("ambiguous multiline delta falls back without applying requested state, " + label, () => {
    const h = harness({ phone }), changed = row(1, "First line\nSecond line", "running");
    const output = delta([changed], changed), card = h.emit(mode, "plan_update", { step: 1, status: "running" }, output);
    assert.equal(card.querySelector(".plan-count"), null); assert.equal(card.querySelectorAll(".plan-step").length, 0);
    assertRaw(card, output, true);
  });
  test("another step's multiline note cannot swap the running highlight onto literal action text, " + label, () => {
    for (const continuation of ["Reason: y", "  Reason: y"]) {
      const h = harness({ phone }), args = { step: 3, status: "done", note: "" };
      const output = [
        "Step 3. [none] Finish (done)",
        "Progress: 1/3 steps done, 1 running.",
        "Remaining steps:",
        "Step 1. [none] Read (running)",
        "Step 2. [none] Inspect (running, note: x",
        continuation + ")",
        "",
      ].join("\n");
      const result = h.context.projectPlanTool({ function: { name: "plan_update", arguments: JSON.stringify(args) } }, output);
      assert.equal(result.fallback, true, "an unknown multiline note must not downgrade its running row to pending");
      assert.equal(result.counts, null, "matching aggregate counts cannot validate a swapped status");
      const card = h.emit(mode, "plan_update", args, output);
      assert.equal(card.querySelectorAll(".plan-step").length, 0, "raw fallback must not retain a running highlight on step 1");
      assert.equal(card.querySelector(".plan-count"), null); assertRaw(card, output, true);
    }
  });
  test("an unindented Reason action continuation is ambiguous rather than a reason field, " + label, () => {
    const h = harness({ phone }), args = { step: 2, status: "done", note: "" };
    const output = [
      "Step 2. [none] Finish (done)",
      "Progress: 1/2 steps done.",
      "Remaining steps:",
      "Step 1. [none] Inspect",
      "Reason: literal action continuation",
      "",
    ].join("\n");
    const result = h.context.projectPlanTool({ function: { name: "plan_update", arguments: JSON.stringify(args) } }, output);
    assert.equal(result.fallback, true, "a literal continuation cannot become producer metadata");
    const card = h.emit(mode, "plan_update", args, output);
    assert.equal(card.querySelectorAll(".plan-step").length, 0); assertRaw(card, output, true);
  });
  test("a status on an indented action continuation cannot validate a swapped running row, " + label, () => {
    const h = harness({ phone }), args = { step: 3, status: "done", note: "" };
    const output = [
      "Step 3. [none] Finish (done)",
      "Progress: 1/3 steps done, 1 running.",
      "Remaining steps:",
      "Step 1. [none] Read (running)",
      "Step 2. [none] Inspect",
      "  Reason: literal action continuation (running)",
      "",
    ].join("\n");
    const result = h.context.projectPlanTool({ function: { name: "plan_update", arguments: JSON.stringify(args) } }, output);
    assert.equal(result.fallback, true, "a continuation's status suffix leaves the action boundary ambiguous");
    assert.equal(result.counts, null);
    const card = h.emit(mode, "plan_update", args, output);
    assert.equal(card.querySelectorAll(".plan-step").length, 0); assertRaw(card, output, true);
  });
  test("exact plan arguments still preserve status-looking actions and multiline note/reason prose, " + label, () => {
    const h = harness({ phone }), steps = [
      row(1, "Read (running)", "pending", { tool: "none", reason: "" }),
      row(2, "Inspect\nReason: literal action continuation", "running", { tool: "none", reason: "Actual reason", note: "x\nReason: y" }),
      row(3, "Finish", "done", { tool: "none", reason: "" }),
    ];
    const output = fullPlan(steps), card = h.emit(mode, "plan", inputOf(steps), output);
    const rows = card.querySelectorAll(".plan-step");
    assert.deepEqual(rows.map((line) => line.dataset.state), ["pending", "running", "done"]);
    assert.equal(rows[0].querySelector(".plan-step-action").textContent, "Read (running)");
    assert.equal(rows[1].querySelector(".plan-step-action").textContent, steps[1].action);
    assert.equal(rows[1].querySelector(".plan-step-note").textContent, steps[1].note);
    assert.equal(rows[1].querySelector(".plan-step-reason").textContent, "Reason: Actual reason");
    assert.equal(card.querySelector(".plan-count").textContent, "1/3"); assertRaw(card, output);
  });
}

for (const mode of ["live", "replay"]) test("started plans prepare quietly and finished results retain fold/raw nodes, " + mode, () => {
  const h = harness(), steps = [row(1, "Inspect")], args = inputOf(steps);
  const card = h.emit(mode, "plan", args, "", { phase: "started" }), outer = card.parentNode, raw = outer.querySelector(".plan-raw"), body = raw.querySelector(".prog");
  assert.equal(card.dataset.state, "preparing"); assert.equal(card.querySelector(".plan-step").dataset.state, "pending");
  outer.open = true; outer.fire("toggle"); raw.open = true; raw.fire("toggle");
  const finished = h.emit(mode, "plan", args, fullPlan(steps));
  assert.equal(finished, card); assert.equal(card.parentNode, outer); assert.equal(outer.open, true);
  assert.equal(outer.querySelector(".plan-raw"), raw); assert.equal(raw.querySelector(".prog"), body); assert.equal(raw.open, true);
});
for (const mode of ["live", "replay"]) test("started updates do not apply a requested status before the finished result, " + mode, () => {
  const h = harness(), args = { step: 1, status: "done", note: "Verified" };
  const card = h.emit(mode, "plan_update", args, "", { phase: "started" });
  assert.equal(card.dataset.state, "preparing"); assert.equal(card.querySelectorAll(".plan-step").length, 0);
  assert.equal(card.querySelector(".plan-count"), null);
  const changed = row(1, "Finish", "done", { note: "Verified" });
  h.emit(mode, "plan_update", args, delta([changed], changed));
  assert.equal(card.dataset.state, "done"); assert.equal(card.querySelector(".plan-hero").dataset.state, "done");
});
test("interrupted live updates cannot leave a preparing or running plan preview behind", () => {
  const h = harness(), card = h.emit("live", "plan_update", { step: 1, status: "running" }, "", { phase: "started" });
  h.context.activity.finish("interrupted");
  assert.equal(card.dataset.state, "attention"); assert.ok(card.textContent.includes("interrupted"));
  assert.equal(card.querySelector(".plan-progress"), null); assert.equal(card.parentNode.querySelector(".plan-raw").open, true);
});
test("plan raw disclosure choices survive canonical reconstruction", () => {
  const steps = [row(1, "Inspect")], h = harness(), args = inputOf(steps), output = fullPlan(steps);
  const card = h.emit("history", "plan", args, output), raw = card.parentNode.querySelector(".plan-raw");
  card.parentNode.open = true; card.parentNode.fire("toggle"); raw.open = true; raw.fire("toggle");
  const cold = harness({ storage: new Map(h.storage) }), restored = cold.emit("history", "plan", args, output);
  assert.equal(restored.parentNode.open, true); assert.equal(restored.parentNode.querySelector(".plan-raw").open, true);
});
for (const phone of [false, true]) test(`replay groups a collapsed stored plan with Raw still open (phone=${phone})`, () => {
  const h = harness({ phone }), { context, root } = h, steps = [row(1, "Inspect")];
  h.emit("history", "read_file", {}, "Previous result", { id: "previous" });
  const card = h.emit("history", "plan", inputOf(steps), fullPlan(steps));
  const outer = card.parentNode, plan = outer.parentNode, raw = plan.querySelector(".plan-raw");
  context.executionGroupsFor(root, true).sync();
  const group = root.querySelector(".execution-group"), items = group.querySelector(".execution-items");
  const [previous] = items.children;
  assert.equal(plan.parentNode, root, "the latest stored plan starts outside the group");
  outer.open = true; outer.fire("toggle"); raw.open = true; raw.fire("toggle");

  h.emit("replay", "read_file", {}, "First replay result", { id: "replayed" });
  const { box } = context.view, first = box.querySelector(".tool-activity");
  assert.equal(plan.parentNode, root, "the visible open plan stays outside the group");
  assert.equal(first.parentNode, box, "the latest replay result stays outside the group");

  outer.open = false; outer.fire("toggle");
  assert.deepEqual(items.children, [previous, plan], "closing the plan groups it immediately");
  assert.equal(raw.open, true, "grouping preserves the inner disclosure state");
  assert.equal(first.parentNode, box);

  h.emit("replay", "read_file", {}, "Latest replay result", { id: "latest" });
  assert.deepEqual(root.querySelectorAll(".execution-group"), [group]);
  assert.deepEqual(items.children, [previous, plan, first]);
  const [latest] = box.querySelectorAll(".tool-activity");
  assert.equal(latest.parentNode, box);
  assert.match(latest.textContent, /Latest replay result/);
});
test("malformed plan arguments and unknown progress labels produce safe raw fallbacks", () => {
  const h = harness();
  for (const argumentsText of ["{", "null", "[]", '{"steps":[null]}']) {
    const call = { function: { name: "plan", arguments: argumentsText } };
    assert.doesNotThrow(() => h.context.projectPlanTool(call, "Unrecognized output"));
    const result = h.context.projectPlanTool(call, "Unrecognized output");
    assert.equal(result.counts, null); assert.equal(result.fallback, true);
  }
  const result = h.context.projectPlanTool({ function: { name: "plan_update", arguments: "{}" } }, "Progress: 0/2 steps done, 2 pending.\nRemaining steps: none.");
  assert.equal(result.counts, null); assert.equal(result.fallback, true);
});
test("null optional plan-update fields are treated as omitted", () => {
  const h = harness(), steps = [row(1, "Read", "done"), row(2, "Report")], changed = steps[0];
  const single = h.emit("live", "plan_update",
    { updates: null, step: 1, status: "done", note: null, verification: null },
    delta(steps, changed));
  assert.equal(single.dataset.state, "pending");
  assert.equal(single.querySelector(".plan-title").textContent, "Plan update");
  assert.equal(single.querySelector(".plan-hero").dataset.step, "1");
  assert.equal(single.querySelector(".plan-count").textContent, "1/2");
  assert.equal(single.querySelector(".plan-step-verification"), null);

  const updates = [{ step: 1, status: "done", note: null, verification: null }];
  const batch = h.emit("live", "plan_update",
    { updates, step: null, status: null, note: null, verification: null },
    updateSnapshot(steps, updates));
  assert.equal(batch.dataset.state, "pending");
  assert.equal(batch.querySelector(".plan-title").textContent, "Plan batch update");
  assert.equal(batch.querySelector(".plan-hero").dataset.step, "1");
  assert.equal(batch.querySelector(".plan-count").textContent, "1/2");
});
test("explicitly capped history never claims a complete total", () => {
  const h = harness(), steps = [row(1, "Done", "done")];
  const result = h.context.projectPlanTool({ function: { name: "plan", arguments: JSON.stringify(inputOf(steps)) } }, fullPlan(steps), { historyCapped: true });
  assert.equal(result.truncated, true); assert.equal(result.counts, null); assert.notEqual(result.state, "done");
});
test("contradictory changed-step counts and empty groups stay raw without false status", () => {
  const h = harness(), args = { step: 1, status: "done" };
  for (const output of [
    "Step 1. [none] Done (done)\nProgress: 0/1 steps done.\nRemaining steps:\nStep 2. [none] Pending\n",
    "Step 1. [none] Done (done)\nProgress: 1/1 steps done.\nFailed steps:\nRemaining steps: none.\n",
    "Step 1. [none] Done (done)\nProgress: 1/1 steps done.\nRemaining steps:\n",
  ]) {
    const card = h.emit("live", "plan_update", args, output);
    assert.equal(card.dataset.state, "attention"); assert.equal(card.querySelector(".plan-count"), null);
    assert.equal(card.querySelectorAll(".plan-step").length, 0); assertRaw(card, output, true);
  }
});
test("plan styling uses theme tokens, clear running accents, compact progress and reduced motion", () => {
  assert.match(css, /\.plan-step\[data-state="running"\]\s*\{[^}]*var\(--acc\) 9%[^}]*border-inline-start-color:var\(--acc\)/);
  assert.match(css, /\.plan-step\[data-state="running"\] \.plan-step-action[^}]*font-weight:600/);
  assert.match(css, /\.plan-progress\s*\{[^}]*height:4px[^}]*border-radius:999px/);
  assert.match(css, /\.plan-step-action\s*\{[^}]*white-space:pre-wrap[^}]*overflow-wrap:anywhere/);
  assert.match(css, /\.plan-step\s*\{[^}]*minmax\(0,1fr\)/);
  assert.match(css, /@media \(prefers-reduced-motion:reduce\)\s*\{[^}]*\.plan-progress-segment\[data-state="running"\][^}]*animation:none/);
});
