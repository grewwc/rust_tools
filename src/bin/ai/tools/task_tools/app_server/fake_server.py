import json
import os
from pathlib import Path
import select
import sys
import uuid


backend, scenario, fixture_dir, *args = sys.argv[1:]
root = Path(fixture_dir)
trae = backend == "traecli"
if scenario == "serve-legacy":
    if args[0] == "app-server":
        if trae:
            assert "--session-source" in args, args
            print("error: unexpected argument '--session-source' found\n"
                  "\nUsage: traecli app-server [OPTIONS]", file=sys.stderr)
        else:
            print("unrecognized subcommand 'app-server'", file=sys.stderr)
        sys.exit(2)
    assert args[0] == "exec", args
    prompt = sys.stdin.read()
    with (root / "wire.jsonl").open("a") as log:
        log.write(json.dumps({"method": "exec", "prompt": prompt, "argv": args}) + "\n")
    for message in [
        {"type": "thread.started", "thread_id": (root / "thread-id").read_text().strip()},
        {"type": "turn.started"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "Legacy reply"}},
        {"type": "turn.completed"},
    ]:
        print(json.dumps(message), flush=True)
    sys.exit()

paginated = scenario in (
    "same-turn-paginated", "serve-deferred-unwritten-paginated", "serve-disconnect-output-paginated",
    "serve-disconnect-output-delta-paginated",
)
assert args == ["app-server", "--listen", "stdio://"] + (
    ["--session-source", "exec"] if trae else ["--disable", "multi_agent", "--disable", "multi_agent_v2"]
), args
assert os.environ["AI_AGENT_COMMAND"] == "1"
assert os.environ["APP_SERVER_FIXTURE_ENV"] == "inherited"

cwd = os.getcwd()
thread_id = "019b53f0-4331-7f61-b447-d1f86679d9e7"
other_thread = "019b53f0-4331-7f61-b447-d1f86679d9e8"
active = "active-turn"


def emit(message):
    print(json.dumps(message), flush=True)


def receive(method):
    frame = json.loads(sys.stdin.readline())
    assert frame["method"] in ((method,) if isinstance(method, str) else method), frame
    assert isinstance(frame["id"], int), frame
    assert set(frame) == {"id", "method", "params"}, frame
    return frame


def reply(request, result):
    emit({"id": request["id"], "result": result})


def fail(request, message, **data):
    emit({"id": request["id"], "error": {"code": -32600, "message": message, "data": data}})


def notify(method, **params):
    emit({"method": method, "params": params})


def turn(turn_id, status):
    return {"id": turn_id, "status": status, "items": [], "error": None}


def turn_event(method, turn_id, status, thread=None):
    notify(method, threadId=thread or thread_id, turn=turn(turn_id, status))


def event(method, **params):
    notify(method, threadId=thread_id, turnId=active, **params)


def usage(input_tokens, output_tokens, cached, reasoning):
    return {
        "inputTokens": input_tokens,
        "outputTokens": output_tokens,
        "cachedInputTokens": cached,
        "reasoningOutputTokens": reasoning,
        "totalTokens": input_tokens + output_tokens,
    }


def thread_result(model="fixture-default"):
    result = {
        "cwd": cwd,
        "sandbox": {"type": "dangerFullAccess"},
        "model": model,
        "thread": {"id": thread_id, "cwd": cwd, "ephemeral": False, "turns": []},
    }
    if not trae:
        result["thread"]["historyMode"] = "paginated" if paginated else "legacy"
    return result


def text_input(text):
    return {"type": "text", "text": text, "text_elements": []}


def image_input(name):
    return {"type": "localImage", "path": os.path.join(cwd, name)}


def serve_ok(request, item, turn_id=active):
    params = request["params"]
    result = {"turnId": turn_id}
    if trae:
        submission_id = params["submissionId"]
        assert uuid.UUID(submission_id).version == 4
        result["submissionResult"] = {
            "outcome": "steered",
            "submissionId": submission_id,
            "turnId": turn_id,
            "requestId": str(request["id"]),
            "inputOrigin": "human",
        }
    else:
        item["clientId"] = params["clientUserMessageId"]
    return result


def serve_fixture():
    global thread_id
    thread_id = (root / "thread-id").read_text().strip()
    opened = root / "opened"
    persisted = root / "persisted.json"
    wire = root / "wire.jsonl"
    note_number = 0

    def record(frame):
        with wire.open("a") as log:
            log.write(json.dumps(frame) + "\n")
        return frame

    def read(method):
        return record(receive(method))

    def read_steer(turn_id=active):
        nonlocal note_number
        note_number += 1
        request = read("turn/steer")
        params = request["params"]
        assert params["threadId"] == thread_id and params["expectedTurnId"] == turn_id
        item = {"type": "userMessage", "id": f"user-{note_number}", "content": params["input"]}
        result = serve_ok(request, item, turn_id)
        for value in params["input"]:
            if value["type"] == "localImage":
                assert Path(value["path"]).read_bytes() == b"fixture image"
        return request, item, result

    resumed = opened.exists()
    unwritten = scenario.startswith("serve-deferred-unwritten")
    output_disconnect = scenario.startswith("serve-disconnect-output")
    command_only = scenario == "serve-disconnect-output-command-only"
    summary_then_full = scenario == "serve-disconnect-output-summary-to-full"
    if scenario == "serve-missing-thread" and not resumed:
        rejected = read("thread/resume")
        assert rejected["params"]["threadId"] != thread_id
        fail(rejected, "no rollout found for thread id " + rejected["params"]["threadId"])
    thread = read("thread/resume" if resumed else "thread/start")
    assert thread["params"]["sandbox"] == "danger-full-access"
    assert thread["params"]["cwd"] == cwd
    assert thread["params"]["model"] == "fixture-model"
    if resumed:
        assert thread["params"]["threadId"] == thread_id
    opened.touch()
    reply(thread, thread_result("fixture-model"))

    if resumed and not (summary_then_full and (root / "confirmed-history").exists()) and (
        unwritten or output_disconnect or scenario in (
        "serve-disconnect", "serve-deferred-disconnect", "serve-reopen",
    )) and not trae:
        saved_turn = json.loads(persisted.read_text())
        if paginated:
            target = saved_turn["id"] if output_disconnect else None
            if target:
                turns = read("thread/turns/list")
                reply(turns, {"data": [saved_turn], "nextCursor": None})
            items = [{"turnId": saved_turn["id"], "item": item}
                     for item in reversed(saved_turn["items"])]
            page = read("thread/items/list")
            assert page["params"].get("turnId") == target
            reply(page, {"data": items[:2], "nextCursor": "older"})
            page = read("thread/items/list")
            assert page["params"]["cursor"] == "older" and page["params"].get("turnId") == target
            reply(page, {"data": items[2:], "nextCursor": None})
        else:
            request = read("thread/read")
            history = thread_result("fixture-model")
            if summary_then_full and not (root / "full-history").exists():
                assert saved_turn["items"][4]["type"] == "userMessage"
                saved_turn = {**saved_turn, "itemsView": "summary", "items": saved_turn["items"][:5]}
            elif summary_then_full:
                (root / "confirmed-history").touch()
            history["thread"]["turns"] = [saved_turn]
            reply(request, history)
        if scenario != "serve-reopen" and not (
            summary_then_full and (root / "next-submission").exists()
        ):
            sys.stdin.read()
            return

    if resumed:
        start = read("turn/start")
        turn_id = "resumed-turn"
        reply(start, {"turn": turn(turn_id, "inProgress")})
        turn_event("turn/started", turn_id, "inProgress")
        if scenario == "serve-steer-missing-submission-result":
            # Keep the resumed turn active across several steer polls.
            readable, _, _ = select.select([sys.stdin], [], [], 0.3)
            assert not readable, "unexpected request while steer delivery is pending"
        notify("item/completed", threadId=thread_id, turnId=turn_id,
               item={"type": "agentMessage", "id": "resumed-reply", "text": "Resumed reply"})
        note_count = {"serve-steer-method-missing": 2, "serve-missing-thread": 1}.get(scenario, 0)
        for index in range(1, note_count + 1):
            steer, item, result = read_steer(turn_id)
            reply(steer, result)
            if not trae:
                notify("item/started", threadId=thread_id, turnId=turn_id, item=item)
            notify("item/completed", threadId=thread_id, turnId=turn_id, item={
                "type": "agentMessage", "id": f"resumed-note-reply-{index}", "text": f"Accepted note {index}",
            })
        turn_event("turn/completed", turn_id, "completed")
        sys.stdin.read()
        return

    start = read("turn/start")
    assert start["params"]["threadId"] == thread_id
    assert start["params"]["effort"] == "high"
    for value in start["params"]["input"][1:]:
        assert value["type"] == "localImage" and Path(value["path"]).read_bytes() == b"fixture image"
    if scenario == "serve-missing-thread":
        # End the first turn before any queued note can be admitted.
        reply(start, {"turn": turn(active, "interrupted")})
        event("item/completed", item={"type": "agentMessage", "id": "preview", "text": "Preview 🧭"})
        sys.stdin.read()
        return
    turn_event("turn/started", active, "inProgress")
    start_result = {"turn": turn(active, "inProgress")}
    if trae or scenario != "serve-live":
        reply(start, start_result)
    if not command_only:
        event("item/agentMessage/delta", itemId="preview", delta="Preview ")
        event("item/agentMessage/delta", itemId="preview", delta="🧭")
        event("item/completed", item={"type": "agentMessage", "id": "preview", "text": "Preview 🧭"})
        event("item/started", item={"type": "commandExecution", "id": "cmd", "command": "printf preview"})
    (root / "preview").touch()

    if scenario == "serve-upload":
        turn_event("turn/completed", active, "completed")
        sys.stdin.read()
        return

    if scenario == "serve-stop":
        interrupt = read("turn/interrupt")
        assert interrupt["params"] == {"threadId": thread_id, "turnId": active}
        turn_event("turn/completed", active, "interrupted")
        reply(interrupt, {})
        sys.stdin.read()
        return

    if scenario == "serve-steer-method-missing":
        assert trae
        steer, _, _ = read_steer()
        emit({"id": steer["id"], "error": {"code": -32601, "message": "Method not found"}})
        turn_event("turn/completed", active, "completed")
        sys.stdin.read()
        return

    if scenario == "serve-steer-missing-submission-result":
        assert trae
        steer, _, _ = read_steer()
        reply(steer, {"turnId": active})
        event("item/completed", item={"type": "agentMessage", "id": "final", "text": "Final"})
        turn_event("turn/completed", active, "completed")
        for line in sys.stdin:
            record(json.loads(line))
        return

    if output_disconnect or scenario.startswith("serve-history-output"):
        assert not trae
        steer, note, result = read_steer()
        before = {"type": "agentMessage", "id": "before-note", "text": "Before admission"}
        after = {"type": "agentMessage", "id": "after-note", "text": "After steer 🚀"}
        activity = {"type": "commandExecution", "id": "after-tool", "command": "printf after"}
        prefix = []
        if not command_only:
            if "-delta" in scenario:
                event("item/agentMessage/delta", itemId=before["id"], delta=before["text"])
            else:
                event("item/completed", item=before)
            prefix = [
                {"type": "agentMessage", "id": "preview", "text": "Preview 🧭"},
                {"type": "commandExecution", "id": "cmd", "command": "printf preview"},
                before,
            ]
            if summary_then_full:
                prefix.append({"type": "commandExecution", "id": "before-tool", "command": "printf before"})
                event("item/started", item=prefix[-1])
        reply(steer, result)
        suffix = []
        if not command_only:
            event("item/completed", item=after)
            suffix.append(after)
        event("item/started", item=activity)
        history = {**turn(active, "completed"), "itemsView": "full", "items": [
            *prefix, note, *suffix, activity,
        ]}
        if scenario.endswith("-partial"):
            history["itemsView"] = "summary"
            history["items"] = history["items"][:-2]
        if output_disconnect:
            persisted.write_text(json.dumps(history))
        else:
            turn_event("turn/completed", active, "completed")
            lookup = read("thread/read")
            thread_history = thread_result("fixture-model")
            thread_history["thread"]["turns"] = [history]
            reply(lookup, thread_history)
            sys.stdin.read()
        return

    if scenario in ("serve-disconnect", "serve-reopen"):
        steer, item, _ = read_steer()
        history = {**turn(active, "interrupted"), "itemsView": "full", "items": [item]}
        persisted.write_text(json.dumps(history))
        if scenario == "serve-reopen":
            (root / "submitted").touch()
            sys.stdin.read()
        return

    if unwritten or scenario in ("serve-race", "serve-auth", "serve-deferred-disconnect",
                                 "serve-follow-up-steer", "serve-follow-up-history"):
        steer, _, result = read_steer()
        if scenario == "serve-auth":
            fail(steer, "Cannot obtain login state", status=401, reason="noActiveTurn")
            turn_event("turn/completed", active, "completed")
        else:
            turn_event("turn/completed", active, "completed")
            if trae:
                result["submissionResult"].update(outcome="rejected", rejectionKind="expectedTurnMismatch")
            reply(steer, result)
            if paginated:
                turns = read("thread/turns/list")
                reply(turns, {"data": [turn(active, "completed")], "nextCursor": None})
                page = read("thread/items/list")
                assert page["params"]["turnId"] == active
                reply(page, {"data": [], "nextCursor": None})
            elif not trae:
                lookup = read("thread/read")
                history = thread_result("fixture-model")
                history["thread"]["turns"] = [{**turn(active, "completed"), "itemsView": "full"}]
                reply(lookup, history)
            request = read("turn/start")
            next_turn = "queued-turn"
            assert request["params"]["input"] == steer["params"]["input"]
            item = {"type": "userMessage", "id": "queued-user", "content": request["params"]["input"]}
            result = {"turn": turn(next_turn, "inProgress")}
            if trae:
                assert request["params"]["submissionId"] != steer["params"]["submissionId"]
                submission = serve_ok(request, item, next_turn)["submissionResult"]
                result["submissionResult"] = {**submission, "outcome": "started"}
            else:
                assert request["params"]["clientUserMessageId"] == steer["params"]["clientUserMessageId"]
                serve_ok(request, item, next_turn)
            if unwritten:
                if "-acked" in scenario:
                    assert not trae and result["turn"]["items"] == []
                    reply(request, result)
                    turn_event("turn/started", next_turn, "inProgress")
                persisted.write_text(json.dumps({
                    **turn(active, "completed"),
                    "itemsView": "summary" if scenario.endswith("-partial") else "full",
                    "items": [{"type": "userMessage", "id": "explicit-input"}],
                }))
                return
            if scenario == "serve-deferred-disconnect":
                persisted.write_text(json.dumps({
                    **turn(next_turn, "interrupted"), "itemsView": "full", "items": [item],
                }))
                return
            reply(request, result)
            # A late start from the previous turn cannot claim the new turn.
            turn_event("turn/started", active, "inProgress")
            turn_event("turn/started", next_turn, "inProgress")
            if not trae and scenario != "serve-follow-up-history":
                notify("item/started", threadId=thread_id, turnId=next_turn, item=item)
            notify("item/completed", threadId=thread_id, turnId=next_turn,
                   item={"type": "agentMessage", "id": "queued-reply", "text": "Queued reply"})
            if scenario == "serve-follow-up-steer":
                (root / "follow-up-preview").touch()
                follow_up, item, response = read_steer(next_turn)
                notify("item/started", threadId=thread_id, turnId=next_turn, item=item)
                reply(follow_up, response)
                notify("item/completed", threadId=thread_id, turnId=next_turn,
                       item={"type": "agentMessage", "id": "steered-reply", "text": "Steered reply"})
            turn_event("turn/completed", next_turn, "completed")
            if scenario == "serve-follow-up-history":
                assert not trae
                lookup = read("thread/read")
                history = thread_result("fixture-model")
                history["thread"]["turns"] = [{
                    **turn(next_turn, "completed"), "itemsView": "full", "items": [item],
                }]
                reply(lookup, history)
        sys.stdin.read()
        return

    assert scenario == "serve-live", scenario
    for index in (1, 2, 3):
        steer, item, result = read_steer()
        if index == 1:
            event("item/started", item=item)
            reply(steer, result)
            if not trae:
                reply(start, start_result)
        else:
            reply(steer, result)
            event("item/started", item=item)
        event("item/completed", item=item)
        event("item/agentMessage/delta", itemId=f"reply-{index}", delta=f"Draft {index}")
        event("item/completed", item={
            "type": "agentMessage", "id": f"reply-{index}", "text": f"Reply {index} 🦀",
        })
        event("item/started", item={
            "type": "commandExecution", "id": f"cmd-{index}", "command": f"printf {index}",
        })
    event("thread/tokenUsage/updated", tokenUsage={
        "total": usage(10, 2, 1, 0), "last": usage(10, 2, 1, 0),
    })
    turn_event("turn/completed", active, "completed")
    for _ in range(2):
        event("thread/tokenUsage/updated", tokenUsage={
            "total": usage(20, 7, 3, 2), "last": usage(10, 5, 2, 2),
        })
    sys.stdin.read()


initialize = receive("initialize")
client = initialize["params"]["clientInfo"]
assert client["name"] == "a" and client["version"], client
assert set(initialize["params"]) == {"clientInfo"}, initialize
print(json.dumps({
    "id": initialize["id"],
    "error": {"code": -1, "message": "stderr-only diagnostic"},
}), file=sys.stderr, flush=True)
reply(initialize, {
    "userAgent": backend + "/fixture",
    "traeHome" if trae else "codexHome": os.path.dirname(cwd),
    "platformFamily": "unix",
    "platformOs": sys.platform,
})
assert json.loads(sys.stdin.readline()) == {"method": "initialized"}

if scenario.startswith("serve-"):
    serve_fixture()
    sys.exit()

if scenario == "resume-errors":
    requests = [
        ("no rollout found for thread id " + thread_id, {}),
        ("Cannot obtain login state", {"status": 401, "reason": "threadNotFound"}),
    ]
    for message, data in requests:
        fail(receive("thread/resume"), message, **data)
    for path, key, value in (
        ("thread", "id", other_thread),
        ("thread", "cwd", os.path.dirname(cwd)),
        ("sandbox", "type", "workspaceWrite"),
        ("thread", "ephemeral", True),
    ):
        wrong = thread_result()
        wrong[path][key] = value
        reply(receive("thread/resume"), wrong)
    sys.exit()


if scenario in ("eof", "malformed"):
    for method in ("first", "second"):
        receive(method)
    if scenario == "malformed":
        print("unexpected stdout", flush=True)
    sys.exit()


assert scenario in ("same-turn", "same-turn-paginated")
base_params = {
    "cwd": cwd,
    "sandbox": "danger-full-access",
    "approvalPolicy": "on-request",
    "config": {"sandbox_workspace_write": {
        "writable_roots": [os.path.join(os.path.dirname(cwd), "extra root")],
    }},
}
start_thread = receive("thread/start")
assert start_thread["params"] == {**base_params, "ephemeral": False}, start_thread
reply(start_thread, thread_result())
resume = receive("thread/resume")
resume_options = {"ephemeral": False} if trae else {"excludeTurns": True}
assert resume["params"] == {
    **base_params, **resume_options, "threadId": thread_id, "model": "fixture-model",
}, resume
resumed = thread_result("fixture-model")
if trae:
    resumed["tokenUsage"] = {"total": usage(10, 2, 1, 0), "last": usage(10, 2, 1, 0)}
reply(resume, resumed)

start = receive("turn/start")
assert start["params"] == {
    "threadId": thread_id,
    "input": [text_input("  first prompt\n🌱 "), image_input("initial image.png")],
    "effort": "high",
}, start
start_result = {"turn": turn(active, "inProgress")}
if trae:
    reply(start, start_result)
turn_event("turn/started", active, "inProgress")
event("item/agentMessage/delta", itemId="agent", delta="Draft 🦀")

# A server request may reuse the numeric ID of a pending client request.
emit({"id": start["id"], "method": "item/commandExecution/requestApproval", "params": {}})
assert json.loads(sys.stdin.readline()) == {"id": start["id"], "result": {"decision": "decline"}}
command = {"type": "commandExecution", "id": "cmd", "command": "printf preview"}
event("item/started", item={**command, "status": "inProgress"})
event("item/completed", item={**command, "status": "failed", "exitCode": 2})
event("item/started", item={
    "type": "fileChange", "id": "file",
    "changes": [{"path": os.path.join(cwd, "file.txt")}],
})
event("item/completed", item={
    "type": "mcpToolCall", "id": "mcp", "server": "fixture", "tool": "read", "status": "failed",
})

items = []
attempts = set()
for index in (1, 2):
    steer = receive("turn/steer")
    input_items = [text_input("duplicate text")]
    if index == 2:
        input_items.append(image_input("note 🦀.png"))
    expected = {"threadId": thread_id, "expectedTurnId": active, "input": input_items}
    item = {"type": "userMessage", "id": f"user-{index}", "content": input_items}
    result = {"turnId": active}
    if trae:
        submission = steer["params"]["submissionId"]
        assert uuid.UUID(submission).version == 4 and submission not in attempts, steer
        attempts.add(submission)
        expected["submissionId"] = submission
        result["submissionResult"] = {
            "outcome": "steered",
            "submissionId": submission,
            "turnId": active,
            "inputOrigin": "human",
            "requestId": str(steer["id"]),
        }
    else:
        expected["clientUserMessageId"] = f"delivery-{index}"
        item["clientId"] = expected["clientUserMessageId"]
    assert steer["params"] == expected, steer
    items.append(item)
    if index == 1:
        event("item/started", item=item)
        reply(steer, result)
    else:
        reply(steer, result)
        event("item/started", item=item)
    if not trae and index == 1:
        reply(start, start_result)

if trae:
    event("queue/status", operation="contextCompaction", state="queued")
    event("queue/status", operation="contextCompaction", state="ready")
event("item/started", item={"type": "contextCompaction", "id": "compact"})
event("thread/compacted")
event("error", error={"message": "fixture transient error"}, willRetry=True)
event("item/completed", item={"type": "agentMessage", "id": "agent", "text": "Final 🌱"})
event("thread/tokenUsage/updated", tokenUsage={
    "total": usage(20, 4, 2, 1), "last": usage(10, 2, 1, 1),
})
event("thread/tokenUsage/updated", tokenUsage={
    "total": usage(32, 9, 5, 3), "last": usage(12, 5, 3, 2),
})
turn_event("turn/completed", active, "failed", other_thread)
turn_event("turn/completed", "other-turn", "completed")
turn_event("turn/completed", active, "completed")

if scenario == "same-turn-paginated":
    params = {"threadId": thread_id, "turnId": active, "sortDirection": "desc", "limit": 64}
    def completed_turn_page():
        turns = receive("thread/turns/list")
        assert turns["params"] == {key: value for key, value in params.items() if key != "turnId"}
        reply(turns, {"data": [turn(active, "completed")]})

    for _ in range(3):
        completed_turn_page()
        page = receive("thread/items/list")
        assert page["params"] == params, page
        reply(page, {
            "data": [{
                "turnId": "other-turn",
                "item": {"type": "userMessage", "id": "other", "clientId": "wrong-turn"},
            }],
            "nextCursor": "next",
        })
        page = receive("thread/items/list")
        assert page["params"] == {**params, "cursor": "next"}, page
        reply(page, {
            "data": [{"turnId": active, "item": item} for item in reversed(items)],
            "nextCursor": None,
        })
    completed_turn_page()
    for request_params in (params, {**params, "cursor": "next"}):
        page = receive("thread/items/list")
        assert page["params"] == request_params, page
        reply(page, {"data": [], "nextCursor": "next"})
elif not trae:
    history = thread_result()
    history["thread"]["turns"] = [
        {"id": active, "items": items, "status": "completed", "itemsView": "full"},
        {"id": "other-turn", "items": [{"type": "userMessage", "id": "other", "clientId": "wrong-turn"}]},
    ]
    for _ in range(3):
        read = receive("thread/read")
        assert read["params"] == {"threadId": thread_id, "includeTurns": True}, read
        reply(read, history)

second = receive("turn/start")
assert second["params"] == {"threadId": thread_id, "input": [text_input("interrupt me")]}, second
reply(second, {"turn": turn("second-turn", "inProgress")})
turn_event("turn/started", "second-turn", "inProgress")
interrupt = receive("turn/interrupt")
assert interrupt["params"] == {"threadId": thread_id, "turnId": "second-turn"}, interrupt
turn_event("turn/completed", "second-turn", "interrupted")
reply(interrupt, {})
