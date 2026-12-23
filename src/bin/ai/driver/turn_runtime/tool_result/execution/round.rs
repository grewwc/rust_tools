//! Tool-call round orchestration: read-only suppression, duplicate-call
//! uniquification, and round-level execution.

use super::*;

/// Compatibility entry point for single-round tests. Production passes the same
/// turn-owned gate to every invocation of `handle_tool_call_round_with_gate`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(in crate::ai::driver::turn_runtime) fn handle_tool_call_round(
    app: &mut App,
    source_model: &str,
    mcp_client: &McpClient,
    shared_mcp_client: &SharedMcpClient,
    tool_call_execution: &ToolCallExecution,
    messages: &mut Vec<Message>,
    turn_messages: &mut Vec<Message>,
    one_shot_mode: bool,
    persisted_turn_messages: &mut usize,
    iteration: usize,
    rejection_reason: Option<ToolCallRejectionReason>,
    suppressed_read_only_results: &HashMap<String, String>,
    turn_had_tool_error: &mut bool,
) -> Result<Option<String>, Box<dyn std::error::Error>> {
    handle_tool_call_round_with_gate(
        app,
        source_model,
        mcp_client,
        shared_mcp_client,
        tool_call_execution,
        messages,
        turn_messages,
        one_shot_mode,
        persisted_turn_messages,
        iteration,
        rejection_reason,
        suppressed_read_only_results,
        turn_had_tool_error,
        &mut FinalGateState::default(),
    )
}

#[crate::ai::agent_hang_span(
    "pre-fix",
    "C",
    "turn_runtime::run_turn:execute_tool_calls",
    "[DEBUG] executing tool calls",
    "[DEBUG] executed tool calls",
    {
        "iteration": _iteration,
        "tool_calls": tool_calls
            .iter()
            .map(|tool| tool.function.name.clone())
            .collect::<Vec<_>>(),
    },
    {
        "iteration": _iteration,
        "tool_result_count": __agent_hang_result
            .as_ref()
            .map(|v| v.tool_results.len())
            .unwrap_or(0),
        "cached_hits": __agent_hang_result
            .as_ref()
            .map(|v| v.cached_hits.clone())
            .unwrap_or_default(),
        "ok": __agent_hang_result.is_ok(),
        "elapsed_ms": __agent_hang_elapsed_ms,
    }
)]
pub(in crate::ai::driver::turn_runtime) fn execute_tool_calls_for_round(
    session_id: &str,
    mcp_client: &McpClient,
    shared_mcp_client: &SharedMcpClient,
    tool_calls: &[ToolCall],
    allowed_tool_names: &rust_tools::commonw::FastSet<String>,
    observer: Option<&mut dyn tools::ToolExecutionObserver>,
    _iteration: usize,
) -> Result<ExecuteToolCallsResult, Box<dyn std::error::Error>> {
    tools::execute_tool_calls(
        session_id,
        mcp_client,
        shared_mcp_client,
        tool_calls,
        Some(allowed_tool_names),
        observer,
    )
}

pub(super) fn build_first_use_tool_guidance_messages_with(
    exec_result: &ExecuteToolCallsResult,
    prior_turn_messages: &[Message],
    guidance_for: impl Fn(&str) -> Option<String>,
) -> Vec<Message> {
    // Pre-build the set of tool names already called in prior turns (borrowed, no string
    // allocation). A per-call linear scan over all prior assistant messages would make
    // this O(executed_calls × prior_messages); the set makes each check O(1).
    let previously_called: FastSet<&str> = prior_turn_messages
        .iter()
        .filter(|message| message.role == "assistant")
        .flat_map(|message| message.tool_calls.iter().flatten())
        .map(|tool_call| tool_call.function.name.as_str())
        .collect();
    let mut guided_this_round: FastSet<&str> = FastSet::default();
    let mut messages = Vec::new();
    for (tool_call, _) in exec_result
        .executed_tool_calls
        .iter()
        .zip(exec_result.tool_results.iter())
    {
        let tool_name = tool_call.function.name.as_str();
        if previously_called.contains(tool_name) || !guided_this_round.insert(tool_name) {
            continue;
        }
        let Some(guidance) = guidance_for(tool_name) else {
            continue;
        };
        messages.push(Message {
            role: ROLE_INTERNAL_NOTE.to_string(),
            content: serde_json::Value::String(format!(
                "[tool_first_use_guidance name={tool_name}]\n{guidance}"
            )),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        });
    }
    messages
}

fn build_first_use_tool_guidance_messages(
    exec_result: &ExecuteToolCallsResult,
    prior_turn_messages: &[Message],
) -> Vec<Message> {
    build_first_use_tool_guidance_messages_with(exec_result, prior_turn_messages, |tool_name| {
        crate::ai::tools::tool_first_use_guidance(tool_name).map(str::to_owned)
    })
}

pub(in crate::ai::driver::turn_runtime) fn handle_tool_call_round_with_gate(
    app: &mut App,
    source_model: &str,
    // RoundToolExecutorAdapter obtains its routing snapshot from shared_mcp_client;
    // this unused parameter preserves the existing caller signature.
    _mcp_client: &McpClient,
    shared_mcp_client: &SharedMcpClient,
    tool_call_execution: &ToolCallExecution,
    messages: &mut Vec<Message>,
    turn_messages: &mut Vec<Message>,
    one_shot_mode: bool,
    persisted_turn_messages: &mut usize,
    iteration: usize,
    rejection_reason: Option<ToolCallRejectionReason>,
    suppressed_read_only_results: &HashMap<String, String>,
    turn_had_tool_error: &mut bool,
    final_gate_state: &mut FinalGateState,
) -> Result<Option<String>, Box<dyn std::error::Error>> {
    let (remaining_meta, cleaned_assistant_text) = strip_legacy_prune_directives(
        messages,
        &tool_call_execution.stream_result.hidden_meta,
        &tool_call_execution.stream_result.assistant_text,
    );
    // IDs from canonical messages that may no longer be present in the live
    // request projection. Persisted rows outside this turn are checked only
    // for this round's candidate IDs during occurrence allocation.
    let mut reserved_tool_call_ids = Vec::new();
    reserved_tool_call_ids.extend(
        final_gate_state
            .critical_evidence
            .iter()
            .map(|record| record.tool_call_id.clone()),
    );
    reserved_tool_call_ids.extend(
        final_gate_state
            .critical_prior_tool_call_ids
            .iter()
            .cloned(),
    );
    // Canonical turn history retains IDs even when the observation cache evicts
    // them, context folds them, or pending/ephemeral messages never reach SQLite.
    reserved_tool_call_ids.extend(turn_messages.iter().flat_map(|message| {
        message
            .tool_calls
            .iter()
            .flatten()
            .map(|call| call.id.clone())
            .chain(message.tool_call_id.iter().cloned())
    }));
    let mut tool_calls = tool_call_execution.stream_result.tool_calls.clone();
    uniquify_tool_calls(
        messages,
        &reserved_tool_call_ids,
        &mut tool_calls,
        rejection_reason.is_none(),
        |candidates| {
            crate::ai::history::read_existing_tool_message_ids_sqlite(
                &app.session_history_file,
                candidates,
            )
            .unwrap_or_default()
        },
    );
    // Suppression was selected against provider IDs. Transfer it per occurrence
    // before middleware and registry dispatch observe the canonical IDs.
    let suppressed_read_only_results = tool_call_execution
        .stream_result
        .tool_calls
        .iter()
        .zip(&tool_calls)
        .filter_map(|(original, occurrence)| {
            suppressed_read_only_results
                .get(&original.id)
                .map(|content| (occurrence.id.clone(), content.clone()))
        })
        .collect::<HashMap<_, _>>();
    let mut exec_result = if let Some(reason) = rejection_reason {
        reject_tool_calls(&tool_calls, reason)
    } else {
        // Wrap real dispatch in the configured middleware chain; an empty chain
        // delegates directly to the adapter.
        let adapter = RoundToolExecutorAdapter {
            session_id: app.session_id.clone(),
            shared_mcp_client: shared_mcp_client.clone(),
            allowed_tool_names: tool_call_execution.allowed_tool_names.clone(),
            suppressed_read_only_results,
            iteration,
        };
        let executor = build_tool_executor_chain(app.tool_middlewares.clone(), Box::new(adapter));
        // The port `execute` is async; this path is synchronous driving (including test
        // threads without a tokio runtime), so futures_executor::block_on blocks the
        // current thread (independent executor, usable in any context).
        let output = futures_executor::block_on(executor.execute(app, tool_calls))
            // The port error is `Box<dyn Error + Send + Sync>` while this function returns
            // `Box<dyn Error>` (Sized constraint); map to `io::Error` first then propagate
            // with `?`; no prefix is added so middleware/dispatch context is preserved.
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        let ToolExecOutput {
            tool_results,
            assistant_messages,
            executed_tool_calls,
            cached_hits,
            execution_outcomes,
            pre_dispatch_error_ids,
            had_error,
        } = output;
        // Middleware assistant messages are returned by the port but are not
        // appended to turn history by this path.
        let _unwired_assistant_messages = assistant_messages;
        ExecuteToolCallsResult {
            executed_tool_calls,
            tool_results,
            cached_hits,
            execution_outcomes,
            pre_dispatch_error_ids,
            had_error,
        }
    };
    // Tasks this round spawned start now, so the subagent runs while the next
    // model request is prepared instead of waiting for `task_wait`.
    crate::ai::driver::background_dispatch::start_inline_spawned_tasks(app);
    let premise_guidance = critical_premises::bind_round(final_gate_state, &mut exec_result);
    *turn_had_tool_error |= exec_result.had_error;
    // The apply_patch stale-target ledger must be updated after results settle and before
    // the next round's guard check. messages is not a reliable truth source: history
    // compression folds failed groups into internal_note; so the live state lives on App
    // and is mirrored into the current session's SQLite meta. The `apply_patch retry
    // blocked` text produced when the guard rejects a call is neither success nor
    // mismatch, so it has no effect on the ledger.
    update_stale_patch_targets(
        &mut app.stale_patch_targets,
        &exec_result.executed_tool_calls,
        &exec_result.tool_results,
    );
    // Capture turn-local first-use guidance before appending this round's
    // assistant tool calls to canonical history; after that append, those calls
    // would be indistinguishable from calls made in earlier rounds.
    let first_use_guidance_messages =
        build_first_use_tool_guidance_messages(&exec_result, turn_messages);
    // Write the ledger before messages hit disk: if the process crashes between the two
    // writes, leaving a conservative fresh-read requirement is safe; losing the mismatch
    // state instead would let a stale patch through after session recovery.
    // Ordinary one-off temp sessions are deleted on exit; no separate SQLite is created
    // for them.
    let ephemeral_one_shot = one_shot_mode && app.cli.session.is_none();
    if !ephemeral_one_shot
        && let Err(error) = crate::ai::history::write_stale_patch_targets_sqlite(
            &app.session_history_file,
            &app.stale_patch_targets,
        )
    {
        eprintln!("[Warning] failed to persist stale patch targets: {error}");
    }
    append_cached_tool_results_note(&exec_result, messages, turn_messages);
    append_tool_result_messages_for_model(
        app,
        source_model,
        &cleaned_assistant_text,
        &tool_call_execution.stream_result.reasoning_text,
        &tool_call_execution.stream_result.reasoning_items,
        tool_call_execution
            .stream_result
            .plaintext_reasoning_source
            .as_ref(),
        &exec_result,
        messages,
        turn_messages,
    );
    // Transient, bounded evidence index for the live request only: it is never
    // written to turn_messages, so later turns and read-only rounds never see it.
    if let Some(note) = final_gate_state
        .evidence_ledger
        .observe_round(&exec_result.executed_tool_calls, &exec_result.execution_outcomes)
    {
        messages.push(Message {
            role: ROLE_INTERNAL_NOTE.to_string(),
            content: serde_json::Value::String(note),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        });
    }
    for message in first_use_guidance_messages {
        append_message_pair(messages, turn_messages, message);
    }
    if let Some(message) = premise_guidance {
        append_message_pair(messages, turn_messages, message);
    }
    record_hidden_self_note(app, turn_messages, &remaining_meta);
    record_tool_inspection_artifacts(messages, turn_messages);

    let history_ready = persist_pending_turn_messages_for_model(
        app,
        source_model,
        one_shot_mode,
        turn_messages,
        persisted_turn_messages,
    );
    if history_ready {
        let outcomes = exec_result
            .execution_outcomes
            .iter()
            .flatten()
            .cloned()
            .collect::<Vec<_>>();
        if let Err(error) = crate::ai::history::append_tool_execution_outcomes_sqlite(
            &app.session_history_file,
            &outcomes,
        ) {
            // If the bypass-state write fails, degrade safely to “do not fold” so the
            // original tool result is unaffected.
            eprintln!("[Warning] failed to persist structured tool outcomes: {error}");
        }
    }

    Ok(terminal_dedupe_candidate_from_assistant_text(
        &cleaned_assistant_text,
    ))
}

/// Terminal dedup candidates must align with the actually visible body: the digest and
/// the audit envelope are model/machine content never shown in the terminal, so
/// candidates project them out too before comparing or falling back to rendering.
pub(in crate::ai::driver::turn_runtime) fn terminal_dedupe_candidate_from_assistant_text(
    assistant_text: &str,
) -> Option<String> {
    let visible_text = crate::ai::stream::project_visible_body(assistant_text.trim());
    (!visible_text.is_empty()).then(|| visible_text.to_string())
}

pub(in crate::ai::driver::turn_runtime) fn execute_tool_calls_with_suppressed_read_only_calls(
    session_id: &str,
    mcp_client: &McpClient,
    shared_mcp_client: &SharedMcpClient,
    tool_calls: &[ToolCall],
    allowed_tool_names: &rust_tools::commonw::FastSet<String>,
    observer: Option<&mut dyn tools::ToolExecutionObserver>,
    iteration: usize,
    suppressed_results: &HashMap<String, String>,
) -> Result<ExecuteToolCallsResult, Box<dyn std::error::Error>> {
    if suppressed_results.is_empty() {
        return execute_tool_calls_for_round(
            session_id,
            mcp_client,
            shared_mcp_client,
            tool_calls,
            allowed_tool_names,
            observer,
            iteration,
        );
    }

    let executable = tool_calls
        .iter()
        .filter(|tool_call| !suppressed_results.contains_key(&tool_call.id))
        .cloned()
        .collect::<Vec<_>>();
    let executed = if executable.is_empty() {
        ExecuteToolCallsResult {
            executed_tool_calls: Vec::new(),
            tool_results: Vec::new(),
            cached_hits: Vec::new(),
            execution_outcomes: Vec::new(),
            pre_dispatch_error_ids: Default::default(),
            had_error: false,
        }
    } else {
        execute_tool_calls_for_round(
            session_id,
            mcp_client,
            shared_mcp_client,
            &executable,
            allowed_tool_names,
            observer,
            iteration,
        )?
    };

    let executed_had_error = executed.had_error;
    let pre_dispatch_error_ids = executed.pre_dispatch_error_ids;
    let mut executed = executed
        .executed_tool_calls
        .into_iter()
        .zip(executed.tool_results)
        .zip(executed.cached_hits)
        .zip(executed.execution_outcomes)
        .map(|(((call, result), cached), outcome)| (call, result, cached, outcome));
    let mut tool_results = Vec::with_capacity(tool_calls.len());
    let mut cached_hits = Vec::with_capacity(tool_calls.len());
    let mut execution_outcomes = Vec::with_capacity(tool_calls.len());
    for tool_call in tool_calls {
        if let Some(content) = suppressed_results.get(&tool_call.id) {
            tool_results.push(crate::ai::types::ToolResult {
                task_report: None,
                tool_call_id: tool_call.id.clone(),
                content: content.clone(),
            });
            // A dedup result is only a short anchor pointing at the original call in the
            // current context, not a real cached body.
            cached_hits.push(false);
            execution_outcomes.push(None);
            continue;
        }
        let Some((executed_call, result, cached, outcome)) = executed.next() else {
            tool_results.push(crate::ai::types::ToolResult {
                task_report: None,
                tool_call_id: tool_call.id.clone(),
                content: "Error: tool execution returned no result for this call.".to_string(),
            });
            cached_hits.push(false);
            execution_outcomes.push(None);
            continue;
        };
        debug_assert_eq!(executed_call.id, tool_call.id);
        tool_results.push(result);
        cached_hits.push(cached);
        execution_outcomes.push(outcome);
    }

    Ok(ExecuteToolCallsResult {
        executed_tool_calls: tool_calls.to_vec(),
        tool_results,
        cached_hits,
        execution_outcomes,
        pre_dispatch_error_ids,
        had_error: executed_had_error
            || suppressed_results
                .values()
                .any(|content| content.trim_start().starts_with("Error:")),
    })
}

/// `tool_call_id` only guarantees association within a single model response; some
/// providers/fallbacks reuse ids across rounds. Assign fresh occurrence IDs before
/// middleware or dispatch so logs, locators, results and history share one identity.
/// Execution logs can survive an interrupted round without its history commit, so
/// executed calls must never depend on provider IDs or recovered history for uniqueness.
pub(in crate::ai::driver::turn_runtime) fn uniquify_tool_calls(
    messages: &[Message],
    reserved_tool_call_ids: &[String],
    tool_calls: &mut [ToolCall],
    fresh_execution: bool,
    read_existing: impl FnMut(&[String]) -> Vec<String>,
) {
    let mut used = messages
        .iter()
        .flat_map(|message| message.tool_calls.iter().flatten())
        .map(|call| call.id.clone())
        .collect::<FastSet<_>>();
    used.extend(
        messages
            .iter()
            .filter_map(|message| message.tool_call_id.clone()),
    );
    // The context budget may have pruned earlier calls from live messages; canonical
    // turn state and prior audit stages also reserve IDs that are not visible live.
    used.extend(reserved_tool_call_ids.iter().cloned());

    // Reserve provider IDs too, including IDs from later calls in this response.
    let provider_ids = tool_calls
        .iter()
        .map(|call| call.id.clone())
        .collect::<FastSet<_>>();
    for call in &mut *tool_calls {
        // Rejected calls have no execution side effects and retain their association
        // IDs when possible; every dispatched occurrence receives a fresh identity.
        if fresh_execution || !used.insert(call.id.clone()) {
            loop {
                let candidate = format!("call_{}", uuid::Uuid::new_v4().simple());
                if !provider_ids.contains(&candidate) && used.insert(candidate.clone()) {
                    call.id = candidate;
                    break;
                }
            }
        }
    }

    uniquify_persisted_collisions(tool_calls, &provider_ids, &mut used, read_existing);
}

/// Check only the IDs allocated for this round against persisted tool rows. A
/// collision is rare for generated UUIDs, so subsequent queries contain only
/// replacement candidates rather than the whole session history.
fn uniquify_persisted_collisions(
    tool_calls: &mut [ToolCall],
    provider_ids: &FastSet<String>,
    used: &mut FastSet<String>,
    mut read_existing: impl FnMut(&[String]) -> Vec<String>,
) {
    let mut pending = (0..tool_calls.len()).collect::<Vec<_>>();
    while !pending.is_empty() {
        let candidates = pending
            .iter()
            .map(|index| tool_calls[*index].id.clone())
            .collect::<Vec<_>>();
        let existing = read_existing(&candidates)
            .into_iter()
            .collect::<FastSet<_>>();
        if existing.is_empty() {
            break;
        }
        let mut replacements = Vec::new();
        for index in pending {
            let call = &mut tool_calls[index];
            if !existing.contains(&call.id) {
                continue;
            }
            loop {
                let candidate = format!("call_{}", uuid::Uuid::new_v4().simple());
                if !provider_ids.contains(&candidate) && used.insert(candidate.clone()) {
                    call.id = candidate;
                    break;
                }
            }
            replacements.push(index);
        }
        pending = replacements;
    }
}

/// Preserve the result-level fixture helper while production assigns IDs pre-dispatch.
#[cfg(test)]
pub(in crate::ai::driver::turn_runtime) fn uniquify_tool_call_occurrences(
    messages: &[Message],
    persisted_tool_call_ids: &[String],
    result: &mut ExecuteToolCallsResult,
) {
    uniquify_tool_calls(
        messages,
        persisted_tool_call_ids,
        &mut result.executed_tool_calls,
        true,
        |candidates| {
            candidates
                .iter()
                .filter(|candidate| {
                    persisted_tool_call_ids
                        .iter()
                        .any(|existing| existing == *candidate)
                })
                .cloned()
                .collect()
        },
    );
    let pre_dispatch_error_ids = std::mem::take(&mut result.pre_dispatch_error_ids);
    for (index, call) in result.executed_tool_calls.iter().enumerate() {
        let occurrence_id = call.id.clone();
        if let Some(tool_result) = result.tool_results.get_mut(index) {
            if pre_dispatch_error_ids.contains(&tool_result.tool_call_id) {
                result.pre_dispatch_error_ids.insert(occurrence_id.clone());
            }
            tool_result.tool_call_id = occurrence_id.clone();
        }
        if let Some(Some(outcome)) = result.execution_outcomes.get_mut(index) {
            outcome.tool_call_id = occurrence_id;
        }
    }
}
