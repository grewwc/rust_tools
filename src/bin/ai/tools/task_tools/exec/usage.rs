use std::sync::{LazyLock, Mutex};

use aios_kernel::primitives::{LlmReportedTokens, LlmUsageReceipt};
use rust_tools::commonw::{FastMap, FastSet};
use serde_json::Value;

use super::super::backend::{BackendId, BackendUsageAccounting, UsageSettlement};
use super::events::thread_started_id;

type SettledTurns = FastMap<(BackendId, String), FastSet<String>>;
static SETTLED_TURNS: LazyLock<Mutex<SettledTurns>> = LazyLock::new(Mutex::default);

pub(in crate::ai::tools::task_tools) struct ExecUsage {
    backend: BackendId,
    settlement: UsageSettlement,
    thread_id: Option<String>,
    turn: TurnUsage,
}

impl ExecUsage {
    pub(in crate::ai::tools::task_tools) fn new(
        backend: BackendId,
        settlement: UsageSettlement,
        resume_thread: Option<&str>,
    ) -> Self {
        Self {
            backend,
            settlement,
            thread_id: resume_thread
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .map(str::to_owned),
            turn: TurnUsage::default(),
        }
    }
}

impl BackendUsageAccounting for ExecUsage {
    fn record_event(&mut self, line: &str) {
        let Ok(event) = serde_json::from_str(line) else {
            return;
        };
        if let Some(id) = thread_started_id(&event)
            .map(str::trim)
            .filter(|id| !id.is_empty())
        {
            self.thread_id = Some(id.to_owned());
        }
        let Some((model, tokens, turn_id)) = self.turn.observe(&event) else {
            return;
        };
        if claim_turn(
            &SETTLED_TURNS,
            self.backend,
            self.thread_id.as_deref(),
            turn_id.as_deref(),
        ) {
            let receipt = self
                .thread_id
                .as_ref()
                .zip(turn_id)
                .map(|(thread_id, turn_id)| LlmUsageReceipt {
                    backend: self.backend.as_str(),
                    thread_id: thread_id.clone(),
                    turn_id,
                });
            self.settlement.report(model, tokens, receipt);
        }
    }
}

fn claim_turn(
    settled: &Mutex<SettledTurns>,
    backend: BackendId,
    thread: Option<&str>,
    turn_id: Option<&str>,
) -> bool {
    let (Some(thread), Some(turn_id)) = (thread, turn_id) else {
        // The exec resume guide leaves replay behavior unspecified. Identical
        // output and usage can come from distinct real turns. Count reports
        // without a stable key to avoid silently dropping real usage.
        return true;
    };
    // Suppress replays within the running process before billing its kernel.
    settled
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .entry((backend, thread.to_owned()))
        .or_default()
        .insert(turn_id.to_owned())
}

struct ActiveTurn {
    id: Option<String>,
}

#[derive(Default)]
struct TurnUsage {
    active: Option<ActiveTurn>,
}

impl TurnUsage {
    fn observe<'a>(
        &mut self,
        event: &'a Value,
    ) -> Option<(Option<&'a str>, LlmReportedTokens, Option<String>)> {
        let kind = event.get("type").and_then(Value::as_str)?;
        match kind {
            "turn.started" => {
                self.active = Some(ActiveTurn {
                    id: turn_id(event).map(str::to_owned),
                });
            }
            "turn.completed" | "turn.failed" => {
                let terminal_id = turn_id(event);
                if let Some(id) = terminal_id
                    && let Some(active) = self.active.as_ref().and_then(|turn| turn.id.as_deref())
                    && active != id
                {
                    return None;
                }
                let turn = self.active.take()?;
                // Empty and absent usage both record an unknown count for every field.
                let usage = event.get("usage");
                let count = |field| {
                    usage
                        .and_then(|usage| usage.get(field))
                        .and_then(Value::as_u64)
                };
                let tokens = LlmReportedTokens {
                    prompt_tokens: count("input_tokens"),
                    completion_tokens: count("output_tokens"),
                    cached_prompt_tokens: count("cached_input_tokens"),
                    reasoning_tokens: count("reasoning_output_tokens"),
                };
                // A successful exec fallback reports the committed target in this object.
                let fallback_model = if kind == "turn.completed" {
                    event.pointer("/model_fallback/target/model")
                } else {
                    None
                };
                let model = [fallback_model, event.get("model")]
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .find(|name| !name.is_empty());
                return Some((model, tokens, terminal_id.map(str::to_owned).or(turn.id)));
            }
            _ => {}
        }
        None
    }
}

fn turn_id(event: &Value) -> Option<&str> {
    event
        .get("turn_id")
        .and_then(Value::as_str)
        .or_else(|| event.get("turn")?.get("id")?.as_str())
        .map(str::trim)
        .filter(|id| !id.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(line: &str) -> Value {
        serde_json::from_str(line).unwrap()
    }

    #[test]
    fn exec_usage_charges_one_completion_per_started_turn() {
        let started = event(r#"{"type":"turn.started"}"#);
        let completed =
            event(r#"{"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":5}}"#);
        let error = event(r#"{"type":"error","message":"connection lost"}"#);
        let mut first = TurnUsage::default();
        assert!(first.observe(&started).is_none());
        assert!(first.observe(&completed).is_some());
        assert!(first.observe(&error).is_none());
        assert!(first.observe(&completed).is_none());

        let mut resume = TurnUsage::default();
        assert!(resume.observe(&completed).is_none());
        assert!(resume.observe(&started).is_none());
        // A new attempt can consume identical amounts.
        assert!(resume.observe(&completed).is_some());
        assert!(resume.observe(&completed).is_none());
    }

    #[test]
    fn exec_usage_preserves_missing_fields_and_echoed_model() {
        let mut turn = TurnUsage::default();
        turn.observe(&event(r#"{"type":"turn.started"}"#));
        let completed = event(
            r#"{"type":"turn.completed","model":"actual","usage":{"input_tokens":10,"cached_input_tokens":0}}"#,
        );
        let (model, tokens, _) = turn.observe(&completed).unwrap();
        assert_eq!(model, Some("actual"));
        assert_eq!(tokens.prompt_tokens, Some(10));
        assert_eq!(tokens.completion_tokens, None);
        assert_eq!(tokens.cached_prompt_tokens, Some(0));
        assert_eq!(tokens.reasoning_tokens, None);
    }

    #[test]
    fn exec_usage_attributes_completed_fallback_to_the_target_model() {
        let mut turn = TurnUsage::default();
        turn.observe(&event(r#"{"type":"turn.started"}"#));
        let completed = event(
            r#"{
            "type":"turn.completed",
            "model":"requested",
            "usage":{"input_tokens":10,"output_tokens":3},
            "model_fallback":{
                "configured_primary":{"ordinal":0,"provider":"provider-a","model":"requested"},
                "target":{"ordinal":1,"provider":"provider-b","model":"actual"},
                "trigger":"queue_timeout",
                "attempt_count":2
            }
        }"#,
        );
        let (model, tokens, _) = turn.observe(&completed).unwrap();
        assert_eq!(model, Some("actual"));
        assert_eq!(tokens.completion_tokens, Some(3));

        let mut incomplete = completed.clone();
        incomplete["model_fallback"]["target"]["model"] = Value::Null;
        turn.observe(&event(r#"{"type":"turn.started"}"#));
        assert_eq!(turn.observe(&incomplete).unwrap().0, Some("requested"));
    }

    #[test]
    fn exec_usage_records_empty_and_absent_usage_as_unknown() {
        let mut turn = TurnUsage::default();
        for line in [
            r#"{"type":"turn.completed","usage":{}}"#,
            r#"{"type":"turn.completed"}"#,
            r#"{"type":"turn.failed"}"#,
        ] {
            turn.observe(&event(r#"{"type":"turn.started"}"#));
            let (_, tokens, _) = turn.observe(&event(line)).unwrap();
            assert_eq!(tokens, LlmReportedTokens::default(), "{line}");
        }
        assert!(
            turn.observe(&event(
                r#"{"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":5}}"#,
            ))
            .is_none()
        );
    }

    #[test]
    fn exec_usage_keeps_counts_reported_on_a_failed_turn() {
        let mut turn = TurnUsage::default();
        turn.observe(&event(r#"{"type":"turn.started"}"#));
        let failed = event(r#"{"type":"turn.failed","usage":{"output_tokens":5}}"#);
        let (_, tokens, _) = turn.observe(&failed).unwrap();
        assert_eq!(tokens.completion_tokens, Some(5));
        assert_eq!(tokens.prompt_tokens, None);
        assert!(turn.observe(&failed).is_none());
    }

    #[test]
    fn exec_usage_dedupes_replayed_turns_by_thread_and_turn_id() {
        let key = |id: &str| {
            let mut invocation = TurnUsage::default();
            invocation.observe(&serde_json::json!({"type":"turn.started","turn":{"id":id}}));
            invocation
                .observe(&event(
                    r#"{"type":"turn.completed","usage":{"input_tokens":10}}"#,
                ))
                .unwrap()
                .2
        };
        let settled = Mutex::default();
        assert!(claim_turn(
            &settled,
            BackendId::TRAECLI,
            Some("thread-a"),
            key("turn-1").as_deref()
        ));
        assert!(!claim_turn(
            &settled,
            BackendId::TRAECLI,
            Some("thread-a"),
            key("turn-1").as_deref()
        ));
        assert!(claim_turn(
            &settled,
            BackendId::CODEX,
            Some("thread-a"),
            key("turn-1").as_deref()
        ));
        assert!(claim_turn(
            &settled,
            BackendId::TRAECLI,
            Some("thread-a"),
            key("turn-2").as_deref()
        ));
        assert!(claim_turn(
            &settled,
            BackendId::TRAECLI,
            Some("thread-b"),
            key("turn-1").as_deref()
        ));
    }

    #[test]
    fn exec_usage_dedupes_replays_with_an_id_on_the_terminal_event() {
        let settled = Mutex::default();
        for expected in [true, false] {
            let mut invocation = TurnUsage::default();
            invocation.observe(&event(r#"{"type":"turn.started"}"#));
            let (_, _, turn_id) = invocation
                .observe(&event(
                    r#"{"type":"turn.completed","turn_id":"stable","usage":{"input_tokens":10}}"#,
                ))
                .unwrap();
            assert_eq!(
                claim_turn(
                    &settled,
                    BackendId::TRAECLI,
                    Some("thread"),
                    turn_id.as_deref()
                ),
                expected
            );
        }
    }

    #[test]
    fn exec_usage_settles_identical_idless_turns_in_two_invocations_on_one_thread() {
        use aios_kernel::{kernel::KernelInternal, local::LocalOS, primitives::LlmOps};

        let mut kernel = LocalOS::new();
        let pid = kernel.begin_foreground("usage test".into(), String::new(), 10, 0, None);
        let settled = Mutex::default();
        let started = event(r#"{"type":"turn.started"}"#);
        let item = event(
            r#"{"type":"item.completed","item":{"type":"agent_message","id":"item_0","text":"same"}}"#,
        );
        let completed =
            event(r#"{"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":5}}"#);
        for _ in 0..2 {
            let mut invocation = TurnUsage::default();
            invocation.observe(&started);
            invocation.observe(&item);
            let (model, tokens, turn_id) = invocation.observe(&completed).unwrap();
            assert!(claim_turn(
                &settled,
                BackendId::TRAECLI,
                Some("same-thread"),
                turn_id.as_deref()
            ));
            kernel.llm_account_reported(pid, model.unwrap_or("worker").to_owned(), tokens);
        }
        let rows = kernel.llm_usage_drain_since(0);
        assert_eq!(rows.len(), 2);
        assert!(
            rows.iter()
                .all(|row| row.pid == pid && row.total_tokens == 15)
        );
    }
}
