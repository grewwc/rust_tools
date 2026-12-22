use super::super::normalize::HISTORICAL_TOOL_EVIDENCE_CONTEXT_HEADER;
use super::super::*;
use super::common::test_app;
use crate::ai::provider::{ReasoningEffort, ThinkingOffCapability};
use serde_json::Value;

#[test]
fn test_parse_thinking_gate_output_bool() {
    let s = r#"{"thinking":true,"confidence":0.91}"#;
    assert_eq!(parse_thinking_gate_output(s), Some((true, 0.91)));
}

#[test]
fn thinking_disabled_override_forces_thinking_off() {
    // The truncation override takes precedence over model capability and default
    // effort. This switch-based fixture would otherwise enable thinking.
    let enabled = super::super::thinking::resolve_thinking_static(
        true,
        None,
        ThinkingOffCapability::RealSwitch,
        false,
        true,
        true,
        Some(ReasoningEffort::Max),
    );
    assert_eq!(enabled, Some(false), "override 置位时 thinking 必须关闭");
}

#[test]
fn default_effort_short_circuits_thinking_on() {
    // With auto-thinking enabled and no disabling override, a default effort
    // settles thinking without a question-shape decision.
    let enabled = super::super::thinking::resolve_thinking_static(
        false,
        None,
        ThinkingOffCapability::RealSwitch,
        false,
        true,
        true,
        Some(ReasoningEffort::Max),
    );
    assert_eq!(enabled, Some(true));
}

#[test]
fn effort_off_turns_off_thinking_for_switch_dialects() {
    // `/effort off` (Some(None)) must flip thinking off on dialects with a real
    // off-switch: DashScope `enable_thinking:false` (alibaba adapter) and the
    // DeepSeek `thinking:{"type":"disabled"}` object (official api.deepseek.com).
    // Both map to RealSwitch, so one synthetic case pins the shared branch.
    let enabled = super::super::thinking::resolve_thinking_static(
        false,
        Some(None),
        ThinkingOffCapability::RealSwitch,
        false,
        true,
        true,
        Some(ReasoningEffort::Max),
    );
    assert_eq!(
        enabled,
        Some(false),
        "effort off must disable thinking for RealSwitch dialects"
    );
}

#[test]
fn effort_off_keeps_local_flag_for_effort_only_dialects() {
    // Volcano DeepSeek (NoThinkingDialect) has no wire off-switch: resolve_thinking
    // keeps its normal decision (the default-effort short-circuit), and the
    // actual thinking-off happens via `reasoning_effort: "none"` in
    // resolve_reasoning_effort — the only lever that dialect has.
    let enabled = super::super::thinking::resolve_thinking_static(
        false,
        Some(None),
        ThinkingOffCapability::EffortNone,
        false,
        true,
        true,
        Some(ReasoningEffort::Max),
    );
    assert_eq!(
        enabled,
        Some(true),
        "NoThinkingDialect keeps the local flag (wire off happens via effort none)"
    );
    assert_eq!(
        super::super::reasoning::resolve_reasoning_effort_from_parts(
            Some(None),
            "",
            ThinkingOffCapability::EffortNone,
            true,
            Some(ReasoningEffort::Max),
            &[],
        ),
        Some(ReasoningEffort::None),
        "effort off must send reasoning_effort: none for effort-only dialects"
    );
}

#[test]
fn effort_off_omits_effort_for_switch_dialects() {
    // Switch-based dialects express thinking off through their switch; the effort
    // field is omitted (None), never "none" (an unverified value on DashScope).
    assert_eq!(
        super::super::reasoning::resolve_reasoning_effort_from_parts(
            Some(None),
            "",
            ThinkingOffCapability::RealSwitch,
            true,
            Some(ReasoningEffort::Max),
            &[],
        ),
        None,
    );
}

#[test]
fn effort_off_on_unsupported_dialect_is_a_noop() {
    // Unsupported-capability dialects (MiniMax M2.x, beam) have no reliable
    // off switch: `/effort off` must NOT change the thinking decision (it
    // continues through the normal thinking policy) and must NOT emit
    // `reasoning_effort:"none"` (an unverified value the gateway may ignore
    // or reject).
    let baseline = super::super::thinking::resolve_thinking_static(
        false,
        None,
        ThinkingOffCapability::Unsupported,
        false,
        true,
        true,
        Some(ReasoningEffort::Max),
    );
    let with_off = super::super::thinking::resolve_thinking_static(
        false,
        Some(None),
        ThinkingOffCapability::Unsupported,
        false,
        true,
        true,
        Some(ReasoningEffort::Max),
    );
    assert_eq!(
        with_off, baseline,
        "/effort off must not change thinking for Unsupported dialects"
    );
    assert_eq!(
        super::super::reasoning::resolve_reasoning_effort_from_parts(
            Some(None),
            "",
            ThinkingOffCapability::Unsupported,
            true,
            Some(ReasoningEffort::Max),
            &[],
        ),
        None,
        "effort off must not emit reasoning_effort for Unsupported dialects"
    );
}

#[test]
fn reasoning_effort_display_label_reflects_explicit_off() {
    // The status line must show the user's explicit off, not fold Some(None)
    // back into "auto" (which would misrepresent the off state).
    assert_eq!(
        super::super::reasoning::reasoning_effort_display_label_from_parts(
            Some(None),
            "",
            ThinkingOffCapability::RealSwitch,
            true,
            Some(ReasoningEffort::Max),
            &[],
        ),
        "off"
    );
    // The display must distinguish an off request from supported wire control.
    assert_eq!(
        super::super::reasoning::reasoning_effort_display_label_from_parts(
            Some(None),
            "",
            ThinkingOffCapability::Unsupported,
            true,
            Some(ReasoningEffort::Max),
            &[],
        ),
        "off (unsupported)"
    );
    // No override uses the declared default, or "server default" when none exists.
    assert_eq!(
        super::super::reasoning::reasoning_effort_display_label_from_parts(
            None,
            "",
            ThinkingOffCapability::EffortNone,
            true,
            Some(ReasoningEffort::Max),
            &[],
        ),
        "max"
    );
    // An unregistered model exercises the server-default fallback without
    // depending on registry contents.
    let app2 = test_app();
    assert_eq!(
        super::super::reasoning::reasoning_effort_display_label(
            &app2,
            "unregistered-model-no-default"
        ),
        "server default"
    );
    assert_eq!(
        super::super::reasoning::reasoning_effort_display_label_for_subagent(
            "build",
            "unregistered-model-no-default",
        ),
        "server default"
    );
    assert_eq!(
        super::super::reasoning::reasoning_effort_display_label_for_subagent(
            "sharp",
            "unregistered-model-no-default",
        ),
        "low"
    );
}

#[test]
fn effort_defaults_to_registry_when_no_override() {
    assert_eq!(
        super::super::reasoning::resolve_reasoning_effort_from_parts(
            None,
            "",
            ThinkingOffCapability::EffortNone,
            true,
            Some(ReasoningEffort::Max),
            &[],
        ),
        Some(ReasoningEffort::Max),
    );
}

#[test]
fn one_shot_prompt_defaults_to_medium_effort() {
    assert_eq!(
        super::super::reasoning::one_shot_default_effort_from_parts(
            true,
            false,
            Some(ReasoningEffort::Max),
        ),
        Some(ReasoningEffort::Medium),
    );
    // A model without a declared registry default keeps sending no field, and
    // interactive turns plus serve chat children keep the registry tier.
    assert_eq!(
        super::super::reasoning::one_shot_default_effort_from_parts(true, false, None),
        None,
    );
    assert_eq!(
        super::super::reasoning::one_shot_default_effort_from_parts(
            false,
            false,
            Some(ReasoningEffort::Max),
        ),
        Some(ReasoningEffort::Max),
    );
    assert_eq!(
        super::super::reasoning::one_shot_default_effort_from_parts(
            true,
            true,
            Some(ReasoningEffort::Max),
        ),
        Some(ReasoningEffort::Max),
    );
}

#[test]
fn one_shot_app_resolution_keeps_override_and_sharp_precedence() {
    let Some(model) = super::common::first_model_key_where(|m| m.reasoning_effort.is_some()) else {
        return;
    };
    let mut app = test_app();
    app.cli.one_shot_prompt = true;
    assert_eq!(
        super::super::reasoning::resolve_reasoning_effort(&app, &model),
        Some(ReasoningEffort::Medium),
    );
    assert_eq!(
        super::super::reasoning::reasoning_effort_display_label(&app, &model),
        "medium",
    );
    app.cli.reasoning_effort_override = Some(Some(ReasoningEffort::High));
    assert_eq!(
        super::super::reasoning::resolve_reasoning_effort(&app, &model),
        Some(ReasoningEffort::High),
    );
    app.cli.reasoning_effort_override = None;
    app.current_agent = "sharp".to_string();
    assert_eq!(
        super::super::reasoning::resolve_reasoning_effort(&app, &model),
        Some(ReasoningEffort::Low),
    );
}

#[test]
fn sharp_agent_implies_low_effort_from_live_agent() {
    // Derive sharp's implied effort from the current agent so switching agents
    // cannot retain its default.
    assert_eq!(
        super::super::reasoning::resolve_reasoning_effort_from_parts(
            None,
            "sharp",
            ThinkingOffCapability::EffortNone,
            true,
            Some(ReasoningEffort::Max),
            &[],
        ),
        Some(ReasoningEffort::Low),
    );
    assert_eq!(
        super::super::reasoning::reasoning_effort_display_label_from_parts(
            None,
            "sharp",
            ThinkingOffCapability::EffortNone,
            true,
            Some(ReasoningEffort::Max),
            &[],
        ),
        "low",
    );
    // Switching back (`/agent build`, or a startup fallback to build after an
    // unresolvable `--agent sharp`) drops the implied low with no state to clear.
    assert_eq!(
        super::super::reasoning::resolve_reasoning_effort_from_parts(
            None,
            "build",
            ThinkingOffCapability::EffortNone,
            true,
            Some(ReasoningEffort::Max),
            &[],
        ),
        Some(ReasoningEffort::Max),
    );
}

#[test]
fn explicit_effort_override_wins_over_sharp_default() {
    assert_eq!(
        super::super::reasoning::resolve_reasoning_effort_from_parts(
            Some(Some(ReasoningEffort::Max)),
            "sharp",
            ThinkingOffCapability::EffortNone,
            true,
            Some(ReasoningEffort::Max),
            &[],
        ),
        Some(ReasoningEffort::Max),
    );
    // Explicit off also wins over the sharp default.
    assert_eq!(
        super::super::reasoning::resolve_reasoning_effort_from_parts(
            Some(None),
            "sharp",
            ThinkingOffCapability::RealSwitch,
            true,
            Some(ReasoningEffort::Max),
            &[],
        ),
        None,
    );
}

#[test]
fn test_parse_thinking_gate_output_string_bool() {
    let s = r#"{"thinking":"false","confidence":0.8}"#;
    assert_eq!(parse_thinking_gate_output(s), Some((false, 0.8)));
}

#[test]
fn test_parse_thinking_gate_output_with_fence() {
    let s = "```json\n{\"thinking\":true,\"confidence\":0.73}\n```";
    assert_eq!(parse_thinking_gate_output(s), Some((true, 0.73)));
}

#[test]
fn test_parse_thinking_gate_output_invalid() {
    let s = r#"{"confidence":0.73}"#;
    assert_eq!(parse_thinking_gate_output(s), None);
}

#[test]
fn local_thinking_decision_skips_simple_concept_questions() {
    let decision = local_thinking_decision("Rust 的 trait 是什么？");
    assert_eq!(decision, Some(false));
}

#[test]
fn local_thinking_decision_enables_for_debugging_requests() {
    let decision = local_thinking_decision(
        "帮我排查这个报错，并分析可能的修复方案\npanic: index out of bounds",
    );
    assert_eq!(decision, Some(true));
}

#[test]
fn local_thinking_decision_decides_false_locally() {
    let decision = local_thinking_decision("帮我写个函数");
    assert_eq!(decision, Some(false));
}

#[test]
fn strip_system_reminders_removes_injected_block() {
    let raw = "<system-reminder>\nlots of injected context\nmore lines\n</system-reminder>\n\nhi";
    assert_eq!(strip_system_reminders(raw), "\n\nhi");
}

#[test]
fn strip_system_reminders_handles_multiple_and_unclosed() {
    let raw = "<system-reminder>a</system-reminder>real<system-reminder>b</system-reminder> text";
    assert_eq!(strip_system_reminders(raw), "real text");

    let unclosed = "<system-reminder>never closed and then the question hi";
    assert_eq!(strip_system_reminders(unclosed), "");
}

#[test]
fn strip_system_reminders_passthrough_when_absent() {
    assert_eq!(strip_system_reminders("hi"), "hi");
}

#[test]
fn reminder_polluted_greeting_decides_locally() {
    // Stripping runtime reminders restores a simple greeting to the local
    // no-thinking decision.
    let polluted = format!(
        "<system-reminder>{}</system-reminder>\n\nhi",
        "x".repeat(2000)
    );
    let clean = strip_system_reminders(&polluted);
    let clean = clean.trim();
    assert_eq!(local_thinking_decision(clean), Some(false));
}

#[test]
fn thinking_gate_uses_latest_user_message_only() {
    let messages = vec![
        Message {
            role: "user".to_string(),
            content: Value::String(
                "请帮我排查这个复杂报错，并分析可能的修复方案\npanic: index out of bounds"
                    .to_string(),
            ),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        Message {
            role: "assistant".to_string(),
            content: Value::String("之前的复杂问题已经回答完毕。".to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        Message {
            role: "user".to_string(),
            content: Value::String("为什么天是蓝的？".to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
    ];

    assert_eq!(
        latest_user_message_text(&messages).as_deref(),
        Some("为什么天是蓝的？")
    );
}

#[test]
fn latest_user_message_text_skips_projected_tool_evidence() {
    let question = "Why is the sky blue?";
    let messages = vec![
        Message {
            role: "user".to_string(),
            content: Value::String(question.to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        Message {
            role: "user".to_string(),
            content: Value::String(format!(
                "{HISTORICAL_TOOL_EVIDENCE_CONTEXT_HEADER}\n- tool_call_id=call_orphan: historical output"
            )),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
    ];

    assert!(!crate::ai::history::is_runtime_synthetic_user_message(
        &messages[1]
    ));
    assert_eq!(
        latest_user_message_text(&messages).as_deref(),
        Some(question)
    );
}
