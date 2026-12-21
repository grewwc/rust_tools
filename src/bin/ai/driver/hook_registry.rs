// =============================================================================
// Turn hook firing -- trigger points for turn lifecycle hooks on `App`
// =============================================================================
// driver/hooks.rs currently has shell-level hooks (pre_turn / post_turn scripts); this module
// is responsible for firing in-process hooks registered in `App.hooks` at turn start/end. The registry itself is
// `pipeline::HookRegistry` (StageKind -> callbacks); semantic registration (on_turn_start
// etc.) is done directly by the caller via StageKind mapping -- the driver provides no separate facade type, avoiding
// a reverse dependency from the core `types::App` to the driver.

use crate::ai::history::Message;
use crate::ai::pipeline::hook::HookRegistry;
use crate::ai::pipeline::{PipelineContext, StageKind};
use crate::ai::types::App;

impl App {
    /// Temporarily take the registry to avoid borrowing it alongside
    /// `PipelineContext`'s `&mut App`. Move request messages into the context
    /// and restore them and the registry after the callback, including on `Err`.
    /// Log hook errors without aborting the turn.
    fn fire_hooks<F>(
        &mut self,
        label: &'static str,
        turn_index: usize,
        mut messages: Option<&mut Vec<Message>>,
        f: F,
    ) where
        F: FnOnce(
            &HookRegistry,
            &mut PipelineContext<'_>,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>>,
    {
        let hooks = std::mem::take(&mut self.hooks);
        let owned = messages
            .as_deref_mut()
            .map(|m| std::mem::take(m))
            .unwrap_or_default();
        let mut ctx = PipelineContext::new(self, owned, turn_index);
        let result = f(&hooks, &mut ctx);
        if let Some(m) = messages.as_deref_mut() {
            *m = std::mem::take(&mut ctx.messages);
        }
        self.hooks = hooks;
        if let Err(err) = result {
            eprintln!("[hook] {label} failed: {err}");
        }
    }

    /// Fires turn-start hooks (on_turn_start, mapped to Prepare.before).
    /// turn_index is the real turn number pre-allocated by run_turn, so hooks do not read a fake 0.
    pub(crate) fn fire_turn_start_hooks(&mut self, turn_index: usize) {
        self.fire_hooks("on_turn_start", turn_index, None, |hooks, ctx| {
            hooks.fire_before(ctx, StageKind::Prepare)
        });
    }

    /// Fires turn-end hooks (on_turn_end, mapped to Finalize.after).
    pub(crate) fn fire_turn_end_hooks(&mut self, turn_index: usize) {
        self.fire_hooks("on_turn_end", turn_index, None, |hooks, ctx| {
            hooks.fire_after(ctx, StageKind::Finalize)
        });
    }

    /// Fires before-request-build hooks (on_before_request, mapped to BuildRequest.before).
    /// Uses stage-only firing to avoid double-firing turn-level global hooks; turn_index takes the current
    /// TURN_IDENTITY's real turn number (0 outside a turn). messages is the
    /// real request message being built: hooks may inspect/modify it, and it is written back to the caller regardless of hook success.
    pub(crate) fn fire_before_request_hooks(&mut self, messages: &mut Vec<Message>) {
        let turn_index = crate::ai::driver::runtime_ctx::current_turn_id_or_zero();
        self.fire_hooks(
            "before_request",
            turn_index,
            Some(messages),
            |hooks, ctx| {
                ctx.advance(StageKind::BuildRequest);
                hooks.fire_stage_before(ctx, StageKind::BuildRequest)
            },
        );
    }

    /// Fires after-stream-parse hooks (on_after_stream, mapped to ParseStream.after).
    pub(crate) fn fire_after_stream_hooks(&mut self) {
        let turn_index = crate::ai::driver::runtime_ctx::current_turn_id_or_zero();
        self.fire_hooks("after_stream", turn_index, None, |hooks, ctx| {
            ctx.advance(StageKind::ParseStream);
            hooks.fire_stage_after(ctx, StageKind::ParseStream)
        });
    }

    /// Fires before-tool-execution hooks (on_before_tools, mapped to ExecuteTools.before).
    pub(crate) fn fire_before_tools_hooks(&mut self) {
        let turn_index = crate::ai::driver::runtime_ctx::current_turn_id_or_zero();
        self.fire_hooks("before_tools", turn_index, None, |hooks, ctx| {
            ctx.advance(StageKind::ExecuteTools);
            hooks.fire_stage_before(ctx, StageKind::ExecuteTools)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn turn_hooks_fire_on_app_start_and_end() {
        let mut app = crate::ai::middleware::test_util::test_app();
        let fired = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let f = std::sync::Arc::clone(&fired);
        app.hooks
            .register_before(StageKind::Prepare, "start", move |ctx| {
                ctx.tags.push("start".into());
                f.lock().unwrap().push("start".to_string());
                Ok(())
            });
        let f = std::sync::Arc::clone(&fired);
        let stages = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let s = std::sync::Arc::clone(&stages);
        app.hooks
            .register_after(StageKind::Finalize, "end", move |ctx| {
                s.lock().unwrap().push(ctx.stage);
                f.lock().unwrap().push("end".to_string());
                Ok(())
            });

        app.fire_turn_start_hooks(0);
        app.fire_turn_end_hooks(0);

        assert_eq!(
            *fired.lock().unwrap(),
            vec!["start".to_string(), "end".to_string()]
        );
        // The end hook sees the Finalize stage, not the Prepare default from PipelineContext::new.
        assert_eq!(*stages.lock().unwrap(), vec![StageKind::Finalize]);
    }

    #[test]
    fn turn_hook_failure_is_logged_not_fatal() {
        let mut app = crate::ai::middleware::test_util::test_app();
        app.hooks
            .register_before(StageKind::Prepare, "fail", |_ctx| Err("boom".into()));
        // Hook failure is only logged: it neither aborts the turn nor loses the registry.
        app.fire_turn_start_hooks(0);
        app.fire_turn_end_hooks(0);
        assert_eq!(app.hooks.len(), 1);
    }

    #[test]
    fn intermediate_hooks_fire_only_stage_hooks() {
        let mut app = crate::ai::middleware::test_util::test_app();
        let fired = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let f = std::sync::Arc::clone(&fired);
        app.hooks
            .register_before(StageKind::BuildRequest, "before_request", move |_ctx| {
                f.lock().unwrap().push("before_request".to_string());
                Ok(())
            });
        let f = std::sync::Arc::clone(&fired);
        app.hooks
            .register_after(StageKind::ParseStream, "after_stream", move |_ctx| {
                f.lock().unwrap().push("after_stream".to_string());
                Ok(())
            });
        let f = std::sync::Arc::clone(&fired);
        app.hooks
            .register_before(StageKind::ExecuteTools, "before_tools", move |_ctx| {
                f.lock().unwrap().push("before_tools".to_string());
                Ok(())
            });
        // Global hooks must not be called twice by stage-only firing
        let f = std::sync::Arc::clone(&fired);
        app.hooks.register_global_before("gb", move |_ctx| {
            f.lock().unwrap().push("gb".to_string());
            Ok(())
        });
        let f = std::sync::Arc::clone(&fired);
        app.hooks.register_global_after("ga", move |_ctx| {
            f.lock().unwrap().push("ga".to_string());
            Ok(())
        });

        app.fire_before_request_hooks(&mut Vec::new());
        app.fire_after_stream_hooks();
        app.fire_before_tools_hooks();

        // Only the three stage hooks fired; global hooks did not
        assert_eq!(
            *fired.lock().unwrap(),
            vec![
                "before_request".to_string(),
                "after_stream".to_string(),
                "before_tools".to_string()
            ]
        );
    }

    #[test]
    fn intermediate_hook_failure_is_logged_not_fatal() {
        let mut app = crate::ai::middleware::test_util::test_app();
        app.hooks
            .register_before(StageKind::BuildRequest, "fail", |_ctx| Err("boom".into()));
        app.fire_before_request_hooks(&mut Vec::new());
        app.fire_after_stream_hooks();
        app.fire_before_tools_hooks();
        // Failure is only logged; the registry is not lost
        assert_eq!(app.hooks.len(), 1);
    }

    #[test]
    fn before_request_hook_sees_and_modifies_real_messages() {
        let mut app = crate::ai::middleware::test_util::test_app();
        app.hooks
            .register_before(StageKind::BuildRequest, "req", |ctx| {
                // The hook sees the real request message, not an empty Vec
                assert_eq!(ctx.messages.len(), 1);
                assert_eq!(ctx.messages[0].role, "user");
                // Hooks may rewrite the request message
                ctx.messages.push(Message {
                    role: "assistant".to_string(),
                    content: serde_json::Value::String("hook-injected".to_string()),
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                });
                Ok(())
            });
        let mut messages = vec![Message {
            role: "user".to_string(),
            content: serde_json::Value::String("hi".to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }];
        app.fire_before_request_hooks(&mut messages);
        // The hook's rewrite is written back to the caller without losing messages
        assert_eq!(messages.len(), 2);
        assert_eq!(
            messages[1].content,
            serde_json::Value::String("hook-injected".to_string())
        );
    }

    #[test]
    fn before_request_hook_failure_still_restores_messages() {
        let mut app = crate::ai::middleware::test_util::test_app();
        app.hooks
            .register_before(StageKind::BuildRequest, "fail", |ctx| {
                ctx.messages.push(Message {
                    role: "assistant".to_string(),
                    content: serde_json::Value::String("partial".to_string()),
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                });
                Err("boom".into())
            });
        let mut messages = vec![Message {
            role: "user".to_string(),
            content: serde_json::Value::String("hi".to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }];
        app.fire_before_request_hooks(&mut messages);
        // Failure is only logged; messages are still written back, and the request context is not lost due to mem::take
        assert_eq!(messages.len(), 2);
        assert_eq!(app.hooks.len(), 1);
    }
}
