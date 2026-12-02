// =============================================================================
// Stage - pipeline stage trait
// =============================================================================
use super::context::{PipelineContext, StageKind};
use super::hook::HookRegistry;
use std::{future::Future, pin::Pin};

pub trait Stage: Send + Sync {
    // Live from `main` in non-test builds; `main` is not rooted under the test harness.
    #[cfg_attr(test, allow(dead_code))]
    fn name(&self) -> &'static str;
    /// Semantic StageKind of this stage, used to fire per-stage hooks before and after execute.
    fn kind(&self) -> StageKind;
    fn execute<'a, 'b>(
        &'a self,
        ctx: &'a mut PipelineContext<'b>,
    ) -> Pin<
        Box<dyn Future<Output = Result<(), Box<dyn std::error::Error + Send + Sync>>> + Send + 'a>,
    >;
}

pub type BoxStage = Box<dyn Stage>;

/// Linear pipeline: runs the Stage chain in registration order, firing per-stage
/// hooks around each stage.
pub struct Pipeline {
    stages: Vec<BoxStage>,
}

impl Default for Pipeline {
    fn default() -> Self {
        Self::new()
    }
}

impl Pipeline {
    pub fn new() -> Self {
        Self { stages: Vec::new() }
    }
    pub fn push<S: Stage + 'static>(mut self, s: S) -> Self {
        self.stages.push(Box::new(s));
        self
    }

    pub fn execute<'a, 'b>(
        &'a self,
        ctx: &'a mut PipelineContext<'b>,
        hooks: &'a HookRegistry,
    ) -> Pin<
        Box<dyn Future<Output = Result<(), Box<dyn std::error::Error + Send + Sync>>> + Send + 'a>,
    > {
        // A failed before hook or stage skips that stage's after hooks;
        // any error stops the remaining stages.
        Box::pin(async move {
            for stage in &self.stages {
                let kind = stage.kind();
                hooks.fire_stage_before(ctx, kind)?;
                stage.execute(ctx).await?;
                hooks.fire_stage_after(ctx, kind)?;
            }
            Ok(())
        })
    }
}
