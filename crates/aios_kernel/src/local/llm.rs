use super::*;
use crate::primitives::{LlmReportedTokens, LlmUsageAttribution, LlmUsageRecord};

impl LlmOps for LocalOS {
    fn llm_set_price(&mut self, model: String, price: LlmModelPrice) {
        self.llm_prices.insert(model, price);
    }

    fn llm_price(&self, model: &str) -> LlmModelPrice {
        self.llm_prices
            .get(model)
            .copied()
            .unwrap_or_else(LlmModelPrice::zero)
    }

    fn llm_account_attributed(
        &mut self,
        pid: u64,
        report: LlmUsageReport,
        attribution: LlmUsageAttribution,
    ) -> LlmAccountOutcome {
        let record = self.prepare_usage(pid, report, 0, attribution);
        self.llm_account_prepared_usage(record)
    }

    fn llm_prepare_reported_usage(
        &self,
        pid: u64,
        model: String,
        tokens: LlmReportedTokens,
        attribution: LlmUsageAttribution,
    ) -> LlmUsageRecord {
        self.prepare_usage(
            pid,
            LlmUsageReport {
                model,
                prompt_tokens: tokens.prompt_tokens.unwrap_or_default(),
                completion_tokens: tokens.completion_tokens.unwrap_or_default(),
                cached_prompt_tokens: tokens.cached_prompt_tokens.unwrap_or_default(),
                reasoning_tokens: tokens.reasoning_tokens.unwrap_or_default(),
                latency_ms: 0,
            },
            tokens.unreported_fields(),
            attribution,
        )
    }

    fn llm_account_prepared_usage(&mut self, mut record: LlmUsageRecord) -> LlmAccountOutcome {
        // The payload is only built while tracing is on: a disabled ring would
        // drop the record anyway.
        if self.trace.is_enabled() {
            use crate::types::FastMap;
            let mut fields: FastMap<String, String> = FastMap::default();
            fields.insert("model".to_string(), record.model.clone());
            fields.insert("prompt_tokens".to_string(), record.prompt_tokens.to_string());
            fields.insert(
                "completion_tokens".to_string(),
                record.completion_tokens.to_string(),
            );
            fields.insert(
                "cached_prompt_tokens".to_string(),
                record.cached_prompt_tokens.to_string(),
            );
            fields.insert("latency_ms".to_string(), record.latency_ms.to_string());
            fields.insert("cost_micros".to_string(), record.cost_micros.to_string());
            if record.unreported_token_fields != 0 {
                fields.insert(
                    "unreported_token_fields".to_string(),
                    record.unreported_token_fields.to_string(),
                );
            }
            <Self as TraceOps>::trace_event(
                self,
                "llm.account".to_string(),
                TraceLevel::Info,
                Some(record.pid),
                fields,
                None,
            );
        }

        let charged_cost_micros = record.cost_micros;
        let delta = ResourceUsageDelta {
            tokens_in: record.prompt_tokens,
            tokens_out: record.completion_tokens,
            cost_micros: charged_cost_micros,
            ..Default::default()
        };
        let verdict = <Self as RlimitOps>::rusage_charge(self, record.pid, delta);
        record.seq = self.llm_usage.alloc_seq();
        record.tick = self.tick;
        self.llm_usage.push(record);
        LlmAccountOutcome {
            charged_cost_micros,
            verdict,
        }
    }

    fn llm_usage_drain_since(&self, since_seq: u64) -> Vec<LlmUsageRecord> {
        self.llm_usage.drain_since(since_seq)
    }

    fn llm_usage_head_seq(&self) -> u64 {
        self.llm_usage.head_seq()
    }

    fn llm_usage_set_capacity(&mut self, cap: usize) {
        self.llm_usage.set_capacity(cap);
    }
}

impl LocalOS {
    fn prepare_usage(
        &self,
        pid: u64,
        report: LlmUsageReport,
        unreported_token_fields: u8,
        attribution: LlmUsageAttribution,
    ) -> LlmUsageRecord {
        let price = self.llm_price(&report.model);
        let cost_in = (report.prompt_tokens as u128 * price.prompt_per_1k_micros as u128) / 1_000;
        let cost_out =
            (report.completion_tokens as u128 * price.completion_per_1k_micros as u128) / 1_000;
        let reasoning_tokens =
            if unreported_token_fields & LlmReportedTokens::COMPLETION_UNREPORTED != 0 {
                report.reasoning_tokens
            } else {
                report.reasoning_tokens.min(report.completion_tokens)
            };
        LlmUsageRecord {
            seq: 0,
            tick: self.tick,
            pid,
            model: report.model,
            prompt_tokens: report.prompt_tokens,
            completion_tokens: report.completion_tokens,
            reasoning_tokens,
            total_tokens: report.prompt_tokens.saturating_add(report.completion_tokens),
            cached_prompt_tokens: report.cached_prompt_tokens,
            latency_ms: report.latency_ms,
            cost_micros: cost_in.saturating_add(cost_out).try_into().unwrap_or(u64::MAX),
            unreported_token_fields,
            attribution,
        }
    }
}
