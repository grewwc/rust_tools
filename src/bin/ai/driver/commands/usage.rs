//! `/usage` interactive command: inspect LLM token-usage statistics.
//!
//! The agent persists the kernel LLM device's audit ledger in the independent
//! `token_usage` table (see [`crate::ai::tools::storage::token_usage_store`]).
//! This command queries and displays that data.
//!
//! Numeric output uses K/M/B suffixes for values of 1,000 or more.

use crate::ai::tools::storage::token_usage_store as store;
use store::UsageGroup;

fn write_usage_help(out: &mut Vec<String>) {
    out.extend([
        "Usage commands:",
        "",
        "  /usage                 show overview (all-time + 3d + 24h totals)",
        "  /usage models [Nd]     per-model usage, sorted by calls desc (default 7d)",
        "  /usage sources [Nd]    usage by main, subagent, proxy, or unknown source (default 7d)",
        "  /usage today           show usage for the last 24 hours (by model)",
        "  /usage 7d              show usage for the last 7 days (by model)",
        "  /usage 30d             show usage for the last 30 days (by model)",
        "  /usage all             show all-time usage (by model)",
        "  /usage daily [N]       show daily breakdown for the last N days (default 14)",
        "  /usage help            show this help",
        "",
    ].map(str::to_owned));
}

/// Use K/M/B suffixes from 1,000 upward; smaller values remain decimal.
fn format_number(n: u64) -> String {
    if n >= 1_000_000_000 {
        let b = n as f64 / 1_000_000_000.0;
        if b >= 100.0 {
            format!("{:.0}B", b)
        } else if b >= 10.0 {
            format!("{:.1}B", b)
        } else {
            format!("{:.2}B", b)
        }
    } else if n >= 1_000_000 {
        let m = n as f64 / 1_000_000.0;
        if m >= 100.0 {
            format!("{:.0}M", m)
        } else if m >= 10.0 {
            format!("{:.1}M", m)
        } else {
            format!("{:.2}M", m)
        }
    } else if n >= 1_000 {
        let k = n as f64 / 1_000.0;
        if k >= 100.0 {
            format!("{:.0}K", k)
        } else if k >= 10.0 {
            format!("{:.1}K", k)
        } else {
            format!("{:.2}K", k)
        }
    } else {
        let s = n.to_string();
        let mut out = String::new();
        for (i, c) in s.chars().rev().enumerate() {
            if i > 0 && i % 3 == 0 {
                out.push(',');
            }
            out.push(c);
        }
        out.chars().rev().collect()
    }
}

/// Share of input tokens the provider served from its prompt cache, as a
/// percentage. `-` when there is no input to divide by.
fn format_cache_ratio(cached: u64, input: u64) -> String {
    if input == 0 {
        return "-".to_string();
    }
    format!("{:.0}%", (cached.min(input) as f64 / input as f64) * 100.0)
}

/// Parse a named window or an hour/day span. `Some(None)` selects all history,
/// `Some(Some(secs))` selects a lookback, and `None` rejects the input.
fn parse_window(arg: &str) -> Option<Option<u64>> {
    let a = arg.trim().to_ascii_lowercase();
    match a.as_str() {
        "" => None,
        "all" | "total" => Some(None),
        "today" | "day" | "1d" | "24h" => Some(Some(86_400)),
        "week" | "7d" => Some(Some(7 * 86_400)),
        "30d" | "month" => Some(Some(30 * 86_400)),
        _ => {
            // Supports the "<N>d" / "<N>h" forms.
            if let Some(num) = a.strip_suffix('d').and_then(|s| s.parse::<u64>().ok()) {
                Some(Some(num.saturating_mul(86_400)))
            } else if let Some(num) = a.strip_suffix('h').and_then(|s| s.parse::<u64>().ok()) {
                Some(Some(num.saturating_mul(3_600)))
            } else {
                None
            }
        }
    }
}

fn parse_daily_arg(arg: &str) -> Option<u64> {
    let a = arg.trim().to_ascii_lowercase();
    if a.is_empty() || a == "daily" || a == "days" || a == "trend" {
        Some(14)
    } else if let Some(n) = a.strip_suffix('d').and_then(|s| s.parse::<u64>().ok()) {
        Some(n)
    } else {
        a.parse::<u64>().ok().or(Some(14))
    }
}

fn window_label(window: Option<u64>) -> String {
    match window {
        None => "all-time".to_string(),
        Some(secs) if secs % 86_400 == 0 => format!("last {}d", secs / 86_400),
        Some(secs) if secs % 3_600 == 0 => format!("last {}h", secs / 3_600),
        Some(secs) => format!("last {}s", secs),
    }
}

fn incomplete_usage_label(incomplete: bool) -> &'static str {
    if incomplete {
        "  (reported fields only)"
    } else {
        ""
    }
}

/// Writes one total line for a time window.
fn write_totals_only(out: &mut Vec<String>, window: Option<u64>) {
    let label = window_label(window);
    match store::query_totals(window) {
        Some(t) => {
            out.push(format!(
                "  {:<14} calls={:>6}  in={:>7}  out={:>7}  think={:>7}  total={:>7}{}",
                format!("[{}]", label),
                format_number(t.calls),
                format_number(t.input),
                format_number(t.output),
                format_number(t.reasoning),
                format_number(t.total),
                incomplete_usage_label(t.incomplete),
            ));
        }
        None => {
            out.push(format!("  [{label}] (no usage store available)"));
        }
    }
}

/// Shows usage by model or source, sorted by call count descending.
fn write_grouped_breakdown(out: &mut Vec<String>, window: Option<u64>, group: UsageGroup) {
    let label = window_label(window);
    let column = group.column();
    match store::query_grouped(window, group) {
        Some(mut rows) if !rows.is_empty() && rows.iter().any(|r| r.calls > 0) => {
            rows.sort_by(|a, b| b.calls.cmp(&a.calls));
            out.push(format!("  [{label} {column}s]  sorted by calls ↓"));
            out.push(format!(
                "      {:<24} {:>6}  {:>7}  {:>6}  {:>7}  {:>7}  {:>7}",
                column, "calls", "in", "cache", "out", "think", "total"
            ));
            for r in rows.iter().filter(|r| r.calls > 0) {
                let cache = if r.cache_ratio_known {
                    format_cache_ratio(r.cached_input, r.input)
                } else {
                    "-".to_string()
                };
                out.push(format!(
                    "      {:<24} {:>6}  {:>7}  {:>6}  {:>7}  {:>7}  {:>7}{}",
                    r.label,
                    format_number(r.calls),
                    format_number(r.input),
                    cache,
                    format_number(r.output),
                    format_number(r.reasoning),
                    format_number(r.total),
                    incomplete_usage_label(r.incomplete),
                ));
            }
        }
        _ => {
            out.push(format!("  [{label} {column}s] 无数据"));
        }
    }
}

fn write_window(out: &mut Vec<String>, window: Option<u64>) {
    let label = window_label(window);
    match store::query_totals(window) {
        Some(t) => {
            // Align the label column width of the header row with the model rows below:
            // header = 2 spaces + 22-wide label = 24; model row = 6 spaces + 18-wide model name = 24.
            // This keeps the calls/in/out/think/total columns vertically aligned between header and model rows.
            out.push(format!(
                "  {:<22} calls={:>6}  in={:>7}  out={:>7}  think={:>7}  total={:>7}{}",
                format!("[{}]", label),
                format_number(t.calls),
                format_number(t.input),
                format_number(t.output),
                format_number(t.reasoning),
                format_number(t.total),
                incomplete_usage_label(t.incomplete),
            ));
            if let Some(rows) = store::query_grouped(window, UsageGroup::Model) {
                for r in rows.iter().filter(|r| r.calls > 0) {
                    out.push(format!(
                        "      {:<18} calls={:>6}  in={:>7}  out={:>7}  think={:>7}  total={:>7}{}",
                        r.label,
                        format_number(r.calls),
                        format_number(r.input),
                        format_number(r.output),
                        format_number(r.reasoning),
                        format_number(r.total),
                        incomplete_usage_label(r.incomplete),
                    ));
                }
            }
        }
        None => {
            out.push(format!("  [{label}] (no usage store available)"));
        }
    }
}

fn write_daily_rows(out: &mut Vec<String>, title: &str, rows: Option<Vec<store::DailyUsage>>) {
    match rows {
        Some(rows) if rows.is_empty() => {
            out.push(format!("  [{title}] 无数据"));
        }
        Some(rows) => {
            out.push(format!("  [{title}]"));
            out.push(format!(
                "      {:<12} {:>6}  {:>7}  {:>7}  {:>7}  {:>7}",
                "date", "calls", "in", "out", "think", "total"
            ));
            for r in &rows {
                out.push(format!(
                    "      {:<12} {:>6}  {:>7}  {:>7}  {:>7}  {:>7}{}",
                    r.day,
                    format_number(r.calls),
                    format_number(r.input),
                    format_number(r.output),
                    format_number(r.reasoning),
                    format_number(r.total),
                    incomplete_usage_label(r.incomplete),
                ));
            }
        }
        None => {
            out.push("  [daily] (no usage store available)".to_owned());
        }
    }
}

pub fn try_handle_usage_command(input: &str) -> Result<bool, Box<dyn std::error::Error>> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    let normalized = if let Some(rest) = trimmed.strip_prefix('/') {
        rest
    } else if let Some(rest) = trimmed.strip_prefix(':') {
        rest
    } else {
        return Ok(false);
    };

    let mut parts = normalized.split_whitespace();
    let Some(cmd) = parts.next() else {
        return Ok(false);
    };
    if !matches!(cmd, "usage" | "tokens" | "token") {
        return Ok(false);
    }

    let arg = normalized[cmd.len()..].trim();
    let mut out = Vec::new();
    if matches!(arg, "help" | "h") {
        write_usage_help(&mut out);
    } else {
        out.push(format!(
            "Token usage  store: {}",
            store::store_path().display()
        ));
        if store::is_enabled() {
            use crate::ai::tools::task_tools::{USAGE_SETTLEMENT_TIMEOUT, flush_pending_usage_settlements};
            let deadline = std::time::Instant::now() + USAGE_SETTLEMENT_TIMEOUT;
            match flush_pending_usage_settlements(deadline, false) {
                Ok(()) => write_usage(&mut out, arg),
                Err(error) => out.push(format!("  [TokenUsage] Usage settlement is pending: {error}")),
            }
        } else {
            out.push("  统计已关闭（ai.token_usage.enable=false）。".to_owned());
        }
    }
    super::print_command_output(&out.join("\n"));
    Ok(true)
}

fn write_usage(out: &mut Vec<String>, arg: &str) {
    if arg.is_empty() {
        out.push(String::new());
        write_totals_only(out, None);
        write_totals_only(out, Some(3 * 86_400));
        write_totals_only(out, Some(86_400));
        out.push(String::new());
        write_daily_rows(out, "daily recent 3d", store::query_recent_days(3));
    } else if let Some((group, sub)) = arg
        .strip_prefix("models")
        .map(|sub| (UsageGroup::Model, sub))
        .or_else(|| {
            arg.strip_prefix("sources")
                .map(|sub| (UsageGroup::Source, sub))
        })
    {
        let sub = sub.trim();
        let window = if sub.is_empty() {
            Some(Some(7 * 86_400))
        } else {
            parse_window(sub)
        };
        match window {
            Some(w) => write_grouped_breakdown(out, w, group),
            None => {
                out.push(format!("  无法识别的时间窗口: '{sub}'"));
                write_usage_help(out);
            }
        }
    } else if matches!(arg, "daily" | "days" | "trend") || arg.ends_with("d") && arg.len() <= 4 {
        let days = parse_daily_arg(arg).unwrap_or(14);
        write_daily_rows(
            out,
            &format!("daily last {days}d"),
            store::query_daily_breakdown(days),
        );
    } else if let Some(window) = parse_window(arg) {
        write_window(out, window);
    } else {
        out.push(format!("  无法识别的时间窗口: '{arg}'"));
        write_usage_help(out);
    }
}

#[cfg(test)]
mod tests {
    use super::format_cache_ratio;

    #[test]
    fn cache_ratio_is_clamped_to_the_input_share() {
        assert_eq!(format_cache_ratio(0, 0), "-");
        assert_eq!(format_cache_ratio(0, 200), "0%");
        assert_eq!(format_cache_ratio(50, 200), "25%");
        assert_eq!(format_cache_ratio(200, 100), "100%");
        assert_eq!(format_cache_ratio(2, 3), "67%");
    }
}
