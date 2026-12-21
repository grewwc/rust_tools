//! `/usage` interactive command: inspect LLM token-usage statistics.
//!
//! The agent persists the kernel LLM device's audit ledger in the independent
//! `token_usage` table (see [`crate::ai::tools::storage::token_usage_store`]).
//! This command queries and displays that data.
//!
//! Numeric output uses K/M/B suffixes for values of 1,000 or more.

use crate::ai::tools::storage::token_usage_store as store;

fn print_usage_help() {
    println!("Usage commands:");
    println!();
    println!("  /usage                 show overview (all-time + 7d + 24h totals)");
    println!("  /usage models [Nd]     per-model usage, sorted by calls desc (default 7d)");
    println!("  /usage today           show usage for the last 24 hours (by model)");
    println!("  /usage 7d              show usage for the last 7 days (by model)");
    println!("  /usage 30d             show usage for the last 30 days (by model)");
    println!("  /usage all             show all-time usage (by model)");
    println!("  /usage daily [N]       show daily breakdown for the last N days (default 14)");
    println!("  /usage help            show this help");
    println!();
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

/// Prints only one total line for a time window (for the compact overview).
fn print_totals_only(window: Option<u64>) {
    let label = window_label(window);
    match store::query_totals(window) {
        Some(t) => {
            println!(
                "  {:<14} calls={:>6}  in={:>7}  out={:>7}  think={:>7}  total={:>7}",
                format!("[{}]", label),
                format_number(t.calls),
                format_number(t.input),
                format_number(t.output),
                format_number(t.reasoning),
                format_number(t.total)
            );
        }
        None => {
            println!("  [{}] (no usage store available)", label);
        }
    }
}

/// Shows usage by model, sorted by call count (calls) descending.
fn print_models_breakdown(window: Option<u64>) {
    let label = window_label(window);
    match store::query_by_model(window) {
        Some(mut rows) if !rows.is_empty() && rows.iter().any(|r| r.calls > 0) => {
            rows.sort_by(|a, b| b.calls.cmp(&a.calls));
            println!("  [{} models]  sorted by calls ↓", label);
            println!(
                "      {:<24} {:>6}  {:>7}  {:>6}  {:>7}  {:>7}  {:>7}",
                "model", "calls", "in", "cache", "out", "think", "total"
            );
            for r in rows.iter().filter(|r| r.calls > 0) {
                println!(
                    "      {:<24} {:>6}  {:>7}  {:>6}  {:>7}  {:>7}  {:>7}",
                    r.model,
                    format_number(r.calls),
                    format_number(r.input),
                    format_cache_ratio(r.cached_input, r.input),
                    format_number(r.output),
                    format_number(r.reasoning),
                    format_number(r.total)
                );
            }
        }
        _ => {
            println!("  [{} models] 无数据", label);
        }
    }
}

fn print_window(window: Option<u64>) {
    let label = window_label(window);
    match store::query_totals(window) {
        Some(t) => {
            // Align the label column width of the header row with the model rows below:
            // header = 2 spaces + 22-wide label = 24; model row = 6 spaces + 18-wide model name = 24.
            // This keeps the calls/in/out/think/total columns vertically aligned between header and model rows.
            println!(
                "  {:<22} calls={:>6}  in={:>7}  out={:>7}  think={:>7}  total={:>7}",
                format!("[{}]", label),
                format_number(t.calls),
                format_number(t.input),
                format_number(t.output),
                format_number(t.reasoning),
                format_number(t.total)
            );
            if let Some(rows) = store::query_by_model(window) {
                for r in rows.iter().filter(|r| r.calls > 0) {
                    println!(
                        "      {:<18} calls={:>6}  in={:>7}  out={:>7}  think={:>7}  total={:>7}",
                        r.model,
                        format_number(r.calls),
                        format_number(r.input),
                        format_number(r.output),
                        format_number(r.reasoning),
                        format_number(r.total)
                    );
                }
            }
        }
        None => {
            println!("  [{}] (no usage store available)", label);
        }
    }
}

fn print_daily_breakdown(days: u64) {
    match store::query_daily_breakdown(days) {
        Some(rows) if rows.is_empty() => {
            println!("  [daily last {}d] 无数据", days);
        }
        Some(rows) => {
            println!("  [daily last {}d]", days);
            println!(
                "      {:<12} {:>6}  {:>7}  {:>7}  {:>7}  {:>7}",
                "date", "calls", "in", "out", "think", "total"
            );
            for r in &rows {
                println!(
                    "      {:<12} {:>6}  {:>7}  {:>7}  {:>7}  {:>7}",
                    r.day,
                    format_number(r.calls),
                    format_number(r.input),
                    format_number(r.output),
                    format_number(r.reasoning),
                    format_number(r.total)
                );
            }
        }
        None => {
            println!("  [daily] (no usage store available)");
        }
    }
}

/// Print the N most recent days that have data (no time window; empty days are skipped).
fn print_recent_days(limit: usize) {
    match store::query_recent_days(limit) {
        Some(rows) if rows.is_empty() => {
            println!("  [daily recent {}d] 无数据", limit);
        }
        Some(rows) => {
            println!("  [daily recent {}d]", limit);
            println!(
                "      {:<12} {:>6}  {:>7}  {:>7}  {:>7}  {:>7}",
                "date", "calls", "in", "out", "think", "total"
            );
            for r in &rows {
                println!(
                    "      {:<12} {:>6}  {:>7}  {:>7}  {:>7}  {:>7}",
                    r.day,
                    format_number(r.calls),
                    format_number(r.input),
                    format_number(r.output),
                    format_number(r.reasoning),
                    format_number(r.total)
                );
            }
        }
        None => {
            println!("  [daily] (no usage store available)");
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
    if matches!(arg, "help" | "h") {
        print_usage_help();
        return Ok(true);
    }

    println!("Token usage  store: {}", store::store_path().display());
    if !store::is_enabled() {
        println!("  统计已关闭（ai.token_usage.enable=false）。");
        return Ok(true);
    }

    if arg.is_empty() {
        // Default: compact overview -- all history + last 3d + last 24h totals + trend for the last 3 days with data.
        // For a per-model breakdown use /usage models [Nd].
        println!();
        print_totals_only(None);
        print_totals_only(Some(3 * 86_400));
        print_totals_only(Some(86_400));
        println!();
        print_recent_days(3);
    } else if let Some(sub) = arg.strip_prefix("models") {
        // /usage models [Nd|today|7d|30d|all] -- per-model breakdown, calls descending, default 7d.
        let sub = sub.trim();
        let window = if sub.is_empty() {
            Some(Some(7 * 86_400))
        } else {
            parse_window(sub)
        };
        match window {
            Some(w) => print_models_breakdown(w),
            None => {
                println!("  无法识别的时间窗口: '{}'", sub);
                print_usage_help();
            }
        }
    } else if matches!(arg, "daily" | "days" | "trend") || arg.ends_with("d") && arg.len() <= 4 {
        let days = parse_daily_arg(arg).unwrap_or(14);
        print_daily_breakdown(days);
    } else if let Some(window) = parse_window(arg) {
        print_window(window);
    } else {
        println!("  无法识别的时间窗口: '{}'", arg);
        print_usage_help();
    }
    Ok(true)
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
