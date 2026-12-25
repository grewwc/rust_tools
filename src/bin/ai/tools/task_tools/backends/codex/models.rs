use std::io::{BufRead, BufReader, Read, Take, Write};
use std::process::{ChildStdin, ChildStdout, Command};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use rust_tools::commonw::FastSet;
use serde_json::{Value, json};

use crate::ai::config_schema::AiConfig;

use super::super::super::{exec::process::ExecChildGuard, model_catalog};
use super::{DESCRIPTOR, launch};

const DISCOVERY_TIMEOUT: Duration = Duration::from_secs(3);
const REAP_TIMEOUT: Duration = Duration::from_millis(250);
const MAX_OUTPUT_BYTES: u64 = 128 * 1024;
const MAX_PAGES: u64 = 64;

fn model_defaults() -> (Option<String>, Option<String>) {
    (
        std::env::var("CODEX_MODEL").ok(),
        crate::commonw::configw::get_all_config().get_opt(AiConfig::CODEX_DEFAULT_MODEL),
    )
}

pub(super) fn model_for(explicit: Option<&str>, session: Option<&str>) -> Option<String> {
    let (env, config) = model_defaults();
    resolve_model(explicit, session, env.as_deref(), config.as_deref())
}

pub(super) fn resolve_model(
    explicit: Option<&str>,
    session: Option<&str>,
    env: Option<&str>,
    config: Option<&str>,
) -> Option<String> {
    [explicit, session, env, config]
        .into_iter()
        .flatten()
        .map(str::trim)
        .find(|model| !model.is_empty())
        .map(str::to_owned)
}

pub(super) fn model_names() -> Vec<String> {
    let binary = launch::binary();
    let names = model_catalog::cached_model_names(DESCRIPTOR.id, &binary, || {
        discover(&binary, DISCOVERY_TIMEOUT)
    });
    if !names.is_empty() {
        return names;
    }
    let (env, config) = model_defaults();
    model_catalog::filter_model_names([env.as_deref(), config.as_deref()].into_iter().flatten())
}

pub(super) fn discover(binary: &str, timeout: Duration) -> Vec<String> {
    let deadline = Instant::now() + timeout;
    let mut command = Command::new(binary);
    command.args(["app-server", "--listen", "stdio://"]);
    let Ok(mut child) = ExecChildGuard::spawn_probe(&mut command, REAP_TIMEOUT) else {
        return Vec::new();
    };
    let stdin = child.stdin.take().expect("piped app-server stdin");
    let stdout = child.stdout.take().expect("piped app-server stdout");
    let (send, receive) = mpsc::sync_channel(1);
    let reader = std::thread::Builder::new()
        .name("codex-model-catalog".to_owned())
        .spawn(move || {
            let _ = send.send(read_catalog(stdin, stdout));
        });
    let names = reader.ok().and_then(|_| {
        receive
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .ok()
            .flatten()
    });
    // One-shot completion can exit as soon as discovery returns.
    drop(child);
    names.unwrap_or_default()
}

struct Connection {
    stdin: ChildStdin,
    stdout: BufReader<Take<ChildStdout>>,
    consumed: u64,
}

impl Connection {
    fn send(&mut self, message: Value) -> Option<()> {
        serde_json::to_writer(&mut self.stdin, &message).ok()?;
        self.stdin.write_all(b"\n").ok()
    }

    fn response(&mut self, id: u64) -> Option<Value> {
        let mut line = String::new();
        loop {
            line.clear();
            let read = self.stdout.read_line(&mut line).ok()? as u64;
            self.consumed += read;
            if read == 0 || self.consumed > MAX_OUTPUT_BYTES {
                return None;
            }
            let Ok(message) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            if message["id"].as_u64() == Some(id) && message.get("method").is_none() {
                return message.get("result").cloned();
            }
        }
    }
}

fn read_catalog(stdin: ChildStdin, stdout: ChildStdout) -> Option<Vec<String>> {
    let mut connection = Connection {
        stdin,
        stdout: BufReader::new(stdout.take(MAX_OUTPUT_BYTES + 1)),
        consumed: 0,
    };
    connection.send(json!({
        "id": 0, "method": "initialize",
        "params": {"clientInfo": {"name": "a", "version": env!("CARGO_PKG_VERSION")}}
    }))?;
    connection.response(0)?;
    connection.send(json!({"method": "initialized"}))?;

    let mut models = Vec::new();
    let mut cursor = None;
    let mut seen_cursors = FastSet::default();
    for id in 1..=MAX_PAGES {
        connection.send(json!({"id": id, "method": "model/list", "params": {"cursor": cursor}}))?;
        let page = connection.response(id)?;
        models.extend(
            page["data"]
                .as_array()?
                .iter()
                .filter_map(|entry| entry["model"].as_str().map(str::to_owned)),
        );
        match page.get("nextCursor") {
            None | Some(Value::Null) => {
                return Some(model_catalog::filter_model_names(
                    models.iter().map(String::as_str),
                ));
            }
            Some(Value::String(next)) if !next.is_empty() && seen_cursors.insert(next.clone()) => {
                cursor = Some(next.clone());
            }
            _ => return None,
        }
    }
    None
}
