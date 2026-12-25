use std::{
    io::{self, IsTerminal},
    path::{Path, PathBuf},
    sync::atomic::Ordering,
};

use rust_tools::commonw::FastSet;

use crate::ai::{
    background::{self, ServeLiveKind},
    history::{
        ProxyInputImage, ProxyReplyMetadata, SessionProxyTarget, SessionServeProxy, SessionStore,
        append_proxy_input, append_proxy_reply, proxy_side_note_delivery_message,
        proxy_side_note_message_id, read_proxy_delivery_attempt,
    },
    request::{LlmUsageAccount, resolve_reasoning_effort},
    stream::side_note_input::{SideNoteInputGuard, side_note_input_enabled},
    tools::storage::file_store::app_configured_write_roots,
    tools::task_tools::{
        BackendId, ExecutionIdentity, HOST_SANDBOX, ModelContext, ProxyLaunch, ProxyOutputMode,
        WorkerModelInput, backends::backend_registry, run_proxy_turn,
    },
    types::{App, clear_stream_cancel, take_stream_cancelled},
};

use super::{
    commands, input,
    print::{print_line, sanitize_for_terminal},
    runtime_ctx,
    side_note::{PendingSideNotes, commit_side_note_snapshot, read_next_proxy_side_note},
    signal::ForegroundTurnGuard,
};

mod app_server;
mod reply;
#[cfg(all(test, unix))]
mod app_server_tests;

pub(super) const COMMANDS: [&str; 2] = ["/proxy", ":proxy"];

pub(in crate::ai) struct ProxyMode {
    target: SessionProxyTarget,
    thread: Option<ProxyThread>,
}

#[derive(Clone)]
struct ProxyThread {
    id: String,
    cwd: PathBuf,
    session_id: String,
}

fn is_command_word(word: &str) -> bool {
    COMMANDS.contains(&word)
}

pub(in crate::ai) fn is_command(input: &str) -> bool {
    input.split_whitespace().next().is_some_and(is_command_word)
}

pub(in crate::ai) fn should_relay(input: &str) -> bool {
    !input.trim().is_empty() && !is_command(input) && !commands::is_proxy_local_command(input)
}

fn notice(message: &str) {
    if background::is_serve_child() {
        commands::print_command_output(message);
    } else {
        print_line(message);
    }
}

fn report_error(message: String) -> io::Result<()> {
    if background::serve_live_streaming() {
        background::publish_serve_json_frame(ServeLiveKind::RequestError, &message);
    } else if background::is_serve_child() {
        return Err(io::Error::other(message));
    } else {
        eprintln!("{message}");
    }
    Ok(())
}

pub(super) fn identity(app: &App) -> Option<ExecutionIdentity> {
    resolve_identity(app, &app.proxy_mode.as_ref()?.target)
}

fn resolve_identity(app: &App, target: &SessionProxyTarget) -> Option<ExecutionIdentity> {
    let backend = target
        .backend(app.session_default_subagent_backend)?
        .resolve();
    let model = target.worker_model(app.worker_model(backend.descriptor().id));
    let worker_model = if target.is_legacy() {
        WorkerModelInput::Select {
            explicit: model,
            session: None,
        }
    } else {
        WorkerModelInput::Resolved(model)
    };
    // Explicit proxy picks use the main session's effective effort for its
    // current model: the CLI/session override, then the agent and registry defaults.
    let effort = resolve_reasoning_effort(app, &app.current_model);
    Some(backend.attribution(&ModelContext {
        kernel_model: &app.current_model,
        worker_model,
        kernel_reasoning_effort: None,
        backend_reasoning_effort: effort.as_ref().map(|effort| effort.as_str()),
        selection_explanation: "",
    }))
}

pub(super) fn invalidate_thread(app: &mut App) {
    if let Some(mode) = app.proxy_mode.as_mut() {
        mode.thread = None;
    }
}

pub(super) fn exit_if_backend_changed(app: &mut App) {
    if app.proxy_mode.as_ref().is_some_and(|mode| {
        mode.target
            .backend(app.session_default_subagent_backend)
            .is_none()
    }) {
        app.proxy_mode = None;
        notice("[proxy] Exited proxy mode because the subagent backend changed.");
    }
}

pub(super) fn may_handle_serve_prompt(app: &App) -> io::Result<bool> {
    // Only proxy controls or a saved mode need the proxy turn leases.
    // Re-read the saved thread once those leases are held.
    Ok(!app.cli.args.is_empty()
        && (is_command(&app.cli.args.join(" "))
            || SessionStore::new(&app.config.history_file)
                .read_session_serve_proxy(&app.session_id)?
                .is_some()))
}

pub(super) fn take_pending_serve_prompt(app: &mut App) -> io::Result<Option<String>> {
    if app.cli.args.is_empty() {
        return Ok(None);
    }
    restore_serve_mode(app)?;
    // The daemon classified the original submission before adding native
    // skill references. In proxy text the same leading bytes are literal.
    if background::serve_prompt_has_native_skill_prefix() {
        return Ok(None);
    }
    let prompt = app.cli.args.join(" ");
    if is_command(&prompt) || (app.proxy_mode.is_some() && should_relay(&prompt)) {
        app.cli.args.clear();
        return Ok(Some(prompt));
    }
    Ok(None)
}

fn restore_serve_mode(app: &mut App) -> io::Result<()> {
    let store = SessionStore::new(&app.config.history_file);
    let Some(mut proxy) = store.read_session_serve_proxy(&app.session_id)? else {
        return Ok(());
    };
    let cwd = runtime_ctx::effective_cwd()?;
    let Some(backend) = proxy.active_backend(&cwd, app.session_default_subagent_backend) else {
        store.write_session_serve_proxy(&app.session_id, None)?;
        notice("[proxy] Exited proxy mode after the directory or subagent backend changed.");
        return Ok(());
    };
    let thread = proxy.thread_backend_binding().map(|(_, id)| id);
    if thread.is_none()
        && (proxy.thread_id.is_some()
            || read_proxy_delivery_attempt(&app.session_history_file)?.is_some())
    {
        let incompatible = proxy.thread_id.take().is_some();
        proxy.thread_sandbox = None;
        store.write_session_serve_proxy(&app.session_id, Some(&proxy))?;
        if incompatible {
            notice(&format!(
                "[proxy] The saved thread is incompatible. The next relayed message starts a new {} thread.",
                backend.resolve().descriptor().text.display_name
            ));
        }
    }
    app.proxy_mode = Some(ProxyMode {
        target: proxy.target,
        thread: thread.map(|id| ProxyThread {
            id,
            cwd: proxy.cwd,
            session_id: proxy.session_id,
        }),
    });
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
enum ProxyCommand<'a> {
    Enter {
        backend: Option<BackendId>,
        model: Option<&'a str>,
    },
    Off,
}

pub(in crate::ai) fn proxy_usage() -> String {
    let backends = backend_registry()
        .descriptors()
        .filter(|descriptor| descriptor.supports_proxy)
        .map(|descriptor| descriptor.id.as_str())
        .collect::<Vec<_>>()
        .join("|");
    format!("[off|{backends}] [model]")
}

fn unsupported_backend(backend: &str) -> String {
    format!(
        "Unsupported proxy backend '{backend}'. Usage: /proxy {}",
        proxy_usage()
    )
}

fn parse_command(input: &str) -> Option<Result<ProxyCommand<'_>, String>> {
    let mut words = input.split_whitespace();
    if !is_command_word(words.next()?) {
        return None;
    }
    Some(match (words.next(), words.next(), words.next()) {
        (None, None, None) => Ok(ProxyCommand::Enter {
            backend: None,
            model: None,
        }),
        (Some("off"), None, None) => Ok(ProxyCommand::Off),
        (Some("off"), _, _) => Err("/proxy off takes no arguments.".to_string()),
        (Some(word), model, None) => match backend_registry().canonical_id(word) {
            Some(backend) if backend.resolve().descriptor().supports_proxy => {
                Ok(ProxyCommand::Enter {
                    backend: Some(backend),
                    model,
                })
            }
            _ => Err(unsupported_backend(word)),
        },
        _ => Err(format!("Expected /proxy {}.", proxy_usage())),
    })
}

fn enter_mode(
    app: &mut App,
    backend: Option<BackendId>,
    model: Option<&str>,
    serve_child: bool,
) -> io::Result<()> {
    if app.proxy_mode.is_some() && backend.is_none() && model.is_none() {
        notice("[proxy] Already active. Use /proxy off to exit.");
        return Ok(());
    }
    let inherit_session_backend = backend.is_none();
    let backend = backend.unwrap_or(app.session_default_subagent_backend);
    let implementation = backend.resolve();
    if !implementation.descriptor().supports_proxy {
        return report_error(format!("[proxy] {}", unsupported_backend(backend.as_str())));
    }
    let session = if inherit_session_backend {
        app.worker_model(backend)
    } else {
        None
    };
    let model = implementation
        .attribution(&ModelContext {
            kernel_model: "",
            worker_model: WorkerModelInput::Select {
                explicit: model,
                session,
            },
            kernel_reasoning_effort: None,
            backend_reasoning_effort: None,
            selection_explanation: "",
        })
        .worker_model_override;
    let target = SessionProxyTarget::Selected {
        backend: backend.as_str().to_owned(),
        model,
        inherit_session_backend,
    };
    if app
        .proxy_mode
        .as_ref()
        .is_some_and(|mode| mode.target == target)
    {
        notice("[proxy] Already active. Use /proxy off to exit.");
        return Ok(());
    }
    let cwd = runtime_ctx::effective_cwd()?;
    let thread = app
        .proxy_mode
        .as_ref()
        .filter(|mode| mode.target.backend(app.session_default_subagent_backend) == Some(backend))
        .and_then(|mode| mode.thread.as_ref())
        .filter(|thread| thread.cwd == cwd && thread.session_id == app.session_id)
        .cloned();
    if serve_child {
        // Live threads come from host-sandbox launches or validated restores.
        let proxy = SessionServeProxy {
            session_id: app.session_id.clone(),
            cwd,
            thread_id: thread
                .as_ref()
                .map(|thread| format!("{}:{}", backend.as_str(), thread.id)),
            thread_sandbox: thread.as_ref().map(|_| HOST_SANDBOX.to_owned()),
            target: target.clone(),
        };
        if let Err(error) = SessionStore::new(&app.config.history_file)
            .write_session_serve_proxy(&app.session_id, Some(&proxy))
        {
            return report_error(format!("[proxy] Could not save proxy mode ({error})."));
        }
    }
    app.proxy_mode = Some(ProxyMode { target, thread });
    let identity = identity(app).expect("selection resolved a supported backend");
    let effort = identity.reasoning_effort.as_deref().unwrap_or("default");
    notice(&format!(
        "[proxy] {backend} model {} with reasoning effort {effort}. Input outside recognized REPL commands goes to {backend}. Use /proxy off to exit.",
        identity.model,
        backend = identity.backend.as_str(),
    ));
    Ok(())
}

pub(super) fn try_handle_command(app: &mut App, input: &str) -> io::Result<bool> {
    let Some(command) = parse_command(input) else {
        return Ok(false);
    };
    let serve_child = background::is_serve_child();
    if !serve_child && !has_local_terminal() {
        notice("[proxy] Proxy mode is available in the local terminal REPL and serve.");
        return Ok(true);
    }
    match command {
        Ok(ProxyCommand::Enter { backend, model }) => enter_mode(app, backend, model, serve_child)?,
        Ok(ProxyCommand::Off) => {
            if app.proxy_mode.is_none() {
                notice("[proxy] Proxy mode is already off.");
            } else if serve_child
                && let Err(error) = SessionStore::new(&app.config.history_file)
                    .write_session_serve_proxy(&app.session_id, None)
            {
                report_error(format!("[proxy] Could not clear proxy mode ({error})."))?;
            } else {
                app.proxy_mode = None;
                notice("[proxy] Exited proxy mode.");
            }
        }
        Err(error) => report_error(format!("[proxy] {error}"))?,
    }
    Ok(true)
}

pub(super) fn has_local_terminal() -> bool {
    io::stdin().is_terminal() && io::stdout().is_terminal()
}

pub(super) async fn submit(app: &mut App, prompt: &str) -> io::Result<()> {
    let uploads: Vec<(String, PathBuf)> = background::serve_proxy_images()
        .map(serde_json::from_str)
        .transpose()
        .map_err(io::Error::other)?
        .unwrap_or_default();
    submit_in_mode(app, prompt, background::is_serve_child(), &uploads).await
}

fn prepare_proxy_input(
    prompt: &str,
    uploads: &[(String, PathBuf)],
    cwd: &Path,
    assets_dir: &Path,
) -> io::Result<ProxyInput> {
    let mut text = prompt.to_owned();
    let references = input::extract_inline_image_placeholders(&mut text);
    let assets_dir = std::path::absolute(assets_dir)?;
    let captured = uploads
        .iter()
        .filter_map(|(name, path)| {
            let asset = path.strip_prefix(&assets_dir).ok()?.to_str()?;
            Some(ProxyInputImage {
                name: name.clone(),
                asset: asset.to_owned(),
            })
        })
        .collect();
    if references.is_empty() {
        return Ok(ProxyInput {
            text,
            paths: uploads.iter().map(|(_, path)| path.clone()).collect(),
            captured,
        });
    }
    let canonical_assets = assets_dir.canonicalize().ok();
    let mut remaining: Vec<_> = uploads.iter().collect();
    let mut images = Vec::new();
    for reference in references {
        if reference.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Image placeholder has an empty path",
            ));
        }
        if let Some(index) = remaining.iter().position(|(name, _)| name == &reference) {
            images.push(remaining.remove(index).1.clone());
            continue;
        }
        // A repeated upload reference points to the already attached file.
        if uploads.iter().any(|(name, _)| name == &reference) {
            continue;
        }
        if !crate::ai::files::is_image_path(&reference) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Unsupported image path: {reference}"),
            ));
        }
        let mut candidate = cwd.join(&reference);
        // Match native input's cwd-first lookup and bare session asset fallback.
        if !candidate.is_file() && !reference.contains(['/', '\\']) {
            candidate = assets_dir.join(&reference);
        }
        let in_assets = candidate.starts_with(&assets_dir)
            || canonical_assets
                .as_ref()
                .is_some_and(|root| candidate.starts_with(root));
        let path = candidate.canonicalize().map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("Unable to read image {}: {error}", candidate.display()),
            )
        })?;
        if in_assets
            && !canonical_assets
                .as_ref()
                .is_some_and(|root| path.starts_with(root))
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "Image resolves outside the session assets: {}",
                    candidate.display()
                ),
            ));
        }
        if !path.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Image is not a file: {}", candidate.display()),
            ));
        }
        images.push(path);
    }
    images.extend(remaining.into_iter().map(|(_, path)| path.clone()));
    let mut seen = FastSet::default();
    images.retain(|path| seen.insert(path.clone()));
    Ok(ProxyInput {
        text,
        paths: images,
        captured,
    })
}

#[derive(Debug, Default)]
struct ProxyInput {
    text: String,
    paths: Vec<PathBuf>,
    captured: Vec<ProxyInputImage>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProxyTransport {
    PreferAppServer,
    Exec,
}

async fn submit_in_mode(
    app: &mut App,
    prompt: &str,
    serve_child: bool,
    uploads: &[(String, PathBuf)],
) -> io::Result<()> {
    let transport = if serve_child {
        ProxyTransport::PreferAppServer
    } else {
        ProxyTransport::Exec
    };
    submit_with_transport(app, prompt, serve_child, uploads, transport).await
}

async fn submit_with_transport(
    app: &mut App,
    prompt: &str,
    serve_child: bool,
    uploads: &[(String, PathBuf)],
    transport: ProxyTransport,
) -> io::Result<()> {
    let Some(identity) = identity(app) else {
        notice(&format!("[proxy] Usage: /proxy {}", proxy_usage()));
        return Ok(());
    };
    let cwd = match runtime_ctx::effective_cwd() {
        Ok(cwd) => cwd,
        Err(error) => {
            return report_error(format!(
                "[proxy] Cannot read the working directory ({error})."
            ));
        }
    };
    let backend_input = if serve_child {
        let assets_dir =
            SessionStore::new(&app.config.history_file).session_assets_dir(&app.session_id);
        match prepare_proxy_input(prompt, uploads, &cwd, &assets_dir) {
            Ok(input) => input,
            Err(error) => {
                return report_error(format!(
                    "[proxy] {}",
                    sanitize_for_terminal(&error.to_string())
                ));
            }
        }
    } else {
        ProxyInput {
            text: prompt.to_owned(),
            ..Default::default()
        }
    };
    let Some(mode) = app.proxy_mode.as_mut() else {
        return Ok(());
    };
    if mode
        .thread
        .as_ref()
        .is_some_and(|thread| thread.cwd != cwd || thread.session_id != app.session_id)
    {
        // A resumed thread keeps its original workspace.
        mode.thread = None;
        notice(&format!(
            "[proxy] Starting a new {} thread for the current session and directory.",
            identity.backend.as_str()
        ));
    }
    clear_stream_cancel(app);
    input::ensure_stdout_blocking();
    let foreground = ForegroundTurnGuard::enter();
    if serve_child && app.shutdown.load(Ordering::Acquire) {
        return Ok(());
    }
    // The local terminal queues Ctrl+G guidance for its next native turn.
    let side_note_input = side_note_input_enabled().then(|| {
        SideNoteInputGuard::spawn(
            app.session_history_file.clone(),
            app.session_id.clone(),
            app.active_persona.id.clone(),
            identity.model.clone(),
        )
    });
    // Give the direct CLI a billing PID for this submission without starting
    // an agent turn or publishing a task result.
    let account = LlmUsageAccount::new(
        app.os.clone(),
        app.os.lock().unwrap().begin_foreground(
            format!("{} proxy", identity.backend.as_str()),
            String::new(),
            10,
            usize::MAX,
            None,
        ),
    );
    let result = relay_submission(
        app,
        prompt,
        &backend_input,
        serve_child,
        &cwd,
        &identity,
        &account,
        transport,
    )
    .await;
    drop(side_note_input);
    drop(foreground);
    let interrupted = take_stream_cancelled(app);
    let status = if interrupted {
        "Interrupted"
    } else if matches!(&result, Ok(true)) {
        "Completed"
    } else {
        "Failed"
    };
    super::TASK_PID.sync_scope(Some(account.pid), || {
        super::terminate_and_cleanup(
            account.os.lock().unwrap().as_mut(),
            account.pid,
            status.to_string(),
            false,
        );
    });
    result.map(|_| ())
}

async fn relay_submission(
    app: &mut App,
    prompt: &str,
    input: &ProxyInput,
    serve_child: bool,
    cwd: &Path,
    identity: &ExecutionIdentity,
    account: &LlmUsageAccount,
    transport: ProxyTransport,
) -> io::Result<bool> {
    let try_app_server = transport == ProxyTransport::PreferAppServer
        && serve_child
        && identity.backend.resolve().app_server_profile().is_some();
    if try_app_server
        && let Some(result) = app_server::relay(app, prompt, input, cwd, identity, account).await?
    {
        return Ok(result);
    }
    let input_message_id = serve_child
        .then(|| append_serve_input(app, prompt, identity.backend, &input.captured))
        .transpose()?;
    // A startup fallback can deliver the explicit prompt through exec.
    // Side notes wait for an app-server session to own their delivery.
    relay_exec(
        app,
        input,
        input_message_id,
        cwd,
        identity,
        account,
        !try_app_server,
    )
    .await
}

fn append_serve_input(
    app: &App, prompt: &str, backend: BackendId, images: &[ProxyInputImage],
) -> io::Result<i64> {
    let id = append_proxy_input(&app.session_history_file, prompt.to_owned(), images)?;
    background::publish_serve_proxy_backend(backend.as_str());
    Ok(id)
}

fn save_proxy_thread(
    app: &mut App,
    cwd: &Path,
    identity: &ExecutionIdentity,
    session: Option<&str>,
    serve_child: bool,
) -> io::Result<()> {
    let mode = app.proxy_mode.as_mut().expect("proxy is active");
    let backend = identity.backend.as_str();
    let target = if session.is_some() {
        SessionProxyTarget::Selected {
            backend: backend.to_owned(),
            model: identity.worker_model_override.clone(),
            inherit_session_backend: mode.target.follows_session_backend(),
        }
    } else {
        mode.target.clone()
    };
    if serve_child {
        SessionStore::new(&app.config.history_file).write_session_serve_proxy(
            &app.session_id,
            Some(&SessionServeProxy {
                session_id: app.session_id.clone(),
                cwd: cwd.to_path_buf(),
                thread_id: session.map(|id| format!("{backend}:{id}")),
                thread_sandbox: session.map(|_| HOST_SANDBOX.to_owned()),
                target: target.clone(),
            }),
        )?;
    }
    mode.target = target;
    mode.thread = session.map(|id| ProxyThread {
        id: id.to_owned(),
        cwd: cwd.to_path_buf(),
        session_id: app.session_id.clone(),
    });
    Ok(())
}

async fn relay_exec(
    app: &mut App,
    input: &ProxyInput,
    input_message_id: Option<i64>,
    cwd: &Path,
    identity: &ExecutionIdentity,
    account: &LlmUsageAccount,
    drain_side_notes: bool,
) -> io::Result<bool> {
    let serve_child = input_message_id.is_some();
    let backend = identity.backend;
    let name = backend.resolve().descriptor().text.display_name;
    let store = SessionStore::new(&app.config.history_file);
    let assets_dir = store.session_assets_dir(&app.session_id);
    let mut session = app
        .proxy_mode
        .as_ref()
        .and_then(|mode| mode.thread.as_ref())
        .map(|thread| thread.id.clone());
    let cancel = app.cancel_stream.clone();
    let writable_roots = app_configured_write_roots(cwd, app);
    let mut pending: Option<PendingSideNotes> = None;
    loop {
        let follow_up = pending.is_some();
        let note_input = pending
            .as_ref()
            .map(|batch| prepare_proxy_input(&batch.notes()[0].content, &[], cwd, &assets_dir))
            .transpose()?;
        let current_input = note_input.as_ref().unwrap_or(input);
        let output_mode = if let Some(batch) = &pending {
            ProxyOutputMode::Buffered {
                delivery_id: batch.delivery_id().to_owned(),
            }
        } else {
            input_message_id.map_or(ProxyOutputMode::Terminal, ProxyOutputMode::Streaming)
        };
        let outcome = run_proxy_turn(
            ProxyLaunch {
                cwd,
                writable_roots: &writable_roots,
                images: &current_input.paths,
                session_id: session.as_deref(),
                identity,
            },
            &current_input.text,
            cancel.clone(),
            account.clone(),
            output_mode,
        )
        .await;
        if outcome
            .as_ref()
            .is_ok_and(|outcome| outcome.resume_rejected)
        {
            if follow_up {
                report_error(format!(
                    "[proxy] Could not resume the {name} thread for a side note."
                ))?;
                return Ok(false);
            }
            session = None;
            save_proxy_thread(app, cwd, identity, None, serve_child)?;
            if !cancel.load(Ordering::Acquire) {
                notice(&format!(
                    "[proxy] The {name} session could not be resumed. Starting a new session."
                ));
                continue;
            }
        }
        if let Ok(outcome) = &outcome
            && !follow_up
            && !outcome.resume_rejected
        {
            if input_message_id.is_some()
                && (!outcome.answer.trim().is_empty() || !outcome.activity.is_empty())
            {
                append_proxy_reply(
                    &app.session_history_file,
                    None,
                    outcome.answer.clone(),
                    ProxyReplyMetadata {
                        activity: &outcome.activity,
                        activity_offsets: Some(&outcome.activity_offsets),
                        input_message_id,
                    },
                )?;
            }
            if let Some(id) = &outcome.session_id
                && session.as_ref() != Some(id)
                && outcome.thread_confirmed
            {
                if let Err(error) = save_proxy_thread(app, cwd, identity, Some(id), serve_child) {
                    report_error(format!(
                        "[proxy] Could not save the {name} thread ({error})."
                    ))?;
                    return Ok(false);
                }
                session = Some(id.clone());
            }
        }
        let outcome = match outcome {
            Ok(outcome) => outcome,
            Err(error) => {
                report_error(format!("[proxy] {name} execution failed ({error})."))?;
                return Ok(false);
            }
        };
        if let Some(failure) = &outcome.failure {
            if serve_child {
                report_error(failure.clone())?;
            }
            return Ok(false);
        }
        if cancel.load(Ordering::Acquire) || app.shutdown.load(Ordering::Acquire) {
            return Ok(false);
        }
        if !outcome.turn_started {
            if follow_up {
                report_error(format!("[proxy] {name} did not start the side-note turn."))?;
            }
            return Ok(!follow_up);
        }
        if let Some(batch) = pending.take() {
            let note_message_id = commit_proxy_side_note(
                &app.session_history_file,
                &batch,
                &outcome.answer,
                ProxyReplyMetadata {
                    activity: &outcome.activity,
                    activity_offsets: Some(&outcome.activity_offsets),
                    input_message_id: None,
                },
            )?;
            outcome.publish_buffered_output(note_message_id);
        }
        if !drain_side_notes || !serve_child || session.is_none()
            || read_proxy_delivery_attempt(&app.session_history_file)?.is_some()
        {
            return Ok(true);
        }
        pending = next_uncommitted_proxy_side_note(&app.session_history_file)?;
        if pending.is_none() {
            return Ok(true);
        }
    }
}

fn next_uncommitted_proxy_side_note(history_file: &Path) -> io::Result<Option<PendingSideNotes>> {
    while let Some(batch) = read_next_proxy_side_note(history_file).map_err(io::Error::other)? {
        if proxy_side_note_message_id(history_file, batch.delivery_id(), &batch.notes()[0].from)?
            .is_none()
        {
            return Ok(Some(batch));
        }
        // The previous child committed this delivery and stopped before the
        // queue acknowledgement. Only remove the stale queue record.
        commit_side_note_snapshot(&batch, None, |_| Ok(())).map_err(io::Error::other)?;
    }
    Ok(None)
}

fn commit_proxy_side_note(
    history_file: &Path,
    batch: &PendingSideNotes,
    answer: &str,
    metadata: ProxyReplyMetadata<'_>,
) -> io::Result<Option<i64>> {
    let delivery_id = batch.delivery_id();
    let committed = commit_side_note_snapshot(batch, None, |notes| {
        let note = &notes[0];
        append_proxy_reply(
            history_file,
            Some(proxy_side_note_delivery_message(
                note.content.clone(),
                &note.from,
                delivery_id,
            )),
            answer.to_owned(),
            metadata,
        )
        .map_err(|error| error.to_string())
    })
    .map_err(io::Error::other)?;
    if committed == 0 {
        return Err(io::Error::other("side-note queue changed before delivery"));
    }
    let message_id = if background::serve_live_streaming() {
        proxy_side_note_message_id(history_file, delivery_id, &batch.notes()[0].from)
            .ok()
            .flatten()
    } else {
        None
    };
    publish_proxy_note(batch, message_id);
    Ok(message_id)
}

fn publish_proxy_note(batch: &PendingSideNotes, message_id: Option<i64>) {
    if background::serve_live_streaming() {
        if let Some(message_id) = message_id {
            background::publish_serve_frame(ServeLiveKind::ProxySideNote, &message_id.to_string());
        }
    } else if !background::is_serve_sse_child() {
        let text = sanitize_for_terminal(&batch.notes()[0].content);
        print_line(&format!("[side-note] {text}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::{history::SessionServeConfig, provider::ReasoningEffort};

    #[test]
    fn proxy_command_parses_both_entry_forms_and_rejects_invalid_arguments() {
        assert_eq!(
            parse_command("/proxy"),
            Some(Ok(ProxyCommand::Enter {
                backend: None,
                model: None
            }))
        );
        assert_eq!(parse_command(":proxy off"), Some(Ok(ProxyCommand::Off)));
        assert_eq!(
            parse_command("/proxy codex"),
            Some(Ok(ProxyCommand::Enter {
                backend: Some(BackendId::CODEX),
                model: None,
            }))
        );
        assert_eq!(
            parse_command(":proxy traecli explicit-model"),
            Some(Ok(ProxyCommand::Enter {
                backend: Some(BackendId::TRAECLI),
                model: Some("explicit-model"),
            }))
        );
        assert!(parse_command("/proxy-other").is_none());
        for (line, error) in [
            (
                "/proxy 12131cdd-3911-44e0-9bef-578000000013",
                "Unsupported proxy backend",
            ),
            (
                "/proxy codex:12131cdd-3911-44e0-9bef-578000000013",
                "Unsupported proxy backend",
            ),
            ("/proxy kernel model", "Unsupported proxy backend 'kernel'"),
            (
                "/proxy unknown model",
                "Unsupported proxy backend 'unknown'",
            ),
            ("/proxy traecli model extra", "Expected /proxy"),
            ("/proxy off extra", "takes no arguments"),
        ] {
            assert!(
                parse_command(line).unwrap().unwrap_err().contains(error),
                "{line}"
            );
        }
    }

    #[test]
    fn codex_proxy_frozen_cli_default_omits_the_model_argument() {
        let mut app = super::super::tests::test_app("build");
        app.session_default_subagent_worker_models
            .insert("codex".into(), "new-worker-model".into());
        let identity = resolve_identity(
            &app,
            &SessionProxyTarget::Selected {
                backend: "codex".into(),
                model: None,
                inherit_session_backend: false,
            },
        )
        .unwrap();
        assert_eq!(
            identity.model,
            crate::ai::tools::task_tools::CLI_DEFAULT_MODEL_LABEL
        );
        let cwd = runtime_ctx::effective_cwd().unwrap();
        let command = BackendId::CODEX
            .resolve()
            .proxy_command(&ProxyLaunch {
                cwd: &cwd,
                writable_roots: &[],
                images: &[],
                session_id: None,
                identity: &identity,
            })
            .unwrap();
        assert!(
            command
                .get_args()
                .all(|arg| !arg.to_string_lossy().starts_with("--model"))
        );
    }

    #[test]
    fn explicit_proxy_uses_main_effort_and_bypasses_native_input() {
        let mut app = super::super::tests::test_app("build");
        app.cli.reasoning_effort_override = Some(Some(ReasoningEffort::High));
        assert_eq!(app.session_default_subagent_backend, BackendId::KERNEL);
        assert!(app.worker_model(BackendId::TRAECLI).is_none());
        enter_mode(&mut app, None, None, false).unwrap();
        assert!(app.proxy_mode.is_none());

        let ProxyCommand::Enter { backend, model } = parse_command("/proxy traecli explicit-model")
            .unwrap()
            .unwrap()
        else {
            panic!("expected explicit proxy target");
        };
        enter_mode(&mut app, backend, model, false).unwrap();
        exit_if_backend_changed(&mut app);
        let identity = identity(&app).unwrap();
        assert_eq!(identity.backend, BackendId::TRAECLI);
        assert_eq!(identity.model, "explicit-model");
        assert_eq!(identity.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(app.session_default_subagent_backend, BackendId::KERNEL);
        assert!(app.worker_model(BackendId::TRAECLI).is_none());

        app.session_default_skills = vec!["agent-team".to_string()];
        let prompt = "  Send this verbatim @skills:review @reply:m1\n[[image:example.png]] \n";
        let submission = input::prepare_submission(&mut app, prompt.to_string(), true).unwrap();
        assert!(matches!(submission, input::Submission::Proxy(raw) if raw == prompt));
        assert!(app.forced_skills.is_empty());
        assert!(app.attached_image_files.is_empty());
        assert!(app.forced_question.is_none());
    }

    #[test]
    fn explicit_proxy_serve_round_trip_uses_the_reopened_sessions_main_effort() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = std::env::temp_dir().join(format!("a-proxy-{}", uuid::Uuid::new_v4()));
        let history_file = root.join("history.sqlite");
        let session_id = "explicit";
        let store = SessionStore::new(&history_file);
        let make_app = || {
            let mut app = super::super::tests::test_app("build");
            app.config.history_file = history_file.clone();
            app.session_id = session_id.to_string();
            app.session_history_file = store.session_history_file(session_id);
            app
        };

        let mut first = make_app();
        first.cli.reasoning_effort_override = Some(Some(ReasoningEffort::High));
        enter_mode(
            &mut first,
            Some(BackendId::TRAECLI),
            Some("explicit-model"),
            true,
        )
        .unwrap();
        let mut saved = store.read_session_serve_proxy(session_id).unwrap().unwrap();
        saved.thread_id = Some("traecli:thread-id".to_owned());
        saved.thread_sandbox = Some(HOST_SANDBOX.to_owned());
        store
            .write_session_serve_proxy(session_id, Some(&saved))
            .unwrap();
        assert_eq!(
            store.read_session_serve_proxy(session_id).unwrap().unwrap(),
            saved
        );

        let config = SessionServeConfig {
            reasoning_effort: Some("medium".to_string()),
            subagent_worker_models: [("traecli".to_string(), "subagent-model".to_string())]
                .into_iter()
                .collect(),
            ..Default::default()
        };
        store
            .write_session_serve_config(session_id, &config)
            .unwrap();
        let mut reopened = make_app();
        commands::session::restore_session_local_runtime_state(&mut reopened).unwrap();
        restore_serve_mode(&mut reopened).unwrap();
        let identity = identity(&reopened).unwrap();
        assert_eq!(identity.model, "explicit-model");
        assert_eq!(identity.reasoning_effort.as_deref(), Some("medium"));
        assert_eq!(reopened.proxy_mode.unwrap().thread.unwrap().id, "thread-id");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn proxy_routing_preserves_queued_notes_and_room_mail() {
        let mut app = super::super::tests::test_app("build");
        let root = std::env::temp_dir().join(format!("a-proxy-queues-{}", uuid::Uuid::new_v4()));
        app.config.history_file = root.join("history.sqlite");
        app.session_id = "queued-proxy".into();
        let store = SessionStore::new(&app.config.history_file);
        app.session_history_file = store.session_history_file(&app.session_id);
        enter_mode(&mut app, Some(BackendId::TRAECLI), Some("fixture"), true).unwrap();
        app.proxy_mode = None;
        super::super::side_note::push_side_note(
            &app.session_history_file,
            "queued note",
            "user",
            None,
        )
        .unwrap();
        super::super::talk::try_requeue_talk(
            &app.session_history_file,
            &[super::super::talk::TalkMessage {
                from_session: "peer".into(),
                body: "queued room mail".into(),
                ts: 1,
                room: Some("review".into()),
            }],
        )
        .unwrap();

        let prompt = "  relay @skills:review\nunchanged\n";
        app.cli.args.push(prompt.into());
        assert!(may_handle_serve_prompt(&app).unwrap());
        assert_eq!(
            take_pending_serve_prompt(&mut app).unwrap().as_deref(),
            Some(prompt)
        );
        assert!(app.cli.args.is_empty());
        assert!(super::super::defer_queued_input(&app, false));
        assert_eq!(
            super::super::side_note::list_pending_side_notes(&app.session_history_file, None)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            super::super::talk::peek_talk(&app.session_history_file)[0].body,
            "queued room mail"
        );

        app.cli.args.push("/proxy off".into());
        assert_eq!(
            take_pending_serve_prompt(&mut app).unwrap().as_deref(),
            Some("/proxy off")
        );
        store
            .write_session_serve_proxy(&app.session_id, None)
            .unwrap();
        app.proxy_mode = None;
        app.cli.args.push("native follow-up".into());
        assert!(!may_handle_serve_prompt(&app).unwrap());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    mod delivery {
        use super::*;
        use crate::ai::{
            driver::{side_note, talk},
            history::{
                append_history_messages, is_proxy_transcript_message, proxy_transcript_message,
            },
        };
        use std::{ffi::OsString, fs, os::unix::fs::PermissionsExt, time::Duration};

        const PROMPT: &str = "  initial @skills:raw\n";
        const NOTES: [&str; 2] = [
            "@skills:review\n第一条",
            "/proxy off\nsecond note",
        ];

        struct FakeProxyExec {
            root: PathBuf,
            backend: BackendId,
            binary_env: &'static str,
            previous_binary: Option<OsString>,
        }

        impl FakeProxyExec {
            fn new(fail_round: &str) -> Self {
                Self::for_backend(BackendId::TRAECLI, "fixture-thread", fail_round)
            }

            fn for_backend(backend: BackendId, thread_id: &str, fail_round: &str) -> Self {
                let root =
                    std::env::temp_dir().join(format!("a-proxy exec-{}", uuid::Uuid::new_v4()));
                fs::create_dir(&root).unwrap();
                let binary = root.join(backend.as_str());
                fs::write(
                    &binary,
                    r#"#!/bin/sh
set -eu
if [ "${1-}" = app-server ]; then
    echo "unrecognized subcommand 'app-server'" >&2
    exit 2
fi
root=$(dirname "$0")
round=1
while [ -e "$root/$round.ready" ]; do round=$((round + 1)); done
cat > "$root/$round.prompt"
printf '%s\n' "$@" > "$root/$round.argv"
printf '%s\n' "${TRAECLI_BIN-}" "${AI_AGENT_COMMAND-}" > "$root/$round.env"
image_number=0
read_image=false
for argument in "$@"; do
    if "$read_image"; then
        image_number=$((image_number + 1))
        cat "$argument" > "$root/$round.image.$image_number"
        read_image=false
    elif [ "$argument" = --image ]; then
        read_image=true
    fi
done
touch "$root/$round.ready"
emit_reply() {
    printf '{"type":"thread.started","thread_id":"%s"}\n' "$(cat "$root/thread-id")"
    printf '%s\n' '{"type":"turn.started"}'
    printf '{"type":"item.started","item":{"type":"command_execution","command":"fixture %s"}}\n' "$round"
    printf '{"type":"item.completed","item":{"type":"agent_message","text":"reply %s"}}\n' "$round"
}
if [ -e "$root/$round.start-early" ]; then
    emit_reply
    touch "$root/$round.started"
fi
tries=0
while [ ! -e "$root/$round.release" ] && [ "$tries" -lt 500 ]; do
    sleep 0.01
    tries=$((tries + 1))
done
[ -e "$root/$round.release" ]
if [ -e "$root/$round.reject-resume" ]; then
    printf '%s\n' '{"type":"error","message":"thread not found"}'
    exit 7
fi
if [ "$(cat "$root/fail-round")" = "$round" ]; then
    printf '%s\n' '{"type":"error","message":"fixture rejected input"}'
    exit 7
fi
if [ ! -e "$root/$round.started" ]; then emit_reply; fi
printf '%s\n' '{"type":"turn.completed"}'
"#,
                )
                .unwrap();
                fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).unwrap();
                fs::write(root.join("fail-round"), fail_round).unwrap();
                fs::write(root.join("thread-id"), thread_id).unwrap();
                let binary_env = backend
                    .resolve()
                    .descriptor()
                    .model_discovery
                    .unwrap()
                    .binary_env;
                let previous_binary = std::env::var_os(binary_env);
                // The driver tests serialize process-wide environment changes.
                unsafe { std::env::set_var(binary_env, &binary) };
                Self {
                    root,
                    backend,
                    binary_env,
                    previous_binary,
                }
            }

            fn app(&self) -> App {
                let mut app = super::super::super::tests::test_app("build");
                app.config.history_file = self.root.join("history.sqlite");
                app.session_id = "test-proxy-side-notes".into();
                app.session_history_file = SessionStore::new(&app.config.history_file)
                    .session_history_file(&app.session_id);
                app.cli.reasoning_effort_override = Some(Some(ReasoningEffort::High));
                enter_mode(&mut app, Some(self.backend), Some("fixture-model"), true).unwrap();
                app
            }

            async fn wait_for_exec(&self, round: usize) {
                self.wait_for_marker(round, "ready").await;
            }

            async fn wait_for_marker(&self, round: usize, marker: &str) {
                let ready = self.root.join(format!("{round}.{marker}"));
                tokio::time::timeout(Duration::from_secs(5), async {
                    while !ready.is_file() {
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                })
                .await
                .unwrap_or_else(|_| {
                    panic!(
                        "fake {} round {round} did not reach {marker}",
                        self.backend.as_str()
                    )
                });
            }

            fn release(&self, round: usize) {
                fs::write(self.root.join(format!("{round}.release")), "").unwrap();
            }
        }

        impl Drop for FakeProxyExec {
            fn drop(&mut self) {
                // The test still holds ENV_LOCK while restoring its override.
                unsafe {
                    if let Some(binary) = &self.previous_binary {
                        std::env::set_var(self.binary_env, binary);
                    } else {
                        std::env::remove_var(self.binary_env);
                    }
                }
                let _ = fs::remove_dir_all(&self.root);
            }
        }

        async fn submit_exec(
            app: &mut App,
            prompt: &str,
            uploads: &[(String, PathBuf)],
        ) -> io::Result<()> {
            submit_with_transport(app, prompt, true, uploads, ProxyTransport::Exec).await
        }

        async fn run_released_round(
            fixture: &FakeProxyExec,
            app: &mut App,
            round: usize,
            prompt: &str,
        ) {
            let queue = async {
                fixture.wait_for_exec(round).await;
                fixture.release(round);
            };
            let (result, ()) = tokio::join!(submit_exec(app, prompt, &[]), queue);
            result.unwrap();
        }

        #[tokio::test]
        async fn proxy_target_switch_resumes_with_the_new_model() {
            let _guard = crate::ai::test_support::ENV_LOCK
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            let id = "12131cdd-3911-44e0-9bef-578000000013";
            let fixture = FakeProxyExec::for_backend(BackendId::CODEX, id, "");
            let mut app = fixture.app();
            run_released_round(&fixture, &mut app, 1, "before switching models").await;

            app.proxy_mode = None;
            app.cli.args.push("/proxy codex replacement-model".into());
            let prompt = take_pending_serve_prompt(&mut app).unwrap().unwrap();
            let Some(Ok(ProxyCommand::Enter { backend, model })) = parse_command(&prompt) else {
                panic!("expected a proxy target selection");
            };
            enter_mode(&mut app, backend, model, true).unwrap();
            assert_eq!(
                app.proxy_mode.as_ref().unwrap().thread.as_ref().unwrap().id,
                id
            );
            let saved = SessionStore::new(&app.config.history_file)
                .read_session_serve_proxy(&app.session_id)
                .unwrap()
                .unwrap();
            assert_eq!(saved.thread_id, Some(format!("codex:{id}")));
            assert_eq!(saved.thread_sandbox.as_deref(), Some(HOST_SANDBOX));
            assert_eq!(saved.target.worker_model(None), Some("replacement-model"));

            app.proxy_mode = None;
            restore_serve_mode(&mut app).unwrap();
            run_released_round(&fixture, &mut app, 2, "after switching models").await;
            let args = fs::read_to_string(fixture.root.join("2.argv")).unwrap();
            assert!(
                args.contains(&format!("\n--model=replacement-model\n--effort=high\nresume\n--all\n{id}\n")),
                "{args}"
            );
        }

        #[test]
        fn proxy_target_switch_clears_incompatible_threads() {
            let _guard = crate::ai::test_support::ENV_LOCK
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            let id = "12131cdd-3911-44e0-9bef-578000000013";
            let fixture = FakeProxyExec::for_backend(BackendId::CODEX, id, "");
            let mut app = fixture.app();
            let store = SessionStore::new(&app.config.history_file);
            let mut original = store
                .read_session_serve_proxy(&app.session_id)
                .unwrap()
                .unwrap();
            let codex_thread = format!("codex:{id}");

            for (thread, sandbox, backend) in [
                (codex_thread.as_str(), Some(HOST_SANDBOX), BackendId::TRAECLI),
                (codex_thread.as_str(), None, BackendId::CODEX),
                ("traecli:fixture-thread", Some(HOST_SANDBOX), BackendId::CODEX),
            ] {
                original.thread_id = Some(thread.to_owned());
                original.thread_sandbox = sandbox.map(str::to_owned);
                store
                    .write_session_serve_proxy(&app.session_id, Some(&original))
                    .unwrap();
                app.proxy_mode = None;
                restore_serve_mode(&mut app).unwrap();
                assert_eq!(
                    app.proxy_mode.as_ref().unwrap().thread.is_some(),
                    backend == BackendId::TRAECLI
                );

                enter_mode(&mut app, Some(backend), Some("replacement-model"), true).unwrap();
                assert_eq!(identity(&app).unwrap().backend, backend);
                assert!(app.proxy_mode.as_ref().unwrap().thread.is_none());
                let saved = store
                    .read_session_serve_proxy(&app.session_id)
                    .unwrap()
                    .unwrap();
                assert!(saved.thread_id.is_none());
                assert!(saved.thread_sandbox.is_none());
            }
        }

        #[tokio::test]
        async fn codex_proxy_inherits_then_freezes_the_model_across_resume() {
            let _guard = crate::ai::test_support::ENV_LOCK
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            let id = "12131cdd-3911-44e0-9bef-578000000013";
            let fixture = FakeProxyExec::for_backend(BackendId::CODEX, id, "");
            let mut app = fixture.app();
            app.proxy_mode = None;
            app.session_default_subagent_backend = BackendId::CODEX;
            app.session_default_subagent_worker_models.extend([
                ("codex".to_owned(), "codex-original".to_owned()),
                ("traecli".to_owned(), "traecli-only".to_owned()),
            ]);
            enter_mode(&mut app, None, None, true).unwrap();
            app.session_default_subagent_worker_models
                .insert("codex".into(), "codex-new".into());
            app.proxy_mode = None;
            restore_serve_mode(&mut app).unwrap();

            run_released_round(&fixture, &mut app, 1, "first codex turn").await;
            let fresh = fs::read_to_string(fixture.root.join("1.argv")).unwrap();
            assert!(
                fresh.contains("\n--sandbox\ndanger-full-access\n"),
                "{fresh}"
            );
            assert!(fresh.contains("\n--model=codex-original\n"), "{fresh}");
            let store = SessionStore::new(&app.config.history_file);
            let stored = store
                .read_session_serve_proxy(&app.session_id)
                .unwrap()
                .unwrap();
            assert_eq!(stored.thread_id, Some(format!("codex:{id}")));
            let rows = store.read_stored_messages(&app.session_id, 0).unwrap();
            assert_eq!(rows[1].proxy_activity, ["[codex] command: fixture 1"]);

            assert_eq!(stored.target.worker_model(None), Some("codex-original"));
            app.session_default_subagent_worker_models
                .insert("codex".into(), "codex-after-launch".into());
            app.proxy_mode = None;
            restore_serve_mode(&mut app).unwrap();
            assert_eq!(
                app.proxy_mode.as_ref().unwrap().thread.as_ref().unwrap().id,
                id
            );
            run_released_round(&fixture, &mut app, 2, "resume codex turn").await;
            let resumed = fs::read_to_string(fixture.root.join("2.argv")).unwrap();
            assert!(
                resumed.contains(&format!("\nresume\n--all\n{id}\n-\n")),
                "{resumed}"
            );
            assert!(resumed.contains("\n--model=codex-original\n"), "{resumed}");
            assert!(!resumed.contains("\n--cd\n"), "{resumed}");
        }

        #[tokio::test]
        async fn proxy_images_follow_new_resume_and_replacement_turns() {
            let _guard = crate::ai::test_support::ENV_LOCK
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            let thread = "12131cdd-3911-44e0-9bef-578000000013";
            let replacement = "78c883eb-cffa-4526-9a55-bf3d3f1bf424";
            for backend in [BackendId::CODEX, BackendId::TRAECLI] {
                let fixture = FakeProxyExec::for_backend(backend, thread, "");
                let cwd = fixture.root.join("workspace");
                fs::create_dir(&cwd).unwrap();
                fs::write(cwd.join("image.png"), b"workspace image").unwrap();
                runtime_ctx::SUBAGENT_CWD.scope(cwd, async {
                    let mut app = fixture.app();
                    let store = SessionStore::new(&app.config.history_file);
                    let assets = store.session_assets_dir(&app.session_id);
                    fs::create_dir_all(&assets).unwrap();
                    fs::write(assets.join("image.png"), b"older session image").unwrap();
                    for round in 1..=4 {
                        fixture.release(round);
                    }
                    fs::write(fixture.root.join("3.reject-resume"), "").unwrap();
                    let mut submitted = Vec::new();
                    for (rounds, pixels) in [(1..=1, "first"), (2..=2, "next"), (3..=4, "retry")] {
                        let batch = assets.join("attachments").join(pixels);
                        fs::create_dir_all(&batch).unwrap();
                        let image = batch.join("0.png");
                        let extra = batch.join("1.png");
                        fs::write(&image, pixels).unwrap();
                        fs::write(&extra, b"extra pixels").unwrap();
                        let uploads = [("extra.png".into(), extra.clone()), ("image.png".into(), image.clone())];
                        let prompt = format!("  {pixels} 图\r\n[[image:image.png]] [[image:extra.png]] [[image:image.png]]  \n");
                        let backend_text = format!("  {pixels} 图\r\n    \n");
                        if rounds.start() == &3 {
                            fs::write(fixture.root.join("thread-id"), replacement).unwrap();
                        }
                        submit_exec(&mut app, &prompt, &uploads).await.unwrap();
                        for round in rounds {
                            let args = fs::read_to_string(fixture.root.join(format!("{round}.argv"))).unwrap();
                            assert_eq!(args.lines().any(|arg| arg == "resume"), matches!(round, 2 | 3));
                            assert!(args.ends_with(&format!("--image\n{}\n--image\n{}\n--\n-\n", image.display(), extra.display())), "{args}");
                            assert_eq!(args.lines().filter(|arg| *arg == "--image").count(), 2);
                            assert_eq!(fs::read(fixture.root.join(format!("{round}.image.1"))).unwrap(), pixels.as_bytes());
                            assert_eq!(fs::read(fixture.root.join(format!("{round}.image.2"))).unwrap(), b"extra pixels");
                            assert_eq!(fs::read(fixture.root.join(format!("{round}.prompt"))).unwrap(), backend_text.as_bytes());
                        }
                        submitted.push(prompt);
                        app.proxy_mode = None;
                        restore_serve_mode(&mut app).unwrap();
                    }
                    let rows = store.read_all_messages(&app.session_id).unwrap();
                    let captured: Vec<_> = rows.iter().filter(|row| row.role == "user")
                        .map(|row| row.content.as_str().unwrap()).collect();
                    assert_eq!(captured, submitted);
                    assert_eq!(app.proxy_mode.unwrap().thread.unwrap().id, replacement);
                }).await;
            }
        }

        #[tokio::test]
        async fn proxy_rotates_incompatible_threads_and_resumes_the_replacement() {
            let _guard = crate::ai::test_support::ENV_LOCK
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());

            for (thread, policy) in [
                ("old-thread", None),
                ("old-thread", Some("workspace-write")),
                ("codex:old-thread", Some(HOST_SANDBOX)),
            ] {
                let fixture = FakeProxyExec::new("");
                let mut app = fixture.app();
                let grant = fixture.root.join("extra workspace");
                fs::create_dir(&grant).unwrap();
                app.cli.add_dirs.push(grant.clone());
                let store = SessionStore::new(&app.config.history_file);
                let mut saved = store
                    .read_session_serve_proxy(&app.session_id)
                    .unwrap()
                    .unwrap();
                saved.thread_id = Some(thread.into());
                saved.thread_sandbox = policy.map(str::to_owned);
                store
                    .write_session_serve_proxy(&app.session_id, Some(&saved))
                    .unwrap();

                restore_serve_mode(&mut app).unwrap();
                assert!(app.proxy_mode.as_ref().unwrap().thread.is_none());
                let cleared = store
                    .read_session_serve_proxy(&app.session_id)
                    .unwrap()
                    .unwrap();
                assert_eq!(cleared.target, saved.target);
                assert!(cleared.thread_id.is_none());
                assert!(cleared.thread_sandbox.is_none());

                run_released_round(&fixture, &mut app, 1, "start under the current policy").await;
                let fresh = fs::read_to_string(fixture.root.join("1.argv")).unwrap();
                assert!(fresh.starts_with("exec\n--json\n"), "{fresh}");
                assert!(fresh.contains("\n-s\ndanger-full-access\n"), "{fresh}");
                assert!(
                    fresh.contains(&format!("\n--add-dir\n{}\n", grant.display())),
                    "{fresh}"
                );

                let environment = fs::read_to_string(fixture.root.join("1.env")).unwrap();
                assert_eq!(
                    environment,
                    format!("{}\n1\n", fixture.root.join("traecli").display())
                );
                let saved = store
                    .read_session_serve_proxy(&app.session_id)
                    .unwrap()
                    .unwrap();
                assert_eq!(saved.thread_id.as_deref(), Some("traecli:fixture-thread"));
                assert_eq!(saved.thread_sandbox.as_deref(), Some("danger-full-access"));

                app.proxy_mode = None;
                restore_serve_mode(&mut app).unwrap();
                run_released_round(&fixture, &mut app, 2, "resume under the same policy").await;
                let resumed = fs::read_to_string(fixture.root.join("2.argv")).unwrap();
                assert!(resumed.starts_with("exec\nresume\n"), "{resumed}");
                assert!(resumed.contains("\n--all\nfixture-thread\n"), "{resumed}");
                assert!(
                    !resumed.lines().any(|argument| argument == "-s"),
                    "{resumed}"
                );
            }
        }

        #[tokio::test]
        async fn checkpoint_restore_proxy_thread_invalidation_prevents_resume() {
            let _guard = crate::ai::test_support::ENV_LOCK
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            let fixture = FakeProxyExec::new("");
            let mut app = fixture.app();
            let store = SessionStore::new(&app.config.history_file);
            let checkpoints =
                crate::ai::history::CheckpointStore::new(&app.config.history_file, &app.session_id);

            run_released_round(&fixture, &mut app, 1, "checkpoint turn").await;
            let attempt = crate::ai::history::ProxyDeliveryAttempt {
                backend: "traecli".to_owned(),
                thread_id: "fixture-thread".to_owned(),
                turn_id: Some("checkpoint-turn".to_owned()),
                delivery_id: "checkpoint-note".to_owned(),
                submission_id: Some(uuid::Uuid::new_v4().to_string()),
            };
            crate::ai::history::begin_proxy_delivery_attempt(&app.session_history_file, &attempt)
                .unwrap();
            checkpoints.save("proxy-checkpoint").unwrap();
            assert_eq!(
                store
                    .read_session_serve_proxy(&app.session_id)
                    .unwrap()
                    .unwrap()
                    .thread_id
                    .as_deref(),
                Some("traecli:fixture-thread")
            );

            run_released_round(&fixture, &mut app, 2, "rolled back turn").await;
            let resumed = fs::read_to_string(fixture.root.join("2.argv")).unwrap();
            assert!(resumed.starts_with("exec\nresume\n"), "{resumed}");

            crate::ai::driver::commands::checkpoint::restore_and_refresh_runtime(&mut app, || {
                checkpoints.rollback("proxy-checkpoint")
            })
            .unwrap();

            let restored = store
                .read_session_serve_proxy(&app.session_id)
                .unwrap()
                .unwrap();
            assert!(restored.thread_id.is_none());
            assert!(restored.thread_sandbox.is_none());
            assert!(
                read_proxy_delivery_attempt(&app.session_history_file)
                    .unwrap()
                    .is_none()
            );
            assert!(
                app.proxy_mode
                    .as_ref()
                    .is_some_and(|mode| mode.thread.is_none())
            );
            assert_eq!(store.read_all_messages(&app.session_id).unwrap().len(), 2);

            run_released_round(&fixture, &mut app, 3, "after restore").await;
            let after_restore = fs::read_to_string(fixture.root.join("3.argv")).unwrap();
            assert!(
                !after_restore.lines().any(|argument| argument == "resume"),
                "restored proxy must start a new external thread: {after_restore}"
            );
        }

        #[tokio::test]
        async fn proxy_side_notes_resume_in_order_after_success() {
            let _guard = crate::ai::test_support::ENV_LOCK
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            for (backend, thread_id, model_args, resume_args) in [
                (
                    BackendId::TRAECLI,
                    "fixture-thread",
                    "-m\nfixture-model\n-c\nmodel_reasoning_effort=high\n",
                    "exec\nresume\n--json\n--skip-git-repo-check\n--all\n",
                ),
                (
                    BackendId::CODEX,
                    "78c883eb-cffa-4526-9a55-bf3d3f1bf424",
                    "--model=fixture-model\n--effort=high\n",
                    "resume\n--all\n",
                ),
            ] {
                verify_proxy_side_note_resume(backend, thread_id, model_args, resume_args).await;
            }
        }

        async fn verify_proxy_side_note_resume(
            backend: BackendId,
            thread_id: &str,
            model_args: &str,
            resume_args: &str,
        ) {
            let fixture = FakeProxyExec::for_backend(backend, thread_id, "");
            fs::write(fixture.root.join("1.start-early"), "").unwrap();
            let mut app = fixture.app();
            let history_file = app.session_history_file.clone();
            let image = SessionStore::new(&app.config.history_file)
                .session_assets_dir(&app.session_id)
                .join("attachments/note image/0.png");
            fs::create_dir_all(image.parent().unwrap()).unwrap();
            fs::write(&image, b"side-note pixels").unwrap();
            let first_note = format!("{} [[image:{}]]", NOTES[0], image.display());
            let queue_file =
                side_note::push_tty_side_note(&history_file, "local guidance").unwrap();
            side_note::push_side_note(&history_file, "legacy guidance", "user", None).unwrap();
            let native_prefix = fs::read_to_string(queue_file).unwrap();
            talk::try_requeue_talk(
                &history_file,
                &[talk::TalkMessage {
                    from_session: "peer".into(),
                    body: "room mail".into(),
                    ts: 1,
                    room: Some("review".into()),
                }],
            )
            .unwrap();

            let queue = async {
                fixture.wait_for_marker(1, "started").await;
                side_note::push_web_side_note(&history_file, &first_note).unwrap();
                let waiting = side_note::list_pending_web_side_notes(&history_file).unwrap();
                assert_eq!(waiting.len(), 1);
                assert_eq!(waiting[0].content, first_note);
                assert!(!fixture.root.join("2.ready").exists());
                fixture.release(1);
                fixture.wait_for_exec(2).await;
                side_note::push_tty_side_note(&history_file, "later local guidance").unwrap();
                side_note::push_web_side_note(&history_file, NOTES[1]).unwrap();
                assert_eq!(
                    side_note::list_pending_web_side_notes(&history_file)
                        .unwrap()
                        .len(),
                    2
                );
                fixture.release(2);
                fixture.wait_for_exec(3).await;
                assert_eq!(
                    side_note::list_pending_web_side_notes(&history_file).unwrap()[0].content,
                    NOTES[1]
                );
                fixture.release(3);
            };
            let (result, ()) = tokio::join!(submit_exec(&mut app, PROMPT, &[]), queue);
            result.unwrap();

            let backend_note = format!("{} ", NOTES[0]);
            for (index, prompt) in [PROMPT, &backend_note, NOTES[1]].iter().enumerate() {
                let round = index + 1;
                assert_eq!(
                    fs::read_to_string(fixture.root.join(format!("{round}.prompt"))).unwrap(),
                    *prompt
                );
                let args = fs::read_to_string(fixture.root.join(format!("{round}.argv"))).unwrap();
                assert!(args.starts_with("exec\n"));
                assert!(args.ends_with("-\n"));
                assert!(args.contains(model_args));
                if round > 1 {
                    assert!(args.contains(&format!("{resume_args}{thread_id}\n")));
                }
                if round == 2 {
                    let image = image.canonicalize().unwrap();
                    assert!(args.ends_with(&format!("--image\n{}\n--\n-\n", image.display())));
                    assert_eq!(
                        fs::read(fixture.root.join("2.image.1")).unwrap(),
                        b"side-note pixels"
                    );
                } else {
                    assert!(!args.lines().any(|arg| arg == "--image"));
                }
            }
            assert!(
                side_note::list_pending_web_side_notes(&history_file)
                    .unwrap()
                    .is_empty()
            );
            let queue = fs::read_to_string(side_note::side_note_file(&history_file, None)).unwrap();
            assert!(queue.starts_with(&native_prefix));
            assert_eq!(
                side_note::list_pending_side_notes(&history_file, None)
                    .unwrap()
                    .iter()
                    .map(|note| note.content.as_str())
                    .collect::<Vec<_>>(),
                ["local guidance", "legacy guidance", "later local guidance"]
            );
            assert_eq!(talk::peek_talk(&history_file)[0].body, "room mail");
            let store = SessionStore::new(&app.config.history_file);
            let rows = store.read_all_messages(&app.session_id).unwrap();
            assert!(rows.iter().all(is_proxy_transcript_message));
            assert_eq!(
                rows.iter()
                    .map(|row| (row.role.as_str(), row.content.as_str().unwrap()))
                    .collect::<Vec<_>>(),
                [
                    ("user", PROMPT),
                    ("assistant", "reply 1"),
                    ("user", first_note.as_str()),
                    ("assistant", "reply 2"),
                    ("user", NOTES[1]),
                    ("assistant", "reply 3"),
                ]
            );
            assert!(crate::ai::history::is_side_note_message(&rows[2]));
            assert!(crate::ai::history::is_side_note_message(&rows[4]));
            let stored = store.read_stored_messages(&app.session_id, 0).unwrap();
            for (round, pair) in stored.chunks_exact(2).enumerate() {
                assert!(pair[0].proxy_activity.is_empty());
                assert_eq!(pair[1].proxy_activity_offsets.as_deref(), Some(&[0][..]));
                assert_eq!(pair[1].proxy_input_message_id, Some(pair[0].message_id));
                assert_eq!(
                    pair[1].proxy_activity,
                    [format!(
                        "[{}] command: fixture {}",
                        backend.as_str(),
                        round + 1
                    )]
                );
            }
            assert_eq!(
                store
                    .read_session_serve_proxy(&app.session_id)
                    .unwrap()
                    .unwrap()
                    .thread_id
                    .as_deref(),
                Some(format!("{}:{thread_id}", backend.as_str()).as_str())
            );
        }

        #[tokio::test]
        async fn proxy_side_notes_stay_pending_when_exec_fails_or_stops() {
            let _guard = crate::ai::test_support::ENV_LOCK
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            for (fail_round, stop_round, start_resume) in [
                ("1", 0, false),
                ("", 1, false),
                ("2", 0, false),
                ("2", 0, true),
                ("", 2, true),
            ] {
                let fixture = FakeProxyExec::new(fail_round);
                let mut app = fixture.app();
                let history_file = app.session_history_file.clone();
                let cancel = app.cancel_stream.clone();
                if start_resume {
                    fs::write(fixture.root.join("2.start-early"), "").unwrap();
                }
                let queue = async {
                    fixture.wait_for_exec(1).await;
                    side_note::push_web_side_note(&history_file, NOTES[0]).unwrap();
                    side_note::push_web_side_note(&history_file, NOTES[1]).unwrap();
                    if stop_round == 1 {
                        cancel.store(true, Ordering::Release);
                    } else {
                        fixture.release(1);
                    }
                    if fail_round == "2" || stop_round == 2 {
                        fixture.wait_for_exec(2).await;
                        if start_resume {
                            fixture.wait_for_marker(2, "started").await;
                        }
                        if stop_round == 2 {
                            cancel.store(true, Ordering::Release);
                        } else {
                            fixture.release(2);
                        }
                    }
                };
                let (result, ()) = tokio::join!(submit_exec(&mut app, PROMPT, &[]), queue);
                result.unwrap();

                let pending = side_note::list_pending_web_side_notes(&history_file).unwrap();
                assert_eq!(
                    pending
                        .iter()
                        .map(|note| note.content.as_str())
                        .collect::<Vec<_>>(),
                    NOTES
                );
                let reached_resume = fail_round == "2" || stop_round == 2;
                assert_eq!(fixture.root.join("2.ready").is_file(), reached_resume);
                assert!(!fixture.root.join("3.ready").is_file());
                let rows = SessionStore::new(&app.config.history_file)
                    .read_all_messages(&app.session_id)
                    .unwrap();
                assert_eq!(rows.len(), if reached_resume { 2 } else { 1 });
                assert!(rows.iter().all(is_proxy_transcript_message));
            }
        }

        #[tokio::test]
        async fn proxy_side_note_with_a_missing_captured_image_stays_pending() {
            let _guard = crate::ai::test_support::ENV_LOCK
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            let fixture = FakeProxyExec::new("");
            let mut app = fixture.app();
            let image = SessionStore::new(&app.config.history_file)
                .session_assets_dir(&app.session_id)
                .join("attachments/missing/0.png");
            let note = format!("Look at this [[image:{}]]", image.display());
            side_note::push_web_side_note(&app.session_history_file, &note).unwrap();
            fixture.release(1);

            let error = submit_exec(&mut app, PROMPT, &[])
                .await
                .unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::NotFound);
            assert!(!fixture.root.join("2.argv").exists());
            let queued = side_note::list_pending_web_side_notes(&app.session_history_file).unwrap();
            assert_eq!(queued.len(), 1);
            assert_eq!(queued[0].content, note);
        }

        #[tokio::test]
        async fn proxy_side_note_commits_after_native_drains_the_preceding_tty_note() {
            let _guard = crate::ai::test_support::ENV_LOCK
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            let fixture = FakeProxyExec::new("");
            let mut app = fixture.app();
            let history = app.session_history_file.clone();
            side_note::push_tty_side_note(&history, "preceding terminal note").unwrap();
            side_note::push_web_side_note(&history, NOTES[0]).unwrap();
            let selected = read_next_proxy_side_note(&history).unwrap().unwrap();
            fs::write(fixture.root.join("2.start-early"), "").unwrap();

            let release = async {
                fixture.wait_for_exec(1).await;
                fixture.release(1);
                fixture.wait_for_marker(2, "started").await;
                let archived = side_note::drain_side_notes_to_archive(&history, None).unwrap();
                assert_eq!(archived.notes.len(), 1);
                assert_eq!(archived.notes[0].content, "preceding terminal note");
                side_note::push_tty_side_note(&history, "later terminal note").unwrap();
                side_note::push_side_note(&history, "legacy note", "user", None).unwrap();
                fixture.release(2);
            };
            let (result, ()) = tokio::join!(submit_exec(&mut app, PROMPT, &[]), release);
            result.unwrap();

            assert!(read_next_proxy_side_note(&history).unwrap().is_none());
            assert!(
                proxy_side_note_message_id(&history, selected.delivery_id(), "user")
                    .unwrap()
                    .is_some()
            );
            assert_eq!(
                side_note::list_pending_side_notes(&history, None)
                    .unwrap()
                    .iter()
                    .map(|note| note.content.as_str())
                    .collect::<Vec<_>>(),
                ["later terminal note", "legacy note"]
            );

            run_released_round(&fixture, &mut app, 3, "later submission").await;
            assert!(!fixture.root.join("4.ready").exists());
            let store = SessionStore::new(&app.config.history_file);
            let rows = store.read_all_messages(&app.session_id).unwrap();
            assert_eq!(
                rows.iter()
                    .map(|row| row.content.as_str().unwrap())
                    .collect::<Vec<_>>(),
                [
                    PROMPT,
                    "reply 1",
                    NOTES[0],
                    "reply 2",
                    "later submission",
                    "reply 3"
                ]
            );
        }

        #[tokio::test]
        async fn proxy_side_note_recovers_a_committed_id_without_resending_it() {
            let _guard = crate::ai::test_support::ENV_LOCK
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            let fixture = FakeProxyExec::new("");
            let mut app = fixture.app();
            let history = app.session_history_file.clone();
            side_note::push_web_side_note(&history, NOTES[0]).unwrap();
            let committed = read_next_proxy_side_note(&history).unwrap().unwrap();
            // Simulate a process exit after the canonical transaction but
            // before the JSONL replacement by leaving its queue record intact.
            append_history_messages(
                &history,
                &[
                    proxy_side_note_delivery_message(
                        NOTES[0].into(),
                        "user",
                        committed.delivery_id(),
                    ),
                    proxy_transcript_message("assistant", "committed before crash".into()),
                ],
            )
            .unwrap();
            side_note::push_web_side_note(&history, NOTES[0]).unwrap();
            assert_eq!(
                side_note::list_pending_web_side_notes(&history)
                    .unwrap()
                    .len(),
                1
            );
            assert_eq!(
                read_next_proxy_side_note(&history)
                    .unwrap()
                    .unwrap()
                    .delivery_id(),
                committed.delivery_id()
            );

            let release = async {
                fixture.wait_for_exec(1).await;
                fixture.release(1);
                fixture.wait_for_exec(2).await;
                fixture.release(2);
            };
            let (result, ()) = tokio::join!(submit_exec(&mut app, PROMPT, &[]), release);
            result.unwrap();
            assert!(!fixture.root.join("3.ready").exists());
            assert_eq!(
                fs::read_to_string(fixture.root.join("2.prompt")).unwrap(),
                NOTES[0]
            );
            assert!(read_next_proxy_side_note(&history).unwrap().is_none());
            let rows = SessionStore::new(&app.config.history_file)
                .read_all_messages(&app.session_id)
                .unwrap();
            assert_eq!(rows.len(), 6);
            assert_eq!(rows[1].content, "committed before crash");
            assert_eq!(rows[4].content, NOTES[0]);
            assert_ne!(rows[0].reasoning_content, rows[4].reasoning_content);
        }
    }

    #[test]
    fn clear_history_proxy_thread_invalidation_clears_db_and_runtime() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = std::env::temp_dir().join(format!("a-proxy-clear-{}", uuid::Uuid::new_v4()));
        let history_file = root.join("history.sqlite");
        let session_id = "clear-history-proxy";
        let store = SessionStore::new(&history_file);
        let mut app = super::super::tests::test_app("build");
        app.config.history_file = history_file;
        app.session_id = session_id.to_string();
        app.session_history_file = store.session_history_file(session_id);
        enter_mode(&mut app, Some(BackendId::TRAECLI), Some("fixture"), true).unwrap();
        app.proxy_mode.as_mut().unwrap().thread = Some(ProxyThread {
            id: "stale-thread".into(),
            cwd: runtime_ctx::effective_cwd().unwrap(),
            session_id: session_id.into(),
        });
        let mut saved = store.read_session_serve_proxy(session_id).unwrap().unwrap();
        saved.thread_id = Some("traecli:stale-thread".into());
        saved.thread_sandbox = Some(HOST_SANDBOX.into());
        store
            .write_session_serve_proxy(session_id, Some(&saved))
            .unwrap();
        assert_eq!(
            store
                .read_session_serve_proxy(session_id)
                .unwrap()
                .unwrap()
                .thread_id
                .as_deref(),
            Some("traecli:stale-thread")
        );

        // These are the same state-clearing steps used by /sessions clear-history
        // after its interactive confirmation.
        store.clear_session_history(session_id).unwrap();
        commands::session::clear_session_local_runtime_state(&mut app);

        assert!(
            store
                .read_session_serve_proxy(session_id)
                .unwrap()
                .is_none()
        );
        assert!(
            app.proxy_mode
                .as_ref()
                .is_some_and(|mode| mode.thread.is_none())
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn proxy_metadata_without_a_target_follows_the_session_subagent() {
        let mut stored: SessionServeProxy =
            serde_json::from_str(r#"{"session_id":"old","cwd":"/tmp","thread_id":"thread-id"}"#)
                .unwrap();
        assert_eq!(stored.target, SessionProxyTarget::Subagent);
        assert!(stored.thread_sandbox.is_none());
        assert!(stored.thread_backend_binding().is_none());
        stored.thread_sandbox = Some(HOST_SANDBOX.to_owned());
        assert_eq!(
            stored.thread_backend_binding(),
            Some((BackendId::TRAECLI, "thread-id".to_owned()))
        );
        assert_eq!(
            stored.active_backend(Path::new("/tmp"), BackendId::CODEX),
            None
        );
    }
}
