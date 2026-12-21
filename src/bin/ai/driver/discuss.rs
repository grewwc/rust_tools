// Host-side multi-session discuss/argue protocol.
//
// The host (coordinator) session runs rounds over the talk mailbox: it
// broadcasts a brief, collects member replies from its own inbox, and either
// broadcasts the next round or closes the room. Members participate with
// `talk_send` back to the host; absent (inactive) members are woken by
// re-executing this binary headlessly (`a --session <member> -- "<brief>"`),
// whose reply comes back through the same inbox — the host never parses
// child-process output.
//
// Shared-file rules mirror the talk mailbox: the host appends to member
// inboxes and its own room log/state only. A member's sqlite database is
// written solely by that member's own (possibly woken) process, and a wake
// spawn is refused while a live process owns the member session, so two
// writers never interleave rows in one sqlite file.
use std::{
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};

use crate::ai::{
    driver::talk::{self, TalkMessage},
    history::SessionStore,
    unix_secs,
};

/// Room member cap: more voices add noise faster than signal per round.
pub(crate) const MAX_DISCUSS_MEMBERS: usize = 8;
/// Round cap: bounds model cost when members never converge.
pub(crate) const MAX_DISCUSS_ROUNDS: u32 = 10;
pub(crate) const DEFAULT_DISCUSS_ROUNDS: u32 = 3;
/// `discuss_collect` wait window, clamped so one tool call stays bounded.
pub(crate) const DEFAULT_COLLECT_TIMEOUT_SECS: u64 = 60;
pub(crate) const MIN_COLLECT_TIMEOUT_SECS: u64 = 5;
pub(crate) const MAX_COLLECT_TIMEOUT_SECS: u64 = 600;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum DiscussStatus {
    Open,
    Closed,
}

/// Host-side room state, persisted beside the room transcript at
/// `<host>.assets/talk/rooms/<room>.state.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct DiscussState {
    pub room: String,
    pub topic: String,
    pub host: String,
    pub members: Vec<String>,
    /// Per-member role line, parallel to `members`; empty means no assigned
    /// role. `#[serde(default)]` keeps pre-role room states loadable.
    #[serde(default)]
    pub roles: Vec<String>,
    /// Members auto-created by this room (subset of `members`). Their sqlite
    /// databases are created by their own woken processes, never by the host;
    /// this list is the host's ownership record, alongside the room transcript.
    #[serde(default)]
    pub spawned: Vec<String>,
    /// Skills propagated by `/discuss`, rendered as `@skills:` mentions in full
    /// start/wake briefs. `#[serde(default)]` keeps states without skills loadable.
    #[serde(default)]
    pub skills: Vec<String>,
    pub max_rounds: u32,
    /// Current round: 1 right after start (round-1 brief sent).
    pub round: u32,
    pub status: DiscussStatus,
    /// Members already woken for `woken_round`; reset on each broadcast.
    pub woken_round: u32,
    pub woken: Vec<String>,
    /// Members whose current-round brief is already queued in their inbox.
    /// Worker spawn bookkeeping stays in `woken`: an inactive member may need
    /// a process without receiving a second copy of the brief.
    #[serde(default)]
    pub briefed_round: u32,
    #[serde(default)]
    pub briefed: Vec<String>,
}

/// `discuss_start` arguments: either explicit `members` or `member_count` for
/// host-owned auto-spawned members — never both, never neither.
#[derive(Debug, Clone, Default)]
pub(crate) struct StartRequest {
    pub topic: String,
    pub members: Vec<String>,
    pub member_count: Option<usize>,
    pub roles: Vec<String>,
    pub max_rounds: Option<u32>,
    pub room: Option<String>,
}

#[derive(Debug)]
pub(crate) struct StartOutcome {
    pub state: DiscussState,
    /// Per member: (member id, live?, delivery note).
    pub deliveries: Vec<(String, bool, String)>,
}

fn host_id(from_history_file: &Path) -> String {
    from_history_file
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("default")
        .to_string()
}

fn sessions_root_for(history_file: &Path) -> PathBuf {
    history_file
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Whether a live process currently owns `session_id`. Best-effort: when the
/// PID scan fails we report live, so callers fall back to push-only delivery
/// instead of risking a second writer on the member's sqlite file.
pub(crate) fn is_session_live(sessions_root: &Path, session_id: &str) -> bool {
    match super::session_pid::scan_all_session_pids(sessions_root) {
        Ok(live) => live
            .into_iter()
            .any(|(sid, _, alive)| alive && sid == session_id),
        Err(_) => true,
    }
}

pub(crate) fn load_state(history_file: &Path, room: &str) -> Result<DiscussState, String> {
    let file = talk::talk_state_file(history_file, room);
    let content = fs::read_to_string(&file)
        .map_err(|_| format!("no discuss room '{room}' (state file missing)"))?;
    Ok(serde_json::from_str::<DiscussState>(&content)
        .map_err(|e| format!("discuss room '{room}' state is corrupt: {e}"))?)
}

pub(crate) fn save_state(history_file: &Path, state: &DiscussState) -> Result<(), String> {
    let file = talk::talk_state_file(history_file, &state.room);
    if let Some(parent) = file.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create discuss state dir: {e}"))?;
    }
    let content =
        serde_json::to_string_pretty(state).map_err(|e| format!("encode discuss state: {e}"))?;
    talk::write_state_file_atomic(&file, content.as_bytes())
        .map_err(|e| format!("write discuss state: {e}"))?;
    Ok(())
}

/// Member-facing round brief. Carries everything a member (human, auto-talk
/// bot, or headlessly woken one-shot) needs: what the topic is, where to send
/// the reply, and the `enable_tools` fallback in case `talk_send` is lazy in
/// its turn.
///
/// Append an assigned stance when `role` is nonempty. Automatically created
/// members get default stances when the request provides no roles.
pub(crate) fn round_brief_for(state: &DiscussState, role: &str) -> String {
    let skills_lines = if state.skills.is_empty() {
        String::new()
    } else {
        let mentions = state
            .skills
            .iter()
            .map(|s| format!("@skills:{s}"))
            .collect::<Vec<_>>()
            .join(" ");
        format!("{mentions}\nAssigned skills: {}\n", state.skills.join(", "))
    };
    let base = format!(
        "[discuss room={} round={}/{} host={}]\n{skills_lines}Topic: {}\n\nYou are a participant in this discussion. Send ONE reply with the talk_send tool: to_session=\"{}\" room=\"{}\". Keep it to your own viewpoint plus direct responses to others (no pleasantries). If talk_send is not in your tool list, call enable_tools for it first.",
        state.room, state.round, state.max_rounds, state.host, state.topic, state.host, state.room,
    );
    let role = role.trim();
    if role.is_empty() {
        base
    } else {
        format!("{base}\nYour role in this discussion: {role}")
    }
}

/// Role assigned to one member; empty when none was (explicit members, or
/// room states written before roles existed).
fn role_for<'a>(state: &'a DiscussState, member: &str) -> &'a str {
    state
        .members
        .iter()
        .position(|m| m == member)
        .and_then(|i| state.roles.get(i))
        .map(String::as_str)
        .unwrap_or("")
}

fn brief_in_inbox(state: &DiscussState, member: &str) -> bool {
    state.briefed_round == state.round && state.briefed.iter().any(|m| m == member)
}

fn mark_brief_in_inbox(state: &mut DiscussState, member: &str) {
    if state.briefed_round != state.round {
        state.briefed_round = state.round;
        state.briefed.clear();
    }
    if !state.briefed.iter().any(|m| m == member) {
        state.briefed.push(member.to_string());
    }
}

fn room_warning_note(warning: Option<String>) -> String {
    warning
        .map(|e| format!("; warning: sender-side room mirror failed: {e}"))
        .unwrap_or_default()
}

/// Default argue stances for auto-spawned members when the host passes no
/// roles: pro / contra / judge, then independent voices. A lone member gets a
/// generic participant brief instead of debating an empty room.
fn default_spawn_role(index: usize, count: usize) -> &'static str {
    if count == 1 {
        return "Participant: give your own in-depth take on the topic.";
    }
    match index {
        0 => "Proponent: argue FOR the topic with the strongest case you can make.",
        1 => "Opponent: argue AGAINST the topic; attack the proponent's points directly.",
        2 => "Judge: probe both sides' logic, then give a reasoned verdict.",
        _ => "Independent voice: bring an angle the others have missed.",
    }
}

/// Room-name fragment safe for session ids (1-128 ASCII alnum/`-`/`_`):
/// anything else becomes `-`, repeats collapse, ends trim, 24 chars max.
fn sanitize_room_for_id(room: &str) -> String {
    let mut collapsed = String::with_capacity(room.len());
    for c in room
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
    {
        if c != '-' || !collapsed.ends_with('-') {
            collapsed.push(c);
        }
    }
    let trimmed = collapsed
        .trim_matches('-')
        .chars()
        .take(24)
        .collect::<String>();
    let trimmed = trimmed.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "room".to_string()
    } else {
        trimmed
    }
}

/// Generate an unused member session id containing the room name. Retry observed
/// collisions; the member's woken process later creates its database.
fn spawn_member_id(store: &SessionStore, room_part: &str, index: usize) -> Result<String, String> {
    for _ in 0..100 {
        let rand = &uuid::Uuid::new_v4().simple().to_string()[..8];
        let id = format!("dc-{room_part}-m{index}-{rand}");
        SessionStore::validate_session_id(&id).map_err(|e| e.to_string())?;
        if !store.session_history_file(&id).is_file() {
            return Ok(id);
        }
    }
    Err("failed to generate a fresh member session id (too many collisions)".to_string())
}

/// Append messages to the host-side room transcript (`rooms/<room>.jsonl`),
/// which is the meeting record. Broadcasts are mirrored there at send time by
/// the caller; collected replies and the closing summary land here.
pub(crate) fn append_transcript(
    history_file: &Path,
    room: &str,
    msgs: &[TalkMessage],
) -> Result<(), String> {
    if msgs.is_empty() {
        return Ok(());
    }
    let file = talk::talk_room_file(history_file, room);
    if let Some(parent) = file.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create talk room dir: {e}"))?;
    }
    use std::io::Write;
    let mut f = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&file)
        .map_err(|e| format!("open room transcript: {e}"))?;
    for m in msgs {
        let line = serde_json::to_string(m).map_err(|e| format!("encode transcript line: {e}"))?;
        writeln!(f, "{line}").map_err(|e| format!("write room transcript: {e}"))?;
    }
    Ok(())
}

fn host_marker(host: &str, room: &str, body: String) -> TalkMessage {
    TalkMessage {
        from_session: host.to_string(),
        body,
        ts: unix_secs(),
        room: Some(room.to_string()),
    }
}

/// Create a room, persist its state, and send the round-1 brief to every
/// member. Returns per-member liveness so the host knows who must be woken.
pub(crate) fn start_room(
    store: &SessionStore,
    from_history_file: &Path,
    req: &StartRequest,
    exe_override: Option<&Path>,
) -> Result<StartOutcome, String> {
    let topic = req.topic.trim();
    if topic.is_empty() {
        return Err("discuss topic must not be empty".to_string());
    }
    let use_explicit = !req.members.is_empty();
    if use_explicit && req.member_count.is_some() {
        return Err(format!(
            "pass either members or member_count, not both (received {} members and member_count={})",
            req.members.len(),
            req.member_count.unwrap_or(0)
        ));
    }
    if !use_explicit && req.member_count.is_none() {
        return Err(format!(
            "discuss needs members (an array of existing session ids) or member_count (an integer 1-{MAX_DISCUSS_MEMBERS}); neither was provided"
        ));
    }
    let host = host_id(from_history_file);
    let max_rounds = req
        .max_rounds
        .unwrap_or(DEFAULT_DISCUSS_ROUNDS)
        .clamp(1, MAX_DISCUSS_ROUNDS);
    let room = match req.room.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(r) => r.to_string(),
        None => format!("discuss-{}", unix_secs()),
    };
    if talk::talk_state_file(from_history_file, &room).is_file() {
        return Err(format!(
            "discuss room '{room}' already exists; pick another room name"
        ));
    }
    let (members, roles, spawned): (Vec<String>, Vec<String>, Vec<String>) = if use_explicit {
        if req.members.len() > MAX_DISCUSS_MEMBERS {
            return Err(format!(
                "discuss supports at most {MAX_DISCUSS_MEMBERS} members (received {})",
                req.members.len()
            ));
        }
        let mut seen = std::collections::HashSet::new();
        let mut clean = Vec::with_capacity(req.members.len());
        for m in &req.members {
            let m = m.trim();
            SessionStore::validate_session_id(m).map_err(|e| e.to_string())?;
            if m == host {
                return Err("the host session cannot be its own member".to_string());
            }
            if !seen.insert(m.to_string()) {
                return Err(format!("duplicate member session '{m}'"));
            }
            if !store.session_history_file(m).is_file() {
                return Err(format!("member session '{m}' does not exist"));
            }
            clean.push(m.to_string());
        }
        let roles = resolve_roles(&req.roles, clean.len())?;
        (clean, roles, Vec::new())
    } else {
        let n = req.member_count.unwrap_or(0);
        if n == 0 || n > MAX_DISCUSS_MEMBERS {
            return Err(format!(
                "member_count must be between 1 and {MAX_DISCUSS_MEMBERS} (received {n})"
            ));
        }
        let room_part = sanitize_room_for_id(&room);
        let mut fresh = Vec::with_capacity(n);
        for i in 1..=n {
            fresh.push(spawn_member_id(store, &room_part, i)?);
        }
        let roles = if req.roles.is_empty() {
            (0..n)
                .map(|i| default_spawn_role(i, n).to_string())
                .collect()
        } else {
            resolve_roles(&req.roles, n)?
        };
        let spawned = fresh.clone();
        (fresh, roles, spawned)
    };
    // Read the skills snapshot written by the `/discuss` command without
    // consuming it: any failure below must leave the payload for a retry, and
    // `clear_pending_room_skills` runs only on the success path.
    let room_skills = talk::peek_pending_room_skills(from_history_file);
    let mut state = DiscussState {
        room: room.clone(),
        topic: topic.to_string(),
        host: host.clone(),
        members,
        roles,
        spawned,
        skills: room_skills,
        max_rounds,
        round: 1,
        status: DiscussStatus::Open,
        woken_round: 1,
        woken: Vec::new(),
        briefed_round: 1,
        briefed: Vec::new(),
    };
    let opening_brief = round_brief_for(&state, "");
    let sessions_root = sessions_root_for(from_history_file);
    let mut deliveries = Vec::new();
    for (m, role) in state.members.clone().into_iter().zip(state.roles.clone()) {
        let brief = round_brief_for(&state, &role);
        if state.spawned.iter().any(|s| s == &m) {
            // A fresh worker receives the opening brief as its positional
            // prompt only. Queueing the same brief would make the child drain
            // and process it a second time. If spawning fails, the inbox is
            // the durable fallback and a later wake can activate it.
            match spawn_headless(from_history_file, &mut state, &m, &brief, exe_override) {
                Ok(note) => deliveries.push((
                    m.clone(),
                    false,
                    format!("auto-created (role: {}); {note}", display_role(&role)),
                )),
                Err(spawn_error) => {
                    match talk::push_talk(store, from_history_file, &m, Some(&room), &brief, true) {
                        Ok(delivered) => {
                            mark_brief_in_inbox(&mut state, &m);
                            deliveries.push((
                                m.clone(),
                                false,
                                format!(
                                    "auto-created but {spawn_error}; brief queued{}",
                                    room_warning_note(delivered.room_warning)
                                ),
                            ));
                        }
                        Err(e) => deliveries.push((
                            m.clone(),
                            false,
                            format!("auto-created but {spawn_error}; brief queue failed: {e}"),
                        )),
                    }
                }
            }
        } else {
            let live = is_session_live(&sessions_root, &m);
            match talk::push_talk(store, from_history_file, &m, Some(&room), &brief, false) {
                Ok(delivered) => {
                    mark_brief_in_inbox(&mut state, &m);
                    let warning = room_warning_note(delivered.room_warning);
                    deliveries.push((
                        m.clone(),
                        live,
                        if live {
                            format!("live; brief delivered to inbox{warning}")
                        } else {
                            format!(
                                "inactive; brief queued — run discuss_collect (wakes it) or discuss_wake{warning}"
                            )
                        },
                    ));
                }
                Err(e) => deliveries.push((m.clone(), live, format!("delivery failed: {e}"))),
            }
        }
    }
    // Append the opening marker after the per-member send mirrors.
    append_transcript(
        from_history_file,
        &room,
        &[host_marker(
            &host,
            &room,
            format!("[host opens round 1]\n{opening_brief}"),
        )],
    )
    .map_err(|e| format!("write opening transcript: {e}"))?;
    save_state(from_history_file, &state)?;
    // Room started: the snapshot has done its job and must not leak into a
    // later room started without a fresh `/discuss` command.
    talk::clear_pending_room_skills(from_history_file);
    Ok(StartOutcome { state, deliveries })
}

/// Host-provided roles must line up 1:1 with members; empty entries mean "no
/// assigned role".
fn resolve_roles(roles: &[String], count: usize) -> Result<Vec<String>, String> {
    if roles.is_empty() {
        return Ok(vec![String::new(); count]);
    }
    if roles.len() != count {
        return Err(format!(
            "roles has {} entries but there are {count} members; pass one role per member or none",
            roles.len()
        ));
    }
    Ok(roles.iter().map(|r| r.trim().to_string()).collect())
}

/// Display form of a role for host-visible notes.
pub(crate) fn display_role(role: &str) -> &str {
    let role = role.trim();
    if role.is_empty() { "default" } else { role }
}

/// The brief travels behind `--` as one verbatim element, so the woken
/// child's CLI parser never re-interprets brief bytes (leading dashes,
/// quotes, `--key=value`) as options: the turn sees exactly this text.
fn headless_cmd(exe: &Path, member: &str, brief: &str) -> std::process::Command {
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("--session").arg(member).arg("--").arg(brief);
    cmd
}
/// Re-execute one member headlessly with a per-round wake log. Record wake
/// bookkeeping on spawn success and return a note for the caller to label.
/// `exe_override` supplies a test binary; production re-executes itself.
fn spawn_headless(
    from_history_file: &Path,
    state: &mut DiscussState,
    member: &str,
    brief: &str,
    exe_override: Option<&Path>,
) -> Result<String, String> {
    let log_file = talk::talk_room_file(from_history_file, &state.room)
        .with_extension(format!("wake-{}-r{}.log", member, state.round));
    if let Some(parent) = log_file.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let log = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_file);
    let exe = exe_override
        .map(Path::to_path_buf)
        .or_else(|| std::env::current_exe().ok());
    match (exe, log) {
        (Some(exe), Ok(log)) => {
            let std_file = log.try_clone().ok();
            let mut cmd = headless_cmd(&exe, member, brief);
            cmd.stdin(std::process::Stdio::null()).stdout(log);
            if let Some(f) = std_file {
                cmd.stderr(f);
            } else {
                cmd.stderr(std::process::Stdio::null());
            }
            // Detach the worker into its own process group. Without this it
            // shares the host terminal's foreground group, so a host-side
            // Ctrl+C (SIGINT to that group) kills the workers too. A detached
            // worker — and the command children it spawns itself — never sees
            // terminal SIGINT.
            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                cmd.process_group(0);
            }
            match cmd.spawn() {
                Ok(child) => {
                    state.woken_round = state.round;
                    state.woken.push(member.to_string());
                    Ok(format!(
                        "woken headlessly (pid {}, log {})",
                        child.id(),
                        log_file.display()
                    ))
                }
                Err(e) => Err(format!("headless wake failed to spawn: {e}")),
            }
        }
        _ => Err("headless wake unavailable (no binary or log file)".to_string()),
    }
}

/// Wake one member for the state's current round: live members just get the
/// brief pushed (they drain it on their next turn); inactive members get the
/// brief queued plus a detached headless re-execution of this binary whose
/// stdout/stderr goes to a per-round wake log for audit. `exe_override` is a
/// test hook; production passes `None` to re-exec itself.
pub(crate) fn wake_member(
    store: &SessionStore,
    from_history_file: &Path,
    state: &mut DiscussState,
    member: &str,
    exe_override: Option<&Path>,
) -> String {
    if !state.members.iter().any(|m| m == member) {
        return format!("'{member}' is not a member of room '{}'", state.room);
    }
    if state.woken_round == state.round && state.woken.iter().any(|m| m == member) {
        return format!("'{member}' already woken for round {}", state.round);
    }
    let mut warning = String::new();
    if !brief_in_inbox(state, member) {
        let brief = round_brief_for(state, role_for(state, member));
        // Spawned members may have no sqlite yet (their own woken process
        // creates it); everyone else keeps the strict existence check.
        let allow_missing = state.spawned.iter().any(|m| m == member);
        match talk::push_talk(
            store,
            from_history_file,
            member,
            Some(&state.room),
            &brief,
            allow_missing,
        ) {
            Ok(delivered) => {
                mark_brief_in_inbox(state, member);
                warning = room_warning_note(delivered.room_warning);
            }
            Err(e) => return format!("wake '{member}' failed to queue brief: {e}"),
        }
    }
    let sessions_root = sessions_root_for(from_history_file);
    if is_session_live(&sessions_root, member) {
        state.woken_round = state.round;
        state.woken.push(member.to_string());
        return format!(
            "'{member}' is live; round-{} brief is queued in its inbox{warning}",
            state.round
        );
    }
    // The brief already has exactly one inbox copy. The positional prompt only
    // activates the worker; it must not repeat that brief in the child turn.
    const INBOX_WAKE_PROMPT: &str =
        "Process the pending discuss room brief in your talk inbox and reply as instructed.";
    match spawn_headless(
        from_history_file,
        state,
        member,
        INBOX_WAKE_PROMPT,
        exe_override,
    ) {
        Ok(note) => format!("'{member}' is inactive; {note}{warning}"),
        Err(e) => format!("'{member}' brief queued but {e}{warning}"),
    }
}

/// Release the woken marks of members that stayed silent and own no live
/// process, so the next `discuss_collect` retries their headless wake instead
/// of hitting the `already woken` guard forever. Live-but-slow members keep
/// their marks (re-waking them would only queue duplicate briefs), and a
/// failed liveness scan keeps every mark: without proof of death we assume
/// the woken process may still answer. State is saved only when a mark was
/// actually released; a save failure must not fail the collect, so it is
/// ignored like the wake-pass save.
pub(crate) fn release_dead_wakes(
    from_history_file: &Path,
    state: &mut DiscussState,
    missing: &[String],
) {
    if missing.is_empty() {
        return;
    }
    let root = sessions_root_for(from_history_file);
    let before = state.woken.len();
    state.woken.retain(|m| {
        let stale = missing.iter().any(|x| x == m) && !is_session_live(&root, m);
        !stale
    });
    if state.woken.len() != before {
        let _ = save_state(from_history_file, state);
    }
}

pub(crate) struct CollectOutcome {
    pub replies: Vec<TalkMessage>,
    pub missing: Vec<String>,
    /// True when collection was canceled mid-wait; collected replies remain
    /// available in this outcome.
    pub canceled: bool,
    pub wake_notes: Vec<String>,
    /// Drained replies that could not be appended are requeued and reported
    /// here; callers must not describe them as durably transcribed.
    pub persistence_warning: Option<String>,
}

fn read_transcript(history_file: &Path, room: &str) -> Vec<TalkMessage> {
    let mut transcript = Vec::new();
    if let Ok(content) = fs::read_to_string(talk::talk_room_file(history_file, room)) {
        for line in content.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty()
                && let Ok(msg) = serde_json::from_str::<TalkMessage>(trimmed)
            {
                transcript.push(msg);
            }
        }
    }
    transcript
}

/// Locate the current round by its explicit opening marker. A closing marker
/// is not a new round, so closed-room status retains the final round's flags.
fn round_window_start(transcript: &[TalkMessage], host: &str) -> usize {
    transcript
        .iter()
        .rposition(|m| m.from_session == host && m.body.starts_with("[host opens round "))
        .or_else(|| {
            transcript
                .iter()
                .rposition(|m| m.from_session == host && !m.body.starts_with("[host closes room]"))
        })
        .map(|i| i + 1)
        .unwrap_or(0)
}

fn current_round_replies(history_file: &Path, state: &DiscussState) -> Vec<TalkMessage> {
    let transcript = read_transcript(history_file, &state.room);
    let start = round_window_start(&transcript, &state.host);
    transcript[start..]
        .iter()
        .filter(|m| state.members.iter().any(|member| member == &m.from_session))
        .cloned()
        .collect()
}

fn missing_members(replies: &[TalkMessage], members: &[String]) -> Vec<String> {
    let heard: std::collections::HashSet<&str> =
        replies.iter().map(|m| m.from_session.as_str()).collect();
    members
        .iter()
        .filter(|m| !heard.contains(m.as_str()))
        .cloned()
        .collect()
}

/// Poll the host's own inbox until every member has replied for this room or
/// the timeout elapses, or the host presses Ctrl+C. This arrival-window entry
/// point is shared with task rooms; discuss rooms use [`collect_discuss_round`]
/// to include replies persisted by earlier collect calls.
pub(crate) fn collect_round(
    history_file: &Path,
    room: &str,
    members: &[String],
    timeout_secs: u64,
) -> CollectOutcome {
    collect_round_inner(
        history_file,
        room,
        members,
        timeout_secs,
        &|| crate::ai::tools::registry::common::is_tool_cancel_requested(),
        Vec::new(),
        None,
    )
}

/// Cumulative discuss collection. The first drain precedes the sole wake pass,
/// so already-waiting replies suppress both a wake and a duplicate brief.
pub(crate) fn collect_discuss_round(
    store: &SessionStore,
    history_file: &Path,
    state: &mut DiscussState,
    timeout_secs: u64,
    wake: bool,
    exe_override: Option<&Path>,
) -> CollectOutcome {
    collect_discuss_round_inner(
        store,
        history_file,
        state,
        timeout_secs,
        wake,
        exe_override,
        &|| crate::ai::tools::registry::common::is_tool_cancel_requested(),
    )
}

fn collect_discuss_round_inner(
    store: &SessionStore,
    history_file: &Path,
    state: &mut DiscussState,
    timeout_secs: u64,
    wake: bool,
    exe_override: Option<&Path>,
    cancelled: &dyn Fn() -> bool,
) -> CollectOutcome {
    let initial = current_round_replies(history_file, state);
    let room = state.room.clone();
    let members = state.members.clone();
    let mut wake_notes = Vec::new();
    let mut wake_pass = |missing: &[String]| {
        if wake {
            for member in missing {
                let note = wake_member(store, history_file, state, member, exe_override);
                if !note.contains("already woken") {
                    wake_notes.push(note);
                }
            }
            // Wake marks and brief delivery are idempotence bookkeeping; a
            // state-save failure must not discard already-drained replies.
            let _ = save_state(history_file, state);
        }
    };
    let mut out = collect_round_inner(
        history_file,
        &room,
        &members,
        timeout_secs,
        cancelled,
        initial,
        Some(&mut wake_pass),
    );
    release_dead_wakes(history_file, state, &out.missing);
    out.wake_notes = wake_notes;
    out
}

/// [`collect_round`] with injectable cancellation and an optional post-drain
/// wake callback. `initial` is the already-persisted current-round baseline.
fn collect_round_inner(
    history_file: &Path,
    room: &str,
    members: &[String],
    timeout_secs: u64,
    cancelled: &dyn Fn() -> bool,
    initial: Vec<TalkMessage>,
    mut on_missing: Option<&mut dyn FnMut(&[String])>,
) -> CollectOutcome {
    let timeout = timeout_secs.clamp(MIN_COLLECT_TIMEOUT_SECS, MAX_COLLECT_TIMEOUT_SECS);
    let deadline = Instant::now() + Duration::from_secs(timeout);
    let mut replies = initial;
    // Index of the first reply not yet persisted to the transcript.
    let mut persisted = replies.len();
    let mut last_persistence_error = None;
    let mut canceled = false;
    loop {
        // A host-side Ctrl+C flips the tool-cancel flag via the SIGINT
        // handler; without this check the wait ignores it until the deadline
        // and the turn looks wedged with no way to inspect state.
        if cancelled() {
            canceled = true;
            break;
        }
        let drained = talk::drain_talk(history_file);
        let mut others = Vec::new();
        for m in drained {
            if m.room.as_deref() == Some(room) {
                replies.push(m);
            } else {
                others.push(m);
            }
        }
        if !others.is_empty() {
            talk::requeue_talk(history_file, &others);
        }
        if replies.len() > persisted {
            match append_transcript(history_file, room, &replies[persisted..]) {
                Ok(()) => {
                    persisted = replies.len();
                    last_persistence_error = None;
                }
                Err(e) => last_persistence_error = Some(e),
            }
        }
        let missing = missing_members(&replies, members);
        if let Some(callback) = on_missing.take() {
            callback(&missing);
        }
        if missing.is_empty() || Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    let missing = missing_members(&replies, members);
    let persistence_warning = if replies.len() > persisted {
        let unpersisted = replies.len() - persisted;
        let transcript_error =
            last_persistence_error.unwrap_or_else(|| "unknown write error".to_string());
        let requeue = talk::try_requeue_talk(history_file, &replies[persisted..]);
        Some(match requeue {
            Ok(()) => format!(
                "room transcript append failed: {transcript_error}; {unpersisted} drained reply(ies) were requeued to the host inbox and are not yet durable in the transcript"
            ),
            Err(requeue_error) => format!(
                "room transcript append failed: {transcript_error}; requeueing {unpersisted} drained reply(ies) also failed: {requeue_error}; they are retained only in this collect result"
            ),
        })
    } else {
        None
    };
    CollectOutcome {
        replies,
        missing,
        canceled,
        wake_notes: Vec::new(),
        persistence_warning,
    }
}

/// Broadcast the host's round summary plus next prompt. Refuses past
/// `max_rounds` so an inconclusive argue terminates instead of burning model
/// calls; the host then closes with `discuss_end`.
pub(crate) fn broadcast_round(
    store: &SessionStore,
    from_history_file: &Path,
    state: &mut DiscussState,
    text: &str,
) -> Result<Vec<(String, String)>, String> {
    let text = text.trim();
    if text.is_empty() {
        return Err("broadcast text must not be empty".to_string());
    }
    if state.status != DiscussStatus::Open {
        return Err(format!(
            "room '{}' is closed; start a new room with discuss_start",
            state.room
        ));
    }
    if state.round >= state.max_rounds {
        return Err(format!(
            "room '{}' already at round {}/{} (max); run discuss_end with a closing summary instead",
            state.room, state.round, state.max_rounds
        ));
    }
    state.round += 1;
    state.woken_round = state.round;
    state.woken.clear();
    state.briefed_round = state.round;
    state.briefed.clear();
    let mut results = Vec::new();
    for m in &state.members.clone() {
        let brief = format!(
            "{}\n\n{}",
            text.trim(),
            round_brief_tail_for(state, role_for(state, m))
        );
        // Spawned members keep the relaxed push: if one never came alive its
        // sqlite may still be missing, and the brief simply waits in its inbox.
        let allow_missing = state.spawned.iter().any(|s| s == m);
        match talk::push_talk(
            store,
            from_history_file,
            m,
            Some(&state.room),
            &brief,
            allow_missing,
        ) {
            Ok(delivered) => {
                mark_brief_in_inbox(state, m);
                results.push((
                    m.clone(),
                    format!("delivered{}", room_warning_note(delivered.room_warning)),
                ));
            }
            Err(e) => results.push((m.clone(), format!("failed: {e}"))),
        }
    }
    append_transcript(
        from_history_file,
        &state.room,
        &[host_marker(
            &state.host.clone(),
            &state.room,
            format!("[host opens round {}]\n{text}", state.round),
        )],
    )
    .map_err(|e| format!("write broadcast transcript: {e}"))?;
    save_state(from_history_file, state)?;
    Ok(results)
}

/// Short per-round tail appended after the host's own summary text, so the
/// member still gets the machine-readable reply instructions.
fn round_brief_tail_for(state: &DiscussState, role: &str) -> String {
    let tail = format!(
        "[discuss room={} round={}/{} host={} — reply once with talk_send to_session=\"{}\" room=\"{}\"]",
        state.room, state.round, state.max_rounds, state.host, state.host, state.room,
    );
    let role = role.trim();
    if role.is_empty() {
        tail
    } else {
        format!("{tail}\nYour role: {role}")
    }
}

/// Close the room and record the host's closing summary in the transcript.
/// Returns the transcript path (the meeting record).
pub(crate) fn close_room(
    from_history_file: &Path,
    state: &mut DiscussState,
    summary: &str,
) -> Result<PathBuf, String> {
    let summary = summary.trim();
    if summary.is_empty() {
        return Err("closing summary must not be empty".to_string());
    }
    if state.status != DiscussStatus::Open {
        return Err(format!("room '{}' is already closed", state.room));
    }
    state.status = DiscussStatus::Closed;
    append_transcript(
        from_history_file,
        &state.room,
        &[host_marker(
            &state.host.clone(),
            &state.room,
            format!("[host closes room]\n{summary}"),
        )],
    )
    .map_err(|e| format!("write closing transcript: {e}"))?;
    save_state(from_history_file, state)?;
    Ok(talk::talk_room_file(from_history_file, &state.room))
}

/// Reply, wake, and liveness flags for one discussion member.
#[derive(Debug, Clone)]
pub(crate) struct MemberProgress {
    pub member: String,
    pub role: String,
    pub live: bool,
    pub woken_this_round: bool,
    pub replied_this_round: bool,
    pub waiting_in_inbox: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct StatusEvent {
    pub from_session: String,
    pub host_line: bool,
    pub preview: String,
}

/// Room progress, including member flags, uncollected inbox mail, and recent
/// transcript events.
#[derive(Debug, Clone)]
pub(crate) struct RoomStatus {
    pub room: String,
    pub topic: String,
    pub status: DiscussStatus,
    pub round: u32,
    pub max_rounds: u32,
    pub members: Vec<MemberProgress>,
    pub uncollected: usize,
    pub recent: Vec<StatusEvent>,
    pub transcript_path: PathBuf,
}

/// Rooms this host owns (state files under `rooms/`). Best-effort listing for
/// error hints: unreadable entries are skipped, never fatal. Names are the
/// on-disk (sanitized) forms, which match room names for ordinary input.
pub(crate) fn list_rooms(history_file: &Path) -> Vec<String> {
    let mut rooms = Vec::new();
    if let Ok(entries) = fs::read_dir(talk::talk_rooms_dir(history_file)) {
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if let Some(room) = name.strip_suffix(".state.json") {
                rooms.push(room.to_string());
            }
        }
    }
    rooms.sort();
    rooms
}

/// One-line preview for status views: whitespace flattened and capped so a
/// long verdict cannot flood the host turn.
fn preview_body(body: &str) -> String {
    const CAP: usize = 160;
    let flat: String = body.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= CAP {
        flat
    } else {
        let cut: String = flat.chars().take(CAP).collect();
        format!("{cut}…")
    }
}

/// Build progress from host room files and a non-draining inbox peek; member
/// liveness comes from the shared session PID registry.
pub(crate) fn room_status(history_file: &Path, room: &str) -> Result<RoomStatus, String> {
    let state = load_state(history_file, room).map_err(|e| {
        let known = list_rooms(history_file);
        if known.is_empty() {
            e
        } else {
            format!("{e} (rooms owned by this session: {})", known.join(", "))
        }
    })?;
    // Transcript in file order; malformed lines skipped like the inbox path.
    let transcript = read_transcript(history_file, &state.room);
    // Current-round replies follow the latest explicit opening marker. The
    // closing summary must not reset final-round progress.
    let window_start = round_window_start(&transcript, &state.host);
    let mut replied = std::collections::HashSet::new();
    for m in &transcript[window_start..] {
        replied.insert(m.from_session.as_str());
    }
    let mut waiting = std::collections::HashSet::new();
    let mut uncollected = 0usize;
    for m in talk::peek_talk(history_file) {
        if m.room.as_deref() == Some(state.room.as_str()) {
            uncollected += 1;
            waiting.insert(m.from_session.clone());
        }
    }
    let root = sessions_root_for(history_file);
    let members = state
        .members
        .iter()
        .map(|m| MemberProgress {
            member: m.clone(),
            role: role_for(&state, m).to_string(),
            live: is_session_live(&root, m),
            woken_this_round: state.woken_round == state.round
                && state.woken.iter().any(|w| w == m),
            replied_this_round: replied.contains(m.as_str()),
            waiting_in_inbox: waiting.contains(m),
        })
        .collect();
    let recent = transcript
        .iter()
        .rev()
        .take(3)
        .rev()
        .map(|m| StatusEvent {
            from_session: m.from_session.clone(),
            host_line: m.from_session == state.host,
            preview: preview_body(&m.body),
        })
        .collect();
    Ok(RoomStatus {
        room: state.room.clone(),
        topic: state.topic.clone(),
        status: state.status,
        round: state.round,
        max_rounds: state.max_rounds,
        members,
        uncollected,
        recent,
        transcript_path: talk::talk_room_file(history_file, &state.room),
    })
}

/// Render a [`RoomStatus`] as the host-visible progress report. Shared by the
/// `discuss_status` tool and the `/discuss status` local command so both
/// surfaces read identically. Pure formatting: reads nothing, writes nothing.
pub(crate) fn format_room_status(st: &RoomStatus) -> String {
    let mut s = format!(
        "Room '{}' — {}\nStatus: {}, round {}/{}.\n",
        st.room,
        st.topic,
        if st.status == DiscussStatus::Open {
            "open"
        } else {
            "closed"
        },
        st.round,
        st.max_rounds
    );
    for m in &st.members {
        let mut flags = vec![if m.live { "live" } else { "inactive" }];
        if m.woken_this_round {
            flags.push("woken");
        }
        flags.push(if m.replied_this_round {
            "replied"
        } else {
            "waiting"
        });
        if m.waiting_in_inbox {
            flags.push("mail in inbox");
        }
        s.push_str(&format!(
            "- {} [role: {}] ({})\n",
            m.member,
            display_role(&m.role),
            flags.join(", ")
        ));
    }
    s.push_str(&format!(
        "Uncollected room mail in host inbox: {}.\n",
        st.uncollected
    ));
    if st.recent.is_empty() {
        s.push_str("Transcript is empty.\n");
    } else {
        s.push_str("Recent activity (oldest first):\n");
        for e in &st.recent {
            let kind = if e.host_line { "host" } else { "reply" };
            s.push_str(&format!(
                "- [{kind} from={}] {}\n",
                e.from_session, e.preview
            ));
        }
    }
    s.push_str(&format!(
        "Full transcript at {}. ",
        st.transcript_path.display()
    ));
    if st.status != DiscussStatus::Open {
        s.push_str("Room is closed; nothing further to run.");
    } else if st.uncollected > 0 {
        s.push_str("Next: run discuss_collect to gather the waiting replies.");
    } else if st.members.iter().all(|m| m.replied_this_round) {
        if st.round >= st.max_rounds {
            s.push_str(
                "All members replied on the final round: run discuss_end with a closing summary.",
            );
        } else {
            s.push_str("All members replied: summarize and run discuss_broadcast for the next round, or discuss_end if converged.");
        }
    } else {
        s.push_str("Next: run discuss_collect to wait for and gather replies (it wakes inactive members headlessly).");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The headless wake command carries the brief behind `--` as one
    /// verbatim element, and the child CLI parses it back byte-identical:
    /// hostile bytes (leading dashes, quotes, `--opt`) stay data, never
    /// become child options.
    #[test]
    fn headless_cmd_keeps_brief_verbatim_behind_terminator() {
        let brief = "--model=x \"quoted\" -m tail";
        let cmd = headless_cmd(Path::new("a"), "member-1", brief);
        let args: Vec<String> = cmd
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert_eq!(args, vec!["--session", "member-1", "--", brief]);
        let mut argv = vec!["a".to_string()];
        argv.extend(args);
        let cli = crate::ai::cli::parse_cli_args(argv.into_iter());
        assert_eq!(cli.session.as_deref(), Some("member-1"));
        assert_eq!(cli.args, vec![brief.to_string()]);
    }

    fn temp_dir() -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("discuss_test_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Host plus two member sessions, all backed by stub sqlite files.
    fn fixture() -> (PathBuf, SessionStore, PathBuf, PathBuf, PathBuf) {
        let dir = temp_dir();
        let store = SessionStore::new(&dir.join("hist.sqlite"));
        let host_hist = store.session_history_file("host-sess");
        let m1_hist = store.session_history_file("member-1");
        let m2_hist = store.session_history_file("member-2");
        for hist in [&host_hist, &m1_hist, &m2_hist] {
            std::fs::create_dir_all(hist.parent().unwrap()).unwrap();
            std::fs::write(hist, b"stub").unwrap();
        }
        (dir, store, host_hist, m1_hist, m2_hist)
    }

    fn members() -> Vec<String> {
        vec!["member-1".to_string(), "member-2".to_string()]
    }

    /// Convenience wrapper for explicit-member fixtures.
    fn start(
        store: &SessionStore,
        host_hist: &Path,
        topic: &str,
        members: &[String],
        max_rounds: Option<u32>,
        room: Option<&str>,
    ) -> Result<StartOutcome, String> {
        start_room(
            store,
            host_hist,
            &StartRequest {
                topic: topic.to_string(),
                members: members.to_vec(),
                member_count: None,
                roles: Vec::new(),
                max_rounds,
                room: room.map(str::to_string),
            },
            None,
        )
    }

    #[test]
    fn start_validates_input_and_sends_round_one() {
        let (dir, store, host_hist, m1_hist, _m2) = fixture();
        assert!(start(&store, &host_hist, "  ", &members(), None, None).is_err());
        assert!(start(&store, &host_hist, "t", &[], None, None).is_err());
        assert!(
            start(
                &store,
                &host_hist,
                "t",
                &["host-sess".to_string()],
                None,
                None
            )
            .is_err()
        );
        assert!(start(&store, &host_hist, "t", &["ghost".to_string()], None, None).is_err());
        assert!(
            start(
                &store,
                &host_hist,
                "t",
                &["member-1".to_string(), "member-1".to_string()],
                None,
                None
            )
            .is_err()
        );

        let out = start(
            &store,
            &host_hist,
            "tabs vs spaces",
            &members(),
            Some(2),
            Some("r1"),
        )
        .unwrap();
        assert_eq!(out.state.round, 1);
        assert_eq!(out.state.max_rounds, 2);
        assert_eq!(out.deliveries.len(), 2);
        // Test sessions own no live process, so both report inactive.
        assert!(out.deliveries.iter().all(|(_, live, _)| !live));
        // Round-1 brief reached the member inbox with the room tag.
        let msgs = talk::drain_talk(&m1_hist);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].room.as_deref(), Some("r1"));
        assert!(msgs[0].body.contains("tabs vs spaces"));
        // State persisted and reloads.
        let reloaded = load_state(&host_hist, "r1").unwrap();
        assert_eq!(reloaded.topic, "tabs vs spaces");
        assert_eq!(reloaded.members, members());
        // Reusing an open room name is refused.
        assert!(start(&store, &host_hist, "t2", &members(), None, Some("r1")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn round_brief_renders_assigned_skills_mentions() {
        let (dir, store, host_hist, _m1, _m2) = fixture();
        let out = start(
            &store,
            &host_hist,
            "tabs vs spaces",
            &members(),
            None,
            Some("r-skills"),
        )
        .unwrap();
        let brief = round_brief_for(&out.state, "pro");
        assert!(!brief.contains("@skills:"), "no skills yet: {brief}");

        let mut state = out.state;
        state.skills = vec!["pro-skill".to_string(), "argue".to_string()];
        let brief = round_brief_for(&state, "pro");
        assert!(brief.contains("@skills:pro-skill"), "{brief}");
        assert!(brief.contains("@skills:argue"), "{brief}");
        assert!(
            brief.contains("Assigned skills: pro-skill, argue"),
            "{brief}"
        );
        // The role line still appends after the skills lines.
        assert!(
            brief.contains("Your role in this discussion: pro"),
            "{brief}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn start_keeps_snapshot_on_failure_and_clears_it_on_success() {
        let (dir, store, host_hist, _m1, _m2) = fixture();
        // Failed start (invalid input) must leave the payload for a retry.
        assert!(talk::write_pending_room_skills(&host_hist, &["s1".to_string()]).is_ok());
        assert!(start(&store, &host_hist, "   ", &members(), None, None).is_err());
        assert_eq!(talk::peek_pending_room_skills(&host_hist), vec!["s1"]);

        // Successful start consumes the snapshot: the skills land in state and
        // must not leak into a later room started without a fresh command.
        let out = start(
            &store,
            &host_hist,
            "t",
            &members(),
            None,
            Some("t-skills-snap"),
        )
        .unwrap();
        assert_eq!(out.state.skills, vec!["s1"]);
        assert!(talk::peek_pending_room_skills(&host_hist).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn broadcast_increments_and_refuses_past_max() {
        let (dir, store, host_hist, _m1, _m2) = fixture();
        let mut state = start(&store, &host_hist, "t", &members(), Some(2), Some("r2"))
            .unwrap()
            .state;
        let res = broadcast_round(&store, &host_hist, &mut state, "round 2 prompt").unwrap();
        assert_eq!(state.round, 2);
        assert!(res.iter().all(|(_, s)| s == "delivered"));
        assert!(state.woken.is_empty());
        // At max rounds the next broadcast is refused; the host must close.
        let err = broadcast_round(&store, &host_hist, &mut state, "round 3").unwrap_err();
        assert!(err.contains("discuss_end"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn collect_filters_room_and_requeues_others() {
        let (dir, store, host_hist, _m1_hist, m2_hist) = fixture();
        let state = start(&store, &host_hist, "t", &members(), None, Some("r3"))
            .unwrap()
            .state;
        // A member reply plus unrelated mail land in the host inbox.
        talk::push_talk(
            &store,
            &m2_hist,
            "host-sess",
            Some("r3"),
            "member-2 view",
            false,
        )
        .unwrap();
        talk::push_talk(
            &store,
            &m2_hist,
            "host-sess",
            Some("other-room"),
            "unrelated",
            false,
        )
        .unwrap();
        let out = collect_round(&host_hist, "r3", &state.members, 5);
        assert_eq!(out.replies.len(), 1);
        assert_eq!(out.replies[0].body, "member-2 view");
        assert_eq!(out.missing, vec!["member-1".to_string()]);
        // Unrelated mail survived the collect for a later drain.
        let rest = talk::drain_talk(&host_hist);
        assert_eq!(rest.len(), 1);
        assert_eq!(rest[0].room.as_deref(), Some("other-room"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn collect_persists_replies_incrementally() {
        let (dir, store, host_hist, _m1_hist, m2_hist) = fixture();
        let state = start(&store, &host_hist, "t", &members(), None, Some("r4"))
            .unwrap()
            .state;
        talk::push_talk(
            &store,
            &m2_hist,
            "host-sess",
            Some("r4"),
            "member-2 view",
            false,
        )
        .unwrap();
        let out = collect_round(&host_hist, "r4", &state.members, 5);
        assert_eq!(out.replies.len(), 1);
        // A successful collect writes the reply exactly once without a
        // service-layer append.
        let transcript = std::fs::read_to_string(talk::talk_room_file(&host_hist, "r4")).unwrap();
        assert_eq!(transcript.matches("member-2 view").count(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn discuss_collect_is_cumulative_across_calls() {
        let (dir, store, host_hist, m1_hist, m2_hist) = fixture();
        let mut state = start(
            &store,
            &host_hist,
            "t",
            &members(),
            None,
            Some("r-cumulative"),
        )
        .unwrap()
        .state;
        talk::push_talk(
            &store,
            &m1_hist,
            "host-sess",
            Some("r-cumulative"),
            "member-1 view",
            false,
        )
        .unwrap();
        let polls = std::cell::Cell::new(0);
        let first =
            collect_discuss_round_inner(&store, &host_hist, &mut state, 60, false, None, &|| {
                polls.set(polls.get() + 1);
                polls.get() >= 2
            });
        assert_eq!(first.replies.len(), 1);
        assert_eq!(first.missing, vec!["member-2"]);

        talk::push_talk(
            &store,
            &m2_hist,
            "host-sess",
            Some("r-cumulative"),
            "member-2 view",
            false,
        )
        .unwrap();
        let second =
            collect_discuss_round_inner(&store, &host_hist, &mut state, 60, false, None, &|| false);
        assert_eq!(second.replies.len(), 2);
        assert!(second.missing.is_empty());
        assert_eq!(second.replies[0].body, "member-1 view");
        assert_eq!(second.replies[1].body, "member-2 view");
        let transcript =
            std::fs::read_to_string(talk::talk_room_file(&host_hist, "r-cumulative")).unwrap();
        assert_eq!(transcript.matches("member-1 view").count(), 1);
        assert_eq!(transcript.matches("member-2 view").count(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn explicit_member_brief_is_sent_once_per_round() {
        let (dir, store, host_hist, m1_hist, m2_hist) = fixture();
        let fake_bin = dir.join("fake-a-once");
        std::fs::write(&fake_bin, "#!/bin/sh\nexit 0\n").unwrap();
        #[cfg(unix)]
        std::fs::set_permissions(
            &fake_bin,
            std::os::unix::fs::PermissionsExt::from_mode(0o755),
        )
        .unwrap();
        let mut state = start(
            &store,
            &host_hist,
            "t",
            &members(),
            Some(3),
            Some("r-brief-once"),
        )
        .unwrap()
        .state;
        for hist in [&m1_hist, &m2_hist] {
            assert_eq!(talk::peek_talk(hist).len(), 1);
        }

        let polls = std::cell::Cell::new(0);
        let first = collect_discuss_round_inner(
            &store,
            &host_hist,
            &mut state,
            60,
            true,
            Some(&fake_bin),
            &|| {
                polls.set(polls.get() + 1);
                polls.get() >= 2
            },
        );
        assert_eq!(first.wake_notes.len(), 2);
        for hist in [&m1_hist, &m2_hist] {
            assert_eq!(talk::peek_talk(hist).len(), 1, "first collect re-briefed");
        }

        broadcast_round(&store, &host_hist, &mut state, "round 2").unwrap();
        for hist in [&m1_hist, &m2_hist] {
            assert_eq!(talk::peek_talk(hist).len(), 2);
        }
        let polls = std::cell::Cell::new(0);
        collect_discuss_round_inner(
            &store,
            &host_hist,
            &mut state,
            60,
            true,
            Some(&fake_bin),
            &|| {
                polls.set(polls.get() + 1);
                polls.get() >= 2
            },
        );
        for hist in [&m1_hist, &m2_hist] {
            assert_eq!(talk::peek_talk(hist).len(), 2, "next collect re-briefed");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn auto_member_brief_is_not_duplicated_across_rounds() {
        let (dir, store, host_hist, _m1, _m2) = fixture();
        let fake_bin = dir.join("fake-a-auto-once");
        std::fs::write(&fake_bin, "#!/bin/sh\nexit 0\n").unwrap();
        #[cfg(unix)]
        std::fs::set_permissions(
            &fake_bin,
            std::os::unix::fs::PermissionsExt::from_mode(0o755),
        )
        .unwrap();
        let mut state = start_room(
            &store,
            &host_hist,
            &spawn_req("t", 1, "r-auto-once"),
            Some(&fake_bin),
        )
        .unwrap()
        .state;
        let member_hist = store.session_history_file(&state.members[0]);
        assert!(talk::peek_talk(&member_hist).is_empty());

        let polls = std::cell::Cell::new(0);
        let first = collect_discuss_round_inner(
            &store,
            &host_hist,
            &mut state,
            60,
            true,
            Some(&fake_bin),
            &|| {
                polls.set(polls.get() + 1);
                polls.get() >= 2
            },
        );
        assert!(
            first.wake_notes.is_empty(),
            "opening worker was spawned twice"
        );
        assert!(talk::peek_talk(&member_hist).is_empty());

        broadcast_round(&store, &host_hist, &mut state, "round 2").unwrap();
        assert_eq!(talk::peek_talk(&member_hist).len(), 1);
        let polls = std::cell::Cell::new(0);
        collect_discuss_round_inner(
            &store,
            &host_hist,
            &mut state,
            60,
            true,
            Some(&fake_bin),
            &|| {
                polls.set(polls.get() + 1);
                polls.get() >= 2
            },
        );
        assert_eq!(talk::peek_talk(&member_hist).len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn waiting_replies_suppress_wake_and_rebrief() {
        let (dir, store, host_hist, m1_hist, m2_hist) = fixture();
        let fake_bin = dir.join("fake-a-no-wake");
        std::fs::write(&fake_bin, "#!/bin/sh\nexit 0\n").unwrap();
        #[cfg(unix)]
        std::fs::set_permissions(
            &fake_bin,
            std::os::unix::fs::PermissionsExt::from_mode(0o755),
        )
        .unwrap();
        let mut state = start(&store, &host_hist, "t", &members(), None, Some("r-no-wake"))
            .unwrap()
            .state;
        for (hist, body) in [(&m1_hist, "one"), (&m2_hist, "two")] {
            talk::push_talk(&store, hist, "host-sess", Some("r-no-wake"), body, false).unwrap();
        }
        let out = collect_discuss_round_inner(
            &store,
            &host_hist,
            &mut state,
            60,
            true,
            Some(&fake_bin),
            &|| false,
        );
        assert_eq!(out.replies.len(), 2);
        assert!(out.wake_notes.is_empty());
        assert!(state.woken.is_empty());
        assert_eq!(talk::peek_talk(&m1_hist).len(), 1);
        assert_eq!(talk::peek_talk(&m2_hist).len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn transcript_failure_requeues_drained_replies() {
        let (dir, store, host_hist, _m1_hist, m2_hist) = fixture();
        let state = start(
            &store,
            &host_hist,
            "t",
            &members(),
            None,
            Some("r-write-fail"),
        )
        .unwrap()
        .state;
        let transcript = talk::talk_room_file(&host_hist, "r-write-fail");
        std::fs::remove_file(&transcript).unwrap();
        std::fs::create_dir(&transcript).unwrap();
        talk::push_talk(
            &store,
            &m2_hist,
            "host-sess",
            Some("r-write-fail"),
            "must survive",
            false,
        )
        .unwrap();
        let polls = std::cell::Cell::new(0);
        let out = collect_round_inner(
            &host_hist,
            "r-write-fail",
            &state.members,
            60,
            &|| {
                polls.set(polls.get() + 1);
                polls.get() >= 2
            },
            Vec::new(),
            None,
        );
        assert!(out.persistence_warning.is_some());
        let waiting = talk::peek_talk(&host_hist);
        assert_eq!(waiting.len(), 1);
        assert_eq!(waiting[0].body, "must survive");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wake_surfaces_room_mirror_warning() {
        let (dir, store, host_hist, _m1, _m2) = fixture();
        let fake_bin = dir.join("fake-a-warning");
        std::fs::write(&fake_bin, "#!/bin/sh\nexit 0\n").unwrap();
        #[cfg(unix)]
        std::fs::set_permissions(
            &fake_bin,
            std::os::unix::fs::PermissionsExt::from_mode(0o755),
        )
        .unwrap();
        let mut state = start(
            &store,
            &host_hist,
            "t",
            &members(),
            None,
            Some("r-mirror-warning"),
        )
        .unwrap()
        .state;
        let transcript = talk::talk_room_file(&host_hist, "r-mirror-warning");
        std::fs::remove_file(&transcript).unwrap();
        std::fs::create_dir(&transcript).unwrap();
        // Simulate a legacy state with no brief-delivery bookkeeping so this
        // wake exercises push_talk's successful-delivery warning path.
        state.briefed.clear();
        let note = wake_member(&store, &host_hist, &mut state, "member-1", Some(&fake_bin));
        assert!(
            note.contains("warning: sender-side room mirror failed"),
            "{note}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn collect_releases_dead_wake_marks_for_retry() {
        let (dir, store, host_hist, _m1_hist, _m2_hist) = fixture();
        let mut state = start(&store, &host_hist, "t", &members(), None, Some("r5"))
            .unwrap()
            .state;
        // Both members woken, neither replied; test sessions own no live
        // process, so both marks are stale and must be released.
        state.woken_round = state.round;
        state.woken = members();
        save_state(&host_hist, &state).unwrap();
        release_dead_wakes(&host_hist, &mut state, &members());
        assert!(state.woken.is_empty());
        let reloaded = load_state(&host_hist, "r5").unwrap();
        assert!(reloaded.woken.is_empty());
        // A member that did reply keeps its mark (no pointless re-wake).
        state.woken = members();
        save_state(&host_hist, &state).unwrap();
        release_dead_wakes(&host_hist, &mut state, &["member-1".to_string()]);
        assert_eq!(state.woken, vec!["member-2".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn collect_inner_stops_promptly_on_cancel() {
        let (dir, store, host_hist, _m1_hist, m2_hist) = fixture();
        let state = start(&store, &host_hist, "t", &members(), None, Some("r-cancel"))
            .unwrap()
            .state;
        // One reply already waiting: a cancel must keep it, not drop it.
        talk::push_talk(
            &store,
            &m2_hist,
            "host-sess",
            Some("r-cancel"),
            "member-2 view",
            false,
        )
        .unwrap();
        // Script a Ctrl+C on the third poll so at least one drain cycle runs.
        let polls = std::cell::Cell::new(0);
        let started = std::time::Instant::now();
        let out = collect_round_inner(
            &host_hist,
            "r-cancel",
            &state.members,
            60,
            &|| {
                polls.set(polls.get() + 1);
                polls.get() >= 3
            },
            Vec::new(),
            None,
        );
        assert!(out.canceled);
        assert!(started.elapsed() < Duration::from_secs(5));
        assert_eq!(out.replies.len(), 1);
        assert_eq!(out.replies[0].body, "member-2 view");
        assert_eq!(out.missing, vec!["member-1".to_string()]);
        // The kept reply reached the transcript before the cancel broke out.
        let transcript =
            std::fs::read_to_string(talk::talk_room_file(&host_hist, "r-cancel")).unwrap();
        assert!(transcript.contains("member-2 view"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn wake_spawns_detached_process_group() {
        let (dir, store, host_hist, _m1, _m2) = fixture();
        let mut state = start(&store, &host_hist, "t", &members(), None, Some("r-detach"))
            .unwrap()
            .state;
        // The fake binary records its own pid/pgid, then sleeps so the test
        // can inspect it: a detached worker must lead its own group
        // (pgid == pid), so a host-terminal Ctrl+C never reaches it.
        let pid_file = dir.join("child.pid");
        let pgid_file = dir.join("child.pgid");
        let fake_bin = dir.join("fake-a-detached");
        std::fs::write(
            &fake_bin,
            format!(
                "#!/bin/sh\necho $$ > {}\nps -o pgid= -p $$ > {}\nsleep 30\n",
                pid_file.display(),
                pgid_file.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(
            &fake_bin,
            std::os::unix::fs::PermissionsExt::from_mode(0o755),
        )
        .unwrap();
        let note = spawn_headless(&host_hist, &mut state, "member-1", "brief", Some(&fake_bin));
        assert!(note.is_ok(), "spawn failed: {note:?}");
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while !pgid_file.exists() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
        }
        let pid: u32 = std::fs::read_to_string(&pid_file)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let pgid: u32 = std::fs::read_to_string(&pgid_file)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        // Kill first so a failed assert cannot strand the sleeper.
        unsafe { libc::kill(pid as i32, libc::SIGKILL) };
        assert_eq!(pgid, pid, "worker must lead its own process group");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wake_spawns_headless_child_for_inactive_member() {
        let (dir, store, host_hist, _m1, _m2) = fixture();
        let mut state = start(&store, &host_hist, "t", &members(), None, Some("r4"))
            .unwrap()
            .state;
        // Use an `exit 0` fixture to verify spawn and wake bookkeeping without
        // a model request.
        let fake_bin = dir.join("fake-a");
        std::fs::write(&fake_bin, "#!/bin/sh\nexit 0\n").unwrap();
        #[cfg(unix)]
        std::fs::set_permissions(
            &fake_bin,
            std::os::unix::fs::PermissionsExt::from_mode(0o755),
        )
        .unwrap();
        let note = wake_member(&store, &host_hist, &mut state, "member-1", Some(&fake_bin));
        assert!(note.contains("woken headlessly"), "{note}");
        assert_eq!(state.woken, vec!["member-1".to_string()]);
        // Second wake for the same round is a no-op (no duplicate children).
        let again = wake_member(&store, &host_hist, &mut state, "member-1", Some(&fake_bin));
        assert!(again.contains("already woken"), "{again}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn close_marks_shut_and_returns_transcript() {
        let (dir, store, host_hist, _m1, _m2) = fixture();
        let mut state = start(&store, &host_hist, "t", &members(), None, Some("r5"))
            .unwrap()
            .state;
        assert!(close_room(&host_hist, &mut state, "  ").is_err());
        let path = close_room(&host_hist, &mut state, "agreed on spaces").unwrap();
        assert!(path.is_file());
        let content = std::fs::read_to_string(&path).unwrap();
        assert!(content.contains("agreed on spaces"));
        assert!(content.contains("host opens round 1"));
        assert_eq!(
            load_state(&host_hist, "r5").unwrap().status,
            DiscussStatus::Closed
        );
        assert!(close_room(&host_hist, &mut state, "again").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn spawn_req(topic: &str, count: usize, room: &str) -> StartRequest {
        StartRequest {
            topic: topic.to_string(),
            members: Vec::new(),
            member_count: Some(count),
            roles: Vec::new(),
            max_rounds: None,
            room: Some(room.to_string()),
        }
    }

    #[test]
    fn member_count_spawns_owned_members_with_default_roles() {
        let (dir, store, host_hist, _m1, _m2) = fixture();
        let fake_bin = dir.join("fake-a");
        std::fs::write(&fake_bin, "#!/bin/sh\nexit 0\n").unwrap();
        #[cfg(unix)]
        std::fs::set_permissions(
            &fake_bin,
            std::os::unix::fs::PermissionsExt::from_mode(0o755),
        )
        .unwrap();
        let out = start_room(
            &store,
            &host_hist,
            &spawn_req("tabs vs spaces", 3, "argue"),
            Some(&fake_bin),
        )
        .unwrap();
        assert_eq!(out.state.members.len(), 3);
        assert_eq!(out.state.spawned, out.state.members);
        // Default argue cycle: pro / contra / judge.
        assert!(
            out.state.roles[0].contains("Proponent"),
            "{}",
            out.state.roles[0]
        );
        assert!(
            out.state.roles[1].contains("Opponent"),
            "{}",
            out.state.roles[1]
        );
        assert!(
            out.state.roles[2].contains("Judge"),
            "{}",
            out.state.roles[2]
        );
        for (i, m) in out.state.members.iter().enumerate() {
            // Room-owned id, valid, and fresh (no collision with fixtures).
            assert!(m.starts_with("dc-argue-m"), "{m}");
            SessionStore::validate_session_id(m).unwrap();
            // The host never creates the member sqlite: only its own woken
            // process may. The file must still be absent right after start
            // (the fake binary exits without touching it).
            assert!(!store.session_history_file(m).is_file(), "{m}");
            let (_, _, note) = &out.deliveries[i];
            assert!(note.contains("auto-created"), "{note}");
            assert!(note.contains("woken headlessly"), "{note}");
            // The opening brief is the child's positional prompt, not a second
            // inbox copy that the same child would drain and process again.
            let member_hist = store.session_history_file(m);
            assert!(talk::peek_talk(&member_hist).is_empty());
            assert!(out.state.woken.iter().any(|woken| woken == m));
        }
        // Ownership record survives a state reload.
        let reloaded = load_state(&host_hist, "argue").unwrap();
        assert_eq!(reloaded.spawned, out.state.members);
        assert_eq!(reloaded.roles.len(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn member_count_rejects_bad_combinations() {
        let (dir, store, host_hist, _m1, _m2) = fixture();
        // Both members and member_count.
        let mut both = spawn_req("t", 2, "r-both");
        both.members = members();
        assert!(start_room(&store, &host_hist, &both, None).is_err());
        // Neither.
        let neither = StartRequest {
            topic: "t".to_string(),
            ..Default::default()
        };
        assert!(start_room(&store, &host_hist, &neither, None).is_err());
        // Out-of-range counts.
        assert!(start_room(&store, &host_hist, &spawn_req("t", 0, "r-zero"), None).is_err());
        assert!(start_room(&store, &host_hist, &spawn_req("t", 9, "r-many"), None).is_err());
        // Roles must line up 1:1 (both paths).
        let mut mismatch_count = spawn_req("t", 2, "r-mismatch");
        mismatch_count.roles = vec!["only-one".to_string()];
        assert!(start_room(&store, &host_hist, &mismatch_count, None).is_err());
        let mismatch_explicit = StartRequest {
            topic: "t".to_string(),
            members: members(),
            roles: vec!["a".to_string(), "b".to_string(), "c".to_string()],
            room: Some("r-mismatch2".to_string()),
            ..Default::default()
        };
        assert!(start_room(&store, &host_hist, &mismatch_explicit, None).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_state_without_roles_still_loads() {
        let (dir, store, host_hist, _m1, _m2) = fixture();
        // Room state written before roles/spawned existed: plain JSON without
        // the new fields must load with empty defaults, and per-member briefs
        // degrade to the role-free form.
        let file = talk::talk_state_file(&host_hist, "legacy");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(
            &file,
            r#"{"room":"legacy","topic":"t","host":"host-sess","members":["member-1"],"max_rounds":3,"round":1,"status":"Open","woken_round":1,"woken":[]}"#,
        )
        .unwrap();
        let mut state = load_state(&host_hist, "legacy").unwrap();
        assert!(state.roles.is_empty());
        assert!(state.spawned.is_empty());
        assert_eq!(state.briefed_round, 0);
        assert!(state.briefed.is_empty());
        assert_eq!(role_for(&state, "member-1"), "");
        let results = broadcast_round(&store, &host_hist, &mut state, "host summary").unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].1, "delivered");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn room_status_reports_replies_pending_and_tail() {
        let (dir, store, host_hist, _m1, _m2) = fixture();
        let out = start(
            &store,
            &host_hist,
            "tea?",
            &members(),
            Some(3),
            Some("r-status"),
        )
        .unwrap();
        assert_eq!(out.state.room, "r-status");
        // One reply already in the transcript; one reply still waiting in the
        // host inbox (planted via requeue so the sender-side room log that
        // `push_talk` would mirror stays untouched).
        append_transcript(
            &host_hist,
            "r-status",
            &[TalkMessage {
                from_session: "member-1".to_string(),
                body: "green tea, brewed strong".to_string(),
                ts: 2,
                room: Some("r-status".to_string()),
            }],
        )
        .unwrap();
        talk::requeue_talk(
            &host_hist,
            &[TalkMessage {
                from_session: "member-2".to_string(),
                body: "oolong".to_string(),
                ts: 3,
                room: Some("r-status".to_string()),
            }],
        );
        let st = room_status(&host_hist, "r-status").unwrap();
        assert_eq!(st.round, 1);
        assert_eq!(st.max_rounds, 3);
        assert_eq!(st.topic, "tea?");
        assert_eq!(st.members.len(), 2);
        let m1 = st.members.iter().find(|m| m.member == "member-1").unwrap();
        assert!(m1.replied_this_round);
        assert!(!m1.waiting_in_inbox);
        let m2 = st.members.iter().find(|m| m.member == "member-2").unwrap();
        assert!(!m2.replied_this_round);
        assert!(m2.waiting_in_inbox);
        assert_eq!(st.uncollected, 1);
        // Tail: host lines first (opening marker plus send mirrors), then the
        // member-1 reply last.
        assert_eq!(st.recent.len(), 3);
        assert!(st.recent[0].host_line);
        assert!(st.recent[1].host_line);
        assert_eq!(st.recent[2].from_session, "member-1");
        assert!(!st.recent[2].host_line);
        assert!(st.recent[2].preview.contains("green tea"));
        assert!(st.transcript_path.is_file());
        // Unknown rooms name the rooms this session owns (resume aid).
        let err = room_status(&host_hist, "nope").unwrap_err();
        assert!(err.contains("r-status"), "unexpected error: {err}");
        // Status still works after close.
        let mut closed = load_state(&host_hist, "r-status").unwrap();
        close_room(&host_hist, &mut closed, "we drink tea").unwrap();
        let st = room_status(&host_hist, "r-status").unwrap();
        assert_eq!(st.status, DiscussStatus::Closed);
        let m1 = st.members.iter().find(|m| m.member == "member-1").unwrap();
        let m2 = st.members.iter().find(|m| m.member == "member-2").unwrap();
        assert!(
            m1.replied_this_round,
            "closing marker reset the final reply"
        );
        assert!(!m2.replied_this_round);
        assert!(m2.waiting_in_inbox);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
