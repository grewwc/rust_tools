//! Tests for the `rejection` cluster.

use super::super::*;
use super::common::*;

fn test_sha256_hex(content: &str) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(content.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn archived_read_stub(locator: &str, canonical_result: &str) -> String {
    format!(
        "[[PRESERVED_TOOL_OVERFLOW_STUB_V1]]\n\
         Output preserved for tool `read_file` (context-budget fold). Full historical result saved to session asset:\n\
         - file_path: {locator}\n\
         [COMPRESSED: excerpt]\n\
         - coverage: partial preview; file_path contains the archived historical result\n\
         - fingerprint: sha={}\n\
         - original_file_path: tmp/archived-read.rs\n\
         Preview (head):\narchived preview",
        &test_sha256_hex(canonical_result)[..12]
    )
}

fn archived_read_setup(
    args: Value,
    canonical_result: &str,
) -> (PathBuf, String, ToolCall, Vec<Message>, Vec<Message>) {
    let root = std::env::temp_dir().join(format!(
        "archived-read-rejection-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let archive_dir = root.join("tool-overflow-compressed");
    fs::create_dir_all(&archive_dir).unwrap();
    fs::write(archive_dir.join("read.txt"), canonical_result).unwrap();
    let locator = "session-asset:tool-overflow-compressed/read.txt".to_string();
    let previous = test_tool_call("call_previous", "read_file", args);
    let canonical = vec![
        assistant_tool_call_message(previous.clone()),
        tool_result_message("call_previous", canonical_result),
    ];
    let projection = vec![
        assistant_tool_call_message(previous.clone()),
        tool_result_message(
            "call_previous",
            &archived_read_stub(&locator, canonical_result),
        ),
    ];
    (root, locator, previous, canonical, projection)
}

fn folded_read_projection(
    root: &Path,
    previous: &ToolCall,
    canonical_result: &str,
    archived_result: &Message,
) -> (String, Message) {
    let group_dir = root.join("folded-tool-groups");
    fs::create_dir_all(&group_dir).unwrap();
    let group_locator = "session-asset:folded-tool-groups/group.md".to_string();
    let group = vec![
        assistant_tool_call_message(previous.clone()),
        archived_result.clone(),
    ];
    let group_json = serde_json::to_string_pretty(&group).unwrap();
    fs::write(
        group_dir.join("group.md"),
        format!("raw_message_json:\n```json\n{group_json}\n```\n"),
    )
    .unwrap();
    let content = "compressed_tool_round: 1 tool calls (folded for context budget)\n\
                   [compressed-tool-evidence]\n\
                   assistant_checkpoint: earlier read";
    let provenance = serde_json::json!({
        "sources": [{
            "id": previous.id.as_str(),
            "name": previous.function.name.as_str(),
            "arguments_sha256": test_sha256_hex(&previous.function.arguments),
            "result_sha256": test_sha256_hex(canonical_result),
        }],
        "content_sha256": test_sha256_hex(content),
        "archive_file_path": group_locator.clone(),
        "offloaded": false,
    });
    let note = Message {
        role: ROLE_INTERNAL_NOTE.to_string(),
        content: Value::String(content.to_string()),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: Some(format!(
            "runtime-origin:folded-tool-evidence:v1:{provenance}"
        )),
    };
    (group_locator, note)
}

#[test]
fn cmd_alias_raw_consumers_preserve_mutation_verification_and_replay_checks() {
    use crate::ai::driver::turn_runtime::iteration;

    let call = |args| test_tool_call("alias", "execute_command", args);
    let mutation = call(serde_json::json!({"cmd": "  printf changed > src/alias.txt  "}));
    let root = crate::ai::driver::runtime_ctx::effective_cwd().unwrap();
    assert_eq!(
        iteration::project_instruction_target_paths_from_tool_calls(
            std::slice::from_ref(&mutation),
            false
        ),
        vec![root.join("src/alias.txt")]
    );
    let args = serde_json::from_str(&mutation.function.arguments).unwrap();
    assert!(
        iteration::execute_command_segment_effects_for_args(&args)
            .iter()
            .any(|effect| effect.project_mutation)
    );
    assert!(tool_call_is_successful_mutation_candidate(&mutation));
    assert!(read_only_tool_signature(&mutation).is_none());

    let verification =
        call(serde_json::json!({"cmd": "cargo test --bin a focused_test | tail -n 20"}));
    assert!(read_only_tool_signature(&verification).is_none());
    let args = serde_json::from_str(&verification.function.arguments).unwrap();
    assert!(
        iteration::execute_command_segment_effects_for_args(&args)
            .iter()
            .any(|effect| effect.behavior_check)
    );
    assert!(iteration::behavior_check_output_confirms_source_success(
        &args,
        &serde_json::json!("test result: ok")
    ));

    let canonical = call(serde_json::json!({"command": "  cat src/alias.txt  "}));
    for args in [
        serde_json::json!({"cmd": "  cat src/alias.txt  "}),
        serde_json::json!({"command": "  cat src/alias.txt  ", "cmd": "touch src/wrong.txt"}),
    ] {
        let alias = call(args.clone());
        assert!(!tool_call_is_successful_mutation_candidate(&alias));
        assert_eq!(
            read_only_tool_signature(&alias),
            read_only_tool_signature(&canonical)
        );
        assert_eq!(
            format_command_input("execute_command", &alias.function.arguments),
            Some("  cat src/alias.txt  ".to_string())
        );
    }
    for value in [
        serde_json::json!(" \t "),
        Value::Null,
        serde_json::json!(17),
    ] {
        let invalid = call(serde_json::json!({"command": value, "cmd": "cat src/alias.txt"}));
        assert!(read_only_tool_signature(&invalid).is_none());
        let args = serde_json::from_str(&invalid.function.arguments).unwrap();
        assert!(iteration::execute_command_segment_effects_for_args(&args).is_empty());
    }
}

#[test]
fn scoped_instruction_preflight_blocks_first_mutation_until_rules_are_loaded() {
    let root = std::env::temp_dir().join(format!(
        "scoped-preflight-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let target = root.join("src/feature/mod.rs");
    fs::create_dir_all(root.join(".git")).unwrap();
    fs::create_dir_all(target.parent().unwrap()).unwrap();
    fs::write(root.join("AGENTS.md"), "root rules\n").unwrap();
    fs::write(root.join("src/feature/AGENTS.md"), "feature rules\n").unwrap();
    fs::write(&target, "// source\n").unwrap();
    let mutation = test_tool_call(
        "command",
        "execute_command",
        serde_json::json!({
            "command": format!("printf changed > {}", target.display()),
            "pty": false
        }),
    );
    let mut messages = vec![Message {
        role: "system".to_string(),
        content: Value::String("base system".to_string()),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    }];

    SUBAGENT_CWD.sync_scope(root.clone(), || {
        assert!(mutation_needs_scoped_instruction_preflight(
            &messages,
            std::slice::from_ref(&mutation)
        ));
        let mut app = test_app_with_tools(&["execute_command"]);
        let shared_mcp_client = Arc::new(std::sync::Mutex::new(McpClient::new()));
        let mut turn_messages = Vec::new();
        let mut persisted_turn_messages = 0;
        let mut final_assistant_text = String::new();
        let mut final_assistant_recorded = false;
        let mut force_final_response = false;
        let mut terminal_dedupe_candidate = None;
        let mut turn_had_tool_error = false;
        let step = handle_iteration_execution(
            &mut app,
            "change the file",
            &mcp_snapshot(&shared_mcp_client),
            &shared_mcp_client,
            IterationExecution::ToolCall(ToolCallExecution {
                stream_result: crate::ai::types::StreamResult {
                    tool_calls: vec![mutation.clone()],
                    ..Default::default()
                },
                allowed_tool_names: ["execute_command".to_string()].into_iter().collect(),
            }),
            &mut messages,
            &mut turn_messages,
            true,
            &mut persisted_turn_messages,
            &mut final_assistant_text,
            &mut final_assistant_recorded,
            &mut force_final_response,
            &mut terminal_dedupe_candidate,
            false,
            1,
            1,
            0,
            &mut turn_had_tool_error,
        )
        .unwrap();
        assert!(matches!(step, TurnLoopStep::ScopedPreflightContinue(_)));
        assert!(!force_final_response);
        assert_eq!(fs::read_to_string(&target).unwrap(), "// source\n");
        // The model must receive the pause as the call's tool result, both in
        // the request and in canonical history; an unanswered call makes it
        // reissue the mutation blindly until the preflight budget runs out.
        for (track, history) in [("request", &messages), ("canonical", &turn_messages)] {
            let result = history
                .iter()
                .find(|message| {
                    message.role == "tool" && message.tool_call_id.as_deref() == Some(&mutation.id)
                })
                .unwrap_or_else(|| panic!("{track} history must answer the paused call"));
            assert!(
                crate::ai::history::value_to_string(&result.content)
                    .contains(SCOPED_INSTRUCTIONS_PAUSE_PREFIX),
                "{track} result must carry the pause: {:?}",
                result.content
            );
        }

        let targets =
            super::super::super::super::iteration::project_instruction_target_paths_from_tool_calls(
                std::slice::from_ref(&mutation),
                false,
            );
        let docs = crate::ai::agents::load_scoped_project_instruction_docs_for_targets(&targets);
        let loaded = docs
            .iter()
            .map(|doc| {
                format!(
                    "<instructions path=\"{}\">\n{}\n</instructions>",
                    doc.path, doc.content
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        messages[0].content = Value::String(format!("base system\n{loaded}"));
        assert!(!mutation_needs_scoped_instruction_preflight(
            &messages,
            std::slice::from_ref(&mutation)
        ));
        // A pause names the paused target as a target and lists the rules that
        // apply to it separately: labelling the target file itself an
        // "instruction document" sends the caller looking for rules inside the
        // source file it was about to change.
        let paused = rejected_tool_call_message(
            "execute_command",
            ToolCallRejectionReason::ScopedInstructionsNeedReload(vec![target.clone()]),
        );
        assert!(
            paused.contains(&format!("Paused target(s): {}", target.display())),
            "{paused}"
        );
        assert!(
            paused.contains("Applicable instruction documents: "),
            "{paused}"
        );
        assert!(
            paused.contains("If the runtime grants a recovery round"),
            "{paused}"
        );
        assert!(
            paused.contains("If this pause exhausts the scoped-preflight recovery budget"),
            "{paused}"
        );
        for doc in &docs {
            assert!(
                paused.contains(&doc.path),
                "{} must be listed as an instruction document: {paused}",
                doc.path
            );
        }
    });
    assert!(
        rejected_tool_call_message(
            "execute_command",
            ToolCallRejectionReason::ScopedInstructionsNeedReload(vec![
                std::path::PathBuf::from("/tmp/demo/AGENTS.md"),
                std::path::PathBuf::from("/tmp/demo/src/bin/ai/AGENTS.md"),
            ])
        )
        .contains("No file was changed")
    );
    let paused_outside_project = rejected_tool_call_message(
        "execute_command",
        ToolCallRejectionReason::ScopedInstructionsNeedReload(vec![std::path::PathBuf::from(
            "/tmp/demo/AGENTS.md",
        )]),
    );
    assert!(
        paused_outside_project.contains("Paused target(s): /tmp/demo/AGENTS.md"),
        "{paused_outside_project}"
    );
    assert!(
        !paused_outside_project.contains("Missing instruction documents"),
        "{paused_outside_project}"
    );

    let _ = fs::remove_dir_all(root);
}

#[test]
fn duplicate_read_only_call_ids_span_intervening_tool_calls() {
    let args = serde_json::json!({ "file_path": "/tmp/demo.txt", "offset": 1 });
    let previous = test_tool_call("call_previous", TEST_REPLAY_TOOL, args.clone());
    let current = test_tool_call("call_current", TEST_REPLAY_TOOL, args);
    let messages = vec![
        assistant_tool_call_message(previous),
        tool_result_message("call_previous", "previous result"),
        assistant_tool_call_message(test_tool_call(
            "call_other",
            TEST_REPLAY_TOOL,
            serde_json::json!({ "file_path": "/tmp/other.txt" }),
        )),
        tool_result_message("call_other", "other.rs"),
    ];

    assert_eq!(
        duplicate_read_only_call_ids(&messages, &[current]),
        HashSet::from(["call_current".to_string()])
    );
}

#[test]
fn duplicate_read_only_suppression_references_previous_successful_result() {
    let args = serde_json::json!({ "file_path": "/tmp/demo.txt", "offset": 1 });
    let previous = test_tool_call("call_previous", TEST_REPLAY_TOOL, args.clone());
    let current = test_tool_call("call_current", TEST_REPLAY_TOOL, args);
    let messages = vec![
        assistant_tool_call_message(previous),
        tool_result_message("call_previous", "previous result"),
    ];

    let suppressed = duplicate_read_only_suppressions(&messages, &messages, &[current]);
    let content = suppressed
        .get("call_current")
        .expect("duplicate suppressed");
    assert!(content.contains("call_previous"));
    assert!(!content.contains("previous result"));
}

#[test]
fn compressed_read_result_is_not_used_as_duplicate_anchor() {
    let args = serde_json::json!({ "file_path": "/tmp/demo.txt" });
    let previous = test_tool_call("call_previous", TEST_REPLAY_TOOL, args.clone());
    let current = test_tool_call("call_current", TEST_REPLAY_TOOL, args);
    let turn_messages = vec![
        assistant_tool_call_message(previous.clone()),
        tool_result_message("call_previous", "canonical file contents"),
    ];
    let messages = vec![
        assistant_tool_call_message(previous),
        tool_result_message(
            "call_previous",
            "[[PRESERVED_TOOL_OVERFLOW_STUB_V1]]\nOutput preserved in file_path: /tmp/result.txt",
        ),
    ];

    assert!(
        duplicate_read_only_call_ids_with_context(&messages, &turn_messages, &[current]).is_empty()
    );
}

#[test]
fn archived_read_file_exact_duplicate_returns_verified_locator() {
    let args = serde_json::json!({
        "file_path": "tmp/archived-read.rs",
        "offset": 1,
        "limit": 3,
        "use_line_numbers": true
    });
    let canonical_result = "     1\tfn one() {}\n     2\tfn two() {}\n     3\tfn three() {}\n";
    let (root, locator, _previous, canonical, projection) =
        archived_read_setup(args.clone(), canonical_result);
    let current = test_tool_call("call_current", "read_file", args);

    let suppressed = duplicate_read_only_suppressions_with_assets(
        &projection,
        &canonical,
        std::slice::from_ref(&current),
        &root,
    );
    let message = suppressed.get("call_current").expect("archived duplicate");
    assert!(message.contains("call_previous"), "{message}");
    assert!(message.contains(&locator), "{message}");
    assert!(message.contains("No file was read again"), "{message}");
    assert!(
        !message.contains("fn one()"),
        "must not reinsert archived body"
    );

    let _ = fs::remove_dir_all(root);
}

#[test]
fn archived_read_file_unverified_locators_and_call_id_reuse_fail_open() {
    let args = serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": 1, "limit": 1});
    let canonical_result = "     1\tfn one() {}\n";
    let current = test_tool_call("call_current", "read_file", args.clone());

    for mutation in ["content", "fingerprint", "missing"] {
        let (root, _locator, _previous, canonical, mut projection) =
            archived_read_setup(args.clone(), canonical_result);
        match mutation {
            "content" => fs::write(
                root.join("tool-overflow-compressed/read.txt"),
                "     1\tfn tampered() {}\n",
            )
            .unwrap(),
            "fingerprint" => {
                projection[1].content = Value::String(
                    projection[1]
                        .content
                        .as_str()
                        .unwrap()
                        .replace(&test_sha256_hex(canonical_result)[..12], "000000000000"),
                );
            }
            "missing" => fs::remove_file(root.join("tool-overflow-compressed/read.txt")).unwrap(),
            _ => unreachable!(),
        }
        assert!(
            duplicate_read_only_suppressions_with_assets(
                &projection,
                &canonical,
                std::slice::from_ref(&current),
                &root,
            )
            .is_empty(),
            "{mutation} archive must allow a fresh read"
        );
        let _ = fs::remove_dir_all(root);
    }

    let (root, _locator, _previous, mut canonical, projection) =
        archived_read_setup(args.clone(), canonical_result);
    canonical.push(assistant_tool_call_message(test_tool_call(
        "call_previous",
        "read_file",
        serde_json::json!({"file_path": "tmp/other.rs", "offset": 1, "limit": 1}),
    )));
    canonical.push(tool_result_message("call_previous", "     1\tother\n"));
    assert!(
        duplicate_read_only_suppressions_with_assets(
            &projection,
            &canonical,
            std::slice::from_ref(&current),
            &root,
        )
        .is_empty(),
        "a reused call id must not select an archived anchor"
    );

    let (root, _locator, _previous, canonical, mut projection) =
        archived_read_setup(args.clone(), canonical_result);
    projection.push(assistant_tool_call_message(test_tool_call(
        "call_previous",
        "read_file",
        serde_json::json!({"file_path": "tmp/other.rs", "offset": 1, "limit": 1}),
    )));
    assert!(
        duplicate_read_only_suppressions_with_assets(
            &projection,
            &canonical,
            std::slice::from_ref(&current),
            &root,
        )
        .is_empty(),
        "an ambiguous projection call id must not authenticate a raw stub"
    );

    let non_read_previous = test_tool_call("call_previous", TEST_REPLAY_TOOL, args.clone());
    let non_read_current = test_tool_call("call_current", TEST_REPLAY_TOOL, args);
    let non_read_canonical = vec![
        assistant_tool_call_message(non_read_previous.clone()),
        tool_result_message("call_previous", canonical_result),
    ];
    let non_read_projection = vec![
        assistant_tool_call_message(non_read_previous),
        tool_result_message(
            "call_previous",
            &archived_read_stub(
                "session-asset:tool-overflow-compressed/read.txt",
                canonical_result,
            ),
        ),
    ];
    assert!(
        duplicate_read_only_suppressions_with_assets(
            &non_read_projection,
            &non_read_canonical,
            &[non_read_current],
            &root,
        )
        .is_empty(),
        "the archived extension is read_file-only"
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn archived_read_file_full_overlap_is_suppressed_but_partial_overlap_executes() {
    let args = serde_json::json!({
        "file_path": "tmp/archived-read.rs",
        "offset": 10,
        "limit": 3,
        "use_line_numbers": true
    });
    let canonical_result = "    10\tfn ten() {}\n    11\tfn eleven() {}\n    12\tfn twelve() {}\n";
    let (root, locator, _previous, canonical, projection) =
        archived_read_setup(args.clone(), canonical_result);

    for covered in [
        serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": 10, "limit": 2}),
        serde_json::json!({"file_path": "./tmp/archived-read.rs", "offset": 11, "limit": 2}),
        serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": 12, "limit": 1}),
    ] {
        let current = test_tool_call("call_covered", "read_file", covered);
        let suppressed = duplicate_read_only_suppressions_with_assets(
            &projection,
            &canonical,
            &[current],
            &root,
        );
        assert!(
            suppressed
                .get("call_covered")
                .is_some_and(|message| message.contains("fully covered")),
            "{suppressed:?}"
        );
    }

    for fresh in [
        serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": 9, "limit": 1}),
        serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": 12, "limit": 2}),
        serde_json::json!({"file_path": "tmp/other.rs", "offset": 11, "limit": 1}),
        serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": 11, "limit": 1, "char_offset": 1}),
        serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": 11, "limit": 1, "use_line_numbers": false}),
        serde_json::json!({"file_path": locator, "offset": 1, "limit": 1}),
    ] {
        let current = test_tool_call("call_fresh", "read_file", fresh);
        assert!(
            duplicate_read_only_suppressions_with_assets(
                &projection,
                &canonical,
                &[current],
                &root,
            )
            .is_empty(),
            "partially new, differently rendered, or archive-recall reads must execute"
        );
    }

    let mid_line_result = "    10\tabcdef…\n... [truncated: capped at 64 chars; line 10 truncated mid-line. Continue same line: offset=10, char_offset=6, limit=1.]";
    let (mid_line_root, _locator, _previous, mid_line_canonical, mid_line_projection) =
        archived_read_setup(args, mid_line_result);
    let current = test_tool_call(
        "call_mid_line",
        "read_file",
        serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": 10, "limit": 1}),
    );
    assert!(
        duplicate_read_only_suppressions_with_assets(
            &mid_line_projection,
            &mid_line_canonical,
            &[current],
            &mid_line_root,
        )
        .is_empty(),
        "a partial line cannot prove line-window coverage"
    );

    let _ = fs::remove_dir_all(mid_line_root);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn archived_read_file_rejects_handler_unsupported_current_arguments() {
    let canonical_result = "     1\tone\n     2\ttwo\n     3\tthree\n";
    let (root, _locator, _previous, canonical, projection) = archived_read_setup(
        serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": 1, "limit": 3}),
        canonical_result,
    );

    for (label, args) in [
        (
            "camelCase alias",
            serde_json::json!({"filePath": "tmp/archived-read.rs", "offset": 2, "limit": 1}),
        ),
        (
            "non-string primary path",
            serde_json::json!({
                "file_path": 123,
                "path": "tmp/archived-read.rs",
                "offset": 2,
                "limit": 1,
            }),
        ),
    ] {
        let current = test_tool_call("call_invalid", "read_file", args);
        assert!(read_only_tool_signature(&current).is_none(), "{label}");
        assert!(
            duplicate_read_only_suppressions_with_assets(
                &projection,
                &canonical,
                std::slice::from_ref(&current),
                &root,
            )
            .is_empty(),
            "{label} must execute and return the handler error"
        );
        let round = vec![
            assistant_tool_call_message(current),
            tool_result_message("call_invalid", "     2\ttwo\n"),
        ];
        assert!(
            crate::ai::driver::turn_runtime::progress::extract_round_read_windows(&round)
                .is_empty(),
            "{label} must not create progress coverage"
        );
        assert!(
            crate::ai::driver::turn_runtime::progress::extract_round_from_top_read_targets(&round)
                .is_empty(),
            "{label} must not create a from-top rescan target"
        );
    }
    let _ = fs::remove_dir_all(root);
}

#[test]
fn archived_read_file_window_edges_follow_handler_defaults() {
    let canonical_result = "     1\tone\n     2\ttwo\n     3\tthree\n";
    let (root, _locator, _previous, canonical, projection) = archived_read_setup(
        serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": 1, "limit": 3}),
        canonical_result,
    );

    for args in [
        serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": 0, "limit": 1}),
        serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": -1, "limit": 1}),
        serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": "invalid", "limit": 1}),
    ] {
        let current = test_tool_call("call_covered_edge", "read_file", args);
        assert!(
            duplicate_read_only_suppressions_with_assets(
                &projection,
                &canonical,
                &[current],
                &root,
            )
            .contains_key("call_covered_edge"),
            "zero and invalid offsets use the handler's first-line default"
        );
    }

    for args in [
        serde_json::json!({"file_path": "tmp/archived-read.rs"}),
        serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": 1, "limit": 0}),
        serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": 1, "limit": -1}),
        serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": 1, "limit": "invalid"}),
        serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": u64::MAX, "limit": 1}),
        serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": 1, "limit": u64::MAX}),
        serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": 1, "limit": 1, "char_offset": 1}),
    ] {
        let current = test_tool_call("call_fresh_edge", "read_file", args);
        assert!(
            duplicate_read_only_suppressions_with_assets(
                &projection,
                &canonical,
                &[current],
                &root,
            )
            .is_empty(),
            "default, empty, oversized, and character-offset windows must not be over-suppressed"
        );
    }

    for (label, args, expect_from_top) in [
        (
            "negative offset uses the handler default",
            serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": -1}),
            true,
        ),
        (
            "oversized offset is not a from-top read",
            serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": u64::MAX}),
            false,
        ),
    ] {
        let current = test_tool_call("call_from_top_edge", "read_file", args);
        let round = vec![
            assistant_tool_call_message(current),
            tool_result_message("call_from_top_edge", canonical_result),
        ];
        let expected = if expect_from_top {
            vec!["tmp/archived-read.rs".to_string()]
        } else {
            Vec::new()
        };
        assert_eq!(
            crate::ai::driver::turn_runtime::progress::extract_round_from_top_read_targets(&round),
            expected,
            "{label}"
        );
    }
    let _ = fs::remove_dir_all(root);
}

#[test]
fn archived_read_file_archive_recall_is_not_used_as_an_anchor() {
    let canonical_result = "     1\tarchived body\n";
    let alias = "session-asset:tool-overflow-compressed/read.txt";
    let (root, locator, _previous, _canonical, _projection) = archived_read_setup(
        serde_json::json!({"file_path": alias, "offset": 1, "limit": 1}),
        canonical_result,
    );
    for target in [
        alias.to_string(),
        root.join("tool-overflow-compressed/read.txt")
            .display()
            .to_string(),
        "read.txt".to_string(),
    ] {
        let args = serde_json::json!({"file_path": target, "offset": 1, "limit": 1});
        let previous = test_tool_call("call_previous", "read_file", args.clone());
        let current = test_tool_call("call_current", "read_file", args);
        let canonical = vec![
            assistant_tool_call_message(previous.clone()),
            tool_result_message("call_previous", canonical_result),
        ];
        let projection = vec![
            assistant_tool_call_message(previous),
            tool_result_message(
                "call_previous",
                &archived_read_stub(&locator, canonical_result),
            ),
        ];
        assert!(
            duplicate_read_only_suppressions_with_assets(
                &projection,
                &canonical,
                &[current],
                &root,
            )
            .is_empty(),
            "archive recall must remain a real read so recovery is never chained"
        );
    }
    let _ = fs::remove_dir_all(root);
}

#[test]
fn archived_read_file_mutation_invalidates_exact_and_coverage() {
    let args = serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": 1, "limit": 3});
    let canonical_result = "     1\tone\n     2\ttwo\n     3\tthree\n";
    let (root, _locator, _previous, mut canonical, mut projection) =
        archived_read_setup(args.clone(), canonical_result);
    let write = test_tool_call(
        "call_write",
        "write_file",
        serde_json::json!({"file_path": "tmp/archived-read.rs", "content": "changed"}),
    );
    canonical.extend([
        assistant_tool_call_message(write.clone()),
        tool_result_message("call_write", "wrote 7 bytes"),
    ]);
    projection.extend([
        assistant_tool_call_message(write),
        tool_result_message("call_write", "wrote 7 bytes"),
    ]);

    for current_args in [
        args,
        serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": 2, "limit": 1}),
    ] {
        let current = test_tool_call("call_current", "read_file", current_args);
        assert!(
            duplicate_read_only_suppressions_with_assets(
                &projection,
                &canonical,
                &[current],
                &root,
            )
            .is_empty()
        );
    }

    let _ = fs::remove_dir_all(root);
}

#[test]
fn folded_read_group_and_progressively_archived_note_retain_recovery() {
    let args = serde_json::json!({"file_path": "tmp/archived-read.rs", "offset": 1, "limit": 1});
    let canonical_result = "     1\tfn one() {}\n";
    let (root, raw_locator, previous, canonical, projection) =
        archived_read_setup(args.clone(), canonical_result);
    let current = test_tool_call("call_current", "read_file", args);
    let (_group_locator, note) =
        folded_read_projection(&root, &previous, canonical_result, &projection[1]);
    let folded_projection = vec![note.clone()];
    let suppressed = duplicate_read_only_suppressions_with_assets(
        &folded_projection,
        &canonical,
        std::slice::from_ref(&current),
        &root,
    );
    assert!(
        suppressed
            .get("call_current")
            .is_some_and(|message| message.contains(&raw_locator)),
        "a fold containing a spill stub must return the precise raw locator: {suppressed:?}"
    );
    let mut tampered_note = note.clone();
    tampered_note.content = Value::String(format!(
        "{}\nassistant_checkpoint: altered",
        tampered_note.content.as_str().unwrap()
    ));
    assert!(
        duplicate_read_only_suppressions_with_assets(
            &[tampered_note],
            &canonical,
            std::slice::from_ref(&current),
            &root,
        )
        .is_empty(),
        "a note whose content no longer matches provenance must fail open"
    );

    let overflow_path = root.join("overflow-history.md");
    let note_json = serde_json::to_string_pretty(&note).unwrap();
    fs::write(
        &overflow_path,
        format!("raw_message_json:\n```json\n{note_json}\n```\n"),
    )
    .unwrap();
    let overflow_projection = vec![Message {
        role: ROLE_INTERNAL_NOTE.to_string(),
        content: Value::String(format!(
            "[archive-pointer-v2]\narchive_file_path: {}\n",
            overflow_path.display()
        )),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    }];
    let suppressed = duplicate_read_only_suppressions_with_assets(
        &overflow_projection,
        &canonical,
        std::slice::from_ref(&current),
        &root,
    );
    assert!(
        suppressed
            .get("call_current")
            .is_some_and(|message| message.contains(&raw_locator)),
        "an evidence-window overflow note must retain the same recovery path"
    );

    let (_group_locator, full_note) = folded_read_projection(
        &root,
        &previous,
        canonical_result,
        &tool_result_message("call_previous", canonical_result),
    );
    let suppressed =
        duplicate_read_only_suppressions_with_assets(&[full_note], &canonical, &[current], &root);
    assert!(
        suppressed
            .get("call_current")
            .is_some_and(|message| message.contains("session-asset:folded-tool-groups/group.md")),
        "a fold containing the full result must point to its group archive"
    );

    let _ = fs::remove_dir_all(root);
}

#[test]
fn suppression_result_does_not_form_an_indirect_anchor_chain() {
    let args = serde_json::json!({ "file_path": "/tmp/demo.txt" });
    let previous = test_tool_call("call_previous", TEST_REPLAY_TOOL, args.clone());
    let suppressed = test_tool_call("call_suppressed", TEST_REPLAY_TOOL, args.clone());
    let current = test_tool_call("call_current", TEST_REPLAY_TOOL, args);
    let turn_messages = vec![
        assistant_tool_call_message(previous),
        tool_result_message("call_previous", "canonical file contents"),
        assistant_tool_call_message(suppressed.clone()),
        tool_result_message(
            "call_suppressed",
            &duplicate_read_only_suppression_message(TEST_REPLAY_TOOL, "call_previous"),
        ),
    ];
    let messages = vec![
        assistant_tool_call_message(suppressed),
        tool_result_message(
            "call_suppressed",
            &duplicate_read_only_suppression_message(TEST_REPLAY_TOOL, "call_previous"),
        ),
    ];

    assert!(
        duplicate_read_only_call_ids_with_context(&messages, &turn_messages, &[current]).is_empty()
    );
}

#[test]
fn successful_mutation_invalidates_previous_read_only_result() {
    let args = serde_json::json!({ "file_path": "/tmp/demo.txt", "offset": 1 });
    let previous = test_tool_call("call_previous", TEST_REPLAY_TOOL, args.clone());
    let current = test_tool_call("call_current", TEST_REPLAY_TOOL, args);
    let messages = vec![
        assistant_tool_call_message(previous),
        tool_result_message("call_previous", "old file contents"),
        assistant_tool_call_message(test_tool_call(
            "call_patch",
            "apply_patch",
            serde_json::json!({ "patch": "*** Begin Patch\n*** End Patch" }),
        )),
        tool_result_message("call_patch", "Done!"),
    ];

    assert!(duplicate_read_only_call_ids(&messages, &[current]).is_empty());
}

#[test]
fn state_writes_invalidate_generic_read_replay() {
    let cases = ["shm_write", "send_ipc_message", "save_skill", "write_file"];

    for write_name in cases {
        let args = serde_json::json!({ "resource": "demo" });
        let previous = test_tool_call("call_previous", TEST_REPLAY_TOOL, args.clone());
        let current = test_tool_call("call_current", TEST_REPLAY_TOOL, args);
        let write_args = if write_name == "write_file" {
            serde_json::json!({ "file_path": "demo.txt", "content": "new", "temp": true })
        } else {
            serde_json::json!({ "value": "new" })
        };
        let messages = vec![
            assistant_tool_call_message(previous),
            tool_result_message("call_previous", "old state"),
            assistant_tool_call_message(test_tool_call("call_write", write_name, write_args)),
            tool_result_message("call_write", "Done!"),
        ];

        assert!(
            duplicate_read_only_call_ids(&messages, &[current]).is_empty(),
            "{write_name} must invalidate cached output"
        );
    }
}

#[test]
fn failed_mutation_also_invalidates_generic_read_replay() {
    let args = serde_json::json!({ "resource": "demo" });
    let previous = test_tool_call("call_previous", TEST_REPLAY_TOOL, args.clone());
    let current = test_tool_call("call_current", TEST_REPLAY_TOOL, args);
    let messages = vec![
        assistant_tool_call_message(previous),
        tool_result_message("call_previous", "old state"),
        assistant_tool_call_message(test_tool_call(
            "call_failed_write",
            "execute_command",
            serde_json::json!({ "command": "printf new > demo.txt; false" }),
        )),
        tool_result_message("call_failed_write", "Exit code: 1"),
    ];

    assert!(duplicate_read_only_call_ids(&messages, &[current]).is_empty());
}

#[test]
fn duplicate_read_only_call_ids_do_not_cross_user_boundary() {
    let args = serde_json::json!({ "file_path": "/tmp/demo.txt" });
    let previous = test_tool_call("call_previous", TEST_REPLAY_TOOL, args.clone());
    let current = test_tool_call("call_current", TEST_REPLAY_TOOL, args);
    let messages = vec![
        assistant_tool_call_message(previous),
        tool_result_message("call_previous", "previous result"),
        Message {
            role: "user".to_string(),
            content: Value::String("read it again".to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
    ];

    assert!(duplicate_read_only_call_ids(&messages, &[current]).is_empty());
}

#[test]
fn browser_read_after_navigation_is_not_suppressed_as_duplicate() {
    // Browser reads target the mutable external state of the “current page”: after
    // navigating to a new page, a get_text with the same name and args is a fresh read
    // of the new page and must not be mistaken for a duplicate and suppressed.
    let read_args = serde_json::json!({ "selector": "body" });
    let previous = test_tool_call("call_previous", "mcp_browser_get_text", read_args.clone());
    let current = test_tool_call("call_current", "mcp_browser_get_text", read_args);
    let messages = vec![
        assistant_tool_call_message(previous),
        tool_result_message("call_previous", "old page text"),
        assistant_tool_call_message(test_tool_call(
            "call_nav",
            "mcp_browser_navigate",
            serde_json::json!({ "url": "https://example.com/next" }),
        )),
        tool_result_message("call_nav", "navigated"),
    ];

    assert!(duplicate_read_only_call_ids(&messages, &[current]).is_empty());
}

#[test]
fn repeated_mutating_tool_request_is_not_suppressed() {
    let args = serde_json::json!({ "command": "cargo check" });
    let previous = test_tool_call("call_previous", "execute_command", args.clone());
    let current = test_tool_call("call_current", "execute_command", args);
    let messages = vec![
        assistant_tool_call_message(previous),
        tool_result_message("call_previous", "previous result"),
    ];

    assert!(duplicate_read_only_call_ids(&messages, &[current]).is_empty());
}

#[test]
fn failed_read_only_call_is_not_suppressed() {
    let args = serde_json::json!({ "file_path": "/tmp/demo.txt" });
    let previous = test_tool_call("call_previous", TEST_REPLAY_TOOL, args.clone());
    let current = test_tool_call("call_current", TEST_REPLAY_TOOL, args);
    let messages = vec![
        assistant_tool_call_message(previous),
        tool_result_message("call_previous", "Error: file temporarily unavailable"),
    ];

    assert!(duplicate_read_only_call_ids(&messages, &[current]).is_empty());
}

#[test]
fn duplicate_knowledge_search_is_suppressed_inside_mixed_tool_batch() {
    let previous = test_tool_call(
        "call_search_previous",
        "knowledge_search",
        serde_json::json!({ "query": "durable preference" }),
    );
    let messages = vec![
        assistant_tool_call_message(previous),
        tool_result_message("call_search_previous", "1. matching preference"),
    ];
    let current = vec![
        test_tool_call(
            "call_command",
            "execute_command",
            serde_json::json!({ "command": "pwd" }),
        ),
        test_tool_call(
            "call_search_retry",
            "knowledge_search",
            serde_json::json!({
                "query": "  DURABLE PREFERENCE ",
                "category": "",
                "limit": 10
            }),
        ),
    ];

    let suppressed = duplicate_knowledge_search_call_ids(&messages, &current);
    assert_eq!(suppressed, HashSet::from(["call_search_retry".to_string()]));
}

#[test]
fn knowledge_change_allows_the_same_search_again() {
    let messages = vec![
        assistant_tool_call_message(test_tool_call(
            "call_search_previous",
            "knowledge_search",
            serde_json::json!({ "query": "durable preference" }),
        )),
        tool_result_message("call_search_previous", "1. matching preference"),
        assistant_tool_call_message(test_tool_call(
            "call_save",
            "knowledge_save",
            serde_json::json!({ "content": "new durable preference" }),
        )),
        tool_result_message("call_save", "Saved to knowledge"),
    ];
    let current = test_tool_call(
        "call_search_retry",
        "knowledge_search",
        serde_json::json!({ "query": "durable preference" }),
    );

    assert!(duplicate_knowledge_search_call_ids(&messages, &[current]).is_empty());
}

#[test]
fn failed_knowledge_search_does_not_block_retry() {
    let previous = test_tool_call(
        "call_search_previous",
        "knowledge_search",
        serde_json::json!({ "query": "durable preference" }),
    );
    let messages = vec![
        assistant_tool_call_message(previous),
        tool_result_message(
            "call_search_previous",
            "Error: knowledge database unavailable",
        ),
    ];
    let current = test_tool_call(
        "call_search_retry",
        "knowledge_search",
        serde_json::json!({ "query": "durable preference" }),
    );

    assert!(duplicate_knowledge_search_call_ids(&messages, &[current]).is_empty());
}

#[test]
fn stale_patch_target_read_is_never_replay_suppressed() {
    let path = "/tmp/patch-target.rs";
    let read_args = serde_json::json!({ "file_path": path });
    let messages = vec![
        assistant_tool_call_message(test_tool_call(
            "call_first_read",
            "read_file",
            read_args.clone(),
        )),
        tool_result_message("call_first_read", "fn current() {}\n"),
        assistant_tool_call_message(test_tool_call(
            "call_failed_patch",
            "apply_patch",
            serde_json::json!({ "file_path": path, "patch": "@@\n-old\n+new" }),
        )),
        tool_result_message(
            "call_failed_patch",
            "Error: apply_patch failed: ambiguous patch: hunk context matches 2 locations.",
        ),
    ];
    let fresh_read = test_tool_call("call_fresh_read", "read_file", read_args);

    assert!(
        duplicate_read_only_call_ids(&messages, std::slice::from_ref(&fresh_read)).is_empty(),
        "read_file is externally mutable and must always execute"
    );
}

#[test]
fn mutable_disk_and_ipc_tools_are_not_replay_registered() {
    // IPC / skill-list reads target the current process's or external mutable state:
    // they must execute against the current state.
    for name in ["read_mailbox", "shm_read", "list_skills", "load_skill"] {
        let call = test_tool_call("call", name, serde_json::json!({}));
        assert!(
            read_only_tool_signature(&call).is_none(),
            "{name} must execute against current external state"
        );
    }
    // read_file and provably read-only execute_command register as same-turn reusable
    // snapshots; mutating commands rejected by read_only_tool_signature's read-only
    // gate must still be really executed.
    let read = test_tool_call(
        "read",
        "read_file",
        serde_json::json!({ "file_path": "/tmp/a" }),
    );
    assert!(read_only_tool_signature(&read).is_some());
    let ro_cmd = test_tool_call(
        "ro",
        "execute_command",
        serde_json::json!({ "command": "cat /tmp/a" }),
    );
    assert!(read_only_tool_signature(&ro_cmd).is_some());
    let mutating = test_tool_call(
        "mutating",
        "execute_command",
        serde_json::json!({ "command": "cargo check" }),
    );
    assert!(read_only_tool_signature(&mutating).is_none());
    // Multi-segment commands containing a cargo verification segment must also be
    // excluded: when the first substantive segment is not cargo, it must not be
    // allowed through early.
    let chained = test_tool_call(
        "chained",
        "execute_command",
        serde_json::json!({ "command": "echo hi && cargo check" }),
    );
    assert!(read_only_tool_signature(&chained).is_none());
    let stable = test_tool_call("stable", TEST_REPLAY_TOOL, serde_json::json!({}));
    assert!(read_only_tool_signature(&stable).is_some());
}

#[test]
fn duplicate_read_file_call_is_suppressed_and_invalidated_by_mutation() {
    let read_args = serde_json::json!({ "file_path": "tmp/dup-read.rs" });
    let previous = test_tool_call("call_previous", "read_file", read_args.clone());
    let current = test_tool_call("call_current", "read_file", read_args.clone());
    let messages = vec![
        assistant_tool_call_message(previous),
        tool_result_message("call_previous", "fn one() {}\n"),
    ];
    let suppressed = duplicate_read_only_call_ids(&messages, std::slice::from_ref(&current));
    assert_eq!(
        suppressed.len(),
        1,
        "identical successful read_file must be suppressed"
    );
    assert!(suppressed.contains("call_current"));

    // Normalize: `./x` and `x` (relative paths) count as the same read with
    // identical signatures.
    let current_rel = test_tool_call(
        "call_current_rel",
        "read_file",
        serde_json::json!({ "file_path": "./tmp/dup-read.rs" }),
    );
    let suppressed_rel =
        duplicate_read_only_call_ids(&messages, std::slice::from_ref(&current_rel));
    assert_eq!(
        suppressed_rel.len(),
        1,
        "`./x` must share the read_file signature of `x`"
    );

    // A successful mutation call (write_file) between two reads invalidates the old
    // snapshot: must really read.
    let messages_with_write = vec![
        assistant_tool_call_message(test_tool_call(
            "call_previous",
            "read_file",
            read_args.clone(),
        )),
        tool_result_message("call_previous", "fn one() {}\n"),
        assistant_tool_call_message(test_tool_call(
            "call_write",
            "write_file",
            serde_json::json!({ "file_path": "tmp/dup-read.rs", "content": "fn two() {}\n" }),
        )),
        tool_result_message("call_write", "wrote 12 bytes"),
    ];
    let after_write = test_tool_call("call_after_write", "read_file", read_args);
    assert!(
        duplicate_read_only_call_ids(&messages_with_write, std::slice::from_ref(&after_write))
            .is_empty(),
        "read_file after a successful mutation must execute against current state"
    );
}

#[test]
fn duplicate_read_only_tool_call_is_suppressed_without_forcing_final_response() {
    let mut app = test_app_with_tools(&[TEST_REPLAY_TOOL]);
    let shared_mcp_client = Arc::new(std::sync::Mutex::new(McpClient::new()));
    let current_call = test_tool_call(
        "call_current",
        TEST_REPLAY_TOOL,
        serde_json::json!({ "file_path": "/tmp/demo.txt" }),
    );
    let mut messages = vec![
        assistant_tool_call_message(test_tool_call(
            "call_previous",
            TEST_REPLAY_TOOL,
            serde_json::json!({ "file_path": "/tmp/demo.txt" }),
        )),
        tool_result_message("call_previous", "previous result"),
    ];
    let mut turn_messages = messages.clone();
    let mut final_assistant_text = String::new();
    let mut final_assistant_recorded = false;
    let mut terminal_dedupe_candidate = None;
    let consecutive_truncations = 0;
    let mut force_final_response = false;
    let mut persisted_turn_messages = 0;
    let mut turn_had_tool_error = false;

    let step = handle_iteration_execution(
        &mut app,
        "read the file",
        &mcp_snapshot(&shared_mcp_client),
        &shared_mcp_client,
        IterationExecution::ToolCall(ToolCallExecution {
            stream_result: crate::ai::types::StreamResult {
                tool_calls: vec![current_call],
                ..Default::default()
            },
            allowed_tool_names: rust_tools::commonw::FastSet::from_iter([
                TEST_REPLAY_TOOL.to_string()
            ]),
        }),
        &mut messages,
        &mut turn_messages,
        false,
        &mut persisted_turn_messages,
        &mut final_assistant_text,
        &mut final_assistant_recorded,
        &mut force_final_response,
        &mut terminal_dedupe_candidate,
        false,
        1,
        16,
        consecutive_truncations,
        &mut turn_had_tool_error,
    )
    .unwrap();

    assert!(matches!(step, TurnLoopStep::Continue));
    assert!(!force_final_response);
    assert!(!turn_had_tool_error);
    let rejected_tool_result = messages
        .iter()
        .rev()
        .find(|message| message.role == "tool")
        .expect("rejection should append a tool result");
    assert!(
        rejected_tool_result
            .content
            .as_str()
            .unwrap_or_default()
            .contains("Duplicate read-only call")
    );
    assert!(
        rejected_tool_result
            .content
            .as_str()
            .unwrap_or_default()
            .contains("call_previous")
    );
}
