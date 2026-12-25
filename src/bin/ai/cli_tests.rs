use std::fs;
use std::path::PathBuf;

#[test]
fn add_dir_cli_accumulates_and_normalizes_existing_directories() {
    let root = std::env::temp_dir().join(format!("ai-add-dir-{}", uuid::Uuid::new_v4()));
    let first = root.join("project a");
    let second = root.join("project,b");
    fs::create_dir_all(&first).unwrap();
    fs::create_dir_all(&second).unwrap();
    let mut cli = crate::ai::driver::runtime_ctx::SUBAGENT_CWD.sync_scope(root.clone(), || {
        super::try_parse_cli_args(
            [
                "a",
                "--add-dir",
                "project a/../project a/.",
                "--add-dir=project,b",
                "--add-dir",
                "project a",
                "fix both projects",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap()
    });
    assert_eq!(
        cli.add_dirs,
        [
            first.canonicalize().unwrap(),
            second.canonicalize().unwrap()
        ]
    );
    assert_eq!(cli.args, ["fix both projects"]);
    crate::ai::driver::runtime_ctx::SUBAGENT_CWD.sync_scope(second, || {
        cli.validate_add_dirs().unwrap();
    });
    assert_eq!(cli.add_dirs[0], first.canonicalize().unwrap());
    let help = super::build_cli_parser().collect_completion_info();
    let (_, kind, description, _) = help
        .iter()
        .find(|(name, _, _, _)| name == "add-dir")
        .unwrap();
    assert_eq!(kind, "string");
    assert!(description.contains("writable roots"));
    assert!(description.contains("repeat --add-dir"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn add_dir_cli_rejects_missing_empty_nonexistent_and_file_values() {
    let root = std::env::temp_dir().join(format!("ai-add-dir-invalid-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("file.txt"), "not a directory").unwrap();
    crate::ai::driver::runtime_ctx::SUBAGENT_CWD.sync_scope(root.clone(), || {
        for argv in [
            vec!["a", "--add-dir"],
            vec!["a", "--add-dir", "--model", "test"],
            vec!["a", "--add-dir="],
            vec!["a", "--add-dir", " "],
            vec!["a", "--add-dir", "missing"],
            vec!["a", "--add-dir", "file.txt"],
        ] {
            let error = super::try_parse_cli_args(argv.into_iter().map(str::to_owned)).unwrap_err();
            assert!(error.contains("--add-dir"), "{error}");
        }
    });
    assert!(
        !root.join("missing").exists(),
        "invalid directories must not be created"
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn add_dir_cli_preserves_verbatim_prompt_and_local_commands() {
    let cwd = std::env::current_dir().unwrap().canonicalize().unwrap();
    let cli = super::try_parse_cli_args(
        [
            "a",
            "--add-dir",
            ".",
            "--",
            "--add-dir",
            "/missing",
            "quoted prompt",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .unwrap();
    assert_eq!(cli.add_dirs, [cwd.clone()]);
    assert_eq!(cli.args, ["--add-dir", "/missing", "quoted prompt"]);
    let command = super::try_parse_cli_args(
        ["a", "/sessions", "list", "--add-dir", "."]
            .into_iter()
            .map(str::to_owned),
    )
    .unwrap();
    assert_eq!(command.add_dirs, [cwd]);
    assert_eq!(command.args, ["/sessions list"]);
}

#[test]
fn add_dir_cli_never_extracts_grants_from_command_data() {
    let directory = std::env::current_dir().unwrap().canonicalize().unwrap();
    let grant = format!("--add-dir={}", directory.display());
    let expected = format!("/ss mark -- --ss=note -ss=note {grant}");
    for command in [
        vec![
            "/ss".to_string(),
            "mark".into(),
            "--".into(),
            "--ss=note".into(),
            "-ss=note".into(),
            grant,
        ],
        vec![expected.clone()],
    ] {
        let cli = super::try_parse_cli_args(
            ["a".to_string(), "--interactive".into()]
                .into_iter()
                .chain(command),
        )
        .unwrap();
        assert!(cli.interactive);
        assert!(cli.add_dirs.is_empty());
        assert!(cli.session.is_none());
        assert_eq!(cli.args, [expected.clone()]);
    }
}

#[test]
fn add_dir_cli_files_flag_preserves_command_terminator() {
    let directory = std::env::current_dir().unwrap().canonicalize().unwrap();
    let grant = format!("--add-dir={}", directory.display());
    for files_flag in ["--files", "-f"] {
        for note in ["note", "--ss=note", "-ss=note"] {
            let cli = super::try_parse_cli_args(
                [
                    "a",
                    "--interactive",
                    "/ss",
                    "mark",
                    files_flag,
                    "--",
                    note,
                    &grant,
                ]
                .into_iter()
                .map(str::to_owned),
            )
            .unwrap();
            assert!(cli.interactive);
            assert!(cli.add_dirs.is_empty());
            assert!(cli.files.is_empty());
            assert!(cli.session.is_none());
            assert_eq!(cli.args, [format!("/ss mark -- {note} {grant}")]);
        }
    }
}

#[test]
fn add_dir_cli_legacy_session_aliases_still_parse_before_terminators() {
    for alias in ["--ss", "-ss", "--ss=active", "-ss=active"] {
        let mut option = vec![alias];
        if !alias.contains('=') {
            option.push("active");
        }
        for before_command in [true, false] {
            let mut argv = vec!["a"];
            if before_command {
                argv.extend(&option);
            }
            argv.extend(["/ss", "mark"]);
            if !before_command {
                argv.extend(&option);
            }
            argv.extend(["--", "--ss=note", "-ss=note", "--add-dir=/projectB"]);
            let cli = super::try_parse_cli_args(argv.into_iter().map(str::to_owned)).unwrap();
            assert_eq!(cli.session.as_deref(), Some("active"));
            assert!(cli.add_dirs.is_empty());
            assert_eq!(
                cli.args,
                ["/ss mark -- --ss=note -ss=note --add-dir=/projectB"]
            );
        }
    }
}

#[test]
fn add_dir_cli_rejects_excessive_root_count_and_serialized_bytes() {
    let root = std::env::temp_dir().join(format!("add-dir-cli-limits-{}", uuid::Uuid::new_v4()));
    fs::create_dir(&root).unwrap();
    let mut count_args = vec!["a".to_string()];
    for i in 0..=crate::ai::write_roots::MAX_ADDITIONAL_WRITE_ROOTS {
        let path = root.join(format!("project-{i}"));
        fs::create_dir(&path).unwrap();
        count_args.extend(["--add-dir".into(), path.to_str().unwrap().into()]);
    }
    assert!(
        super::try_parse_cli_args(count_args.into_iter())
            .unwrap_err()
            .contains("limit")
    );
    let mut deep = root.clone();
    for _ in 0..6 {
        deep.push("\"".repeat(100));
        fs::create_dir(&deep).unwrap();
    }
    let mut byte_args = vec!["a".to_string()];
    for i in 0..crate::ai::write_roots::MAX_ADDITIONAL_WRITE_ROOTS {
        let path = deep.join(format!("project-{i}"));
        fs::create_dir(&path).unwrap();
        byte_args.extend(["--add-dir".into(), path.to_str().unwrap().into()]);
    }
    assert!(
        super::try_parse_cli_args(byte_args.into_iter())
            .unwrap_err()
            .contains("bytes")
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn add_dir_cli_expands_home_and_accepts_serve_modes() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let expanded = crate::commonw::utils::expanduser("~");
    let home = PathBuf::from(expanded.as_ref()).canonicalize().unwrap();
    let cli =
        super::try_parse_cli_args(["a", "--add-dir", "~"].into_iter().map(str::to_owned)).unwrap();
    assert_eq!(cli.add_dirs, [home]);
    for mode in [
        "--serve",
        "--serve-chat",
        "--serve-start",
        "--serve-restart",
    ] {
        let server =
            super::try_parse_cli_args(["a", mode, "--add-dir", "."].into_iter().map(str::to_owned))
                .unwrap();
        assert_eq!(
            server.add_dirs,
            [std::env::current_dir().unwrap().canonicalize().unwrap()]
        );
    }
}

#[test]
fn top_level_archive_commands_are_recognized_by_cli_and_shell_completion() {
    for (command, arguments) in [
        ("/export", ""),
        (":export", "current out.zip"),
        ("/import", "archive.zip as=restored"),
        (":import", "archive.zip"),
        ("/export-md", ""),
        (":export-md", "out.md"),
    ] {
        assert!(super::INTERNAL_COMMANDS.contains(&command), "{command}");
        assert!(crate::ai::driver::commands::is_local_command_start(command));
        let mut argv = vec!["a".to_string(), command.to_string()];
        argv.extend(arguments.split_whitespace().map(str::to_string));
        let cli = super::parse_cli_args(argv.into_iter());
        assert_eq!(
            cli.args,
            [format!("{command} {arguments}").trim().to_string()]
        );
    }
}

#[test]
fn use_command_cli_keeps_worker_model_separate_and_recognizes_command() {
    for command in ["/use", ":use"] {
        let cli = super::parse_cli_args(
            ["a", command, "traecli", "GPT-6.1-Sol"]
                .into_iter()
                .map(str::to_owned),
        );
        assert_eq!(cli.args, [format!("{command} traecli GPT-6.1-Sol")]);
        assert!(cli.model.is_none());
        assert!(crate::ai::driver::commands::is_local_command_start(command));
        assert!(super::INTERNAL_COMMANDS.contains(&command));
    }
    for command in ["/backend", ":backend"] {
        assert!(!crate::ai::driver::commands::is_local_command_start(
            command
        ));
        assert!(!super::INTERNAL_COMMANDS.contains(&command));
    }
}

#[test]
fn parse_cli_args_distill_session_accepts_zip_and_session_id() {
    for input in ["./archive.zip", "6e969353-01f4-40c2-bddb-59fae9970ad3"] {
        let cli = super::parse_cli_args(
            [
                "a",
                "--distill-session",
                input,
                "--distill-dry-run",
                "--distill-limit",
                "10",
            ]
            .into_iter()
            .map(str::to_owned),
        );
        assert_eq!(cli.distill_session.as_deref(), Some(input));
        assert!(cli.distill_dry_run);
        assert_eq!(cli.distill_limit, 10);
        assert!(cli.args.is_empty());
    }
}

#[test]
fn parse_cli_args_distill_session_preserves_missing_value_for_driver_error() {
    let cli = super::parse_cli_args(["a", "--distill-session"].into_iter().map(str::to_owned));
    assert_eq!(cli.distill_session.as_deref(), Some(""));
}

#[test]
fn parse_cli_args_pure_flag_selects_the_pure_agent() {
    let pure = super::parse_cli_args(
        ["a", "--pure", "explain this"]
            .into_iter()
            .map(str::to_owned),
    );
    assert_eq!(pure.agent.as_deref(), Some("pure"));
    assert!(!pure.no_pure);
    assert_eq!(pure.args, vec!["explain this".to_string()]);

    // An explicit --agent wins over the --pure shortcut.
    let explicit = super::parse_cli_args(
        ["a", "--pure", "--agent", "sharp"]
            .into_iter()
            .map(str::to_owned),
    );
    assert_eq!(explicit.agent.as_deref(), Some("sharp"));

    let no_pure = super::parse_cli_args(["a", "--no-pure"].into_iter().map(str::to_owned));
    assert!(no_pure.no_pure);
    assert_eq!(no_pure.agent, None);
    assert!(no_pure.args.is_empty());

    // Neither flag: leave the decision to `ai.prompt.pure_mode`.
    let default = super::parse_cli_args(["a", "hello"].into_iter().map(str::to_owned));
    assert!(!default.no_pure);
    assert_eq!(default.agent, None);
    assert_eq!(default.args, vec!["hello".to_string()]);
}

#[test]
fn parse_cli_args_no_pure_wins_over_pure() {
    let cli = super::parse_cli_args(["a", "--pure", "--no-pure"].into_iter().map(str::to_owned));
    assert!(cli.no_pure);
    assert_eq!(cli.agent, None);
    assert!(cli.args.is_empty());
}

#[test]
fn parse_cli_args_distill_session_slash_options_stay_with_command() {
    for command in ["/distill-session", ":distill-session"] {
        let cli = super::parse_cli_args(
            ["a", command, "session-1", "--dry-run", "--limit", "7"]
                .into_iter()
                .map(str::to_owned),
        );
        assert_eq!(
            cli.args,
            vec![format!("{command} session-1 --dry-run --limit 7")]
        );
        assert!(cli.distill_session.is_none());
        assert!(!cli.distill_dry_run);
        assert_eq!(cli.distill_limit, 20);
        let help = super::parse_cli_args(["a", command, "-h"].into_iter().map(str::to_owned));
        assert_eq!(help.args, vec![format!("{command} -h")]);
    }
}

#[test]
fn parse_cli_args_keeps_quoted_checkpoint_message_verbatim() {
    // The serve checkpoint bridge spawns `a --session <id> "<command line>"`,
    // so the command arrives as one argv element whose quotes are command
    // syntax (`-m "..."`), not argv wrapping.
    let command = "/git commit -m \"before split feature\"";
    let cli = super::parse_cli_args(
        ["a", "--session", "s1", command]
            .into_iter()
            .map(str::to_owned),
    );
    assert_eq!(cli.session.as_deref(), Some("s1"));
    assert_eq!(cli.args, vec![command.to_string()]);
}

/// `--` is the verbatim channel `serve-chat` uses. A client line may look like
/// options, carry quote characters, and hold `--key=value` tokens; none of
/// that may change on the way to the turn, including its outer whitespace.
#[test]
fn parse_cli_args_verbatim_tail_bypasses_option_and_quote_parsing() {
    let prompt = "  -m \"before split feature\" --model=x  ";
    let cli = super::parse_cli_args(
        ["a", "--session", "s1", "--", prompt]
            .into_iter()
            .map(str::to_owned),
    );
    assert_eq!(cli.session.as_deref(), Some("s1"));
    assert_eq!(cli.model, None);
    assert_eq!(cli.args, vec![prompt.to_string()]);
}

/// A slash command sent by a client keeps the quotes it typed, so the
/// command's own splitter receives command syntax rather than argv wrapping.
#[test]
fn parse_cli_args_verbatim_tail_preserves_slash_command_text() {
    let command = "/git commit -m \"before split feature\"";
    let cli = super::parse_cli_args(
        ["a", "--session", "s1", "--", command]
            .into_iter()
            .map(str::to_owned),
    );
    assert_eq!(cli.args, vec![command.to_string()]);
}

/// A `--` that a local command parses itself is command syntax, not `a`'s
/// terminator: `/ss mark -- last important` marks the current session with a
/// message, and `/distill-session -- -x` forwards an option to the command.
#[test]
fn parse_cli_args_keeps_command_owned_terminators_inside_command_text() {
    let cli = super::parse_cli_args(
        ["a", "/ss", "mark", "--", "last", "important"]
            .into_iter()
            .map(str::to_owned),
    );
    assert_eq!(cli.args, vec!["/ss mark -- last important".to_string()]);

    let cli = super::parse_cli_args(
        ["a", "/distill-session", "--", "-x"]
            .into_iter()
            .map(str::to_owned),
    );
    assert_eq!(cli.args, vec!["/distill-session -- -x".to_string()]);
}

/// The terminator still works in front of a command: the client's line stays
/// one verbatim element, and the `--` inside it is preserved.
#[test]
fn parse_cli_args_honors_terminator_before_command_text() {
    let cli = super::parse_cli_args(
        ["a", "--session", "s1", "--", "/ss mark -- last"]
            .into_iter()
            .map(str::to_owned),
    );
    assert_eq!(cli.session.as_deref(), Some("s1"));
    assert_eq!(cli.args, vec!["/ss mark -- last".to_string()]);
}

/// Only the first `--` terminates options. A later one is prompt text, so a
/// client message that itself contains `--` is not truncated.
#[test]
fn parse_cli_args_keeps_later_terminators_as_prompt_text() {
    let cli = super::parse_cli_args(
        ["a", "--session", "s1", "--", "--", "-x"]
            .into_iter()
            .map(str::to_owned),
    );
    assert_eq!(cli.session.as_deref(), Some("s1"));
    assert_eq!(cli.args, vec!["--".to_string(), "-x".to_string()]);
}

#[test]
fn parse_cli_args_shell_git_commit_keeps_message_flag_and_word_boundaries() {
    // A real shell hands `a` one argv element per word, having already
    // consumed the user's quotes: `-m` and `before split feature` arrive
    // separately. Folding them back into command text must not let the global
    // `-m`/`--model` alias steal the message, and must not merge the message
    // words into separate commit arguments.
    let cli = super::parse_cli_args(
        ["a", "/git", "commit", "-m", "before split feature"]
            .into_iter()
            .map(str::to_owned),
    );
    assert_eq!(cli.model, None);
    assert_eq!(
        cli.args,
        vec!["/git commit -m \"before split feature\"".to_string()]
    );
}

/// A shell turns `--message="two words"` into one argv element. Folding must
/// quote only the value, because the checkpoint parser recognises the option by
/// the literal `--message=` prefix.
#[test]
fn parse_cli_args_shell_git_commit_inline_message_keeps_flag_prefix() {
    let cli = super::parse_cli_args(
        ["a", "/git", "commit", "--message=before split feature"]
            .into_iter()
            .map(str::to_owned),
    );
    assert_eq!(
        cli.args,
        vec!["/git commit --message=\"before split feature\"".to_string()]
    );
}

fn make_temp_file(name: &str) -> PathBuf {
    let mut path = std::env::temp_dir();
    path.push(format!("ai-cli-{name}-{}.txt", uuid::Uuid::new_v4()));
    fs::write(&path, name).unwrap();
    path
}

#[test]
fn parse_cli_args_collects_space_separated_files_for_dash_f() {
    let first = make_temp_file("first");
    let second = make_temp_file("second");
    let cli = super::parse_cli_args(
        [
            "a".to_string(),
            "-f".to_string(),
            first.to_string_lossy().to_string(),
            second.to_string_lossy().to_string(),
            "describe".to_string(),
        ]
        .into_iter(),
    );

    assert_eq!(
        cli.files,
        format!("{},{}", first.to_string_lossy(), second.to_string_lossy())
    );
    assert_eq!(cli.args, vec!["describe".to_string()]);

    let _ = fs::remove_file(first);
    let _ = fs::remove_file(second);
}

#[test]
fn parse_cli_args_merges_repeated_file_flags() {
    let first = make_temp_file("repeat-first");
    let second = make_temp_file("repeat-second");
    let cli = super::parse_cli_args(
        [
            "a".to_string(),
            "-f".to_string(),
            first.to_string_lossy().to_string(),
            "--files".to_string(),
            second.to_string_lossy().to_string(),
            "summarize".to_string(),
        ]
        .into_iter(),
    );

    assert_eq!(
        cli.files,
        format!("{},{}", first.to_string_lossy(), second.to_string_lossy())
    );
    assert_eq!(cli.args, vec!["summarize".to_string()]);

    let _ = fs::remove_file(first);
    let _ = fs::remove_file(second);
}

#[test]
fn cli_parser_keeps_clear_and_completion_flags_visible() {
    let names = super::build_cli_parser()
        .collect_completion_info()
        .into_iter()
        .map(|(name, _, _, _)| name)
        .collect::<Vec<_>>();

    assert!(names.iter().any(|name| name == "clear"));
    assert!(names.iter().any(|name| name == "new-session"));
    assert!(names.iter().any(|name| name == "resume"));
    assert!(names.iter().any(|name| name == "generate-completions"));
    assert!(!names.iter().any(|name| name == "complete-subagent-models"));
}

#[test]
fn complete_subagent_models_handles_only_standalone_queries() {
    let query = |args: &[&str]| {
        let args = args.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>();
        let mut output = Vec::new();
        let handled = super::try_complete_subagent_models(&args, &mut output);
        (handled, String::from_utf8(output).unwrap())
    };
    let flag = super::COMPLETE_SUBAGENT_MODELS_FLAG;
    for args in [
        &["a", flag][..],
        &["a", flag, "unknown"],
        &["a", flag, "kernel", "extra"],
    ] {
        assert_eq!(query(args), (true, String::new()));
    }
    assert_eq!(query(&["a", "--", flag, "kernel"]), (false, String::new()));
    assert_eq!(query(&["a", "/subagent", "codex"]), (false, String::new()));

    let kernel = super::backend_model_names(crate::ai::tools::task_tools::BackendId::KERNEL);
    assert!(!kernel.is_empty());
    let kernel_output = format!("{}\n", kernel.join("\n"));
    crate::ai::tools::task_tools::with_traecli_model_names_for_test(
        vec!["trae-model-one".to_owned(), "trae-model-two".to_owned()],
        || {
            assert_eq!(query(&["a", flag, "kernel"]), (true, kernel_output));
            for name in ["traecli", "coco"] {
                assert_eq!(
                    query(&["a", flag, name]),
                    (true, "trae-model-one\ntrae-model-two\n".to_owned())
                );
            }
        },
    );
}

#[test]
fn subagent_help_uses_registry_task_and_use_names() {
    let [subagent, use_help, tasks] = super::subagent_command_help();
    let registry = super::backend_registry();
    let names = registry
        .descriptors()
        .flat_map(|descriptor| descriptor.task_names.iter().copied())
        .collect::<Vec<_>>()
        .join(", ");
    assert!(tasks.ends_with(&format!("{names}.")));
    assert!(use_help.starts_with(&registry.use_usage()));
    for name in registry.use_names() {
        assert!(subagent.contains(name));
        assert!(use_help.contains(name));
    }
    assert!(subagent.contains("codex [model|--model <id>]"));
    assert!(tasks.starts_with("/subagent --model <id> uses the active backend."));
    assert!(tasks.contains("trae-cli"));
}

#[test]
fn subagent_shell_completion_uses_separate_backend_queries_and_caches() {
    let use_names = super::backend_registry().use_names();
    assert_eq!(use_names, ["traecli", "kernel", "codex"]);
    let live = super::backend_model_completion_descriptors();
    let [traecli, codex] = live.as_slice() else {
        panic!("expected two live model discovery backends");
    };
    let static_backends = super::subagent_shell_model_backends()
        .filter(|descriptor| descriptor.model_discovery.is_none())
        .collect::<Vec<_>>();
    assert_eq!(static_backends.len(), 1);
    assert_eq!(static_backends[0].id.as_str(), "kernel");
    assert!(!super::static_model_completion_candidates(static_backends[0]).is_empty());

    // Bash and Zsh share the POSIX shell query and keep their own shell caches.
    for build in [
        super::backend_model_completion_sh,
        super::backend_model_completion_fish,
    ] {
        let traecli_script = build(traecli);
        let codex_script = build(codex);
        assert!(traecli_script.contains(r#""$1" models"#));
        assert!(traecli_script.contains("TRAECLI_BIN"));
        assert!(traecli_script.contains("_traecli_models_cache"));
        assert!(!traecli_script.contains("--complete-subagent-models"));
        assert!(
            codex_script.contains(r#"CODEX_BIN="$_a_bin" a --complete-subagent-models 'codex'"#)
        );
        assert!(codex_script.contains("_codex_models_cache"));
        assert!(!codex_script.contains(r#""$1" models"#));
        assert!(!codex_script.contains("_traecli_models_cache"));
    }
}

#[test]
fn parse_cli_args_reads_new_session_flag() {
    let cli = super::parse_cli_args(["a".to_string(), "--new-session".to_string()].into_iter());

    assert!(cli.new_session);
}

#[test]
fn parse_cli_args_reads_resume_flag() {
    let cli = super::parse_cli_args(["a".to_string(), "--resume".to_string()].into_iter());

    assert!(cli.resume);
}

#[test]
fn parse_cli_args_reads_serve_sessions_flag() {
    let cli = super::parse_cli_args(["a".to_string(), "--serve-sessions".to_string()].into_iter());
    assert!(cli.serve_sessions);

    // Defaults to false when --serve-sessions is not given.
    let cli = super::parse_cli_args(["a".to_string()].into_iter());
    assert!(!cli.serve_sessions);
}

#[test]
fn parse_cli_args_reads_serve_tls_init_with_bind() {
    let cli = super::parse_cli_args(
        ["a", "--serve-tls-init", "--serve-bind", "192.0.2.10:8080"]
            .into_iter()
            .map(str::to_owned),
    );
    assert!(cli.serve_tls_init);
    assert_eq!(cli.serve_bind, "192.0.2.10:8080");
}

#[test]
fn parse_cli_args_reads_background_flag() {
    // Long form --background
    let cli = super::parse_cli_args(
        [
            "a".to_string(),
            "fix the bug".to_string(),
            "--background".to_string(),
        ]
        .into_iter(),
    );
    assert!(cli.background);
    assert_eq!(cli.args, vec!["fix the bug".to_string()]);

    // Short alias -bg
    let cli = super::parse_cli_args(
        [
            "a".to_string(),
            "fix the bug".to_string(),
            "-bg".to_string(),
        ]
        .into_iter(),
    );
    assert!(cli.background);
    assert_eq!(cli.args, vec!["fix the bug".to_string()]);

    // Defaults to false when -bg is not given
    let cli = super::parse_cli_args(["a".to_string(), "fix the bug".to_string()].into_iter());
    assert!(!cli.background);
}

#[test]
fn parse_cli_args_reads_stop_flag() {
    // --stop <sessionid>
    let cli = super::parse_cli_args(
        ["a".to_string(), "--stop".to_string(), "abc-123".to_string()].into_iter(),
    );
    assert_eq!(cli.stop_session, Some("abc-123".to_string()));

    // Defaults to None when --stop is not given
    let cli = super::parse_cli_args(["a".to_string()].into_iter());
    assert!(cli.stop_session.is_none());
}

#[test]
fn parse_cli_args_sharp_shortcut_selects_sharp_agent() {
    // `-s` selects the sharp agent and keeps the prompt.
    let cli = super::parse_cli_args(
        [
            "a".to_string(),
            "-s".to_string(),
            "quick question".to_string(),
        ]
        .into_iter(),
    );
    assert_eq!(cli.agent.as_deref(), Some("sharp"));
    assert_eq!(cli.args, vec!["quick question".to_string()]);

    // Long form behaves the same.
    let cli = super::parse_cli_args(["a".to_string(), "--sharp".to_string()].into_iter());
    assert_eq!(cli.agent.as_deref(), Some("sharp"));

    // `-s` selects sharp; the implied low reasoning effort is derived at
    // request time from the live agent, so parsing stores no override (this
    // keeps `/agent` switches and startup fallbacks from going stale).
    let cli = super::parse_cli_args(["a".to_string(), "-s".to_string()].into_iter());
    assert_eq!(cli.agent.as_deref(), Some("sharp"));
    assert!(cli.reasoning_effort_override.is_none());

    // An explicit `--reasoning-effort` always wins over the `-s` default.
    let cli = super::parse_cli_args(
        [
            "a".to_string(),
            "-s".to_string(),
            "--reasoning-effort".to_string(),
            "max".to_string(),
        ]
        .into_iter(),
    );
    assert_eq!(cli.agent.as_deref(), Some("sharp"));
    assert_eq!(
        cli.reasoning_effort_override,
        Some(Some(super::ReasoningEffort::Max))
    );

    // An explicit `--agent` value wins over `-s`.
    let cli = super::parse_cli_args(
        [
            "a".to_string(),
            "-s".to_string(),
            "--agent".to_string(),
            "build".to_string(),
        ]
        .into_iter(),
    );
    assert_eq!(cli.agent.as_deref(), Some("build"));
    // `-s` did not select sharp here, so it must not touch the effort default.
    assert!(cli.reasoning_effort_override.is_none());

    // `--agent sharp` without `-s` selects sharp the same way — still no
    // stored override; the low default is derived at resolve time.
    let cli = super::parse_cli_args(
        ["a".to_string(), "--agent".to_string(), "sharp".to_string()].into_iter(),
    );
    assert_eq!(cli.agent.as_deref(), Some("sharp"));
    assert!(cli.reasoning_effort_override.is_none());

    // Parsing a non-sharp agent leaves the effort override unset.
    let cli = super::parse_cli_args(
        ["a".to_string(), "--agent".to_string(), "build".to_string()].into_iter(),
    );
    assert_eq!(cli.agent.as_deref(), Some("build"));
    assert!(cli.reasoning_effort_override.is_none());

    // `-s` must not steal `-ss` (session).
    let cli = super::parse_cli_args(
        ["a".to_string(), "-ss".to_string(), "my-session".to_string()].into_iter(),
    );
    assert_eq!(cli.session.as_deref(), Some("my-session"));
    assert!(cli.agent.is_none());

    // `-s` also works after a slash command (same bool-flag path as `-bg`).
    let cli = super::parse_cli_args(
        [
            "a".to_string(),
            "/sessions".to_string(),
            "list".to_string(),
            "-s".to_string(),
        ]
        .into_iter(),
    );
    assert_eq!(cli.agent.as_deref(), Some("sharp"));
    assert_eq!(cli.args, vec!["/sessions list".to_string()]);
}

#[test]
fn parse_cli_args_passes_slash_command_flags_through_verbatim() {
    // Unregistered command flags (e.g. `--prefix`) must survive argv parsing;
    // the command dispatcher owns the command grammar.
    let cli = super::parse_cli_args(
        [
            "a".to_string(),
            "/sessions".to_string(),
            "delete".to_string(),
            "prompt-eval-20260924".to_string(),
            "--prefix".to_string(),
        ]
        .into_iter(),
    );
    assert_eq!(
        cli.args,
        vec!["/sessions delete prompt-eval-20260924 --prefix".to_string()]
    );
}

#[test]
fn parse_cli_args_keeps_changes_short_flags_verbatim() {
    // `/changes -s` is `--stat`, not the global `--sharp` alias; `-h` is
    // command help, not global help. Neither may leak into `a`'s own options.
    for flag in ["-s", "-h"] {
        let cli = super::parse_cli_args(
            ["a".to_string(), "/changes".to_string(), flag.to_string()].into_iter(),
        );
        assert_eq!(cli.args, vec![format!("/changes {flag}")]);
        assert!(cli.agent.is_none());
        assert!(cli.reasoning_effort_override.is_none());
    }
    // `/diff` shares the changes grammar.
    let cli =
        super::parse_cli_args(["a".to_string(), "/diff".to_string(), "-s".to_string()].into_iter());
    assert_eq!(cli.args, vec!["/diff -s".to_string()]);
    assert!(cli.agent.is_none());
    // A global flag before the command still applies.
    let cli = super::parse_cli_args(
        [
            "a".to_string(),
            "-s".to_string(),
            "/changes".to_string(),
            "-s".to_string(),
        ]
        .into_iter(),
    );
    assert_eq!(cli.agent.as_deref(), Some("sharp"));
    assert_eq!(cli.args, vec!["/changes -s".to_string()]);
}

#[test]
fn parse_cli_args_keeps_audit_fast_flag_verbatim() {
    // `/audit -f` is fast mode, not the global `--files` alias (which would
    // additionally swallow the following token as a file path).
    let cli = super::parse_cli_args(
        [
            "a".to_string(),
            "/audit".to_string(),
            "-f".to_string(),
            "review this".to_string(),
        ]
        .into_iter(),
    );
    assert_eq!(cli.args, vec!["/audit -f review this".to_string()]);
    assert!(cli.files.is_empty());
}

#[test]
fn parse_cli_args_keeps_flags_before_slash_command() {
    let cli = super::parse_cli_args(
        [
            "a".to_string(),
            "--model".to_string(),
            "gpt-test".to_string(),
            "/sessions".to_string(),
            "list".to_string(),
        ]
        .into_iter(),
    );
    assert_eq!(cli.model.as_deref(), Some("gpt-test"));
    assert_eq!(cli.args, vec!["/sessions list".to_string()]);
}

#[test]
fn subagent_command_model_flag_stays_with_one_shot_command() {
    let global = ["--model", "parent-model"];
    let cli = super::parse_cli_args(["a"].into_iter().chain(global).map(str::to_owned));
    assert_eq!(cli.model.as_deref(), Some("parent-model"));
    assert!(cli.args.is_empty());

    for (args, command) in [
        (
            &["/use", "codex", "--model", "1"][..],
            "/use codex --model 1",
        ),
        (
            &["/subagent", "codex", "--model", "1"],
            "/subagent codex --model 1",
        ),
        (
            &[":subagent", "--model", "worker-model"],
            ":subagent --model worker-model",
        ),
    ] {
        for (options, model) in [(&[][..], None), (&global[..], Some("parent-model"))] {
            let cli = super::parse_cli_args(
                ["a"]
                    .into_iter()
                    .chain(options.iter().copied())
                    .chain(args.iter().copied())
                    .map(str::to_owned),
            );
            assert_eq!(cli.model.as_deref(), model, "{command}");
            assert_eq!(cli.args, [command]);
            assert!(cli.one_shot_prompt_mode());
        }
    }
}

#[test]
fn parse_cli_args_consumes_files_before_slash_command() {
    let file = make_temp_file("before-cmd");
    let cli = super::parse_cli_args(
        [
            "a".to_string(),
            "-f".to_string(),
            file.to_string_lossy().to_string(),
            "/sessions".to_string(),
            "delete".to_string(),
            "x".to_string(),
            "--prefix".to_string(),
        ]
        .into_iter(),
    );
    assert_eq!(cli.files, file.to_string_lossy());
    assert_eq!(cli.args, vec!["/sessions delete x --prefix".to_string()]);
    let _ = fs::remove_file(file);
}

#[test]
fn parse_cli_args_does_not_join_non_command_slash_tokens() {
    // A prompt that merely starts with a `/`-token (a path, not a command)
    // keeps its tokens separate.
    let cli = super::parse_cli_args(
        [
            "a".to_string(),
            "/etc/hosts".to_string(),
            "解释".to_string(),
        ]
        .into_iter(),
    );
    assert_eq!(cli.args, vec!["/etc/hosts".to_string(), "解释".to_string()]);
}

#[test]
fn parse_cli_args_passes_colon_aliases_through() {
    let cli =
        super::parse_cli_args(["a".to_string(), ":bg".to_string(), "now".to_string()].into_iter());
    assert_eq!(cli.args, vec![":bg now".to_string()]);
}

#[test]
fn parse_cli_args_consumes_registered_options_after_slash_command() {
    // Registered `a` options stay consumable after the command token while
    // the command text itself is preserved.
    let cli = super::parse_cli_args(
        [
            "a".to_string(),
            "/sessions".to_string(),
            "delete".to_string(),
            "x".to_string(),
            "--model".to_string(),
            "gpt-test".to_string(),
        ]
        .into_iter(),
    );
    assert_eq!(cli.model.as_deref(), Some("gpt-test"));
    assert_eq!(cli.args, vec!["/sessions delete x".to_string()]);

    // Bool flag after the command.
    let cli = super::parse_cli_args(
        [
            "a".to_string(),
            "/sessions".to_string(),
            "list".to_string(),
            "-bg".to_string(),
        ]
        .into_iter(),
    );
    assert!(cli.background);
    assert_eq!(cli.args, vec!["/sessions list".to_string()]);

    // `--flag=value` form after the command.
    let cli = super::parse_cli_args(
        [
            "a".to_string(),
            "/sessions".to_string(),
            "list".to_string(),
            "--model=gpt-test".to_string(),
        ]
        .into_iter(),
    );
    assert_eq!(cli.model.as_deref(), Some("gpt-test"));
    assert_eq!(cli.args, vec!["/sessions list".to_string()]);
}

#[test]
fn parse_cli_args_splits_known_and_unknown_flags_after_slash_command() {
    // `--prefix` is command grammar and stays verbatim; `--model` is an `a`
    // option and is consumed.
    let cli = super::parse_cli_args(
        [
            "a".to_string(),
            "/sessions".to_string(),
            "delete".to_string(),
            "prompt-eval-20260924".to_string(),
            "--prefix".to_string(),
            "--model".to_string(),
            "gpt-test".to_string(),
        ]
        .into_iter(),
    );
    assert_eq!(cli.model.as_deref(), Some("gpt-test"));
    assert_eq!(
        cli.args,
        vec!["/sessions delete prompt-eval-20260924 --prefix".to_string()]
    );
}

#[test]
fn parse_cli_args_treats_option_value_as_value_not_command() {
    // `--model`'s value looks like a command: terminalw pairs the value with
    // the option, so `/sessions` is the model, not a command start.
    let cli = super::parse_cli_args(
        [
            "a".to_string(),
            "--model".to_string(),
            "/sessions".to_string(),
            "list".to_string(),
        ]
        .into_iter(),
    );
    assert_eq!(cli.model.as_deref(), Some("/sessions"));
    assert_eq!(cli.args, vec!["list".to_string()]);
}

#[test]
fn parse_cli_args_consumes_files_after_slash_command() {
    let file1 = make_temp_file("after-cmd-1");
    let file2 = make_temp_file("after-cmd-2");
    let cli = super::parse_cli_args(
        [
            "a".to_string(),
            "/sessions".to_string(),
            "list".to_string(),
            "-f".to_string(),
            file1.to_string_lossy().to_string(),
            file2.to_string_lossy().to_string(),
        ]
        .into_iter(),
    );
    assert_eq!(
        cli.files,
        format!("{},{}", file1.to_string_lossy(), file2.to_string_lossy())
    );
    assert_eq!(cli.args, vec!["/sessions list".to_string()]);
    let _ = fs::remove_file(file1);
    let _ = fs::remove_file(file2);
}

#[test]
fn model_selector_words_use_user_facing_selectors() {
    let selectors = super::model_selector_words();

    assert!(
        selectors.contains("-alibaba") || selectors.contains("-opencode"),
        "expected user-facing model selectors with a platform suffix, got: {selectors}"
    );
    for removed in [" use ", " select ", " switch "] {
        assert!(
            !format!(" {selectors} ").contains(removed),
            "model selector words should not include removed alias `{}`",
            removed.trim()
        );
    }
}

#[test]
fn one_shot_prompt_mode_tracks_positional_prompt_invocations() {
    let prompt = |extra: &[&str]| {
        let mut argv = vec!["a"];
        argv.extend_from_slice(extra);
        argv.into_iter().map(str::to_owned).collect::<Vec<_>>()
    };
    assert!(super::parse_cli_args(prompt(&["explain this"]).into_iter()).one_shot_prompt);
    assert!(!super::parse_cli_args(prompt(&[]).into_iter()).one_shot_prompt);
    assert!(!super::parse_cli_args(prompt(&["-i", "explain this"]).into_iter()).one_shot_prompt);
    // `-ns` without substantive content opens interactive memo search; a query
    // keeps the one-shot retrieval path.
    assert!(!super::parse_cli_args(prompt(&["-ns"]).into_iter()).one_shot_prompt);
    assert!(!super::parse_cli_args(prompt(&["-ns", "  "]).into_iter()).one_shot_prompt);
    assert!(super::parse_cli_args(prompt(&["-ns", "meeting notes"]).into_iter()).one_shot_prompt);
}
