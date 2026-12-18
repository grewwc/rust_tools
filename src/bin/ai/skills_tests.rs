use super::*;
use rust_tools::cw::SkipSet;
use std::io::Write;

fn write_zip_package(path: &Path, entries: &[(&str, &str)]) {
    let file = fs::File::create(path).unwrap();
    let mut zip = zip::ZipWriter::new(file);
    let options =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (name, content) in entries {
        zip.start_file(name, options).unwrap();
        zip.write_all(content.as_bytes()).unwrap();
    }
    zip.finish().unwrap();
}

fn write_test_skill_package(dir: &Path, name: &str, description: &str) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(
        dir.join("SKILL.md"),
        format!("---\nname: {name}\ndescription: {description}\n---\n\nbody\n"),
    )
    .unwrap();
}

fn restore_env(key: &str, value: Option<String>) {
    match value {
        Some(value) => unsafe {
            std::env::set_var(key, value);
        },
        None => unsafe {
            std::env::remove_var(key);
        },
    }
}

#[test]
fn seed_skills_dir_creates_dir_but_does_not_copy_builtins() {
    let dir = std::env::temp_dir().join(format!("rust-tools-skills-{}", uuid::Uuid::new_v4()));
    ensure_seeded_skills_dir(&dir).unwrap();
    let skills = load_skills_from_dir(&dir);
    assert_eq!(skills.len(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn all_builtin_skills_parse_with_valid_front_matter() {
    // Every entry in BUILTIN_SKILLS must parse through the same front-matter
    // parser the load path uses; a manifest that fails to parse is silently
    // skipped at load time (load_all_skills uses `if let Ok`), so a parse
    // failure here would ship a skill that never activates.
    for (filename, content) in BUILTIN_SKILLS {
        let skill = parse_skill_front_matter(content)
            .unwrap_or_else(|e| panic!("builtin skill {filename} failed to parse: {e}"));
        assert!(
            !skill.prompt.trim().is_empty(),
            "builtin skill {filename} has an empty body"
        );
        assert_eq!(
            skill.name,
            filename.trim_end_matches(".skill"),
            "builtin skill {filename} name must match its file stem"
        );
    }
}

#[test]
fn builtin_skill_manifests_are_memoized_and_match_a_fresh_parse() {
    // The memo is a process-wide static: repeated calls share one allocation.
    assert!(std::ptr::eq(
        builtin_skill_manifests(),
        builtin_skill_manifests()
    ));
    let memoized = builtin_skill_manifests();
    assert_eq!(memoized.len(), BUILTIN_SKILLS.len());
    for (filename, content) in BUILTIN_SKILLS {
        let mut fresh = parse_skill_front_matter(content)
            .unwrap_or_else(|e| panic!("builtin skill {filename} failed to parse: {e}"));
        fresh.source_path = Some(format!("builtin:{filename}"));
        let cached = memoized
            .iter()
            .find(|skill| skill.source_path == fresh.source_path)
            .unwrap_or_else(|| panic!("builtin {filename} missing from the memo"));
        // `source_path` is `#[serde(skip)]`, so compare it separately from the
        // serialized remainder, which covers every other field.
        assert_eq!(
            serde_json::to_string(cached).unwrap(),
            serde_json::to_string(&fresh).unwrap(),
            "builtin {filename} drifted from a fresh parse"
        );
        assert_eq!(cached.source_path, fresh.source_path);
    }
}

#[test]
fn load_all_skills_loads_user_skill_without_builtins() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let home = std::env::temp_dir()
        .join(format!("rust-tools-home-{}", uuid::Uuid::new_v4()))
        .display()
        .to_string();
    let old_home = std::env::var("HOME").ok();
    unsafe {
        std::env::set_var("HOME", &home);
    }

    let dir = skills_dir();
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("custom.skill"),
        r#"---
name: custom-skill
description: custom
priority: 1
---

custom"#,
    )
    .unwrap();

    let skills = load_all_skills();
    let mut names = SkipSet::new(8);
    for s in &skills {
        names.insert(s.name.clone());
    }
    let custom = "custom-skill".to_string();
    let debugger = "debugger".to_string();
    let code_review = "code-review".to_string();
    let refactor = "refactor".to_string();
    assert!(names.contains(&custom));
    assert!(!names.contains(&debugger));
    assert!(!names.contains(&code_review));
    assert!(!names.contains(&refactor));

    match old_home {
        Some(v) => unsafe {
            std::env::set_var("HOME", v);
        },
        None => unsafe {
            std::env::remove_var("HOME");
        },
    }
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn load_all_skills_loads_plugin_skill_and_resolves_placeholders() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let home = std::env::temp_dir()
        .join(format!("rust-tools-plugin-home-{}", uuid::Uuid::new_v4()))
        .display()
        .to_string();
    let old_home = std::env::var("HOME").ok();
    unsafe {
        std::env::set_var("HOME", &home);
    }

    let plugin_root = crate::ai::plugins::plugins_dir().join("demo");
    let skill_root = plugin_root.join("skills/demo");
    std::fs::create_dir_all(&skill_root).unwrap();
    std::fs::write(
        skill_root.join("SKILL.md"),
        r#"---
name: demo
description: >-
  Folded description
  across two lines.
---

Run ${CLAUDE_SKILL_DIR}/scripts/am.mjs from ${CLAUDE_PLUGIN_ROOT}.
"#,
    )
    .unwrap();

    let skills = load_all_skills();
    let demo = skills
        .iter()
        .find(|skill| skill.name == "demo")
        .expect("plugin skill should be loaded");
    assert_eq!(demo.description, "Folded description across two lines.");
    let prompt = demo.build_system_prompt();
    assert!(prompt.contains(&format!("{}/scripts/am.mjs", skill_root.display())));
    assert!(!prompt.contains("${CLAUDE_SKILL_DIR}"));
    assert!(!prompt.contains("${CLAUDE_PLUGIN_ROOT}"));
    assert!(
        demo.source_path
            .as_deref()
            .is_some_and(|source| source.starts_with("plugin:demo:"))
    );

    match old_home {
        Some(value) => unsafe {
            std::env::set_var("HOME", value);
        },
        None => unsafe {
            std::env::remove_var("HOME");
        },
    }
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn load_all_skills_loads_skills_from_every_plugin_skills_dir() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let home = std::env::temp_dir()
        .join(format!("rust-tools-plugin-home-{}", uuid::Uuid::new_v4()))
        .display()
        .to_string();
    let old_home = std::env::var("HOME").ok();
    unsafe {
        std::env::set_var("HOME", &home);
    }

    let plugin_root = crate::ai::plugins::plugins_dir().join("multi");
    for (dir, name) in [("alpha", "multi-alpha"), ("beta", "multi-beta")] {
        let skill_root = plugin_root.join(dir).join(name);
        std::fs::create_dir_all(&skill_root).unwrap();
        std::fs::write(
            skill_root.join("SKILL.md"),
            format!("---\nname: {name}\ndescription: {name}\n---\n"),
        )
        .unwrap();
    }
    std::fs::write(
        plugin_root.join("plugin.json"),
        r#"{"name":"multi","skills":["./alpha","./beta"]}"#,
    )
    .unwrap();

    let skills = load_all_skills();
    for name in ["multi-alpha", "multi-beta"] {
        let skill = skills
            .iter()
            .find(|skill| skill.name == name)
            .unwrap_or_else(|| panic!("plugin skill {name} should be loaded"));
        assert!(
            skill
                .source_path
                .as_deref()
                .is_some_and(|source| source.starts_with("plugin:multi:"))
        );
    }

    match old_home {
        Some(value) => unsafe {
            std::env::set_var("HOME", value);
        },
        None => unsafe {
            std::env::remove_var("HOME");
        },
    }
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn test_simple_format_parsing() {
    let content = r#"---
name: test-skill
description: test skill for helping users
tools:
  - read_file
  - write_file
priority: 50
---

test prompt"#;

    let skill = parse_skill_front_matter(content).unwrap();
    assert_eq!(skill.name, "test-skill");
    assert_eq!(skill.description, "test skill for helping users");
    assert_eq!(skill.tools, vec!["read_file", "write_file"]);
    assert_eq!(skill.priority, 50);
}

#[test]
fn parse_skill_front_matter_supports_required_delegation() {
    let content = r#"---
name: team-skill
delegation: required
---

Delegate implementation."#;

    let skill = parse_skill_front_matter(content).unwrap();
    assert_eq!(skill.delegation.as_deref(), Some("required"));
    assert!(delegation_required(
        &["team-skill".to_string()],
        std::slice::from_ref(&skill)
    ));
    assert!(!delegation_required(&["other".to_string()], &[skill]));
}

#[test]
fn parse_skill_front_matter_ignores_legacy_triggers_field() {
    let content = r#"---
name: test-skill
description: test skill for helping users
triggers:
  - exact phrase
  - another trigger
tools:
  - read_file
---

test prompt"#;

    let skill = parse_skill_front_matter(content).unwrap();
    assert_eq!(skill.name, "test-skill");
    assert_eq!(skill.description, "test skill for helping users");
    assert_eq!(skill.tools, vec!["read_file"]);
}

#[test]
fn load_skills_from_dir_supports_package_directory() {
    let dir = std::env::temp_dir().join(format!("rust-tools-skills-{}", uuid::Uuid::new_v4()));
    let package_dir = dir.join("superpower");
    std::fs::create_dir_all(package_dir.join("references")).unwrap();
    std::fs::write(
        package_dir.join("SKILL.md"),
        r#"---
name: superpower
description: packaged skill
---

Read references/guide.md before acting."#,
    )
    .unwrap();
    std::fs::write(package_dir.join("references").join("guide.md"), "resource").unwrap();

    let skills = load_skills_from_dir(&dir);
    let skill = skills.iter().find(|s| s.name == "superpower").unwrap();
    assert_eq!(skill.description, "packaged skill");
    assert_eq!(
        skill.resource_path.as_deref(),
        Some(package_dir.display().to_string().as_str())
    );
    assert!(skill.source_path.as_deref().unwrap().ends_with("SKILL.md"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn load_skills_from_dir_supports_zip_package_with_wrapped_root() {
    let dir = std::env::temp_dir().join(format!("rust-tools-skills-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let zip_path = dir.join("superpower.zip");
    write_zip_package(
        &zip_path,
        &[
            (
                "superpower/SKILL.md",
                r#"---
name: superpower
description: zipped skill
priority: 9
---

Use bundled references."#,
            ),
            ("superpower/references/guide.md", "resource"),
        ],
    );

    let skills = load_skills_from_dir(&dir);
    let skill = skills.iter().find(|s| s.name == "superpower").unwrap();
    let resource_path = PathBuf::from(skill.resource_path.as_deref().unwrap());
    assert_eq!(skill.description, "zipped skill");
    assert_eq!(skill.priority, 9);
    assert!(skill.source_path.as_deref().unwrap().contains(".zip!"));
    assert!(resource_path.join("references").join("guide.md").is_file());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn load_all_skills_discovers_external_installed_skill_packages() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let home = std::env::temp_dir().join(format!("rust-tools-home-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&home).unwrap();
    let old_home = std::env::var("HOME").ok();
    unsafe {
        std::env::set_var("HOME", &home);
    }
    let old_claude_config = std::env::var("CLAUDE_CONFIG_DIR").ok();
    let old_codex_home = std::env::var("CODEX_HOME").ok();
    unsafe {
        std::env::remove_var("CLAUDE_CONFIG_DIR");
        std::env::remove_var("CODEX_HOME");
    }

    let trae_builtin = home.join(".trae-cn/builtin/global/skills/web-dev");
    let trae_user = home.join(".trae-cn/skills/bits-code-guard");
    let trae_extension = home.join(".trae-cn/extensions/pylance/skills/pylance-refactoring");
    let claude_user = home.join(".claude/skills/claude-user");
    let agents_user = home.join(".agents/skills/agents-user");
    let codex_user = home.join(".codex/skills/codex-user");
    for (dir, name, description) in [
        (&trae_builtin, "web-dev", "web skill"),
        (&trae_user, "bits-code-guard", "review skill"),
        (&trae_extension, "pylance-refactoring", "refactoring skill"),
        (&claude_user, "claude-user", "claude skill"),
        (&agents_user, "agents-user", "agents skill"),
        (&codex_user, "codex-user", "codex skill"),
    ] {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(
            dir.join("SKILL.md"),
            format!("---\nname: {name}\ndescription: {description}\n---\n\nbody\n"),
        )
        .unwrap();
    }

    let skills = load_all_skills();
    let names = skills.iter().map(|s| s.name.as_str()).collect::<Vec<_>>();
    assert!(names.contains(&"web-dev"));
    assert!(names.contains(&"bits-code-guard"));
    assert!(names.contains(&"pylance-refactoring"));
    assert!(names.contains(&"claude-user"));
    assert!(names.contains(&"agents-user"));
    assert!(names.contains(&"codex-user"));
    let web_dev = skills.iter().find(|s| s.name == "web-dev").unwrap();
    assert_eq!(
        web_dev.resource_path.as_deref(),
        Some(trae_builtin.display().to_string().as_str())
    );
    assert!(
        web_dev
            .source_path
            .as_deref()
            .unwrap()
            .ends_with("SKILL.md")
    );
    let claude_skill = skills.iter().find(|s| s.name == "claude-user").unwrap();
    assert_eq!(
        claude_skill.resource_path.as_deref(),
        Some(claude_user.display().to_string().as_str())
    );

    restore_env("CLAUDE_CONFIG_DIR", old_claude_config);
    restore_env("CODEX_HOME", old_codex_home);
    match old_home {
        Some(v) => unsafe {
            std::env::set_var("HOME", v);
        },
        None => unsafe {
            std::env::remove_var("HOME");
        },
    }
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn load_all_skills_discovers_claude_and_codex_project_dirs() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let home = std::env::temp_dir().join(format!("rust-tools-home-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&home).unwrap();
    let old_home = std::env::var("HOME").ok();
    unsafe {
        std::env::set_var("HOME", &home);
    }
    let old_claude_config = std::env::var("CLAUDE_CONFIG_DIR").ok();
    let old_codex_home = std::env::var("CODEX_HOME").ok();
    unsafe {
        std::env::remove_var("CLAUDE_CONFIG_DIR");
        std::env::remove_var("CODEX_HOME");
    }

    let project = std::env::temp_dir().join(format!("rust-tools-project-{}", uuid::Uuid::new_v4()));
    let claude_skill = project.join(".claude/skills/project-claude");
    let agents_skill = project.join(".agents/skills/project-agents");
    let codex_skill = project.join(".codex/skills/project-codex");
    write_test_skill_package(&claude_skill, "project-claude", "project claude skill");
    write_test_skill_package(&agents_skill, "project-agents", "project agents skill");
    write_test_skill_package(&codex_skill, "project-codex", "project codex skill");

    let skills = crate::ai::driver::runtime_ctx::SUBAGENT_CWD
        .sync_scope(project.clone(), || load_all_skills());
    let names = skills.iter().map(|s| s.name.as_str()).collect::<Vec<_>>();
    assert!(names.contains(&"project-claude"));
    assert!(names.contains(&"project-agents"));
    assert!(names.contains(&"project-codex"));

    restore_env("CLAUDE_CONFIG_DIR", old_claude_config);
    restore_env("CODEX_HOME", old_codex_home);
    match old_home {
        Some(v) => unsafe {
            std::env::set_var("HOME", v);
        },
        None => unsafe {
            std::env::remove_var("HOME");
        },
    }
    let _ = std::fs::remove_dir_all(&home);
    let _ = std::fs::remove_dir_all(&project);
}

#[test]
fn load_all_skills_honors_claude_config_dir_and_codex_home() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let home = std::env::temp_dir().join(format!("rust-tools-home-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&home).unwrap();
    let old_home = std::env::var("HOME").ok();
    unsafe {
        std::env::set_var("HOME", &home);
    }
    let old_claude_config = std::env::var("CLAUDE_CONFIG_DIR").ok();
    let old_codex_home = std::env::var("CODEX_HOME").ok();

    let claude_config =
        std::env::temp_dir().join(format!("rust-tools-claude-{}", uuid::Uuid::new_v4()));
    let codex_home =
        std::env::temp_dir().join(format!("rust-tools-codex-{}", uuid::Uuid::new_v4()));
    write_test_skill_package(
        &claude_config.join("skills/claude-env-user"),
        "claude-env-user",
        "claude env skill",
    );
    write_test_skill_package(
        &codex_home.join("skills/codex-env-user"),
        "codex-env-user",
        "codex env skill",
    );
    unsafe {
        std::env::set_var("CLAUDE_CONFIG_DIR", &claude_config);
        std::env::set_var("CODEX_HOME", &codex_home);
    }

    let skills = load_all_skills();
    let names = skills.iter().map(|s| s.name.as_str()).collect::<Vec<_>>();
    assert!(names.contains(&"claude-env-user"));
    assert!(names.contains(&"codex-env-user"));

    restore_env("CLAUDE_CONFIG_DIR", old_claude_config);
    restore_env("CODEX_HOME", old_codex_home);
    match old_home {
        Some(v) => unsafe {
            std::env::set_var("HOME", v);
        },
        None => unsafe {
            std::env::remove_var("HOME");
        },
    }
    let _ = std::fs::remove_dir_all(&home);
    let _ = std::fs::remove_dir_all(&claude_config);
    let _ = std::fs::remove_dir_all(&codex_home);
}

#[test]
fn skill_watch_roots_exclude_builtin_skills_and_include_existing_skill_containers() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let home = std::env::temp_dir().join(format!("rust-tools-home-{}", uuid::Uuid::new_v4()));
    let old_home = std::env::var("HOME").ok();
    unsafe {
        std::env::set_var("HOME", &home);
    }
    let old_claude_config = std::env::var("CLAUDE_CONFIG_DIR").ok();
    let old_codex_home = std::env::var("CODEX_HOME").ok();
    unsafe {
        std::env::remove_var("CLAUDE_CONFIG_DIR");
        std::env::remove_var("CODEX_HOME");
    }

    let trae_builtin = home.join(".trae-cn/builtin_skills");
    let trae_user = home.join(".trae-cn/skills");
    let trae_nested = home.join(".trae-cn/builtin/global/skills");
    let trae_extension = home.join(".trae-cn/extensions/pylance/skills");
    let unrelated = home.join(".trae-cn/workspaces/project/cache");
    let claude_user = home.join(".claude/skills");
    let agents_user = home.join(".agents/skills");
    let codex_user = home.join(".codex/skills");
    let project = std::env::temp_dir().join(format!("rust-tools-project-{}", uuid::Uuid::new_v4()));
    let project_claude = project.join(".claude/skills");
    let project_agents = project.join(".agents/skills");
    let project_codex = project.join(".codex/skills");
    let unrelated_project = project.join(".claude/not-skills");
    for dir in [
        &trae_builtin,
        &trae_user,
        &trae_nested,
        &trae_extension,
        &unrelated,
        &claude_user,
        &agents_user,
        &codex_user,
        &project_claude,
        &project_agents,
        &project_codex,
        &unrelated_project,
    ] {
        std::fs::create_dir_all(dir).unwrap();
    }

    let roots = crate::ai::driver::runtime_ctx::SUBAGENT_CWD
        .sync_scope(project.clone(), || {
            skill_watch_roots().into_iter().collect::<BTreeSet<_>>()
        });
    for expected in [
        skills_dir(),
        trae_user,
        trae_nested,
        trae_extension,
        claude_user,
        agents_user,
        codex_user,
        project_claude,
        project_agents,
        project_codex,
    ] {
        assert!(
            roots.contains(&expected),
            "missing root {}",
            expected.display()
        );
    }
    assert!(!roots.contains(&trae_builtin));
    assert!(!roots.contains(&home.join(".trae-cn")));
    assert!(!roots.contains(&unrelated));
    assert!(!roots.contains(&unrelated_project));
    assert!(!roots.contains(&project.join(".claude")));

    restore_env("CLAUDE_CONFIG_DIR", old_claude_config);
    restore_env("CODEX_HOME", old_codex_home);
    match old_home {
        Some(value) => unsafe {
            std::env::set_var("HOME", value);
        },
        None => unsafe {
            std::env::remove_var("HOME");
        },
    }
    let _ = std::fs::remove_dir_all(&home);
    let _ = std::fs::remove_dir_all(&project);
}

#[test]
fn load_skills_from_dir_supports_collection_directory() {
    // Collection-style layout: collection/skills/<pkg>/SKILL.md, no root manifest.
    let dir = std::env::temp_dir().join(format!("rust-tools-skills-{}", uuid::Uuid::new_v4()));
    let collection = dir.join("docs");
    for (pkg, desc) in [("docs-base", "base skill"), ("docs-im", "im skill")] {
        let pkg_dir = collection.join("skills").join(pkg);
        std::fs::create_dir_all(pkg_dir.join("references")).unwrap();
        std::fs::write(
            pkg_dir.join("SKILL.md"),
            format!("---\nname: {pkg}\ndescription: {desc}\n---\n\nbody\n"),
        )
        .unwrap();
        std::fs::write(pkg_dir.join("references").join("guide.md"), "resource").unwrap();
    }

    let skills = load_skills_from_dir(&dir);
    let base = skills.iter().find(|s| s.name == "docs-base").unwrap();
    let im = skills.iter().find(|s| s.name == "docs-im").unwrap();
    assert_eq!(base.description, "base skill");
    assert_eq!(im.description, "im skill");
    assert_eq!(
        base.resource_path.as_deref(),
        Some(
            collection
                .join("skills")
                .join("docs-base")
                .display()
                .to_string()
                .as_str()
        )
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn load_skills_from_dir_single_package_dir_does_not_descend() {
    // A references/*.skill resource inside a single-package directory must not be
    // misdetected as an extra skill.
    let dir = std::env::temp_dir().join(format!("rust-tools-skills-{}", uuid::Uuid::new_v4()));
    let package_dir = dir.join("argos-tools");
    std::fs::create_dir_all(package_dir.join("reference")).unwrap();
    std::fs::write(
        package_dir.join("SKILL.md"),
        "---\nname: argos-tools\ndescription: single package\n---\n\nbody\n",
    )
    .unwrap();
    std::fs::write(
        package_dir.join("reference").join("install.skill"),
        "---\nname: bogus-nested\ndescription: should-not-load\n---\n\nnope\n",
    )
    .unwrap();

    let skills = load_skills_from_dir(&dir);
    assert_eq!(skills.iter().filter(|s| s.name == "argos-tools").count(), 1);
    assert!(skills.iter().all(|s| s.name != "bogus-nested"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn load_skills_from_dir_supports_multi_package_collection_zip() {
    let dir = std::env::temp_dir().join(format!("rust-tools-skills-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let zip_path = dir.join("docs.zip");
    write_zip_package(
        &zip_path,
        &[
            (
                "docs/skills/docs-base/SKILL.md",
                "---\nname: docs-base\ndescription: base skill\n---\n\nbody\n",
            ),
            ("docs/skills/docs-base/references/guide.md", "resource"),
            (
                "docs/skills/docs-im/SKILL.md",
                "---\nname: docs-im\ndescription: im skill\n---\n\nbody\n",
            ),
        ],
    );

    let skills = load_skills_from_dir(&dir);
    let base = skills.iter().find(|s| s.name == "docs-base").unwrap();
    let im = skills.iter().find(|s| s.name == "docs-im").unwrap();
    assert_eq!(base.description, "base skill");
    assert_eq!(im.description, "im skill");
    assert!(base.source_path.as_deref().unwrap().contains(".zip!"));
    let resource_path = PathBuf::from(base.resource_path.as_deref().unwrap());
    assert!(resource_path.join("references").join("guide.md").is_file());
    let _ = std::fs::remove_dir_all(&dir);
}

fn test_external_skill(name: &str, body: &str) -> SkillManifest {
    SkillManifest {
        name: name.to_string(),
        version: default_skill_version(),
        description: format!("{name} description"),
        author: None,
        tools: Vec::new(),
        tool_groups: Vec::new(),
        delegation: None,
        model_invocable: true,
        mcp_servers: Vec::new(),
        disable_builtin_tools: false,
        disable_mcp_tools: false,
        prompt: body.to_string(),
        system_prompt: None,
        priority: 0,
        excludes: Vec::new(),
        parent: None,
        source_path: None,
        resource_path: None,
    }
}

#[test]
fn external_skill_context_renders_only_active_skills() {
    let skills = vec![
        test_external_skill("alpha", "ALPHA_BODY"),
        test_external_skill("beta", "BETA_BODY"),
        test_external_skill("gamma", "GAMMA_BODY"),
    ];
    let rendered =
        render_external_skill_context(&skills, &["beta".to_string(), "gamma".to_string()]).unwrap();
    assert!(rendered.contains("BETA_BODY"));
    assert!(rendered.contains("GAMMA_BODY"));
    assert!(!rendered.contains("ALPHA_BODY"));
    assert!(!rendered.contains("## Skill: alpha"));
}

#[test]
fn external_skill_context_is_none_without_active_skills() {
    let skills = vec![test_external_skill("alpha", "ALPHA_BODY")];
    assert!(render_external_skill_context(&skills, &[]).is_none());
    assert!(render_external_skill_context(&skills, &["missing".to_string()]).is_none());
}

#[test]
fn external_skill_context_skips_parent_only_orchestration_skill() {
    let skills = vec![
        test_external_skill("agent-team", "TEAM_ORCHESTRATION_BODY"),
        test_external_skill("alpha", "ALPHA_BODY"),
    ];
    let rendered =
        render_external_skill_context(&skills, &["agent-team".to_string(), "alpha".to_string()])
            .unwrap();
    assert!(rendered.contains("ALPHA_BODY"));
    assert!(!rendered.contains("TEAM_ORCHESTRATION_BODY"));
    assert!(!rendered.contains("## Skill: agent-team"));
}
