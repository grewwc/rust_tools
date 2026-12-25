// =============================================================================
// /plugin - install and manage component bundles
// =============================================================================

use std::error::Error;
use std::fmt::Write as _;

use crate::ai::plugins;
use crate::ai::types::App;

/// What one `/plugin` subcommand printed, split by sink. The terminal writes
/// both parts straight out; serve returns them over HTTP so the WebUI and
/// serve-chat show the same text the local REPL would.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PluginCommandOutput {
    /// Listings, usage lines, and success messages.
    pub stdout: String,
    /// Failure messages, each already prefixed with `[plugin]`.
    pub stderr: String,
}

impl PluginCommandOutput {
    /// True when the subcommand reported a failure.
    pub fn failed(&self) -> bool {
        !self.stderr.is_empty()
    }
}

/// Append one line to a captured sink. Writing into a `String` cannot fail.
macro_rules! line {
    ($sink:expr) => {
        $sink.push('\n')
    };
    ($sink:expr, $($arg:tt)*) => {{
        let _ = writeln!($sink, $($arg)*);
    }};
}

/// Handles `/plugin ...`. Returns `false` when the input is not a plugin
/// command, so the normal dispatcher can continue.
pub fn try_handle_plugin_command(input: &str) -> Result<bool, Box<dyn Error>> {
    let Some(arguments) = plugin_arguments(input) else {
        return Ok(false);
    };
    let output = plugin_command_output(arguments);
    print!("{}", output.stdout);
    eprint!("{}", output.stderr);
    Ok(true)
}

/// Runs one `/plugin` subcommand (the text after the command word) against the
/// plugin store and returns what the terminal prints, without writing anywhere.
/// `arguments` is the remainder of the command line; an empty string lists.
pub fn plugin_command_output(arguments: &str) -> PluginCommandOutput {
    let mut out = String::new();
    let mut err = String::new();
    let mut words = arguments.split_whitespace();
    match words.next().unwrap_or("list") {
        "list" | "" => write_list(&mut out),
        "install" => {
            let Some(source) = words.next() else {
                line!(
                    out,
                    "Usage: /plugin install <path-or-git-url> [plugin-name]"
                );
                return PluginCommandOutput {
                    stdout: out,
                    stderr: err,
                };
            };
            let requested = words.next();
            match plugins::install(source, requested) {
                Ok(message) => line!(out, "{message}"),
                Err(error) => line!(err, "[plugin] {error}"),
            }
        }
        "remove" | "uninstall" => match words.next() {
            Some(name) => match plugins::remove(name) {
                Ok(message) => line!(out, "{message}"),
                Err(error) => line!(err, "[plugin] {error}"),
            },
            None => line!(out, "Usage: /plugin remove <name>"),
        },
        "enable" => match words.next() {
            Some(name) => match plugins::set_enabled(name, true) {
                Ok(message) => line!(out, "{message}"),
                Err(error) => line!(err, "[plugin] {error}"),
            },
            None => line!(out, "Usage: /plugin enable <name>"),
        },
        "disable" => match words.next() {
            Some(name) => match plugins::set_enabled(name, false) {
                Ok(message) => line!(out, "{message}"),
                Err(error) => line!(err, "[plugin] {error}"),
            },
            None => line!(out, "Usage: /plugin disable <name>"),
        },
        "info" => match words.next() {
            Some(name) => write_info(name, &mut out),
            None => line!(out, "Usage: /plugin info <name>"),
        },
        "update" => match words.next() {
            Some("all") => {
                let results = plugins::update_all();
                if results.is_empty() {
                    line!(out, "No plugins installed.");
                }
                for (_, result) in results {
                    match result {
                        Ok(message) => line!(out, "{message}"),
                        Err(error) => line!(err, "[plugin] {error}"),
                    }
                }
            }
            Some(name) => match plugins::update(name) {
                Ok(message) => line!(out, "{message}"),
                Err(error) => line!(err, "[plugin] {error}"),
            },
            None => line!(out, "Usage: /plugin update <all|name>"),
        },
        "commands" => write_commands(&mut out),
        "help" => write_help(&mut out),
        other => {
            line!(
                out,
                "Unknown plugin subcommand: `{other}`. Run /plugin help."
            );
        }
    }
    PluginCommandOutput {
        stdout: out,
        stderr: err,
    }
}

/// Dispatches `/<plugin>:<command> [args]` by rendering the command body into
/// the turn's forced question. Management commands such as `/plugin list` are
/// handled by `try_handle_plugin_command` before this runs.
pub fn try_handle_plugin_invocation(app: &mut App, input: &str) -> bool {
    let Some((command, arguments)) = resolve_plugin_invocation(input) else {
        return false;
    };
    app.forced_question = Some(crate::ai::types::ForcedQuestion::user(
        command.render(arguments),
    ));
    true
}

pub(super) fn resolve_plugin_invocation(input: &str) -> Option<(plugins::PluginCommand, &str)> {
    let trimmed = input.trim();
    let rest = trimmed
        .strip_prefix('/')
        .or_else(|| trimmed.strip_prefix(':'))?;
    let (name, arguments) = match rest.find(char::is_whitespace) {
        Some(index) => (&rest[..index], rest[index..].trim()),
        None => (rest, ""),
    };
    if !name.contains(':') {
        return None;
    }
    Some((plugins::find_command(name)?, arguments))
}

/// Arguments after the command word, for `/plugin` (either prefix). `None`
/// when the first word is anything else, so a look-alike such as `/pluginx`,
/// `/plugins`, or a plugin command `/plugin-name:cmd` stays with the other
/// handlers. Serve validates `POST /plugins` bodies with the same parser, so
/// both clients accept exactly the lines the REPL does.
pub(crate) fn plugin_arguments(input: &str) -> Option<&str> {
    let trimmed = input.trim();
    let rest = trimmed
        .strip_prefix('/')
        .or_else(|| trimmed.strip_prefix(':'))?;
    let (word, rest) = match rest.find(char::is_whitespace) {
        Some(index) => (&rest[..index], &rest[index..]),
        None => (rest, ""),
    };
    (word == "plugin").then_some(rest.trim())
}

fn write_list(out: &mut String) {
    let installed = plugins::installed_plugins();
    if installed.is_empty() {
        line!(
            out,
            "No plugins installed. Use /plugin install <path-or-git-url> (plugins live in {}).",
            plugins::plugins_dir().display()
        );
        return;
    }
    for plugin in installed {
        line!(
            out,
            "{} {} [{}]",
            plugin.name,
            plugin.version,
            if plugin.enabled {
                "enabled"
            } else {
                "disabled"
            }
        );
        if !plugin.description.is_empty() {
            line!(out, "  {}", plugin.description);
        }
        line!(out, "  {}", plugin.component_summary());
    }
}

fn write_info(name: &str, out: &mut String) {
    match plugins::installed_plugins()
        .into_iter()
        .find(|plugin| plugin.name == name)
    {
        Some(plugin) => {
            line!(out, "name: {}", plugin.name);
            line!(out, "version: {}", plugin.version);
            line!(out, "root: {}", plugin.root.display());
            line!(out, "enabled: {}", plugin.enabled);
            if !plugin.description.is_empty() {
                line!(out, "description: {}", plugin.description);
            }
            line!(out, "components: {}", plugin.component_summary());
        }
        None => line!(out, "Plugin `{name}` is not installed."),
    }
}

fn write_commands(out: &mut String) {
    let commands = plugins::plugin_commands();
    if commands.is_empty() {
        line!(out, "No plugin commands available.");
        return;
    }
    for command in commands {
        let invocation = command.invocation();
        if command.description.is_empty() {
            line!(out, "/{invocation}");
        } else {
            line!(out, "/{invocation} - {}", command.description);
        }
    }
}

fn write_help(out: &mut String) {
    line!(out, "Plugin commands:");
    line!(
        out,
        "  /plugin list                       list installed plugins"
    );
    line!(
        out,
        "  /plugin install <source> [name]     install from a directory, git URL, or marketplace"
    );
    line!(
        out,
        "  /plugin remove <name>               remove an installed plugin"
    );
    line!(
        out,
        "  /plugin enable|disable <name>       toggle plugin loading"
    );
    line!(
        out,
        "  /plugin info <name>                 show plugin details"
    );
    line!(
        out,
        "  /plugin update <all|name>           update installed plugins from their source"
    );
    line!(
        out,
        "  /plugin commands                    list plugin-provided commands"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plugin_arguments_accepts_the_command_word() {
        for command in ["/plugin", ":plugin"] {
            assert_eq!(plugin_arguments(command), Some(""), "{command}");
            assert_eq!(
                plugin_arguments(&format!("{command} list")),
                Some("list"),
                "{command} list"
            );
            assert_eq!(
                plugin_arguments(&format!("{command}\tenable  demo \n")),
                Some("enable  demo"),
                "{command} keeps the argument bytes after the word"
            );
            assert_eq!(
                plugin_arguments(&format!("  {command}  info demo")),
                Some("info demo"),
                "leading and trailing whitespace is not part of the arguments"
            );
        }
    }

    #[test]
    fn plugin_arguments_rejects_look_alike_words() {
        for input in [
            "/plug",
            "/pluginx list",
            "/plugins",
            "/plugins list",
            "/plugins-extra",
            "/plugin-name:cmd",
            "plugin list",
            ":plugins",
            ":plugins/",
            "",
            "/tmp/plugin",
        ] {
            assert_eq!(plugin_arguments(input), None, "{input:?}");
        }
    }

    #[test]
    fn plugin_command_reaches_the_handler_without_touching_plugin_state() {
        // `help` and an unknown subcommand only print, so the test never
        // installs, removes, or toggles anything on the host.
        assert!(try_handle_plugin_command("/plugin help").unwrap());
        assert!(try_handle_plugin_command(":plugin nope").unwrap());
        assert!(!try_handle_plugin_command("/plugins help").unwrap());
        assert!(!try_handle_plugin_command(":plugins nope").unwrap());
        assert!(!try_handle_plugin_command("/plug").unwrap());
        assert!(!try_handle_plugin_command("/pluginx list").unwrap());
    }

    #[test]
    fn captured_output_splits_success_and_failure_by_sink() {
        // Read-only and rejected-name subcommands never touch the host store.
        let help = plugin_command_output("help");
        assert!(!help.failed());
        assert!(help.stderr.is_empty());
        assert!(help.stdout.starts_with("Plugin commands:\n"));
        assert!(help.stdout.contains("  /plugin list "));
        assert!(help.stdout.ends_with('\n'), "every line keeps its newline");

        let unknown = plugin_command_output("nope");
        assert_eq!(
            unknown.stdout,
            "Unknown plugin subcommand: `nope`. Run /plugin help.\n"
        );
        assert!(!unknown.failed());

        let usage = plugin_command_output("remove");
        assert_eq!(usage.stdout, "Usage: /plugin remove <name>\n");
        assert!(usage.stderr.is_empty());

        // A name that fails validation is rejected before any filesystem
        // access, so the failure lands on stderr and nothing is removed.
        let rejected = plugin_command_output("remove ../escape");
        assert!(rejected.failed());
        assert!(rejected.stdout.is_empty());
        assert!(rejected.stderr.contains("invalid plugin name"));

        let missing = plugin_command_output("info not-installed-plugin");
        assert_eq!(
            missing.stdout,
            "Plugin `not-installed-plugin` is not installed.\n"
        );
        assert!(!missing.failed());
    }
}
