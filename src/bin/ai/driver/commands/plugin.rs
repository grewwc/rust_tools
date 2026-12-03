// =============================================================================
// /plugin - install and manage component bundles
// =============================================================================

use std::error::Error;

use crate::ai::plugins;
use crate::ai::types::App;

/// Handles `/plugin ...` and its `/plugins` alias. Returns `false` when the
/// input is not a plugin command, so the normal dispatcher can continue.
pub fn try_handle_plugin_command(input: &str) -> Result<bool, Box<dyn Error>> {
    let Some(arguments) = plugin_arguments(input) else {
        return Ok(false);
    };

    let mut words = arguments.split_whitespace();
    match words.next().unwrap_or("list") {
        "list" | "" => print_list(),
        "install" => {
            let Some(source) = words.next() else {
                println!("Usage: /plugin install <path-or-git-url> [plugin-name]");
                return Ok(true);
            };
            let requested = words.next();
            match plugins::install(source, requested) {
                Ok(message) => println!("{message}"),
                Err(error) => eprintln!("[plugin] {error}"),
            }
        }
        "remove" | "uninstall" => match words.next() {
            Some(name) => match plugins::remove(name) {
                Ok(message) => println!("{message}"),
                Err(error) => eprintln!("[plugin] {error}"),
            },
            None => println!("Usage: /plugin remove <name>"),
        },
        "enable" => match words.next() {
            Some(name) => match plugins::set_enabled(name, true) {
                Ok(message) => println!("{message}"),
                Err(error) => eprintln!("[plugin] {error}"),
            },
            None => println!("Usage: /plugin enable <name>"),
        },
        "disable" => match words.next() {
            Some(name) => match plugins::set_enabled(name, false) {
                Ok(message) => println!("{message}"),
                Err(error) => eprintln!("[plugin] {error}"),
            },
            None => println!("Usage: /plugin disable <name>"),
        },
        "info" => match words.next() {
            Some(name) => print_info(name),
            None => println!("Usage: /plugin info <name>"),
        },
        "commands" => print_commands(),
        "help" => print_help(),
        other => {
            println!("Unknown plugin subcommand: `{other}`. Run /plugin help.");
        }
    }
    Ok(true)
}

/// Dispatches `/<plugin>:<command> [args]` by rendering the command body into
/// the turn's forced question. Management commands such as `/plugin list` are
/// handled by `try_handle_plugin_command` before this runs.
pub fn try_handle_plugin_invocation(app: &mut App, input: &str) -> bool {
    let trimmed = input.trim();
    let Some(rest) = trimmed
        .strip_prefix('/')
        .or_else(|| trimmed.strip_prefix(':'))
    else {
        return false;
    };
    let (name, arguments) = match rest.find(char::is_whitespace) {
        Some(index) => (&rest[..index], rest[index..].trim()),
        None => (rest, ""),
    };
    if !name.contains(':') {
        return false;
    }
    let Some(command) = plugins::find_command(name) else {
        return false;
    };
    app.forced_question = Some(command.render(arguments));
    true
}

/// Arguments after the command word, for `/plugin` and the `/plugins` alias
/// (either prefix). `None` when the first word is anything else, so a
/// look-alike such as `/pluginx` or a plugin command `/plugin-name:cmd` stays
/// with the other handlers.
fn plugin_arguments(input: &str) -> Option<&str> {
    let trimmed = input.trim();
    let rest = trimmed
        .strip_prefix('/')
        .or_else(|| trimmed.strip_prefix(':'))?;
    let (word, rest) = match rest.find(char::is_whitespace) {
        Some(index) => (&rest[..index], &rest[index..]),
        None => (rest, ""),
    };
    matches!(word, "plugin" | "plugins").then_some(rest.trim())
}

fn print_list() {
    let installed = plugins::installed_plugins();
    if installed.is_empty() {
        println!(
            "No plugins installed. Use /plugin install <path-or-git-url> (plugins live in {}).",
            plugins::plugins_dir().display()
        );
        return;
    }
    for plugin in installed {
        println!(
            "{} {} [{}]",
            plugin.name,
            plugin.version,
            if plugin.enabled { "enabled" } else { "disabled" }
        );
        if !plugin.description.is_empty() {
            println!("  {}", plugin.description);
        }
        println!("  {}", plugin.component_summary());
    }
}

fn print_info(name: &str) {
    match plugins::installed_plugins()
        .into_iter()
        .find(|plugin| plugin.name == name)
    {
        Some(plugin) => {
            println!("name: {}", plugin.name);
            println!("version: {}", plugin.version);
            println!("root: {}", plugin.root.display());
            println!("enabled: {}", plugin.enabled);
            if !plugin.description.is_empty() {
                println!("description: {}", plugin.description);
            }
            println!("components: {}", plugin.component_summary());
        }
        None => println!("Plugin `{name}` is not installed."),
    }
}

fn print_commands() {
    let commands = plugins::plugin_commands();
    if commands.is_empty() {
        println!("No plugin commands available.");
        return;
    }
    for command in commands {
        let invocation = command.invocation();
        if command.description.is_empty() {
            println!("/{invocation}");
        } else {
            println!("/{invocation} - {}", command.description);
        }
    }
}

fn print_help() {
    println!("Plugin commands:");
    println!("  /plugin list                       list installed plugins");
    println!("  /plugin install <source> [name]     install from a directory, git URL, or marketplace");
    println!("  /plugin remove <name>               remove an installed plugin");
    println!("  /plugin enable|disable <name>       toggle plugin loading");
    println!("  /plugin info <name>                 show plugin details");
    println!("  /plugin commands                    list plugin-provided commands");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plugin_arguments_accepts_the_plugins_alias() {
        for word in ["plugin", "plugins"] {
            for prefix in ["/", ":"] {
                let command = format!("{prefix}{word}");
                assert_eq!(plugin_arguments(&command), Some(""), "{command}");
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
    }

    #[test]
    fn plugin_arguments_rejects_look_alike_words() {
        for input in [
            "/plug",
            "/pluginx list",
            "/plugins-extra",
            "/plugin-name:cmd",
            "plugin list",
            ":plugins/",
            "",
            "/tmp/plugin",
        ] {
            assert_eq!(plugin_arguments(input), None, "{input:?}");
        }
    }

    #[test]
    fn plugins_alias_reaches_the_handler_without_touching_plugin_state() {
        // `help` and an unknown subcommand only print, so the test never
        // installs, removes, or toggles anything on the host.
        assert!(try_handle_plugin_command("/plugins help").unwrap());
        assert!(try_handle_plugin_command(":plugins nope").unwrap());
        assert!(!try_handle_plugin_command("/plug").unwrap());
        assert!(!try_handle_plugin_command("/pluginx list").unwrap());
    }
}