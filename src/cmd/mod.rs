//! # Command execution utilities
//!
//! This module provides system command execution with timeout control, working-directory settings, and more.
//!
//! ## Overview
//!
//! - [`run_cmd`] - runs a command and returns its output
//! - [`run_cmd_output`] - runs a command and returns the full `Output` object
//! - [`run_cmd_output_with_timeout`] - command execution with timeout control
//! - [`RunCmdOptions`] - command execution options
//!
//! ## Usage examples
//!
//! ### Basic command execution
//!
//! ```rust,no_run
//! use rust_tools::cmd::run_cmd;
//!
//! let output = run_cmd("echo Hello, World!").expect("命令执行失败");
//! println!("输出：{}", output);
//! ```
//!
//! ### Execution with a working directory
//!
//! ```rust,no_run
//! use rust_tools::cmd::{run_cmd_output, RunCmdOptions};
//!
//! let opts = RunCmdOptions {
//!     cwd: Some("/tmp"),
//!     input: None,
//! };
//! let output = run_cmd_output("pwd", opts).expect("命令执行失败");
//! println!("当前目录：{}", String::from_utf8_lossy(&output.stdout));
//! ```
//!
//! ### Execution with timeout control
//!
//! ```rust,no_run
//! use rust_tools::cmd::run_cmd_output_with_timeout;
//! use std::time::Duration;
//!
//! let output = run_cmd_output_with_timeout(
//!     "sleep 10",
//!     Default::default(),
//!     Duration::from_secs(2),
//! );
//!
//! match output {
//!     Ok(_) => println!("命令完成"),
//!     Err(e) if e.kind() == std::io::ErrorKind::TimedOut => {
//!         println!("命令超时")
//!     }
//!     Err(e) => println!("其他错误：{}", e),
//! }
//! ```
//!
//! ## Features
//!
//! - **Automatic shell detection**: decides whether to use a shell based on the command content
//! - **Timeout control**: supports setting a timeout for command execution
//! - **Working directory**: can specify the working directory for command execution
//! - **User path expansion**: automatically expands `~` to the user's home directory
//!
//! ## Security notes
//!
//! - Avoid executing commands that contain raw user input
//! - For complex commands, consider parameterized execution
//! - Be aware of command injection risks

pub mod run;

// Re-export commonly used types and functions
pub use run::{RunCmdOptions, run_cmd, run_cmd_output, run_cmd_output_with_timeout};
