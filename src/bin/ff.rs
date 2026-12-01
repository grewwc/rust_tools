#![allow(dead_code)]
#[path = "ff/cli.rs"]
mod cli;
#[path = "ff/exclude.rs"]
mod exclude;
#[path = "ff/output.rs"]
mod output;
#[path = "ff/search.rs"]
mod search;

fn main() {
    let opts = match cli::parse_from_env() {
        Ok(Some(opts)) => opts,
        Ok(None) => return,
        Err(e) => {
            eprintln!("ff: {e} (see -h)");
            std::process::exit(2);
        }
    };

    let Ok(rt) = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(rust_tools::commonw::half_parallelism())
        .enable_io()
        .enable_time()
        .build()
    else {
        return;
    };

    let found = rt.block_on(search::run_async(&opts));
    if found > 1 && opts.verbose {
        let summary = format!("{found} matches found");
        println!("{}", "-".repeat(summary.len()));
        println!("{} matches found", found.min(opts.num_print));
    }
}
