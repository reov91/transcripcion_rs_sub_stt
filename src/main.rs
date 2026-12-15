mod config;
mod model_catalog;
mod pipeline;
mod recluster;
mod salidas;
mod state;
mod web;
mod worker;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "rs_sub_stt", about = "Transcriptor web local en Rust")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Serve,
    Worker { job_id: String },
    Init,
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let code = match cli.command {
        Command::Serve => match web::serve().await {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("error: {e}");
                1
            }
        },
        Command::Worker { job_id } => worker::run(&job_id),
        Command::Init => {
            let root = config::job_root();
            let _ = std::fs::create_dir_all(&root);
            println!(
                "web_root={} jobs={} settings={}",
                config::web_root().display(),
                root.display(),
                config::settings_path().display()
            );
            0
        }
    };
    std::process::exit(code);
}
