use clap::Parser;
use sidepull::server::{ServerArgs, run_server};

#[derive(Parser)]
#[command(
    name = env!("CARGO_BIN_NAME"),
    version,
    about = "Sidepull local decision server"
)]
struct Cli {
    #[command(flatten)]
    server: ServerArgs,
}

#[forbid(unsafe_code)]
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    run_server(cli.server).await
}
