use std::io::{self, Write};
use anyhow::Result;
use clap::Parser;
mod model;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: String,
}

fn main() -> Result<()> {
    let args = Args::parse();

println!("Forge-Chat | Offline AI Chatbot");
println!("-------------------------------------------");

let args: Vec<String> = std::env::args().collect();
    let model_path = args.get(2).map(|s| s.as_str()).unwrap_or("models/qwen2.5-3b-instruct-q4_k_m.gguf");
    let tokenizer_path = "tokenizer.json";

    // ✅ Fix: use ChatModel::load_model()
    let mut chat = model::ChatModel::load_model(model_path, tokenizer_path)?;
    println!("✅ Model loaded successfully!\n");

    loop {
        print!("> ");
        io::stdout().flush().unwrap();

        let mut prompt = String::new();
        io::stdin().read_line(&mut prompt).unwrap();
        let prompt = prompt.trim();

        if prompt.eq_ignore_ascii_case("exit") || prompt.eq_ignore_ascii_case("quit") {
            break;
        }

        // ✅ Fix: use chat variable
        print!("🤖 Thinking...");
        std::io::stdout().flush().unwrap();
        let reply = chat.generate(prompt, 64)?;
        println!("\r🤖 {}", reply);
    }

    Ok(())
}
