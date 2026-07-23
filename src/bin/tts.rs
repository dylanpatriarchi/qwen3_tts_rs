// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Generate speech from text using Qwen3 TTS.
//!
//! Usage:
//!   tts <model_path> [text] [speaker] [language] [instruction] [--output out.wav]
//!
//! Example (basic):
//!   tts ./models/Qwen3-TTS-12Hz-0.6B-CustomVoice "Hello, world!" Vivian english
//!
//! Example (with instruction control, requires 1.7B model):
//!   tts ./models/Qwen3-TTS-12Hz-1.7B-CustomVoice "This is urgent news!" Vivian english "Speak in an urgent and excited voice"

use clap::Parser;
use qwen3_tts_rs::api::chunking::chunk_text;
use qwen3_tts_rs::api::types::{KNOWN_LANGUAGES, KNOWN_SPEAKERS};
use qwen3_tts_rs::audio::write_wav_file;
use qwen3_tts_rs::inference::TTSInference;
use qwen3_tts_rs::tensor::Device;
use std::path::Path;

#[derive(Parser, Debug)]
#[command(name = "tts", about = "Generate speech from text using Qwen3 TTS")]
struct Args {
    /// Path to the model directory
    model_path: String,

    /// Text to synthesize
    #[arg(default_value = "Hello! This is a test of the Qwen3 TTS system.")]
    text: String,

    /// Speaker name (serena, vivian, uncle_fu, ryan, aiden, ono_anna, sohee, eric, dylan)
    #[arg(default_value = "Vivian")]
    speaker: String,

    /// Language: english, chinese, japanese, korean, auto
    #[arg(default_value = "english")]
    language: String,

    /// Voice style instruction, e.g. "Speak in an urgent voice" (requires 1.7B model)
    #[arg(default_value = "")]
    instruction: String,

    /// Output WAV file path
    #[arg(short, long, default_value = "output.wav")]
    output: String,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    if !KNOWN_SPEAKERS.contains(&args.speaker.to_lowercase().as_str()) {
        anyhow::bail!(
            "Unknown speaker '{}'. Supported: {}",
            args.speaker,
            KNOWN_SPEAKERS.join(", ")
        );
    }
    if !KNOWN_LANGUAGES.contains(&args.language.to_lowercase().as_str()) {
        anyhow::bail!(
            "Unsupported language '{}'. Supported: english, chinese, japanese, korean, auto",
            args.language
        );
    }

    println!("=== Qwen3 TTS Rust Demo ===");
    println!();

    // Initialize MLX backend with GPU (Metal) when using the mlx feature
    #[cfg(feature = "mlx")]
    {
        qwen3_tts_rs::backend::mlx::stream::init_mlx(true);
        println!("MLX backend initialized (Metal GPU)");
    }

    println!("Loading model from: {}", args.model_path);

    let inference = TTSInference::new(Path::new(&args.model_path), Device::Cpu)?;

    println!();
    println!("Generating speech...");
    println!("  Text: \"{}\"", args.text);
    println!("  Speaker: {}", args.speaker);
    println!("  Language: {}", args.language);
    if !args.instruction.is_empty() {
        println!("  Instruction: \"{}\"", args.instruction);
    }
    println!();

    let chunks = chunk_text(&args.text, 400);
    let num_chunks = chunks.len();

    let mut all_waveform: Vec<f32> = Vec::new();
    let mut sample_rate = 24000u32;

    for (i, chunk) in chunks.iter().enumerate() {
        if num_chunks > 1 {
            println!("Generating chunk {}/{}...", i + 1, num_chunks);
            println!("  Chunk: \"{}\"", chunk);
        }

        let (waveform, sr) = inference.generate_with_instruct(
            chunk,
            &args.speaker,
            &args.language,
            &args.instruction,
            0.9,  // temperature
            50,   // top_k
            2048, // max_codes
        )?;

        sample_rate = sr;
        all_waveform.extend_from_slice(&waveform);
    }

    println!();
    println!("Writing output to: {}", args.output);

    write_wav_file(&args.output, &all_waveform, sample_rate)?;

    println!(
        "Done! Generated {} samples at {} Hz",
        all_waveform.len(),
        sample_rate
    );
    println!(
        "Duration: {:.2} seconds",
        all_waveform.len() as f64 / sample_rate as f64
    );

    Ok(())
}
