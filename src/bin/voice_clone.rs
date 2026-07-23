// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Clone a voice from reference audio and generate speech.
//!
//! Voice cloning uses ICL (in-context learning) mode: the reference audio is
//! encoded to codec tokens and, together with its transcript, conditions the
//! generation. The reference transcript is therefore required.
//!
//! Usage:
//!   voice_clone <model_path> <ref_audio> <text> <language> <ref_text> [--output out.wav]
//!
//! Example:
//!   voice_clone models/Qwen3-TTS-12Hz-0.6B-Base ref.wav \
//!     "Hello world, this is a voice cloning test." english \
//!     "This is the transcript of the reference audio."

use clap::Parser;
use qwen3_tts_rs::api::chunking::chunk_text;
use qwen3_tts_rs::api::types::KNOWN_LANGUAGES;
use qwen3_tts_rs::audio::write_wav_file;
use qwen3_tts_rs::audio_encoder::AudioEncoder;
use qwen3_tts_rs::inference::TTSInference;
use qwen3_tts_rs::speaker_encoder::SpeakerEncoder;
use qwen3_tts_rs::tensor::Device;
use std::path::Path;

#[derive(Parser, Debug)]
#[command(
    name = "voice_clone",
    about = "Clone a voice from reference audio using Qwen3 TTS (ICL mode)"
)]
struct Args {
    /// Path to the model directory
    model_path: String,

    /// Path to the reference audio WAV file
    ref_audio: String,

    /// Text to synthesize in the cloned voice
    text: String,

    /// Language: english, chinese, japanese, korean, auto
    language: String,

    /// Transcript of the reference audio (required for ICL voice cloning)
    ref_text: String,

    /// Output WAV file path
    #[arg(short, long, default_value = "output_voice_clone.wav")]
    output: String,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    if !KNOWN_LANGUAGES.contains(&args.language.to_lowercase().as_str()) {
        anyhow::bail!(
            "Unsupported language '{}'. Supported: english, chinese, japanese, korean, auto",
            args.language
        );
    }

    println!("=== Qwen3 TTS Voice Clone (ICL mode) ===");
    println!();

    // Initialize MLX backend with GPU (Metal) when using the mlx feature
    #[cfg(feature = "mlx")]
    {
        qwen3_tts_rs::backend::mlx::stream::init_mlx(true);
        println!("MLX backend initialized (Metal GPU)");
    }

    // Step 1: Load model
    println!("Loading model from: {}", args.model_path);
    let device = Device::Cpu;
    let inference = TTSInference::new(Path::new(&args.model_path), device)?;

    // Step 2: Load speaker encoder from the same weights
    println!();
    println!("Loading speaker encoder...");
    let se_config = inference.config().speaker_encoder_config.clone();
    let speaker_encoder = SpeakerEncoder::load(inference.weights(), &se_config, device)?;

    // Step 3: Load reference audio
    println!();
    println!("Loading reference audio: {}", args.ref_audio);
    let (ref_samples, ref_sr) = qwen3_tts_rs::audio::load_wav_file(&args.ref_audio)?;
    println!(
        "  {} samples at {} Hz ({:.2}s)",
        ref_samples.len(),
        ref_sr,
        ref_samples.len() as f64 / ref_sr as f64
    );

    // Resample to 24kHz if needed
    let ref_samples = if ref_sr != se_config.sample_rate {
        println!(
            "  Resampling from {} Hz to {} Hz...",
            ref_sr, se_config.sample_rate
        );
        qwen3_tts_rs::audio::resample(&ref_samples, ref_sr, se_config.sample_rate)?
    } else {
        ref_samples
    };

    // Step 4: Extract speaker embedding
    println!("Extracting speaker embedding...");
    let speaker_embedding = speaker_encoder.extract_embedding(&ref_samples)?;
    println!("  Speaker embedding shape: {:?}", speaker_embedding.size());

    // Step 5: Encode reference audio to codec tokens
    println!();
    println!("Encoding reference audio to codec tokens...");
    let speech_tokenizer_path = Path::new(&args.model_path)
        .join("speech_tokenizer")
        .join("model.safetensors");
    let audio_encoder = AudioEncoder::load(&speech_tokenizer_path, device)?;
    let ref_codes = audio_encoder.encode(&ref_samples)?;
    println!("  Encoded {} codec frames", ref_codes.len());

    // Step 6: Generate speech
    println!();
    println!("Generating speech...");
    println!("  Text: \"{}\"", args.text);
    println!("  Language: {}", args.language);
    println!("  Reference text: \"{}\"", args.ref_text);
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

        let (waveform, sr) = inference.generate_with_icl(
            chunk,
            &args.ref_text,
            &ref_codes,
            &speaker_embedding,
            &args.language,
            0.9,
            50,
            2048,
        )?;

        sample_rate = sr;
        all_waveform.extend_from_slice(&waveform);
    }

    // Write output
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
