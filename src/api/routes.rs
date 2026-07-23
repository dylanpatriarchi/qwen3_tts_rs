// Copyright 2026 Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Route handlers for the OpenAI-compatible TTS API.

use crate::api::chunking::{chunk_text, chunk_text_streaming, FIRST_CHUNK_MAX, REST_CHUNK_MAX};
use crate::api::encode::encode_audio;
use crate::api::types::*;
use crate::audio::{load_wav_bytes, resample};
use crate::audio_encoder::AudioEncoder;
use crate::inference::TTSInference;
use crate::speaker_encoder::SpeakerEncoder;
use crate::tensor::Tensor;

use axum::extract::State;
use axum::http::header;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine};
use std::convert::Infallible;
use std::sync::{Arc, Mutex, MutexGuard};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// Shared application state containing loaded models.
pub struct Models {
    /// Main TTS inference engine.
    pub inference: TTSInference,
    /// Speaker encoder for voice cloning (optional, loaded from Base models).
    pub speaker_encoder: Option<SpeakerEncoder>,
    /// Audio encoder for ICL voice cloning (optional, requires speech_tokenizer).
    pub audio_encoder: Option<AudioEncoder>,
}

/// Thread-safe shared application state.
#[derive(Clone)]
pub struct AppState {
    /// Loaded models behind an exclusive lock (generation is serialized).
    pub models: Arc<Mutex<Models>>,
    /// Admission queue bounding in-flight speech requests; when exhausted,
    /// new requests are rejected with 503 instead of queueing indefinitely.
    pub queue: Arc<Semaphore>,
}

impl AppState {
    /// Build application state with a bounded admission queue.
    pub fn new(models: Models, max_pending: usize) -> Self {
        Self {
            models: Arc::new(Mutex::new(models)),
            queue: Arc::new(Semaphore::new(max_pending)),
        }
    }
}

/// Lock the models mutex, recovering from poisoning.
///
/// Generation panics inside `spawn_blocking` poison the mutex; the `Models`
/// struct itself is never left in a partially-mutated state (inference takes
/// `&self`), so recovering the guard is safe. Without this, a single panic
/// would permanently turn every subsequent request into a 500.
fn lock_models(state: &AppState) -> MutexGuard<'_, Models> {
    match state.models.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            tracing::warn!("Models mutex poisoned by an earlier panic; recovering");
            poisoned.into_inner()
        }
    }
}

/// GET /health
pub async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

/// GET /v1/models
pub async fn list_models() -> Json<ModelsResponse> {
    Json(ModelsResponse {
        object: "list",
        data: vec![ModelInfo {
            id: "qwen3-tts",
            object: "model",
            owned_by: "qwen",
        }],
    })
}

/// POST /v1/audio/speech — dispatch to full or streaming handler.
pub async fn speech(
    State(state): State<AppState>,
    Json(req): Json<SpeechRequest>,
) -> Result<Response, ApiError> {
    let format = validate_speech_request(&req)?;

    // Admission control: generation serializes on the model lock, so cap how
    // many requests may wait for it instead of queueing behind the mutex for
    // up to the full request timeout.
    let permit = state.queue.clone().try_acquire_owned().map_err(|_| {
        ApiError::unavailable("Server is at capacity processing other requests; retry later")
    })?;

    if req.stream {
        speech_stream(state, req, permit).await
    } else {
        speech_full(state, req, &format, permit).await
    }
}

/// Validate a speech request, returning the normalized response format.
fn validate_speech_request(req: &SpeechRequest) -> Result<String, ApiError> {
    if req.input.is_empty() {
        return Err(ApiError::bad_request("Input text is empty"));
    }
    if req.input.len() > MAX_INPUT_LENGTH {
        return Err(ApiError::bad_request(format!(
            "Input text exceeds maximum length of {} characters",
            MAX_INPUT_LENGTH
        )));
    }
    if req.speed < 0.25 || req.speed > 4.0 {
        return Err(ApiError::bad_request("Speed must be between 0.25 and 4.0"));
    }

    // Voice cloning requests bypass the preset-speaker check; otherwise the
    // mapped voice must be one of the known Qwen3 speakers.
    if req.audio_sample.is_none() {
        let mapped = map_voice(&req.voice).to_lowercase();
        if !KNOWN_SPEAKERS.contains(&mapped.as_str()) {
            return Err(ApiError::bad_request(format!(
                "Unknown voice '{}'. Supported: OpenAI names (alloy, echo, fable, onyx, nova, shimmer) or Qwen3 speakers ({})",
                req.voice,
                KNOWN_SPEAKERS.join(", ")
            )));
        }
    }

    if let Some(language) = &req.language {
        if !KNOWN_LANGUAGES.contains(&language.to_lowercase().as_str()) {
            return Err(ApiError::bad_request(format!(
                "Unsupported language '{}'. Supported: english, chinese, japanese, korean, auto",
                language
            )));
        }
    }

    if let Some(instructions) = &req.instructions {
        if instructions.len() > MAX_INSTRUCTIONS_LENGTH {
            return Err(ApiError::bad_request(format!(
                "Instructions exceed maximum length of {} characters",
                MAX_INSTRUCTIONS_LENGTH
            )));
        }
    }

    if let Some(ref_text) = &req.audio_sample_text {
        if ref_text.len() > MAX_REF_TEXT_LENGTH {
            return Err(ApiError::bad_request(format!(
                "audio_sample_text exceeds maximum length of {} characters",
                MAX_REF_TEXT_LENGTH
            )));
        }
    }

    if let Some(audio_b64) = &req.audio_sample {
        if audio_b64.len() > MAX_AUDIO_SAMPLE_B64_LENGTH {
            return Err(ApiError::bad_request(format!(
                "audio_sample exceeds maximum encoded size of {} bytes",
                MAX_AUDIO_SAMPLE_B64_LENGTH
            )));
        }
    }

    let format = req.response_format.to_lowercase();
    let supported_formats = ["wav", "pcm", "mp3", "flac", "ogg", "opus"];
    if !supported_formats.contains(&format.as_str()) {
        return Err(ApiError::bad_request(format!(
            "Unsupported response_format '{}'. Supported: wav, pcm, mp3, flac, ogg, opus",
            format
        )));
    }

    if req.stream && format != "pcm" {
        return Err(ApiError::bad_request(
            "Streaming requires response_format \"pcm\"",
        ));
    }

    Ok(format)
}

/// Non-streaming speech generation — returns complete audio.
async fn speech_full(
    state: AppState,
    req: SpeechRequest,
    format: &str,
    _permit: OwnedSemaphorePermit,
) -> Result<Response, ApiError> {
    let format = format.to_string();
    let speed = req.speed;

    let (waveform, sample_rate) = tokio::task::spawn_blocking(move || generate_audio(&state, &req))
        .await
        .map_err(|e| ApiError::internal(format!("Task join error: {}", e)))??;

    // Apply speed adjustment
    let waveform = apply_speed(&waveform, speed);

    let (encoded, content_type) = encode_audio(&waveform, sample_rate, &format)
        .map_err(|e| ApiError::internal(format!("Audio encoding error: {}", e)))?;

    Ok(([(header::CONTENT_TYPE, content_type)], encoded).into_response())
}

/// Streaming speech generation — returns SSE with base64 PCM chunks.
async fn speech_stream(
    state: AppState,
    req: SpeechRequest,
    permit: OwnedSemaphorePermit,
) -> Result<Response, ApiError> {
    let chunks = chunk_text_streaming(&req.input, FIRST_CHUNK_MAX, REST_CHUNK_MAX);
    if chunks.is_empty() {
        return Err(ApiError::bad_request("Input text produced no chunks"));
    }

    let voice = map_voice(&req.voice).to_string();
    let language = req
        .language
        .clone()
        .unwrap_or_else(|| "english".to_string());
    let instructions = req.instructions.clone().unwrap_or_default();
    let speed = req.speed;

    // Pre-process voice cloning data if provided. This runs a full encoder
    // forward pass, so it must not block the async runtime.
    let clone_data: Option<Arc<CloneData>> = if req.audio_sample.is_some() {
        let state = state.clone();
        let data = tokio::task::spawn_blocking(move || prepare_clone_data(&state, &req))
            .await
            .map_err(|e| ApiError::internal(format!("Task join error: {}", e)))??;
        Some(Arc::new(data))
    } else {
        None
    };

    let stream = async_stream::stream! {
        // Hold the admission permit until the stream is fully generated.
        let _permit = permit;
        for chunk in chunks {
            let state = state.clone();
            let voice = voice.clone();
            let language = language.clone();
            let instructions = instructions.clone();
            let clone_data = clone_data.clone();

            let result = tokio::task::spawn_blocking(move || {
                generate_chunk_audio(
                    &state,
                    &chunk,
                    &voice,
                    &language,
                    &instructions,
                    speed,
                    clone_data.as_deref(),
                )
            })
            .await;

            match result {
                Ok(Ok(pcm_bytes)) => {
                    let b64 = BASE64_STANDARD.encode(&pcm_bytes);
                    let delta = SseAudioDelta {
                        event_type: "speech.audio.delta",
                        audio: b64,
                    };
                    let data = serde_json::to_string(&delta).unwrap_or_default();
                    yield Ok::<_, Infallible>(Event::default().data(data));
                }
                Ok(Err(e)) => {
                    tracing::error!("Streaming chunk generation failed: {}", e.message);
                    let err_event = SseError {
                        event_type: "error",
                        error: e.message,
                    };
                    let data = serde_json::to_string(&err_event).unwrap_or_default();
                    yield Ok(Event::default().data(data));
                }
                Err(e) => {
                    tracing::error!("Streaming task join error: {}", e);
                    let err_event = SseError {
                        event_type: "error",
                        error: format!("Task join error: {}", e),
                    };
                    let data = serde_json::to_string(&err_event).unwrap_or_default();
                    yield Ok(Event::default().data(data));
                }
            }
        }

        // Final "done" event
        let done = SseAudioDone {
            event_type: "speech.audio.done",
        };
        let data = serde_json::to_string(&done).unwrap_or_default();
        yield Ok(Event::default().data(data));
    };

    Ok(Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response())
}

/// Voice cloning data prepared from the request (always ICL mode).
///
/// Stores the speaker embedding as `Vec<f32>` instead of `Tensor` so that
/// `CloneData` is `Send + Sync` (required for `tokio::task::spawn_blocking`
/// with the tch backend whose raw tensor pointers are not thread-safe).
struct CloneData {
    speaker_embedding_data: Vec<f32>,
    ref_codes: Vec<Vec<i64>>,
    ref_text: String,
}

/// Prepare voice cloning data using ICL mode.
///
/// All voice cloning goes through ICL (in-context learning) which uses the audio encoder
/// to extract codec tokens from the reference audio. The speaker encoder is used for the
/// x-vector embedding when available; otherwise a zero embedding is used.
fn prepare_clone_data(state: &AppState, req: &SpeechRequest) -> Result<CloneData, ApiError> {
    let models = lock_models(state);
    prepare_clone_data_locked(&models, req)
}

/// Prepare voice cloning data with the model lock already held.
fn prepare_clone_data_locked(models: &Models, req: &SpeechRequest) -> Result<CloneData, ApiError> {
    let audio_encoder = models.audio_encoder.as_ref().ok_or_else(|| {
        ApiError::bad_request("Voice cloning requires an audio encoder (speech_tokenizer)")
    })?;

    let ref_text = req.audio_sample_text.as_ref().ok_or_else(|| {
        ApiError::bad_request(
            "Voice cloning requires audio_sample_text (transcript of the reference audio)",
        )
    })?;

    // Decode base64 audio
    let audio_b64 = req.audio_sample.as_ref().ok_or_else(|| {
        ApiError::bad_request(
            "Voice cloning requires audio_sample (base64-encoded reference audio)",
        )
    })?;
    let audio_bytes = BASE64_STANDARD
        .decode(audio_b64)
        .map_err(|e| ApiError::bad_request(format!("Invalid base64 audio_sample: {}", e)))?;

    // Load WAV and resample to 24kHz
    let (samples, sr) = load_wav_bytes(&audio_bytes)
        .map_err(|e| ApiError::bad_request(format!("Failed to decode audio_sample WAV: {}", e)))?;

    let se_sr = models.inference.config().speaker_encoder_config.sample_rate;
    let samples = if sr != se_sr {
        resample(&samples, sr, se_sr)
            .map_err(|e| ApiError::internal(format!("Resampling error: {}", e)))?
    } else {
        samples
    };

    if samples.is_empty() {
        return Err(ApiError::bad_request("Reference audio contains no samples"));
    }
    if samples.len() > MAX_REF_AUDIO_SECONDS * se_sr as usize {
        return Err(ApiError::bad_request(format!(
            "Reference audio exceeds maximum duration of {} seconds",
            MAX_REF_AUDIO_SECONDS
        )));
    }

    // Extract speaker embedding if speaker encoder is available, otherwise use zeros
    let speaker_embedding_data = if let Some(speaker_encoder) = &models.speaker_encoder {
        let emb = speaker_encoder.extract_embedding(&samples).map_err(|e| {
            ApiError::internal(format!("Speaker embedding extraction failed: {}", e))
        })?;
        emb.to_vec_f32()
    } else {
        let enc_dim = models.inference.config().speaker_encoder_config.enc_dim;
        vec![0.0f32; enc_dim]
    };

    // Encode reference audio to codec tokens
    let ref_codes = audio_encoder
        .encode(&samples)
        .map_err(|e| ApiError::internal(format!("Audio encoding failed: {}", e)))?;

    Ok(CloneData {
        speaker_embedding_data,
        ref_codes,
        ref_text: ref_text.clone(),
    })
}

/// Generate audio for text with automatic chunking (non-streaming path).
fn generate_audio(state: &AppState, req: &SpeechRequest) -> Result<(Vec<f32>, u32), ApiError> {
    let voice = map_voice(&req.voice);
    let language = req.language.as_deref().unwrap_or("english");
    let instructions = req.instructions.as_deref().unwrap_or("");

    let chunks = chunk_text(&req.input, 400);

    let models = lock_models(state);

    // Pre-process voice cloning data once so the reference audio is decoded
    // and encoded a single time regardless of chunk count.
    let clone_data = if req.audio_sample.is_some() {
        Some(prepare_clone_data_locked(&models, req)?)
    } else {
        None
    };

    let mut all_waveform: Vec<f32> = Vec::new();
    let mut sample_rate = 24000u32;

    for chunk in &chunks {
        let (waveform, sr) = if let Some(cd) = &clone_data {
            let speaker_embedding = Tensor::from_slice_f32(&cd.speaker_embedding_data);
            models
                .inference
                .generate_with_icl(
                    chunk,
                    &cd.ref_text,
                    &cd.ref_codes,
                    &speaker_embedding,
                    language,
                    0.9,
                    50,
                    2048,
                )
                .map_err(ApiError::from)?
        } else if !instructions.is_empty() {
            models
                .inference
                .generate_with_instruct(chunk, voice, language, instructions, 0.9, 50, 2048)
                .map_err(ApiError::from)?
        } else {
            models
                .inference
                .generate_with_params(chunk, voice, language, 0.9, 50, 2048)
                .map_err(ApiError::from)?
        };

        sample_rate = sr;
        all_waveform.extend_from_slice(&waveform);
    }

    Ok((all_waveform, sample_rate))
}

/// Generate audio for a single chunk in the streaming path.
fn generate_chunk_audio(
    state: &AppState,
    text: &str,
    voice: &str,
    language: &str,
    instructions: &str,
    speed: f32,
    clone_data: Option<&CloneData>,
) -> Result<Vec<u8>, ApiError> {
    let models = lock_models(state);

    let (waveform, _sample_rate) = if let Some(cd) = clone_data {
        // Voice cloning streaming (always ICL)
        let speaker_embedding = Tensor::from_slice_f32(&cd.speaker_embedding_data);
        models
            .inference
            .generate_with_icl(
                text,
                &cd.ref_text,
                &cd.ref_codes,
                &speaker_embedding,
                language,
                0.9,
                50,
                2048,
            )
            .map_err(ApiError::from)?
    } else if !instructions.is_empty() {
        models
            .inference
            .generate_with_instruct(text, voice, language, instructions, 0.9, 50, 2048)
            .map_err(ApiError::from)?
    } else {
        models
            .inference
            .generate_with_params(text, voice, language, 0.9, 50, 2048)
            .map_err(ApiError::from)?
    };

    let waveform = apply_speed(&waveform, speed);
    Ok(samples_to_pcm_bytes(&waveform))
}

/// Convert f32 audio samples to 16-bit signed LE PCM bytes.
fn samples_to_pcm_bytes(samples: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let scaled = (clamped * 32767.0) as i16;
        bytes.extend_from_slice(&scaled.to_le_bytes());
    }
    bytes
}

/// Apply speed adjustment via linear-interpolation resampling.
/// speed > 1.0 = faster (fewer samples), speed < 1.0 = slower (more samples).
///
/// Note: unlike OpenAI's `speed` parameter (which time-stretches while
/// preserving pitch), resampling shifts pitch proportionally — faster
/// playback sounds higher, slower sounds lower.
fn apply_speed(samples: &[f32], speed: f32) -> Vec<f32> {
    if (speed - 1.0).abs() < 0.01 || samples.is_empty() {
        return samples.to_vec();
    }

    let new_len = (samples.len() as f64 / speed as f64) as usize;
    let mut output = Vec::with_capacity(new_len);

    for i in 0..new_len {
        let src_pos = i as f64 * speed as f64;
        let idx = src_pos as usize;
        let frac = (src_pos - idx as f64) as f32;

        if idx + 1 < samples.len() {
            output.push(samples[idx] * (1.0 - frac) + samples[idx + 1] * frac);
        } else if idx < samples.len() {
            output.push(samples[idx]);
        }
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;

    fn base_request() -> SpeechRequest {
        SpeechRequest {
            input: "Hello world".to_string(),
            voice: "alloy".to_string(),
            model: None,
            response_format: "wav".to_string(),
            speed: 1.0,
            stream: false,
            language: None,
            instructions: None,
            audio_sample: None,
            audio_sample_text: None,
        }
    }

    #[test]
    fn test_validate_ok_normalizes_format() {
        let mut req = base_request();
        req.response_format = "OPUS".to_string();
        assert_eq!(validate_speech_request(&req).unwrap(), "opus");
    }

    #[test]
    fn test_validate_rejects_empty_and_oversized_input() {
        let mut req = base_request();
        req.input = String::new();
        assert!(validate_speech_request(&req).is_err());

        req.input = "x".repeat(MAX_INPUT_LENGTH + 1);
        assert!(validate_speech_request(&req).is_err());
    }

    #[test]
    fn test_validate_rejects_speed_out_of_range() {
        for speed in [0.1, 4.5] {
            let mut req = base_request();
            req.speed = speed;
            let err = validate_speech_request(&req).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }
    }

    #[test]
    fn test_validate_rejects_unknown_voice() {
        let mut req = base_request();
        req.voice = "not_a_speaker".to_string();
        assert!(validate_speech_request(&req).is_err());
    }

    #[test]
    fn test_validate_clone_request_bypasses_voice_check() {
        let mut req = base_request();
        req.voice = "anything".to_string();
        req.audio_sample = Some("AAAA".to_string());
        req.audio_sample_text = Some("reference".to_string());
        assert!(validate_speech_request(&req).is_ok());
    }

    #[test]
    fn test_validate_language() {
        let mut req = base_request();
        req.language = Some("Chinese".to_string());
        assert!(validate_speech_request(&req).is_ok());

        req.language = Some("klingon".to_string());
        assert!(validate_speech_request(&req).is_err());
    }

    #[test]
    fn test_validate_field_length_limits() {
        let mut req = base_request();
        req.instructions = Some("x".repeat(MAX_INSTRUCTIONS_LENGTH + 1));
        assert!(validate_speech_request(&req).is_err());

        let mut req = base_request();
        req.audio_sample_text = Some("x".repeat(MAX_REF_TEXT_LENGTH + 1));
        assert!(validate_speech_request(&req).is_err());

        let mut req = base_request();
        req.audio_sample = Some("x".repeat(MAX_AUDIO_SAMPLE_B64_LENGTH + 1));
        assert!(validate_speech_request(&req).is_err());
    }

    #[test]
    fn test_validate_format_and_streaming() {
        let mut req = base_request();
        req.response_format = "aac".to_string();
        assert!(validate_speech_request(&req).is_err());

        let mut req = base_request();
        req.stream = true;
        req.response_format = "wav".to_string();
        assert!(validate_speech_request(&req).is_err());

        req.response_format = "pcm".to_string();
        assert!(validate_speech_request(&req).is_ok());
    }

    #[test]
    fn test_apply_speed_changes_length() {
        let samples: Vec<f32> = (0..1000).map(|i| (i as f32 / 1000.0).sin()).collect();

        let faster = apply_speed(&samples, 2.0);
        assert!((faster.len() as i64 - 500).abs() <= 2);

        let slower = apply_speed(&samples, 0.5);
        assert!((slower.len() as i64 - 2000).abs() <= 2);
    }

    #[test]
    fn test_apply_speed_identity_and_empty() {
        let samples = vec![0.1, 0.2, 0.3];
        assert_eq!(apply_speed(&samples, 1.0), samples);
        assert!(apply_speed(&[], 2.0).is_empty());
    }

    #[test]
    fn test_samples_to_pcm_bytes_layout_and_clamping() {
        let bytes = samples_to_pcm_bytes(&[0.0, 1.0, -1.0, 2.0]);
        assert_eq!(bytes.len(), 8);
        let values: Vec<i16> = bytes
            .chunks(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(values, vec![0, 32767, -32767, 32767]);
    }
}
