// Copyright 2026 Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Request/response types for the OpenAI-compatible TTS API.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};

/// Maximum input text length in characters.
pub const MAX_INPUT_LENGTH: usize = 4096;

/// Maximum length of the `instructions` field in characters.
pub const MAX_INSTRUCTIONS_LENGTH: usize = 1024;

/// Maximum length of the `audio_sample_text` reference transcript in characters.
pub const MAX_REF_TEXT_LENGTH: usize = MAX_INPUT_LENGTH;

/// Maximum length of the base64-encoded `audio_sample` field in bytes.
pub const MAX_AUDIO_SAMPLE_B64_LENGTH: usize = 16 * 1024 * 1024;

/// Maximum duration of the reference audio in seconds.
pub const MAX_REF_AUDIO_SECONDS: usize = 120;

/// Qwen3 speaker names accepted by the `voice` field (after OpenAI-name mapping).
pub const KNOWN_SPEAKERS: [&str; 9] = [
    "serena", "vivian", "uncle_fu", "ryan", "aiden", "ono_anna", "sohee", "eric", "dylan",
];

/// Languages accepted by the `language` field.
pub const KNOWN_LANGUAGES: [&str; 10] = [
    "auto", "en", "english", "zh", "chinese", "mandarin", "ja", "japanese", "ko", "korean",
];

/// OpenAI-compatible speech synthesis request.
#[derive(Debug, Deserialize)]
pub struct SpeechRequest {
    /// Text to synthesize (max 4096 characters).
    pub input: String,

    /// Voice name. Accepts OpenAI voice names (alloy, echo, fable, onyx, nova, shimmer)
    /// or Qwen3 speaker names directly (serena, vivian, ryan, etc.).
    #[serde(default = "default_voice")]
    pub voice: String,

    /// Model name (accepted for compatibility, ignored).
    #[serde(default)]
    pub model: Option<String>,

    /// Output audio format: "wav" (default) or "pcm".
    #[serde(default = "default_response_format")]
    pub response_format: String,

    /// Speed multiplier (0.25 to 4.0, default 1.0).
    #[serde(default = "default_speed")]
    pub speed: f32,

    /// Enable SSE streaming (default false). Requires response_format "pcm".
    #[serde(default)]
    pub stream: bool,

    /// Language (default: "english"). Supports: english, chinese, japanese, korean, auto.
    #[serde(default)]
    pub language: Option<String>,

    /// Voice instruction for controlling speech style (e.g. "Speak in an urgent voice").
    #[serde(default)]
    pub instructions: Option<String>,

    /// Base64-encoded reference audio for voice cloning (ICL mode).
    /// Must be accompanied by `audio_sample_text` with the reference transcript.
    #[serde(default)]
    pub audio_sample: Option<String>,

    /// Transcript of the reference audio (required for voice cloning).
    /// Voice cloning uses ICL (in-context learning) mode, which conditions generation
    /// on both the reference audio codec tokens and this text transcript.
    #[serde(default)]
    pub audio_sample_text: Option<String>,
}

fn default_voice() -> String {
    "alloy".to_string()
}

fn default_response_format() -> String {
    "wav".to_string()
}

fn default_speed() -> f32 {
    1.0
}

/// Map OpenAI voice names to Qwen3 speaker names.
/// If the voice is already a Qwen3 speaker name, pass it through.
pub fn map_voice(voice: &str) -> &str {
    match voice.to_lowercase().as_str() {
        "alloy" => "serena",
        "echo" => "ryan",
        "fable" => "vivian",
        "onyx" => "eric",
        "nova" => "ono_anna",
        "shimmer" => "sohee",
        // Pass through Qwen3 native speaker names
        _ => voice,
    }
}

/// SSE event for streaming audio.
///
/// Matches OpenAI's `speech.audio.delta` event shape, which carries the
/// base64 chunk in an `audio` field.
#[derive(Debug, Serialize)]
pub struct SseAudioDelta {
    /// Event type: "speech.audio.delta"
    #[serde(rename = "type")]
    pub event_type: &'static str,
    /// Base64-encoded PCM audio data.
    pub audio: String,
}

/// SSE event signaling end of audio stream.
#[derive(Debug, Serialize)]
pub struct SseAudioDone {
    /// Event type: "speech.audio.done"
    #[serde(rename = "type")]
    pub event_type: &'static str,
}

/// SSE error event.
#[derive(Debug, Serialize)]
pub struct SseError {
    /// Event type: "error"
    #[serde(rename = "type")]
    pub event_type: &'static str,
    /// Error message.
    pub error: String,
}

/// Health check response.
#[derive(Serialize)]
pub struct HealthResponse {
    /// Status string.
    pub status: &'static str,
}

/// Model info for the /v1/models endpoint.
#[derive(Serialize)]
pub struct ModelInfo {
    /// Model identifier.
    pub id: &'static str,
    /// Object type.
    pub object: &'static str,
    /// Model owner.
    pub owned_by: &'static str,
}

/// Models list response.
#[derive(Serialize)]
pub struct ModelsResponse {
    /// Object type.
    pub object: &'static str,
    /// List of models.
    pub data: Vec<ModelInfo>,
}

/// API error type with OpenAI-compatible error response format.
#[derive(Debug)]
pub struct ApiError {
    /// HTTP status code.
    pub status: StatusCode,
    /// Error message.
    pub message: String,
}

impl ApiError {
    /// Create a 400 Bad Request error.
    pub fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: msg.into(),
        }
    }

    /// Create a 500 Internal Server Error.
    pub fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: msg.into(),
        }
    }

    /// Create a 503 Service Unavailable error (server at capacity).
    pub fn unavailable(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: msg.into(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let error_type = if self.status.is_server_error() {
            tracing::error!(status = %self.status, "API request failed: {}", self.message);
            "server_error"
        } else {
            "invalid_request_error"
        };
        let body = serde_json::json!({
            "error": {
                "message": self.message,
                "type": error_type,
                "code": null
            }
        });
        let mut response = (self.status, axum::Json(body)).into_response();
        if self.status == StatusCode::SERVICE_UNAVAILABLE {
            response.headers_mut().insert(
                axum::http::header::RETRY_AFTER,
                axum::http::HeaderValue::from_static("30"),
            );
        }
        response
    }
}

impl From<crate::error::Qwen3TTSError> for ApiError {
    fn from(e: crate::error::Qwen3TTSError) -> Self {
        ApiError::internal(e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_map_voice_openai_names() {
        assert_eq!(map_voice("alloy"), "serena");
        assert_eq!(map_voice("Echo"), "ryan");
        assert_eq!(map_voice("SHIMMER"), "sohee");
    }

    #[test]
    fn test_map_voice_passthrough() {
        assert_eq!(map_voice("vivian"), "vivian");
        assert_eq!(map_voice("Vivian"), "Vivian");
        assert_eq!(map_voice("uncle_fu"), "uncle_fu");
    }

    #[test]
    fn test_known_speakers_cover_openai_mappings() {
        for openai in ["alloy", "echo", "fable", "onyx", "nova", "shimmer"] {
            assert!(KNOWN_SPEAKERS.contains(&map_voice(openai)));
        }
    }

    #[test]
    fn test_api_error_constructors() {
        assert_eq!(ApiError::bad_request("x").status, StatusCode::BAD_REQUEST);
        assert_eq!(
            ApiError::internal("x").status,
            StatusCode::INTERNAL_SERVER_ERROR
        );
    }
}
