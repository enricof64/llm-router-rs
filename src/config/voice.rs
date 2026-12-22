//! Validation of the audio-pipeline settings (kept apart from `validate.rs` to keep that file small).
use super::*;

fn header_ok(n: &str, k: &str, v: &str, what: &str, e: &mut Vec<String>) {
    if http::HeaderName::from_bytes(k.as_bytes()).is_err() {
        e.push(format!("{what} {n}: response_headers has an invalid header name {k:?}"));
    }
    if http::HeaderValue::from_str(v).is_err() {
        e.push(format!("{what} {n}: response_headers value of {k} is not a valid header value"));
    }
}

impl Config {
    pub(super) fn validate_voice(&self, e: &mut Vec<String>) {
        for (n, m) in &self.models {
            for (k, v) in &m.response_headers {
                header_ok(n, k, v, "model", e);
            }
            let bad = |v: f64| !v.is_finite() || v < 0.0;
            if bad(m.request_timeout_base_s) || bad(m.request_timeout_per_audio_s) || bad(m.fallback_max_audio_s) {
                e.push(format!("model {n}: timeouts and fallback_max_audio_s must be finite and not negative"));
            }
            if m.api == ModelApi::FormTts {
                match &m.form_tts {
                    None => e.push(format!("model {n}: api = \"form_tts\" needs a [models.{n}.form_tts] table")),
                    Some(f) => {
                        if !f.path.starts_with('/') {
                            e.push(format!("model {n}: form_tts.path must start with /"));
                        }
                        if let Some(d) = &f.default_voice {
                            if !f.voices.contains_key(d) {
                                e.push(format!("model {n}: form_tts.default_voice {d} is not a key of form_tts.voices"));
                            }
                        }
                        let needs_base = f.voices.values().any(|v| !v.starts_with("http://") && !v.starts_with("https://"));
                        if needs_base && self.server.public_base_url.is_none() {
                            e.push(format!("model {n}: form_tts.voices names local files but server.public_base_url is not set"));
                        }
                        if let Some(c) = &f.content_type {
                            if http::HeaderValue::from_str(c).is_err() {
                                e.push(format!("model {n}: form_tts.content_type is not a valid header value"));
                            }
                        }
                    }
                }
            } else if m.form_tts.is_some() {
                e.push(format!("model {n}: form_tts is set but api is not \"form_tts\""));
            }
            if let Some(w) = &m.warmup {
                if !w.path.starts_with('/') {
                    e.push(format!("model {n}: warmup.path must start with /"));
                }
                if http::Method::from_bytes(w.method.as_bytes()).is_err() {
                    e.push(format!("model {n}: warmup.method {:?} is not an HTTP method", w.method));
                }
            }
        }
        for (a, al) in &self.aliases {
            let io = match al {
                Alias::Active { io, .. } | Alias::Affinity { io, .. } | Alias::Pinned { io, .. } | Alias::Spillover { io, .. } => io,
            };
            for (k, v) in &io.response_headers {
                header_ok(a, k, v, "alias", e);
            }
            if io.overrides.contains_key("model") || io.appends.contains_key("model") {
                e.push(format!("alias {a}: `model` cannot be overridden or appended to"));
            }
        }
    }
}
