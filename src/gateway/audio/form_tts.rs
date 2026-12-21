//! Adapter for non-OpenAI TTS engines (`api = "form_tts"`): an OpenAI `/v1/audio/speech` JSON body becomes the engine's form
//! POST, the engine's audio is streamed back unbuffered. The voice name maps to a reference file that the engine fetches
//! from this router (`GET /assets/{file}`, base URL from `server.public_base_url`).
use crate::config::{FormEncoding, FormTts, Server};
use serde_json::Value;

/// `base_url` without its trailing `/v1` (or `/`): the engine origin that `form_tts.path` and `warmup.path` extend.
pub fn origin(base_url: &str) -> String {
    let b = base_url.trim_end_matches('/');
    b.strip_suffix("/v1").unwrap_or(b).to_string()
}

fn pct(s: &str) -> String {
    let mut o = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            o.push(b as char);
        } else {
            o.push_str(&format!("%{b:02X}"));
        }
    }
    o
}

/// URL (or unchanged name) that goes into the engine's voice field.
pub fn voice_value(f: &FormTts, server: &Server, requested: Option<&str>) -> String {
    let mapped = requested.and_then(|v| f.voices.get(v)).or_else(|| f.default_voice.as_ref().and_then(|d| f.voices.get(d)));
    match mapped {
        Some(file) if file.starts_with("http://") || file.starts_with("https://") => file.clone(),
        Some(file) => format!("{}/assets/{}", server.public_base_url.as_deref().unwrap_or("").trim_end_matches('/'), pct(file)),
        None => requested.unwrap_or("").to_string(),
    }
}

/// Form fields of the engine request for an OpenAI speech body. `Err` = message for a 400.
pub fn fields(f: &FormTts, server: &Server, body: &Value) -> Result<Vec<(String, String)>, String> {
    let text = body.get("input").and_then(Value::as_str).ok_or("`input` is required")?;
    let mut v = vec![
        (f.text_field.clone(), text.to_string()),
        (f.voice_field.clone(), voice_value(f, server, body.get("voice").and_then(Value::as_str))),
    ];
    if let (Some(name), Some(sp)) = (&f.speed_field, body.get("speed").filter(|s| !s.is_null())) {
        v.push((name.clone(), sp.to_string()));
    }
    v.extend(f.extra_fields.iter().map(|(k, x)| (k.clone(), x.clone())));
    Ok(v)
}

/// The engine request: `POST <origin><path>` with the form encoded as configured.
pub fn request(http: &reqwest::Client, url: &str, f: &FormTts, fields: Vec<(String, String)>) -> reqwest::RequestBuilder {
    let rb = http.post(url);
    match f.encoding {
        FormEncoding::Urlencoded => rb.form(&fields),
        FormEncoding::Multipart => {
            let mut form = reqwest::multipart::Form::new();
            for (k, v) in fields {
                form = form.text(k, v);
            }
            rb.multipart(form)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origin_strips_v1() {
        assert_eq!(origin("http://h:1/v1"), "http://h:1");
        assert_eq!(origin("http://h:1/v1/"), "http://h:1");
        assert_eq!(origin("http://h:1"), "http://h:1");
    }

    #[test]
    fn percent_encoding() {
        assert_eq!(pct("my voice.wav"), "my%20voice.wav");
        assert_eq!(pct("a/b"), "a%2Fb");
    }
}
