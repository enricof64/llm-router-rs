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

/// A voice name that could make an engine fetch a URL or read a file of its own host: never forwarded, mapped or not.
pub fn unsafe_voice(v: &str) -> bool {
    v.contains("://") || v.starts_with('/') || v.starts_with('\\') || v.contains("..") || v.contains('\0')
}

/// URL (or name) that goes into the engine's voice field. A requested voice that is not a key of `voices` is refused with
/// `unknown_voice` when the model has a voice map and no `default_voice` to stand in (a configured default keeps answering
/// for unknown names, as OpenAI clients send `alloy` and the like), unless `allow_raw_voice` opts in to engine-native names.
/// A raw value that looks like a URL or a path is refused in every case.
pub fn voice_value(f: &FormTts, server: &Server, requested: Option<&str>) -> Result<String, (&'static str, String)> {
    let unknown = |v: &str| ("unknown_voice", format!("unknown voice {v:?}"));
    if let Some(v) = requested.filter(|v| unsafe_voice(v) && !f.voices.contains_key(*v)) {
        return Err(("unknown_voice", format!("voice {v:?} is not allowed: URLs, absolute paths and `..` are never forwarded")));
    }
    let direct = requested.and_then(|v| f.voices.get(v));
    let raw_ok = f.allow_raw_voice || f.voices.is_empty();
    let mapped = match (direct, requested) {
        (Some(m), _) => Some(m),
        (None, Some(v)) if raw_ok => {
            return Ok(v.to_string());
        }
        (None, Some(v)) if f.default_voice.is_none() => return Err(unknown(v)),
        _ => f.default_voice.as_ref().and_then(|d| f.voices.get(d)),
    };
    Ok(match mapped {
        Some(file) if file.starts_with("http://") || file.starts_with("https://") => file.clone(),
        Some(file) => format!("{}/assets/{}", server.public_base_url.as_deref().unwrap_or("").trim_end_matches('/'), pct(file)),
        None => String::new(),
    })
}

/// Form fields of the engine request for an OpenAI speech body. `Err` = (error code, message) for a 400.
pub fn fields(f: &FormTts, server: &Server, body: &Value) -> Result<Vec<(String, String)>, (&'static str, String)> {
    let text = body.get("input").and_then(Value::as_str).ok_or(("invalid_request", "`input` is required".to_string()))?;
    let mut v = vec![
        (f.text_field.clone(), text.to_string()),
        (f.voice_field.clone(), voice_value(f, server, body.get("voice").and_then(Value::as_str))?),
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

    fn ft(extra: &str) -> (FormTts, Server) {
        let f: FormTts = toml::from_str(&format!("path = \"/t\"\n{extra}")).unwrap();
        let s: Server =
            toml::from_str("listen = \"x\"\nadmin_listen = \"y\"\nrequest_timeout_s = 1\npublic_base_url = \"http://r.test\"").unwrap();
        (f, s)
    }

    #[test]
    fn unmapped_voice_is_refused_and_urls_never_forwarded() {
        let (f, s) = ft("voices = { a = \"a.wav\" }");
        assert!(voice_value(&f, &s, Some("a")).unwrap().ends_with("/assets/a.wav"));
        assert_eq!(voice_value(&f, &s, Some("b")).unwrap_err().0, "unknown_voice");
        for bad in ["http://169.254.169.254/x", "/etc/passwd", "../x", "a/../b", "file:///x"] {
            assert_eq!(voice_value(&f, &s, Some(bad)).unwrap_err().0, "unknown_voice", "{bad}");
        }
        // opt-in raw names still never carry a URL or a path
        let (f, s) = ft("voices = { a = \"a.wav\" }\nallow_raw_voice = true");
        assert_eq!(voice_value(&f, &s, Some("native-1")).unwrap(), "native-1");
        assert!(voice_value(&f, &s, Some("http://x/y")).is_err());
        // a configured default keeps answering for unknown plain names
        let (f, s) = ft("voices = { a = \"a.wav\" }\ndefault_voice = \"a\"");
        assert!(voice_value(&f, &s, Some("alloy")).unwrap().ends_with("/assets/a.wav"));
        assert!(voice_value(&f, &s, Some("https://evil/x")).is_err());
        // no voice map: engine-native names pass, URLs do not
        let (f, s) = ft("");
        assert_eq!(voice_value(&f, &s, Some("native")).unwrap(), "native");
        assert!(voice_value(&f, &s, Some("http://x")).is_err());
    }

    #[test]
    fn percent_encoding() {
        assert_eq!(pct("my voice.wav"), "my%20voice.wav");
        assert_eq!(pct("a/b"), "a%2Fb");
    }
}
