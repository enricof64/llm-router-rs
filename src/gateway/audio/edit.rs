//! Request-field shaping: alias `overrides` (forced values) and `appends` (strings concatenated after the client's value),
//! for JSON bodies and for multipart form fields (buffered and streaming-upload paths).
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// Text form of a forced value as it appears in a multipart field.
pub fn value_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// `existing` followed by `add`; a single space joins two non-empty strings.
pub fn join_append(existing: &str, add: &str) -> String {
    if existing.trim().is_empty() {
        add.to_string()
    } else if add.is_empty() {
        existing.to_string()
    } else {
        format!("{existing} {add}")
    }
}

/// Order: overrides replace, then appends concatenate. A non-string client value is left alone by an append.
pub fn apply_json(body: &mut Value, overrides: &Map<String, Value>, appends: &BTreeMap<String, String>) {
    let Some(obj) = body.as_object_mut() else { return };
    for (k, v) in overrides {
        obj.insert(k.clone(), v.clone());
    }
    for (k, add) in appends {
        match obj.get_mut(k) {
            None | Some(Value::Null) => {
                obj.insert(k.clone(), Value::String(add.clone()));
            }
            Some(Value::String(s)) => *s = join_append(s, add),
            Some(_) => {}
        }
    }
}

/// The value a multipart field gets after the edits, or `None` when untouched.
pub fn field_value(
    name: &str,
    current: Option<&str>,
    overrides: &Map<String, Value>,
    appends: &BTreeMap<String, String>,
) -> Option<String> {
    let mut v = overrides.get(name).map(value_text).or_else(|| current.map(str::to_string));
    if let Some(add) = appends.get(name) {
        v = Some(join_append(v.as_deref().unwrap_or(""), add));
    }
    if v.as_deref() == current { None } else { v }
}

/// Names that must exist after the edits (forced or appended), in a stable order.
pub fn touched_names<'a>(overrides: &'a Map<String, Value>, appends: &'a BTreeMap<String, String>) -> Vec<&'a str> {
    let mut v: Vec<&str> = overrides.keys().map(String::as_str).chain(appends.keys().map(String::as_str)).collect();
    v.sort_unstable();
    v.dedup();
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_overrides_and_appends() {
        let mut b = json!({"voice": "x", "prompt": "hello", "n": 3});
        let o = json!({"voice": "forced"});
        let a = BTreeMap::from([
            ("prompt".to_string(), "dict".to_string()),
            ("n".to_string(), "z".to_string()),
            ("fresh".to_string(), "f".to_string()),
        ]);
        apply_json(&mut b, o.as_object().unwrap(), &a);
        assert_eq!(b, json!({"voice": "forced", "prompt": "hello dict", "n": 3, "fresh": "f"}));
    }

    #[test]
    fn append_to_empty_value_has_no_leading_space() {
        assert_eq!(join_append("", "dict"), "dict");
        assert_eq!(join_append("a", "b"), "a b");
    }

    #[test]
    fn field_value_cases() {
        let o = Map::new();
        let a = BTreeMap::from([("prompt".to_string(), "dict".to_string())]);
        assert_eq!(field_value("prompt", Some("hi"), &o, &a).as_deref(), Some("hi dict"));
        assert_eq!(field_value("prompt", None, &o, &a).as_deref(), Some("dict"));
        assert_eq!(field_value("language", Some("it"), &o, &a), None);
    }
}
