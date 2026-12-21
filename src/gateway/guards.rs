//! Request guards ported from the former LiteLLM callbacks. They fix known client/engine incompatibilities in the request body
//! before it reaches the engine. Each guard is small, pure and removable once the upstream bug is fixed.
use serde_json::Value;

/// `/v1/responses`: some engines reject an `input` item that has `role` but no `type` (HTTP 400 "Cannot determine type of 'item'")
/// — but only for `assistant`. In the OpenAI Responses API `type` is optional for messages and is implied by `role`.
/// Adds `"type": "message"` to such items. Items that already have a `type`, or have no `role`, are left alone.
/// Returns how many items were fixed.
pub fn normalize_responses_input(body: &mut Value) -> usize {
    let Some(items) = body.get_mut("input").and_then(Value::as_array_mut) else { return 0 };
    let mut fixed = 0;
    for it in items {
        if let Some(o) = it.as_object_mut() {
            if o.contains_key("role") && !o.contains_key("type") {
                o.insert("type".into(), Value::String("message".into()));
                fixed += 1;
            }
        }
    }
    fixed
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn adds_type_only_where_role_without_type() {
        let mut b = json!({"input": [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "[response interrupted]"},
            {"type": "function_call_output", "call_id": "1", "output": "x"},
            {"content": "no role no type"}
        ]});
        assert_eq!(normalize_responses_input(&mut b), 2);
        assert_eq!(b["input"][0]["type"], "message");
        assert_eq!(b["input"][1]["type"], "message");
        assert_eq!(b["input"][2]["type"], "function_call_output");
        assert!(b["input"][3].get("type").is_none());
    }

    #[test]
    fn string_input_is_untouched() {
        let mut b = json!({"input": "hello"});
        assert_eq!(normalize_responses_input(&mut b), 0);
        assert_eq!(b, json!({"input": "hello"}));
    }
}
