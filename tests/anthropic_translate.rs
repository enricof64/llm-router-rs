//! Fixtures hand-written from Anthropic's public Messages API documentation (non-streaming
//! responses, streaming event transcripts, error bodies) and OpenAI chat.completions examples.
use serde_json::{Value, json};
use vram_router::providers::anthropic::*;

fn req(v: Value) -> Value {
    to_request(&v, "claude-test").unwrap()
}

// ---------------------------------------------------------------- request

#[test]
fn simple_text_request() {
    let r = req(json!({
        "model": "alias", "messages": [{"role":"user","content":"Hello"}],
        "temperature": 0.5, "top_p": 0.9, "stop": "END", "user": "u-1", "stream": true, "some_future_field": 1
    }));
    assert_eq!(r["model"], "claude-test");
    assert_eq!(r["max_tokens"], 4096);
    assert_eq!(r["messages"], json!([{"role":"user","content":[{"type":"text","text":"Hello"}]}]));
    assert_eq!(r["temperature"], 0.5);
    assert_eq!(r["top_p"], 0.9);
    assert_eq!(r["stop_sequences"], json!(["END"]));
    assert_eq!(r["metadata"], json!({"user_id":"u-1"}));
    assert_eq!(r["stream"], true);
    assert!(r.get("some_future_field").is_none() && r.get("system").is_none());
}

#[test]
fn max_tokens_variants() {
    assert_eq!(req(json!({"messages":[{"role":"user","content":"x"}],"max_tokens":77}))["max_tokens"], 77);
    // max_completion_tokens wins
    assert_eq!(req(json!({"messages":[{"role":"user","content":"x"}],"max_tokens":77,"max_completion_tokens":99}))["max_tokens"], 99);
    let o = Options { default_max_tokens: 123, ..Options::default() };
    let r = to_request_with(&json!({"messages":[{"role":"user","content":"x"}]}), "m", &o).unwrap();
    assert_eq!(r["max_tokens"], 123);
    assert!(to_request(&json!({"messages":[{"role":"user","content":"x"}],"max_tokens":0}), "m").is_err());
    assert!(to_request(&json!({"messages":[{"role":"user","content":"x"}],"max_tokens":"a"}), "m").is_err());
}

#[test]
fn stop_list_and_temperature_clamp() {
    let r = req(json!({"messages":[{"role":"user","content":"x"}],"stop":["a","","b"],"temperature":1.8}));
    assert_eq!(r["stop_sequences"], json!(["a", "b"]));
    assert_eq!(r["temperature"], 1.0);
}

#[test]
fn system_and_developer_merge_into_string() {
    let r = req(json!({"messages":[
        {"role":"system","content":"Be brief."},
        {"role":"developer","content":[{"type":"text","text":"Use French."}]},
        {"role":"user","content":"hi"},
        {"role":"system","content":"Late system."}
    ]}));
    assert_eq!(r["system"], "Be brief.\n\nUse French.\n\nLate system.");
    assert_eq!(r["messages"].as_array().unwrap().len(), 1);
}

#[test]
fn system_with_cache_control_becomes_blocks() {
    let r = req(json!({"messages":[
        {"role":"system","content":[{"type":"text","text":"Long doc","cache_control":{"type":"ephemeral"}}]},
        {"role":"system","content":"tail"},
        {"role":"user","content":"hi"}
    ]}));
    assert_eq!(
        r["system"],
        json!([
            {"type":"text","text":"Long doc","cache_control":{"type":"ephemeral"}},
            {"type":"text","text":"tail"}
        ])
    );
}

#[test]
fn images_data_and_https() {
    let r = req(json!({"messages":[{"role":"user","content":[
        {"type":"text","text":"what is this?"},
        {"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}},
        {"type":"image_url","image_url":{"url":"https://example.com/a.jpg"},"cache_control":{"type":"ephemeral"}}
    ]}]}));
    assert_eq!(
        r["messages"][0]["content"],
        json!([
            {"type":"text","text":"what is this?"},
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBORw0KGgo="}},
            {"type":"image","source":{"type":"url","url":"https://example.com/a.jpg"},"cache_control":{"type":"ephemeral"}}
        ])
    );
}

#[test]
fn bad_images_and_parts_rejected() {
    let bad = |c: Value| to_request(&json!({"messages":[{"role":"user","content":c}]}), "m");
    assert!(matches!(bad(json!([{"type":"image_url","image_url":{"url":"ftp://x"}}])), Err(TranslateError::Invalid(_))));
    assert!(matches!(bad(json!([{"type":"image_url","image_url":{"url":"data:image/png,raw"}}])), Err(TranslateError::Unsupported(_))));
    assert!(matches!(bad(json!([{"type":"input_audio","input_audio":{}}])), Err(TranslateError::Unsupported(_))));
    assert!(matches!(bad(json!({"a":1})), Err(TranslateError::Invalid(_))));
    // images are not allowed in assistant turns
    let a = to_request(
        &json!({"messages":[{"role":"user","content":"x"},{"role":"assistant","content":[{"type":"image_url","image_url":{"url":"https://e/x.png"}}]}]}),
        "m",
    );
    assert!(a.is_err());
}

fn tool_round_trip() -> Value {
    json!({"messages":[
        {"role":"user","content":"Weather in Paris and Rome?"},
        {"role":"assistant","content":"Checking.","tool_calls":[
            {"id":"toolu_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}},
            {"id":"toolu_2","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Rome\"}"}}
        ]},
        {"role":"tool","tool_call_id":"toolu_1","content":"15C"},
        {"role":"tool","tool_call_id":"toolu_2","content":[{"type":"text","text":"22C"},{"type":"text","text":"sunny"}]},
        {"role":"user","content":"Thanks, and compare."}
    ],
    "tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],
    "tool_choice":"auto"})
}

#[test]
fn tool_use_round_trip_merges_results_first() {
    let r = req(tool_round_trip());
    let m = r["messages"].as_array().unwrap();
    assert_eq!(m.len(), 3, "{r}");
    assert_eq!(m[1]["role"], "assistant");
    assert_eq!(m[1]["content"][0], json!({"type":"text","text":"Checking."}));
    assert_eq!(m[1]["content"][1], json!({"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Paris"}}));
    assert_eq!(m[1]["content"][2]["input"], json!({"city":"Rome"}));
    // one user turn: both tool_results first, then the follow-up text
    assert_eq!(m[2]["role"], "user");
    assert_eq!(
        m[2]["content"],
        json!([
            {"type":"tool_result","tool_use_id":"toolu_1","content":"15C"},
            {"type":"tool_result","tool_use_id":"toolu_2","content":"22C\nsunny"},
            {"type":"text","text":"Thanks, and compare."}
        ])
    );
    assert_eq!(r["tools"][0]["name"], "get_weather");
    assert_eq!(r["tools"][0]["input_schema"]["required"], json!(["city"]));
    assert_eq!(r["tool_choice"], json!({"type":"auto"}));
}

#[test]
fn tool_call_argument_edge_cases() {
    let mk = |args: Value| {
        to_request(
            &json!({"messages":[
                {"role":"user","content":"x"},
                {"role":"assistant","content":null,"tool_calls":[{"id":"t","type":"function","function":{"name":"f","arguments":args}}]},
                {"role":"tool","tool_call_id":"t","content":""}
            ]}),
            "m",
        )
    };
    assert_eq!(mk(json!("")).unwrap()["messages"][1]["content"][0]["input"], json!({}));
    assert_eq!(mk(json!("{}")).unwrap()["messages"][1]["content"][0]["input"], json!({}));
    assert_eq!(mk(json!({"a":1})).unwrap()["messages"][1]["content"][0]["input"], json!({"a":1}));
    assert!(mk(json!("{not json")).is_err());
    assert!(mk(json!("[1,2]")).is_err());
    // empty tool result -> empty string content
    assert_eq!(mk(json!("{}")).unwrap()["messages"][2]["content"][0]["content"], "");
    // tool message without id
    assert!(to_request(&json!({"messages":[{"role":"user","content":"x"},{"role":"tool","content":"r"}]}), "m").is_err());
}

#[test]
fn tool_choice_mapping() {
    let tools = json!([{"type":"function","function":{"name":"f"}}]);
    let tc = |v: Value| req(json!({"messages":[{"role":"user","content":"x"}],"tools":tools,"tool_choice":v}))["tool_choice"].clone();
    assert_eq!(tc(json!("auto")), json!({"type":"auto"}));
    assert_eq!(tc(json!("required")), json!({"type":"any"}));
    assert_eq!(tc(json!("none")), json!({"type":"none"}));
    assert_eq!(tc(json!({"type":"function","function":{"name":"f"}})), json!({"type":"tool","name":"f"}));
    assert!(to_request(&json!({"messages":[{"role":"user","content":"x"}],"tools":tools,"tool_choice":"bogus"}), "m").is_err());
    // tool_choice without tools is dropped
    let r = req(json!({"messages":[{"role":"user","content":"x"}],"tool_choice":"auto"}));
    assert!(r.get("tool_choice").is_none() && r.get("tools").is_none());
    // schema-less function gets an empty object schema
    assert_eq!(
        req(json!({"messages":[{"role":"user","content":"x"}],"tools":tools}))["tools"][0]["input_schema"],
        json!({"type":"object","properties":{}})
    );
    // non-function tool
    assert!(matches!(
        to_request(&json!({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"web_search"}]}), "m"),
        Err(TranslateError::Unsupported(_))
    ));
}

#[test]
fn parallel_tool_calls_false_disables_parallel_use() {
    let r = req(
        json!({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f"}}],"parallel_tool_calls":false}),
    );
    assert_eq!(r["tool_choice"], json!({"type":"auto","disable_parallel_tool_use":true}));
}

#[test]
fn tool_cache_control_passthrough() {
    let r = req(
        json!({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f","description":"d"},"cache_control":{"type":"ephemeral"}}]}),
    );
    assert_eq!(r["tools"][0]["cache_control"], json!({"type":"ephemeral"}));
    assert_eq!(r["tools"][0]["description"], "d");
}

#[test]
fn role_alternation_edge_cases() {
    // consecutive users merge, consecutive assistants merge, empty messages vanish
    let r = req(json!({"messages":[
        {"role":"user","content":"a"},{"role":"user","content":"b"},
        {"role":"assistant","content":"c"},{"role":"assistant","content":""},{"role":"assistant","content":"d"},
        {"role":"user","content":[]},{"role":"user","content":"e"}
    ]}));
    let m = r["messages"].as_array().unwrap();
    let roles: Vec<&str> = m.iter().map(|x| x["role"].as_str().unwrap()).collect();
    assert_eq!(roles, ["user", "assistant", "user"]);
    assert_eq!(m[0]["content"].as_array().unwrap().len(), 2);
    assert_eq!(m[1]["content"].as_array().unwrap().len(), 2);
    // assistant-first conversations are passed through unchanged
    let r = req(json!({"messages":[{"role":"assistant","content":"hi"},{"role":"user","content":"yo"}]}));
    assert_eq!(r["messages"][0]["role"], "assistant");
    // nothing to send
    assert!(to_request(&json!({"messages":[{"role":"system","content":"s"}]}), "m").is_err());
    assert!(to_request(&json!({"messages":[{"role":"wizard","content":"s"}]}), "m").is_err());
    assert!(to_request(&json!({"nomessages":1}), "m").is_err());
    assert!(to_request(&json!([1]), "m").is_err());
}

#[test]
fn alternation_invariant_holds_for_scrambled_inputs() {
    // deterministic pseudo-random role sequences: output must strictly alternate with non-empty content
    let mut s = 0x9e3779b97f4a7c15u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for _ in 0..200 {
        let mut msgs = vec![];
        for i in 0..(next() % 9 + 1) {
            let m = match next() % 5 {
                0 => json!({"role":"user","content":format!("u{i}")}),
                1 => json!({"role":"assistant","content":format!("a{i}")}),
                2 => json!({"role":"system","content":format!("s{i}")}),
                3 => json!({"role":"tool","tool_call_id":format!("t{i}"),"content":"r"}),
                _ => {
                    json!({"role":"assistant","content":null,"tool_calls":[{"id":format!("c{i}"),"type":"function","function":{"name":"f","arguments":"{}"}}]})
                }
            };
            msgs.push(m);
        }
        let Ok(r) = to_request(&json!({"messages":msgs}), "m") else { continue };
        let roles: Vec<&str> = r["messages"].as_array().unwrap().iter().map(|x| x["role"].as_str().unwrap()).collect();
        assert!(roles.windows(2).all(|w| w[0] != w[1]), "{roles:?}");
        for m in r["messages"].as_array().unwrap() {
            assert!(!m["content"].as_array().unwrap().is_empty());
            let types: Vec<&str> = m["content"].as_array().unwrap().iter().map(|b| b["type"].as_str().unwrap()).collect();
            if m["role"] == "user" {
                let first_non = types.iter().position(|t| *t != "tool_result").unwrap_or(types.len());
                assert!(types[first_non..].iter().all(|t| *t != "tool_result"), "{types:?}");
            }
        }
        serde_json::to_string(&r).unwrap();
    }
}

#[test]
fn thinking_budget_mapping_and_constraints() {
    let base = |e: &str, extra: Value| {
        let mut v = json!({"messages":[{"role":"user","content":"x"}],"reasoning_effort":e,"temperature":0.2,"top_p":0.5});
        for (k, x) in extra.as_object().unwrap() {
            v[k] = x.clone();
        }
        v
    };
    let r = req(base("low", json!({})));
    assert_eq!(r["thinking"], json!({"type":"enabled","budget_tokens":1024}));
    assert!(r["max_tokens"].as_u64().unwrap() > 1024);
    assert!(r.get("temperature").is_none() && r.get("top_p").is_none(), "sampling must be unset with thinking");
    assert_eq!(req(base("medium", json!({})))["thinking"]["budget_tokens"], 4096);
    let h = req(base("high", json!({})));
    assert_eq!(h["thinking"]["budget_tokens"], 16384);
    assert!(h["max_tokens"].as_u64().unwrap() > 16384);
    // explicit small max_tokens: budget shrinks to max_tokens-1 if still >= 1024
    let r = req(base("high", json!({"max_tokens": 8000})));
    assert_eq!(r["thinking"]["budget_tokens"], 7999);
    assert_eq!(r["max_tokens"], 8000);
    // too small to think at all
    assert!(to_request(&base("high", json!({"max_tokens": 500})), "m").is_err());
    // none -> no thinking, sampling kept
    let r = req(base("none", json!({})));
    assert!(r.get("thinking").is_none() && r["temperature"] == 0.2);
    // forced tool use disables thinking (Anthropic rejects the combination)
    let r = req(base("high", json!({"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"required"})));
    assert!(r.get("thinking").is_none() && r["temperature"] == 0.2);
}

#[test]
fn thinking_modes() {
    let body = json!({"messages":[{"role":"user","content":"x"}],"reasoning_effort":"medium"});
    let o = Options { thinking: ThinkingMode::Adaptive, ..Options::default() };
    let r = to_request_with(&body, "m", &o).unwrap();
    assert_eq!(r["thinking"], json!({"type":"adaptive"}));
    assert_eq!(r["output_config"], json!({"effort":"medium"}));
    // Anthropic rejects temperature / top_k tuning while thinking is on, adaptive included
    let tuned = json!({"messages":[{"role":"user","content":"x"}],"reasoning_effort":"medium","temperature":0.2,"top_p":0.9,"top_k":5});
    let r = to_request_with(&tuned, "m", &o).unwrap();
    assert!(r.get("temperature").is_none() && r.get("top_p").is_none() && r.get("top_k").is_none(), "{r}");
    let o = Options { thinking: ThinkingMode::Off, ..Options::default() };
    let r = to_request_with(&body, "m", &o).unwrap();
    assert!(r.get("thinking").is_none() && r.get("output_config").is_none());
    let o = Options { budget_low: 2000, budget_medium: 3000, budget_high: 5000, ..Options::default() };
    assert_eq!(to_request_with(&body, "m", &o).unwrap()["thinking"]["budget_tokens"], 3000);
}

#[test]
fn response_format_hints_and_n() {
    let r =
        req(json!({"messages":[{"role":"system","content":"s"},{"role":"user","content":"x"}],"response_format":{"type":"json_object"}}));
    assert!(r["system"].as_str().unwrap().starts_with("s\n\nRespond with a single valid JSON object"));
    let r = req(
        json!({"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_schema","json_schema":{"name":"n","schema":{"type":"object"}}}}),
    );
    assert!(r["system"].as_str().unwrap().contains("{\"type\":\"object\"}"));
    let r = req(json!({"messages":[{"role":"user","content":"x"}],"response_format":{"type":"text"}}));
    assert!(r.get("system").is_none());
    assert!(matches!(to_request(&json!({"messages":[{"role":"user","content":"x"}],"n":2}), "m"), Err(TranslateError::Unsupported(_))));
    assert!(to_request(&json!({"messages":[{"role":"user","content":"x"}],"n":1}), "m").is_ok());
}

#[test]
fn headers() {
    let h = request_headers("k", &[" a ".into(), "b".into(), "a".into(), "".into()]);
    let get = |n: &str| h.iter().find(|(k, _)| k == n).map(|(_, v)| v.as_str());
    assert_eq!(get("x-api-key"), Some("k"));
    assert_eq!(get("anthropic-version"), Some("2023-06-01"));
    assert_eq!(get("anthropic-beta"), Some("a,b"));
    assert_eq!(get("content-type"), Some("application/json"));
    assert!(request_headers("k", &[]).iter().all(|(k, _)| k != "anthropic-beta"));
}

// ---------------------------------------------------------------- response

#[test]
fn response_text() {
    let a = json!({"id":"msg_013Zva2CMHLNnXjNJJKqJ2EF","type":"message","role":"assistant","model":"claude-x",
        "content":[{"type":"text","text":"Hi! "},{"type":"text","text":"My name is Claude."}],
        "stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":2095,"output_tokens":503}});
    let o = from_response_at(&a, "my-alias", 1700000000);
    assert_eq!(o["id"], "chatcmpl-013Zva2CMHLNnXjNJJKqJ2EF");
    assert_eq!(o["object"], "chat.completion");
    assert_eq!(o["model"], "my-alias");
    assert_eq!(o["created"], 1700000000);
    assert_eq!(o["choices"][0]["message"], json!({"role":"assistant","content":"Hi! My name is Claude."}));
    assert_eq!(o["choices"][0]["finish_reason"], "stop");
    assert_eq!(o["usage"]["prompt_tokens"], 2095);
    assert_eq!(o["usage"]["total_tokens"], 2598);
}

#[test]
fn response_tool_use_parallel() {
    let a = json!({"id":"msg_1","type":"message","role":"assistant","model":"m","content":[
        {"type":"text","text":"Let me check."},
        {"type":"tool_use","id":"toolu_A","name":"get_weather","input":{"city":"Paris"}},
        {"type":"tool_use","id":"toolu_B","name":"get_time","input":{}}
    ],"stop_reason":"tool_use","usage":{"input_tokens":1,"output_tokens":2}});
    let o = from_response(&a, "alias");
    let m = &o["choices"][0]["message"];
    assert_eq!(m["content"], "Let me check.");
    assert_eq!(m["tool_calls"][0]["id"], "toolu_A");
    assert_eq!(m["tool_calls"][0]["type"], "function");
    let args: Value = serde_json::from_str(m["tool_calls"][0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"city":"Paris"}));
    assert_eq!(m["tool_calls"][1]["function"]["arguments"], "{}");
    assert_eq!(o["choices"][0]["finish_reason"], "tool_calls");
    // tool-only response has null content
    let a = json!({"id":"msg_1","content":[{"type":"tool_use","id":"t","name":"f","input":{}}],"stop_reason":"tool_use","usage":{}});
    assert!(from_response(&a, "m")["choices"][0]["message"]["content"].is_null());
}

#[test]
fn response_thinking() {
    let a = json!({"id":"msg_1","content":[
        {"type":"thinking","thinking":"Let me think.","signature":"EqQB"},
        {"type":"redacted_thinking","data":"abc"},
        {"type":"thinking","thinking":" More."},
        {"type":"text","text":"42"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":9,"output_tokens_details":{"thinking_tokens":5}}});
    let o = from_response(&a, "m");
    assert_eq!(o["choices"][0]["message"]["reasoning_content"], "Let me think. More.");
    assert_eq!(o["choices"][0]["message"]["content"], "42");
    assert_eq!(o["usage"]["completion_tokens_details"]["reasoning_tokens"], 5);
    // signed blocks travel in `thinking_blocks` (never in reasoning_content / content), in order
    let tb = o["choices"][0]["message"]["thinking_blocks"].as_array().unwrap();
    assert_eq!(tb.len(), 3);
    assert_eq!(tb[0], json!({"type":"thinking","thinking":"Let me think.","signature":"EqQB"}));
    assert_eq!(tb[1], json!({"type":"redacted_thinking","data":"abc"}));
    assert!(!o["choices"][0]["message"]["reasoning_content"].to_string().contains("EqQB"));
}

#[test]
fn response_stop_reasons() {
    for (r, f) in [
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("tool_use", "tool_calls"),
        ("refusal", "content_filter"),
        ("pause_turn", "stop"),
        ("something_new", "stop"),
    ] {
        let a = json!({"id":"msg_1","content":[{"type":"text","text":"x"}],"stop_reason":r,"usage":{}});
        assert_eq!(from_response(&a, "m")["choices"][0]["finish_reason"], f, "{r}");
    }
}

#[test]
fn response_cache_usage() {
    let a = json!({"id":"msg_1","content":[],"stop_reason":"end_turn","usage":{
        "input_tokens":10,"cache_creation_input_tokens":100,"cache_read_input_tokens":1000,"output_tokens":7}});
    let u = &from_response(&a, "m")["usage"];
    assert_eq!(u["prompt_tokens"], 1110);
    assert_eq!(u["completion_tokens"], 7);
    assert_eq!(u["total_tokens"], 1117);
    assert_eq!(u["prompt_tokens_details"]["cached_tokens"], 1000);
    assert_eq!(u["cache_creation_input_tokens"], 100);
    assert_eq!(u["cache_read_input_tokens"], 1000);
}

#[test]
fn response_is_robust_to_garbage() {
    let o = from_response(&json!({}), "m");
    assert_eq!(o["choices"][0]["message"]["content"], "");
    assert_eq!(o["usage"]["total_tokens"], 0);
}

// ---------------------------------------------------------------- errors

#[test]
fn error_mapping() {
    let b = |t: &str| json!({"type":"error","error":{"type":t,"message":"boom"}});
    for (status, ty, want_status, want_type) in [
        (400, "invalid_request_error", 400, "invalid_request_error"),
        (401, "authentication_error", 401, "authentication_error"),
        (402, "billing_error", 402, "insufficient_quota"),
        (403, "permission_error", 403, "permission_error"),
        (404, "not_found_error", 404, "not_found_error"),
        (413, "request_too_large", 413, "invalid_request_error"),
        (429, "rate_limit_error", 429, "rate_limit_error"),
        (500, "api_error", 502, "server_error"),
        (504, "timeout_error", 504, "server_error"),
        (529, "overloaded_error", 503, "server_error"),
    ] {
        let (s, body) = translate_error(status, &b(ty));
        assert_eq!(s, want_status, "{ty}");
        assert_eq!(body["error"]["type"], want_type, "{ty}");
        assert_eq!(body["error"]["message"], "boom");
        assert_eq!(body["error"]["code"], ty);
    }
    // unknown type: by status
    assert_eq!(translate_error(529, &b("weird")).0, 503);
    assert_eq!(translate_error(418, &b("weird")).0, 502);
    // not an anthropic body at all
    let (s, body) = translate_error(503, &json!("<html>"));
    assert_eq!(s, 502);
    assert_eq!(body["error"]["message"], "upstream error");
}

// ---------------------------------------------------------------- streaming

const TEXT_STREAM: &str = "event: message_start
data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_01X\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-x\",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":25,\"cache_read_input_tokens\":5,\"output_tokens\":1}}}

event: content_block_start
data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}

event: ping
data: {\"type\":\"ping\"}

event: content_block_delta
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}

event: content_block_delta
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\" wörld 🌍\"}}

event: content_block_stop
data: {\"type\":\"content_block_stop\",\"index\":0}

event: message_delta
data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":15}}

event: message_stop
data: {\"type\":\"message_stop\"}

";

const TOOL_STREAM: &str = "event: message_start
data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_02\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"m\",\"stop_reason\":null,\"usage\":{\"input_tokens\":472,\"output_tokens\":2}}}

event: content_block_start
data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}

event: content_block_delta
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"I should call\"}}

event: content_block_delta
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\" tools.\"}}

event: content_block_delta
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"EqQBCgIY\"}}

event: content_block_stop
data: {\"type\":\"content_block_stop\",\"index\":0}

event: content_block_start
data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}

event: content_block_delta
data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Okay.\"}}

event: content_block_stop
data: {\"type\":\"content_block_stop\",\"index\":1}

event: content_block_start
data: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_01\",\"name\":\"get_weather\",\"input\":{}}}

event: content_block_delta
data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\"}}

event: content_block_delta
data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"loc\"}}

event: content_block_delta
data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"ation\\\": \\\"San Fran\"}}

event: content_block_delta
data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"cisco, CA\\\"}\"}}

event: content_block_stop
data: {\"type\":\"content_block_stop\",\"index\":2}

event: content_block_start
data: {\"type\":\"content_block_start\",\"index\":3,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_02\",\"name\":\"get_time\",\"input\":{}}}

event: content_block_stop
data: {\"type\":\"content_block_stop\",\"index\":3}

event: message_delta
data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":89}}

event: message_stop
data: {\"type\":\"message_stop\"}

";

const ERROR_STREAM: &str = "event: message_start
data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_3\",\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}}

event: content_block_start
data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}

event: content_block_delta
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"partial\"}}

event: error
data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}

";

fn run(input: &str, chunk: usize, usage: bool) -> String {
    let mut t = StreamTranslator::new_at("alias", usage, 1);
    let mut out = String::new();
    for c in input.as_bytes().chunks(chunk) {
        for f in t.push(c) {
            out.push_str(std::str::from_utf8(&f).unwrap());
        }
    }
    for f in t.finish() {
        out.push_str(std::str::from_utf8(&f).unwrap());
    }
    out
}

/// Parses an output transcript: returns the JSON of every `data:` frame (without [DONE]) and whether it ends with [DONE].
fn frames(out: &str) -> (Vec<Value>, bool) {
    assert!(out.ends_with("\n\n"));
    let mut v = vec![];
    let mut done = false;
    for ev in out.split("\n\n").filter(|e| !e.is_empty()) {
        let d = ev.strip_prefix("data: ").unwrap_or_else(|| panic!("bad frame {ev:?}"));
        assert!(!done, "frame after [DONE]");
        if d == "[DONE]" {
            done = true;
        } else {
            v.push(serde_json::from_str(d).unwrap_or_else(|e| panic!("{e}: {d}")));
        }
    }
    (v, done)
}

#[test]
fn stream_text_whole_and_bytewise_are_identical() {
    let whole = run(TEXT_STREAM, usize::MAX, true);
    for n in [1, 2, 3, 7, 64] {
        assert_eq!(run(TEXT_STREAM, n, true), whole, "chunk size {n}");
    }
    // CRLF framing gives the same result
    assert_eq!(run(&TEXT_STREAM.replace('\n', "\r\n"), 5, true), whole);
    let (f, done) = frames(&whole);
    assert!(done);
    assert_eq!(f[0]["choices"][0]["delta"], json!({"role":"assistant","content":""}));
    assert_eq!(f[0]["id"], "chatcmpl-01X");
    let text: String = f.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(text, "Hello wörld 🌍");
    let fin = f.iter().find(|c| c["choices"][0]["finish_reason"] == "stop").unwrap();
    assert_eq!(fin["choices"][0]["delta"], json!({}));
    // include_usage: every content chunk carries usage:null, the last frame has choices [] + usage
    assert!(f[0]["usage"].is_null() && f[0].as_object().unwrap().contains_key("usage"));
    let last = f.last().unwrap();
    assert_eq!(last["choices"], json!([]));
    assert_eq!(last["usage"]["prompt_tokens"], 30);
    assert_eq!(last["usage"]["completion_tokens"], 15);
    assert_eq!(last["usage"]["total_tokens"], 45);
    assert_eq!(last["usage"]["prompt_tokens_details"]["cached_tokens"], 5);
    assert!(f.iter().all(|c| c["model"] == "alias" && c["object"] == "chat.completion.chunk"));
}

#[test]
fn stream_without_include_usage_has_no_usage() {
    let out = run(TEXT_STREAM, 11, false);
    let (f, done) = frames(&out);
    assert!(done);
    assert!(f.iter().all(|c| c.get("usage").is_none() && !c["choices"].as_array().unwrap().is_empty()));
}

#[test]
fn stream_tools_and_thinking() {
    let whole = run(TOOL_STREAM, usize::MAX, true);
    assert_eq!(run(TOOL_STREAM, 1, true), whole);
    for n in [2, 5, 13, 100] {
        assert_eq!(run(TOOL_STREAM, n, true), whole, "chunk size {n}");
    }
    let (f, done) = frames(&whole);
    assert!(done);
    let reasoning: String = f.iter().filter_map(|c| c["choices"][0]["delta"]["reasoning_content"].as_str()).collect();
    assert_eq!(reasoning, "I should call tools.");
    // the signature appears only inside the whole `thinking_blocks` chunk, never in reasoning/content
    assert!(!reasoning.contains("EqQBCgIY"));
    let sigs = f
        .iter()
        .filter(|c| c["choices"][0]["delta"]["thinking_blocks"][0]["signature"].as_str().is_some_and(|s| s.starts_with("EqQBCgIY")))
        .count();
    assert_eq!(sigs, 1);
    let text: String = f.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(text, "Okay.");
    // tool calls: indexes 0 and 1, args concatenate to valid JSON, empty-args call gets {}
    let mut ids = std::collections::BTreeMap::new();
    let mut args: std::collections::BTreeMap<u64, String> = Default::default();
    for c in &f {
        for tc in c["choices"][0]["delta"]["tool_calls"].as_array().into_iter().flatten() {
            let i = tc["index"].as_u64().unwrap();
            if let Some(id) = tc["id"].as_str() {
                ids.insert(i, (id.to_string(), tc["function"]["name"].as_str().unwrap().to_string()));
                assert_eq!(tc["type"], "function");
            }
            args.entry(i).or_default().push_str(tc["function"]["arguments"].as_str().unwrap_or(""));
        }
    }
    assert_eq!(ids[&0], ("toolu_01".into(), "get_weather".into()));
    assert_eq!(ids[&1], ("toolu_02".into(), "get_time".into()));
    assert_eq!(serde_json::from_str::<Value>(&args[&0]).unwrap(), json!({"location":"San Francisco, CA"}));
    assert_eq!(serde_json::from_str::<Value>(&args[&1]).unwrap(), json!({}));
    assert!(f.iter().any(|c| c["choices"][0]["finish_reason"] == "tool_calls"));
    assert_eq!(f.last().unwrap()["usage"]["prompt_tokens"], 472);
    assert_eq!(f.last().unwrap()["usage"]["completion_tokens"], 89);
}

#[test]
fn stream_random_chunking_is_boundary_independent() {
    let mut s = 0x1234_5678_9abc_def1u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for input in [TEXT_STREAM, TOOL_STREAM, ERROR_STREAM] {
        let whole = run(input, usize::MAX, true);
        for _ in 0..50 {
            let mut t = StreamTranslator::new_at("alias", true, 1);
            let mut out = String::new();
            let b = input.as_bytes();
            let mut i = 0;
            while i < b.len() {
                let n = (next() % 40 + 1) as usize;
                let e = (i + n).min(b.len());
                for f in t.push(&b[i..e]) {
                    out.push_str(std::str::from_utf8(&f).unwrap());
                }
                i = e;
            }
            for f in t.finish() {
                out.push_str(std::str::from_utf8(&f).unwrap());
            }
            assert_eq!(out, whole);
            frames(&out); // every frame is valid JSON, [DONE] last
        }
    }
}

#[test]
fn stream_error_event() {
    let out = run(ERROR_STREAM, 9, true);
    let (f, done) = frames(&out);
    assert!(done);
    let last = f.last().unwrap();
    assert_eq!(last["error"]["type"], "server_error");
    assert_eq!(last["error"]["message"], "Overloaded");
    assert_eq!(last["error"]["code"], "overloaded_error");
    assert!(f.iter().any(|c| c["choices"][0]["delta"]["content"] == "partial"));
    // nothing after the error: no finish chunk, no usage chunk
    assert!(!f.iter().any(|c| c["choices"][0]["finish_reason"] == "stop"));
}

#[test]
fn stream_truncated_upstream_gets_error_frame() {
    let cut = &TEXT_STREAM[..TEXT_STREAM.find("event: message_delta").unwrap()];
    let (f, done) = frames(&run(cut, 17, false));
    assert!(done);
    assert_eq!(f.last().unwrap()["error"]["code"], "stream_truncated");
    // empty upstream too
    let (f, done) = frames(&run("", 1, false));
    assert!(done && f.len() == 1);
}

#[test]
fn stream_final_event_without_trailing_blank_line_is_flushed() {
    let t = TEXT_STREAM.trim_end();
    let out = run(t, 3, false);
    let (_, done) = frames(&out);
    assert!(done);
    assert!(!out.contains("stream_truncated"));
}

#[test]
fn stream_ignores_unknown_events_garbage_and_trailing_input() {
    let mut s = String::from(": comment\nevent: weird\ndata: not json\n\nevent: future\ndata: {\"type\":\"future_event\"}\n\n")
        .replace("\\n", "\n");
    s.push_str(TEXT_STREAM);
    s.push_str("data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"LATE\"}}\n\n");
    let out = run(&s, 4, false);
    assert!(!out.contains("LATE") && !out.contains("not json"));
    let (_, done) = frames(&out);
    assert!(done);
}

#[test]
fn stream_server_tool_blocks_and_redacted_thinking_are_skipped() {
    let s = "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_9\",\"usage\":{\"input_tokens\":1}}}\n\n\
data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"redacted_thinking\",\"data\":\"zzz\"}}\n\n\
data: {\"type\":\"content_block_stop\",\"index\":0}\n\n\
data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"srv\",\"name\":\"web_search\",\"input\":{}}}\n\n\
data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"q\\\":1}\"}}\n\n\
data: {\"type\":\"content_block_stop\",\"index\":1}\n\n\
data: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"text\",\"text\":\"hi\"}}\n\n\
data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\"},\"usage\":{\"output_tokens\":4}}\n\n\
data: {\"type\":\"message_stop\"}\n\n";
    let (f, done) = frames(&run(s, 1, false));
    assert!(done);
    assert!(f.iter().all(|c| c["choices"][0]["delta"].get("tool_calls").is_none()));
    let text: String = f.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(text, "hi");
    assert!(f.iter().any(|c| c["choices"][0]["finish_reason"] == "content_filter"));
}

#[test]
fn stream_max_tokens_finish_reason() {
    let s = TEXT_STREAM.replace("end_turn", "max_tokens");
    let (f, _) = frames(&run(&s, 50, false));
    assert!(f.iter().any(|c| c["choices"][0]["finish_reason"] == "length"));
}

#[test]
fn stream_translator_reports_done_state() {
    let mut t = StreamTranslator::new_at("a", false, 1);
    assert!(!t.is_done());
    t.push(TEXT_STREAM.as_bytes());
    assert!(t.is_done());
    assert!(t.finish().is_empty());
    assert!(t.push(b"data: {}\n\n").is_empty());
}

#[test]
fn request_output_always_serializes_to_valid_json_roundtrip() {
    let v = req(tool_round_trip());
    let s = serde_json::to_string(&v).unwrap();
    assert_eq!(serde_json::from_str::<Value>(&s).unwrap(), v);
}

// ---------------------------------------------------------------- thinking round trip
// Rules: https://platform.claude.com/docs/en/build-with-claude/thinking/reference/tool-use and
// .../thinking/reference/blocks (blocks first, unchanged, redacted ones included, signature opaque).

fn adaptive() -> Options {
    Options { thinking: ThinkingMode::Adaptive, ..Options::default() }
}

fn tool_history(thinking_blocks: Value) -> Value {
    let mut asst = json!({"role":"assistant","content":"Checking.","tool_calls":[
        {"id":"toolu_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]});
    if !thinking_blocks.is_null() {
        asst["thinking_blocks"] = thinking_blocks;
        asst["reasoning_content"] = json!("plain text copy");
    }
    json!({"reasoning_effort":"medium","temperature":0.2,"top_p":0.5,"messages":[
        {"role":"user","content":"Weather in Paris?"}, asst,
        {"role":"tool","tool_call_id":"toolu_1","content":"20C"}]})
}

#[test]
fn single_turn_response_exposes_signed_block() {
    let a = json!({"id":"msg_1","content":[
        {"type":"thinking","thinking":"hmm","signature":"SIG1"},{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{}});
    let m = &from_response_at(&a, "m", 0)["choices"][0]["message"];
    assert_eq!(m["reasoning_content"], "hmm");
    assert_eq!(m["thinking_blocks"], json!([{"type":"thinking","thinking":"hmm","signature":"SIG1"}]));
}

#[test]
fn tool_turn_round_trip_puts_blocks_first_unchanged() {
    let a = json!({"id":"msg_2","content":[
        {"type":"thinking","thinking":"","signature":"SIGA"},
        {"type":"redacted_thinking","data":"ENC"},
        {"type":"text","text":"Checking."},
        {"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Paris"}}],"stop_reason":"tool_use","usage":{}});
    let m = from_response_at(&a, "m", 0)["choices"][0]["message"].clone();
    // the client echoes the assistant message as it got it
    let body = json!({"reasoning_effort":"medium","messages":[
        {"role":"user","content":"Weather?"}, m, {"role":"tool","tool_call_id":"toolu_1","content":"20C"}]});
    let (r, notes) = to_request_notes(&body, "m", &adaptive()).unwrap();
    assert!(notes.is_empty());
    assert_eq!(r["thinking"], json!({"type":"adaptive"}));
    let c = r["messages"][1]["content"].as_array().unwrap();
    assert_eq!(c[0], json!({"type":"thinking","thinking":"","signature":"SIGA"}));
    assert_eq!(c[1], json!({"type":"redacted_thinking","data":"ENC"}));
    assert_eq!(c[2]["type"], "text");
    assert_eq!(c[3]["type"], "tool_use");
    assert_eq!(c.len(), 4);
}

#[test]
fn missing_blocks_with_thinking_and_tool_history_disables_thinking() {
    let (r, notes) = to_request_notes(&tool_history(Value::Null), "m", &adaptive()).unwrap();
    assert_eq!(notes, vec![NOTE_THINKING_DISABLED_MISSING_BLOCKS]);
    assert!(r.get("thinking").is_none() && r.get("output_config").is_none());
    // sampling is no longer suppressed once thinking is off
    assert_eq!(r["temperature"], 0.2);
    assert_eq!(r["top_p"], 0.5);
    // budget mode degrades the same way
    let (r, notes) = to_request_notes(&tool_history(Value::Null), "m", &Options::default()).unwrap();
    assert_eq!(notes.len(), 1);
    assert!(r.get("thinking").is_none());
    // reasoning_content text alone is never replayed
    assert!(!r["messages"][1]["content"].to_string().contains("plain text copy"));
}

#[test]
fn malformed_blocks_are_dropped_as_a_whole() {
    // a thinking block without a signature cannot be replayed: all-or-nothing, then degrade
    let bad = json!([{"type":"thinking","thinking":"x","signature":"S"},{"type":"thinking","thinking":"y"}]);
    let (r, notes) = to_request_notes(&tool_history(bad), "m", &adaptive()).unwrap();
    assert_eq!(notes.len(), 1);
    assert!(r.get("thinking").is_none());
    assert_eq!(r["messages"][1]["content"][0]["type"], "text");
}

#[test]
fn blocks_kept_with_thinking_and_sampling_still_suppressed() {
    let good = json!([{"type":"thinking","thinking":"t","signature":"S"}]);
    let (r, notes) = to_request_notes(&tool_history(good), "m", &Options::default()).unwrap();
    assert!(notes.is_empty());
    assert_eq!(r["thinking"]["type"], "enabled");
    assert!(r.get("temperature").is_none() && r.get("top_p").is_none());
    assert_eq!(r["messages"][1]["content"][0], json!({"type":"thinking","thinking":"t","signature":"S"}));
}

#[test]
fn blocks_stripped_when_thinking_is_off_and_old_turns_without_blocks_are_fine() {
    let good = json!([{"type":"thinking","thinking":"t","signature":"S"}]);
    let mut body = tool_history(good);
    body.as_object_mut().unwrap().remove("reasoning_effort");
    let r = to_request_with(&body, "m", &adaptive()).unwrap();
    assert!(r.get("thinking").is_none());
    assert_eq!(r["messages"][1]["content"][0]["type"], "text");
    // a finished earlier tool loop without blocks, then a new user question: no degradation
    let body = json!({"reasoning_effort":"low","messages":[
        {"role":"user","content":"a"},
        {"role":"assistant","content":null,"tool_calls":[{"id":"t","type":"function","function":{"name":"f","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"t","content":"r"},
        {"role":"assistant","content":"done"},
        {"role":"user","content":"next question"}]});
    let (r, notes) = to_request_notes(&body, "m", &adaptive()).unwrap();
    assert!(notes.is_empty() && r["thinking"]["type"] == "adaptive");
}

#[test]
fn stream_thinking_signature_and_redacted_blocks_surface_whole() {
    let s = "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_3\",\"usage\":{\"input_tokens\":1}}}\n\n\
data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n\n\
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"Plan \"}}\n\n\
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"it.\"}}\n\n\
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"AB\"}}\n\n\
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"CD\"}}\n\n\
data: {\"type\":\"content_block_stop\",\"index\":0}\n\n\
data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"redacted_thinking\",\"data\":\"ENC\"}}\n\n\
data: {\"type\":\"content_block_stop\",\"index\":1}\n\n\
data: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"f\",\"input\":{}}}\n\n\
data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{}\"}}\n\n\
data: {\"type\":\"content_block_stop\",\"index\":2}\n\n\
data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":4}}\n\n\
data: {\"type\":\"message_stop\"}\n\n";
    let whole = run(s, 100_000, false);
    assert_eq!(whole, run(s, 1, false), "chunking must not change the output");
    let (f, done) = frames(&whole);
    assert!(done);
    let reasoning: String = f.iter().filter_map(|c| c["choices"][0]["delta"]["reasoning_content"].as_str()).collect();
    assert_eq!(reasoning, "Plan it.");
    let blocks: Vec<Value> = f.iter().filter_map(|c| c["choices"][0]["delta"]["thinking_blocks"].as_array()).flatten().cloned().collect();
    assert_eq!(
        blocks,
        vec![json!({"type":"thinking","thinking":"Plan it.","signature":"ABCD"}), json!({"type":"redacted_thinking","data":"ENC"})]
    );
    // accumulating the stream the way a client would yields something replayable
    let msg = json!({"role":"assistant","content":"x","thinking_blocks":blocks});
    let r = to_request_with(&json!({"reasoning_effort":"low","messages":[{"role":"user","content":"q"},msg]}), "m", &adaptive()).unwrap();
    assert_eq!(r["messages"][1]["content"][1]["data"], "ENC");
}
