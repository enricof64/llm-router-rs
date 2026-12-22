//! `litellm-import` carries the LiteLLM `model_info` of each entry into the generated alias.
use std::process::Command;

#[test]
fn model_info_is_carried_into_the_alias() {
    let dir = std::env::temp_dir().join(format!("vr-import-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let yaml = dir.join("config.yaml");
    std::fs::write(
        &yaml,
        r#"
model_list:
  - model_name: chat-fast
    litellm_params:
      model: openai/qwen-up
      api_base: http://llama-swap:8080/v1
      temperature: 0.2
    model_info:
      max_input_tokens: 131072
      supports_reasoning: true
  - model_name: plain
    litellm_params:
      model: openai/other-up
      api_base: http://llama-swap:8080/v1
      temperature: 0.5
"#,
    )
    .unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_litellm-import")).arg(&yaml).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let v: toml::Value = toml::from_str(&String::from_utf8(out.stdout).unwrap()).unwrap();
    let a = &v["aliases"]["chat-fast"];
    assert_eq!(a["model_info"]["max_input_tokens"].as_integer(), Some(131072));
    assert_eq!(a["model_info"]["supports_reasoning"].as_bool(), Some(true));
    assert!(v["aliases"]["plain"].get("model_info").is_none());
}
