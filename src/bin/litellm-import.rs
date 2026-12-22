//! One-shot migration helper: reads a LiteLLM `config.yaml` and prints router TOML (aliases + remote backends) on stdout.
//! Generic by design: the *output* is deployment-specific and must stay on the server, never in a public repository.
//!
//!   litellm-import /path/to/litellm/config.yaml [--local-host llama-swap] > aliases.toml
//!
//! Entries whose `api_base` host equals `--local-host` become aliases targeting a locally managed model named after the
//! upstream id (you define those models in the router config). Every other host becomes a `remote` model plus an alias.
use serde_yaml::Value as Y;
use std::collections::BTreeMap;

fn s(v: &Y, k: &str) -> Option<String> {
    v.get(k).and_then(Y::as_str).map(str::to_string)
}

fn slug(x: &str) -> String {
    x.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' { c.to_ascii_lowercase() } else { '-' })
        .collect::<String>()
        .trim_matches('-')
        .to_string()
}

fn to_toml(v: &Y) -> toml::Value {
    match v {
        Y::Bool(b) => toml::Value::Boolean(*b),
        Y::Number(n) => {
            n.as_i64().map(toml::Value::Integer).or_else(|| n.as_f64().map(toml::Value::Float)).unwrap_or(toml::Value::Integer(0))
        }
        Y::String(x) => toml::Value::String(x.clone()),
        Y::Sequence(a) => toml::Value::Array(a.iter().map(to_toml).collect()),
        Y::Mapping(m) => toml::Value::Table(m.iter().filter_map(|(k, v)| Some((k.as_str()?.to_string(), to_toml(v)))).collect()),
        _ => toml::Value::String(String::new()),
    }
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or_else(|| anyhow::anyhow!("usage: litellm-import <config.yaml> [--local-host HOST]"))?;
    let mut local_host = "llama-swap".to_string();
    while let Some(a) = args.next() {
        if a == "--local-host" {
            local_host = args.next().unwrap_or(local_host);
        }
    }
    let doc: Y = serde_yaml::from_str(&std::fs::read_to_string(&path)?)?;
    let list = doc.get("model_list").and_then(Y::as_sequence).cloned().unwrap_or_default();

    let mut models = toml::Table::new();
    let mut aliases = toml::Table::new();
    let mut local_targets: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for e in &list {
        let Some(name) = s(e, "model_name") else { continue };
        let Some(p) = e.get("litellm_params") else { continue };
        let upstream = s(p, "model").unwrap_or_default().trim_start_matches("openai/").to_string();
        let base = s(p, "api_base").unwrap_or_default();
        let host = base.split("//").nth(1).unwrap_or("").split(['/', ':']).next().unwrap_or("").to_string();
        // extra_body keys and direct sampling params become alias defaults
        let mut defaults = toml::Table::new();
        if let Some(eb) = p.get("extra_body") {
            if let toml::Value::Table(t) = to_toml(eb) {
                defaults.extend(t);
            }
        }
        for k in ["temperature", "top_p", "max_tokens", "reasoning_effort"] {
            if let Some(v) = p.get(k) {
                defaults.insert(k.into(), to_toml(v));
            }
        }
        let target = if host == local_host {
            local_targets.entry(upstream.clone()).or_default().push(name.clone());
            upstream.clone()
        } else {
            let id = format!("remote-{}-{}", slug(&host), slug(&upstream));
            let mut m = toml::Table::new();
            m.insert("tier".into(), "remote".into());
            m.insert("driver".into(), "remote_http".into());
            m.insert("base_url".into(), base.trim_end_matches('/').into());
            m.insert("upstream_model".into(), upstream.clone().into());
            m.insert("listed".into(), false.into());
            models.entry(id.clone()).or_insert(toml::Value::Table(m));
            id
        };
        if name == target && defaults.is_empty() {
            if matches!(e.get("model_info"), Some(Y::Mapping(m)) if !m.is_empty()) {
                eprintln!(
                    "note: `{name}` has model_info but is identical to its target model: set `model_info` on [models.{name}] by hand"
                );
            }
            continue; // an alias identical to its target adds nothing
        }
        let mut a = toml::Table::new();
        a.insert("strategy".into(), "pinned".into());
        a.insert("target".into(), target.into());
        if !defaults.is_empty() {
            a.insert("defaults".into(), toml::Value::Table(defaults));
        }
        if let Some(Y::Mapping(_)) = e.get("model_info") {
            if let toml::Value::Table(t) = to_toml(&e["model_info"]) {
                if !t.is_empty() {
                    a.insert("model_info".into(), toml::Value::Table(t));
                }
            }
        }
        aliases.insert(name, toml::Value::Table(a));
    }

    // router_settings.fallbacks: [{alias: [fallback, ...]}, ...]  ->  alias `fallbacks`
    if let Some(fbs) = doc.get("router_settings").and_then(|r| r.get("fallbacks")).and_then(Y::as_sequence) {
        for f in fbs {
            if let Some(m) = f.as_mapping() {
                for (k, v) in m {
                    let (Some(k), Some(list)) = (k.as_str(), v.as_sequence()) else { continue };
                    if let Some(toml::Value::Table(a)) = aliases.get_mut(k) {
                        a.insert(
                            "fallbacks".into(),
                            toml::Value::Array(list.iter().filter_map(|x| x.as_str().map(|s| toml::Value::String(s.into()))).collect()),
                        );
                    }
                }
            }
        }
    }

    let mut root = toml::Table::new();
    root.insert("models".into(), toml::Value::Table(models));
    root.insert("aliases".into(), toml::Value::Table(aliases));
    println!("# generated by litellm-import from {path}: review before use; keep this file out of version control");
    println!("{}", toml::to_string_pretty(&toml::Value::Table(root))?);
    eprintln!("aliases: {}   remote models: {}", root_len(&list), local_targets.len());
    for (t, names) in &local_targets {
        eprintln!("needs local model `{t}`  (used by {} alias(es))", names.len());
    }
    Ok(())
}

fn root_len(l: &[Y]) -> usize {
    l.len()
}
