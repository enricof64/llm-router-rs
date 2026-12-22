//! Upstream providers of API models (ARCHITECTURE "API models and the management API").
//!
//! A deployment's `litellm_params.model` is `<provider>/<upstream id>`; the prefix selects the [`Provider`]. OpenAI-compatible
//! HTTP APIs (OpenAI, OpenRouter, Mistral, Gemini's OpenAI endpoint) need no translation: the gateway only swaps the `model`
//! field and sets the bearer token. `anthropic/` speaks another protocol and needs a translator.
//!
//! `anthropic/` deployments are translated by [`anthropic`] (request, response, stream, errors) and sent to `<base>/v1/messages`.

pub mod anthropic;

/// Which OpenAI-compatible service (selects the default base URL).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flavor {
    OpenAi,
    OpenRouter,
    Mistral,
    Gemini,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    /// Speaks the OpenAI HTTP API: implemented.
    OpenAiCompat(Flavor),
    /// Anthropic Messages API, translated by `anthropic`.
    Anthropic,
}

impl Provider {
    /// Split `"<provider>/<upstream id>"`. The upstream id may itself contain slashes (`openrouter/vendor/model`).
    pub fn parse(model: &str) -> Option<(Provider, String)> {
        let (prefix, rest) = model.split_once('/')?;
        if rest.is_empty() {
            return None;
        }
        let p = match prefix {
            "openai" => Provider::OpenAiCompat(Flavor::OpenAi),
            "openrouter" => Provider::OpenAiCompat(Flavor::OpenRouter),
            "mistral" => Provider::OpenAiCompat(Flavor::Mistral),
            "gemini" => Provider::OpenAiCompat(Flavor::Gemini),
            "anthropic" => Provider::Anthropic,
            _ => return None,
        };
        Some((p, rest.to_string()))
    }

    pub fn name(self) -> &'static str {
        match self {
            Provider::OpenAiCompat(Flavor::OpenAi) => "openai",
            Provider::OpenAiCompat(Flavor::OpenRouter) => "openrouter",
            Provider::OpenAiCompat(Flavor::Mistral) => "mistral",
            Provider::OpenAiCompat(Flavor::Gemini) => "gemini",
            Provider::Anthropic => "anthropic",
        }
    }

    pub fn default_base(self) -> &'static str {
        match self {
            Provider::OpenAiCompat(Flavor::OpenAi) => "https://api.openai.com/v1",
            Provider::OpenAiCompat(Flavor::OpenRouter) => "https://openrouter.ai/api/v1",
            Provider::OpenAiCompat(Flavor::Mistral) => "https://api.mistral.ai/v1",
            Provider::OpenAiCompat(Flavor::Gemini) => "https://generativelanguage.googleapis.com/v1beta/openai",
            Provider::Anthropic => "https://api.anthropic.com/v1",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_prefixes_and_keeps_slashes_in_the_upstream_id() {
        assert_eq!(
            Provider::parse("openrouter/vendor/model:free"),
            Some((Provider::OpenAiCompat(Flavor::OpenRouter), "vendor/model:free".into()))
        );
        assert_eq!(Provider::parse("anthropic/some-model").unwrap().0, Provider::Anthropic);
        assert!(Provider::parse("nope/x").is_none());
        assert!(Provider::parse("openai/").is_none());
        assert!(Provider::parse("openai").is_none());
    }
}
