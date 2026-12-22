//! Where a deployment's stored provider key may be sent. The key goes wherever `api_base` points, so a deployment whose
//! `api_base` is not the provider's own endpoint is a way to hand the key to another party. The rules apply when a deployment
//! is created or edited through the management API (never when stored rows are loaded at startup, so existing data keeps
//! working):
//!
//! - an `api_base` with user information, a query string or a fragment is refused;
//! - link-local, unspecified and multicast addresses (cloud metadata endpoints) are always refused;
//! - an origin (scheme, host, port) other than the provider's default one needs the explicit confirmation
//!   `litellm_params.allow_custom_api_base = true` (self-hosted gateways, local OpenAI-compatible servers, loopback and
//!   private addresses all fall here);
//! - on `PATCH /model/{id}/update`, changing the origin or the provider while keeping the stored key needs either a new
//!   `api_key` in the same request or, for a custom origin, the confirmation repeated in that same request.
//!
//! Not checked: a hostname that resolves to a private address (DNS is not consulted here).
use crate::providers::Provider;
use reqwest::Url;
use serde_json::{Map, Value};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

pub const CONFIRM_FIELD: &str = "allow_custom_api_base";

fn origin(u: &Url) -> (String, String, Option<u16>) {
    (u.scheme().to_string(), u.host_str().unwrap_or("").to_ascii_lowercase(), u.port_or_known_default())
}

/// Origin of the URL the deployment will call (its `api_base` or the provider default).
pub fn origin_of(provider: Provider, api_base: Option<&str>) -> Option<(String, String, Option<u16>)> {
    Url::parse(api_base.unwrap_or(provider.default_base())).ok().map(|u| origin(&u))
}

fn never_allowed(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(a) => a.is_link_local() || a.is_unspecified() || a.is_multicast() || a.is_broadcast(),
        IpAddr::V6(a) => {
            if let Some(v4) = a.to_ipv4_mapped() {
                return never_allowed(IpAddr::V4(v4));
            }
            a.is_unspecified() || a.is_multicast() || (a.segments()[0] & 0xffc0) == 0xfe80
        }
    }
}

pub fn confirmed(params: &Map<String, Value>) -> Result<bool, String> {
    match params.get(CONFIRM_FIELD) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("litellm_params.{CONFIRM_FIELD} must be true or false")),
    }
}

/// Validate the destination of a (new or edited) deployment.
pub fn check(provider: Provider, api_base: Option<&str>, params: &Map<String, Value>) -> Result<(), String> {
    let Some(base) = api_base else { return Ok(()) };
    let u = Url::parse(base).map_err(|_| "litellm_params.api_base is not a valid URL".to_string())?;
    if !u.username().is_empty() || u.password().is_some() {
        return Err("litellm_params.api_base must not contain user information".into());
    }
    if u.query().is_some() || u.fragment().is_some() {
        return Err("litellm_params.api_base must not contain a query string or a fragment".into());
    }
    let host = u.host_str().unwrap_or("").trim_matches(|c| c == '[' || c == ']').to_ascii_lowercase();
    if host.is_empty() {
        return Err("litellm_params.api_base needs a host".into());
    }
    let ip = host.parse::<Ipv4Addr>().map(IpAddr::V4).or_else(|_| host.parse::<Ipv6Addr>().map(IpAddr::V6)).ok();
    if ip.is_some_and(never_allowed) || host == "metadata.google.internal" {
        return Err("litellm_params.api_base points at a link-local, unspecified or metadata address, which is never allowed".into());
    }
    if origin_of(provider, api_base) == origin_of(provider, None) {
        return Ok(());
    }
    if !confirmed(params)? {
        return Err(format!(
            "litellm_params.api_base differs from the {} default endpoint: the stored API key would be sent there. \
             Set litellm_params.{CONFIRM_FIELD} = true to confirm",
            provider.name()
        ));
    }
    Ok(())
}
