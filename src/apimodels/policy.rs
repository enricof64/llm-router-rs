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
//! - a hostname is also resolved (`check_resolved`, short timeout, at create/update time) and every address it resolves to is
//!   judged by the same rules: link-local/unspecified/multicast/metadata addresses are refused outright, loopback, private
//!   (RFC 1918, CGNAT, unique-local) addresses need the confirmation. A lookup that fails or times out does not reject (the
//!   deployment cannot be reached either); the connect-time resolver (`GuardedResolver`, installed on the API-model client)
//!   applies the same filter again on every new connection, so a name that changes its answer after creation (DNS
//!   rebinding) cannot reach a never-allowed address, and cannot reach a private one unless a deployment of that host is
//!   confirmed. Remaining gap: an IP literal needs no lookup (checked statically), and a connection that is already open
//!   (HTTP keep-alive) is not re-resolved.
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

/// Addresses a deployment may reach only with the explicit confirmation: loopback, RFC 1918, CGNAT, unique-local.
fn private_like(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(a) => a.is_loopback() || a.is_private() || (a.octets()[0] == 100 && (a.octets()[1] & 0xc0) == 64),
        IpAddr::V6(a) => {
            if let Some(v4) = a.to_ipv4_mapped() {
                return private_like(IpAddr::V4(v4));
            }
            a.is_loopback() || (a.segments()[0] & 0xfe00) == 0xfc00
        }
    }
}

/// Judge the addresses a hostname resolved to. `Err` names the offending class.
pub fn check_addrs(addrs: &[IpAddr], confirmed: bool) -> Result<(), String> {
    for ip in addrs {
        if never_allowed(*ip) || is_metadata_v6(*ip) {
            return Err(
                "litellm_params.api_base resolves to a link-local, unspecified, multicast or metadata address, which is never allowed"
                    .into(),
            );
        }
        if private_like(*ip) && !confirmed {
            return Err(format!(
                "litellm_params.api_base resolves to a loopback or private address: set litellm_params.{CONFIRM_FIELD} = true to confirm"
            ));
        }
    }
    Ok(())
}

fn is_metadata_v6(ip: IpAddr) -> bool {
    // AWS IPv6 instance metadata endpoint (inside unique-local space, so it needs its own entry).
    matches!(ip, IpAddr::V6(a) if a == Ipv6Addr::new(0xfd00, 0xec2, 0, 0, 0, 0, 0, 0x254))
}

/// Create/update-time resolution check (see the module docs). Pure `check` rules first; then, for a hostname, the lookup.
pub async fn check_resolved(provider: Provider, api_base: Option<&str>, params: &Map<String, Value>) -> Result<(), String> {
    check(provider, api_base, params)?;
    let Some(base) = api_base else { return Ok(()) };
    let Ok(u) = Url::parse(base) else { return Ok(()) };
    let Some(host) = u.host_str().map(|h| h.trim_matches(|c| c == '[' || c == ']').to_string()) else { return Ok(()) };
    if host.parse::<IpAddr>().is_ok() {
        return Ok(());
    }
    let port = u.port_or_known_default().unwrap_or(443);
    let looked = tokio::time::timeout(std::time::Duration::from_secs(3), tokio::net::lookup_host((host.as_str(), port))).await;
    match looked {
        Ok(Ok(it)) => check_addrs(&it.map(|a| a.ip()).collect::<Vec<_>>(), confirmed(params)?),
        _ => Ok(()),
    }
}

/// Connect-time resolver for the API-model client: the same address rules as `check_addrs`, applied on every new connection.
/// A hostname is allowed private/loopback answers only when some deployment using that host carries the confirmation.
pub struct GuardedResolver {
    pub api: std::sync::Arc<super::ApiModels>,
}

impl GuardedResolver {
    fn confirmed_host(&self, host: &str) -> bool {
        self.api.list().iter().any(|d| {
            d.api_base.as_deref().and_then(|b| Url::parse(b).ok()).and_then(|u| u.host_str().map(|h| h.eq_ignore_ascii_case(host)))
                == Some(true)
                && confirmed(&d.params).unwrap_or(false)
        })
    }
}

impl reqwest::dns::Resolve for GuardedResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let host = name.as_str().to_string();
        let allow_private = self.confirmed_host(&host);
        Box::pin(async move {
            let addrs: Vec<std::net::SocketAddr> = tokio::net::lookup_host((host.as_str(), 0)).await?.collect();
            let ips: Vec<IpAddr> = addrs.iter().map(|a| a.ip()).collect();
            check_addrs(&ips, allow_private)?;
            Ok(Box::new(addrs.into_iter()) as reqwest::dns::Addrs)
        })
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
    if ip.is_some_and(|i| never_allowed(i) || is_metadata_v6(i)) || host == "metadata.google.internal" {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn ips(l: &[&str]) -> Vec<IpAddr> {
        l.iter().map(|s| s.parse().unwrap()).collect()
    }

    #[test]
    fn resolved_addresses_follow_the_literal_rules() {
        // never allowed, confirmed or not (any one bad address among good ones rejects)
        for bad in ["169.254.169.254", "0.0.0.0", "224.0.0.1", "fe80::1", "::", "ff02::1", "fd00:ec2::254", "::ffff:169.254.169.254"] {
            assert!(check_addrs(&ips(&["93.184.216.34", bad]), true).is_err(), "{bad}");
        }
        // private: only with the confirmation
        let private = ["127.0.0.1", "10.1.2.3", "172.16.0.1", "192.168.1.1", "100.64.0.1", "::1", "fd12::1", "::ffff:10.0.0.1"]; // privacy-guard: allow
        for p in private {
            assert!(check_addrs(&ips(&[p]), false).is_err(), "{p}");
            assert!(check_addrs(&ips(&[p]), true).is_ok(), "{p}");
        }
        assert!(check_addrs(&ips(&["93.184.216.34", "2606:2800:220:1::1", "100.128.0.1"]), false).is_ok());
    }

    #[tokio::test]
    async fn ipv6_metadata_literal_is_never_allowed() {
        let mut yes = Map::new();
        yes.insert(CONFIRM_FIELD.into(), Value::Bool(true));
        let p = Provider::parse("openai/x").unwrap().0;
        for base in ["http://[fd00:ec2::254]", "http://[fd00:ec2::254]:8080/v1", "http://[FD00:EC2:0:0:0:0:0:254]/v1"] {
            assert!(check(p, Some(base), &yes).is_err(), "{base}");
            assert!(check_resolved(p, Some(base), &yes).await.is_err(), "{base}");
        }
        // other unique-local literals still work with the confirmation
        assert!(check(p, Some("http://[fd12::1]/v1"), &yes).is_ok());
    }

    #[tokio::test]
    async fn hostname_resolving_to_loopback_needs_the_confirmation() {
        let none = Map::new();
        let mut yes = Map::new();
        yes.insert(CONFIRM_FIELD.into(), Value::Bool(true));
        let e = check_resolved(Provider::parse("openai/x").unwrap().0, Some("http://localhost:9/v1"), &none).await.unwrap_err();
        assert!(e.contains(CONFIRM_FIELD), "{e}");
        assert!(check_resolved(Provider::parse("openai/x").unwrap().0, Some("http://localhost:9/v1"), &yes).await.is_ok());
        // IP literals keep their static rule, an unresolvable name is not a rejection here
        assert!(check_resolved(Provider::parse("openai/x").unwrap().0, Some("http://169.254.169.254/v1"), &yes).await.is_err());
        assert!(check_resolved(Provider::parse("openai/x").unwrap().0, Some("http://no-such-host.invalid/v1"), &yes).await.is_ok());
    }

    #[tokio::test]
    async fn connect_time_resolver_refuses_private_answers_without_a_confirmed_deployment() {
        use reqwest::dns::Resolve;
        let r = GuardedResolver { api: std::sync::Arc::new(crate::apimodels::ApiModels::disabled(None)) };
        let name = "localhost".parse().unwrap();
        assert!(r.resolve(name).await.is_err(), "loopback answer, no confirmed deployment of this host");
    }
}
