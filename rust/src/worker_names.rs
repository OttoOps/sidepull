use serde_json::Value;

pub const WORKER_RELATIVE: &str = "build/sidepull-worker";
pub const SNAPSHOT_WORKER_RELATIVE: &str = "build/sidepull-snapshot-worker";
pub const SNAPSHOT_PROTOCOL: &str = "unridden-snapshot-v1";

pub(crate) const SERVICE_PATTERNS: [&str; 4] = [
    "sidepull-*.service",
    "localai-sidepull-*.service",
    "unridden-*.service",
    "localai-unridden-*.service",
];

pub const KINDS: &[(&str, &str)] = &[
    ("worker", WORKER_RELATIVE),
    ("snapshot-worker", SNAPSHOT_WORKER_RELATIVE),
];

pub(crate) const LEGACY_KINDS: &[(&str, &str)] = &[
    ("worker", "build/unridden-worker"),
    ("snapshot-worker", "build/unridden-snapshot-worker"),
];

pub(crate) fn executable_kind(relative: &str) -> Option<&'static str> {
    KINDS
        .iter()
        .chain(LEGACY_KINDS)
        .find_map(|&(kind, path)| (path == relative).then_some(kind))
}

pub(crate) fn manifest_kind(manifest: &Value) -> Option<&'static str> {
    let kind = executable_kind(manifest["executable"].as_str()?)?;
    let snapshot = manifest["protocol"] == SNAPSHOT_PROTOCOL;
    match kind {
        "worker" if snapshot || manifest["execution_mode"] == "split18-30" => None,
        "snapshot-worker"
            if !snapshot
                && (manifest.get("protocol").is_some() || manifest["execution_mode"] == "full") =>
        {
            None
        }
        _ => Some(kind),
    }
}
