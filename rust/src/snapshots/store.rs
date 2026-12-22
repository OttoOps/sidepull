use super::*;
use crate::native::{digest, read};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

pub(super) fn new_id() -> String {
    format!("snap_{}", Uuid::new_v4().simple())
}

fn valid_id(s: &str) -> bool {
    s.len() == 37
        && s.starts_with("snap_")
        && s[5..]
            .bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Record {
    schema_version: u8,
    owner: String,
    pub snapshot_id: String,
    pub completed_blocks: u64,
    pub boundary: String,
    pub parent: Option<String>,
    pub context_parent: Option<String>,
    pub promotion_of: Option<String>,
    pub messages: Value,
    pub answer_prefix: String,
    pub tokens: u64,
    pub persistence: String,
    pub prompt_sha256: String,
    model_sha256: Value,
    runtime_sha256: Value,
    profile: Value,
    n_embd: Value,
    created_at: f64,
    expires_at: f64,
    host_bytes: u64,
    layer_map: Value,
    dtype: String,
    prompt_version: String,
    files: Value,
    #[serde(skip)]
    resident: bool,
    #[serde(skip)]
    charge: u64,
    #[serde(skip)]
    tick: u64,
}
pub(super) struct Origin {
    pub messages: Value,
    pub answer: String,
    pub boundary: String,
    pub parent: Option<String>,
    pub context: Option<String>,
    pub promoted: bool,
    pub persistence: String,
    pub ttl: u64,
}

fn layers(p: &Value) -> Value {
    if p["split_block"].is_null() {
        json!({"lower": [0, p["n_layer"]]})
    } else {
        json!({"lower": [0, 18], "upper": [18, 30]})
    }
}

fn row_bytes(row: &Value) -> Result<u64> {
    strict(
        row,
        "snapshot_id completed_blocks parent tokens bytes kind prompt_sha256",
    )?;
    check(row["tokens"].as_u64().is_some_and(|x| x > 0) && is_hash(&row["prompt_sha256"]))?;
    let b = &row["bytes"];
    strict(b, "lower_kv upper_kv h18 h30")?;
    ["lower_kv", "upper_kv", "h18", "h30"]
        .iter()
        .try_fold(0u64, |n, k| {
            n.checked_add(b[k].as_u64().ok_or_else(internal)?)
                .ok_or_else(internal)
        })
}

impl Record {
    pub fn from_row(p: &Value, row: &Value, id: &str, depth: u64, o: Origin) -> Result<Self> {
        let host_bytes = row_bytes(row)?;
        check(
            row["snapshot_id"] == id
                && row["completed_blocks"] == depth
                && row.get("parent") == Some(&json!(o.parent))
                && row["kind"] == o.boundary
                && row["tokens"].as_u64() <= p["context_size"].as_u64(),
        )?;
        if p["split_block"] == depth {
            check(row["bytes"]["upper_kv"] == 0 && row["bytes"]["h30"] == 0)?;
        }
        let created_at = now();
        Ok(Self {
            schema_version: 2,
            owner: "local".into(),
            snapshot_id: id.into(),
            completed_blocks: depth,
            boundary: o.boundary,
            promotion_of: if o.promoted { o.parent.clone() } else { None },
            parent: o.parent,
            context_parent: o.context,
            messages: o.messages,
            answer_prefix: o.answer,
            tokens: row["tokens"].as_u64().unwrap(),
            persistence: o.persistence,
            prompt_sha256: row["prompt_sha256"].as_str().unwrap().into(),
            model_sha256: p["model_sha256"].clone(),
            runtime_sha256: p["runtime_sha256"].clone(),
            profile: p["profile"].clone(),
            n_embd: p["n_embd"].clone(),
            created_at,
            expires_at: created_at + o.ttl as f64,
            host_bytes,
            layer_map: layers(p),
            dtype: "f32".into(),
            prompt_version: CONTEXT.into(),
            files: Value::Null,
            resident: true,
            charge: host_bytes,
            tick: 0,
        })
    }

    pub fn public(&self, metadata: bool) -> Value {
        let caps = if self.profile == SPLIT && self.completed_blocks == 18 {
            json!(["continue", "promote", "inspect"])
        } else {
            json!(["continue", "inspect"])
        };
        let mut v = json!({
            "id": self.snapshot_id,
            "completed_blocks": self.completed_blocks,
            "boundary": self.boundary,
            "capabilities": caps
        });
        if let Some(p) = &self.parent {
            v["parent"] = json!(p)
        }
        if let Some(p) = &self.context_parent {
            v["context_parent"] = json!(p)
        }
        if metadata {
            v["resident"] = json!(self.resident);
            v["tokens"] = json!(self.tokens);
            v["created_at"] = json!(self.created_at);
            v["expires_at"] = json!(self.expires_at);
            v["persistence"] = json!(self.persistence)
        }
        v
    }

    fn refs(&self) -> impl Iterator<Item = &String> {
        self.parent.iter().chain(self.context_parent.iter())
    }

    pub fn branch(&self, text: &str) -> Result<Value> {
        let mut m = self.messages.clone();
        if self.boundary == "context" {
            m[0]["content"] =
                json!(m[0]["content"].as_str().ok_or_else(internal)?.to_owned() + text);
        } else {
            let a = m.as_array_mut().ok_or_else(internal)?;
            a.push(
                json!({"role": "assistant", "content": self.answer_prefix.trim_end_matches('\n')}),
            );
            a.push(json!({"role": "user", "content": text}));
        }
        Ok(m)
    }
}

fn io<T>(r: std::io::Result<T>) -> Result<T> {
    r.map_err(|_| internal())
}

async fn verify_files(dir: &Path, files: &Value) -> Result<(Value, u64)> {
    let dir = dir.to_owned();
    let files = files.clone();
    tokio::task::spawn_blocking(move || checked_files(&dir, &files, true))
        .await
        .map_err(|_| internal())?
}

fn checked_files(dir: &Path, files: &Value, verify: bool) -> Result<(Value, u64)> {
    let mut sums = json!({});
    let mut size = 0u64;
    for (name, entry) in files
        .as_object()
        .filter(|m| !m.is_empty())
        .ok_or_else(internal)?
    {
        strict(entry, "bytes sha256")?;
        check(
            Path::new(name).file_name() == Some(name.as_ref())
                && name != "manifest.json"
                && !name.contains('\\')
                && is_hash(&entry["sha256"]),
        )?;
        let file = dir.join(name);
        let meta = io(file.symlink_metadata())?;
        check(meta.is_file() && entry["bytes"] == meta.len())?;
        if verify {
            check(digest(&file).map_err(|_| internal())? == entry["sha256"])?;
        }
        if name != "native.json" {
            size = size.checked_add(meta.len()).ok_or_else(internal)?;
        }
        sums[name] = entry["sha256"].clone();
    }
    Ok((sums, size))
}

pub(super) struct Store {
    root: PathBuf,
    budget: u64,
    records: HashMap<String, Record>,
    tick: u64,
}

impl Store {
    pub fn open(c: &SnapshotConfig, p: &Value) -> Result<Self> {
        io(fs::create_dir_all(&c.store))?;
        let root = io(c.store.canonicalize())?;
        let mut records = HashMap::new();
        for item in io(fs::read_dir(&root))? {
            let item = io(item)?;
            let id = item.file_name().to_string_lossy().into_owned();
            if !valid_id(&id) || !io(item.file_type())?.is_dir() {
                continue;
            }
            let dir = item.path();
            let file = dir.join("manifest.json");
            check(!file.is_symlink())?;
            let raw = read(&file)?;
            check(raw.is_object())?;
            let r: Record = serde_json::from_value(raw).map_err(|_| internal())?;
            let messages = r
                .messages
                .as_array()
                .filter(|rows| !rows.is_empty())
                .ok_or_else(internal)?;
            for msg in messages {
                strict(msg, "role content")?;
                check(
                    matches!(msg["role"].as_str(), Some("user" | "assistant"))
                        && msg["content"].is_string(),
                )?;
            }
            if r.schema_version != 2
                || r.snapshot_id != id
                || r.owner != "local"
                || r.persistence != "disk"
                || r.model_sha256 != p["model_sha256"]
                || r.runtime_sha256 != p["runtime_sha256"]
                || r.profile != p["profile"]
                || r.n_embd != p["n_embd"]
                || r.layer_map != layers(p)
                || r.dtype != "f32"
                || r.prompt_version != CONTEXT
                || !is_hash(&json!(r.prompt_sha256))
                || r.tokens == 0
                || r.tokens > p["context_size"].as_u64().unwrap()
                || !(p["split_block"] == r.completed_blocks || p["n_layer"] == r.completed_blocks)
                || !matches!(r.boundary.as_str(), "context" | "readout")
                || r.host_bytes == 0
                || checked_files(&dir, &r.files, false).is_err()
            {
                return Err(crate::error::config("incompatible snapshot manifest"));
            }
            records.insert(id, r);
        }
        let mut accepted = HashMap::new();
        while let Some(key) = records
            .iter()
            .find(|(_, r)| r.refs().all(|id| accepted.contains_key(id)))
            .map(|(k, _)| k.clone())
        {
            let r = records.remove(&key).unwrap();
            if let Some(id) = &r.promotion_of {
                let parent: &Record = accepted.get(id).ok_or_else(internal)?;
                if r.parent.as_ref() != Some(id)
                    || p["split_block"] != parent.completed_blocks
                    || p["n_layer"] != r.completed_blocks
                    || parent.messages != r.messages
                    || parent.answer_prefix != r.answer_prefix
                    || parent.context_parent != r.context_parent
                    || parent.tokens != r.tokens
                    || parent.prompt_sha256 != r.prompt_sha256
                    || parent.boundary != r.boundary
                {
                    return Err(crate::error::config("invalid snapshot promotion"));
                }
            }
            accepted.insert(key, r);
        }
        if !records.is_empty() {
            return Err(crate::error::config("missing or cyclic snapshot parent"));
        }
        Ok(Self {
            root,
            budget: c.host_bytes,
            records: accepted,
            tick: 0,
        })
    }

    pub fn get(&mut self, id: &str) -> Result<Record> {
        let r = self
            .records
            .get_mut(id)
            .filter(|r| r.expires_at > now())
            .ok_or_else(missing)?;
        self.tick += 1;
        r.tick = self.tick;
        Ok(r.clone())
    }

    pub fn promotion(&self, id: &str) -> Option<String> {
        self.records
            .values()
            .filter(|r| r.promotion_of.as_deref() == Some(id) && r.expires_at > now())
            .max_by(|a, b| a.created_at.total_cmp(&b.created_at))
            .map(|r| r.snapshot_id.clone())
    }

    fn referenced(&self, id: &str) -> bool {
        self.records.values().any(|r| r.refs().any(|p| p == id))
    }

    pub async fn expire(&mut self, w: &mut Worker) -> Result<()> {
        while let Some(id) = self
            .records
            .values()
            .find(|r| r.expires_at <= now() && !self.referenced(&r.snapshot_id))
            .map(|r| r.snapshot_id.clone())
        {
            self.delete(w, &id).await?;
        }
        Ok(())
    }

    pub async fn delete(&mut self, w: &mut Worker, id: &str) -> Result<u64> {
        let r = self.records.get(id).ok_or_else(missing)?;
        if self.referenced(id) {
            return Err(Error::new(
                409,
                "snapshot_in_use",
                "snapshot is leased or still referenced",
            ));
        }
        let freed = if r.resident {
            drop_native(w, id).await?
        } else {
            0
        };
        if r.persistence == "disk" {
            io(fs::remove_dir_all(self.root.join(id)))?;
        }
        self.records.remove(id);
        Ok(freed)
    }

    async fn reserve(
        &mut self,
        w: &mut Worker,
        incoming: u64,
        mut pinned: HashSet<String>,
    ) -> Result<()> {
        let full = || {
            Error::new(
                507,
                "snapshot_store_full",
                "snapshot host budget is exhausted",
            )
        };
        let available = self.budget.checked_sub(incoming).ok_or_else(full)?;
        loop {
            let n = pinned.len();
            for r in self.records.values() {
                if pinned.contains(&r.snapshot_id) {
                    pinned.extend(r.refs().cloned())
                }
            }
            if pinned.len() == n {
                break;
            }
        }
        while self
            .records
            .values()
            .filter(|r| r.resident)
            .map(|r| r.charge)
            .sum::<u64>()
            > available
        {
            let victim = self
                .records
                .values()
                .filter(|r| {
                    r.resident
                        && !pinned.contains(&r.snapshot_id)
                        && (!self.referenced(&r.snapshot_id)
                            || r.persistence == "disk"
                                && !self.records.values().any(|other| {
                                    other.resident
                                        && other.parent.as_ref() == Some(&r.snapshot_id)
                                        && other.tokens == r.tokens
                                }))
                })
                .min_by_key(|r| r.tick)
                .ok_or_else(full)?
                .snapshot_id
                .clone();
            drop_native(w, &victim).await?;
            let r = self.records.get_mut(&victim).unwrap();
            if r.persistence == "disk" {
                r.resident = false
            } else {
                self.records.remove(&victim);
            }
        }
        Ok(())
    }

    async fn persist(&self, w: &mut Worker, r: &mut Record) -> Result<()> {
        let tmp = self.root.join(format!(".stage-{}", new_id()));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        io(builder.create(&tmp))?;
        let result = async {
            let saved = call(
                w,
                json!({"type": "save", "snapshot_id": r.snapshot_id, "directory": tmp}),
                "saved",
            )
            .await?;
            strict(&saved, "id type snapshot_id files")?;
            check(saved["snapshot_id"] == r.snapshot_id)?;
            r.files = saved["files"].clone();
            verify_files(&tmp, &r.files).await?;
            let mut opts = fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let file = io(opts.open(tmp.join("manifest.json")))?;
            serde_json::to_writer(&file, &r).map_err(|_| internal())?;
            io(file.sync_all())?;
            io(io(File::open(&tmp))?.sync_all())?;
            io(fs::rename(&tmp, self.root.join(&r.snapshot_id)))?;
            io(io(File::open(&self.root))?.sync_all())
        }
        .await;
        if result.is_err() {
            let _ = fs::remove_dir_all(&tmp);
        }
        result
    }

    pub async fn register(&mut self, w: &mut Worker, mut rows: Vec<Record>) -> Result<()> {
        let mut pins = HashSet::new();
        let mut size = 0u64;
        for r in &rows {
            check(valid_id(&r.snapshot_id) && !self.records.contains_key(&r.snapshot_id))?;
            pins.extend(r.refs().cloned());
            size = size.checked_add(r.charge).ok_or_else(internal)?;
        }
        let result = async {
            self.reserve(w, size, pins).await?;
            for r in &mut rows {
                if r.persistence == "disk" {
                    self.persist(w, r).await?
                }
            }
            Ok(())
        }
        .await;
        if let Err(e) = result {
            for r in rows.iter().rev() {
                drop_native(w, &r.snapshot_id).await?;
                if r.persistence == "disk" {
                    let _ = fs::remove_dir_all(self.root.join(&r.snapshot_id));
                }
            }
            return Err(e);
        }
        for mut r in rows {
            self.tick += 1;
            r.tick = self.tick;
            self.records.insert(r.snapshot_id.clone(), r);
        }
        Ok(())
    }

    pub async fn restore(&mut self, w: &mut Worker, id: &str) -> Result<Record> {
        let r = self.get(id)?;
        if !r.resident {
            let dir = self.root.join(id);
            check(
                !dir.is_symlink()
                    && read(&dir.join("manifest.json")).map_err(|_| internal())? == json!(r),
            )?;
            let (files, bytes) = verify_files(&dir, &r.files).await?;
            let charge = bytes.max(r.host_bytes);
            self.reserve(w, charge, HashSet::from([id.to_owned()]))
                .await?;
            let mut reply = call(
                w,
                json!({"type": "load", "snapshot_id": id, "directory": dir, "files": files}),
                "loaded",
            )
            .await?;
            reply.as_object_mut().unwrap().remove("type");
            reply.as_object_mut().unwrap().remove("id");
            row_bytes(&reply)?;
            check(
                reply["snapshot_id"] == id
                    && reply["tokens"] == r.tokens
                    && reply["kind"] == r.boundary
                    && reply["completed_blocks"] == r.completed_blocks
                    && reply["prompt_sha256"] == r.prompt_sha256
                    && reply["parent"] == json!(r.parent),
            )?;
            let entry = self.records.get_mut(id).unwrap();
            entry.resident = true;
            entry.charge = charge;
            return Ok(entry.clone());
        }
        Ok(r)
    }
}

async fn drop_native(w: &mut Worker, id: &str) -> Result<u64> {
    let r = call(w, json!({"type": "drop", "snapshot_id": id}), "dropped").await?;
    strict(&r, "type id snapshot_id freed_bytes")?;
    check(r["snapshot_id"] == id)?;
    r["freed_bytes"].as_u64().ok_or_else(internal)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::hash;
    use tempfile::tempdir;

    fn split_profile() -> Value {
        json!({
            "profile": SPLIT,
            "model_sha256": "a".repeat(64),
            "runtime_sha256": "b".repeat(64),
            "n_layer": 30,
            "n_embd": 2816,
            "split_block": 18,
            "context_size": 2048,
        })
    }

    fn full_profile() -> Value {
        json!({
            "profile": "full-v1",
            "model_sha256": "a".repeat(64),
            "runtime_sha256": "b".repeat(64),
            "n_layer": 42,
            "n_embd": 2560,
            "split_block": Value::Null,
            "context_size": 2048,
        })
    }

    fn row_json(id: &str, depth: u64, parent: Option<&str>, kind: &str) -> Value {
        let bytes = if depth == 18 {
            json!({"lower_kv": 10, "upper_kv": 0, "h18": 10, "h30": 0})
        } else {
            json!({"lower_kv": 0, "upper_kv": 10, "h18": 0, "h30": 10})
        };
        json!({
            "snapshot_id": id,
            "completed_blocks": depth,
            "parent": parent,
            "tokens": 10,
            "bytes": bytes,
            "kind": kind,
            "prompt_sha256": "c".repeat(64),
        })
    }

    fn write_disk_record(
        root: &Path,
        p: &Value,
        id: &str,
        depth: u64,
        parent: Option<String>,
        promoted: bool,
        ttl: u64,
    ) -> Record {
        let dir = root.join(id);
        fs::create_dir_all(&dir).unwrap();
        let blob = format!("{id}-kv");
        let blob_path = dir.join("lower_kv.bin");
        fs::write(&blob_path, blob.as_bytes()).unwrap();
        let mut rec = Record::from_row(
            p,
            &row_json(id, depth, parent.as_deref(), "context"),
            id,
            depth,
            Origin {
                messages: json!([{"role": "user", "content": "state"}]),
                answer: String::new(),
                boundary: "context".into(),
                parent,
                context: None,
                promoted,
                persistence: "disk".into(),
                ttl,
            },
        )
        .unwrap();
        rec.files = json!({
            "lower_kv.bin": {
                "bytes": blob.len(),
                "sha256": hash(blob.as_bytes()),
            }
        });
        fs::write(dir.join("manifest.json"), serde_json::to_vec(&rec).unwrap()).unwrap();
        rec
    }

    #[test]
    fn valid_id_rejects_unsafe_snapshot_ids() {
        assert!(valid_id(&new_id()));
        assert!(valid_id(&format!("snap_{}", "0123456789abcdef".repeat(2))));
        for bad in [
            "",
            "../escape",
            "snap_../escape",
            "snap_0123",
            "other_0123456789abcdef0123456789abcdef",
            "snap_0123456789ABCDEF0123456789abcdef",
            "snap_0123456789abcdef0123456789abcdeg",
            "snap_0123456789abcdef0123456789abcdef/x",
        ] {
            assert!(!valid_id(bad), "unsafe snapshot id {bad:?} must fail");
        }
    }

    #[test]
    fn checked_files_rejects_unsafe_names_symlinks_and_corrupted_blobs() {
        let dir = tempdir().unwrap();
        let payload = b"kv-bytes";
        let blob = dir.path().join("lower_kv.bin");
        fs::write(&blob, payload).unwrap();
        let digest_hex = hash(payload);

        let good = json!({
            "lower_kv.bin": {"bytes": payload.len(), "sha256": digest_hex}
        });
        let (sums, bytes) = checked_files(dir.path(), &good, true).unwrap();
        assert_eq!(bytes, payload.len() as u64);
        assert_eq!(sums["lower_kv.bin"], digest_hex);

        for bad_name in [
            "../escape",
            "sub/file.bin",
            "a\\b.bin",
            ".",
            "..",
            "manifest.json",
            "/etc/passwd",
            "",
        ] {
            let bad = json!({
                bad_name: {"bytes": payload.len(), "sha256": digest_hex}
            });
            assert!(
                checked_files(dir.path(), &bad, true).is_err(),
                "unsafe file name {bad_name:?} must be rejected"
            );
        }

        // Corrupted blob rejected on verify=true
        fs::write(&blob, b"tampered").unwrap();
        assert!(checked_files(dir.path(), &good, true).is_err());

        // Symlink entry rejected
        #[cfg(unix)]
        {
            let link = dir.path().join("link.bin");
            std::os::unix::fs::symlink(&blob, &link).unwrap();
            let sym = json!({
                "link.bin": {"bytes": 8, "sha256": hash(b"tampered")}
            });
            assert!(checked_files(dir.path(), &sym, true).is_err());
        }
    }

    #[test]
    fn record_from_row_and_branch_enforce_coverage_and_formatting() {
        let p = split_profile();
        let id18 = new_id();
        // Block-18 row cannot hold upper_kv or h30
        let mut bad_row = row_json(&id18, 18, None, "context");
        bad_row["bytes"]["upper_kv"] = json!(5);
        assert!(
            Record::from_row(
                &p,
                &bad_row,
                &id18,
                18,
                Origin {
                    messages: json!([{"role": "user", "content": "state"}]),
                    answer: String::new(),
                    boundary: "context".into(),
                    parent: None,
                    context: None,
                    promoted: false,
                    persistence: "memory".into(),
                    ttl: 60,
                },
            )
            .is_err()
        );

        // Context branch appends verbatim to first user message
        let ctx = Record::from_row(
            &p,
            &row_json(&id18, 18, None, "context"),
            &id18,
            18,
            Origin {
                messages: json!([{"role": "user", "content": "PREFIX:\n"}]),
                answer: String::new(),
                boundary: "context".into(),
                parent: None,
                context: None,
                promoted: false,
                persistence: "memory".into(),
                ttl: 60,
            },
        )
        .unwrap();
        assert_eq!(
            ctx.public(false)["capabilities"],
            json!(["continue", "promote", "inspect"])
        );
        let ctx_branch = ctx.branch("QUESTION:\nx").unwrap();
        assert_eq!(
            ctx_branch,
            json!([{"role": "user", "content": "PREFIX:\nQUESTION:\nx"}])
        );

        // Readout branch closes stub without repeating state
        let id30 = new_id();
        let ro = Record::from_row(
            &p,
            &row_json(&id30, 30, None, "readout"),
            &id30,
            30,
            Origin {
                messages: json!([{"role": "user", "content": "STATE:\ns\n\nQUESTION:\nq1"}]),
                answer: "Answer:\n".into(),
                boundary: "readout".into(),
                parent: None,
                context: None,
                promoted: false,
                persistence: "memory".into(),
                ttl: 60,
            },
        )
        .unwrap();
        assert_eq!(
            ro.public(false)["capabilities"],
            json!(["continue", "inspect"])
        );
        let ro_branch = ro.branch("QUESTION:\nq2").unwrap();
        assert_eq!(
            ro_branch,
            json!([
                {"role": "user", "content": "STATE:\ns\n\nQUESTION:\nq1"},
                {"role": "assistant", "content": "Answer:"},
                {"role": "user", "content": "QUESTION:\nq2"},
            ])
        );
    }

    #[test]
    fn store_open_rebuilds_only_marked_promotions_and_rejects_bad_manifests() {
        let dir = tempdir().unwrap();
        let p = split_profile();
        let root = dir.path().join("snaps");
        fs::create_dir_all(&root).unwrap();

        let id18 = new_id();
        let paired30 = new_id();
        write_disk_record(&root, &p, &id18, 18, None, false, 3600);
        write_disk_record(&root, &p, &paired30, 30, Some(id18.clone()), false, 3600);

        let cfg = SnapshotConfig {
            store: root.clone(),
            host_bytes: 1000,
            ..SnapshotConfig::default()
        };
        let store = Store::open(&cfg, &p).unwrap();
        assert!(store.promotion(&id18).is_none());
        assert!(store.referenced(&id18));

        let promoted30 = new_id();
        write_disk_record(&root, &p, &promoted30, 30, Some(id18.clone()), true, 3600);
        let store2 = Store::open(&cfg, &p).unwrap();
        assert_eq!(
            store2.promotion(&id18).as_deref(),
            Some(promoted30.as_str())
        );

        // Incompatible profile (full-v1 opening split18-30-v1 disk store) fails
        assert!(Store::open(&cfg, &full_profile()).is_err());

        // Missing parent fails
        let orphan_dir = tempdir().unwrap();
        let orphan_root = orphan_dir.path().join("snaps");
        let orphan_id = new_id();
        write_disk_record(
            &orphan_root,
            &p,
            &orphan_id,
            30,
            Some(new_id()),
            false,
            3600,
        );
        let orphan_cfg = SnapshotConfig {
            store: orphan_root,
            host_bytes: 1000,
            ..SnapshotConfig::default()
        };
        assert!(Store::open(&orphan_cfg, &p).is_err());

        // Non-object JSON array manifest.json is rejected (serde positional array guard)
        let arr_dir = tempdir().unwrap();
        let arr_root = arr_dir.path().join("snaps");
        let arr_id = new_id();
        let rec = write_disk_record(&arr_root, &p, &arr_id, 18, None, false, 3600);
        let rec_obj = serde_json::to_value(&rec).unwrap();
        let positional_arr: Vec<Value> = [
            "schema_version",
            "owner",
            "snapshot_id",
            "completed_blocks",
            "boundary",
            "parent",
            "context_parent",
            "promotion_of",
            "messages",
            "answer_prefix",
            "tokens",
            "persistence",
            "prompt_sha256",
            "model_sha256",
            "runtime_sha256",
            "profile",
            "n_embd",
            "created_at",
            "expires_at",
            "host_bytes",
            "layer_map",
            "dtype",
            "prompt_version",
            "files",
        ]
        .iter()
        .map(|k| rec_obj[*k].clone())
        .collect();
        fs::write(
            arr_root.join(&arr_id).join("manifest.json"),
            serde_json::to_vec(&positional_arr).unwrap(),
        )
        .unwrap();
        let arr_cfg = SnapshotConfig {
            store: arr_root,
            host_bytes: 1000,
            ..SnapshotConfig::default()
        };
        assert!(Store::open(&arr_cfg, &p).is_err());
    }
}
