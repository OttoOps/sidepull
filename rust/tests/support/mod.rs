//! Shared pure-Rust fixture worker installation helpers for integration tests.

#![allow(dead_code)]

use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io,
    path::Path,
    sync::OnceLock,
};

pub fn fixture_worker_bin() -> &'static Path {
    Path::new(env!("CARGO_BIN_EXE_sidepull-fixture-worker"))
}

pub fn fixture_worker_sha256() -> &'static str {
    static HASH: OnceLock<String> = OnceLock::new();
    HASH.get_or_init(|| {
        let mut file = File::open(fixture_worker_bin()).expect("open sidepull-fixture-worker");
        let mut hasher = Sha256::new();
        io::copy(&mut file, &mut hasher).expect("hash sidepull-fixture-worker");
        format!("{:x}", hasher.finalize())
    })
}

pub fn install_fixture_worker(dest: &Path) {
    let src = fixture_worker_bin();
    if fs::hard_link(src, dest).is_err() {
        fs::copy(src, dest).expect("copy sidepull-fixture-worker");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(dest, fs::Permissions::from_mode(0o700))
                .expect("chmod copied fixture worker");
        }
    }
}
