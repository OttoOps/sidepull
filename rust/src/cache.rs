//! Evict specific files from the OS page cache without touching other caches.
//!
//! Mirrors `scripts/unridden/evict_file_cache.py` using safe `rustix::fs::fadvise`
//! (`POSIX_FADV_DONTNEED`) on Linux with zero `unsafe` code.

use std::{fs, io, path::Path};
#[cfg(target_os = "linux")]
use std::{fs::File, path::PathBuf};

#[derive(Clone, Debug)]
pub struct EvictSummary {
    pub files: usize,
    pub bytes: u64,
    pub before_gib: f64,
    pub after_gib: f64,
}

impl EvictSummary {
    pub fn format_line(&self) -> String {
        let gib = self.bytes as f64 / (1u64 << 30) as f64;
        format!(
            "evicted {} files, {gib:.1} GiB advised; MemAvailable {:.1} -> {:.1} GiB",
            self.files, self.before_gib, self.after_gib
        )
    }
}

/// Parse `MemAvailable` in GiB from `/proc/meminfo` text (`f64::NAN` if absent).
pub fn parse_meminfo_available_gib(content: &str) -> f64 {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:")
            && let Some(token) = rest.split_whitespace().next()
            && let Ok(kb) = token.parse::<u64>()
        {
            return kb as f64 / (1024.0 * 1024.0);
        }
    }
    f64::NAN
}

/// Available system memory in GiB from `/proc/meminfo` (`f64::NAN` if unavailable).
pub fn available_gib() -> f64 {
    match fs::read_to_string("/proc/meminfo") {
        Ok(content) => parse_meminfo_available_gib(&content),
        Err(_) => f64::NAN,
    }
}

/// Flush and advise the kernel to drop cached pages for one file, returning its size in bytes.
pub fn evict(path: &Path) -> io::Result<u64> {
    #[cfg(target_os = "linux")]
    {
        let file = File::open(path)?;
        file.sync_all()?;
        rustix::fs::fadvise(&file, 0, None, rustix::fs::Advice::DontNeed)
            .map_err(io::Error::from)?;
        Ok(file.metadata()?.len())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "page cache eviction via posix_fadvise is only supported on Linux",
        ))
    }
}

#[cfg(target_os = "linux")]
fn collect_files(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(meta) = fs::symlink_metadata(root) else {
        return;
    };
    let file_type = meta.file_type();
    if file_type.is_symlink() {
        if root.is_file() {
            out.push(root.to_path_buf());
        }
        return;
    }
    if file_type.is_file() {
        out.push(root.to_path_buf());
        return;
    }
    if !file_type.is_dir() {
        return;
    }
    let entries = match fs::read_dir(root) {
        Ok(entries) => entries,
        Err(err) => {
            eprintln!("skip {}: {err}", root.display());
            return;
        }
    };
    let mut children = Vec::new();
    for entry in entries {
        match entry {
            Ok(item) => children.push(item.path()),
            Err(err) => eprintln!("skip {}: {err}", root.display()),
        }
    }
    children.sort();
    for child in children {
        collect_files(&child, out);
    }
}

/// Recursively walk `paths`, evict every regular file from the page cache, skip unreadable
/// files with stderr warnings, and print the summary line to stdout.
pub fn evict_paths<P: AsRef<Path>>(paths: &[P]) -> io::Result<EvictSummary> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = paths;
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "page cache eviction via posix_fadvise is only supported on Linux",
        ));
    }
    #[cfg(target_os = "linux")]
    {
        if paths.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "at least one path is required",
            ));
        }
        let before_gib = available_gib();
        let mut files = 0usize;
        let mut bytes = 0u64;
        for raw in paths {
            let mut targets = Vec::new();
            collect_files(raw.as_ref(), &mut targets);
            for target in targets {
                match evict(&target) {
                    Ok(size) => {
                        bytes = bytes.saturating_add(size);
                        files += 1;
                    }
                    Err(err) => {
                        eprintln!("skip {}: {err}", target.display());
                    }
                }
            }
        }
        let after_gib = available_gib();
        let summary = EvictSummary {
            files,
            bytes,
            before_gib,
            after_gib,
        };
        println!("{}", summary.format_line());
        Ok(summary)
    }
}
