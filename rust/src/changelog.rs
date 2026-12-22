//! Extract the release notes for a single version from `CHANGELOG.md`.
//!
//! Pure-Rust port of `.github/scripts/changelog_notes.py` with zero external
//! dependencies and byte-for-byte parity across Python `splitlines()`, Unicode
//! whitespace trimming, heading matching, compare URL footers, and error cases.

use crate::snapshots::deliberation::{
    is_python_whitespace, python_splitlines, trim_python_whitespace,
};
use std::{fmt, fs, io, path::Path};

#[derive(Debug)]
pub enum ChangelogError {
    EmptyVersion,
    MissingSection(String),
    EmptySection(String),
    Io(io::Error),
}

impl fmt::Display for ChangelogError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyVersion => f.write_str("version must not be empty"),
            Self::MissingSection(version) => {
                write!(f, "no CHANGELOG section found for version {version}")
            }
            Self::EmptySection(version) => {
                write!(f, "CHANGELOG section for version {version} is empty")
            }
            Self::Io(err) => fmt::Display::fmt(err, f),
        }
    }
}

impl std::error::Error for ChangelogError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for ChangelogError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

pub type Result<T> = std::result::Result<T, ChangelogError>;

/// Match `(?:\s+-\s+.*)?\s*$` on a single line already stripped of line breaks.
fn matches_heading_suffix(rest: &str) -> bool {
    let after_ws = rest.trim_start_matches(is_python_whitespace);
    if after_ws.is_empty() {
        return true;
    }
    if after_ws.len() == rest.len() {
        return false;
    }
    let Some(after_dash) = after_ws.strip_prefix('-') else {
        return false;
    };
    after_dash.chars().next().is_some_and(is_python_whitespace)
}

/// Match Python regex:
/// `^## \[?v?<re.escape(clean_version)>\]?(?:\((?P<url>[^)]+)\))?(?:\s+-\s+.*)?\s*$`
///
/// Tries optional tokens in Python's greedy left-to-right order so any literal
/// `clean_version` (including ones starting with `[` or `v`) behaves identically.
fn match_heading<'a>(line: &'a str, clean_version: &str) -> Option<Option<&'a str>> {
    let after_hashes = line.strip_prefix("## ")?;
    for open_bracket in [true, false] {
        let after_open = if open_bracket {
            match after_hashes.strip_prefix('[') {
                Some(rest) => rest,
                None => continue,
            }
        } else {
            after_hashes
        };
        for leading_v in [true, false] {
            let after_v = if leading_v {
                match after_open.strip_prefix('v') {
                    Some(rest) => rest,
                    None => continue,
                }
            } else {
                after_open
            };
            let Some(after_ver) = after_v.strip_prefix(clean_version) else {
                continue;
            };
            for close_bracket in [true, false] {
                let after_close = if close_bracket {
                    match after_ver.strip_prefix(']') {
                        Some(rest) => rest,
                        None => continue,
                    }
                } else {
                    after_ver
                };
                if let Some(after_lparen) = after_close.strip_prefix('(')
                    && let Some(close_idx) = after_lparen.find(')')
                    && close_idx > 0
                {
                    let url = &after_lparen[..close_idx];
                    let suffix = &after_lparen[close_idx + 1..];
                    if matches_heading_suffix(suffix) {
                        return Some(Some(url));
                    }
                }
                if matches_heading_suffix(after_close) {
                    return Some(None);
                }
            }
        }
    }
    None
}

/// Match Python regex `^##\s+`.
fn is_next_section(line: &str) -> bool {
    line.strip_prefix("##")
        .and_then(|rest| rest.chars().next())
        .is_some_and(is_python_whitespace)
}

/// Extract the release notes section for `version` from `changelog` text.
pub fn extract_notes(changelog: &str, version: &str) -> Result<String> {
    let clean_version = version.strip_prefix('v').unwrap_or(version);
    if clean_version.is_empty() {
        return Err(ChangelogError::EmptyVersion);
    }

    let lines = python_splitlines(changelog);
    let mut start_idx: Option<usize> = None;
    let mut compare_url: Option<&str> = None;

    for (idx, line) in lines.iter().enumerate() {
        if let Some(url) = match_heading(line, clean_version) {
            start_idx = Some(idx + 1);
            compare_url = url;
            break;
        }
    }

    let Some(start) = start_idx else {
        return Err(ChangelogError::MissingSection(clean_version.to_owned()));
    };

    let mut body_lines: Vec<&str> = Vec::new();
    for &line in &lines[start..] {
        if is_next_section(line) {
            break;
        }
        body_lines.push(line);
    }

    let joined = body_lines.join("\n");
    let body = trim_python_whitespace(&joined);
    if body.is_empty() {
        return Err(ChangelogError::EmptySection(clean_version.to_owned()));
    }

    if let Some(url) = compare_url {
        Ok(format!("{body}\n\n**Full Changelog**: {url}\n"))
    } else {
        Ok(format!("{body}\n"))
    }
}

/// Read `path` as UTF-8 and extract release notes for `version`.
pub fn extract_notes_from_file(path: &Path, version: &str) -> Result<String> {
    let text = fs::read_to_string(path)?;
    extract_notes(&text, version)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_bracketed_heading_with_compare_url_and_date() {
        let md = "\
# Changelog

## [Unreleased]

## [0.8.0](https://example.invalid/compare/v0.7.0...v0.8.0) - 2026-12-22

### Added

- first item

### Fixed

- second item

## [0.7.0](https://example.invalid/compare/v0.6.1...v0.7.0) - 2026-12-21

- older
";
        let expected = "\
### Added

- first item

### Fixed

- second item

**Full Changelog**: https://example.invalid/compare/v0.7.0...v0.8.0
";
        assert_eq!(extract_notes(md, "0.8.0").unwrap(), expected);
        assert_eq!(extract_notes(md, "v0.8.0").unwrap(), expected);
    }

    #[test]
    fn extracts_unbracketed_heading_without_url_or_date() {
        let md = "## v1.2.3\n\n- note\n\n## 1.2.2\n- prev\n";
        assert_eq!(extract_notes(md, "1.2.3").unwrap(), "- note\n");
        assert_eq!(extract_notes(md, "v1.2.3").unwrap(), "- note\n");
    }

    #[test]
    fn handles_crlf_unicode_line_breaks_and_nested_headings() {
        let md = "## [2.0.0](https://example.invalid/c) - 2026-01-01\r\n\r\n### Sub\r\n- a\r- b\u{2028}- c\r\n##\t1.0.0\r\n- old\r\n";
        assert_eq!(
            extract_notes(md, "2.0.0").unwrap(),
            "### Sub\n- a\n- b\n- c\n\n**Full Changelog**: https://example.invalid/c\n"
        );
    }

    #[test]
    fn rejects_empty_version_missing_section_and_empty_section() {
        assert!(matches!(
            extract_notes("## 1.0.0\n- x\n", ""),
            Err(ChangelogError::EmptyVersion)
        ));
        assert!(matches!(
            extract_notes("## 1.0.0\n- x\n", "v"),
            Err(ChangelogError::EmptyVersion)
        ));
        assert!(matches!(
            extract_notes("## 1.0.0\n- x\n", "2.0.0"),
            Err(ChangelogError::MissingSection(v)) if v == "2.0.0"
        ));
        assert!(matches!(
            extract_notes("## [Unreleased]\n\n## 1.0.0\n- x\n", "Unreleased"),
            Err(ChangelogError::EmptySection(v)) if v == "Unreleased"
        ));
    }

    #[test]
    fn rejects_prefix_and_regex_metacharacter_near_matches() {
        let md = "## 1x2x3\n- wrong\n## 1.2.30\n- wrong\n## 1.2.3\n- right\n";
        assert_eq!(extract_notes(md, "1.2.3").unwrap(), "- right\n");
        assert!(matches!(
            extract_notes("## 1.2.30\n- wrong\n", "1.2.3"),
            Err(ChangelogError::MissingSection(_))
        ));
        assert!(matches!(
            extract_notes("### 1.2.3\n- not h2\n", "1.2.3"),
            Err(ChangelogError::MissingSection(_))
        ));
    }

    #[test]
    fn strips_only_one_leading_v_and_matches_first_duplicate() {
        assert_eq!(
            extract_notes("## v1.0\n- first\n## v1.0\n- second\n", "vv1.0").unwrap(),
            "- first\n"
        );
        assert!(matches!(
            extract_notes("## 1.0\n- plain\n", "vv1.0"),
            Err(ChangelogError::MissingSection(v)) if v == "v1.0"
        ));
    }
}
