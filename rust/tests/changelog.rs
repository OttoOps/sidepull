//! Integration tests for `sidepull::changelog` and `sidepull changelog-notes`.
//!
//! Pure-Rust, CPU-only, zero Python files required.

use sidepull::changelog::{ChangelogError, extract_notes, extract_notes_from_file};
use std::{fs, path::Path, process::Command};
use tempfile::tempdir;

fn sidepull_bin() -> &'static str {
    env!("CARGO_BIN_EXE_sidepull")
}

#[test]
fn heading_variants_brackets_v_prefix_urls_and_dates() {
    let md = "\
# Changelog

## [0.8.0](https://example.invalid/compare/v0.7.0...v0.8.0) - 2026-12-22

### Added
- linked bracketed with date

## [v0.7.0](https://example.invalid/compare/v0.6.0...v0.7.0)
- linked bracketed with v and no date

## v0.6.0(https://example.invalid/compare/v0.5.0...v0.6.0) - 2026-12-19
- unbracketed with v, url, and date

## 0.5.0 - 2026-12-17
- unbracketed plain with date

## [0.4.0] - 2026-09-23
- bracketed plain with date

## 0.3.0
- unbracketed bare

## [0.2.0]   
- bracketed with trailing spaces

## 0.1.0 - notes - with - extra dashes
- final section at EOF
";

    assert_eq!(
        extract_notes(md, "0.8.0").unwrap(),
        "### Added\n- linked bracketed with date\n\n**Full Changelog**: https://example.invalid/compare/v0.7.0...v0.8.0\n"
    );
    assert_eq!(
        extract_notes(md, "v0.8.0").unwrap(),
        extract_notes(md, "0.8.0").unwrap()
    );
    assert_eq!(
        extract_notes(md, "0.7.0").unwrap(),
        "- linked bracketed with v and no date\n\n**Full Changelog**: https://example.invalid/compare/v0.6.0...v0.7.0\n"
    );
    assert_eq!(
        extract_notes(md, "v0.7.0").unwrap(),
        extract_notes(md, "0.7.0").unwrap()
    );
    assert_eq!(
        extract_notes(md, "0.6.0").unwrap(),
        "- unbracketed with v, url, and date\n\n**Full Changelog**: https://example.invalid/compare/v0.5.0...v0.6.0\n"
    );
    assert_eq!(
        extract_notes(md, "0.5.0").unwrap(),
        "- unbracketed plain with date\n"
    );
    assert_eq!(
        extract_notes(md, "v0.4.0").unwrap(),
        "- bracketed plain with date\n"
    );
    assert_eq!(extract_notes(md, "0.3.0").unwrap(), "- unbracketed bare\n");
    assert_eq!(
        extract_notes(md, "0.2.0").unwrap(),
        "- bracketed with trailing spaces\n"
    );
    assert_eq!(
        extract_notes(md, "0.1.0").unwrap(),
        "- final section at EOF\n"
    );
}

#[test]
fn prerelease_build_metadata_regex_escaping_and_near_misses() {
    let md = "\
## 1.2.3-rc.1+abc.42
- prerelease body

## 1x2x3
- regex dot trap

## 12.0.10
- suffix near miss

## 1.2.30
- extra digit near miss

### 1.0.0
- h3 is not h2

##1.0.0
- missing space after hashes

##  1.0.0
- double space after hashes

## [1.0.0]()
- empty url parens

## [1.0.0](https://example.invalid/a)(b)
- trailing junk after url

## 1.0.0 -2026-01-01
- missing space after dash

## 1.0.0- 2026-01-01
- missing space before dash

## 1.0.0 -
- trailing dash without whitespace
";

    assert_eq!(
        extract_notes(md, "1.2.3-rc.1+abc.42").unwrap(),
        "- prerelease body\n"
    );
    assert_eq!(
        extract_notes(md, "v1.2.3-rc.1+abc.42").unwrap(),
        "- prerelease body\n"
    );

    for missing in ["1.2.3", "1.2", "12.0.1", "1.0.0"] {
        let err = extract_notes(md, missing).unwrap_err();
        assert!(
            matches!(err, ChangelogError::MissingSection(ref v) if v == missing),
            "version={missing} err={err}"
        );
    }
}

#[test]
fn nested_headings_crlf_unicode_line_breaks_and_duplicate_sections() {
    let crlf_md = concat!(
        "# Changelog\r\n",
        "\r\n",
        "## [2.0.0](https://example.invalid/c) - 2026-01-01\r\n",
        "\r\n",
        "### Added\r\n",
        "- item 1\r\n",
        "#### Details\r\n",
        "- item 2 with unicode: caf\u{00E9}\r\n",
        "##1.9.9 stays inside body\r\n",
        "##\r\n",
        "##\t1.0.0\r\n",
        "- stopped at tab h2\r\n",
    );
    assert_eq!(
        extract_notes(crlf_md, "2.0.0").unwrap(),
        "### Added\n- item 1\n#### Details\n- item 2 with unicode: caf\u{00E9}\n##1.9.9 stays inside body\n##\n\n**Full Changelog**: https://example.invalid/c\n"
    );

    // All Python splitlines() separators normalize to `\n` in joined body.
    let exotic = "## 3.0.0\r\r\n\u{000B}- a\u{000C}- b\u{001C}- c\u{001D}- d\u{001E}- e\u{0085}- f\u{2028}- g\u{2029}- h\u{00A0}\u{3000}\n## 2.0.0\n- old\n";
    assert_eq!(
        extract_notes(exotic, "3.0.0").unwrap(),
        "- a\n- b\n- c\n- d\n- e\n- f\n- g\n- h\n"
    );

    // Duplicate heading returns only the first matching section.
    let dup = "## 1.0.0\n- first\n## 1.0.0\n- second\n";
    assert_eq!(extract_notes(dup, "1.0.0").unwrap(), "- first\n");
}

#[test]
fn empty_version_empty_section_and_missing_file_errors() {
    let md = "## [Unreleased]\n\n   \t\u{00A0}\n## 1.0.0\n\n## 0.9.0\n- ok\n";

    assert!(matches!(
        extract_notes(md, ""),
        Err(ChangelogError::EmptyVersion)
    ));
    assert!(matches!(
        extract_notes(md, "v"),
        Err(ChangelogError::EmptyVersion)
    ));
    assert!(matches!(
        extract_notes(md, "Unreleased"),
        Err(ChangelogError::EmptySection(v)) if v == "Unreleased"
    ));
    assert!(matches!(
        extract_notes(md, "1.0.0"),
        Err(ChangelogError::EmptySection(v)) if v == "1.0.0"
    ));
    assert!(matches!(
        extract_notes(md, "9.9.9"),
        Err(ChangelogError::MissingSection(v)) if v == "9.9.9"
    ));

    let dir = tempdir().unwrap();
    let missing = dir.path().join("does-not-exist.md");
    assert!(matches!(
        extract_notes_from_file(&missing, "1.0.0"),
        Err(ChangelogError::Io(_))
    ));
}

#[test]
fn cli_stdout_and_exit_codes_exact_contract() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("CHANGELOG.md");
    fs::write(
        &path,
        concat!(
            "## [Unreleased]\r\n",
            "\r\n",
            "## [1.2.0](https://example.invalid/compare/v1.1.0...v1.2.0) - 2026-12-22\r\n",
            "\r\n",
            "### Added\r\n",
            "- hello\r\n",
            "\r\n",
            "## 1.1.0 - 2026-12-21\r\n",
            "- plain\r\n",
            "\r\n",
            "## 1.0.0\r\n",
            "\r\n",
        ),
    )
    .unwrap();

    // Success with compare URL (both bare and v-prefixed)
    for version in ["1.2.0", "v1.2.0"] {
        let out = Command::new(sidepull_bin())
            .arg("changelog-notes")
            .arg(&path)
            .arg(version)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(0));
        assert!(out.stderr.is_empty());
        assert_eq!(
            String::from_utf8(out.stdout).unwrap(),
            "### Added\n- hello\n\n**Full Changelog**: https://example.invalid/compare/v1.1.0...v1.2.0\n"
        );
    }

    // Success without compare URL: single trailing newline, no Full Changelog footer
    let plain = Command::new(sidepull_bin())
        .arg("changelog-notes")
        .arg(&path)
        .arg("1.1.0")
        .output()
        .unwrap();
    assert_eq!(plain.status.code(), Some(0));
    assert!(plain.stderr.is_empty());
    assert_eq!(String::from_utf8(plain.stdout).unwrap(), "- plain\n");

    // All failure cases exit 1 with empty stdout and diagnostic stderr
    for bad_version in ["", "v", "Unreleased", "1.0.0", "9.9.9"] {
        let err = Command::new(sidepull_bin())
            .arg("changelog-notes")
            .arg(&path)
            .arg(bad_version)
            .output()
            .unwrap();
        assert_eq!(err.status.code(), Some(1), "version={bad_version:?}");
        assert!(
            err.stdout.is_empty(),
            "version={bad_version:?} stdout={:?}",
            String::from_utf8_lossy(&err.stdout)
        );
        assert!(
            !err.stderr.is_empty(),
            "version={bad_version:?} expected diagnostic on stderr"
        );
    }

    // Missing file exits 1 with empty stdout
    let missing = Command::new(sidepull_bin())
        .arg("changelog-notes")
        .arg(dir.path().join("missing.md"))
        .arg("1.2.0")
        .output()
        .unwrap();
    assert_eq!(missing.status.code(), Some(1));
    assert!(missing.stdout.is_empty());
    assert!(!missing.stderr.is_empty());
}

#[test]
fn cli_extracts_all_repository_changelog_releases() {
    let changelog = Path::new(env!("CARGO_MANIFEST_DIR")).join("CHANGELOG.md");

    // Releases with compare URLs
    for (ver, expected_url) in [
        (
            "0.8.0",
            "https://github.com/OttoOps/sidepull/compare/v0.7.0...v0.8.0",
        ),
        (
            "0.7.0",
            "https://github.com/OttoOps/unridden/compare/v0.6.1...v0.7.0",
        ),
        (
            "0.6.1",
            "https://github.com/OttoOps/unridden/compare/v0.6.0...v0.6.1",
        ),
        (
            "0.6.0",
            "https://github.com/OttoOps/unridden/compare/v0.5.0...v0.6.0",
        ),
    ] {
        let bare = Command::new(sidepull_bin())
            .arg("changelog-notes")
            .arg(&changelog)
            .arg(ver)
            .output()
            .unwrap();
        let prefixed = Command::new(sidepull_bin())
            .arg("changelog-notes")
            .arg(&changelog)
            .arg(format!("v{ver}"))
            .output()
            .unwrap();
        assert_eq!(bare.status.code(), Some(0), "ver={ver}");
        assert_eq!(prefixed.status.code(), Some(0), "ver=v{ver}");
        assert_eq!(bare.stdout, prefixed.stdout, "ver={ver}");
        let notes = String::from_utf8(bare.stdout).unwrap();
        assert!(
            notes.ends_with(&format!("\n\n**Full Changelog**: {expected_url}\n")),
            "ver={ver} notes tail={:?}",
            &notes[notes.len().saturating_sub(120)..]
        );
    }

    // Releases without compare URLs
    for ver in ["0.5.0", "0.4.0", "0.3.0", "0.2.0", "0.1.0"] {
        let bare = Command::new(sidepull_bin())
            .arg("changelog-notes")
            .arg(&changelog)
            .arg(ver)
            .output()
            .unwrap();
        let prefixed = Command::new(sidepull_bin())
            .arg("changelog-notes")
            .arg(&changelog)
            .arg(format!("v{ver}"))
            .output()
            .unwrap();
        assert_eq!(bare.status.code(), Some(0), "ver={ver}");
        assert_eq!(prefixed.status.code(), Some(0), "ver=v{ver}");
        assert_eq!(bare.stdout, prefixed.stdout, "ver={ver}");
        let notes = String::from_utf8(bare.stdout).unwrap();
        assert!(notes.ends_with('\n') && !notes.ends_with("\n\n"));
        assert!(!notes.contains("**Full Changelog**:"));
    }

    // Empty Unreleased section fails with exit 1 and empty stdout
    let unreleased = Command::new(sidepull_bin())
        .arg("changelog-notes")
        .arg(&changelog)
        .arg("Unreleased")
        .output()
        .unwrap();
    assert_eq!(unreleased.status.code(), Some(1));
    assert!(unreleased.stdout.is_empty());
}
