//! Helpers shared by the CLI integration tests.

// Each test crate compiles its own copy and uses only part of it.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

/// Flags for a cosolute contact term, ε = 0.05 at 1 M.
pub const CONTACT: [&str; 4] = ["--contact-epsilon", "0.05", "--contact-molarity", "1"];

/// A cppm homodimer scan with contact areas (`contact`), or without (`homo`).
pub fn fixture(case: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/scan")
        .join(case)
        .join("scan.duello.zip")
}

pub fn bundle(path: &Path) -> duello::bundle::Bundle {
    duello::bundle::Bundle::from_zip(&std::fs::read(path).unwrap()).unwrap()
}

pub fn load(path: &Path) -> duello::archive::ScanArchive {
    bundle(path).scan.unwrap()
}

pub fn example(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join(rel)
}

/// Fresh per-test dir; unique per process so concurrent runs don't clobber each other.
pub fn workdir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("duello_{name}_{}", std::process::id()));
    std::fs::remove_dir_all(&dir).ok();
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

pub fn duello(dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_duello"));
    cmd.current_dir(dir);
    cmd
}

fn succeeds(cmd: &mut Command) -> std::process::Output {
    let out = cmd.output().unwrap();
    assert!(
        out.status.success(),
        "duello failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

/// Runs to success; its stdout.
pub fn run(cmd: &mut Command) -> String {
    String::from_utf8(succeeds(cmd).stdout).unwrap()
}

/// Runs to success; its log, which goes to stderr.
pub fn logs(cmd: &mut Command) -> String {
    // Info lines are asserted on, whatever the caller's RUST_LOG.
    String::from_utf8(succeeds(cmd.env("RUST_LOG", "info")).stderr).unwrap()
}

/// The `source` session saved to `dir` with `edit` applied.
pub fn session_with(
    dir: &Path,
    source: &Path,
    edit: impl FnOnce(&mut duello::bundle::Bundle),
) -> PathBuf {
    let mut saved = bundle(source);
    edit(&mut saved);
    let session = dir.join("session.duello.zip");
    let zip = saved.to_zip(&duello::bundle::Extracts::default()).unwrap();
    std::fs::write(&session, zip).unwrap();
    session
}

/// Runs to failure; its stderr.
pub fn fails(cmd: &mut Command) -> String {
    let out = cmd.output().unwrap();
    assert!(!out.status.success(), "duello should have failed");
    String::from_utf8(out.stderr).unwrap()
}

/// Gzip-compressed text, decoded.
pub fn gunzip(bytes: &[u8]) -> String {
    use std::io::Read;
    let mut text = String::new();
    flate2::read::GzDecoder::new(bytes)
        .read_to_string(&mut text)
        .unwrap();
    text
}

/// `got` within relative `tol` of `want`.
pub fn rel_close(got: f64, want: f64, tol: f64) -> bool {
    got == want || (got - want).abs() <= tol * got.abs().max(want.abs())
}
