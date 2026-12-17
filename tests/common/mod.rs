//! Helpers shared by the CLI integration tests.

// Each test crate compiles its own copy and uses only part of it.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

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

/// Runs to success; its stdout.
pub fn run(cmd: &mut Command) -> String {
    let out = cmd.output().unwrap();
    assert!(
        out.status.success(),
        "duello failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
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
