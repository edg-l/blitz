//! What the unit tests share.

use std::process::Command;

/// Whether a tool is on the `PATH`. A test that needs a missing one is skipped.
pub(crate) fn has_tool(name: &str) -> bool {
    Command::new("which")
        .arg(name)
        .output()
        .is_ok_and(|o| o.status.success())
}
