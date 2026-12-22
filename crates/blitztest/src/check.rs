use crate::directive::{CheckKind, CheckPattern};

#[derive(Debug)]
pub struct CheckError {
    pub message: String,
    pub check_line: usize,
    pub pattern: String,
}

impl std::fmt::Display for CheckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "check line {}: {} (pattern: '{}')",
            self.check_line, self.message, self.pattern
        )
    }
}

/// Format a context snippet showing lines around a search position.
/// `pos` is the 0-based line index where the search starts.
fn format_context(lines: &[&str], pos: usize) -> String {
    let start = pos.saturating_sub(3);
    let end = (pos + 3).min(lines.len());
    let mut s = String::from("  output near search start:\n");
    for (i, line) in lines.iter().enumerate().take(end).skip(start) {
        let marker = if i == pos {
            "  <-- search starts here"
        } else {
            ""
        };
        s.push_str(&format!("    {}: {}{}\n", i + 1, line, marker));
    }
    s
}

/// Run CHECK directives against output text.
pub fn run_checks(output: &str, checks: &[&CheckPattern]) -> Result<(), CheckError> {
    let lines: Vec<&str> = output.lines().collect();
    // The first line no directive has claimed yet.
    let mut pos: usize = 0;
    let mut idx = 0;
    while idx < checks.len() {
        let check = checks[idx];
        let mut used = 1;
        match &check.kind {
            CheckKind::Check => pos = find_from(&lines, pos, check, "CHECK")?,
            CheckKind::CheckLabel => pos = find_from(&lines, pos, check, "CHECK-LABEL")?,
            CheckKind::CheckNext => {
                check_next(&lines, pos, check)?;
                pos += 1;
            }
            CheckKind::CheckNot => {
                let end = find_next_positive_check_end(checks, idx, &lines, pos);
                check_not(&lines[..end], pos, check)?;
            }
            CheckKind::CheckCount { n } => check_count(&lines[pos..], *n, check)?,
            CheckKind::CheckDag => {
                let is_dag = |c: &&&CheckPattern| matches!(c.kind, CheckKind::CheckDag);
                used = checks[idx..].iter().take_while(is_dag).count();
                pos = check_dag(&lines, pos, &checks[idx..idx + used])?;
            }
            CheckKind::CheckSame => check_same(&lines, pos, check)?,
        }
        idx += used;
    }
    Ok(())
}

fn failure(check: &CheckPattern, message: String) -> CheckError {
    CheckError {
        message,
        check_line: check.line_no,
        pattern: check.raw.clone(),
    }
}

/// Returns the line after the first match at or after `pos`.
fn find_from(
    lines: &[&str],
    pos: usize,
    check: &CheckPattern,
    directive: &str,
) -> Result<usize, CheckError> {
    let mut rest = lines[pos..].iter();
    match rest.position(|line| check.regex.is_match(line)) {
        Some(offset) => Ok(pos + offset + 1),
        None => {
            let context = format_context(lines, pos);
            let line = pos + 1;
            let message = format!("{directive}: pattern not found after line {line}\n{context}");
            Err(failure(check, message))
        }
    }
}

fn check_next(lines: &[&str], pos: usize, check: &CheckPattern) -> Result<(), CheckError> {
    let Some(line) = lines.get(pos) else {
        return Err(failure(check, "CHECK-NEXT: no more output lines".into()));
    };
    if check.regex.is_match(line) {
        return Ok(());
    }
    let at = pos + 1;
    let message = format!("CHECK-NEXT: expected on next line (line {at}), got: '{line}'");
    Err(failure(check, message))
}

/// Fails when a line from `pos` on matches.
fn check_not(lines: &[&str], pos: usize, check: &CheckPattern) -> Result<(), CheckError> {
    let mut rest = lines.iter().enumerate().skip(pos);
    match rest.find(|(_, line)| check.regex.is_match(line)) {
        None => Ok(()),
        Some((i, line)) => {
            let at = i + 1;
            let message =
                format!("CHECK-NOT: pattern found but should not be present (line {at}): '{line}'");
            Err(failure(check, message))
        }
    }
}

fn check_count(rest: &[&str], n: usize, check: &CheckPattern) -> Result<(), CheckError> {
    let count = rest.iter().filter(|l| check.regex.is_match(l)).count();
    if count == n {
        return Ok(());
    }
    let message = format!("CHECK-COUNT-{n}: expected {n} occurrences but found {count}");
    Err(failure(check, message))
}

/// Matches a run of CHECK-DAG directives in any order, each on a line of its own.
/// Returns the line after the last one matched.
fn check_dag(lines: &[&str], pos: usize, group: &[&CheckPattern]) -> Result<usize, CheckError> {
    let mut used = vec![false; lines.len()];
    let mut end = pos;
    for check in group {
        let found = (pos..lines.len()).find(|&i| !used[i] && check.regex.is_match(lines[i]));
        let Some(at) = found else {
            let message = "CHECK-DAG: pattern not found in remaining output".into();
            return Err(failure(check, message));
        };
        used[at] = true;
        end = end.max(at + 1);
    }
    Ok(end)
}

fn check_same(lines: &[&str], pos: usize, check: &CheckPattern) -> Result<(), CheckError> {
    let Some(before) = pos.checked_sub(1) else {
        let message = "CHECK-SAME: no previous line to match against".into();
        return Err(failure(check, message));
    };
    let line = lines[before];
    if check.regex.is_match(line) {
        return Ok(());
    }
    let message = format!(
        "CHECK-SAME: pattern not found on line {pos} (same line as previous check): '{line}'"
    );
    Err(failure(check, message))
}

/// Find the end of the scan range for CHECK-NOT: the line where the next
/// Check or CheckLabel would match, or the end of the output.
fn find_next_positive_check_end(
    checks: &[&CheckPattern],
    current_idx: usize,
    lines: &[&str],
    pos: usize,
) -> usize {
    // Look for the next Check or CheckLabel after current_idx
    for check in &checks[current_idx + 1..] {
        if matches!(check.kind, CheckKind::Check | CheckKind::CheckLabel) {
            // Find where this check would match
            if let Some(offset) = lines[pos..]
                .iter()
                .position(|line| check.regex.is_match(line))
            {
                return pos + offset;
            }
        }
    }
    lines.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use regex::Regex;

    fn make_check(kind: CheckKind, raw: &str, line_no: usize) -> CheckPattern {
        CheckPattern {
            kind,
            raw: raw.to_string(),
            regex: Regex::new(&regex::escape(raw)).unwrap(),
            line_no,
        }
    }

    fn as_refs(checks: &[CheckPattern]) -> Vec<&CheckPattern> {
        checks.iter().collect()
    }

    #[test]
    fn check_finds_substring() {
        let output = "line1\nline2 hello world\nline3\n";
        let checks = vec![make_check(CheckKind::Check, "hello", 1)];
        assert!(run_checks(output, &as_refs(&checks)).is_ok());
    }

    #[test]
    fn check_not_found() {
        let output = "line1\nline2\nline3\n";
        let checks = vec![make_check(CheckKind::Check, "missing", 1)];
        assert!(run_checks(output, &as_refs(&checks)).is_err());
    }

    #[test]
    fn check_next_passes_on_adjacent() {
        let output = "alpha\nbeta\ngamma\n";
        let checks = vec![
            make_check(CheckKind::Check, "alpha", 1),
            make_check(CheckKind::CheckNext, "beta", 2),
        ];
        assert!(run_checks(output, &as_refs(&checks)).is_ok());
    }

    #[test]
    fn check_next_fails_on_non_adjacent() {
        let output = "alpha\nfiller\nbeta\n";
        let checks = vec![
            make_check(CheckKind::Check, "alpha", 1),
            make_check(CheckKind::CheckNext, "beta", 2),
        ];
        assert!(run_checks(output, &as_refs(&checks)).is_err());
    }

    #[test]
    fn check_not_fails_when_pattern_present() {
        let output = "good\nbad\ngood\n";
        let checks = vec![make_check(CheckKind::CheckNot, "bad", 1)];
        assert!(run_checks(output, &as_refs(&checks)).is_err());
    }

    #[test]
    fn check_not_passes_when_absent() {
        let output = "good\nfine\ngreat\n";
        let checks = vec![make_check(CheckKind::CheckNot, "bad", 1)];
        assert!(run_checks(output, &as_refs(&checks)).is_ok());
    }

    #[test]
    fn check_label_resets_position() {
        let output = "header1\nalpha\nheader2\nbeta\n";
        let checks = vec![
            make_check(CheckKind::CheckLabel, "header2", 1),
            make_check(CheckKind::Check, "beta", 2),
        ];
        assert!(run_checks(output, &as_refs(&checks)).is_ok());
    }

    // CHECK-COUNT tests

    #[test]
    fn check_count_passes_exact() {
        let output = "call foo\ncall bar\ncall baz\n";
        let checks = vec![make_check(CheckKind::CheckCount { n: 3 }, "call", 1)];
        assert!(run_checks(output, &as_refs(&checks)).is_ok());
    }

    #[test]
    fn check_count_fails_too_few() {
        let output = "call foo\ncall bar\n";
        let checks = vec![make_check(CheckKind::CheckCount { n: 3 }, "call", 1)];
        let err = run_checks(output, &as_refs(&checks)).unwrap_err();
        assert!(err.message.contains("expected 3 occurrences but found 2"));
    }

    #[test]
    fn check_count_fails_too_many() {
        let output = "call foo\ncall bar\ncall baz\ncall qux\n";
        let checks = vec![make_check(CheckKind::CheckCount { n: 3 }, "call", 1)];
        let err = run_checks(output, &as_refs(&checks)).unwrap_err();
        assert!(err.message.contains("expected 3 occurrences but found 4"));
    }

    // CHECK-DAG tests

    #[test]
    fn check_dag_passes_any_order() {
        // Patterns appear in reverse order in the output.
        let output = "line1\npattern_b\npattern_a\nline4\n";
        let checks = vec![
            make_check(CheckKind::CheckDag, "pattern_a", 1),
            make_check(CheckKind::CheckDag, "pattern_b", 2),
        ];
        assert!(run_checks(output, &as_refs(&checks)).is_ok());
    }

    #[test]
    fn check_dag_fails_missing() {
        let output = "line1\npattern_a\nline3\n";
        let checks = vec![
            make_check(CheckKind::CheckDag, "pattern_a", 1),
            make_check(CheckKind::CheckDag, "pattern_missing", 2),
        ];
        assert!(run_checks(output, &as_refs(&checks)).is_err());
    }

    // CHECK-SAME tests

    #[test]
    fn check_same_passes() {
        let output = "hello world\nother line\n";
        let checks = vec![
            make_check(CheckKind::Check, "hello", 1),
            make_check(CheckKind::CheckSame, "world", 2),
        ];
        assert!(run_checks(output, &as_refs(&checks)).is_ok());
    }

    #[test]
    fn check_same_fails() {
        let output = "hello\nworld\n";
        let checks = vec![
            make_check(CheckKind::Check, "hello", 1),
            make_check(CheckKind::CheckSame, "world", 2),
        ];
        // "hello" is on line 1, "world" is on line 2. CHECK-SAME checks line 1.
        let err = run_checks(output, &as_refs(&checks)).unwrap_err();
        assert!(err.message.contains("CHECK-SAME"));
    }
}
