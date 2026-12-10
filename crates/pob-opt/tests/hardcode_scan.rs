//! CI anti-hardcoding scan: production code under `crates/pob-opt/src/`
//! must select item bases dynamically from the IR. Any occurrence of a real
//! item base name (loaded from `data/ir.rkyv`, so the banned list can never
//! drift) in non-test source fails the build.
//!
//! Test modules (`#[cfg(test)]` to end of file, the layout used here) and
//! line comments are excluded; everything else is scanned verbatim.

use std::path::{Path, PathBuf};

use pob_ir::deserialize_ir;

fn load_real_ir() -> pob_ir::GameIr {
    let ir_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("data/ir.rkyv");
    deserialize_ir(&ir_path).expect("data/ir.rkyv loads cleanly")
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = std::fs::read_dir(dir).expect("read src dir");
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// Production portion of a source file: everything before the first
/// `#[cfg(test)]`, with `//` line comments stripped.
fn production_text(source: &str) -> String {
    let prod = match source.find("#[cfg(test)]") {
        Some(idx) => &source[..idx],
        None => source,
    };
    prod.lines()
        .map(|line| match line.find("//") {
            Some(idx) => &line[..idx],
            None => line,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn pob_opt_src_contains_zero_hardcoded_base_names() {
    let ir = load_real_ir();
    // Item-category words (e.g. a base literally named after its type) are
    // legitimate category checks, not base selection; exclude them.
    let categories: std::collections::HashSet<&str> =
        ir.bases.iter().map(|b| b.item_type.trim()).collect();
    let banned: Vec<&str> = ir
        .bases
        .iter()
        .map(|b| b.name.trim())
        .filter(|name| name.len() >= 4 && !categories.contains(name))
        .collect();
    assert!(!banned.is_empty(), "IR base list must be non-empty");

    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src_dir, &mut files);
    assert!(!files.is_empty(), "expected pob-opt sources");

    let mut violations: Vec<String> = Vec::new();
    for file in &files {
        let source = std::fs::read_to_string(file).expect("read source");
        let prod = production_text(&source);
        for name in &banned {
            if prod.contains(name) {
                violations.push(format!(
                    "{}: hardcoded item base name {:?}",
                    file.display(),
                    name
                ));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "pob-opt production code must not hardcode item base names:\n{}",
        violations.join("\n")
    );
}
