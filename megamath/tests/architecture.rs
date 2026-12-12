//! The dependency direction of the library: a module may use modules at its own layer or below, never
//! above (the layers are compile-time structure, listed lowest first in `RANKS` below).
//!
//! The test reads `src/**/*.rs` (without comments and without the unit tests at the end of a file) and
//! looks at every `crate::module` it names. Three things fail it:
//!
//! - a source file in a module that has no rank (give new modules a layer in `RANKS`);
//! - an import that points to a higher layer and is not in `KNOWN_INVERSIONS`;
//! - an entry of `KNOWN_INVERSIONS` that no longer exists (delete it: the list only shrinks).
//!
//! `KNOWN_INVERSIONS` is a register of debt, each with the reason it is there today, not a licence.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Layers, lowest first. Modules on the same layer may use each other. `executor::cpu` and
/// `executor::gpu` are their own modules here; `executor` is its `mod.rs`.
const RANKS: &[(&str, u8)] = &[
    // Representations and what the rest is checked against.
    ("arith", 0),
    ("reference", 0),
    ("signal", 0),
    ("verdict", 0),
    ("scheme", 1),
    // The kernel generators (a facade and the code it calls).
    ("kernel", 2),
    ("ntheory", 3),
    // Where work runs.
    ("executor", 4),
    ("executor::cpu", 4),
    ("executor::gpu", 4),
    ("error", 5),
    // The problems and the data about them.
    ("primality", 6),
    ("io", 6),
    // What sits over the problems.
    ("observe", 7),
    ("tune", 7),
    ("validate", 7),
    ("schedule", 7),
    ("policy", 8),
    ("canary", 8),
    ("prelude", 9),
];

/// Imports that point up today, with why. Empty: keep it so; add an entry only with the reason.
const KNOWN_INVERSIONS: &[(&str, &str, &str)] = &[];

fn rank(module: &str) -> Option<u8> {
    RANKS.iter().find(|(m, _)| *m == module).map(|(_, r)| *r)
}

/// The module a source file belongs to, or `None` for the crate root (`lib.rs`).
fn module_of(relative: &Path) -> Option<String> {
    let parts: Vec<String> = relative
        .components()
        .map(|c| c.as_os_str().to_string_lossy().replace(".rs", ""))
        .collect();
    let top = parts.first()?.clone();
    if top == "lib" {
        return None;
    }
    if top == "executor" && parts.len() > 2 && (parts[1] == "cpu" || parts[1] == "gpu") {
        return Some(format!("executor::{}", parts[1]));
    }
    if top == "executor" && parts.len() == 2 && (parts[1] == "cpu" || parts[1] == "gpu") {
        return Some(format!("executor::{}", parts[1]));
    }
    Some(top)
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read src") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// The code of `source` that counts: no comment lines, and nothing from the first `#[cfg(test)]` on.
fn code_of(source: &str) -> String {
    let source = source.replace("\r\n", "\n");
    let end = source.find("#[cfg(test)]").unwrap_or(source.len());
    source[..end]
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn ident(s: &str) -> &str {
    let end = s
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(s.len());
    &s[..end]
}

/// The module a path that starts after `crate::` names.
fn target(path: &str) -> Option<String> {
    let first = ident(path);
    if first.is_empty() || first == "self" {
        return None;
    }
    if first == "executor"
        && let Some(rest) = path[first.len()..].strip_prefix("::")
    {
        let second = ident(rest);
        if second == "cpu" || second == "gpu" {
            return Some(format!("executor::{second}"));
        }
    }
    Some(first.to_string())
}

/// Every module named after a `crate::` in `code`, including inside `crate::{a, b::c}` groups.
fn references(code: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(at) = code[from..].find("crate::") {
        let start = from + at;
        from = start + "crate::".len();
        if code[..start]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
        {
            continue;
        }
        let rest = &code[from..];
        if let Some(group) = rest.strip_prefix('{') {
            let mut depth = 1;
            let mut item = String::new();
            let mut items = Vec::new();
            for c in group.chars() {
                match c {
                    '{' => {
                        depth += 1;
                        item.push(c);
                    }
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                        item.push(c);
                    }
                    ',' if depth == 1 => items.push(std::mem::take(&mut item)),
                    _ => item.push(c),
                }
            }
            items.push(item);
            out.extend(items.iter().filter_map(|i| target(i.trim())));
        } else if let Some(t) = target(rest) {
            out.push(t);
        }
    }
    out
}

/// Every `(from module, to module)` import in the library.
fn imports() -> (BTreeSet<(String, String)>, BTreeSet<String>) {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    let mut edges = BTreeSet::new();
    let mut modules = BTreeSet::new();
    for file in files {
        let relative = file.strip_prefix(&src).expect("under src");
        let Some(from) = module_of(relative) else {
            continue;
        };
        modules.insert(from.clone());
        let code = code_of(&fs::read_to_string(&file).expect("read source"));
        for to in references(&code) {
            if to != from {
                edges.insert((from.clone(), to));
            }
        }
    }
    (edges, modules)
}

#[test]
fn every_module_has_a_layer() {
    let (edges, modules) = imports();
    let mut unranked: BTreeSet<&String> = modules.iter().filter(|m| rank(m).is_none()).collect();
    unranked.extend(edges.iter().map(|(_, to)| to).filter(|m| rank(m).is_none()));
    assert!(
        unranked.is_empty(),
        "modules without a layer in RANKS: {unranked:?}"
    );
}

#[test]
fn no_module_uses_a_higher_layer_except_the_known_inversions() {
    let (edges, _) = imports();
    let known: BTreeSet<(&str, &str)> = KNOWN_INVERSIONS.iter().map(|(a, b, _)| (*a, *b)).collect();
    let mut upward: BTreeMap<(String, String), (u8, u8)> = BTreeMap::new();
    for (from, to) in &edges {
        let (Some(rf), Some(rt)) = (rank(from), rank(to)) else {
            continue; // reported by `every_module_has_a_layer`
        };
        if rt > rf && !known.contains(&(from.as_str(), to.as_str())) {
            upward.insert((from.clone(), to.clone()), (rf, rt));
        }
    }
    assert!(
        upward.is_empty(),
        "imports that point to a higher layer (from -> to: layer of from, layer of to): {upward:?}\n\
         Move the code down, or the dependency up; as a last resort, list it in KNOWN_INVERSIONS with the reason."
    );
}

#[test]
fn every_known_inversion_still_exists_so_the_list_only_shrinks() {
    let (edges, _) = imports();
    for (from, to, why) in KNOWN_INVERSIONS {
        assert!(
            edges.contains(&(from.to_string(), to.to_string())),
            "{from} no longer imports {to} ({why}): delete the entry from KNOWN_INVERSIONS"
        );
        assert!(
            rank(to) > rank(from),
            "{from} -> {to} is not an upward import, so it needs no entry"
        );
    }
}

#[test]
fn the_scanner_reads_groups_comments_and_test_modules_the_way_the_test_assumes() {
    let code = code_of(
        "use crate::a::b;\n// use crate::comment::x;\nuse crate::{c::d, executor::gpu::{Gpu, run}, e};\n\
         let v = crate::f::g();\nlet not = my_crate::h::i();\n#[cfg(test)]\nmod tests { use crate::tests_only::x; }\n",
    );
    let mut got = references(&code);
    got.sort();
    assert_eq!(got, ["a", "c", "e", "executor::gpu", "f"]);
    assert_eq!(
        module_of(Path::new("executor/gpu/kernel.rs")).as_deref(),
        Some("executor::gpu")
    );
    assert_eq!(
        module_of(Path::new("executor/mod.rs")).as_deref(),
        Some("executor")
    );
    assert_eq!(module_of(Path::new("lib.rs")), None);
    assert_eq!(module_of(Path::new("policy.rs")).as_deref(), Some("policy"));
}
