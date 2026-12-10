//! End-to-end raw extraction, compilation, and artifact generation.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde::Serialize;

use crate::loader::save_ir;
use crate::schema::{CompileStats, GameIr, RawIrDump, RawUnparsed};
use crate::stat_ids;

const LUA_PATH: &str = "../runtime/lua/?.lua;../runtime/lua/?/init.lua;?.lua;?/init.lua;;";

/// Options for a full IR compilation run.
#[derive(Debug, Clone)]
pub struct CompileOptions {
    /// Path to the vendored PathOfBuilding-PoE2 checkout.
    pub pob_dir: PathBuf,
    /// Destination for the compiled rkyv archive.
    pub out_ir: PathBuf,
    /// Destination for the regenerated Rust stat id module.
    pub out_stat_ids: PathBuf,
    /// Destination for the human-readable unparsed report.
    pub out_unparsed: PathBuf,
    /// Existing raw JSON to use instead of invoking LuaJIT.
    pub raw_json: Option<PathBuf>,
    /// Skip the LuaJIT extraction step. Requires `raw_json`.
    pub skip_lua: bool,
    /// LuaJIT executable name or path.
    pub luajit: String,
    /// Explicit path to `extract_ir.lua`.
    pub lua_script: Option<PathBuf>,
    /// Reject any spawnable rare affix without complete canonical text.
    pub strict_affixes: bool,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            pob_dir: PathBuf::from("vendor/PathOfBuilding-PoE2"),
            out_ir: PathBuf::from("data/ir.rkyv"),
            out_stat_ids: PathBuf::from("crates/pob-ir/src/stat_ids.rs"),
            out_unparsed: PathBuf::from("data/unparsed_report.json"),
            raw_json: None,
            skip_lua: false,
            luajit: String::from("luajit"),
            lua_script: None,
            strict_affixes: false,
        }
    }
}

/// Timing and counts from a compilation run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CompileReport {
    /// Time spent running LuaJIT, in milliseconds.
    pub lua_ms: u64,
    /// Time spent parsing and compiling, in milliseconds.
    pub compile_ms: u64,
    /// Total wall-clock time, in milliseconds.
    pub total_ms: u64,
    /// Structural counts.
    pub stats: CompileStats,
}

impl CompileReport {
    /// Print the standard timing and count breakdown.
    pub fn print(&self) {
        println!("lua_ms: {}", self.lua_ms);
        println!("compile_ms: {}", self.compile_ms);
        println!("total_ms: {}", self.total_ms);
        println!(
            "counts: classes={} ascendancies={} nodes={} edges={} skills={} bases={} uniques={} affixes={} runes={} mods={} tags={} stat_ids={} tag_strings={} unparsed={}",
            self.stats.classes,
            self.stats.ascendancies,
            self.stats.nodes,
            self.stats.edges,
            self.stats.skills,
            self.stats.bases,
            self.stats.uniques,
            self.stats.affixes,
            self.stats.runes,
            self.stats.mods,
            self.stats.tags,
            self.stats.stat_ids,
            self.stats.tag_strings,
            self.stats.unparsed,
        );
    }
}

#[derive(Serialize)]
struct UnparsedReport<'a> {
    pob_version: &'a str,
    summary: CompileStats,
    unparsed: &'a [RawUnparsed],
}

/// Run the extractor (unless skipped), compile the IR, and write all outputs.
pub fn run(options: &CompileOptions) -> Result<CompileReport> {
    let total_started = Instant::now();
    let mut lua_ms = 0_u64;

    let (raw_path, _temporary_raw) = if let Some(path) = &options.raw_json {
        (path.clone(), None)
    } else {
        if options.skip_lua {
            bail!("--skip-lua requires --raw-json <path>");
        }
        let temporary = tempfile::Builder::new()
            .prefix("poe2-forge-raw-ir-")
            .suffix(".json")
            .tempfile()
            .context("could not create temporary raw IR file")?;
        let path = temporary.path().to_path_buf();
        let lua_started = Instant::now();
        invoke_lua(options, &path)?;
        lua_ms = elapsed_ms(lua_started);
        (path, Some(temporary))
    };

    let compile_started = Instant::now();
    let raw_text = fs::read_to_string(&raw_path)
        .with_context(|| format!("could not read raw IR {}", raw_path.display()))?;
    let raw: RawIrDump = serde_json::from_str(&raw_text)
        .with_context(|| format!("could not parse raw IR {}", raw_path.display()))?;
    let (ir, stats) = GameIr::compile_with_stats(&raw);

    let report = UnparsedReport {
        pob_version: &ir.pob_version,
        summary: stats,
        unparsed: &raw.unparsed,
    };
    let report_json =
        serde_json::to_vec_pretty(&report).context("could not serialize unparsed report")?;
    write_file(&options.out_unparsed, &report_json)?;

    if options.strict_affixes {
        let missing: Vec<_> = ir
            .affixes
            .iter()
            .filter(|affix| {
                matches!(affix.affix_type.as_str(), "Prefix" | "Suffix")
                    && affix.canonical_lines.is_empty()
                    && ir.bases.iter().any(|base| affix.can_spawn_on(base))
            })
            .collect();
        if let Some(first) = missing.first() {
            bail!(
                "{} spawnable rare affixes lack complete canonical text (first: {}); see {}",
                missing.len(),
                first.id,
                options.out_unparsed.display()
            );
        }
    }

    let stat_ids_source = render_stat_ids(&ir.stat_names)?;
    write_file(&options.out_stat_ids, stat_ids_source.as_bytes())?;
    save_ir(&ir, &options.out_ir)
        .with_context(|| format!("could not write IR {}", options.out_ir.display()))?;

    let compile_ms = elapsed_ms(compile_started);
    let total_ms = elapsed_ms(total_started);
    Ok(CompileReport {
        lua_ms,
        compile_ms,
        total_ms,
        stats,
    })
}

fn write_file(path: &Path, contents: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("could not create {}", parent.display()))?;
    }
    fs::write(path, contents).with_context(|| format!("could not write {}", path.display()))
}

fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn invoke_lua(options: &CompileOptions, output_path: &Path) -> Result<()> {
    let source_dir = options.pob_dir.join("src");
    if !source_dir.is_dir() {
        bail!(
            "{} does not exist; run `pob-cli sync` first",
            source_dir.display()
        );
    }
    let script = locate_lua_script(options.lua_script.as_deref(), &options.pob_dir)?;

    let output = Command::new(&options.luajit)
        .arg(&script)
        .arg(output_path)
        .current_dir(&source_dir)
        .env("LUA_PATH", LUA_PATH)
        .output()
        .with_context(|| format!("could not run {}", options.luajit))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "IR extraction failed with status {}: {}",
            output.status,
            stderr.trim()
        );
    }
    Ok(())
}

fn locate_lua_script(explicit: Option<&Path>, pob_dir: &Path) -> Result<PathBuf> {
    if let Some(path) = explicit {
        if path.is_file() {
            return path
                .canonicalize()
                .with_context(|| format!("could not resolve {}", path.display()));
        }
        bail!("Lua extractor {} does not exist", path.display());
    }

    let mut candidates = Vec::new();
    if let Ok(root) = env::var("POE2_FORGE_ROOT") {
        candidates.push(PathBuf::from(root).join("tools/ir-compiler/lua/extract_ir.lua"));
    }
    for ancestor in pob_dir.ancestors() {
        candidates.push(ancestor.join("tools/ir-compiler/lua/extract_ir.lua"));
    }
    if let Some(workspace) = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2) {
        candidates.push(workspace.join("tools/ir-compiler/lua/extract_ir.lua"));
    }

    candidates
        .into_iter()
        .find(|candidate| candidate.is_file())
        .map(|candidate| {
            candidate
                .canonicalize()
                .unwrap_or_else(|_| candidate.clone())
        })
        .with_context(|| {
            format!(
                "could not locate tools/ir-compiler/lua/extract_ir.lua (searched from {})",
                pob_dir.display()
            )
        })
}

/// Render a complete, rustfmt-friendly `stat_ids.rs` source file.
///
/// The baseline list is kept in its canonical order, then every newly
/// discovered stat is appended in sorted order. Variant names are valid
/// PascalCase identifiers and collisions receive deterministic numeric
/// suffixes.
pub fn render_stat_ids(stat_names: &[String]) -> Result<String> {
    let baseline = stat_ids::baseline_stat_names();
    let baseline_set: BTreeSet<&str> = baseline.iter().copied().collect();
    let extras: BTreeSet<&str> = stat_names
        .iter()
        .map(String::as_str)
        .filter(|name| *name != "Unknown" && !baseline_set.contains(name))
        .collect();

    let names: Vec<&str> = std::iter::once("Unknown")
        .chain(baseline.iter().copied())
        .chain(extras.iter().copied())
        .collect();

    if names.len() > usize::from(u16::MAX) {
        bail!("{} stat ids exceed the u16 limit", names.len());
    }

    let mut used_variants = BTreeSet::new();
    let variants: Vec<String> = names
        .iter()
        .map(|name| unique_variant_name(&sanitize_variant_name(name), &mut used_variants))
        .collect();

    let mut source = String::with_capacity(names.len() * 48);
    source.push_str("// @generated by ir-compiler. Regenerate with `cargo run -p ir-compiler -- --pob-dir <dir> --out-ir <file> --out-stat-ids <file> --out-unparsed <file>`.\n");
    source.push_str("//! Stable stat identifiers for compiled PoB2 modifiers.\n\n");
    source.push_str("/// Every stat name known to the compiler.\n");
    source.push_str("///\n");
    source
        .push_str("/// Index `0` is always [`StatId::Unknown`]; the baseline list follows in a\n");
    source
        .push_str("/// fixed order and newly discovered PoB2 mod names are appended after it in\n");
    source.push_str("/// sorted order.\n");
    source.push_str("pub const STAT_NAMES: &[&str] = &[\n");
    for name in &names {
        source.push_str("    ");
        source.push_str(&format!("{name:?}"));
        source.push_str(",\n");
    }
    source.push_str("];\n\n");

    source.push_str(
        "/// Baseline stats that are always present, even when no raw mod mentions them.\n",
    );
    source.push_str("pub const BASELINE_STAT_NAMES: &[&str] = &[\n");
    for name in baseline {
        source.push_str("    ");
        source.push_str(&format!("{name:?}"));
        source.push_str(",\n");
    }
    source.push_str("];\n\n");

    source.push_str("/// The baseline stat list, without the leading `Unknown` entry.\n");
    source.push_str("#[must_use]\n");
    source.push_str("pub fn baseline_stat_names() -> &'static [&'static str] {\n");
    source.push_str("    BASELINE_STAT_NAMES\n");
    source.push_str("}\n\n");

    source.push_str("/// A stable identifier for a PoB2 stat name.\n");
    source.push_str("#[repr(u16)]\n");
    source.push_str("#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd)]\n");
    source.push_str("pub enum StatId {\n");
    for (index, variant) in variants.iter().enumerate() {
        source.push_str("    ");
        source.push_str(variant);
        source.push_str(&format!(" = {index},\n"));
    }
    source.push_str("}\n\n");

    source.push_str("/// Archived representation of [`StatId`].\n");
    source.push_str("///\n");
    source.push_str("/// The archive stores the plain `u16` discriminant because rkyv 0.8's\n");
    source.push_str("/// derive macro only supports enums with at most 256 variants.\n");
    source.push_str("pub type ArchivedStatId = rkyv::primitive::ArchivedU16;\n\n");
    source.push_str("impl rkyv::Archive for StatId {\n");
    source.push_str("    type Archived = ArchivedStatId;\n");
    source.push_str("    type Resolver = ();\n\n");
    source.push_str("    #[inline]\n");
    source
        .push_str("    fn resolve(&self, _: Self::Resolver, out: rkyv::Place<Self::Archived>) {\n");
    source
        .push_str("        out.write(rkyv::primitive::ArchivedU16::from_native(self.as_u16()));\n");
    source.push_str("    }\n");
    source.push_str("}\n\n");
    source.push_str("impl<S: rkyv::rancor::Fallible + ?Sized> rkyv::Serialize<S> for StatId {\n");
    source.push_str("    fn serialize(&self, _: &mut S) -> Result<Self::Resolver, S::Error> {\n");
    source.push_str("        Ok(())\n");
    source.push_str("    }\n");
    source.push_str("}\n\n");
    source.push_str("impl<D: rkyv::rancor::Fallible + ?Sized> rkyv::Deserialize<StatId, D>\n");
    source.push_str("    for ArchivedStatId\n");
    source.push_str("{\n");
    source.push_str("    fn deserialize(&self, _: &mut D) -> Result<StatId, D::Error> {\n");
    source.push_str("        Ok(StatId::from_u16(self.to_native()))\n");
    source.push_str("    }\n");
    source.push_str("}\n\n");

    source.push_str("impl StatId {\n");
    source.push_str("    /// Number of stat identifiers, including [`StatId::Unknown`].\n");
    source.push_str("    pub const COUNT: usize = STAT_NAMES.len();\n\n");
    source.push_str("    /// Return the raw `u16` discriminant.\n");
    source.push_str("    #[inline]\n");
    source.push_str("    #[must_use]\n");
    source.push_str("    pub const fn as_u16(self) -> u16 {\n");
    source.push_str("        self as u16\n");
    source.push_str("    }\n\n");
    source.push_str("    /// Reconstruct a stat id from its discriminant.\n");
    source.push_str("    ///\n");
    source.push_str("    /// Unknown discriminants map to [`StatId::Unknown`].\n");
    source.push_str("    #[must_use]\n");
    source.push_str("    pub fn from_u16(value: u16) -> Self {\n");
    source.push_str("        match value {\n");
    for (index, variant) in variants.iter().enumerate() {
        source.push_str(&format!("            {index} => Self::{variant},\n"));
    }
    source.push_str("            _ => Self::Unknown,\n");
    source.push_str("        }\n");
    source.push_str("    }\n\n");
    source.push_str("    /// Look up a stat by its exact PoB2 mod name.\n");
    source.push_str("    #[must_use]\n");
    source.push_str("    pub fn from_name(name: &str) -> Option<Self> {\n");
    source.push_str(
        "        let index = STAT_NAMES.iter().position(|candidate| *candidate == name)?;\n",
    );
    source.push_str("        Some(Self::from_u16(u16::try_from(index).ok()?))\n");
    source.push_str("    }\n\n");
    source.push_str("    /// Return the original PoB2 stat name.\n");
    source.push_str("    #[inline]\n");
    source.push_str("    #[must_use]\n");
    source.push_str("    pub fn as_str(self) -> &'static str {\n");
    source.push_str("        STAT_NAMES[self as usize]\n");
    source.push_str("    }\n");
    source.push_str("}\n\n");
    source.push_str("impl From<StatId> for u16 {\n");
    source.push_str("    fn from(value: StatId) -> Self {\n");
    source.push_str("        value.as_u16()\n");
    source.push_str("    }\n");
    source.push_str("}\n\n");
    source.push_str("#[cfg(test)]\n");
    source.push_str("mod tests {\n");
    source.push_str("    use super::{STAT_NAMES, StatId};\n\n");
    source.push_str("    #[test]\n");
    source.push_str("    fn unknown_is_zero() {\n");
    source.push_str("        assert_eq!(StatId::Unknown.as_u16(), 0);\n");
    source.push_str("        assert_eq!(StatId::from_u16(0), StatId::Unknown);\n");
    source.push_str("        assert_eq!(StatId::Unknown.as_str(), \"Unknown\");\n");
    source.push_str("    }\n\n");
    source.push_str("    #[test]\n");
    source.push_str("    fn round_trips_all_variants() {\n");
    source.push_str("        assert_eq!(StatId::COUNT, STAT_NAMES.len());\n");
    source.push_str("        for index in 0..StatId::COUNT {\n");
    source.push_str(
        "            let id = StatId::from_u16(u16::try_from(index).expect(\"count fits u16\"));\n",
    );
    source.push_str("            assert_eq!(id.as_u16() as usize, index);\n");
    source.push_str("            assert_eq!(StatId::from_name(id.as_str()), Some(id));\n");
    source.push_str("        }\n");
    source.push_str("    }\n\n");
    source.push_str("    #[test]\n");
    source.push_str("    fn unknown_names_and_values_are_rejected() {\n");
    source.push_str("        assert_eq!(StatId::from_name(\"not-a-real-stat\"), None);\n");
    source.push_str("        assert_eq!(StatId::from_u16(u16::MAX), StatId::Unknown);\n");
    source.push_str("    }\n\n");
    source.push_str("    #[test]\n");
    source.push_str("    fn archived_stat_ids_round_trip() {\n");
    source.push_str("        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&StatId::Life)\n");
    source.push_str("            .expect(\"archive stat id\");\n");
    source.push_str("        let archived = rkyv::access::<super::ArchivedStatId, rkyv::rancor::Error>(&bytes)\n");
    source.push_str("            .expect(\"access stat id\");\n");
    source.push_str("        assert_eq!(archived.to_native(), StatId::Life.as_u16());\n");
    source.push_str(
        "        let decoded = rkyv::deserialize::<StatId, rkyv::rancor::Error>(archived)\n",
    );
    source.push_str("            .expect(\"deserialize stat id\");\n");
    source.push_str("        assert_eq!(decoded, StatId::Life);\n");
    source.push_str("    }\n");
    source.push_str("}\n");

    Ok(source)
}

fn sanitize_variant_name(name: &str) -> String {
    let mut variant = String::with_capacity(name.len());
    let mut capitalize = true;
    for character in name.chars() {
        if character.is_alphanumeric() {
            if capitalize {
                for upper in character.to_uppercase() {
                    variant.push(upper);
                }
                capitalize = false;
            } else {
                variant.push(character);
            }
        } else {
            capitalize = true;
        }
    }

    if variant.is_empty() {
        variant.push_str("Stat");
    }
    if variant.starts_with(|character: char| character.is_ascii_digit()) {
        variant.insert_str(0, "Stat");
    }
    if matches!(
        variant.as_str(),
        "Self" | "Super" | "Crate" | "SelfType" | "Macro" | "Union" | "Dyn"
    ) {
        variant.push('_');
    }
    variant
}

fn unique_variant_name(candidate: &str, used: &mut BTreeSet<String>) -> String {
    if used.insert(candidate.to_string()) {
        return candidate.to_string();
    }
    let mut suffix = 2_u32;
    loop {
        let disambiguated = format!("{candidate}{suffix}");
        if used.insert(disambiguated.clone()) {
            return disambiguated;
        }
        suffix = suffix.saturating_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::render_stat_ids;
    use crate::schema::{GameIr, RawIrDump};

    #[test]
    fn generated_stat_ids_keep_baseline_ids() {
        let raw: RawIrDump = serde_json::from_str(
            r#"{
                "runes": [
                    {"name": "Rune", "slot_type": "SoulCore", "mods": [
                        {"name": "ZzzCustom", "mod_type": "BASE", "value": 1.0},
                        {"name": "AaaCustom", "mod_type": "BASE", "value": 1.0}
                    ]}
                ]
            }"#,
        )
        .expect("raw JSON parses");
        let ir = GameIr::compile(&raw);
        let generated = render_stat_ids(&ir.stat_names).expect("stat ids render");

        assert!(generated.contains("pub enum StatId {"));
        assert!(generated.contains("    Unknown = 0,\n"));
        assert!(generated.contains("    Life = 1,\n"));
        assert!(generated.contains("\"ZzzCustom\""));
        assert!(generated.contains("    ZzzCustom = "));
        assert!(generated.contains("    AaaCustom = "));
        assert!(generated.contains("pub const COUNT: usize = STAT_NAMES.len();"));

        let aaa = generated.find("\"AaaCustom\"").expect("AaaCustom in names");
        let zzz = generated.find("\"ZzzCustom\"").expect("ZzzCustom in names");
        assert!(aaa < zzz, "discovered stats must be sorted");
    }

    #[test]
    fn generated_stat_ids_disambiguate_collisions() {
        let raw: RawIrDump = serde_json::from_str(
            r#"{
                "runes": [
                    {"name": "Rune", "slot_type": "SoulCore", "mods": [
                        {"name": "physical_damage", "mod_type": "BASE", "value": 1.0},
                        {"name": "Physical-Damage", "mod_type": "BASE", "value": 1.0},
                        {"name": "Self", "mod_type": "BASE", "value": 1.0},
                        {"name": "3d", "mod_type": "BASE", "value": 1.0}
                    ]}
                ]
            }"#,
        )
        .expect("raw JSON parses");
        let ir = GameIr::compile(&raw);
        let generated = render_stat_ids(&ir.stat_names).expect("stat ids render");

        assert!(generated.contains("    PhysicalDamage2 = "));
        assert!(generated.contains("    Self_ = "));
        assert!(generated.contains("    Stat3d = "));
    }

    #[test]
    fn generated_ids_match_the_compiled_ir() {
        let raw: RawIrDump = serde_json::from_str(
            r#"{"runes":[{"name":"r","mods":[{"name":"ZzzCustom","mod_type":"BASE","value":1.0}]}]}"#,
        )
        .expect("raw JSON parses");
        let ir = GameIr::compile(&raw);
        let stat = ir.stat_id_of("ZzzCustom").expect("discovered stat");
        assert_eq!(ir.stat_name(stat), "ZzzCustom");
        let generated = render_stat_ids(&ir.stat_names).expect("stat ids render");
        assert!(generated.contains("    ZzzCustom = "));
    }
}
