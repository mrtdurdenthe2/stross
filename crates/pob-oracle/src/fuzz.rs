//! Deterministic differential fuzzing against live Headless PoB2.
//!
//! Generates legal Shadow-quadrant builds from the compiled `data/ir.rkyv`,
//! converts each one into both a native [`pob_calc::CalcBuildInput`] and a PoB2
//! XML document, evaluates both, and reports the largest relative drift for
//! every metric in [`OracleOutput`].

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use pob_calc::input::{ActiveSkillInput, CalcBuildInput, SocketedJewel, SupportGemInput};
use pob_calc::mod_db::ScratchEval;
use pob_calc::pipeline::{CalcEngine, CalcOutput};
use pob_calc::weapon::{EquipmentSet, ParsedItem, RuneSocket};
use pob_calc::{CompiledMod, ModFlags, ModType, StatId};
use pob_ir::graph::{ClassInfo, PassiveNode, PassiveNodeType};
use pob_ir::loader::deserialize_ir;
use pob_ir::schema::{BaseItemIr, GameIr};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::worker::{OracleOutput, OraclePool};
use crate::xml_builder::{
    BuildSpec, ConfigInput, ItemSpec, JewelSocketSpec, SkillGemSpec, SkillGroupSpec,
    generate_pob2_xml,
};

/// Relative error of `actual` against `expected`.
///
/// A zero expectation is handled separately so the result stays finite: any
/// non-zero actual value then contributes its absolute magnitude.
pub fn relative_error(expected: f64, actual: f64) -> f64 {
    let difference = (actual - expected).abs();
    if expected == 0.0 {
        difference
    } else {
        difference / expected.abs()
    }
}

/// Drift measurement that treats two effectively-zero values as equal.
fn fuzz_drift(expected: f64, actual: f64) -> f64 {
    const EPSILON: f64 = 1e-6;
    if expected.abs() < EPSILON && actual.abs() < EPSILON {
        0.0
    } else if expected.abs() < EPSILON {
        (actual - expected).abs()
    } else {
        (actual - expected).abs() / expected.abs()
    }
}

/// A single metric compared between PoB2 and the native simulator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DriftMetric {
    pub name: String,
    pub expected: f64,
    pub actual: f64,
    pub relative_error: f64,
    pub tolerance: f64,
    pub passed: bool,
}

impl DriftMetric {
    /// Build a metric comparison, marking it as passed when the relative error
    /// is within `tolerance`.
    pub fn new(name: impl Into<String>, expected: f64, actual: f64, tolerance: f64) -> Self {
        let relative_error = relative_error(expected, actual);
        let passed = relative_error <= tolerance;
        Self {
            name: name.into(),
            expected,
            actual,
            relative_error,
            tolerance,
            passed,
        }
    }
}

/// Aggregate drift report for one build or fuzz case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DriftReport {
    pub metrics: Vec<DriftMetric>,
    pub max_relative_error: f64,
    pub passed: bool,
}

impl Default for DriftReport {
    fn default() -> Self {
        Self {
            metrics: Vec::new(),
            max_relative_error: 0.0,
            passed: true,
        }
    }
}

impl DriftReport {
    /// Build a report from a list of metrics.
    pub fn from_metrics(metrics: Vec<DriftMetric>) -> Self {
        let max_relative_error = metrics
            .iter()
            .map(|metric| metric.relative_error)
            .fold(0.0_f64, f64::max);
        let passed = metrics.iter().all(|metric| metric.passed);
        Self {
            metrics,
            max_relative_error,
            passed,
        }
    }

    /// Add one metric and update the aggregate fields.
    pub fn push(&mut self, metric: DriftMetric) {
        self.max_relative_error = self.max_relative_error.max(metric.relative_error);
        self.passed = self.passed && metric.passed;
        self.metrics.push(metric);
    }

    /// Whether every metric in the report is inside its tolerance.
    pub fn is_pass(&self) -> bool {
        self.passed
    }
}

/// Options controlling a differential fuzz run.
#[derive(Debug, Clone)]
pub struct FuzzOptions {
    /// Number of builds to generate and evaluate.
    pub count: usize,
    /// Deterministic master seed.
    pub seed: u64,
    /// Number of parallel Headless PoB2 workers.
    pub workers: usize,
    /// Maximum allowed relative drift per metric.
    pub max_drift: f64,
    /// Compiled IR archive.
    pub ir_path: PathBuf,
    /// Vendored PathOfBuilding-PoE2 checkout.
    pub pob_dir: PathBuf,
}

impl Default for FuzzOptions {
    fn default() -> Self {
        Self {
            count: 1_000,
            seed: 42,
            workers: 8,
            max_drift: 0.0001,
            ir_path: PathBuf::from("data/ir.rkyv"),
            pob_dir: PathBuf::from("vendor/PathOfBuilding-PoE2"),
        }
    }
}

/// One generated build in both representations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedBuild {
    /// Zero-based build index in the run.
    pub index: usize,
    /// Seed used for this build alone.
    pub seed: u64,
    /// PoB2 XML representation.
    pub spec: BuildSpec,
    /// Native calculator input.
    #[serde(skip)]
    pub input: CalcBuildInput,
    /// Human-readable summary used in failure output.
    pub summary: String,
}

impl GeneratedBuild {
    /// Render the PoB2 XML document this build evaluates.
    #[must_use]
    pub fn xml(&self) -> String {
        generate_pob2_xml(&self.spec)
    }
}

/// One metric that exceeded the configured drift threshold.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricFailure {
    pub metric: String,
    pub oracle: f64,
    pub rust: f64,
    pub relative_drift: f64,
}

/// A build that failed differential verification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildFailure {
    pub index: usize,
    pub seed: u64,
    pub summary: String,
    pub failures: Vec<MetricFailure>,
}

/// Structured result of a differential fuzz run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FuzzReport {
    pub total_builds: usize,
    pub passed_builds: usize,
    pub failed_builds: usize,
    pub max_drift_per_metric: BTreeMap<String, f64>,
    pub elapsed_ms: u64,
    pub failures: Vec<BuildFailure>,
}

impl FuzzReport {
    /// Whether every build stayed under the drift threshold.
    #[must_use]
    pub fn all_passed(&self) -> bool {
        self.failed_builds == 0
    }
}

type OracleGetter = fn(&OracleOutput) -> f64;
type RustGetter = fn(&CalcOutput) -> f64;

const METRICS: &[(&str, OracleGetter, RustGetter)] = &[
    ("life", |o| o.life, |r| r.life),
    ("mana", |o| o.mana, |r| r.mana),
    ("energy_shield", |o| o.energy_shield, |r| r.energy_shield),
    ("spirit", |o| o.spirit, |r| r.spirit),
    (
        "spirit_unreserved",
        |o| o.spirit_unreserved,
        |r| r.spirit_unreserved,
    ),
    ("str", |o| o.str, |r| r.str),
    ("dex", |o| o.dex, |r| r.dex),
    ("int", |o| o.int, |r| r.int),
    ("armour", |o| o.armour, |r| r.armour),
    ("evasion", |o| o.evasion, |r| r.evasion),
    ("block_chance", |o| o.block_chance, |r| r.block_chance),
    ("deflect_chance", |o| o.deflect_chance, |r| r.deflect_chance),
    (
        "deflection_rating",
        |o| o.deflection_rating,
        |r| r.deflection_rating,
    ),
    ("fire_res", |o| o.fire_res, |r| r.fire_res),
    ("cold_res", |o| o.cold_res, |r| r.cold_res),
    ("lightning_res", |o| o.lightning_res, |r| r.lightning_res),
    ("chaos_res", |o| o.chaos_res, |r| r.chaos_res),
    ("total_ehp", |o| o.total_ehp, |r| r.total_ehp),
    ("phys_max_hit", |o| o.phys_max_hit, |r| r.phys_max_hit),
    ("fire_max_hit", |o| o.fire_max_hit, |r| r.fire_max_hit),
    ("cold_max_hit", |o| o.cold_max_hit, |r| r.cold_max_hit),
    (
        "lightning_max_hit",
        |o| o.lightning_max_hit,
        |r| r.lightning_max_hit,
    ),
    ("chaos_max_hit", |o| o.chaos_max_hit, |r| r.chaos_max_hit),
    ("hit_chance", |o| o.hit_chance, |r| r.hit_chance),
    ("crit_chance", |o| o.crit_chance, |r| r.crit_chance),
    (
        "crit_multiplier",
        |o| o.crit_multiplier,
        |r| r.crit_multiplier,
    ),
    ("speed", |o| o.speed, |r| r.speed),
    ("average_damage", |o| o.average_damage, |r| r.average_damage),
    ("total_dps", |o| o.total_dps, |r| r.total_dps),
    ("combined_dps", |o| o.combined_dps, |r| r.combined_dps),
    ("full_dps", |o| o.full_dps, |r| r.full_dps),
    ("poison_dps", |o| o.poison_dps, |r| r.poison_dps),
    ("bleed_dps", |o| o.bleed_dps, |r| r.bleed_dps),
    ("impale_dps", |o| o.impale_dps, |r| r.impale_dps),
    ("ignite_dps", |o| o.ignite_dps, |r| r.ignite_dps),
    ("mana_cost", |o| o.mana_cost, |r| r.mana_cost),
    ("mana_regen", |o| o.mana_regen, |r| r.mana_regen),
];

const SUPPORT_POOL: &[&str] = &[
    "SupportRapidAttacksPlayer",
    "SupportRapidAttacksPlayerTwo",
    "SupportRapidAttacksPlayerThree",
    "SupportAddedColdDamagePlayer",
    "SupportAddedLightningDamagePlayer",
    "SupportAddedChaosDamagePlayer",
];

const STAFF_SKILLS: &[(&str, &str)] = &[
    ("TempestFlurryPlayer", "TempestFlurry"),
    ("IceStrikePlayer", "IceStrike"),
    ("StormWavePlayer", "StormWave"),
    ("WaveOfFrostPlayer", "WaveOfFrost"),
    ("FlickerStrikePlayer", "FlickerStrike"),
    ("KillingPalmPlayer", "KillingPalm"),
    ("FallingThunderPlayer", "FallingThunder"),
];

const BOW_SKILLS: &[(&str, &str)] = &[
    ("LightningArrowPlayer", "LightningArrow"),
    ("TornadoShotPlayer", "TornadoShot"),
    ("SpiralVolleyPlayer", "SpiralVolley"),
];

const SPEAR_SKILLS: &[(&str, &str)] = &[("WhirlingSlashPlayer", "WhirlingSlash")];

const SAFE_NODE_STATS: &[&str] = &[
    "Life",
    "Mana",
    "EnergyShield",
    "Armour",
    "Evasion",
    "Ward",
    "Str",
    "Dex",
    "Int",
    "FireResist",
    "ColdResist",
    "LightningResist",
    "ChaosResist",
    "ElementalResist",
    "FireResistMax",
    "ColdResistMax",
    "LightningResistMax",
    "ChaosResistMax",
    "ElementalResistMax",
    "Damage",
    "PhysicalDamage",
    "FireDamage",
    "ColdDamage",
    "LightningDamage",
    "ChaosDamage",
    "ElementalDamage",
    "Speed",
    "CritChance",
    "CritMultiplier",
    "Accuracy",
    "BlockChance",
    "BlockChanceMax",
    "DeflectionRating",
    "DeflectEffect",
    "EvasionGainAsDeflection",
    "ArmourGainAsDeflection",
    "Spirit",
    "ManaRegen",
];

/// Generate `count` deterministic builds from `ir`.
#[must_use]
pub fn generate_builds(ir: &GameIr, count: usize, seed: u64) -> Vec<GeneratedBuild> {
    (0..count)
        .map(|index| {
            let build_seed = seed.wrapping_add((index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut rng = ChaCha8Rng::seed_from_u64(build_seed);
            generate_build(ir, index, build_seed, &mut rng)
        })
        .collect()
}

/// Run a complete differential fuzz campaign against live Headless PoB2.
pub fn run_fuzz(options: &FuzzOptions) -> Result<FuzzReport> {
    let started = Instant::now();
    let ir = deserialize_ir(&options.ir_path)
        .with_context(|| format!("failed to load IR from {}", options.ir_path.display()))?;
    let builds = generate_builds(&ir, options.count, options.seed);
    let pool = OraclePool::new(Some(&options.pob_dir), options.workers).with_context(|| {
        format!(
            "failed to start Headless PoB2 from {}",
            options.pob_dir.display()
        )
    })?;
    let engine = CalcEngine::new();

    use rayon::prelude::*;
    let results: Vec<(usize, Result<(OracleOutput, CalcOutput)>)> = builds
        .par_iter()
        .map(|build| {
            let oracle = pool.eval_xml(&build.xml());
            let native = engine.evaluate(&ir, &build.input, &mut ScratchEval::new());
            (build.index, oracle.map(|oracle| (oracle, native)))
        })
        .collect();

    let mut max_drift_per_metric: BTreeMap<String, f64> = METRICS
        .iter()
        .map(|(name, _, _)| ((*name).to_string(), 0.0))
        .collect();
    let mut failures = Vec::new();
    let mut passed_builds = 0;

    for (index, result) in results {
        let build = &builds[index];
        let (oracle, native) = result.with_context(|| {
            format!(
                "oracle failed for build {index} (seed {}: {})",
                build.seed, build.summary
            )
        })?;
        let mut failed_metrics = Vec::new();
        for (name, oracle_get, rust_get) in METRICS {
            let expected = oracle_get(&oracle);
            let actual = rust_get(&native);
            let drift = fuzz_drift(expected, actual);
            let entry = max_drift_per_metric
                .entry((*name).to_string())
                .or_insert(0.0);
            if drift > *entry {
                *entry = drift;
            }
            if drift > options.max_drift {
                failed_metrics.push(MetricFailure {
                    metric: (*name).to_string(),
                    oracle: expected,
                    rust: actual,
                    relative_drift: drift,
                });
            }
        }
        if failed_metrics.is_empty() {
            passed_builds += 1;
        } else {
            failures.push(BuildFailure {
                index,
                seed: build.seed,
                summary: build.summary.clone(),
                failures: failed_metrics,
            });
        }
    }

    Ok(FuzzReport {
        total_builds: builds.len(),
        passed_builds,
        failed_builds: failures.len(),
        max_drift_per_metric,
        elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        failures,
    })
}

fn generate_build(ir: &GameIr, index: usize, seed: u64, rng: &mut ChaCha8Rng) -> GeneratedBuild {
    let class = choose_class(ir, rng);
    let level = match rng.gen_range(0..3) {
        0 => 28,
        1 => rng.gen_range(70..=85),
        _ => rng.gen_range(90..=95),
    };
    let ascendancy = class
        .ascendancies
        .choose(rng)
        .expect("every playable class has an ascendancy");
    let (weapon_kind, skill_id, variant_id) = choose_weapon_and_skill(rng);
    let nodes = grow_tree(ir, class.start_node_id, level, rng);
    let gem_level = choose_gem_level(ir, skill_id, level);
    let supports = choose_supports(ir, rng);

    let mut items = Vec::new();
    let mut parsed = EquipmentSet::default();
    let mut item_id = 1_u32;

    let (weapon, weapon_parsed) = make_weapon(ir, rng, weapon_kind, level, item_id, "Weapon 1");
    items.push(weapon);
    parsed.weapon1 = Some(weapon_parsed);
    item_id += 1;

    let offhand_kind = match weapon_kind {
        "Bow" => Some("Quiver"),
        "Staff" => None,
        _ => Some("Shield"),
    };
    if let Some(offhand_kind) = offhand_kind {
        let (item, parsed_item) = make_armour_item(
            ir,
            rng,
            offhand_kind,
            level,
            item_id,
            "Weapon 2",
            ItemCategory::OffHand,
        );
        items.push(item);
        parsed.weapon2 = Some(parsed_item);
        item_id += 1;
    }

    let dual_sets = rng.gen_bool(0.45);
    let mut use_second_set = false;
    if dual_sets {
        let (weapon, weapon_parsed) =
            make_weapon(ir, rng, weapon_kind, level, item_id, "Weapon 1 Swap");
        items.push(weapon);
        parsed.weapon1_swap = Some(weapon_parsed);
        item_id += 1;
        if let Some(offhand_kind) = offhand_kind {
            let (item, parsed_item) = make_armour_item(
                ir,
                rng,
                offhand_kind,
                level,
                item_id,
                "Weapon 2 Swap",
                ItemCategory::OffHand,
            );
            items.push(item);
            parsed.weapon2_swap = Some(parsed_item);
            item_id += 1;
        }
        use_second_set = rng.gen_bool(0.5);
    }

    for (slot, base_type, category) in [
        ("Helmet", "Helmet", ItemCategory::Armour),
        ("Body Armour", "Body Armour", ItemCategory::Armour),
        ("Gloves", "Gloves", ItemCategory::Armour),
        ("Boots", "Boots", ItemCategory::Armour),
        ("Amulet", "Amulet", ItemCategory::Jewellery),
        ("Ring 1", "Ring", ItemCategory::Jewellery),
        ("Ring 2", "Ring", ItemCategory::Jewellery),
        ("Belt", "Belt", ItemCategory::Jewellery),
    ] {
        let (item, parsed_item) =
            make_armour_item(ir, rng, base_type, level, item_id, slot, category);
        items.push(item);
        if let Some(slot_enum) = slot_to_parsed(slot) {
            set_equipment_slot(&mut parsed, slot_enum, parsed_item);
        }
        item_id += 1;
    }

    // Socketed jewels in reachable allocated jewel sockets (plain rare jewels
    // with global mods; exercised end-to-end through calc, XML, and PoB2).
    let mut jewel_sockets: Vec<JewelSocketSpec> = Vec::new();
    let mut socketed_jewels: Vec<SocketedJewel> = Vec::new();
    let allocated_sockets: Vec<u32> = nodes
        .iter()
        .filter(|&&nid| {
            ir.passive_graph
                .node(nid as u32)
                .is_some_and(|n| n.node_type == PassiveNodeType::JewelSocket)
        })
        .map(|&nid| nid as u32)
        .collect();
    for (socket_idx, &socket_node_id) in allocated_sockets.iter().take(3).enumerate() {
        let base_name = ["Sapphire", "Ruby", "Emerald", "Diamond"][socket_idx % 4];
        let mut templates = vec![
            Template::CritChance,
            Template::CritDamage,
            Template::AttackSpeed,
            Template::CastSpeed,
            Template::Life,
            Template::EnergyShield,
            Template::LifeInc,
            Template::Accuracy,
        ];
        templates.shuffle(rng);
        let mod_count = rng.gen_range(2..=4_usize);
        let mut mod_lines = Vec::new();
        let mut jewel_mods: Vec<CompiledMod> = Vec::new();
        for template in templates.into_iter().take(mod_count) {
            let (line, mods) = roll_mod(template, rng, level);
            mod_lines.push(line);
            for (stat, mod_type, value, flags) in mods {
                jewel_mods.push(CompiledMod {
                    stat: stat.as_u16(),
                    mod_type,
                    value,
                    flags: flags.bits(),
                    keyword_flags: 0,
                    tag_offset: 0,
                    tag_len: 0,
                });
            }
        }
        let raw = item_text(
            &format!("{base_name} of the Forge"),
            base_name,
            level,
            0,
            0,
            &[],
            &mod_lines,
        );
        items.push(ItemSpec {
            id: item_id,
            raw,
            slot: None,
        });
        jewel_sockets.push(JewelSocketSpec {
            item_id,
            node_id: u64::from(socket_node_id),
        });
        socketed_jewels.push(SocketedJewel {
            node_id: socket_node_id,
            name: format!("{base_name} of the Forge"),
            base_name: base_name.to_string(),
            mods: jewel_mods,
            radius_small_mods: Vec::new(),
            radius_notable_mods: Vec::new(),
            radius: 0.0,
        });
        item_id += 1;
    }

    let gem = SkillGemSpec {
        name_spec: skill_name(ir, skill_id),
        skill_id: skill_id.to_string(),
        gem_id: gem_id_for(ir, skill_id),
        variant_id: variant_id.to_string(),
        level: u32::from(gem_level),
        quality: 0,
        enabled: true,
        skill_part: 0,
    };
    let support_gems: Vec<SkillGemSpec> = supports
        .iter()
        .map(|support_id| SkillGemSpec {
            name_spec: skill_name(ir, support_id),
            skill_id: (*support_id).to_string(),
            gem_id: gem_id_for(ir, support_id),
            variant_id: support_id
                .trim_end_matches("Player")
                .trim_end_matches("Two")
                .trim_end_matches("Three")
                .trim_end_matches("Four")
                .to_string(),
            level: 20,
            quality: 0,
            enabled: true,
            skill_part: 0,
        })
        .collect();
    let mut gems = vec![gem];
    gems.extend(support_gems);

    let spec = BuildSpec {
        name: format!("Fuzz build {index}"),
        description: format!(
            "Lv {level} {} {} {weapon_kind} {skill_id}",
            ascendancy.name, class.name
        ),
        level,
        class_name: class.name.clone(),
        ascendancy_name: ascendancy.name.clone(),
        class_id: class.class_id,
        ascend_class_id: u32::from(ascendancy.ascend_id),
        tree_version: ir.pob_version.clone(),
        target_version: "0_1".to_string(),
        main_socket_group: 1,
        use_second_weapon_set: use_second_set,
        passive_nodes: nodes.clone(),
        weapon_set1_nodes: Vec::new(),
        weapon_set2_nodes: Vec::new(),
        ascendancy_nodes: Vec::new(),
        attribute_str_nodes: Vec::new(),
        attribute_dex_nodes: Vec::new(),
        attribute_int_nodes: Vec::new(),
        items,
        jewel_sockets,
        skill_groups: vec![SkillGroupSpec {
            label: skill_name(ir, skill_id),
            enabled: true,
            include_in_full_dps: true,
            main_active_skill: 1,
            gems,
        }],
        config: vec![
            ConfigInput::number("enemyLevel", 82.0),
            ConfigInput::string("enemyIsBoss", "Pinnacle"),
        ],
    };

    let mut input = CalcBuildInput::new(level, class.class_id);
    input.ascendancy_id = u32::from(ascendancy.ascend_id);
    input.shared_nodes = nodes.iter().map(|node| *node as u32).collect();
    input.active_weapon_set = if use_second_set { 2 } else { 1 };
    input.jewels = socketed_jewels;
    input.items = parsed;
    let mut active = ActiveSkillInput::new(skill_id, gem_level);
    for support in &supports {
        active.supports.push(SupportGemInput::new(*support, 20));
    }
    input.main_skill = active;

    let summary = build_summary(&spec, &input);

    GeneratedBuild {
        index,
        seed,
        spec,
        input,
        summary,
    }
}

fn choose_class<'a>(ir: &'a GameIr, rng: &mut ChaCha8Rng) -> &'a ClassInfo {
    const CLASS_IDS: [u32; 3] = [10, 2, 8];
    let id = CLASS_IDS[rng.gen_range(0..CLASS_IDS.len())];
    ir.passive_graph
        .classes
        .iter()
        .find(|class| class.class_id == id)
        .expect("Shadow-quadrant classes exist in the IR")
}

fn choose_weapon_and_skill<'a>(rng: &mut ChaCha8Rng) -> (&'a str, &'a str, &'a str) {
    match rng.gen_range(0..5) {
        0 | 1 => {
            let (id, variant) = STAFF_SKILLS.choose(rng).expect("staff skills");
            ("Staff", *id, *variant)
        }
        2 => {
            let (id, variant) = BOW_SKILLS.choose(rng).expect("bow skills");
            ("Bow", *id, *variant)
        }
        _ => {
            let (id, variant) = SPEAR_SKILLS.choose(rng).expect("spear skills");
            ("Spear", *id, *variant)
        }
    }
}

fn choose_gem_level(ir: &GameIr, skill_id: &str, level: u32) -> u16 {
    let Some(skill) = ir.skills.iter().find(|skill| skill.id == skill_id) else {
        return 20;
    };
    let Some(stat_set) = skill.stat_sets.first() else {
        return 20;
    };
    let max = stat_set
        .levels
        .iter()
        .filter(|entry| u32::from(entry.req_level) <= level)
        .map(|entry| entry.level)
        .max()
        .unwrap_or(1);
    max.max(1)
}

fn choose_supports(ir: &GameIr, rng: &mut ChaCha8Rng) -> Vec<&'static str> {
    let pool: Vec<&'static str> = SUPPORT_POOL
        .iter()
        .copied()
        .filter(|id| {
            ir.skills
                .iter()
                .any(|skill| skill.id == *id && skill.is_support)
        })
        .collect();
    if pool.is_empty() {
        return Vec::new();
    }
    let count = rng.gen_range(0..=pool.len().min(4));
    let mut families = std::collections::BTreeSet::new();
    let mut chosen = Vec::new();
    let mut candidates = pool;
    candidates.shuffle(rng);
    for id in candidates {
        let family = support_family(id);
        if families.insert(family) {
            chosen.push(id);
            if chosen.len() == count {
                break;
            }
        }
    }
    chosen
}

fn support_family(id: &str) -> &'static str {
    match id {
        "SupportRapidAttacksPlayer"
        | "SupportRapidAttacksPlayerTwo"
        | "SupportRapidAttacksPlayerThree" => "RapidAttacks",
        "SupportAddedColdDamagePlayer"
        | "SupportAddedFireDamagePlayer"
        | "SupportAddedLightningDamagePlayer"
        | "SupportAddedChaosDamagePlayer" => "AddedElement",
        "SupportPoisonPlayer" | "SupportPoisonPlayerTwo" | "SupportPoisonPlayerThree" => "Poison",
        "SupportBleedPlayer" | "SupportBleedPlayerTwo" | "SupportBleedPlayerThree" => "Bleed",
        "SupportImpalePlayer" => "Impale",
        _ => "Other",
    }
}

fn skill_name(ir: &GameIr, id: &str) -> String {
    ir.skills
        .iter()
        .find(|skill| skill.id == id)
        .map_or_else(|| id.to_string(), |skill| skill.name.clone())
}

fn gem_id_for(ir: &GameIr, id: &str) -> String {
    ir.skills
        .iter()
        .find(|skill| skill.id == id)
        .map_or_else(String::new, |skill| skill.gem_id.clone())
}

fn node_mods<'a>(ir: &'a GameIr, node: &PassiveNode) -> &'a [CompiledMod] {
    let start = node.mod_offset as usize;
    let end = start.saturating_add(node.mod_len as usize);
    ir.mods.get(start..end).unwrap_or(&[])
}

fn node_is_safe(ir: &GameIr, node: &PassiveNode) -> bool {
    if !matches!(
        node.node_type,
        PassiveNodeType::Small | PassiveNodeType::Notable
    ) || node.ascendancy_id.is_some()
    {
        return false;
    }
    let mods = node_mods(ir, node);
    if mods.is_empty() {
        return false;
    }
    mods.iter().all(|compiled| {
        compiled.mod_type != ModType::List
            && compiled.tag_len == 0
            && compiled.flags == 0
            && compiled.keyword_flags == 0
            && SAFE_NODE_STATS.contains(&ir.stat_name(compiled.stat))
    })
}

fn grow_tree(ir: &GameIr, start_node_id: u32, level: u32, rng: &mut ChaCha8Rng) -> Vec<u64> {
    let graph = &ir.passive_graph;
    let max_points = (level as usize + 20).min(60);
    let target = rng.gen_range(10..=max_points.max(10));
    let mut visited = std::collections::BTreeSet::new();
    let mut selected = std::collections::BTreeSet::new();
    visited.insert(start_node_id);
    let mut frontier: Vec<u32> = graph.neighbours(start_node_id).to_vec();
    frontier.shuffle(rng);

    while selected.len() < target && !frontier.is_empty() {
        let pick = rng.gen_range(0..frontier.len());
        let candidate = frontier.swap_remove(pick);
        if visited.contains(&candidate) {
            continue;
        }
        let Some(node) = graph.node(candidate) else {
            continue;
        };
        if node.node_type == PassiveNodeType::JewelSocket {
            if !rng.gen_bool(0.4) {
                continue;
            }
            visited.insert(candidate);
            selected.insert(candidate);
            let mut neighbours = graph.neighbours(candidate).to_vec();
            neighbours.shuffle(rng);
            frontier.extend(neighbours);
            continue;
        }
        if !node_is_safe(ir, node) {
            continue;
        }
        visited.insert(candidate);
        selected.insert(candidate);
        let mut neighbours = graph.neighbours(candidate).to_vec();
        neighbours.shuffle(rng);
        frontier.extend(neighbours);
    }

    selected.into_iter().map(u64::from).collect()
}

// ---------------------------------------------------------------------------
// Items
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ItemCategory {
    Weapon,
    Armour,
    OffHand,
    Jewellery,
}

#[derive(Debug, Clone, Copy)]
enum Template {
    Life,
    Mana,
    Armour,
    Evasion,
    EnergyShield,
    LifeInc,
    PhysicalInc,
    AddedPhysical,
    AddedCold,
    AddedLightning,
    AddedChaos,
    Spirit,
    Deflection,
    Strength,
    Dexterity,
    Intelligence,
    AllAttributes,
    FireResist,
    ColdResist,
    LightningResist,
    AllElementalResist,
    ChaosResist,
    AttackSpeed,
    CastSpeed,
    CritChance,
    CritDamage,
    Accuracy,
    DeflectionInc,
}

fn prefix_templates(category: ItemCategory) -> Vec<Template> {
    let mut templates = vec![Template::Life, Template::Mana];
    match category {
        ItemCategory::Armour | ItemCategory::OffHand => {
            templates.extend([
                Template::Armour,
                Template::Evasion,
                Template::EnergyShield,
                Template::LifeInc,
                Template::Spirit,
                Template::Deflection,
            ]);
        }
        ItemCategory::Weapon => {
            templates.extend([
                Template::PhysicalInc,
                Template::AddedPhysical,
                Template::AddedCold,
                Template::AddedLightning,
                Template::AddedChaos,
            ]);
        }
        ItemCategory::Jewellery => {
            templates.extend([
                Template::Armour,
                Template::Evasion,
                Template::EnergyShield,
                Template::AddedPhysical,
                Template::AddedCold,
                Template::AddedLightning,
                Template::AddedChaos,
                Template::Spirit,
                Template::Deflection,
            ]);
        }
    }
    templates
}

fn suffix_templates(category: ItemCategory) -> Vec<Template> {
    let mut templates = vec![
        Template::Strength,
        Template::Dexterity,
        Template::Intelligence,
        Template::AllAttributes,
        Template::FireResist,
        Template::ColdResist,
        Template::LightningResist,
        Template::AllElementalResist,
        Template::ChaosResist,
    ];
    match category {
        ItemCategory::Weapon => templates.extend([
            Template::AttackSpeed,
            Template::CritChance,
            Template::CritDamage,
            Template::Accuracy,
        ]),
        ItemCategory::Armour | ItemCategory::OffHand => templates.extend([
            Template::AttackSpeed,
            Template::CritChance,
            Template::Accuracy,
            Template::DeflectionInc,
        ]),
        ItemCategory::Jewellery => templates.extend([
            Template::AttackSpeed,
            Template::CritChance,
            Template::CritDamage,
            Template::Accuracy,
            Template::DeflectionInc,
        ]),
    }
    templates
}

fn level_scale(level: u32) -> f32 {
    (level as f32 / 90.0).clamp(0.25, 1.2)
}

fn roll_range(rng: &mut ChaCha8Rng, low: f32, high: f32, level: u32) -> f32 {
    let scale = level_scale(level);
    let low = (low * scale).round().max(1.0);
    let high = (high * scale).round().max(low);
    rng.gen_range(low..=high).round()
}

fn roll_mod(
    template: Template,
    rng: &mut ChaCha8Rng,
    level: u32,
) -> (String, Vec<(StatId, ModType, f32, ModFlags)>) {
    match template {
        Template::Life => {
            let value = roll_range(rng, 15.0, 120.0, level);
            (
                format!("+{value:.0} to maximum Life"),
                vec![(StatId::Life, ModType::Base, value, ModFlags::empty())],
            )
        }
        Template::Mana => {
            let value = roll_range(rng, 12.0, 90.0, level);
            (
                format!("+{value:.0} to maximum Mana"),
                vec![(StatId::Mana, ModType::Base, value, ModFlags::empty())],
            )
        }
        Template::Armour => {
            let value = roll_range(rng, 30.0, 320.0, level);
            (
                format!("+{value:.0} to Armour"),
                vec![(StatId::Armour, ModType::Base, value, ModFlags::empty())],
            )
        }
        Template::Evasion => {
            let value = roll_range(rng, 30.0, 320.0, level);
            (
                format!("+{value:.0} to Evasion Rating"),
                vec![(StatId::Evasion, ModType::Base, value, ModFlags::empty())],
            )
        }
        Template::EnergyShield => {
            let value = roll_range(rng, 8.0, 110.0, level);
            (
                format!("+{value:.0} to maximum Energy Shield"),
                vec![(
                    StatId::EnergyShield,
                    ModType::Base,
                    value,
                    ModFlags::empty(),
                )],
            )
        }
        Template::LifeInc => {
            let value = roll_range(rng, 3.0, 12.0, level);
            (
                format!("{value:.0}% increased maximum Life"),
                vec![(StatId::Life, ModType::Inc, value, ModFlags::empty())],
            )
        }
        Template::PhysicalInc => {
            let value = roll_range(rng, 30.0, 150.0, level);
            (
                format!("{value:.0}% increased Physical Damage"),
                vec![(
                    StatId::PhysicalDamage,
                    ModType::Inc,
                    value,
                    ModFlags::empty(),
                )],
            )
        }
        Template::AddedPhysical => {
            let low = roll_range(rng, 4.0, 40.0, level);
            let high = roll_range(rng, low + 6.0, low + 60.0, level);
            (
                format!("Adds {low:.0} to {high:.0} Physical Damage"),
                vec![
                    (StatId::PhysicalMin, ModType::Base, low, ModFlags::empty()),
                    (StatId::PhysicalMax, ModType::Base, high, ModFlags::empty()),
                ],
            )
        }
        Template::AddedCold => {
            added_elemental(rng, level, "Cold", StatId::ColdMin, StatId::ColdMax, 1.0)
        }
        Template::AddedLightning => added_elemental(
            rng,
            level,
            "Lightning",
            StatId::LightningMin,
            StatId::LightningMax,
            1.0,
        ),
        Template::AddedChaos => {
            let low = roll_range(rng, 3.0, 25.0, level);
            let high = roll_range(rng, low + 5.0, low + 40.0, level);
            (
                format!("Adds {low:.0} to {high:.0} Chaos Damage"),
                vec![
                    (StatId::ChaosMin, ModType::Base, low, ModFlags::empty()),
                    (StatId::ChaosMax, ModType::Base, high, ModFlags::empty()),
                ],
            )
        }
        Template::Spirit => {
            let value = roll_range(rng, 5.0, 30.0, level);
            (
                format!("+{value:.0} to Spirit"),
                vec![(StatId::Spirit, ModType::Base, value, ModFlags::empty())],
            )
        }
        Template::Deflection => {
            let value = roll_range(rng, 20.0, 250.0, level);
            (
                format!("+{value:.0} to Deflection Rating"),
                vec![(
                    StatId::DeflectionRating,
                    ModType::Base,
                    value,
                    ModFlags::empty(),
                )],
            )
        }
        Template::Strength => attribute(rng, level, "Strength", StatId::Str),
        Template::Dexterity => attribute(rng, level, "Dexterity", StatId::Dex),
        Template::Intelligence => attribute(rng, level, "Intelligence", StatId::Int),
        Template::AllAttributes => {
            let value = roll_range(rng, 5.0, 20.0, level);
            (
                format!("+{value:.0} to all Attributes"),
                vec![
                    (StatId::Str, ModType::Base, value, ModFlags::empty()),
                    (StatId::Dex, ModType::Base, value, ModFlags::empty()),
                    (StatId::Int, ModType::Base, value, ModFlags::empty()),
                ],
            )
        }
        Template::FireResist => resist(rng, level, "Fire", StatId::FireResist),
        Template::ColdResist => resist(rng, level, "Cold", StatId::ColdResist),
        Template::LightningResist => resist(rng, level, "Lightning", StatId::LightningResist),
        Template::AllElementalResist => {
            let value = roll_range(rng, 5.0, 20.0, level);
            (
                format!("+{value:.0}% to all Elemental Resistances"),
                vec![
                    (StatId::FireResist, ModType::Base, value, ModFlags::empty()),
                    (StatId::ColdResist, ModType::Base, value, ModFlags::empty()),
                    (
                        StatId::LightningResist,
                        ModType::Base,
                        value,
                        ModFlags::empty(),
                    ),
                ],
            )
        }
        Template::ChaosResist => resist(rng, level, "Chaos", StatId::ChaosResist),
        Template::AttackSpeed => {
            let value = roll_range(rng, 5.0, 20.0, level);
            (
                format!("{value:.0}% increased Attack Speed"),
                vec![(StatId::Speed, ModType::Inc, value, ModFlags::Attack)],
            )
        }
        Template::CastSpeed => {
            let value = roll_range(rng, 4.0, 16.0, level);
            (
                format!("{value:.0}% increased Cast Speed"),
                vec![(StatId::Speed, ModType::Inc, value, ModFlags::Spell)],
            )
        }
        Template::CritChance => {
            let value = roll_range(rng, 8.0, 35.0, level);
            (
                format!("{value:.0}% increased Critical Hit Chance"),
                vec![(StatId::CritChance, ModType::Inc, value, ModFlags::empty())],
            )
        }
        Template::CritDamage => {
            let value = roll_range(rng, 8.0, 35.0, level);
            (
                format!("{value:.0}% increased Critical Damage Bonus"),
                vec![(
                    StatId::CritMultiplier,
                    ModType::Inc,
                    value,
                    ModFlags::empty(),
                )],
            )
        }
        Template::Accuracy => {
            let value = roll_range(rng, 40.0, 400.0, level);
            (
                format!("+{value:.0} to Accuracy Rating"),
                vec![(StatId::Accuracy, ModType::Base, value, ModFlags::empty())],
            )
        }
        Template::DeflectionInc => {
            let value = roll_range(rng, 8.0, 40.0, level);
            (
                format!("{value:.0}% increased Deflection Rating"),
                vec![(
                    StatId::DeflectionRating,
                    ModType::Inc,
                    value,
                    ModFlags::empty(),
                )],
            )
        }
    }
}

fn added_elemental(
    rng: &mut ChaCha8Rng,
    level: u32,
    name: &str,
    min_stat: StatId,
    max_stat: StatId,
    _weight: f32,
) -> (String, Vec<(StatId, ModType, f32, ModFlags)>) {
    let low = roll_range(rng, 4.0, 40.0, level);
    let high = roll_range(rng, low + 6.0, low + 60.0, level);
    (
        format!("Adds {low:.0} to {high:.0} {name} Damage"),
        vec![
            (min_stat, ModType::Base, low, ModFlags::empty()),
            (max_stat, ModType::Base, high, ModFlags::empty()),
        ],
    )
}

fn attribute(
    rng: &mut ChaCha8Rng,
    level: u32,
    name: &str,
    stat: StatId,
) -> (String, Vec<(StatId, ModType, f32, ModFlags)>) {
    let value = roll_range(rng, 6.0, 35.0, level);
    (
        format!("+{value:.0} to {name}"),
        vec![(stat, ModType::Base, value, ModFlags::empty())],
    )
}

fn resist(
    rng: &mut ChaCha8Rng,
    level: u32,
    name: &str,
    stat: StatId,
) -> (String, Vec<(StatId, ModType, f32, ModFlags)>) {
    let value = roll_range(rng, 8.0, 45.0, level);
    (
        format!("+{value:.0}% to {name} Resistance"),
        vec![(stat, ModType::Base, value, ModFlags::empty())],
    )
}

fn pick_base<'a>(
    ir: &'a GameIr,
    rng: &mut ChaCha8Rng,
    item_type: &str,
    level: u32,
    weapon: bool,
) -> &'a BaseItemIr {
    let mut candidates: Vec<&BaseItemIr> = ir
        .bases
        .iter()
        .filter(|base| base.item_type.eq_ignore_ascii_case(item_type))
        .filter(|base| u32::from(base.req_level) <= level)
        .filter(|base| {
            !base.name.starts_with("Runeforged") && !base.name.starts_with("Runemastered")
        })
        .filter(|base| {
            if weapon {
                base.phys_max > 0.0 && base.aps_base > 0.0 && base.crit_base > 0.0
            } else if item_type == "Shield" {
                base.block_chance > 0.0
                    && (base.armour > 0.0 || base.evasion > 0.0 || base.energy_shield > 0.0)
            } else if matches!(item_type, "Quiver" | "Amulet" | "Ring" | "Belt") {
                true
            } else {
                base.armour > 0.0 || base.evasion > 0.0 || base.energy_shield > 0.0
            }
        })
        .collect();
    if candidates.is_empty() {
        candidates = ir
            .bases
            .iter()
            .filter(|base| base.item_type.eq_ignore_ascii_case(item_type))
            .filter(|base| u32::from(base.req_level) <= level)
            .collect();
    }
    candidates
        .choose(rng)
        .copied()
        .or_else(|| {
            ir.bases
                .iter()
                .find(|base| base.item_type.eq_ignore_ascii_case(item_type))
        })
        .expect("IR contains the requested item base")
}

fn pick_runes<'a>(
    ir: &'a GameIr,
    rng: &mut ChaCha8Rng,
    slot_type: &str,
    count: usize,
) -> Vec<&'a str> {
    let pool: Vec<&str> = ir
        .runes
        .iter()
        .filter(|rune| {
            if !rune.slot_type.eq_ignore_ascii_case(slot_type) || rune.mod_len == 0 {
                return false;
            }
            let start = rune.mod_offset as usize;
            let end = start.saturating_add(rune.mod_len as usize);
            ir.mods.get(start..end).is_none_or(|mods| {
                mods.iter().all(|compiled| {
                    let name = ir.stat_name(compiled.stat);
                    compiled.tag_len == 0
                        && !(name.contains("Fire")
                            || name.contains("Ignite")
                            || name == "AllDamageCanIgnite"
                            || name == "ElementalDamage"
                            || name == "GemProperty"
                            || name.contains("GemLevel")
                            || name.contains("SkillGemLevel"))
                })
            })
        })
        .map(|rune| rune.name.as_str())
        .collect();
    (0..count)
        .filter_map(|_| pool.choose(rng).copied())
        .collect()
}

fn item_text(
    name: &str,
    base: &str,
    item_level: u32,
    quality: u32,
    sockets: usize,
    runes: &[&str],
    mods: &[String],
) -> String {
    let mut raw = format!("Rarity: RARE\n{name}\n{base}\n--------\nItem Level: {item_level}\n");
    if quality > 0 {
        raw.push_str(&format!("Quality: {quality}\n"));
    }
    if sockets > 0 {
        let sockets_line = std::iter::repeat_n("S", sockets)
            .collect::<Vec<_>>()
            .join(" ");
        raw.push_str(&format!("Sockets: {sockets_line}\n"));
        for index in 0..sockets {
            let rune = runes.get(index).copied().unwrap_or("None");
            raw.push_str(&format!("Rune: {rune}\n"));
        }
    }
    raw.push_str("--------\n");
    for modifier in mods {
        raw.push_str(modifier);
        raw.push('\n');
    }
    raw
}

fn make_weapon(
    ir: &GameIr,
    rng: &mut ChaCha8Rng,
    weapon_kind: &str,
    level: u32,
    id: u32,
    slot_name: &str,
) -> (ItemSpec, ParsedItem) {
    let base = pick_base(ir, rng, weapon_kind, level, true);
    let quality = rng.gen_range(0..=20_u32);
    let sockets = rng.gen_range(0..=2_usize);
    let runes = pick_runes(ir, rng, "weapon", sockets);
    let mut templates = prefix_templates(ItemCategory::Weapon);
    templates.shuffle(rng);
    let extra_prefixes = rng.gen_range(0..=1_usize);
    let mut chosen_prefixes: Vec<Template> = Vec::new();
    for template in templates {
        if chosen_prefixes.len() == extra_prefixes {
            break;
        }
        chosen_prefixes.push(template);
    }
    let mut suffixes = suffix_templates(ItemCategory::Weapon);
    suffixes.shuffle(rng);
    let suffix_count = rng.gen_range(0..=3_usize);
    let chosen_suffixes: Vec<Template> = suffixes.into_iter().take(suffix_count).collect();

    let mut mod_lines = Vec::new();
    let mut parsed = ParsedItem::new(base.name.clone());
    parsed.item_type = base.item_type.clone();
    parsed.quality = u8::try_from(quality).unwrap_or(20);
    parsed.prefix_count = u8::try_from(chosen_prefixes.len() + 2).unwrap_or(3);
    parsed.suffix_count = u8::try_from(chosen_suffixes.len()).unwrap_or(0);
    parsed.skip_base_implicits = true;

    // Weapons always carry a local physical roll and a local physical percentage
    // so random builds actually exercise the local weapon pipeline.
    let (line, mods) = roll_mod(Template::AddedPhysical, rng, level);
    mod_lines.push(line);
    add_parsed_mods(&mut parsed, &mods, ItemCategory::Weapon);
    let (line, mods) = roll_mod(Template::PhysicalInc, rng, level);
    mod_lines.push(line);
    add_parsed_mods(&mut parsed, &mods, ItemCategory::Weapon);

    for template in chosen_prefixes {
        if matches!(template, Template::AddedPhysical | Template::PhysicalInc) {
            continue;
        }
        let (line, mods) = roll_mod(template, rng, level);
        mod_lines.push(line);
        add_parsed_mods(&mut parsed, &mods, ItemCategory::Weapon);
    }
    for template in chosen_suffixes {
        let (line, mods) = roll_mod(template, rng, level);
        mod_lines.push(line);
        add_parsed_mods(&mut parsed, &mods, ItemCategory::Weapon);
    }
    for rune in &runes {
        parsed.runes.push(RuneSocket::new(*rune));
    }
    let text = item_text(
        &format!("{weapon_kind} of the Forge"),
        &base.name,
        u32::from(base.req_level).max(level),
        quality,
        sockets,
        &runes,
        &mod_lines,
    );
    (
        ItemSpec {
            id,
            raw: text,
            slot: Some(slot_name.to_string()),
        },
        parsed,
    )
}

fn make_armour_item(
    ir: &GameIr,
    rng: &mut ChaCha8Rng,
    base_type: &str,
    level: u32,
    id: u32,
    slot_name: &str,
    category: ItemCategory,
) -> (ItemSpec, ParsedItem) {
    let base = pick_base(ir, rng, base_type, level, false);
    // Quivers use the jewellery mod rules in PoB2 (no local armour data).
    let category = if base.item_type.eq_ignore_ascii_case("Quiver") {
        ItemCategory::Jewellery
    } else {
        category
    };
    let quality = if matches!(category, ItemCategory::Armour | ItemCategory::OffHand) {
        rng.gen_range(0..=20_u32)
    } else {
        0
    };
    let socket_slot = match category {
        ItemCategory::Armour | ItemCategory::OffHand => "armour",
        _ => "",
    };
    let sockets = if socket_slot.is_empty() {
        0
    } else {
        rng.gen_range(0..=2_usize)
    };
    let runes = if sockets > 0 {
        pick_runes(ir, rng, socket_slot, sockets)
    } else {
        Vec::new()
    };
    let mut prefixes = prefix_templates(category);
    prefixes.shuffle(rng);
    let extra_prefixes = if matches!(category, ItemCategory::Armour | ItemCategory::OffHand) {
        rng.gen_range(0..=2_usize)
    } else {
        rng.gen_range(0..=3_usize)
    };
    let chosen_prefixes: Vec<Template> = prefixes.into_iter().take(extra_prefixes).collect();
    let mut suffixes = suffix_templates(category);
    suffixes.shuffle(rng);
    let suffix_count = rng.gen_range(0..=3_usize);
    let chosen_suffixes: Vec<Template> = suffixes.into_iter().take(suffix_count).collect();

    let mut mod_lines = Vec::new();
    let mut parsed = ParsedItem::new(base.name.clone());
    parsed.item_type = base.item_type.clone();
    parsed.quality = u8::try_from(quality).unwrap_or(20);
    parsed.prefix_count = u8::try_from(chosen_prefixes.len() + 1).unwrap_or(3);
    parsed.suffix_count = u8::try_from(chosen_suffixes.len()).unwrap_or(0);
    parsed.skip_base_implicits = true;

    // Armour pieces always carry one flat and one percentage local defence roll.
    if matches!(category, ItemCategory::Armour | ItemCategory::OffHand) {
        let defence_template = match rng.gen_range(0..3) {
            0 if base.armour > 0.0 => Template::Armour,
            1 if base.evasion > 0.0 => Template::Evasion,
            2 if base.energy_shield > 0.0 => Template::EnergyShield,
            _ => Template::Life,
        };
        if !matches!(defence_template, Template::Life) {
            let (line, mods) = roll_mod(defence_template, rng, level);
            mod_lines.push(line);
            add_parsed_mods(&mut parsed, &mods, category);
        }
    }

    for template in chosen_prefixes.into_iter().chain(chosen_suffixes) {
        let (line, mods) = roll_mod(template, rng, level);
        mod_lines.push(line);
        add_parsed_mods(&mut parsed, &mods, category);
    }
    for rune in &runes {
        parsed.runes.push(RuneSocket::new(*rune));
    }
    let text = item_text(
        &format!("{base_type} of the Forge"),
        &base.name,
        u32::from(base.req_level).max(level),
        quality,
        sockets,
        &runes,
        &mod_lines,
    );
    (
        ItemSpec {
            id,
            raw: text,
            slot: Some(slot_name.to_string()),
        },
        parsed,
    )
}

fn add_parsed_mods(
    parsed: &mut ParsedItem,
    mods: &[(StatId, ModType, f32, ModFlags)],
    category: ItemCategory,
) {
    for &(stat, mod_type, value, flags) in mods {
        let compiled = CompiledMod {
            stat: stat.as_u16(),
            mod_type,
            value,
            flags: flags.bits(),
            keyword_flags: 0,
            tag_offset: 0,
            tag_len: 0,
        };
        let local = match category {
            ItemCategory::Weapon => pob_calc::weapon::is_local_weapon_stat(stat.as_str()),
            ItemCategory::Armour | ItemCategory::OffHand => {
                pob_calc::weapon::is_local_armour_stat(stat.as_str())
            }
            ItemCategory::Jewellery => false,
        };
        if local {
            parsed.local_mods.push(compiled);
        } else {
            parsed.global_mods.push(compiled);
        }
    }
}

fn slot_to_parsed(slot: &str) -> Option<&str> {
    match slot {
        "Helmet" | "Body Armour" | "Gloves" | "Boots" | "Amulet" | "Ring 1" | "Ring 2" | "Belt" => {
            Some(slot)
        }
        _ => None,
    }
}

fn set_equipment_slot(parsed: &mut EquipmentSet, slot: &str, item: ParsedItem) {
    match slot {
        "Helmet" => parsed.helmet = Some(item),
        "Body Armour" => parsed.body_armour = Some(item),
        "Gloves" => parsed.gloves = Some(item),
        "Boots" => parsed.boots = Some(item),
        "Amulet" => parsed.amulet = Some(item),
        "Ring 1" => parsed.ring1 = Some(item),
        "Ring 2" => parsed.ring2 = Some(item),
        "Belt" => parsed.belt = Some(item),
        _ => {}
    }
}

fn build_summary(spec: &BuildSpec, input: &CalcBuildInput) -> String {
    let mut summary = format!(
        "Lv {} {} {}; weapon_set={}; skill={} (lvl {}); supports={:?}; nodes={}",
        spec.level,
        spec.ascendancy_name,
        spec.class_name,
        input.active_weapon_set,
        input.main_skill.skill_id,
        input.main_skill.level,
        input
            .main_skill
            .supports
            .iter()
            .map(|support| support.skill_id.as_str())
            .collect::<Vec<_>>(),
        spec.passive_nodes.len()
    );
    summary.push_str("; items:");
    for item in &spec.items {
        if let Some(slot) = &item.slot {
            summary.push_str(&format!("\n--- {slot} ---\n{}", item.raw));
        }
    }
    summary.push_str(&format!("\n--- nodes ---\n{:?}", spec.passive_nodes));
    summary
}

#[cfg(test)]
mod tests {
    use super::{DriftMetric, DriftReport, fuzz_drift, relative_error};

    #[test]
    fn relative_error_is_zero_for_equal_values() {
        assert_eq!(relative_error(100.0, 100.0), 0.0);
        assert_eq!(relative_error(0.0, 0.0), 0.0);
    }

    #[test]
    fn relative_error_handles_zero_expectation() {
        assert_eq!(relative_error(0.0, 4.0), 4.0);
        assert_eq!(relative_error(0.0, -4.0), 4.0);
    }

    #[test]
    fn relative_error_uses_absolute_expectation() {
        let error = relative_error(-100.0, -90.0);
        assert!((error - 0.1).abs() < f64::EPSILON);
    }

    #[test]
    fn report_tracks_failures() {
        let mut report = DriftReport::default();
        report.push(DriftMetric::new("dps", 1000.0, 990.0, 0.05));
        assert!(report.is_pass());
        report.push(DriftMetric::new("life", 1000.0, 800.0, 0.05));
        assert!(!report.is_pass());
        assert!(report.max_relative_error >= 0.2);
    }

    #[test]
    fn report_from_metrics_is_empty_by_default() {
        let report = DriftReport::from_metrics(Vec::new());
        assert!(report.passed);
        assert_eq!(report.max_relative_error, 0.0);
    }

    #[test]
    fn fuzz_drift_ignores_two_tiny_values() {
        assert_eq!(fuzz_drift(0.0, 1e-9), 0.0);
        assert_eq!(fuzz_drift(1e-9, 0.0), 0.0);
        assert!(fuzz_drift(0.0, 0.5) > 0.4);
    }
}
