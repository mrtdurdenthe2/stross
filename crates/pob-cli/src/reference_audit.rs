//! Audit an externally authored PoB2 build (share code or XML) against
//! Headless PoB2, `pob-calc`, and `pob-sim`.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};
use pob_calc::ScratchEval;
use pob_calc::pipeline::CalcEngine;
use pob_ir::GameIr;
use pob_oracle::{OraclePool, decode_share_code, parse_pob2_xml, spec_to_calc_input};
use pob_sim::{EarnedSources, SimBuildProfile, SimConfig, simulate_boss};
use serde_json::{Value, json};

/// Options for [`run_reference_audit`].
#[derive(Debug, Clone)]
pub struct ReferenceAuditOptions {
    pub ir_path: std::path::PathBuf,
    pub pob_dir: std::path::PathBuf,
    pub workers: usize,
    /// Share code (`eNrt...`) or raw PoB2 XML, read from `--file`.
    pub code_or_xml: String,
    /// Optional SVG picture of the build's allocated passive tree.
    pub tree_image: Option<std::path::PathBuf>,
}

fn rel(calc: f64, pob: f64) -> f64 {
    if pob.abs() < 1e-9 {
        if calc.abs() < 1e-9 { 0.0 } else { calc.abs() }
    } else {
        ((calc - pob) / pob).abs()
    }
}

/// Evaluate the build through all three engines and return a JSON report.
pub fn run_reference_audit(options: &ReferenceAuditOptions) -> Result<Value> {
    let ir: GameIr = pob_ir::deserialize_ir(&options.ir_path)
        .with_context(|| format!("failed to load IR from {}", options.ir_path.display()))?;
    let trimmed = options.code_or_xml.trim();
    let xml = if trimmed.starts_with('<') {
        trimmed.to_string()
    } else {
        decode_share_code(trimmed).context("failed to decode share code")?
    };
    let spec = parse_pob2_xml(&xml).context("failed to parse PoB2 XML")?;
    let (input, import_report) = spec_to_calc_input(&ir, &spec);
    if let Some(path) = &options.tree_image {
        let title = format!(
            "{} · Lv {} {} {}",
            input.main_skill.skill_id, spec.level, spec.ascendancy_name, spec.class_name
        );
        let svg = crate::tree_image::render_tree_svg_for_input(&ir, &input, &title);
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed to create {}", parent.display()))?;
        }
        std::fs::write(path, svg)
            .with_context(|| format!("failed to write tree image to {}", path.display()))?;
    }

    let engine = CalcEngine::new();
    let snapshot = engine.prepare_snapshot(&ir, &input);
    let mut scratch = ScratchEval::new();
    let calc = engine.evaluate_tree_delta(&ir, &snapshot, &[], &[], &mut scratch);

    let mut earned = EarnedSources::default();
    for aux in &input.auxiliary_skills {
        match aux.skill_id.as_str() {
            "SnipersMarkPlayer" => earned.has_snipers_mark = true,
            "AssassinsMarkPlayer" => earned.has_assassins_mark = true,
            "DespairPlayer" => earned.has_despair = true,
            _ => {}
        }
    }
    let profile = SimBuildProfile::from_calc_output(&snapshot, &calc, earned);
    let sim = simulate_boss(&profile, &SimConfig::default());

    let pool = OraclePool::new(Some(&options.pob_dir), options.workers.clamp(1, 4)).with_context(
        || {
            format!(
                "failed to start Headless PoB2 from {}",
                options.pob_dir.display()
            )
        },
    )?;
    let oracle = pool
        .eval_share_code(&pob_oracle::encode_share_code(&xml)?)
        .context("Headless PoB2 evaluation failed")?;

    let drift: BTreeMap<String, f64> = [
        ("life", (calc.life, oracle.life)),
        ("mana", (calc.mana, oracle.mana)),
        ("energy_shield", (calc.energy_shield, oracle.energy_shield)),
        ("spirit", (calc.spirit, oracle.spirit)),
        ("crit_chance", (calc.crit_chance, oracle.crit_chance)),
        ("speed", (calc.speed, oracle.speed)),
        (
            "average_damage",
            (calc.average_damage, oracle.average_damage),
        ),
        ("total_dps", (calc.total_dps, oracle.total_dps)),
        ("combined_dps", (calc.combined_dps, oracle.combined_dps)),
    ]
    .into_iter()
    .map(|(k, (c, p))| (k.to_string(), rel(c, p)))
    .collect();

    let mut missing: Vec<String> = Vec::new();
    if !import_report.unparsed_lines.is_empty() {
        missing.push(format!(
            "{} item/skill lines could not be converted to native mods (see import.unparsed_lines); their stats are missing from pob-calc",
            import_report.unparsed_lines.len()
        ));
    }
    if !input.jewels.is_empty() {
        missing.push(format!(
            "{} socketed jewel(s) imported (radius effects approximated by tree-coordinate distance)",
            input.jewels.len()
        ));
    }
    if oracle.full_dps > 0.0 && (oracle.full_dps - oracle.combined_dps).abs() > 1.0 {
        missing.push(format!(
            "PoB2 full DPS ({:.0}) exceeds main-skill combined DPS ({:.0}): multi-skill/full-DPS aggregation is not modelled by pob-calc/pob-sim (single main skill)",
            oracle.full_dps, oracle.combined_dps
        ));
    }
    if calc.flask_charge_cost_per_cast > 0.0 {
        missing.push(format!(
            "main skill consumes {:.0} Mana Flask charges per cast; sim flask pool max {:.0}, generation {:.2}/s",
            calc.flask_charge_cost_per_cast,
            calc.mana_flask_max_charges,
            calc.flask_charges_per_s
        ));
    }

    Ok(json!({
        "build": {
            "level": spec.level,
            "class_name": spec.class_name,
            "ascendancy_name": spec.ascendancy_name,
            "main_skill_id": input.main_skill.skill_id,
            "main_skill_name": snapshot.skill.name,
            "supports": input.main_skill.supports.iter().map(|s| s.skill_id.clone()).collect::<Vec<_>>(),
            "auxiliary_skills": input.auxiliary_skills.iter().map(|s| s.skill_id.clone()).collect::<Vec<_>>(),
            "passive_count": spec.passive_nodes.len(),
            "item_count": spec.items.len(),
            "jewel_count": input.jewels.len(),
        },
        "pob2": {
            "life": oracle.life, "mana": oracle.mana, "energy_shield": oracle.energy_shield,
            "spirit": oracle.spirit, "str": oracle.str, "dex": oracle.dex, "int": oracle.int,
            "fire_res": oracle.fire_res, "cold_res": oracle.cold_res,
            "lightning_res": oracle.lightning_res, "chaos_res": oracle.chaos_res,
            "crit_chance": oracle.crit_chance, "crit_multiplier": oracle.crit_multiplier,
            "speed": oracle.speed, "average_damage": oracle.average_damage,
            "total_dps": oracle.total_dps, "combined_dps": oracle.combined_dps,
            "full_dps": oracle.full_dps, "ignite_dps": oracle.ignite_dps,
            "mana_cost": oracle.mana_cost, "mana_regen": oracle.mana_regen,
            "main_skill_name": oracle.main_skill_name,
        },
        "pob_calc": {
            "life": calc.life, "mana": calc.mana, "energy_shield": calc.energy_shield,
            "armour": calc.armour, "evasion": calc.evasion, "block_chance": calc.block_chance,
            "spirit": calc.spirit, "str": calc.str, "dex": calc.dex, "int": calc.int,
            "fire_res": calc.fire_res, "cold_res": calc.cold_res,
            "lightning_res": calc.lightning_res, "chaos_res": calc.chaos_res,
            "crit_chance": calc.crit_chance, "crit_multiplier": calc.crit_multiplier,
            "speed": calc.speed, "hit_speed": calc.hit_speed,
            "average_damage": calc.average_damage, "total_dps": calc.total_dps,
            "combined_dps": calc.combined_dps, "full_dps": calc.full_dps, "ignite_dps": calc.ignite_dps,
            "mana_cost": calc.mana_cost, "mana_regen": calc.mana_regen,
            "can_inflict_freeze": calc.can_inflict_freeze,
            "can_inflict_electrocute": calc.can_inflict_electrocute,
            "can_inflict_pin": calc.can_inflict_pin,
            "flask_charge_cost_per_cast": calc.flask_charge_cost_per_cast,
            "mana_flask_max_charges": calc.mana_flask_max_charges,
            "flask_charges_per_s": calc.flask_charges_per_s,
            "is_legal": calc.legality.is_legal(),
        },
        "pob_sim": {
            "effective_dps": sim.effective_dps, "sheet_dps": sim.sheet_dps,
            "casts_completed": sim.casts_completed, "hits_landed": sim.hits_landed,
            "oom_events": sim.oom_events, "is_oom": sim.is_oom,
            "flask_starved_casts": sim.flask_starved_casts,
            "min_flask_charges_observed": sim.min_flask_charges_observed,
            "flask_charges_consumed": sim.flask_charges_consumed,
            "flask_uses": sim.flask_uses,
            "mana_remnants_collected": sim.mana_remnants_collected,
            "ignite_damage_total": sim.ignite_damage_total,
        },
        "drift_calc_vs_pob2": drift,
        "sim_vs_calc_total_ratio": if calc.total_dps > 0.0 { sim.effective_dps / calc.total_dps } else { 0.0 },
        "import": import_report,
        "missing_mechanics": missing,
    }))
}

/// Read a share-code/XML file and run the reference audit.
pub fn run_reference_audit_file(
    ir_path: &Path,
    pob_dir: &Path,
    workers: usize,
    code_path: &Path,
    tree_image: Option<&Path>,
) -> Result<Value> {
    let code_or_xml = std::fs::read_to_string(code_path)
        .with_context(|| format!("failed to read {}", code_path.display()))?;
    run_reference_audit(&ReferenceAuditOptions {
        ir_path: ir_path.to_path_buf(),
        pob_dir: pob_dir.to_path_buf(),
        workers,
        code_or_xml,
        tree_image: tree_image.map(Path::to_path_buf),
    })
}
