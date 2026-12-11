#![deny(clippy::all)]

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use pob_cli::audit::{AuditOptions, run_audit};
use pob_cli::export::export_candidate_to_pob;
use pob_ir::compiler::{CompileOptions, run as run_ir_compiler};
use pob_oracle::{OraclePool, reference_builds};
use serde_json::json;

const POB_REPO: &str = "https://github.com/PathOfBuildingCommunity/PathOfBuilding-PoE2.git";

#[derive(Debug, Parser)]
#[command(
    name = "pob-cli",
    about = "poe2-forge Path of Building oracle and build tooling"
)]
struct Cli {
    #[command(subcommand)]
    command: CommandKind,
}

#[derive(Debug, Subcommand)]
enum CommandKind {
    /// Clone or update the vendored PathOfBuilding-PoE2 checkout.
    Sync {
        #[arg(long, default_value = "vendor/PathOfBuilding-PoE2")]
        pob_dir: PathBuf,
    },
    /// Evaluate the five Phase 0 reference share codes through Headless PoB2.
    OracleTest {
        #[arg(long, default_value = "vendor/PathOfBuilding-PoE2")]
        pob_dir: PathBuf,
        #[arg(long, default_value_t = 2)]
        workers: usize,
    },
    /// Compile a PoB2 build into the native IR (Phase 1).
    CompileIr {
        #[arg(long, default_value = "vendor/PathOfBuilding-PoE2")]
        pob_dir: PathBuf,
        #[arg(long, default_value = "data/ir.rkyv")]
        out_ir: PathBuf,
        #[arg(long, default_value = "crates/pob-ir/src/stat_ids.rs")]
        out_stat_ids: PathBuf,
        #[arg(long, default_value = "data/unparsed_report.json")]
        out_unparsed: PathBuf,
        #[arg(long)]
        raw_json: Option<PathBuf>,
        #[arg(long)]
        skip_lua: bool,
    },
    /// Verify native calculations against the oracle (Phase 2).
    Verify {
        /// Number of randomized builds to evaluate.
        #[arg(long, default_value_t = 1_000)]
        count: usize,
        /// Deterministic master seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Number of parallel Headless PoB2 workers.
        #[arg(long, default_value_t = 8)]
        workers: usize,
        /// Maximum allowed relative drift per metric.
        #[arg(long, default_value_t = 0.0001)]
        max_drift: f64,
        /// Compiled IR archive.
        #[arg(long, default_value = "data/ir.rkyv")]
        ir: PathBuf,
        /// Vendored PathOfBuilding-PoE2 checkout.
        #[arg(long, default_value = "vendor/PathOfBuilding-PoE2")]
        pob_dir: PathBuf,
    },
    /// Run the optimizer (Phase 4).
    Optimize {
        /// Compiled IR archive.
        #[arg(long, default_value = "data/ir.rkyv")]
        ir: PathBuf,
        /// Deterministic master seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Number of worker threads (clamped to 1..=6).
        #[arg(long, default_value_t = 4)]
        threads: usize,
        /// Number of Block Coordinate Descent cycles per stage/niche.
        #[arg(long, default_value_t = 3)]
        bcd_cycles: usize,
        /// Simulated Annealing iterations per BCD cycle.
        #[arg(long, default_value_t = 180)]
        sa_iters: usize,
        /// Enable the modular Day-0 1.0.0 Shadow mechanics overlay.
        #[arg(long)]
        shadow_overlay: bool,
        /// Restrict the sweep to one main skill (id or display name).
        #[arg(long)]
        main_skill: Option<String>,
        /// Restrict the sweep to one progression stage (`early|mid|late`).
        #[arg(long)]
        stage: Option<String>,
        /// Optional output JSON file path (prints to stdout when omitted).
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Run Phase 5 verification, zero-drift export, blind sanity, and adversarial audit.
    Audit {
        /// Compiled IR archive.
        #[arg(long, default_value = "data/ir.rkyv")]
        ir: PathBuf,
        /// Vendored PathOfBuilding-PoE2 checkout.
        #[arg(long, default_value = "vendor/PathOfBuilding-PoE2")]
        pob_dir: PathBuf,
        /// Deterministic master seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Number of optimizer worker threads (clamped to 1..=6).
        #[arg(long, default_value_t = 4)]
        threads: usize,
        /// Number of Headless PoB2 workers (clamped to 1..=4).
        #[arg(long, default_value_t = 4)]
        workers: usize,
        /// Number of top winners to audit.
        #[arg(long, default_value_t = 10)]
        top_k: usize,
        /// Maximum allowed relative drift per metric.
        #[arg(long, default_value_t = 0.0001)]
        max_drift: f64,
        /// Enable the modular Day-0 1.0.0 Shadow mechanics overlay for the primary sweep.
        #[arg(long)]
        shadow_overlay: bool,
        /// Optional output JSON file path (prints to stdout when omitted).
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Audit an externally authored build (share code or XML file) against
    /// Headless PoB2, `pob-calc`, and `pob-sim`.
    AuditBuild {
        /// File containing a PoB2 share code or raw PoB2 XML.
        #[arg(long)]
        file: PathBuf,
        /// Compiled IR archive.
        #[arg(long, default_value = "data/ir.rkyv")]
        ir: PathBuf,
        /// Vendored PathOfBuilding-PoE2 checkout.
        #[arg(long, default_value = "vendor/PathOfBuilding-PoE2")]
        pob_dir: PathBuf,
        /// Number of Headless PoB2 workers (clamped to 1..=4).
        #[arg(long, default_value_t = 2)]
        workers: usize,
        /// Optional SVG picture of the build's allocated passive tree.
        #[arg(long)]
        tree_image: Option<PathBuf>,
        /// Optional output JSON file path (prints to stdout when omitted).
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Export an optimized build back to Path of Building 2 share code.
    ExportPob {
        /// Compiled IR archive.
        #[arg(long, default_value = "data/ir.rkyv")]
        ir: PathBuf,
        /// Deterministic master seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Number of optimizer worker threads (clamped to 1..=6).
        #[arg(long, default_value_t = 4)]
        threads: usize,
        /// Progression stage to export (`late`, `mid`, or `early`).
        #[arg(long, default_value = "late")]
        stage: String,
        /// 1-based rank among winners matching the requested stage.
        #[arg(long, default_value_t = 1)]
        rank: usize,
        /// Print only the raw PoB2 share code instead of JSON metadata.
        #[arg(long)]
        raw: bool,
        /// Enable the modular Day-0 1.0.0 Shadow mechanics overlay.
        #[arg(long)]
        shadow_overlay: bool,
        /// Restrict the sweep to one main skill (id or display name), locked
        /// to the requested stage (mirrors `optimize --main-skill --stage`).
        #[arg(long)]
        main_skill: Option<String>,
        /// Optional SVG picture of the selected build's passive tree.
        #[arg(long)]
        tree_image: Option<PathBuf>,
        /// Optional output file path (prints to stdout when omitted).
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        CommandKind::Sync { pob_dir } => sync(&pob_dir),
        CommandKind::OracleTest { pob_dir, workers } => oracle_test(&pob_dir, workers),
        CommandKind::CompileIr {
            pob_dir,
            out_ir,
            out_stat_ids,
            out_unparsed,
            raw_json,
            skip_lua,
        } => compile_ir(
            pob_dir,
            out_ir,
            out_stat_ids,
            out_unparsed,
            raw_json,
            skip_lua,
        ),
        CommandKind::Verify {
            count,
            seed,
            workers,
            max_drift,
            ir,
            pob_dir,
        } => verify(count, seed, workers, max_drift, &ir, &pob_dir),
        CommandKind::Optimize {
            ir,
            seed,
            threads,
            bcd_cycles,
            sa_iters,
            shadow_overlay,
            main_skill,
            stage,
            out,
        } => optimize_filtered(
            &ir,
            seed,
            threads,
            bcd_cycles,
            sa_iters,
            shadow_overlay,
            main_skill.as_deref(),
            stage.as_deref(),
            out.as_deref(),
        ),
        CommandKind::Audit {
            ir,
            pob_dir,
            seed,
            threads,
            workers,
            top_k,
            max_drift,
            shadow_overlay,
            out,
        } => audit(
            &ir,
            &pob_dir,
            seed,
            threads,
            workers,
            top_k,
            max_drift,
            shadow_overlay,
            out.as_deref(),
        ),
        CommandKind::AuditBuild {
            file,
            ir,
            pob_dir,
            workers,
            tree_image,
            out,
        } => audit_build(
            &ir,
            &pob_dir,
            workers,
            &file,
            tree_image.as_deref(),
            out.as_deref(),
        ),
        CommandKind::ExportPob {
            ir,
            seed,
            threads,
            stage,
            rank,
            raw,
            shadow_overlay,
            main_skill,
            tree_image,
            out,
        } => export_pob(
            &ir,
            seed,
            threads,
            &stage,
            rank,
            raw,
            shadow_overlay,
            main_skill.as_deref(),
            tree_image.as_deref(),
            out.as_deref(),
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn optimize_filtered(
    ir_path: &Path,
    seed: u64,
    threads: usize,
    bcd_cycles: usize,
    sa_iters: usize,
    shadow_overlay_enabled: bool,
    main_skill_filter: Option<&str>,
    stage_filter: Option<&str>,
    out_path: Option<&Path>,
) -> Result<()> {
    let ir = pob_ir::deserialize_ir(ir_path)
        .with_context(|| format!("failed to load IR from {}", ir_path.display()))?;
    let shadow_overlay = pob_sim::ShadowOverlayConfig {
        enabled: shadow_overlay_enabled,
        ..Default::default()
    };
    let stage_filter = match stage_filter.map(str::to_ascii_lowercase).as_deref() {
        Some("early") => Some(pob_opt::ProgressionStage::Early),
        Some("mid") => Some(pob_opt::ProgressionStage::Mid),
        Some("late") => Some(pob_opt::ProgressionStage::Late),
        Some(other) => bail!("invalid --stage `{other}`; expected early|mid|late"),
        None => None,
    };
    let config = pob_opt::OptimizerConfig {
        seed,
        bcd_cycles: bcd_cycles.max(1),
        sa_iterations_per_cycle: sa_iters.max(1),
        threads: threads.clamp(1, 6),
        shadow_overlay,
        main_skill_filter: main_skill_filter.map(str::to_string),
        stage_filter,
        ..pob_opt::OptimizerConfig::default()
    };
    let result = pob_opt::optimize_shadow_builds(&ir, &config);
    let rendered = serde_json::to_string_pretty(&result)?;
    if let Some(path) = out_path {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, &rendered).with_context(|| {
            format!("failed to write optimization output to {}", path.display())
        })?;
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "ok": true,
                "out": path,
                "seed": result.seed,
                "elapsed_ms": result.elapsed_ms,
                "evaluations_performed": result.evaluations_performed,
                "pareto_frontier_len": result.pareto_frontier.len(),
                "map_elites_len": result.map_elites.len(),
                "synergy_pairs_len": result.synergy_pairs.len(),
                "coupled_score": result.progression_plan.coupled_score,
            }))?
        );
    } else {
        println!("{rendered}");
    }
    Ok(())
}

fn verify(
    count: usize,
    seed: u64,
    workers: usize,
    max_drift: f64,
    ir: &Path,
    pob_dir: &Path,
) -> Result<()> {
    let options = pob_oracle::fuzz::FuzzOptions {
        count,
        seed,
        workers,
        max_drift,
        ir_path: ir.to_path_buf(),
        pob_dir: pob_dir.to_path_buf(),
    };
    let report = pob_oracle::fuzz::run_fuzz(&options)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    if !report.all_passed() {
        bail!(
            "{} of {} builds drifted by more than {:.6}",
            report.failed_builds,
            report.total_builds,
            max_drift
        );
    }
    Ok(())
}

fn run_git(args: &[&str], dir: Option<&Path>) -> Result<()> {
    let mut command = Command::new("git");
    if let Some(dir) = dir {
        command.arg("-C").arg(dir);
    }
    command.args(args);
    let status = command
        .status()
        .with_context(|| format!("failed to run git {}", args.join(" ")))?;
    if !status.success() {
        bail!("git {} failed with status {status}", args.join(" "));
    }
    Ok(())
}

fn sync(pob_dir: &Path) -> Result<()> {
    if pob_dir.join(".git").is_dir() {
        println!("Updating {}...", pob_dir.display());
        run_git(&["pull", "--ff-only"], Some(pob_dir))?;
    } else if pob_dir.exists() {
        bail!(
            "{} exists but is not a git checkout; move it aside or pass a different --pob-dir",
            pob_dir.display()
        );
    } else {
        println!("Cloning PathOfBuilding-PoE2 into {}...", pob_dir.display());
        let dir = pob_dir.to_string_lossy();
        run_git(&["clone", "--depth", "1", POB_REPO, dir.as_ref()], None)?;
    }
    println!("PathOfBuilding-PoE2 is ready at {}", pob_dir.display());
    Ok(())
}

fn oracle_test(pob_dir: &Path, workers: usize) -> Result<()> {
    let references = reference_builds();
    let codes: Vec<String> = references
        .iter()
        .map(|reference| reference.share_code.clone())
        .collect();

    let pool = OraclePool::new(Some(pob_dir), workers).with_context(|| {
        format!(
            "failed to start Headless PoB2 from {} (is luajit installed and the checkout synced?)",
            pob_dir.display()
        )
    })?;

    let results = pool.eval_batch_share_codes(&codes);

    let mut all_ok = true;
    let builds: Vec<_> = references
        .iter()
        .zip(results)
        .map(|(reference, result)| {
            let base = json!({
                "name": reference.name,
                "description": reference.description,
                "level": reference.level,
                "class": reference.class_name,
                "ascendancy": reference.ascendancy_name,
                "share_code": reference.share_code,
            });
            match result {
                Ok(output) => {
                    let mut value = base;
                    if let Some(object) = value.as_object_mut() {
                        object.insert("ok".to_string(), json!(true));
                        object.insert("metrics".to_string(), json!(output));
                    }
                    value
                }
                Err(error) => {
                    all_ok = false;
                    let mut value = base;
                    if let Some(object) = value.as_object_mut() {
                        object.insert("ok".to_string(), json!(false));
                        object.insert("error".to_string(), json!(error.to_string()));
                    }
                    value
                }
            }
        })
        .collect();

    let report = json!({
        "pob_dir": pob_dir,
        "workers": pool.len(),
        "all_ok": all_ok,
        "builds": builds,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);

    if !all_ok {
        bail!("one or more reference builds failed to evaluate");
    }
    Ok(())
}

fn compile_ir(
    pob_dir: PathBuf,
    out_ir: PathBuf,
    out_stat_ids: PathBuf,
    out_unparsed: PathBuf,
    raw_json: Option<PathBuf>,
    skip_lua: bool,
) -> Result<()> {
    let options = CompileOptions {
        pob_dir,
        out_ir,
        out_stat_ids,
        out_unparsed,
        raw_json,
        skip_lua,
        ..CompileOptions::default()
    };
    let report = run_ir_compiler(&options)?;
    report.print();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn audit(
    ir_path: &Path,
    pob_dir: &Path,
    seed: u64,
    threads: usize,
    workers: usize,
    top_k: usize,
    max_drift: f64,
    shadow_overlay: bool,
    out_path: Option<&Path>,
) -> Result<()> {
    let options = AuditOptions {
        ir_path: ir_path.to_path_buf(),
        pob_dir: pob_dir.to_path_buf(),
        seed,
        threads: threads.clamp(1, 6),
        workers: workers.clamp(1, 4),
        top_k: top_k.max(1),
        max_drift,
        shadow_overlay,
    };
    let report = run_audit(&options)?;
    let rendered = serde_json::to_string_pretty(&report)?;
    if let Some(path) = out_path {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, &rendered)
            .with_context(|| format!("failed to write audit output to {}", path.display()))?;
    }
    println!("{rendered}");
    if !report.all_passed {
        bail!(
            "Gate 5 audit failed (zero_drift={}, blind_sanity={}, adversarial={})",
            report.zero_drift_export.passed,
            report.blind_historical_sanity.passed,
            report.adversarial_perturbations.passed,
        );
    }
    Ok(())
}

fn audit_build(
    ir_path: &Path,
    pob_dir: &Path,
    workers: usize,
    file: &Path,
    tree_image: Option<&Path>,
    out_path: Option<&Path>,
) -> Result<()> {
    let report = pob_cli::reference_audit::run_reference_audit_file(
        ir_path,
        pob_dir,
        workers.clamp(1, 4),
        file,
        tree_image,
    )?;
    let rendered = serde_json::to_string_pretty(&report)?;
    if let Some(path) = out_path {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, &rendered)
            .with_context(|| format!("failed to write audit output to {}", path.display()))?;
    }
    println!("{rendered}");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn export_pob(
    ir_path: &Path,
    seed: u64,
    threads: usize,
    stage_str: &str,
    rank: usize,
    raw: bool,
    shadow_overlay_enabled: bool,
    main_skill_filter: Option<&str>,
    tree_image_path: Option<&Path>,
    out_path: Option<&Path>,
) -> Result<()> {
    let stage = match stage_str.to_ascii_lowercase().as_str() {
        "early" => pob_opt::ProgressionStage::Early,
        "mid" => pob_opt::ProgressionStage::Mid,
        "late" => pob_opt::ProgressionStage::Late,
        other => bail!("invalid --stage `{other}`; expected `early`, `mid`, or `late`"),
    };
    let ir = pob_ir::deserialize_ir(ir_path)
        .with_context(|| format!("failed to load IR from {}", ir_path.display()))?;
    let config = pob_opt::OptimizerConfig {
        seed,
        threads: threads.clamp(1, 6),
        shadow_overlay: pob_sim::ShadowOverlayConfig {
            enabled: shadow_overlay_enabled,
            ..Default::default()
        },
        // A locked export (--main-skill) mirrors `optimize --main-skill
        // --stage` exactly, including the stage-filtered task seeding.
        main_skill_filter: main_skill_filter.map(str::to_string),
        stage_filter: main_skill_filter.map(|_| stage),
        ..pob_opt::OptimizerConfig::default()
    };
    let result = pob_opt::optimize_shadow_builds(&ir, &config);

    let mut pool: Vec<pob_opt::EvaluatedCandidate> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for cand in result
        .pareto_frontier
        .iter()
        .chain(result.map_elites.iter().map(|c| &c.winner))
    {
        if cand.candidate.stage == stage && seen.insert(cand.candidate.id.clone()) {
            pool.push(cand.clone());
        }
    }
    pool.sort_by(|a, b| {
        b.eval
            .feasible
            .cmp(&a.eval.feasible)
            .then_with(|| {
                b.eval.pareto_objectives[0]
                    .partial_cmp(&a.eval.pareto_objectives[0])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| {
                b.eval
                    .scalar_score
                    .partial_cmp(&a.eval.scalar_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.candidate.id.cmp(&b.candidate.id))
    });

    let selected = if pool.is_empty() {
        match stage {
            pob_opt::ProgressionStage::Early => &result.progression_plan.early,
            pob_opt::ProgressionStage::Mid => &result.progression_plan.mid,
            pob_opt::ProgressionStage::Late => &result.progression_plan.late,
        }
    } else {
        let idx = rank.saturating_sub(1).min(pool.len() - 1);
        &pool[idx]
    };

    if let Some(path) = tree_image_path {
        let svg =
            pob_cli::tree_image::render_tree_svg(&ir, &selected.candidate, Some(&selected.eval));
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed to create {}", parent.display()))?;
        }
        std::fs::write(path, svg)
            .with_context(|| format!("failed to write tree image to {}", path.display()))?;
    }

    let exported = export_candidate_to_pob(&ir, &selected.candidate, None)?;
    let output_text = if raw {
        exported.share_code.clone()
    } else {
        let meta = exported.metadata(&ir);
        serde_json::to_string_pretty(&meta)?
    };

    if let Some(path) = out_path {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, &output_text)
            .with_context(|| format!("failed to write export output to {}", path.display()))?;
    }
    println!("{output_text}");
    Ok(())
}
