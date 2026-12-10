#![deny(clippy::all)]

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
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
        /// Optional output JSON file path (prints to stdout when omitted).
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Audit a build for common problems.
    Audit,
    /// Export a build back to Path of Building.
    ExportPob,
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
            out,
        } => optimize(
            &ir,
            seed,
            threads,
            bcd_cycles,
            sa_iters,
            shadow_overlay,
            out.as_deref(),
        ),
        CommandKind::Audit => stub("audit", "build auditing"),
        CommandKind::ExportPob => stub("export-pob", "PoB2 export"),
    }
}

fn optimize(
    ir_path: &Path,
    seed: u64,
    threads: usize,
    bcd_cycles: usize,
    sa_iters: usize,
    shadow_overlay_enabled: bool,
    out_path: Option<&Path>,
) -> Result<()> {
    let ir = pob_ir::deserialize_ir(ir_path)
        .with_context(|| format!("failed to load IR from {}", ir_path.display()))?;
    let shadow_overlay = pob_sim::ShadowOverlayConfig {
        enabled: shadow_overlay_enabled,
        ..Default::default()
    };
    let config = pob_opt::OptimizerConfig {
        seed,
        bcd_cycles: bcd_cycles.max(1),
        sa_iterations_per_cycle: sa_iters.max(1),
        threads: threads.clamp(1, 6),
        shadow_overlay,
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
        std::fs::write(path, &rendered)
            .with_context(|| format!("failed to write optimization output to {}", path.display()))?;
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

fn stub(name: &str, description: &str) -> Result<()> {
    println!("`{name}` is not implemented yet ({description}).");
    Ok(())
}
