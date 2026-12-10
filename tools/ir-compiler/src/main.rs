#![deny(clippy::all)]

use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use pob_ir::compiler::{CompileOptions, run};

/// Compile Path of Building 2 data into the native zero-copy IR.
#[derive(Debug, Parser)]
#[command(name = "ir-compiler", about = "Compile PoB2 data into poe2-forge IR")]
struct Cli {
    /// Path to the vendored PathOfBuilding-PoE2 checkout.
    #[arg(long, default_value = "vendor/PathOfBuilding-PoE2")]
    pob_dir: PathBuf,

    /// Destination for the compiled rkyv archive.
    #[arg(long, default_value = "data/ir.rkyv")]
    out_ir: PathBuf,

    /// Destination for the regenerated stat id module.
    #[arg(long, default_value = "crates/pob-ir/src/stat_ids.rs")]
    out_stat_ids: PathBuf,

    /// Destination for the unparsed report.
    #[arg(long, default_value = "data/unparsed_report.json")]
    out_unparsed: PathBuf,

    /// Use an existing raw JSON dump instead of invoking LuaJIT.
    #[arg(long)]
    raw_json: Option<PathBuf>,

    /// Skip LuaJIT extraction. Requires --raw-json.
    #[arg(long)]
    skip_lua: bool,

    /// LuaJIT executable.
    #[arg(long, default_value = "luajit")]
    luajit: String,

    /// Explicit path to extract_ir.lua.
    #[arg(long)]
    lua_script: Option<PathBuf>,

    /// Fail if a spawnable rare affix lacks complete canonical text.
    #[arg(long)]
    strict_affixes: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let options = CompileOptions {
        pob_dir: cli.pob_dir,
        out_ir: cli.out_ir,
        out_stat_ids: cli.out_stat_ids,
        out_unparsed: cli.out_unparsed,
        raw_json: cli.raw_json,
        skip_lua: cli.skip_lua,
        luajit: cli.luajit,
        lua_script: cli.lua_script,
        strict_affixes: cli.strict_affixes,
    };
    let report = run(&options)?;
    report.print();
    Ok(())
}
