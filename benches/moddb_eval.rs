//! Throughput benchmark for incremental tree-delta evaluation.

use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use pob_calc::input::{ActiveSkillInput, CalcBuildInput};
use pob_calc::mod_db::ScratchEval;
use pob_calc::pipeline::CalcEngine;
use pob_calc::weapon::{EquipmentSet, ParsedItem};
use pob_calc::{CompiledMod, ModType, StatId};
use pob_ir::loader::deserialize_ir;

fn mod_of(stat: StatId, mod_type: ModType, value: f32) -> CompiledMod {
    CompiledMod {
        stat: stat.as_u16(),
        mod_type,
        value,
        flags: 0,
        keyword_flags: 0,
        tag_offset: 0,
        tag_len: 0,
    }
}

fn build_input() -> CalcBuildInput {
    let mut input = CalcBuildInput::new(90, 10);
    input.ascendancy_id = 2;
    input.shared_nodes = vec![511, 244, 516, 1420];

    let mut weapon = ParsedItem::new("Cinquedea");
    weapon.item_type = "Dagger".to_string();
    weapon.quality = 20;
    weapon.local_mods = vec![
        mod_of(StatId::PhysicalDamage, ModType::Inc, 100.0),
        mod_of(StatId::Speed, ModType::Inc, 10.0),
    ];
    weapon.global_mods = vec![
        mod_of(StatId::Damage, ModType::Inc, 20.0),
        mod_of(StatId::PoisonChance, ModType::Base, 100.0),
        mod_of(StatId::BleedChance, ModType::Base, 100.0),
        mod_of(StatId::ImpaleChance, ModType::Base, 100.0),
    ];

    let mut body = ParsedItem::new("Assassin Garb");
    body.item_type = "Body Armour".to_string();
    body.quality = 20;
    body.global_mods = vec![
        mod_of(StatId::Life, ModType::Base, 80.0),
        mod_of(StatId::Evasion, ModType::Inc, 50.0),
    ];

    input.items = EquipmentSet {
        weapon1: Some(weapon),
        body_armour: Some(body),
        ..EquipmentSet::default()
    };
    input.main_skill = ActiveSkillInput::new("IceStrikePlayer", 20);
    input
}

fn tree_delta() -> [CompiledMod; 12] {
    [
        mod_of(StatId::Damage, ModType::Inc, 12.0),
        mod_of(StatId::PhysicalDamage, ModType::Inc, 14.0),
        mod_of(StatId::Speed, ModType::Inc, 4.0),
        mod_of(StatId::CritChance, ModType::Inc, 20.0),
        mod_of(StatId::CritMultiplier, ModType::Base, 10.0),
        mod_of(StatId::Life, ModType::Inc, 6.0),
        mod_of(StatId::Armour, ModType::Inc, 10.0),
        mod_of(StatId::Evasion, ModType::Inc, 8.0),
        mod_of(StatId::FireResist, ModType::Base, 8.0),
        mod_of(StatId::ColdResist, ModType::Base, 8.0),
        mod_of(StatId::ImpaleEffect, ModType::Inc, 10.0),
        mod_of(StatId::AilmentMagnitude, ModType::Inc, 12.0),
    ]
}

fn setup() -> (pob_ir::GameIr, pob_calc::CalcSnapshot, ScratchEval) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/ir.rkyv");
    let ir = deserialize_ir(&path).expect("compiled PoB2 0_5 IR is present");
    let input = build_input();
    let engine = CalcEngine::new();
    let snapshot = engine.prepare_snapshot(&ir, &input);
    let mut scratch = ScratchEval::new();
    let _ = engine.evaluate_tree_delta(&ir, &snapshot, &[], &[], &mut scratch);
    (ir, snapshot, scratch)
}

fn manual_throughput(
    ir: &pob_ir::GameIr,
    snapshot: &pob_calc::CalcSnapshot,
    scratch: &mut ScratchEval,
) {
    let engine = CalcEngine::new();
    let delta = tree_delta();
    for _ in 0..2_000 {
        let _ = engine.evaluate_tree_delta(ir, snapshot, &delta, &[], scratch);
    }
    let iterations = 200_000_u32;
    let started = Instant::now();
    let mut checksum = 0.0_f64;
    for _ in 0..iterations {
        let delta = tree_delta();
        let output = engine.evaluate_tree_delta(ir, snapshot, &delta, &[], scratch);
        checksum += output.total_dps;
    }
    let elapsed = started.elapsed();
    black_box(checksum);
    let per_second = f64::from(iterations) / elapsed.as_secs_f64();
    println!(
        "incremental tree-delta throughput: {per_second:.0} evals/sec/core ({:.2} µs/eval, {} iterations in {:.3}s)",
        elapsed.as_secs_f64() * 1e6 / f64::from(iterations),
        iterations,
        elapsed.as_secs_f64()
    );
}

fn moddb_eval(c: &mut Criterion) {
    let (ir, snapshot, mut scratch) = setup();
    manual_throughput(&ir, &snapshot, &mut scratch);

    let mut group = c.benchmark_group("moddb_eval");
    group.throughput(Throughput::Elements(1));
    group.bench_function("tree_delta_12_mods", |b| {
        b.iter(|| {
            let engine = CalcEngine::new();
            let delta = tree_delta();
            let output = engine.evaluate_tree_delta(&ir, &snapshot, &delta, &[], &mut scratch);
            black_box(output.total_dps)
        });
    });
    group.finish();
}

criterion_group!(benches, moddb_eval);
criterion_main!(benches);
