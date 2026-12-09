//! Proves that `CalcEngine::evaluate_tree_delta` performs zero heap
//! allocations.
//!
//! This file intentionally contains a single test so the process-wide
//! allocation counter cannot observe work from a concurrently running test.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use pob_calc::input::{ActiveSkillInput, CalcBuildInput};
use pob_calc::mod_db::ScratchEval;
use pob_calc::pipeline::CalcEngine;
use pob_calc::weapon::{EquipmentSet, ParsedItem};
use pob_calc::{CompiledMod, ModType, StatId};
use pob_ir::loader::deserialize_ir;

struct CountingAllocator;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: forwarding to the system allocator with the same layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarding to the system allocator with the same pointer/layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: forwarding to the system allocator with the same arguments.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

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
        mod_of(StatId::ImpaleChance, ModType::Base, 100.0),
    ];
    input.items = EquipmentSet {
        weapon1: Some(weapon),
        ..EquipmentSet::default()
    };
    input.main_skill = ActiveSkillInput::new("IceStrikePlayer", 20);
    input
}

fn delta() -> [CompiledMod; 12] {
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

#[test]
fn tree_delta_evaluation_makes_zero_heap_allocations() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/ir.rkyv");
    let ir = deserialize_ir(&path).expect("compiled PoB2 0_5 IR is present");
    let input = build_input();
    let engine = CalcEngine::new();
    let snapshot = engine.prepare_snapshot(&ir, &input);
    let mut scratch = ScratchEval::new();
    let added = delta();

    // Warm every code path once before measurement.
    let _ = engine.evaluate_tree_delta(&ir, &snapshot, &added, &[], &mut scratch);
    let _ = engine.evaluate_tree_delta(&ir, &snapshot, &[], &added, &mut scratch);

    let before = ALLOCATIONS.load(Ordering::Relaxed);
    let mut checksum = 0.0_f64;
    for _ in 0..1_000 {
        let delta = delta();
        let output = engine.evaluate_tree_delta(&ir, &snapshot, &delta, &[], &mut scratch);
        checksum += output.total_dps + output.life + output.armour + output.evasion;
    }
    let added_allocations = ALLOCATIONS.load(Ordering::Relaxed) - before;

    let before = ALLOCATIONS.load(Ordering::Relaxed);
    for _ in 0..1_000 {
        let delta = delta();
        let output = engine.evaluate_tree_delta(&ir, &snapshot, &[], &delta, &mut scratch);
        checksum += output.total_dps + output.life;
    }
    let removed_allocations = ALLOCATIONS.load(Ordering::Relaxed) - before;
    std::hint::black_box(checksum);

    assert_eq!(
        added_allocations, 0,
        "evaluate_tree_delta allocated {added_allocations} times in 1000 added-mod evaluations"
    );
    assert_eq!(
        removed_allocations, 0,
        "evaluate_tree_delta allocated {removed_allocations} times in 1000 removed-mod evaluations"
    );
}
