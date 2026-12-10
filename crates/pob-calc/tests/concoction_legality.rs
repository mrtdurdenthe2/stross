//! Regression tests for the Shattering Concoction legality holes:
//! post-support ailment gating (Elemental Focus) and flask-charge cost.

use std::path::Path;

use pob_calc::input::{ActiveSkillInput, CalcBuildInput, SupportGemInput};
use pob_calc::pipeline::CalcEngine;
use pob_calc::{ScratchEval, main_skill_ailment_capability};
use pob_ir::loader::deserialize_ir;

fn load_ir() -> pob_ir::GameIr {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    deserialize_ir(&root.join("data/ir.rkyv")).expect("compiled IR")
}

fn concoction_input(with_elemental_focus: bool) -> CalcBuildInput {
    let mut input = CalcBuildInput::new(95, 2);
    input.ascendancy_id = 2;
    let mut main = ActiveSkillInput::new("ShatteringConcoctionPlayer", 20);
    if with_elemental_focus {
        main.supports
            .push(SupportGemInput::new("SupportElementalFocusPlayer", 1));
    }
    input.main_skill = main;
    input
}

#[test]
fn elemental_focus_blocks_freeze_for_shattering_concoction() {
    let ir = load_ir();
    let engine = CalcEngine::new();
    let mut scratch = ScratchEval::new();

    let focused = engine.evaluate(&ir, &concoction_input(true), &mut scratch);
    assert!(
        !focused.can_inflict_freeze,
        "Elemental Focus must block Freeze for Shattering Concoction"
    );
    let capability = main_skill_ailment_capability(&ir, &concoction_input(true));
    assert!(!capability.can_freeze);
    assert!(
        !capability.any(),
        "no elemental ailment should survive Elemental Focus"
    );

    let unfocused = engine.evaluate(&ir, &concoction_input(false), &mut scratch);
    assert!(
        unfocused.can_inflict_freeze,
        "Shattering Concoction deals Cold damage and can Freeze without Elemental Focus"
    );
}

#[test]
fn shattering_concoction_costs_five_mana_flask_charges_per_throw() {
    let ir = load_ir();
    let engine = CalcEngine::new();
    let mut scratch = ScratchEval::new();
    let output = engine.evaluate(&ir, &concoction_input(false), &mut scratch);
    assert_eq!(output.flask_charge_cost_per_cast, 5.0);
}
