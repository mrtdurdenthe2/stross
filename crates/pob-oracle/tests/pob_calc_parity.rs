//! Compare the native calculator against live Headless PoB2 for a bare
//! level-90 Monk. This isolates the base character, attribute and defence
//! formulas without item or skill modelling differences.

use std::path::{Path, PathBuf};

use pob_calc::input::CalcBuildInput;
use pob_calc::mod_db::ScratchEval;
use pob_calc::pipeline::CalcEngine;
use pob_ir::loader::deserialize_ir;
use pob_oracle::{BuildSpec, OraclePool, generate_pob2_xml};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn vendor_dir() -> Option<PathBuf> {
    let vendor = workspace_root().join("vendor/PathOfBuilding-PoE2");
    vendor
        .join("src/HeadlessWrapper.lua")
        .is_file()
        .then_some(vendor)
}

fn bare_monk_spec() -> BuildSpec {
    BuildSpec {
        name: "bare monk".to_string(),
        description: String::new(),
        level: 90,
        class_name: "Monk".to_string(),
        ascendancy_name: "Invoker".to_string(),
        class_id: 10,
        ascend_class_id: 2,
        tree_version: "0_5".to_string(),
        target_version: "0_1".to_string(),
        main_socket_group: 1,
        use_second_weapon_set: false,
        passive_nodes: Vec::new(),
        weapon_set1_nodes: Vec::new(),
        weapon_set2_nodes: Vec::new(),
        ascendancy_nodes: Vec::new(),
        attribute_str_nodes: Vec::new(),
        attribute_dex_nodes: Vec::new(),
        attribute_int_nodes: Vec::new(),
        items: Vec::new(),
        jewel_sockets: Vec::new(),
        skill_groups: Vec::new(),
        config: Vec::new(),
    }
}

#[test]
fn bare_monk_matches_live_pob2() {
    let Some(vendor) = vendor_dir() else {
        eprintln!("skipping: vendor/PathOfBuilding-PoE2 is not present");
        return;
    };
    let pool = OraclePool::new(Some(&vendor), 1).expect("start Headless PoB2");
    let spec = bare_monk_spec();
    let oracle = pool
        .eval_xml(&generate_pob2_xml(&spec))
        .expect("evaluate bare monk");

    let ir = deserialize_ir(&workspace_root().join("data/ir.rkyv")).expect("compiled IR");
    let input = CalcBuildInput::new(90, 10);
    let native = CalcEngine::new().evaluate(&ir, &input, &mut ScratchEval::new());

    // Formula-level fields that do not depend on items or skills.
    assert!((native.life - oracle.life).abs() < 1e-6, "life");
    assert!((native.mana - oracle.mana).abs() < 1e-6, "mana");
    assert!((native.str - oracle.str).abs() < 1e-6, "str");
    assert!((native.dex - oracle.dex).abs() < 1e-6, "dex");
    assert!((native.int - oracle.int).abs() < 1e-6, "int");
    assert!((native.armour - oracle.armour).abs() < 1e-6, "armour");
    assert!((native.evasion - oracle.evasion).abs() < 1e-6, "evasion");
    assert!(
        (native.energy_shield - oracle.energy_shield).abs() < 1e-6,
        "energy shield"
    );
    assert!((native.spirit - oracle.spirit).abs() < 1e-6, "spirit");
    assert!(
        (native.spirit_unreserved - oracle.spirit_unreserved).abs() < 1e-6,
        "unreserved spirit"
    );
    assert!((native.fire_res - oracle.fire_res).abs() < 1e-6, "fire res");
    assert!((native.cold_res - oracle.cold_res).abs() < 1e-6, "cold res");
    assert!(
        (native.lightning_res - oracle.lightning_res).abs() < 1e-6,
        "lightning res"
    );
    assert!(
        (native.chaos_res - oracle.chaos_res).abs() < 1e-6,
        "chaos res"
    );
    assert!(
        (native.block_chance - oracle.block_chance).abs() < 1e-6,
        "block"
    );
    assert!(
        (native.deflect_chance - oracle.deflect_chance).abs() < 1e-6,
        "deflect"
    );
    assert!(
        (native.mana_regen - oracle.mana_regen).abs() < 1e-6,
        "mana regen"
    );
    assert!(
        (native.phys_max_hit - oracle.phys_max_hit).abs() < 1e-6,
        "physical max hit"
    );
    assert!(
        (native.fire_max_hit - oracle.fire_max_hit).abs() < 1e-6,
        "fire max hit"
    );
    assert!(
        (native.cold_max_hit - oracle.cold_max_hit).abs() < 1e-6,
        "cold max hit"
    );
    assert!(
        (native.lightning_max_hit - oracle.lightning_max_hit).abs() < 1e-6,
        "lightning max hit"
    );
    assert!(
        (native.chaos_max_hit - oracle.chaos_max_hit).abs() < 1e-6,
        "chaos max hit"
    );
    assert!(
        (native.total_ehp - oracle.total_ehp).abs() / oracle.total_ehp < 1e-9,
        "effective hit pool"
    );
}
