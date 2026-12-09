//! End-to-end oracle test: boot real Headless PoB2 and evaluate every reference
//! share code. Skipped when the vendored PoB2 checkout is absent.

use std::path::{Path, PathBuf};

use pob_oracle::{OraclePool, reference_builds};

fn vendor_dir() -> Option<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.parent()?.parent()?;
    let vendor = root.join("vendor/PathOfBuilding-PoE2");
    vendor
        .join("src/HeadlessWrapper.lua")
        .is_file()
        .then_some(vendor)
}

#[test]
fn reference_builds_evaluate_against_real_pob2() {
    let Some(vendor) = vendor_dir() else {
        eprintln!("skipping: vendor/PathOfBuilding-PoE2 is not present");
        return;
    };

    let references = reference_builds();
    assert_eq!(references.len(), 5);

    let pool = OraclePool::new(Some(&vendor), 1).expect("start Headless PoB2");
    let codes: Vec<String> = references
        .iter()
        .map(|reference| reference.share_code.clone())
        .collect();
    let results = pool.eval_batch_share_codes(&codes);

    for (reference, result) in references.iter().zip(results) {
        let output = result.unwrap_or_else(|error| {
            panic!("{} failed to evaluate: {error}", reference.name);
        });

        assert_eq!(output.level, reference.level, "{}", reference.name);
        assert_eq!(
            output.class_name, reference.class_name,
            "{}",
            reference.name
        );
        assert_eq!(
            output.ascendancy_name, reference.ascendancy_name,
            "{}",
            reference.name
        );
        assert!(
            !output.main_skill_name.is_empty() && output.main_skill_name != "Unknown",
            "{} has no main skill",
            reference.name
        );

        assert!(output.life > 0.0, "{} has no life", reference.name);
        assert!(
            output.total_ehp > 0.0,
            "{} has no effective health pool",
            reference.name
        );
        assert!(output.combined_dps > 0.0, "{} has no DPS", reference.name);
        assert!(
            output.hit_chance > 0.0,
            "{} has no hit chance",
            reference.name
        );
        assert!(
            output.crit_chance > 0.0,
            "{} has no critical chance",
            reference.name
        );
        assert!(output.spirit > 0.0, "{} has no spirit", reference.name);
        assert!(
            output.str + output.dex + output.int > 0.0,
            "{} has no attributes",
            reference.name
        );
    }

    // The poison build should expose a separate poison component, not just a
    // total DPS number.
    let poison = pool
        .eval_share_code(&references[4].share_code)
        .expect("poison build");
    assert!(
        poison.poison_dps > 0.0,
        "poison build reported no poison DPS"
    );
}
