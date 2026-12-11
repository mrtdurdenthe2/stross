#![deny(clippy::all)]

//! Phase 3 Gate Verification Suite (`pob-sim`).
//!
//! Deterministically verifies every Phase 3 + Addendum 2 requirement:
//! 1. OOM detection on mana-starved vs mana-sustainable builds
//! 2. Rotation cycle-time / cooldown / arming-delay / weapon-swap penalties vs sheet DPS
//! 3. Earned-condition integrity (zero free buffs/debuffs/Shadow mechanics)
//! 4. Top-N crit-fished Poison distribution
//! 5. Exact closed-form Inevitable + Bifurcated crit math (analytical + in-sim)
//! 6. Impale 20-stack cap and zero crit-multiplier double-dipping on extraction
//! 7. Modular Day-0 1.0.0 Shadow Overlay (master/feature toggles, Dark Fortune 3/s + 2%/stack,
//!    Shade 50% mimicry + 50% uptime perturbation, Eclipse continuous-Ambush window,
//!    Null Trap FIFO + Engulf + Immobilise & disabled-Immobilise perturbation,
//!    3x boss Immobilise consumption multiplier, `--strict-single-hit` 1x overlap cap)
//! 8. Kiting downtime window DPS degradation
//! 9. Waystone Clear Proxy ordering
//! 10. `from_calc_output` bridge from `pob-calc` to `pob-sim`

use pob_calc::{
    CalcOutput, CalcSnapshot, ConditionTable, DenseSnapshot, EnemyConfig, EvalContext,
    GearDefences, LegalityReport, ModDbArrays, MultiplierTable, SkillSnapshot, WeaponSetResolution,
    bifurcated_crit_chance, combined_inevitable_bifurcated_crit, inevitable_crit_chance,
};
use pob_ir::schema::PatchConstantsIr;
use pob_sim::{
    CadenceGraph, ClearProxyScorer, CombatResource, DARK_FORTUNE_REGEN_PER_S,
    DARKNESS_MORE_PER_STACK, DowntimeWindow, EarnedSources, IMMOBILISE_EXPLOSION_MULT,
    SHADE_MIMIC_MULT, ShadowActionContext, ShadowOverlay, ShadowOverlayConfig, SimBuildProfile,
    SimConfig, SkillActionSpec, effective_crit_chance, from_calc_output, simulate,
};

fn base_skill(name: &str, tags: &[&str]) -> SkillActionSpec {
    SkillActionSpec {
        name: name.to_string(),
        is_main_skill: true,
        is_melee: tags.contains(&"Melee"),
        is_trap: tags.contains(&"Trap"),
        is_ambush_capable: tags.contains(&"Melee"),
        is_engulf_trigger: false,
        attacks_per_second: 4.0,
        mana_cost: 10.0,
        mana_threshold_more: 1.0,
        mana_threshold_fraction: 0.0,
        cooldown_s: 0.0,
        setup_delay_s: 0.0,
        overlap_count: 1,
        pre_mitigation_phys_hit: 0.0,
        pre_mitigation_chaos_hit: 200.0,
        pre_mitigation_ele_hit: 0.0,
        post_mitigation_hit_damage: 200.0,
        hit_chance: 1.0,
        crit_chance: 0.20,
        crit_chance_is_final: false,
        flask_charge_cost: 0.0,
        crit_multiplier: 2.0,
        poison_chance: 0.0,
        poison_duration_s: 4.0,
        poison_magnitude_mult: 1.0,
        poison_max_stacks: 10,
        bleed_chance: 0.0,
        bleed_duration_s: 5.0,
        impale_chance: 0.0,
        impale_max_stacks: 20,
        weapon_set: 1,
        tags: tags.iter().map(|t| (*t).to_string()).collect(),
        produces: Vec::new(),
        consumes: Vec::new(),
    }
}

fn base_profile(main: SkillActionSpec, earned: EarnedSources) -> SimBuildProfile {
    SimBuildProfile {
        main_skill: main,
        auxiliary_skills: Vec::new(),
        max_mana: 500.0,
        mana_regen_per_s: 80.0,
        movement_speed_inc: 25.0,
        aoe_radius_mult: 1.0,
        chains_or_pierces: 0,
        earned_sources: earned,
        weapon_swap_time_s: 0.25,
        ..SimBuildProfile::default()
    }
}

fn full_shadow_earned() -> EarnedSources {
    EarnedSources {
        produces_stealth: true,
        has_shroud: true,
        has_bloodstalker: false,
        produces_darkness: true,
        has_dark_fortune: true,
        has_impale_on_engulf: true,
        produces_shades: true,
        has_eclipse: true,
        has_null_trap: true,
        has_engulf_in_darkness: true,
        ..EarnedSources::default()
    }
}

fn full_shadow_config() -> ShadowOverlayConfig {
    ShadowOverlayConfig {
        enabled: true,
        ..ShadowOverlayConfig::default()
    }
}

#[test]
fn gate3_oom_detection_mana_starved_vs_sustainable() {
    let mut main = base_skill("Arcane Barrage", &["Spell"]);
    main.attacks_per_second = 6.0;
    main.mana_cost = 45.0;

    let mut starved = base_profile(main.clone(), EarnedSources::default());
    starved.max_mana = 90.0;
    starved.mana_regen_per_s = 15.0;

    let mut sustainable = base_profile(main, EarnedSources::default());
    sustainable.max_mana = 600.0;
    sustainable.mana_regen_per_s = 300.0;

    let cfg = SimConfig::default();
    let starved_rep = simulate(&cfg, &starved);
    let sustain_rep = simulate(&cfg, &sustainable);

    assert!(starved_rep.is_oom, "mana-starved build must flag is_oom");
    assert!(starved_rep.oom_events > 0);
    assert!(starved_rep.casts_attempted > starved_rep.casts_completed);
    assert!(starved_rep.min_mana_observed < 45.0);

    assert!(
        !sustain_rep.is_oom,
        "mana-sustainable build must not go OOM"
    );
    assert_eq!(sustain_rep.oom_events, 0);
    assert_eq!(sustain_rep.casts_attempted, sustain_rep.casts_completed);
    assert!(sustain_rep.effective_dps > starved_rep.effective_dps * 2.0);
}

#[test]
fn gate3_rotation_cycle_time_cooldown_arming_and_weapon_swap_penalties() {
    // Fast sustained melee vs cooldown + arming-delay trap with identical raw sheet DPS.
    let mut fast = base_skill("Whirling Slash", &["Attack", "Melee"]);
    fast.attacks_per_second = 5.0;
    fast.pre_mitigation_chaos_hit = 100.0;
    fast.post_mitigation_hit_damage = 0.0;
    fast.crit_chance = 0.0;

    let mut gated_trap = base_skill("Delayed Seismic Trap", &["Attack", "Trap"]);
    gated_trap.attacks_per_second = 1.0;
    gated_trap.pre_mitigation_chaos_hit = 500.0;
    gated_trap.post_mitigation_hit_damage = 0.0;
    gated_trap.crit_chance = 0.0;
    gated_trap.setup_delay_s = 1.2;
    gated_trap.cooldown_s = 2.5;

    let cfg = SimConfig::default();
    let fast_rep = simulate(&cfg, &base_profile(fast, EarnedSources::default()));
    let trap_rep = simulate(&cfg, &base_profile(gated_trap, EarnedSources::default()));

    // Same raw sheet DPS (500), vastly different effective boss DPS.
    assert!((fast_rep.sheet_dps - trap_rep.sheet_dps).abs() < 1e-6);
    assert!(fast_rep.effective_dps > trap_rep.effective_dps * 2.0);
    assert!(trap_rep.cadence_efficiency < 0.5);
    assert!(trap_rep.cadence.effective_cycle_time_s > fast_rep.cadence.effective_cycle_time_s);

    // Weapon-set swap penalty when auxiliary producer sits on WS2.
    let mut ws_main = base_skill("Twin Fang", &["Attack", "Melee"]);
    ws_main.consumes = vec![CombatResource::Mark];
    ws_main.weapon_set = 1;
    ws_main.crit_chance = 0.0;

    let mut mark_ws1 = base_skill("Assassin's Mark", &["Spell", "Mark"]);
    mark_ws1.pre_mitigation_chaos_hit = 0.0;
    mark_ws1.post_mitigation_hit_damage = 0.0;
    mark_ws1.attacks_per_second = 2.0;
    mark_ws1.cooldown_s = 2.0;
    mark_ws1.weapon_set = 1;

    let mut mark_ws2 = mark_ws1.clone();
    mark_ws2.weapon_set = 2;

    let earned = EarnedSources {
        has_assassins_mark: true,
        ..EarnedSources::default()
    };
    let mut prof_ws1 = base_profile(ws_main.clone(), earned.clone());
    prof_ws1.auxiliary_skills.push(mark_ws1);
    let mut prof_ws2 = base_profile(ws_main, earned);
    prof_ws2.auxiliary_skills.push(mark_ws2);
    prof_ws2.weapon_swap_time_s = 0.30;

    let rep_ws1 = simulate(&cfg, &prof_ws1);
    let rep_ws2 = simulate(&cfg, &prof_ws2);
    assert_eq!(rep_ws1.weapon_swaps, 0);
    assert!(rep_ws2.weapon_swaps >= 2);
    assert!(rep_ws2.effective_dps < rep_ws1.effective_dps);
}

#[test]
fn gate3_earned_condition_integrity_zero_free_buffs_or_shadow_mechanics() {
    let mut main = base_skill("Plain Strike", &["Attack", "Melee"]);
    main.pre_mitigation_phys_hit = 200.0;
    main.pre_mitigation_chaos_hit = 0.0;
    main.crit_chance = 0.25;
    main.is_ambush_capable = true;

    // Even with Shadow Overlay fully enabled in config, empty EarnedSources
    // must grant zero debuffs, zero Ambushes, zero Darkness, zero Shades, zero Immobilise.
    let cfg_overlay_on = SimConfig {
        shadow_overlay: full_shadow_config(),
        ..SimConfig::default()
    };
    let cfg_overlay_off = SimConfig::default();

    let prof = base_profile(main.clone(), EarnedSources::default());
    let rep_on = simulate(&cfg_overlay_on, &prof);
    let rep_off = simulate(&cfg_overlay_off, &prof);

    assert_eq!(rep_on.ambush_count, 0);
    assert_eq!(rep_on.total_darkness_consumed, 0.0);
    assert_eq!(rep_on.overlay_bonus_damage_total, 0.0);
    assert_eq!(rep_on.immobilise_triggers, 0);
    assert!(rep_on.active_debuffs_used.is_empty());
    assert!((rep_on.total_damage - rep_off.total_damage).abs() < 1e-9);

    // Every earned debuff (Assassin's Mark, Despair, Withered, Fully Broken Armour,
    // Shock, Critical Weakness) activates ONLY when its earned source is present.
    let earned = EarnedSources {
        has_assassins_mark: true,
        has_despair: true,
        wither_stacks_per_hit: 2,
        max_wither_stacks: 10,
        armour_break_per_hit: 3000.0,
        shock_chance: 1.0,
        shock_magnitude: 25.0,
        critical_weakness_per_hit: 2,
        max_critical_weakness_stacks: 20,
        ..EarnedSources::default()
    };
    let mut rich_main = main;
    rich_main.pre_mitigation_chaos_hit = 100.0;
    let mut rich_prof = base_profile(rich_main, earned);

    let mut mark = base_skill("Assassin's Mark", &["Spell", "Mark"]);
    mark.pre_mitigation_chaos_hit = 0.0;
    mark.post_mitigation_hit_damage = 0.0;
    mark.cooldown_s = 5.0;
    let mut despair = base_skill("Despair", &["Spell", "Curse"]);
    despair.pre_mitigation_chaos_hit = 0.0;
    despair.post_mitigation_hit_damage = 0.0;
    despair.cooldown_s = 5.0;
    rich_prof.auxiliary_skills = vec![mark, despair];

    let earned_rep = simulate(&cfg_overlay_off, &rich_prof);
    for debuff in [
        "Assassin's Mark",
        "Despair",
        "Withered",
        "Fully Broken Armour",
        "Shock",
        "Critical Weakness",
    ] {
        assert!(
            earned_rep.active_debuffs_used.iter().any(|d| d == debuff),
            "expected earned debuff `{debuff}` in {:?}",
            earned_rep.active_debuffs_used
        );
    }

    // Missing producer for a consumed resource flags missing_producers and blocks free bonus.
    let mut orphan = base_skill("Shatter Burst", &["Attack", "Melee", "Cold"]);
    orphan.consumes = vec![CombatResource::Freeze];
    let cadence = CadenceGraph::from_action_specs(&orphan, &[], &EarnedSources::default());
    assert!(cadence.missing_producers.contains(&CombatResource::Freeze));
    assert!(cadence.cadence_efficiency <= 0.5 + 1e-9);
}

#[test]
fn gate3_top_n_crit_fished_poison_distribution() {
    // Fast-hitting crit build vs slow-hitting build with identical raw hit DPS.
    let mut fast = base_skill("Venom Flurry", &["Attack", "Melee", "Chaos"]);
    fast.attacks_per_second = 10.0;
    fast.pre_mitigation_chaos_hit = 100.0;
    fast.crit_chance = 0.35;
    fast.crit_multiplier = 3.0;
    fast.poison_chance = 1.0;
    fast.poison_duration_s = 3.0;
    fast.poison_max_stacks = 8;

    let mut slow = fast.clone();
    slow.name = "Slow Venom".to_string();
    slow.attacks_per_second = 1.0;
    slow.pre_mitigation_chaos_hit = 100.0;

    let cfg = SimConfig::default();
    let fast_rep = simulate(&cfg, &base_profile(fast, EarnedSources::default()));
    let slow_rep = simulate(&cfg, &base_profile(slow, EarnedSources::default()));

    // Analytical expected poison DPS for 8 stacks:
    // 8 * (100 * 0.20) * (1 + 0.35 * (3.0 - 1.0)) = 8 * 20 * 1.7 = 272 DPS.
    assert!(
        (fast_rep.peak_poison_dps - 272.0).abs() < 1.0,
        "fast peak poison {} should match analytical crit scaling 272",
        fast_rep.peak_poison_dps
    );
    assert!(fast_rep.poison_damage_total > slow_rep.poison_damage_total * 2.5);
    assert!(fast_rep.average_active_poison_stacks <= 8.0);
}

#[test]
fn gate3_inevitable_and_bifurcated_crit_closed_form_and_in_sim() {
    // 1. Exact closed-form verification across probability grid.
    for p in [0.0_f64, 0.15, 0.25, 0.40, 0.50, 0.75, 1.0] {
        let expected_inev = p / (1.0 - 0.7 * (1.0 - p));
        let p_cap = p.min(0.5);
        let expected_bif = 1.0 - (1.0 - p_cap) * (1.0 - p_cap);
        let expected_comb = expected_bif / (1.0 - 0.7 * (1.0 - expected_bif));

        assert!((effective_crit_chance(p, true, false) - expected_inev).abs() < 1e-12);
        assert!((effective_crit_chance(p, true, false) - inevitable_crit_chance(p)).abs() < 1e-12);
        assert!((effective_crit_chance(p, false, true) - expected_bif).abs() < 1e-12);
        assert!((effective_crit_chance(p, false, true) - bifurcated_crit_chance(p)).abs() < 1e-12);
        assert!((effective_crit_chance(p, true, true) - expected_comb).abs() < 1e-12);
        assert!(
            (effective_crit_chance(p, true, true) - combined_inevitable_bifurcated_crit(p)).abs()
                < 1e-12
        );
    }

    // 2. In-sim empirical crit rate convergence for combined Inevitable + Bifurcated.
    let mut main = base_skill("Crit Engine", &["Attack", "Melee"]);
    main.attacks_per_second = 20.0;
    main.mana_cost = 0.0;
    main.crit_chance = 0.30;
    main.crit_multiplier = 2.5;

    let mut cfg_plain = SimConfig {
        duration_s: 50.0,
        tick_s: 0.05,
        seed: 1337,
        ..SimConfig::default()
    };
    let plain_rep = simulate(
        &cfg_plain,
        &base_profile(main.clone(), EarnedSources::default()),
    );

    cfg_plain.inevitable_crit = true;
    let inev_rep = simulate(
        &cfg_plain,
        &base_profile(main.clone(), EarnedSources::default()),
    );

    // Garukhan's Resolve activates Bifurcated crit via EarnedSources as well.
    let garukhan_earned = EarnedSources {
        has_garukhans_resolve: true,
        ..EarnedSources::default()
    };
    let comb_rep = simulate(&cfg_plain, &base_profile(main, garukhan_earned));

    let plain_rate = f64::from(plain_rep.crits_landed) / f64::from(plain_rep.hits_landed);
    let inev_rate = f64::from(inev_rep.crits_landed) / f64::from(inev_rep.hits_landed);
    let comb_rate = f64::from(comb_rep.crits_landed) / f64::from(comb_rep.hits_landed);

    let target_plain = 0.30;
    let target_inev = inevitable_crit_chance(0.30);
    let target_comb = combined_inevitable_bifurcated_crit(0.30);

    assert!(
        (plain_rate - target_plain).abs() < 0.05,
        "plain {plain_rate} vs {target_plain}"
    );
    assert!(
        (inev_rate - target_inev).abs() < 0.05,
        "inev {inev_rate} vs {target_inev}"
    );
    assert!(
        (comb_rate - target_comb).abs() < 0.05,
        "comb {comb_rate} vs {target_comb}"
    );
    assert!(comb_rep.effective_dps > inev_rep.effective_dps);
    assert!(inev_rep.effective_dps > plain_rep.effective_dps);
}

#[test]
fn gate3_impale_20_stack_cap_and_no_crit_double_dip() {
    let mut main = base_skill("Impale Thrust", &["Attack", "Melee"]);
    main.pre_mitigation_phys_hit = 100.0;
    main.pre_mitigation_chaos_hit = 0.0;
    main.impale_chance = 1.0;
    main.impale_max_stacks = 20;
    main.crit_chance = 0.0;
    main.crit_multiplier = 4.0;
    main.attacks_per_second = 5.0;

    let cfg = SimConfig {
        boss_armour: 0.0,
        ..SimConfig::default()
    };

    let non_crit = simulate(&cfg, &base_profile(main.clone(), EarnedSources::default()));
    main.crit_chance = 1.0;
    let always_crit = simulate(&cfg, &base_profile(main.clone(), EarnedSources::default()));

    // Extraction must NOT double-dip the 4x crit multiplier.
    assert!(non_crit.impale_damage_total > 0.0);
    assert!((always_crit.impale_damage_total - non_crit.impale_damage_total).abs() < 1e-6);

    // Asking for >20 stacks clamps strictly at 20.
    let mut capped = main.clone();
    capped.impale_max_stacks = 20;
    let mut uncapped_req = main;
    uncapped_req.impale_max_stacks = 99;
    let rep_20 = simulate(&cfg, &base_profile(capped, EarnedSources::default()));
    let rep_99 = simulate(&cfg, &base_profile(uncapped_req, EarnedSources::default()));
    assert!((rep_20.impale_damage_total - rep_99.impale_damage_total).abs() < 1e-6);
}

#[test]
fn gate3_shadow_overlay_toggles_dark_fortune_shades_eclipse_null_trap_and_strict_single_hit() {
    // 1. Direct ShadowOverlay verification of Dark Fortune 3/s + 2%/stack consumption.
    let mut df_cfg = full_shadow_config();
    df_cfg.eclipse_enabled = false;
    df_cfg.shades_enabled = false;
    let mut df_overlay = ShadowOverlay::new(df_cfg, full_shadow_earned());
    df_overlay.tick(10.0, 10.0, false);
    assert!((df_overlay.darkness() - 10.0 * DARK_FORTUNE_REGEN_PER_S).abs() < 1e-9);
    let df_fx = df_overlay.on_action(&ShadowActionContext {
        time_s: 10.0,
        base_hit_damage: 100.0,
        is_melee_hit: true,
        is_ambush_capable: true,
        is_trap_throw: false,
        is_engulf_trigger: false,
    });
    assert!(df_fx.triggered_ambush);
    assert!((df_fx.darkness_consumed - 30.0).abs() < 1e-9);
    assert!((df_fx.hit_damage_mult - (1.0 + 30.0 * DARKNESS_MORE_PER_STACK)).abs() < 1e-9);

    // 2. Shade 50% mimicry + 50% uptime perturbation in full 12s simulation.
    let mut melee = base_skill("Shadow Ambush", &["Attack", "Melee"]);
    melee.is_melee = true;
    melee.is_ambush_capable = true;
    melee.attacks_per_second = 4.0;
    melee.pre_mitigation_chaos_hit = 200.0;
    melee.crit_chance = 0.25;

    let mut earned = full_shadow_earned();
    earned.has_null_trap = false;
    earned.has_engulf_in_darkness = false;
    earned.has_impale_on_engulf = false;

    let prof = base_profile(melee, earned);

    let cfg_off = SimConfig::default();
    let cfg_full = SimConfig {
        shadow_overlay: full_shadow_config(),
        ..SimConfig::default()
    };

    let mut cfg_shade_50 = cfg_full.clone();
    cfg_shade_50.shadow_overlay.shade_uptime_scale = 0.5;

    let mut cfg_no_eclipse = cfg_full.clone();
    cfg_no_eclipse.shadow_overlay.eclipse_enabled = false;

    let mut cfg_strict = cfg_full.clone();
    cfg_strict.strict_single_hit = true;

    let rep_off = simulate(&cfg_off, &prof);
    let rep_full = simulate(&cfg_full, &prof);
    let rep_shade_50 = simulate(&cfg_shade_50, &prof);
    let rep_no_eclipse = simulate(&cfg_no_eclipse, &prof);
    let rep_strict = simulate(&cfg_strict, &prof);

    // Master toggle off vs on.
    assert_eq!(rep_off.ambush_count, 0);
    assert_eq!(rep_off.overlay_bonus_damage_total, 0.0);
    assert!(rep_full.ambush_count > rep_no_eclipse.ambush_count);
    assert!(rep_full.effective_dps > rep_off.effective_dps);
    assert!(rep_full.total_darkness_consumed > 0.0);

    // 50% Shade uptime perturbation cuts Shade mimic bonus exactly in half.
    assert!(
        (rep_shade_50.overlay_bonus_damage_total - 0.5 * rep_full.overlay_bonus_damage_total).abs()
            < 1e-6,
        "50% shade scale {} vs half of {}",
        rep_shade_50.overlay_bonus_damage_total,
        rep_full.overlay_bonus_damage_total
    );

    // Strict single-hit caps Shade mimicry to 1x Shade (strictly below 3-Shade mimicry).
    assert!(rep_strict.overlay_bonus_damage_total < rep_full.overlay_bonus_damage_total);
    assert!((SHADE_MIMIC_MULT - 0.5).abs() < 1e-12);

    // 3. Null Trap FIFO placement-order detonation + Engulf + Immobilise & disabled perturbation.
    let mut trap_main = base_skill("Null Trap", &["Attack", "Trap"]);
    trap_main.is_trap = true;
    trap_main.is_melee = false;
    trap_main.is_ambush_capable = false;
    trap_main.attacks_per_second = 3.0;
    trap_main.pre_mitigation_chaos_hit = 100.0;
    trap_main.crit_chance = 0.0;
    trap_main.overlap_count = 3;

    let mut engulf_aux = base_skill("Engulf in Darkness", &["Spell", "Chaos"]);
    engulf_aux.is_main_skill = false;
    engulf_aux.is_melee = false;
    engulf_aux.is_trap = false;
    engulf_aux.is_ambush_capable = false;
    engulf_aux.is_engulf_trigger = true;
    engulf_aux.pre_mitigation_chaos_hit = 50.0;
    engulf_aux.attacks_per_second = 2.0;
    engulf_aux.cooldown_s = 1.5;

    let mut trap_earned = EarnedSources {
        has_null_trap: true,
        has_engulf_in_darkness: true,
        has_impale_on_engulf: true,
        immobilise_buildup_per_hit: 50.0,
        ..EarnedSources::default()
    };
    let mut trap_prof = base_profile(trap_main, trap_earned.clone());
    trap_prof.auxiliary_skills.push(engulf_aux);

    let mut trap_cfg = SimConfig {
        shadow_overlay: full_shadow_config(),
        ..SimConfig::default()
    };
    trap_cfg.shadow_overlay.null_trap_arm_time_s = 0.25;

    let mut trap_cfg_no_immob = trap_cfg.clone();
    trap_cfg_no_immob.shadow_overlay.immobilise_enabled = false;

    let mut trap_cfg_strict = trap_cfg.clone();
    trap_cfg_strict.strict_single_hit = true;

    let trap_rep = simulate(&trap_cfg, &trap_prof);
    let trap_no_immob = simulate(&trap_cfg_no_immob, &trap_prof);
    let trap_strict = simulate(&trap_cfg_strict, &trap_prof);

    assert!(trap_rep.trap_detonations > 0);
    assert!(trap_rep.immobilise_triggers > 0);
    assert!(trap_rep.overlay_bonus_damage_total > 0.0);
    assert!(trap_rep.impale_damage_total > 0.0);

    // Disabled Immobilise perturbation drops immobilise triggers to 0.
    assert_eq!(trap_no_immob.immobilise_triggers, 0);

    // `--strict-single-hit` enforces 1x overlap on hits and trap detonations.
    assert!(trap_strict.hit_damage_total < trap_rep.hit_damage_total * 0.5);
    assert!(trap_strict.effective_dps < trap_rep.effective_dps);

    // Verify Immobilise explosion direct formula (2x base per armed trap).
    trap_earned.has_engulf_in_darkness = false;
    let mut immob_cfg = full_shadow_config();
    immob_cfg.null_trap_arm_time_s = 0.0;
    let mut immob_ov = ShadowOverlay::new(immob_cfg, trap_earned);
    for t in [1.0, 2.0] {
        immob_ov.on_action(&ShadowActionContext {
            time_s: t,
            base_hit_damage: 100.0,
            is_melee_hit: false,
            is_ambush_capable: false,
            is_trap_throw: true,
            is_engulf_trigger: false,
        });
    }
    immob_ov.tick(2.0, 0.05, false);
    assert_eq!(immob_ov.armed_null_traps(), 2);
    assert!(
        (immob_ov.on_immobilise_trigger(100.0) - 2.0 * 100.0 * IMMOBILISE_EXPLOSION_MULT).abs()
            < 1e-9
    );
}

#[test]
fn gate3_kiting_downtime_window_degrades_dps_while_dots_tick() {
    let mut main = base_skill("Plague Strike", &["Attack", "Melee", "Chaos"]);
    main.attacks_per_second = 4.0;
    main.pre_mitigation_chaos_hit = 150.0;
    main.poison_chance = 1.0;
    main.poison_duration_s = 6.0;
    main.poison_max_stacks = 12;

    let prof = base_profile(main, EarnedSources::default());
    let uninterrupted = simulate(&SimConfig::default(), &prof);

    let kiting_cfg = SimConfig {
        downtime_windows: vec![
            DowntimeWindow {
                start_s: 3.0,
                end_s: 6.0,
            },
            DowntimeWindow {
                start_s: 8.0,
                end_s: 10.0,
            },
        ],
        ..SimConfig::default()
    };
    let kiting = simulate(&kiting_cfg, &prof);

    assert!(kiting.effective_dps < uninterrupted.effective_dps);
    assert!(kiting.hit_damage_total < uninterrupted.hit_damage_total * 0.7);
    // Poison continues ticking through both downtime windows.
    assert!(kiting.poison_damage_total > 0.0);
    assert!(
        kiting.poison_damage_total / uninterrupted.poison_damage_total
            > kiting.hit_damage_total / uninterrupted.hit_damage_total
    );
}

#[test]
fn gate3_waystone_clear_proxy_ordering() {
    let mut fast_aoe = base_skill("Lightning Arrow", &["Attack", "Projectile"]);
    fast_aoe.attacks_per_second = 5.5;
    let mut fast_prof = base_profile(fast_aoe, EarnedSources::default());
    fast_prof.movement_speed_inc = 55.0;
    fast_prof.aoe_radius_mult = 2.0;
    fast_prof.chains_or_pierces = 3;

    let mut slow_trap = base_skill("Delayed Seismic Slam Trap", &["Attack", "Trap", "Slam"]);
    slow_trap.attacks_per_second = 0.8;
    slow_trap.setup_delay_s = 1.2;
    slow_trap.cooldown_s = 2.0;
    let mut slow_prof = base_profile(slow_trap, EarnedSources::default());
    slow_prof.movement_speed_inc = 0.0;
    slow_prof.aoe_radius_mult = 1.1;
    slow_prof.chains_or_pierces = 0;

    let fast_clear = ClearProxyScorer::score(&fast_prof);
    let slow_clear = ClearProxyScorer::score(&slow_prof);

    assert!(
        fast_clear.clear_score > slow_clear.clear_score * 5.0,
        "fast AoE clear {} should strongly outscore slow delayed trap {}",
        fast_clear.clear_score,
        slow_clear.clear_score
    );
    assert!(fast_clear.delay_penalty > slow_clear.delay_penalty);
    assert!(fast_clear.coverage_factor > slow_clear.coverage_factor);
    assert!(fast_clear.movement_factor > slow_clear.movement_factor);
}

#[test]
fn gate3_from_calc_output_bridge_runs_simulation() {
    let snapshot = CalcSnapshot {
        dense: DenseSnapshot {
            id: 0,
            arrays: ModDbArrays::new(),
            dynamic: Vec::new(),
            conditional: Vec::new(),
            conditions: ConditionTable::new(0),
            multipliers: MultiplierTable::new(0),
        },
        enemy_conditions: ConditionTable::new(0),
        ctx: EvalContext::default(),
        enemy: EnemyConfig::default(),
        enemy_ailment_threshold: f64::INFINITY,
        mana_remnants: None,
        weapons: [
            WeaponSetResolution::default(),
            WeaponSetResolution::default(),
        ],
        gear: GearDefences::default(),
        skill: SkillSnapshot {
            name: "Venom Gyre".to_string(),
            is_attack: true,
            is_melee: true,
            is_hit: true,
            ..SkillSnapshot::default()
        },
        level: 90,
        class_id: 0,
        ascendancy_id: 0,
        item_requirements: Vec::new(),
        supports: Vec::new(),
        support_mana_multiplier: 1.0,
        skill_damage_more: [1.0; 7],
        patch: PatchConstantsIr::default(),
        persistent_spirit_ws1: 0.0,
        persistent_spirit_ws2: 0.0,
        auxiliary_spirit_reserved: 0.0,
        active_life_flask_recovery_per_sec: 0.0,
        mana_flask_max_charges: 0.0,
        mana_flask_charges_per_use: 0.0,
        mana_flask_recovery: 0.0,
        mana_flask_duration: 0.0,
        mana_flask_instant_fraction: 0.0,
        flask_charges_per_s_base: 0.0,
        enemy_debuffs: Default::default(),
        ignore_non_neg_ele_res_on_crit: false,
        earned_charges: Default::default(),
        mult_ids: Default::default(),
        multiplier_stat_links: Vec::new(),
        mana_threshold_more: 1.0,
        mana_threshold_fraction: 0.0,
        static_legality: LegalityReport::default(),
        gem_attribute_reqs: Vec::new(),
    };

    let output = CalcOutput {
        mana: 450.0,
        mana_regen: 60.0,
        mana_cost: 18.0,
        hit_chance: 95.0,
        crit_chance: 35.0,
        crit_multiplier: 2.8,
        speed: 4.5,
        average_damage: 1200.0,
        pre_mitigation_non_crit_hit: 900.0,
        poison_source_non_crit_hit: 700.0,
        phys_non_crit_hit: 400.0,
        poison_chance: 100.0,
        bleed_chance: 50.0,
        impale_chance: 100.0,
        ailment_magnitude_mult: 1.25,
        duration_mult: 1.5,
        ..CalcOutput::default()
    };

    let profile = from_calc_output(&snapshot, &output, EarnedSources::default());
    assert_eq!(profile.main_skill.name, "Venom Gyre");
    assert!((profile.main_skill.pre_mitigation_phys_hit - 400.0).abs() < 1e-9);
    assert!((profile.main_skill.pre_mitigation_chaos_hit - 300.0).abs() < 1e-9);
    assert!((profile.main_skill.pre_mitigation_ele_hit - 200.0).abs() < 1e-9);
    assert!((profile.main_skill.poison_duration_s - 3.0).abs() < 1e-9);
    assert!((profile.main_skill.bleed_duration_s - 7.5).abs() < 1e-9);

    let report = simulate(&SimConfig::default(), &profile);
    assert!(report.effective_dps > 0.0);
    assert!(report.hit_damage_total > 0.0);
    assert!(report.poison_damage_total > 0.0);
    assert!(report.bleed_damage_total > 0.0);
    assert!(report.impale_damage_total > 0.0);
    assert!(!report.is_oom);
}

#[test]
fn gate3_simulate_boss_flask_charm_combo_meta_and_profile_bridge() {
    use pob_calc::{ActiveSkillInput, CalcBuildInput};
    use pob_sim::{profile_from_calc_output, simulate_boss};

    let mut main = base_skill("Expensive Combo Strike", &["Attack", "Melee"]);
    main.attacks_per_second = 5.0;
    main.mana_cost = 35.0;
    main.produces = vec![CombatResource::Combo, CombatResource::MetaEnergy];

    let mut starved = base_profile(main, EarnedSources::default());
    starved.max_mana = 120.0;
    starved.mana_regen_per_s = 10.0;
    let oom_rep = simulate_boss(&starved, &SimConfig::default());
    assert!(oom_rep.is_oom);

    let mut sustained = starved;
    sustained.mana_flask_max_charges = 60.0;
    sustained.mana_flask_charges_per_use = 10.0;
    sustained.mana_flask_recovery = 90.0;
    sustained.flask_charges_per_s = 6.0;
    sustained.charm_cooldown_s = 2.0;
    sustained.charm_mana_recovery = 70.0;

    let mut finisher = base_skill("Combo Finisher", &["Attack", "Melee"]);
    finisher.is_main_skill = false;
    finisher.mana_cost = 0.0;
    finisher.pre_mitigation_phys_hit = 600.0;
    finisher.pre_mitigation_chaos_hit = 0.0;
    finisher.consumes = vec![CombatResource::Combo];

    let mut meta = base_skill("Meta Comet", &["Spell"]);
    meta.is_main_skill = false;
    meta.mana_cost = 0.0;
    meta.pre_mitigation_phys_hit = 0.0;
    meta.pre_mitigation_chaos_hit = 0.0;
    meta.pre_mitigation_ele_hit = 500.0;
    meta.cooldown_s = 0.5;
    meta.consumes = vec![CombatResource::MetaEnergy];

    sustained.auxiliary_skills = vec![finisher, meta];
    sustained.meta_energy_per_s = 25.0;

    let full_rep = simulate_boss(&sustained, &SimConfig::default());
    assert!(full_rep.flask_uses > 0);
    assert!(full_rep.charm_procs > 0);
    assert!(full_rep.combo_finisher_triggers >= 2);
    assert!(full_rep.meta_triggers >= 3);
    assert!(full_rep.casts_completed > oom_rep.casts_completed);

    let output = CalcOutput {
        mana: 450.0,
        mana_regen: 60.0,
        mana_cost: 16.0,
        hit_chance: 95.0,
        crit_chance: 35.0,
        crit_multiplier: 2.8,
        speed: 4.0,
        average_damage: 900.0,
        pre_mitigation_non_crit_hit: 900.0,
        poison_source_non_crit_hit: 600.0,
        phys_non_crit_hit: 400.0,
        poison_chance: 80.0,
        bleed_chance: 25.0,
        impale_chance: 50.0,
        ailment_magnitude_mult: 1.3,
        duration_mult: 1.5,
        ..CalcOutput::default()
    };
    let mut input = CalcBuildInput::new(92, 5);
    input.active_weapon_set = 2;
    input.main_skill = ActiveSkillInput::new("Venom Strike", 20);

    let bridged = profile_from_calc_output(&output, &input, EarnedSources::default());
    assert_eq!(bridged.main_skill.name, "Venom Strike");
    assert_eq!(bridged.main_skill.weapon_set, 2);
    assert!((bridged.main_skill.pre_mitigation_phys_hit - 400.0).abs() < 1e-9);
    assert!((bridged.main_skill.pre_mitigation_chaos_hit - 200.0).abs() < 1e-9);
    assert!((bridged.main_skill.pre_mitigation_ele_hit - 300.0).abs() < 1e-9);

    let rep1 = simulate_boss(&bridged, &SimConfig::default());
    let rep2 = simulate_boss(&bridged, &SimConfig::default());
    assert_eq!(rep1, rep2);
    assert!(rep1.effective_dps > 0.0);
    assert!(rep1.poison_damage_total > 0.0);
    assert!(rep1.impale_damage_total > 0.0);
}

#[test]
fn gate3_flask_charge_cost_gates_concoction_casts() {
    use pob_sim::simulate_boss;
    let mut main = base_skill("Shattering Concoction", &["Attack", "Projectile"]);
    main.mana_cost = 0.0;
    main.flask_charge_cost = 5.0;
    main.attacks_per_second = 4.0;

    let mut starved = base_profile(main.clone(), EarnedSources::default());
    starved.mana_flask_max_charges = 20.0;
    starved.mana_flask_charges_per_use = 10.0;
    starved.mana_flask_recovery = 0.0;
    starved.flask_charges_per_s = 1.0;
    let starved_rep = simulate_boss(&starved, &SimConfig::default());
    assert!(
        starved_rep.flask_starved_casts > 0,
        "pool must starve casts"
    );
    assert!(
        starved_rep.casts_completed < 15,
        "expected flask-gated casts, got {}",
        starved_rep.casts_completed
    );
    assert!(starved_rep.flask_charges_consumed > 0.0);
    assert!(starved_rep.min_flask_charges_observed >= 0.0);
    assert!(starved_rep.effective_dps < starved_rep.sheet_dps * 0.5);

    let mut sustained = base_profile(main, EarnedSources::default());
    sustained.mana_flask_max_charges = 80.0;
    sustained.mana_flask_charges_per_use = 10.0;
    sustained.mana_flask_recovery = 0.0;
    sustained.flask_charges_per_s = 25.0;
    let sustained_rep = simulate_boss(&sustained, &SimConfig::default());
    assert_eq!(sustained_rep.flask_starved_casts, 0);
    assert!(
        sustained_rep.casts_completed > 40,
        "expected near-full cadence, got {}",
        sustained_rep.casts_completed
    );
}

#[test]
fn mana_threshold_more_applies_per_cast_from_live_mana() {
    let config = SimConfig {
        duration_s: 2.0,
        ..SimConfig::default()
    };
    let run = |more: f64, fraction: f64| {
        let mut skill = base_skill("Threshold", &[]);
        skill.attacks_per_second = 1.0;
        skill.mana_cost = 20.0;
        skill.crit_chance = 0.0;
        skill.mana_threshold_more = more;
        skill.mana_threshold_fraction = fraction;
        let mut profile = base_profile(skill, EarnedSources::default());
        profile.max_mana = 100.0;
        profile.mana_regen_per_s = 0.0;
        simulate(&config, &profile).hit_damage_total
    };
    let plain = run(1.0, 0.0);
    let gated = run(2.0, 0.9);
    // First cast at 100 mana is doubled; after paying 20 the pool is 80,
    // below 90%, so the second cast is not.
    assert!(plain > 0.0);
    assert!(
        (gated / plain - 1.5).abs() < 1e-6,
        "gated={gated} plain={plain}"
    );
}
