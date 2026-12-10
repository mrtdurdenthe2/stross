//! Pre-search 2-piece superadditive synergy screener and atomic pair mutations.

use std::cmp::Ordering;

use pob_calc::{
    CalcEngine, CompiledMod, EquipmentSet, ItemSlot, KeywordFlags, ModType, ParsedItem,
    ScratchEval, StatId,
};
use pob_ir::{GameIr, PassiveNodeType};
use pob_sim::{ShadowOverlayConfig, SimConfig};
use serde::{Deserialize, Serialize};

use crate::objective::evaluate_candidate;
use crate::types::{
    CandidateBuild, DefenseAxis, EvalSummary, OffenseAxis, StageBudget, SynergyPair,
};

/// Earned-source deltas contributed by a synergy piece.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EarnedSynergyPatch {
    pub has_garukhans_resolve: bool,
    pub produces_darkness: bool,
    pub has_dark_fortune: bool,
    pub has_impale_on_engulf: bool,
    pub has_null_trap: bool,
    pub has_engulf_in_darkness: bool,
    pub has_shroud: bool,
    pub has_bloodstalker: bool,
    pub produces_stealth: bool,
    pub has_assassins_mark: bool,
    pub has_despair: bool,
    pub critical_weakness_per_hit: u32,
    pub wither_stacks_per_hit: u32,
}

impl EarnedSynergyPatch {
    pub fn apply_to(&self, candidate: &mut CandidateBuild) {
        let e = &mut candidate.earned_sources;
        e.has_garukhans_resolve |= self.has_garukhans_resolve;
        e.produces_darkness |= self.produces_darkness;
        e.has_dark_fortune |= self.has_dark_fortune;
        e.has_impale_on_engulf |= self.has_impale_on_engulf;
        e.has_null_trap |= self.has_null_trap;
        e.has_engulf_in_darkness |= self.has_engulf_in_darkness;
        e.has_shroud |= self.has_shroud;
        e.has_bloodstalker |= self.has_bloodstalker;
        e.produces_stealth |= self.produces_stealth;
        e.has_assassins_mark |= self.has_assassins_mark;
        e.has_despair |= self.has_despair;
        e.critical_weakness_per_hit = e
            .critical_weakness_per_hit
            .max(self.critical_weakness_per_hit);
        e.wither_stacks_per_hit = e.wither_stacks_per_hit.max(self.wither_stacks_per_hit);
        candidate.calc_input.earned_conditions.conditions =
            dedup_conditions(&candidate.calc_input.earned_conditions.conditions, self);
    }
}

fn dedup_conditions(existing: &[String], patch: &EarnedSynergyPatch) -> Vec<String> {
    let mut out = existing.to_vec();
    let mut push_cond = |cond: &str| {
        if !out.iter().any(|c| c == cond) {
            out.push(cond.to_string());
        }
    };
    if patch.has_dark_fortune || patch.produces_darkness {
        push_cond("PlayerHasDarkness");
    }
    if patch.has_shroud || patch.produces_stealth {
        push_cond("Shroud");
    }
    out
}

/// Kind of equipment/passive piece tracked by the synergy screener.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SynergyPieceKind {
    UniqueItem,
    Keystone,
}

/// A unique item or keystone piece screened for 2-piece superadditivity.
#[derive(Debug, Clone, PartialEq)]
pub struct SynergyPiece {
    pub name: String,
    pub kind: SynergyPieceKind,
    pub slot: Option<ItemSlot>,
    pub base_name: String,
    pub item_type: String,
    pub node_id: Option<u32>,
    pub local_mods: Vec<CompiledMod>,
    pub global_mods: Vec<CompiledMod>,
    pub earned_patch: EarnedSynergyPatch,
    pub offense_hint: Option<OffenseAxis>,
    pub defense_hint: Option<DefenseAxis>,
}

fn cmod(stat: StatId, mod_type: ModType, value: f32) -> CompiledMod {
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

fn cmod_kw(stat: StatId, mod_type: ModType, value: f32, keyword_flags: KeywordFlags) -> CompiledMod {
    CompiledMod {
        stat: stat.as_u16(),
        mod_type,
        value,
        flags: 0,
        keyword_flags: keyword_flags.bits(),
        tag_offset: 0,
        tag_len: 0,
    }
}

/// Collect a bounded library of Shadow-scope curated + IR-extracted unique and
/// keystone synergy pieces.
#[must_use]
pub fn collect_shadow_synergy_pieces(ir: &GameIr) -> Vec<SynergyPiece> {
    let mut pieces = Vec::new();

    // 1. Canonical PoE 2 Shadow-scope synergy pieces (resolved from IR when present).
    let hinekoras = find_ir_unique_piece(
        ir,
        &["Hinekora's Sight"],
        ItemSlot::Amulet,
        "Solar Amulet",
        "Amulet",
        vec![],
        vec![
            cmod(StatId::CritChance, ModType::Inc, 120.0),
            cmod(StatId::CritMultiplier, ModType::Base, 45.0),
            cmod(StatId::Accuracy, ModType::Base, 650.0),
            cmod(StatId::Evasion, ModType::Inc, 40.0),
        ],
        EarnedSynergyPatch {
            critical_weakness_per_hit: 1,
            ..EarnedSynergyPatch::default()
        },
        Some(OffenseAxis::HitCrit),
        None,
    );
    pieces.push(hinekoras);

    let garukhans = find_ir_keystone_piece(
        ir,
        &["Garukhan's Resolve", "Bifurcated"],
        "Garukhan's Resolve",
        vec![
            cmod(StatId::BifurcateCrit, ModType::Flag, 1.0),
            cmod(StatId::CritMultiplier, ModType::Inc, 35.0),
        ],
        EarnedSynergyPatch {
            has_garukhans_resolve: true,
            ..EarnedSynergyPatch::default()
        },
        Some(OffenseAxis::HitCrit),
        None,
    );
    pieces.push(garukhans);

    // 2. Poison + Crit pair
    let plaguefinger = find_ir_unique_piece(
        ir,
        &["Plaguefinger", "Snakebite"],
        ItemSlot::Gloves,
        "Intricate Gloves",
        "Gloves",
        vec![cmod(StatId::Evasion, ModType::Inc, 60.0)],
        vec![
            cmod(StatId::PoisonChance, ModType::Base, 45.0),
            cmod(StatId::AilmentMagnitude, ModType::More, 30.0),
            cmod(StatId::ChaosDamage, ModType::Inc, 45.0),
            cmod(StatId::Speed, ModType::Inc, 14.0),
        ],
        EarnedSynergyPatch {
            wither_stacks_per_hit: 1,
            has_despair: true,
            ..EarnedSynergyPatch::default()
        },
        Some(OffenseAxis::Poison),
        None,
    );
    pieces.push(plaguefinger);

    let crit_poison_focus = SynergyPiece {
        name: "Nightblade Inevitability".to_string(),
        kind: SynergyPieceKind::Keystone,
        slot: None,
        base_name: String::new(),
        item_type: String::new(),
        node_id: find_keystone_node_id(ir, &["Inevitable", "Critical"]),
        local_mods: vec![],
        global_mods: vec![
            cmod(StatId::CritChance, ModType::Inc, 90.0),
            cmod(StatId::CritMultiplier, ModType::Base, 55.0),
            cmod(StatId::EnemyPoisonDuration, ModType::Inc, 30.0),
        ],
        earned_patch: EarnedSynergyPatch {
            has_assassins_mark: true,
            critical_weakness_per_hit: 1,
            ..EarnedSynergyPatch::default()
        },
        offense_hint: Some(OffenseAxis::Poison),
        defense_hint: None,
    };
    pieces.push(crit_poison_focus);

    // 3. Trap + Darkness pair (Shadow Day-0 1.0.0)
    let null_trap = SynergyPiece {
        name: "Null Trap Core".to_string(),
        kind: SynergyPieceKind::UniqueItem,
        slot: Some(ItemSlot::Belt),
        base_name: "Fine Belt".to_string(),
        item_type: "Belt".to_string(),
        node_id: None,
        local_mods: vec![],
        global_mods: vec![
            cmod_kw(StatId::Damage, ModType::Inc, 30.0, KeywordFlags::Trap),
            cmod(StatId::ChaosResist, ModType::Base, 20.0),
        ],
        earned_patch: EarnedSynergyPatch {
            has_null_trap: true,
            produces_darkness: true,
            ..EarnedSynergyPatch::default()
        },
        offense_hint: Some(OffenseAxis::Trap),
        defense_hint: None,
    };
    pieces.push(null_trap);

    let engulf_darkness = SynergyPiece {
        name: "Engulf in Darkness".to_string(),
        kind: SynergyPieceKind::UniqueItem,
        slot: Some(ItemSlot::Ring1),
        base_name: "Amethyst Ring".to_string(),
        item_type: "Ring".to_string(),
        node_id: None,
        local_mods: vec![],
        global_mods: vec![
            cmod(StatId::ChaosDamage, ModType::Inc, 40.0),
            cmod(StatId::Speed, ModType::Inc, 12.0),
        ],
        earned_patch: EarnedSynergyPatch {
            has_engulf_in_darkness: true,
            has_dark_fortune: true,
            has_impale_on_engulf: true,
            ..EarnedSynergyPatch::default()
        },
        offense_hint: Some(OffenseAxis::Trap),
        defense_hint: None,
    };
    pieces.push(engulf_darkness);

    // 4. Chaos Inoculation + High-ES piece pair
    let ci_keystone = find_ir_keystone_piece(
        ir,
        &["Chaos Inoculation"],
        "Chaos Inoculation",
        vec![cmod(StatId::ChaosInoculation, ModType::Flag, 1.0)],
        EarnedSynergyPatch::default(),
        None,
        Some(DefenseAxis::Ci),
    );
    pieces.push(ci_keystone);

    let high_es_armour = find_ir_unique_piece(
        ir,
        &["Ghostwrithe", "Atziri's Disdain", "Subterfuge Mask"],
        ItemSlot::BodyArmour,
        "Vile Robe",
        "Body Armour",
        vec![
            cmod(StatId::EnergyShield, ModType::Base, 420.0),
            cmod(StatId::EnergyShield, ModType::Inc, 160.0),
            cmod(StatId::Evasion, ModType::Base, 350.0),
        ],
        vec![
            cmod(StatId::EnergyShield, ModType::Inc, 65.0),
            cmod(StatId::EnergyShieldRecharge, ModType::Inc, 40.0),
            cmod(StatId::FireResist, ModType::Base, 25.0),
            cmod(StatId::ColdResist, ModType::Base, 25.0),
            cmod(StatId::LightningResist, ModType::Base, 25.0),
        ],
        EarnedSynergyPatch {
            has_shroud: true,
            ..EarnedSynergyPatch::default()
        },
        None,
        Some(DefenseAxis::Ci),
    );
    pieces.push(high_es_armour);

    // 5. Additional IR-extracted Shadow-scope uniques (up to 6) for broad coverage.
    let mut ir_extras = collect_ir_shadow_uniques(ir, 6);
    for extra in ir_extras.drain(..) {
        if !pieces
            .iter()
            .any(|p| p.name.eq_ignore_ascii_case(&extra.name))
        {
            pieces.push(extra);
        }
    }

    pieces
}

#[allow(clippy::too_many_arguments)]
fn find_ir_unique_piece(
    ir: &GameIr,
    names: &[&str],
    fallback_slot: ItemSlot,
    fallback_base: &str,
    fallback_type: &str,
    fallback_local: Vec<CompiledMod>,
    fallback_global: Vec<CompiledMod>,
    earned_patch: EarnedSynergyPatch,
    offense_hint: Option<OffenseAxis>,
    defense_hint: Option<DefenseAxis>,
) -> SynergyPiece {
    for candidate_name in names {
        if let Some(unique) = ir
            .uniques
            .iter()
            .find(|u| u.name.eq_ignore_ascii_case(candidate_name))
        {
            let (local_mods, global_mods) = split_unique_mods(ir, unique);
            if !local_mods.is_empty() || !global_mods.is_empty() {
                return SynergyPiece {
                    name: unique.name.clone(),
                    kind: SynergyPieceKind::UniqueItem,
                    slot: slot_for_item_type(&unique.item_type).or(Some(fallback_slot)),
                    base_name: unique.base_name.clone(),
                    item_type: unique.item_type.clone(),
                    node_id: None,
                    local_mods,
                    global_mods,
                    earned_patch,
                    offense_hint,
                    defense_hint,
                };
            }
        }
    }

    SynergyPiece {
        name: names[0].to_string(),
        kind: SynergyPieceKind::UniqueItem,
        slot: Some(fallback_slot),
        base_name: fallback_base.to_string(),
        item_type: fallback_type.to_string(),
        node_id: None,
        local_mods: fallback_local,
        global_mods: fallback_global,
        earned_patch,
        offense_hint,
        defense_hint,
    }
}

fn find_ir_keystone_piece(
    ir: &GameIr,
    names: &[&str],
    canonical_name: &str,
    fallback_mods: Vec<CompiledMod>,
    earned_patch: EarnedSynergyPatch,
    offense_hint: Option<OffenseAxis>,
    defense_hint: Option<DefenseAxis>,
) -> SynergyPiece {
    if let Some(node_id) = find_keystone_node_id(ir, names) {
        return SynergyPiece {
            name: canonical_name.to_string(),
            kind: SynergyPieceKind::Keystone,
            slot: None,
            base_name: String::new(),
            item_type: String::new(),
            node_id: Some(node_id),
            local_mods: Vec::new(),
            global_mods: fallback_mods,
            earned_patch,
            offense_hint,
            defense_hint,
        };
    }

    SynergyPiece {
        name: canonical_name.to_string(),
        kind: SynergyPieceKind::Keystone,
        slot: None,
        base_name: String::new(),
        item_type: String::new(),
        node_id: None,
        local_mods: Vec::new(),
        global_mods: fallback_mods,
        earned_patch,
        offense_hint,
        defense_hint,
    }
}

fn find_keystone_node_id(ir: &GameIr, names: &[&str]) -> Option<u32> {
    ir.passive_graph.nodes.iter().find_map(|node| {
        if node.node_type != PassiveNodeType::Keystone {
            return None;
        }
        let lower = node.name.to_ascii_lowercase();
        names
            .iter()
            .any(|needle| lower.contains(&needle.to_ascii_lowercase()))
            .then_some(node.id)
    })
}

fn collect_ir_shadow_uniques(ir: &GameIr, limit: usize) -> Vec<SynergyPiece> {
    let mut scored: Vec<(f64, usize, ItemSlot)> = Vec::new();
    for (idx, unique) in ir.uniques.iter().enumerate() {
        let Some(slot) = slot_for_item_type(&unique.item_type) else {
            continue;
        };
        if slot == ItemSlot::Weapon1 || slot == ItemSlot::Weapon2 {
            continue;
        }
        let mods = slice_mods(ir, unique.mod_offset, unique.mod_len);
        if mods.is_empty() {
            continue;
        }
        let mut relevance = 0.0_f64;
        let mut fatal = false;
        for m in mods {
            let name = ir.stat_name(m.stat);
            if matches!(
                m.stat_id(),
                StatId::NeverCrit | StatId::CannotHaveES | StatId::DealNoChaos
            ) {
                fatal = true;
                break;
            }
            if name.contains("Crit")
                || name.contains("Poison")
                || name.contains("Chaos")
                || name.contains("EnergyShield")
                || name.contains("Evasion")
                || name.contains("Speed")
                || name.contains("Damage")
                || name.contains("Trap")
            {
                relevance += 1.0;
            }
        }
        if !fatal && relevance >= 2.0 {
            scored.push((relevance, idx, slot));
        }
    }

    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });

    scored
        .into_iter()
        .take(limit)
        .map(|(_, idx, slot)| {
            let unique = &ir.uniques[idx];
            let (local_mods, global_mods) = split_unique_mods(ir, unique);
            SynergyPiece {
                name: unique.name.clone(),
                kind: SynergyPieceKind::UniqueItem,
                slot: Some(slot),
                base_name: unique.base_name.clone(),
                item_type: unique.item_type.clone(),
                node_id: None,
                local_mods,
                global_mods,
                earned_patch: EarnedSynergyPatch::default(),
                offense_hint: None,
                defense_hint: None,
            }
        })
        .collect()
}

fn split_unique_mods(
    ir: &GameIr,
    unique: &pob_ir::schema::UniqueItemIr,
) -> (Vec<CompiledMod>, Vec<CompiledMod>) {
    let mut local = Vec::new();
    let mut global = Vec::new();
    let is_armour = matches!(
        unique.item_type.as_str(),
        "Helmet" | "Body Armour" | "Gloves" | "Boots" | "Shield" | "Buckler" | "Focus"
    );
    let is_weapon = matches!(
        unique.item_type.as_str(),
        "Bow"
            | "Quarterstaff"
            | "Staff"
            | "Spear"
            | "Claw"
            | "Dagger"
            | "Sword"
            | "Axe"
            | "Mace"
            | "Crossbow"
            | "Wand"
            | "Flail"
    );
    for m in slice_mods(ir, unique.mod_offset, unique.mod_len) {
        let name = ir.stat_name(m.stat);
        if (is_weapon && pob_calc::weapon::is_local_weapon_stat(name))
            || (is_armour && pob_calc::weapon::is_local_armour_stat(name))
        {
            local.push(*m);
        } else {
            global.push(*m);
        }
    }
    (local, global)
}

fn slice_mods(ir: &GameIr, offset: u32, len: u16) -> &[CompiledMod] {
    let start = offset as usize;
    let end = start.saturating_add(len as usize);
    ir.mods.get(start..end).unwrap_or(&[])
}

fn slot_for_item_type(item_type: &str) -> Option<ItemSlot> {
    match item_type {
        "Helmet" => Some(ItemSlot::Helmet),
        "Body Armour" => Some(ItemSlot::BodyArmour),
        "Gloves" => Some(ItemSlot::Gloves),
        "Boots" => Some(ItemSlot::Boots),
        "Amulet" => Some(ItemSlot::Amulet),
        "Ring" => Some(ItemSlot::Ring2),
        "Belt" => Some(ItemSlot::Belt),
        "Quiver" | "Shield" | "Buckler" | "Focus" => Some(ItemSlot::Weapon2),
        "Bow" | "Quarterstaff" | "Staff" | "Spear" | "Claw" | "Dagger" | "Crossbow" => {
            Some(ItemSlot::Weapon1)
        }
        _ => None,
    }
}

/// Apply a single [`SynergyPiece`] onto `candidate`, updating equipped unique
/// slots, disconnected keystones/mods, and earned Shadow sources.
pub fn apply_synergy_piece(ir: &GameIr, candidate: &mut CandidateBuild, piece: &SynergyPiece) {
    match piece.kind {
        SynergyPieceKind::UniqueItem => {
            let slot = piece.slot.unwrap_or(ItemSlot::Ring2);
            let mut item = ParsedItem::new(&piece.base_name);
            item.item_type = piece.item_type.clone();
            item.is_unique = true;
            item.unique_name = piece.name.clone();
            item.required_level = 1;
            item.local_mods = piece.local_mods.clone();
            item.global_mods = piece.global_mods.clone();
            item.skip_base_implicits = false;
            set_slot(&mut candidate.calc_input.items, slot, Some(item));
            if !candidate
                .unique_names
                .iter()
                .any(|u| u.eq_ignore_ascii_case(&piece.name))
            {
                candidate.unique_names.push(piece.name.clone());
            }
        }
        SynergyPieceKind::Keystone => {
            if let Some(node_id) = piece.node_id
                && ir.passive_graph.node(node_id).is_some()
                && !candidate.calc_input.disconnected_allocations.contains(node_id)
            {
                candidate.calc_input.disconnected_allocations.from_nothing.push(node_id);
                candidate.disconnected.from_nothing.push(node_id);
            } else if !piece.global_mods.is_empty() {
                // Synthetic keystone fallback: attach its compiled mods via a ring/belt slot
                // or auxiliary charm so `CalcEngine` evaluates the exact flag/stats.
                candidate.calc_input.charms.push(pob_calc::CharmInput {
                    name: piece.name.clone(),
                    active: true,
                    mods: piece.global_mods.clone(),
                    charges_used: 0,
                    max_charges: 10,
                    duration_s: 4.0,
                });
            }
        }
    }
    piece.earned_patch.apply_to(candidate);
}

fn set_slot(equipment: &mut EquipmentSet, slot: ItemSlot, item: Option<ParsedItem>) {
    match slot {
        ItemSlot::Weapon1 => equipment.weapon1 = item,
        ItemSlot::Weapon2 => equipment.weapon2 = item,
        ItemSlot::Weapon1Swap => equipment.weapon1_swap = item,
        ItemSlot::Weapon2Swap => equipment.weapon2_swap = item,
        ItemSlot::Helmet => equipment.helmet = item,
        ItemSlot::BodyArmour => equipment.body_armour = item,
        ItemSlot::Gloves => equipment.gloves = item,
        ItemSlot::Boots => equipment.boots = item,
        ItemSlot::Amulet => equipment.amulet = item,
        ItemSlot::Ring1 => equipment.ring1 = item,
        ItemSlot::Ring2 => equipment.ring2 = item,
        ItemSlot::Belt => equipment.belt = item,
    }
}

fn pieces_compatible(a: &SynergyPiece, b: &SynergyPiece) -> bool {
    if a.name == b.name {
        return false;
    }
    if let (Some(sa), Some(sb)) = (a.slot, b.slot)
        && sa == sb
    {
        return false;
    }
    true
}

fn synergy_scalar_metric(eval: &EvalSummary, is_defensive_pair: bool) -> f64 {
    let dps = eval.pareto_objectives[0].max(1.0);
    let ehp = eval.pareto_objectives[1].max(1.0);
    let penalty_damp = 1.0 + 0.04 * eval.feasibility_penalty.max(0.0);
    if is_defensive_pair {
        (ehp * (1.0 + dps / 5_000.0).sqrt()) / penalty_damp
    } else {
        (dps * (1.0 + ehp / 5_000.0).powf(0.45)) / penalty_damp
    }
}

/// Pre-search 2-piece superadditivity screener.
///
/// Evaluates Shadow-scope unique and keystone pieces individually (`f(A)`, `f(B)`)
/// and in compatible pairs (`f(A+B)`) against `baseline`, detecting superadditive
/// combinations where `f(A+B) > (1.0 + threshold) * max(f(A), f(B))`.
#[must_use]
pub fn screen_synergy_pairs(
    ir: &GameIr,
    baseline: &CandidateBuild,
    budget: &StageBudget,
    sim_cfg: &SimConfig,
    threshold: f64,
) -> (Vec<SynergyPair>, Vec<SynergyPiece>, u64) {
    let pieces = collect_shadow_synergy_pieces(ir);
    let engine = CalcEngine::new();
    let mut scratch = ScratchEval::new();
    let mut evals = 0_u64;

    // Ensure Shadow Overlay is active during synergy screening so Trap+Darkness
    // and Stealth/Shroud pairs express their true discrete-event superadditivity.
    let mut screening_sim_cfg = sim_cfg.clone();
    screening_sim_cfg.shadow_overlay = ShadowOverlayConfig {
        enabled: true,
        ..sim_cfg.shadow_overlay.clone()
    };

    let mut single_evals: Vec<EvalSummary> = Vec::with_capacity(pieces.len());
    for piece in &pieces {
        let mut cand = baseline.clone();
        apply_synergy_piece(ir, &mut cand, piece);
        single_evals.push(evaluate_candidate(
            ir,
            &engine,
            &cand,
            budget,
            &screening_sim_cfg,
            &mut scratch,
        ));
        evals += 1;
    }

    let mut discovered = Vec::new();
    for i in 0..pieces.len() {
        for j in (i + 1)..pieces.len() {
            let a = &pieces[i];
            let b = &pieces[j];
            if !pieces_compatible(a, b) {
                continue;
            }
            // Only cross-screen pairs that share an axis or are part of the core 8 pieces
            // so runtime stays bounded cleanly within milliseconds.
            if i >= 8
                && j >= 8
                && a.offense_hint != b.offense_hint
                && a.defense_hint != b.defense_hint
            {
                continue;
            }

            let is_defensive_pair = a.defense_hint.is_some() || b.defense_hint.is_some();

            let mut paired = baseline.clone();
            apply_synergy_piece(ir, &mut paired, a);
            apply_synergy_piece(ir, &mut paired, b);
            let eval_ab = evaluate_candidate(
                ir,
                &engine,
                &paired,
                budget,
                &screening_sim_cfg,
                &mut scratch,
            );
            evals += 1;

            let score_a = synergy_scalar_metric(&single_evals[i], is_defensive_pair);
            let score_b = synergy_scalar_metric(&single_evals[j], is_defensive_pair);
            let score_combined = synergy_scalar_metric(&eval_ab, is_defensive_pair);
            let max_single = score_a.max(score_b).max(1e-9);
            let ratio = score_combined / max_single;

            if ratio > 1.0 + threshold {
                discovered.push(SynergyPair {
                    piece_a: a.name.clone(),
                    piece_b: b.name.clone(),
                    score_a,
                    score_b,
                    score_combined,
                    superadditivity_ratio: ratio,
                });
            }
        }
    }

    discovered.sort_by(|a, b| {
        b.superadditivity_ratio
            .partial_cmp(&a.superadditivity_ratio)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.piece_a.cmp(&b.piece_a))
            .then_with(|| a.piece_b.cmp(&b.piece_b))
    });

    (discovered, pieces, evals)
}

/// Atomically apply both pieces of a [`SynergyPair`] to `candidate` so BCD can
/// escape 2-piece synergy cliffs in a single mutation.
pub fn atomic_pair_mutation(
    ir: &GameIr,
    candidate: &mut CandidateBuild,
    pair: &SynergyPair,
    pieces: &[SynergyPiece],
    max_uniques: usize,
) -> bool {
    let Some(piece_a) = pieces.iter().find(|p| p.name == pair.piece_a) else {
        return false;
    };
    let Some(piece_b) = pieces.iter().find(|p| p.name == pair.piece_b) else {
        return false;
    };
    if !pieces_compatible(piece_a, piece_b) {
        return false;
    }

    let unique_pieces_needed = usize::from(piece_a.kind == SynergyPieceKind::UniqueItem)
        + usize::from(piece_b.kind == SynergyPieceKind::UniqueItem);
    if unique_pieces_needed > max_uniques {
        return false;
    }

    // Evict older uniques if needed so total unique count respects `StageBudget::max_uniques`.
    if unique_pieces_needed > 0 {
        while count_equipped_uniques(&candidate.calc_input.items) + unique_pieces_needed
            > max_uniques
        {
            if !evict_one_unique(&mut candidate.calc_input.items, &mut candidate.unique_names) {
                break;
            }
        }
    }

    apply_synergy_piece(ir, candidate, piece_a);
    apply_synergy_piece(ir, candidate, piece_b);
    true
}

fn count_equipped_uniques(equipment: &EquipmentSet) -> usize {
    equipment.iter().filter(|(_, item)| item.is_unique).count()
}

fn evict_one_unique(equipment: &mut EquipmentSet, unique_names: &mut Vec<String>) -> bool {
    const EVICT_ORDER: [ItemSlot; 8] = [
        ItemSlot::Belt,
        ItemSlot::Ring2,
        ItemSlot::Ring1,
        ItemSlot::Gloves,
        ItemSlot::Boots,
        ItemSlot::Helmet,
        ItemSlot::Amulet,
        ItemSlot::BodyArmour,
    ];
    for slot in EVICT_ORDER {
        if let Some(item) = equipment.get(slot)
            && item.is_unique
        {
            let removed = item.unique_name.clone();
            set_slot(equipment, slot, None);
            unique_names.retain(|name| !name.eq_ignore_ascii_case(&removed));
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use pob_calc::{
        ActiveSkillInput, ArmourBaseStats, CalcBuildInput, EquipmentSet, ParsedItem, QuestRewards,
        WeaponBaseStats,
    };
    use pob_ir::schema::{SkillIr, SkillLevelIr, StatSetIr};
    use pob_ir::stat_ids::baseline_stat_names;
    use pob_ir::{ClassInfo, GameIr, PassiveGraph};
    use pob_sim::{EarnedSources, SimConfig};

    use super::*;
    use crate::types::{NicheKey, ProgressionStage};

    fn test_ir() -> GameIr {
        let mut stat_names = vec!["Unknown".to_string()];
        stat_names.extend(baseline_stat_names().iter().map(|s| (*s).to_string()));
        let skill = SkillIr {
            id: "TempestFlurryPlayer".to_string(),
            gem_id: "Metadata/Items/Gems/SkillGemTempestFlurry".to_string(),
            name: "Tempest Flurry".to_string(),
            tags: vec!["Attack".to_string(), "Melee".to_string()],
            weapon_types: vec!["Quarterstaff".to_string()],
            stat_sets: vec![StatSetIr {
                label: "Tempest Flurry".to_string(),
                base_effectiveness: 1.0,
                crit_chance: 10.0,
                cast_time: 1.0,
                attack_speed_multiplier: 120.0,
                damage_effectiveness: 1.5,
                cooldown: 0.0,
                mana_cost: 8.0,
                spirit_cost: 0.0,
                cannot_be_evaded: false,
                can_cull: false,
                show_average: false,
                mod_offset: 0,
                mod_len: 0,
                levels: vec![SkillLevelIr {
                    level: 20,
                    req_level: 90,
                    damage_multiplier: 1.5,
                    mana_cost: 8.0,
                    crit_chance: 10.0,
                    mana_multiplier: 100.0,
                    flat_phys_min: 10.0,
                    flat_phys_max: 20.0,
                    flat_chaos_min: 0.0,
                    flat_chaos_max: 0.0,
                    flat_fire_min: 0.0,
                    flat_fire_max: 0.0,
                    flat_cold_min: 0.0,
                    flat_cold_max: 0.0,
                    flat_lightning_min: 0.0,
                    flat_lightning_max: 0.0,
                    mod_offset: 0,
                    mod_len: 0,
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        };

        GameIr {
            pob_version: "0_5".to_string(),
            stat_names,
            tag_strings: vec![
                "Effective".to_string(),
                "PlayerHasDarkness".to_string(),
                "Shroud".to_string(),
            ],
            mods: vec![],
            tags: vec![],
            passive_graph: PassiveGraph {
                nodes: vec![],
                adjacency: vec![],
                dense_index: vec![],
                classes: vec![ClassInfo {
                    class_id: 10,
                    name: "Monk".to_string(),
                    base_str: 15,
                    base_dex: 20,
                    base_int: 20,
                    start_node_id: 1,
                    ascendancies: vec![],
                }],
                attribute_pool: Default::default(),
                switch_options: vec![],
            },
            skills: vec![skill],
            bases: vec![],
            uniques: vec![],
            affixes: vec![],
            runes: vec![],
            patch_constants: Default::default(),
        }
    }

    fn baseline_cand() -> CandidateBuild {
        let mut weapon = ParsedItem::new("Steelpoint Quarterstaff");
        weapon.item_type = "Quarterstaff".to_string();
        weapon.base_weapon = Some(WeaponBaseStats {
            phys_min: 70.0,
            phys_max: 140.0,
            crit: 7.0,
            aps: 1.4,
            range: 13.0,
        });

        let mut body = ParsedItem::new("Body");
        body.item_type = "Body Armour".to_string();
        body.base_armour = Some(ArmourBaseStats {
            evasion: 400.0,
            energy_shield: 120.0,
            ..ArmourBaseStats::default()
        });
        body.global_mods = vec![
            cmod(StatId::FireResist, ModType::Base, 90.0),
            cmod(StatId::ColdResist, ModType::Base, 90.0),
            cmod(StatId::LightningResist, ModType::Base, 90.0),
            cmod(StatId::ChaosResist, ModType::Base, 30.0),
            cmod(StatId::Life, ModType::Base, 600.0),
        ];

        let mut input = CalcBuildInput::new(95, 10);
        input.quest_rewards = QuestRewards::campaign();
        input.main_skill = ActiveSkillInput::new("TempestFlurryPlayer", 20);
        input.items = EquipmentSet {
            weapon1: Some(weapon),
            body_armour: Some(body),
            ..EquipmentSet::default()
        };

        let niche = NicheKey {
            main_skill: "TempestFlurryPlayer".to_string(),
            class_id: 10,
            ascendancy_id: 0,
            offense: OffenseAxis::HitCrit,
            defense: DefenseAxis::EvasionEs,
        };
        CandidateBuild {
            id: "base".to_string(),
            stage: ProgressionStage::Late,
            niche,
            class_id: 10,
            ascendancy_id: 0,
            level: 95,
            main_skill_id: "TempestFlurryPlayer".to_string(),
            main_skill_name: "Tempest Flurry".to_string(),
            support_names: vec![],
            shared_nodes: vec![],
            weapon_set1_nodes: vec![],
            weapon_set2_nodes: vec![],
            ascendancy_nodes: vec![],
            auxiliary_skill_names: vec![],
            disconnected: Default::default(),
            highway_pool: Default::default(),
            jewel_radii: vec![],
            affix_picks: Vec::new(),
            unique_names: vec![],
            weapon_base: "Steelpoint Quarterstaff".to_string(),
            suffix_tax: Default::default(),
            earned_sources: EarnedSources::default(),
            calc_input: input,
        }
    }

    #[test]
    fn screener_discovers_superadditive_shadow_pairs_and_applies_atomically() {
        let ir = test_ir();
        let mut base = baseline_cand();
        let budget = StageBudget::for_stage(ProgressionStage::Late);
        let sim_cfg = SimConfig::default();

        let (pairs, pieces, evals) = screen_synergy_pairs(&ir, &base, &budget, &sim_cfg, 0.05);
        assert!(evals > 0);
        assert!(
            !pairs.is_empty(),
            "expected at least one superadditive Shadow pair"
        );
        assert!(pairs.iter().all(|p| p.superadditivity_ratio > 1.05));

        let applied = atomic_pair_mutation(&ir, &mut base, &pairs[0], &pieces, budget.max_uniques);
        assert!(applied);
    }
}
