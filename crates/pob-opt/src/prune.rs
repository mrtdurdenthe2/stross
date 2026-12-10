//! Dominance pruning for passive nodes, support gems, item affixes, and uniques.

use rustc_hash::{FxHashMap, FxHashSet};

use pob_ir::schema::{AffixIr, GameIr, SkillIr, UniqueItemIr};
use pob_ir::{CompiledMod, ModType, PassiveNode, PassiveNodeType, StatId, Tag};

use crate::types::{DefenseAxis, NicheKey, OffenseAxis, ProgressionStage, StageBudget};

/// Reduced search space produced by dominance pruning before Graph-SA / BCD.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PrunedSearchSpace {
    pub relevant_nodes: Vec<u32>,
    pub candidate_supports: Vec<String>,
    pub candidate_affix_indices: Vec<usize>,
    pub candidate_unique_indices: Vec<usize>,
    pub stripped_nodes: usize,
    pub stripped_supports: usize,
    pub stripped_affixes: usize,
}

/// Prune passives, supports, affixes, and uniques against `niche` and `budget`.
#[must_use]
pub fn prune_search_space(
    ir: &GameIr,
    niche: &NicheKey,
    budget: &StageBudget,
    max_supports: usize,
) -> PrunedSearchSpace {
    let (relevant_nodes, stripped_nodes) = prune_passives(ir, niche);
    let (candidate_supports, stripped_supports) = prune_supports(ir, niche, budget, max_supports);
    let (candidate_affix_indices, stripped_affixes) = prune_affixes(ir, niche, budget);
    let candidate_unique_indices = prune_uniques(ir, niche);

    PrunedSearchSpace {
        relevant_nodes,
        candidate_supports,
        candidate_affix_indices,
        candidate_unique_indices,
        stripped_nodes,
        stripped_supports,
        stripped_affixes,
    }
}

/// Score a passive node for relevance to `niche`. Positive values indicate
/// marginal utility for the build's offensive or defensive axes.
#[must_use]
pub(crate) fn score_passive_node(ir: &GameIr, node: &PassiveNode, niche: &NicheKey) -> f64 {
    if let Some(asc_id) = node.ascendancy_id
        && niche.ascendancy_id != 0
        && u32::from(asc_id) != niche.ascendancy_id
    {
        return 0.0;
    }

    let mods = slice_mods(ir, node.mod_offset, node.mod_len);
    if has_fatal_downside(ir, mods, niche) {
        return 0.0;
    }

    let mut score = score_mod_slice(ir, mods, niche);
    let name_lower = node.name.to_ascii_lowercase();
    score += score_keywords(&name_lower, niche) * 0.5;

    if node.node_type == PassiveNodeType::JewelSocket {
        score = score.max(25.0);
    } else if node.is_attribute_node {
        score = score.max(6.0);
    } else if matches!(
        node.node_type,
        PassiveNodeType::ClassStart | PassiveNodeType::AscendancyStart
    ) {
        score = score.max(1.0);
    }

    if node.node_type == PassiveNodeType::Notable && score > 0.0 {
        score *= 1.35;
    } else if node.node_type == PassiveNodeType::Keystone && score > 0.0 {
        score *= 1.6;
    }

    score.max(0.0)
}

pub(crate) fn prune_passives(ir: &GameIr, niche: &NicheKey) -> (Vec<u32>, usize) {
    let mut relevant_nodes = Vec::with_capacity(ir.passive_graph.nodes.len());
    for node in &ir.passive_graph.nodes {
        let wrong_ascendancy = node
            .ascendancy_id
            .is_some_and(|asc| niche.ascendancy_id != 0 && u32::from(asc) != niche.ascendancy_id);
        if wrong_ascendancy {
            continue;
        }

        let always_keep = matches!(
            node.node_type,
            PassiveNodeType::ClassStart | PassiveNodeType::JewelSocket
        ) || node.is_attribute_node
            || (node.node_type == PassiveNodeType::AscendancyStart
                && node
                    .ascendancy_id
                    .is_some_and(|asc| u32::from(asc) == niche.ascendancy_id));

        if always_keep || score_passive_node(ir, node, niche) > 0.0 {
            relevant_nodes.push(node.id);
        }
    }

    let stripped = ir
        .passive_graph
        .nodes
        .len()
        .saturating_sub(relevant_nodes.len());
    (relevant_nodes, stripped)
}

pub(crate) fn prune_supports(
    ir: &GameIr,
    niche: &NicheKey,
    budget: &StageBudget,
    max_supports: usize,
) -> (Vec<String>, usize) {
    let total_supports = ir.skills.iter().filter(|skill| skill.is_support).count();
    let main_skill = ir.skills.iter().find(|skill| {
        !skill.is_support
            && (skill.id.eq_ignore_ascii_case(&niche.main_skill)
                || skill.name.eq_ignore_ascii_case(&niche.main_skill)
                || skill.gem_id.eq_ignore_ascii_case(&niche.main_skill))
    });

    let max_tier = stage_max_support_tier(budget.stage);
    let allow_lineage = budget.stage != ProgressionStage::Early;

    let has_gem_ids = ir
        .skills
        .iter()
        .any(|s| s.is_support && !s.gem_id.is_empty() && !s.variant_id.is_empty());

    let mut scored: Vec<(f64, bool, String, &[String])> = Vec::new();
    for skill in &ir.skills {
        if !skill.is_support || skill.hidden {
            continue;
        }
        if has_gem_ids && (skill.gem_id.is_empty() || skill.variant_id.is_empty()) {
            continue;
        }
        if skill.support_tier > max_tier {
            continue;
        }
        if skill.is_lineage && !allow_lineage {
            continue;
        }
        if !support_meets_stage_level(skill, budget.stage.level()) {
            continue;
        }
        if !support_compatible_with_niche(ir, skill, main_skill, niche) {
            continue;
        }

        let score = score_support(ir, skill, niche);
        if score > 0.0 {
            let id = if skill.id.is_empty() {
                skill.name.clone()
            } else {
                skill.id.clone()
            };
            scored.push((score, skill.is_lineage, id, &skill.gem_families));
        }
    }

    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.2.cmp(&b.2))
    });

    // At most 1 Lineage support and at most 1 gem per gemFamily can be socketed
    // in a link, so deduplicate by gem_family (keeping the highest-scoring tier)
    // and cap Lineage supports so normal supports are never crowded out.
    let lineage_cap = (max_supports / 4).max(1);
    let mut lineage_kept = 0_usize;
    let mut seen_families: FxHashSet<&str> = FxHashSet::default();
    let mut candidate_supports = Vec::with_capacity(max_supports.min(scored.len()));
    for (_, is_lineage, id, families) in scored {
        if candidate_supports.len() >= max_supports {
            break;
        }
        if is_lineage && lineage_kept >= lineage_cap {
            continue;
        }
        if !families.is_empty() && families.iter().any(|f| seen_families.contains(f.as_str())) {
            continue;
        }
        if is_lineage {
            lineage_kept += 1;
        }
        for fam in families {
            seen_families.insert(fam.as_str());
        }
        candidate_supports.push(id);
    }

    let stripped = total_supports.saturating_sub(candidate_supports.len());
    (candidate_supports, stripped)
}

fn stage_max_support_tier(stage: ProgressionStage) -> u16 {
    match stage {
        ProgressionStage::Early => 2,
        ProgressionStage::Mid | ProgressionStage::Late => pob_calc::legality::MAX_SUPPORT_TIER,
    }
}

fn support_meets_stage_level(skill: &SkillIr, stage_level: u32) -> bool {
    let Some(stat_set) = skill.stat_sets.first() else {
        return true;
    };
    if stat_set.levels.is_empty() {
        return true;
    }
    stat_set
        .levels
        .iter()
        .any(|lvl| u32::from(lvl.req_level) <= stage_level)
}

fn support_compatible_with_niche(
    ir: &GameIr,
    skill: &SkillIr,
    main_skill: Option<&SkillIr>,
    niche: &NicheKey,
) -> bool {
    let tags_lower: Vec<String> = skill.tags.iter().map(|t| t.to_ascii_lowercase()).collect();
    let has_tag = |needle: &str| tags_lower.iter().any(|t| t.contains(needle));

    // Reject dedicated minion/totem/warcry supports unless the main skill shares that tag.
    let main_tags: Vec<String> = main_skill
        .map(|m| m.tags.iter().map(|t| t.to_ascii_lowercase()).collect())
        .unwrap_or_default();
    let main_has = |needle: &str| main_tags.iter().any(|t| t.contains(needle));

    for exclusive in ["minion", "totem", "warcry"] {
        if has_tag(exclusive) && !main_has(exclusive) {
            return false;
        }
    }

    if let Some(main) = main_skill {
        if !skill.can_support(main) {
            return false;
        }
        let main_attack = main_has("attack");
        let main_spell = main_has("spell");
        if main_attack && !main_spell && has_tag("spell") && !has_tag("attack") {
            return false;
        }
        if main_spell && !main_attack && has_tag("attack") && !has_tag("spell") {
            return false;
        }
    } else if niche.offense == OffenseAxis::HitCrit && has_tag("spell") && !has_tag("attack") {
        return false;
    }

    if niche.offense != OffenseAxis::Trap && has_tag("trap") && !main_has("trap") {
        return false;
    }

    // Check compiled mods for fatal anti-niche flags.
    if has_fatal_downside(ir, slice_mods(ir, skill.mod_offset, skill.mod_len), niche) {
        return false;
    }
    if let Some(stat_set) = skill.stat_sets.first() {
        if has_fatal_downside(
            ir,
            slice_mods(ir, stat_set.mod_offset, stat_set.mod_len),
            niche,
        ) {
            return false;
        }
        if let Some(lvl) = stat_set.levels.last()
            && has_fatal_downside(ir, slice_mods(ir, lvl.mod_offset, lvl.mod_len), niche)
        {
            return false;
        }
    }

    true
}

fn score_support(ir: &GameIr, skill: &SkillIr, niche: &NicheKey) -> f64 {
    let mut mod_score =
        score_support_mods(ir, slice_mods(ir, skill.mod_offset, skill.mod_len), niche);
    if let Some(stat_set) = skill.stat_sets.first() {
        mod_score += score_support_mods(
            ir,
            slice_mods(ir, stat_set.mod_offset, stat_set.mod_len),
            niche,
        );
        if let Some(level) = stat_set.levels.last() {
            mod_score +=
                score_support_mods(ir, slice_mods(ir, level.mod_offset, level.mod_len), niche);
        }
    }

    if mod_score <= 0.0 {
        return 0.0;
    }

    let name_lower = skill.name.to_ascii_lowercase();
    let mut score = mod_score + score_keywords(&name_lower, niche) * 0.25;
    for tag in &skill.tags {
        score += score_keywords(&tag.to_ascii_lowercase(), niche) * 0.15;
    }

    score += f64::from(skill.support_tier) * 0.8;
    if skill.is_lineage {
        score += 3.0;
    }
    score.max(0.0)
}

fn support_condition_multiplier(ir: &GameIr, compiled: &CompiledMod) -> (f64, bool) {
    let tags = compiled.tags(&ir.tags);
    let mut mult = 1.0_f64;
    let mut is_conditional = false;

    for tag in tags {
        match *tag {
            Tag::Condition { var_id, .. } | Tag::ActorCondition { var_id, .. } => {
                is_conditional = true;
                let var = ir
                    .tag_strings
                    .get(var_id as usize)
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_default();
                let factor = if var.contains("fulllife") {
                    0.12
                } else if var.contains("lowlife") {
                    0.35
                } else if var.contains("perfecttiming") {
                    0.25
                } else {
                    0.50
                };
                mult = mult.min(factor);
            }
            Tag::ConditionAny { .. } => {
                is_conditional = true;
                mult = mult.min(0.50);
            }
            Tag::MultiplierThreshold { .. } | Tag::StatThreshold { .. } => {
                is_conditional = true;
                mult = mult.min(0.60);
            }
            Tag::DistanceRamp { mults, len, .. } => {
                is_conditional = true;
                let close_mult = if len > 0 {
                    f64::from(mults[0]).clamp(0.4, 1.0)
                } else {
                    0.85
                };
                mult = mult.min(0.85 * close_mult);
            }
            Tag::Unsupported { .. } => {
                is_conditional = true;
                mult = mult.min(0.40);
            }
            _ => {}
        }
    }

    (mult, is_conditional)
}

fn is_damage_gain_as_stat(stat_lower: &str) -> bool {
    (stat_lower.contains("damagegainas") || stat_lower.contains("gainas"))
        && !stat_lower.contains("armour")
        && !stat_lower.contains("evasion")
        && !stat_lower.contains("life")
        && !stat_lower.contains("energyshield")
        && !stat_lower.contains("ward")
        && !stat_lower.contains("deflect")
}

fn is_broad_damage_or_speed_stat(stat_id: StatId, stat_lower: &str) -> bool {
    matches!(
        stat_id,
        StatId::Damage
            | StatId::AttackDamage
            | StatId::SpellDamage
            | StatId::Speed
            | StatId::AttackSpeed
            | StatId::CastSpeed
    ) || matches!(
        stat_lower,
        "damage" | "attackdamage" | "spelldamage" | "speed" | "attackspeed" | "castspeed"
    )
}

fn score_support_mods(ir: &GameIr, mods: &[CompiledMod], niche: &NicheKey) -> f64 {
    let mut total = 0.0_f64;

    for compiled in mods {
        let stat_id = compiled.stat_id();
        let stat_name = ir.stat_name(compiled.stat);
        let stat_lower = stat_name.to_ascii_lowercase();

        // Heavy penalties for severe usability restrictions or self-debuffs.
        if stat_lower.contains("skill_unusable") {
            total -= 10_000.0;
            continue;
        }
        if stat_lower.contains("daze_self")
            || stat_lower.contains("stun_self")
            || matches!(stat_id, StatId::NeverCrit | StatId::ConditionNeverCrit)
            || stat_lower == "cannotcrit"
        {
            total -= 25.0;
            continue;
        }
        if stat_lower.contains("dealno") || stat_lower.contains("deal_no_") {
            // Restricting other elements (e.g., Brutality III) is a moderate
            // tradeoff penalty rather than fatal for physical builds.
            total -= 6.0;
            continue;
        }

        let (cond_mult, is_conditional) = support_condition_multiplier(ir, compiled);
        let unconditional_bonus = if is_conditional { 1.0 } else { 1.25 };
        let weight = stat_relevance_weight(stat_id, &stat_lower, niche);

        if compiled.mod_type == ModType::Flag {
            if stat_id == StatId::DamageSeal {
                // Seal damage is synthesized by the calculator from its timing,
                // so there is no ordinary MORE damage mod to rank here.
                total += 80.0;
            }
            if stat_lower.contains("fork")
                || stat_lower.contains("chain")
                || stat_lower.contains("split")
                || stat_id == StatId::CannotBeEvaded
                || weight > 0.0
            {
                let eff_w = weight.max(2.5);
                total += eff_w * 3.2 * cond_mult * unconditional_bonus;
            }
            continue;
        }

        let val = f64::from(compiled.value);
        if matches!(stat_id, StatId::Cost | StatId::ManaCost) && val < 0.0 {
            total += -val;
            continue;
        }
        if matches!(stat_id, StatId::CostEfficiency | StatId::ManaCostEfficiency) && val > 0.0 {
            total += val * 0.5;
            continue;
        }
        if val > 0.0 {
            if weight <= 0.0 {
                continue;
            }
            // Differentiate pure crit-chance vs direct damage / crit-multi / speed.
            let is_crit_chance_only = stat_id == StatId::CritChance
                || (stat_lower.contains("critchance") && !stat_lower.contains("multi"));
            let eff_weight = if is_crit_chance_only {
                weight * 0.55
            } else {
                weight
            };

            let scaled = if compiled.mod_type == ModType::More {
                (val / 10.0) * 3.2 * cond_mult * unconditional_bonus
            } else if compiled.mod_type == ModType::Base && is_damage_gain_as_stat(&stat_lower) {
                (val / 10.0) * 3.0 * cond_mult * unconditional_bonus
            } else {
                (val / 15.0).clamp(0.4, 5.5) * cond_mult
            };
            total += eff_weight * scaled;
        } else if val < 0.0 {
            let abs_val = -val;
            if stat_id == StatId::AreaOfEffect || stat_lower == "areaofeffect" {
                total -= 0.4;
                continue;
            }
            if compiled.mod_type == ModType::More {
                if is_broad_damage_or_speed_stat(stat_id, &stat_lower) {
                    let eff_w = weight.max(2.5);
                    total -= eff_w * (abs_val / 10.0) * 3.6;
                } else if matches!(
                    stat_id,
                    StatId::FireDamage
                        | StatId::ColdDamage
                        | StatId::LightningDamage
                        | StatId::PhysicalDamage
                        | StatId::ChaosDamage
                ) {
                    // Single-element less penalties (e.g., Attunements/Infusions)
                    // have minor impact when the build focuses another element.
                    total -= (abs_val / 10.0) * 0.6;
                } else if weight > 0.0 {
                    total -= weight * (abs_val / 10.0) * 2.0;
                }
            } else if weight > 0.0 {
                total -= weight * (abs_val / 15.0).clamp(0.4, 5.0);
            }
        }
    }

    total
}

type SigModKey = (u16, u8, u64, u64, u16);

#[derive(Clone, PartialEq, Eq, Hash)]
struct AffixSignature {
    mods: Vec<SigModKey>,
}

struct AffixEntry {
    idx: usize,
    sig: AffixSignature,
    vals: Vec<f32>,
}

type AffixGroupMap<'a> = FxHashMap<(&'a str, &'a str, String), Vec<AffixEntry>>;

/// The three highest-level stage-legal tiers in each affix family. First-match
/// spawn restrictions are part of the family so slot-specific tiers remain.
pub(crate) fn stage_affix_tiers(ir: &GameIr, max_ilvl: u32) -> FxHashSet<usize> {
    type Family<'a> = (&'a str, &'a str, Vec<(&'a str, bool)>, Vec<(&'a str, bool)>);
    let mut groups: FxHashMap<Family<'_>, Vec<usize>> = FxHashMap::default();
    let mut tiers = FxHashSet::default();
    for (index, affix) in ir.affixes.iter().enumerate() {
        if u32::from(affix.level) > max_ilvl
            || !matches!(affix.affix_type.as_str(), "Prefix" | "Suffix")
            || affix.spawn_weights.is_empty()
        {
            continue;
        }
        if affix.group.is_empty() {
            tiers.insert(index);
            continue;
        }
        fn weight_pattern(weights: &[(String, f64)]) -> Vec<(&str, bool)> {
            weights
                .iter()
                .map(|(key, weight)| (key.as_str(), *weight > 0.0))
                .collect()
        }
        groups
            .entry((
                affix.affix_type.as_str(),
                affix.group.as_str(),
                weight_pattern(&affix.spawn_weights),
                weight_pattern(&affix.spawn_multipliers),
            ))
            .or_default()
            .push(index);
    }
    for group in groups.values_mut() {
        group.sort_unstable_by_key(|&index| (std::cmp::Reverse(ir.affixes[index].level), index));
        tiers.extend(group.iter().take(3).copied());
    }
    tiers
}

fn affix_signature(ir: &GameIr, affix: &AffixIr) -> Option<(AffixSignature, Vec<f32>)> {
    let mods = slice_mods(ir, affix.mod_offset, affix.mod_len);
    if mods.is_empty() {
        return None;
    }
    let mut pairs: Vec<(SigModKey, f32)> = mods
        .iter()
        .map(|m| {
            (
                (
                    m.stat,
                    m.mod_type as u8,
                    m.flags,
                    m.keyword_flags,
                    m.tag_len,
                ),
                m.value,
            )
        })
        .collect();
    pairs.sort_by_key(|(key, _)| *key);
    let (sig_mods, values): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
    Some((AffixSignature { mods: sig_mods }, values))
}

pub(crate) fn prune_affixes(
    ir: &GameIr,
    niche: &NicheKey,
    budget: &StageBudget,
) -> (Vec<usize>, usize) {
    let mut eligible: Vec<usize> = Vec::new();
    let mut grouped: AffixGroupMap<'_> = FxHashMap::default();
    let mut ungrouped: Vec<usize> = Vec::new();
    let top_tiers = stage_affix_tiers(ir, budget.max_affix_ilvl);
    // Anti-pruning: relevance is archetype-generic at this layer, so a
    // zero score here must not silently discard a renderable affix family
    // (it may be build-defining for a concrete skill). Zero-score but
    // renderable affixes are admitted to the pool; the slot scorer (which
    // knows the concrete skill/slot) decides reachability, and dominance
    // pruning still collapses tiers within a group.
    for (idx, affix) in ir.affixes.iter().enumerate() {
        if u32::from(affix.level) > budget.max_affix_ilvl {
            continue;
        }
        let mods = slice_mods(ir, affix.mod_offset, affix.mod_len);
        if has_fatal_downside(ir, mods, niche) {
            continue;
        }
        if score_affix_relevance(ir, mods, niche) <= 0.0
            && !crate::affix_pool::affix_renderable(ir, idx)
        {
            continue;
        }

        if affix.group.is_empty() {
            ungrouped.push(idx);
        } else if let Some((sig, vals)) = affix_signature(ir, affix) {
            // Dominance must stay weight-key aware: a high-level tier legal
            // on one slot family (e.g. belt-only) must not prune the general
            // tier other slots still need.
            let mut keys = affix.weight_keys.clone();
            keys.sort_unstable();
            keys.dedup();
            grouped
                .entry((
                    affix.affix_type.as_str(),
                    affix.group.as_str(),
                    keys.join(","),
                ))
                .or_default()
                .push(AffixEntry { idx, sig, vals });
        } else {
            ungrouped.push(idx);
        }
    }

    eligible.extend(ungrouped);

    for entries in grouped.values() {
        for (i, entry_a) in entries.iter().enumerate() {
            let level_a = ir.affixes[entry_a.idx].level;
            let dominated = entries.iter().enumerate().any(|(j, entry_b)| {
                if i == j || entry_a.sig != entry_b.sig {
                    return false;
                }
                let all_ge = entry_b
                    .vals
                    .iter()
                    .zip(entry_a.vals.iter())
                    .all(|(b, a)| *b >= *a);
                if !all_ge {
                    return false;
                }
                let any_gt = entry_b
                    .vals
                    .iter()
                    .zip(entry_a.vals.iter())
                    .any(|(b, a)| *b > *a);
                let level_b = ir.affixes[entry_b.idx].level;
                any_gt || (level_b, entry_b.idx) < (level_a, entry_a.idx)
            });
            if !dominated || top_tiers.contains(&entry_a.idx) {
                eligible.push(entry_a.idx);
            }
        }
    }

    eligible.sort_unstable();
    let stripped = ir.affixes.len().saturating_sub(eligible.len());
    (eligible, stripped)
}

pub(crate) fn prune_uniques(ir: &GameIr, niche: &NicheKey) -> Vec<usize> {
    let mut scored: Vec<(f64, usize)> = ir
        .uniques
        .iter()
        .enumerate()
        .filter_map(|(idx, unique)| {
            let score = score_unique(ir, unique, niche);
            (score > 0.0).then_some((score, idx))
        })
        .collect();

    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    scored.into_iter().map(|(_, idx)| idx).collect()
}

fn score_unique(ir: &GameIr, unique: &UniqueItemIr, niche: &NicheKey) -> f64 {
    let mods = slice_mods(ir, unique.mod_offset, unique.mod_len);
    if has_fatal_downside(ir, mods, niche) {
        return 0.0;
    }
    let mut score = score_mod_slice(ir, mods, niche);
    score += score_keywords(&unique.name.to_ascii_lowercase(), niche) * 0.5;
    score.max(0.0)
}

pub(crate) fn score_affix_relevance(ir: &GameIr, mods: &[CompiledMod], niche: &NicheKey) -> f64 {
    let mut score = score_mod_slice(ir, mods, niche);
    for compiled in mods {
        let stat = ir.stat_name(compiled.stat);
        // Universal core affix utility (resists, attributes, spirit, movement speed, mana).
        if matches!(
            stat,
            "FireResist"
                | "ColdResist"
                | "LightningResist"
                | "ChaosResist"
                | "ElementalResist"
                | "Str"
                | "Dex"
                | "Int"
                | "Strength"
                | "Dexterity"
                | "Intelligence"
                | "AllAttributes"
                | "Spirit"
                | "MovementSpeed"
                | "Mana"
                | "ManaRegen"
        ) && compiled.value > 0.0
        {
            score += 4.0;
        }
    }
    score
}

fn slice_mods(ir: &GameIr, offset: u32, len: u16) -> &[CompiledMod] {
    let start = offset as usize;
    let end = start.saturating_add(len as usize);
    ir.mods.get(start..end).unwrap_or(&[])
}

pub(crate) fn has_fatal_downside(ir: &GameIr, mods: &[CompiledMod], niche: &NicheKey) -> bool {
    for compiled in mods {
        let stat_id = compiled.stat_id();
        let stat_name = ir.stat_name(compiled.stat);
        match niche.offense {
            OffenseAxis::HitCrit
                if matches!(stat_id, StatId::NeverCrit | StatId::ConditionNeverCrit)
                    || stat_name == "CannotCrit" =>
            {
                return true;
            }
            OffenseAxis::Poison
                if matches!(stat_id, StatId::CannotPoison | StatId::DealNoChaos) =>
            {
                return true;
            }
            _ => {}
        }
        match niche.defense {
            DefenseAxis::Ci | DefenseAxis::EvasionEs if stat_id == StatId::CannotHaveES => {
                return true;
            }
            DefenseAxis::LifeEvasion | DefenseAxis::EvasionEs
                if stat_id == StatId::ChaosInoculation =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn score_mod_slice(ir: &GameIr, mods: &[CompiledMod], niche: &NicheKey) -> f64 {
    let mut total = 0.0;
    for compiled in mods {
        let stat_name = ir.stat_name(compiled.stat);
        let stat_lower = stat_name.to_ascii_lowercase();
        if let Some(family) = ["minion", "totem"]
            .into_iter()
            .find(|family| stat_lower.starts_with(family))
            && !ir.skills.iter().any(|skill| {
                skill.id == niche.main_skill
                    && skill
                        .tags
                        .iter()
                        .any(|tag| tag.eq_ignore_ascii_case(family))
            })
        {
            continue;
        }
        let magnitude = if compiled.mod_type == ModType::Flag {
            1.0
        } else {
            f64::from(compiled.value)
        };
        if magnitude <= 0.0 {
            continue;
        }

        let mut weight = stat_relevance_weight(compiled.stat_id(), &stat_lower, niche);
        if matches!(
            compiled.stat_id(),
            StatId::SpellDamage | StatId::ManaCostEfficiency
        ) && ir.skills.iter().any(|skill| {
            skill.id == niche.main_skill
                && skill
                    .tags
                    .iter()
                    .any(|tag| tag.eq_ignore_ascii_case("spell"))
        }) {
            weight += 3.0;
        }
        if weight > 0.0 {
            let scaled = match compiled.mod_type {
                ModType::More => (magnitude / 10.0).max(1.0) * 2.5,
                ModType::Base if is_damage_gain_as_stat(&stat_lower) => {
                    (magnitude / 10.0).max(1.0) * 2.4
                }
                ModType::Flag => 3.0,
                _ => (magnitude / 12.0).clamp(0.5, 6.0),
            };
            total += weight * scaled;
        }
    }
    total
}

pub(crate) fn stat_relevance_weight(stat_id: StatId, stat_lower: &str, niche: &NicheKey) -> f64 {
    let mut weight = 0.0_f64;
    // Gem-level bonuses scale the main skill multiplicatively for every
    // archetype; without weight here they score 0 and are pruned entirely.
    if stat_id == StatId::GemLevelBonus {
        weight += 4.0;
    }
    // Flask-consuming skills (Concoctions) must invest in flask-charge
    // generation to stay legal under the flask-sustain feasibility gate.
    if niche.main_skill.contains("Concoction") && stat_lower.contains("flaskcharge") {
        weight += 2.5;
    }
    let is_gain_as = is_damage_gain_as_stat(stat_lower);
    let is_offensive_damage =
        (stat_lower == "damage" || stat_lower.ends_with("damage") || is_gain_as)
            && !stat_lower.contains("minion")
            && !stat_lower.contains("totem")
            && !stat_lower.contains("taken")
            && !stat_lower.contains("thorns")
            && !stat_lower.contains("reflect");

    match niche.offense {
        OffenseAxis::HitCrit => {
            if (is_offensive_damage && !stat_lower.contains("spell"))
                || stat_lower.contains("crit")
                || stat_lower.contains("physical")
                || stat_lower.contains("attack")
                || stat_lower.contains("dagger")
                || stat_lower.contains("claw")
                || stat_lower.contains("bow")
                || stat_lower.contains("spear")
                || stat_lower.contains("quarterstaff")
                || stat_lower.contains("accuracy")
                || stat_lower == "speed"
                || stat_lower.contains("impale")
                || stat_lower.contains("penetration")
                || stat_lower.contains("exposure")
                || stat_lower.contains("ignoreenemymonsterphysical")
                || stat_lower.contains("ignoreenemyphysical")
                || stat_lower.contains("ignoreenemyarmour")
                || stat_lower.contains("fork")
                || stat_lower.contains("chain")
                || stat_lower.contains("split")
                || stat_lower.contains("double")
                // Build-defining families for swept archetypes outside the
                // HitCrit flavour text (minion/totem/curse/brand skills are
                // swept under HitCrit niches): without weight here these
                // affixes score 0 for every niche and are pruned entirely.
                // Slot scoring penalises tag mismatches for concrete skills.
                || stat_lower.contains("minion")
                || stat_lower.contains("totem")
                || stat_lower.contains("curse")
                || stat_lower.contains("brand")
                || stat_lower.contains("duration")
                || stat_lower.contains("projectile")
                || stat_lower.contains("area")
            {
                weight += 2.5;
            }
        }
        OffenseAxis::Poison => {
            if (is_offensive_damage && !stat_lower.contains("spell"))
                || stat_lower.contains("poison")
                || stat_lower.contains("chaos")
                || stat_lower.contains("ailment")
                || stat_lower.contains("damageovertime")
                || stat_lower.contains("dot")
                || stat_lower.contains("wither")
                || stat_lower.contains("physical")
                || stat_lower.contains("crit")
                || stat_lower.contains("duration")
                || stat_lower.contains("magnitude")
                || stat_lower.contains("attackspeed")
                || stat_lower == "speed"
            {
                weight += 2.5;
            }
        }
        OffenseAxis::Trap => {
            if is_offensive_damage
                || stat_lower.contains("trap")
                || stat_lower.contains("area")
                || stat_lower.contains("physical")
                || stat_lower.contains("chaos")
                || stat_lower.contains("crit")
                || stat_lower.contains("cooldown")
                || stat_lower.contains("detonation")
                || stat_lower.contains("duration")
                || stat_lower == "speed"
                || stat_lower.contains("hazard")
            {
                weight += 2.5;
            }
        }
    }

    match niche.defense {
        DefenseAxis::EvasionEs => {
            if stat_lower.contains("evasion")
                || stat_lower.contains("energyshield")
                || stat_lower.contains("deflect")
                || stat_lower.contains("resist")
                || matches!(
                    stat_id,
                    StatId::Str | StatId::Dex | StatId::Int | StatId::Spirit
                )
                || stat_lower.contains("attribute")
                || stat_lower.contains("recharge")
                || stat_lower.contains("recoup")
            {
                weight += 2.0;
            }
        }
        DefenseAxis::LifeEvasion => {
            if (stat_lower.contains("life")
                && !stat_lower.contains("minion")
                && !stat_lower.contains("totem"))
                || stat_lower.contains("evasion")
                || stat_lower.contains("deflect")
                || stat_lower.contains("resist")
                || matches!(
                    stat_id,
                    StatId::Str | StatId::Dex | StatId::Int | StatId::Spirit
                )
                || stat_lower.contains("leech")
                || stat_lower.contains("recoup")
                || stat_lower.contains("flask")
            {
                weight += 2.0;
            }
        }
        DefenseAxis::Ci => {
            if stat_lower.contains("energyshield")
                || stat_id == StatId::ChaosInoculation
                || stat_id == StatId::Int
                || stat_lower.contains("intelligence")
                || (stat_lower.contains("resist") && !stat_lower.contains("chaos"))
                || stat_lower.contains("recharge")
                || stat_lower.contains("spirit")
            {
                weight += 2.2;
            }
            if stat_lower.contains("life") && !stat_lower.contains("energyshield") {
                return 0.0;
            }
        }
    }

    if matches!(
        stat_id,
        StatId::MovementSpeed | StatId::Mana | StatId::ManaRegen | StatId::ManaCostEfficiency
    ) {
        weight += 0.8;
    }

    // Universal utility families (avoidance, stun, flask investment) that
    // every archetype can use; zero weight here prunes them for all niches.
    if stat_lower.contains("avoid")
        || stat_lower.contains("stunthreshold")
        || stat_lower.contains("flask")
    {
        weight += 1.0;
    }

    weight
}

fn score_keywords(text: &str, niche: &NicheKey) -> f64 {
    let mut score = 0.0;
    let offense_terms: &[&str] = match niche.offense {
        OffenseAxis::HitCrit => &[
            "phys", "crit", "attack", "dagger", "claw", "bow", "spear", "accuracy", "speed",
            "impale",
        ],
        OffenseAxis::Poison => &[
            "chaos", "poison", "ailment", "dot", "phys", "crit", "wither",
        ],
        OffenseAxis::Trap => &[
            "trap", "area", "phys", "chaos", "crit", "cooldown", "detonat",
        ],
    };
    for term in offense_terms {
        if text.contains(term) {
            score += 2.0;
        }
    }

    let defense_terms: &[&str] = match niche.defense {
        DefenseAxis::EvasionEs => &["evasion", "energy shield", "deflect", "resist", "attribute"],
        DefenseAxis::LifeEvasion => &["life", "evasion", "deflect", "resist"],
        DefenseAxis::Ci => &[
            "energy shield",
            "intelligence",
            "chaos inoculation",
            "resist",
        ],
    };
    for term in defense_terms {
        if text.contains(term) {
            score += 1.5;
        }
    }
    score
}

#[cfg(test)]
mod tests {
    use super::*;
    use pob_ir::graph::{ClassInfo, PassiveGraph};
    use pob_ir::schema::{AffixIr, SkillLevelIr, StatSetIr};
    use pob_ir::stat_ids::baseline_stat_names;

    fn test_ir() -> GameIr {
        let mut stat_names = vec!["Unknown".to_string()];
        stat_names.extend(baseline_stat_names().iter().map(|s| (*s).to_string()));

        let mut mods = Vec::new();
        let mut push_mod = |stat: StatId, mod_type: ModType, value: f32| -> (u32, u16) {
            let offset = mods.len() as u32;
            mods.push(CompiledMod {
                stat: stat.as_u16(),
                mod_type,
                value,
                flags: 0,
                keyword_flags: 0,
                tag_offset: 0,
                tag_len: 0,
            });
            (offset, 1)
        };

        let (m_crit_off, m_crit_len) = push_mod(StatId::CritChance, ModType::Inc, 30.0);
        let (m_minion_off, m_minion_len) = push_mod(StatId::MinionLife, ModType::Inc, 25.0);
        let (m_es_off, m_es_len) = push_mod(StatId::EnergyShield, ModType::Inc, 20.0);
        let (m_ci_off, m_ci_len) = push_mod(StatId::ChaosInoculation, ModType::Flag, 1.0);
        let (m_life_off, m_life_len) = push_mod(StatId::Life, ModType::Inc, 15.0);

        let (s_good_off, s_good_len) = push_mod(StatId::CritMultiplier, ModType::More, 25.0);
        let (s_bad_off, s_bad_len) = push_mod(StatId::MinionDamage, ModType::More, 30.0);
        let (s_lineage_off, s_lineage_len) = push_mod(StatId::PhysicalDamage, ModType::More, 35.0);

        let (a_t1_off, a_t1_len) = push_mod(StatId::FireResist, ModType::Base, 45.0);
        let (a_t2_off, a_t2_len) = push_mod(StatId::FireResist, ModType::Base, 30.0);
        let (a_high_off, a_high_len) = push_mod(StatId::FireResist, ModType::Base, 50.0);
        let (a_minion_off, a_minion_len) = push_mod(StatId::MinionLife, ModType::Base, 40.0);

        let (u_good_off, u_good_len) = push_mod(StatId::CritChance, ModType::Inc, 80.0);
        let (u_bad_off, u_bad_len) = push_mod(StatId::NeverCrit, ModType::Flag, 1.0);

        let nodes = vec![
            PassiveNode {
                id: 1,
                name: "Shadow Start".to_string(),
                node_type: PassiveNodeType::ClassStart,
                ascendancy_id: None,
                is_attribute_node: false,
                mod_offset: 0,
                mod_len: 0,
                adj_offset: 0,
                adj_len: 0,
                x: 0.0,
                y: 0.0,
            },
            PassiveNode {
                id: 2,
                name: "Highway Dex".to_string(),
                node_type: PassiveNodeType::Small,
                ascendancy_id: None,
                is_attribute_node: true,
                mod_offset: 0,
                mod_len: 0,
                adj_offset: 0,
                adj_len: 0,
                x: 10.0,
                y: 0.0,
            },
            PassiveNode {
                id: 3,
                name: "Jewel Socket".to_string(),
                node_type: PassiveNodeType::JewelSocket,
                ascendancy_id: None,
                is_attribute_node: false,
                mod_offset: 0,
                mod_len: 0,
                adj_offset: 0,
                adj_len: 0,
                x: 20.0,
                y: 0.0,
            },
            PassiveNode {
                id: 4,
                name: "Lethal Precision".to_string(),
                node_type: PassiveNodeType::Notable,
                ascendancy_id: None,
                is_attribute_node: false,
                mod_offset: m_crit_off,
                mod_len: m_crit_len,
                adj_offset: 0,
                adj_len: 0,
                x: 30.0,
                y: 0.0,
            },
            PassiveNode {
                id: 5,
                name: "Minion Mastery".to_string(),
                node_type: PassiveNodeType::Notable,
                ascendancy_id: None,
                is_attribute_node: false,
                mod_offset: m_minion_off,
                mod_len: m_minion_len,
                adj_offset: 0,
                adj_len: 0,
                x: 40.0,
                y: 0.0,
            },
            PassiveNode {
                id: 6,
                name: "Energy Barrier".to_string(),
                node_type: PassiveNodeType::Small,
                ascendancy_id: None,
                is_attribute_node: false,
                mod_offset: m_es_off,
                mod_len: m_es_len,
                adj_offset: 0,
                adj_len: 0,
                x: 50.0,
                y: 0.0,
            },
            PassiveNode {
                id: 7,
                name: "Chaos Inoculation".to_string(),
                node_type: PassiveNodeType::Keystone,
                ascendancy_id: None,
                is_attribute_node: false,
                mod_offset: m_ci_off,
                mod_len: m_ci_len,
                adj_offset: 0,
                adj_len: 0,
                x: 60.0,
                y: 0.0,
            },
            PassiveNode {
                id: 8,
                name: "Vitality".to_string(),
                node_type: PassiveNodeType::Small,
                ascendancy_id: None,
                is_attribute_node: false,
                mod_offset: m_life_off,
                mod_len: m_life_len,
                adj_offset: 0,
                adj_len: 0,
                x: 70.0,
                y: 0.0,
            },
        ];
        let dense_index = nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id, i as u32))
            .collect();

        let skills = vec![
            SkillIr {
                id: "IceStrikePlayer".to_string(),
                gem_id: "IceStrike".to_string(),
                variant_id: "IceStrike".to_string(),
                name: "Ice Strike".to_string(),
                tags: vec!["Attack".to_string(), "Melee".to_string()],
                weapon_types: vec!["Dagger".to_string()],
                ..Default::default()
            },
            SkillIr {
                id: "SupportCritDmg".to_string(),
                gem_id: "SupportCritDmg".to_string(),
                variant_id: "SupportCritDmg".to_string(),
                name: "Increased Critical Damage".to_string(),
                is_support: true,
                support_tier: 2,
                tags: vec!["Support".to_string(), "Attack".to_string()],
                mod_offset: s_good_off,
                mod_len: s_good_len,
                stat_sets: vec![StatSetIr {
                    label: "Default".to_string(),
                    base_effectiveness: 1.0,
                    crit_chance: 0.0,
                    cast_time: 0.0,
                    attack_speed_multiplier: 100.0,
                    damage_effectiveness: 100.0,
                    cooldown: 0.0,
                    mana_cost: 0.0,
                    spirit_cost: 0.0,
                    cannot_be_evaded: false,
                    can_cull: false,
                    show_average: false,
                    mod_offset: 0,
                    mod_len: 0,
                    levels: vec![SkillLevelIr {
                        level: 1,
                        req_level: 10,
                        damage_multiplier: 100.0,
                        mana_cost: 0.0,
                        crit_chance: 0.0,
                        mana_multiplier: 100.0,
                        flat_phys_min: 0.0,
                        flat_phys_max: 0.0,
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
            },
            SkillIr {
                id: "SupportMinionDmg".to_string(),
                gem_id: "SupportMinionDmg".to_string(),
                variant_id: "SupportMinionDmg".to_string(),
                name: "Minion Damage".to_string(),
                is_support: true,
                support_tier: 1,
                tags: vec!["Support".to_string(), "Minion".to_string()],
                mod_offset: s_bad_off,
                mod_len: s_bad_len,
                ..Default::default()
            },
            SkillIr {
                id: "SupportLineageBrutality".to_string(),
                gem_id: "SupportLineageBrutality".to_string(),
                variant_id: "SupportLineageBrutality".to_string(),
                name: "Lineage Brutality".to_string(),
                is_support: true,
                support_tier: 5,
                is_lineage: true,
                tags: vec!["Support".to_string(), "Attack".to_string()],
                mod_offset: s_lineage_off,
                mod_len: s_lineage_len,
                ..Default::default()
            },
        ];

        let affixes = vec![
            AffixIr {
                id: "FireResT1".to_string(),
                affix_type: "Suffix".to_string(),
                group: "FireResistance".to_string(),
                level: 75,
                weight_keys: Vec::new(),
                spawn_weights: Vec::new(),
                spawn_multipliers: Vec::new(),
                canonical_lines: Vec::new(),
                mod_offset: a_t1_off,
                mod_len: a_t1_len,
            },
            AffixIr {
                id: "FireResT2".to_string(),
                affix_type: "Suffix".to_string(),
                group: "FireResistance".to_string(),
                level: 40,
                weight_keys: Vec::new(),
                spawn_weights: Vec::new(),
                spawn_multipliers: Vec::new(),
                canonical_lines: Vec::new(),
                mod_offset: a_t2_off,
                mod_len: a_t2_len,
            },
            AffixIr {
                id: "FireResOverIlvl".to_string(),
                affix_type: "Suffix".to_string(),
                group: "FireResistance".to_string(),
                level: 85,
                weight_keys: Vec::new(),
                spawn_weights: Vec::new(),
                spawn_multipliers: Vec::new(),
                canonical_lines: Vec::new(),
                mod_offset: a_high_off,
                mod_len: a_high_len,
            },
            AffixIr {
                id: "MinionLifePrefix".to_string(),
                affix_type: "Prefix".to_string(),
                group: "MinionLife".to_string(),
                level: 20,
                weight_keys: Vec::new(),
                spawn_weights: Vec::new(),
                spawn_multipliers: Vec::new(),
                canonical_lines: Vec::new(),
                mod_offset: a_minion_off,
                mod_len: a_minion_len,
            },
        ];

        let uniques = vec![
            UniqueItemIr {
                name: "Crit Fang".to_string(),
                base_name: "Cinquedea".to_string(),
                item_type: "Dagger".to_string(),
                mod_offset: u_good_off,
                mod_len: u_good_len,
            },
            UniqueItemIr {
                name: "NoCrit Stick".to_string(),
                base_name: "Club".to_string(),
                item_type: "Mace".to_string(),
                mod_offset: u_bad_off,
                mod_len: u_bad_len,
            },
        ];

        GameIr {
            pob_version: "0_5".to_string(),
            stat_names,
            tag_strings: Vec::new(),
            mods,
            tags: Vec::new(),
            passive_graph: PassiveGraph {
                nodes,
                adjacency: Vec::new(),
                dense_index,
                classes: vec![ClassInfo {
                    class_id: 10,
                    name: "Shadow".to_string(),
                    base_str: 10,
                    base_dex: 20,
                    base_int: 15,
                    start_node_id: 1,
                    ascendancies: Vec::new(),
                }],
                attribute_pool: pob_ir::HighwayAttributePool::default(),
                switch_options: Vec::new(),
            },
            skills,
            bases: Vec::new(),
            uniques,
            affixes,
            runes: Vec::new(),
            mod_templates: vec![],
            granted_skills: vec![],
            ailment_thresholds: vec![],
            patch_constants: Default::default(),
        }
    }

    #[test]
    fn dominance_pruning_strips_irrelevant_nodes_supports_and_dominated_affixes() {
        let ir = test_ir();
        let niche = NicheKey {
            main_skill: "IceStrikePlayer".to_string(),
            class_id: 10,
            ascendancy_id: 0,
            offense: OffenseAxis::HitCrit,
            defense: DefenseAxis::EvasionEs,
        };
        let budget = StageBudget::for_stage(ProgressionStage::Mid);

        let pruned = prune_search_space(&ir, &niche, &budget, 24);

        // Node 5 (Minion Mastery) and Node 7 (Chaos Inoculation for non-CI) are stripped.
        assert!(pruned.relevant_nodes.contains(&1));
        assert!(pruned.relevant_nodes.contains(&2));
        assert!(pruned.relevant_nodes.contains(&3));
        assert!(pruned.relevant_nodes.contains(&4));
        assert!(pruned.relevant_nodes.contains(&6));
        assert!(!pruned.relevant_nodes.contains(&5));
        assert!(!pruned.relevant_nodes.contains(&7));
        assert!(pruned.stripped_nodes >= 2);

        // Minion Damage support stripped; CritDmg and Lineage Brutality kept in Mid.
        assert!(
            pruned
                .candidate_supports
                .contains(&"SupportCritDmg".to_string())
        );
        assert!(
            pruned
                .candidate_supports
                .contains(&"SupportLineageBrutality".to_string())
        );
        assert!(
            !pruned
                .candidate_supports
                .contains(&"SupportMinionDmg".to_string())
        );
        assert!(pruned.stripped_supports >= 1);

        // Early budget strips Lineage and high-tier supports.
        let early_budget = StageBudget::for_stage(ProgressionStage::Early);
        let early_pruned = prune_search_space(&ir, &niche, &early_budget, 24);
        assert!(
            !early_pruned
                .candidate_supports
                .contains(&"SupportLineageBrutality".to_string())
        );

        // Affixes: ilvl 85 > 78 stripped, FireResT2 strictly dominated by FireResT1,
        // and MinionLife stripped -> only FireResT1 (index 0) remains!
        assert_eq!(pruned.candidate_affix_indices, vec![0]);
        assert_eq!(pruned.stripped_affixes, 3);

        // Uniques: Crit Fang kept, NoCrit Stick (NeverCrit) stripped.
        assert_eq!(pruned.candidate_unique_indices, vec![0]);
    }

    #[test]
    fn ci_niche_keeps_ci_keystone_and_strips_life_nodes() {
        let ir = test_ir();
        let ci_niche = NicheKey {
            main_skill: "IceStrikePlayer".to_string(),
            class_id: 10,
            ascendancy_id: 0,
            offense: OffenseAxis::HitCrit,
            defense: DefenseAxis::Ci,
        };
        let budget = StageBudget::for_stage(ProgressionStage::Late);
        let pruned = prune_search_space(&ir, &ci_niche, &budget, 24);

        assert!(pruned.relevant_nodes.contains(&7));
        assert!(!pruned.relevant_nodes.contains(&8));
    }

    #[test]
    fn support_ranking_prefers_unconditional_more_and_infusions_over_downside_or_conditional_supports()
     {
        let mut ir = test_ir();
        ir.stat_names = pob_ir::stat_ids::STAT_NAMES
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        ir.tag_strings = vec!["FullLife".to_string()];

        let push_mod = |mods: &mut Vec<CompiledMod>,
                        stat: StatId,
                        mod_type: ModType,
                        value: f32,
                        tag_offset: u32,
                        tag_len: u16|
         -> (u32, u16) {
            let off = mods.len() as u32;
            mods.push(CompiledMod {
                stat: stat.as_u16(),
                mod_type,
                value,
                flags: 0,
                keyword_flags: 0,
                tag_offset,
                tag_len,
            });
            (off, 1)
        };

        let mut mods = ir.mods.clone();
        let mut tags = ir.tags.clone();
        let full_life_tag_off = tags.len() as u32;
        tags.push(Tag::ActorCondition {
            actor_id: 1,
            var_id: 0,
            neg: false,
        });

        // Cold Attunement / Cold Infusion: +25% Gain as Cold, -50% Fire/Lightning More
        let cold_gain_off = mods.len() as u32;
        mods.push(CompiledMod {
            stat: StatId::DamageGainAsCold.as_u16(),
            mod_type: ModType::Base,
            value: 25.0,
            flags: 0,
            keyword_flags: 0,
            tag_offset: 0,
            tag_len: 0,
        });
        mods.push(CompiledMod {
            stat: StatId::FireDamage.as_u16(),
            mod_type: ModType::More,
            value: -50.0,
            flags: 0,
            keyword_flags: 0,
            tag_offset: 0,
            tag_len: 0,
        });
        mods.push(CompiledMod {
            stat: StatId::LightningDamage.as_u16(),
            mod_type: ModType::More,
            value: -50.0,
            flags: 0,
            keyword_flags: 0,
            tag_offset: 0,
            tag_len: 0,
        });

        // Elemental Armament III: +30% More ElementalDamage
        let (ele_arm_off, ele_arm_len) = push_mod(
            &mut mods,
            StatId::ElementalDamage,
            ModType::More,
            30.0,
            0,
            0,
        );

        // Heft: +30% More MaxPhysicalDamage
        let (heft_off, heft_len) = push_mod(
            &mut mods,
            StatId::MaxPhysicalDamage,
            ModType::More,
            30.0,
            0,
            0,
        );

        // Ambush: +100% More CritChance vs FullLife
        let (ambush_off, ambush_len) = push_mod(
            &mut mods,
            StatId::CritChance,
            ModType::More,
            100.0,
            full_life_tag_off,
            1,
        );

        // Rapid Attacks III: +35% Inc AttackSpeed, -50% More Damage
        let rapid3_off = mods.len() as u32;
        mods.push(CompiledMod {
            stat: StatId::AttackSpeed.as_u16(),
            mod_type: ModType::Inc,
            value: 35.0,
            flags: 0,
            keyword_flags: 0,
            tag_offset: 0,
            tag_len: 0,
        });
        mods.push(CompiledMod {
            stat: StatId::Damage.as_u16(),
            mod_type: ModType::More,
            value: -50.0,
            flags: 0,
            keyword_flags: 0,
            tag_offset: 0,
            tag_len: 0,
        });

        // Hit and Run: +40% More Speed + skill_unusable_until_moved_X_distance
        let unusable_stat = if let Some(idx) = ir
            .stat_names
            .iter()
            .position(|s| s == "skill_unusable_until_moved_X_distance")
        {
            idx as u16
        } else {
            ir.stat_names
                .push("skill_unusable_until_moved_X_distance".to_string());
            (ir.stat_names.len() - 1) as u16
        };
        let hitrun_off = mods.len() as u32;
        mods.push(CompiledMod {
            stat: StatId::Speed.as_u16(),
            mod_type: ModType::More,
            value: 40.0,
            flags: 0,
            keyword_flags: 0,
            tag_offset: 0,
            tag_len: 0,
        });
        mods.push(CompiledMod {
            stat: unusable_stat,
            mod_type: ModType::Base,
            value: 100.0,
            flags: 0,
            keyword_flags: 0,
            tag_offset: 0,
            tag_len: 0,
        });

        ir.mods = mods;
        ir.tags = tags;

        let mk_sup = |id: &str, name: &str, mod_offset: u32, mod_len: u16, family: &str| SkillIr {
            id: id.to_string(),
            gem_id: id.to_string(),
            variant_id: id.to_string(),
            name: name.to_string(),
            is_support: true,
            support_tier: 2,
            gem_families: vec![family.to_string()],
            tags: vec!["Support".to_string(), "Attack".to_string()],
            mod_offset,
            mod_len,
            ..Default::default()
        };

        ir.skills.push(mk_sup(
            "SupportColdInfusion",
            "Cold Attunement",
            cold_gain_off,
            3,
            "ColdAttunement",
        ));
        ir.skills.push(mk_sup(
            "SupportElementalArmament",
            "Elemental Armament III",
            ele_arm_off,
            ele_arm_len,
            "ElementalArmament",
        ));
        ir.skills
            .push(mk_sup("SupportHeft", "Heft", heft_off, heft_len, "Heft"));
        ir.skills.push(mk_sup(
            "SupportAmbush",
            "Ambush",
            ambush_off,
            ambush_len,
            "Ambush",
        ));
        ir.skills.push(mk_sup(
            "SupportRapidAttacks3",
            "Rapid Attacks III",
            rapid3_off,
            2,
            "RapidAttacks",
        ));
        ir.skills.push(mk_sup(
            "SupportHitAndRun",
            "Hit and Run",
            hitrun_off,
            2,
            "HitAndRun",
        ));

        let niche = NicheKey {
            main_skill: "IceStrikePlayer".to_string(),
            class_id: 10,
            ascendancy_id: 0,
            offense: OffenseAxis::HitCrit,
            defense: DefenseAxis::EvasionEs,
        };
        let budget = StageBudget::for_stage(ProgressionStage::Late);
        let pruned = prune_search_space(&ir, &niche, &budget, 24);

        let pos = |id: &str| pruned.candidate_supports.iter().position(|s| s == id);
        let pos_cold = pos("SupportColdInfusion").expect("Cold Attunement kept");
        let pos_ele = pos("SupportElementalArmament").expect("Elemental Armament kept");
        let pos_heft = pos("SupportHeft").expect("Heft kept");

        // Rapid Attacks III (-50% less Damage) and Hit and Run (unusable until moved)
        // must be stripped or strictly behind unconditional damage supports.
        if let Some(pos_ambush) = pos("SupportAmbush") {
            assert!(pos_cold < pos_ambush);
            assert!(pos_ele < pos_ambush);
            assert!(pos_heft < pos_ambush);
        }
        assert!(pos("SupportRapidAttacks3").is_none());
        assert!(pos("SupportHitAndRun").is_none());
    }
}
