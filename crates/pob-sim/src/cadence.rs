//! Producer -> Consumer cadence graph.
//!
//! PoE 2 rotations are not sheet-DPS contests. A build that needs a mark, a
//! curse, a trap arming window, a weapon swap, or a slam wind-up spends real
//! time producing the condition its damage skill consumes. This module infers
//! those dependencies from explicit `produces`/`consumes` annotations, skill
//! names and tags, then computes a combined rotation cycle time instead of
//! trusting the raw sheet.
//!
//! Hard Architectural Boundary #4 (Earned-Condition Integrity) is enforced here:
//! a consumer whose resource has no producer on the character, the passive tree
//! or an equipped unique is flagged in [`CadenceGraph::missing_producers`] and
//! receives [`UNSATISFIED_CONSUMER_PENALTY`] instead of a free conditional buff.

use pob_ir::schema::SkillIr;

pub use crate::types::{CadenceGraph, CadenceNode, ProducerConsumerEdge};
use crate::types::{CombatResource, EarnedSources, SimBuildProfile, SkillActionSpec};

/// Damage multiplier applied to a skill that consumes a resource no equipped
/// skill, passive or unique produces.
///
/// The consumption is *blocked* rather than silently granted; the penalty keeps
/// the optimizer from valuing an unearned conditional multiplier.
pub const UNSATISFIED_CONSUMER_PENALTY: f64 = 0.5;

/// Minimum sustained activation interval used to avoid division by zero.
const MIN_INTERVAL_S: f64 = 0.01;

/// Assumed uptime of a cast mark/curse before the producer must refresh it.
const DEFAULT_RESOURCE_WINDOW_S: f64 = 4.0;

/// Default weapon-set swap time when analyzing standalone action specs.
const DEFAULT_WEAPON_SWAP_S: f64 = 0.25;

impl CadenceGraph {
    /// Build a graph from explicit [`SkillActionSpec`] values using the default
    /// weapon-swap time.
    #[must_use]
    pub fn from_action_specs(
        main: &SkillActionSpec,
        auxiliary_skills: &[SkillActionSpec],
        earned: &EarnedSources,
    ) -> Self {
        Self::from_action_specs_with_swap(main, auxiliary_skills, earned, DEFAULT_WEAPON_SWAP_S)
    }

    /// Build a graph from explicit [`SkillActionSpec`] values and a weapon-set
    /// swap penalty.
    #[must_use]
    pub fn from_action_specs_with_swap(
        main: &SkillActionSpec,
        auxiliary_skills: &[SkillActionSpec],
        earned: &EarnedSources,
        weapon_swap_time_s: f64,
    ) -> Self {
        let mut nodes = Vec::with_capacity(1 + auxiliary_skills.len());
        nodes.push(build_node(main, true, earned));
        for skill in auxiliary_skills {
            nodes.push(build_node(skill, false, earned));
        }

        let mut edges = Vec::new();
        let mut missing_producers = Vec::new();
        let earned_res = earned_resources(earned);

        for (consumer, node) in nodes.iter().enumerate() {
            for resource in &node.consumes {
                if node.produces.contains(resource) || earned_res.contains(resource) {
                    continue;
                }
                let producers: Vec<usize> = nodes
                    .iter()
                    .enumerate()
                    .filter(|(_, candidate)| candidate.produces.contains(resource))
                    .map(|(index, _)| index)
                    .collect();
                if producers.is_empty() {
                    if !missing_producers.contains(resource) {
                        missing_producers.push(*resource);
                    }
                } else {
                    for producer in producers {
                        edges.push(ProducerConsumerEdge {
                            producer,
                            consumer,
                            producer_skill: nodes[producer].name.clone(),
                            consumer_skill: node.name.clone(),
                            resource: *resource,
                        });
                    }
                }
            }
        }

        for node in &mut nodes {
            node.blocked_consumes = node
                .consumes
                .iter()
                .copied()
                .filter(|resource| missing_producers.contains(resource))
                .collect();
        }

        // Rotation timing: producer occupancy (including round-trip weapon swap
        // penalty when producer and consumer live on different weapon sets) is
        // amortised over the number of consumer activations per producer window.
        let producer_windows: Vec<f64> = nodes
            .iter()
            .map(|node| {
                node.cooldown_s
                    .max(DEFAULT_RESOURCE_WINDOW_S)
                    .max(MIN_INTERVAL_S)
            })
            .collect();

        let swap_s = weapon_swap_time_s.max(0.0);
        for index in 0..nodes.len() {
            let mut producer_indices: Vec<usize> = edges
                .iter()
                .filter(|edge| edge.consumer == index)
                .map(|edge| edge.producer)
                .collect();
            producer_indices.sort_unstable();
            producer_indices.dedup();

            let consumer_ws = nodes[index].weapon_set;
            let occupancy: f64 = producer_indices
                .iter()
                .map(|&producer| {
                    let swap_overhead = if nodes[producer].weapon_set != consumer_ws {
                        2.0 * swap_s
                    } else {
                        0.0
                    };
                    nodes[producer].occupancy_s + swap_overhead
                })
                .sum();
            let window = producer_indices
                .iter()
                .map(|&producer| producer_windows[producer])
                .fold(DEFAULT_RESOURCE_WINDOW_S, f64::max);

            let gated_interval = nodes[index]
                .activation_interval_s
                .max(nodes[index].cooldown_s)
                .max(MIN_INTERVAL_S);
            let per_activation = gated_interval + nodes[index].setup_delay_s;
            let casts_per_window = (window / per_activation.max(MIN_INTERVAL_S))
                .floor()
                .max(1.0);
            let effective_interval =
                (per_activation + occupancy / casts_per_window).max(MIN_INTERVAL_S);
            nodes[index].effective_interval_s = effective_interval;

            let penalty = if nodes[index].blocked_consumes.is_empty() {
                1.0
            } else {
                UNSATISFIED_CONSUMER_PENALTY
            };
            let timing_ratio = (nodes[index].activation_interval_s / effective_interval).min(1.0);
            nodes[index].effective_dps = nodes[index].raw_sheet_dps * timing_ratio * penalty;
        }

        let effective_cycle_time_s = nodes
            .first()
            .map_or(MIN_INTERVAL_S, |node| node.effective_interval_s);
        let cadence_efficiency = nodes.first().map_or(0.0, |node| {
            if node.raw_sheet_dps > 0.0 {
                node.effective_dps / node.raw_sheet_dps
            } else {
                0.0
            }
        });

        Self {
            nodes,
            edges,
            missing_producers,
            effective_cycle_time_s,
            cadence_efficiency,
        }
    }

    /// Build a graph directly from a [`SimBuildProfile`].
    #[must_use]
    pub fn from_profile(profile: &SimBuildProfile) -> Self {
        Self::from_action_specs_with_swap(
            &profile.main_skill,
            &profile.auxiliary_skills,
            &profile.earned_sources,
            profile.weapon_swap_time_s,
        )
    }

    /// Structural inference for compiled IR skills.
    ///
    /// The IR does not carry resolved damage or attack speed, so this graph is
    /// intended for dependency discovery, missing-producer validation and
    /// rough cadence gating. Use [`CadenceGraph::from_action_specs`] for the
    /// fully resolved simulator profile.
    #[must_use]
    pub fn from_ir_skills(skills: &[SkillIr]) -> Self {
        let active: Vec<&SkillIr> = skills.iter().filter(|skill| !skill.is_support).collect();
        let mut specs: Vec<SkillActionSpec> = active
            .iter()
            .map(|skill| action_spec_from_ir(skill))
            .collect();
        let main = if specs.is_empty() {
            fallback_action_spec()
        } else {
            specs.remove(0)
        };
        Self::from_action_specs(&main, &specs, &EarnedSources::default())
    }

    /// Whether a resource has at least one producer in this graph.
    #[must_use]
    pub fn has_producer(&self, resource: CombatResource) -> bool {
        self.nodes
            .iter()
            .any(|node| node.produces.contains(&resource))
    }

    /// Main-skill effective DPS after cadence, setup and cooldown penalties.
    #[must_use]
    pub fn main_effective_dps(&self) -> f64 {
        self.nodes.first().map_or(0.0, |node| node.effective_dps)
    }

    /// Main-skill raw sheet DPS, prior to cadence penalties.
    #[must_use]
    pub fn raw_sheet_dps(&self) -> f64 {
        self.nodes.first().map_or(0.0, |node| node.raw_sheet_dps)
    }
}

fn build_node(spec: &SkillActionSpec, is_main: bool, earned: &EarnedSources) -> CadenceNode {
    let (produces, consumes) = infer_resources(spec, earned);
    let aps_interval = if spec.attacks_per_second > 0.0 {
        (1.0 / spec.attacks_per_second).max(MIN_INTERVAL_S)
    } else {
        1.0
    };
    let setup = spec.setup_delay_s.max(0.0);
    let cooldown = spec.cooldown_s.max(0.0);
    let occupancy_s = (aps_interval + setup).max(MIN_INTERVAL_S);
    let raw_sheet_dps = spec.effective_base_hit()
        * spec.hit_chance.clamp(0.0, 1.0)
        * f64::from(spec.overlap_count.max(1))
        * expected_crit_multiplier(spec)
        / aps_interval;

    CadenceNode {
        name: spec.name.clone(),
        is_main,
        weapon_set: spec.weapon_set.clamp(1, 2),
        produces,
        consumes,
        blocked_consumes: Vec::new(),
        activation_interval_s: aps_interval,
        setup_delay_s: setup,
        cooldown_s: cooldown,
        occupancy_s,
        effective_interval_s: aps_interval.max(cooldown) + setup,
        raw_sheet_dps,
        effective_dps: raw_sheet_dps,
    }
}

/// Infer a skill's produced and consumed [`CombatResource`]s.
///
/// Explicit annotations always win; name/tag inference fills in the common
/// cases (marks, corpse skills, charge spenders, freeze shatter, etc.).
#[must_use]
pub fn infer_resources(
    spec: &SkillActionSpec,
    _earned: &EarnedSources,
) -> (Vec<CombatResource>, Vec<CombatResource>) {
    let mut produces = spec.produces.clone();
    let mut consumes = spec.consumes.clone();
    let haystack = format!("{} {}", spec.name, spec.tags.join(" ")).to_ascii_lowercase();

    let produce_rules: &[(&[&str], CombatResource)] = &[
        (
            &["stealth", "shroud", "vanish", "smoke"],
            CombatResource::Stealth,
        ),
        (
            &["darkness", "engulf", "gloom", "umbral"],
            CombatResource::Darkness,
        ),
        (&["impale", "impaling"], CombatResource::Impale),
        (&["mark", "sniper's", "sniper"], CombatResource::Mark),
        (
            &["corpse", "unearth", "desecrate"],
            CombatResource::Corpse,
        ),
        (
            &["freeze", "freezing", "frozen", "hypothermia"],
            CombatResource::Freeze,
        ),
        (
            &["electrocute", "electrify"],
            CombatResource::Electrocute,
        ),
        (
            &["power charge", "powercharge", "assassin's mark"],
            CombatResource::PowerCharge,
        ),
        (
            &["frenzy", "blood rage"],
            CombatResource::FrenzyCharge,
        ),
        (
            &["endurance", "warcry", "rallying cry"],
            CombatResource::EnduranceCharge,
        ),
        (
            &["immobilise", "immobilize", "pin", "bind", "grasp"],
            CombatResource::Immobilise,
        ),
    ];
    for (needles, resource) in produce_rules {
        if matches_any(&haystack, needles) {
            push_unique(&mut produces, *resource);
        }
    }

    // Raising a minion is normally both a corpse producer and consumer.
    if matches_any(&haystack, &["raise", "revive", "offer", "sacrifice"]) {
        push_unique(&mut produces, CombatResource::Corpse);
        push_unique(&mut consumes, CombatResource::Corpse);
    }

    let consume_rules: &[(&[&str], CombatResource)] = &[
        (
            &["shatter", "frozen", "consume freeze"],
            CombatResource::Freeze,
        ),
        (
            &["detonate dead", "corpse explosion", "consume corpse"],
            CombatResource::Corpse,
        ),
        (
            &["discharge", "flicker strike", "spend power charge"],
            CombatResource::PowerCharge,
        ),
        (
            &["discharge", "spend frenzy charge"],
            CombatResource::FrenzyCharge,
        ),
        (
            &["discharge", "spend endurance charge"],
            CombatResource::EnduranceCharge,
        ),
        (
            &["assassinate", "cull the marked"],
            CombatResource::Mark,
        ),
        (
            &["heavy strike", "crushing blow"],
            CombatResource::Immobilise,
        ),
    ];
    for (needles, resource) in consume_rules {
        if matches_any(&haystack, needles) {
            push_unique(&mut consumes, *resource);
        }
    }

    (produces, consumes)
}

fn push_unique(resources: &mut Vec<CombatResource>, resource: CombatResource) {
    if !resources.contains(&resource) {
        resources.push(resource);
    }
}

/// Resources that are always available because a passive tree node, ascendancy
/// or unique grants them rather than an equipped skill.
#[must_use]
pub fn earned_resources(earned: &EarnedSources) -> Vec<CombatResource> {
    let mut resources = Vec::new();
    if earned.has_assassins_mark {
        resources.push(CombatResource::Mark);
    }
    if earned.produces_stealth {
        resources.push(CombatResource::Stealth);
    }
    if earned.produces_darkness || earned.has_dark_fortune {
        resources.push(CombatResource::Darkness);
    }
    if earned.immobilise_buildup_per_hit > 0.0 {
        resources.push(CombatResource::Immobilise);
    }
    resources
}

/// Expected critical multiplier for a skill (used by sheet comparisons).
#[must_use]
pub fn expected_crit_multiplier(spec: &SkillActionSpec) -> f64 {
    let p = spec.crit_chance.clamp(0.0, 1.0);
    1.0 + p * (spec.crit_multiplier.max(1.0) - 1.0)
}

fn matches_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| haystack.contains(needle))
}

fn action_spec_from_ir(skill: &SkillIr) -> SkillActionSpec {
    let stat_set = skill.stat_sets.first();
    let cast_time = stat_set.map_or(1.0, |set| f64::from(set.cast_time.max(0.01)));
    let cooldown = stat_set.map_or(0.0, |set| f64::from(set.cooldown.max(0.0)));
    let mana_cost = stat_set.map_or(0.0, |set| f64::from(set.mana_cost.max(0.0)));
    SkillActionSpec {
        name: skill.name.clone(),
        tags: skill.tags.clone(),
        pre_mitigation_phys_hit: 0.0,
        pre_mitigation_chaos_hit: 0.0,
        pre_mitigation_ele_hit: 0.0,
        post_mitigation_hit_damage: 0.0,
        crit_chance: stat_set.map_or(0.0, |set| f64::from(set.crit_chance) / 100.0),
        crit_multiplier: 1.5,
        hit_chance: 1.0,
        attacks_per_second: 1.0 / cast_time,
        mana_cost,
        cooldown_s: cooldown,
        setup_delay_s: 0.0,
        overlap_count: 1,
        is_melee: skill
            .tags
            .iter()
            .any(|tag| tag.eq_ignore_ascii_case("melee")),
        is_trap: skill
            .tags
            .iter()
            .any(|tag| tag.eq_ignore_ascii_case("trap")),
        is_ambush_capable: false,
        ..SkillActionSpec::default()
    }
}

fn fallback_action_spec() -> SkillActionSpec {
    SkillActionSpec {
        name: String::from("Unarmed"),
        pre_mitigation_phys_hit: 0.0,
        pre_mitigation_chaos_hit: 0.0,
        pre_mitigation_ele_hit: 0.0,
        post_mitigation_hit_damage: 0.0,
        crit_chance: 0.0,
        crit_multiplier: 1.0,
        attacks_per_second: 1.0,
        mana_cost: 0.0,
        is_melee: false,
        is_ambush_capable: false,
        ..SkillActionSpec::default()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CadenceGraph, UNSATISFIED_CONSUMER_PENALTY, expected_crit_multiplier, infer_resources,
    };
    use crate::types::{CombatResource, EarnedSources, SimBuildProfile, SkillActionSpec};
    use pob_ir::schema::{SkillIr, StatSetIr};

    fn skill(name: &str, tags: &[&str]) -> SkillActionSpec {
        SkillActionSpec {
            name: name.to_string(),
            tags: tags.iter().map(|tag| (*tag).to_string()).collect(),
            pre_mitigation_phys_hit: 100.0,
            post_mitigation_hit_damage: 100.0,
            crit_chance: 0.0,
            crit_multiplier: 2.0,
            hit_chance: 1.0,
            attacks_per_second: 4.0,
            mana_cost: 0.0,
            is_melee: tags.contains(&"Melee"),
            is_trap: tags.contains(&"Trap"),
            is_ambush_capable: false,
            ..SkillActionSpec::default()
        }
    }

    #[test]
    fn infers_resources_from_names_and_tags() {
        let earned = EarnedSources::default();
        let mark = skill("Assassin's Mark", &["Spell", "Mark"]);
        let (produces, consumes) = infer_resources(&mark, &earned);
        assert!(produces.contains(&CombatResource::Mark));
        assert!(produces.contains(&CombatResource::PowerCharge));
        assert!(consumes.is_empty());

        let shatter = skill("Shatter Palm", &["Attack", "Melee", "Cold"]);
        let (_, consumes) = infer_resources(&shatter, &earned);
        assert!(consumes.contains(&CombatResource::Freeze));

        let discharge = skill("Discharge", &["Spell"]);
        let (_, consumes) = infer_resources(&discharge, &earned);
        assert!(consumes.contains(&CombatResource::PowerCharge));
        assert!(consumes.contains(&CombatResource::FrenzyCharge));
        assert!(consumes.contains(&CombatResource::EnduranceCharge));
    }

    #[test]
    fn explicit_annotations_are_preserved() {
        let mut spec = skill("Custom Combo", &["Attack"]);
        spec.produces = vec![CombatResource::Corpse];
        spec.consumes = vec![CombatResource::Mark];
        let (produces, consumes) = infer_resources(&spec, &EarnedSources::default());
        assert!(produces.contains(&CombatResource::Corpse));
        assert!(consumes.contains(&CombatResource::Mark));
    }

    #[test]
    fn missing_producer_blocks_consumption() {
        let mut main = skill("Shatter Palm", &["Attack", "Melee", "Cold"]);
        main.crit_chance = 0.0;
        let graph = CadenceGraph::from_action_specs(&main, &[], &EarnedSources::default());
        assert_eq!(graph.missing_producers, vec![CombatResource::Freeze]);
        assert_eq!(
            graph.nodes[0].blocked_consumes,
            vec![CombatResource::Freeze]
        );
        assert!(
            (graph.main_effective_dps() - graph.raw_sheet_dps() * UNSATISFIED_CONSUMER_PENALTY)
                .abs()
                < 1e-9
        );
    }

    #[test]
    fn producer_edge_satisfies_consumer() {
        let mut main = skill("Shadow Strike", &["Attack", "Melee"]);
        main.consumes = vec![CombatResource::Mark];
        let mark = skill("Assassin's Mark", &["Spell", "Mark"]);
        let graph = CadenceGraph::from_action_specs(
            &main,
            std::slice::from_ref(&mark),
            &EarnedSources::default(),
        );
        assert!(graph.missing_producers.is_empty());
        assert_eq!(graph.edges.len(), 1);
        assert_eq!(graph.edges[0].producer, 1);
        assert_eq!(graph.edges[0].consumer, 0);
        assert_eq!(graph.edges[0].producer_skill, "Assassin's Mark");
        assert_eq!(graph.edges[0].consumer_skill, "Shadow Strike");
        assert_eq!(graph.edges[0].resource, CombatResource::Mark);
    }

    #[test]
    fn earned_sources_satisfy_consumers_without_a_gem() {
        let mut main = skill("Shadow Strike", &["Attack", "Melee"]);
        main.consumes = vec![CombatResource::Mark];
        let earned = EarnedSources {
            has_assassins_mark: true,
            ..EarnedSources::default()
        };
        let graph = CadenceGraph::from_action_specs(&main, &[], &earned);
        assert!(graph.missing_producers.is_empty());
    }

    #[test]
    fn fast_melee_beats_an_arming_trap_rotation() {
        let mut melee = skill("Lightning Flurry", &["Attack", "Melee"]);
        melee.attacks_per_second = 6.0;
        melee.pre_mitigation_phys_hit = 100.0;

        let mut trap = skill("Volcanic Fissure", &["Attack", "Trap", "Slam"]);
        trap.attacks_per_second = 1.0;
        trap.pre_mitigation_phys_hit = 600.0;
        trap.setup_delay_s = 1.2;
        trap.cooldown_s = 2.0;

        let melee_graph = CadenceGraph::from_action_specs(&melee, &[], &EarnedSources::default());
        let trap_graph = CadenceGraph::from_action_specs(&trap, &[], &EarnedSources::default());

        assert!(melee_graph.effective_cycle_time_s < trap_graph.effective_cycle_time_s);
        assert!(
            melee_graph.main_effective_dps() > trap_graph.main_effective_dps(),
            "fast melee {} should beat delayed trap {}",
            melee_graph.main_effective_dps(),
            trap_graph.main_effective_dps()
        );
    }

    #[test]
    fn arming_and_cooldown_reduce_sheet_dps() {
        let mut trap = skill("Volcanic Fissure", &["Attack", "Trap", "Slam"]);
        trap.attacks_per_second = 1.0;
        trap.setup_delay_s = 1.0;
        trap.cooldown_s = 2.0;
        let graph = CadenceGraph::from_action_specs(&trap, &[], &EarnedSources::default());
        let ratio = graph.main_effective_dps() / graph.raw_sheet_dps();
        assert!(ratio < 0.7, "expected gated trap DPS, ratio was {ratio}");
        assert!((graph.cadence_efficiency - ratio).abs() < 1e-12);
    }

    #[test]
    fn producer_overhead_and_weapon_swap_lower_consumer_cycle() {
        let mut main = skill("Shadow Strike", &["Attack", "Melee"]);
        main.consumes = vec![CombatResource::Mark];
        main.weapon_set = 1;

        let mut mark_ws1 = skill("Sniper's Mark", &["Spell", "Mark"]);
        mark_ws1.attacks_per_second = 1.0;
        mark_ws1.setup_delay_s = 0.4;
        mark_ws1.cooldown_s = 4.0;
        mark_ws1.weapon_set = 1;

        let mut mark_ws2 = mark_ws1.clone();
        mark_ws2.weapon_set = 2;

        let without = CadenceGraph::from_action_specs(&main, &[], &EarnedSources::default());
        let same_ws = CadenceGraph::from_action_specs_with_swap(
            &main,
            std::slice::from_ref(&mark_ws1),
            &EarnedSources::default(),
            0.25,
        );
        let diff_ws = CadenceGraph::from_action_specs_with_swap(
            &main,
            std::slice::from_ref(&mark_ws2),
            &EarnedSources::default(),
            0.25,
        );

        assert!(same_ws.effective_cycle_time_s > without.effective_cycle_time_s);
        assert!(diff_ws.effective_cycle_time_s > same_ws.effective_cycle_time_s);
        assert!(diff_ws.main_effective_dps() < same_ws.main_effective_dps());
    }

    #[test]
    fn ir_inference_builds_edges_without_resolved_damage() {
        let producer = SkillIr {
            id: String::from("FreezingSalvo"),
            gem_id: String::new(),
            name: String::from("Freezing Salvo"),
            is_support: false,
            support_tier: 0,
            is_lineage: false,
            tags: vec![String::from("Attack"), String::from("Cold")],
            skill_types: Vec::new(),
            weapon_types: Vec::new(),
            mod_offset: 0,
            mod_len: 0,
            stat_sets: vec![StatSetIr {
                label: String::new(),
                base_effectiveness: 1.0,
                crit_chance: 5.0,
                cast_time: 0.8,
                attack_speed_multiplier: 1.0,
                damage_effectiveness: 1.0,
                cooldown: 0.0,
                mana_cost: 5.0,
                spirit_cost: 0.0,
                cannot_be_evaded: false,
                can_cull: false,
                show_average: false,
                mod_offset: 0,
                mod_len: 0,
                levels: Vec::new(),
            }],
        };
        let mut consumer = producer.clone();
        consumer.id = String::from("Shatter");
        consumer.name = String::from("Shatter");
        consumer.tags = vec![String::from("Attack"), String::from("Cold")];

        let graph = CadenceGraph::from_ir_skills(&[producer, consumer]);
        assert_eq!(graph.nodes.len(), 2);
        assert!(graph.has_producer(CombatResource::Freeze));
        assert!(graph.missing_producers.is_empty());
        assert_eq!(graph.edges.len(), 1);
    }

    #[test]
    fn expected_crit_multiplier_is_linear() {
        let mut spec = skill("Crit", &["Attack"]);
        spec.crit_chance = 0.25;
        spec.crit_multiplier = 3.0;
        assert!((expected_crit_multiplier(&spec) - 1.5).abs() < 1e-12);
        let profile = SimBuildProfile {
            main_skill: spec,
            max_mana: 100.0,
            mana_regen_per_s: 10.0,
            movement_speed_inc: 0.0,
            ..SimBuildProfile::default()
        };
        let graph = CadenceGraph::from_profile(&profile);
        assert_eq!(graph.nodes.len(), 1);
    }
}
