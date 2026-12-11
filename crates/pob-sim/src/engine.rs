//! Deterministic 12-second discrete-event Pinnacle Boss simulator.
//!
//! The simulator resolves a real rotation: producer casts happen before the
//! consumer can benefit, arming delays postpone damage, weapon-set swaps pay
//! swap-time overhead, mana shortages delay casts, cooldowns gate activations,
//! and earned debuffs are applied only when the build actually produced them.
//! DoTs (Poison and Bleed) continue to tick while the player is kiting or the
//! boss is phased.

use pob_calc::input::CalcBuildInput;
use pob_calc::pipeline::{CalcOutput, CalcSnapshot};
use rand::distributions::Standard;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::cadence::{
    CadenceGraph, UNSATISFIED_CONSUMER_PENALTY, earned_resources, infer_resources,
};
use crate::poison::PoisonTracker;
use crate::shadow_overlay::ShadowOverlay;
use crate::types::{
    CombatResource, EarnedSources, ShadowActionContext, ShadowActionEffects, SimBuildProfile,
    SimConfig, SimReport, SkillActionSpec,
};

/// Small epsilon for floating-point time comparisons.
const TIME_EPS: f64 = 1e-9;

/// Lifetime of a cast mark/curse/resource before the producer must refresh it.
const RESOURCE_DURATION_S: f64 = 6.0;

/// Wither stacks decay over this window.
const WITHER_DURATION_S: f64 = 2.0;

/// Increased chaos damage taken per Wither stack.
const WITHER_CHAOS_PER_STACK: f64 = 0.06;

/// Critical Weakness duration in seconds.
pub const CRITICAL_WEAKNESS_DURATION_S: f64 = 4.0;

/// Flat final critical strike chance granted per Critical Weakness stack (+0.5%).
pub const CRITICAL_WEAKNESS_CRIT_PER_STACK: f64 = 0.005;

/// Default maximum Critical Weakness stacks in PoE 2.
pub const DEFAULT_MAX_CRITICAL_WEAKNESS_STACKS: u32 = 20;

/// Fully Broken Armour duration.
const ARMOUR_BREAK_DURATION_S: f64 = 12.0;

/// Armour mitigation ratio used by PoE 2 (`armour / (armour + 10 * hit)`).
const ARMOUR_RATIO: f64 = 10.0;

/// Shock duration.
const SHOCK_DURATION_S: f64 = 4.0;

/// How long a triggered Immobilise keeps the target pinned.
const IMMOBILISE_DURATION_S: f64 = 2.0;

/// Monster Power of a Level 82 Unique Pinnacle Boss in PoE 2.
pub const PINNACLE_BOSS_MONSTER_POWER: f64 = 20.0;

/// Combo points required for a Combo Finisher / Garukhan's Resolve 12-Combo gate.
pub const COMBO_FINISHER_THRESHOLD: u32 = 12;

/// Meta Skill energy required per automatic trigger.
pub const META_ENERGY_TRIGGER_THRESHOLD: f64 = 100.0;

/// PoE 2 Impale stores this fraction of the pre-mitigation physical hit.
const IMPALE_RATIO: f64 = 0.30;

/// Hard maximum simultaneous Impale stacks in PoE 2.
pub const MAX_IMPALE_STACKS: usize = 20;

/// PoE 2 poison deals 20% of the pre-mitigation physical+chaos hit per second.
const POISON_FRACTION_PER_S: f64 = 0.20;

/// PoE 2 bleed deals 15% of the pre-mitigation physical hit per second.
const BLEED_FRACTION_PER_S: f64 = 0.15;

/// Assassin's Mark crit chance bonus while active.
pub const ASSASSINS_MARK_CRIT_CHANCE_BONUS: f64 = 0.05;

/// Assassin's Mark critical damage bonus while active.
pub const ASSASSINS_MARK_CRIT_MULT_BONUS: f64 = 0.20;

/// Despair reduces enemy chaos resistance by this many percentage points.
pub const DESPAIR_CHAOS_RES_REDUCTION: f64 = 15.0;

/// One scheduled hit waiting for its arming/wind-up/swap delay.
#[derive(Debug, Clone, Copy, PartialEq)]
struct PendingHit {
    skill_index: usize,
    land_s: f64,
    /// Fraction of the cast interval that lies inside the fight horizon.
    credit: f64,
    /// Damage multiplier from threshold supports evaluated at cast time.
    damage_mult: f64,
}

/// One stored Impale application.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ImpaleStack {
    stored_damage: f64,
    remaining_hits: u32,
}

/// Active Bleed application (PoE 2 retains the single strongest active bleed).
#[derive(Debug, Clone, Copy, PartialEq)]
struct BleedInstance {
    dps: f64,
    created_at_s: f64,
    expires_at_s: f64,
}

/// Runtime state for one skill in the rotation.
#[derive(Debug, Clone)]
struct RuntimeSkill {
    spec: SkillActionSpec,
    produces: Vec<CombatResource>,
    consumes: Vec<CombatResource>,
    next_ready_s: f64,
    oom_hold: bool,
    flask_hold: bool,
}

/// Discrete-event Pinnacle Boss simulator.
pub struct BossSimulator {
    config: SimConfig,
    profile: SimBuildProfile,
    cadence: CadenceGraph,
    rng: ChaCha8Rng,
    overlay: ShadowOverlay,
    skills: Vec<RuntimeSkill>,
    pending_hits: Vec<PendingHit>,
    poison: PoisonTracker,
    active_bleed: Option<BleedInstance>,
    ignite_until_s: f64,
    remnant_ready_at_s: f64,
    impale_stacks: Vec<ImpaleStack>,
    mana: f64,
    min_mana: f64,
    mana_flask_until_s: f64,
    mana_flask_rate: f64,
    life: f64,
    min_life: f64,
    flask_charges: f64,
    charm_ready_at_s: f64,
    busy_until_s: f64,
    active_weapon_set: u8,
    combo_count: u32,
    has_combo_consumer: bool,
    meta_energy: f64,
    wither_applications: Vec<(f64, u32)>,
    crit_weakness_applications: Vec<(f64, u32)>,
    armour_break: f64,
    armour_broken_until_s: f64,
    shock_until_s: f64,
    immobilised_until_s: f64,
    immobilise_buildup: f64,
    mark_active_until_s: f64,
    despair_active_until_s: f64,
    resource_active_until: Vec<(CombatResource, f64)>,
    earned_resources: Vec<CombatResource>,
    missing_producers: Vec<CombatResource>,
    report: SimReport,
    poison_stack_samples: f64,
    poison_stack_sample_count: u32,
    expected_crits: f64,
    debuffs: Vec<String>,
}

impl BossSimulator {
    /// Build a simulator from a config and resolved build profile.
    #[must_use]
    pub fn new(config: SimConfig, profile: SimBuildProfile) -> Self {
        let cadence = CadenceGraph::from_profile(&profile);
        let earned = earned_resources(&profile.earned_sources);
        let missing_producers = cadence.missing_producers.clone();

        let mut skills = Vec::with_capacity(1 + profile.auxiliary_skills.len());
        let mut has_combo_consumer = false;
        for spec in std::iter::once(&profile.main_skill).chain(profile.auxiliary_skills.iter()) {
            let (produces, consumes) = infer_resources(spec, &profile.earned_sources);
            if consumes.contains(&CombatResource::Combo) {
                has_combo_consumer = true;
            }
            skills.push(RuntimeSkill {
                spec: spec.clone(),
                produces,
                consumes,
                next_ready_s: 0.0,
                oom_hold: false,
                flask_hold: false,
            });
        }

        let max_poison_stacks = profile.main_skill.poison_max_stacks.max(1);
        let mana = profile.max_mana.max(0.0);
        let life = profile.max_life.max(0.0);
        let flask_charges = profile.mana_flask_max_charges.max(0.0);
        let active_weapon_set = profile.main_skill.weapon_set.clamp(1, 2);

        let mut overlay_cfg = config.shadow_overlay.clone();
        if config.strict_single_hit {
            overlay_cfg.strict_single_hit = true;
        }
        let overlay = ShadowOverlay::new(overlay_cfg, profile.earned_sources.clone());

        Self {
            config,
            profile,
            cadence,
            rng: ChaCha8Rng::seed_from_u64(0),
            overlay,
            skills,
            pending_hits: Vec::new(),
            poison: PoisonTracker::new(max_poison_stacks),
            active_bleed: None,
            ignite_until_s: 0.0,
            remnant_ready_at_s: 0.0,
            impale_stacks: Vec::new(),
            mana,
            min_mana: mana,
            mana_flask_until_s: 0.0,
            mana_flask_rate: 0.0,
            life,
            min_life: life,
            flask_charges,
            charm_ready_at_s: 0.0,
            busy_until_s: 0.0,
            active_weapon_set,
            combo_count: 0,
            has_combo_consumer,
            meta_energy: 0.0,
            wither_applications: Vec::new(),
            crit_weakness_applications: Vec::new(),
            armour_break: 0.0,
            armour_broken_until_s: 0.0,
            shock_until_s: 0.0,
            immobilised_until_s: 0.0,
            immobilise_buildup: 0.0,
            mark_active_until_s: 0.0,
            despair_active_until_s: 0.0,
            resource_active_until: Vec::new(),
            earned_resources: earned,
            missing_producers,
            report: SimReport {
                min_flask_charges_observed: flask_charges,
                ..SimReport::default()
            },
            poison_stack_samples: 0.0,
            poison_stack_sample_count: 0,
            expected_crits: 0.0,
            debuffs: Vec::new(),
        }
    }

    /// Cadence graph inferred for this build.
    #[must_use]
    pub fn cadence(&self) -> &CadenceGraph {
        &self.cadence
    }

    /// Run the configured fight and return the report.
    pub fn run(&mut self) -> SimReport {
        self.rng = ChaCha8Rng::seed_from_u64(self.config.seed);
        let duration_s = self.config.duration_s.max(0.0);
        let tick_s = self.config.tick_s.clamp(0.01, 0.25);
        let steps = (duration_s / tick_s).ceil() as u32;

        let mut step = 0_u32;
        while step < steps {
            let now_s = f64::from(step) * tick_s;
            if now_s >= duration_s {
                break;
            }
            let dt_s = (duration_s - now_s).min(tick_s);
            self.step(now_s, dt_s);
            step += 1;
        }

        self.finalise(duration_s)
    }

    fn next_unit(&mut self) -> f64 {
        self.rng.sample(Standard)
    }

    fn step(&mut self, now_s: f64, dt_s: f64) {
        let is_downtime = self.is_downtime(now_s + 0.5 * dt_s);
        self.overlay.tick(now_s, dt_s, is_downtime);

        // Mana regeneration, flask charge recovery, and meta energy continue during downtime.
        let regen = self.profile.mana_regen_per_s.max(0.0) * dt_s;
        if self.mana < self.profile.max_mana {
            self.mana = (self.mana + regen).min(self.profile.max_mana);
        }
        self.min_mana = self.min_mana.min(self.mana);
        if self.profile.mana_flask_max_charges > 0.0 && self.profile.flask_charges_per_s > 0.0 {
            self.flask_charges = (self.flask_charges
                + self.profile.flask_charges_per_s.max(0.0) * dt_s)
                .min(self.profile.mana_flask_max_charges.max(0.0));
        }
        if self.profile.meta_energy_per_s > 0.0 {
            self.meta_energy += self.profile.meta_energy_per_s.max(0.0) * dt_s;
        }
        // Mana flask recovery is a buff over its duration, not an instant
        // refill: only the instant fraction lands on use.
        if now_s < self.mana_flask_until_s && self.mana_flask_rate > 0.0 {
            self.mana =
                (self.mana + self.mana_flask_rate * dt_s).min(self.profile.max_mana.max(0.0));
        }
        if self.profile.max_life > 0.0 {
            self.life = (self.life + self.profile.life_recovery_per_s * dt_s)
                .clamp(0.0, self.profile.max_life);
            self.min_life = self.min_life.min(self.life);
        }

        // Existing ailments tick through downtime.
        let poison_tick = self.poison.tick(now_s, dt_s);
        self.add_poison_damage(poison_tick);
        let bleed_tick = self.tick_bleed(now_s, dt_s);
        self.add_bleed_damage(bleed_tick);
        self.report.ignite_damage_total +=
            self.profile.ignite.active_dps * (self.ignite_until_s - now_s).clamp(0.0, dt_s);

        self.process_pending_hits(now_s, is_downtime);

        if !is_downtime {
            self.process_meta_triggers(now_s);
            self.cast_rotation(now_s);
            self.process_pending_hits(now_s, is_downtime);
        }

        let stacks = self.poison.active_stacks(now_s) as f64;
        self.poison_stack_samples += stacks;
        self.poison_stack_sample_count = self.poison_stack_sample_count.saturating_add(1);
        self.report.peak_poison_dps = self
            .report
            .peak_poison_dps
            .max(self.poison.active_dps(now_s));
        self.report.min_mana_observed = self.min_mana;
        self.report.min_life_observed = self.min_life;
        if self.profile.max_life > 0.0 && self.min_life <= 0.0 {
            self.report.is_life_depleted = true;
        }
    }

    fn tick_bleed(&mut self, now_s: f64, dt_s: f64) -> f64 {
        let Some(bleed) = self.active_bleed else {
            return 0.0;
        };
        if bleed.expires_at_s <= now_s {
            self.active_bleed = None;
            return 0.0;
        }
        let end_s = now_s + dt_s;
        let active_start = bleed.created_at_s.max(now_s);
        let active_end = bleed.expires_at_s.min(end_s);
        let overlap = (active_end - active_start).max(0.0);
        if bleed.expires_at_s <= end_s {
            self.active_bleed = None;
        }
        bleed.dps * overlap
    }

    fn process_meta_triggers(&mut self, now_s: f64) {
        if self.meta_energy + TIME_EPS < META_ENERGY_TRIGGER_THRESHOLD {
            return;
        }
        for index in 1..self.skills.len() {
            if !self.skills[index]
                .consumes
                .contains(&CombatResource::MetaEnergy)
            {
                continue;
            }
            if now_s + TIME_EPS < self.skills[index].next_ready_s {
                continue;
            }
            let cost = self.skills[index].spec.mana_cost.max(0.0);
            if !self.ensure_mana_for_cost(cost, now_s) {
                if !self.skills[index].oom_hold {
                    self.report.casts_attempted = self.report.casts_attempted.saturating_add(1);
                    self.report.oom_events = self.report.oom_events.saturating_add(1);
                    self.skills[index].oom_hold = true;
                }
                self.report.is_oom = true;
                continue;
            }
            self.mana -= cost;
            self.min_mana = self.min_mana.min(self.mana);
            self.skills[index].oom_hold = false;
            self.meta_energy = (self.meta_energy - META_ENERGY_TRIGGER_THRESHOLD).max(0.0);

            let cooldown = self.skills[index].spec.cooldown_s.max(0.05);
            let setup_delay = self.skills[index].spec.setup_delay_s.max(0.0);
            self.skills[index].next_ready_s = now_s + cooldown;
            self.report.meta_triggers = self.report.meta_triggers.saturating_add(1);
            self.report.casts_attempted = self.report.casts_attempted.saturating_add(1);
            self.report.casts_completed = self.report.casts_completed.saturating_add(1);
            self.pending_hits.push(PendingHit {
                skill_index: index,
                land_s: now_s + setup_delay,
                credit: 1.0,
                damage_mult: 1.0,
            });
            if self.meta_energy + TIME_EPS < META_ENERGY_TRIGGER_THRESHOLD {
                break;
            }
        }
    }

    fn ensure_mana_for_cost(&mut self, cost: f64, now_s: f64) -> bool {
        if self.mana + TIME_EPS >= cost {
            return true;
        }
        if self.profile.charm_cooldown_s > 0.0
            && self.profile.charm_mana_recovery > 0.0
            && now_s + TIME_EPS >= self.charm_ready_at_s
        {
            self.mana =
                (self.mana + self.profile.charm_mana_recovery).min(self.profile.max_mana.max(0.0));
            self.charm_ready_at_s = now_s + self.profile.charm_cooldown_s.max(0.05);
            self.report.charm_procs = self.report.charm_procs.saturating_add(1);
            if self.mana + TIME_EPS >= cost {
                return true;
            }
        }
        let charges_needed = self.profile.mana_flask_charges_per_use.max(1.0);
        if self.profile.mana_flask_max_charges > 0.0
            && self.profile.mana_flask_recovery > 0.0
            && self.flask_charges + TIME_EPS >= charges_needed
        {
            self.flask_charges = (self.flask_charges - charges_needed).max(0.0);
            self.report.flask_charges_consumed += charges_needed;
            self.report.min_flask_charges_observed = self
                .report
                .min_flask_charges_observed
                .min(self.flask_charges);
            let instant = self.profile.mana_flask_recovery
                * self.profile.mana_flask_instant_fraction.clamp(0.0, 1.0);
            let over_time = (self.profile.mana_flask_recovery - instant).max(0.0);
            self.mana = (self.mana + instant).min(self.profile.max_mana.max(0.0));
            if over_time > 0.0 {
                // Reusing the flask refreshes the single effect; recovery
                // never stacks, so the delivered rate is one flask's rate.
                let duration = self.profile.mana_flask_duration_s.max(0.1);
                self.mana_flask_until_s = now_s + duration;
                self.mana_flask_rate = over_time / duration;
            }
            self.report.flask_uses = self.report.flask_uses.saturating_add(1);
        }
        self.mana + TIME_EPS >= cost
    }

    fn cast_rotation(&mut self, now_s: f64) {
        // Auxiliary producers/debuffs/triggers go first when needed.
        for index in 1..self.skills.len() {
            if self.skills[index]
                .consumes
                .contains(&CombatResource::MetaEnergy)
            {
                continue;
            }
            if self.should_cast_auxiliary(index, now_s) && self.try_cast(index, now_s) {
                return;
            }
        }

        if self.main_consumption_ready(now_s) {
            let _ = self.try_cast(0, now_s);
        }
    }

    fn should_cast_auxiliary(&self, index: usize, now_s: f64) -> bool {
        let skill = &self.skills[index];

        // Combo Finisher gate (12-Combo threshold).
        if skill.consumes.contains(&CombatResource::Combo) {
            return self.combo_count >= COMBO_FINISHER_THRESHOLD;
        }

        // Despair curse refresh when earned.
        if self.is_despair_skill(&skill.spec)
            && self.profile.earned_sources.has_despair
            && now_s + TIME_EPS >= self.despair_active_until_s
        {
            return true;
        }

        // Engulf in Darkness trigger when armed Null Traps are ready (or Impale-on-Engulf).
        if (skill.spec.is_engulf_trigger || is_engulf_skill(&skill.spec))
            && self.config.shadow_overlay.enabled
            && self.config.shadow_overlay.null_trap_engulf_enabled
            && self.profile.earned_sources.has_engulf_in_darkness
        {
            let armed = self.overlay.armed_null_traps();
            let target =
                if self.config.strict_single_hit || self.config.shadow_overlay.strict_single_hit {
                    1
                } else if self.skills[0].spec.is_trap {
                    self.config.shadow_overlay.max_null_traps.clamp(1, 3) as u32
                } else {
                    1
                };
            if armed >= target {
                return true;
            }
            let any_trap_skill = self.skills.iter().any(|s| s.spec.is_trap);
            if !any_trap_skill && self.profile.earned_sources.has_impale_on_engulf {
                return true;
            }
        }

        // Auxiliary Null Trap thrower when below trap cap.
        if skill.spec.is_trap
            && self.config.shadow_overlay.enabled
            && self.config.shadow_overlay.null_trap_engulf_enabled
            && self.profile.earned_sources.has_null_trap
            && (self.overlay.armed_null_traps() as usize)
                < self.config.shadow_overlay.max_null_traps
        {
            return true;
        }

        if skill.produces.is_empty() {
            return false;
        }

        skill.produces.iter().any(|resource| {
            if *resource == CombatResource::Mark
                && (self.profile.earned_sources.has_assassins_mark
                    || self.profile.earned_sources.has_snipers_mark)
            {
                return now_s + TIME_EPS >= self.mark_active_until_s;
            }
            if *resource == CombatResource::Combo || *resource == CombatResource::MetaEnergy {
                return false;
            }
            !self.resource_active(*resource, now_s)
        })
    }

    fn main_consumption_ready(&self, now_s: f64) -> bool {
        self.skills[0].consumes.iter().all(|resource| {
            if *resource == CombatResource::Combo {
                return self.combo_count >= COMBO_FINISHER_THRESHOLD;
            }
            self.earned_resources.contains(resource)
                || self.missing_producers.contains(resource)
                || self.resource_active(*resource, now_s)
        })
    }

    fn resource_active(&self, resource: CombatResource, now_s: f64) -> bool {
        self.resource_active_until
            .iter()
            .any(|(active, until)| *active == resource && *until > now_s)
    }

    fn try_cast(&mut self, index: usize, now_s: f64) -> bool {
        if now_s + TIME_EPS < self.skills[index].next_ready_s
            || now_s + TIME_EPS < self.busy_until_s
        {
            return false;
        }

        if self.skills[index].consumes.contains(&CombatResource::Combo)
            && self.combo_count < COMBO_FINISHER_THRESHOLD
        {
            return false;
        }

        let spec = self.skills[index].spec.clone();
        let cost = spec.mana_cost.max(0.0);
        if !self.ensure_mana_for_cost(cost, now_s) {
            if !self.skills[index].oom_hold {
                self.report.casts_attempted = self.report.casts_attempted.saturating_add(1);
                self.report.oom_events = self.report.oom_events.saturating_add(1);
                self.skills[index].oom_hold = true;
            }
            self.report.is_oom = true;
            return false;
        }

        // Threshold supports evaluate the live pool at cast time, before cost.
        let mana_at_cast = self.mana;
        self.mana -= cost;
        self.min_mana = self.min_mana.min(self.mana);

        // Life costs (Sanguimancy and similar) are paid from the life pool;
        // a cast that would exceed current life is held like an OOM hold.
        let life_cost = self.profile.life_cost_per_cast.max(0.0);
        if life_cost > 0.0 && self.profile.max_life > 0.0 {
            if self.life + TIME_EPS < life_cost {
                self.report.is_life_depleted = true;
                return false;
            }
            self.life -= life_cost;
            self.min_life = self.min_life.min(self.life);
        }

        // Flask-charge-cost skills (Concoction throws) additionally gate on
        // the Mana Flask charge pool; the cast is delayed tick-by-tick until
        // passive generation refills the pool, exactly like an OOM hold.
        let flask_cost = spec.flask_charge_cost.max(0.0);
        if flask_cost > 0.0 {
            if self.flask_charges + TIME_EPS < flask_cost {
                if !self.skills[index].flask_hold {
                    self.report.flask_starved_casts =
                        self.report.flask_starved_casts.saturating_add(1);
                    self.skills[index].flask_hold = true;
                }
                return false;
            }
            self.flask_charges = (self.flask_charges - flask_cost).max(0.0);
            self.report.flask_charges_consumed += flask_cost;
            self.report.min_flask_charges_observed = self
                .report
                .min_flask_charges_observed
                .min(self.flask_charges);
            self.skills[index].flask_hold = false;
        }

        self.report.casts_attempted = self.report.casts_attempted.saturating_add(1);
        self.report.casts_completed = self.report.casts_completed.saturating_add(1);
        self.skills[index].oom_hold = false;

        if self.skills[index].consumes.contains(&CombatResource::Combo) {
            self.combo_count = self.combo_count.saturating_sub(COMBO_FINISHER_THRESHOLD);
            self.report.combo_finisher_triggers =
                self.report.combo_finisher_triggers.saturating_add(1);
            self.mark_debuff("Combo Finisher");
        }

        let target_ws = spec.weapon_set.clamp(1, 2);
        let swap_delay = if target_ws != self.active_weapon_set {
            self.active_weapon_set = target_ws;
            self.report.weapon_swaps = self.report.weapon_swaps.saturating_add(1);
            self.profile.weapon_swap_time_s.max(0.0)
        } else {
            0.0
        };

        let aps_interval = if spec.attacks_per_second > 0.0 {
            1.0 / spec.attacks_per_second
        } else {
            spec.setup_delay_s.max(0.25)
        };
        let interval = aps_interval.max(spec.cooldown_s.max(0.0)).max(0.01);
        self.skills[index].next_ready_s = now_s + swap_delay + interval;
        self.busy_until_s = now_s + swap_delay + aps_interval.clamp(0.01, 1.0);

        // Do not credit a full cast interval when it extends past the fight
        // horizon: a cast started at t=0.95T still occupies time after T, so
        // only the fraction inside the window counts. Without this the
        // start-inclusive schedule grants a free extra cast over short windows.
        let credit = ((self.config.duration_s - now_s) / interval).clamp(0.0, 1.0);
        // Threshold supports (e.g. Zenith II) are checked at cast time from
        // the live pool, before the cost is paid.
        let damage_mult = if spec.mana_threshold_fraction > 0.0
            && spec.mana_threshold_more > 1.0
            && mana_at_cast + TIME_EPS >= spec.mana_threshold_fraction * self.profile.max_mana
        {
            spec.mana_threshold_more
        } else {
            1.0
        };
        self.pending_hits.push(PendingHit {
            skill_index: index,
            land_s: now_s + swap_delay + spec.setup_delay_s.max(0.0),
            credit,
            damage_mult,
        });
        true
    }

    fn process_pending_hits(&mut self, now_s: f64, is_downtime: bool) {
        let pending = std::mem::take(&mut self.pending_hits);
        for hit in pending {
            if hit.land_s <= now_s + TIME_EPS {
                // Hits that would land during a phase pause are lost; DoTs and
                // cooldowns still tick, but the player cannot deal hit damage.
                if !is_downtime {
                    self.apply_hit(hit.skill_index, now_s, hit.credit, hit.damage_mult);
                }
            } else {
                self.pending_hits.push(hit);
            }
        }
    }

    fn apply_hit(&mut self, index: usize, now_s: f64, credit: f64, damage_mult: f64) {
        let spec = self.skills[index].spec.clone();
        let produces = self.skills[index].produces.clone();
        let consumes = self.skills[index].consumes.clone();

        for resource in &produces {
            self.set_resource_active(*resource, now_s + RESOURCE_DURATION_S);
        }
        if produces.contains(&CombatResource::Mark)
            && (self.profile.earned_sources.has_assassins_mark
                || self.profile.earned_sources.has_snipers_mark)
        {
            self.mark_active_until_s = now_s + RESOURCE_DURATION_S;
            self.mark_debuff(if self.profile.earned_sources.has_assassins_mark {
                "Assassin's Mark"
            } else {
                "Sniper's Mark"
            });
        }
        if self.is_despair_skill(&spec) && self.profile.earned_sources.has_despair {
            self.despair_active_until_s = now_s + RESOURCE_DURATION_S;
            self.mark_debuff("Despair");
        }

        let overlap = self.effective_overlap(&spec);
        for _ in 0..overlap {
            self.apply_single_hit(&spec, &produces, &consumes, now_s, credit, damage_mult);
        }
    }

    fn apply_single_hit(
        &mut self,
        spec: &SkillActionSpec,
        produces: &[CombatResource],
        consumes: &[CombatResource],
        now_s: f64,
        credit: f64,
        damage_mult: f64,
    ) {
        if self.next_unit() >= spec.hit_chance.clamp(0.0, 1.0) {
            return;
        }
        self.report.hits_landed = self.report.hits_landed.saturating_add(1);

        if !consumes.contains(&CombatResource::Combo)
            && (produces.contains(&CombatResource::Combo)
                || self.has_combo_consumer
                || self.profile.earned_sources.has_garukhans_resolve)
        {
            self.combo_count = self.combo_count.saturating_add(1);
            if !self.has_combo_consumer
                && self.profile.earned_sources.has_garukhans_resolve
                && self.combo_count >= COMBO_FINISHER_THRESHOLD
            {
                self.combo_count = self.combo_count.saturating_sub(COMBO_FINISHER_THRESHOLD);
                self.report.combo_finisher_triggers =
                    self.report.combo_finisher_triggers.saturating_add(1);
                self.mark_debuff("Garukhan's Resolve 12-Combo");
            }
        }
        if produces.contains(&CombatResource::MetaEnergy) {
            self.meta_energy += PINNACLE_BOSS_MONSTER_POWER;
        }

        let mark_active = now_s < self.mark_active_until_s;
        // Only Assassin's Mark grants player crit bonuses; Sniper's Mark instead
        // makes the enemy take extra critical damage (already in PoB-calced hits).
        let assassin_mark_active = mark_active && self.profile.earned_sources.has_assassins_mark;
        let despair_active = now_s < self.despair_active_until_s;
        let mark_crit_chance = if assassin_mark_active {
            ASSASSINS_MARK_CRIT_CHANCE_BONUS
        } else {
            0.0
        };
        let mark_crit_mult = if assassin_mark_active {
            ASSASSINS_MARK_CRIT_MULT_BONUS
        } else {
            0.0
        };
        let crit_multiplier = (spec.crit_multiplier.max(1.0) + mark_crit_mult).max(1.0);
        let cw_stacks = self.critical_weakness_stacks(now_s);
        let cw_crit_bonus = f64::from(cw_stacks) * CRITICAL_WEAKNESS_CRIT_PER_STACK;
        let base_crit_chance = (spec.crit_chance + mark_crit_chance).clamp(0.0, 1.0);

        let base_hit_for_overlay = spec.mitigated_base_hit();
        let context = ShadowActionContext {
            time_s: now_s,
            base_hit_damage: base_hit_for_overlay,
            is_melee_hit: spec.is_melee,
            is_ambush_capable: spec.is_ambush_capable,
            is_trap_throw: spec.is_trap,
            is_engulf_trigger: spec.is_engulf_trigger || is_engulf_skill(spec),
        };
        let effects = self.action_effects(&context);

        // Calc-derived crit chances already include Bifurcated/Inevitable
        // adjustments; never re-apply them (that double-counted Garukhan builds).
        let bifurcated = !spec.crit_chance_is_final
            && (self.config.bifurcated_crit || self.profile.earned_sources.has_garukhans_resolve);
        let inevitable = !spec.crit_chance_is_final && self.config.inevitable_crit;
        let pre_roll_crit = (base_crit_chance + effects.bonus_crit_chance).clamp(0.0, 1.0);
        let crit_chance = (effective_crit_chance(pre_roll_crit, inevitable, bifurcated)
            + cw_crit_bonus)
            .clamp(0.0, 1.0);
        // Analytical expected crit: no single-rollout coin flip, so slow skills
        // cannot be farmed by lucky seeds.
        let expected_crit_mult = 1.0 + crit_chance * (crit_multiplier - 1.0);
        self.expected_crits += crit_chance;

        // The target must already be afflicted before the hit can produce a remnant.
        if let Some(remnants) = self.profile.mana_remnants
            && now_s >= self.remnant_ready_at_s
            && (now_s < self.ignite_until_s || now_s < self.shock_until_s)
            && self.next_unit() < crit_chance
        {
            self.mana = (self.mana + remnants.mana).min(self.profile.max_mana * 2.0);
            self.remnant_ready_at_s = now_s + remnants.cooldown_s;
            self.report.mana_remnants_collected += 1;
        }
        if spec.is_main_skill
            && self.profile.ignite.chance > 0.0
            && self.next_unit() < self.profile.ignite.chance
        {
            self.ignite_until_s = now_s + self.profile.ignite.duration_s;
            self.mark_debuff("Ignite");
        }

        let shock_multiplier = if now_s < self.shock_until_s {
            1.0 + self.profile.earned_sources.shock_magnitude.max(0.0) / 100.0
        } else {
            1.0
        };
        let blocked_multiplier = if self.has_blocked_consumption(spec) {
            UNSATISFIED_CONSUMER_PENALTY
        } else {
            1.0
        };
        let overlay_multiplier = if effects.hit_damage_mult > 0.0 {
            effects.hit_damage_mult
        } else {
            1.0
        };

        let pre_total = spec.total_pre_mitigation_hit();
        // Physical pre-mitigation hit feeds Bleed/Impale storage only; hit damage
        // itself uses PoB-calced post-mitigation values when present so the
        // simulator never re-mitigates against its own divergent boss numbers.
        let phys_pre_aim =
            spec.pre_mitigation_phys_hit.max(0.0) * overlay_multiplier * blocked_multiplier;
        let (phys_pre, mut hit_damage) = if spec.post_mitigation_hit_damage > 0.0 {
            let mitigated = spec.post_mitigation_hit_damage.max(0.0)
                * overlay_multiplier
                * blocked_multiplier
                * shock_multiplier;
            (phys_pre_aim, mitigated)
        } else if pre_total > 0.0 {
            let phys = phys_pre_aim;
            let chaos =
                spec.pre_mitigation_chaos_hit.max(0.0) * overlay_multiplier * blocked_multiplier;
            let ele =
                spec.pre_mitigation_ele_hit.max(0.0) * overlay_multiplier * blocked_multiplier;
            let phys_mit = if now_s < self.armour_broken_until_s {
                0.0
            } else {
                armour_mitigation(self.config.boss_armour, phys)
            };
            let chaos_mult = self.chaos_taken_multiplier(now_s, despair_active);
            let ele_res = self.config.boss_ele_res.clamp(-200.0, 90.0);
            let ele_mult = (1.0 - ele_res / 100.0).max(0.0);
            let mitigated =
                (phys * (1.0 - phys_mit) + chaos * chaos_mult + ele * ele_mult) * shock_multiplier;
            (phys, mitigated)
        } else {
            (phys_pre_aim, 0.0)
        };

        hit_damage *= expected_crit_mult * damage_mult;

        // Impale extraction happens on this hit, before the hit can add a new
        // stack. Stored damage never receives the crit multiplier again.
        let impale_damage = self.extract_impale();
        if impale_damage > 0.0 {
            self.report.impale_damage_total += impale_damage;
            self.report.total_damage += impale_damage;
            self.mark_debuff("Impale");
        }

        let hit_damage = hit_damage * credit;
        self.report.hit_damage_total += hit_damage;
        self.report.total_damage += hit_damage;

        let overlay_bonus =
            effects.shade_mimic_damage.max(0.0) + effects.trap_detonation_damage.max(0.0);
        if overlay_bonus > 0.0 {
            self.report.overlay_bonus_damage_total += overlay_bonus;
            self.report.total_damage += overlay_bonus;
        }
        self.report.total_darkness_consumed += effects.darkness_consumed.max(0.0);
        if effects.triggered_ambush {
            self.report.ambush_count = self.report.ambush_count.saturating_add(1);
        }
        if effects.traps_detonated > 0 {
            self.report.trap_detonations = self
                .report
                .trap_detonations
                .saturating_add(effects.traps_detonated);
            self.mark_debuff("Trap Detonation");
        }

        // Earned armour break accumulates against the boss armour pool.
        if self.profile.earned_sources.armour_break_per_hit > 0.0
            && self.config.boss_armour > 0.0
            && now_s >= self.armour_broken_until_s
        {
            self.armour_break += self.profile.earned_sources.armour_break_per_hit.max(0.0);
            if self.armour_break >= self.config.boss_armour {
                self.armour_break = 0.0;
                self.armour_broken_until_s = now_s + ARMOUR_BREAK_DURATION_S;
                self.mark_debuff("Fully Broken Armour");
            }
        }

        // Wither is only generated by an earned source.
        if self.profile.earned_sources.wither_stacks_per_hit > 0 {
            let stacks = self.profile.earned_sources.wither_stacks_per_hit;
            self.wither_applications.push((now_s, stacks));
            if self.wither_stacks(now_s) > 0.0 {
                self.mark_debuff("Withered");
            }
        }

        // Critical Weakness is only generated by an earned source.
        if self.profile.earned_sources.critical_weakness_per_hit > 0 {
            let stacks = self.profile.earned_sources.critical_weakness_per_hit;
            self.crit_weakness_applications.push((now_s, stacks));
            if self.critical_weakness_stacks(now_s) > 0 {
                self.mark_debuff("Critical Weakness");
            }
        }

        // Shock is an earned chance roll, refreshed to four seconds.
        if self.profile.earned_sources.shock_chance > 0.0
            && self.next_unit() < self.profile.earned_sources.shock_chance.clamp(0.0, 1.0)
        {
            self.shock_until_s = now_s + SHOCK_DURATION_S;
            self.mark_debuff("Shock");
        }

        // Immobilise buildup only exists when earned; Pinnacle Boss requires
        // `boss_immobilise_threshold * boss_immobilise_consumption_mult` (3x default).
        if self.profile.earned_sources.immobilise_buildup_per_hit > 0.0
            && self.config.shadow_overlay.immobilise_enabled
        {
            self.immobilise_buildup += self
                .profile
                .earned_sources
                .immobilise_buildup_per_hit
                .max(0.0);
            let threshold = self.config.boss_immobilise_threshold.max(1.0)
                * self.config.boss_immobilise_consumption_mult.max(1.0);
            if self.immobilise_buildup + TIME_EPS >= threshold {
                self.immobilise_buildup = 0.0;
                self.immobilised_until_s = now_s + IMMOBILISE_DURATION_S;
                self.set_resource_active(CombatResource::Immobilise, self.immobilised_until_s);
                let armed_before = self.overlay.armed_null_traps();
                let explosion = self
                    .overlay
                    .on_immobilise_trigger(base_hit_for_overlay)
                    .max(0.0);
                let armed_after = self.overlay.armed_null_traps();
                let detonated = armed_before.saturating_sub(armed_after);
                if detonated > 0 {
                    self.report.trap_detonations =
                        self.report.trap_detonations.saturating_add(detonated);
                }
                if explosion > 0.0 {
                    self.report.overlay_bonus_damage_total += explosion;
                    self.report.total_damage += explosion;
                }
                self.report.immobilise_triggers = self.report.immobilise_triggers.saturating_add(1);
                self.mark_debuff("Immobilise");
            }
        }

        // Poison uses PoE 2's 20%/s of the pre-mitigation physical+chaos hit,
        // multiplied by the crit multiplier when the triggering hit crit.
        if spec.poison_chance > 0.0 && self.next_unit() < spec.poison_chance.clamp(0.0, 1.0) {
            let crit_factor = expected_crit_mult;
            let chaos_multiplier = self.chaos_taken_multiplier(now_s, despair_active);
            let poison_source = spec.poison_source_hit() * overlay_multiplier;
            let poison_dps = poison_source
                * POISON_FRACTION_PER_S
                * spec.poison_magnitude_mult.max(0.0)
                * crit_factor
                * chaos_multiplier
                * blocked_multiplier;
            if poison_dps > 0.0 {
                self.poison
                    .add_stack(now_s, poison_dps, spec.poison_duration_s.max(0.0));
                self.mark_debuff("Poison");
            }
        }

        // Bleed uses PoE 2's 15%/s of the pre-mitigation physical hit.
        if spec.bleed_chance > 0.0
            && phys_pre > 0.0
            && self.next_unit() < spec.bleed_chance.clamp(0.0, 1.0)
        {
            let crit_factor = expected_crit_mult;
            let bleed_dps = phys_pre
                * BLEED_FRACTION_PER_S
                * spec.poison_magnitude_mult.max(0.0)
                * crit_factor
                * blocked_multiplier;
            let duration_s = spec.bleed_duration_s.max(0.0);
            if bleed_dps > 0.0 && duration_s > 0.0 {
                let candidate = BleedInstance {
                    dps: bleed_dps,
                    created_at_s: now_s,
                    expires_at_s: now_s + duration_s,
                };
                let replace = match self.active_bleed {
                    None => true,
                    Some(current) => current.expires_at_s <= now_s || candidate.dps >= current.dps,
                };
                if replace {
                    self.active_bleed = Some(candidate);
                }
                self.mark_debuff("Bleed");
            }
        }

        // Impale stores 30% of the pre-mitigation physical hit, capped at 20
        // stacks. Crit is never applied to stored extraction (no double dipping).
        let impale_cap = (spec.impale_max_stacks.clamp(1, MAX_IMPALE_STACKS as u32)) as usize;
        if spec.impale_chance > 0.0
            && phys_pre > 0.0
            && self.next_unit() < spec.impale_chance.clamp(0.0, 1.0)
        {
            self.add_impale_stack(phys_pre * IMPALE_RATIO, impale_cap);
            self.mark_debuff("Impale");
        }
        if effects.bonus_impales > 0 {
            let source_phys = if phys_pre > 0.0 {
                phys_pre
            } else if base_hit_for_overlay > 0.0 {
                base_hit_for_overlay
            } else {
                effects.trap_detonation_damage.max(0.0)
            };
            if source_phys > 0.0 {
                for _ in 0..effects.bonus_impales {
                    self.add_impale_stack(source_phys * IMPALE_RATIO, impale_cap);
                }
                self.mark_debuff("Impale");
            }
        }
    }

    fn action_effects(&mut self, context: &ShadowActionContext) -> ShadowActionEffects {
        if self.config.shadow_overlay.enabled {
            self.overlay.on_action(context)
        } else {
            ShadowActionEffects::default()
        }
    }

    fn extract_impale(&mut self) -> f64 {
        let stacks = std::mem::take(&mut self.impale_stacks);
        let mut total = 0.0;
        for mut stack in stacks {
            total += stack.stored_damage.max(0.0);
            stack.remaining_hits = stack.remaining_hits.saturating_sub(1);
            if stack.remaining_hits > 0 {
                self.impale_stacks.push(stack);
            }
        }
        total
    }

    fn add_impale_stack(&mut self, stored_damage: f64, max_stacks: usize) {
        if stored_damage <= 0.0 {
            return;
        }
        let cap = max_stacks.clamp(1, MAX_IMPALE_STACKS);
        while self.impale_stacks.len() >= cap {
            self.impale_stacks.remove(0);
        }
        self.impale_stacks.push(ImpaleStack {
            stored_damage,
            remaining_hits: cap as u32,
        });
    }

    fn wither_stacks(&mut self, now_s: f64) -> f64 {
        self.wither_applications
            .retain(|(applied, weight)| now_s - applied < WITHER_DURATION_S && *weight > 0);
        let total: f64 = self
            .wither_applications
            .iter()
            .map(|(applied, weight)| {
                let remaining = (1.0 - (now_s - applied) / WITHER_DURATION_S).clamp(0.0, 1.0);
                f64::from(*weight) * remaining
            })
            .sum();
        let cap = f64::from(self.profile.earned_sources.max_wither_stacks.max(1));
        total.clamp(0.0, cap)
    }

    fn critical_weakness_stacks(&mut self, now_s: f64) -> u32 {
        self.crit_weakness_applications.retain(|(applied, count)| {
            now_s - applied < CRITICAL_WEAKNESS_DURATION_S && *count > 0
        });
        let raw: u32 = self
            .crit_weakness_applications
            .iter()
            .map(|(_, count)| *count)
            .fold(0_u32, u32::saturating_add);
        let cap = if self.profile.earned_sources.max_critical_weakness_stacks == 0 {
            DEFAULT_MAX_CRITICAL_WEAKNESS_STACKS
        } else {
            self.profile.earned_sources.max_critical_weakness_stacks
        };
        raw.min(cap)
    }

    fn chaos_taken_multiplier(&mut self, now_s: f64, despair_active: bool) -> f64 {
        let wither_multiplier = 1.0 + WITHER_CHAOS_PER_STACK * self.wither_stacks(now_s);
        let base_res = self.config.boss_chaos_res.clamp(-200.0, 90.0);
        let effective_res = if despair_active {
            (base_res - DESPAIR_CHAOS_RES_REDUCTION).clamp(-200.0, 90.0)
        } else {
            base_res
        };
        let res_multiplier = (1.0 - effective_res / 100.0).max(0.0);
        (wither_multiplier * res_multiplier).max(0.0)
    }

    fn has_blocked_consumption(&self, spec: &SkillActionSpec) -> bool {
        spec.consumes
            .iter()
            .any(|resource| self.missing_producers.contains(resource))
    }

    fn set_resource_active(&mut self, resource: CombatResource, until_s: f64) {
        if let Some(entry) = self
            .resource_active_until
            .iter_mut()
            .find(|(active, _)| *active == resource)
        {
            entry.1 = entry.1.max(until_s);
        } else {
            self.resource_active_until.push((resource, until_s));
        }
    }

    fn mark_debuff(&mut self, name: &str) {
        if !self.debuffs.iter().any(|existing| existing == name) {
            self.debuffs.push(name.to_string());
        }
    }

    fn is_downtime(&self, time_s: f64) -> bool {
        self.config
            .downtime_windows
            .iter()
            .any(|window| time_s >= window.start_s && time_s < window.end_s)
    }

    fn is_despair_skill(&self, spec: &SkillActionSpec) -> bool {
        let haystack = format!("{} {}", spec.name, spec.tags.join(" ")).to_ascii_lowercase();
        haystack.contains("despair")
    }

    fn effective_overlap(&self, spec: &SkillActionSpec) -> u32 {
        if self.config.strict_single_hit || self.config.shadow_overlay.strict_single_hit {
            1
        } else {
            spec.overlap_count.max(1)
        }
    }

    fn raw_sheet_dps(&self) -> f64 {
        let spec = &self.profile.main_skill;
        let bifurcated = !spec.crit_chance_is_final
            && (self.config.bifurcated_crit || self.profile.earned_sources.has_garukhans_resolve);
        let crit_chance = effective_crit_chance(
            spec.crit_chance.clamp(0.0, 1.0),
            !spec.crit_chance_is_final && self.config.inevitable_crit,
            bifurcated,
        );
        let crit_multiplier = 1.0 + crit_chance * (spec.crit_multiplier.max(1.0) - 1.0);
        spec.mitigated_base_hit()
            * spec.hit_chance.clamp(0.0, 1.0)
            * f64::from(self.effective_overlap(spec))
            * crit_multiplier
            * spec.attacks_per_second.max(0.0)
            + self.profile.ignite.sheet_dps
    }

    fn add_poison_damage(&mut self, damage: f64) {
        if damage <= 0.0 {
            return;
        }
        self.report.poison_damage_total += damage;
        self.report.total_damage += damage;
    }

    fn add_bleed_damage(&mut self, damage: f64) {
        if damage <= 0.0 {
            return;
        }
        self.report.bleed_damage_total += damage;
        self.report.total_damage += damage;
    }

    fn finalise(&mut self, duration_s: f64) -> SimReport {
        let divisor = duration_s.max(1e-9);
        self.report.duration_s = duration_s;
        self.report.total_damage = self.report.hit_damage_total
            + self.report.poison_damage_total
            + self.report.bleed_damage_total
            + self.report.ignite_damage_total
            + self.report.impale_damage_total
            + self.report.overlay_bonus_damage_total;
        self.report.effective_dps = self.report.total_damage / divisor;
        self.report.crits_landed = self.expected_crits.round().max(0.0) as u32;
        self.report.sheet_dps = self.raw_sheet_dps();
        self.report.cadence_efficiency = if self.report.sheet_dps > 0.0 {
            self.report.effective_dps / self.report.sheet_dps
        } else {
            0.0
        };
        self.report.min_mana_observed = self.min_mana;
        self.report.average_active_poison_stacks = if self.poison_stack_sample_count > 0 {
            self.poison_stack_samples / f64::from(self.poison_stack_sample_count)
        } else {
            0.0
        };
        self.report.peak_poison_dps = self.poison.peak_dps();
        self.report.active_debuffs_used = self.debuffs.clone();
        self.report.cadence = self.cadence.clone();
        self.report.clone()
    }
}

fn is_engulf_skill(spec: &SkillActionSpec) -> bool {
    spec.name.to_ascii_lowercase().contains("engulf")
}

/// Effective crit chance after the configured PoE 2 crit mechanics.
///
/// `base_p` is a probability in `[0, 1]`, not a percentage.
#[must_use]
pub fn effective_crit_chance(base_p: f64, inevitable: bool, bifurcated: bool) -> f64 {
    let p = base_p.clamp(0.0, 1.0);
    match (inevitable, bifurcated) {
        (true, true) => pob_calc::combined_inevitable_bifurcated_crit(p),
        (true, false) => pob_calc::inevitable_crit_chance(p),
        (false, true) => pob_calc::bifurcated_crit_chance(p),
        (false, false) => p,
    }
}

/// Physical damage mitigation from enemy armour in `[0, 0.9]`.
#[must_use]
pub fn armour_mitigation(armour: f64, physical_hit: f64) -> f64 {
    if armour <= 0.0 {
        return 0.0;
    }
    let hit = physical_hit.max(1.0);
    (armour / (armour + ARMOUR_RATIO * hit)).clamp(0.0, 0.9)
}

/// Run the 12-second discrete-event Pinnacle Boss simulation.
#[must_use]
pub fn simulate_boss(profile: &SimBuildProfile, config: &SimConfig) -> SimReport {
    BossSimulator::new(config.clone(), profile.clone()).run()
}

/// Run one fight with the supplied config and profile.
#[must_use]
pub fn simulate(config: &SimConfig, profile: &SimBuildProfile) -> SimReport {
    simulate_boss(profile, config)
}

/// Run one fight with the default Pinnacle Boss configuration.
#[must_use]
pub fn simulate_build(profile: &SimBuildProfile) -> SimReport {
    simulate_boss(profile, &SimConfig::default())
}

/// Recover the calc `DPS` multiplier (e.g. Unleash seals) from the output
/// identity `total_dps = average_damage x hit_speed x dps_multiplier` so the
/// simulator's sheet DPS matches the calculator's total.
fn dps_multiplier_from_output(output: &CalcOutput) -> f64 {
    let hit_speed = if output.hit_speed > 0.0 {
        output.hit_speed
    } else {
        output.speed
    };
    if output.average_damage > 0.0 && hit_speed > 0.0 && output.total_dps > 0.0 {
        (output.total_dps / (output.average_damage * hit_speed)).clamp(0.0, 16.0)
    } else {
        1.0
    }
}

/// Convert a `pob-calc` output and build input into a [`SimBuildProfile`].
#[must_use]
pub fn profile_from_calc_output(
    output: &CalcOutput,
    input: &CalcBuildInput,
    earned: EarnedSources,
) -> SimBuildProfile {
    let name = if input.main_skill.skill_id.is_empty() {
        String::from("Main Skill")
    } else {
        input.main_skill.skill_id.clone()
    };
    let lower = name.to_ascii_lowercase();
    // Concoction skills are thrown projectiles, not traps or melee skills.
    let is_concoction = lower.contains("concoction");
    let is_trap = !is_concoction && lower.contains("trap");
    let is_engulf_trigger = lower.contains("engulf");
    let is_melee = !is_trap && !is_concoction && !lower.contains("bow") && !lower.contains("spell");

    let hit_chance = (output.hit_chance / 100.0).clamp(0.0, 1.0);
    let crit_chance = (output.crit_chance / 100.0).clamp(0.0, 1.0);
    let crit_multiplier = output.crit_multiplier.max(1.0);
    let expected_crit = 1.0 + crit_chance * (crit_multiplier - 1.0);
    let dps_multiplier = dps_multiplier_from_output(output);
    let post_mit_non_crit = if hit_chance > 0.0 && expected_crit > 0.0 {
        (output.average_damage / (hit_chance * expected_crit)).max(0.0)
    } else {
        output.average_damage.max(0.0)
    } * dps_multiplier;

    let pre_mitigation_phys_hit = output.phys_non_crit_hit.max(0.0) * dps_multiplier;
    let pre_mitigation_chaos_hit =
        ((output.poison_source_non_crit_hit - output.phys_non_crit_hit).max(0.0)) * dps_multiplier;
    let pre_mitigation_ele_hit =
        ((output.pre_mitigation_non_crit_hit - output.poison_source_non_crit_hit).max(0.0))
            * dps_multiplier;

    let poison_chance = if output.poison_chance > 0.0 {
        (output.poison_chance / 100.0).clamp(0.0, 1.0)
    } else if output.poison_dps > 0.0 {
        1.0
    } else {
        0.0
    };
    let bleed_chance = if output.bleed_chance > 0.0 {
        (output.bleed_chance / 100.0).clamp(0.0, 1.0)
    } else if output.bleed_dps > 0.0 {
        1.0
    } else {
        0.0
    };
    let impale_chance = if output.impale_chance > 0.0 {
        (output.impale_chance / 100.0).clamp(0.0, 1.0)
    } else if output.impale_dps > 0.0 {
        1.0
    } else {
        0.0
    };
    let duration_mult = if output.duration_mult > 0.0 {
        output.duration_mult
    } else {
        1.0
    };
    let magnitude_mult = if output.ailment_magnitude_mult > 0.0 {
        output.ailment_magnitude_mult
    } else {
        1.0
    };

    let mut tags = Vec::new();
    if is_melee {
        tags.push(String::from("Melee"));
    }
    if is_trap {
        tags.push(String::from("Trap"));
    }
    if is_concoction {
        tags.push(String::from("Projectile"));
    }

    let main_skill = SkillActionSpec {
        name,
        is_main_skill: true,
        is_melee,
        is_trap,
        is_ambush_capable: is_melee,
        is_engulf_trigger,
        attacks_per_second: if output.hit_speed > 0.0 {
            output.hit_speed
        } else {
            output.speed
        }
        .max(0.0),
        mana_cost: output.mana_cost.max(0.0),
        mana_threshold_more: output.mana_threshold_more,
        mana_threshold_fraction: output.mana_threshold_fraction,
        flask_charge_cost: output.flask_charge_cost_per_cast.max(0.0),
        cooldown_s: 0.0,
        setup_delay_s: if is_trap { 0.4 } else { 0.0 },
        overlap_count: 1,
        pre_mitigation_phys_hit,
        pre_mitigation_chaos_hit,
        pre_mitigation_ele_hit,
        post_mitigation_hit_damage: post_mit_non_crit,
        hit_chance,
        crit_chance,
        crit_chance_is_final: true,
        crit_multiplier,
        poison_chance,
        poison_duration_s: 2.0 * duration_mult,
        poison_magnitude_mult: magnitude_mult,
        poison_max_stacks: if poison_chance > 0.0 { 10 } else { 1 },
        bleed_chance,
        bleed_duration_s: 5.0 * duration_mult,
        impale_chance,
        impale_max_stacks: MAX_IMPALE_STACKS as u32,
        weapon_set: input.effective_weapon_set(),
        tags,
        produces: Vec::new(),
        consumes: Vec::new(),
    };

    SimBuildProfile {
        main_skill,
        auxiliary_skills: Vec::new(),
        max_mana: output.mana.max(0.0),
        mana_regen_per_s: output.mana_regen.max(0.0),
        max_life: output.life.max(0.0),
        life_cost_per_cast: output.life_cost.max(0.0),
        life_recovery_per_s: output.life_recovery,
        life_degen_per_s: output.life_degen,
        ignite: output.ignite,
        movement_speed_inc: 0.0,
        aoe_radius_mult: 1.0,
        chains_or_pierces: 0,
        earned_sources: earned,
        weapon_swap_time_s: 0.25,
        mana_flask_max_charges: output.mana_flask_max_charges.max(0.0),
        mana_flask_charges_per_use: output.mana_flask_charges_per_use.max(0.0),
        mana_flask_recovery: output.mana_flask_recovery.max(0.0),
        flask_charges_per_s: output.flask_charges_per_s.max(0.0),
        mana_flask_duration_s: output.mana_flask_duration,
        mana_flask_instant_fraction: output.mana_flask_instant_fraction,
        ..SimBuildProfile::default()
    }
}

/// Convert a resolved `pob-calc` snapshot + output into a [`SimBuildProfile`].
#[must_use]
pub fn from_calc_output(
    snapshot: &CalcSnapshot,
    output: &CalcOutput,
    earned_sources: EarnedSources,
) -> SimBuildProfile {
    SimBuildProfile::from_calc_output(snapshot, output, earned_sources)
}

impl SimBuildProfile {
    /// Convert a resolved calculator snapshot and output into a simulator profile.
    ///
    /// This is the one-call bridge from `pob-calc` into `pob-sim`. Auxiliary
    /// producer skills can be appended afterwards; the main skill's damage,
    /// crit, speed, ailments, and mana values come directly from `CalcOutput`.
    #[must_use]
    pub fn from_calc_output(
        snapshot: &CalcSnapshot,
        output: &CalcOutput,
        mut earned_sources: EarnedSources,
    ) -> Self {
        // Elemental Focus (CannotShock) removes shock uptime and effect even
        // when a mark or other earned source would otherwise provide it.
        if !output.can_inflict_shock {
            earned_sources.shock_chance = 0.0;
            earned_sources.shock_magnitude = 0.0;
        }
        let is_trap = snapshot.skill.is_trap;
        let hit_chance = (output.hit_chance / 100.0).clamp(0.0, 1.0);
        let crit_chance = (output.crit_chance / 100.0).clamp(0.0, 1.0);
        let crit_multiplier = output.crit_multiplier.max(1.0);
        let expected_crit = 1.0 + crit_chance * (crit_multiplier - 1.0);
        let dps_multiplier = dps_multiplier_from_output(output);
        let post_mit_non_crit = (if hit_chance > 0.0 && expected_crit > 0.0 {
            (output.average_damage / (hit_chance * expected_crit)).max(0.0)
        } else {
            output.average_damage.max(0.0)
        }) * dps_multiplier;

        let pre_mitigation_phys_hit = output.phys_non_crit_hit.max(0.0) * dps_multiplier;
        let pre_mitigation_chaos_hit =
            ((output.poison_source_non_crit_hit - output.phys_non_crit_hit).max(0.0))
                * dps_multiplier;
        let pre_mitigation_ele_hit =
            ((output.pre_mitigation_non_crit_hit - output.poison_source_non_crit_hit).max(0.0))
                * dps_multiplier;

        let poison_chance = if output.poison_chance > 0.0 {
            (output.poison_chance / 100.0).clamp(0.0, 1.0)
        } else if output.poison_dps > 0.0 {
            1.0
        } else {
            0.0
        };
        let bleed_chance = if output.bleed_chance > 0.0 {
            (output.bleed_chance / 100.0).clamp(0.0, 1.0)
        } else if output.bleed_dps > 0.0 {
            1.0
        } else {
            0.0
        };
        let impale_chance = if output.impale_chance > 0.0 {
            (output.impale_chance / 100.0).clamp(0.0, 1.0)
        } else if output.impale_dps > 0.0 {
            1.0
        } else {
            0.0
        };
        let duration_mult = if output.duration_mult > 0.0 {
            output.duration_mult
        } else {
            1.0
        };
        let magnitude_mult = if output.ailment_magnitude_mult > 0.0 {
            output.ailment_magnitude_mult
        } else {
            1.0
        };

        let tags = skill_tags(snapshot);
        let main_skill = SkillActionSpec {
            name: snapshot.skill.name.clone(),
            is_main_skill: true,
            is_melee: snapshot.skill.is_melee,
            is_trap,
            is_ambush_capable: snapshot.skill.is_melee,
            is_engulf_trigger: snapshot.skill.name.to_ascii_lowercase().contains("engulf"),
            attacks_per_second: if output.hit_speed > 0.0 {
                output.hit_speed
            } else {
                output.speed
            }
            .max(0.0),
            mana_cost: output.mana_cost.max(0.0),
            mana_threshold_more: output.mana_threshold_more,
            mana_threshold_fraction: output.mana_threshold_fraction,
            flask_charge_cost: output.flask_charge_cost_per_cast.max(0.0),
            cooldown_s: 0.0,
            setup_delay_s: if is_trap {
                snapshot.skill.cast_time.max(0.0)
            } else {
                0.0
            },
            overlap_count: 1,
            pre_mitigation_phys_hit,
            pre_mitigation_chaos_hit,
            pre_mitigation_ele_hit,
            post_mitigation_hit_damage: post_mit_non_crit,
            hit_chance,
            crit_chance,
            crit_chance_is_final: true,
            crit_multiplier,
            poison_chance,
            poison_duration_s: 2.0 * duration_mult,
            poison_magnitude_mult: magnitude_mult,
            poison_max_stacks: if poison_chance > 0.0 { 10 } else { 1 },
            bleed_chance,
            bleed_duration_s: 5.0 * duration_mult,
            impale_chance,
            impale_max_stacks: MAX_IMPALE_STACKS as u32,
            weapon_set: 1,
            tags,
            produces: Vec::new(),
            consumes: Vec::new(),
        };

        Self {
            main_skill,
            auxiliary_skills: Vec::new(),
            max_mana: output.mana.max(0.0),
            mana_regen_per_s: output.mana_regen.max(0.0),
            max_life: output.life.max(0.0),
            life_cost_per_cast: output.life_cost.max(0.0),
            life_recovery_per_s: output.life_recovery,
            life_degen_per_s: output.life_degen,
            ignite: output.ignite,
            mana_remnants: snapshot.mana_remnants,
            movement_speed_inc: 0.0,
            aoe_radius_mult: 1.0,
            chains_or_pierces: 0,
            earned_sources,
            weapon_swap_time_s: 0.25,
            mana_flask_max_charges: output.mana_flask_max_charges.max(0.0),
            mana_flask_charges_per_use: output.mana_flask_charges_per_use.max(0.0),
            mana_flask_recovery: output.mana_flask_recovery.max(0.0),
            flask_charges_per_s: output.flask_charges_per_s.max(0.0),
            mana_flask_duration_s: output.mana_flask_duration,
            mana_flask_instant_fraction: output.mana_flask_instant_fraction,
            ..Self::default()
        }
    }
}

fn skill_tags(snapshot: &CalcSnapshot) -> Vec<String> {
    let mut tags = Vec::new();
    if snapshot.skill.is_attack {
        tags.push(String::from("Attack"));
    }
    if snapshot.skill.is_spell {
        tags.push(String::from("Spell"));
    }
    if snapshot.skill.is_melee {
        tags.push(String::from("Melee"));
    }
    if snapshot.skill.is_projectile {
        tags.push(String::from("Projectile"));
    }
    if snapshot.skill.is_trap {
        tags.push(String::from("Trap"));
    }
    tags
}

#[cfg(test)]
mod tests {
    use super::{ASSASSINS_MARK_CRIT_MULT_BONUS, BossSimulator, effective_crit_chance, simulate};
    use crate::types::{
        CombatResource, DowntimeWindow, EarnedSources, SimBuildProfile, SimConfig, SkillActionSpec,
    };

    fn skill(name: &str, tags: &[&str]) -> SkillActionSpec {
        SkillActionSpec {
            name: name.to_string(),
            tags: tags.iter().map(|tag| (*tag).to_string()).collect(),
            pre_mitigation_phys_hit: 0.0,
            pre_mitigation_chaos_hit: 100.0,
            pre_mitigation_ele_hit: 0.0,
            post_mitigation_hit_damage: 100.0,
            crit_chance: 0.0,
            crit_multiplier: 2.0,
            hit_chance: 1.0,
            attacks_per_second: 5.0,
            mana_cost: 0.0,
            is_melee: tags.contains(&"Melee"),
            is_trap: tags.contains(&"Trap"),
            is_ambush_capable: false,
            poison_duration_s: 2.0,
            poison_max_stacks: 10,
            ..SkillActionSpec::default()
        }
    }

    fn profile(main: SkillActionSpec, earned: EarnedSources) -> SimBuildProfile {
        SimBuildProfile {
            main_skill: main,
            auxiliary_skills: Vec::new(),
            max_mana: 1000.0,
            mana_regen_per_s: 100.0,
            movement_speed_inc: 0.0,
            aoe_radius_mult: 1.0,
            chains_or_pierces: 0,
            earned_sources: earned,
            weapon_swap_time_s: 0.25,
            ..SimBuildProfile::default()
        }
    }

    fn config() -> SimConfig {
        SimConfig::default()
    }

    #[test]
    fn detects_out_of_mana_and_delays_casts() {
        let mut main = skill("Mana Hungry Strike", &["Attack", "Melee"]);
        main.mana_cost = 20.0;
        main.attacks_per_second = 10.0;
        let mut build = profile(main, EarnedSources::default());
        build.max_mana = 30.0;
        build.mana_regen_per_s = 1.0;

        let report = simulate(&config(), &build);
        assert!(report.is_oom);
        assert!(report.oom_events > 0);
        assert!(report.min_mana_observed < 30.0);
        assert!(report.casts_completed > 0);
        assert!(report.casts_attempted > report.casts_completed);

        let mut generous = build.clone();
        generous.max_mana = 10_000.0;
        let rich = simulate(&config(), &generous);
        assert!(!rich.is_oom);
        assert!(rich.casts_completed > report.casts_completed);
    }

    #[test]
    fn arming_and_cooldown_penalise_gated_traps_against_sheet_dps() {
        let mut melee = skill("Flurry", &["Attack", "Melee"]);
        melee.attacks_per_second = 6.0;
        let fast = simulate(&config(), &profile(melee, EarnedSources::default()));

        let mut trap = skill("Volcanic Fissure", &["Attack", "Trap", "Slam"]);
        trap.attacks_per_second = 1.0;
        trap.setup_delay_s = 1.2;
        trap.cooldown_s = 2.0;
        trap.pre_mitigation_chaos_hit = 600.0;
        let slow = simulate(&config(), &profile(trap, EarnedSources::default()));

        assert!(fast.effective_dps > slow.effective_dps);
        assert!(slow.cadence_efficiency < 0.75);
        assert!(slow.cadence.effective_cycle_time_s > fast.cadence.effective_cycle_time_s);
    }

    #[test]
    fn kiting_downtime_stops_hits_but_not_poison() {
        let mut main = skill("Venom Strike", &["Attack", "Melee"]);
        main.attacks_per_second = 4.0;
        main.poison_chance = 1.0;
        main.pre_mitigation_chaos_hit = 100.0;
        main.poison_duration_s = 10.0;
        main.poison_max_stacks = 20;

        let build = profile(main, EarnedSources::default());
        let open = simulate(&config(), &build);

        let mut kiting = config();
        kiting.downtime_windows = vec![DowntimeWindow {
            start_s: 4.0,
            end_s: 7.0,
        }];
        let paused = simulate(&kiting, &build);

        assert!(paused.hit_damage_total < open.hit_damage_total);
        assert!(paused.poison_damage_total > 0.0);
        assert!(paused.poison_damage_total > open.poison_damage_total * 0.6);
        assert!(paused.total_damage < open.total_damage);
    }

    #[test]
    fn unearned_shock_is_never_applied() {
        let main = skill("Spark", &["Spell"]);
        let without = simulate(&config(), &profile(main.clone(), EarnedSources::default()));
        let earned = EarnedSources {
            shock_chance: 1.0,
            shock_magnitude: 40.0,
            ..EarnedSources::default()
        };
        let with = simulate(&config(), &profile(main, earned));

        assert!(
            !without
                .active_debuffs_used
                .iter()
                .any(|name| name == "Shock")
        );
        assert!(with.active_debuffs_used.iter().any(|name| name == "Shock"));
        assert!(with.total_damage > without.total_damage);
    }

    #[test]
    fn unearned_wither_never_stacks() {
        let mut main = skill("Blight", &["Spell", "Chaos"]);
        main.poison_chance = 1.0;
        main.pre_mitigation_chaos_hit = 100.0;
        main.poison_duration_s = 5.0;

        let without = simulate(&config(), &profile(main.clone(), EarnedSources::default()));
        assert!(
            !without
                .active_debuffs_used
                .iter()
                .any(|name| name == "Withered")
        );

        let earned = EarnedSources {
            wither_stacks_per_hit: 1,
            max_wither_stacks: 6,
            ..EarnedSources::default()
        };
        let with = simulate(&config(), &profile(main, earned));
        assert!(
            with.active_debuffs_used
                .iter()
                .any(|name| name == "Withered")
        );
        assert!(with.poison_damage_total > without.poison_damage_total);
    }

    #[test]
    fn unearned_critical_weakness_is_never_applied() {
        let mut main = skill("Precision Strike", &["Attack", "Melee"]);
        main.crit_chance = 0.20;
        main.crit_multiplier = 3.0;
        main.attacks_per_second = 10.0;

        let without = simulate(&config(), &profile(main.clone(), EarnedSources::default()));
        assert!(
            !without
                .active_debuffs_used
                .iter()
                .any(|name| name == "Critical Weakness")
        );

        let earned = EarnedSources {
            critical_weakness_per_hit: 2,
            max_critical_weakness_stacks: 20,
            ..EarnedSources::default()
        };
        let with = simulate(&config(), &profile(main, earned));
        assert!(
            with.active_debuffs_used
                .iter()
                .any(|name| name == "Critical Weakness")
        );
        assert!(with.crits_landed > without.crits_landed);
    }

    #[test]
    fn assassins_mark_requires_an_earned_cast() {
        let mut main = skill("Shadow Strike", &["Attack", "Melee"]);
        main.crit_chance = 1.0;
        main.crit_multiplier = 2.0;

        let earned = EarnedSources {
            has_assassins_mark: true,
            ..EarnedSources::default()
        };
        let uncast = simulate(&config(), &profile(main.clone(), earned.clone()));

        let mut build = profile(main, earned);
        let mut mark = skill("Assassin's Mark", &["Spell", "Mark"]);
        mark.pre_mitigation_chaos_hit = 0.0;
        mark.post_mitigation_hit_damage = 0.0;
        mark.attacks_per_second = 0.0;
        mark.cooldown_s = 4.0;
        mark.setup_delay_s = 0.2;
        build.auxiliary_skills.push(mark);
        let cast = simulate(&config(), &build);

        assert!(
            !uncast
                .active_debuffs_used
                .iter()
                .any(|name| name == "Assassin's Mark")
        );
        assert!(
            cast.active_debuffs_used
                .iter()
                .any(|name| name == "Assassin's Mark")
        );
        let expected_ratio = (2.0 + ASSASSINS_MARK_CRIT_MULT_BONUS) / 2.0;
        assert!(cast.hit_damage_total >= uncast.hit_damage_total * expected_ratio * 0.8);
    }

    #[test]
    fn despair_requires_an_earned_cast_and_boosts_chaos_damage() {
        let mut main = skill("Chaos Bolt", &["Spell", "Chaos"]);
        main.pre_mitigation_chaos_hit = 100.0;
        // Exercise the synthetic pre-mitigation channel path (calc-derived
        // profiles carry post-mitigation hits and bypass it).
        main.post_mitigation_hit_damage = 0.0;

        let mut cfg = config();
        cfg.boss_chaos_res = 30.0;

        let without = simulate(&cfg, &profile(main.clone(), EarnedSources::default()));
        assert!(!without.active_debuffs_used.iter().any(|n| n == "Despair"));

        let mut build = profile(
            main,
            EarnedSources {
                has_despair: true,
                ..EarnedSources::default()
            },
        );
        let mut despair = skill("Despair", &["Spell", "Curse", "Chaos"]);
        despair.pre_mitigation_chaos_hit = 0.0;
        despair.post_mitigation_hit_damage = 0.0;
        despair.attacks_per_second = 2.0;
        despair.cooldown_s = 4.0;
        build.auxiliary_skills.push(despair);

        let with = simulate(&cfg, &build);
        assert!(with.active_debuffs_used.iter().any(|n| n == "Despair"));
        assert!(with.hit_damage_total > without.hit_damage_total);
    }

    #[test]
    fn weapon_set_swap_incurs_time_penalty() {
        let mut main = skill("Main Slash", &["Attack", "Melee"]);
        main.consumes = vec![CombatResource::Mark];
        main.weapon_set = 1;

        let mut mark = skill("Assassin's Mark", &["Spell", "Mark"]);
        mark.pre_mitigation_chaos_hit = 0.0;
        mark.post_mitigation_hit_damage = 0.0;
        mark.attacks_per_second = 2.0;
        mark.cooldown_s = 2.0;
        mark.weapon_set = 1;

        let earned = EarnedSources {
            has_assassins_mark: true,
            ..EarnedSources::default()
        };
        let mut same_ws = profile(main.clone(), earned.clone());
        same_ws.auxiliary_skills.push(mark.clone());

        let mut diff_ws = profile(main, earned);
        mark.weapon_set = 2;
        diff_ws.auxiliary_skills.push(mark);
        diff_ws.weapon_swap_time_s = 0.35;

        let same_report = simulate(&config(), &same_ws);
        let diff_report = simulate(&config(), &diff_ws);

        assert_eq!(same_report.weapon_swaps, 0);
        assert!(diff_report.weapon_swaps > 0);
        assert!(diff_report.casts_completed < same_report.casts_completed);
        assert!(diff_report.effective_dps < same_report.effective_dps);
    }

    #[test]
    fn missing_producer_blocks_consumption_with_a_strict_penalty() {
        let mut main = skill("Shatter Palm", &["Attack", "Melee", "Cold"]);
        main.consumes = vec![CombatResource::Freeze];
        let blocked = simulate(&config(), &profile(main.clone(), EarnedSources::default()));

        main.consumes.clear();
        let unblocked = simulate(&config(), &profile(main, EarnedSources::default()));
        assert!(
            (blocked.hit_damage_total * 2.0 - unblocked.hit_damage_total).abs()
                < unblocked.hit_damage_total * 0.01
        );
    }

    #[test]
    fn impale_caps_at_20_and_does_not_double_dip_crit_multiplier() {
        let mut main = skill("Impale Strike", &["Attack", "Melee"]);
        main.pre_mitigation_phys_hit = 100.0;
        main.pre_mitigation_chaos_hit = 0.0;
        main.impale_chance = 1.0;
        main.impale_max_stacks = 20;
        main.crit_chance = 0.0;
        let mut cfg = config();
        cfg.boss_armour = 0.0;
        let non_crit = simulate(&cfg, &profile(main.clone(), EarnedSources::default()));

        main.crit_chance = 1.0;
        main.crit_multiplier = 4.0;
        let crit = simulate(&cfg, &profile(main, EarnedSources::default()));

        assert!((crit.impale_damage_total - non_crit.impale_damage_total).abs() < 1e-6);
        assert!(crit.hit_damage_total > non_crit.hit_damage_total);
    }

    #[test]
    fn fully_broken_armour_removes_physical_mitigation() {
        let mut main = skill("Crushing Blow", &["Attack", "Melee"]);
        main.pre_mitigation_phys_hit = 1000.0;
        main.pre_mitigation_chaos_hit = 0.0;
        main.post_mitigation_hit_damage = 0.0;

        let unbroken = simulate(&config(), &profile(main.clone(), EarnedSources::default()));
        let earned = EarnedSources {
            armour_break_per_hit: 9000.0,
            ..EarnedSources::default()
        };
        let broken = simulate(&config(), &profile(main, earned));

        assert!(
            broken
                .active_debuffs_used
                .iter()
                .any(|name| name == "Fully Broken Armour")
        );
        assert!(broken.hit_damage_total > unbroken.hit_damage_total * 1.3);
    }

    #[test]
    fn immobilise_respects_3x_boss_consumption_mult_and_overlay_flag() {
        let main = skill("Bind", &["Attack", "Melee"]);
        let unearned = simulate(&config(), &profile(main.clone(), EarnedSources::default()));
        assert_eq!(unearned.immobilise_triggers, 0);

        let earned = EarnedSources {
            immobilise_buildup_per_hit: 60.0,
            ..EarnedSources::default()
        };
        let mut cfg_boss = config();
        cfg_boss.boss_immobilise_threshold = 100.0;
        cfg_boss.boss_immobilise_consumption_mult = 3.0;
        cfg_boss.shadow_overlay.immobilise_enabled = true;
        let boss_report = simulate(&cfg_boss, &profile(main.clone(), earned.clone()));
        assert!(boss_report.immobilise_triggers > 0);

        let mut cfg_normal = cfg_boss.clone();
        cfg_normal.boss_immobilise_consumption_mult = 1.0;
        let normal_report = simulate(&cfg_normal, &profile(main.clone(), earned.clone()));
        assert!(normal_report.immobilise_triggers > boss_report.immobilise_triggers * 2);

        let mut disabled = cfg_boss;
        disabled.shadow_overlay.immobilise_enabled = false;
        let without = simulate(&disabled, &profile(main, earned));
        assert_eq!(without.immobilise_triggers, 0);
    }

    #[test]
    fn strict_single_hit_clamps_overlapping_traps() {
        let mut main = skill("Cluster Trap", &["Attack", "Trap"]);
        main.overlap_count = 4;
        main.attacks_per_second = 2.0;
        let normal = simulate(&config(), &profile(main.clone(), EarnedSources::default()));

        let mut strict = config();
        strict.strict_single_hit = true;
        let single = simulate(&strict, &profile(main, EarnedSources::default()));
        assert!(single.hit_damage_total < normal.hit_damage_total * 0.5);
    }

    #[test]
    fn top_n_crit_fished_poison_beats_naive_scaling() {
        let mut main = skill("Poison Dart", &["Attack", "Projectile", "Chaos"]);
        main.attacks_per_second = 10.0;
        main.crit_chance = 0.5;
        main.crit_multiplier = 2.5;
        main.poison_chance = 1.0;
        main.pre_mitigation_chaos_hit = 100.0;
        main.poison_duration_s = 2.0;
        main.poison_max_stacks = 10;

        let report = simulate(&config(), &profile(main, EarnedSources::default()));
        // Analytical crit: 10 stacks x 20 dps x expected 1.75 crit multiplier = 350 DPS.
        assert!(
            (report.peak_poison_dps - 350.0).abs() < 1.0,
            "peak {} should match analytical crit scaling",
            report.peak_poison_dps
        );
        assert!(report.average_active_poison_stacks <= 10.0);
    }

    #[test]
    fn inevitable_and_bifurcated_use_the_closed_form() {
        for base in [0.0, 0.2, 0.4, 0.5, 0.75, 1.0] {
            assert!((effective_crit_chance(base, false, false) - base).abs() < 1e-12);
            assert!(
                (effective_crit_chance(base, true, false) - pob_calc::inevitable_crit_chance(base))
                    .abs()
                    < 1e-12
            );
            assert!(
                (effective_crit_chance(base, false, true) - pob_calc::bifurcated_crit_chance(base))
                    .abs()
                    < 1e-12
            );
            assert!(
                (effective_crit_chance(base, true, true)
                    - pob_calc::combined_inevitable_bifurcated_crit(base))
                .abs()
                    < 1e-12
            );
        }
    }

    #[test]
    fn deterministic_seed_reproduces_the_same_report() {
        let mut main = skill("Crit Strike", &["Attack", "Melee"]);
        main.crit_chance = 0.3;
        main.poison_chance = 0.5;
        main.pre_mitigation_chaos_hit = 50.0;
        let build = profile(main, EarnedSources::default());
        let first = simulate(&config(), &build);
        let second = simulate(&config(), &build);
        assert_eq!(first, second);

        let simulator = BossSimulator::new(config(), build);
        assert!(simulator.cadence().effective_cycle_time_s > 0.0);
    }
}
