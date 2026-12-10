//! Top-N crit-fished poison tracking.
//!
//! PoE 2 poisons stack, but only the strongest handful of stacks matter in a
//! realistic fight. A fast-hitting build rolls many poison chances per second,
//! so its *best* active stacks are naturally crit-fished: the retained top-N
//! distribution is much stronger than `average stack DPS × N`. This tracker
//! keeps individual instances, drops expired ones, and integrates only the
//! highest-DPS active stacks.

/// One active poison application.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoisonInstance {
    /// Damage per second while the stack is active.
    pub dps: f64,
    /// Absolute time the stack was applied.
    pub created_at_s: f64,
    /// Absolute time the stack expires.
    pub expires_at_s: f64,
}

impl PoisonInstance {
    /// Remaining duration at `time_s`, clamped to zero.
    #[must_use]
    pub fn remaining_s(&self, time_s: f64) -> f64 {
        (self.expires_at_s - time_s).max(0.0)
    }

    /// Whether the stack is still active at `time_s`.
    #[must_use]
    pub fn is_active(&self, time_s: f64) -> bool {
        self.expires_at_s > time_s
    }
}

/// Tracks individual poison stacks and retains only the strongest `max_stacks`.
#[derive(Debug, Clone, PartialEq)]
pub struct PoisonTracker {
    max_stacks: usize,
    stacks: Vec<PoisonInstance>,
    total_damage: f64,
    peak_dps: f64,
}

impl PoisonTracker {
    /// Create a tracker retaining at most `max_stacks` active poisons.
    ///
    /// A zero capacity is treated as one stack so a poison-capable build never
    /// silently loses all of its damage.
    #[must_use]
    pub fn new(max_stacks: usize) -> Self {
        Self {
            max_stacks: max_stacks.max(1),
            stacks: Vec::new(),
            total_damage: 0.0,
            peak_dps: 0.0,
        }
    }

    /// Maximum number of retained stacks.
    #[must_use]
    pub fn max_stacks(&self) -> usize {
        self.max_stacks
    }

    /// Add a poison application at `time_s`.
    ///
    /// Expired stacks are pruned first, then the new stack is inserted and the
    /// active set is truncated to the highest-DPS `max_stacks` entries.
    pub fn add_stack(&mut self, time_s: f64, dps: f64, duration_s: f64) {
        self.prune(time_s);
        if dps <= 0.0 || duration_s <= 0.0 {
            return;
        }
        self.stacks.push(PoisonInstance {
            dps,
            created_at_s: time_s,
            expires_at_s: time_s + duration_s,
        });
        self.sort_and_truncate();
        self.peak_dps = self.peak_dps.max(self.active_dps(time_s));
    }

    /// Prune expired stacks at `time_s`.
    pub fn prune(&mut self, time_s: f64) {
        self.stacks.retain(|stack| stack.is_active(time_s));
    }

    /// Advance poison damage over `dt_s`, clamped to each stack's remaining
    /// duration, and return the damage dealt during this tick.
    pub fn tick(&mut self, time_s: f64, dt_s: f64) -> f64 {
        self.prune(time_s);
        if dt_s <= 0.0 {
            return 0.0;
        }
        let end_s = time_s + dt_s;
        let mut damage = 0.0;
        for stack in &self.stacks {
            let active_start = stack.created_at_s.max(time_s);
            let active_end = stack.expires_at_s.min(end_s);
            let overlap = (active_end - active_start).max(0.0);
            damage += stack.dps * overlap;
        }
        self.total_damage += damage;
        self.peak_dps = self.peak_dps.max(self.active_dps(time_s));
        damage
    }

    /// Number of active retained stacks at `time_s`.
    #[must_use]
    pub fn active_stacks(&self, time_s: f64) -> usize {
        self.stacks
            .iter()
            .filter(|stack| stack.is_active(time_s))
            .count()
    }

    /// Summed DPS of retained active stacks at `time_s`.
    #[must_use]
    pub fn active_dps(&self, time_s: f64) -> f64 {
        self.stacks
            .iter()
            .filter(|stack| stack.is_active(time_s))
            .map(|stack| stack.dps)
            .sum()
    }

    /// Summed DPS of every retained stack, ignoring expiry.
    #[must_use]
    pub fn retained_dps(&self) -> f64 {
        self.stacks.iter().map(|stack| stack.dps).sum()
    }

    /// Active retained stacks at `time_s`.
    #[must_use]
    pub fn stacks(&self, time_s: f64) -> Vec<PoisonInstance> {
        self.stacks
            .iter()
            .copied()
            .filter(|stack| stack.is_active(time_s))
            .collect()
    }

    /// Total poison damage integrated by [`PoisonTracker::tick`].
    #[must_use]
    pub fn total_damage(&self) -> f64 {
        self.total_damage
    }

    /// Highest observed summed active-stack DPS.
    #[must_use]
    pub fn peak_dps(&self) -> f64 {
        self.peak_dps
    }

    /// Remove every stack and reset integrated damage.
    pub fn clear(&mut self) {
        self.stacks.clear();
        self.total_damage = 0.0;
        self.peak_dps = 0.0;
    }

    fn sort_and_truncate(&mut self) {
        self.stacks
            .sort_unstable_by(|left, right| right.dps.total_cmp(&left.dps));
        self.stacks.truncate(self.max_stacks);
    }
}

#[cfg(test)]
mod tests {
    use super::PoisonTracker;

    #[test]
    fn retains_only_the_top_n_highest_dps_stacks() {
        let mut tracker = PoisonTracker::new(3);
        for index in 1..=10 {
            tracker.add_stack(0.0, index as f64, 10.0);
        }
        assert_eq!(tracker.active_stacks(0.0), 3);
        assert!((tracker.active_dps(0.0) - 27.0).abs() < 1e-12);
        let retained: Vec<f64> = tracker.stacks(0.0).iter().map(|stack| stack.dps).collect();
        assert_eq!(retained, vec![10.0, 9.0, 8.0]);
    }

    #[test]
    fn expired_stacks_drop_cleanly() {
        let mut tracker = PoisonTracker::new(10);
        tracker.add_stack(0.0, 100.0, 1.0);
        assert_eq!(tracker.active_stacks(0.5), 1);

        let damage = tracker.tick(0.0, 0.5);
        assert!((damage - 50.0).abs() < 1e-12);

        tracker.tick(0.5, 1.0);
        assert_eq!(tracker.active_stacks(1.5), 0);
        assert_eq!(tracker.active_dps(1.5), 0.0);
        assert!((tracker.total_damage() - 100.0).abs() < 1e-12);
    }

    #[test]
    fn tick_is_clamped_to_each_stacks_remaining_duration() {
        let mut tracker = PoisonTracker::new(10);
        tracker.add_stack(0.0, 100.0, 1.0);
        let damage = tracker.tick(0.9, 1.0);
        assert!((damage - 10.0).abs() < 1e-12);
        assert_eq!(tracker.active_stacks(1.0), 0);
    }

    #[test]
    fn a_new_stack_prunes_expired_capacity_first() {
        let mut tracker = PoisonTracker::new(1);
        tracker.add_stack(0.0, 1.0, 1.0);
        tracker.add_stack(0.5, 2.0, 10.0);
        // The low-DPS stack is gone permanently because capacity is one.
        assert!((tracker.active_dps(0.5) - 2.0).abs() < 1e-12);
        tracker.add_stack(2.0, 3.0, 10.0);
        assert!((tracker.active_dps(2.0) - 3.0).abs() < 1e-12);
    }

    #[test]
    fn fast_hitting_builds_crit_fish_higher_top_n_poison_dps() {
        // Two builds with identical per-hit poison DPS (10.0 non-crit, 30.0 on
        // every fourth hit = 1.5x average multiplier) and max_stacks = 4.
        // Fast hits 20/s (40 hits in 2s -> 10 crits, fills all 4 top-N slots
        // with crits = 120 DPS). Slow hits 2/s (only 4 hits in 2s -> 1 crit +
        // 2 non-crits still active at t = 2.0 = 50 DPS).
        let max_stacks = 4;
        let duration_s = 2.0;

        let mut fast = PoisonTracker::new(max_stacks);
        for step in 0..40_u32 {
            let time = f64::from(step) * 0.05;
            let crit = step % 4 == 3;
            fast.add_stack(time, if crit { 30.0 } else { 10.0 }, duration_s);
        }

        let mut slow = PoisonTracker::new(max_stacks);
        for hit in 0..4_u32 {
            let time = f64::from(hit) * 0.5;
            let crit = hit % 4 == 3;
            slow.add_stack(time, if crit { 30.0 } else { 10.0 }, duration_s);
        }

        // Naive average top-N scaling: 4 stacks x 10.0 base x 1.5 avg crit = 60.0.
        let naive_top_n = 4.0 * 10.0 * 1.5;

        let fast_top_n = fast.active_dps(2.0);
        let slow_top_n = slow.active_dps(2.0);

        assert!(
            fast_top_n > naive_top_n,
            "fast build {fast_top_n} should beat naive {naive_top_n}"
        );
        assert!(
            slow_top_n < naive_top_n,
            "slow build {slow_top_n} should lose to naive {naive_top_n}"
        );
        assert!(
            fast_top_n > slow_top_n,
            "fast crit-fishing {fast_top_n} should beat slow {slow_top_n}"
        );
        assert!((fast_top_n - 120.0).abs() < 1e-12);
    }

    #[test]
    fn clear_resets_all_state() {
        let mut tracker = PoisonTracker::new(4);
        tracker.add_stack(0.0, 10.0, 5.0);
        tracker.tick(0.0, 1.0);
        tracker.clear();
        assert_eq!(tracker.active_stacks(0.0), 0);
        assert_eq!(tracker.total_damage(), 0.0);
        assert_eq!(tracker.peak_dps(), 0.0);
    }
}
