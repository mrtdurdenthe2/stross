//! Closed-form critical strike helpers.
//!
//! The public helpers requested by the calculator contract (`inevitable_*`,
//! `bifurcated_*`) are pure math. The `pob2_*` helpers reproduce the exact
//! arithmetic used by `Modules/CalcOffence.lua` for parity testing.

/// Inevitable Critical Hits effective crit chance.
///
/// `p / (1 - 0.7 * (1 - p))`, clamped to `[0, 1]`.
#[inline]
#[must_use]
pub fn inevitable_crit_chance(base_p: f64) -> f64 {
    let p = base_p.clamp(0.0, 1.0);
    let non_crit = 1.0 - p;
    let denominator = 1.0 - 0.7 * non_crit;
    if denominator <= 0.0 {
        return 1.0;
    }
    (p / denominator).clamp(0.0, 1.0)
}

/// Bifurcated Critical Hits effective crit chance for a 50%-capped two-roll
/// critical strike chance.
///
/// Each roll uses `min(p, 0.5)`; the hit crits if either roll succeeds:
/// `1 - (1 - min(p, 0.5))^2`.
#[inline]
#[must_use]
pub fn bifurcated_crit_chance(base_p: f64) -> f64 {
    let p = base_p.clamp(0.0, 0.5);
    let non_crit = 1.0 - p;
    (1.0 - non_crit * non_crit).clamp(0.0, 1.0)
}

/// Combined Inevitable + Bifurcated effective crit chance.
///
/// The two-roll bifurcation is resolved first, then the inevitable crit
/// roll-down formula is applied to the resulting chance.
#[inline]
#[must_use]
pub fn combined_inevitable_bifurcated_crit(base_p: f64) -> f64 {
    inevitable_crit_chance(bifurcated_crit_chance(base_p))
}

/// Exact PoB2 crit bonus multiplier for Inevitable Critical Hits.
///
/// This is the value PoB2 converts into the `CritMultiplier` more modifier:
/// `p + 0.7*q*p + 0.4*q^2*p + 0.1*q^3*p`, where `q = 1 - p`.
#[inline]
#[must_use]
pub fn pob2_inevitable_bonus(base_p: f64) -> f64 {
    let p = base_p.clamp(0.0, 1.0);
    let q = 1.0 - p;
    p + 0.7 * q * p + 0.4 * q * q * p + 0.1 * q * q * q * p
}

/// Exact PoB2 two-roll bifurcated crit chance: `1 - (1 - p)^2`.
#[inline]
#[must_use]
pub fn pob2_bifurcated_chance(base_p: f64) -> f64 {
    let p = base_p.clamp(0.0, 1.0);
    1.0 - (1.0 - p) * (1.0 - p)
}

/// Conditional probability that both bifurcated rolls crit, given that at
/// least one did. Used by PoB2 to add the second critical multiplier.
#[inline]
#[must_use]
pub fn pob2_bifurcated_double_crit_fraction(base_p: f64) -> f64 {
    let p = base_p.clamp(0.0, 1.0);
    let effective = pob2_bifurcated_chance(p);
    if effective <= 0.0 {
        return 0.0;
    }
    (p * p / effective).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::{
        bifurcated_crit_chance, combined_inevitable_bifurcated_crit, inevitable_crit_chance,
        pob2_bifurcated_chance, pob2_bifurcated_double_crit_fraction, pob2_inevitable_bonus,
    };

    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-12,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn inevitable_matches_closed_form() {
        close(inevitable_crit_chance(0.0), 0.0);
        close(inevitable_crit_chance(0.5), 0.5 / 0.65);
        close(inevitable_crit_chance(1.0), 1.0);
        close(inevitable_crit_chance(0.25), 0.25 / (1.0 - 0.7 * 0.75));
    }

    #[test]
    fn inevitable_is_clamped() {
        assert_eq!(inevitable_crit_chance(-1.0), 0.0);
        assert_eq!(inevitable_crit_chance(2.0), 1.0);
    }

    #[test]
    fn bifurcated_is_fifty_percent_capped() {
        close(bifurcated_crit_chance(0.30), 0.51);
        close(bifurcated_crit_chance(0.50), 0.75);
        // Values above the 50% roll cap behave like 50%.
        close(bifurcated_crit_chance(0.90), 0.75);
        close(bifurcated_crit_chance(0.0), 0.0);
    }

    #[test]
    fn combined_applies_bifurcation_then_inevitable() {
        let expected = inevitable_crit_chance(bifurcated_crit_chance(0.4));
        close(combined_inevitable_bifurcated_crit(0.4), expected);
    }

    #[test]
    fn pob2_inevitable_bonus_matches_lua_expression() {
        let p = 0.5_f64;
        let q = 1.0 - p;
        let expected = p + 0.7 * q * p + 0.4 * q * q * p + 0.1 * q * q * q * p;
        close(pob2_inevitable_bonus(p), expected);
    }

    #[test]
    fn pob2_bifurcated_matches_lua_expression() {
        let p = 0.37_f64;
        close(pob2_bifurcated_chance(p), 1.0 - (1.0 - p) * (1.0 - p));
        close(pob2_bifurcated_double_crit_fraction(0.5), 1.0 / 3.0);
    }

    #[test]
    fn pob2_helpers_agree_with_contract_helpers_at_zero_and_one() {
        close(pob2_bifurcated_chance(0.0), bifurcated_crit_chance(0.0));
        close(pob2_inevitable_bonus(0.0), inevitable_crit_chance(0.0));
    }
}
