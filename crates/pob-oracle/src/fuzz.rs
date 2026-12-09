//! Drift measurement primitives used by the Phase 2 fuzzing pipeline.
//!
//! Phase 0 only needs the data model and the relative-error helper, but keeping
//! the reporting shape stable now means later phases can persist historical
//! reports without a migration.

use serde::{Deserialize, Serialize};

/// Relative error of `actual` against `expected`.
///
/// A zero expectation is handled separately so the result stays finite: any
/// non-zero actual value then contributes its absolute magnitude.
pub fn relative_error(expected: f64, actual: f64) -> f64 {
    let difference = (actual - expected).abs();
    if expected == 0.0 {
        difference
    } else {
        difference / expected.abs()
    }
}

/// A single metric compared between PoB2 and the native simulator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DriftMetric {
    pub name: String,
    pub expected: f64,
    pub actual: f64,
    pub relative_error: f64,
    pub tolerance: f64,
    pub passed: bool,
}

impl DriftMetric {
    /// Build a metric comparison, marking it as passed when the relative error
    /// is within `tolerance`.
    pub fn new(name: impl Into<String>, expected: f64, actual: f64, tolerance: f64) -> Self {
        let relative_error = relative_error(expected, actual);
        let passed = relative_error <= tolerance;
        Self {
            name: name.into(),
            expected,
            actual,
            relative_error,
            tolerance,
            passed,
        }
    }
}

/// Aggregate drift report for one build or fuzz case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DriftReport {
    pub metrics: Vec<DriftMetric>,
    pub max_relative_error: f64,
    pub passed: bool,
}

impl Default for DriftReport {
    fn default() -> Self {
        Self {
            metrics: Vec::new(),
            max_relative_error: 0.0,
            passed: true,
        }
    }
}

impl DriftReport {
    /// Build a report from a list of metrics.
    pub fn from_metrics(metrics: Vec<DriftMetric>) -> Self {
        let max_relative_error = metrics
            .iter()
            .map(|metric| metric.relative_error)
            .fold(0.0_f64, f64::max);
        let passed = metrics.iter().all(|metric| metric.passed);
        Self {
            metrics,
            max_relative_error,
            passed,
        }
    }

    /// Add one metric and update the aggregate fields.
    pub fn push(&mut self, metric: DriftMetric) {
        self.max_relative_error = self.max_relative_error.max(metric.relative_error);
        self.passed = self.passed && metric.passed;
        self.metrics.push(metric);
    }

    /// Whether every metric in the report is inside its tolerance.
    pub fn is_pass(&self) -> bool {
        self.passed
    }
}

#[cfg(test)]
mod tests {
    use super::{DriftMetric, DriftReport, relative_error};

    #[test]
    fn relative_error_is_zero_for_equal_values() {
        assert_eq!(relative_error(100.0, 100.0), 0.0);
        assert_eq!(relative_error(0.0, 0.0), 0.0);
    }

    #[test]
    fn relative_error_handles_zero_expectation() {
        assert_eq!(relative_error(0.0, 4.0), 4.0);
        assert_eq!(relative_error(0.0, -4.0), 4.0);
    }

    #[test]
    fn relative_error_uses_absolute_expectation() {
        let error = relative_error(-100.0, -90.0);
        assert!((error - 0.1).abs() < f64::EPSILON);
    }

    #[test]
    fn report_tracks_failures() {
        let mut report = DriftReport::default();
        report.push(DriftMetric::new("dps", 1000.0, 990.0, 0.05));
        assert!(report.is_pass());
        report.push(DriftMetric::new("life", 1000.0, 800.0, 0.05));
        assert!(!report.is_pass());
        assert!(report.max_relative_error >= 0.2);
    }

    #[test]
    fn report_from_metrics_is_empty_by_default() {
        let report = DriftReport::from_metrics(Vec::new());
        assert!(report.passed);
        assert_eq!(report.max_relative_error, 0.0);
    }
}
