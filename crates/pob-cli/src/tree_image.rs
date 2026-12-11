//! Render a build's allocated passive tree as an SVG picture.
//!
//! The renderer is dependency-free: it projects PoB2 tree coordinates into a
//! bounded viewport, draws allocated edges and nodes with per-kind styling,
//! and adds a title block plus a legend. It works both for optimizer
//! candidates and for arbitrary build files imported through `pob-oracle`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

use pob_calc::input::CalcBuildInput;
use pob_ir::PassiveNodeType;
use pob_ir::schema::GameIr;
use pob_opt::{CandidateBuild, EvalSummary};

const PADDING: f64 = 40.0;
const HEADER: f64 = 96.0;
const MAX_SIDE: f64 = 1400.0;

/// Render an optimizer candidate's allocated tree into a standalone SVG.
#[must_use]
pub fn render_tree_svg(
    ir: &GameIr,
    candidate: &CandidateBuild,
    eval: Option<&EvalSummary>,
) -> String {
    let mut allocated: BTreeSet<u32> = BTreeSet::new();
    allocated.extend(candidate.shared_nodes.iter().copied());
    allocated.extend(candidate.weapon_set1_nodes.iter().copied());
    allocated.extend(candidate.weapon_set2_nodes.iter().copied());
    allocated.extend(candidate.ascendancy_nodes.iter().copied());
    allocated.extend(candidate.disconnected.iter());

    let class = ir
        .passive_graph
        .classes
        .iter()
        .find(|class| class.class_id == candidate.class_id);
    let ascendancy = class.and_then(|class| {
        class
            .ascendancies
            .iter()
            .find(|asc| u32::from(asc.ascend_id) == candidate.ascendancy_id)
    });
    let mut title = format!(
        "{} · Lv {} {} {} · {} ({:?})",
        candidate.main_skill_name,
        candidate.level,
        ascendancy.map_or("", |asc| asc.name.as_str()),
        class.map_or("", |class| class.name.as_str()),
        candidate.id,
        candidate.stage,
    );
    if let Some(eval) = eval {
        let _ = write!(
            title,
            " · effective {:.0} DPS · sheet {:.0} · EHP {:.0}",
            eval.sim.effective_dps, eval.calc.combined_dps, eval.smooth_ehp
        );
    }
    let subtitle = format!(
        "{} allocated nodes · weapon {} · {} · {} support(s)",
        allocated.len(),
        candidate.weapon_base,
        candidate.niche.main_skill,
        candidate.support_names.len()
    );
    render_svg(
        ir,
        &allocated,
        &candidate.disconnected.anoints,
        &candidate.ascendancy_nodes,
        &candidate.weapon_set2_nodes,
        &candidate.weapon_set1_nodes,
        &title,
        &subtitle,
    )
}

/// Render an imported build input's allocated tree into a standalone SVG.
#[must_use]
pub fn render_tree_svg_for_input(ir: &GameIr, input: &CalcBuildInput, title: &str) -> String {
    let mut allocated: BTreeSet<u32> = BTreeSet::new();
    allocated.extend(input.shared_nodes.iter().copied());
    allocated.extend(input.weapon_set1_nodes.iter().copied());
    allocated.extend(input.weapon_set2_nodes.iter().copied());
    allocated.extend(input.ascendancy_nodes.iter().copied());
    allocated.extend(input.disconnected_allocations.iter());
    let subtitle = format!("{} allocated nodes", allocated.len());
    render_svg(
        ir,
        &allocated,
        &input.disconnected_allocations.anoints,
        &input.ascendancy_nodes,
        &input.weapon_set2_nodes,
        &input.weapon_set1_nodes,
        title,
        &subtitle,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_svg(
    ir: &GameIr,
    allocated: &BTreeSet<u32>,
    anoint_nodes: &[u32],
    ascendancy_nodes: &[u32],
    weapon_set2_nodes: &[u32],
    weapon_set1_nodes: &[u32],
    title: &str,
    subtitle: &str,
) -> String {
    // Project tree coordinates into the viewport.
    let positions: BTreeMap<u32, (f64, f64)> = allocated
        .iter()
        .filter_map(|&id| {
            ir.passive_graph
                .node(id)
                .map(|node| (id, (f64::from(node.x), f64::from(node.y))))
        })
        .collect();
    let (min_x, max_x, min_y, max_y) = positions.values().fold(
        (
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ),
        |(lx, hx, ly, hy), &(x, y)| (lx.min(x), hx.max(x), ly.min(y), hy.max(y)),
    );
    let (min_x, max_x, min_y, max_y) = if positions.is_empty() {
        (0.0, 1.0, 0.0, 1.0)
    } else {
        (min_x, max_x, min_y, max_y)
    };
    let span_x = (max_x - min_x).max(1.0);
    let span_y = (max_y - min_y).max(1.0);
    let scale = (MAX_SIDE / span_x).min(MAX_SIDE / span_y).clamp(0.01, 4.0);
    let width = span_x * scale + 2.0 * PADDING;
    let height = span_y * scale + 2.0 * PADDING + HEADER;
    let project = |x: f64, y: f64| {
        (
            (x - min_x) * scale + PADDING,
            (y - min_y) * scale + PADDING + HEADER,
        )
    };

    let mut svg = String::with_capacity(16 * 1024);
    let _ = writeln!(
        svg,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0}" height="{height:.0}" viewBox="0 0 {width:.1} {height:.1}">"#
    );
    let _ = writeln!(
        svg,
        r#"<style>
text {{ font-family: Inter, "Segoe UI", Helvetica, Arial, sans-serif; }}
.edge {{ stroke: #c3c6cc; stroke-width: 1.1; }}
.edge.ws2 {{ stroke: #d9c2e8; stroke-dasharray: 3 2; }}
.node {{ stroke: #ffffff; stroke-width: 0.8; }}
.small {{ fill: #9aa0a6; }}
.notable {{ fill: #e8871e; }}
.keystone {{ fill: #d93025; }}
.ascendancy {{ fill: #8e44ad; }}
.jewel {{ fill: #2e7d32; }}
.mastery {{ fill: #1a73e8; }}
.attribute {{ fill: #00897b; }}
.anoint {{ fill: #f1c40f; }}
.start {{ fill: #111111; }}
.label {{ fill: #2b2f36; font-size: 8.5px; text-anchor: middle; paint-order: stroke; stroke: #ffffff; stroke-width: 2.2px; stroke-linejoin: round; }}
.title {{ fill: #111827; font-size: 15px; font-weight: 600; }}
.subtitle {{ fill: #4b5563; font-size: 11px; }}
.legend {{ fill: #374151; font-size: 10px; }}
</style>"#
    );
    let _ = writeln!(
        svg,
        r##"<rect width="100%" height="100%" fill="#fbfbf9"/>"##
    );
    let _ = writeln!(
        svg,
        r#"<text class="title" x="{PADDING}" y="34">{}</text>"#,
        escape(title)
    );
    let _ = writeln!(
        svg,
        r#"<text class="subtitle" x="{PADDING}" y="54">{}</text>"#,
        escape(subtitle)
    );

    // Edges between allocated nodes (each pair once).
    let mut drawn: BTreeSet<(u32, u32)> = BTreeSet::new();
    for &id in allocated {
        let Some(&(x1, y1)) = positions.get(&id) else {
            continue;
        };
        let (px1, py1) = project(x1, y1);
        for &other in ir.passive_graph.neighbours(id) {
            if !positions.contains_key(&other) {
                continue;
            }
            let key = (id.min(other), id.max(other));
            if !drawn.insert(key) {
                continue;
            }
            let &(x2, y2) = &positions[&other];
            let (px2, py2) = project(x2, y2);
            let ws2 = weapon_set2_nodes.contains(&id)
                && weapon_set2_nodes.contains(&other)
                && !weapon_set1_nodes.contains(&id);
            let _ = writeln!(
                svg,
                r#"<line class="edge{}" x1="{px1:.1}" y1="{py1:.1}" x2="{px2:.1}" y2="{py2:.1}"/>"#,
                if ws2 { " ws2" } else { "" }
            );
        }
    }

    // Nodes with per-kind styling; notables and keystones get labels.
    let anoints: BTreeSet<u32> = anoint_nodes.iter().copied().collect();
    let ascendancy_set: BTreeSet<u32> = ascendancy_nodes.iter().copied().collect();
    for (&id, &(x, y)) in &positions {
        let Some(node) = ir.passive_graph.node(id) else {
            continue;
        };
        let (px, py) = project(x, y);
        let (class, radius) = match node.node_type {
            PassiveNodeType::Keystone => ("keystone", 7.0),
            PassiveNodeType::Notable => ("notable", 5.0),
            PassiveNodeType::JewelSocket => ("jewel", 5.0),
            PassiveNodeType::Mastery => ("mastery", 4.5),
            PassiveNodeType::Ascendancy | PassiveNodeType::AscendancyStart => ("ascendancy", 4.5),
            PassiveNodeType::ClassStart => ("start", 7.0),
            PassiveNodeType::Small if node.is_attribute_node => ("attribute", 3.2),
            PassiveNodeType::Small => ("small", 2.6),
        };
        let class = if anoints.contains(&id) {
            "anoint"
        } else if ascendancy_set.contains(&id)
            && !matches!(
                node.node_type,
                PassiveNodeType::Ascendancy | PassiveNodeType::AscendancyStart
            )
        {
            "ascendancy"
        } else {
            class
        };
        let _ = writeln!(
            svg,
            r#"<circle class="node {class}" cx="{px:.1}" cy="{py:.1}" r="{radius}"><title>{}</title></circle>"#,
            escape(&node.name)
        );
        if matches!(
            node.node_type,
            PassiveNodeType::Keystone | PassiveNodeType::Notable
        ) && !node.name.is_empty()
        {
            let _ = writeln!(
                svg,
                r#"<text class="label" x="{px:.1}" y="{:.1}">{}</text>"#,
                py - radius - 3.0,
                escape(&node.name)
            );
        }
    }

    // Legend.
    let legend_y = height - 18.0;
    let entries = [
        ("small", "small"),
        ("notable", "notable"),
        ("keystone", "keystone"),
        ("ascendancy", "ascendancy"),
        ("jewel", "jewel socket"),
        ("mastery", "mastery"),
        ("attribute", "attribute"),
        ("anoint", "anoint"),
    ];
    let mut lx = PADDING;
    for (class, label) in entries {
        let _ = writeln!(
            svg,
            r#"<circle class="{class}" cx="{lx:.1}" cy="{legend_y:.1}" r="4"/><text class="legend" x="{:.1}" y="{:.1}">{label}</text>"#,
            lx + 8.0,
            legend_y + 3.5
        );
        lx += 20.0 + label.len() as f64 * 6.0;
    }
    let _ = writeln!(svg, "</svg>");
    svg
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}
