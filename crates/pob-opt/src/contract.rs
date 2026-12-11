//! Tree contraction to high-value terminals, spatial jewel radius re-weighting,
//! Steiner-tree connected materialization, and dual weapon-set splitting.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rustc_hash::{FxHashMap, FxHashSet};

use pob_ir::{GameIr, PassiveNodeType};

use crate::prune::{has_fatal_downside, score_passive_node};
use crate::types::{JewelRadiusMod, NicheKey};

/// Contracted passive tree reduced to high-value terminals and all-pairs shortest
/// travel paths for fast, connectivity-guaranteed Graph-SA search.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ContractedTree {
    pub class_start: u32,
    pub terminals: Vec<u32>,
    pub terminal_index: FxHashMap<u32, usize>,
    pub shortest_paths: Vec<Vec<Vec<u32>>>,
    pub terminal_scores: Vec<f64>,
    pub ascendancy_nodes: FxHashSet<u32>,
    dense_paths: Vec<Vec<Vec<usize>>>,
    dense_ascendancy: Vec<bool>,
    dense_start: usize,
}

struct DijkstraGraph {
    dense_to_id: Vec<u32>,
    weights: Vec<f64>,
    adj_offsets: Vec<usize>,
    adj_targets: Vec<usize>,
    term_dense: Vec<usize>,
    is_terminal: Vec<bool>,
}

#[derive(Clone, Copy, PartialEq)]
struct DijkstraState {
    cost: f64,
    node_id: u32,
    dense_idx: usize,
}

impl Eq for DijkstraState {}

impl Ord for DijkstraState {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .partial_cmp(&self.cost)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.node_id.cmp(&self.node_id))
    }
}

impl PartialOrd for DijkstraState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl ContractedTree {
    /// Extract up to `max_terminals` highest-value reachable terminals from
    /// `class_start`, apply spatial jewel radius re-weighting, and precompute
    /// all-pairs shortest travel paths via Dijkstra.
    #[must_use]
    pub fn build(
        ir: &GameIr,
        class_start: u32,
        niche: &NicheKey,
        max_terminals: usize,
        jewel_radii: &[JewelRadiusMod],
    ) -> Self {
        let graph = &ir.passive_graph;
        if graph.node(class_start).is_none() || max_terminals == 0 {
            return Self {
                class_start,
                terminals: Vec::new(),
                terminal_index: FxHashMap::default(),
                shortest_paths: Vec::new(),
                terminal_scores: Vec::new(),
                ascendancy_nodes: FxHashSet::default(),
                dense_paths: Vec::new(),
                dense_ascendancy: Vec::new(),
                dense_start: 0,
            };
        }

        let allowed_asc_nodes = compute_allowed_asc_nodes(ir, niche);
        let mut ascendancy_nodes: FxHashSet<u32> = allowed_asc_nodes
            .as_ref()
            .map(|set| {
                set.iter()
                    .copied()
                    .filter(|nid| {
                        graph
                            .node(*nid)
                            .is_some_and(|n| n.node_type == PassiveNodeType::Ascendancy)
                    })
                    .collect()
            })
            .unwrap_or_default();

        // Spatial jewel radius re-weighting (radius-modifier jewels).
        let mut small_bonus_pct: FxHashMap<u32, f64> = FxHashMap::default();
        let mut notable_bonus_pct: FxHashMap<u32, f64> = FxHashMap::default();
        let mut socket_bonus: FxHashMap<u32, f64> = FxHashMap::default();
        for jewel in jewel_radii {
            let affected = graph.nodes_in_radius(jewel.socket_node_id, jewel.radius);
            let mut affected_count = 0_usize;
            for node_id in affected {
                let Some(node) = graph.node(node_id) else {
                    continue;
                };
                match node.node_type {
                    PassiveNodeType::Notable | PassiveNodeType::Keystone => {
                        *notable_bonus_pct.entry(node_id).or_default() += jewel.notable_bonus_pct;
                        affected_count += 1;
                    }
                    PassiveNodeType::Small => {
                        *small_bonus_pct.entry(node_id).or_default() += jewel.small_node_bonus_pct;
                        affected_count += 1;
                    }
                    _ => {}
                }
            }
            if affected_count > 0 {
                let bonus =
                    (jewel.notable_bonus_pct.max(0.0) + jewel.small_node_bonus_pct.max(0.0)) * 0.25
                        + (affected_count as f64) * 2.0;
                *socket_bonus.entry(jewel.socket_node_id).or_default() += bonus;
            }
        }

        // BFS from class_start to discover reachable nodes and hop distances.
        let mut hop_dist: FxHashMap<u32, u32> = FxHashMap::default();
        let mut queue = VecDeque::new();
        hop_dist.insert(class_start, 0);
        queue.push_back(class_start);

        while let Some(current) = queue.pop_front() {
            let dist = hop_dist[&current];
            for &neighbour in graph.neighbours(current) {
                let Some(node) = graph.node(neighbour) else {
                    continue;
                };
                if !node_allowed_in_tree(node, niche, allowed_asc_nodes.as_ref()) {
                    continue;
                }
                if let std::collections::hash_map::Entry::Vacant(entry) = hop_dist.entry(neighbour)
                {
                    entry.insert(dist + 1);
                    queue.push_back(neighbour);
                }
            }
        }
        ascendancy_nodes.retain(|node_id| hop_dist.contains_key(node_id));

        // Score reachable nodes after spatial jewel re-weighting.
        let mut node_scores: FxHashMap<u32, f64> = FxHashMap::default();
        let mut terminal_raw: Vec<(u32, u32, f64)> = Vec::new();
        let mut terminal_score_map: FxHashMap<u32, f64> = FxHashMap::default();
        for (&node_id, &dist) in &hop_dist {
            let Some(node) = graph.node(node_id) else {
                continue;
            };
            let mut score = score_passive_node(ir, node, niche);
            if matches!(
                node.node_type,
                PassiveNodeType::Notable | PassiveNodeType::Keystone
            ) {
                if let Some(&pct) = notable_bonus_pct.get(&node_id)
                    && pct > 0.0
                {
                    score = score * (1.0 + pct / 100.0) + pct * 0.25;
                }
            } else if node.node_type == PassiveNodeType::Small {
                if let Some(&pct) = small_bonus_pct.get(&node_id)
                    && pct > 0.0
                {
                    score = score * (1.0 + pct / 100.0) + pct * 0.10;
                }
            } else if node.node_type == PassiveNodeType::JewelSocket
                && let Some(&bonus) = socket_bonus.get(&node_id)
            {
                score += bonus;
            }
            node_scores.insert(node_id, score);

            if node_id == class_start {
                continue;
            }

            // Ascendancy nodes are contracted separately: they have their own
            // point budget and are selected by `select_best_ascendancy_nodes`,
            // so they must not consume regular passive points here.
            let is_terminal_kind = matches!(
                node.node_type,
                PassiveNodeType::Notable | PassiveNodeType::Keystone | PassiveNodeType::JewelSocket
            );
            if is_terminal_kind {
                terminal_raw.push((node_id, dist, score));
                if score > 0.0 {
                    terminal_score_map.insert(node_id, score);
                }
            }
        }

        // Compute cluster density bonus (other positive-scoring terminals within <= 4 hops)
        // and weight candidate terminals by distance-discounted ROI (`0.18 * hops_from_start`)
        // so contracted terminals concentrate in dense local/mid-range clusters.
        let mut candidates: Vec<(f64, u32, f64)> = Vec::with_capacity(terminal_raw.len());
        let mut cluster_queue: VecDeque<(u32, u32)> = VecDeque::new();
        let mut cluster_visited: FxHashSet<u32> = FxHashSet::default();
        for (node_id, dist, raw_score) in terminal_raw {
            let mut nearby_score = 0.0_f64;
            if raw_score > 0.0 {
                cluster_queue.clear();
                cluster_visited.clear();
                cluster_visited.insert(node_id);
                cluster_queue.push_back((node_id, 0));
                while let Some((cur, depth)) = cluster_queue.pop_front() {
                    if depth >= 4 {
                        continue;
                    }
                    for &nbr in graph.neighbours(cur) {
                        if !hop_dist.contains_key(&nbr) || !cluster_visited.insert(nbr) {
                            continue;
                        }
                        let next_depth = depth + 1;
                        if let Some(&nbr_score) = terminal_score_map.get(&nbr) {
                            nearby_score += nbr_score / (1.0 + 0.5 * f64::from(next_depth));
                        }
                        cluster_queue.push_back((nbr, next_depth));
                    }
                }
            }
            let cluster_bonus = (0.35 * nearby_score).min(raw_score * 1.5);
            let effective_score = raw_score + cluster_bonus;
            let travel = 1.0 + 0.18 * f64::from(dist);
            let distance_adjusted = effective_score / (travel * travel);
            candidates.push((distance_adjusted, node_id, raw_score));
        }

        candidates.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });

        let mut terminals = Vec::with_capacity(max_terminals.min(candidates.len() + 1));
        let mut terminal_scores = Vec::with_capacity(max_terminals.min(candidates.len() + 1));
        terminals.push(class_start);
        terminal_scores.push(*node_scores.get(&class_start).unwrap_or(&1.0));

        for (_, node_id, raw_score) in candidates.into_iter().take(max_terminals.saturating_sub(1))
        {
            terminals.push(node_id);
            terminal_scores.push(raw_score);
        }

        let mut terminal_index = FxHashMap::default();
        for (idx, &node_id) in terminals.iter().enumerate() {
            terminal_index.insert(node_id, idx);
        }

        // Precompute step weights: unit cost 1.0 with a tiny tie-breaker favoring
        // highway attribute nodes and relevant / jewel-boosted small passives.
        let mut step_weight: FxHashMap<u32, f64> = FxHashMap::default();
        for &node_id in hop_dist.keys() {
            let Some(node) = graph.node(node_id) else {
                continue;
            };
            let mut bonus = 0.0_f64;
            if node.is_attribute_node {
                bonus += 0.001;
            }
            if node.node_type == PassiveNodeType::Small {
                let s = node_scores.get(&node_id).copied().unwrap_or(0.0);
                if s > 0.0 {
                    bonus += (s / 50.0).min(0.001);
                }
            }
            let weight = (1.0 - bonus.min(0.002)).max(0.998);
            step_weight.insert(node_id, weight);
        }

        let n = terminals.len();
        let dgraph = build_dijkstra_graph(ir, &hop_dist, &step_weight, &terminals);
        let num_nodes = dgraph.dense_to_id.len();
        let mut dist = vec![f64::INFINITY; num_nodes];
        let mut prev = vec![u32::MAX; num_nodes];
        let mut settled = vec![false; num_nodes];
        let mut heap = BinaryHeap::with_capacity(num_nodes);
        let mut shortest_paths = vec![vec![Vec::new(); n]; n];
        for (src_idx, row) in shortest_paths.iter_mut().enumerate().take(n) {
            *row = dijkstra_from_terminal_dense(
                &dgraph,
                src_idx,
                &mut dist,
                &mut prev,
                &mut settled,
                &mut heap,
            );
        }
        let dense_indices: FxHashMap<_, _> = dgraph
            .dense_to_id
            .iter()
            .copied()
            .enumerate()
            .map(|(index, id)| (id, index))
            .collect();
        let dense_paths = shortest_paths
            .iter()
            .map(|row| {
                row.iter()
                    .map(|path| path.iter().map(|id| dense_indices[id]).collect())
                    .collect()
            })
            .collect();
        let dense_ascendancy = dgraph
            .dense_to_id
            .iter()
            .map(|id| ascendancy_nodes.contains(id))
            .collect();

        Self {
            class_start,
            terminals,
            terminal_index,
            shortest_paths,
            terminal_scores,
            ascendancy_nodes,
            dense_paths,
            dense_ascendancy,
            dense_start: dense_indices[&class_start],
        }
    }

    /// Greedily connect `selected_terminals` to `class_start` via shortest
    /// precomputed paths (Steiner-tree heuristic), strictly capping total
    /// allocated nodes at `<= max_points`.
    #[must_use]
    pub fn materialize_connected_tree(
        &self,
        selected_terminals: &[usize],
        max_points: usize,
    ) -> Vec<u32> {
        if max_points == 0 || self.terminals.is_empty() {
            return Vec::new();
        }

        let mut connected = vec![self.class_start];
        let mut allocated = vec![false; self.dense_ascendancy.len()];
        allocated[self.dense_start] = true;

        let mut connected_terminals: Vec<usize> = vec![0];
        let mut connected_term_set: FxHashSet<usize> = FxHashSet::default();
        connected_term_set.insert(0);

        let mut targets: Vec<usize> = Vec::with_capacity(selected_terminals.len());
        let mut seen_target: FxHashSet<usize> = FxHashSet::default();
        for &term_idx in selected_terminals {
            if term_idx > 0 && term_idx < self.terminals.len() && seen_target.insert(term_idx) {
                targets.push(term_idx);
            }
        }

        let mut asc_count = 0_usize;
        while !targets.is_empty() && connected.len() < max_points {
            let mut best: Option<(usize, usize, usize, f64, f64)> = None;

            for (pos, &target_idx) in targets.iter().enumerate() {
                let target_score = self.terminal_scores.get(target_idx).copied().unwrap_or(0.0);
                for &src_idx in &connected_terminals {
                    let path = &self.dense_paths[src_idx][target_idx];
                    if path.is_empty() {
                        continue;
                    }
                    let new_count = path.iter().filter(|&&idx| !allocated[idx]).count();
                    if connected.len() + new_count > max_points {
                        continue;
                    }
                    let new_asc = if self.ascendancy_nodes.is_empty() {
                        0
                    } else {
                        path.iter()
                            .filter(|&&idx| !allocated[idx] && self.dense_ascendancy[idx])
                            .count()
                    };
                    if asc_count + new_asc > 8 {
                        continue;
                    }
                    let points = new_count.max(1) as f64;
                    let roi = target_score / (points * points);
                    let replace = match best {
                        None => true,
                        Some((_, _, best_new, best_roi, best_score)) => {
                            roi > best_roi + 1e-9
                                || ((roi - best_roi).abs() <= 1e-9
                                    && (target_score > best_score + 1e-9
                                        || ((target_score - best_score).abs() <= 1e-9
                                            && new_count < best_new)))
                        }
                    };
                    if replace {
                        best = Some((pos, src_idx, new_count, roi, target_score));
                    }
                }
            }

            let Some((pos, src_idx, _, _, _)) = best else {
                break;
            };
            let target_idx = targets.swap_remove(pos);
            let path = self.shortest_paths[src_idx][target_idx]
                .iter()
                .zip(&self.dense_paths[src_idx][target_idx]);
            for (&node_id, &dense_idx) in path {
                if !allocated[dense_idx] {
                    allocated[dense_idx] = true;
                    connected.push(node_id);
                    if self.dense_ascendancy[dense_idx] {
                        asc_count += 1;
                    }
                    if let Some(&inter_idx) = self.terminal_index.get(&node_id)
                        && connected_term_set.insert(inter_idx)
                    {
                        connected_terminals.push(inter_idx);
                    }
                }
            }
            if connected_term_set.insert(target_idx) {
                connected_terminals.push(target_idx);
            }
        }

        connected
    }

    /// Deterministic add / remove / swap terminal mutation returning
    /// `(new_terminals, connected_nodes)`.
    pub fn mutate_tree_terminals(
        &self,
        rng: &mut ChaCha8Rng,
        selected_terminals: &[usize],
        max_points: usize,
    ) -> (Vec<usize>, Vec<u32>) {
        let mut current: Vec<usize> = Vec::with_capacity(selected_terminals.len());
        let mut seen: FxHashSet<usize> = FxHashSet::default();
        for &idx in selected_terminals {
            if idx > 0 && idx < self.terminals.len() && seen.insert(idx) {
                current.push(idx);
            }
        }

        if self.terminals.len() > 1 {
            let unselected: Vec<usize> = (1..self.terminals.len())
                .filter(|idx| !seen.contains(idx))
                .collect();

            if current.is_empty() {
                if !unselected.is_empty() {
                    let pick = unselected[rng.gen_range(0..unselected.len())];
                    current.push(pick);
                }
            } else {
                let op = rng.gen_range(0..3);
                match op {
                    0 if !unselected.is_empty() => {
                        let pick = unselected[rng.gen_range(0..unselected.len())];
                        current.push(pick);
                    }
                    1 => {
                        let remove_idx = rng.gen_range(0..current.len());
                        current.swap_remove(remove_idx);
                    }
                    _ if !unselected.is_empty() => {
                        let swap_idx = rng.gen_range(0..current.len());
                        let pick = unselected[rng.gen_range(0..unselected.len())];
                        current[swap_idx] = pick;
                    }
                    _ => {
                        let remove_idx = rng.gen_range(0..current.len());
                        current.swap_remove(remove_idx);
                    }
                }
            }
        }

        let nodes = self.materialize_connected_tree(&current, max_points);
        (current, nodes)
    }

    /// Split a connected allocation `all_nodes` into disjoint `(shared_nodes,
    /// ws1_nodes, ws2_nodes)` where `ws1.len() <= max_ws_points`,
    /// `ws2.len() <= max_ws_points`, and the split passes
    /// [`pob_ir::PassiveGraph::validate_dual_weapon_set`].
    #[must_use]
    pub fn split_dual_weapon_sets(
        &self,
        ir: &GameIr,
        all_nodes: &[u32],
        max_ws_points: usize,
        ws1_terminals: &[usize],
        ws2_terminals: &[usize],
    ) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let graph = &ir.passive_graph;
        if graph.node(self.class_start).is_none() {
            return (Vec::new(), Vec::new(), Vec::new());
        }

        let mut allowed: FxHashSet<u32> = all_nodes
            .iter()
            .copied()
            .filter(|id| graph.node(*id).is_some())
            .collect();
        if allowed.is_empty() {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        allowed.insert(self.class_start);

        // Build a BFS spanning tree rooted at class_start inside `allowed`.
        let mut bfs_order: Vec<u32> = Vec::with_capacity(allowed.len());
        let mut parent: FxHashMap<u32, u32> = FxHashMap::default();
        let mut children: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut visited: FxHashSet<u32> = FxHashSet::default();
        let mut queue = VecDeque::new();

        visited.insert(self.class_start);
        queue.push_back(self.class_start);
        while let Some(current) = queue.pop_front() {
            bfs_order.push(current);
            for &neighbour in graph.neighbours(current) {
                if allowed.contains(&neighbour) && visited.insert(neighbour) {
                    parent.insert(neighbour, current);
                    children.entry(current).or_default().push(neighbour);
                    queue.push_back(neighbour);
                }
            }
        }

        let trace_to_root = |term_indices: &[usize]| -> FxHashSet<u32> {
            let mut set = FxHashSet::default();
            for &term_idx in term_indices {
                let Some(&term_node) = self.terminals.get(term_idx) else {
                    continue;
                };
                if !visited.contains(&term_node) {
                    continue;
                }
                let mut cur = term_node;
                while cur != self.class_start {
                    if !set.insert(cur) {
                        break;
                    }
                    let Some(&p) = parent.get(&cur) else {
                        break;
                    };
                    cur = p;
                }
            }
            set
        };

        let want1 = trace_to_root(ws1_terminals);
        let want2 = trace_to_root(ws2_terminals);

        let mut shared_set: FxHashSet<u32> = visited.clone();
        let mut ws1_nodes = Vec::new();
        let mut ws2_nodes = Vec::new();

        // Leaf-peel in reverse BFS order so removing a node from `shared`
        // never disconnects any remaining `shared` descendant.
        for &node_id in bfs_order.iter().rev() {
            if node_id == self.class_start {
                continue;
            }
            let in_w1 = want1.contains(&node_id);
            let in_w2 = want2.contains(&node_id);
            if in_w1 && !in_w2 && ws1_nodes.len() < max_ws_points {
                let has_shared_child = children
                    .get(&node_id)
                    .is_some_and(|kids| kids.iter().any(|k| shared_set.contains(k)));
                if !has_shared_child {
                    shared_set.remove(&node_id);
                    ws1_nodes.push(node_id);
                }
            } else if in_w2 && !in_w1 && ws2_nodes.len() < max_ws_points {
                let has_shared_child = children
                    .get(&node_id)
                    .is_some_and(|kids| kids.iter().any(|k| shared_set.contains(k)));
                if !has_shared_child {
                    shared_set.remove(&node_id);
                    ws2_nodes.push(node_id);
                }
            }
        }

        let shared_nodes: Vec<u32> = bfs_order
            .iter()
            .copied()
            .filter(|id| shared_set.contains(id))
            .collect();

        if graph
            .validate_dual_weapon_set(
                self.class_start,
                &shared_nodes,
                &ws1_nodes,
                &ws2_nodes,
                max_ws_points,
            )
            .is_ok()
        {
            (shared_nodes, ws1_nodes, ws2_nodes)
        } else {
            (bfs_order, Vec::new(), Vec::new())
        }
    }
}

/// Root BFS at the ascendancy's start node, score every reachable Ascendancy
/// node in that ascendancy, and pick the highest-ROI connected Ascendancy
/// subtree containing at most `max_points` non-start nodes (plus the start node).
#[must_use]
pub fn select_best_ascendancy_nodes(
    ir: &GameIr,
    class_id: u32,
    ascendancy_id: u32,
    niche: &NicheKey,
    max_points: usize,
) -> Vec<u32> {
    if ascendancy_id == 0 || max_points == 0 {
        return Vec::new();
    }
    let graph = &ir.passive_graph;
    let Some(class) = graph.classes.iter().find(|c| c.class_id == class_id) else {
        return Vec::new();
    };
    let Some(asc) = class
        .ascendancies
        .iter()
        .find(|a| u32::from(a.ascend_id) == ascendancy_id)
    else {
        return Vec::new();
    };
    if asc.start_node_id == 0 || graph.node(asc.start_node_id).is_none() {
        return Vec::new();
    }

    let mut reachable: Vec<u32> = Vec::new();
    let mut visited: FxHashSet<u32> = FxHashSet::default();
    let mut queue = VecDeque::new();
    visited.insert(asc.start_node_id);
    queue.push_back(asc.start_node_id);

    while let Some(cur) = queue.pop_front() {
        reachable.push(cur);
        for &nbr in graph.neighbours(cur) {
            let Some(node) = graph.node(nbr) else {
                continue;
            };
            let start = node.mod_offset as usize;
            let end = start.saturating_add(node.mod_len as usize);
            if has_fatal_downside(ir, ir.mods.get(start..end).unwrap_or(&[]), niche) {
                continue;
            }
            let is_same_asc = matches!(
                node.node_type,
                PassiveNodeType::Ascendancy | PassiveNodeType::AscendancyStart
            ) && node
                .ascendancy_id
                .is_none_or(|aid| u32::from(aid) == ascendancy_id);
            if is_same_asc && visited.insert(nbr) {
                queue.push_back(nbr);
            }
        }
    }

    let mut node_scores: FxHashMap<u32, f64> = FxHashMap::default();
    for &nid in &reachable {
        if let Some(node) = graph.node(nid) {
            let mut s = score_passive_node(ir, node, niche);
            // Ascendancy notables have 2+ mods or higher impact; give a mild
            // baseline floor to non-start nodes that have any mods so connector
            // paths remain valid if needed.
            if nid != asc.start_node_id && node.mod_len > 0 && s == 0.0 {
                s = 0.05;
            }
            node_scores.insert(nid, s);
        }
    }

    let mut selected = vec![asc.start_node_id];
    let mut selected_set: FxHashSet<u32> = FxHashSet::default();
    selected_set.insert(asc.start_node_id);
    let mut non_start_used = 0_usize;

    // Multi-step greedy marginal-ROI expansion: at each step, evaluate shortest
    // paths from the current connected subtree to every unallocated Ascendancy
    // node and commit the path maximizing (sum of newly added node scores) / new_nodes.
    while non_start_used < max_points {
        let remaining = max_points - non_start_used;
        let mut parent: FxHashMap<u32, u32> = FxHashMap::default();
        let mut path_len: FxHashMap<u32, usize> = FxHashMap::default();
        let mut bfs = VecDeque::new();

        for &root_nid in &selected {
            path_len.insert(root_nid, 0);
            bfs.push_back(root_nid);
        }

        while let Some(cur) = bfs.pop_front() {
            let cur_len = path_len[&cur];
            if cur_len >= remaining {
                continue;
            }
            for &nbr in graph.neighbours(cur) {
                if !visited.contains(&nbr) || path_len.contains_key(&nbr) {
                    continue;
                }
                path_len.insert(nbr, cur_len + 1);
                parent.insert(nbr, cur);
                bfs.push_back(nbr);
            }
        }

        let mut best_target: Option<(u32, f64, f64, usize, Vec<u32>)> = None;
        for &cand in &reachable {
            if selected_set.contains(&cand) {
                continue;
            }
            let Some(&cost) = path_len.get(&cand) else {
                continue;
            };
            if cost == 0 || cost > remaining {
                continue;
            }

            let mut path = Vec::with_capacity(cost);
            let mut cur = cand;
            while !selected_set.contains(&cur) {
                path.push(cur);
                let Some(&p) = parent.get(&cur) else {
                    path.clear();
                    break;
                };
                cur = p;
            }
            if path.is_empty() {
                continue;
            }
            path.reverse();

            let added_score: f64 = path
                .iter()
                .map(|nid| node_scores.get(nid).copied().unwrap_or(0.0))
                .sum();
            if added_score <= 0.0 {
                continue;
            }
            let roi = added_score / (path.len() as f64);
            let replace = match &best_target {
                None => true,
                Some((best_id, best_roi, best_added, best_cost, _)) => {
                    roi > *best_roi + 1e-9
                        || ((roi - *best_roi).abs() <= 1e-9
                            && (added_score > *best_added + 1e-9
                                || ((added_score - *best_added).abs() <= 1e-9
                                    && (path.len() < *best_cost
                                        || (path.len() == *best_cost && cand < *best_id)))))
                }
            };
            if replace {
                best_target = Some((cand, roi, added_score, path.len(), path));
            }
        }

        let Some((_, _, _, _, best_path)) = best_target else {
            break;
        };
        for nid in best_path {
            if selected_set.insert(nid) {
                selected.push(nid);
                non_start_used += 1;
            }
        }
    }

    selected
}

fn compute_allowed_asc_nodes(ir: &GameIr, niche: &NicheKey) -> Option<FxHashSet<u32>> {
    if niche.ascendancy_id == 0 {
        return Some(FxHashSet::default());
    }
    let class = ir
        .passive_graph
        .classes
        .iter()
        .find(|c| c.class_id == niche.class_id)?;
    let asc = class
        .ascendancies
        .iter()
        .find(|a| u32::from(a.ascend_id) == niche.ascendancy_id)?;
    if asc.start_node_id == 0 || ir.passive_graph.node(asc.start_node_id).is_none() {
        return None;
    }
    let mut allowed = FxHashSet::default();
    let mut queue = VecDeque::new();
    allowed.insert(asc.start_node_id);
    queue.push_back(asc.start_node_id);
    while let Some(cur) = queue.pop_front() {
        for &nbr in ir.passive_graph.neighbours(cur) {
            if let Some(node) = ir.passive_graph.node(nbr)
                && matches!(
                    node.node_type,
                    PassiveNodeType::Ascendancy | PassiveNodeType::AscendancyStart
                )
                && allowed.insert(nbr)
            {
                queue.push_back(nbr);
            }
        }
    }
    Some(allowed)
}

fn node_allowed_in_tree(
    node: &pob_ir::PassiveNode,
    niche: &NicheKey,
    allowed_asc_nodes: Option<&FxHashSet<u32>>,
) -> bool {
    if matches!(
        node.node_type,
        PassiveNodeType::Ascendancy | PassiveNodeType::AscendancyStart
    ) || node.ascendancy_id.is_some()
    {
        if let Some(allowed) = allowed_asc_nodes {
            return allowed.contains(&node.id);
        }
        return node
            .ascendancy_id
            .is_none_or(|asc| niche.ascendancy_id != 0 && u32::from(asc) == niche.ascendancy_id);
    }
    true
}

fn build_dijkstra_graph(
    ir: &GameIr,
    hop_dist: &FxHashMap<u32, u32>,
    step_weight: &FxHashMap<u32, f64>,
    terminals: &[u32],
) -> DijkstraGraph {
    let graph = &ir.passive_graph;
    let mut dense_to_id: Vec<u32> = hop_dist.keys().copied().collect();
    dense_to_id.sort_unstable();
    let num_nodes = dense_to_id.len();

    let mut id_to_dense: FxHashMap<u32, usize> =
        FxHashMap::with_capacity_and_hasher(num_nodes, Default::default());
    let mut weights = Vec::with_capacity(num_nodes);
    for (idx, &nid) in dense_to_id.iter().enumerate() {
        id_to_dense.insert(nid, idx);
        weights.push(step_weight.get(&nid).copied().unwrap_or(1.0));
    }

    let mut adj_offsets = Vec::with_capacity(num_nodes + 1);
    let mut adj_targets = Vec::with_capacity(num_nodes * 3);
    for &nid in &dense_to_id {
        adj_offsets.push(adj_targets.len());
        for &nbr in graph.neighbours(nid) {
            if let Some(&nbr_dense) = id_to_dense.get(&nbr) {
                adj_targets.push(nbr_dense);
            }
        }
    }
    adj_offsets.push(adj_targets.len());

    let mut is_terminal = vec![false; num_nodes];
    let mut term_dense = Vec::with_capacity(terminals.len());
    for &tid in terminals {
        if let Some(&dense) = id_to_dense.get(&tid) {
            is_terminal[dense] = true;
            term_dense.push(dense);
        } else {
            term_dense.push(usize::MAX);
        }
    }

    DijkstraGraph {
        dense_to_id,
        weights,
        adj_offsets,
        adj_targets,
        term_dense,
        is_terminal,
    }
}

fn dijkstra_from_terminal_dense(
    g: &DijkstraGraph,
    src_term_idx: usize,
    dist: &mut [f64],
    prev: &mut [u32],
    settled: &mut [bool],
    heap: &mut BinaryHeap<DijkstraState>,
) -> Vec<Vec<u32>> {
    let n = g.term_dense.len();
    let mut paths = vec![Vec::new(); n];
    let src_dense = g.term_dense[src_term_idx];
    if src_dense == usize::MAX {
        return paths;
    }

    dist.fill(f64::INFINITY);
    prev.fill(u32::MAX);
    settled.fill(false);
    heap.clear();

    let src_id = g.dense_to_id[src_dense];
    let mut remaining_terminals = n;
    dist[src_dense] = 0.0;
    heap.push(DijkstraState {
        cost: 0.0,
        node_id: src_id,
        dense_idx: src_dense,
    });

    while let Some(DijkstraState {
        cost,
        node_id: _,
        dense_idx,
    }) = heap.pop()
    {
        if cost > dist[dense_idx] {
            continue;
        }
        if g.is_terminal[dense_idx] && !settled[dense_idx] {
            settled[dense_idx] = true;
            remaining_terminals -= 1;
            if remaining_terminals == 0 {
                break;
            }
        }
        let start = g.adj_offsets[dense_idx];
        let end = g.adj_offsets[dense_idx + 1];
        for &nbr_dense in &g.adj_targets[start..end] {
            let next_cost = cost + g.weights[nbr_dense];
            if next_cost < dist[nbr_dense] {
                dist[nbr_dense] = next_cost;
                prev[nbr_dense] = dense_idx as u32;
                heap.push(DijkstraState {
                    cost: next_cost,
                    node_id: g.dense_to_id[nbr_dense],
                    dense_idx: nbr_dense,
                });
            }
        }
    }

    for (dst_idx, &dst_dense) in g.term_dense.iter().enumerate() {
        if dst_dense == usize::MAX {
            continue;
        }
        if dst_dense == src_dense {
            paths[dst_idx] = vec![src_id];
            continue;
        }
        if !dist[dst_dense].is_finite() {
            continue;
        }
        let mut path = vec![g.dense_to_id[dst_dense]];
        let mut cur = dst_dense;
        while cur != src_dense {
            let p = prev[cur];
            if p == u32::MAX {
                path.clear();
                break;
            }
            cur = p as usize;
            path.push(g.dense_to_id[cur]);
        }
        path.reverse();
        paths[dst_idx] = path;
    }

    paths
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{DefenseAxis, OffenseAxis};
    use pob_ir::graph::{ClassInfo, PassiveGraph, PassiveNode};
    use pob_ir::stat_ids::baseline_stat_names;
    use pob_ir::{CompiledMod, ModType, StatId};
    use rand::SeedableRng;

    fn build_tree_ir() -> GameIr {
        let mut stat_names = vec!["Unknown".to_string()];
        stat_names.extend(baseline_stat_names().iter().map(|s| (*s).to_string()));

        let mut mods = Vec::new();
        let mut add_mod = |stat: StatId, value: f32| -> (u32, u16) {
            let offset = mods.len() as u32;
            mods.push(CompiledMod {
                stat: stat.as_u16(),
                mod_type: ModType::Inc,
                value,
                flags: 0,
                keyword_flags: 0,
                tag_offset: 0,
                tag_len: 0,
            });
            (offset, 1)
        };

        let (crit_off, crit_len) = add_mod(StatId::CritChance, 25.0);
        let (es_off, es_len) = add_mod(StatId::EnergyShield, 20.0);
        let (poison_off, poison_len) = add_mod(StatId::PoisonChance, 20.0);

        // Graph topology:
        // 1 (ClassStart) -> 2 (Small highway) -> 3 (Notable Crit) -> 4 (Small) -> 5 (JewelSocket)
        //                                     \-> 6 (Small) -> 7 (Notable Poison)
        // 1 -> 8 (Small) -> 9 (Notable ES, near JewelSocket 5 at (22, 2))
        struct NodeSpec<'a> {
            id: u32,
            name: &'a str,
            node_type: PassiveNodeType,
            is_attr: bool,
            mods: (u32, u16),
            x: f32,
            y: f32,
            nbrs: Vec<u32>,
        }
        let adj_lists = vec![
            NodeSpec {
                id: 1,
                name: "Start",
                node_type: PassiveNodeType::ClassStart,
                is_attr: false,
                mods: (0, 0),
                x: 0.0,
                y: 0.0,
                nbrs: vec![2, 8],
            },
            NodeSpec {
                id: 2,
                name: "Highway",
                node_type: PassiveNodeType::Small,
                is_attr: true,
                mods: (0, 0),
                x: 10.0,
                y: 0.0,
                nbrs: vec![1, 3],
            },
            NodeSpec {
                id: 3,
                name: "Crit Hub",
                node_type: PassiveNodeType::Notable,
                is_attr: false,
                mods: (crit_off, crit_len),
                x: 15.0,
                y: 0.0,
                nbrs: vec![2, 4, 6],
            },
            NodeSpec {
                id: 4,
                name: "Path",
                node_type: PassiveNodeType::Small,
                is_attr: false,
                mods: (0, 0),
                x: 18.0,
                y: 0.0,
                nbrs: vec![3, 5],
            },
            NodeSpec {
                id: 5,
                name: "Socket",
                node_type: PassiveNodeType::JewelSocket,
                is_attr: false,
                mods: (0, 0),
                x: 20.0,
                y: 0.0,
                nbrs: vec![4],
            },
            NodeSpec {
                id: 6,
                name: "Path2",
                node_type: PassiveNodeType::Small,
                is_attr: false,
                mods: (0, 0),
                x: 15.0,
                y: 10.0,
                nbrs: vec![3, 7],
            },
            NodeSpec {
                id: 7,
                name: "Poison Hub",
                node_type: PassiveNodeType::Notable,
                is_attr: false,
                mods: (poison_off, poison_len),
                x: 15.0,
                y: 20.0,
                nbrs: vec![6],
            },
            NodeSpec {
                id: 8,
                name: "ES Small",
                node_type: PassiveNodeType::Small,
                is_attr: false,
                mods: (es_off, es_len),
                x: 10.0,
                y: 5.0,
                nbrs: vec![1, 9],
            },
            NodeSpec {
                id: 9,
                name: "ES Notable",
                node_type: PassiveNodeType::Notable,
                is_attr: false,
                mods: (es_off, es_len),
                x: 22.0,
                y: 2.0,
                nbrs: vec![8],
            },
        ];

        let mut adjacency = Vec::new();
        let mut nodes = Vec::new();
        for spec in adj_lists {
            let adj_offset = adjacency.len() as u32;
            let adj_len = spec.nbrs.len() as u16;
            adjacency.extend_from_slice(&spec.nbrs);
            nodes.push(PassiveNode {
                id: spec.id,
                name: spec.name.to_string(),
                node_type: spec.node_type,
                ascendancy_id: None,
                is_attribute_node: spec.is_attr,
                mod_offset: spec.mods.0,
                mod_len: spec.mods.1,
                adj_offset,
                adj_len,
                x: spec.x,
                y: spec.y,
            });
        }

        let dense_index = nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id, i as u32))
            .collect();

        GameIr {
            pob_version: "0_5".to_string(),
            stat_names,
            tag_strings: Vec::new(),
            mods,
            tags: Vec::new(),
            passive_graph: PassiveGraph {
                nodes,
                adjacency,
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
                attribute_pool: Default::default(),
                switch_options: Vec::new(),
            },
            skills: Vec::new(),
            bases: Vec::new(),
            uniques: Vec::new(),
            affixes: Vec::new(),
            runes: Vec::new(),
            mod_templates: vec![],
            granted_skills: vec![],
            ailment_thresholds: vec![],
            patch_constants: Default::default(),
        }
    }

    #[test]
    fn contracted_tree_preserves_connectivity_and_respects_point_cap() {
        let ir = build_tree_ir();
        let niche = NicheKey {
            main_skill: "IceStrikePlayer".to_string(),
            class_id: 10,
            ascendancy_id: 0,
            offense: OffenseAxis::HitCrit,
            defense: DefenseAxis::EvasionEs,
        };
        let tree = ContractedTree::build(&ir, 1, &niche, 32, &[]);
        assert_eq!(tree.terminals[0], 1);

        let all_non_start: Vec<usize> = (1..tree.terminals.len()).collect();
        let allocated = tree.materialize_connected_tree(&all_non_start, 6);
        assert!(allocated.len() <= 6);
        assert!(ir.passive_graph.is_connected(1, &allocated));

        // Deterministic mutations remain connected and within cap.
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut selected = vec![1];
        for _ in 0..10 {
            let (next_terms, next_nodes) = tree.mutate_tree_terminals(&mut rng, &selected, 7);
            assert!(next_nodes.len() <= 7);
            assert!(ir.passive_graph.is_connected(1, &next_nodes));
            selected = next_terms;
        }
    }

    #[test]
    fn spatial_jewel_radius_reweights_nearby_notables() {
        let ir = build_tree_ir();
        let niche = NicheKey {
            main_skill: "IceStrikePlayer".to_string(),
            class_id: 10,
            ascendancy_id: 0,
            offense: OffenseAxis::HitCrit,
            defense: DefenseAxis::EvasionEs,
        };

        let base_tree = ContractedTree::build(&ir, 1, &niche, 32, &[]);
        let es_notable_idx_base = base_tree.terminal_index[&9];
        let base_score = base_tree.terminal_scores[es_notable_idx_base];

        let jewel = JewelRadiusMod {
            socket_node_id: 5,
            radius: 5.0,
            label: "Test Jewel".to_string(),
            small_node_bonus_pct: 50.0,
            notable_bonus_pct: 120.0,
        };
        let boosted_tree = ContractedTree::build(&ir, 1, &niche, 32, &[jewel]);
        let es_notable_idx_boosted = boosted_tree.terminal_index[&9];
        let boosted_score = boosted_tree.terminal_scores[es_notable_idx_boosted];

        assert!(boosted_score > base_score * 2.0);
    }

    #[test]
    fn dual_weapon_set_split_is_disjoint_connected_and_within_24_points() {
        let ir = build_tree_ir();
        let niche = NicheKey {
            main_skill: "IceStrikePlayer".to_string(),
            class_id: 10,
            ascendancy_id: 0,
            offense: OffenseAxis::HitCrit,
            defense: DefenseAxis::EvasionEs,
        };
        let tree = ContractedTree::build(&ir, 1, &niche, 32, &[]);
        let all_terms: Vec<usize> = (1..tree.terminals.len()).collect();
        let all_nodes = tree.materialize_connected_tree(&all_terms, 20);

        let socket_t = tree.terminal_index[&5];
        let poison_t = tree.terminal_index[&7];
        let (shared, ws1, ws2) =
            tree.split_dual_weapon_sets(&ir, &all_nodes, 24, &[socket_t], &[poison_t]);

        assert!(!ws1.is_empty());
        assert!(!ws2.is_empty());
        assert!(ws1.len() <= 24);
        assert!(ws2.len() <= 24);
        assert!(
            ir.passive_graph
                .validate_dual_weapon_set(1, &shared, &ws1, &ws2, 24)
                .is_ok()
        );
    }

    #[test]
    fn dense_notable_cluster_routing_prefers_local_clusters_and_marginal_roi() {
        let mut stat_names = vec!["Unknown".to_string()];
        stat_names.extend(baseline_stat_names().iter().map(|s| (*s).to_string()));

        let mut mods = Vec::new();
        let mut add_mod = |stat: StatId, value: f32| -> (u32, u16) {
            let offset = mods.len() as u32;
            mods.push(CompiledMod {
                stat: stat.as_u16(),
                mod_type: ModType::Inc,
                value,
                flags: 0,
                keyword_flags: 0,
                tag_offset: 0,
                tag_len: 0,
            });
            (offset, 1)
        };

        let (notable_mod_off, notable_mod_len) = add_mod(StatId::CritChance, 30.0);
        let (big_remote_off, big_remote_len) = add_mod(StatId::CritChance, 45.0);

        // Build two branches from Start (1):
        // - Left branch: 2 small nodes -> Cluster Hub (Notable 4) -> 3 nearby Notables (5, 6, 7) within 1-2 hops
        // - Right branch: 12 small highway nodes (100..111) -> single isolated high-score Notable (112)
        type NodeSpec<'a> = (u32, &'a str, PassiveNodeType, bool, (u32, u16), Vec<u32>);
        let mut specs: Vec<NodeSpec<'_>> = vec![
            (
                1,
                "Start",
                PassiveNodeType::ClassStart,
                false,
                (0, 0),
                vec![2, 100],
            ),
            (
                2,
                "Path 1",
                PassiveNodeType::Small,
                true,
                (0, 0),
                vec![1, 3],
            ),
            (
                3,
                "Path 2",
                PassiveNodeType::Small,
                true,
                (0, 0),
                vec![2, 4],
            ),
            (
                4,
                "Cluster Hub",
                PassiveNodeType::Notable,
                false,
                (notable_mod_off, notable_mod_len),
                vec![3, 5, 6, 7],
            ),
            (
                5,
                "Cluster Wing A",
                PassiveNodeType::Notable,
                false,
                (notable_mod_off, notable_mod_len),
                vec![4, 8],
            ),
            (
                8,
                "Cluster Tip A",
                PassiveNodeType::Notable,
                false,
                (notable_mod_off, notable_mod_len),
                vec![5],
            ),
            (
                6,
                "Cluster Wing B",
                PassiveNodeType::Notable,
                false,
                (notable_mod_off, notable_mod_len),
                vec![4],
            ),
            (
                7,
                "Cluster Wing C",
                PassiveNodeType::Notable,
                false,
                (notable_mod_off, notable_mod_len),
                vec![4],
            ),
        ];

        for id in 100..=111_u32 {
            let prev = if id == 100 { 1 } else { id - 1 };
            let next = id + 1;
            specs.push((
                id,
                "Highway",
                PassiveNodeType::Small,
                true,
                (0, 0),
                vec![prev, next],
            ));
        }
        specs.push((
            112,
            "Isolated Far Notable",
            PassiveNodeType::Notable,
            false,
            (big_remote_off, big_remote_len),
            vec![111],
        ));

        let mut adjacency = Vec::new();
        let mut nodes = Vec::new();
        for (id, name, node_type, is_attr, mod_range, nbrs) in specs {
            let adj_offset = adjacency.len() as u32;
            let adj_len = nbrs.len() as u16;
            adjacency.extend_from_slice(&nbrs);
            nodes.push(PassiveNode {
                id,
                name: name.to_string(),
                node_type,
                ascendancy_id: None,
                is_attribute_node: is_attr,
                mod_offset: mod_range.0,
                mod_len: mod_range.1,
                adj_offset,
                adj_len,
                x: id as f32,
                y: 0.0,
            });
        }
        let mut dense_index: Vec<_> = nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id, i as u32))
            .collect();
        dense_index.sort_unstable_by_key(|entry| entry.0);
        let ir = GameIr {
            pob_version: "0_5".to_string(),
            stat_names,
            tag_strings: Vec::new(),
            mods,
            tags: Vec::new(),
            passive_graph: PassiveGraph {
                nodes,
                adjacency,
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
                attribute_pool: Default::default(),
                switch_options: Vec::new(),
            },
            skills: Vec::new(),
            bases: Vec::new(),
            uniques: Vec::new(),
            affixes: Vec::new(),
            runes: Vec::new(),
            mod_templates: vec![],
            granted_skills: vec![],
            ailment_thresholds: vec![],
            patch_constants: Default::default(),
        };

        let niche = NicheKey {
            main_skill: "IceStrikePlayer".to_string(),
            class_id: 10,
            ascendancy_id: 0,
            offense: OffenseAxis::HitCrit,
            defense: DefenseAxis::EvasionEs,
        };

        // Even with a tight terminal cap (5 terminals = Start + 4), distance discount +
        // cluster density bonus must choose the local dense cluster over the far isolated notable.
        let tight_tree = ContractedTree::build(&ir, 1, &niche, 5, &[]);
        assert!(tight_tree.terminal_index.contains_key(&4));
        assert!(tight_tree.terminal_index.contains_key(&5));
        assert!(
            !tight_tree.terminal_index.contains_key(&112),
            "{:?} {:?}",
            tight_tree.terminals,
            tight_tree.terminal_scores
        );

        // With all terminals available and an 8-point budget, marginal-ROI insertion
        // allocates all 5 local notables (4, 5, 6, 7, 8) + 2 small connectors + Start = 8 nodes,
        // instead of wasting points on the 13-hop isolated branch.
        let full_tree = ContractedTree::build(&ir, 1, &niche, 32, &[]);
        let all_terms: Vec<usize> = (1..full_tree.terminals.len()).collect();
        let allocated = full_tree.materialize_connected_tree(&all_terms, 8);
        assert!(allocated.len() <= 8);
        assert!(ir.passive_graph.is_connected(1, &allocated));
        for notable_id in [4_u32, 5, 6, 7, 8] {
            assert!(
                allocated.contains(&notable_id),
                "expected dense cluster notable {notable_id} in {allocated:?}"
            );
        }
        assert!(!allocated.contains(&112));
    }

    #[test]
    fn select_best_ascendancy_nodes_picks_connected_highest_roi_subtree() {
        let mut stat_names = vec!["Unknown".to_string()];
        stat_names.extend(baseline_stat_names().iter().map(|s| (*s).to_string()));

        let mut mods = Vec::new();
        let mut add_mod = |stat: StatId, mod_type: ModType, value: f32| -> (u32, u16) {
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

        let small_crit = add_mod(StatId::CritChance, ModType::Inc, 12.0);
        let big_more_dmg = add_mod(StatId::CritMultiplier, ModType::More, 35.0);
        let small_es = add_mod(StatId::EnergyShield, ModType::Inc, 10.0);
        let mid_es = add_mod(StatId::EnergyShield, ModType::Inc, 20.0);

        // Ascendancy tree rooted at 200:
        // Branch A (high ROI): 200 -> 201 (small) -> 202 (Notable) -> 203 (small) -> 204 (Notable)
        // Branch B (lower ROI): 200 -> 205 (small) -> 206 (Notable)
        let specs = vec![
            (
                1_u32,
                "ClassStart",
                PassiveNodeType::ClassStart,
                None,
                (0, 0),
                vec![],
            ),
            (
                200,
                "AscStart",
                PassiveNodeType::AscendancyStart,
                Some(1),
                (0, 0),
                vec![201, 205],
            ),
            (
                201,
                "Small Crit A1",
                PassiveNodeType::Ascendancy,
                Some(1),
                small_crit,
                vec![200, 202],
            ),
            (
                202,
                "Deadly Ambition",
                PassiveNodeType::Ascendancy,
                Some(1),
                big_more_dmg,
                vec![201, 203],
            ),
            (
                203,
                "Small Crit A2",
                PassiveNodeType::Ascendancy,
                Some(1),
                small_crit,
                vec![202, 204],
            ),
            (
                204,
                "Sundering Strikes",
                PassiveNodeType::Ascendancy,
                Some(1),
                big_more_dmg,
                vec![203],
            ),
            (
                205,
                "Small ES B1",
                PassiveNodeType::Ascendancy,
                Some(1),
                small_es,
                vec![200, 206],
            ),
            (
                206,
                "Minor Ward",
                PassiveNodeType::Ascendancy,
                Some(1),
                mid_es,
                vec![205],
            ),
        ];

        let mut adjacency = Vec::new();
        let mut nodes = Vec::new();
        for (id, name, node_type, asc_id, mod_range, nbrs) in specs {
            let adj_offset = adjacency.len() as u32;
            let adj_len = nbrs.len() as u16;
            adjacency.extend_from_slice(&nbrs);
            nodes.push(PassiveNode {
                id,
                name: name.to_string(),
                node_type,
                ascendancy_id: asc_id,
                is_attribute_node: false,
                mod_offset: mod_range.0,
                mod_len: mod_range.1,
                adj_offset,
                adj_len,
                x: id as f32,
                y: 0.0,
            });
        }
        let dense_index = nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id, i as u32))
            .collect();
        let ir = GameIr {
            pob_version: "0_5".to_string(),
            stat_names,
            tag_strings: Vec::new(),
            mods,
            tags: Vec::new(),
            passive_graph: PassiveGraph {
                nodes,
                adjacency,
                dense_index,
                classes: vec![ClassInfo {
                    class_id: 10,
                    name: "Shadow".to_string(),
                    base_str: 10,
                    base_dex: 20,
                    base_int: 15,
                    start_node_id: 1,
                    ascendancies: vec![pob_ir::graph::AscendancyInfo {
                        ascend_id: 1,
                        class_id: 10,
                        name: "Invoker".to_string(),
                        start_node_id: 200,
                    }],
                }],
                attribute_pool: Default::default(),
                switch_options: Vec::new(),
            },
            skills: Vec::new(),
            bases: Vec::new(),
            uniques: Vec::new(),
            affixes: Vec::new(),
            runes: Vec::new(),
            mod_templates: vec![],
            granted_skills: vec![],
            ailment_thresholds: vec![],
            patch_constants: Default::default(),
        };
        let niche = NicheKey {
            main_skill: "IceStrikePlayer".to_string(),
            class_id: 10,
            ascendancy_id: 1,
            offense: OffenseAxis::HitCrit,
            defense: DefenseAxis::EvasionEs,
        };

        assert!(select_best_ascendancy_nodes(&ir, 10, 0, &niche, 8).is_empty());
        assert!(select_best_ascendancy_nodes(&ir, 10, 1, &niche, 0).is_empty());

        let early = select_best_ascendancy_nodes(&ir, 10, 1, &niche, 2);
        assert_eq!(early[0], 200);
        assert_eq!(early.iter().filter(|&&id| id != 200).count(), 2);
        assert!(ir.passive_graph.is_connected(200, &early));
        assert!(early.contains(&201) && early.contains(&202));

        let mid = select_best_ascendancy_nodes(&ir, 10, 1, &niche, 4);
        assert_eq!(mid.iter().filter(|&&id| id != 200).count(), 4);
        assert!(ir.passive_graph.is_connected(200, &mid));
        for id in [201_u32, 202, 203, 204] {
            assert!(mid.contains(&id), "expected {id} in {mid:?}");
        }

        let late = select_best_ascendancy_nodes(&ir, 10, 1, &niche, 8);
        assert!(late.iter().filter(|&&id| id != 200).count() <= 8);
        assert!(ir.passive_graph.is_connected(200, &late));
        assert!(late.contains(&202) && late.contains(&204) && late.contains(&206));
    }
}
