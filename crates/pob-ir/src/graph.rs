//! Passive tree graph, dense id lookup, and connectivity validation.

use std::collections::VecDeque;

use rkyv::primitive::ArchivedU32;
use rustc_hash::{FxHashMap, FxHashSet};
use thiserror::Error;

/// The kind of passive tree node.
#[repr(u8)]
#[derive(
    Debug,
    Default,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    rkyv::Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
pub enum PassiveNodeType {
    /// A small passive.
    #[default]
    Small = 0,
    /// A notable passive.
    Notable = 1,
    /// A keystone.
    Keystone = 2,
    /// A jewel socket.
    JewelSocket = 3,
    /// A class starting node.
    ClassStart = 4,
    /// A regular ascendancy node.
    Ascendancy = 5,
    /// An ascendancy starting node.
    AscendancyStart = 6,
    /// A mastery node.
    Mastery = 7,
}

impl PassiveNodeType {
    /// Parse the node type string emitted by the raw extractor.
    #[must_use]
    pub fn from_raw_str(value: &str) -> Self {
        match value {
            "Notable" => Self::Notable,
            "Keystone" => Self::Keystone,
            "JewelSocket" => Self::JewelSocket,
            "ClassStart" => Self::ClassStart,
            "Ascendancy" => Self::Ascendancy,
            "AscendancyStart" => Self::AscendancyStart,
            "Mastery" => Self::Mastery,
            _ => Self::Small,
        }
    }
}

/// A single passive tree node.
#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct PassiveNode {
    /// PoB2 node id.
    pub id: u32,
    /// Display name.
    pub name: String,
    /// Node kind.
    pub node_type: PassiveNodeType,
    /// Owning ascendancy id, if any.
    pub ascendancy_id: Option<u16>,
    /// Whether this is a `+10 to an attribute` node.
    pub is_attribute_node: bool,
    /// Start index in `GameIr::mods`.
    pub mod_offset: u32,
    /// Number of mods in `GameIr::mods`.
    pub mod_len: u16,
    /// Start index in [`PassiveGraph::adjacency`].
    pub adj_offset: u32,
    /// Number of neighbours in [`PassiveGraph::adjacency`].
    pub adj_len: u16,
    /// Horizontal tree coordinate.
    pub x: f32,
    /// Vertical tree coordinate.
    pub y: f32,
}

/// A class- or ascendancy-specific replacement mod range on a switchable passive node.
#[derive(Debug, Clone, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct PassiveSwitchOption {
    /// Target PoB2 node id.
    pub node_id: u32,
    /// Class or ascendancy name that activates this variant.
    pub option_name: String,
    /// Start index in `GameIr::mods`.
    pub mod_offset: u32,
    /// Number of mods in `GameIr::mods`.
    pub mod_len: u16,
}

/// The attribute assigned to a flexible `+5 to any Attribute` highway node.
#[repr(u8)]
#[derive(
    Debug,
    Default,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    rkyv::Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
pub enum AttributeChoice {
    /// Strength.
    #[default]
    Str = 0,
    /// Dexterity.
    Dex = 1,
    /// Intelligence.
    Int = 2,
}

impl AttributeChoice {
    /// PoE stat name for this attribute.
    #[must_use]
    pub const fn stat_name(self) -> &'static str {
        match self {
            Self::Str => "Str",
            Self::Dex => "Dex",
            Self::Int => "Int",
        }
    }
}

/// A pool of re-assignable `+5 to any Attribute` highway nodes.
///
/// PoE 2 lets the player choose Strength, Dexterity or Intelligence for each
/// attribute highway node. The assignment is stored as three counters instead
/// of baking a fixed attribute into the tree.
#[derive(
    Debug,
    Clone,
    Default,
    PartialEq,
    Eq,
    rkyv::Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
    serde::Serialize,
    serde::Deserialize,
)]
pub struct HighwayAttributePool {
    /// Node ids that may receive an attribute assignment.
    pub available_nodes: Vec<u32>,
    /// Number of available nodes assigned to Strength.
    pub str_count: u16,
    /// Number of available nodes assigned to Dexterity.
    pub dex_count: u16,
    /// Number of available nodes assigned to Intelligence.
    pub int_count: u16,
}

impl HighwayAttributePool {
    /// Total number of assigned nodes.
    #[must_use]
    pub fn assigned(&self) -> u32 {
        u32::from(self.str_count) + u32::from(self.dex_count) + u32::from(self.int_count)
    }

    /// Whether every assignment fits inside the available node pool.
    #[must_use]
    pub fn is_within_capacity(&self) -> bool {
        self.assigned() <= u32::try_from(self.available_nodes.len()).unwrap_or(u32::MAX)
    }

    /// Validate the pool against a graph.
    pub fn validate(&self, graph: &PassiveGraph) -> Result<(), GraphError> {
        if !self.is_within_capacity() {
            return Err(GraphError::AttributePoolOverflow {
                assigned: self.assigned(),
                available: self.available_nodes.len(),
            });
        }
        for &node_id in &self.available_nodes {
            match graph.node(node_id) {
                Some(node) if node.is_attribute_node => {}
                Some(_) => return Err(GraphError::NotAttributeNode(node_id)),
                None => return Err(GraphError::UnknownNode(node_id)),
            }
        }
        Ok(())
    }

    /// Attribute assigned to the node at `slot` in [`Self::available_nodes`].
    #[must_use]
    pub fn choice_for_slot(&self, slot: usize) -> Option<AttributeChoice> {
        let slot = u32::try_from(slot).ok()?;
        let str_end = u32::from(self.str_count);
        let dex_end = str_end + u32::from(self.dex_count);
        let int_end = dex_end + u32::from(self.int_count);
        if slot >= int_end {
            None
        } else if slot < str_end {
            Some(AttributeChoice::Str)
        } else if slot < dex_end {
            Some(AttributeChoice::Dex)
        } else {
            Some(AttributeChoice::Int)
        }
    }

    /// Attribute assigned to a node id, if the id is part of this pool.
    #[must_use]
    pub fn choice_for_node(&self, node_id: u32) -> Option<AttributeChoice> {
        let slot = self
            .available_nodes
            .iter()
            .position(|candidate| *candidate == node_id)?;
        self.choice_for_slot(slot)
    }
}

/// Passive nodes that are legal without a path back to the class start.
#[derive(
    Debug,
    Clone,
    Default,
    PartialEq,
    Eq,
    rkyv::Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
    serde::Serialize,
    serde::Deserialize,
)]
pub struct DisconnectedAllocations {
    /// Anointed nodes.
    pub anoints: Vec<u32>,
    /// Nodes allocated through the From Nothing keystone.
    pub from_nothing: Vec<u32>,
    /// Nodes allocated through Controlled Metamorphosis.
    pub controlled_metamorphosis: Vec<u32>,
    /// Nodes allocated through Megalomaniac.
    pub megalomaniac: Vec<u32>,
}

impl DisconnectedAllocations {
    /// Iterate over every disconnected node id.
    pub fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.anoints
            .iter()
            .chain(&self.from_nothing)
            .chain(&self.controlled_metamorphosis)
            .chain(&self.megalomaniac)
            .copied()
    }

    /// Whether no disconnected allocation is present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.anoints.is_empty()
            && self.from_nothing.is_empty()
            && self.controlled_metamorphosis.is_empty()
            && self.megalomaniac.is_empty()
    }

    /// Whether a node id is considered disconnected.
    #[must_use]
    pub fn contains(&self, node_id: u32) -> bool {
        self.iter().any(|candidate| candidate == node_id)
    }
}

/// An ascendancy belonging to a class.
#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct AscendancyInfo {
    /// PoB2 ascendancy id.
    pub ascend_id: u16,
    /// Owning class id.
    pub class_id: u32,
    /// Display name.
    pub name: String,
    /// Ascendancy start node id.
    pub start_node_id: u32,
}

/// A playable class.
#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct ClassInfo {
    /// PoB2 class id.
    pub class_id: u32,
    /// Display name.
    pub name: String,
    /// Base strength.
    pub base_str: u16,
    /// Base dexterity.
    pub base_dex: u16,
    /// Base intelligence.
    pub base_int: u16,
    /// Class start node id.
    pub start_node_id: u32,
    /// Ascendancies available to this class.
    pub ascendancies: Vec<AscendancyInfo>,
}

/// Errors raised by passive graph validation.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GraphError {
    /// A referenced node does not exist.
    #[error("unknown passive node {0}")]
    UnknownNode(u32),
    /// The requested subgraph is not connected to the class start.
    #[error("{scope} is not connected to the class start")]
    Disconnected {
        /// Human-readable subgraph name.
        scope: &'static str,
    },
    /// Two sets overlap.
    #[error("{left} and {right} must be disjoint")]
    NotDisjoint {
        /// First set name.
        left: &'static str,
        /// Second set name.
        right: &'static str,
    },
    /// One weapon set exceeds the per-set point budget.
    #[error("{set} has {count} nodes, exceeding the {max}-point limit")]
    TooManyWeaponSetPoints {
        /// Weapon set name.
        set: &'static str,
        /// Number of allocated nodes.
        count: usize,
        /// Maximum permitted.
        max: usize,
    },
    /// More attribute assignments than available highway nodes.
    #[error("{assigned} attribute assignments exceed the {available} available highway nodes")]
    AttributePoolOverflow {
        /// Number of assignments.
        assigned: u32,
        /// Number of available nodes.
        available: usize,
    },
    /// A highway attribute pool referenced a non-attribute passive.
    #[error("passive node {0} is not a flexible attribute node")]
    NotAttributeNode(u32),
    /// Unknown or unconfigured ascendancy for a class.
    #[error("invalid ascendancy {ascendancy_id} for class {class_id}")]
    InvalidAscendancy {
        /// Class id.
        class_id: u32,
        /// Ascendancy id.
        ascendancy_id: u32,
    },
    /// A node does not belong to the selected ascendancy subtree.
    #[error(
        "passive node {node_id} does not belong to ascendancy {ascendancy_id} of class {class_id}"
    )]
    NodeNotInAscendancy {
        /// Node id.
        node_id: u32,
        /// Class id.
        class_id: u32,
        /// Ascendancy id.
        ascendancy_id: u32,
    },
    /// Too many non-start ascendancy nodes were allocated.
    #[error("allocated {count} ascendancy points, exceeding the {max}-point limit")]
    TooManyAscendancyPoints {
        /// Number of allocated non-start ascendancy nodes.
        count: usize,
        /// Maximum permitted.
        max: usize,
    },
}

/// A zero-copy-friendly passive tree.
#[derive(Debug, Clone, Default, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct PassiveGraph {
    /// Nodes in raw extraction order.
    pub nodes: Vec<PassiveNode>,
    /// Flat neighbour arena. Entries are node ids, not dense indices.
    pub adjacency: Vec<u32>,
    /// Sorted `(node_id, dense_index)` pairs for allocation-free lookup.
    pub dense_index: Vec<(u32, u32)>,
    /// Classes and their ascendancies.
    pub classes: Vec<ClassInfo>,
    /// Flexible `+5 to any Attribute` highway node pool.
    pub attribute_pool: HighwayAttributePool,
    /// Class/ascendancy switch variants for `isSwitchable` nodes, sorted by `node_id`.
    pub switch_options: Vec<PassiveSwitchOption>,
}

impl PassiveGraph {
    /// Number of nodes in the graph.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Look up a dense node index by PoB2 node id.
    #[must_use]
    pub fn node_index(&self, node_id: u32) -> Option<usize> {
        self.dense_index
            .binary_search_by_key(&node_id, |entry| entry.0)
            .ok()
            .and_then(|position| self.dense_index.get(position))
            .map(|entry| entry.1 as usize)
    }

    /// Look up a node by PoB2 node id.
    #[must_use]
    pub fn node(&self, node_id: u32) -> Option<&PassiveNode> {
        self.node_index(node_id)
            .and_then(|index| self.nodes.get(index))
    }

    /// Resolve a passive node's `(mod_offset, mod_len)` accounting for PoB2
    /// `isSwitchable` class/ascendancy node replacements (`PassiveSpec.lua:1547`).
    #[must_use]
    pub fn node_mod_range(
        &self,
        node_id: u32,
        class_id: u32,
        ascendancy_id: u32,
    ) -> Option<(u32, u16)> {
        let node = self.node(node_id)?;
        Some(self.node_mod_range_for_node(node, class_id, ascendancy_id))
    }

    /// Resolve a node's effective `(mod_offset, mod_len)` given an already-located [`PassiveNode`].
    #[must_use]
    pub fn node_mod_range_for_node(
        &self,
        node: &PassiveNode,
        class_id: u32,
        ascendancy_id: u32,
    ) -> (u32, u16) {
        let node_id = node.id;
        if !self.switch_options.is_empty() {
            let start = self
                .switch_options
                .partition_point(|opt| opt.node_id < node_id);
            if start < self.switch_options.len() && self.switch_options[start].node_id == node_id {
                let class = self.classes.iter().find(|c| c.class_id == class_id);
                let class_name = class.map(|c| c.name.as_str());
                let asc_name = class.and_then(|c| {
                    c.ascendancies
                        .iter()
                        .find(|a| u32::from(a.ascend_id) == ascendancy_id)
                        .map(|a| a.name.as_str())
                });
                let mut i = start;
                while i < self.switch_options.len() && self.switch_options[i].node_id == node_id {
                    let opt = &self.switch_options[i];
                    if class_name.is_some_and(|n| n == opt.option_name)
                        || asc_name.is_some_and(|n| n == opt.option_name)
                    {
                        return (opt.mod_offset, opt.mod_len);
                    }
                    i += 1;
                }
            }
        }
        (node.mod_offset, node.mod_len)
    }

    /// Return a node's neighbours.
    #[must_use]
    pub fn neighbours(&self, node_id: u32) -> &[u32] {
        let Some(node) = self.node(node_id) else {
            return &[];
        };
        let start = node.adj_offset as usize;
        let end = start.saturating_add(node.adj_len as usize);
        self.adjacency.get(start..end).unwrap_or(&[])
    }

    /// Return every node within `radius` tree units of `center_node_id`.
    ///
    /// Coordinates are stored in the same units as PoB2's passive tree and are
    /// intended for Timeless-jewel-style spatial re-weighting.
    #[must_use]
    pub fn nodes_in_radius(&self, center_node_id: u32, radius: f32) -> Vec<u32> {
        let Some(center) = self.node(center_node_id) else {
            return Vec::new();
        };
        let radius_squared = f64::from(radius.max(0.0)).powi(2);
        let mut result: Vec<u32> = self
            .nodes
            .iter()
            .filter(|node| {
                let dx = f64::from(node.x) - f64::from(center.x);
                let dy = f64::from(node.y) - f64::from(center.y);
                dx * dx + dy * dy <= radius_squared
            })
            .map(|node| node.id)
            .collect();
        result.sort_unstable();
        result
    }

    /// Return true when every allocated node is reachable from `start_node_id`
    /// without leaving the allocated set.
    #[must_use]
    pub fn is_connected(&self, start_node_id: u32, allocated_node_ids: &[u32]) -> bool {
        if self.node_index(start_node_id).is_none() {
            return false;
        }
        if allocated_node_ids.is_empty() {
            return true;
        }

        let mut allowed = FxHashSet::default();
        for &node_id in allocated_node_ids {
            if self.node_index(node_id).is_none() {
                return false;
            }
            allowed.insert(node_id);
        }
        allowed.insert(start_node_id);

        let mut visited = FxHashSet::default();
        let mut queue = VecDeque::new();
        visited.insert(start_node_id);
        queue.push_back(start_node_id);

        while let Some(current) = queue.pop_front() {
            for &neighbour in self.neighbours(current) {
                if allowed.contains(&neighbour) && visited.insert(neighbour) {
                    queue.push_back(neighbour);
                }
            }
        }

        allocated_node_ids
            .iter()
            .all(|node_id| visited.contains(node_id))
    }

    /// Like [`Self::is_connected`], but nodes listed in `disconnected` are
    /// legal without a path to the class start.
    #[must_use]
    pub fn is_connected_with_disconnected(
        &self,
        start_node_id: u32,
        allocated_node_ids: &[u32],
        disconnected: &DisconnectedAllocations,
    ) -> bool {
        if self.node_index(start_node_id).is_none() {
            return false;
        }
        for node_id in disconnected.iter() {
            if self.node_index(node_id).is_none() {
                return false;
            }
        }
        let required: Vec<u32> = allocated_node_ids
            .iter()
            .copied()
            .filter(|node_id| !disconnected.contains(*node_id))
            .collect();
        self.is_connected(start_node_id, &required)
    }

    /// Find a shortest path between two nodes, including both endpoints.
    #[must_use]
    pub fn shortest_path(&self, from_id: u32, to_id: u32) -> Option<Vec<u32>> {
        if self.node_index(from_id).is_none() || self.node_index(to_id).is_none() {
            return None;
        }
        if from_id == to_id {
            return Some(vec![from_id]);
        }

        let mut parents: FxHashMap<u32, u32> = FxHashMap::default();
        let mut visited = FxHashSet::default();
        let mut queue = VecDeque::new();
        visited.insert(from_id);
        queue.push_back(from_id);

        while let Some(current) = queue.pop_front() {
            for &neighbour in self.neighbours(current) {
                if !visited.insert(neighbour) {
                    continue;
                }
                parents.insert(neighbour, current);
                if neighbour == to_id {
                    return Some(reconstruct_path(&parents, from_id, to_id));
                }
                queue.push_back(neighbour);
            }
        }
        None
    }

    /// Validate a dual weapon-set allocation using the standard 24-point cap.
    pub fn validate_dual_weapon_set_standard(
        &self,
        class_start_node_id: u32,
        shared_nodes: &[u32],
        set1_nodes: &[u32],
        set2_nodes: &[u32],
    ) -> Result<(), GraphError> {
        self.validate_dual_weapon_set(
            class_start_node_id,
            shared_nodes,
            set1_nodes,
            set2_nodes,
            24,
        )
    }

    /// Validate shared and per-weapon-set passive allocations.
    ///
    /// The shared tree and both shared-plus-weapon-set trees must remain
    /// connected to the class start. The three sets must be disjoint, and each
    /// weapon set may allocate at most `max_weapon_set_points` nodes.
    pub fn validate_dual_weapon_set(
        &self,
        class_start_node_id: u32,
        shared_nodes: &[u32],
        set1_nodes: &[u32],
        set2_nodes: &[u32],
        max_weapon_set_points: usize,
    ) -> Result<(), GraphError> {
        self.validate_dual_weapon_set_inner(
            class_start_node_id,
            shared_nodes,
            set1_nodes,
            set2_nodes,
            max_weapon_set_points,
            None,
        )
    }

    /// Like [`Self::validate_dual_weapon_set`], but anointed, From Nothing,
    /// Controlled Metamorphosis and Megalomaniac nodes are legal without path
    /// connectivity.
    pub fn validate_dual_weapon_set_with_disconnected(
        &self,
        class_start_node_id: u32,
        shared_nodes: &[u32],
        set1_nodes: &[u32],
        set2_nodes: &[u32],
        max_weapon_set_points: usize,
        disconnected: &DisconnectedAllocations,
    ) -> Result<(), GraphError> {
        self.validate_dual_weapon_set_inner(
            class_start_node_id,
            shared_nodes,
            set1_nodes,
            set2_nodes,
            max_weapon_set_points,
            Some(disconnected),
        )
    }

    fn validate_dual_weapon_set_inner(
        &self,
        class_start_node_id: u32,
        shared_nodes: &[u32],
        set1_nodes: &[u32],
        set2_nodes: &[u32],
        max_weapon_set_points: usize,
        disconnected: Option<&DisconnectedAllocations>,
    ) -> Result<(), GraphError> {
        for &node_id in shared_nodes
            .iter()
            .chain(set1_nodes)
            .chain(set2_nodes)
            .chain(std::iter::once(&class_start_node_id))
        {
            if self.node_index(node_id).is_none() {
                return Err(GraphError::UnknownNode(node_id));
            }
        }

        let is_connected = |allocated: &[u32]| match disconnected {
            Some(disconnected) => {
                self.is_connected_with_disconnected(class_start_node_id, allocated, disconnected)
            }
            None => self.is_connected(class_start_node_id, allocated),
        };

        if !is_connected(shared_nodes) {
            return Err(GraphError::Disconnected {
                scope: "shared nodes",
            });
        }

        let mut set1_union = Vec::with_capacity(shared_nodes.len() + set1_nodes.len());
        set1_union.extend_from_slice(shared_nodes);
        set1_union.extend_from_slice(set1_nodes);
        if !is_connected(&set1_union) {
            return Err(GraphError::Disconnected {
                scope: "shared + weapon set 1",
            });
        }

        let mut set2_union = Vec::with_capacity(shared_nodes.len() + set2_nodes.len());
        set2_union.extend_from_slice(shared_nodes);
        set2_union.extend_from_slice(set2_nodes);
        if !is_connected(&set2_union) {
            return Err(GraphError::Disconnected {
                scope: "shared + weapon set 2",
            });
        }

        let shared: FxHashSet<u32> = shared_nodes.iter().copied().collect();
        let weapon1: FxHashSet<u32> = set1_nodes.iter().copied().collect();
        let weapon2: FxHashSet<u32> = set2_nodes.iter().copied().collect();

        if shared.iter().any(|node_id| weapon1.contains(node_id)) {
            return Err(GraphError::NotDisjoint {
                left: "shared nodes",
                right: "weapon set 1",
            });
        }
        if shared.iter().any(|node_id| weapon2.contains(node_id)) {
            return Err(GraphError::NotDisjoint {
                left: "shared nodes",
                right: "weapon set 2",
            });
        }
        if weapon1.iter().any(|node_id| weapon2.contains(node_id)) {
            return Err(GraphError::NotDisjoint {
                left: "weapon set 1",
                right: "weapon set 2",
            });
        }

        if set1_nodes.len() > max_weapon_set_points {
            return Err(GraphError::TooManyWeaponSetPoints {
                set: "weapon set 1",
                count: set1_nodes.len(),
                max: max_weapon_set_points,
            });
        }
        if set2_nodes.len() > max_weapon_set_points {
            return Err(GraphError::TooManyWeaponSetPoints {
                set: "weapon set 2",
                count: set2_nodes.len(),
                max: max_weapon_set_points,
            });
        }

        Ok(())
    }

    /// Look up ascendancy metadata for `(class_id, ascendancy_id)`.
    #[must_use]
    pub fn ascendancy_info(&self, class_id: u32, ascendancy_id: u32) -> Option<&AscendancyInfo> {
        if ascendancy_id == 0 {
            return None;
        }
        let class = self.classes.iter().find(|c| c.class_id == class_id)?;
        class
            .ascendancies
            .iter()
            .find(|a| u32::from(a.ascend_id) == ascendancy_id)
    }

    /// Return all allocatable (non-start) ascendancy node ids reachable from
    /// `asc.start_node_id` for `(class_id, ascendancy_id)`, sorted ascending.
    #[must_use]
    pub fn ascendancy_nodes_for(&self, class_id: u32, ascendancy_id: u32) -> Vec<u32> {
        let Some(asc) = self.ascendancy_info(class_id, ascendancy_id) else {
            return Vec::new();
        };
        let start_id = asc.start_node_id;
        if start_id == 0 || self.node_index(start_id).is_none() {
            return Vec::new();
        }
        let mut visited = FxHashSet::default();
        let mut queue = VecDeque::new();
        let mut result = Vec::new();
        visited.insert(start_id);
        queue.push_back(start_id);
        while let Some(current) = queue.pop_front() {
            for &neighbour in self.neighbours(current) {
                if let Some(node) = self.node(neighbour)
                    && matches!(
                        node.node_type,
                        PassiveNodeType::Ascendancy | PassiveNodeType::AscendancyStart
                    )
                    && visited.insert(neighbour)
                {
                    if node.node_type == PassiveNodeType::Ascendancy && neighbour != start_id {
                        result.push(neighbour);
                    }
                    queue.push_back(neighbour);
                }
            }
        }
        result.sort_unstable();
        result
    }

    /// Validate an ascendancy subtree allocation rooted at `asc.start_node_id`.
    ///
    /// Verifies every allocated node belongs to the ascendancy subtree, counts
    /// unique non-start ascendancy nodes against `max_points` (8 max at Late),
    /// and checks connectivity from `asc.start_node_id`.
    pub fn validate_ascendancy_allocation(
        &self,
        class_id: u32,
        ascendancy_id: u32,
        asc_nodes: &[u32],
        max_points: usize,
    ) -> Result<(), GraphError> {
        if ascendancy_id == 0 {
            if asc_nodes.is_empty() {
                return Ok(());
            }
            return Err(GraphError::InvalidAscendancy {
                class_id,
                ascendancy_id,
            });
        }
        let Some(asc) = self.ascendancy_info(class_id, ascendancy_id) else {
            return Err(GraphError::InvalidAscendancy {
                class_id,
                ascendancy_id,
            });
        };
        let start_id = asc.start_node_id;
        if start_id == 0 || self.node_index(start_id).is_none() {
            return Err(GraphError::InvalidAscendancy {
                class_id,
                ascendancy_id,
            });
        }

        let mut allowed: FxHashSet<u32> = self
            .ascendancy_nodes_for(class_id, ascendancy_id)
            .into_iter()
            .collect();
        allowed.insert(start_id);

        let mut non_start = FxHashSet::default();
        for &node_id in asc_nodes {
            if self.node_index(node_id).is_none() {
                return Err(GraphError::UnknownNode(node_id));
            }
            if !allowed.contains(&node_id) {
                return Err(GraphError::NodeNotInAscendancy {
                    node_id,
                    class_id,
                    ascendancy_id,
                });
            }
            if node_id != start_id {
                non_start.insert(node_id);
            }
        }

        if non_start.len() > max_points {
            return Err(GraphError::TooManyAscendancyPoints {
                count: non_start.len(),
                max: max_points,
            });
        }

        if !self.is_connected(start_id, asc_nodes) {
            return Err(GraphError::Disconnected {
                scope: "ascendancy nodes",
            });
        }

        Ok(())
    }
}

fn reconstruct_path(parents: &FxHashMap<u32, u32>, from_id: u32, to_id: u32) -> Vec<u32> {
    let mut path = vec![to_id];
    let mut current = to_id;
    while current != from_id {
        let Some(parent) = parents.get(&current).copied() else {
            break;
        };
        path.push(parent);
        current = parent;
    }
    path.reverse();
    path
}

/// Zero-copy view of a [`PassiveGraph`].
impl ArchivedPassiveGraph {
    /// Number of nodes in the graph.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Look up a dense node index by PoB2 node id without allocating.
    #[must_use]
    pub fn node_index(&self, node_id: u32) -> Option<usize> {
        self.dense_index
            .binary_search_by_key(&node_id, |entry| entry.0.to_native())
            .ok()
            .and_then(|position| self.dense_index.get(position))
            .map(|entry| entry.1.to_native() as usize)
    }

    /// Look up a node by PoB2 node id without allocating.
    #[must_use]
    pub fn node(&self, node_id: u32) -> Option<&ArchivedPassiveNode> {
        self.node_index(node_id)
            .and_then(|index| self.nodes.get(index))
    }

    /// Return a node's neighbours as a zero-copy iterator of native ids.
    pub fn neighbours(&self, node_id: u32) -> impl Iterator<Item = u32> + '_ {
        self.neighbours_raw(node_id)
            .iter()
            .map(|value| value.to_native())
    }

    fn neighbours_raw(&self, node_id: u32) -> &[ArchivedU32] {
        let Some(node) = self.node(node_id) else {
            return &[];
        };
        let start = node.adj_offset.to_native() as usize;
        let end = start.saturating_add(node.adj_len.to_native() as usize);
        self.adjacency.get(start..end).unwrap_or(&[])
    }

    /// Return true when every allocated node is reachable from `start_node_id`.
    #[must_use]
    pub fn is_connected(&self, start_node_id: u32, allocated_node_ids: &[u32]) -> bool {
        if self.node_index(start_node_id).is_none() {
            return false;
        }
        if allocated_node_ids.is_empty() {
            return true;
        }

        let mut allowed = FxHashSet::default();
        for &node_id in allocated_node_ids {
            if self.node_index(node_id).is_none() {
                return false;
            }
            allowed.insert(node_id);
        }
        allowed.insert(start_node_id);

        let mut visited = FxHashSet::default();
        let mut queue = VecDeque::new();
        visited.insert(start_node_id);
        queue.push_back(start_node_id);

        while let Some(current) = queue.pop_front() {
            for &neighbour in self.neighbours_raw(current) {
                let neighbour = neighbour.to_native();
                if allowed.contains(&neighbour) && visited.insert(neighbour) {
                    queue.push_back(neighbour);
                }
            }
        }

        allocated_node_ids
            .iter()
            .all(|node_id| visited.contains(node_id))
    }

    /// Like [`Self::is_connected`], but disconnected allocations are legal.
    #[must_use]
    pub fn is_connected_with_disconnected(
        &self,
        start_node_id: u32,
        allocated_node_ids: &[u32],
        disconnected: &DisconnectedAllocations,
    ) -> bool {
        if self.node_index(start_node_id).is_none() {
            return false;
        }
        for node_id in disconnected.iter() {
            if self.node_index(node_id).is_none() {
                return false;
            }
        }
        let required: Vec<u32> = allocated_node_ids
            .iter()
            .copied()
            .filter(|node_id| !disconnected.contains(*node_id))
            .collect();
        self.is_connected(start_node_id, &required)
    }

    /// Return every node within `radius` tree units of `center_node_id`.
    #[must_use]
    pub fn nodes_in_radius(&self, center_node_id: u32, radius: f32) -> Vec<u32> {
        let Some(center) = self.node(center_node_id) else {
            return Vec::new();
        };
        let radius_squared = f64::from(radius.max(0.0)).powi(2);
        let mut result: Vec<u32> = self
            .nodes
            .iter()
            .filter(|node| {
                let dx = f64::from(node.x.to_native()) - f64::from(center.x.to_native());
                let dy = f64::from(node.y.to_native()) - f64::from(center.y.to_native());
                dx * dx + dy * dy <= radius_squared
            })
            .map(|node| node.id.to_native())
            .collect();
        result.sort_unstable();
        result
    }

    /// Find a shortest path between two nodes, including both endpoints.
    #[must_use]
    pub fn shortest_path(&self, from_id: u32, to_id: u32) -> Option<Vec<u32>> {
        if self.node_index(from_id).is_none() || self.node_index(to_id).is_none() {
            return None;
        }
        if from_id == to_id {
            return Some(vec![from_id]);
        }

        let mut parents: FxHashMap<u32, u32> = FxHashMap::default();
        let mut visited = FxHashSet::default();
        let mut queue = VecDeque::new();
        visited.insert(from_id);
        queue.push_back(from_id);

        while let Some(current) = queue.pop_front() {
            for &neighbour in self.neighbours_raw(current) {
                let neighbour = neighbour.to_native();
                if !visited.insert(neighbour) {
                    continue;
                }
                parents.insert(neighbour, current);
                if neighbour == to_id {
                    return Some(reconstruct_path(&parents, from_id, to_id));
                }
                queue.push_back(neighbour);
            }
        }
        None
    }

    /// Validate a dual weapon-set allocation using the standard 24-point cap.
    pub fn validate_dual_weapon_set_standard(
        &self,
        class_start_node_id: u32,
        shared_nodes: &[u32],
        set1_nodes: &[u32],
        set2_nodes: &[u32],
    ) -> Result<(), GraphError> {
        self.validate_dual_weapon_set(
            class_start_node_id,
            shared_nodes,
            set1_nodes,
            set2_nodes,
            24,
        )
    }

    /// Validate shared and per-weapon-set passive allocations.
    pub fn validate_dual_weapon_set(
        &self,
        class_start_node_id: u32,
        shared_nodes: &[u32],
        set1_nodes: &[u32],
        set2_nodes: &[u32],
        max_weapon_set_points: usize,
    ) -> Result<(), GraphError> {
        self.validate_dual_weapon_set_inner(
            class_start_node_id,
            shared_nodes,
            set1_nodes,
            set2_nodes,
            max_weapon_set_points,
            None,
        )
    }

    /// Like [`Self::validate_dual_weapon_set`], but disconnected allocations
    /// are legal without path connectivity.
    pub fn validate_dual_weapon_set_with_disconnected(
        &self,
        class_start_node_id: u32,
        shared_nodes: &[u32],
        set1_nodes: &[u32],
        set2_nodes: &[u32],
        max_weapon_set_points: usize,
        disconnected: &DisconnectedAllocations,
    ) -> Result<(), GraphError> {
        self.validate_dual_weapon_set_inner(
            class_start_node_id,
            shared_nodes,
            set1_nodes,
            set2_nodes,
            max_weapon_set_points,
            Some(disconnected),
        )
    }

    fn validate_dual_weapon_set_inner(
        &self,
        class_start_node_id: u32,
        shared_nodes: &[u32],
        set1_nodes: &[u32],
        set2_nodes: &[u32],
        max_weapon_set_points: usize,
        disconnected: Option<&DisconnectedAllocations>,
    ) -> Result<(), GraphError> {
        for &node_id in shared_nodes
            .iter()
            .chain(set1_nodes)
            .chain(set2_nodes)
            .chain(std::iter::once(&class_start_node_id))
        {
            if self.node_index(node_id).is_none() {
                return Err(GraphError::UnknownNode(node_id));
            }
        }

        let is_connected = |allocated: &[u32]| match disconnected {
            Some(disconnected) => {
                self.is_connected_with_disconnected(class_start_node_id, allocated, disconnected)
            }
            None => self.is_connected(class_start_node_id, allocated),
        };

        if !is_connected(shared_nodes) {
            return Err(GraphError::Disconnected {
                scope: "shared nodes",
            });
        }

        let mut set1_union = Vec::with_capacity(shared_nodes.len() + set1_nodes.len());
        set1_union.extend_from_slice(shared_nodes);
        set1_union.extend_from_slice(set1_nodes);
        if !is_connected(&set1_union) {
            return Err(GraphError::Disconnected {
                scope: "shared + weapon set 1",
            });
        }

        let mut set2_union = Vec::with_capacity(shared_nodes.len() + set2_nodes.len());
        set2_union.extend_from_slice(shared_nodes);
        set2_union.extend_from_slice(set2_nodes);
        if !is_connected(&set2_union) {
            return Err(GraphError::Disconnected {
                scope: "shared + weapon set 2",
            });
        }

        let shared: FxHashSet<u32> = shared_nodes.iter().copied().collect();
        let weapon1: FxHashSet<u32> = set1_nodes.iter().copied().collect();
        let weapon2: FxHashSet<u32> = set2_nodes.iter().copied().collect();

        if shared.iter().any(|node_id| weapon1.contains(node_id)) {
            return Err(GraphError::NotDisjoint {
                left: "shared nodes",
                right: "weapon set 1",
            });
        }
        if shared.iter().any(|node_id| weapon2.contains(node_id)) {
            return Err(GraphError::NotDisjoint {
                left: "shared nodes",
                right: "weapon set 2",
            });
        }
        if weapon1.iter().any(|node_id| weapon2.contains(node_id)) {
            return Err(GraphError::NotDisjoint {
                left: "weapon set 1",
                right: "weapon set 2",
            });
        }

        if set1_nodes.len() > max_weapon_set_points {
            return Err(GraphError::TooManyWeaponSetPoints {
                set: "weapon set 1",
                count: set1_nodes.len(),
                max: max_weapon_set_points,
            });
        }
        if set2_nodes.len() > max_weapon_set_points {
            return Err(GraphError::TooManyWeaponSetPoints {
                set: "weapon set 2",
                count: set2_nodes.len(),
                max: max_weapon_set_points,
            });
        }

        Ok(())
    }

    /// Look up ascendancy metadata for `(class_id, ascendancy_id)`.
    #[must_use]
    pub fn ascendancy_info(
        &self,
        class_id: u32,
        ascendancy_id: u32,
    ) -> Option<&ArchivedAscendancyInfo> {
        if ascendancy_id == 0 {
            return None;
        }
        let class = self
            .classes
            .iter()
            .find(|c| c.class_id.to_native() == class_id)?;
        class
            .ascendancies
            .iter()
            .find(|a| u32::from(a.ascend_id.to_native()) == ascendancy_id)
    }

    /// Return all allocatable (non-start) ascendancy node ids reachable from
    /// `asc.start_node_id` for `(class_id, ascendancy_id)`, sorted ascending.
    #[must_use]
    pub fn ascendancy_nodes_for(&self, class_id: u32, ascendancy_id: u32) -> Vec<u32> {
        let Some(asc) = self.ascendancy_info(class_id, ascendancy_id) else {
            return Vec::new();
        };
        let start_id = asc.start_node_id.to_native();
        if start_id == 0 || self.node_index(start_id).is_none() {
            return Vec::new();
        }
        let mut visited = FxHashSet::default();
        let mut queue = VecDeque::new();
        let mut result = Vec::new();
        visited.insert(start_id);
        queue.push_back(start_id);
        while let Some(current) = queue.pop_front() {
            let nbrs: Vec<u32> = self.neighbours(current).collect();
            for neighbour in nbrs {
                if let Some(node) = self.node(neighbour)
                    && matches!(
                        node.node_type,
                        ArchivedPassiveNodeType::Ascendancy
                            | ArchivedPassiveNodeType::AscendancyStart
                    )
                    && visited.insert(neighbour)
                {
                    if matches!(node.node_type, ArchivedPassiveNodeType::Ascendancy)
                        && neighbour != start_id
                    {
                        result.push(neighbour);
                    }
                    queue.push_back(neighbour);
                }
            }
        }
        result.sort_unstable();
        result
    }

    /// Validate an ascendancy subtree allocation rooted at `asc.start_node_id`.
    pub fn validate_ascendancy_allocation(
        &self,
        class_id: u32,
        ascendancy_id: u32,
        asc_nodes: &[u32],
        max_points: usize,
    ) -> Result<(), GraphError> {
        if ascendancy_id == 0 {
            if asc_nodes.is_empty() {
                return Ok(());
            }
            return Err(GraphError::InvalidAscendancy {
                class_id,
                ascendancy_id,
            });
        }
        let Some(asc) = self.ascendancy_info(class_id, ascendancy_id) else {
            return Err(GraphError::InvalidAscendancy {
                class_id,
                ascendancy_id,
            });
        };
        let start_id = asc.start_node_id.to_native();
        if start_id == 0 || self.node_index(start_id).is_none() {
            return Err(GraphError::InvalidAscendancy {
                class_id,
                ascendancy_id,
            });
        }

        let mut allowed: FxHashSet<u32> = self
            .ascendancy_nodes_for(class_id, ascendancy_id)
            .into_iter()
            .collect();
        allowed.insert(start_id);

        let mut non_start = FxHashSet::default();
        for &node_id in asc_nodes {
            if self.node_index(node_id).is_none() {
                return Err(GraphError::UnknownNode(node_id));
            }
            if !allowed.contains(&node_id) {
                return Err(GraphError::NodeNotInAscendancy {
                    node_id,
                    class_id,
                    ascendancy_id,
                });
            }
            if node_id != start_id {
                non_start.insert(node_id);
            }
        }

        if non_start.len() > max_points {
            return Err(GraphError::TooManyAscendancyPoints {
                count: non_start.len(),
                max: max_points,
            });
        }

        if !self.is_connected(start_id, asc_nodes) {
            return Err(GraphError::Disconnected {
                scope: "ascendancy nodes",
            });
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DisconnectedAllocations, GraphError, HighwayAttributePool, PassiveGraph, PassiveNode,
        PassiveNodeType,
    };

    fn node(id: u32, neighbours: &[u32]) -> (PassiveNode, Vec<u32>) {
        (
            PassiveNode {
                id,
                name: format!("Node {id}"),
                node_type: PassiveNodeType::Small,
                ascendancy_id: None,
                is_attribute_node: false,
                mod_offset: 0,
                mod_len: 0,
                adj_offset: 0,
                adj_len: 0,
                x: 0.0,
                y: 0.0,
            },
            neighbours.to_vec(),
        )
    }

    fn graph(edges: &[(u32, &[u32])]) -> PassiveGraph {
        let mut nodes = Vec::new();
        let mut adjacency = Vec::new();
        for &(id, neighbours) in edges {
            let (mut entry, refs) = node(id, neighbours);
            entry.adj_offset = u32::try_from(adjacency.len()).expect("test adjacency fits u32");
            entry.adj_len = u16::try_from(refs.len()).expect("test neighbours fit u16");
            adjacency.extend_from_slice(&refs);
            nodes.push(entry);
        }
        let mut dense_index: Vec<(u32, u32)> = nodes
            .iter()
            .enumerate()
            .map(|(index, entry)| {
                (
                    entry.id,
                    u32::try_from(index).expect("test node count fits u32"),
                )
            })
            .collect();
        dense_index.sort_unstable_by_key(|entry| entry.0);
        PassiveGraph {
            nodes,
            adjacency,
            dense_index,
            classes: Vec::new(),
            attribute_pool: HighwayAttributePool::default(),
            switch_options: Vec::new(),
        }
    }

    fn line_graph() -> PassiveGraph {
        graph(&[
            (1, &[2]),
            (2, &[1, 3, 100]),
            (3, &[2, 4]),
            (4, &[3]),
            (100, &[2]),
            (200, &[300]),
            (300, &[200]),
        ])
    }

    #[test]
    fn dense_lookup_is_sorted_and_correct() {
        let graph = line_graph();
        assert_eq!(graph.node_index(1), Some(0));
        assert_eq!(graph.node_index(300), Some(6));
        assert_eq!(graph.node_index(999), None);
        assert_eq!(
            graph.node(2).map(|entry| entry.name.as_str()),
            Some("Node 2")
        );
        assert_eq!(graph.neighbours(2), &[1, 3, 100]);
    }

    #[test]
    fn connectivity_respects_allocated_set() {
        let graph = line_graph();
        assert!(graph.is_connected(1, &[2, 3, 4]));
        assert!(graph.is_connected(1, &[2, 100]));
        assert!(!graph.is_connected(1, &[100]));
        assert!(!graph.is_connected(1, &[1, 2, 200]));
        assert!(!graph.is_connected(1, &[999]));
        assert!(graph.is_connected(1, &[]));
        assert!(!graph.is_connected(999, &[]));
    }

    #[test]
    fn shortest_path_follows_edges() {
        let graph = line_graph();
        assert_eq!(graph.shortest_path(1, 4), Some(vec![1, 2, 3, 4]));
        assert_eq!(graph.shortest_path(1, 100), Some(vec![1, 2, 100]));
        assert_eq!(graph.shortest_path(2, 2), Some(vec![2]));
        assert_eq!(graph.shortest_path(1, 200), None);
        assert_eq!(graph.shortest_path(1, 999), None);
    }

    #[test]
    fn dual_weapon_sets_are_validated() {
        let graph = line_graph();
        // 1 = start, 2/3 shared, 100 is weapon set 1, 4 is weapon set 2.
        graph
            .validate_dual_weapon_set(1, &[2, 3], &[100], &[4], 24)
            .expect("valid dual weapon set allocation");

        let disconnected = graph.validate_dual_weapon_set(1, &[2, 3], &[200], &[4], 24);
        assert!(matches!(
            disconnected,
            Err(GraphError::Disconnected {
                scope: "shared + weapon set 1"
            })
        ));

        let overlap = graph.validate_dual_weapon_set(1, &[2, 3], &[3], &[4], 24);
        assert!(matches!(
            overlap,
            Err(GraphError::NotDisjoint {
                left: "shared nodes",
                right: "weapon set 1"
            })
        ));
    }

    #[test]
    fn dual_weapon_sets_enforce_24_point_cap() {
        let mut entries = Vec::new();
        let mut star_neighbours = vec![1_u32];
        star_neighbours.extend(10..=34);
        entries.push((1_u32, vec![2_u32]));
        entries.push((2_u32, star_neighbours));
        for id in 10..=34 {
            entries.push((id, vec![2]));
        }
        let edges: Vec<(u32, &[u32])> = entries
            .iter()
            .map(|(id, neighbours)| (*id, neighbours.as_slice()))
            .collect();
        let graph = graph(&edges);

        let twenty_four: Vec<u32> = (10..=33).collect();
        let twenty_five: Vec<u32> = (10..=34).collect();
        graph
            .validate_dual_weapon_set(1, &[2], &twenty_four, &[], 24)
            .expect("24 nodes are allowed");
        let error = graph
            .validate_dual_weapon_set(1, &[2], &twenty_five, &[], 24)
            .expect_err("25 nodes must be rejected");
        assert!(matches!(
            error,
            GraphError::TooManyWeaponSetPoints {
                set: "weapon set 1",
                count: 25,
                max: 24
            }
        ));
    }

    #[test]
    fn unknown_nodes_are_rejected() {
        let graph = line_graph();
        let error = graph
            .validate_dual_weapon_set(1, &[2], &[999], &[], 24)
            .expect_err("unknown nodes are invalid");
        assert_eq!(error, GraphError::UnknownNode(999));
    }

    #[test]
    fn nodes_in_radius_filters_by_euclidean_distance() {
        let mut g = line_graph();
        // Set coordinates for nodes 1, 2, 3, 4.
        for (id, x, y) in [
            (1, 0.0, 0.0),
            (2, 30.0, 40.0),
            (3, 100.0, 0.0),
            (4, 0.0, 200.0),
        ] {
            let idx = g.node_index(id).expect("node exists");
            g.nodes[idx].x = x;
            g.nodes[idx].y = y;
        }
        // Other nodes remain at (0, 0); check radius 50 around node 1 includes 1 and 2 (dist 50), excludes 3 (dist 100) and 4 (dist 200).
        let in_r50 = g.nodes_in_radius(1, 50.0);
        assert!(in_r50.contains(&1));
        assert!(in_r50.contains(&2));
        assert!(!in_r50.contains(&3));
        assert!(!in_r50.contains(&4));
        assert!(g.nodes_in_radius(999, 100.0).is_empty());
    }

    #[test]
    fn disconnected_allocations_bypass_connectivity_checks() {
        let g = line_graph();
        // Nodes 200 and 300 are disconnected from class start 1.
        assert!(!g.is_connected(1, &[2, 200]));
        let disconnected = DisconnectedAllocations {
            anoints: vec![200],
            from_nothing: vec![300],
            controlled_metamorphosis: Vec::new(),
            megalomaniac: Vec::new(),
        };
        assert!(g.is_connected_with_disconnected(1, &[2, 200, 300], &disconnected));
        g.validate_dual_weapon_set_with_disconnected(
            1,
            &[2, 200],
            &[100],
            &[300],
            24,
            &disconnected,
        )
        .expect("anoints and From Nothing pass connectivity");
    }

    #[test]
    fn highway_attribute_pool_tracks_flexible_assignments() {
        use super::AttributeChoice;
        let mut g = line_graph();
        for id in [2, 3, 4] {
            let idx = g.node_index(id).expect("node exists");
            g.nodes[idx].is_attribute_node = true;
        }
        let pool = HighwayAttributePool {
            available_nodes: vec![2, 3, 4],
            str_count: 1,
            dex_count: 1,
            int_count: 1,
        };
        pool.validate(&g).expect("valid attribute pool");
        assert_eq!(pool.choice_for_node(2), Some(AttributeChoice::Str));
        assert_eq!(pool.choice_for_node(3), Some(AttributeChoice::Dex));
        assert_eq!(pool.choice_for_node(4), Some(AttributeChoice::Int));

        let overflow = HighwayAttributePool {
            available_nodes: vec![2, 3],
            str_count: 2,
            dex_count: 1,
            int_count: 0,
        };
        assert!(matches!(
            overflow.validate(&g),
            Err(GraphError::AttributePoolOverflow {
                assigned: 3,
                available: 2
            })
        ));
    }

    #[test]
    fn ascendancy_nodes_and_validation_work() {
        use super::{AscendancyInfo, ClassInfo};
        let mut g = graph(&[
            (1, &[2]),       // main class start
            (2, &[1, 10]),   // main tree node touching asc start or path
            (10, &[11, 12]), // asc 1 start
            (11, &[10, 13]), // asc 1 small
            (12, &[10]),     // asc 1 small
            (13, &[11, 2]),  // asc 1 notable (connects out to main node 2 like Pathfinder!)
            (20, &[21]),     // asc 2 start (even same ascend_id in diff class)
            (21, &[20]),     // asc 2 small
        ]);
        for id in [10_u32, 20] {
            let idx = g.node_index(id).unwrap();
            g.nodes[idx].node_type = PassiveNodeType::AscendancyStart;
        }
        for id in [11_u32, 12, 13] {
            let idx = g.node_index(id).unwrap();
            g.nodes[idx].node_type = PassiveNodeType::Ascendancy;
            g.nodes[idx].ascendancy_id = Some(2);
        }
        {
            let idx = g.node_index(21).unwrap();
            g.nodes[idx].node_type = PassiveNodeType::Ascendancy;
            g.nodes[idx].ascendancy_id = Some(2);
        }
        g.classes = vec![
            ClassInfo {
                class_id: 2,
                name: "Ranger".to_string(),
                base_str: 7,
                base_dex: 15,
                base_int: 7,
                start_node_id: 1,
                ascendancies: vec![AscendancyInfo {
                    ascend_id: 2,
                    class_id: 2,
                    name: "Pathfinder".to_string(),
                    start_node_id: 10,
                }],
            },
            ClassInfo {
                class_id: 5,
                name: "Witch".to_string(),
                base_str: 7,
                base_dex: 7,
                base_int: 15,
                start_node_id: 1,
                ascendancies: vec![AscendancyInfo {
                    ascend_id: 2,
                    class_id: 5,
                    name: "Blood Mage".to_string(),
                    start_node_id: 20,
                }],
            },
        ];

        assert_eq!(g.ascendancy_nodes_for(2, 2), vec![11, 12, 13]);
        assert_eq!(g.ascendancy_nodes_for(5, 2), vec![21]);
        assert!(g.ascendancy_nodes_for(2, 9).is_empty());

        // Valid allocation (including start node does not count against cap)
        g.validate_ascendancy_allocation(2, 2, &[10, 11, 13], 2)
            .expect("start node should not count against max_points");

        // Too many points
        assert!(matches!(
            g.validate_ascendancy_allocation(2, 2, &[11, 12, 13], 2),
            Err(GraphError::TooManyAscendancyPoints { count: 3, max: 2 })
        ));

        // Disconnected from start_node_id
        assert!(matches!(
            g.validate_ascendancy_allocation(2, 2, &[13], 8),
            Err(GraphError::Disconnected {
                scope: "ascendancy nodes"
            })
        ));

        // Node from another ascendancy or main tree rejected
        assert!(matches!(
            g.validate_ascendancy_allocation(2, 2, &[11, 21], 8),
            Err(GraphError::NodeNotInAscendancy {
                node_id: 21,
                class_id: 2,
                ascendancy_id: 2
            })
        ));
        assert!(matches!(
            g.validate_ascendancy_allocation(2, 2, &[2], 8),
            Err(GraphError::NodeNotInAscendancy {
                node_id: 2,
                class_id: 2,
                ascendancy_id: 2
            })
        ));
    }
}
