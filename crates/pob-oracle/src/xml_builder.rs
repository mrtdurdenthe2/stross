//! BuildSpec data model, PoB2 XML generation/parsing, and the reference builds
//! used by the Phase 0 oracle gate.
//!
//! The reference builds only use data that is present in the vendored
//! PathOfBuilding-PoE2 0_5 data: real gem game IDs, real item base names, real
//! passive node IDs, and real class/ascendancy IDs.

use std::collections::HashMap;
use std::fmt::Write as _;

use anyhow::{Context, Result, anyhow};
use quick_xml::Reader;
use quick_xml::events::Event;
use serde::{Deserialize, Serialize};

/// A complete build description that can be rendered to PoB2 XML.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuildSpec {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub level: u32,
    pub class_name: String,
    pub ascendancy_name: String,
    pub class_id: u32,
    pub ascend_class_id: u32,
    #[serde(default = "default_tree_version")]
    pub tree_version: String,
    #[serde(default = "default_target_version")]
    pub target_version: String,
    #[serde(default = "default_main_socket_group")]
    pub main_socket_group: u32,
    /// Whether the item set uses the second (swap) weapon set.
    #[serde(default)]
    pub use_second_weapon_set: bool,
    #[serde(default)]
    pub passive_nodes: Vec<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub weapon_set1_nodes: Vec<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub weapon_set2_nodes: Vec<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ascendancy_nodes: Vec<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attribute_str_nodes: Vec<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attribute_dex_nodes: Vec<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attribute_int_nodes: Vec<u64>,
    #[serde(default)]
    pub items: Vec<ItemSpec>,
    /// Jewels socketed into tree jewel sockets (`<Sockets>` in the tree spec).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub jewel_sockets: Vec<JewelSocketSpec>,
    #[serde(default)]
    pub skill_groups: Vec<SkillGroupSpec>,
    #[serde(default)]
    pub config: Vec<ConfigInput>,
}

/// One socketed jewel: item id mapped to a passive-tree jewel socket node id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct JewelSocketSpec {
    pub item_id: u32,
    pub node_id: u64,
}

/// A rare or unique item. `raw` is the item text PoB2 copies from the game.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ItemSpec {
    pub id: u32,
    pub raw: String,
    #[serde(default)]
    pub slot: Option<String>,
}

/// One socket group / skill in the Skills tab.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkillGroupSpec {
    #[serde(default)]
    pub label: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub include_in_full_dps: bool,
    #[serde(default = "default_main_active_skill")]
    pub main_active_skill: u32,
    #[serde(default)]
    pub gems: Vec<SkillGemSpec>,
}

/// One gem inside a socket group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkillGemSpec {
    pub name_spec: String,
    pub skill_id: String,
    pub gem_id: String,
    pub variant_id: String,
    #[serde(default = "default_gem_level")]
    pub level: u32,
    #[serde(default)]
    pub quality: u32,
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// 1-based PoB skill part (`skillPart` attribute); 0 = unset/default part.
    #[serde(default)]
    pub skill_part: u32,
}

/// One configuration-tab input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfigInput {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub number: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub string: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boolean: Option<bool>,
}

impl ConfigInput {
    pub fn number(name: impl Into<String>, value: f64) -> Self {
        Self {
            name: name.into(),
            number: Some(value),
            string: None,
            boolean: None,
        }
    }

    pub fn string(name: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            number: None,
            string: Some(value.into()),
            boolean: None,
        }
    }

    pub fn boolean(name: impl Into<String>, value: bool) -> Self {
        Self {
            name: name.into(),
            number: None,
            string: None,
            boolean: Some(value),
        }
    }
}

/// A named reference build and its encoded share code.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceBuild {
    pub name: String,
    pub description: String,
    pub level: u32,
    pub class_name: String,
    pub ascendancy_name: String,
    pub share_code: String,
    pub xml: String,
}

fn default_true() -> bool {
    true
}

fn default_tree_version() -> String {
    "0_5".to_string()
}

fn default_target_version() -> String {
    "0_1".to_string()
}

fn default_main_socket_group() -> u32 {
    1
}

fn default_main_active_skill() -> u32 {
    1
}

fn default_gem_level() -> u32 {
    20
}

fn escape_attr(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '"' => escaped.push_str("&quot;"),
            '\'' => escaped.push_str("&apos;"),
            _ => escaped.push(ch),
        }
    }
    escaped
}

fn escape_text(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            _ => escaped.push(ch),
        }
    }
    escaped
}

/// Render a [`BuildSpec`] as a Path of Building 2 XML document.
pub fn generate_pob2_xml(spec: &BuildSpec) -> String {
    let mut xml = String::with_capacity(4096);
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    xml.push_str("<PathOfBuilding2>\n");

    let _ = writeln!(
        xml,
        "  <Build targetVersion=\"{}\" level=\"{}\" className=\"{}\" ascendClassName=\"{}\" mainSocketGroup=\"{}\"/>",
        escape_attr(&spec.target_version),
        spec.level,
        escape_attr(&spec.class_name),
        escape_attr(&spec.ascendancy_name),
        spec.main_socket_group
    );

    let mut seen_nodes = std::collections::HashSet::new();
    let node_list = spec
        .passive_nodes
        .iter()
        .chain(&spec.ascendancy_nodes)
        .filter(|node| seen_nodes.insert(**node))
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let join_nodes = |nodes: &[u64]| -> String {
        let mut seen = std::collections::HashSet::new();
        nodes
            .iter()
            .filter(|node| seen.insert(**node))
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",")
    };
    let has_spec_children = !spec.weapon_set1_nodes.is_empty()
        || !spec.weapon_set2_nodes.is_empty()
        || !spec.jewel_sockets.is_empty()
        || !spec.attribute_str_nodes.is_empty()
        || !spec.attribute_dex_nodes.is_empty()
        || !spec.attribute_int_nodes.is_empty();
    xml.push_str("  <Tree activeSpec=\"1\">\n");
    let _ = write!(
        xml,
        "    <Spec treeVersion=\"{}\" classId=\"{}\" ascendClassId=\"{}\" nodes=\"{}\"",
        escape_attr(&spec.tree_version),
        spec.class_id,
        spec.ascend_class_id,
        node_list
    );
    if !has_spec_children {
        xml.push_str("/>\n");
    } else {
        xml.push_str(">\n");
        if !spec.weapon_set1_nodes.is_empty() {
            let _ = writeln!(
                xml,
                "      <WeaponSet1 nodes=\"{}\"/>",
                join_nodes(&spec.weapon_set1_nodes)
            );
        }
        if !spec.weapon_set2_nodes.is_empty() {
            let _ = writeln!(
                xml,
                "      <WeaponSet2 nodes=\"{}\"/>",
                join_nodes(&spec.weapon_set2_nodes)
            );
        }
        if !spec.jewel_sockets.is_empty() {
            xml.push_str("      <Sockets>\n");
            for socket in &spec.jewel_sockets {
                let _ = writeln!(
                    xml,
                    "        <Socket itemId=\"{}\" nodeId=\"{}\"/>",
                    socket.item_id, socket.node_id
                );
            }
            xml.push_str("      </Sockets>\n");
        }
        if !spec.attribute_str_nodes.is_empty()
            || !spec.attribute_dex_nodes.is_empty()
            || !spec.attribute_int_nodes.is_empty()
        {
            xml.push_str("      <Overrides>\n");
            let _ = writeln!(
                xml,
                "        <AttributeOverride strNodes=\"{}\" dexNodes=\"{}\" intNodes=\"{}\"/>",
                join_nodes(&spec.attribute_str_nodes),
                join_nodes(&spec.attribute_dex_nodes),
                join_nodes(&spec.attribute_int_nodes),
            );
            xml.push_str("      </Overrides>\n");
        }
        xml.push_str("    </Spec>\n");
    }
    xml.push_str("  </Tree>\n");

    xml.push_str("  <Skills activeSkillSet=\"1\">\n");
    xml.push_str("    <SkillSet id=\"1\" title=\"Default\">\n");
    for group in &spec.skill_groups {
        let _ = write!(
            xml,
            "      <Skill enabled=\"{}\" includeInFullDPS=\"{}\" mainActiveSkill=\"{}\"",
            group.enabled, group.include_in_full_dps, group.main_active_skill
        );
        if !group.label.is_empty() {
            let _ = write!(xml, " label=\"{}\"", escape_attr(&group.label));
        }
        xml.push_str(">\n");
        for gem in &group.gems {
            let _ = write!(
                xml,
                "        <Gem nameSpec=\"{}\" skillId=\"{}\"",
                escape_attr(&gem.name_spec),
                escape_attr(&gem.skill_id),
            );
            if !gem.gem_id.is_empty() {
                let _ = write!(xml, " gemId=\"{}\"", escape_attr(&gem.gem_id));
            }
            if !gem.variant_id.is_empty() {
                let _ = write!(xml, " variantId=\"{}\"", escape_attr(&gem.variant_id));
            }
            if gem.skill_part > 0 {
                let _ = write!(xml, " skillPart=\"{}\"", gem.skill_part);
            }
            let _ = writeln!(
                xml,
                " level=\"{}\" quality=\"{}\" enabled=\"{}\"/>",
                gem.level, gem.quality, gem.enabled
            );
        }
        xml.push_str("      </Skill>\n");
    }
    xml.push_str("    </SkillSet>\n");
    xml.push_str("  </Skills>\n");

    xml.push_str("  <Items activeItemSet=\"1\">\n");
    for item in &spec.items {
        let _ = write!(xml, "    <Item id=\"{}\">", item.id);
        xml.push_str(&escape_text(&item.raw));
        if !item.raw.ends_with('\n') {
            xml.push('\n');
        }
        xml.push_str("</Item>\n");
    }
    xml.push_str("    <ItemSet id=\"1\" title=\"Default\"");
    if spec.use_second_weapon_set {
        xml.push_str(" useSecondWeaponSet=\"true\"");
    }
    xml.push_str(">\n");
    for item in &spec.items {
        if let Some(slot) = &item.slot {
            // PoB2 only applies flask/charm items from slots marked active.
            let active = if slot.starts_with("Flask") || slot.starts_with("Charm") {
                " active=\"true\""
            } else {
                ""
            };
            let _ = writeln!(
                xml,
                "      <Slot name=\"{}\" itemId=\"{}\"{active}/>",
                escape_attr(slot),
                item.id
            );
        }
    }
    xml.push_str("    </ItemSet>\n");
    xml.push_str("  </Items>\n");

    xml.push_str("  <Config activeConfigSet=\"1\">\n");
    xml.push_str("    <ConfigSet id=\"1\" title=\"Default\">\n");
    for input in &spec.config {
        let _ = write!(xml, "      <Input name=\"{}\"", escape_attr(&input.name));
        if let Some(number) = input.number {
            let _ = write!(xml, " number=\"{number}\"");
        } else if let Some(boolean) = input.boolean {
            let _ = write!(xml, " boolean=\"{boolean}\"");
        } else if let Some(string) = &input.string {
            let _ = write!(xml, " string=\"{}\"", escape_attr(string));
        }
        xml.push_str("/>\n");
    }
    xml.push_str("    </ConfigSet>\n");
    xml.push_str("  </Config>\n");
    xml.push_str("</PathOfBuilding2>\n");
    xml
}

fn attr_value(element: &quick_xml::events::BytesStart<'_>, name: &[u8]) -> Option<String> {
    for attribute in element.attributes().with_checks(false).flatten() {
        if attribute.key.as_ref() == name {
            return attribute
                .unescape_value()
                .ok()
                .map(|value| value.into_owned());
        }
    }
    None
}

fn attr_u32(element: &quick_xml::events::BytesStart<'_>, name: &[u8]) -> Option<u32> {
    attr_value(element, name).and_then(|value| value.parse().ok())
}

fn attr_bool(element: &quick_xml::events::BytesStart<'_>, name: &[u8]) -> Option<bool> {
    attr_value(element, name).map(|value| value == "true")
}

fn parse_gem(element: &quick_xml::events::BytesStart<'_>) -> Option<SkillGemSpec> {
    Some(SkillGemSpec {
        name_spec: attr_value(element, b"nameSpec")?,
        skill_id: attr_value(element, b"skillId").unwrap_or_default(),
        gem_id: attr_value(element, b"gemId").unwrap_or_default(),
        variant_id: attr_value(element, b"variantId").unwrap_or_default(),
        level: attr_u32(element, b"level").unwrap_or_else(default_gem_level),
        quality: attr_u32(element, b"quality").unwrap_or(0),
        enabled: attr_bool(element, b"enabled").unwrap_or(true),
        skill_part: attr_u32(element, b"skillPart").unwrap_or(0),
    })
}

/// Parse a Path of Building 2 XML document into a [`BuildSpec`].
pub fn parse_pob2_xml(xml: &str) -> Result<BuildSpec> {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(false);

    let mut spec = BuildSpec {
        name: "Imported build".to_string(),
        description: String::new(),
        level: 1,
        class_name: String::new(),
        ascendancy_name: String::new(),
        class_id: 0,
        ascend_class_id: 0,
        tree_version: default_tree_version(),
        target_version: default_target_version(),
        main_socket_group: default_main_socket_group(),
        use_second_weapon_set: false,
        passive_nodes: Vec::new(),
        weapon_set1_nodes: Vec::new(),
        weapon_set2_nodes: Vec::new(),
        ascendancy_nodes: Vec::new(),
        attribute_str_nodes: Vec::new(),
        attribute_dex_nodes: Vec::new(),
        attribute_int_nodes: Vec::new(),
        items: Vec::new(),
        jewel_sockets: Vec::new(),
        skill_groups: Vec::new(),
        config: Vec::new(),
    };

    let mut current_item: Option<(u32, String)> = None;
    let mut current_skill: Option<SkillGroupSpec> = None;
    let mut slot_assignments: HashMap<u32, String> = HashMap::new();
    let mut saw_root = false;
    let mut buffer = Vec::new();

    loop {
        let event = reader
            .read_event_into(&mut buffer)
            .context("failed to parse PoB2 XML")?;
        match event {
            Event::Start(element) | Event::Empty(element) => match element.local_name().as_ref() {
                b"PathOfBuilding2" => saw_root = true,
                b"Build" => {
                    if let Some(level) = attr_u32(&element, b"level") {
                        spec.level = level.clamp(1, 100);
                    }
                    if let Some(class_name) = attr_value(&element, b"className") {
                        spec.class_name = class_name;
                    }
                    if let Some(ascendancy_name) = attr_value(&element, b"ascendClassName") {
                        spec.ascendancy_name = ascendancy_name;
                    }
                    if let Some(target_version) = attr_value(&element, b"targetVersion") {
                        spec.target_version = target_version;
                    }
                    if let Some(main_socket_group) = attr_u32(&element, b"mainSocketGroup") {
                        spec.main_socket_group = main_socket_group;
                    }
                }
                b"Spec" => {
                    if let Some(tree_version) = attr_value(&element, b"treeVersion") {
                        spec.tree_version = tree_version;
                    }
                    if let Some(class_id) = attr_u32(&element, b"classId") {
                        spec.class_id = class_id;
                    }
                    if let Some(ascend_class_id) = attr_u32(&element, b"ascendClassId") {
                        spec.ascend_class_id = ascend_class_id;
                    }
                    if let Some(nodes) = attr_value(&element, b"nodes") {
                        spec.passive_nodes = nodes
                            .split([',', ' ', '\n', '\r', '\t'])
                            .filter(|node| !node.is_empty())
                            .filter_map(|node| node.parse::<u64>().ok())
                            .collect();
                    }
                }
                b"WeaponSet1" => {
                    if let Some(nodes) = attr_value(&element, b"nodes") {
                        spec.weapon_set1_nodes = nodes
                            .split([',', ' ', '\n', '\r', '\t'])
                            .filter(|node| !node.is_empty())
                            .filter_map(|node| node.parse::<u64>().ok())
                            .collect();
                    }
                }
                b"WeaponSet2" => {
                    if let Some(nodes) = attr_value(&element, b"nodes") {
                        spec.weapon_set2_nodes = nodes
                            .split([',', ' ', '\n', '\r', '\t'])
                            .filter(|node| !node.is_empty())
                            .filter_map(|node| node.parse::<u64>().ok())
                            .collect();
                    }
                }
                b"Socket" => {
                    if let (Some(item_id), Some(node_id)) = (
                        attr_u32(&element, b"itemId"),
                        attr_value(&element, b"nodeId").and_then(|v| v.parse::<u64>().ok()),
                    ) {
                        spec.jewel_sockets
                            .push(JewelSocketSpec { item_id, node_id });
                    }
                }
                b"AttributeOverride" => {
                    let parse_attr = |attr_name: &[u8]| -> Vec<u64> {
                        attr_value(&element, attr_name)
                            .unwrap_or_default()
                            .split([',', ' ', '\n', '\r', '\t'])
                            .filter(|node| !node.is_empty())
                            .filter_map(|node| node.parse::<u64>().ok())
                            .collect()
                    };
                    spec.attribute_str_nodes = parse_attr(b"strNodes");
                    spec.attribute_dex_nodes = parse_attr(b"dexNodes");
                    spec.attribute_int_nodes = parse_attr(b"intNodes");
                }
                b"Skill" => {
                    current_skill = Some(SkillGroupSpec {
                        label: attr_value(&element, b"label").unwrap_or_default(),
                        enabled: attr_bool(&element, b"enabled").unwrap_or(true),
                        include_in_full_dps: attr_bool(&element, b"includeInFullDPS")
                            .unwrap_or(false),
                        main_active_skill: attr_u32(&element, b"mainActiveSkill")
                            .unwrap_or_else(default_main_active_skill),
                        gems: Vec::new(),
                    });
                }
                b"Gem" => {
                    if let Some(gem) = parse_gem(&element)
                        && let Some(skill) = current_skill.as_mut()
                    {
                        skill.gems.push(gem);
                    }
                }
                b"Item" => {
                    if let Some(id) = attr_u32(&element, b"id") {
                        current_item = Some((id, String::new()));
                    }
                }
                b"Slot" => {
                    if let (Some(name), Some(item_id)) =
                        (attr_value(&element, b"name"), attr_u32(&element, b"itemId"))
                    {
                        slot_assignments.insert(item_id, name);
                    }
                }
                b"ItemSet" => {
                    if let Some(use_second) = attr_bool(&element, b"useSecondWeaponSet") {
                        spec.use_second_weapon_set = use_second;
                    }
                }
                b"Input" => {
                    let Some(name) = attr_value(&element, b"name") else {
                        buffer.clear();
                        continue;
                    };
                    let input = if let Some(number) = attr_value(&element, b"number") {
                        ConfigInput::number(name, number.parse().unwrap_or(0.0))
                    } else if let Some(boolean) = attr_value(&element, b"boolean") {
                        ConfigInput::boolean(name, boolean == "true")
                    } else {
                        ConfigInput::string(
                            name,
                            attr_value(&element, b"string").unwrap_or_default(),
                        )
                    };
                    spec.config.push(input);
                }
                _ => {}
            },
            Event::Text(text) => {
                if let Some((_, raw)) = current_item.as_mut() {
                    let decoded = text.unescape().context("failed to unescape item text")?;
                    raw.push_str(&decoded);
                }
            }
            Event::End(element) => match element.local_name().as_ref() {
                b"Item" => {
                    if let Some((id, raw)) = current_item.take() {
                        spec.items.push(ItemSpec {
                            id,
                            raw: raw.trim_end().to_string(),
                            slot: None,
                        });
                    }
                }
                b"Skill" => {
                    if let Some(skill) = current_skill.take() {
                        spec.skill_groups.push(skill);
                    }
                }
                _ => {}
            },
            Event::Eof => break,
            _ => {}
        }
        buffer.clear();
    }

    if !saw_root {
        return Err(anyhow!("missing <PathOfBuilding2> root element"));
    }

    for item in &mut spec.items {
        item.slot = slot_assignments.get(&item.id).cloned();
    }

    // Keep class/ascendancy IDs consistent with the names when the XML only
    // carries names (some hand-authored builds omit the numeric IDs).
    let (class_id, ascend_class_id) =
        class_and_ascendancy_ids(&spec.class_name, &spec.ascendancy_name);
    if spec.class_id == 0 {
        spec.class_id = class_id;
    }
    if spec.ascend_class_id == 0 {
        spec.ascend_class_id = ascend_class_id;
    }

    spec.name = format!(
        "Lv {} {} {}",
        spec.level, spec.ascendancy_name, spec.class_name
    );
    Ok(spec)
}

/// Map human-readable class and ascendancy names to PoB2's tree IDs.
///
/// PoB2 re-keys tree classes by their integer IDs (Ranger=2, Huntress=8,
/// Warrior=6, Mercenary=9, Druid=11, Witch=1, Sorceress=7, Monk=10).
pub fn class_and_ascendancy_ids(class_name: &str, ascendancy_name: &str) -> (u32, u32) {
    let (class_id, ascendancies): (u32, &[&str]) = match class_name {
        "Ranger" => (2, &["Deadeye", "Pathfinder"]),
        "Huntress" => (8, &["Amazon", "Spirit Walker", "Ritualist"]),
        "Warrior" => (6, &["Titan", "Warbringer", "Smith of Kitava"]),
        "Mercenary" => (9, &["Tactician", "Witchhunter", "Gemling Legionnaire"]),
        "Druid" => (11, &["Oracle", "Shaman"]),
        "Witch" => (1, &["Infernalist", "Blood Mage", "Lich", "Abyssal Lich"]),
        "Sorceress" => (7, &["Stormweaver", "Chronomancer", "Disciple of Varashta"]),
        "Monk" => (10, &["Martial Artist", "Invoker", "Acolyte of Chayula"]),
        _ => (0, &[]),
    };

    let ascend_class_id = ascendancies
        .iter()
        .position(|name| *name == ascendancy_name)
        .map(|index| index as u32 + 1)
        .unwrap_or(0);

    (class_id, ascend_class_id)
}

fn make_item(
    id: u32,
    slot: &str,
    name: &str,
    base: &str,
    item_level: u32,
    quality: u32,
    mods: &[&str],
) -> ItemSpec {
    let mut raw = format!("Rarity: RARE\n{name}\n{base}\n--------\nItem Level: {item_level}\n");
    if quality > 0 {
        let _ = writeln!(raw, "Quality: {quality}");
    }
    raw.push_str("--------\n");
    for modifier in mods {
        raw.push_str(modifier);
        raw.push('\n');
    }
    ItemSpec {
        id,
        raw,
        slot: Some(slot.to_string()),
    }
}

fn make_gem(
    name: &str,
    skill_id: &str,
    gem_id: &str,
    variant_id: &str,
    level: u32,
    quality: u32,
) -> SkillGemSpec {
    SkillGemSpec {
        name_spec: name.to_string(),
        skill_id: skill_id.to_string(),
        gem_id: gem_id.to_string(),
        variant_id: variant_id.to_string(),
        level,
        quality,
        enabled: true,
        skill_part: 0,
    }
}

fn make_group(label: &str, gems: Vec<SkillGemSpec>) -> SkillGroupSpec {
    SkillGroupSpec {
        label: label.to_string(),
        enabled: true,
        include_in_full_dps: true,
        main_active_skill: 1,
        gems,
    }
}

#[allow(clippy::too_many_arguments)]
fn base_spec(
    name: &str,
    description: &str,
    level: u32,
    class_name: &str,
    ascendancy_name: &str,
    passive_nodes: Vec<u64>,
    items: Vec<ItemSpec>,
    skill_groups: Vec<SkillGroupSpec>,
    config: Vec<ConfigInput>,
) -> BuildSpec {
    let (class_id, ascend_class_id) = class_and_ascendancy_ids(class_name, ascendancy_name);
    BuildSpec {
        name: name.to_string(),
        description: description.to_string(),
        level,
        class_name: class_name.to_string(),
        ascendancy_name: ascendancy_name.to_string(),
        class_id,
        ascend_class_id,
        tree_version: default_tree_version(),
        target_version: default_target_version(),
        main_socket_group: 1,
        use_second_weapon_set: false,
        passive_nodes,
        weapon_set1_nodes: Vec::new(),
        weapon_set2_nodes: Vec::new(),
        ascendancy_nodes: Vec::new(),
        attribute_str_nodes: Vec::new(),
        attribute_dex_nodes: Vec::new(),
        attribute_int_nodes: Vec::new(),
        items,
        jewel_sockets: Vec::new(),
        skill_groups,
        config,
    }
}

fn early_quarterstaff_build() -> BuildSpec {
    let items = vec![
        make_item(
            1,
            "Weapon 1",
            "Storm Branch",
            "Steelpoint Quarterstaff",
            28,
            20,
            &[
                "Adds 12 to 24 Physical Damage",
                "60% increased Physical Damage",
                "12% increased Attack Speed",
                "25% increased Critical Hit Chance",
            ],
        ),
        make_item(
            2,
            "Body Armour",
            "Crimson Vest",
            "Studded Vest",
            28,
            20,
            &[
                "+50 to maximum Life",
                "+30% increased Evasion Rating",
                "+25% to Fire Resistance",
                "+25% to Cold Resistance",
            ],
        ),
        make_item(
            3,
            "Helmet",
            "Hunter Hood",
            "Runeforged Hunter Hood",
            28,
            0,
            &[
                "+35 to maximum Life",
                "+25% increased Evasion Rating",
                "+15 to Dexterity",
            ],
        ),
        make_item(
            4,
            "Gloves",
            "Grip of the Storm",
            "Runeforged Sectioned Bracers",
            28,
            0,
            &[
                "+30 to maximum Life",
                "+12% increased Attack Speed",
                "+15 to Dexterity",
            ],
        ),
        make_item(
            5,
            "Boots",
            "Trail of the Fox",
            "Steeltoe Boots",
            28,
            0,
            &[
                "+35 to maximum Life",
                "+20% increased Evasion Rating",
                "+20% to Cold Resistance",
                "+10% increased Movement Speed",
            ],
        ),
        make_item(
            6,
            "Amulet",
            "Star Pendant",
            "Amber Amulet",
            28,
            0,
            &[
                "+30 to maximum Life",
                "+20 to Dexterity",
                "+15% increased Critical Damage Bonus",
                "+15% to all Elemental Resistances",
            ],
        ),
        make_item(
            7,
            "Ring 1",
            "Bone Loop",
            "Gold Ring",
            28,
            0,
            &[
                "+25 to maximum Life",
                "+20 to Dexterity",
                "+15% to Fire Resistance",
                "+15% to Lightning Resistance",
            ],
        ),
        make_item(
            8,
            "Ring 2",
            "Blood Band",
            "Gold Ring",
            28,
            0,
            &[
                "+25 to maximum Life",
                "+15 to Intelligence",
                "+15% to Cold Resistance",
                "+15% to Lightning Resistance",
            ],
        ),
        make_item(
            9,
            "Belt",
            "Girdle of the Wolf",
            "Rawhide Belt",
            28,
            0,
            &[
                "+40 to maximum Life",
                "+15% to Chaos Resistance",
                "+10 to all Attributes",
            ],
        ),
    ];

    let gems = vec![
        make_gem(
            "Tempest Flurry",
            "TempestFlurryPlayer",
            "Metadata/Items/Gems/SkillGemTempestFlurry",
            "TempestFlurry",
            10,
            10,
        ),
        make_gem(
            "Lightning Attunement",
            "SupportAddedLightningDamagePlayer",
            "Metadata/Items/Gems/SupportGemLightningInfusion",
            "AddedLightningDamageSupport",
            10,
            10,
        ),
        make_gem(
            "Rapid Attacks I",
            "SupportRapidAttacksPlayer",
            "Metadata/Items/Gems/SupportGemMartialTempo",
            "RapidAttacksSupport",
            10,
            10,
        ),
        make_gem(
            "Elemental Armament I",
            "SupportElementalArmamentPlayer",
            "Metadata/Items/Gems/SupportGemPrimalArmament",
            "ElementalArmamentSupport",
            10,
            10,
        ),
    ];

    base_spec(
        "Lv 28 Monk Quarterstaff Attack (Early)",
        "Early-campaign Tempest Flurry Monk with a rare quarterstaff and basic defences.",
        28,
        "Monk",
        "Martial Artist",
        vec![
            7251, 7576, 8246, 10671, 6330, 5800, 97, 43877, 38501, 24880, 4536, 37514, 2113, 34316,
            535, 630, 2936, 3165, 7793, 8854, 1841, 3209, 327,
        ],
        items,
        vec![make_group("Tempest Flurry", gems)],
        vec![ConfigInput::number("enemyLevel", 28.0)],
    )
}

fn bow_phys_build() -> BuildSpec {
    let items = vec![
        make_item(
            1,
            "Weapon 1",
            "Storm Rain",
            "Militant Bow",
            70,
            20,
            &[
                "Adds 50 to 90 Physical Damage",
                "110% increased Physical Damage",
                "18% increased Attack Speed",
                "30% increased Critical Hit Chance",
                "+25 to Dexterity",
            ],
        ),
        make_item(
            2,
            "Body Armour",
            "Wyrm Vest",
            "Lizardscale Coat",
            70,
            20,
            &[
                "+110 to maximum Life",
                "+55% increased Evasion Rating",
                "+45% to Fire Resistance",
                "+45% to Cold Resistance",
                "+45% to Lightning Resistance",
            ],
        ),
        make_item(
            3,
            "Helmet",
            "Falcon Mask",
            "Desert Cap",
            70,
            20,
            &[
                "+80 to maximum Life",
                "+40% increased Evasion Rating",
                "+25% to Chaos Resistance",
                "+30 to Dexterity",
            ],
        ),
        make_item(
            4,
            "Gloves",
            "Grip of the Hunt",
            "Stalking Bracers",
            70,
            20,
            &[
                "+70 to maximum Life",
                "+25% increased Attack Speed",
                "+25 to Dexterity",
                "+25% to Lightning Resistance",
            ],
        ),
        make_item(
            5,
            "Boots",
            "Trail of the Fox",
            "Embroidered Boots",
            70,
            20,
            &[
                "+70 to maximum Life",
                "+35% increased Evasion Rating",
                "+30% to Cold Resistance",
                "+20% increased Movement Speed",
            ],
        ),
        make_item(
            6,
            "Amulet",
            "Star Pendant",
            "Stellar Amulet",
            70,
            0,
            &[
                "+55 to maximum Life",
                "+35 to Dexterity",
                "+30% increased Critical Damage Bonus",
                "+25% to all Elemental Resistances",
            ],
        ),
        make_item(
            7,
            "Ring 1",
            "Bone Loop",
            "Gold Ring",
            70,
            0,
            &[
                "+45 to maximum Life",
                "+35 to Dexterity",
                "+25% to Fire Resistance",
                "+25% to Lightning Resistance",
            ],
        ),
        make_item(
            8,
            "Ring 2",
            "Blood Band",
            "Gold Ring",
            70,
            0,
            &[
                "+45 to maximum Life",
                "+30 to Dexterity",
                "+20% increased Evasion Rating",
                "+25% to Cold Resistance",
            ],
        ),
        make_item(
            9,
            "Belt",
            "Girdle of the Wolf",
            "Fine Belt",
            70,
            0,
            &[
                "+80 to maximum Life",
                "+40% increased Flask Charges gained",
                "+30% to Chaos Resistance",
                "+20 to all Attributes",
            ],
        ),
        make_item(
            10,
            "Weapon 2",
            "Storm Quiver",
            "Visceral Quiver",
            70,
            20,
            &[
                "+45 to maximum Life",
                "+30% increased Critical Damage Bonus",
                "+25% increased Attack Speed",
                "+30 to Dexterity",
            ],
        ),
    ];

    let gems = vec![
        make_gem(
            "Tornado Shot",
            "TornadoShotPlayer",
            "Metadata/Items/Gems/SkillGemTornadoShot",
            "TornadoShot",
            20,
            20,
        ),
        make_gem(
            "Brutality III",
            "SupportBrutalityPlayerThree",
            "Metadata/Items/Gems/SupportGemBrutalityThree",
            "BrutalitySupportThree",
            20,
            20,
        ),
        make_gem(
            "Heft",
            "SupportHeftPlayer",
            "Metadata/Items/Gem/SupportGemHeft",
            "HeftSupport",
            20,
            20,
        ),
        make_gem(
            "Rapid Attacks III",
            "SupportRapidAttacksPlayerThree",
            "Metadata/Items/Gems/SupportGemMartialTempoThree",
            "RapidAttacksSupportThree",
            20,
            20,
        ),
        make_gem(
            "Inexorable Critical II",
            "SupportInevitableCriticalsPlayerTwo",
            "Metadata/Items/Gems/SupportGemInevitableCriticalTwo",
            "InevitableCriticalsSupportTwo",
            20,
            20,
        ),
        make_gem(
            "Concentrated Area",
            "SupportConcentratedAreaPlayer",
            "Metadata/Items/Gems/SupportGemConcentratedEffect",
            "ConcentratedAreaSupport",
            20,
            20,
        ),
    ];

    base_spec(
        "Lv 70 Ranger Bow Crit/Phys (Mid)",
        "Physical Tornado Shot Deadeye with a rare bow, quiver, and evasion gear.",
        70,
        "Ranger",
        "Deadeye",
        vec![
            7066, 8423, 8573, 18969, 21112, 21218, 21788, 23932, 25586, 31055, 34612, 38993, 45226,
            2455, 2955, 4313, 4844, 6789, 5800, 6330, 7251, 8246, 10671, 97, 43877, 38501, 24880,
            49231, 535, 630, 2936, 3458, 19802, 26176, 13407, 57388, 2511, 56999, 528, 151, 3165,
            7793, 8854, 19482, 33141, 1841, 3209, 3893, 6109, 9405, 11813, 327, 23415, 52295,
            30562,
        ],
        items,
        vec![make_group("Tornado Shot", gems)],
        vec![
            ConfigInput::number("enemyLevel", 70.0),
            ConfigInput::string("enemyIsBoss", "Pinnacle"),
        ],
    )
}

fn monk_crit_build() -> BuildSpec {
    let items = vec![
        make_item(
            1,
            "Weapon 1",
            "Doom Fang",
            "Talon Claw",
            82,
            20,
            &[
                "Adds 80 to 140 Physical Damage",
                "Adds 40 to 70 Cold Damage",
                "150% increased Physical Damage",
                "25% increased Attack Speed",
                "35% increased Critical Hit Chance",
                "+35 to Dexterity",
            ],
        ),
        make_item(
            2,
            "Body Armour",
            "Gloom Mantle",
            "Assassin Garb",
            82,
            20,
            &[
                "+120 to maximum Life",
                "+60% increased Evasion and Energy Shield",
                "+45% to Fire Resistance",
                "+45% to Cold Resistance",
                "+45% to Lightning Resistance",
            ],
        ),
        make_item(
            3,
            "Helmet",
            "Doom Visage",
            "Grand Visage",
            82,
            20,
            &[
                "+80 to maximum Life",
                "+45% increased Energy Shield",
                "+35% to Chaos Resistance",
                "+30 to Intelligence",
            ],
        ),
        make_item(
            4,
            "Gloves",
            "Grip of the Storm",
            "Grand Bracers",
            82,
            20,
            &[
                "+70 to maximum Life",
                "+30% increased Attack Speed",
                "+20 to Dexterity",
                "+25% to Lightning Resistance",
            ],
        ),
        make_item(
            5,
            "Boots",
            "Trail of the Fox",
            "Sleek Boots",
            82,
            20,
            &[
                "+70 to maximum Life",
                "+35% increased Evasion Rating",
                "+30% to Cold Resistance",
                "+20% increased Movement Speed",
            ],
        ),
        make_item(
            6,
            "Amulet",
            "Star Pendant",
            "Stellar Amulet",
            82,
            0,
            &[
                "+60 to maximum Life",
                "+40 to Dexterity",
                "+30% increased Critical Damage Bonus",
                "+25% to all Elemental Resistances",
            ],
        ),
        make_item(
            7,
            "Ring 1",
            "Bone Loop",
            "Gold Ring",
            82,
            0,
            &[
                "+45 to maximum Life",
                "+35 to Dexterity",
                "+25% to Fire Resistance",
                "+25% to Lightning Resistance",
            ],
        ),
        make_item(
            8,
            "Ring 2",
            "Blood Band",
            "Gold Ring",
            82,
            0,
            &[
                "+45 to maximum Life",
                "+30 to Intelligence",
                "+30% increased Energy Shield",
                "+25% to Cold Resistance",
            ],
        ),
        make_item(
            9,
            "Belt",
            "Girdle of the Wolf",
            "Rawhide Belt",
            82,
            0,
            &[
                "+80 to maximum Life",
                "+40% increased Flask Charges gained",
                "+30% to Chaos Resistance",
                "+20 to all Attributes",
            ],
        ),
    ];

    let gems = vec![
        make_gem(
            "Fragments of the Past",
            "FragmentsOfThePastPlayer",
            "Metadata/Items/Gems/SkillGemFragmentsOfThePast",
            "FragmentsOfThePast",
            20,
            20,
        ),
        make_gem(
            "Cold Attunement",
            "SupportAddedColdDamagePlayer",
            "Metadata/Items/Gems/SupportGemColdInfusion",
            "AddedColdDamageSupport",
            20,
            20,
        ),
        make_gem(
            "Rapid Attacks III",
            "SupportRapidAttacksPlayerThree",
            "Metadata/Items/Gems/SupportGemMartialTempoThree",
            "RapidAttacksSupportThree",
            20,
            20,
        ),
        make_gem(
            "Inexorable Critical II",
            "SupportInevitableCriticalsPlayerTwo",
            "Metadata/Items/Gems/SupportGemInevitableCriticalTwo",
            "InevitableCriticalsSupportTwo",
            20,
            20,
        ),
        make_gem(
            "Close Combat II",
            "SupportCloseCombatPlayerTwo",
            "Metadata/Items/Gems/SupportGemCloseCombatTwo",
            "CloseCombatSupportTwo",
            20,
            20,
        ),
        make_gem(
            "Concentrated Area",
            "SupportConcentratedAreaPlayer",
            "Metadata/Items/Gems/SupportGemConcentratedEffect",
            "ConcentratedAreaSupport",
            20,
            20,
        ),
    ];

    base_spec(
        "Lv 82 Monk Dagger/Claw Crit (Mid-Late)",
        "Critical claw Invoker using Fragments of the Past with evasion/energy-shield gear.",
        82,
        "Monk",
        "Invoker",
        vec![
            7251, 8246, 10671, 17724, 37691, 53698, 42750, 29270, 59180, 97, 43877, 38501, 24880,
            49231, 63445, 50635, 35863, 6330, 15207, 23259, 34074, 21070, 54983, 535, 630, 2936,
            3458, 19802, 26176, 13407, 20677, 28267, 50562, 57388, 2511, 56999, 61601, 3165, 7793,
            8854, 19482, 33141, 36696, 2254, 3215, 4061, 6006, 7424, 13537, 15408, 19355, 27491,
            44299, 62230, 327, 23415, 52295, 30562, 62984, 49356, 1841, 3209, 3893, 6109, 9405,
            11813, 14418, 15625,
        ],
        items,
        vec![make_group("Fragments of the Past", gems)],
        vec![
            ConfigInput::number("enemyLevel", 82.0),
            ConfigInput::string("enemyIsBoss", "Pinnacle"),
        ],
    )
}

fn spear_build() -> BuildSpec {
    let items = vec![
        make_item(
            1,
            "Weapon 1",
            "Blood Thorn",
            "Grand Spear",
            88,
            20,
            &[
                "Adds 70 to 110 Physical Damage",
                "135% increased Physical Damage",
                "20% increased Attack Speed",
                "30% increased Critical Hit Chance",
                "+30 to Strength",
            ],
        ),
        make_item(
            2,
            "Weapon 2",
            "Bulwark",
            "Fortress Tower Shield",
            88,
            20,
            &[
                "+120 to maximum Life",
                "+80% increased Armour",
                "+5% to all maximum Elemental Resistances",
                "+40% to Fire Resistance",
                "+40% to Cold Resistance",
                "+40% to Lightning Resistance",
            ],
        ),
        make_item(
            3,
            "Body Armour",
            "Doom Plate",
            "Warlord Cuirass",
            88,
            20,
            &[
                "+140 to maximum Life",
                "+80% increased Armour",
                "+50% increased Evasion Rating",
                "+40% to Chaos Resistance",
                "+30 to Strength",
            ],
        ),
        make_item(
            4,
            "Helmet",
            "War Crown",
            "Imperial Greathelm",
            88,
            20,
            &[
                "+90 to maximum Life",
                "+70% increased Armour",
                "+30% to Chaos Resistance",
                "+30 to Strength",
            ],
        ),
        make_item(
            5,
            "Gloves",
            "Iron Grip",
            "Massive Mitts",
            88,
            20,
            &[
                "+75 to maximum Life",
                "+25% increased Attack Speed",
                "+20 to Strength",
                "+25% to Lightning Resistance",
            ],
        ),
        make_item(
            6,
            "Boots",
            "War March",
            "Runeforged Tasalian Greaves",
            88,
            20,
            &[
                "+80 to maximum Life",
                "+60% increased Armour",
                "+30% to Cold Resistance",
                "+20% increased Movement Speed",
            ],
        ),
        make_item(
            7,
            "Amulet",
            "Star Pendant",
            "Stellar Amulet",
            88,
            0,
            &[
                "+60 to maximum Life",
                "+40 to Strength",
                "+35% increased Critical Damage Bonus",
                "+25% to all Elemental Resistances",
            ],
        ),
        make_item(
            8,
            "Ring 1",
            "Bone Loop",
            "Gold Ring",
            88,
            0,
            &[
                "+45 to maximum Life",
                "+35 to Strength",
                "+30% to Fire Resistance",
                "+25% to Lightning Resistance",
            ],
        ),
        make_item(
            9,
            "Ring 2",
            "Blood Band",
            "Gold Ring",
            88,
            0,
            &[
                "+45 to maximum Life",
                "+30 to Dexterity",
                "+20% increased Armour",
                "+25% to Cold Resistance",
            ],
        ),
        make_item(
            10,
            "Belt",
            "Girdle of the Wolf",
            "Fine Belt",
            88,
            0,
            &[
                "+85 to maximum Life",
                "+40% increased Flask Charges gained",
                "+35% to Chaos Resistance",
                "+25 to all Attributes",
            ],
        ),
    ];

    let gems = vec![
        make_gem(
            "Blood Hunt",
            "BloodHuntPlayer",
            "Metadata/Items/Gems/SkillGemBloodHunt",
            "BloodHunt",
            20,
            20,
        ),
        make_gem(
            "Impale",
            "SupportImpalePlayer",
            "Metadata/Items/Gem/SupportGemImpale",
            "ImpaleSupport",
            20,
            20,
        ),
        make_gem(
            "Brutality III",
            "SupportBrutalityPlayerThree",
            "Metadata/Items/Gems/SupportGemBrutalityThree",
            "BrutalitySupportThree",
            20,
            20,
        ),
        make_gem(
            "Heft",
            "SupportHeftPlayer",
            "Metadata/Items/Gem/SupportGemHeft",
            "HeftSupport",
            20,
            20,
        ),
        make_gem(
            "Rapid Attacks III",
            "SupportRapidAttacksPlayerThree",
            "Metadata/Items/Gems/SupportGemMartialTempoThree",
            "RapidAttacksSupportThree",
            20,
            20,
        ),
        make_gem(
            "Inexorable Critical II",
            "SupportInevitableCriticalsPlayerTwo",
            "Metadata/Items/Gems/SupportGemInevitableCriticalTwo",
            "InevitableCriticalsSupportTwo",
            20,
            20,
        ),
    ];

    base_spec(
        "Lv 88 Huntress Spear Impale/Crit (Late)",
        "Blood Hunt Amazon with a rare spear and tower shield, built around impale and critical strikes.",
        88,
        "Huntress",
        "Amazon",
        vec![
            9240, 10265, 13895, 19767, 20105, 21225, 35223, 36677, 55680, 61112, 9227, 3027, 3652,
            6490, 8831, 1599, 35173, 5800, 6330, 7251, 7576, 8246, 10671, 97, 43877, 38501, 24880,
            49231, 535, 630, 2936, 3458, 19802, 26176, 13407, 20677, 28267, 50562, 57388, 2511,
            56999, 61601, 3165, 7793, 8854, 19482, 33141, 36696, 1841, 3209, 3893, 6109, 9405,
            11813, 14418, 15625, 327, 23415, 52295, 30562, 62984, 49356,
        ],
        items,
        vec![make_group("Blood Hunt", gems)],
        vec![
            ConfigInput::number("enemyLevel", 85.0),
            ConfigInput::string("enemyIsBoss", "Pinnacle"),
        ],
    )
}

fn bow_poison_build() -> BuildSpec {
    let items = vec![
        make_item(
            1,
            "Weapon 1",
            "Doom String",
            "Obliterator Bow",
            95,
            20,
            &[
                "Adds 30 to 50 Physical Damage",
                "Adds 60 to 90 Chaos Damage",
                "120% increased Physical Damage",
                "100% increased Chaos Damage",
                "20% increased Attack Speed",
                "+30 to Dexterity",
            ],
        ),
        make_item(
            2,
            "Body Armour",
            "Night Shroud",
            "Assassin Garb",
            95,
            20,
            &[
                "+130 to maximum Life",
                "+90% increased Evasion and Energy Shield",
                "+50% to Fire Resistance",
                "+50% to Cold Resistance",
                "+50% to Lightning Resistance",
                "+25% to Chaos Resistance",
            ],
        ),
        make_item(
            3,
            "Helmet",
            "Shadow Crown",
            "Kamasan Tiara",
            95,
            20,
            &[
                "+90 to maximum Life",
                "+70% increased Energy Shield",
                "+40% to Chaos Resistance",
                "+35 to Intelligence",
            ],
        ),
        make_item(
            4,
            "Gloves",
            "Grip of the Viper",
            "Stalking Bracers",
            95,
            20,
            &[
                "+80 to maximum Life",
                "+30% increased Attack Speed",
                "+30 to Dexterity",
                "+30% to Chaos Resistance",
            ],
        ),
        make_item(
            5,
            "Boots",
            "Trail of the Shadow",
            "Embroidered Boots",
            95,
            20,
            &[
                "+80 to maximum Life",
                "+50% increased Evasion Rating",
                "+35% to Cold Resistance",
                "+25% increased Movement Speed",
            ],
        ),
        make_item(
            6,
            "Amulet",
            "Star Pendant",
            "Stellar Amulet",
            95,
            0,
            &[
                "+65 to maximum Life",
                "+40 to Dexterity",
                "+35% increased Critical Damage Bonus",
                "+30% to all Elemental Resistances",
            ],
        ),
        make_item(
            7,
            "Ring 1",
            "Bone Loop",
            "Gold Ring",
            95,
            0,
            &[
                "+50 to maximum Life",
                "+40 to Dexterity",
                "+30% to Fire Resistance",
                "+30% to Lightning Resistance",
            ],
        ),
        make_item(
            8,
            "Ring 2",
            "Blood Band",
            "Gold Ring",
            95,
            0,
            &[
                "+50 to maximum Life",
                "+35 to Intelligence",
                "+25% increased Energy Shield",
                "+30% to Cold Resistance",
            ],
        ),
        make_item(
            9,
            "Belt",
            "Girdle of the Wolf",
            "Fine Belt",
            95,
            0,
            &[
                "+90 to maximum Life",
                "+40% increased Flask Charges gained",
                "+40% to Chaos Resistance",
                "+25 to all Attributes",
            ],
        ),
        make_item(
            10,
            "Weapon 2",
            "Venom Quiver",
            "Visceral Quiver",
            95,
            20,
            &[
                "+50 to maximum Life",
                "+35% increased Critical Damage Bonus",
                "+25% increased Attack Speed",
                "+35 to Dexterity",
                "+20% to Chaos Resistance",
            ],
        ),
    ];

    let gems = vec![
        make_gem(
            "Poisonburst Arrow",
            "PoisonBurstArrowPlayer",
            "Metadata/Items/Gem/SkillGemPoisonBurstArrow",
            "PoisonBurstArrow",
            20,
            20,
        ),
        make_gem(
            "Poison III",
            "SupportPoisonPlayerThree",
            "Metadata/Items/Gems/SupportGemEnvenomThree",
            "PoisonSupportThree",
            20,
            20,
        ),
        make_gem(
            "Deadly Poison II",
            "SupportDeadlyPoisonPlayerTwo",
            "Metadata/Items/Gems/SupportGemDeadlyPoisonTwo",
            "DeadlyPoisonSupportTwo",
            20,
            20,
        ),
        make_gem(
            "Escalating Poison",
            "SupportEscalatingPoisonPlayer",
            "Metadata/Items/Gems/SupportGemComorbidity",
            "EscalatingPoisonSupport",
            20,
            20,
        ),
        make_gem(
            "Rapid Attacks III",
            "SupportRapidAttacksPlayerThree",
            "Metadata/Items/Gems/SupportGemMartialTempoThree",
            "RapidAttacksSupportThree",
            20,
            20,
        ),
        make_gem(
            "Inexorable Critical II",
            "SupportInevitableCriticalsPlayerTwo",
            "Metadata/Items/Gems/SupportGemInevitableCriticalTwo",
            "InevitableCriticalsSupportTwo",
            20,
            20,
        ),
    ];

    base_spec(
        "Lv 95 Pathfinder Bow Poison (Pinnacle)",
        "Poisonburst Arrow Pathfinder stacking poison with evasion/energy-shield defences.",
        95,
        "Ranger",
        "Pathfinder",
        vec![
            1073, 4083, 5048, 6951, 14508, 14882, 23608, 28976, 29458, 35644, 45193, 46069, 50184,
            53595, 59644, 63431, 63759, 6088, 42959, 2500, 25337, 34990, 858, 4925, 5186, 6800,
            12367, 2138, 52191, 7066, 8423, 8573, 18969, 21112, 21218, 2455, 2955, 4313, 4844,
            5800, 6330, 7251, 8246, 97, 43877, 38501, 24880, 535, 630, 2936, 3458, 13407, 20677,
            57388, 56999, 528, 116, 327, 506, 1546, 2254, 3215, 4061, 6006, 7424, 13537, 15408,
            19355, 27491, 44299, 62230, 23415, 52295, 30562, 62984, 49356, 1841, 3209, 3893, 6109,
            9405, 11813, 14418, 15625, 3165, 7793, 8854, 19482, 33141, 36696,
        ],
        items,
        vec![make_group("Poisonburst Arrow", gems)],
        vec![
            ConfigInput::number("enemyLevel", 85.0),
            ConfigInput::string("enemyIsBoss", "Pinnacle"),
        ],
    )
}

/// The five Phase 0 reference builds, encoded as PoB2 share codes.
pub fn reference_builds() -> Vec<ReferenceBuild> {
    let specs = [
        early_quarterstaff_build(),
        bow_phys_build(),
        monk_crit_build(),
        spear_build(),
        bow_poison_build(),
    ];

    specs
        .into_iter()
        .map(|spec| {
            let xml = generate_pob2_xml(&spec);
            let share_code = crate::share_code::encode_share_code(&xml)
                .expect("reference build XML is always valid UTF-8");
            ReferenceBuild {
                name: spec.name.clone(),
                description: spec.description.clone(),
                level: spec.level,
                class_name: spec.class_name.clone(),
                ascendancy_name: spec.ascendancy_name.clone(),
                share_code,
                xml,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{
        BuildSpec, class_and_ascendancy_ids, generate_pob2_xml, parse_pob2_xml, reference_builds,
    };
    use crate::share_code::decode_share_code;

    #[test]
    fn class_ids_match_pob2_tree() {
        assert_eq!(class_and_ascendancy_ids("Ranger", "Deadeye"), (2, 1));
        assert_eq!(class_and_ascendancy_ids("Ranger", "Pathfinder"), (2, 2));
        assert_eq!(class_and_ascendancy_ids("Monk", "Invoker"), (10, 2));
        assert_eq!(class_and_ascendancy_ids("Monk", "Martial Artist"), (10, 1));
        assert_eq!(class_and_ascendancy_ids("Huntress", "Amazon"), (8, 1));
        assert_eq!(class_and_ascendancy_ids("Witch", "Lich"), (1, 3));
    }

    #[test]
    fn generated_xml_round_trips() {
        let spec = &reference_builds()[0];
        let parsed = parse_pob2_xml(&spec.xml).expect("parse");
        assert_eq!(parsed.level, 28);
        assert_eq!(parsed.class_name, "Monk");
        assert_eq!(parsed.ascendancy_name, "Martial Artist");
        assert_eq!(parsed.class_id, 10);
        assert_eq!(parsed.ascend_class_id, 1);
        assert_eq!(parsed.tree_version, "0_5");
        assert!(!parsed.passive_nodes.is_empty());
        assert_eq!(parsed.items.len(), 9);
        assert_eq!(parsed.skill_groups.len(), 1);
        assert_eq!(parsed.skill_groups[0].gems.len(), 4);
        assert!(parsed.config.iter().any(|input| input.name == "enemyLevel"));
    }

    #[test]
    fn generated_xml_is_reexported_without_loss() {
        let spec = reference_builds().remove(2);
        let parsed = parse_pob2_xml(&spec.xml).expect("parse");
        let regenerated = generate_pob2_xml(&parsed);
        let reparsed = parse_pob2_xml(&regenerated).expect("reparse");
        assert_eq!(parsed, reparsed);
    }

    #[test]
    fn reference_builds_are_distinct_and_valid_share_codes() {
        let builds = reference_builds();
        assert_eq!(builds.len(), 5);
        let mut names = std::collections::HashSet::new();
        let mut codes = std::collections::HashSet::new();
        for build in &builds {
            assert!(names.insert(build.name.clone()));
            assert!(codes.insert(build.share_code.clone()));
            let decoded = decode_share_code(&build.share_code).expect("decode");
            assert_eq!(decoded, build.xml);
            let parsed = parse_pob2_xml(&decoded).expect("parse");
            assert_eq!(parsed.level, build.level);
            assert!(!parsed.passive_nodes.is_empty());
            assert!(!parsed.items.is_empty());
            assert!(!parsed.skill_groups.is_empty());
            assert!(!parsed.skill_groups[0].gems.is_empty());
        }
    }

    #[test]
    fn parse_rejects_missing_root() {
        assert!(parse_pob2_xml("<Build/>").is_err());
    }

    #[test]
    fn empty_build_spec_still_renders() {
        let spec = BuildSpec {
            name: "empty".to_string(),
            description: String::new(),
            level: 1,
            class_name: "Witch".to_string(),
            ascendancy_name: "Infernalist".to_string(),
            class_id: 1,
            ascend_class_id: 1,
            tree_version: "0_5".to_string(),
            target_version: "0_1".to_string(),
            main_socket_group: 1,
            use_second_weapon_set: false,
            passive_nodes: Vec::new(),
            weapon_set1_nodes: Vec::new(),
            weapon_set2_nodes: Vec::new(),
            ascendancy_nodes: Vec::new(),
            attribute_str_nodes: Vec::new(),
            attribute_dex_nodes: Vec::new(),
            attribute_int_nodes: Vec::new(),
            items: Vec::new(),
            jewel_sockets: Vec::new(),
            skill_groups: Vec::new(),
            config: Vec::new(),
        };
        let xml = generate_pob2_xml(&spec);
        let parsed = parse_pob2_xml(&xml).expect("parse");
        assert_eq!(parsed.class_name, "Witch");
    }
}
