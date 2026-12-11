//! Import a parsed PoB2 [`BuildSpec`] into a native [`CalcBuildInput`].
//!
//! Item text lines are converted to compiled mods with a pattern table
//! covering the common PoE 2 stat lines. Lines outside the table (and
//! approximations such as tagless gem-level bonuses or template unique
//! values) are reported in [`ImportReport`] so audits can surface exactly
//! which mechanics the native calculator could not see.

use pob_calc::input::{
    ActiveSkillInput, CalcBuildInput, CharmInput, FlaskInput, FlaskKind, SocketedJewel,
    SupportGemInput,
};
use pob_calc::weapon::{
    ArmourBaseStats, CatalystKind, CatalystQuality, EquipmentSet, ItemSlot, ParsedItem, RuneSocket,
    WeaponBaseStats, is_local_armour_stat, is_local_weapon_mod,
};
use pob_calc::{CompiledMod, KeywordFlags, ModFlags, ModType, Tag};
use pob_ir::schema::{GameIr, SkillIr};
use pob_ir::{DisconnectedAllocations, GrantedSkillSource, HighwayAttributePool, PassiveNodeType};

use crate::xml_builder::BuildSpec;

/// Conversion coverage report for [`spec_to_calc_input`].
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct ImportReport {
    /// Item/skill lines that could not be converted to native mods.
    pub unparsed_lines: Vec<String>,
    /// Approximations applied during conversion (human-readable).
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Category {
    Weapon,
    Armour,
    OffHand,
    Jewellery,
}

fn cmod(
    ir: &GameIr,
    stat_name: &str,
    mod_type: ModType,
    value: f32,
    flags: ModFlags,
    keyword_flags: u64,
) -> Option<CompiledMod> {
    let stat = ir.stat_id_of(stat_name)?;
    Some(CompiledMod {
        stat,
        mod_type,
        value,
        flags: flags.bits(),
        keyword_flags,
        tag_offset: 0,
        tag_len: 0,
    })
}

fn leading_number(text: &str) -> Option<(f32, &str)> {
    let text = text.trim_start();
    let mut end = 0;
    for (i, ch) in text.char_indices() {
        if ch.is_ascii_digit() || ch == '.' || (ch == '-' && i == 0) {
            end = i + ch.len_utf8();
        } else {
            break;
        }
    }
    if end == 0 {
        return None;
    }
    text[..end].parse::<f32>().ok().map(|v| (v, &text[end..]))
}

/// Convert one item mod line into compiled mods, if recognised.
fn parse_mod_line(ir: &GameIr, line: &str) -> Option<Vec<CompiledMod>> {
    parse_hand_mod_line(ir, line).or_else(|| parse_template_line(ir, line))
}

/// Match an item line against the IR's verified PoB2 text templates and
/// rebuild the exact compiled mods PoB2 parses from it.
///
/// Templates carry the full modifier signature (stat, type, flags, keyword
/// flags, tags) but not values: captured placeholder values are assigned to
/// the numeric mods in order. Text matched by more than one template with
/// different signatures is rejected as ambiguous.
fn parse_template_line(ir: &GameIr, line: &str) -> Option<Vec<CompiledMod>> {
    let mut matched: Option<Vec<CompiledMod>> = None;
    for template in &ir.mod_templates {
        let Some(displayed) = match_template_text(&template.text, line) else {
            continue;
        };
        if displayed.len() != template.values.len() {
            continue;
        }
        let mut values = Vec::with_capacity(displayed.len());
        let mut valid = true;
        for (value, placeholder) in displayed.iter().zip(&template.values) {
            let value = if placeholder.negate { -*value } else { *value };
            if !placeholder.accepts(f64::from(value)) {
                valid = false;
                break;
            }
            values.push(value);
        }
        if !valid {
            continue;
        }
        // Flag/list mod values are not recoverable from the template
        // signature, and tags must resolve to the IR arena so conditional
        // behaviour is preserved exactly.
        let mut mods = Vec::with_capacity(template.mods.len());
        let mut next = 0;
        let mut buildable = true;
        for template_mod in &template.mods {
            if matches!(template_mod.mod_type, ModType::Flag | ModType::List) {
                buildable = false;
                break;
            }
            let (Some(&value), Some((tag_offset, tag_len))) =
                (values.get(next), find_tags(ir, &template_mod.tags))
            else {
                buildable = false;
                break;
            };
            next += 1;
            mods.push(CompiledMod {
                stat: template_mod.stat,
                mod_type: template_mod.mod_type,
                value,
                flags: template_mod.flags,
                keyword_flags: template_mod.keyword_flags,
                tag_offset,
                tag_len,
            });
        }
        if !buildable || next != values.len() {
            continue;
        }
        if let Some(previous) = &matched {
            let same = previous.len() == mods.len()
                && previous.iter().zip(&mods).all(|(a, b)| {
                    a.stat == b.stat
                        && a.mod_type == b.mod_type
                        && a.flags == b.flags
                        && a.keyword_flags == b.keyword_flags
                        && a.tag_offset == b.tag_offset
                        && a.tag_len == b.tag_len
                });
            if !same {
                return None;
            }
        } else {
            matched = Some(mods);
        }
    }
    matched
}

/// Locate an exact tag sequence in the IR tag arena.
fn find_tags(ir: &GameIr, tags: &[pob_calc::Tag]) -> Option<(u32, u16)> {
    if tags.is_empty() {
        return Some((0, 0));
    }
    ir.tags
        .windows(tags.len())
        .position(|window| window == tags)
        .and_then(|offset| {
            u32::try_from(offset)
                .ok()
                .zip(u16::try_from(tags.len()).ok())
        })
}

/// Capture placeholder values from `line` if it matches `template` text.
fn match_template_text(template: &str, line: &str) -> Option<Vec<f32>> {
    let line = line.trim();
    let mut parts = template.split("{}");
    let first = parts.next().unwrap_or(template);
    let mut rest = line.strip_prefix(first)?;
    let mut values = Vec::new();
    let mut next = parts.next();
    if next.is_none() {
        return (rest.is_empty()).then_some(values);
    }
    while let Some(part) = next {
        next = parts.next();
        let number = if next.is_none() {
            let number = rest.strip_suffix(part)?;
            rest = "";
            number
        } else {
            let position = rest.find(part)?;
            let number = &rest[..position];
            rest = &rest[position + part.len()..];
            number
        };
        values.push(number.trim().parse::<f32>().ok()?);
    }
    Some(values)
}

fn parse_hand_mod_line(ir: &GameIr, line: &str) -> Option<Vec<CompiledMod>> {
    let line = line.trim();
    if let Some(rest) = line.strip_prefix("Adds ") {
        let (lo, rest) = leading_number(rest)?;
        let mid = rest.strip_prefix(" to ")?;
        let (hi, rest) = leading_number(mid)?;
        let attack = rest.trim_end().ends_with("to Attacks");
        let type_part = rest
            .trim()
            .strip_suffix(" to Attacks")
            .unwrap_or(rest.trim());
        let dmg = type_part.strip_suffix(" Damage")?;
        let (min_name, max_name) = match dmg {
            "Physical" => ("PhysicalMin", "PhysicalMax"),
            "Cold" => ("ColdMin", "ColdMax"),
            "Lightning" => ("LightningMin", "LightningMax"),
            "Fire" => ("FireMin", "FireMax"),
            "Chaos" => ("ChaosMin", "ChaosMax"),
            _ => return None,
        };
        let kw = if attack {
            KeywordFlags::Attack.bits()
        } else {
            0
        };
        return Some(vec![
            cmod(ir, min_name, ModType::Base, lo, ModFlags::empty(), kw)?,
            cmod(ir, max_name, ModType::Base, hi, ModFlags::empty(), kw)?,
        ]);
    }
    if line.starts_with('+') && line.contains(" to Level of all ") {
        let (v, rest) = leading_number(&line[1..])?;
        // "+5 to Level of all Lightning Spell Skills" only applies to gems
        // matching every qualifier; reproduce PoB2's SkillType tags through
        // the GemTag conditions the calculator already understands.
        let qualifiers = rest
            .split(" to Level of all ")
            .nth(1)
            .unwrap_or("")
            .trim()
            .strip_suffix(" Skills")
            .unwrap_or("");
        let mut wanted = Vec::new();
        for word in qualifiers.split_whitespace() {
            if word.eq_ignore_ascii_case("all") {
                continue;
            }
            let name = format!("GemTag:{}", word.to_ascii_lowercase());
            if let Ok(id) = ir.tag_strings.binary_search_by(|c| c.as_str().cmp(&name)) {
                wanted.push(Tag::Condition {
                    var_id: id as u32,
                    neg: false,
                });
            }
        }
        let tags = find_tags(ir, &wanted).or_else(|| {
            wanted
                .iter()
                .find_map(|tag| find_tags(ir, std::slice::from_ref(tag)))
        });
        let (tag_offset, tag_len) = tags.unwrap_or((0, 0));
        let mut modifier = cmod(ir, "GemLevelBonus", ModType::Base, v, ModFlags::empty(), 0)?;
        modifier.tag_offset = tag_offset;
        modifier.tag_len = tag_len;
        return Some(vec![modifier]);
    }
    if line.contains("% of ") && line.contains(" Damage Converted to ") {
        let (v, _) = leading_number(line)?;
        let from = line
            .split("% of ")
            .nth(1)?
            .split(" Damage Converted")
            .next()?
            .trim();
        let to = line
            .split("Converted to ")
            .nth(1)?
            .strip_suffix(" Damage")?
            .trim();
        return Some(vec![cmod(
            ir,
            &format!("{from}DamageConvertTo{to}"),
            ModType::Base,
            v,
            ModFlags::empty(),
            0,
        )?]);
    }
    if let Some(rest) = line.strip_prefix("Gain ") {
        let (v, rest) = leading_number(rest)?;
        if rest.contains("% of Damage as Extra ") {
            let to = rest
                .split("as Extra ")
                .nth(1)?
                .strip_suffix(" Damage")?
                .trim();
            return Some(vec![cmod(
                ir,
                &format!("DamageGainAs{to}"),
                ModType::Base,
                v,
                ModFlags::empty(),
                0,
            )?]);
        }
        if rest.trim() == "Life per enemy killed" {
            return Some(vec![cmod(
                ir,
                "LifeOnKill",
                ModType::Base,
                v,
                ModFlags::empty(),
                0,
            )?]);
        }
        return None;
    }
    if let Some(rest) = line.strip_prefix("Minions deal ") {
        if let Some((v, rest)) = leading_number(rest)
            && rest.trim() == "% increased Damage"
        {
            return Some(vec![cmod(
                ir,
                "MinionDamage",
                ModType::Inc,
                v,
                ModFlags::empty(),
                0,
            )?]);
        }
        return None;
    }
    if let Some(rest) = line.strip_prefix("Triggered Spells deal ") {
        if let Some((v, rest)) = leading_number(rest)
            && rest.trim() == "% increased Spell Damage"
        {
            // PoB tags these mods with `SkillType::Triggered` (37) and the
            // Spell keyword so they only apply to triggered skills. Reuse an
            // existing single-tag window from the IR arena (the arena is
            // shared and immutable during import).
            let mut compiled = cmod(
                ir,
                "Damage",
                ModType::Inc,
                v,
                ModFlags::Spell,
                KeywordFlags::Spell.bits(),
            )?;
            let wanted = pob_ir::Tag::SkillType {
                skill_type: 37,
                neg: false,
            };
            if let Some(offset) = ir.tags.iter().position(|tag| *tag == wanted) {
                compiled.tag_offset = offset as u32;
                compiled.tag_len = 1;
            }
            return Some(vec![compiled]);
        }
        return None;
    }
    if let Some(rest) = line.strip_prefix("Recover ") {
        if let Some((v, rest)) = leading_number(rest)
            && rest.trim() == "% of maximum Mana on Kill"
        {
            return Some(vec![cmod(
                ir,
                "ManaOnKill",
                ModType::Base,
                v,
                ModFlags::empty(),
                0,
            )?]);
        }
        return None;
    }
    if let Some(rest) = line.strip_prefix("Leech ") {
        if let Some((v, rest)) = leading_number(rest)
            && rest.trim() == "% of Physical Attack Damage as Life"
        {
            return Some(vec![cmod(
                ir,
                "PhysicalDamageLifeLeech",
                ModType::Base,
                v,
                ModFlags::Attack,
                0,
            )?]);
        }
        return None;
    }
    if let Some((v, rest)) = leading_number(line)
        && rest.trim() == "% of Damage is taken from Mana before Life"
    {
        return Some(vec![cmod(
            ir,
            "DamageTakenFromManaBeforeLife",
            ModType::Base,
            v,
            ModFlags::empty(),
            0,
        )?]);
    }
    if line.starts_with('+') && line.contains("% to ") {
        let (v, rest) = leading_number(&line[1..])?;
        let target = rest.trim().strip_prefix("% to ")?.trim();
        // "+15% to Fire and Chaos Resistances": one line, several resistance mods.
        if target.ends_with("Resistance") || target.ends_with("Resistances") {
            let mut mods = Vec::new();
            for part in target
                .trim_end_matches("Resistances")
                .trim_end_matches("Resistance")
                .split(" and ")
            {
                let stat = match part.trim() {
                    "Fire" => "FireResist",
                    "Cold" => "ColdResist",
                    "Lightning" => "LightningResist",
                    "Chaos" => "ChaosResist",
                    "Elemental" => "ElementalResist",
                    _ => {
                        mods.clear();
                        break;
                    }
                };
                if let Some(compiled) = cmod(ir, stat, ModType::Base, v, ModFlags::empty(), 0) {
                    mods.push(compiled);
                }
            }
            if !mods.is_empty() {
                return Some(mods);
            }
        }
        let stat = match target {
            "Fire Resistance" => "FireResist",
            "Cold Resistance" => "ColdResist",
            "Lightning Resistance" => "LightningResist",
            "Chaos Resistance" => "ChaosResist",
            "Elemental Resistance" => "ElementalResist",
            "Block chance" => "BlockChance",
            "Critical Damage Bonus" => "CritMultiplier",
            _ => return None,
        };
        return Some(vec![cmod(
            ir,
            stat,
            ModType::Base,
            v,
            ModFlags::empty(),
            0,
        )?]);
    }
    if let Some(rest) = line.strip_prefix('+') {
        let (v, rest) = leading_number(rest)?;
        let target = rest.trim().strip_prefix("to ")?.trim();
        // Attribute lines: "+12 to all Attributes" and paired forms.
        let attribute = |name: &str| match name {
            "Strength" => Some("Str"),
            "Dexterity" => Some("Dex"),
            "Intelligence" => Some("Int"),
            _ => None,
        };
        if target == "all Attributes" {
            let mods = ["Str", "Dex", "Int"]
                .into_iter()
                .filter_map(|stat| cmod(ir, stat, ModType::Base, v, ModFlags::empty(), 0))
                .collect::<Vec<_>>();
            if mods.len() == 3 {
                return Some(mods);
            }
        } else if let Some((left, right)) = target.split_once(" and ")
            && let (Some(a), Some(b)) = (attribute(left.trim()), attribute(right.trim()))
        {
            let mods = [a, b]
                .into_iter()
                .filter_map(|stat| cmod(ir, stat, ModType::Base, v, ModFlags::empty(), 0))
                .collect::<Vec<_>>();
            if mods.len() == 2 {
                return Some(mods);
            }
        }
        let stat = match target {
            "maximum Life" => "Life",
            "maximum Mana" => "Mana",
            "maximum Energy Shield" => "EnergyShield",
            "Spirit" => "Spirit",
            "Strength" => "Str",
            "Dexterity" => "Dex",
            "Intelligence" => "Int",
            "Armour" => "Armour",
            "Evasion Rating" => "Evasion",
            "Deflection Rating" => "DeflectionRating",
            "Accuracy Rating" => "Accuracy",
            "Stun Threshold" => "StunThreshold",
            _ => return None,
        };
        return Some(vec![cmod(
            ir,
            stat,
            ModType::Base,
            v,
            ModFlags::empty(),
            0,
        )?]);
    }
    if let Some((v, rest)) = leading_number(line) {
        let rest = rest.trim();
        if rest == "Life Regeneration per second" {
            return Some(vec![cmod(
                ir,
                "LifeRegen",
                ModType::Base,
                v,
                ModFlags::empty(),
                0,
            )?]);
        }
        if rest == "Mana Regeneration per second" {
            return Some(vec![cmod(
                ir,
                "ManaRegen",
                ModType::Base,
                v,
                ModFlags::empty(),
                0,
            )?]);
        }
    }
    if let Some((v, rest)) = leading_number(line) {
        let rest = rest.trim();
        let (v, rest) = if let Some(rest) = rest.strip_prefix("% increased ") {
            (v, rest)
        } else if let Some(rest) = rest.strip_prefix("% reduced ") {
            (-v, rest)
        } else {
            return None;
        };
        let (stat, flags): (&str, ModFlags) = match rest {
            "maximum Life" => ("Life", ModFlags::empty()),
            "maximum Mana" => ("Mana", ModFlags::empty()),
            "maximum Energy Shield" => ("EnergyShield", ModFlags::empty()),
            "Armour" => ("Armour", ModFlags::empty()),
            "Evasion Rating" => ("Evasion", ModFlags::empty()),
            "Energy Shield" => ("EnergyShield", ModFlags::empty()),
            "Armour, Evasion and Energy Shield" => {
                return Some(vec![
                    cmod(ir, "Armour", ModType::Inc, v, ModFlags::empty(), 0)?,
                    cmod(ir, "Evasion", ModType::Inc, v, ModFlags::empty(), 0)?,
                    cmod(ir, "EnergyShield", ModType::Inc, v, ModFlags::empty(), 0)?,
                ]);
            }
            "Armour and Evasion" => ("ArmourAndEvasion", ModFlags::empty()),
            "Armour and Energy Shield" => ("ArmourAndEnergyShield", ModFlags::empty()),
            "Evasion and Energy Shield" => ("EvasionAndEnergyShield", ModFlags::empty()),
            "Global Evasion Rating and Energy Shield" => {
                // PoB2 splits this into independent modifiers.
                return Some(vec![
                    cmod(ir, "Evasion", ModType::Inc, v, ModFlags::empty(), 0)?,
                    cmod(ir, "EnergyShield", ModType::Inc, v, ModFlags::empty(), 0)?,
                ]);
            }
            "Cast Speed" => ("Speed", ModFlags::Spell),
            "Attack Speed" => ("Speed", ModFlags::Attack),
            "Movement Speed" => ("MovementSpeed", ModFlags::empty()),
            "Projectile Speed" => ("ProjectileSpeed", ModFlags::empty()),
            "Critical Hit Chance" => ("CritChance", ModFlags::empty()),
            "Critical Hit Chance for Spells" => ("CritChance", ModFlags::Spell),
            "Critical Hit Chance for Attacks" => ("CritChance", ModFlags::Attack),
            "Critical Damage Bonus" => ("CritMultiplier", ModFlags::empty()),
            "Critical Damage Bonus for Attacks" => ("CritMultiplier", ModFlags::Attack),
            "Damage" => ("Damage", ModFlags::empty()),
            "Spell Damage" => ("Damage", ModFlags::Spell),
            "Spell Physical Damage" => ("PhysicalDamage", ModFlags::Spell),
            "Elemental Damage" => ("ElementalDamage", ModFlags::empty()),
            "Physical Damage" => ("PhysicalDamage", ModFlags::empty()),
            "Fire Damage" => ("FireDamage", ModFlags::empty()),
            "Cold Damage" => ("ColdDamage", ModFlags::empty()),
            "Lightning Damage" => ("LightningDamage", ModFlags::empty()),
            "Chaos Damage" => ("ChaosDamage", ModFlags::empty()),
            "Attack Damage" => ("Damage", ModFlags::Attack),
            "Mana Regeneration Rate" => ("ManaRegen", ModFlags::empty()),
            "Energy Shield Recharge Rate" => ("EnergyShieldRecharge", ModFlags::empty()),
            "Freeze Buildup" => ("FreezeBuildup", ModFlags::empty()),
            "Freeze Threshold" => ("FreezeThreshold", ModFlags::empty()),
            "Rarity of Items found" => ("LootRarity", ModFlags::empty()),
            "Stun Threshold" => ("StunThreshold", ModFlags::empty()),
            "Area of Effect of Curses" => ("AreaOfEffect", ModFlags::empty()),
            "Amount Recovered" => ("FlaskRecovery", ModFlags::empty()),
            "Charges gained" => ("FlaskChargesGained", ModFlags::empty()),
            "Recovery rate" => ("FlaskRecoveryRate", ModFlags::empty()),
            "Evasion Rating from Equipped Body Armour" => ("Evasion", ModFlags::empty()),
            "Attribute Requirements" => ("GlobalAttributeRequirements", ModFlags::empty()),
            "Deflection Rating" => ("DeflectionRating", ModFlags::empty()),
            _ => return None,
        };
        let keyword = if rest.contains("of Curses") {
            KeywordFlags::Curse.bits()
        } else {
            0
        };
        return Some(vec![cmod(ir, stat, ModType::Inc, v, flags, keyword)?]);
    }
    None
}

fn find_base<'a>(ir: &'a GameIr, name: &str) -> Option<&'a pob_ir::schema::BaseItemIr> {
    ir.bases.iter().find(|b| b.name.eq_ignore_ascii_case(name))
}

struct TextItem {
    item: ParsedItem,
    name: String,
    radius_label: Option<String>,
    radius_small_mods: Vec<CompiledMod>,
    radius_notable_mods: Vec<CompiledMod>,
    grants: Vec<(String, u16)>,
    allocates: Vec<String>,
    flask_charges_per_s: f64,
}

fn route(item: &mut ParsedItem, category: Category, mods: Vec<CompiledMod>) {
    for compiled in mods {
        // Spell-flagged lines are never weapon-local: cast speed, spell crit
        // and spell damage on a weapon are global modifiers in PoB2.
        let is_spell = compiled.flags & ModFlags::Spell.bits() != 0;
        let local = !is_spell
            && match category {
                Category::Weapon => is_local_weapon_mod(compiled.stat_id().as_str(), &compiled),
                Category::Armour | Category::OffHand => {
                    is_local_armour_stat(compiled.stat_id().as_str())
                }
                Category::Jewellery => false,
            };
        if local {
            item.local_mods.push(compiled);
        } else {
            item.global_mods.push(compiled);
        }
    }
}

/// Parse combined defence lines (`X% increased [Global] Armour, Evasion and
/// Energy Shield`). PoB2 emits these as independent global modifiers.
fn parse_combined_defence_line(ir: &GameIr, line: &str) -> Option<Vec<CompiledMod>> {
    let (value, rest) = leading_number(line)?;
    let rest = rest.trim().strip_prefix("% increased ")?;
    // The plain `Armour, Evasion and Energy Shield` line stays item-local on
    // armour (PoB's per-slot accumulation); only the explicit Global wording
    // bypasses the slot.
    if rest.trim() != "Global Armour, Evasion and Energy Shield" {
        return None;
    }
    let mods = ["Armour", "Evasion", "EnergyShield"]
        .into_iter()
        .filter_map(|stat| cmod(ir, stat, ModType::Inc, value, ModFlags::empty(), 0))
        .collect::<Vec<_>>();
    (mods.len() == 3).then_some(mods)
}

fn is_numeric_header(line: &str) -> bool {
    line.split(':')
        .nth(1)
        .is_some_and(|s| !s.trim().is_empty() && s.trim().chars().all(|c| c.is_ascii_digit()))
}

fn parse_item_text(
    ir: &GameIr,
    raw: &str,
    category: Category,
    report: &mut ImportReport,
) -> TextItem {
    let lines: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    // Header pass: rarity, name, base.
    let mut rarity = String::new();
    let mut name = String::new();
    let mut base_name = String::new();
    for (i, line) in lines.iter().enumerate() {
        if let Some(v) = line.strip_prefix("Rarity: ") {
            rarity = v.trim().to_string();
        } else if i >= 1 && name.is_empty() && !line.contains(':') {
            name = (*line).to_string();
        } else if base_name.is_empty() && find_base(ir, line).is_some() {
            base_name = (*line).to_string();
        }
    }
    if base_name.is_empty() {
        base_name = name.clone();
    }
    let is_unique = rarity.eq_ignore_ascii_case("UNIQUE");
    let unique_ir = if is_unique {
        ir.uniques
            .iter()
            .find(|u| u.name.eq_ignore_ascii_case(&name))
    } else {
        None
    };

    let mut quality = 0_u8;
    let mut catalyst = CatalystQuality::default();
    let mut required_level = 0_u16;
    let mut runes: Vec<String> = Vec::new();
    let mut bonded_any = false;
    let mut radius_label: Option<String> = None;
    let mut radius_small_mods = Vec::new();
    let mut radius_notable_mods = Vec::new();
    let mut grants = Vec::new();
    let mut allocates = Vec::new();
    let mut flask_charges_per_s = 0.0_f64;
    let mut corrupted = false;
    let mut collected: Vec<CompiledMod> = Vec::new();
    // Combined defence lines are global modifiers in PoB2 even on armour
    // pieces, unlike single-stat local defences.
    let mut global_defence_mods: Vec<CompiledMod> = Vec::new();

    for line in &lines {
        if *line == "--------" || line.starts_with("Unique ID:") || line.starts_with("Item Level:")
        {
            continue;
        }
        if line.starts_with("Rarity:") || *line == name || *line == base_name {
            continue;
        }
        if let Some(v) = line.strip_prefix("LevelReq: ") {
            required_level = v.trim().parse().unwrap_or(0);
            continue;
        }
        if line.starts_with("Implicits:")
            || line.starts_with("Sockets:")
            || line.starts_with("Charm Slots:")
        {
            continue;
        }
        if let Some(v) = line.strip_prefix("Quality: ") {
            quality = v.trim().parse().unwrap_or(0);
            continue;
        }
        if line.starts_with("Quality (") {
            if let Some(span) = line.split('(').nth(1).and_then(|s| s.split(')').next()) {
                let kind_word = span.split_whitespace().next().unwrap_or_default();
                let kind = match kind_word {
                    "Life" => CatalystKind::Flesh,
                    "Mana" => CatalystKind::Neural,
                    "Defence" | "Defenses" => CatalystKind::Carapace,
                    "Physical" => CatalystKind::Physical,
                    "Fire" => CatalystKind::Fire,
                    "Cold" => CatalystKind::Cold,
                    "Lightning" => CatalystKind::Lightning,
                    "Chaos" => CatalystKind::Chaos,
                    "Attack" => CatalystKind::Attack,
                    "Caster" => CatalystKind::Caster,
                    "Speed" => CatalystKind::Speed,
                    "Attribute" => CatalystKind::Attribute,
                    _ => CatalystKind::None,
                };
                let q = line
                    .split('+')
                    .nth(1)
                    .and_then(leading_number)
                    .map_or(0.0, |(v, _)| v);
                catalyst = CatalystQuality {
                    kind,
                    quality: q as u8,
                };
            }
            continue;
        }
        if let Some(v) = line.strip_prefix("Rune: ") {
            runes.push(v.trim().to_string());
            continue;
        }
        if let Some(v) = line.strip_prefix("Radius: ") {
            radius_label = Some(v.trim().to_string());
            continue;
        }
        if ["Energy Shield:", "Armour:", "Evasion:", "Ward:"]
            .iter()
            .any(|p| line.starts_with(p))
            && is_numeric_header(line)
        {
            continue;
        }
        if *line == "Corrupted" {
            corrupted = true;
            continue;
        }
        if *line == "Sanctified" {
            continue;
        }
        if let Some(rest) = line.strip_prefix("Grants Skill: Level ") {
            if let Some((lvl, skill_name)) = leading_number(rest) {
                grants.push((skill_name.trim().to_string(), lvl as u16));
            }
            continue;
        }
        if let Some(rest) = line
            .strip_prefix("{enchant}Allocates ")
            .or_else(|| line.strip_prefix("Allocates "))
        {
            allocates.push(rest.trim().to_string());
            continue;
        }
        if line.starts_with('{') {
            if line.contains("Bonded:") {
                bonded_any = true;
            }
            // Rune and soul-core effects are applied from the socketed rune
            // names by the calculator; the `{enchant}{rune}` text lines are
            // display duplicates and must not be counted twice.
            if line.contains("{rune}") {
                continue;
            }
            // Pure enchantment text: strip the `{...}` tag prefix and parse
            // the remaining mod line like any other item modifier.
            let mut rest = *line;
            while let Some(stripped) = rest.strip_prefix('{') {
                match stripped.find('}') {
                    Some(end) => rest = &stripped[end + 1..],
                    None => {
                        rest = "";
                        break;
                    }
                }
            }
            let rest = rest.trim();
            if rest.is_empty() {
                continue;
            }
            if let Some(mods) = parse_combined_defence_line(ir, rest) {
                global_defence_mods.extend(mods);
                continue;
            }
            match parse_mod_line(ir, rest) {
                Some(mods) => collected.extend(mods),
                None => report.unparsed_lines.push((*line).to_string()),
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("Small Passive Skills in Radius also grant ") {
            match parse_mod_line(ir, rest) {
                Some(mods) => radius_small_mods.extend(mods),
                None => report.unparsed_lines.push((*line).to_string()),
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("Notable Passive Skills in Radius also grant ") {
            match parse_mod_line(ir, rest) {
                Some(mods) => radius_notable_mods.extend(mods),
                None => report.unparsed_lines.push((*line).to_string()),
            }
            continue;
        }
        if line.starts_with("Gains ") && line.contains("Charges per Second") {
            if let Some((v, _)) = leading_number(&line["Gains ".len()..]) {
                flask_charges_per_s = f64::from(v);
            }
            continue;
        }
        if line.starts_with("Used when ")
            || line.starts_with("Has ")
            || line.starts_with("Your ")
            || line.starts_with("When you ")
        {
            continue;
        }
        if let Some(mods) = parse_combined_defence_line(ir, line) {
            global_defence_mods.extend(mods);
            continue;
        }
        match parse_mod_line(ir, line) {
            Some(mods) => collected.extend(mods),
            None => report.unparsed_lines.push((*line).to_string()),
        }
    }

    let mut item = ParsedItem::new(base_name.clone());
    item.quality = quality;
    item.catalyst = catalyst;
    item.required_level = required_level;
    item.skip_base_implicits = true;
    if corrupted {
        item.provenance.corrupted = true;
    }
    for rune_name in runes {
        item.runes.push(if bonded_any {
            RuneSocket::bonded(rune_name)
        } else {
            RuneSocket::new(rune_name)
        });
    }
    if let Some(base) = find_base(ir, &base_name) {
        item.item_type = base.item_type.clone();
        if required_level == 0 {
            item.required_level = base.req_level;
        }
        item.req_strength = base.req_str;
        item.req_dexterity = base.req_dex;
        item.req_intelligence = base.req_int;
        if category == Category::Weapon {
            item.base_weapon = Some(WeaponBaseStats {
                phys_min: base.phys_min,
                phys_max: base.phys_max,
                crit: base.crit_base,
                aps: base.aps_base,
                range: base.range,
            });
        } else {
            item.base_armour = Some(ArmourBaseStats {
                armour: base.armour,
                evasion: base.evasion,
                energy_shield: base.energy_shield,
                ward: base.ward,
                block_chance: base.block_chance,
                spirit: base.spirit,
            });
        }
    }
    if let Some(unique) = unique_ir {
        item.is_unique = true;
        item.unique_name = unique.name.clone();
        let start = unique.mod_offset as usize;
        let end = start.saturating_add(unique.mod_len as usize);
        let mods = ir.mods.get(start..end).unwrap_or(&[]).to_vec();
        route(&mut item, category, mods);
        report.notes.push(format!(
            "unique `{name}` uses IR template mods (rolled values may differ)"
        ));
    } else {
        route(&mut item, category, collected);
    }
    item.global_mods.extend(global_defence_mods);

    TextItem {
        item,
        name,
        radius_label,
        radius_small_mods,
        radius_notable_mods,
        grants,
        allocates,
        flask_charges_per_s,
    }
}

fn category_for_slot(slot: &str) -> Category {
    match slot {
        "Weapon 1" | "Weapon 2" | "Weapon 1 Swap" | "Weapon 2 Swap" => {
            if slot == "Weapon 2" || slot == "Weapon 2 Swap" {
                Category::OffHand
            } else {
                Category::Weapon
            }
        }
        "Helmet" | "Body Armour" | "Gloves" | "Boots" => Category::Armour,
        _ => Category::Jewellery,
    }
}

fn set_slot(equipment: &mut EquipmentSet, slot: ItemSlot, item: ParsedItem) {
    match slot {
        ItemSlot::Weapon1 => equipment.weapon1 = Some(item),
        ItemSlot::Weapon2 => equipment.weapon2 = Some(item),
        ItemSlot::Weapon1Swap => equipment.weapon1_swap = Some(item),
        ItemSlot::Weapon2Swap => equipment.weapon2_swap = Some(item),
        ItemSlot::Helmet => equipment.helmet = Some(item),
        ItemSlot::BodyArmour => equipment.body_armour = Some(item),
        ItemSlot::Gloves => equipment.gloves = Some(item),
        ItemSlot::Boots => equipment.boots = Some(item),
        ItemSlot::Amulet => equipment.amulet = Some(item),
        ItemSlot::Ring1 => equipment.ring1 = Some(item),
        ItemSlot::Ring2 => equipment.ring2 = Some(item),
        ItemSlot::Belt => equipment.belt = Some(item),
    }
}

fn slot_enum(slot: &str) -> Option<ItemSlot> {
    match slot {
        "Weapon 1" => Some(ItemSlot::Weapon1),
        "Weapon 2" => Some(ItemSlot::Weapon2),
        "Weapon 1 Swap" => Some(ItemSlot::Weapon1Swap),
        "Weapon 2 Swap" => Some(ItemSlot::Weapon2Swap),
        "Helmet" => Some(ItemSlot::Helmet),
        "Body Armour" => Some(ItemSlot::BodyArmour),
        "Gloves" => Some(ItemSlot::Gloves),
        "Boots" => Some(ItemSlot::Boots),
        "Amulet" => Some(ItemSlot::Amulet),
        "Ring 1" => Some(ItemSlot::Ring1),
        "Ring 2" => Some(ItemSlot::Ring2),
        "Belt" => Some(ItemSlot::Belt),
        _ => None,
    }
}

fn find_skill<'a>(ir: &'a GameIr, id_or_name: &str) -> Option<&'a SkillIr> {
    ir.skills
        .iter()
        .find(|s| !s.hidden && (s.id == id_or_name || s.name == id_or_name))
        .or_else(|| {
            ir.skills
                .iter()
                .find(|s| s.id == id_or_name || s.name == id_or_name)
        })
}

fn group_to_input(
    ir: &GameIr,
    group: &crate::xml_builder::SkillGroupSpec,
) -> Option<ActiveSkillInput> {
    let main_gem = group
        .gems
        .iter()
        .filter(|g| g.enabled)
        .find(|g| find_skill(ir, &g.skill_id).is_some_and(|s| !s.is_support))
        .or_else(|| group.gems.iter().find(|g| g.enabled))?;
    let skill = find_skill(ir, &main_gem.skill_id)?;
    let mut input = ActiveSkillInput::new(&skill.id, main_gem.level as u16);
    input.quality = main_gem.quality as u8;
    input.stat_set_idx = main_gem.skill_part.saturating_sub(1) as usize;
    input.source = GrantedSkillSource::UncutGem;
    for gem in &group.gems {
        if !gem.enabled || std::ptr::eq(gem, main_gem) {
            continue;
        }
        if let Some(sup) = find_skill(ir, &gem.skill_id)
            && sup.is_support
        {
            let mut s = SupportGemInput::new(&sup.id, gem.level as u16);
            s.quality = gem.quality as u8;
            input.supports.push(s);
        }
    }
    Some(input)
}

/// Convert a parsed PoB2 build spec into calculator input plus a coverage report.
#[must_use]
pub fn spec_to_calc_input(ir: &GameIr, spec: &BuildSpec) -> (CalcBuildInput, ImportReport) {
    let mut report = ImportReport::default();
    let mut input = CalcBuildInput::new(spec.level, spec.class_id);
    input.ascendancy_id = spec.ascend_class_id;

    // PoB lists weapon-set-exclusive nodes both in the spec's full node list
    // and in the per-set lists. Partition them out of the shared set so they
    // apply exactly once, only in their own weapon set.
    let ws1_nodes: std::collections::HashSet<u32> =
        spec.weapon_set1_nodes.iter().map(|&n| n as u32).collect();
    let ws2_nodes: std::collections::HashSet<u32> =
        spec.weapon_set2_nodes.iter().map(|&n| n as u32).collect();
    for &nid in &spec.passive_nodes {
        let Some(node) = ir.passive_graph.node(nid as u32) else {
            continue;
        };
        if matches!(
            node.node_type,
            PassiveNodeType::Ascendancy | PassiveNodeType::AscendancyStart
        ) {
            input.ascendancy_nodes.push(nid as u32);
        } else if !ws1_nodes.contains(&(nid as u32)) && !ws2_nodes.contains(&(nid as u32)) {
            input.shared_nodes.push(nid as u32);
        }
    }
    input.weapon_set1_nodes = spec
        .weapon_set1_nodes
        .iter()
        .map(|&n| n as u32)
        .filter(|nid| {
            ir.passive_graph.node(*nid).is_some_and(|node| {
                !matches!(
                    node.node_type,
                    PassiveNodeType::Ascendancy | PassiveNodeType::AscendancyStart
                )
            })
        })
        .collect();
    input.weapon_set2_nodes = spec
        .weapon_set2_nodes
        .iter()
        .map(|&n| n as u32)
        .filter(|nid| {
            ir.passive_graph.node(*nid).is_some_and(|node| {
                !matches!(
                    node.node_type,
                    PassiveNodeType::Ascendancy | PassiveNodeType::AscendancyStart
                )
            })
        })
        .collect();
    input.active_weapon_set = if spec.use_second_weapon_set { 2 } else { 1 };

    let mut available: Vec<u32> = Vec::new();
    available.extend(spec.attribute_str_nodes.iter().map(|&n| n as u32));
    available.extend(spec.attribute_dex_nodes.iter().map(|&n| n as u32));
    available.extend(spec.attribute_int_nodes.iter().map(|&n| n as u32));
    input.attribute_pool = HighwayAttributePool {
        str_count: u16::try_from(spec.attribute_str_nodes.len()).unwrap_or(u16::MAX),
        dex_count: u16::try_from(spec.attribute_dex_nodes.len()).unwrap_or(u16::MAX),
        int_count: u16::try_from(spec.attribute_int_nodes.len()).unwrap_or(u16::MAX),
        available_nodes: available,
    };

    let mut equipment = EquipmentSet::default();
    let mut disconnected = DisconnectedAllocations::default();
    let mut granted_aux: Vec<ActiveSkillInput> = Vec::new();
    let jewel_items: std::collections::HashMap<u32, u64> = spec
        .jewel_sockets
        .iter()
        .map(|s| (s.item_id, s.node_id))
        .collect();

    for item_spec in &spec.items {
        let slot_name = item_spec.slot.clone().unwrap_or_default();
        if let Some(&node_id) = jewel_items.get(&item_spec.id) {
            let text = parse_item_text(ir, &item_spec.raw, Category::Jewellery, &mut report);
            let radius = match text.radius_label.as_deref() {
                Some("Medium") => 1800.0,
                Some("Large") => 2400.0,
                _ => 1200.0,
            };
            let mut mods = text.item.local_mods.clone();
            mods.extend(text.item.global_mods.iter().copied());
            input.jewels.push(SocketedJewel {
                node_id: node_id as u32,
                name: text.name.clone(),
                base_name: text.item.base_name.clone(),
                mods,
                radius_small_mods: text.radius_small_mods,
                radius_notable_mods: text.radius_notable_mods,
                radius,
            });
            continue;
        }
        if slot_name.starts_with("Charm") {
            let text = parse_item_text(ir, &item_spec.raw, Category::Jewellery, &mut report);
            let mut mods = text.item.global_mods;
            mods.extend(text.item.local_mods);
            input.charms.push(CharmInput {
                name: text.name,
                active: true,
                mods,
                charges_used: 40,
                max_charges: 80,
                duration_s: 3.0,
            });
            continue;
        }
        if slot_name.starts_with("Flask") {
            let text = parse_item_text(ir, &item_spec.raw, Category::Jewellery, &mut report);
            let is_mana =
                text.name.contains("Mana Flask") || text.item.base_name.contains("Mana Flask");
            let (max_charges, recovery) = if is_mana {
                (80.0, 480.0)
            } else {
                (50.0, 1050.0)
            };
            input.flasks.push(FlaskInput {
                name: text.name.clone(),
                kind: if is_mana {
                    FlaskKind::Mana
                } else {
                    FlaskKind::Life
                },
                active: true,
                recovery_amount: recovery,
                duration_s: 3.5,
                instant_fraction: 0.25,
                max_charges,
                charges_per_use: 10.0,
                charges_per_s: text.flask_charges_per_s,
                mods: text.item.global_mods,
            });
            report.notes.push(format!(
                "flask `{}` recovery/max-charges approximated from tier defaults",
                text.name
            ));
            continue;
        }
        let Some(slot) = slot_enum(&slot_name) else {
            report
                .notes
                .push(format!("item in unmapped slot `{slot_name}` skipped"));
            continue;
        };
        let category = category_for_slot(&slot_name);
        let text = parse_item_text(ir, &item_spec.raw, category, &mut report);
        for alloc in &text.allocates {
            if let Some(node) = ir
                .passive_graph
                .nodes
                .iter()
                .find(|n| n.name == *alloc && n.node_type == PassiveNodeType::Notable)
            {
                disconnected.anoints.push(node.id);
            } else {
                report
                    .notes
                    .push(format!("anoint `{alloc}` not found on tree"));
            }
        }
        for (skill_name, lvl) in &text.grants {
            if let Some(skill) = find_skill(ir, skill_name) {
                granted_aux.push(ActiveSkillInput::new(&skill.id, (*lvl).clamp(1, 20)));
            } else {
                report
                    .notes
                    .push(format!("granted skill `{skill_name}` not found in IR"));
            }
        }
        set_slot(&mut equipment, slot, text.item);
    }
    input.items = equipment;
    input.disconnected_allocations = disconnected;

    // Skills: main group + auxiliary groups + item-granted skills.
    let main_idx = (spec.main_socket_group.saturating_sub(1) as usize)
        .min(spec.skill_groups.len().saturating_sub(1));
    if !spec.skill_groups.is_empty()
        && let Some(main) = group_to_input(ir, &spec.skill_groups[main_idx])
    {
        input.main_skill = main;
    }
    for (gi, group) in spec.skill_groups.iter().enumerate() {
        if gi == main_idx || !group.enabled {
            continue;
        }
        if let Some(aux) = group_to_input(ir, group)
            && aux.skill_id != input.main_skill.skill_id
            && !input
                .auxiliary_skills
                .iter()
                .any(|a| a.skill_id == aux.skill_id)
        {
            input.auxiliary_skills.push(aux);
        }
    }
    for aux in granted_aux {
        if aux.skill_id != input.main_skill.skill_id
            && !input
                .auxiliary_skills
                .iter()
                .any(|a| a.skill_id == aux.skill_id)
        {
            input.auxiliary_skills.push(aux);
        }
    }

    // Config.
    for cfg in &spec.config {
        match cfg.name.as_str() {
            "enemyLevel" => {
                if let Some(n) = cfg.number {
                    input.enemy_config.enemy_level = n as u32;
                }
            }
            "enemyIsBoss" => {
                input.enemy_config.enemy_is_unique =
                    cfg.string.as_deref().is_some_and(|s| s != "None");
            }
            "enemyDistance" => {
                if let Some(n) = cfg.number {
                    input.enemy_config.enemy_distance = n as f32;
                }
            }
            "usePowerCharges" => {
                input.earned_conditions.use_power_charges = cfg.boolean == Some(true)
            }
            "useFrenzyCharges" => {
                input.earned_conditions.use_frenzy_charges = cfg.boolean == Some(true);
            }
            "useEnduranceCharges" => {
                input.earned_conditions.use_endurance_charges = cfg.boolean == Some(true);
            }
            "overridePowerCharges" => {
                if let Some(n) = cfg.number {
                    input.earned_conditions.power_charges_override = Some(n as u32);
                }
            }
            "overrideFrenzyCharges" => {
                if let Some(n) = cfg.number {
                    input.earned_conditions.frenzy_charges_override = Some(n as u32);
                }
            }
            "overrideEnduranceCharges" => {
                if let Some(n) = cfg.number {
                    input.earned_conditions.endurance_charges_override = Some(n as u32);
                }
            }
            "windDancerStacks" => {
                if let Some(n) = cfg.number {
                    input.earned_conditions.wind_dancer_stacks = Some(n as u32);
                }
            }
            other if other.starts_with("condition") && cfg.boolean == Some(true) => {
                let stripped = other.strip_prefix("condition").unwrap_or(other);
                let pascal: String = stripped
                    .chars()
                    .next()
                    .map(|c| c.to_ascii_uppercase())
                    .into_iter()
                    .chain(stripped.chars().skip(1))
                    .collect();
                input.earned_conditions.conditions.push(pascal.clone());
                input
                    .earned_conditions
                    .conditions
                    .push(format!("Condition:{pascal}"));
            }
            other if other.starts_with("quest") => {}
            _ => {}
        }
    }

    report
        .notes
        .push("gem-level bonuses from item text are tagless (+N to all skills)".to_string());
    (input, report)
}
