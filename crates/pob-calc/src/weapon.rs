//! Local weapon and armour resolution matching `Classes/Item.lua`.

use pob_ir::{CompiledMod, GameIr, ModFlags, ModType};

use crate::mod_db::lua_round;

/// Item slots tracked by the calculator.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
pub enum ItemSlot {
    /// Main hand weapon.
    #[default]
    Weapon1,
    /// Off hand weapon or shield.
    Weapon2,
    /// Weapon-set 2 main hand.
    Weapon1Swap,
    /// Weapon-set 2 off hand.
    Weapon2Swap,
    /// Helmet.
    Helmet,
    /// Body armour.
    BodyArmour,
    /// Gloves.
    Gloves,
    /// Boots.
    Boots,
    /// Amulet.
    Amulet,
    /// First ring.
    Ring1,
    /// Second ring.
    Ring2,
    /// Belt.
    Belt,
}

impl ItemSlot {
    /// All slots in stable order.
    pub const ALL: [Self; 12] = [
        Self::Weapon1,
        Self::Weapon2,
        Self::Weapon1Swap,
        Self::Weapon2Swap,
        Self::Helmet,
        Self::BodyArmour,
        Self::Gloves,
        Self::Boots,
        Self::Amulet,
        Self::Ring1,
        Self::Ring2,
        Self::Belt,
    ];

    /// Whether this slot holds a weapon-set item.
    #[must_use]
    pub const fn is_weapon_set(self) -> bool {
        matches!(
            self,
            Self::Weapon1 | Self::Weapon2 | Self::Weapon1Swap | Self::Weapon2Swap
        )
    }
}

/// Weapon base statistics used when an item is constructed without an IR base.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WeaponBaseStats {
    /// Minimum physical damage.
    pub phys_min: f32,
    /// Maximum physical damage.
    pub phys_max: f32,
    /// Base critical strike chance.
    pub crit: f64,
    /// Base attacks per second.
    pub aps: f64,
    /// Weapon range.
    pub range: f32,
}

/// Armour base statistics used when an item is constructed without an IR base.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ArmourBaseStats {
    /// Base armour.
    pub armour: f32,
    /// Base evasion.
    pub evasion: f32,
    /// Base energy shield.
    pub energy_shield: f32,
    /// Base ward.
    pub ward: f32,
    /// Base block chance.
    pub block_chance: f32,
    /// Base spirit.
    pub spirit: f32,
}

/// Maximum catalyst quality allowed on jewellery in PoE 2.
pub const MAX_CATALYST_QUALITY: u8 = 40;

/// PoE 2 jewellery catalyst category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CatalystKind {
    /// No catalyst applied.
    #[default]
    None,
    /// Life modifiers (Flesh Catalyst).
    Flesh,
    /// Mana modifiers (Neural Catalyst).
    Neural,
    /// Defence modifiers (Carapace Catalyst).
    Carapace,
    /// Physical modifiers (Uul-Netol's Catalyst).
    Physical,
    /// Fire modifiers (Xoph's Catalyst).
    Fire,
    /// Cold modifiers (Tul's Catalyst).
    Cold,
    /// Lightning modifiers (Esh's Catalyst).
    Lightning,
    /// Chaos modifiers (Chayula's Catalyst).
    Chaos,
    /// Attack modifiers (Reaver Catalyst).
    Attack,
    /// Caster modifiers (Sibilant Catalyst).
    Caster,
    /// Speed modifiers (Skittering Catalyst).
    Speed,
    /// Attribute modifiers (Adaptive Catalyst).
    Attribute,
    /// Matches every modifier (synthetic/testing).
    All,
}

impl CatalystKind {
    /// Whether this catalyst scales a modifier with the given stat name.
    #[must_use]
    pub fn matches_stat(self, stat_name: &str) -> bool {
        match self {
            Self::None => false,
            Self::All => true,
            Self::Flesh => stat_name.contains("Life"),
            Self::Neural => stat_name.contains("Mana"),
            Self::Carapace => {
                stat_name.contains("Armour")
                    || stat_name.contains("Evasion")
                    || stat_name.contains("EnergyShield")
                    || stat_name.contains("Defence")
            }
            Self::Physical => stat_name.contains("Physical"),
            Self::Fire => stat_name.contains("Fire") || stat_name.contains("Elemental"),
            Self::Cold => stat_name.contains("Cold") || stat_name.contains("Elemental"),
            Self::Lightning => stat_name.contains("Lightning") || stat_name.contains("Elemental"),
            Self::Chaos => stat_name.contains("Chaos"),
            Self::Attack => {
                stat_name.contains("Attack")
                    || stat_name.contains("Accuracy")
                    || stat_name == "Speed"
            }
            Self::Caster => stat_name.contains("Spell") || stat_name.contains("Cast"),
            Self::Speed => stat_name.contains("Speed"),
            Self::Attribute => {
                matches!(stat_name, "Str" | "Dex" | "Int" | "AllAttributes")
                    || stat_name.contains("Attribute")
            }
        }
    }
}

/// Catalyst quality attached to a jewellery item (`<= 40%` with floor truncation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CatalystQuality {
    /// Catalyst category.
    pub kind: CatalystKind,
    /// Catalyst quality percentage (0..=40).
    pub quality: u8,
}

impl CatalystQuality {
    /// Effective catalyst quality capped at [`MAX_CATALYST_QUALITY`].
    #[must_use]
    pub fn effective_quality(self) -> u8 {
        self.quality.min(MAX_CATALYST_QUALITY)
    }

    /// Scale a modifier value using floor truncation toward zero if the
    /// catalyst matches `stat_name`.
    #[must_use]
    pub fn scale_value(self, stat_name: &str, value: f32) -> f32 {
        let quality = self.effective_quality();
        if quality == 0 || !self.kind.matches_stat(stat_name) {
            return value;
        }
        let scaled = f64::from(value) * (1.0 + f64::from(quality) / 100.0);
        if scaled >= 0.0 {
            scaled.floor() as f32
        } else {
            scaled.ceil() as f32
        }
    }
}

/// PoE 2 Sanctification (Omen of Sanctification) roll state.
///
/// Sanctifying an item multiplies explicit modifier magnitudes by a factor in
/// `[0.80, 1.20]` (truncated to integer) and locks the item against further
/// modification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sanctification {
    /// Whether this item has been sanctified.
    pub sanctified: bool,
    /// Explicit modifier roll multiplier (`0.80..=1.20`, default `1.0`).
    pub multiplier: f64,
}

impl Default for Sanctification {
    fn default() -> Self {
        Self {
            sanctified: false,
            multiplier: 1.0,
        }
    }
}

impl Sanctification {
    /// Construct an active sanctification roll.
    #[must_use]
    pub fn active(multiplier: f64) -> Self {
        Self {
            sanctified: true,
            multiplier,
        }
    }

    /// Scale an explicit modifier value if this item is sanctified.
    #[must_use]
    pub fn scale_value(self, value: f32) -> f32 {
        if !self.sanctified {
            return value;
        }
        let factor = self.multiplier.clamp(0.80, 1.20);
        let scaled = f64::from(value) * factor;
        if scaled >= 0.0 {
            scaled.floor() as f32
        } else {
            scaled.ceil() as f32
        }
    }
}

/// Item crafting provenance flags (Desecrated, Fractured, Corrupted).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ItemProvenance {
    /// Whether this item carries Desecrated modifiers.
    pub desecrated: bool,
    /// Whether this item carries Fractured modifiers.
    pub fractured: bool,
    /// Whether this item is Corrupted.
    pub corrupted: bool,
    /// Number of Desecrated modifiers on the item.
    pub desecrated_mod_count: u8,
    /// Number of Fractured modifiers on the item.
    pub fractured_mod_count: u8,
}

/// A rune or soul core socketed into an item.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RuneSocket {
    /// Rune name used to resolve mods from the IR.
    pub rune_name: String,
    /// Whether the rune-bonding unlock is active for this socket.
    pub is_bonded: bool,
    /// Optional explicit bonded modifiers (applied in addition to IR bonded mods
    /// when `is_bonded` is true).
    pub bonded_mods: Vec<CompiledMod>,
}

impl RuneSocket {
    /// Construct an unbonded rune or soul core socket.
    #[must_use]
    pub fn new(rune_name: impl Into<String>) -> Self {
        Self {
            rune_name: rune_name.into(),
            is_bonded: false,
            bonded_mods: Vec::new(),
        }
    }

    /// Construct a bonded rune or soul core socket.
    #[must_use]
    pub fn bonded(rune_name: impl Into<String>) -> Self {
        Self {
            rune_name: rune_name.into(),
            is_bonded: true,
            bonded_mods: Vec::new(),
        }
    }
}

/// A parsed item.
///
/// `local_mods` are resolved during weapon/armour local calculation. `global_mods`
/// are added to the character modifier database.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ParsedItem {
    /// Base item name.
    pub base_name: String,
    /// Item class, for example `Dagger`. Resolved from the IR when empty.
    pub item_type: String,
    /// Item quality (0-50).
    pub quality: u8,
    /// Local modifiers.
    pub local_mods: Vec<CompiledMod>,
    /// Global modifiers.
    pub global_mods: Vec<CompiledMod>,
    /// Prefix count for legality checks.
    pub prefix_count: u8,
    /// Suffix count for legality checks.
    pub suffix_count: u8,
    /// Required character level.
    pub required_level: u16,
    /// Required strength.
    pub req_strength: u16,
    /// Required dexterity.
    pub req_dexterity: u16,
    /// Required intelligence.
    pub req_intelligence: u16,
    /// Socketed runes.
    pub runes: Vec<RuneSocket>,
    /// Jewellery catalyst quality (`<= 40%` with floor).
    pub catalyst: CatalystQuality,
    /// Sanctification roll state.
    pub sanctification: Sanctification,
    /// Desecrated / Fractured / Corrupted provenance metadata.
    pub provenance: ItemProvenance,
    /// Explicit Desecrated modifiers.
    pub desecrated_mods: Vec<CompiledMod>,
    /// Corrupted implicit modifiers (valid when `provenance.corrupted` is true).
    pub corrupted_implicits: Vec<CompiledMod>,
    /// Whether this is a unique item.
    pub is_unique: bool,
    /// Unique name when `is_unique` is true.
    pub unique_name: String,
    /// Optional weapon base override.
    pub base_weapon: Option<WeaponBaseStats>,
    /// Optional armour base override.
    pub base_armour: Option<ArmourBaseStats>,
    /// Whether base implicit modifiers should be resolved automatically.
    ///
    /// PoB2 only applies base implicits that are present as explicit implicit
    /// lines in the item text. The fuzzer emits raw items without implicit
    /// lines, so it sets this to `true` to mirror PoB2 exactly.
    pub skip_base_implicits: bool,
}

impl ParsedItem {
    /// Construct an item from a base name.
    #[must_use]
    pub fn new(base_name: impl Into<String>) -> Self {
        Self {
            base_name: base_name.into(),
            ..Self::default()
        }
    }

    /// Return the effective quality, capped like the game's 50% quality cap.
    #[must_use]
    pub fn effective_quality(&self) -> f64 {
        f64::from(self.quality.min(50))
    }
}

/// All equipped items.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EquipmentSet {
    /// Main hand weapon.
    pub weapon1: Option<ParsedItem>,
    /// Off hand weapon or shield.
    pub weapon2: Option<ParsedItem>,
    /// Weapon-set 2 main hand.
    pub weapon1_swap: Option<ParsedItem>,
    /// Weapon-set 2 off hand.
    pub weapon2_swap: Option<ParsedItem>,
    /// Helmet.
    pub helmet: Option<ParsedItem>,
    /// Body armour.
    pub body_armour: Option<ParsedItem>,
    /// Gloves.
    pub gloves: Option<ParsedItem>,
    /// Boots.
    pub boots: Option<ParsedItem>,
    /// Amulet.
    pub amulet: Option<ParsedItem>,
    /// First ring.
    pub ring1: Option<ParsedItem>,
    /// Second ring.
    pub ring2: Option<ParsedItem>,
    /// Belt.
    pub belt: Option<ParsedItem>,
}

impl EquipmentSet {
    /// Return the item in a slot.
    #[must_use]
    pub fn get(&self, slot: ItemSlot) -> Option<&ParsedItem> {
        match slot {
            ItemSlot::Weapon1 => self.weapon1.as_ref(),
            ItemSlot::Weapon2 => self.weapon2.as_ref(),
            ItemSlot::Weapon1Swap => self.weapon1_swap.as_ref(),
            ItemSlot::Weapon2Swap => self.weapon2_swap.as_ref(),
            ItemSlot::Helmet => self.helmet.as_ref(),
            ItemSlot::BodyArmour => self.body_armour.as_ref(),
            ItemSlot::Gloves => self.gloves.as_ref(),
            ItemSlot::Boots => self.boots.as_ref(),
            ItemSlot::Amulet => self.amulet.as_ref(),
            ItemSlot::Ring1 => self.ring1.as_ref(),
            ItemSlot::Ring2 => self.ring2.as_ref(),
            ItemSlot::Belt => self.belt.as_ref(),
        }
    }

    /// Iterate over every equipped item and its slot.
    pub fn iter(&self) -> impl Iterator<Item = (ItemSlot, &ParsedItem)> {
        ItemSlot::ALL
            .into_iter()
            .filter_map(move |slot| self.get(slot).map(|item| (slot, item)))
    }
}

/// Damage type order used throughout the calculator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum DamageType {
    /// Physical.
    Physical = 0,
    /// Lightning.
    Lightning = 1,
    /// Cold.
    Cold = 2,
    /// Fire.
    Fire = 3,
    /// Chaos.
    Chaos = 4,
}

impl DamageType {
    /// All damage types in PoB2 conversion order.
    pub const ALL: [Self; 5] = [
        Self::Physical,
        Self::Lightning,
        Self::Cold,
        Self::Fire,
        Self::Chaos,
    ];

    /// PoB2 stat-name prefix.
    #[must_use]
    pub const fn stat_prefix(self) -> &'static str {
        match self {
            Self::Physical => "Physical",
            Self::Lightning => "Lightning",
            Self::Cold => "Cold",
            Self::Fire => "Fire",
            Self::Chaos => "Chaos",
        }
    }

    /// Whether this is an elemental damage type.
    #[must_use]
    pub const fn is_elemental(self) -> bool {
        matches!(self, Self::Fire | Self::Cold | Self::Lightning)
    }

    /// Return the dense index.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// A resolved weapon for one hand.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedWeapon {
    /// Whether a weapon is present.
    pub present: bool,
    /// Base name.
    pub base_name: String,
    /// Item class.
    pub item_type: String,
    /// Minimum damage per type.
    pub min: [f64; 5],
    /// Maximum damage per type.
    pub max: [f64; 5],
    /// Critical strike chance.
    pub crit: f64,
    /// Attacks per second.
    pub aps: f64,
    /// Weapon range.
    pub range: f64,
    /// Local flat accuracy rating on this weapon (`AccuracyOnWeapon`).
    pub accuracy: f64,
    /// Weapon flags.
    pub flags: ModFlags,
    /// Whether this is a two-handed weapon.
    pub is_two_hand: bool,
    /// Whether this weapon can make melee attacks.
    pub is_melee: bool,
    /// Whether this weapon can make ranged attacks.
    pub is_ranged: bool,
}

impl Default for ResolvedWeapon {
    fn default() -> Self {
        Self {
            present: false,
            base_name: String::new(),
            item_type: String::new(),
            min: [0.0; 5],
            max: [0.0; 5],
            crit: 0.0,
            aps: 0.0,
            range: 0.0,
            accuracy: 0.0,
            flags: ModFlags::empty(),
            is_two_hand: false,
            is_melee: false,
            is_ranged: false,
        }
    }
}

impl ResolvedWeapon {
    /// Average physical damage.
    #[must_use]
    pub fn phys_average(&self) -> f64 {
        (self.min[DamageType::Physical.index()] + self.max[DamageType::Physical.index()]) * 0.5
    }
}

/// PoE 2 dual-wield strike mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DualWieldMode {
    /// Weapons strike in alternating order.
    #[default]
    Alternating,
    /// Both weapons strike simultaneously.
    Simultaneous,
}

/// Both hands of one weapon set.
#[derive(Debug, Clone, PartialEq)]
pub struct WeaponSetResolution {
    /// Main hand.
    pub main_hand: ResolvedWeapon,
    /// Off hand.
    pub off_hand: ResolvedWeapon,
    /// Whether both hands hold one-handed weapons.
    pub dual_wield: bool,
    /// Alternating or simultaneous strikes.
    pub dual_wield_mode: DualWieldMode,
}

impl Default for WeaponSetResolution {
    fn default() -> Self {
        Self {
            main_hand: ResolvedWeapon::default(),
            off_hand: ResolvedWeapon::default(),
            dual_wield: false,
            dual_wield_mode: DualWieldMode::Alternating,
        }
    }
}

/// Per-slot local gear defences (Armour, Evasion, Energy Shield, Ward).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SlotDefences {
    /// Armour on this slot.
    pub armour: f64,
    /// Evasion on this slot.
    pub evasion: f64,
    /// Energy shield on this slot.
    pub energy_shield: f64,
    /// Ward on this slot.
    pub ward: f64,
}

/// Summed armour values after local item resolution, plus per-slot breakdown.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GearDefences {
    /// Armour.
    pub armour: f64,
    /// Evasion.
    pub evasion: f64,
    /// Energy shield.
    pub energy_shield: f64,
    /// Ward.
    pub ward: f64,
    /// Block chance from shields.
    pub block_chance: f64,
    /// Spirit from items.
    pub spirit: f64,
    /// Per-slot local defences (`[Helmet, BodyArmour, Gloves, Boots, Weapon2]`).
    pub slots: [SlotDefences; 5],
    /// Armour-data armour summed over equipped armour items (after local item
    /// modifiers), matching PoB2's `ArmourOnAllArmourItems` output.
    pub armour_on_armour_items: f64,
    /// Armour-data evasion summed over equipped armour items.
    pub evasion_on_armour_items: f64,
    /// Armour-data energy shield summed over equipped armour items.
    pub energy_shield_on_armour_items: f64,
}

/// Everything resolved from equipment.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EquipmentResolution {
    /// Weapon-set 1.
    pub set1: WeaponSetResolution,
    /// Weapon-set 2.
    pub set2: WeaponSetResolution,
    /// Defences from armour pieces.
    pub defences: GearDefences,
    /// Global modifiers contributed by items, base implicits and runes.
    pub global_mods: Vec<CompiledMod>,
}

fn find_base<'a>(ir: &'a GameIr, name: &str) -> Option<&'a pob_ir::schema::BaseItemIr> {
    ir.bases
        .iter()
        .find(|base| base.name.eq_ignore_ascii_case(name))
}

fn find_unique<'a>(ir: &'a GameIr, name: &str) -> Option<&'a pob_ir::schema::UniqueItemIr> {
    ir.uniques
        .iter()
        .find(|unique| unique.name.eq_ignore_ascii_case(name))
}

fn find_rune<'a>(
    ir: &'a GameIr,
    name: &str,
    slot_type: &str,
) -> Option<&'a pob_ir::schema::RuneIr> {
    ir.runes.iter().find(|rune| {
        rune.name.eq_ignore_ascii_case(name) && rune.slot_type.eq_ignore_ascii_case(slot_type)
    })
}

fn mods_in(ir: &GameIr, offset: u32, len: u16) -> &[CompiledMod] {
    let start = offset as usize;
    let end = start.saturating_add(len as usize);
    ir.mods.get(start..end).unwrap_or(&[])
}

fn stat_name<'a>(ir: &'a GameIr, compiled: &CompiledMod) -> &'a str {
    ir.stat_name(compiled.stat)
}

fn matches_required_flags(required: ModFlags, actual: u64) -> bool {
    (actual & required.bits()) == required.bits()
}

fn local_sum(
    ir: &GameIr,
    mods: &[CompiledMod],
    stat: &str,
    mod_type: ModType,
    required_flags: ModFlags,
) -> f64 {
    mods.iter()
        .filter(|compiled| {
            compiled.mod_type == mod_type
                && stat_name(ir, compiled) == stat
                && matches_required_flags(required_flags, compiled.flags)
        })
        .map(|compiled| f64::from(compiled.value))
        .sum()
}

/// Whether a stat name is resolved locally by a weapon.
#[must_use]
pub fn is_local_weapon_stat(name: &str) -> bool {
    matches!(
        name,
        "PhysicalDamage"
            | "LocalElementalDamage"
            | "LocalFireDamage"
            | "LocalColdDamage"
            | "LocalLightningDamage"
            | "Speed"
            | "CritChance"
            | "Quality"
            | "WeaponRange"
            | "WeaponRangeMetre"
            | "AlternateQualityLocalAttackSpeedPer8Quality"
            | "AlternateQualityLocalCritChancePer4Quality"
            | "AlternateQualityLocalWeaponRangePer10Quality"
            | "AlternateQualityWeapon"
    ) || name.ends_with("Min")
        || name.ends_with("Max")
}

/// PoB's local item lookup requires exact flags and unconditional modifiers.
#[must_use]
pub fn is_local_weapon_mod(name: &str, compiled: &CompiledMod) -> bool {
    let flags = if name == "Speed" {
        ModFlags::Attack.bits()
    } else {
        0
    };
    is_local_weapon_stat(name)
        && compiled.flags == flags
        && compiled.keyword_flags == 0
        && compiled.tag_len == 0
}

/// Whether a stat name is resolved locally by an armour piece.
#[must_use]
pub fn is_local_armour_stat(name: &str) -> bool {
    matches!(
        name,
        "Armour"
            | "Evasion"
            | "EnergyShield"
            | "Ward"
            | "ArmourAndEvasion"
            | "ArmourAndEnergyShield"
            | "EvasionAndEnergyShield"
            | "Defences"
            | "BlockChance"
            | "Spirit"
            | "Quality"
            | "AlternateQualityArmour"
    )
}

fn weapon_flags_for_type(item_type: &str) -> (ModFlags, bool, bool, bool) {
    let normalized = item_type.to_ascii_lowercase();
    let two_hand = matches!(
        normalized.as_str(),
        "bow" | "crossbow" | "staff" | "warstaff" | "talisman"
    ) || normalized.contains("two hand");
    let ranged = matches!(normalized.as_str(), "bow" | "crossbow" | "wand");
    let melee = !ranged;
    let weapon_flag = match normalized.as_str() {
        "axe" | "two hand axe" => ModFlags::Axe,
        "bow" => ModFlags::Bow,
        "claw" => ModFlags::Claw,
        "dagger" => ModFlags::Dagger,
        "mace" | "two hand mace" | "sceptre" => ModFlags::Mace,
        "staff" | "quarterstaff" | "warstaff" => ModFlags::Staff,
        "sword" | "two hand sword" => ModFlags::Sword,
        "wand" => ModFlags::Wand,
        "unarmed" => ModFlags::Unarmed,
        "crossbow" => ModFlags::Crossbow,
        "flail" => ModFlags::Flail,
        "spear" => ModFlags::Spear,
        "talisman" => ModFlags::Talisman,
        _ => ModFlags::empty(),
    };
    let mut flags = ModFlags::Weapon | weapon_flag;
    if melee {
        flags |= ModFlags::WeaponMelee;
    } else {
        flags |= ModFlags::WeaponRanged;
    }
    if two_hand {
        flags |= ModFlags::Weapon2H;
    } else {
        flags |= ModFlags::Weapon1H;
    }
    (flags, two_hand, melee, ranged)
}

fn item_type_for<'a>(ir: &'a GameIr, item: &'a ParsedItem) -> String {
    if !item.item_type.is_empty() {
        return item.item_type.clone();
    }
    if let Some(base) = find_base(ir, &item.base_name) {
        return base.item_type.clone();
    }
    if let Some(unique) = find_unique(ir, &item.unique_name)
        && let Some(base) = find_base(ir, &unique.base_name)
    {
        return base.item_type.clone();
    }
    String::new()
}

fn base_name_for<'a>(ir: &'a GameIr, item: &'a ParsedItem) -> String {
    if !item.base_name.is_empty() {
        return item.base_name.clone();
    }
    if let Some(unique) = find_unique(ir, &item.unique_name) {
        return unique.base_name.clone();
    }
    String::new()
}

fn scale_explicit_mod(ir: &GameIr, item: &ParsedItem, mut compiled: CompiledMod) -> CompiledMod {
    if !item.sanctification.sanctified && item.catalyst.quality == 0 {
        return compiled;
    }
    let name = stat_name(ir, &compiled);
    if item.sanctification.sanctified {
        compiled.value = item.sanctification.scale_value(compiled.value);
    }
    if item.catalyst.quality > 0 {
        compiled.value = item.catalyst.scale_value(name, compiled.value);
    }
    compiled
}

fn collect_rune_mods<'a>(ir: &'a GameIr, item: &'a ParsedItem, out: &mut Vec<(CompiledMod, bool)>) {
    let is_weapon = item_base_is_weapon(ir, item);
    let is_armour = item_base_is_armour(ir, item);
    let item_type = item_type_for(ir, item).to_ascii_lowercase();
    let sub_type = find_base(ir, &base_name_for(ir, item))
        .map(|base| base.sub_type.to_ascii_lowercase())
        .unwrap_or_default();
    let base_slot = if is_weapon {
        Some("weapon".to_string())
    } else if is_armour {
        Some("armour".to_string())
    } else if matches!(item_type.as_str(), "wand" | "staff" | "sceptre") {
        Some("caster".to_string())
    } else {
        None
    };
    let specific_slot = if sub_type == "warstaff" {
        "quarterstaff".to_string()
    } else if item_type == "shield" && sub_type == "evasion" {
        "buckler".to_string()
    } else {
        item_type.clone()
    };
    let mut slots: Vec<String> = Vec::new();
    if let Some(base_slot) = base_slot {
        slots.push(base_slot);
    }
    if !slots.iter().any(|slot| slot == &specific_slot) {
        slots.push(specific_slot);
    }
    let is_local_for = |compiled: &CompiledMod| {
        let name = stat_name(ir, compiled);
        if is_weapon {
            is_local_weapon_mod(name, compiled)
        } else if is_armour {
            is_local_armour_stat(name)
        } else {
            false
        }
    };
    for socket in &item.runes {
        for slot_type in &slots {
            if let Some(rune) = find_rune(ir, &socket.rune_name, slot_type) {
                for compiled in mods_in(ir, rune.mod_offset, rune.mod_len) {
                    out.push((*compiled, is_local_for(compiled)));
                }
                if socket.is_bonded {
                    for compiled in mods_in(ir, rune.bonded_mod_offset, rune.bonded_mod_len) {
                        out.push((*compiled, is_local_for(compiled)));
                    }
                }
            }
        }
        if socket.is_bonded {
            for compiled in &socket.bonded_mods {
                out.push((*compiled, is_local_for(compiled)));
            }
        }
    }
}

fn item_base_is_weapon(ir: &GameIr, item: &ParsedItem) -> bool {
    if item.base_weapon.is_some() {
        return true;
    }
    let item_type = item_type_for(ir, item);
    matches!(
        item_type.to_ascii_lowercase().as_str(),
        "dagger"
            | "claw"
            | "bow"
            | "staff"
            | "warstaff"
            | "spear"
            | "sword"
            | "axe"
            | "mace"
            | "two hand mace"
            | "two hand sword"
            | "two hand axe"
            | "wand"
            | "crossbow"
            | "flail"
            | "sceptre"
            | "talisman"
            | "quarterstaff"
    )
}

fn item_base_is_armour(ir: &GameIr, item: &ParsedItem) -> bool {
    if item.base_armour.is_some() {
        return true;
    }
    let item_type = item_type_for(ir, item);
    matches!(
        item_type.to_ascii_lowercase().as_str(),
        "helmet" | "body armour" | "gloves" | "boots" | "shield" | "focus" | "buckler" | "quiver"
    )
}

/// Resolve one hand of a weapon set.
#[must_use]
pub fn resolve_weapon(ir: &GameIr, item: Option<&ParsedItem>, _off_hand: bool) -> ResolvedWeapon {
    let Some(item) = item else {
        return ResolvedWeapon::default();
    };
    let base_name = base_name_for(ir, item);
    let item_type = item_type_for(ir, item);
    if !item_base_is_weapon(ir, item) {
        return ResolvedWeapon {
            present: false,
            base_name,
            item_type,
            ..ResolvedWeapon::default()
        };
    }
    let base = find_base(ir, &item.base_name).or_else(|| {
        find_unique(ir, &item.unique_name).and_then(|unique| find_base(ir, &unique.base_name))
    });
    let base_weapon = item.base_weapon.unwrap_or_else(|| WeaponBaseStats {
        phys_min: base.map_or(0.0, |base| base.phys_min),
        phys_max: base.map_or(0.0, |base| base.phys_max),
        crit: base.map_or(0.0, |base| base.crit_base),
        aps: base.map_or(0.0, |base| base.aps_base),
        range: base.map_or(0.0, |base| base.range),
    });

    let mut local_mods: Vec<CompiledMod> = item
        .local_mods
        .iter()
        .map(|compiled| scale_explicit_mod(ir, item, *compiled))
        .collect();
    for compiled in &item.desecrated_mods {
        let scaled = scale_explicit_mod(ir, item, *compiled);
        if is_local_weapon_mod(stat_name(ir, &scaled), &scaled) {
            local_mods.push(scaled);
        }
    }
    if item.provenance.corrupted {
        for compiled in &item.corrupted_implicits {
            if is_local_weapon_mod(stat_name(ir, compiled), compiled) {
                local_mods.push(*compiled);
            }
        }
    }
    if !item.skip_base_implicits
        && let Some(base) = base
    {
        for compiled in mods_in(ir, base.implicit_mod_offset, base.implicit_mod_len) {
            if is_local_weapon_mod(stat_name(ir, compiled), compiled) {
                local_mods.push(*compiled);
            }
        }
    }
    let mut rune_mods = Vec::new();
    collect_rune_mods(ir, item, &mut rune_mods);
    let mut accuracy = 0.0_f64;
    let mut add_if_weapon_accuracy = |compiled: &CompiledMod| {
        if compiled.mod_type == ModType::Base
            && compiled.flags == 0
            && compiled.keyword_flags == 0
            && compiled.tag_len == 0
            && stat_name(ir, compiled) == "Accuracy"
        {
            accuracy += f64::from(compiled.value);
        }
    };
    for compiled in &local_mods {
        add_if_weapon_accuracy(compiled);
    }
    for compiled in &item.global_mods {
        let scaled = scale_explicit_mod(ir, item, *compiled);
        add_if_weapon_accuracy(&scaled);
    }
    for compiled in &item.desecrated_mods {
        let scaled = scale_explicit_mod(ir, item, *compiled);
        if !is_local_weapon_mod(stat_name(ir, &scaled), &scaled) {
            add_if_weapon_accuracy(&scaled);
        }
    }
    if item.provenance.corrupted {
        for compiled in &item.corrupted_implicits {
            if !is_local_weapon_mod(stat_name(ir, compiled), compiled) {
                add_if_weapon_accuracy(compiled);
            }
        }
    }
    if !item.skip_base_implicits
        && let Some(base) = base
    {
        for compiled in mods_in(ir, base.implicit_mod_offset, base.implicit_mod_len) {
            if !is_local_weapon_mod(stat_name(ir, compiled), compiled) {
                add_if_weapon_accuracy(compiled);
            }
        }
    }
    for (compiled, local) in rune_mods {
        add_if_weapon_accuracy(&compiled);
        if local {
            local_mods.push(compiled);
        }
    }

    let (flags, is_two_hand, is_melee, is_ranged) = weapon_flags_for_type(&item_type);
    let quality = item.effective_quality();
    let phys_inc = local_sum(
        ir,
        &local_mods,
        "PhysicalDamage",
        ModType::Inc,
        ModFlags::empty(),
    );
    let alt_quality_weapon = local_sum(
        ir,
        &local_mods,
        "AlternateQualityWeapon",
        ModType::Base,
        ModFlags::empty(),
    ) > 0.0;
    let quality_scalar = if alt_quality_weapon { 0.0 } else { quality };

    let mut min = [0.0_f64; 5];
    let mut max = [0.0_f64; 5];
    for damage_type in DamageType::ALL {
        let prefix = damage_type.stat_prefix();
        let min_stat = format!("{prefix}Min");
        let max_stat = format!("{prefix}Max");
        let base_min = match damage_type {
            DamageType::Physical => f64::from(base_weapon.phys_min),
            DamageType::Lightning => base.map_or(0.0, |base| f64::from(base.lightning_min)),
            DamageType::Cold => base.map_or(0.0, |base| f64::from(base.cold_min)),
            DamageType::Fire => base.map_or(0.0, |base| f64::from(base.fire_min)),
            DamageType::Chaos => base.map_or(0.0, |base| f64::from(base.chaos_min)),
        };
        let base_max = match damage_type {
            DamageType::Physical => f64::from(base_weapon.phys_max),
            DamageType::Lightning => base.map_or(0.0, |base| f64::from(base.lightning_max)),
            DamageType::Cold => base.map_or(0.0, |base| f64::from(base.cold_max)),
            DamageType::Fire => base.map_or(0.0, |base| f64::from(base.fire_max)),
            DamageType::Chaos => base.map_or(0.0, |base| f64::from(base.chaos_max)),
        };
        let mut stat_min =
            base_min + local_sum(ir, &local_mods, &min_stat, ModType::Base, ModFlags::empty());
        let mut stat_max =
            base_max + local_sum(ir, &local_mods, &max_stat, ModType::Base, ModFlags::empty());

        match damage_type {
            DamageType::Physical => {
                stat_min =
                    round_f64(stat_min * (1.0 + phys_inc / 100.0) * (1.0 + quality_scalar / 100.0));
                stat_max =
                    round_f64(stat_max * (1.0 + phys_inc / 100.0) * (1.0 + quality_scalar / 100.0));
            }
            DamageType::Chaos => {}
            _ => {
                let local_inc = local_sum(
                    ir,
                    &local_mods,
                    &format!("Local{prefix}Damage"),
                    ModType::Inc,
                    ModFlags::empty(),
                ) + local_sum(
                    ir,
                    &local_mods,
                    "LocalElementalDamage",
                    ModType::Inc,
                    ModFlags::empty(),
                );
                stat_min = round_f64(stat_min * (1.0 + local_inc / 100.0));
                stat_max = round_f64(stat_max * (1.0 + local_inc / 100.0));
            }
        }
        if stat_min > 0.0 && stat_max > 0.0 {
            min[damage_type.index()] = stat_min;
            max[damage_type.index()] = stat_max;
        }
    }

    let alt_crit = local_sum(
        ir,
        &local_mods,
        "AlternateQualityLocalCritChancePer4Quality",
        ModType::Inc,
        ModFlags::empty(),
    );
    let crit = round_dec_f64(
        (base_weapon.crit
            + local_sum(
                ir,
                &local_mods,
                "CritChance",
                ModType::Base,
                ModFlags::empty(),
            ))
            * (1.0
                + (local_sum(
                    ir,
                    &local_mods,
                    "CritChance",
                    ModType::Inc,
                    ModFlags::empty(),
                ) + (quality / 4.0).floor() * alt_crit)
                    / 100.0),
        2,
    );

    let alt_speed = local_sum(
        ir,
        &local_mods,
        "AlternateQualityLocalAttackSpeedPer8Quality",
        ModType::Inc,
        ModFlags::empty(),
    );
    let attack_speed_inc = local_sum(ir, &local_mods, "Speed", ModType::Inc, ModFlags::Attack)
        + (quality / 8.0).floor() * alt_speed;
    let aps = round_dec_f64(base_weapon.aps * (1.0 + attack_speed_inc / 100.0), 2);

    let range = f64::from(base_weapon.range)
        + local_sum(
            ir,
            &local_mods,
            "WeaponRange",
            ModType::Base,
            ModFlags::empty(),
        )
        + 10.0
            * local_sum(
                ir,
                &local_mods,
                "WeaponRangeMetre",
                ModType::Base,
                ModFlags::empty(),
            )
        + (quality / 10.0).floor()
            * local_sum(
                ir,
                &local_mods,
                "AlternateQualityLocalWeaponRangePer10Quality",
                ModType::Base,
                ModFlags::empty(),
            );

    ResolvedWeapon {
        present: true,
        base_name,
        item_type,
        min,
        max,
        crit,
        aps,
        range,
        accuracy,
        flags,
        is_two_hand,
        is_melee,
        is_ranged,
    }
}

/// Resolve both hands of a weapon set.
#[must_use]
pub fn resolve_weapon_set(
    ir: &GameIr,
    main: Option<&ParsedItem>,
    off: Option<&ParsedItem>,
) -> WeaponSetResolution {
    let main_hand = resolve_weapon(ir, main, false);
    let mut off_hand = resolve_weapon(ir, off, true);
    if main_hand.present && main_hand.is_two_hand {
        off_hand = ResolvedWeapon::default();
    }
    let dual_wield =
        main_hand.present && off_hand.present && !main_hand.is_two_hand && !off_hand.is_two_hand;
    WeaponSetResolution {
        main_hand,
        off_hand,
        dual_wield,
        dual_wield_mode: DualWieldMode::Alternating,
    }
}

/// Resolve an armour item into its local defence values.
#[must_use]
fn round_f64(value: f64) -> f64 {
    (value + 0.5).floor()
}

fn round_dec_f64(value: f64, decimals: i32) -> f64 {
    let power = 10.0_f64.powi(decimals);
    (value * power + 0.5).floor() / power
}

pub fn resolve_armour(ir: &GameIr, item: Option<&ParsedItem>) -> GearDefences {
    let Some(item) = item else {
        return GearDefences::default();
    };
    if !item_base_is_armour(ir, item) {
        return GearDefences::default();
    }
    let base = find_base(ir, &item.base_name).or_else(|| {
        find_unique(ir, &item.unique_name).and_then(|unique| find_base(ir, &unique.base_name))
    });
    let base_armour = item.base_armour.unwrap_or_else(|| ArmourBaseStats {
        armour: base.map_or(0.0, |base| base.armour),
        evasion: base.map_or(0.0, |base| base.evasion),
        energy_shield: base.map_or(0.0, |base| base.energy_shield),
        ward: base.map_or(0.0, |base| base.ward),
        block_chance: base.map_or(0.0, |base| base.block_chance),
        spirit: base.map_or(0.0, |base| base.spirit),
    });

    let mut local_mods: Vec<CompiledMod> = item
        .local_mods
        .iter()
        .map(|compiled| scale_explicit_mod(ir, item, *compiled))
        .collect();
    for compiled in &item.desecrated_mods {
        let scaled = scale_explicit_mod(ir, item, *compiled);
        if is_local_armour_stat(stat_name(ir, &scaled)) {
            local_mods.push(scaled);
        }
    }
    if item.provenance.corrupted {
        for compiled in &item.corrupted_implicits {
            if is_local_armour_stat(stat_name(ir, compiled)) {
                local_mods.push(*compiled);
            }
        }
    }
    if !item.skip_base_implicits
        && let Some(base) = base
    {
        for compiled in mods_in(ir, base.implicit_mod_offset, base.implicit_mod_len) {
            if is_local_armour_stat(stat_name(ir, compiled)) {
                local_mods.push(*compiled);
            }
        }
    }
    let mut rune_mods = Vec::new();
    collect_rune_mods(ir, item, &mut rune_mods);
    let mut accuracy = 0.0_f64;
    let mut add_if_weapon_accuracy = |compiled: &CompiledMod| {
        if compiled.mod_type == ModType::Base
            && compiled.flags == 0
            && compiled.keyword_flags == 0
            && compiled.tag_len == 0
            && stat_name(ir, compiled) == "Accuracy"
        {
            accuracy += f64::from(compiled.value);
        }
    };
    for compiled in &local_mods {
        add_if_weapon_accuracy(compiled);
    }
    for compiled in &item.global_mods {
        let scaled = scale_explicit_mod(ir, item, *compiled);
        add_if_weapon_accuracy(&scaled);
    }
    for compiled in &item.desecrated_mods {
        let scaled = scale_explicit_mod(ir, item, *compiled);
        if !is_local_weapon_mod(stat_name(ir, &scaled), &scaled) {
            add_if_weapon_accuracy(&scaled);
        }
    }
    if item.provenance.corrupted {
        for compiled in &item.corrupted_implicits {
            if !is_local_weapon_mod(stat_name(ir, compiled), compiled) {
                add_if_weapon_accuracy(compiled);
            }
        }
    }
    if !item.skip_base_implicits
        && let Some(base) = base
    {
        for compiled in mods_in(ir, base.implicit_mod_offset, base.implicit_mod_len) {
            if !is_local_weapon_mod(stat_name(ir, compiled), compiled) {
                add_if_weapon_accuracy(compiled);
            }
        }
    }
    for (compiled, local) in rune_mods {
        add_if_weapon_accuracy(&compiled);
        if local {
            local_mods.push(compiled);
        }
    }

    let quality = item.effective_quality();
    let alt_quality = local_sum(
        ir,
        &local_mods,
        "AlternateQualityArmour",
        ModType::Base,
        ModFlags::empty(),
    ) > 0.0;
    let quality_scalar = if alt_quality { 0.0 } else { quality };

    let armour_base = f64::from(base_armour.armour)
        + local_sum(ir, &local_mods, "Armour", ModType::Base, ModFlags::empty());
    let armour_evasion_base = local_sum(
        ir,
        &local_mods,
        "ArmourAndEvasion",
        ModType::Base,
        ModFlags::empty(),
    );
    let evasion_base = f64::from(base_armour.evasion)
        + local_sum(ir, &local_mods, "Evasion", ModType::Base, ModFlags::empty());
    let evasion_energy_shield_base = local_sum(
        ir,
        &local_mods,
        "EvasionAndEnergyShield",
        ModType::Base,
        ModFlags::empty(),
    );
    let energy_shield_base = f64::from(base_armour.energy_shield)
        + local_sum(
            ir,
            &local_mods,
            "EnergyShield",
            ModType::Base,
            ModFlags::empty(),
        );
    let armour_energy_shield_base = local_sum(
        ir,
        &local_mods,
        "ArmourAndEnergyShield",
        ModType::Base,
        ModFlags::empty(),
    );
    let ward_base = f64::from(base_armour.ward)
        + local_sum(ir, &local_mods, "Ward", ModType::Base, ModFlags::empty());

    let armour_inc = local_sum(ir, &local_mods, "Armour", ModType::Inc, ModFlags::empty());
    let armour_evasion_inc = local_sum(
        ir,
        &local_mods,
        "ArmourAndEvasion",
        ModType::Inc,
        ModFlags::empty(),
    );
    let evasion_inc = local_sum(ir, &local_mods, "Evasion", ModType::Inc, ModFlags::empty());
    let evasion_energy_shield_inc = local_sum(
        ir,
        &local_mods,
        "EvasionAndEnergyShield",
        ModType::Inc,
        ModFlags::empty(),
    );
    let energy_shield_inc = local_sum(
        ir,
        &local_mods,
        "EnergyShield",
        ModType::Inc,
        ModFlags::empty(),
    );
    let armour_energy_shield_inc = local_sum(
        ir,
        &local_mods,
        "ArmourAndEnergyShield",
        ModType::Inc,
        ModFlags::empty(),
    );
    let defences_inc = local_sum(ir, &local_mods, "Defences", ModType::Inc, ModFlags::empty());

    let quality_mult = 1.0 + quality_scalar / 100.0;
    let armour = round_f64(
        (armour_base + armour_evasion_base + armour_energy_shield_base)
            * (1.0
                + (armour_inc + armour_evasion_inc + armour_energy_shield_inc + defences_inc)
                    / 100.0)
            * quality_mult,
    );
    let evasion = round_f64(
        (evasion_base + armour_evasion_base + evasion_energy_shield_base)
            * (1.0
                + (evasion_inc + armour_evasion_inc + evasion_energy_shield_inc + defences_inc)
                    / 100.0)
            * quality_mult,
    );
    let energy_shield = round_f64(
        (energy_shield_base + evasion_energy_shield_base + armour_energy_shield_base)
            * (1.0
                + (energy_shield_inc
                    + armour_energy_shield_inc
                    + evasion_energy_shield_inc
                    + defences_inc)
                    / 100.0)
            * quality_mult,
    );
    let ward = round_f64(
        ward_base
            * (1.0
                + (local_sum(ir, &local_mods, "Ward", ModType::Inc, ModFlags::empty())
                    + defences_inc)
                    / 100.0)
            * quality_mult,
    );

    let block_chance = if base_armour.block_chance > 0.0 {
        ((f64::from(base_armour.block_chance)
            + local_sum(
                ir,
                &local_mods,
                "BlockChance",
                ModType::Base,
                ModFlags::empty(),
            ))
            * (1.0
                + local_sum(
                    ir,
                    &local_mods,
                    "BlockChance",
                    ModType::Inc,
                    ModFlags::empty(),
                ) / 100.0))
            .floor()
    } else {
        0.0
    };
    let spirit = lua_round(
        (f64::from(base_armour.spirit)
            + local_sum(ir, &local_mods, "Spirit", ModType::Base, ModFlags::empty()))
            * (1.0 + local_sum(ir, &local_mods, "Spirit", ModType::Inc, ModFlags::empty()) / 100.0),
    );

    GearDefences {
        armour,
        evasion,
        energy_shield,
        ward,
        block_chance,
        spirit,
        slots: [SlotDefences::default(); 5],
        armour_on_armour_items: 0.0,
        evasion_on_armour_items: 0.0,
        energy_shield_on_armour_items: 0.0,
    }
}

/// Resolve all equipment for the primary (first) weapon set.
#[must_use]
pub fn resolve_equipment(ir: &GameIr, equipment: &EquipmentSet) -> EquipmentResolution {
    resolve_equipment_for_set(ir, equipment, 1)
}

/// Resolve all equipment for a specific active weapon set.
///
/// Only the active set's weapons, shields and their global modifiers apply;
/// the inactive set is still resolved so the calculator can switch sets.
#[must_use]
pub fn resolve_equipment_for_set(
    ir: &GameIr,
    equipment: &EquipmentSet,
    active_set: u8,
) -> EquipmentResolution {
    let set1 = resolve_weapon_set(ir, equipment.weapon1.as_ref(), equipment.weapon2.as_ref());
    let set2 = resolve_weapon_set(
        ir,
        equipment.weapon1_swap.as_ref(),
        equipment.weapon2_swap.as_ref(),
    );

    let mut defences = GearDefences::default();
    let mut global_mods = Vec::new();

    for (slot, item) in equipment.iter() {
        let inactive_weapon_set = (active_set == 2
            && matches!(slot, ItemSlot::Weapon1 | ItemSlot::Weapon2))
            || (active_set != 2 && matches!(slot, ItemSlot::Weapon1Swap | ItemSlot::Weapon2Swap));
        if inactive_weapon_set {
            continue;
        }
        let mut local_weapon = item_base_is_weapon(ir, item);
        let mut local_armour = item_base_is_armour(ir, item);
        if !slot.is_weapon_set() {
            local_weapon = false;
        }
        if slot.is_weapon_set() {
            local_armour = local_armour
                && matches!(
                    item_type_for(ir, item).to_ascii_lowercase().as_str(),
                    "shield" | "focus" | "buckler"
                );
        }

        if local_armour {
            let resolved = resolve_armour(ir, Some(item));
            defences.armour += resolved.armour;
            defences.evasion += resolved.evasion;
            defences.energy_shield += resolved.energy_shield;
            defences.ward += resolved.ward;
            defences.block_chance += resolved.block_chance;
            defences.spirit += resolved.spirit;
            defences.armour_on_armour_items += resolved.armour;
            defences.evasion_on_armour_items += resolved.evasion;
            defences.energy_shield_on_armour_items += resolved.energy_shield;
            let slot_idx = match slot {
                ItemSlot::Helmet => Some(0),
                ItemSlot::BodyArmour => Some(1),
                ItemSlot::Gloves => Some(2),
                ItemSlot::Boots => Some(3),
                ItemSlot::Weapon2 | ItemSlot::Weapon2Swap => Some(4),
                _ => None,
            };
            if let Some(idx) = slot_idx {
                defences.slots[idx].armour += resolved.armour;
                defences.slots[idx].evasion += resolved.evasion;
                defences.slots[idx].energy_shield += resolved.energy_shield;
                defences.slots[idx].ward += resolved.ward;
            }
        }

        let is_off_hand_weapon =
            local_weapon && matches!(slot, ItemSlot::Weapon2 | ItemSlot::Weapon2Swap);
        let skip_off_hand_local = |compiled: &CompiledMod| {
            is_off_hand_weapon
                && compiled.flags == 0
                && compiled.tag_len == 0
                && matches!(stat_name(ir, compiled), "Accuracy" | "CritMultiplier")
        };

        // Global item mods (scaled by Sanctification / Catalyst quality).
        for compiled in &item.global_mods {
            let scaled = scale_explicit_mod(ir, item, *compiled);
            if !skip_off_hand_local(&scaled) {
                global_mods.push(scaled);
            }
        }

        // Desecrated mods that are not local.
        for compiled in &item.desecrated_mods {
            let scaled = scale_explicit_mod(ir, item, *compiled);
            let name = stat_name(ir, &scaled);
            let local = (local_weapon && is_local_weapon_mod(name, &scaled))
                || (local_armour && is_local_armour_stat(name));
            if !local && !skip_off_hand_local(&scaled) {
                global_mods.push(scaled);
            }
        }

        // Corrupted implicits that are not local.
        if item.provenance.corrupted {
            for compiled in &item.corrupted_implicits {
                let name = stat_name(ir, compiled);
                let local = (local_weapon && is_local_weapon_mod(name, compiled))
                    || (local_armour && is_local_armour_stat(name));
                if !local && !skip_off_hand_local(compiled) {
                    global_mods.push(*compiled);
                }
            }
        }

        // Base implicits that are not resolved locally.
        let base = find_base(ir, &item.base_name).or_else(|| {
            find_unique(ir, &item.unique_name).and_then(|unique| find_base(ir, &unique.base_name))
        });
        if !item.skip_base_implicits
            && let Some(base) = base
        {
            for compiled in mods_in(ir, base.implicit_mod_offset, base.implicit_mod_len) {
                let name = stat_name(ir, compiled);
                let local = (local_weapon && is_local_weapon_mod(name, compiled))
                    || (local_armour && is_local_armour_stat(name));
                if !local && !skip_off_hand_local(compiled) {
                    global_mods.push(*compiled);
                }
            }
        }

        // Callers that materialize a unique's modifiers already routed them above.
        if item.is_unique
            && item.local_mods.is_empty()
            && item.global_mods.is_empty()
            && let Some(unique) = find_unique(ir, &item.unique_name)
        {
            for compiled in mods_in(ir, unique.mod_offset, unique.mod_len) {
                if !skip_off_hand_local(compiled) {
                    global_mods.push(*compiled);
                }
            }
        }

        // Rune mods that were not resolved locally.
        let mut rune_mods = Vec::new();
        collect_rune_mods(ir, item, &mut rune_mods);
        for (compiled, local) in rune_mods {
            if !local && !skip_off_hand_local(&compiled) {
                global_mods.push(compiled);
            }
        }
    }

    EquipmentResolution {
        set1,
        set2,
        defences,
        global_mods,
    }
}

#[cfg(test)]
mod tests {
    use pob_ir::schema::RawIrDump;
    use pob_ir::{GameIr, ModType};

    use super::{ParsedItem, WeaponBaseStats, resolve_weapon};

    #[test]
    fn weapon_quality_multiplies_physical_damage() {
        let ir = GameIr::compile(&RawIrDump::default());
        let item = ParsedItem {
            base_name: "Test Dagger".to_string(),
            item_type: "Dagger".to_string(),
            quality: 20,
            base_weapon: Some(WeaponBaseStats {
                phys_min: 10.0,
                phys_max: 20.0,
                crit: 5.0,
                aps: 1.5,
                range: 10.0,
            }),
            ..ParsedItem::default()
        };
        let weapon = resolve_weapon(&ir, Some(&item), false);
        assert_eq!(weapon.min[0], 12.0);
        assert_eq!(weapon.max[0], 24.0);
        assert_eq!(weapon.crit, 5.0);
        assert_eq!(weapon.aps, 1.5);
        assert!(!weapon.is_two_hand);
    }

    #[test]
    fn local_physical_and_attack_speed_mods_apply() {
        use pob_ir::StatId;
        let ir = GameIr::compile(&RawIrDump::default());
        let item = ParsedItem {
            base_name: "Test Dagger".to_string(),
            item_type: "Dagger".to_string(),
            quality: 0,
            local_mods: vec![
                pob_ir::CompiledMod {
                    stat: StatId::PhysicalDamage.as_u16(),
                    mod_type: ModType::Inc,
                    value: 100.0,
                    flags: 0,
                    keyword_flags: 0,
                    tag_offset: 0,
                    tag_len: 0,
                },
                pob_ir::CompiledMod {
                    stat: StatId::Speed.as_u16(),
                    mod_type: ModType::Inc,
                    value: 10.0,
                    flags: pob_ir::ModFlags::Attack.bits(),
                    keyword_flags: 0,
                    tag_offset: 0,
                    tag_len: 0,
                },
            ],
            base_weapon: Some(WeaponBaseStats {
                phys_min: 10.0,
                phys_max: 20.0,
                crit: 5.0,
                aps: 1.5,
                range: 10.0,
            }),
            ..ParsedItem::default()
        };
        let weapon = resolve_weapon(&ir, Some(&item), false);
        assert_eq!(weapon.min[0], 20.0);
        assert_eq!(weapon.max[0], 40.0);
        assert_eq!(weapon.aps, 1.65);
    }
}
