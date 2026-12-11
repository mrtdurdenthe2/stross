-- poe2-forge Phase 1 raw IR extractor
--
-- Boots PathOfBuilding-PoE2 headlessly in LuaJIT, uses PoB's own ModParser for
-- every stat line, and emits the raw IR JSON schema expected by the Rust
-- compiler. The extractor is intentionally dependency-free apart from PoB
-- itself: no dkjson, no pretty printing, just a chunk buffer + table.concat.
--
-- Usage (cwd must be vendor/PathOfBuilding-PoE2/src):
--   luajit /abs/path/to/extract_ir.lua <output_raw_ir.json>

local real_stderr = io.stderr
local real_loadfile = loadfile

-- Capture the CLI argument before PoB boot mutates the global `arg`.
local OUTPUT_PATH = arg and arg[1]

local function fail(msg)
	real_stderr:write("extract_ir: ", tostring(msg), "\n")
	os.exit(1)
end

-- PoB files start with a "#@" line that stock LuaJIT's loadfile rejects.
local function loadfile_stripped(path, mode)
	local chunk, err = real_loadfile(path, mode)
	if chunk then
		return chunk
	end
	local file = io.open(path, "rb")
	if not file then
		return nil, err
	end
	local source = file:read("*a")
	file:close()
	source = source:gsub("^#[^\n]*\n", "\n")
	return loadstring(source, "@" .. path)
end

loadfile = loadfile_stripped
function dofile(path)
	local chunk, err = loadfile_stripped(path)
	if not chunk then
		error(err, 2)
	end
	return chunk()
end

-- Pure-Lua lua-utf8 shim (PoB only needs the string-like helpers + utf8.next).
local utf8_shim = {}
for _, name in ipairs({
	"byte", "char", "find", "format", "gmatch", "gsub", "len", "lower",
	"match", "rep", "reverse", "sub", "upper",
}) do
	utf8_shim[name] = string[name]
end
function utf8_shim.next(s, i, step)
	i = i or 1
	step = step or 1
	if step >= 0 then
		if i < 1 then
			i = 1
		end
		if i > #s then
			return nil
		end
		return i + 1
	end
	i = i - 1
	if i < 1 then
		return nil
	end
	return i
end
function utf8_shim.codepoint(s, i)
	return s:byte(i)
end
function utf8_shim.offset(s, n, i)
	if n == 0 then
		return i or 1
	end
	return (i or 1) + n
end
function utf8_shim.len(s)
	return #s
end
package.preload["lua-utf8"] = function()
	return utf8_shim
end

-- Keep PoB chatter on stderr.
print = function(...)
	local parts = {}
	for i = 1, select("#", ...) do
		parts[i] = tostring(select(i, ...))
	end
	real_stderr:write(table.concat(parts, "\t"), "\n")
end

local real_io_read = io.read
io.read = function()
	return nil
end

local boot_ok, boot_err = pcall(dofile, "HeadlessWrapper.lua")
io.read = real_io_read
if not boot_ok then
	fail("failed to boot HeadlessWrapper: " .. tostring(boot_err))
end
if not data then
	fail("HeadlessWrapper booted without global 'data'")
end
if not newBuild then
	fail("HeadlessWrapper booted without newBuild()")
end
local build_ok, build_err = pcall(newBuild)
if not build_ok then
	fail("newBuild() failed: " .. tostring(build_err))
end
if __mainObject__ and __mainObject__.promptMsg then
	fail("PoB startup prompt: " .. tostring(__mainObject__.promptMsg))
end
if not main or not main.tree then
	fail("passive tree did not load")
end

if not OUTPUT_PATH or OUTPUT_PATH == "" then
	fail("usage: luajit extract_ir.lua <output_raw_ir.json> (cwd = PoB src)")
end

-- ---------------------------------------------------------------------------
-- Small JSON / number helpers
-- ---------------------------------------------------------------------------

local function is_bad_number(value)
	return type(value) ~= "number" or value ~= value or value == math.huge or value == -math.huge
end

local function norm(value)
	if type(value) == "string" then
		value = tonumber(value)
	end
	if is_bad_number(value) then
		return 0
	end
	return value
end

local function jnum(value)
	if is_bad_number(value) then
		return "0"
	end
	if value == math.floor(value) and math.abs(value) < 1e15 then
		return string.format("%d", value)
	end
	return string.format("%.10g", value)
end

local json_escape_map = {
	['"'] = '\\"',
	["\\"] = "\\\\",
	["\b"] = "\\b",
	["\f"] = "\\f",
	["\n"] = "\\n",
	["\r"] = "\\r",
	["\t"] = "\\t",
}

local function jstr(value)
	if value == nil then
		return '""'
	end
	value = tostring(value)
	local escaped = value:gsub('[%z\1-\31\\"]', function(ch)
		local mapped = json_escape_map[ch]
		if mapped then
			return mapped
		end
		return string.format("\\u%04x", ch:byte())
	end)
	return '"' .. escaped .. '"'
end

local NULL_LITERAL = "null"

-- ---------------------------------------------------------------------------
-- RawMod / tag conversion
-- ---------------------------------------------------------------------------

local mod_count = 0
local unparsed_entries = {}
local unparsed_count = 0

local function add_unparsed(source_kind, source_id, line, reason)
	unparsed_count = unparsed_count + 1
	unparsed_entries[unparsed_count] = '{"source_kind":' .. jstr(source_kind)
		.. ',"source_id":' .. jstr(source_id)
		.. ',"line":' .. jstr(line)
		.. ',"reason":' .. jstr(reason) .. "}"
end

local ALLOWED_MOD_TYPES = {
	BASE = true,
	INC = true,
	MORE = true,
	OVERRIDE = true,
	FLAG = true,
	LIST = true,
	MAX = true,
	MIN = true,
}

local function tag_var(tag)
	if tag.var ~= nil then
		return tag.var
	end
	if tag.varList then
		return table.concat(tag.varList, ",")
	end
	if tag.stat ~= nil then
		return tag.stat
	end
	if tag.statList then
		return table.concat(tag.statList, ",")
	end
	return ""
end

local function encode_tag(tag, source_kind, source_id, line)
	local tag_type = tag.type
	local out = {
		tag_type = "Unsupported",
		var = "",
		limit_var = "",
		neg = tag.neg == true,
		div = norm(tag.div or 1),
		limit = norm(tag.limit or tag.globalLimit or 0),
		threshold = norm(tag.threshold or 0),
		flags = norm(tag.modFlags or tag.flags or 0),
		skill_type = norm(tag.skillType or 0),
		weapon_set = norm(tag.weaponSet or tag.set or 0),
		actor = tag.actor or "",
		effect_type = tag.effectType or "",
	}

	if tag_type == "Condition" then
		out.tag_type = "Condition"
		out.var = tag_var(tag)
	elseif tag_type == "ActorCondition" then
		out.tag_type = "ActorCondition"
		out.var = tag_var(tag)
	elseif tag_type == "SkillType" then
		if type(tag.skillTypeList) == "table" then
			local list_ids = {}
			for _, st in pairs(tag.skillTypeList) do
				if type(st) == "number" and st > 0 then
					list_ids[#list_ids + 1] = norm(st)
				end
			end
			table.sort(list_ids)
			if #list_ids > 0 then
				out.tag_type = "SkillTypeList"
				local str_ids = {}
				for i, id in ipairs(list_ids) do
					str_ids[i] = tostring(id)
				end
				out.var = table.concat(str_ids, ",")
				out.skill_type = list_ids[1]
			else
				out.tag_type = "SkillType"
			end
		else
			out.tag_type = "SkillType"
		end
	elseif tag_type == "SlotName" then
		out.tag_type = "SlotName"
		if type(tag.slotNameList) == "table" then
			out.var = table.concat(tag.slotNameList, ",")
		else
			out.var = tag.slotName or ""
		end
	elseif tag_type == "ModFlagOr" then
		out.tag_type = "ModFlagOr"
	elseif tag_type == "StatThreshold" then
		if tag.thresholdStat or tag.thresholdPercent or tag.thresholdPercentVar or tag.statList then
			out.var = tostring(tag_type or "")
			add_unparsed(source_kind, source_id, line, "unsupported_tag:StatThreshold_complex")
		else
			out.tag_type = "StatThreshold"
			out.var = tag_var(tag)
			out.neg = tag.upper == true
		end
	elseif tag_type == "PercentStat" then
		if tag.percentVar or tag.statList then
			out.var = tostring(tag_type or "")
			add_unparsed(source_kind, source_id, line, "unsupported_tag:PercentStat_complex")
		else
			out.tag_type = "PercentStat"
			out.var = tag_var(tag)
			out.threshold = norm(tag.percent or 0)
			out.neg = tag.floor == true
		end
	elseif tag_type == "PerStat" then
		out.tag_type = "PerStat"
		out.var = tag_var(tag)
	elseif tag_type == "Multiplier" then
		out.tag_type = "Multiplier"
		out.var = tag_var(tag)
		out.limit_var = tag.limitVar or ""
	elseif tag_type == "GemTag" then
		out.tag_type = "Condition"
		out.var = "GemTag:" .. string.lower(tostring(tag.gemTag or ""))
	elseif tag_type == "MultiplierThreshold" then
		if tag.thresholdVar or tag.equals then
			out.var = tostring(tag_type or "")
			add_unparsed(source_kind, source_id, line, "unsupported_tag:MultiplierThreshold_complex")
		else
			out.tag_type = "MultiplierThreshold"
			out.var = tag_var(tag)
			out.neg = tag.upper == true
		end
	elseif tag_type == "WeaponSet" then
		out.tag_type = "WeaponSet"
	elseif tag_type == "DistanceRamp" then
		out.tag_type = "DistanceRamp"
		if type(tag.ramp) == "table" then
			local pts = {}
			for _, pt in ipairs(tag.ramp) do
				if type(pt) == "table" and type(pt[1]) == "number" and type(pt[2]) == "number" then
					pts[#pts + 1] = jnum(pt[1]) .. ":" .. jnum(pt[2])
				end
			end
			out.var = table.concat(pts, ",")
		end
	elseif tag_type == "Global" then
		out.tag_type = "Global"
	elseif tag_type == "GlobalEffect" then
		out.tag_type = "GlobalEffect"
		out.var = tag.effectName or ""
	else
		out.var = tostring(tag_type or "")
		add_unparsed(source_kind, source_id, line, "unsupported_tag:" .. tostring(tag_type))
	end

	return '{"tag_type":' .. jstr(out.tag_type)
		.. ',"var":' .. jstr(out.var)
		.. ',"limit_var":' .. jstr(out.limit_var)
		.. ',"neg":' .. (out.neg and "true" or "false")
		.. ',"div":' .. jnum(out.div)
		.. ',"limit":' .. jnum(out.limit)
		.. ',"threshold":' .. jnum(out.threshold)
		.. ',"flags":' .. jnum(out.flags)
		.. ',"skill_type":' .. jnum(out.skill_type)
		.. ',"weapon_set":' .. jnum(out.weapon_set)
		.. ',"actor":' .. jstr(out.actor)
		.. ',"effect_type":' .. jstr(out.effect_type) .. "}"
end

local function gem_property_value(mod)
	if mod.type == "LIST" and (mod.name == "GemProperty" or mod.name == "SupportedGemProperty")
		and type(mod.value) == "table"
		and (mod.value.key == "level" or mod.value.key == "quality")
		and type(mod.value.value) == "number" then
		return mod.value.value
	end
end

local function raw_mod_value(mod)
	local mod_type = mod.type
	local value = mod.value

	if mod_type == "FLAG" then
		if value == true then
			return 1
		elseif value == false or value == nil then
			return 0
		end
		return norm(value)
	elseif mod_type == "LIST" then
		return 1
	end

	if value == nil then
		return 0
	end
	if type(value) == "boolean" then
		return value and 1 or 0
	end
	if type(value) == "number" then
		return norm(value)
	end
	if type(value) == "table" then
		if type(value.value) == "number" then
			return norm(value.value)
		end
		if type(value[1]) == "number" and type(value[2]) == "number" then
			return norm((value[1] + value[2]) / 2)
		end
		if type(value.min) == "number" and type(value.max) == "number" then
			return norm((value.min + value.max) / 2)
		end
	end
	return 0
end

-- override / has_override are used by skill statMap resolution where PoB stores
-- `value = nil` and expects the stat's value to be supplied from the level table.
local function encode_raw_mod(mod, source_kind, source_id, line, override, has_override, div, mult, base, name_prefix)
	div = div or 1
	mult = mult or 1
	base = base or 0
	local mod_type = mod.type or "BASE"
	local mod_name = (name_prefix or "") .. (mod.name or "")

	if (mod_name == "GemProperty" or mod_name == "SupportedGemProperty")
		and mod_type == "LIST"
		and type(mod.value) == "table"
		and (mod.value.key == "level" or mod.value.key == "quality") then
		local bonus_val = has_override and norm(override) or (type(mod.value.value) == "number" and norm(mod.value.value) or nil)
		if bonus_val ~= nil then
			local prefix = (mod_name == "SupportedGemProperty") and "Supported" or ""
			local mapped_name = prefix .. ((mod.value.key == "level") and "GemLevelBonus" or "GemQualityBonus")
			local tags = {}
			for _, tag in ipairs(mod) do
				if type(tag) == "table" then
					tags[#tags + 1] = encode_tag(tag, source_kind, source_id, line)
				end
			end
			local kw_list = mod.value.keywordList or (mod.value.keyword and { mod.value.keyword } or {})
			for _, kw in ipairs(kw_list) do
				if type(kw) == "string" and kw ~= "" then
					tags[#tags + 1] = encode_tag({ type = "Condition", var = "GemTag:" .. string.lower(kw) }, source_kind, source_id, line)
				end
			end
			mod_count = mod_count + 1
			return '{"name":' .. jstr(mapped_name)
				.. ',"mod_type":"BASE"'
				.. ',"value":' .. jnum(bonus_val * mult / div + base)
				.. ',"flags":' .. jnum(norm(mod.flags or 0))
				.. ',"keyword_flags":' .. jnum(norm(mod.keywordFlags or 0))
				.. ',"tags":[' .. table.concat(tags, ",") .. "]}"
		end
	end

	if not ALLOWED_MOD_TYPES[mod_type] then
		add_unparsed(source_kind, source_id, line, "unsupported_mod_type:" .. tostring(mod_type))
		mod_type = "BASE"
	end

	local value
	if has_override then
		value = norm(override)
	else
		value = raw_mod_value(mod)
	end
	if mod_type ~= "FLAG" and mod_type ~= "LIST" then
		value = value * mult / div + base
	end

	local tags = {}
	for _, tag in ipairs(mod) do
		if type(tag) == "table" then
			tags[#tags + 1] = encode_tag(tag, source_kind, source_id, line)
		end
	end

	mod_count = mod_count + 1
	return '{"name":' .. jstr(mod_name)
		.. ',"mod_type":' .. jstr(mod_type)
		.. ',"value":' .. jnum(value)
		.. ',"flags":' .. jnum(norm(mod.flags or 0))
		.. ',"keyword_flags":' .. jnum(norm(mod.keywordFlags or 0))
		.. ',"tags":[' .. table.concat(tags, ",") .. "]}"
end

local function encode_literal_mod(name, mod_type, value, source_kind, source_id, line)
	if not ALLOWED_MOD_TYPES[mod_type] then
		add_unparsed(source_kind, source_id, line, "unsupported_mod_type:" .. tostring(mod_type))
		mod_type = "BASE"
	end
	mod_count = mod_count + 1
	return '{"name":' .. jstr(name or "")
		.. ',"mod_type":' .. jstr(mod_type)
		.. ',"value":' .. jnum(norm(value or 0))
		.. ',"flags":0,"keyword_flags":0,"tags":[]}'
end

-- PoB stores nested modifiers inside LIST values (for example
-- `EnemyModifier` carries a full inner mod table). The IR has no nested
-- payload, so flatten the inner mod under a namespaced stat name
-- (`EnemyModifier:<name>`); the calculator can then consume it like any other
-- dense stat.
local function encode_mod_entries(mod, source_kind, source_id, line)
	local entries = { encode_raw_mod(mod, source_kind, source_id, line) }
	if mod.type == "LIST" and mod.name == "EnemyModifier"
		and type(mod.value) == "table" and type(mod.value.mod) == "table" then
		local inner = mod.value.mod
		-- The inner mod lives on the enemy's ModDB, so its `Condition` tags
		-- refer to enemy conditions ("Marked", "Poisoned", ...). Re-scope them
		-- as `ActorCondition` with actor "enemy" before flattening, and keep
		-- the outer tags (which gate adding the modifier at all).
		local flat = {}
		for key, value in pairs(inner) do
			flat[key] = value
		end
		for index = 1, #inner do
			flat[index] = nil
		end
		local out_index = 0
		for _, tag in ipairs(inner) do
			out_index = out_index + 1
			if type(tag) == "table" and tag.type == "Condition" then
				flat[out_index] = { type = "ActorCondition", actor = "enemy", var = tag.var, neg = tag.neg, varList = tag.varList }
			else
				flat[out_index] = tag
			end
		end
		for _, tag in ipairs(mod) do
			if type(tag) == "table" then
				out_index = out_index + 1
				flat[out_index] = tag
			end
		end
		entries[#entries + 1] = encode_raw_mod(flat, source_kind, source_id, line, nil, false, 1, 1, 0, "EnemyModifier:")
	end
	return entries
end

-- ---------------------------------------------------------------------------
-- Stat-line parser (delegates to PoB's ModParser, including multi-line combine)
-- ---------------------------------------------------------------------------

local function trim(value)
	return (value:gsub("^%s+", ""):gsub("%s+$", ""))
end

local function split_lines(text)
	local lines = {}
	if type(text) ~= "string" then
		return lines
	end
	for line in text:gmatch("[^\n]+") do
		line = trim(line)
		if line ~= "" then
			lines[#lines + 1] = line
		end
	end
	return lines
end

-- Raw unique/affix text uses "(min-max)" rolls. PoB's Item class resolves those
-- with itemLib.applyRange() before handing the line to ModParser; do the same
-- so ranges become concrete average values.
local RANGE_PATTERN = "%(%s*%-?%d+%.?%d*%-%-?%d+%.?%d*%s*%)"

local function resolve_ranges(line)
	if line:find(RANGE_PATTERN) then
		local ok, resolved = pcall(itemLib.applyRange, line, 0.5)
		if ok and type(resolved) == "string" and resolved ~= "" then
			return resolved
		end
	end
	return line
end


-- ---------------------------------------------------------------------------
-- Mod text templates: canonical PoB2 line with `{}` value placeholders,
-- harvested from the pre-resolution raw line and verified by round-trip
-- parsing at both range ends (render -> parseMod must reproduce the exact
-- mods PoB's applyRange instantiation yields).
-- ---------------------------------------------------------------------------

local mod_template_entries = {}
local mod_template_seen = {}

local function decimals_of(literal)
	local frac = tostring(literal):match("%.(%d+)")
	return frac and #frac or 0
end

local function deep_equal(a, b)
	if type(a) ~= type(b) then
		return false
	end
	if type(a) == "number" then
		return math.abs(a - b) < 1e-9
	end
	if type(a) ~= "table" then
		return a == b
	end
	for k, v in pairs(a) do
		if not deep_equal(v, b[k]) then
			return false
		end
	end
	for k in pairs(b) do
		if a[k] == nil then
			return false
		end
	end
	return true
end

local function mod_list_equal(a_list, b_list)
	if #a_list ~= #b_list then
		return false
	end
	for i = 1, #a_list do
		local a, b = a_list[i], b_list[i]
		if a.name ~= b.name or (a.type or "BASE") ~= (b.type or "BASE") then
			return false
		end
		if (a.flags or 0) ~= (b.flags or 0) or (a.keywordFlags or 0) ~= (b.keywordFlags or 0) then
			return false
		end
		if not deep_equal(a.value, b.value) then
			return false
		end
		local atags, btags = {}, {}
		for k, v in pairs(a) do
			if type(k) == "number" then
				atags[#atags + 1] = v
			end
		end
		for k, v in pairs(b) do
			if type(k) == "number" then
				btags[#btags + 1] = v
			end
		end
		if #atags ~= #btags then
			return false
		end
		for j = 1, #atags do
			if not deep_equal(atags[j], btags[j]) then
				return false
			end
		end
	end
	return true
end

local RANGE_CAPTURE_PATTERN = "%(%s*(-?%d+%.?%d*)%s*%-(%-?%d+%.?%d*)%s*%)"

local function find_ranges(text)
	local ranges = {}
	local pos = 1
	while pos <= #text do
		local init, fin, lo, hi = text:find(RANGE_CAPTURE_PATTERN, pos)
		if not init then
			break
		end
		ranges[#ranges + 1] = { init = init, fin = fin, lo = lo, hi = hi }
		pos = fin + 1
	end
	return ranges
end

local function find_numbers(text)
	local nums = {}
	local pos = 1
	while pos <= #text do
		local init, fin = text:find("%-?%d+%.?%d*", pos)
		if not init then
			break
		end
		local literal = text:sub(init, fin)
		nums[#nums + 1] = { init = init, fin = fin, lo = literal, hi = literal }
		pos = fin + 1
	end
	return nums
end

local function build_template_text(text, spans)
	local parts = {}
	local pos = 1
	for _, span in ipairs(spans) do
		parts[#parts + 1] = text:sub(pos, span.init - 1)
		parts[#parts + 1] = "{}"
		pos = span.fin + 1
	end
	parts[#parts + 1] = text:sub(pos)
	return table.concat(parts)
end

local function render_template(text, values)
	local parts = {}
	local pos = 1
	for i, value in ipairs(values) do
		local init = text:find("{}", pos, true)
		if not init then
			return nil
		end
		parts[#parts + 1] = text:sub(pos, init - 1)
		parts[#parts + 1] = tostring(value)
		pos = init + 2
	end
	parts[#parts + 1] = text:sub(pos)
	return table.concat(parts)
end

local function apply_range_at(line, t)
	local ok, resolved = pcall(itemLib.applyRange, line, t)
	if ok and type(resolved) == "string" and resolved ~= "" then
		return resolved
	end
	return line
end

local function harvest_mod_template(raw_line_in, list, encoded_mods, source_kind, is_prefix, sort_order)
	-- Strip PoB annotations ({variant:...}, {effect:...}, ...) from the
	-- canonical text: they constrain rolling, not parsed mods, and the
	-- exporter must emit plain item text. Round-trip verification below
	-- (against the stripped line) proves parse-equivalence.
	local raw_line = raw_line_in:gsub("%b{}", "")
	if raw_line:find("{", 1, true) then
		return
	end
	local numeric_mods = {}
	for _, mod in ipairs(list) do
		if (mod.type ~= "FLAG" and mod.type ~= "LIST") or gem_property_value(mod) ~= nil then
			numeric_mods[#numeric_mods + 1] = mod
		end
	end
	-- Zero-numeric lines (FLAG/LIST-only) with no digits render verbatim:
	-- there is no per-tier value to substitute, and parse round-trip below
	-- proves the text reproduces exactly these mods.
	if #numeric_mods == 0 and not raw_line:find("%d") then
		local la, ea = modLib.parseMod(raw_line)
		if not la or ea or not mod_list_equal(la, list) then
			return
		end
		local key = raw_line .. "\0" .. table.concat(encoded_mods, ";")
		if mod_template_seen[key] then
			return
		end
		mod_template_seen[key] = true
		mod_template_entries[#mod_template_entries + 1] = {
			text = raw_line,
			values = {},
			mods = encoded_mods,
			is_prefix = is_prefix == true,
			sort_order = sort_order or 0,
			source_kind = source_kind,
		}
		return
	end
	local ranges = find_ranges(raw_line)
	local placeholders, text = nil, nil
	if #ranges > 0 and #ranges == #numeric_mods then
		placeholders = ranges
		text = build_template_text(raw_line, ranges)
	elseif #ranges == 0 and #numeric_mods > 0 then
		local nums = find_numbers(raw_line)
		if #nums == #numeric_mods then
			placeholders = nums
			text = build_template_text(raw_line, nums)
		end
	end
	if not placeholders then
		return
	end
	local values = {}
	for i, ph in ipairs(placeholders) do
		local lo, hi = tonumber(ph.lo), tonumber(ph.hi)
		if not lo or not hi or lo < 0 or hi < 0 then
			return
		end
		values[i] = {
			decimals = math.max(decimals_of(ph.lo), decimals_of(ph.hi)),
			negate = (gem_property_value(numeric_mods[i]) or raw_mod_value(numeric_mods[i])) < 0,
		}
	end
	-- Round-trip verify at both range ends against PoB's own instantiation.
	for _, t in ipairs({ 0, 1 }) do
		local applied = apply_range_at(raw_line, t)
		local literals = {}
		for i, ph in ipairs(placeholders) do
			literals[i] = (t == 0) and ph.lo or ph.hi
		end
		local rendered = render_template(text, literals)
		if not rendered then
			return
		end
		local la, ea = modLib.parseMod(applied)
		local lb, eb = modLib.parseMod(rendered)
		if not la or not lb or ea or eb or not mod_list_equal(la, lb) then
			return
		end
		local index = 0
		for _, mod in ipairs(lb) do
			local gem_value = gem_property_value(mod)
			if (mod.type ~= "FLAG" and mod.type ~= "LIST") or gem_value ~= nil then
				index = index + 1
				local value = tonumber(literals[index])
				if not value or math.abs((gem_value or raw_mod_value(mod)) - (values[index].negate and -value or value)) > 1e-9 then
					return
				end
			end
		end
	end
	local key = text .. "\0" .. table.concat(encoded_mods, ";")
	if mod_template_seen[key] then
		return
	end
	mod_template_seen[key] = true
	mod_template_entries[#mod_template_entries + 1] = {
		text = text,
		values = values,
		mods = encoded_mods,
		is_prefix = is_prefix == true,
		sort_order = sort_order or 0,
		source_kind = source_kind,
	}
end

local function parse_stat_lines(lines, source_kind, source_id, allow_combine, template_is_prefix, template_sort_order)
	local mods = {}
	local canonical_lines = {}
	local i = 1
	while i <= #lines do
		local raw_line = lines[i]
		local line = resolve_ranges(raw_line)
		local list, extra = modLib.parseMod(line)
		local consumed = 1

		if (not list or #list == 0 or extra) and allow_combine then
			local max_end = math.min(#lines, i + 2)
			for end_i = i + 1, max_end do
				local combined = line
				for ci = i + 1, end_i do
					combined = combined .. " " .. resolve_ranges(lines[ci])
				end
				local combined_list, combined_extra = modLib.parseMod(combined, true)
				if combined_list and #combined_list > 0 and not combined_extra then
					list = combined_list
					extra = nil
					consumed = end_i - i + 1
					break
				end
			end
		end

		if list and #list > 0 and not extra then
			local diagnostics_before = unparsed_count
			local encoded = {}
			for _, mod in ipairs(list) do
				for _, encoded_mod in ipairs(encode_mod_entries(mod, source_kind, source_id, raw_line)) do
					mods[#mods + 1] = encoded_mod
					encoded[#encoded + 1] = encoded_mod
				end
			end
			if consumed == 1 then
				harvest_mod_template(raw_line, list, encoded, source_kind, template_is_prefix, template_sort_order)
			end
			if source_kind == "affix" and diagnostics_before == unparsed_count then
				local canonical = line:gsub("%b{}", "")
				local reparsed, remainder = modLib.parseMod(canonical)
				if reparsed and not remainder and mod_list_equal(list, reparsed) then
					canonical_lines[#canonical_lines + 1] = "[" .. jstr(canonical) .. "," .. jnum(#list) .. "]"
				else
					add_unparsed(source_kind, source_id, raw_line, "canonical_round_trip_failed")
				end
			end
		elseif list and #list > 0 and extra then
			add_unparsed(source_kind, source_id, raw_line, "partial_parse")
		else
			add_unparsed(source_kind, source_id, raw_line, "parse_failed")
		end
		i = i + consumed
	end
	return mods, canonical_lines
end

local function mods_array(mods)
	return "[" .. table.concat(mods, ",") .. "]"
end

-- ---------------------------------------------------------------------------
-- Skills: resolve statMap / constantStats / baseMods into RawMods
-- ---------------------------------------------------------------------------

local function stat_value_arrays(container)
	local values = {}
	local stats = container.stats or {}
	local levels = container.levels or {}
	for index, name in ipairs(stats) do
		if type(name) == "string" then
			local arr = {}
			for level_index = 1, #levels do
				local level = levels[level_index]
				if type(level) == "table" then
					arr[level_index] = level[index]
				end
			end
			values[name] = arr
		end
	end
	return values
end

local function constant_stat_map(container)
	local map = {}
	for _, pair in ipairs(container.constantStats or {}) do
		if type(pair) == "table" and type(pair[1]) == "string" then
			map[pair[1]] = pair[2]
		end
	end
	return map
end

local function add_mod_entry(mods, entry, stat_name, val, has_val, source_kind, source_id, div, mult, base)
	if type(entry) ~= "table" then
		return
	end
	if entry.name then
		local eff_div = entry.div or div or 1
		local eff_mult = entry.mult or mult or 1
		local eff_base = entry.base or base or 0
		local override
		local has_override = false
		if entry.value == nil and has_val then
			override = val
			has_override = true
		end
		mods[#mods + 1] = encode_raw_mod(entry, source_kind, source_id, stat_name, override, has_override, eff_div, eff_mult, eff_base)
	else
		local sub_div = entry.div or div
		local sub_mult = entry.mult or mult
		local sub_base = entry.base or base
		local sub_val = entry.value ~= nil and entry.value or val
		local sub_has = entry.value ~= nil or has_val
		for _, nested in ipairs(entry) do
			add_mod_entry(mods, nested, stat_name, sub_val, sub_has, source_kind, source_id, sub_div, sub_mult, sub_base)
		end
	end
end

local function emit_stat_from_map(mods, map, stat_name, val, has_val, source_kind, source_id, skip_base)
	local m_val = map.value ~= nil and map.value or val
	local m_has = map.value ~= nil or has_val
	local m_base = skip_base and 0 or map.base
	for _, entry in ipairs(map) do
		add_mod_entry(mods, entry, stat_name, m_val, m_has, source_kind, source_id, map.div, map.mult, m_base)
	end
end

local function sorted_map_keys(map)
	local keys = {}
	for key in pairs(map or {}) do
		if type(key) == "string" then
			keys[#keys + 1] = key
		end
	end
	table.sort(keys)
	return keys
end

local function collect_container_mods(container, source_kind, source_id, exclude_stats)
	local mods = {}
	local values = stat_value_arrays(container)
	local constants = constant_stat_map(container)
	local seen = {}

	local function process_stat(stat_name)
		if type(stat_name) ~= "string" or seen[stat_name] or (exclude_stats and exclude_stats[stat_name]) then
			return
		end
		seen[stat_name] = true

		local has_val = constants[stat_name] ~= nil or (values[stat_name] and values[stat_name][1] ~= nil)
		local val = constants[stat_name] ~= nil and constants[stat_name] or (values[stat_name] and values[stat_name][1] or nil)
		if not has_val then
			return
		end

		local map = container.statMap and container.statMap[stat_name]
		if map then
			emit_stat_from_map(mods, map, stat_name, val, true, source_kind, source_id, false)
		elseif constants[stat_name] ~= nil then
			mods[#mods + 1] = encode_literal_mod(stat_name, "BASE", constants[stat_name], source_kind, source_id, stat_name)
		end
	end

	for _, stat_name in ipairs(container.stats or {}) do
		process_stat(stat_name)
	end
	for _, stat_name in ipairs(sorted_map_keys(constants)) do
		process_stat(stat_name)
	end

	for _, key in ipairs({ "baseMods", "qualityMods", "levelMods" }) do
		local list = container[key]
		if type(list) == "table" then
			for _, entry in ipairs(list) do
				if type(entry) == "table" then
					if entry.name then
						mods[#mods + 1] = encode_raw_mod(entry, source_kind, source_id, key)
					else
						for _, nested in ipairs(entry) do
							if type(nested) == "table" and nested.name then
								mods[#mods + 1] = encode_raw_mod(nested, source_kind, source_id, key)
							end
						end
					end
				end
			end
		end
	end

	return mods
end

-- ---------------------------------------------------------------------------
-- Gather root tables
-- ---------------------------------------------------------------------------

local tree_version = latestTreeVersion
local tree = tree_version and main.tree[tree_version]
if not tree then
	for version, candidate in pairs(main.tree) do
		tree_version = version
		tree = candidate
		break
	end
end
if not tree then
	fail("no passive tree loaded")
end

local gem_by_effect_id = {}
local gem_ids = {}
for gem_id in pairs(data.gems or {}) do
	if type(gem_id) == "string" then
		gem_ids[#gem_ids + 1] = gem_id
	end
end
table.sort(gem_ids)
for _, gem_id in ipairs(gem_ids) do
	local gem = data.gems[gem_id]
	if gem.grantedEffectId then
		gem_by_effect_id[gem.grantedEffectId] = gem_by_effect_id[gem.grantedEffectId] or gem
	end
	for i = 1, 3 do
		local additional = gem["additionalGrantedEffectId" .. i]
		if additional then
			gem_by_effect_id[additional] = gem_by_effect_id[additional] or gem
		end
	end
end

local base_type_by_name = {}
for _, base in pairs(data.itemBases or {}) do
	if base.name and not base_type_by_name[base.name] then
		base_type_by_name[base.name] = base.type or ""
	end
end

local class_start_by_name = {}
local ascendancy_start_by_name = {}
for node_id, node in pairs(tree.nodes or {}) do
	if node.classesStart then
		for _, class_name in ipairs(node.classesStart) do
			class_start_by_name[class_name] = node_id
		end
	end
	if node.isAscendancyStart and node.ascendancyName then
		ascendancy_start_by_name[node.ascendancyName] = node_id
	end
	if node.isSwitchable and node.options then
		for asc_name in pairs(node.options) do
			ascendancy_start_by_name[asc_name] = ascendancy_start_by_name[asc_name] or node_id
		end
	end
end

-- ---------------------------------------------------------------------------
-- Output buffer
-- ---------------------------------------------------------------------------

local out = {}
local out_n = 0
local function emit(chunk)
	out_n = out_n + 1
	out[out_n] = chunk
end

local counts = {
	classes = 0,
	nodes = 0,
	skills = 0,
	bases = 0,
	uniques = 0,
	affixes = 0,
	runes = 0,
}

-- ---------------------------------------------------------------------------
-- Classes
-- ---------------------------------------------------------------------------

local function node_type_for(node)
	if node.classesStart then
		return "ClassStart"
	elseif node.isAscendancyStart then
		return "AscendancyStart"
	elseif node.isJewelSocket then
		return "JewelSocket"
	elseif node.isMastery or node.m then
		return "Mastery"
	elseif node.isKeystone or node.ks then
		return "Keystone"
	elseif node.isNotable or node["not"] then
		if node.ascendancyName then
			return "Ascendancy"
		end
		return "Notable"
	elseif node.ascendancyName then
		return "Ascendancy"
	end
	return "Small"
end

-- PoB's PassiveTree:ProcessNode derives node.x/node.y from the owning group and
-- orbit angle. Prefer those processed coordinates; fall back to the raw group
-- orbit formula so the extractor also works against unprocessed tree data.
local function node_position(node)
	if type(node.x) == "number" and type(node.y) == "number" then
		return node.x, node.y
	end
	local group = node.group
	if type(group) == "number" then
		group = tree.groups and tree.groups[group] or nil
	end
	if type(group) ~= "table" or type(group.x) ~= "number" or type(group.y) ~= "number" then
		return 0, 0
	end
	local constants = tree.constants or {}
	local orbit = node.o or node.orbit or 0
	local orbit_index = node.oidx or node.orbitIndex or 0
	local angles = constants.orbitAnglesByOrbit and constants.orbitAnglesByOrbit[orbit + 1]
	local radii = constants.orbitRadii or {}
	local angle = angles and angles[orbit_index + 1] or 0
	local radius = radii[orbit + 1] or 0
	return group.x + math.sin(angle) * radius, group.y - math.cos(angle) * radius
end

local class_entries = {}
for _, class in pairs(tree.classes or {}) do
	class_entries[#class_entries + 1] = class
end
table.sort(class_entries, function(a, b)
	return (a.integerId or 0) < (b.integerId or 0)
end)

emit('{"pob_version":' .. jstr(tree_version or "0_5") .. ',"classes":[')
for ci, class in ipairs(class_entries) do
	if ci > 1 then
		emit(",")
	end
	local asc_parts = {}
	for ai, ascendancy in ipairs(class.ascendancies or {}) do
		local asc_name = ascendancy.name or ascendancy.id or ""
		local asc_start = ascendancy_start_by_name[ascendancy.id or asc_name]
			or ascendancy_start_by_name[asc_name] or 0
		asc_parts[#asc_parts + 1] = '{"ascend_id":' .. jnum(ai)
			.. ',"name":' .. jstr(asc_name)
			.. ',"start_node_id":' .. jnum(asc_start) .. "}"
	end
	local start_node = class_start_by_name[class.name] or 0
	emit('{"class_id":' .. jnum(class.integerId or 0)
		.. ',"name":' .. jstr(class.name or "")
		.. ',"base_str":' .. jnum(class.base_str or 0)
		.. ',"base_dex":' .. jnum(class.base_dex or 0)
		.. ',"base_int":' .. jnum(class.base_int or 0)
		.. ',"start_node_id":' .. jnum(start_node)
		.. ',"ascendancies":[' .. table.concat(asc_parts, ",") .. "]}")
	counts.classes = counts.classes + 1
end
emit("],\"nodes\":[")

-- ---------------------------------------------------------------------------
-- Passive nodes
-- ---------------------------------------------------------------------------

local included_nodes = {}
local node_ids = {}
for node_id, node in pairs(tree.nodes or {}) do
	if type(node_id) == "number" and not node.isOnlyImage then
		included_nodes[node_id] = true
		node_ids[#node_ids + 1] = node_id
	end
end
table.sort(node_ids)

-- Symmetric adjacency: a connection from either side makes the pair adjacent.
local adjacency = {}
for _, node_id in ipairs(node_ids) do
	adjacency[node_id] = {}
end
for _, node_id in ipairs(node_ids) do
	local node = tree.nodes[node_id]
	for _, connection in ipairs(node.connections or {}) do
		local other_id = connection.id
		if other_id and other_id ~= node_id and included_nodes[other_id] then
			adjacency[node_id][other_id] = true
			adjacency[other_id][node_id] = true
		end
	end
end

local granted_skills = {}
local granted_seen = {}
for ni, node_id in ipairs(node_ids) do
	if ni > 1 then
		emit(",")
	end
	local node = tree.nodes[node_id]
	-- Items and ascendancy nodes grant skills through `ExtraSkill` LIST mods.
	-- The generic mod encoding keeps only the numeric value, so record the
	-- payload (skill id + level) separately for the calculator.
	for _, mod in ipairs(node.modList or {}) do
		if mod.name == "ExtraSkill" and mod.type == "LIST" and type(mod.value) == "table"
			and type(mod.value.skillId) == "string" then
			local level = tonumber(mod.value.level) or 1
			local key = node_id .. "\0" .. mod.value.skillId .. "\0" .. level
			if not granted_seen[key] then
				granted_seen[key] = true
				granted_skills[#granted_skills + 1] = {
					node_id = node_id,
					skill_id = mod.value.skillId,
					level = level,
				}
			end
		end
	end
	local neighbors = {}
	for other_id in pairs(adjacency[node_id]) do
		neighbors[#neighbors + 1] = other_id
	end
	table.sort(neighbors)

	local neighbor_parts = {}
	for i, other_id in ipairs(neighbors) do
		neighbor_parts[i] = jnum(other_id)
	end

	-- Use PoB2's already-processed `node.modList` (which handles unbounded
	-- multi-line combining and drops `extra` partial parses identically to PoB2).
	local mods = {}
	for _, mod in ipairs(node.modList or {}) do
		for _, entry in ipairs(encode_mod_entries(mod, "node", tostring(node_id), node.name or "")) do
			mods[#mods + 1] = entry
		end
	end
	local switch_parts = {}
	if node.isSwitchable and type(node.options) == "table" then
		local opt_names = {}
		for opt_name, _ in pairs(node.options) do
			if type(opt_name) == "string" then
				opt_names[#opt_names + 1] = opt_name
			end
		end
		table.sort(opt_names)
		for _, opt_name in ipairs(opt_names) do
			local sw = node.options[opt_name]
			if type(sw) == "table" and type(sw.modList) == "table" then
				local sw_mods = {}
				for _, mod in ipairs(sw.modList) do
					for _, entry in ipairs(encode_mod_entries(mod, "node", tostring(node_id) .. ":" .. opt_name, sw.name or node.name or "")) do
						sw_mods[#sw_mods + 1] = entry
					end
				end
				switch_parts[#switch_parts + 1] = '{"name":' .. jstr(opt_name) .. ',"mods":' .. mods_array(sw_mods) .. "}"
			end
		end
	end
	local node_type = node_type_for(node)
	local node_x, node_y = node_position(node)

	emit('{"id":' .. jnum(node_id)
		.. ',"name":' .. jstr(node.name or node.dn or "")
		.. ',"node_type":' .. jstr(node_type)
		.. ',"ascendancy_name":' .. (node.ascendancyName and jstr(node.ascendancyName) or NULL_LITERAL)
		.. ',"is_attribute_node":' .. (node.isAttribute and "true" or "false")
		.. ',"x":' .. jnum(node_x)
		.. ',"y":' .. jnum(node_y)
		.. ',"neighbors":[' .. table.concat(neighbor_parts, ",") .. "]"
		.. ',"switch_options":[' .. table.concat(switch_parts, ",") .. "]"
		.. ',"mods":' .. mods_array(mods) .. "}")
	counts.nodes = counts.nodes + 1
end
table.sort(granted_skills, function(a, b)
	if a.node_id ~= b.node_id then
		return a.node_id < b.node_id
	end
	if a.skill_id ~= b.skill_id then
		return a.skill_id < b.skill_id
	end
	return a.level < b.level
end)
emit("],\"granted_skills\":[")
for gi, granted in ipairs(granted_skills) do
	if gi > 1 then
		emit(",")
	end
	emit('{"node_id":' .. jnum(granted.node_id)
		.. ',"skill_id":' .. jstr(granted.skill_id)
		.. ',"level":' .. jnum(granted.level) .. "}")
end
emit("],\"skills\":[")

-- ---------------------------------------------------------------------------
-- Skills / gems
-- ---------------------------------------------------------------------------

local skill_ids = {}
for skill_id, skill in pairs(data.skills or {}) do
	if type(skill_id) == "string" and type(skill) == "table" then
		skill_ids[#skill_ids + 1] = skill_id
	end
end
table.sort(skill_ids)

local function sorted_keys(map)
	local keys = {}
	for key in pairs(map or {}) do
		if type(key) == "string" then
			keys[#keys + 1] = key
		end
	end
	table.sort(keys)
	return keys
end

local function find_damage_stat(stats, which, damage_type)
	local base_pattern = which .. "_base_" .. damage_type .. "_damage$"
	local plain_pattern = which .. "_" .. damage_type .. "_damage$"
	for index, name in ipairs(stats or {}) do
		if name:match(base_pattern) or name:match(plain_pattern) then
			return index
		end
	end
	return nil
end

local function read_level_stat(level, index)
	if not index or type(level) ~= "table" then
		return 0
	end
	return norm(level[index] or 0)
end

for si, skill_id in ipairs(skill_ids) do
	if si > 1 then
		emit(",")
	end
	local skill = data.skills[skill_id]
	local gem = gem_by_effect_id[skill_id]
	local gem_tags = gem and gem.tags or nil
	local tag_list = sorted_keys(gem_tags)

	local skill_types = {}
	if skill.skillTypes then
		for skill_type in pairs(skill.skillTypes) do
			if type(skill_type) == "number" then
				skill_types[#skill_types + 1] = skill_type
			end
		end
	end
	table.sort(skill_types)
	local skill_type_parts = {}
	for i, value in ipairs(skill_types) do
		skill_type_parts[i] = jnum(value)
	end

	local function encode_type_expr(list)
		local parts = {}
		if type(list) == "table" then
			for _, value in ipairs(list) do
				if type(value) == "number" then
					parts[#parts + 1] = jnum(value)
				end
			end
		end
		return parts
	end
	local require_type_parts = encode_type_expr(skill.requireSkillTypes)
	local exclude_type_parts = encode_type_expr(skill.excludeSkillTypes)

	local gem_family_parts = {}
	local gem_family_seen = {}
	local function add_family(v)
		if type(v) == "string" and v ~= "" and not gem_family_seen[v] then
			gem_family_seen[v] = true
			gem_family_parts[#gem_family_parts + 1] = jstr(v)
		elseif type(v) == "table" then
			for _, item in ipairs(v) do
				if type(item) == "string" and item ~= "" and not gem_family_seen[item] then
					gem_family_seen[item] = true
					gem_family_parts[#gem_family_parts + 1] = jstr(item)
				end
			end
		end
	end
	add_family(skill.gemFamily)
	if gem then
		add_family(gem.gemFamily)
	end

	local weapon_types = sorted_keys(skill.weaponTypes)
	if #weapon_types == 0 and gem and gem.weaponRequirements then
		for piece in gem.weaponRequirements:gmatch("[^,]+") do
			piece = trim(piece)
			if piece ~= "" then
				weapon_types[#weapon_types + 1] = piece
			end
		end
	end
	local weapon_parts = {}
	for i, value in ipairs(weapon_types) do
		weapon_parts[i] = jstr(value)
	end

	local tag_parts = {}
	for i, value in ipairs(tag_list) do
		tag_parts[i] = jstr(value)
	end

	local is_support = skill.support == true
		or (gem_tags and gem_tags.support == true)
		or (gem and gem.gemType == "Support") or false
	local is_lineage = skill.isLineage == true or (gem_tags and gem_tags.lineage == true) or false
	local support_tier = (is_support and gem and tonumber(gem.Tier)) or 0

	local skill_levels = skill.levels or {}
	local stat_set_keys = {}
	for key in pairs(skill.statSets or {}) do
		stat_set_keys[#stat_set_keys + 1] = key
	end
	table.sort(stat_set_keys)

	local stat_set_parts = {}
	for _, set_key in ipairs(stat_set_keys) do
		local stat_set = skill.statSets[set_key]
		local ss_levels = stat_set.levels or {}
		local first_level = skill_levels[1] or {}
		local first_cost = first_level.cost or {}
		local ss_stats = stat_set.stats or {}

		local function has_skill_data_flag(set, stat_name, key)
			local entries = set.statMap and set.statMap[stat_name]
			if type(entries) ~= "table" then
				return false
			end
			for _, entry in ipairs(entries) do
				if type(entry) == "table"
					and entry.name == "SkillData"
					and type(entry.value) == "table"
					and entry.value.key == key
					and entry.value.value == true then
					return true
				end
			end
			return false
		end

		local function has_stat(set, name)
			for _, entry in ipairs(set.stats or {}) do
				if entry == name then
					return true
				end
			end
			if type(set.constantStats) == "table" then
				for _, pair in ipairs(set.constantStats) do
					if type(pair) == "table" and pair[1] == name then
						return true
					end
				end
			end
			return false
		end

		local flat_indices = {
			phys_min = find_damage_stat(ss_stats, "minimum", "physical"),
			phys_max = find_damage_stat(ss_stats, "maximum", "physical"),
			chaos_min = find_damage_stat(ss_stats, "minimum", "chaos"),
			chaos_max = find_damage_stat(ss_stats, "maximum", "chaos"),
			fire_min = find_damage_stat(ss_stats, "minimum", "fire"),
			fire_max = find_damage_stat(ss_stats, "maximum", "fire"),
			cold_min = find_damage_stat(ss_stats, "minimum", "cold"),
			cold_max = find_damage_stat(ss_stats, "maximum", "cold"),
			lightning_min = find_damage_stat(ss_stats, "minimum", "lightning"),
			lightning_max = find_damage_stat(ss_stats, "maximum", "lightning"),
		}

		local level_count = #skill_levels
		if level_count == 0 then
			level_count = #ss_levels
		end

		local per_level_stat_set = {}
		if level_count > 0 then
			for _, stat_name in ipairs(ss_stats) do
				if type(stat_name) == "string" then
					per_level_stat_set[stat_name] = true
				end
			end
		end

		local function read_inst_damage(inst_stats, idx)
			if not idx then
				return 0
			end
			local sname = ss_stats[idx]
			if not sname then
				return 0
			end
			return norm(inst_stats[sname] or 0)
		end

		local level_parts = {}
		local level_inst_stats = {}
		for level_index = 1, level_count do
			local level = skill_levels[level_index] or {}
			local cost = level.cost or {}
			local ok_stats, inst_stats = pcall(calcLib.buildSkillInstanceStats, { level = level_index, quality = 0 }, skill, stat_set, false)
			if not ok_stats or type(inst_stats) ~= "table" then
				inst_stats = {}
			end
			level_inst_stats[level_index] = inst_stats

			local level_mods = {}
			local seen_lvl_stat = {}
			for _, stat_name in ipairs(ss_stats) do
				if type(stat_name) == "string" and not seen_lvl_stat[stat_name] then
					seen_lvl_stat[stat_name] = true
					local stat_val = inst_stats[stat_name]
					if stat_val ~= nil then
						local map = stat_set.statMap and stat_set.statMap[stat_name]
						if map then
							emit_stat_from_map(level_mods, map, stat_name, stat_val, true, "skill_level", skill_id .. ":" .. tostring(level_index), false)
						else
							level_mods[#level_mods + 1] = encode_literal_mod(stat_name, "BASE", stat_val, "skill_level", skill_id .. ":" .. tostring(level_index), stat_name)
						end
					end
				end
			end

			level_parts[#level_parts + 1] = '{"level":' .. jnum(level_index)
				.. ',"req_level":' .. jnum(level.levelRequirement or 0)
				.. ',"damage_multiplier":' .. jnum(level.baseMultiplier or 0)
				.. ',"mana_cost":' .. jnum(cost.Mana or 0)
				.. ',"spirit_cost":' .. jnum(level.spiritReservationFlat or 0)
				.. ',"reservation_multiplier":' .. jnum(level.reservationMultiplier or 0)
				.. ',"crit_chance":' .. jnum(level.critChance or 0)
				.. ',"mana_multiplier":' .. jnum(level.manaMultiplier or 0)
				.. ',"flat_phys_min":' .. jnum(read_inst_damage(inst_stats, flat_indices.phys_min))
				.. ',"flat_phys_max":' .. jnum(read_inst_damage(inst_stats, flat_indices.phys_max))
				.. ',"flat_chaos_min":' .. jnum(read_inst_damage(inst_stats, flat_indices.chaos_min))
				.. ',"flat_chaos_max":' .. jnum(read_inst_damage(inst_stats, flat_indices.chaos_max))
				.. ',"flat_fire_min":' .. jnum(read_inst_damage(inst_stats, flat_indices.fire_min))
				.. ',"flat_fire_max":' .. jnum(read_inst_damage(inst_stats, flat_indices.fire_max))
				.. ',"flat_cold_min":' .. jnum(read_inst_damage(inst_stats, flat_indices.cold_min))
				.. ',"flat_cold_max":' .. jnum(read_inst_damage(inst_stats, flat_indices.cold_max))
				.. ',"flat_lightning_min":' .. jnum(read_inst_damage(inst_stats, flat_indices.lightning_min))
				.. ',"flat_lightning_max":' .. jnum(read_inst_damage(inst_stats, flat_indices.lightning_max))
				.. ',"mods":' .. mods_array(level_mods) .. "}"
		end

		local function constant_stat_val(set, name)
			if type(set.constantStats) == "table" then
				for _, pair in ipairs(set.constantStats) do
					if type(pair) == "table" and pair[1] == name then
						return tonumber(pair[2]) or 0
					end
				end
			end
			return 0
		end

		local quality_stat_parts = {}
		local constants_map = constant_stat_map(stat_set)
		for _, q in ipairs(skill.qualityStats or {}) do
			if type(q) == "table" and type(q[1]) == "string" and type(q[2]) == "number" then
				local qname = q[1]
				local qper = q[2]
				local map = (stat_set.statMap and stat_set.statMap[qname]) or (data.skillStatMap and data.skillStatMap[qname])
				local qmods = {}
				if map then
					emit_stat_from_map(qmods, map, qname, 1, true, "skill_quality", skill_id, true)
				else
					qmods[#qmods + 1] = encode_literal_mod(qname, "BASE", 1, "skill_quality", skill_id, qname)
				end
				local has_more = false
				if map then
					for _, e in ipairs(map) do
						local m = e.name and e or e[1]
						if type(m) == "table" and m.type == "MORE" then
							has_more = true
							break
						end
					end
				end
				local base_vals_parts = {}
				if has_more and (per_level_stat_set[qname] or constants_map[qname] ~= nil) then
					if per_level_stat_set[qname] and level_count > 0 then
						for li = 1, level_count do
							local v = level_inst_stats[li] and level_inst_stats[li][qname] or 0
							base_vals_parts[#base_vals_parts + 1] = jnum(v)
						end
					elseif constants_map[qname] ~= nil then
						base_vals_parts[1] = jnum(constants_map[qname])
					end
				end
				quality_stat_parts[#quality_stat_parts + 1] = '{"per_quality":' .. jnum(qper)
					.. ',"mods":' .. mods_array(qmods)
					.. ',"base_stat_values":[' .. table.concat(base_vals_parts, ",") .. "]}"
			end
		end

		local stat_set_mods = collect_container_mods(stat_set, "skill_stat_set", skill_id, per_level_stat_set)
		local is_area = stat_set.baseFlags and stat_set.baseFlags.area == true
		local is_channel_release = stat_set.baseFlags and stat_set.baseFlags.channelRelease == true
		local channel_end_pct = constant_stat_val(stat_set, "channel_end_duration_as_%_of_attack_time")
		local hit_time_mult = 0
		if is_channel_release and channel_end_pct > 0 then
			hit_time_mult = channel_end_pct / 100
		end
		local min_channel_ms = constant_stat_val(stat_set, "base_minimum_channel_time_ms")
		local min_channel_time = min_channel_ms > 0 and (min_channel_ms / 1000) or 0

		stat_set_parts[#stat_set_parts + 1] = '{"label":' .. jstr(stat_set.label or skill.name or "")
			.. ',"base_effectiveness":' .. jnum(stat_set.baseEffectiveness or 0)
			.. ',"crit_chance":' .. jnum(first_level.critChance or 0)
			.. ',"cast_time":' .. jnum(skill.castTime or 0)
			.. ',"attack_speed_multiplier":' .. jnum(first_level.attackSpeedMultiplier or 0)
			.. ',"damage_effectiveness":' .. jnum(first_level.damageEffectiveness or 0)
			.. ',"cooldown":' .. jnum(first_level.cooldown or 0)
			.. ',"stored_uses":' .. jnum(first_level.storedUses or 0)
			.. ',"hit_time_multiplier":' .. jnum(hit_time_mult)
			.. ',"min_channel_time":' .. jnum(min_channel_time)
			.. ',"mana_cost":' .. jnum(first_cost.Mana or 0)
			.. ',"spirit_cost":' .. jnum(first_level.spiritReservationFlat or 0)
			.. ',"is_area":' .. (is_area and "true" or "false")
			.. ',"cannot_be_evaded":' .. ((has_stat(stat_set, "global_always_hit") and has_skill_data_flag(stat_set, "global_always_hit", "cannotBeEvaded")) and "true" or "false")
			.. ',"can_cull":false'
			.. ',"show_average":' .. ((has_stat(stat_set, "base_skill_show_average_damage_instead_of_dps") and has_skill_data_flag(stat_set, "base_skill_show_average_damage_instead_of_dps", "showAverage")) and "true" or "false")
			.. ',"levels":[' .. table.concat(level_parts, ",") .. "]"
			.. ',"quality_stats":[' .. table.concat(quality_stat_parts, ",") .. "]"
			.. ',"mods":' .. mods_array(stat_set_mods) .. "}"
	end

	local skill_mods = collect_container_mods(skill, "skill", skill_id)

	emit('{"id":' .. jstr(skill_id)
		.. ',"gem_id":' .. jstr(gem and (gem.gameId or gem.id) or "")
		.. ',"variant_id":' .. jstr(gem and gem.variantId or "")
		.. ',"name":' .. jstr(skill.name or "")
		.. ',"is_support":' .. (is_support and "true" or "false")
		.. ',"support_tier":' .. jnum(support_tier)
		.. ',"is_lineage":' .. (is_lineage and "true" or "false")
		.. ',"cannot_be_supported":' .. (skill.cannotBeSupported == true and "true" or "false")
		.. ',"is_trigger":' .. (skill.isTrigger == true and "true" or "false")
		.. ',"support_gems_only":' .. (skill.supportGemsOnly == true and "true" or "false")
		.. ',"hidden":' .. ((skill.hidden == true or skill.fromItem == true or skill.fromTree == true) and "true" or "false")
		.. ',"gem_families":[' .. table.concat(gem_family_parts, ",") .. "]"
		.. ',"tags":[' .. table.concat(tag_parts, ",") .. "]"
		.. ',"skill_types":[' .. table.concat(skill_type_parts, ",") .. "]"
		.. ',"require_skill_types":[' .. table.concat(require_type_parts, ",") .. "]"
		.. ',"exclude_skill_types":[' .. table.concat(exclude_type_parts, ",") .. "]"
		.. ',"weapon_types":[' .. table.concat(weapon_parts, ",") .. "]"
		.. ',"req_str":' .. jnum(gem and gem.reqStr or 0)
		.. ',"req_dex":' .. jnum(gem and gem.reqDex or 0)
		.. ',"req_int":' .. jnum(gem and gem.reqInt or 0)
		.. ',"stat_sets":[' .. table.concat(stat_set_parts, ",") .. "]"
		.. ',"mods":' .. mods_array(skill_mods) .. "}")
	counts.skills = counts.skills + 1
end
emit("],\"bases\":[")

-- ---------------------------------------------------------------------------
-- Item bases
-- ---------------------------------------------------------------------------

local base_ids = {}
for base_id, base in pairs(data.itemBases or {}) do
	if type(base_id) == "string" and type(base) == "table" then
		base_ids[#base_ids + 1] = base_id
	end
end
table.sort(base_ids)

for bi, base_id in ipairs(base_ids) do
	if bi > 1 then
		emit(",")
	end
	local base = data.itemBases[base_id]
	local req = base.req or {}
	local weapon = base.weapon or {}
	local armour = base.armour or {}
	local spawn_tags = {}
	for _, key in ipairs(sorted_map_keys(base.tags)) do
		if base.tags[key] then
			spawn_tags[#spawn_tags + 1] = jstr(key)
		end
	end
	local implicit_mods = parse_stat_lines(split_lines(base.implicit), "base", base_id, false)
	local consumable = base.flask or base.charm
	local consumable_json = "null"
	if consumable then
		consumable_json = '{"recovery":' .. jnum(consumable.life or consumable.mana or 0)
			.. ',"duration":' .. jnum(consumable.duration or 0)
			.. ',"charges_used":' .. jnum(consumable.chargesUsed or 0)
			.. ',"charges_max":' .. jnum(consumable.chargesMax or 0) .. "}"
	end

	emit('{"name":' .. jstr(base.name or "")
		.. ',"item_type":' .. jstr(base.type or "")
		.. ',"sub_type":' .. jstr(base.subType or "")
		.. ',"spawn_tags":[' .. table.concat(spawn_tags, ",") .. "]"
		.. ',"req_level":' .. jnum(req.level or 0)
		.. ',"req_str":' .. jnum(req.str or 0)
		.. ',"req_dex":' .. jnum(req.dex or 0)
		.. ',"req_int":' .. jnum(req.int or 0)
		.. ',"phys_min":' .. jnum(weapon.PhysicalMin or 0)
		.. ',"phys_max":' .. jnum(weapon.PhysicalMax or 0)
		.. ',"lightning_min":' .. jnum(weapon.LightningMin or 0)
		.. ',"lightning_max":' .. jnum(weapon.LightningMax or 0)
		.. ',"cold_min":' .. jnum(weapon.ColdMin or 0)
		.. ',"cold_max":' .. jnum(weapon.ColdMax or 0)
		.. ',"fire_min":' .. jnum(weapon.FireMin or 0)
		.. ',"fire_max":' .. jnum(weapon.FireMax or 0)
		.. ',"chaos_min":' .. jnum(weapon.ChaosMin or 0)
		.. ',"chaos_max":' .. jnum(weapon.ChaosMax or 0)
		.. ',"crit_base":' .. jnum(weapon.CritChanceBase or 0)
		.. ',"aps_base":' .. jnum(weapon.AttackRateBase or 0)
		.. ',"range":' .. jnum(weapon.Range or 0)
		.. ',"armour":' .. jnum(armour.Armour or 0)
		.. ',"evasion":' .. jnum(armour.Evasion or 0)
		.. ',"energy_shield":' .. jnum(armour.EnergyShield or 0)
		.. ',"ward":' .. jnum(armour.Ward or 0)
		.. ',"block_chance":' .. jnum(armour.BlockChance or 0)
		.. ',"spirit":' .. jnum(base.spirit or armour.Spirit or 0)
		.. ',"consumable":' .. consumable_json
		.. ',"implicit_mods":' .. mods_array(implicit_mods) .. "}")
	counts.bases = counts.bases + 1
end
emit("],\"uniques\":[")

-- ---------------------------------------------------------------------------
-- Uniques
-- ---------------------------------------------------------------------------

local UNIQUE_METADATA_PATTERNS = {
	"^Variant:",
	"^Selected Variant:",
	"^Has Alt Variant",
	"^Selected Alt Variant",
	"^Implicits:",
	"^Requires:? Level",
	"^LevelReq:",
	"^Item Level:",
	"^Quality:",
	"^Sockets:",
	"^Limited to:",
	"^League:",
	"^Source:",
	"^Version:",
	"^Radius:",
	"^Allow Duplicate Variants",
	"^Crafted:",
	"^Unique ID:",
	"^Base Type Id:",
	"^Base Variant:",
	"^Selected Base Variant:",
	"^Requires Class:",
	"^Charm Slots:",
	"^Spirit:",
	"^Corrupted$",
	"^Mirrored$",
	"^Unidentified$",
	"^Alternating every %d+ seconds:$",
}

local function is_unique_metadata(line)
	for _, pattern in ipairs(UNIQUE_METADATA_PATTERNS) do
		if line:match(pattern) then
			return true
		end
	end
	return false
end

local function variant_matches(variant_spec, current_variant)
	if not variant_spec or variant_spec == "" then
		return true
	end
	for number in variant_spec:gmatch("%d+") do
		if tonumber(number) == current_variant then
			return true
		end
	end
	return false
end

local unique_records = {}
for _, type_list in pairs(data.uniques or {}) do
	if type(type_list) == "table" then
		for _, raw in pairs(type_list) do
			if type(raw) == "string" then
				unique_records[#unique_records + 1] = raw
			end
		end
	end
end

local function extract_unique(raw)
	local lines = {}
	for line in raw:gmatch("[^\n]+") do
		line = trim(line:gsub("\r$", ""))
		lines[#lines + 1] = line
	end
	if #lines < 2 then
		return nil
	end

	local name = lines[1]
	local base_name = lines[2]

	local variant_count = 0
	for _, line in ipairs(lines) do
		if line:match("^Variant:") then
			variant_count = variant_count + 1
		end
	end
	local current_variant = variant_count > 0 and variant_count or 1

	local mod_lines = {}
	for i = 3, #lines do
		local line = lines[i]
		local variant_spec
		while true do
			local prefix, rest = line:match("^{(.-)}(.*)$")
			if not prefix then
				break
			end
			if prefix:sub(1, 8) == "variant:" then
				variant_spec = prefix:sub(9)
			end
			line = rest
		end
		line = trim(line)
		if line ~= "" and not is_unique_metadata(line) and variant_matches(variant_spec, current_variant) then
			mod_lines[#mod_lines + 1] = line
		end
	end

	local mods = parse_stat_lines(mod_lines, "unique", name, true)
	local item_type = base_type_by_name[base_name] or ""
	return name, base_name, item_type, mods
end

table.sort(unique_records)
for ui, raw in ipairs(unique_records) do
	local name, base_name, item_type, mods = extract_unique(raw)
	if name then
		if counts.uniques > 0 then
			emit(",")
		end
		emit('{"name":' .. jstr(name)
			.. ',"base_name":' .. jstr(base_name)
			.. ',"item_type":' .. jstr(item_type)
			.. ',"mods":' .. mods_array(mods) .. "}")
		counts.uniques = counts.uniques + 1
	end
end
emit("],\"affixes\":[")

-- ---------------------------------------------------------------------------
-- Affixes (all item mod categories except Runes)
-- ---------------------------------------------------------------------------

local AFFIX_TYPE_MAP = {
	Prefix = "Prefix",
	Suffix = "Suffix",
	Corrupted = "Corrupted",
	SpecialCorrupted = "Corrupted",
}

local affix_categories = {}
for category in pairs(data.itemMods or {}) do
	if category ~= "Runes" then
		affix_categories[#affix_categories + 1] = category
	end
end
table.sort(affix_categories)

local affix_first = true
for _, category in ipairs(affix_categories) do
	local category_mods = data.itemMods[category]
	local affix_ids = {}
	for affix_id in pairs(category_mods or {}) do
		if type(affix_id) == "string" then
			affix_ids[#affix_ids + 1] = affix_id
		end
	end
	table.sort(affix_ids)

	for _, affix_id in ipairs(affix_ids) do
		local affix = category_mods[affix_id]
		if type(affix) == "table" then
			if not affix_first then
				emit(",")
			end
			affix_first = false

			local lines = {}
			for index = 1, #affix do
				if type(affix[index]) == "string" then
					lines[#lines + 1] = affix[index]
				end
			end
			local mods, canonical_lines = parse_stat_lines(lines, "affix", affix_id, false, affix.type == "Prefix", (affix.statOrder and affix.statOrder[1]) or 0)
			if #canonical_lines ~= #lines then
				canonical_lines = {}
			end
			local weight_keys = {}
			local spawn_weights = {}
			for i, key in ipairs(affix.weightKey or {}) do
				local weight = (affix.weightVal or {})[i] or 0
				spawn_weights[i] = "[" .. jstr(key) .. "," .. jnum(weight) .. "]"
				if weight > 0 then
					weight_keys[#weight_keys + 1] = jstr(key)
				end
			end
			local spawn_multipliers = {}
			for i, key in ipairs(affix.weightMultiplierKey or {}) do
				spawn_multipliers[i] = "[" .. jstr(key) .. "," .. jnum(affix.weightMultiplierVal[i]) .. "]"
			end
			local affix_type = AFFIX_TYPE_MAP[affix.type] or "Other"

			emit('{"id":' .. jstr(affix_id)
				.. ',"affix_type":' .. jstr(affix_type)
				.. ',"group":' .. jstr(affix.group or "")
				.. ',"level":' .. jnum(affix.level or 0)
				.. ',"weight_keys":[' .. table.concat(weight_keys, ",") .. "]"
				.. ',"spawn_weights":[' .. table.concat(spawn_weights, ",") .. "]"
				.. ',"spawn_multipliers":[' .. table.concat(spawn_multipliers, ",") .. "]"
				.. ',"canonical_lines":[' .. table.concat(canonical_lines, ",") .. "]"
				.. ',"mods":' .. mods_array(mods) .. "}")
			counts.affixes = counts.affixes + 1
		end
	end
end
emit("],\"runes\":[")

-- ---------------------------------------------------------------------------
-- Runes / soul cores
-- ---------------------------------------------------------------------------

local RUNE_METADATA_KEYS = {
	type = true,
	limit = true,
	limitId = true,
	localMod = true,
	statOrder = true,
	tradeHashes = true,
	bonded = true,
	canSocketInUniqueItems = true,
	canSocketInJewellery = true,
	canSocketInCorruptedSanctified = true,
	levelReq = true,
	tags = true,
	modTags = true,
	weightKey = true,
	weightVal = true,
}

local rune_names = {}
for rune_name in pairs(data.itemMods.Runes or {}) do
	if type(rune_name) == "string" then
		rune_names[#rune_names + 1] = rune_name
	end
end
table.sort(rune_names)

local rune_first = true
for _, rune_name in ipairs(rune_names) do
	local slots = data.itemMods.Runes[rune_name]
	if type(slots) == "table" then
		local slot_types = sorted_map_keys(slots)
		for _, slot_type in ipairs(slot_types) do
			local slot = slots[slot_type]
			if type(slot) == "table" then
				local lines = {}
				local function add_rune_line(value)
					if type(value) == "string"
						and value ~= ""
						and not value:match("^Alternating every %d+ seconds:$") then
						lines[#lines + 1] = value
					end
				end
				for _, value in ipairs(slot) do
					add_rune_line(value)
				end
				local bonded_lines = {}
				if type(slot.bonded) == "table" then
					for _, value in ipairs(slot.bonded) do
						if type(value) == "string"
							and value ~= ""
							and not value:match("^Alternating every %d+ seconds:$") then
							bonded_lines[#bonded_lines + 1] = value
						end
					end
				end
				if #lines > 0 or #bonded_lines > 0 then
					if not rune_first then
						emit(",")
					end
					rune_first = false
					local mods = parse_stat_lines(lines, "rune", rune_name .. "|" .. tostring(slot_type), false)
					local bonded_mods = parse_stat_lines(bonded_lines, "rune_bonded", rune_name .. "|" .. tostring(slot_type), false)
					emit('{"name":' .. jstr(rune_name)
						.. ',"slot_type":' .. jstr(slot_type)
						.. ',"mods":' .. mods_array(mods)
						.. ',"bonded_mods":' .. mods_array(bonded_mods) .. "}")
					counts.runes = counts.runes + 1
				end
			end
		end
	end
end
-- ---------------------------------------------------------------------------
-- Patch constants
-- ---------------------------------------------------------------------------

local constants = data.gameConstants or {}
local function constant_or(name, fallback)
	local value = constants[name]
	if type(value) ~= "number" then
		return fallback
	end
	return value
end

local patch_constants = '{"inevitable_crit_miss_penalty":' .. jnum(0.30)
	.. ',"bifurcated_crit_cap":' .. jnum(0.50)
	.. ',"combo_finisher_gate":' .. jnum(12)
	.. ',"critical_weakness_flat_crit_per_stack":' .. jnum(0.5)
	.. ',"critical_weakness_max_stacks":' .. jnum(10)
	.. ',"impale_max_stacks":' .. jnum(constant_or("ImpaleMaximumStacks", 20))
	.. ',"impale_stored_fraction":' .. jnum(constant_or("ImpalePercentage", 0.30))
	.. ',"hazard_base_arming_time_s":' .. jnum(0.5)
	.. ',"boss_immobilise_consumption_mult":' .. jnum(3.0)
	.. ',"poison_base_dps_fraction":' .. jnum(constant_or("PoisonHitDamagePercentPerMinute", 1200) / 6000)
	.. ',"poison_base_duration_s":' .. jnum(constant_or("BasePoisonDuration", 2.0))
	.. ',"bleed_base_dps_fraction":' .. jnum(constant_or("BleedingHitDamagePercentPerMinute", 900) / 6000)
	.. ',"bleed_base_duration_s":' .. jnum(constant_or("BaseBleedingDuration", 5.0))
	.. ',"ignite_base_dps_fraction":' .. jnum(constant_or("IgniteHitDamagePercentPerMinute", 1200) / 6000)
	.. ',"ignite_base_duration_s":' .. jnum(constant_or("BaseIgniteDuration", 4))
	.. ',"flammability_duration_s":' .. jnum(constant_or("BaseFlammabilityDuration", 8))
	.. ',"ignite_chance_multiplier":' .. jnum(constant_or("IgniteChanceMultiplier", 20))
	.. ',"weapon_swap_time_s":' .. jnum(0.25) .. "}"

emit("],\"mod_templates\":[")
for i, entry in ipairs(mod_template_entries) do
	if i > 1 then
		emit(",")
	end
	local value_parts = {}
	for j, v in ipairs(entry.values) do
		value_parts[j] = '{"decimals":' .. jnum(v.decimals) .. ',"negate":' .. tostring(v.negate) .. "}"
	end
	emit('{"text":' .. jstr(entry.text)
		.. ',"values":[' .. table.concat(value_parts, ",") .. "]"
		.. ',"mods":' .. mods_array(entry.mods)
		.. ',"is_prefix":' .. tostring(entry.is_prefix)
		.. ',"sort_order":' .. jnum(entry.sort_order)
		.. ',"source_kind":' .. jstr(entry.source_kind) .. "}")
end
local ailment_thresholds = {}
for i, threshold in ipairs(data.monsterAilmentThresholdTable) do
	ailment_thresholds[i] = jnum(threshold)
end
emit("],\"patch_constants\":" .. patch_constants
	.. ',"ailment_thresholds":[' .. table.concat(ailment_thresholds, ",") .. "],\"unparsed\":[")

for i = 1, unparsed_count do
	if i > 1 then
		emit(",")
	end
	emit(unparsed_entries[i])
end
emit("]}")

-- ---------------------------------------------------------------------------
-- Write output
-- ---------------------------------------------------------------------------

local file, open_err = io.open(OUTPUT_PATH, "wb")
if not file then
	fail("cannot open output file: " .. tostring(open_err))
end
file:write(table.concat(out))
file:close()

real_stderr:write(string.format(
	"extract_ir summary: classes=%d nodes=%d skills=%d bases=%d uniques=%d affixes=%d runes=%d mods=%d unparsed=%d\n",
	counts.classes, counts.nodes, counts.skills, counts.bases, counts.uniques,
	counts.affixes, counts.runes, mod_count, unparsed_count
))

os.exit(0)
