-- pob-oracle Lua worker
--
-- Boots PathOfBuilding-PoE2's HeadlessWrapper once, then serves newline-delimited
-- JSON commands over stdin. Every response is written to the real stdout with a
-- "POE2_FORGE_IPC:" prefix so stray PoB logging can never corrupt the protocol.

local real_stdout = io.stdout
local real_stderr = io.stderr
local real_loadfile = loadfile

local function log(msg)
	real_stderr:write(tostring(msg), "\n")
	real_stderr:flush()
end

-- PoB's HeadlessWrapper begins with a "#@" shebang-like line which stock
-- LuaJIT's loadfile does not skip.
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

-- Pure-Lua stand-in for lua-utf8. PoB only relies on the string-like helpers
-- plus utf8.next; byte-oriented behavior is sufficient for our headless use.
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

-- Keep PoB chatter off the IPC channel.
local real_print = print
print = function(...)
	local parts = {}
	for i = 1, select("#", ...) do
		parts[i] = tostring(select(i, ...))
	end
	real_stderr:write(table.concat(parts, "\t"), "\n")
	real_stderr:flush()
end

local real_io_read = io.read
io.read = function()
	return nil
end

local ok, boot_err = pcall(dofile, "HeadlessWrapper.lua")
io.read = real_io_read
if not ok then
	log("pob-oracle: failed to boot HeadlessWrapper: " .. tostring(boot_err))
	os.exit(1)
end
if not build then
	log("pob-oracle: HeadlessWrapper booted without a build module")
	os.exit(1)
end
if __mainObject__ and __mainObject__.promptMsg then
	log("pob-oracle: PoB startup prompt: " .. tostring(__mainObject__.promptMsg))
	os.exit(1)
end

local dkjson = require("dkjson")

local function is_bad_number(value)
	if type(value) ~= "number" then
		return true
	end
	-- NaN is never equal to itself; infinities fail the finite bounds check.
	return value ~= value or value == math.huge or value == -math.huge
end

local function number_or_zero(value)
	if type(value) == "number" and not is_bad_number(value) then
		return value
	end
	return 0
end

local function max_hit_or_zero(value)
	if value == math.huge then
		return 1000000000
	end
	return number_or_zero(value)
end

local function clean_string(value)
	if type(value) ~= "string" or value == "" then
		return nil
	end
	return (value:gsub("%^%x%x%x%x%x%x", ""))
end

local function resolve_main_skill_name()
	local sources = {
		function()
			local env = build.calcsTab and build.calcsTab.mainEnv
			return env and env.player and env.player.mainSkill
				and env.player.mainSkill.activeEffect
				and env.player.mainSkill.activeEffect.grantedEffect
				and env.player.mainSkill.activeEffect.grantedEffect.name
		end,
		function()
			local env = build.calcsTab and build.calcsTab.mainEnv
			return env and env.player and env.player.mainSkill
				and env.player.mainSkill.skillData
				and env.player.mainSkill.skillData.name
		end,
		function()
			local list = build.skillsTab and build.skillsTab.socketGroupList
			local group = list and list[build.mainSocketGroup or 1]
			local skills = group and group.displaySkillList
			local skill = skills and skills[group.mainActiveSkill or 1]
			return skill and skill.activeEffect and skill.activeEffect.grantedEffect
				and skill.activeEffect.grantedEffect.name
		end,
	}
	for _, source in ipairs(sources) do
		local ok_source, name = pcall(source)
		if ok_source then
			name = clean_string(name)
			if name then
				return name
			end
		end
	end
	return "Unknown"
end

local function extract_metrics()
	local output = build.calcsTab and build.calcsTab.mainOutput or {}

	local function dps_delta(direct_key, with_key)
		local direct = output[direct_key]
		if type(direct) == "number" and not is_bad_number(direct) then
			return direct
		end
		local with_dps = output[with_key]
		if type(with_dps) == "number" and not is_bad_number(with_dps) then
			local delta = with_dps - number_or_zero(output.TotalDPS)
			if delta > 0 then
				return delta
			end
		end
		return 0
	end

	local metrics = {
		life = number_or_zero(output.Life),
		mana = number_or_zero(output.Mana),
		energy_shield = number_or_zero(output.EnergyShield),
		spirit = number_or_zero(output.Spirit),
		spirit_unreserved = number_or_zero(output.SpiritUnreserved),
		str = number_or_zero(output.Str),
		dex = number_or_zero(output.Dex),
		int = number_or_zero(output.Int),
		armour = number_or_zero(output.Armour),
		evasion = number_or_zero(output.Evasion),
		block_chance = number_or_zero(output.BlockChance),
		deflect_chance = number_or_zero(output.DeflectChance),
		deflection_rating = number_or_zero(output.DeflectionRating),
		fire_res = number_or_zero(output.FireResist),
		cold_res = number_or_zero(output.ColdResist),
		lightning_res = number_or_zero(output.LightningResist),
		chaos_res = number_or_zero(output.ChaosResist),
		total_ehp = number_or_zero(output.TotalEHP),
		phys_max_hit = max_hit_or_zero(output.PhysicalMaximumHitTaken),
		fire_max_hit = max_hit_or_zero(output.FireMaximumHitTaken),
		cold_max_hit = max_hit_or_zero(output.ColdMaximumHitTaken),
		lightning_max_hit = max_hit_or_zero(output.LightningMaximumHitTaken),
		chaos_max_hit = max_hit_or_zero(output.ChaosMaximumHitTaken),
		hit_chance = number_or_zero(output.HitChance),
		crit_chance = number_or_zero(output.CritChance),
		crit_multiplier = number_or_zero(output.CritMultiplier),
		speed = number_or_zero(output.Speed),
		average_damage = number_or_zero(output.AverageDamage),
		total_dps = number_or_zero(output.TotalDPS),
		combined_dps = number_or_zero(output.CombinedDPS),
		full_dps = number_or_zero(output.FullDPS),
		poison_dps = number_or_zero(dps_delta("PoisonDPS", "WithPoisonDPS")),
		bleed_dps = number_or_zero(dps_delta("BleedDPS", "WithBleedDPS")),
		impale_dps = number_or_zero(output.ImpaleDPS),
		ignite_dps = number_or_zero(dps_delta("IgniteDPS", "WithIgniteDPS")),
		mana_cost = number_or_zero(output.ManaCost),
		mana_regen = number_or_zero(output.ManaRegen),
		level = number_or_zero(build.characterLevel),
		class_name = clean_string(build.spec and build.spec.curClassName) or "Unknown",
		ascendancy_name = clean_string(build.spec and build.spec.curAscendClassName) or "None",
		main_skill_name = resolve_main_skill_name(),
	}
	return metrics
end

local function respond(payload)
	local encoded, encode_err = dkjson.encode(payload)
	if not encoded then
		-- Last-resort response: never let a serialization issue hang the client.
		encoded = string.format(
			'{"id":%d,"ok":false,"error":%q}',
			payload.id or 0,
			"failed to encode response: " .. tostring(encode_err)
		)
	end
	real_stdout:write("POE2_FORGE_IPC:", encoded, "\n")
	real_stdout:flush()
end

local function handle(req)
	local id = tonumber(req.id) or 0
	if req.cmd == "ping" then
		respond({ id = id, ok = true })
		return true
	elseif req.cmd == "quit" then
		respond({ id = id, ok = true })
		return false
	elseif req.cmd == "eval_xml" then
		if type(req.xml) ~= "string" or req.xml == "" then
			respond({ id = id, ok = false, error = "eval_xml requires a non-empty 'xml' string" })
			return true
		end
		local success, result = pcall(function()
			loadBuildFromXML(req.xml, "oracle")
			runCallback("OnFrame")
			if __mainObject__ and __mainObject__.promptMsg then
				error("PoB rejected build: " .. tostring(__mainObject__.promptMsg))
			end
			return extract_metrics()
		end)
		if success then
			respond({ id = id, ok = true, metrics = result })
		else
			respond({ id = id, ok = false, error = tostring(result) })
		end
		return true
	end
	respond({ id = id, ok = false, error = "unknown command: " .. tostring(req.cmd) })
	return true
end

local stdin = io.stdin
while true do
	local line = stdin:read("*l")
	if not line then
		break
	end
	if line ~= "" then
		local req, _, decode_err = dkjson.decode(line, 1, dkjson.null)
		if type(req) ~= "table" then
			respond({ id = 0, ok = false, error = "invalid JSON: " .. tostring(decode_err) })
		else
			local keep_going = handle(req)
			if not keep_going then
				break
			end
		end
	end
end
