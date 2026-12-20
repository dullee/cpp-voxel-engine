#include "voxel_items.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <istream>
#include <ostream>
#include <utility>

float PistolReloadSlideTravel(float progress, bool empty)
{
    const auto ease = [](float amount) {
        amount = std::clamp(amount, 0.0f, 1.0f);
        return amount * amount * (3.0f - 2.0f * amount);
    };
    const float pull = ease((progress - reloadSlidePullProgress) / (reloadSlidePushProgress - reloadSlidePullProgress));
    const float push = ease((progress - reloadSlidePushProgress) / (reloadSlideCloseProgress - reloadSlidePushProgress));
    return pistolSlideTravel * (empty ? 1.0f : pull) * (1.0f - push);
}

namespace
{
bool InsideGrid(int x, int y, int z)
{
    constexpr int side = ItemVoxelGrid::side;
    return x >= 0 && x < side && y >= 0 && y < side && z >= 0 && z < side;
}

int GridIndex(int x, int y, int z)
{
    return x + ItemVoxelGrid::side * (y + ItemVoxelGrid::side * z);
}

void PaintItemBox(ItemVoxelGrid& grid, std::array<int, 3> low, std::array<int, 3> high, std::uint8_t shade)
{
    for (int z = low[2]; z < high[2]; ++z)
        for (int y = low[1]; y < high[1]; ++y)
            for (int x = low[0]; x < high[0]; ++x)
                grid.Set(x, y, z, BlockId::Stone, shade);
}

class PlacementBehavior final : public IItemBehavior
{
    void OnPrimaryPress(ItemInstance& item, const ItemDef& def, const ItemContext& context) const override
    {
        if (item.count > 0 && context.EditBlock(item, def, *def.stats.placeBlock, context.maxSpan / item.blockDivisions))
            --item.count;
    }
};

class PickaxeBehavior final : public IItemBehavior
{
    void OnHitBlock(ItemInstance& item, const ItemDef&, const ItemContext&, const ItemBlockHit&) const override
    {
        --item.durability;
    }
};

class BandageBehavior final : public IItemBehavior
{
    // A partially wrapped bandage stays in the inventory and starts fresh after loading.
    bool WriteState(const ItemInstance&, const ItemDef&, std::ostream&) const override { return true; }

    void OnPrimaryPress(ItemInstance& item, const ItemDef& def, const ItemContext& context) const override
    {
        if (item.count > 0 && !item.state.has_value() && context.canHeal && context.canHeal())
        {
            item.state = def.stats.useSeconds;
            if (context.playSound)
                context.playSound("bandage-unroll");
        }
    }

    void OnUnequip(ItemInstance& item, const ItemDef&, const ItemContext&) const override { item.state.reset(); }
    void OnInputCancelled(ItemInstance& item, const ItemDef&, const ItemContext&) const override { item.state.reset(); }
    void OnDrop(ItemInstance& item, const ItemDef&, const ItemContext&) const override { item.state.reset(); }

    void OnTick(ItemInstance& item, const ItemDef& def, const ItemContext& context) const override
    {
        auto* remaining = std::any_cast<float>(&item.state);
        if (!remaining)
            return;
        if (context.healOwner)
        {
            const float before = 1.0f - *remaining / def.stats.useSeconds;
            *remaining -= context.dt;
            const float after = 1.0f - *remaining / def.stats.useSeconds;
            if (context.playSound)
            {
                for (float wrap : {0.28f, 0.53f})
                    if (before < wrap && after >= wrap)
                        context.playSound("bandage-wrap");
                if (before < 0.81f && after >= 0.81f)
                    context.playSound("bandage-tuck");
            }
            if (*remaining > 0.0f)
                return;
            if (item.count > 0 && context.healOwner(def.stats.healing) > 0)
                --item.count;
        }
        item.state.reset();
    }

    std::optional<float> BandageProgress(const ItemInstance& item, const ItemDef& def) const override
    {
        const auto* remaining = std::any_cast<float>(&item.state);
        if (!remaining)
            return std::nullopt;
        return std::clamp(1.0f - *remaining / def.stats.useSeconds, 0.0f, 1.0f);
    }

    std::string Status(const ItemInstance& item, const ItemDef&) const override
    {
        return item.state.has_value() ? "Wrapping bandage" : "Left click to heal";
    }
};

struct PistolState
{
    float remaining = 0.0f;
    bool jammed = false;
    bool clearing = false;
    float jamReaction = 0.0f;
    float dryFireRemaining = 0.0f;
    float cycleRemaining = 0.0f;
    bool cycleStartedEmpty = false;
};

constexpr int legacyPistolDurability = 64;
constexpr int pistolDurabilityMultiplier = 10;

class PistolBehavior final : public IItemBehavior
{
    static constexpr float clearSeconds = 1.10f;
    static constexpr float jamReactionSeconds = 0.38f;
    static constexpr float dryFireSeconds = 0.16f;
    static constexpr float cycleSeconds = 0.95f;
    std::any MakeState() const override { return PistolState{}; }
    unsigned StateVersion() const override { return 3; }

    bool WriteState(const ItemInstance& item, const ItemDef&, std::ostream& output) const override
    {
        const auto& state = std::any_cast<const PistolState&>(item.state);
        return static_cast<bool>(output << state.remaining << ' ' << int(state.jammed) << ' ' << int(state.clearing));
    }

    bool ReadState(ItemInstance& item, const ItemDef& def, unsigned version, std::istream& input) const override
    {
        const auto migrateDurability = [&] {
            if (version < 3 && item.durability <= legacyPistolDurability)
                item.durability *= pistolDurabilityMultiplier;
        };
        if (version == 0)
        {
            migrateDurability();
            return true;
        }
        PistolState state;
        int jammed = 0, clearing = 0;
        if (version > 3 || !(input >> state.remaining))
            return false;
        if (version >= 2 && (!(input >> jammed >> clearing) || jammed < 0 || jammed > 1 ||
                            clearing < 0 || clearing > jammed))
            return false;
        const float savedClearSeconds = version == 2 ? 0.72f : clearSeconds;
        if (!std::isfinite(state.remaining) || state.remaining < 0.0f ||
            state.remaining > (version == 1 ? 0.85f : clearing ? savedClearSeconds : def.stats.reloadSeconds) ||
            (jammed && !clearing && state.remaining > 0.0f) ||
            (clearing && state.remaining <= 0.0f))
            return false;
        state.jammed = jammed != 0;
        state.clearing = clearing != 0;
        if (version == 1)
            state.remaining = state.remaining / 0.85f * def.stats.reloadSeconds;
        if (version == 2 && state.clearing)
            state.remaining = state.remaining / savedClearSeconds * clearSeconds;
        item.state = state;
        migrateDurability();
        return true;
    }

    void OnReload(ItemInstance& item, const ItemDef& def, const ItemContext& context) const override
    {
        auto& state = std::any_cast<PistolState&>(item.state);
        if (state.remaining > 0.0f || state.cycleRemaining > 0.0f)
            return;
        const int reserve = context.reserveAmmo ? context.reserveAmmo(def.stats.ammo) : 0;
        if (state.jammed)
        {
            state.clearing = true;
            state.remaining = clearSeconds;
        }
        else if (context.reserveAmmo && reserve == 0)
        {
            state.dryFireRemaining = 0.0f;
            state.cycleRemaining = cycleSeconds;
            state.cycleStartedEmpty = item.charges == 0;
        }
        else if (item.charges < def.stats.magazineSize && reserve > 0)
        {
            state.dryFireRemaining = 0.0f;
            state.remaining = def.stats.reloadSeconds;
            if (context.playSound)
                context.playSound("magazine-out");
        }
    }

    void OnUnequip(ItemInstance& item, const ItemDef&, const ItemContext&) const override
    {
        auto& state = std::any_cast<PistolState&>(item.state);
        state.remaining = 0.0f;
        state.clearing = false;
        state.jamReaction = 0.0f;
        state.dryFireRemaining = 0.0f;
        state.cycleRemaining = 0.0f;
    }

    void OnInputCancelled(ItemInstance& item, const ItemDef&, const ItemContext&) const override
    {
        std::any_cast<PistolState&>(item.state).dryFireRemaining = 0.0f;
    }

    void OnTick(ItemInstance& item, const ItemDef& def, const ItemContext& context) const override
    {
        auto& state = std::any_cast<PistolState&>(item.state);
        state.jamReaction = std::max(0.0f, state.jamReaction - context.dt);
        state.dryFireRemaining = std::max(0.0f, state.dryFireRemaining - context.dt);
        if (state.cycleRemaining > 0.0f && (context.consumeAmmo || context.returnRound))
        {
            const float before = 1.0f - state.cycleRemaining / cycleSeconds;
            state.cycleRemaining = std::max(0.0f, state.cycleRemaining - context.dt);
            const float after = 1.0f - state.cycleRemaining / cycleSeconds;
            if (context.playSound && before < cycleSlidePullProgress && after >= cycleSlidePullProgress)
                context.playSound("slide-pull");
            if (item.charges > 0 && before < cycleSlideRearProgress && after >= cycleSlideRearProgress &&
                context.returnRound && context.returnRound(def.stats.ammo))
                --item.charges;
            if (context.playSound && before < cycleSlideStopProgress && after >= cycleSlideStopProgress)
                context.playSound("slide-close");
            return;
        }
        if (state.remaining <= 0.0f || !context.consumeAmmo)
            return;
        const float duration = state.clearing ? clearSeconds : def.stats.reloadSeconds;
        const float before = 1.0f - state.remaining / duration;
        state.remaining = std::max(0.0f, state.remaining - context.dt);
        const float after = 1.0f - state.remaining / duration;
        const auto crossed = [before, after](float mark) { return before < mark && after >= mark; };
        if (context.playSound)
        {
            if (!state.clearing && crossed(magazineSeatProgress))
                context.playSound("magazine-in");
            if ((state.clearing || item.charges > 0) &&
                crossed(state.clearing ? clearSlidePullProgress : reloadSlidePullProgress))
                context.playSound("slide-pull");
            if (crossed(state.clearing ? clearSlideReleaseProgress : reloadSlideCloseProgress))
                context.playSound("slide-close");
        }
        if (state.remaining > 0.0f)
            return;
        if (state.clearing)
        {
            state.clearing = false;
            state.jammed = false;
        }
        else
            item.charges += context.consumeAmmo(def.stats.ammo, def.stats.magazineSize - item.charges);
    }

    void OnPrimaryPress(ItemInstance& item, const ItemDef& def, const ItemContext& context) const override
    {
        auto& state = std::any_cast<PistolState&>(item.state);
        if (item.durability <= 0 || state.remaining > 0.0f || state.cycleRemaining > 0.0f || state.jammed)
            return;
        if (item.charges <= 0)
        {
            state.dryFireRemaining = dryFireSeconds;
            if (context.playSound)
                context.playSound("pistol-dry-fire");
            return;
        }
        if (item.cooldown > 0.0f || !context.fireShot)
            return;
        const int wear = def.maxDurability - std::min(item.durability, def.maxDurability);
        const int jamChance = 100 + 900 * wear / std::max(1, def.maxDurability - 1);
        if (context.rollPistolJam && context.rollPistolJam(jamChance))
        {
            state.jammed = true;
            state.jamReaction = jamReactionSeconds;
            if (context.playSound)
                context.playSound("pistol-jam");
            return;
        }
        --item.charges;
        --item.durability;
        item.cooldown = def.stats.cooldownSeconds;
        context.fireShot();
    }

    std::string Status(const ItemInstance& item, const ItemDef&) const override
    {
        const auto& state = std::any_cast<const PistolState&>(item.state);
        if (state.clearing)
            return "Clearing jam";
        if (state.jammed)
            return "Jammed   |   R to clear";
        if (state.cycleRemaining > 0.0f)
            return "Cycling slide";
        if (state.remaining > 0.0f)
            return "Reloading";
        return item.charges == 0 ? "Magazine empty" : "";
    }

    std::optional<float> ReloadProgress(const ItemInstance& item, const ItemDef& def) const override
    {
        const auto& state = std::any_cast<const PistolState&>(item.state);
        if (state.remaining <= 0.0f || state.clearing)
            return std::nullopt;
        return 1.0f - state.remaining / def.stats.reloadSeconds;
    }

    std::optional<float> ClearJamProgress(const ItemInstance& item, const ItemDef&) const override
    {
        const auto& state = std::any_cast<const PistolState&>(item.state);
        return state.clearing ? std::optional{1.0f - state.remaining / clearSeconds} : std::nullopt;
    }

    std::optional<float> CycleSlideProgress(const ItemInstance& item) const override
    {
        const auto& state = std::any_cast<const PistolState&>(item.state);
        return state.cycleRemaining > 0.0f ? std::optional{1.0f - state.cycleRemaining / cycleSeconds} : std::nullopt;
    }

    bool IsJammed(const ItemInstance& item) const override
    {
        return std::any_cast<const PistolState&>(item.state).jammed;
    }

    float JamReaction(const ItemInstance& item) const override
    {
        const float remaining = std::any_cast<const PistolState&>(item.state).jamReaction / jamReactionSeconds;
        return std::min(1.0f, (1.0f - remaining) * 7.0f) * remaining;
    }

    float TriggerPull(const ItemInstance& item) const override
    {
        const float remaining = std::any_cast<const PistolState&>(item.state).dryFireRemaining;
        const float amount = std::min({1.0f, (dryFireSeconds - remaining) / 0.025f, remaining / 0.10f});
        return amount * amount * (3.0f - 2.0f * amount);
    }

    float SlideTravel(const ItemInstance& item, const ItemDef& def) const override
    {
        const auto ease = [](float t) {
            t = std::clamp(t, 0.0f, 1.0f);
            return t * t * (3.0f - 2.0f * t);
        };
        constexpr float jamTravel = 0.95f;
        if (const auto cycle = CycleSlideProgress(item))
        {
            const auto& state = std::any_cast<const PistolState&>(item.state);
            const float start = state.cycleStartedEmpty ? pistolSlideTravel : 0.0f;
            const float pull = ease((*cycle - cycleSlidePullProgress) / (cycleSlideRearProgress - cycleSlidePullProgress));
            const float remaining = std::clamp((cycleSlideStopProgress - *cycle) /
                                               (cycleSlideStopProgress - cycleSlideReleaseProgress), 0.0f, 1.0f);
            const float opening = start + (cycleSlideRearTravel - start) * pull;
            const float rest = item.charges == 0 ? pistolSlideTravel : 0.0f;
            return rest + (opening - rest) * remaining * remaining * remaining;
        }
        if (const auto clear = ClearJamProgress(item, def))
        {
            const float opening = jamTravel + (pistolSlideTravel - jamTravel) * ease((*clear - clearSlidePullProgress) / 0.23f);
            return opening * ease(1.0f - (*clear - clearSlideReleaseProgress) / 0.12f);
        }
        if (IsJammed(item))
            return jamTravel + JamReaction(item) * 0.60f;
        if (const auto reload = ReloadProgress(item, def))
            return PistolReloadSlideTravel(*reload, item.charges == 0);

        const float shotAge = def.stats.cooldownSeconds - item.cooldown;
        const float opening = ease(shotAge / 0.025f);
        // Once the last shot opens the slide, dry trigger pulls leave it locked.
        if (item.charges == 0)
            return pistolSlideTravel * opening;
        return pistolSlideTravel * opening * ease((0.135f - shotAge) / 0.085f);
    }
};

struct ShaperState
{
    bool charging = false;
    bool filling = false;
    float seconds = 0.0f;
};

struct ShaperParameters
{
    BlockId fillBlock;
    float chargeSeconds;
    int chargedSpanMultiplier;
};

class ShaperBehavior final : public IItemBehavior
{
    std::any MakeState() const override { return ShaperState{}; }
    unsigned StateVersion() const override { return 1; }

    bool WriteState(const ItemInstance& item, const ItemDef&, std::ostream& output) const override
    {
        const auto* state = std::any_cast<ShaperState>(&item.state);
        return state && static_cast<bool>(output << state->filling << ' ' << state->seconds);
    }

    bool ReadState(ItemInstance& item, const ItemDef& def, unsigned version, std::istream& input) const override
    {
        int filling = 0;
        float seconds = 0.0f;
        const auto& parameters = std::any_cast<const ShaperParameters&>(def.parameters);
        if (version != 1 || !(input >> filling >> seconds) || (filling != 0 && filling != 1) ||
            !std::isfinite(seconds) || seconds < 0.0f || seconds > parameters.chargeSeconds)
            return false;
        // Restore the stored charge, then wait for a fresh press before accepting hold or release.
        item.state = ShaperState{false, filling != 0, seconds};
        return true;
    }

    void OnUnequip(ItemInstance& item, const ItemDef& def, const ItemContext& context) const override
    {
        OnInputCancelled(item, def, context);
    }

    void OnInputCancelled(ItemInstance& item, const ItemDef&, const ItemContext&) const override
    {
        auto& state = std::any_cast<ShaperState&>(item.state);
        state.charging = false;
    }

    void OnPrimaryPress(ItemInstance& item, const ItemDef&, const ItemContext&) const override
    {
        auto& state = std::any_cast<ShaperState&>(item.state);
        state.charging = item.durability > 0 && item.cooldown <= 0.0f;
    }

    void OnPrimaryHold(ItemInstance& item, const ItemDef& def, const ItemContext&, float dt) const override
    {
        auto& state = std::any_cast<ShaperState&>(item.state);
        if (state.charging)
            state.seconds = std::min(state.seconds + dt, std::any_cast<const ShaperParameters&>(def.parameters).chargeSeconds);
    }

    void OnPrimaryRelease(ItemInstance& item, const ItemDef& def, const ItemContext& context) const override
    {
        auto& state = std::any_cast<ShaperState&>(item.state);
        if (!state.charging)
            return;
        const auto& parameters = std::any_cast<const ShaperParameters&>(def.parameters);
        const int multiplier = state.seconds >= parameters.chargeSeconds ? parameters.chargedSpanMultiplier : 1;
        const int span = std::min(context.maxSpan, context.buildSpan * multiplier);
        state.charging = false;
        state.seconds = 0.0f;
        context.EditBlock(item, def, state.filling ? parameters.fillBlock : BlockId::Air, span);
    }

    void OnSecondaryUse(ItemInstance& item, const ItemDef&, const ItemContext&) const override
    {
        auto& state = std::any_cast<ShaperState&>(item.state);
        if (!state.charging)
            state.filling = !state.filling;
    }

    void OnHitBlock(ItemInstance& item, const ItemDef& def, const ItemContext& context,
                    const ItemBlockHit&) const override
    {
        --item.durability;
        item.cooldown = def.stats.cooldownSeconds;
        if (context.playSound)
            context.playSound("shaper-edit");
    }

    std::string Status(const ItemInstance& item, const ItemDef& def) const override
    {
        const auto& state = std::any_cast<const ShaperState&>(item.state);
        const auto& parameters = std::any_cast<const ShaperParameters&>(def.parameters);
        const int charge = static_cast<int>(100.0f * state.seconds / parameters.chargeSeconds);
        char status[80]{};
        const char* mode = state.filling ? "Fill" : "Carve";
        if (state.charging || charge > 0)
            std::snprintf(status, sizeof(status), "%s %d%%   |   %d/%d", mode, charge, item.durability, def.maxDurability);
        else
            std::snprintf(status, sizeof(status), "%s   |   %d/%d", mode, item.durability, def.maxDurability);
        return status;
    }
};
}

ItemVoxel ItemVoxelGrid::At(int x, int y, int z) const
{
    return InsideGrid(x, y, z) ? cells[GridIndex(x, y, z)] : ItemVoxel{};
}

void ItemVoxelGrid::Set(int x, int y, int z, BlockId block, std::uint8_t shade)
{
    if (InsideGrid(x, y, z))
        cells[GridIndex(x, y, z)] = {block, shade};
}

ItemVoxelGrid MakePistolCartridge(bool loaded)
{
    ItemVoxelGrid model;
    constexpr std::uint8_t brass = cartridgePaintStart, rim = brass + 1, copper = brass + 2;
    PaintItemBox(model, {0, 0, 1}, {5, 1, 4}, rim);
    PaintItemBox(model, {1, 0, 0}, {4, 1, 5}, rim);
    PaintItemBox(model, {1, 1, 1}, {4, 7, 4}, brass);
    if (loaded)
    {
        PaintItemBox(model, {1, 7, 1}, {4, 9, 4}, copper);
        PaintItemBox(model, {2, 9, 1}, {3, 10, 4}, copper);
        PaintItemBox(model, {1, 9, 2}, {4, 10, 3}, copper);
        model.Set(2, 10, 2, BlockId::Stone, copper);
    }
    else
    {
        for (int y = 5; y < 7; ++y)
            model.Set(2, y, 2, BlockId::Air);
    }
    return model;
}

bool ItemContext::EditBlock(ItemInstance& instance, const ItemDef& def, BlockId block, int span) const
{
    if (!hit || !editVoxel)
        return false;
    const auto target = block == BlockId::Air ? std::optional<ItemBlockPosition>{hit->block} : hit->placement;
    if (!target || !editVoxel(*target, span, block))
        return false;
    def.behavior->OnHitBlock(instance, def, *this, *hit);
    return true;
}

bool ItemRegistry::Register(ItemDef definition)
{
    constexpr char idCharacters[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-";
    if (definition.id.empty() || definition.id.size() > maxItemIdLength ||
        definition.id.find_first_not_of(idCharacters) != std::string::npos ||
        definition.name.empty() || !definition.behavior || definition.maxStack < 1 ||
        definition.maxDurability < 0 || definition.stats.startingCharges < 0 ||
        (definition.physicalSize && (!std::isfinite(*definition.physicalSize) || *definition.physicalSize <= 0.0f)))
        return false;
    const ItemId id = definition.id;
    return definitions.try_emplace(id, std::move(definition)).second;
}

const ItemDef* ItemRegistry::Find(const ItemId& id) const
{
    const auto found = definitions.find(id);
    return found != definitions.end() ? &found->second : nullptr;
}

const ItemDef* ItemRegistry::FindBlock(BlockId block) const
{
    for (const auto& [id, def] : definitions)
        if (def.stats.placeBlock == block)
            return &def;
    return nullptr;
}

ItemInstance ItemRegistry::Create(const ItemId& id, int count) const
{
    const auto* definition = Find(id);
    if (!definition || count < 1)
        return {};
    return {id, std::min(count, definition->maxStack), definition->maxDurability, 0.0f,
            definition->stats.startingCharges, definition->behavior->MakeState()};
}

void RegisterSandboxItems(ItemRegistry& registry)
{
    const auto registerBlock = [&](const char* id, const char* name, BlockId block) {
        ItemVoxelGrid model;
        // Item rendering scales the model to fit. A single voxel gives each face one texture tile.
        model.Set(0, 0, 0, block);
        ItemStats stats;
        stats.placeBlock = block;
        registry.Register({id, name, model, 64, 0, {"block"}, stats, std::make_unique<PlacementBehavior>(), {}});
    };
    registerBlock("grass_block", "Grass", BlockId::Grass);
    registerBlock("dirt_bundle", "Dirt", BlockId::Dirt); // Existing saves use this ID.
    registerBlock("stone_block", "Stone", BlockId::Stone);
    registerBlock("glass_block", "Glass", BlockId::Glass);
    registerBlock("light_block", "Light block", BlockId::Light);
    registerBlock("workstation", "Workstation", BlockId::Workstation);

    ItemVoxelGrid shaper;
    for (int y = 0; y < 7; ++y)
        shaper.Set(1, y, 1, y < 3 ? BlockId::Dirt : BlockId::Stone);
    for (int x = 0; x < 6; ++x)
    {
        shaper.Set(x, 6, 1, x < 4 ? BlockId::Stone : BlockId::Light);
        if (x < 4)
            shaper.Set(x, 5, 1, BlockId::Stone);
    }
    registry.Register({"voxel_shaper", "Voxel shaper", shaper, 1, 120, {"tool", "charge"},
                       {0.22f}, std::make_unique<ShaperBehavior>(), ShaperParameters{BlockId::Stone, 0.75f, 2}, 60.0f,
                       {}, {}, {}, {}, Vector3{1.5f, 1.5f, 1.5f}});

    ItemVoxelGrid pickaxe;
    for (int y = 0; y < 7; ++y)
        pickaxe.Set(3, y, 1, BlockId::Dirt);
    for (int x = 0; x < 7; ++x)
        pickaxe.Set(x, 7 - (x == 0 || x == 6), 1, BlockId::Stone);
    registry.Register({"stone_pickaxe", "Stone pickaxe", pickaxe, 1, 96, {"tool", "mining"},
                       {0.0f, 0, MiningTool::Pickaxe, 1.7f}, std::make_unique<PickaxeBehavior>(), {}, 60.0f,
                       {}, {}, {}, {}, Vector3{3.5f, 1.4f, 1.5f}});

    ItemVoxelGrid pistol, pistolSlide;
    constexpr std::uint8_t frame = 72, slide = 110, grooves = 83, sight = 212;
    // The slide runs toward +X, with the grip stepping backward toward -X.
    PaintItemBox(pistolSlide, {1, 7, 6}, {15, 10, 9}, slide);
    PaintItemBox(pistolSlide, {15, 7, 6}, {16, 9, 9}, slide);
    pistolSlide.Set(15, 9, 7, BlockId::Stone, slide);
    for (int x : {2, 4, 12, 14})
        for (int z : {6, 8})
            PaintItemBox(pistolSlide, {x, 7, z}, {x + 1, 10, z + 1}, grooves);
    PaintItemBox(pistolSlide, {8, 9, 8}, {11, 10, 9}, grooves);
    for (int z : {6, 8})
    {
        PaintItemBox(pistolSlide, {1, 10, z}, {3, 11, z + 1}, frame);
        pistolSlide.Set(1, 10, z, BlockId::Stone, sight);
    }
    pistolSlide.Set(14, 10, 7, BlockId::Stone, sight);

    // Leave the dark muzzle detail on the frame as the outer slide retracts.
    PaintItemBox(pistol, {12, 7, 7}, {15, 9, 8}, 42);
    pistol.Set(14, 8, 7, BlockId::Stone, 25);
    for (int x = 12; x < 16; ++x)
        for (int y = 7; y < 9; ++y)
            pistolSlide.Set(x, y, 7, BlockId::Air);

    PaintItemBox(pistol, {2, 6, 6}, {14, 7, 9}, frame);
    PaintItemBox(pistol, {2, 4, 6}, {7, 6, 9}, frame);
    PaintItemBox(pistol, {1, 2, 6}, {6, 4, 9}, frame);
    PaintItemBox(pistol, {1, 1, 6}, {5, 2, 9}, frame);
    for (int z : {6, 8})
        for (int y = 2; y < 6; ++y)
            for (int x = 2; x <= 5; ++x)
                if ((x + y) % 2 == 0)
                    pistol.Set(x, y, z, BlockId::Stone, 61);

    PaintItemBox(pistol, {5, 3, 7}, {11, 4, 8}, frame);
    PaintItemBox(pistol, {10, 4, 7}, {12, 6, 8}, frame);
    ItemTriggerModel trigger{{}, {8.5f, 6.0f, 7.5f}};
    PaintItemBox(trigger.grid, {8, 4, 7}, {9, 6, 8}, 96);

    ItemVoxelGrid magazine;
    PaintItemBox(magazine, {1, 0, 6}, {5, 1, 9}, 61);
    PaintItemBox(magazine, {2, 1, 7}, {5, 4, 8}, 93);
    for (int y = 1; y < 4; ++y)
        for (int x = 2; x < 5; ++x)
            pistol.Set(x, y, 7, BlockId::Air);

    ItemStats pistolStats;
    pistolStats.cooldownSeconds = 0.28f;
    pistolStats.ammo = "pistol_ammo";
    pistolStats.magazineSize = 8;
    pistolStats.reloadSeconds = 1.12f;
    pistolStats.damage = 25;
    ItemDef pistolItem{"pistol", "Pistol", pistol, 1, legacyPistolDurability * pistolDurabilityMultiplier, {"ranged"}, pistolStats,
                       std::make_unique<PistolBehavior>(), {}, 60.0f, Vector3{15.0f, 8.5f, 7.5f}, magazine, pistolSlide,
                       Vector3{9.5f, 9.0f, 9.3f}, Vector3{3.35f, 3.5f, 8.1f}, Vector3{3.0f, 0.35f, 6.2f},
                       Vector3{4.2f, 2.7f, 6.2f}};
    pistolItem.trigger = std::move(trigger);
    registry.Register(std::move(pistolItem));

    ItemDef ammo{"pistol_ammo", "Pistol ammo", MakePistolCartridge(true), 64, 0, {"ammo"}, {},
                 std::make_unique<IItemBehavior>(), {}};
    ammo.physicalSize = 0.13f;
    registry.Register(std::move(ammo));

    ItemVoxelGrid bandage;
    PaintItemBox(bandage, {2, 3, 2}, {10, 8, 7}, 215);
    PaintItemBox(bandage, {2, 2, 3}, {10, 9, 6}, 227);
    PaintItemBox(bandage, {2, 4, 3}, {3, 7, 6}, 161);
    PaintItemBox(bandage, {9, 4, 3}, {10, 7, 6}, 161);
    PaintItemBox(bandage, {6, 2, 6}, {10, 3, 9}, 193);
    ItemStats bandageStats;
    bandageStats.healing = 35;
    bandageStats.useSeconds = 1.65f;
    ItemDef bandageItem{"bandage", "Bandage", bandage, 8, 0, {"medical"}, bandageStats,
                        std::make_unique<BandageBehavior>(), {}};
    bandageItem.physicalSize = 0.17f;
    registry.Register(std::move(bandageItem));
}

void TickItem(ItemInstance& instance, const ItemDef& definition, const ItemContext& context)
{
    instance.cooldown = std::max(0.0f, instance.cooldown - context.dt);
    definition.behavior->OnTick(instance, definition, context);
}

void UseItem(ItemInstance& instance, const ItemDef& definition, const ItemContext& context)
{
    const auto& behavior = *definition.behavior;
    if (context.input.reloadPressed)
        behavior.OnReload(instance, definition, context);
    if (context.input.primaryPressed)
    {
        behavior.OnPrimaryPress(instance, definition, context);
        if (context.entityHit && instance.count > 0)
            behavior.OnHitEntity(instance, definition, context, *context.entityHit);
    }
    if (context.input.primaryDown)
        behavior.OnPrimaryHold(instance, definition, context, context.dt);
    if (context.input.primaryReleased)
        behavior.OnPrimaryRelease(instance, definition, context);
    if (context.input.secondaryPressed)
        behavior.OnSecondaryUse(instance, definition, context);
}

ItemInstance* ItemInventory::Equipped()
{
    return slots[selected].count > 0 ? &slots[selected] : nullptr;
}

int ItemInventory::Count(const ItemId& id) const
{
    int count = 0;
    for (const auto& item : slots)
        if (item.id == id)
            count += item.count;
    return count;
}

int ItemInventory::Consume(const ItemId& id, int count)
{
    int consumed = 0;
    for (auto& item : slots)
    {
        if (consumed >= count)
            break;
        if (item.id == id && item.count > 0)
        {
            const int taken = std::min(item.count, count - consumed);
            item.count -= taken;
            consumed += taken;
            if (item.count == 0)
                item = {};
        }
    }
    return consumed;
}

void ItemInventory::Select(int slot, const ItemRegistry& registry, const ItemContext& context)
{
    if (slot < 0 || slot >= hotbarSlots || slot == selected)
        return;
    if (auto* item = Equipped())
    {
        const auto& def = *registry.Find(item->id);
        def.behavior->OnUnequip(*item, def, context);
    }
    selected = slot;
    if (auto* item = Equipped())
    {
        const auto& def = *registry.Find(item->id);
        def.behavior->OnEquip(*item, def, context);
    }
}

namespace
{
bool CanStack(const ItemInstance& a, const ItemInstance& b)
{
    return a.id == b.id && a.blockDivisions == b.blockDivisions && !a.state.has_value() && !b.state.has_value() &&
           a.durability == b.durability && a.charges == b.charges && a.cooldown == b.cooldown;
}
}

bool ItemInventory::Move(int source, int target, ItemTransfer transfer, const ItemRegistry& registry,
                         const ItemContext& context)
{
    if (source < 0 || target < 0 || source >= slotCount || target >= slotCount || source == target)
        return false;
    if (transfer == ItemTransfer::Swap && slots[source].count == 0)
        std::swap(source, target);
    const bool split = transfer == ItemTransfer::Split;
    auto& from = slots[source];
    auto& to = slots[target];
    const auto* def = registry.Find(from.id);
    if (!def || from.count <= 0 || (split && (from.count < 2 || from.state.has_value())))
        return false;

    const bool empty = to.count == 0;
    const bool merge = transfer != ItemTransfer::Swap && !empty && CanStack(from, to);
    const int quantity = split ? from.count / 2 + from.count % 2 : from.count;
    const int amount = merge ? std::min(quantity, def->maxStack - to.count) : quantity;
    if (amount <= 0 || (split && !empty && !merge))
        return false;

    ItemInstance half;
    if (split && empty)
        half = from;

    // Only a move or swap of the actual equipped item changes its lifecycle.
    const bool swap = !empty && !merge;
    const bool changesEquipment = (selected == source && (swap || amount == from.count)) ||
                                  (selected == target && (swap || empty));
    if (changesEquipment)
        if (auto* item = Equipped())
        {
            const auto& equipped = *registry.Find(item->id);
            equipped.behavior->OnUnequip(*item, equipped, context);
        }

    if (swap)
        std::swap(from, to);
    else if (empty && !split)
    {
        to = std::move(from);
        from = {};
    }
    else
    {
        if (empty)
        {
            to = std::move(half);
            to.count = 0;
        }
        to.count += amount;
        from.count -= amount;
        if (from.count == 0)
            from = {};
    }

    if (changesEquipment)
        if (auto* item = Equipped())
        {
            const auto& equipped = *registry.Find(item->id);
            equipped.behavior->OnEquip(*item, equipped, context);
        }
    return true;
}

bool ItemInventory::PickUp(ItemInstance& item, const ItemDef& definition)
{
    const int initial = item.count;
    for (int i = 0; i < slotCount && item.count > 0; ++i)
    {
        auto& slot = slots[i];
        if (slot.count > 0 && CanStack(slot, item))
        {
            const int amount = std::min(item.count, definition.maxStack - slot.count);
            slot.count += amount;
            item.count -= amount;
        }
    }
    for (int i = 0; i < slotCount && item.count > 0; ++i)
        if (slots[i].count == 0)
        {
            slots[i] = std::move(item);
            item = {};
        }
    return item.count != initial;
}
