#pragma once

#include <any>
#include <array>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "block_material.h"
#include "raylib.h"

struct ItemVoxel
{
    BlockId block = BlockId::Air;
    std::uint8_t shade = 0; // Zero uses the block texture. The high three values index cartridge colors.
};

inline constexpr std::array<Color, 3> cartridgeColors{{
    {132, 105, 66, 255}, {100, 78, 49, 255}, {122, 93, 75, 255}
}};
inline constexpr std::uint8_t cartridgePaintStart = 256 - cartridgeColors.size();

struct ItemVoxelGrid
{
    static constexpr int side = 16;
    std::array<ItemVoxel, side * side * side> cells{};
    ItemVoxel At(int x, int y, int z) const;
    void Set(int x, int y, int z, BlockId block, std::uint8_t shade = 0);
};

ItemVoxelGrid MakePistolCartridge(bool loaded);

using ItemId = std::string;
inline constexpr float magazineSeatProgress = 0.67f;
inline constexpr float reloadSlidePullProgress = 0.75f;
inline constexpr float reloadSlidePushProgress = 0.83f;
inline constexpr float reloadSlideCloseProgress = 0.94f;
inline constexpr float pistolSlideTravel = 2.4f; // Model voxels along the local X axis.
inline constexpr float cycleSlideRearTravel = pistolSlideTravel + 0.75f;
inline constexpr float cycleSlidePullProgress = 0.27f;
inline constexpr float cycleSlideRearProgress = 0.54f;
inline constexpr float cycleSlideReleaseProgress = 0.72f;
inline constexpr float cycleSlideStopProgress = 0.79f;
float PistolReloadSlideTravel(float progress, bool empty);
inline constexpr float clearSlidePullProgress = 0.25f;
inline constexpr float clearSlideReleaseProgress = 0.76f;
using ItemBlockPosition = std::array<int, 3>;

struct ItemBlockHit
{
    ItemBlockPosition block;
    std::optional<ItemBlockPosition> placement;
};

struct ItemEntityHit
{
    std::uint64_t id;
    Vector3 point;
};

struct ItemInput
{
    bool primaryPressed = false;
    bool primaryDown = false;
    bool primaryReleased = false;
    bool secondaryPressed = false;
    bool reloadPressed = false;
};

struct ItemInstance
{
    ItemId id;
    int count = 0;
    int durability = 0;
    float cooldown = 0.0f;
    int charges = 0;
    std::any state;
    int blockDivisions = 1; // One item places a cube with side 1 / blockDivisions.
};

struct ItemDrop
{
    std::uint64_t id;
    ItemInstance item;
    Vector3 position;
    float fallSpeed = 0.0f;
    bool waitForPickupExit = false;
};

struct ItemContext;
struct ItemDef;

class IItemBehavior
{
public:
    virtual ~IItemBehavior() = default;
    virtual std::any MakeState() const { return {}; }
    virtual unsigned StateVersion() const { return 0; }
    virtual bool WriteState(const ItemInstance& item, const ItemDef&, std::ostream&) const
    {
        return !item.state.has_value();
    }
    virtual bool ReadState(ItemInstance& item, const ItemDef&, unsigned version, std::istream&) const
    {
        return version == 0 && !item.state.has_value();
    }
    virtual void OnEquip(ItemInstance&, const ItemDef&, const ItemContext&) const {}
    virtual void OnUnequip(ItemInstance&, const ItemDef&, const ItemContext&) const {}
    virtual void OnPrimaryPress(ItemInstance&, const ItemDef&, const ItemContext&) const {}
    virtual void OnPrimaryHold(ItemInstance&, const ItemDef&, const ItemContext&, float) const {}
    virtual void OnPrimaryRelease(ItemInstance&, const ItemDef&, const ItemContext&) const {}
    virtual void OnInputCancelled(ItemInstance&, const ItemDef&, const ItemContext&) const {}
    virtual void OnSecondaryUse(ItemInstance&, const ItemDef&, const ItemContext&) const {}
    virtual void OnReload(ItemInstance&, const ItemDef&, const ItemContext&) const {}
    virtual void OnTick(ItemInstance&, const ItemDef&, const ItemContext&) const {}
    virtual void OnHitEntity(ItemInstance&, const ItemDef&, const ItemContext&, const ItemEntityHit&) const {}
    virtual void OnHitBlock(ItemInstance&, const ItemDef&, const ItemContext&, const ItemBlockHit&) const {}
    virtual void OnDrop(ItemInstance&, const ItemDef&, const ItemContext&) const {}
    virtual std::string Status(const ItemInstance&, const ItemDef&) const { return {}; }
    virtual std::optional<float> ReloadProgress(const ItemInstance&, const ItemDef&) const { return std::nullopt; }
    virtual std::optional<float> ClearJamProgress(const ItemInstance&, const ItemDef&) const { return std::nullopt; }
    virtual std::optional<float> CycleSlideProgress(const ItemInstance&) const { return std::nullopt; }
    virtual bool IsJammed(const ItemInstance&) const { return false; }
    virtual float JamReaction(const ItemInstance&) const { return 0.0f; }
    virtual std::optional<float> BandageProgress(const ItemInstance&, const ItemDef&) const { return std::nullopt; }
    virtual float SlideTravel(const ItemInstance&, const ItemDef&) const { return 0.0f; }
    virtual float TriggerPull(const ItemInstance&) const { return 0.0f; }
};

struct ItemStats
{
    float cooldownSeconds = 0.0f;
    int startingCharges = 0;
    MiningTool miningTool = MiningTool::Hand;
    float miningSpeed = 0.0f; // Positive enables hold-to-mine.
    std::optional<BlockId> placeBlock;
    ItemId ammo;
    int magazineSize = 0;
    float reloadSeconds = 0.0f;
    int damage = 0;
    int healing = 0;
    float useSeconds = 0.0f;
};

struct ItemTriggerModel
{
    ItemVoxelGrid grid;
    Vector3 pivot; // In model voxel coordinates.
};

struct ItemDef
{
    ItemId id;
    std::string name;
    ItemVoxelGrid model;
    int maxStack = 1;
    int maxDurability = 0;
    std::vector<std::string> tags;
    ItemStats stats;
    std::unique_ptr<const IItemBehavior> behavior;
    std::any parameters;
    float heldYawDegrees = 0.0f;
    std::optional<Vector3> muzzle; // Attachment point in model voxel coordinates.
    std::optional<ItemVoxelGrid> magazine; // Authored in the same coordinates as the item.
    std::optional<ItemVoxelGrid> slide;
    std::optional<Vector3> casingPort; // Attachment point on the side of the model.
    std::optional<Vector3> handGrip; // Right hand contact in model voxel coordinates.
    std::optional<Vector3> magazineGrip;
    std::optional<Vector3> supportGrip;
    std::optional<float> physicalSize; // Longest side in world units for held and dropped models.
    std::optional<ItemTriggerModel> trigger;
};

struct ItemContext
{
    std::uint64_t ownerId = 0;
    Ray aim{};
    std::optional<ItemBlockHit> hit;
    std::optional<ItemEntityHit> entityHit;
    float dt = 0.0f;
    int buildSpan = 1;
    int maxSpan = 1;
    ItemInput input;
    std::function<bool(ItemBlockPosition, int, BlockId)> editVoxel;
    std::function<bool(ItemInstance, Vector3)> spawnDrop;
    std::function<void(std::string_view)> playSound;
    std::function<int(const ItemId&)> reserveAmmo;
    std::function<int(const ItemId&, int)> consumeAmmo;
    std::function<bool(const ItemId&)> returnRound;
    std::function<void()> fireShot;
    std::function<bool(int chancePer10000)> rollPistolJam;
    std::function<bool()> canHeal;
    std::function<int(int)> healOwner;

    bool EditBlock(ItemInstance& instance, const ItemDef& def, BlockId block, int span) const;
};

class ItemRegistry
{
public:
    bool Register(ItemDef definition);
    const ItemDef* Find(const ItemId& id) const;
    const ItemDef* FindBlock(BlockId block) const;
    ItemInstance Create(const ItemId& id, int count = 1) const;
    const auto& Definitions() const { return definitions; }

private:
    std::map<ItemId, ItemDef> definitions;
};

void RegisterSandboxItems(ItemRegistry& registry);
void TickItem(ItemInstance& instance, const ItemDef& definition, const ItemContext& context);
void UseItem(ItemInstance& instance, const ItemDef& definition, const ItemContext& context);

enum class ItemTransfer { Move, Split, Swap };

class ItemInventory
{
public:
    static constexpr int hotbarSlots = 6;
    static constexpr int backpackColumns = 8;
    static constexpr int backpackRows = 3;
    static constexpr int slotCount = hotbarSlots + backpackColumns * backpackRows;
    std::array<ItemInstance, slotCount> slots;
    int selected = 0;

    void Select(int slot, const ItemRegistry& registry, const ItemContext& context);
    ItemInstance* Equipped();
    bool PickUp(ItemInstance& item, const ItemDef& definition);
    bool Move(int source, int target, ItemTransfer transfer, const ItemRegistry& registry, const ItemContext& context);
    int Count(const ItemId& id) const;
    int Consume(const ItemId& id, int count);
};

struct WorldItems
{
    ItemInventory inventory;
    std::list<ItemDrop> drops;
    std::uint64_t nextDropId = 1;
};

inline constexpr int maxItemIdLength = 63;
