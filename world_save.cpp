#include "world_save.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <locale>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

namespace
{
constexpr char magic[] = "VOXEL_WORLD";
constexpr int version = 10;
constexpr int legacyHotbarSlots = 3;
constexpr int legacyBackpackSlots = 24;
constexpr char branch = 'x';
constexpr std::size_t maxItemStateBytes = 64 * 1024;
static_assert(blockMaterials.size() <= 10);

// Leave room for chunk/voxel conversions, neighboring columns and streaming arithmetic.
int CoordinateLimit(int divisions)
{
    return std::numeric_limits<int>::max() / 4 / divisions;
}

bool InRange(float value, float limit)
{
    return std::isfinite(value) && value >= -limit && value <= limit;
}

bool ValidPlayer(const SavedPlayer& player, int divisions)
{
    const float limit = static_cast<float>(CoordinateLimit(divisions));
    const auto [x, y, z] = player.eye;
    const auto [dx, dy, dz] = player.forward;
    const float lengthSquared = dx * dx + dy * dy + dz * dz;
    return InRange(x, limit) && InRange(y, limit) && InRange(z, limit) &&
           lengthSquared > 0.99f && lengthSquared < 1.01f && std::abs(dy) < 1.0f;
}

void WriteCell(std::ostream& output, const VoxelCell& cell)
{
    if (!cell.children)
    {
        output.put(static_cast<char>('0' + static_cast<unsigned>(cell.block)));
        return;
    }
    output.put(branch);
    for (const auto& child : cell.children->cells)
        WriteCell(output, child);
}

bool ReadCell(std::istream& input, int span, VoxelCell& cell)
{
    const int token = input.get();
    if (token >= '0' && token < '0' + static_cast<int>(blockMaterials.size()))
    {
        cell.block = static_cast<BlockId>(token - '0');
        return true;
    }
    if (token != branch || span == 1)
        return false;

    auto children = std::make_shared<Octants>();
    for (auto& child : children->cells)
        if (!ReadCell(input, span / 2, child))
            return false;
    cell.children = std::move(children);
    return true;
}

bool ValidItem(const ItemInstance& item, const ItemDef& def, int divisions)
{
    return item.count > 0 && item.count <= def.maxStack && item.durability >= 0 &&
           item.durability <= def.maxDurability && item.charges >= 0 &&
           (def.stats.magazineSize == 0 || item.charges <= def.stats.magazineSize) &&
           std::isfinite(item.cooldown) && item.cooldown >= 0.0f &&
           item.blockDivisions >= 1 && item.blockDivisions <= divisions &&
           (item.blockDivisions & (item.blockDivisions - 1)) == 0 &&
           (def.stats.placeBlock || item.blockDivisions == 1);
}

bool ValidDrop(const ItemDrop& drop, std::uint64_t nextId, float limit)
{
    return drop.id != 0 && drop.id < nextId &&
           InRange(drop.position.x, limit) && InRange(drop.position.y, limit) && InRange(drop.position.z, limit) &&
           std::isfinite(drop.fallSpeed) && drop.fallSpeed >= 0.0f;
}

bool WriteItem(std::ostream& output, const ItemRegistry& registry, const ItemInstance& item, int divisions)
{
    const auto* def = registry.Find(item.id);
    if (!def || !ValidItem(item, *def, divisions))
        return false;

    std::ostringstream state;
    state.imbue(std::locale::classic());
    state.precision(std::numeric_limits<float>::max_digits10);
    if (!def->behavior->WriteState(item, *def, state) || !state)
        return false;
    const auto payload = state.str();
    if (payload.size() > maxItemStateBytes)
        return false;
    output << item.id << ' ' << item.count << ' ' << item.durability << ' ' << item.cooldown << ' ' << item.charges
           << ' ' << item.blockDivisions << ' ' << def->behavior->StateVersion() << ' ' << payload.size() << ' ';
    output.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    return static_cast<bool>(output.put('\n'));
}

bool ReadItem(std::istream& input, const ItemRegistry& registry, ItemInstance& item, int divisions, int fileVersion)
{
    unsigned stateVersion = 0;
    std::size_t stateBytes = 0;
    input.width(maxItemIdLength + 1);
    input >> item.id >> item.count >> item.durability >> item.cooldown >> item.charges;
    if (fileVersion >= 7)
        input >> item.blockDivisions;
    input >> stateVersion >> stateBytes;
    const auto* def = registry.Find(item.id);
    if (!input || !def || !ValidItem(item, *def, divisions) || stateBytes > maxItemStateBytes || input.get() != ' ')
        return false;
    std::string payload(stateBytes, '\0');
    if (!input.read(payload.data(), static_cast<std::streamsize>(stateBytes)) || input.get() != '\n')
        return false;
    std::istringstream state(std::move(payload));
    state.imbue(std::locale::classic());
    item.state = def->behavior->MakeState();
    if (!def->behavior->ReadState(item, *def, stateVersion, state) || state.fail())
        return false;
    state >> std::ws;
    return state.eof() && !state.bad();
}

bool WriteWorldItems(std::ostream& output, const ItemRegistry& registry, const WorldItems& items, int divisions)
{
    const auto& inventory = items.inventory;
    if (inventory.selected < 0 || inventory.selected >= ItemInventory::hotbarSlots || items.nextDropId == 0)
        return false;
    const auto entries = std::count_if(inventory.slots.begin(), inventory.slots.end(),
                                       [](const ItemInstance& item) { return item.count != 0; });
    output << "ITEMS " << inventory.selected << ' ' << items.nextDropId << ' ' << entries << ' ' << items.drops.size() << '\n';
    for (int slot = 0; slot < ItemInventory::slotCount; ++slot)
        if (inventory.slots[slot].count != 0)
        {
            output << slot << ' ';
            if (!WriteItem(output, registry, inventory.slots[slot], divisions))
                return false;
        }
    std::set<std::uint64_t> ids;
    for (const auto& drop : items.drops)
    {
        if (!ValidDrop(drop, items.nextDropId, static_cast<float>(CoordinateLimit(divisions))) ||
            !ids.insert(drop.id).second)
            return false;
        output << drop.id << ' ' << drop.position.x << ' ' << drop.position.y << ' ' << drop.position.z
               << ' ' << drop.fallSpeed << ' ' << drop.waitForPickupExit << ' ';
        if (!WriteItem(output, registry, drop.item, divisions))
            return false;
    }
    return static_cast<bool>(output);
}

bool ReadWorldItems(std::istream& input, const ItemRegistry& registry, WorldItems& items, int divisions, int fileVersion)
{
    const bool legacy = fileVersion < 4;
    const int hotbarSlots = legacy ? legacyHotbarSlots : ItemInventory::hotbarSlots;
    const int slotCount = fileVersion == 2 ? legacyHotbarSlots :
                          legacy ? legacyHotbarSlots + legacyBackpackSlots : ItemInventory::slotCount;
    const int firstSlot = legacy ? 1 : 0;
    char label[6]{};
    int slots = 0;
    std::uint64_t drops = 0;
    input.width(sizeof(label));
    if (!(input >> label >> items.inventory.selected >> items.nextDropId >> slots >> drops) ||
        std::string_view(label) != "ITEMS" || items.inventory.selected < 0 ||
        items.inventory.selected >= hotbarSlots || items.nextDropId == 0 ||
        slots < 0 || slots > slotCount - firstSlot || drops >= items.nextDropId)
        return false;
    for (int i = 0; i < slots; ++i)
    {
        int slot = 0;
        if (!(input >> slot) || slot < firstSlot || slot >= slotCount)
            return false;
        if (legacy && slot >= legacyHotbarSlots)
            slot += ItemInventory::hotbarSlots - legacyHotbarSlots;
        auto& item = items.inventory.slots[slot];
        if (item.count != 0 || !ReadItem(input, registry, item, divisions, fileVersion))
            return false;
    }
    std::set<std::uint64_t> ids;
    for (std::uint64_t i = 0; i < drops; ++i)
    {
        ItemDrop drop{};
        int waitForPickupExit = 0;
        if (!(input >> drop.id >> drop.position.x >> drop.position.y >> drop.position.z >> drop.fallSpeed) ||
            (fileVersion >= 5 && (!(input >> waitForPickupExit) || (waitForPickupExit != 0 && waitForPickupExit != 1))) ||
            !ValidDrop(drop, items.nextDropId, static_cast<float>(CoordinateLimit(divisions))) ||
            !ids.insert(drop.id).second || !ReadItem(input, registry, drop.item, divisions, fileVersion))
            return false;
        drop.waitForPickupExit = waitForPickupExit != 0;
        items.drops.push_back(std::move(drop));
    }
    return true;
}
}

LoadWorldResult ReadWorldSave(const std::filesystem::path& path, const ItemRegistry& registry, WorldSave& save)
{
    std::error_code error;
    const auto status = std::filesystem::status(path, error);
    if (status.type() == std::filesystem::file_type::not_found)
        return LoadWorldResult::Missing;
    if (error || !std::filesystem::is_regular_file(status))
        return LoadWorldResult::IoError;

    std::ifstream input(path, std::ios::binary);
    if (!input)
        return LoadWorldResult::IoError;
    input.imbue(std::locale::classic());
    WorldSave loaded;
    try
    {
        char signature[sizeof(magic)]{};
        int fileVersion = 0, flying = 0, flat = 0;
        std::uint64_t seed = 0, count = 0;
        input.width(sizeof(signature));
        input >> signature >> fileVersion >> seed >> loaded.divisions;
        if (fileVersion >= 9)
            input >> flat;
        auto& [eye, forward, flyingMode] = loaded.player;
        input >> eye.x >> eye.y >> eye.z >> forward.x >> forward.y >> forward.z >> flying >> count;
        if (!input || std::string_view(signature) != magic || fileVersion < 1 || fileVersion > version ||
            seed > std::numeric_limits<std::uint32_t>::max() || (flying != 0 && flying != 1) ||
            (flat != 0 && flat != 1) ||
            loaded.divisions < 1 || loaded.divisions > maxDivisions ||
            (loaded.divisions & (loaded.divisions - 1)) != 0 || !ValidPlayer(loaded.player, loaded.divisions))
            return LoadWorldResult::Invalid;
        flyingMode = flying == 1;
        loaded.needsStarterPickaxe = fileVersion < 6;
        loaded.needsStarterWorkstation = fileVersion < 8;
        loaded.flatTerrain = flat != 0;
        loaded.needsStarterPistol = fileVersion < 9;
        loaded.needsPracticeCover = fileVersion < 10 || !loaded.flatTerrain;
        loaded.seed = static_cast<std::uint32_t>(seed);

        const int limit = CoordinateLimit(loaded.divisions) / chunkSize;
        for (std::uint64_t i = 0; i < count; ++i)
        {
            EditKey key{};
            auto& [x, z, layer, local] = key;
            VoxelCell cell;
            if (!(input >> x >> z >> layer >> local) || x < -limit || x > limit || z < -limit || z > limit ||
                layer < 0 || layer >= chunksY || local < 0 || local >= chunkVolume ||
                !ReadCell(input >> std::ws, loaded.divisions, cell) ||
                !loaded.edits.emplace(key, std::move(cell)).second)
                return LoadWorldResult::Invalid;
        }
        if (fileVersion >= 2 && !ReadWorldItems(input, registry, loaded.items.emplace(),
                                                 loaded.divisions, fileVersion))
            return LoadWorldResult::Invalid;
        char end[4]{};
        input.width(sizeof(end));
        if (!(input >> end) || std::string_view(end) != "END")
            return LoadWorldResult::Invalid;
        input >> std::ws;
        if (!input.eof() || input.bad())
            return LoadWorldResult::Invalid;
    }
    catch (const std::bad_alloc&)
    {
        return LoadWorldResult::IoError;
    }
    save = std::move(loaded);
    return LoadWorldResult::Loaded;
}

bool WriteWorldSave(const std::filesystem::path& path, int divisions, std::uint32_t seed,
                    const SavedPlayer& player, const EditJournal& edits, const ItemRegistry& registry,
                    const WorldItems& items, bool flatTerrain)
{
    if (!ValidPlayer(player, divisions))
        return false;
    std::error_code error;
    const auto parent = path.parent_path();
    if (!parent.empty())
        std::filesystem::create_directories(parent, error);
    if (error)
        return false;

    // Stage alongside the destination so promotion is an atomic rename on the same volume.
    const auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();
    auto staging = path;
    staging += ".tmp-" + std::to_string(timestamp);
    if (!std::filesystem::create_directory(staging, error))
        return false;
    const auto temporary = staging / "world";
    std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
    output.imbue(std::locale::classic());
    output.precision(std::numeric_limits<float>::max_digits10);
    output << magic << ' ' << version << '\n' << seed << ' ' << divisions << ' ' << flatTerrain << '\n'
           << player.eye.x << ' ' << player.eye.y << ' ' << player.eye.z << '\n'
           << player.forward.x << ' ' << player.forward.y << ' ' << player.forward.z << ' ' << player.flying
           << '\n' << edits.size() << '\n';
    for (const auto& [key, cell] : edits)
    {
        const auto [x, z, layer, local] = key;
        output << x << ' ' << z << ' ' << layer << ' ' << local << ' ';
        WriteCell(output, cell);
        output.put('\n');
        if (!output)
            break;
    }
    try
    {
        if (output && WriteWorldItems(output, registry, items, divisions))
            output << "END\n";
        else
            output.setstate(std::ios::failbit);
    }
    catch (const std::bad_alloc&)
    {
        output.setstate(std::ios::failbit);
    }
    output.close();
    if (output)
        std::filesystem::rename(temporary, path, error);
    const bool saved = output && !error;
    std::error_code cleanupError;
    std::filesystem::remove(temporary, cleanupError);
    std::filesystem::remove(staging, cleanupError);
    return saved;
}
