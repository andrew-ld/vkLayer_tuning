// vkt_instance.cpp -- synchronized per-instance registry and wait-free device lookup.
#include "vkt_instance.h"

#include <algorithm>
#include <atomic>
#include <ranges>
#include <shared_mutex>
#include <vector>

#include "vkt_util_containers.h"
#include "vkt_util_lock.h"
#include "vkt_util_vk.h"

namespace vktuning {

namespace {

struct InstancesLock {};
TaggedMutex<InstancesLock, std::shared_mutex> g_instanceMtx;
std::vector<std::unique_ptr<LayerInstance>> g_instances VKT_GUARDED_BY(g_instanceMtx);

struct DeviceSlot {
    std::atomic<DeviceState*> ds{nullptr};
};

HandleRegistry<DeviceKey, DeviceSlot, 64>& devRegistry() {
    static HandleRegistry<DeviceKey, DeviceSlot, 64> reg;
    return reg;
}

struct PhysSlot {
    std::atomic<LayerInstance*> li{nullptr};
};

HandleRegistry<PhysDeviceKey, PhysSlot, 32>& physRegistry() {
    static HandleRegistry<PhysDeviceKey, PhysSlot, 32> reg;
    return reg;
}

void registerDevice(VkDevice device, DeviceState* ds) {
    if (device == VK_NULL_HANDLE || !ds) return;
    devRegistry().insert(
        keyOf(device),
        [ds](DeviceSlot& s) {
            s.ds.store(ds, std::memory_order_relaxed);
            return true;
        },
        [ds](DeviceSlot& s) { s.ds.store(ds, std::memory_order_relaxed); });
}

void unregisterDevice(VkDevice device) {
    if (device == VK_NULL_HANDLE) return;
    devRegistry().eraseKey(keyOf(device),
                           [](DeviceSlot& s) { s.ds.store(nullptr, std::memory_order_relaxed); });
}

LayerInstance* findInstanceLocked(VkInstance instance) VKT_REQUIRES_SHARED(g_instanceMtx) {
    if (instance == VK_NULL_HANDLE)
        return g_instances.empty() ? nullptr : g_instances.front().get();
    auto it =
        std::ranges::find_if(g_instances, [&](const auto& li) { return li->instance == instance; });
    return it == g_instances.end() ? nullptr : it->get();
}

} // namespace

void linkInstance(std::unique_ptr<LayerInstance> li) {
    TaggedLock lk(g_instanceMtx);
    g_instances.push_back(std::move(li));
}

std::unique_ptr<LayerInstance> unlinkInstance(VkInstance instance) {
    std::unique_ptr<LayerInstance> out;
    {
        TaggedLock lk(g_instanceMtx);
        auto it = std::ranges::find_if(g_instances,
                                       [&](const auto& li) { return li->instance == instance; });
        if (it == g_instances.end()) return nullptr;
        out = std::move(*it);
        g_instances.erase(it);
    }
    for (const DevicePtr& d : *out->devices.lock())
        unregisterDevice(d->device);
    LayerInstance* rawLi = out.get();
    physRegistry().eraseIf(
        [rawLi](PhysDeviceKey, const PhysSlot& s) {
            return s.li.load(std::memory_order_relaxed) == rawLi;
        },
        [](PhysSlot& s) { s.li.store(nullptr, std::memory_order_relaxed); });
    return out;
}

LayerInstance* findInstance(VkInstance instance) {
    if (instance == VK_NULL_HANDLE) return nullptr;
    TaggedSharedLock lk(g_instanceMtx);
    return findInstanceLocked(instance);
}

InstanceDispatch instanceDispatchFor(VkInstance instance) {
    TaggedSharedLock lk(g_instanceMtx);
    const LayerInstance* li = findInstanceLocked(instance);
    if (!li) return {};
    return {li->nextGIPA, li->nextPDPA, li->cfg.anyEnabled()};
}

void addDevice(LayerInstance& li, DevicePtr ds) {
    if (!ds) return;
    VkDevice handle = ds->device;
    DeviceState* raw = ds.get();
    li.devices.lock()->push_back(std::move(ds));
    registerDevice(handle, raw);
}

DevicePtr takeDevice(VkDevice device) {
    if (device == VK_NULL_HANDLE) return nullptr;
    unregisterDevice(device);
    TaggedSharedLock ilk(g_instanceMtx);
    for (const auto& li : g_instances) {
        auto devs = li->devices.lock();
        auto it = std::ranges::find_if(
            *devs, [&](const DevicePtr& owned) { return owned->device == device; });
        if (it == devs->end()) continue;
        DevicePtr owned = std::move(*it);
        devs->erase(it);
        return owned;
    }
    return nullptr;
}

DeviceState* findDevice(VkDevice device) {
    if (device == VK_NULL_HANDLE) return nullptr;
    DeviceState* out = nullptr;
    return devRegistry().find(keyOf(device),
                              [&](const DeviceSlot& s) {
                                  out = s.ds.load(std::memory_order_relaxed);
                                  return out != nullptr;
                              })
               ? out
               : nullptr;
}

void registerPhysicalDevice(VkPhysicalDevice physicalDevice, LayerInstance& li) {
    if (physicalDevice == VK_NULL_HANDLE) return;
    LayerInstance* raw = &li;
    physRegistry().insert(
        keyOf(physicalDevice),
        [raw](PhysSlot& s) {
            s.li.store(raw, std::memory_order_relaxed);
            return true;
        },
        [raw](PhysSlot& s) { s.li.store(raw, std::memory_order_relaxed); });
}

LayerInstance* instanceOfPhysicalDevice(VkPhysicalDevice physicalDevice) {
    if (physicalDevice == VK_NULL_HANDLE) return nullptr;
    LayerInstance* cached = nullptr;
    if (physRegistry().find(keyOf(physicalDevice), [&](const PhysSlot& s) {
            cached = s.li.load(std::memory_order_relaxed);
            return cached != nullptr;
        }))
        return cached;

    TaggedSharedLock ilk(g_instanceMtx);
    for (const auto& li : g_instances) {
        auto enumerate = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
            li->nextGIPA(li->instance, "vkEnumeratePhysicalDevices"));
        if (!enumerate) continue;
        const auto found = vkEnumerate<VkPhysicalDevice>(
            [&](uint32_t* n, VkPhysicalDevice* p) { return enumerate(li->instance, n, p); });
        if (!found) continue;
        if (std::ranges::contains(*found, physicalDevice)) {
            registerPhysicalDevice(physicalDevice, *li);
            return li.get();
        }
    }
    return nullptr;
}

} // namespace vktuning
