// vkt_util_vk.h -- Vulkan handle, flag, extension, and pNext chain helpers.
#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>
#include <vulkan/vulkan.h>

#include "vkt_util.h"
#include "vkt_util_containers.h"

namespace vktuning {

template <typename T>
concept VkHandle = std::is_pointer_v<T> || std::same_as<T, uint64_t>;
template <typename T>
concept VkStruct = std::is_standard_layout_v<T> && requires(T t) {
    { t.sType } -> std::convertible_to<VkStructureType>;
    { t.pNext };
};
template <typename T>
concept VkExtCreateInfo = requires(T t) {
    t.enabledExtensionCount;
    t.ppEnabledExtensionNames;
};
template <typename T>
concept VkFlagBit = std::is_enum_v<T>;

// Combines unscoped Vulkan Vk*FlagBits enumerators without signed bitwise operations.
[[nodiscard]] constexpr uint32_t vkFlags(VkFlagBit auto... bits) {
    return (static_cast<uint32_t>(bits) | ...);
}

using MemoryKey = HandleKey<VkDeviceMemory>;
using BufferKey = HandleKey<VkBuffer>;
using ImageKey = HandleKey<VkImage>;
using FenceKey = HandleKey<VkFence>;
using SwapchainKey = HandleKey<VkSwapchainKHR>;
using SurfaceKey = HandleKey<VkSurfaceKHR>;
using DeviceKey = HandleKey<VkDevice>;
using PhysDeviceKey = HandleKey<VkPhysicalDevice>;
using QueueKey = HandleKey<VkQueue>;

struct ClockSlot {
    uint32_t value = 0;
    constexpr bool operator==(const ClockSlot&) const = default;
};

template <VkHandle T> [[nodiscard]] inline HandleKey<T> keyOf(T handle) noexcept {
    if constexpr (std::is_pointer_v<T>)
        return HandleKey<T>{reinterpret_cast<uintptr_t>(handle)};
    else
        return HandleKey<T>{handle};
}

template <VkStruct T = VkBaseInStructure>
[[nodiscard]] inline const T* findPNext(const void* pNext, VkStructureType sType) {
    for (const auto* p = static_cast<const VkBaseInStructure*>(pNext); p; p = p->pNext) {
        if (p->sType == sType) return reinterpret_cast<const T*>(p);
    }
    return nullptr;
}

template <typename T, typename CallFn>
    requires std::is_invocable_r_v<VkResult, CallFn, uint32_t*, T*>
[[nodiscard]] inline std::optional<std::vector<T>> vkEnumerate(CallFn&& call) {
    uint32_t count = 0;
    if (call(&count, nullptr) != VK_SUCCESS || count == 0) return std::nullopt;
    std::vector<T> out(count);
    if (call(&count, out.data()) != VK_SUCCESS) return std::nullopt;
    out.resize(count);
    if (out.empty()) return std::nullopt;
    return out;
}

enum class ExtPreference : uint8_t { CoreFirst, ExtFirst };

template <FunctionPointer Fn>
[[nodiscard]] inline Fn pickCoreOrExt(Fn coreFn, Fn extFn, ExtPreference pref) {
    return (pref == ExtPreference::ExtFirst) ? (extFn ? extFn : coreFn) : (coreFn ? coreFn : extFn);
}

[[nodiscard]] inline std::span<const char* const> extSpan(const char* const* exts, uint32_t count) {
    return exts ? std::span<const char* const>(exts, count) : std::span<const char* const>{};
}

[[nodiscard]] inline bool hasExtName(std::span<const char* const> exts, std::string_view target) {
    return std::ranges::any_of(exts, [target](const char* ext) {
        return ext != nullptr && std::string_view(ext) == target;
    });
}

[[nodiscard]] inline bool hasExtProp(std::span<const VkExtensionProperties> props,
                                     std::string_view target) {
    return std::ranges::any_of(props, [target](const VkExtensionProperties& p) {
        return std::string_view(p.extensionName) == target;
    });
}

// Deep-copies a vector of pNext nodes into owned byte buffers and links them onto tail.
// Returns the new chain head, or tail when nodes is empty.
template <typename SizeFn>
    requires std::is_invocable_r_v<size_t, SizeFn, VkStructureType>
[[nodiscard]] inline const void* copyPNextChain(const std::vector<const VkBaseInStructure*>& nodes,
                                                const void* tail, SizeFn&& sizeFn,
                                                std::vector<std::vector<uint8_t>>& storage) {
    storage.clear();
    if (nodes.empty()) return tail;
    storage.reserve(nodes.size());
    for (const VkBaseInStructure* node : nodes) {
        const size_t sz = sizeFn(node->sType);
        storage.emplace_back(sz);
        std::memcpy(storage.back().data(), node, sz);
    }
    for (size_t i = 0; i < storage.size(); ++i) {
        auto* cur = reinterpret_cast<VkBaseOutStructure*>(storage[i].data());
        cur->pNext = (i + 1 < storage.size())
                         ? reinterpret_cast<VkBaseOutStructure*>(storage[i + 1].data())
                         : const_cast<VkBaseOutStructure*>(
                               reinterpret_cast<const VkBaseOutStructure*>(tail));
    }
    return storage.front().data();
}

// Reusable backing storage for appendTimelineSignalToBatch.
struct TimelineSignalScratch {
    std::vector<VkSemaphore> sigSems;
    std::vector<uint64_t> sigVals;
    VkTimelineSemaphoreSubmitInfo patchedTl{};
    std::vector<const VkBaseInStructure*> prefixScratch;
    std::vector<std::vector<uint8_t>> pnextCopies;
    VkSemaphore extraSem = VK_NULL_HANDLE;
    uint64_t extraVal = 0;

    void clear() {
        sigSems.clear();
        sigVals.clear();
        prefixScratch.clear();
        pnextCopies.clear();
    }
};

// Appends a timeline semaphore signal `(timelineSem, sigVal)` to the last element of `batch`
// (VkSubmitInfo or VkBindSparseInfo). If an unknown pNext node precedes an existing
// VkTimelineSemaphoreSubmitInfo on the last element, leaves it untouched and appends a
// signal-only element of type `kSType` to the same batch.
template <VkStruct SubmitT, VkStructureType kSType, typename SizeFn>
    requires std::is_invocable_r_v<size_t, SizeFn, VkStructureType>
inline void appendTimelineSignalToBatch(std::vector<SubmitT>& batch, VkSemaphore timelineSem,
                                        uint64_t sigVal, SizeFn&& knownPNextSize,
                                        TimelineSignalScratch& scratch) {
    if (timelineSem == VK_NULL_HANDLE || batch.empty()) return;
    SubmitT& target = batch.back();

    scratch.sigSems.clear();
    scratch.sigSems.reserve(target.signalSemaphoreCount + 1);
    if (target.signalSemaphoreCount > 0 && target.pSignalSemaphores)
        scratch.sigSems.insert(scratch.sigSems.end(), target.pSignalSemaphores,
                               target.pSignalSemaphores + target.signalSemaphoreCount);
    scratch.sigSems.push_back(timelineSem);

    scratch.sigVals.assign(scratch.sigSems.size(), 0);
    scratch.sigVals.back() = sigVal;

    scratch.patchedTl = VkTimelineSemaphoreSubmitInfo{};
    scratch.patchedTl.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;

    const auto* origTl = findPNext<VkTimelineSemaphoreSubmitInfo>(
        target.pNext, VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO);
    if (origTl) {
        if (origTl->signalSemaphoreValueCount > 0 && origTl->pSignalSemaphoreValues) {
            const uint32_t copyN =
                std::min<uint32_t>(origTl->signalSemaphoreValueCount, target.signalSemaphoreCount);
            for (uint32_t i = 0; i < copyN; ++i)
                scratch.sigVals[i] = origTl->pSignalSemaphoreValues[i];
        }
        scratch.patchedTl.waitSemaphoreValueCount = origTl->waitSemaphoreValueCount;
        scratch.patchedTl.pWaitSemaphoreValues = origTl->pWaitSemaphoreValues;
        scratch.patchedTl.signalSemaphoreValueCount = static_cast<uint32_t>(scratch.sigVals.size());
        scratch.patchedTl.pSignalSemaphoreValues = scratch.sigVals.data();
        scratch.patchedTl.pNext = origTl->pNext;

        scratch.prefixScratch.clear();
        for (const auto* p = static_cast<const VkBaseInStructure*>(target.pNext); p; p = p->pNext) {
            if (p == reinterpret_cast<const VkBaseInStructure*>(origTl)) break;
            if (knownPNextSize(p->sType) == 0) {
                scratch.extraSem = timelineSem;
                scratch.extraVal = sigVal;
                scratch.patchedTl = VkTimelineSemaphoreSubmitInfo{};
                scratch.patchedTl.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
                scratch.patchedTl.signalSemaphoreValueCount = 1;
                scratch.patchedTl.pSignalSemaphoreValues = &scratch.extraVal;

                SubmitT extra{};
                extra.sType = kSType;
                extra.pNext = &scratch.patchedTl;
                extra.signalSemaphoreCount = 1;
                extra.pSignalSemaphores = &scratch.extraSem;
                batch.push_back(extra);
                return;
            }
            scratch.prefixScratch.push_back(p);
        }
        target.pNext = copyPNextChain(scratch.prefixScratch, &scratch.patchedTl, knownPNextSize,
                                      scratch.pnextCopies);
    } else {
        scratch.patchedTl.signalSemaphoreValueCount = static_cast<uint32_t>(scratch.sigVals.size());
        scratch.patchedTl.pSignalSemaphoreValues = scratch.sigVals.data();
        scratch.patchedTl.pNext = target.pNext;
        target.pNext = &scratch.patchedTl;
    }

    target.signalSemaphoreCount = static_cast<uint32_t>(scratch.sigSems.size());
    target.pSignalSemaphores = scratch.sigSems.data();
}

} // namespace vktuning
