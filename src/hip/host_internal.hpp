#pragma once
#include "mflashkv/hip.hpp"
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mflashkv::hip::detail {
bool hip_process_exit_required(hipError_t error);
int import_geometry(LinkRemoteDevice&, const mflashkv_endpoint&, uint32_t ssd_id, uint64_t first,
                    uint64_t count);
int import_slots(LinkRemoteDevice&, const mflashkv_endpoint&);
int close_roce_link(IoLink*);
int query_roce_link(const IoLink*, LinkLifecycle*);

struct GpuAllocation {
    void* base = nullptr;
    void* address = nullptr;
    size_t bytes = 0;
};

struct LinkResources {
    IoContext* context = nullptr;
    uint64_t id = 0;
    LinkLifecycle lifecycle = LinkLifecycle::Empty;
    DeviceLink* device = nullptr;
    GpuAllocation storage{};
    ibv_mr* storage_mr = nullptr;
    NicPeer self{}, peer{};

    // Local links own their target /dev/mflashkv_target mmap + hipHostRegister ranges.
    struct Mapping {
        void* host;
        uint32_t bytes;
        bool registered;
    };
    std::vector<Mapping> mappings;

    // Local links have no IoContext; retain the GPU ordinal and claimed target fd.
    int gpu = 0;
    int target_fd = -1;
};

struct BufferResources {
    ibv_mr* mr = nullptr;
};
} // namespace mflashkv::hip::detail
