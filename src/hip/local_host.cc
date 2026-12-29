#include "host_internal.hpp"
#include "mflashkv/local_uapi.h"
#include <hip/hip_runtime.h>
#include <climits>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace mflashkv::detail {
// Both transports use the same namespace geometry and SSD-visible slot addresses.
int import_geometry(LinkRemoteDevice& remote, const mflashkv_endpoint& e, uint32_t ssd_id, uint64_t first,
                    uint64_t count) {
    if (e.abi != MFLASHKV_ABI || !e.qid || e.qid > MFLASHKV_QPS || !e.nsid || !valid_queue_depth(e.depth) ||
        e.buffer_slots != e.depth || e.buffer_kind > MFLASHKV_BUFFER_HBM ||
        (e.lba_bytes != 512 && e.lba_bytes != 1024 && e.lba_bytes != 2048 && e.lba_bytes != 4096))
        return -EINVAL;
    const uint64_t total = e.ns_blocks / (kBlockBytes / e.lba_bytes);
    if (first >= total || count > total - first)
        return -EINVAL;
    remote.nvme = {ssd_id, e.nsid, e.qid, e.lba_bytes, e.ns_blocks, e.depth,
                   e.buffer_slots, first, count ? count : total - first};
    remote.memory.buffer_kind = e.buffer_kind;
    return 0;
}

int import_slots(LinkRemoteDevice& remote, const mflashkv_endpoint& e) {
    for (uint32_t i = 0; i < remote.nvme.depth; ++i) {
        if (!e.data_dma[i] || (e.data_dma[i] & (kBlockBytes - 1)))
            return -EINVAL;
        remote.memory.data_dma[i] = e.data_dma[i];
    }
    return 0;
}

bool hip_process_exit_required(hipError_t error) {
    switch (error) {
    case hipErrorIllegalAddress:
    case hipErrorAssert:
    case hipErrorLaunchFailure:
    case hipErrorLaunchTimeOut:
    case hipErrorIllegalState:
    case hipErrorECCNotCorrectable:
    case hipErrorContextIsDestroyed:
        return true;
    default:
        return false;
    }
}

static int hip_error(hipError_t e) {
    if (e == hipSuccess)
        return 0;
    if (e == hipErrorOutOfMemory)
        return -ENOMEM;
    if (e == hipErrorNotSupported)
        return -ENOTSUP;
    if (e == hipErrorInvalidDevice) {
        (void)hipGetLastError();
        return -ENODEV;
    }
    return hip_process_exit_required(e) ? kProcessExitRequired : -EIO;
}

static void checked(hipError_t e) {
    if (int rc = hip_error(e))
        throw rc;
}

static uint8_t* map_local(LinkResources& r, off_t offset, uint32_t bytes, unsigned int flags = 0) {
    void* host = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, r.target_fd, offset);
    if (host == MAP_FAILED)
        throw -errno;
    r.mappings.push_back({host, bytes, false});
    hipError_t reg = hipHostRegister(host, bytes, hipHostRegisterMapped | flags);
    if (reg != hipSuccess && (flags & hipHostRegisterIoMemory)) {
        // Clear the stale HIP last-error state before retrying as regular mapped DRAM
        // for targets using a host-DRAM shadow doorbell (shadow_db=1).
        (void)hipGetLastError();
        reg = hipHostRegister(host, bytes, hipHostRegisterMapped);
    }
    checked(reg);
    r.mappings.back().registered = true;
    void* device = nullptr;
    checked(hipHostGetDevicePointer(&device, host, 0));
    return static_cast<uint8_t*>(device);
}

static void map_staging(LinkResources& r, RemoteMemory& memory, const mflashkv_local_claim& claim) {
    const auto& e = claim.target.endpoint;
    auto* db = map_local(r, MFLASHKV_LOCAL_DB_OFFSET, e.sqdb.bytes, hipHostRegisterIoMemory);
    memory.sqdb = {reinterpret_cast<uintptr_t>(db + e.sqdb.addr), 0, sizeof(uint32_t)};
    memory.cqdb = {reinterpret_cast<uintptr_t>(db + e.cqdb.addr), 0, sizeof(uint32_t)};
    const uint32_t sq_bytes = e.depth * sizeof(nvme::Command);
    const uint32_t cq_bytes = e.depth * sizeof(nvme::Completion);
    const uint32_t pool_bytes = e.depth * kBlockBytes;
    size_t cq_offset = sq_bytes;
    uint8_t *queues = nullptr, *pool = nullptr;
    if (e.buffer_kind == MFLASHKV_BUFFER_HBM) {
        hipIpcMemHandle_t handle{};
        static_assert(sizeof(handle) == sizeof(claim.ipc.ipc_handle));
        std::memcpy(&handle, claim.ipc.ipc_handle, sizeof(handle));
        void* ptr = nullptr;
        checked(hipIpcOpenMemHandle(&ptr, handle, hipIpcMemLazyEnablePeerAccess));
        queues = static_cast<uint8_t*>(ptr);
        // Each QID keeps its runtime depth: CQ follows SQ, then one data page per slot.
        pool = queues + MFLASHKV_QUEUE_BYTES(e.depth);
    } else {
        queues = map_local(r, MFLASHKV_LOCAL_QUEUE_OFFSET, sq_bytes + cq_bytes);
        pool = map_local(r, MFLASHKV_LOCAL_DATA_OFFSET, pool_bytes);
    }
    memory.sq = {reinterpret_cast<uintptr_t>(queues), 0, sq_bytes};
    memory.cq = {reinterpret_cast<uintptr_t>(queues + cq_offset), 0, cq_bytes};
    memory.data = {reinterpret_cast<uintptr_t>(pool), 0, pool_bytes};
}
} // namespace mflashkv::detail

namespace mflashkv {
int open_local_link(const LocalLinkOptions& o, IoLink* link) {
    if (!link || link->transport != LinkTransport::None || !o.target_device || !o.timeout_ns ||
        o.timeout_ns > INT64_MAX || o.gpu < 0)
        return -EINVAL;
    if (int rc = detail::hip_error(hipSetDevice(o.gpu)))
        return rc;
    hipDeviceProp_t gpu{};
    if (int rc = detail::hip_error(hipGetDeviceProperties(&gpu, o.gpu)))
        return rc;
    if (!gpu.canMapHostMemory)
        return -ENOTSUP;
    int rate = 0;
    if (int rc = detail::hip_error(hipDeviceGetAttribute(&rate, hipDeviceAttributeWallClockRate, o.gpu)))
        return rc;
    if (rate <= 0)
        return -ENOTSUP;
    const uint64_t wall_clock_hz = static_cast<uint64_t>(rate) * 1000ULL; // HIP reports kHz

    try {
        auto owner = std::make_unique<detail::LinkResources>();
        auto* r = owner.get();
        // Reserve the doorbell, queue and data mappings before claiming the QID.
        r->mappings.reserve(3);
        r->gpu = o.gpu;
        r->target_fd = open(o.target_device, O_RDWR | O_CLOEXEC);
        if (r->target_fd < 0)
            return -errno;
        link->transport = LinkTransport::Local;
        link->resources = owner.release();
        r->lifecycle = LinkLifecycle::Prepared;

        mflashkv_local_claim claim{};
        claim.target.index = o.index;
        claim.target.qid = o.qid;
        if (ioctl(r->target_fd, MFLASHKV_LOCAL_QUERY, &claim))
            throw -errno;

        auto initial = std::make_unique<DeviceLink>();
        initial->transport = LinkTransport::Local;
        initial->timeout_ns = o.timeout_ns;
        initial->wall_clock_hz = wall_clock_hz;
        if (int rc = detail::import_geometry(initial->remote, claim.target.endpoint, o.index, o.first_block,
                                             o.block_count))
            throw rc;
        if (initial->remote.memory.buffer_kind == MFLASHKV_BUFFER_HBM) {
            hipUUID uuid{};
            static_assert(sizeof(uuid.bytes) == sizeof(claim.ipc.gpu_uuid));
            detail::checked(hipDeviceGetUuid(&uuid, o.gpu));
            if (std::memcmp(uuid.bytes, claim.ipc.gpu_uuid, sizeof(uuid.bytes)) != 0)
                throw -EXDEV;
        }

        // A claim consumes the QID. Only the successful claim owns the current slot addresses.
        if (ioctl(r->target_fd, MFLASHKV_LOCAL_CLAIM, &claim))
            throw -errno;
        if (int rc = detail::import_slots(initial->remote, claim.target.endpoint))
            throw rc;

        // Keep the imported addresses on the host even if descriptor setup fails.
        link->remote = {initial->remote.nvme, initial->remote.memory};
        detail::map_staging(*r, link->remote.memory, claim);
        initial->remote.memory = link->remote.memory;

        void* device = nullptr;
        detail::checked(hipMalloc(&device, sizeof(DeviceLink)));
        r->device = static_cast<DeviceLink*>(device);
        detail::checked(hipMemcpy(r->device, initial.get(), sizeof(DeviceLink), hipMemcpyHostToDevice));
        detail::checked(hipStreamSynchronize(nullptr));
        link->device = r->device;
        link->diagnostics = {&r->device->state.fault, &r->device->statistics};
        r->lifecycle = LinkLifecycle::Ready;
        return 0;
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    } catch (int rc) {
        if (rc == kProcessExitRequired)
            return rc;
        const int cleanup = close_link(link);
        return cleanup ? cleanup : rc;
    }
}

int query_link_state(const IoLink* link, LinkLifecycle* out) {
    if (!link || !out)
        return -EINVAL;
#ifndef MFLASHKV_HIP_LOCAL_ONLY
    if (link->transport == LinkTransport::RoCE)
        return detail::query_roce_link(link, out);
#endif
    if (link->transport == LinkTransport::Local) {
        if (!link->resources)
            return -EINVAL;
        *out = link->resources->lifecycle;
        return 0;
    }
    *out = LinkLifecycle::Empty;
    return 0;
}

int close_link(IoLink* link) {
    if (!link)
        return -EINVAL;
#ifndef MFLASHKV_HIP_LOCAL_ONLY
    if (link->transport == LinkTransport::RoCE)
        return detail::close_roce_link(link);
#endif
    if (link->transport == LinkTransport::None)
        return 0;
    auto* r = link->resources;
    if (!r)
        return -EINVAL;
    r->lifecycle = LinkLifecycle::Closing;
    if (int rc = detail::hip_error(hipSetDevice(r->gpu)))
        return rc;
    if (r->device) {
        if (int rc = detail::hip_error(hipDeviceSynchronize()))
            return rc;
        if (int rc = detail::hip_error(hipFree(r->device)))
            return rc;
        r->device = nullptr;
        link->device = nullptr;
        link->diagnostics = {};
    }
    while (!r->mappings.empty()) {
        auto& m = r->mappings.back();
        if (m.registered) {
            if (int rc = detail::hip_error(hipHostUnregister(m.host)))
                return rc;
            m.registered = false;
        }
        if (munmap(m.host, m.bytes))
            return -errno;
        r->mappings.pop_back();
    }
    const auto& memory = link->remote.memory;
    if (memory.buffer_kind == MFLASHKV_BUFFER_HBM && memory.sq.addr) {
        if (int rc = detail::hip_error(hipIpcCloseMemHandle(reinterpret_cast<void*>(memory.sq.addr))))
            return rc;
    }
    const int rc = (r->target_fd >= 0 && close(r->target_fd)) ? -errno : 0;
    delete r;
    link->resources = nullptr;
    link->remote = {};
    link->transport = LinkTransport::None;
    return rc;
}
} // namespace mflashkv
