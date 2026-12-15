#include "mflashkv/hip.hpp"
#include "local.hpp"
#ifndef MFLASHKV_HIP_LOCAL_ONLY
#include "batch.hpp"
#endif
#include <hip/hip_runtime.h>

namespace mflashkv::hip {
namespace {
__device__ void issue_local_link(const IoBatch& b, Operation op, uint32_t& s_bad) {
    auto* q = static_cast<DeviceLink*>(b.link);
    const uint32_t count = *b.requests.count;
    const uint32_t wave = nvme::wave_size(count, q->remote.nvme.depth);
    const uint32_t limit = detail::umin(count, b.requests.capacity);
    if (!threadIdx.x)
        q->state.submit.count = 0;
    __syncthreads();
    uint32_t issued = 0;
    if (wave && count <= b.requests.capacity &&
        detail::submit_local_wave(q, op, b.requests.items, wave, b.results, s_bad))
        issued = wave;
    const auto code = q->state.fault ? IoCode::TransportError : IoCode::NotCompleted;
    for (size_t i = size_t(issued) + threadIdx.x; i < limit; i += blockDim.x)
        b.results[i] = {code, 0, 0, 0};
}

template <bool Pipelined>
__device__ void finish_local_link(const IoBatch& b, detail::LocalFinishShared& sh) {
    auto* q = static_cast<DeviceLink*>(b.link);
    SubmitState wave = q->state.submit;
    if (!wave.count)
        return;
    const uint32_t total = *b.requests.count;
    uint32_t first = 0;
    for (;;) {
        auto* results = b.results + first;
        const auto status =
            detail::finish_local<Pipelined>(q, wave, b.requests.items + first, results, sh);
        if (status == detail::LocalWaveResult::TransportError) {
            if (!threadIdx.x) {
                q->state.fault = 1;
                ++q->statistics.failures;
            }
            for (uint32_t i = threadIdx.x; i < wave.count; i += blockDim.x)
                if (results[i].code == IoCode::Pending)
                    results[i] = {IoCode::TransportError, 0, 0, 0};
        }
        first += wave.count;
        if (status != detail::LocalWaveResult::Success || first == total)
            break;
        const uint32_t next = nvme::wave_size(total - first, q->remote.nvme.depth);
        if (!detail::submit_local_wave(q, wave.op, b.requests.items + first, next, b.results + first,
                                       sh.bad))
            break;
        wave = q->state.submit;
    }
    __syncthreads();
    if (!threadIdx.x)
        q->state.submit.count = 0;
}

#ifndef MFLASHKV_HIP_LOCAL_ONLY
__device__ void issue_roce_link(const IoBatch& b, Operation op, detail::Scratch& scratch) {
    const auto lanes = detail::group(&scratch);
    auto* q = static_cast<DeviceLink*>(b.link);
    const uint32_t count = *b.requests.count;
    const uint32_t wave = nvme::wave_size(count, q->remote.nvme.depth);
    const uint32_t limit = detail::umin(count, b.requests.capacity);
    if (!lanes.rank)
        q->state.submit.count = 0;
    detail::sync();
    uint32_t issued = 0;
    if (wave && count <= b.requests.capacity &&
        detail::submit_wave(q, lanes, op, b.requests.items, wave, b.results))
        issued = wave;
    const auto code = q->state.fault ? IoCode::TransportError : IoCode::NotCompleted;
    for (size_t i = size_t(issued) + lanes.rank; i < limit; i += lanes.size)
        b.results[i] = {code, 0, 0, 0};
}

__device__ void finish_roce_link(const IoBatch& b, uint32_t* seen, detail::Scratch& scratch) {
    const auto lanes = detail::group(&scratch);
    auto* q = static_cast<DeviceLink*>(b.link);
    SubmitState wave = q->state.submit;
    if (!wave.count)
        return;
    const uint32_t total = *b.requests.count;
    uint32_t first = 0;
    for (;;) {
        auto* results = b.results + first;
        const auto status = detail::finish_wave(q, lanes, wave, b.requests.items + first, results, seen);
        if (status == detail::WaveResult::TransportError) {
            if (!lanes.rank) {
                q->state.fault = 1;
                ++q->statistics.failures;
            }
            for (uint32_t i = lanes.rank; i < wave.count; i += lanes.size)
                if (results[i].code == IoCode::Pending)
                    results[i] = {IoCode::TransportError, 0, 0, 0};
        }
        first += wave.count;
        if (status != detail::WaveResult::Success || first == total)
            break;
        const uint32_t next = nvme::wave_size(total - first, q->remote.nvme.depth);
        if (!detail::submit_wave(q, lanes, wave.op, b.requests.items + first, next, b.results + first))
            break;
        wave = q->state.submit;
    }
    detail::sync();
    if (!lanes.rank)
        q->state.submit.count = 0;
}
#endif

__global__ void __launch_bounds__(detail::kLocalSubmitThreads)
issue(const IoBatch* batches, Operation op) {
    __shared__ uint32_t s_bad;
    const auto b = batches[blockIdx.x];
#ifndef MFLASHKV_HIP_LOCAL_ONLY
    __shared__ detail::Scratch scratch;
    if (static_cast<DeviceLink*>(b.link)->transport == LinkTransport::RoCE) {
        issue_roce_link(b, op, scratch);
        return;
    }
#endif
    issue_local_link(b, op, s_bad);
}

template <bool Pipelined>
__global__ void __launch_bounds__(detail::kFinishThreads) finish(const IoBatch* batches) {
    __shared__ detail::LocalFinishShared sh;
    const auto b = batches[blockIdx.x];
#ifndef MFLASHKV_HIP_LOCAL_ONLY
    __shared__ detail::Scratch scratch;
    if (static_cast<DeviceLink*>(b.link)->transport == LinkTransport::RoCE) {
        finish_roce_link(b, sh.seen, scratch);
        return;
    }
#endif
    finish_local_link<Pipelined>(b, sh);
}

__global__ void __launch_bounds__(detail::kFinishThreads)
run_slab(const SlabBatch* batches, Operation op, bool fua) {
    detail::run_local_slab(batches[blockIdx.x], op, fua);
}

int launch_status(hipError_t e) {
    if (e == hipSuccess)
        return 0;
    if (e == hipErrorStreamCaptureInvalidated || e == hipErrorStreamCaptureUnsupported)
        return -ECANCELED;
    return -EIO;
}
} // namespace

int submit_batches(const IoBatch* batches, uint32_t n, hipStream_t stream, Operation op) {
    if (!n)
        return 0;
    if (!batches || (op != Operation::Read && op != Operation::Write))
        return -EINVAL;
#ifdef MFLASHKV_HIP_LOCAL_ONLY
    constexpr uint32_t threads = detail::kLocalSubmitThreads;
#else
    constexpr uint32_t threads = detail::kLanes;
#endif
    issue<<<n, threads, 0, stream>>>(batches, op);
    return launch_status(hipGetLastError());
}

int finish_batches(const IoBatch* batches, uint32_t n, hipStream_t stream, ReadPolicy policy) {
    if (!n)
        return 0;
    if (!batches)
        return -EINVAL;
    switch (policy) {
    case ReadPolicy::Fused:
        finish<false><<<n, detail::kFinishThreads, 0, stream>>>(batches);
        break;
    case ReadPolicy::Pipelined:
        finish<true><<<n, detail::kFinishThreads, 0, stream>>>(batches);
        break;
    default:
        return -EINVAL;
    }
    return launch_status(hipGetLastError());
}

int run_slab_batches(const SlabBatch* batches, uint32_t n, hipStream_t stream, Operation op, bool fua) {
    if (!n)
        return 0;
    if (!batches || (op != Operation::Read && op != Operation::Write))
        return -EINVAL;
    run_slab<<<n, detail::kFinishThreads, 0, stream>>>(batches, op, fua);
    return launch_status(hipGetLastError());
}
} // namespace mflashkv::hip
