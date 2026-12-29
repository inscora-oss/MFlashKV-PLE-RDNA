// Userspace RAM-backed mock NVMe controller test for the RDNA HIP local NVMe engine.
// Exercises the real compiled GPU kernels (submit_batches, finish_batches Fused/Pipelined,
// and run_slab_batches with 2-level PRP lists) without requiring an NVMe SSD or kernel module.
// DeviceLink is the library-internal device descriptor the mock controller fabricates.
#include "../../src/hip/link.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace {
using namespace mflashkv;

constexpr uint64_t kFakeDmaBase = 0x100000000ULL; // Synthetic 4 KiB-aligned DMA address space
constexpr uint64_t kTotalBlocks = 8192;           // 32 MiB RAM-backed virtual NVMe namespace
constexpr uint64_t kFirstBlock = 100;             // Non-zero partition offset to verify first_block math

#define CHECK_HIP(expr)                                                                            \
    do {                                                                                           \
        hipError_t _e = (expr);                                                                    \
        if (_e != hipSuccess) {                                                                    \
            std::fprintf(stderr, "HIP error %d (%s) at %s:%d: %s\n", int(_e),                      \
                         hipGetErrorString(_e), __FILE__, __LINE__, #expr);                        \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#define CHECK_TRUE(cond, ...)                                                                      \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "ASSERT FAILED at %s:%d: ", __FILE__, __LINE__);                  \
            std::fprintf(stderr, __VA_ARGS__);                                                     \
            std::fprintf(stderr, "\n");                                                            \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

uint8_t pattern_byte(uint64_t block_id, uint32_t offset, uint32_t salt) {
    uint64_t x = (block_id + 1ULL) * 0x9E3779B97F4A7C15ULL ^ (uint64_t(offset) << 17) ^
                 (uint64_t(salt) * 0xBF58476D1CE4E5B9ULL);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    return static_cast<uint8_t>(x & 0xFFu);
}

void fill_block_pattern(uint8_t* buf, uint64_t block_id, uint32_t salt) {
    for (uint32_t i = 0; i < kBlockBytes; ++i)
        buf[i] = pattern_byte(block_id, i, salt);
}

bool verify_block_pattern(const uint8_t* buf, uint64_t block_id, uint32_t salt,
                          uint32_t* bad_off = nullptr) {
    for (uint32_t i = 0; i < kBlockBytes; ++i) {
        if (buf[i] != pattern_byte(block_id, i, salt)) {
            if (bad_off)
                *bad_off = i;
            return false;
        }
    }
    return true;
}

struct MockNvmeController {
    uint32_t depth = 256;
    uint32_t qid = 1;
    uint32_t lba_bytes = 512;
    uint64_t first_block = kFirstBlock;
    uint64_t block_count = kTotalBlocks - kFirstBlock;

    std::vector<uint8_t> disk;

    // Host-mapped coherent memory shared with the GPU.
    nvme::Command* sq_host = nullptr;
    nvme::Completion* cq_host = nullptr;
    uint32_t* db_host = nullptr; // [0] = sqdb, [16] = cqdb (64-byte separated)
    uint8_t* data_host = nullptr;

    void* sq_dev = nullptr;
    void* cq_dev = nullptr;
    void* db_dev = nullptr;
    void* data_dev = nullptr;

    DeviceLink* d_link = nullptr;

    // Behavioral knobs and counters.
    std::atomic<bool> stop{false};
    std::atomic<bool> reverse_completions{false};
    std::atomic<uint64_t> inject_err_abs_block{UINT64_MAX};
    std::atomic<uint64_t> commands_processed{0};
    std::atomic<uint64_t> protocol_violations{0};
    std::atomic<uint64_t> prp_list_commands{0};
    std::atomic<uint64_t> prp2_direct_commands{0};
    std::atomic<uint64_t> prp1_only_commands{0};

    std::thread worker;

    void init(int hip_device, uint32_t queue_depth, uint32_t queue_id, uint32_t lba_sz = 512) {
        depth = queue_depth;
        qid = queue_id;
        lba_bytes = lba_sz;
        disk.assign(static_cast<size_t>(kTotalBlocks) * kBlockBytes, 0xA5);

        const unsigned int map_flags = hipHostMallocMapped | hipHostMallocCoherent;
        CHECK_HIP(hipHostMalloc(reinterpret_cast<void**>(&sq_host), depth * sizeof(nvme::Command),
                                map_flags));
        CHECK_HIP(hipHostMalloc(reinterpret_cast<void**>(&cq_host), depth * sizeof(nvme::Completion),
                                map_flags));
        CHECK_HIP(hipHostMalloc(reinterpret_cast<void**>(&db_host), kBlockBytes, map_flags));
        CHECK_HIP(hipHostMalloc(reinterpret_cast<void**>(&data_host),
                                static_cast<size_t>(depth) * kBlockBytes, map_flags));

        std::memset(sq_host, 0, depth * sizeof(nvme::Command));
        std::memset(cq_host, 0, depth * sizeof(nvme::Completion));
        std::memset(db_host, 0, kBlockBytes);
        std::memset(data_host, 0, static_cast<size_t>(depth) * kBlockBytes);

        CHECK_HIP(hipHostGetDevicePointer(&sq_dev, sq_host, 0));
        CHECK_HIP(hipHostGetDevicePointer(&cq_dev, cq_host, 0));
        CHECK_HIP(hipHostGetDevicePointer(&db_dev, db_host, 0));
        CHECK_HIP(hipHostGetDevicePointer(&data_dev, data_host, 0));

        int wall_khz = 0;
        CHECK_HIP(hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, hip_device));
        CHECK_TRUE(wall_khz > 0, "hipDeviceAttributeWallClockRate returned %d", wall_khz);

        DeviceLink host_link{};
        host_link.link_id = queue_id;
        host_link.timeout_ns = 10'000'000'000ULL; // 10s
        host_link.wall_clock_hz = static_cast<uint64_t>(wall_khz) * 1000ULL;
        host_link.transport = LinkTransport::Local;
        host_link.remote.nvme.ssd_id = 0;
        host_link.remote.nvme.nsid = 1;
        host_link.remote.nvme.qid = qid;
        host_link.remote.nvme.lba_bytes = lba_bytes;
        host_link.remote.nvme.ns_lbas = kTotalBlocks * (kBlockBytes / lba_bytes);
        host_link.remote.nvme.depth = depth;
        host_link.remote.nvme.buffer_slots = depth;
        host_link.remote.nvme.first_block = first_block;
        host_link.remote.nvme.block_count = block_count;
        host_link.remote.memory.sq = {reinterpret_cast<uint64_t>(sq_dev), 0,
                                      depth * static_cast<uint32_t>(sizeof(nvme::Command))};
        host_link.remote.memory.cq = {reinterpret_cast<uint64_t>(cq_dev), 0,
                                      depth * static_cast<uint32_t>(sizeof(nvme::Completion))};
        host_link.remote.memory.data = {reinterpret_cast<uint64_t>(data_dev), 0,
                                        depth * kBlockBytes};
        host_link.remote.memory.sqdb = {reinterpret_cast<uint64_t>(db_dev), 0, 4};
        host_link.remote.memory.cqdb = {reinterpret_cast<uint64_t>(db_dev) + 64u, 0, 4};
        for (uint32_t i = 0; i < depth; ++i)
            host_link.remote.memory.data_dma[i] = kFakeDmaBase + static_cast<uint64_t>(i) * kBlockBytes;

        CHECK_HIP(hipMalloc(&d_link, sizeof(DeviceLink)));
        CHECK_HIP(hipMemcpy(d_link, &host_link, sizeof(DeviceLink), hipMemcpyHostToDevice));

        stop.store(false, std::memory_order_relaxed);
        worker = std::thread([this] { run_controller(); });
    }

    void shutdown() {
        stop.store(true, std::memory_order_release);
        if (worker.joinable())
            worker.join();
        if (d_link)
            (void)hipFree(d_link);
        if (sq_host)
            (void)hipHostFree(sq_host);
        if (cq_host)
            (void)hipHostFree(cq_host);
        if (db_host)
            (void)hipHostFree(db_host);
        if (data_host)
            (void)hipHostFree(data_host);
        d_link = nullptr;
        sq_host = nullptr;
        cq_host = nullptr;
        db_host = nullptr;
        data_host = nullptr;
    }

    uint8_t* dma_to_host(uint64_t dma) const {
        if (dma < kFakeDmaBase)
            return nullptr;
        const uint64_t off = dma - kFakeDmaBase;
        if ((off & (kBlockBytes - 1)) != 0)
            return nullptr;
        const uint64_t slot = off / kBlockBytes;
        if (slot >= depth)
            return nullptr;
        return data_host + static_cast<size_t>(slot) * kBlockBytes;
    }

    struct PendingCqe {
        uint16_t cid;
        uint16_t sq_head;
        uint16_t status_no_phase; // bits [15:1]
    };

    void run_controller() {
        uint32_t sq_head = 0;
        uint32_t cq_tail = 0;
        uint16_t cq_phase = 1;
        const uint32_t lbas_per_block = kBlockBytes / lba_bytes;
        std::vector<PendingCqe> pending;
        pending.reserve(depth);

        while (!stop.load(std::memory_order_acquire)) {
            const uint32_t sq_tail = __atomic_load_n(&db_host[0], __ATOMIC_ACQUIRE);
            if (sq_tail == sq_head) {
                std::this_thread::yield();
                continue;
            }
            if (sq_tail >= depth) {
                protocol_violations.fetch_add(1, std::memory_order_relaxed);
                break;
            }

            pending.clear();
            while (sq_head != sq_tail) {
                const nvme::Command cmd = sq_host[sq_head];
                sq_head = (sq_head + 1u) % depth;

                bool ok = true;
                if (cmd.nsid != 1 || (cmd.opcode != nvme::kRead && cmd.opcode != nvme::kWrite) ||
                    cmd.cid == 0xffffu) {
                    ok = false;
                }
                const uint32_t nlbas = static_cast<uint32_t>(cmd.nlb) + 1u;
                if ((cmd.slba % lbas_per_block) != 0 || (nlbas % lbas_per_block) != 0)
                    ok = false;

                const uint64_t abs_block = cmd.slba / lbas_per_block;
                const uint32_t nblocks = nlbas / lbas_per_block;
                if (!nblocks || abs_block > kTotalBlocks || nblocks > kTotalBlocks - abs_block)
                    ok = false;

                if (!ok) {
                    protocol_violations.fetch_add(1, std::memory_order_relaxed);
                    // SCT=0 (Generic), SC=0x02 (Invalid Field in Command)
                    pending.push_back({cmd.cid, static_cast<uint16_t>(sq_head),
                                       static_cast<uint16_t>(0x02u << 1)});
                    continue;
                }

                // Resolve NVMe PRP1 + PRP2 (direct page or 1-page PRP list).
                std::vector<uint8_t*> pages(nblocks, nullptr);
                pages[0] = dma_to_host(cmd.prp1);
                if (nblocks == 1u) {
                    prp1_only_commands.fetch_add(1, std::memory_order_relaxed);
                } else if (nblocks == 2u) {
                    prp2_direct_commands.fetch_add(1, std::memory_order_relaxed);
                    pages[1] = dma_to_host(cmd.prp2);
                } else {
                    prp_list_commands.fetch_add(1, std::memory_order_relaxed);
                    const uint8_t* list_page = dma_to_host(cmd.prp2);
                    if (!list_page || nblocks - 1u > kBlockBytes / sizeof(uint64_t)) {
                        ok = false;
                    } else {
                        const auto* prp_list = reinterpret_cast<const uint64_t*>(list_page);
                        for (uint32_t p = 1; p < nblocks; ++p)
                            pages[p] = dma_to_host(prp_list[p - 1u]);
                    }
                }
                for (uint32_t p = 0; p < nblocks && ok; ++p) {
                    if (!pages[p])
                        ok = false;
                }
                if (!ok) {
                    protocol_violations.fetch_add(1, std::memory_order_relaxed);
                    pending.push_back({cmd.cid, static_cast<uint16_t>(sq_head),
                                       static_cast<uint16_t>(0x02u << 1)});
                    continue;
                }

                // Check error injection hook.
                const uint64_t err_blk = inject_err_abs_block.load(std::memory_order_relaxed);
                if (err_blk >= abs_block && err_blk < abs_block + nblocks) {
                    // SCT=2 (Media and Data Integrity Errors), SC=0x81 (Unrecovered Read Error)
                    const uint16_t status_bits =
                        static_cast<uint16_t>((2u << 9) | (0x81u << 1));
                    pending.push_back({cmd.cid, static_cast<uint16_t>(sq_head), status_bits});
                    commands_processed.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }

                // Perform simulated DMA between staging slots and RAM disk.
                for (uint32_t p = 0; p < nblocks; ++p) {
                    uint8_t* disk_ptr =
                        disk.data() + static_cast<size_t>(abs_block + p) * kBlockBytes;
                    if (cmd.opcode == nvme::kWrite)
                        std::memcpy(disk_ptr, pages[p], kBlockBytes);
                    else
                        std::memcpy(pages[p], disk_ptr, kBlockBytes);
                }
                commands_processed.fetch_add(1, std::memory_order_relaxed);
                pending.push_back({cmd.cid, static_cast<uint16_t>(sq_head), 0});
            }

            if (reverse_completions.load(std::memory_order_relaxed) && pending.size() > 1)
                std::reverse(pending.begin(), pending.end());

            // Publish all completions with release ordering so DMA data is visible before phase bit.
            std::atomic_thread_fence(std::memory_order_release);
            for (const auto& c : pending) {
                nvme::Completion* slot = &cq_host[cq_tail];
                slot->result = 0;
                slot->reserved = 0;
                const uint64_t upper =
                    static_cast<uint64_t>(c.sq_head) |
                    (static_cast<uint64_t>(qid) << 16) |
                    (static_cast<uint64_t>(c.cid) << 32) |
                    (static_cast<uint64_t>(c.status_no_phase | cq_phase) << 48);
                auto* upper_ptr = reinterpret_cast<uint64_t*>(slot) + 1;
                __atomic_store_n(upper_ptr, upper, __ATOMIC_RELEASE);
                cq_tail = (cq_tail + 1u) % depth;
                if (cq_tail == 0)
                    cq_phase ^= 1u;
            }
        }
    }

    DeviceLink read_device_link() const {
        DeviceLink out{};
        CHECK_HIP(hipMemcpy(&out, d_link, sizeof(DeviceLink), hipMemcpyDeviceToHost));
        return out;
    }
};

struct BatchHarness {
    uint32_t max_reqs = 0;
    IoRequest* d_reqs = nullptr;
    IoStatus* d_res = nullptr;
    uint32_t* d_count = nullptr;
    IoBatch* d_batch = nullptr;

    void init(uint32_t capacity) {
        max_reqs = capacity;
        CHECK_HIP(hipMalloc(&d_reqs, capacity * sizeof(IoRequest)));
        CHECK_HIP(hipMalloc(&d_res, capacity * sizeof(IoStatus)));
        CHECK_HIP(hipMalloc(&d_count, sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_batch, sizeof(IoBatch)));
    }
    void destroy() {
        if (d_reqs)
            (void)hipFree(d_reqs);
        if (d_res)
            (void)hipFree(d_res);
        if (d_count)
            (void)hipFree(d_count);
        if (d_batch)
            (void)hipFree(d_batch);
    }

    std::vector<IoStatus> run(DeviceLink* link, const std::vector<IoRequest>& reqs, Operation op,
                              ReadPolicy policy, hipStream_t stream) {
        const uint32_t n = static_cast<uint32_t>(reqs.size());
        CHECK_TRUE(n <= max_reqs, "n=%u exceeds capacity %u", n, max_reqs);
        CHECK_HIP(hipMemcpy(d_reqs, reqs.data(), n * sizeof(IoRequest), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_count, &n, sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemset(d_res, 0xEE, n * sizeof(IoStatus)));

        IoBatch h_batch{};
        h_batch.link = link;
        h_batch.requests = {d_reqs, d_count, max_reqs};
        h_batch.results = d_res;
        CHECK_HIP(hipMemcpy(d_batch, &h_batch, sizeof(IoBatch), hipMemcpyHostToDevice));

        int rc = submit_batches(d_batch, 1, stream, op);
        CHECK_TRUE(rc == 0, "submit_batches failed: %d", rc);
        rc = finish_batches(d_batch, 1, stream, policy);
        CHECK_TRUE(rc == 0, "finish_batches failed: %d", rc);
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<IoStatus> out(n);
        CHECK_HIP(hipMemcpy(out.data(), d_res, n * sizeof(IoStatus), hipMemcpyDeviceToHost));
        return out;
    }
};

void test_basic_fused(MockNvmeController& ctrl, BatchHarness& h, hipStream_t stream) {
    std::printf("[Test 1] Basic 4 KiB Write + Fused Read (64 blocks)... ");
    constexpr uint32_t kN = 64;
    constexpr uint32_t kSalt = 0x101;
    std::vector<uint8_t> h_tx(kN * kBlockBytes), h_rx(kN * kBlockBytes, 0);
    for (uint32_t i = 0; i < kN; ++i)
        fill_block_pattern(h_tx.data() + i * kBlockBytes, i, kSalt);

    uint8_t* d_buf = nullptr;
    CHECK_HIP(hipMalloc(&d_buf, h_tx.size()));
    CHECK_HIP(hipMemcpy(d_buf, h_tx.data(), h_tx.size(), hipMemcpyHostToDevice));

    std::vector<IoRequest> reqs(kN);
    for (uint32_t i = 0; i < kN; ++i)
        reqs[i] = {i * 3ULL, d_buf + static_cast<size_t>(i) * kBlockBytes, 0};

    auto st_w = h.run(ctrl.d_link, reqs, Operation::Write, ReadPolicy::Fused, stream);
    for (uint32_t i = 0; i < kN; ++i)
        CHECK_TRUE(st_w[i].code == IoCode::Success, "write[%u] code=%u", i, unsigned(st_w[i].code));

    CHECK_HIP(hipMemset(d_buf, 0, h_tx.size()));
    auto st_r = h.run(ctrl.d_link, reqs, Operation::Read, ReadPolicy::Fused, stream);
    for (uint32_t i = 0; i < kN; ++i)
        CHECK_TRUE(st_r[i].code == IoCode::Success, "read[%u] code=%u", i, unsigned(st_r[i].code));

    CHECK_HIP(hipMemcpy(h_rx.data(), d_buf, h_rx.size(), hipMemcpyDeviceToHost));
    for (uint32_t i = 0; i < kN; ++i) {
        uint32_t bad = 0;
        CHECK_TRUE(verify_block_pattern(h_rx.data() + i * kBlockBytes, i, kSalt, &bad),
                   "data mismatch at block %u byte %u", i, bad);
    }
    CHECK_HIP(hipFree(d_buf));
    CHECK_TRUE(ctrl.protocol_violations.load() == 0, "protocol violations detected");
    std::printf("PASS\n");
}

void test_pipelined_ooo_wrap(MockNvmeController& ctrl, BatchHarness& h, hipStream_t stream) {
    std::printf("[Test 2] Pipelined Read + Out-of-Order CQEs + Multi-Wave Ring Wrap (600 blocks)... ");
    constexpr uint32_t kN = 600; // > 2 * depth(256) -> 3 waves, flips CQ phase multiple times
    constexpr uint32_t kSalt = 0x202;
    ctrl.reverse_completions.store(true, std::memory_order_release);

    std::vector<uint8_t> h_tx(kN * kBlockBytes), h_rx(kN * kBlockBytes, 0);
    for (uint32_t i = 0; i < kN; ++i)
        fill_block_pattern(h_tx.data() + i * kBlockBytes, i + 500, kSalt);

    uint8_t* d_buf = nullptr;
    CHECK_HIP(hipMalloc(&d_buf, h_tx.size()));
    CHECK_HIP(hipMemcpy(d_buf, h_tx.data(), h_tx.size(), hipMemcpyHostToDevice));

    std::vector<IoRequest> reqs(kN);
    for (uint32_t i = 0; i < kN; ++i)
        reqs[i] = {500ULL + i, d_buf + static_cast<size_t>(i) * kBlockBytes, 0};

    auto st_w = h.run(ctrl.d_link, reqs, Operation::Write, ReadPolicy::Pipelined, stream);
    for (uint32_t i = 0; i < kN; ++i)
        CHECK_TRUE(st_w[i].code == IoCode::Success, "write[%u] code=%u", i, unsigned(st_w[i].code));

    CHECK_HIP(hipMemset(d_buf, 0xCC, h_tx.size()));
    auto st_r = h.run(ctrl.d_link, reqs, Operation::Read, ReadPolicy::Pipelined, stream);
    for (uint32_t i = 0; i < kN; ++i)
        CHECK_TRUE(st_r[i].code == IoCode::Success, "read[%u] code=%u", i, unsigned(st_r[i].code));

    CHECK_HIP(hipMemcpy(h_rx.data(), d_buf, h_rx.size(), hipMemcpyDeviceToHost));
    for (uint32_t i = 0; i < kN; ++i) {
        uint32_t bad = 0;
        CHECK_TRUE(verify_block_pattern(h_rx.data() + i * kBlockBytes, i + 500, kSalt, &bad),
                   "data mismatch at req %u byte %u", i, bad);
    }

    // Also test Fused Read with OOO + multi-wave wrap.
    CHECK_HIP(hipMemset(d_buf, 0x33, h_tx.size()));
    auto st_rf = h.run(ctrl.d_link, reqs, Operation::Read, ReadPolicy::Fused, stream);
    for (uint32_t i = 0; i < kN; ++i)
        CHECK_TRUE(st_rf[i].code == IoCode::Success, "fused read[%u] code=%u", i,
                   unsigned(st_rf[i].code));
    CHECK_HIP(hipMemcpy(h_rx.data(), d_buf, h_rx.size(), hipMemcpyDeviceToHost));
    for (uint32_t i = 0; i < kN; ++i) {
        uint32_t bad = 0;
        CHECK_TRUE(verify_block_pattern(h_rx.data() + i * kBlockBytes, i + 500, kSalt, &bad),
                   "fused mismatch at req %u byte %u", i, bad);
    }

    CHECK_HIP(hipFree(d_buf));
    ctrl.reverse_completions.store(false, std::memory_order_release);
    CHECK_TRUE(ctrl.protocol_violations.load() == 0, "protocol violations detected");
    std::printf("PASS\n");
}

void test_unaligned_buffers(MockNvmeController& ctrl, BatchHarness& h, hipStream_t stream) {
    std::printf("[Test 3] Unaligned GPU Buffers (+3/+7 byte offsets)... ");
    constexpr uint32_t kN = 32;
    constexpr uint32_t kSalt = 0x303;
    constexpr size_t kMisalign = 3;

    std::vector<uint8_t> h_tx(kN * kBlockBytes + 64, 0);
    std::vector<uint8_t> h_rx(kN * kBlockBytes + 64, 0);
    for (uint32_t i = 0; i < kN; ++i)
        fill_block_pattern(h_tx.data() + kMisalign + i * kBlockBytes, 1500 + i, kSalt);

    uint8_t* d_buf = nullptr;
    CHECK_HIP(hipMalloc(&d_buf, h_tx.size()));
    CHECK_HIP(hipMemcpy(d_buf, h_tx.data(), h_tx.size(), hipMemcpyHostToDevice));

    std::vector<IoRequest> reqs(kN);
    for (uint32_t i = 0; i < kN; ++i)
        reqs[i] = {1500ULL + i, d_buf + kMisalign + static_cast<size_t>(i) * kBlockBytes, 0};

    auto st_w = h.run(ctrl.d_link, reqs, Operation::Write, ReadPolicy::Fused, stream);
    for (uint32_t i = 0; i < kN; ++i)
        CHECK_TRUE(st_w[i].code == IoCode::Success, "unaligned write[%u] failed", i);

    // Read back into a different misalignment (+7 bytes).
    constexpr size_t kMisalign2 = 7;
    for (uint32_t i = 0; i < kN; ++i)
        reqs[i].address = d_buf + kMisalign2 + static_cast<size_t>(i) * kBlockBytes;

    CHECK_HIP(hipMemset(d_buf, 0, h_tx.size()));
    auto st_r = h.run(ctrl.d_link, reqs, Operation::Read, ReadPolicy::Pipelined, stream);
    for (uint32_t i = 0; i < kN; ++i)
        CHECK_TRUE(st_r[i].code == IoCode::Success, "unaligned read[%u] failed", i);

    CHECK_HIP(hipMemcpy(h_rx.data(), d_buf, h_rx.size(), hipMemcpyDeviceToHost));
    for (uint32_t i = 0; i < kN; ++i) {
        uint32_t bad = 0;
        CHECK_TRUE(verify_block_pattern(h_rx.data() + kMisalign2 + i * kBlockBytes, 1500 + i, kSalt,
                                        &bad),
                   "unaligned mismatch at block %u byte %u", i, bad);
    }
    CHECK_HIP(hipFree(d_buf));
    std::printf("PASS\n");
}

void test_slab_streaming(MockNvmeController& ctrl, hipStream_t stream) {
    std::printf("[Test 4] Multi-Page PRP-List Slab Streaming (chunk=1,2,16,64 + OOO + unaligned)... ");
    const uint32_t chunk_configs[] = {1, 2, 16, 64};
    // Mix of odd, tiny, and large slab lengths exercising PRP1-only, PRP2-direct, and PRP-list tails.
    const uint32_t slab_lens[] = {1, 2, 3, 17, 65, 257};
    uint32_t total_blocks = 0;
    for (uint32_t len : slab_lens)
        total_blocks += len; // 345 blocks = 1.38 MiB per pass

    constexpr size_t kNumSlabs = sizeof(slab_lens) / sizeof(slab_lens[0]);
    SlabRequest* d_reqs = nullptr;
    SlabBatch* d_batch = nullptr;
    IoStatus* d_res = nullptr;
    uint8_t* d_buf = nullptr;

    CHECK_HIP(hipMalloc(&d_reqs, kNumSlabs * sizeof(SlabRequest)));
    CHECK_HIP(hipMalloc(&d_batch, sizeof(SlabBatch)));
    CHECK_HIP(hipMalloc(&d_res, sizeof(IoStatus)));
    CHECK_HIP(hipMalloc(&d_buf, static_cast<size_t>(total_blocks) * kBlockBytes + 32));

    std::vector<uint8_t> h_tx(static_cast<size_t>(total_blocks) * kBlockBytes + 32, 0);
    std::vector<uint8_t> h_rx(static_cast<size_t>(total_blocks) * kBlockBytes + 32, 0);

    ctrl.reverse_completions.store(true, std::memory_order_release);

    for (uint32_t ci = 0; ci < 4; ++ci) {
        const uint32_t chunk = chunk_configs[ci];
        const size_t align_off = (ci == 2) ? 5 : 0; // Test unaligned slab buffer on chunk=16
        const uint32_t salt = 0x400 + chunk;

        std::vector<SlabRequest> h_reqs(kNumSlabs);
        uint32_t blk_cursor = 2000;
        size_t byte_off = align_off;
        for (size_t s = 0; s < kNumSlabs; ++s) {
            h_reqs[s] = {blk_cursor, slab_lens[s], 0, d_buf + byte_off};
            for (uint32_t b = 0; b < slab_lens[s]; ++b)
                fill_block_pattern(h_tx.data() + byte_off + static_cast<size_t>(b) * kBlockBytes,
                                   blk_cursor + b, salt);
            blk_cursor += slab_lens[s] + 5; // Non-contiguous gaps between slabs
            byte_off += static_cast<size_t>(slab_lens[s]) * kBlockBytes;
        }

        CHECK_HIP(hipMemcpy(d_buf, h_tx.data(), h_tx.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_reqs, h_reqs.data(), kNumSlabs * sizeof(SlabRequest),
                            hipMemcpyHostToDevice));
        SlabBatch hb{ctrl.d_link, d_reqs, static_cast<uint32_t>(kNumSlabs), chunk, d_res};
        CHECK_HIP(hipMemcpy(d_batch, &hb, sizeof(SlabBatch), hipMemcpyHostToDevice));

        CHECK_HIP(hipMemset(d_res, 0xEE, sizeof(IoStatus)));
        CHECK_TRUE(run_slab_batches(d_batch, 1, stream, Operation::Write, (ci & 1) != 0) == 0,
                   "run_slab_batches(Write, chunk=%u) failed", chunk);
        CHECK_HIP(hipStreamSynchronize(stream));
        IoStatus st{};
        CHECK_HIP(hipMemcpy(&st, d_res, sizeof(IoStatus), hipMemcpyDeviceToHost));
        CHECK_TRUE(st.code == IoCode::Success, "slab write chunk=%u status=%u", chunk,
                   unsigned(st.code));

        CHECK_HIP(hipMemset(d_buf, 0x5A, h_tx.size()));
        CHECK_HIP(hipMemset(d_res, 0xEE, sizeof(IoStatus)));
        CHECK_TRUE(run_slab_batches(d_batch, 1, stream, Operation::Read, false) == 0,
                   "run_slab_batches(Read, chunk=%u) failed", chunk);
        CHECK_HIP(hipStreamSynchronize(stream));
        CHECK_HIP(hipMemcpy(&st, d_res, sizeof(IoStatus), hipMemcpyDeviceToHost));
        CHECK_TRUE(st.code == IoCode::Success, "slab read chunk=%u status=%u", chunk,
                   unsigned(st.code));

        CHECK_HIP(hipMemcpy(h_rx.data(), d_buf, h_rx.size(), hipMemcpyDeviceToHost));
        for (size_t s = 0; s < kNumSlabs; ++s) {
            const size_t base = static_cast<size_t>(h_reqs[s].address - d_buf);
            for (uint32_t b = 0; b < h_reqs[s].block_count; ++b) {
                uint32_t bad = 0;
                CHECK_TRUE(verify_block_pattern(
                               h_rx.data() + base + static_cast<size_t>(b) * kBlockBytes,
                               h_reqs[s].first_block + b, salt, &bad),
                           "slab chunk=%u slab=%zu blk=%u byte=%u mismatch", chunk, s, b, bad);
            }
        }
    }

    ctrl.reverse_completions.store(false, std::memory_order_release);
    CHECK_TRUE(ctrl.prp1_only_commands.load() > 0, "expected PRP1-only commands");
    CHECK_TRUE(ctrl.prp2_direct_commands.load() > 0, "expected PRP2-direct commands");
    CHECK_TRUE(ctrl.prp_list_commands.load() > 0, "expected PRP-list commands");
    CHECK_TRUE(ctrl.protocol_violations.load() == 0, "protocol violations detected");

    CHECK_HIP(hipFree(d_reqs));
    CHECK_HIP(hipFree(d_batch));
    CHECK_HIP(hipFree(d_res));
    CHECK_HIP(hipFree(d_buf));
    std::printf("PASS (prp1=%llu, prp2=%llu, prp_list=%llu)\n",
                static_cast<unsigned long long>(ctrl.prp1_only_commands.load()),
                static_cast<unsigned long long>(ctrl.prp2_direct_commands.load()),
                static_cast<unsigned long long>(ctrl.prp_list_commands.load()));
}

void test_multi_link_parallel(int dev, hipStream_t stream) {
    std::printf("[Test 5] Multi-Link Concurrent Execution (2 links in parallel)... ");
    MockNvmeController c0, c1;
    c0.init(dev, 256, 1, 512);
    c1.init(dev, 256, 2, 4096); // Also tests 4 KiB LBA namespace!
    c0.reverse_completions.store(true, std::memory_order_release);
    c1.reverse_completions.store(true, std::memory_order_release);

    constexpr uint32_t kBlocks = 128;
    uint8_t* d_buf0 = nullptr;
    uint8_t* d_buf1 = nullptr;
    SlabRequest* d_reqs = nullptr;
    IoStatus* d_res = nullptr;
    SlabBatch* d_batches = nullptr;
    CHECK_HIP(hipMalloc(&d_buf0, kBlocks * kBlockBytes));
    CHECK_HIP(hipMalloc(&d_buf1, kBlocks * kBlockBytes));
    CHECK_HIP(hipMalloc(&d_reqs, 2 * sizeof(SlabRequest)));
    CHECK_HIP(hipMalloc(&d_res, 2 * sizeof(IoStatus)));
    CHECK_HIP(hipMalloc(&d_batches, 2 * sizeof(SlabBatch)));

    std::vector<uint8_t> h0(kBlocks * kBlockBytes), h1(kBlocks * kBlockBytes);
    for (uint32_t i = 0; i < kBlocks; ++i) {
        fill_block_pattern(h0.data() + i * kBlockBytes, i, 0x501);
        fill_block_pattern(h1.data() + i * kBlockBytes, i, 0x502);
    }
    CHECK_HIP(hipMemcpy(d_buf0, h0.data(), h0.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_buf1, h1.data(), h1.size(), hipMemcpyHostToDevice));

    SlabRequest hr[2] = {{10, kBlocks, 0, d_buf0}, {20, kBlocks, 0, d_buf1}};
    CHECK_HIP(hipMemcpy(d_reqs, hr, sizeof(hr), hipMemcpyHostToDevice));
    SlabBatch hb[2] = {{c0.d_link, &d_reqs[0], 1, 16, &d_res[0]},
                       {c1.d_link, &d_reqs[1], 1, 32, &d_res[1]}};
    CHECK_HIP(hipMemcpy(d_batches, hb, sizeof(hb), hipMemcpyHostToDevice));

    CHECK_TRUE(run_slab_batches(d_batches, 2, stream, Operation::Write, false) == 0,
               "multi-link slab write failed");
    CHECK_HIP(hipStreamSynchronize(stream));
    IoStatus st[2]{};
    CHECK_HIP(hipMemcpy(st, d_res, sizeof(st), hipMemcpyDeviceToHost));
    CHECK_TRUE(st[0].code == IoCode::Success && st[1].code == IoCode::Success,
               "multi-link write status %u/%u", unsigned(st[0].code), unsigned(st[1].code));

    CHECK_HIP(hipMemset(d_buf0, 0, h0.size()));
    CHECK_HIP(hipMemset(d_buf1, 0, h1.size()));
    CHECK_TRUE(run_slab_batches(d_batches, 2, stream, Operation::Read, false) == 0,
               "multi-link slab read failed");
    CHECK_HIP(hipStreamSynchronize(stream));
    CHECK_HIP(hipMemcpy(st, d_res, sizeof(st), hipMemcpyDeviceToHost));
    CHECK_TRUE(st[0].code == IoCode::Success && st[1].code == IoCode::Success,
               "multi-link read status %u/%u", unsigned(st[0].code), unsigned(st[1].code));

    CHECK_HIP(hipMemcpy(h0.data(), d_buf0, h0.size(), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h1.data(), d_buf1, h1.size(), hipMemcpyDeviceToHost));
    for (uint32_t i = 0; i < kBlocks; ++i) {
        CHECK_TRUE(verify_block_pattern(h0.data() + i * kBlockBytes, i, 0x501),
                   "link0 mismatch blk %u", i);
        CHECK_TRUE(verify_block_pattern(h1.data() + i * kBlockBytes, i, 0x502),
                   "link1 mismatch blk %u", i);
    }
    CHECK_TRUE(c0.protocol_violations.load() == 0 && c1.protocol_violations.load() == 0,
               "protocol violations in multi-link test");

    CHECK_HIP(hipFree(d_buf0));
    CHECK_HIP(hipFree(d_buf1));
    CHECK_HIP(hipFree(d_reqs));
    CHECK_HIP(hipFree(d_res));
    CHECK_HIP(hipFree(d_batches));
    c0.shutdown();
    c1.shutdown();
    std::printf("PASS\n");
}

void test_errors_and_bounds(MockNvmeController& ctrl, BatchHarness& h, hipStream_t stream) {
    std::printf("[Test 6] NVMe Error Injection (SCT=2, SC=0x81) & Out-of-Range Rejection... ");
    constexpr uint32_t kN = 16;
    uint8_t* d_buf = nullptr;
    CHECK_HIP(hipMalloc(&d_buf, kN * kBlockBytes));

    std::vector<IoRequest> reqs(kN);
    for (uint32_t i = 0; i < kN; ++i)
        reqs[i] = {3000ULL + i, d_buf + static_cast<size_t>(i) * kBlockBytes, 0};

    // Inject Media Error on relative block 3005 -> abs_block = kFirstBlock + 3005.
    ctrl.inject_err_abs_block.store(kFirstBlock + 3005ULL, std::memory_order_release);
    auto st = h.run(ctrl.d_link, reqs, Operation::Read, ReadPolicy::Pipelined, stream);
    for (uint32_t i = 0; i < kN; ++i) {
        if (i == 5) {
            CHECK_TRUE(st[i].code == IoCode::NvmeError && st[i].nvme_sct == 2 &&
                           st[i].nvme_sc == 0x81,
                       "expected NvmeError(2,0x81) at slot 5, got code=%u sct=%u sc=0x%x",
                       unsigned(st[i].code), st[i].nvme_sct, st[i].nvme_sc);
        } else {
            CHECK_TRUE(st[i].code == IoCode::Success, "expected Success at slot %u, got %u", i,
                       unsigned(st[i].code));
        }
    }
    // Verify link is NOT faulted after a normal NVMe media error.
    CHECK_TRUE(ctrl.read_device_link().state.fault == 0, "link should remain healthy after NvmeError");

    // Also test NVMe error propagation in run_slab_batches.
    SlabRequest* d_sreq = nullptr;
    SlabBatch* d_sbatch = nullptr;
    IoStatus* d_sres = nullptr;
    CHECK_HIP(hipMalloc(&d_sreq, sizeof(SlabRequest)));
    CHECK_HIP(hipMalloc(&d_sbatch, sizeof(SlabBatch)));
    CHECK_HIP(hipMalloc(&d_sres, sizeof(IoStatus)));
    SlabRequest sr{3000ULL, kN, 0, d_buf};
    CHECK_HIP(hipMemcpy(d_sreq, &sr, sizeof(sr), hipMemcpyHostToDevice));
    SlabBatch sb{ctrl.d_link, d_sreq, 1, 4, d_sres};
    CHECK_HIP(hipMemcpy(d_sbatch, &sb, sizeof(sb), hipMemcpyHostToDevice));
    CHECK_TRUE(run_slab_batches(d_sbatch, 1, stream, Operation::Read, false) == 0,
               "run_slab_batches error launch failed");
    CHECK_HIP(hipStreamSynchronize(stream));
    IoStatus sst{};
    CHECK_HIP(hipMemcpy(&sst, d_sres, sizeof(sst), hipMemcpyDeviceToHost));
    CHECK_TRUE(sst.code == IoCode::NvmeError && sst.nvme_sct == 2 && sst.nvme_sc == 0x81,
               "expected slab NvmeError(2,0x81), got code=%u sct=%u sc=0x%x", unsigned(sst.code),
               sst.nvme_sct, sst.nvme_sc);

    // Clear error injection and verify out-of-range block rejection (NotCompleted).
    ctrl.inject_err_abs_block.store(UINT64_MAX, std::memory_order_release);
    reqs[7].block_id = ctrl.block_count; // 1 past end
    auto st_oob = h.run(ctrl.d_link, reqs, Operation::Read, ReadPolicy::Fused, stream);
    for (uint32_t i = 0; i < kN; ++i)
        CHECK_TRUE(st_oob[i].code == IoCode::NotCompleted, "expected NotCompleted at %u, got %u", i,
                   unsigned(st_oob[i].code));

    // And out-of-range rejection on run_slab_batches.
    sr = {ctrl.block_count - 2, 4, 0, d_buf};
    CHECK_HIP(hipMemcpy(d_sreq, &sr, sizeof(sr), hipMemcpyHostToDevice));
    CHECK_TRUE(run_slab_batches(d_sbatch, 1, stream, Operation::Read, false) == 0,
               "run_slab_batches oob launch failed");
    CHECK_HIP(hipStreamSynchronize(stream));
    CHECK_HIP(hipMemcpy(&sst, d_sres, sizeof(sst), hipMemcpyDeviceToHost));
    CHECK_TRUE(sst.code == IoCode::NotCompleted, "expected slab NotCompleted, got %u",
               unsigned(sst.code));

    // Confirm link still works cleanly afterwards.
    reqs[7].block_id = 3007ULL;
    auto st_ok = h.run(ctrl.d_link, reqs, Operation::Read, ReadPolicy::Fused, stream);
    for (uint32_t i = 0; i < kN; ++i)
        CHECK_TRUE(st_ok[i].code == IoCode::Success, "post-recovery read[%u] failed", i);

    CHECK_HIP(hipFree(d_sreq));
    CHECK_HIP(hipFree(d_sbatch));
    CHECK_HIP(hipFree(d_sres));
    CHECK_HIP(hipFree(d_buf));
    std::printf("PASS\n");
}
} // namespace

int main(int argc, char** argv) {
    int dev = 0;
    if (argc > 1)
        dev = std::atoi(argv[1]);

    int count = 0;
    CHECK_HIP(hipGetDeviceCount(&count));
    CHECK_TRUE(dev >= 0 && dev < count, "invalid HIP device %d (count=%d)", dev, count);
    CHECK_HIP(hipSetDevice(dev));

    hipDeviceProp_t prop{};
    CHECK_HIP(hipGetDeviceProperties(&prop, dev));
    std::printf("MFlashKV HIP Local Mock-NVMe Test\n");
    std::printf("  GPU %d: %s (%s), warpSize=%d, CUs=%d\n", dev, prop.name, prop.gcnArchName,
                prop.warpSize, prop.multiProcessorCount);
    CHECK_TRUE(prop.warpSize == 32, "expected wave32 RDNA GPU, got warpSize=%d", prop.warpSize);

    hipStream_t stream = nullptr;
    CHECK_HIP(hipStreamCreate(&stream));

    MockNvmeController ctrl;
    ctrl.init(dev, 256, 1, 512);

    BatchHarness harness;
    harness.init(1024);

    test_basic_fused(ctrl, harness, stream);
    test_pipelined_ooo_wrap(ctrl, harness, stream);
    test_unaligned_buffers(ctrl, harness, stream);
    test_slab_streaming(ctrl, stream);
    test_multi_link_parallel(dev, stream);
    test_errors_and_bounds(ctrl, harness, stream);

    const DeviceLink final_link = ctrl.read_device_link();
    std::printf("Summary: cmds=%llu, submitted=%llu, sq_dbs=%llu, cq_dbs=%llu, faults=%u, "
                "protocol_violations=%llu\n",
                static_cast<unsigned long long>(ctrl.commands_processed.load()),
                static_cast<unsigned long long>(final_link.statistics.nvme_submitted),
                static_cast<unsigned long long>(final_link.statistics.sq_doorbells),
                static_cast<unsigned long long>(final_link.statistics.cq_doorbells),
                final_link.state.fault,
                static_cast<unsigned long long>(ctrl.protocol_violations.load()));
    CHECK_TRUE(final_link.state.fault == 0, "unexpected link fault");
    CHECK_TRUE(ctrl.protocol_violations.load() == 0, "unexpected protocol violations");

    harness.destroy();
    ctrl.shutdown();
    CHECK_HIP(hipStreamDestroy(stream));
    std::printf("ALL 6 MOCK-NVME GPU TESTS PASSED!\n");
    return 0;
}
