# Porting Notes: AMD RDNA4 / RDNA3 / RDNA2 + Consumer NVMe SSDs

This fork (`MFlashKV-PLE-RDNA`) ports MFlashKV's local NVMe initiator (`hip-local`), multi-page PRP-list slab streaming engine (`run_slab_batches`), standalone GPU PureLRU (`lru-hip`), and consumer/DRAM-less NVMe target support (`target/` with `TRANSPORT=local`) to **AMD RDNA4, RDNA3, and RDNA2 GPUs** on ROCm/HIP and Linux 6.12+/7.x kernels—with zero `rocm-xio` or RDMA/RoCE dependencies required for local SSD access.

The primary target use case is **cold KV-cache tiering** (and future PLE / expert offloading) with [Radiance](https://github.com/stilldeadcode/radiance) on consumer AMD workstations.

## Supported GPU Architectures (Wave32)

| Family | `--offload-arch` Targets | Example GPUs |
|---|---|---|
| **RDNA4** | `gfx1201`, `gfx1200`, `gfx12-generic` | Radeon AI PRO R9700, RX 9070 XT, RX 9070 |
| **RDNA3** | `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103`, `gfx11-generic` | RX 7900 XTX/XT, Radeon PRO W7900, RX 7800/7700/7600 |
| **RDNA2** | `gfx1030`, `gfx1031`, `gfx1032`, `gfx1036`, `gfx10-3-generic` | RX 6900/6800/6700/6600 XT, Ryzen 7000/8000/9000 iGPU |

Pass a single target or a space-separated list via `ARCH="..."`:

```bash
# Single RDNA4 target (e.g., Radeon AI PRO R9700)
make -j hip-local ARCH=gfx1201 DEPTH=256
make -j lru-hip   ARCH=gfx1201

# Fat binary covering RDNA4 + RDNA3 + RDNA2
make -j hip-local ARCH="gfx12-generic gfx11-generic gfx10-3-generic" DEPTH=256
make -j lru-hip   ARCH="gfx12-generic gfx11-generic gfx10-3-generic"
```

## Summary of Changes

1. **HIP Local NVMe Initiator & Slab Streaming (`src/hip/local.hpp`, `src/hip/local_host.cc`, `src/hip/batch_kernels.hip`, `src/hip/Makefile`)**
   - Added `mflashkv::hip::open_local_link()`, `LocalLinkOptions`, `LinkTransport::Local`, and `run_slab_batches()` with source-level API parity to `mflashkv::cuda`.
   - Added `make hip-local` (`LOCAL_ONLY=1`, `-DMFLASHKV_HIP_LOCAL_ONLY`) so `libmflashkv_hip.a`, `read`, `write`, and `bench_local` compile with only `hipcc`—no `rocm-xio`, `ibverbs`, or `-fgpu-rdc` device linking required.
   - **RDNA WGP Dual-CU Coherency & System-Scope Ordering**:
     - An RDNA WGP spans two CUs with private L0 vector caches. On reads, every wave in the 512-thread (16-wave32) workgroup executes `__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "")` (`buffer_gl1_inv; buffer_gl0_inv` on RDNA2/3; `global_inv scope:SCOPE_SYS` on RDNA4) after CQE arrival so no worker wave reads stale lines from previous SSD DMA cycles, followed by coalesced 128-bit `uint4` (`global_load_b128` / `global_load_dwordx4`) copies.
     - On writes and PRP-list setup, every wave executes `__builtin_amdgcn_fence(__ATOMIC_RELEASE, "")` prior to `__syncthreads()`, and thread 0 rings NVMe doorbells with `__hip_atomic_store(..., __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM)`.
     - NVMe CQE polling uses `__hip_atomic_load(..., __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)` (`glc dlc` on RDNA2, `glc` on RDNA3, `scope:SCOPE_SYS` on RDNA4).
   - Replaced CUDA PTX named barriers (`barrier.sync id, count`) and dynamic Hopper TMA shared memory with a unified top-level `__syncthreads()` finish loop (<=16.5 KiB static LDS at `DEPTH=2048`, ~2.5 KiB at `DEPTH=256`).
   - Added `shadow_db=1` registration fallback in `local_host.cc`: tries `hipHostRegisterMapped | hipHostRegisterIoMemory` for the doorbell mapping, clears `hipGetLastError()` on failure, and falls back to `hipHostRegisterMapped` for host-DRAM shadow doorbells.
   - Uses `wall_clock64()` scaled by `hipDeviceAttributeWallClockRate` (kHz) for wave deadlines across RDNA2/3/4.

2. **HIP PureLRU (`include/mflashkv/lru/hip.hpp`, `lru/hip/lru.hpp`, `lru/hip/lru.hip`, `lru/hip/Makefile`)**
   - Ported standalone GPU `PureLRU` to HIP wave32 (`mflashkv::hip::create_lru`, `seed_lru`, `access_lru`, `destroy_lru`, `lru_view`).
   - Replaced CUDA warp intrinsics with 64-bit-mask HIP wave32 intrinsics (`__ballot_sync`, `__shfl_*_sync`, `__match_any_sync`), butterfly shuffle `warp_reduce_add`, and lockstep `__syncthreads()` pair merges (removing PTX `bar.sync %0, 256`).

3. **Consumer & DRAM-less NVMe SSD Target (`target/mflashkv_target.c`, `target/transport_local.h`)**
   - `enable_hmb=1`: allocates up to 64 MiB Host Memory Buffer for DRAM-less consumer NVMe SSDs.
   - `shadow_db=1`: exposes a host-DRAM shadow doorbell page with an adaptive kernel watcher thread (`mflashkv_db_*`), avoiding PCIe P2P MMIO BAR limitations on consumer root complexes and Linux 6.12+/7.x kernels.
   - Clean queue reset (`reset_io_queues`) on file release so repeated runs and container restarts reuse the same QID cleanly.
   - Linux 6.19+/7.x `dma_buf_attach_ops.invalidate_mappings` compatibility and clear `-ENOSPC` queue-limit diagnostics.

## Integration Notes for Radiance Cold KV

- Radiance (`core/mem/kvtier.h`) packs/scatters KV blocks per `(group, layer)` into contiguous host/device staging extents.
- For **multi-block cold KV spill/restore** (tens of KiB to tens of MiB per layer/conversation chunk), `mflashkv::hip::run_slab_batches()` streams contiguous 4 KiB-aligned extents using 64–128 KiB NVMe PRP-list commands across multiple QIDs without per-page IOPS overhead.
- For **scattered 4 KiB page reads/writes**, `mflashkv::hip::submit_batches()` / `finish_batches()` drive NVMe queues directly from a `hipStream_t` (e.g., Radiance's transfer stream).
- Because `make hip-local` does not use `-fgpu-rdc`, `libmflashkv_hip.a` links directly into standard CMake/Ninja HIP targets.

## Build & Load Example (Arch Linux / RDNA4 + Consumer NVMe SSD)

```bash
# 0. Ensure kernel headers match the running kernel (Arch Linux: sudo pacman -S linux-headers)
# 1. Build local kernel module (no OFED / RDMA required)
make target TRANSPORT=local

# 2. Build HIP local initiator + PureLRU for RDNA4 (override HIPCC if ROCm is not in PATH)
make -j hip-local ARCH=gfx1201 DEPTH=256
make -j lru-hip   ARCH=gfx1201

# 3. Unbind dedicated offline scratch SSD from native nvme driver
echo "$SSD_BDF" | sudo tee /sys/bus/pci/drivers/nvme/unbind

# 4. Load target (DRAM staging hbm=0; enable_hmb=1 for DRAM-less SSDs; shadow_db=1 for consumer PCIe/Linux 7.x)
sudo insmod target/mflashkv_target.ko \
    bdfs="$SSD_BDF" serials="$SSD_SERIAL" \
    enable_hmb=1 shadow_db=1 queue_count=8 queue_depth=256

# 5. Safe read-only smoke test (LBA 0)
sudo build/hip-local/gfx1201/d256/read --local 0 0 1 0 /tmp/lba0.bin

# 6. Destructive multi-queue 4 KiB + slab streaming benchmark (overwrites first 64 MiB of SSD)
sudo build/hip-local/gfx1201/d256/bench_local 0 0 4 64
```
