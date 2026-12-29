# Porting Notes: AMD RDNA4 / RDNA3 / RDNA2 + Consumer NVMe SSDs

This fork (`MFlashKV-PLE-RDNA`) ports MFlashKV's local NVMe initiator (`hip-local`), multi-page PRP-list slab streaming engine (`run_slab_batches`), standalone GPU PureLRU (`lru-hip`), and consumer/DRAM-less NVMe target support (`target/` with `TRANSPORT=local`) to **AMD RDNA4, RDNA3, and RDNA2 GPUs** on ROCm/HIP and Linux 6.12+/7.x kernels—with zero `rocm-xio` or RDMA/RoCE dependencies required for local SSD access.

The primary target use case is **cold KV-cache tiering** (and future PLE / expert offloading) with [Radiance](https://github.com/stilldeadcode/radiance) on consumer AMD workstations.

## Supported GPU Architectures (Wave32)

For complete per-generation kernel module & HIP build recipes (including distro kernel headers, Secure Boot, `HSA_OVERRIDE_GFX_VERSION`, and troubleshooting), see [docs/RDNA_BUILD_GUIDE.md](docs/RDNA_BUILD_GUIDE.md).

| Family | `--offload-arch` Targets | Example GPUs |
|---|---|---|
| **RDNA4** | `gfx1201`, `gfx1200`, `gfx12-generic` | Radeon AI PRO R9700, RX 9070 XT, RX 9070 |
| **RDNA3.5** | `gfx1151`, `gfx1150`, `gfx1152`, `gfx1153`, `gfx11-generic` | Ryzen AI Max "Strix Halo", Ryzen AI 300 "Strix Point", Krackan Point |
| **RDNA3** | `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103`, `gfx11-generic` | RX 7900 XTX/XT, Radeon PRO W7900, RX 7800/7700/7600, Phoenix/Hawk Point |
| **RDNA2** | `gfx1030`, `gfx1031`, `gfx1032`, `gfx1034`, `gfx1035`, `gfx1036`, `gfx10-3-generic` | RX 6900/6800/6700/6600 XT, Ryzen 7000/9000 iGPU |
| **RDNA1** *(exp.)* | `gfx1010`, `gfx1011`, `gfx1012`, `gfx10-1-generic` | RX 5700/5600/5500 XT (compile-verified, untested on HW) |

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
   - Added `mflashkv::open_local_link()` (originally `mflashkv::hip::`, now in upstream's unified `io.hpp` API), `LocalLinkOptions`, `LinkTransport::Local`, and `run_slab_batches()` with source-level API parity to `mflashkv::cuda`.
   - Added `make hip-local` (`LOCAL_ONLY=1`, `-DMFLASHKV_HIP_LOCAL_ONLY`) so `libmflashkv_hip.a`, `read`, `write`, and `bench_local` compile with only `hipcc`—no `rocm-xio`, `ibverbs`, or `-fgpu-rdc` device linking required.
   - **RDNA WGP Dual-CU Coherency & System-Scope Ordering**:
     - An RDNA WGP spans two CUs with private L0 vector caches. On reads, every wave in the 512-thread (16-wave32) workgroup executes `__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "")` (`buffer_gl1_inv; buffer_gl0_inv` on RDNA2/3; `global_inv scope:SCOPE_SYS` on RDNA4) after CQE arrival so no worker wave reads stale lines from previous SSD DMA cycles, followed by coalesced 128-bit `uint4` (`global_load_b128` / `global_load_dwordx4`) copies.
     - On writes and PRP-list setup, every wave executes `__builtin_amdgcn_fence(__ATOMIC_RELEASE, "")` prior to `__syncthreads()`, and thread 0 rings NVMe doorbells with `__hip_atomic_store(..., __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM)`.
     - NVMe CQE polling uses `__hip_atomic_load(..., __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)` (`glc dlc` on RDNA2, `glc` on RDNA3, `scope:SCOPE_SYS` on RDNA4).
   - Replaced CUDA PTX named barriers (`barrier.sync id, count`) and dynamic Hopper TMA shared memory with a unified top-level `__syncthreads()` finish loop (<=16.5 KiB static LDS at `DEPTH=2048`, ~2.5 KiB at `DEPTH=256`).
   - Added `shadow_db=1` registration fallback in `local_host.cc`: tries `hipHostRegisterMapped | hipHostRegisterIoMemory` for the doorbell mapping, clears `hipGetLastError()` on failure, and falls back to `hipHostRegisterMapped` for host-DRAM shadow doorbells.
   - Uses `wall_clock64()` scaled by `hipDeviceAttributeWallClockRate` (kHz) for wave deadlines across RDNA2/3/4.

   - Added `examples/hip/test_local_mock.cc` (RAM-backed mock NVMe controller exercising real GPU kernels without an SSD or kernel module) and `examples/hip/bench_local.cc` (multi-queue 4 KiB + PRP-list slab streaming benchmark).

2. **HIP PureLRU (`include/mflashkv/lru/hip.hpp`, `lru/hip/lru.hpp`, `lru/hip/lru.hip`, `lru/hip/test_lru.cc`, `lru/hip/Makefile`)**
   - Ported standalone GPU `PureLRU` to HIP wave32 (`mflashkv::hip::create_lru`, `seed_lru`, `access_lru`, `destroy_lru`, `lru_view`).
   - Replaced CUDA warp intrinsics with 64-bit-mask HIP wave32 intrinsics (`__ballot_sync`, `__shfl_*_sync`, `__match_any_sync`), butterfly shuffle `warp_reduce_add`, and lockstep `__syncthreads()` pair merges (removing PTX `bar.sync %0, 256`).
   - Guards `warpSize == 32 && cooperativeLaunch` in `create_lru()` (returning `hipErrorNotSupported` on 1-CU iGPUs without cooperative grid launch such as `gfx1036`).

3. **Consumer & DRAM-less NVMe SSD Target (`target/mflashkv_target.c`, `target/transport_local.h`)**
   - `enable_hmb=1`: allocates up to 64 MiB Host Memory Buffer for DRAM-less consumer NVMe SSDs.
   - `shadow_db=1`: exposes a host-DRAM shadow doorbell page with an adaptive kernel watcher thread (`mflashkv_db_*`), avoiding PCIe P2P MMIO BAR limitations on consumer root complexes and Linux 6.12+/7.x kernels.
   - Clean queue reset (`reset_io_queues`) on file release so repeated runs and container restarts reuse the same QID cleanly.
   - Linux 6.19+/7.x `dma_buf_attach_ops.invalidate_mappings` compatibility and clear `-ENOSPC` queue-limit diagnostics.
   - Opening `/dev/mflashkv_target` enforces `capable(CAP_SYS_RAWIO)` (use `sudo` on the host or `--cap-add=SYS_RAWIO` in containers).

## Verified Hardware Results (Arch Linux 7.3.8 + WD_BLACK SN850X 1TB)

Tested on Arch Linux (`7.3.8-arch1-1`), ROCm 7.x (`hipcc` / AMD clang 24), WD_BLACK SN850X 1000GB formatted to native 4096-byte LBAs (`lbaf=1`, `shadow_db=1`, `queue_count=8`, `queue_depth=256`, `hbm=0`):

- **RDNA4 (`gfx1201`, AMD Radeon AI PRO R9700)**:
  - `test_local_mock`: **6/6 PASS** (`cmds=3144`, `faults=0`, `protocol_violations=0`).
  - `bench_local 0 0 4 64`:
    - Slab Read 64 MiB (1Q, 128 KiB PRP-list): **`6.77 GB/s` avg / `7.14 GB/s` best** (`9.40 ms`), `mismatches=0` (PCIe Gen4 x4 line rate).
    - Slab KV 16 MiB (1Q, 128 KiB): **`6.64 GB/s` avg / `6.99 GB/s` best** (`2.40 ms`); 64 KiB: **`6.58 GB/s` avg / `7.02 GB/s` best** (`2.39 ms`).
    - Slab Write 64 MiB (1Q, 128 KiB, no-FUA): **`6.03 GB/s`** (`11.12 ms`).
    - 4 KiB Random Read x 4096 (4Q, Pipelined): **`441 kIOPS`** (`1.80 GB/s`, `9.30 ms`).
    - 4 KiB Seq Read 64 MiB (4Q, Pipelined): **`1.98 GB/s` avg / `1.99 GB/s` best** (`33.78 ms`), `mismatches=0`.
  - `lru/hip/test_lru`: **5/5 PASS**, **`74.43 us/batch` (`3.44 M keys/s`)** for 1024 slots / 256 keys per batch.
- **RDNA2 (`gfx1036`, AMD Radeon 610M 1-CU iGPU)**:
  - `test_local_mock`: **6/6 PASS** on both `gfx1036/d256` and `gfx10-3-generic/d2048`.
  - `bench_local 0 0 4 64`: Slab Read 64 MiB (1Q, 128 KiB) **`6.87 GB/s` avg / `6.93 GB/s` best**, Slab KV 16 MiB **`7.06 GB/s` best**, Slab Write 64 MiB **`4.25 GB/s`**, 4 KiB Random Read **`437 kIOPS`**, `mismatches=0`.
  - `lru/hip/test_lru`: cleanly returns `hipErrorNotSupported` (`coopLaunch=0`).

## Integration Notes for Radiance Cold KV

- **Policy layer (`core/mem/kvtier.h`, `IdleTiers`)**: tracks per-slot residency (`KVTier::Device`, `KVTier::Host`, extensible with `KVTier::Disk` / NVMe slab backing) and emits `TierJob` (`WriteBack`, `ToDevice`, `DropHost`) without moving bytes itself.
- **Transfer runner (`core/runtime/tierexec.h`, `core/runtime/tierexec.cpp`, `TierExec`)**: already gathers scattered layer-major KV rows into a contiguous GPU VRAM staging buffer `stage_` (`max_batch_ * entry_bytes_`) on a dedicated asynchronous transfer stream `RadStream stream_` ordered via `ev_compute_` / `ev_copy_`, then copies contiguous runs in `TierExec::copy_runs()`.
- **Direct NVMe slab seam**: routing cold-tier runs in `TierExec::copy_runs()` to `mflashkv::run_slab_batches()` (with 4 KiB-aligned slot LBA stride `slot_blocks = (slot_bytes + 4095) / 4096`, `chunk_blocks = 32` / 128 KiB, `fua = false` on a single `IoLink` queue) streams directly between `stage_` (VRAM) and raw NVMe on `stream_` at ~6–7 GB/s with zero host-RAM bounce buffer or filesystem/page-cache overhead.
- **Container & linking notes**:
  - `make hip-local` does not use `-fgpu-rdc`, so `libmflashkv_hip.a` links directly into standard CMake/Ninja HIP targets.
  - Docker containers hosting Radiance need `--device=/dev/mflashkv_target --cap-add=SYS_RAWIO --ulimit memlock=-1` alongside `/dev/kfd` and `/dev/dri`.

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
