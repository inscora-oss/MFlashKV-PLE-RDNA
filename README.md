# MFlashKV-PLE-RDNA

[![License: MIT](https://img.shields.io/badge/License-MIT-007EC6.svg)](LICENSE)
[![Paper: PDF](https://img.shields.io/badge/Paper-PDF-B45309.svg)](docs/MFlashKV-MiniMax.pdf)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C.svg?logo=cplusplus&logoColor=white)](Makefile)
[![AMD RDNA2/3/4](https://img.shields.io/badge/AMD-RDNA2%2F3%2F4_HIP-ED1C24.svg?logo=amd&logoColor=white)](#quick-user-guide-amd-rdna--normal-nvme-hardware)
[![NVMe: 4 KiB + Multi-Page Slabs](https://img.shields.io/badge/NVMe-4_KiB_%2B_Slabs-6F42C1.svg)](API_IOLINK.md)

[Read the upstream paper (PDF)](docs/MFlashKV-MiniMax.pdf) · [Per-RDNA build guide](docs/RDNA_BUILD_GUIDE.md) · [RDNA2/3/4 & regular NVMe porting notes](PORTING_RDNA_NVME.md) · [API and ownership](API_IOLINK.md) · [Transport design](DESIGN.md)

**MFlashKV-PLE-RDNA** is a consumer-hardware AMD fork of [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) that brings GPU-driven local raw NVMe block I/O, multi-page PRP-list slab streaming, and GPU PureLRU to **AMD RDNA4 (`gfx1200`/`gfx1201`), RDNA3 (`gfx1100`/`gfx1101`/`gfx1102`), and RDNA2 (`gfx1030`/`gfx1031`/`gfx1032`/`gfx1036`) GPUs**, **standard consumer/enterprise and DRAM-less NVMe SSDs**, and **modern Linux 6.12+/7.x kernels**—without requiring `rocm-xio`, RDMA/RoCE NICs, or enterprise-only SSD whitelists for local SSD access.

The primary goal of this fork is **cold KV-cache tiering** (and future PLE / expert offloading) for [Radiance](https://github.com/stilldeadcode/radiance) on workstation and homelab AMD GPUs.

MFlashKV lets accelerator kernels read and write 4 KiB blocks (and, in this fork, contiguous multi-page slabs up to 512 KiB per NVMe command) directly on an NVMe SSD. Each `IoLink` owns one NVMe I/O queue pair, driven directly from a `hipStream_t`, while the `mflashkv_target.ko` Linux kernel module owns the controller and exports its queues, staging slots, and doorbells via `/dev/mflashkv_target`.

---

## What's Different in This Fork

| Area | Upstream `MiniMax-AI/MFlashKV` | This Fork (`MFlashKV-PLE-RDNA`) |
|---|---|---|
| **AMD HIP local NVMe (`hip-local`)** | HIP backend supports RoCEv2 only (requires `ROCm/rocm-xio` + RDMA NIC + `-fgpu-rdc`) | Adds **`make hip-local`** (`open_local_link`, `LinkTransport::Local`) for **RDNA4, RDNA3, and RDNA2** with **zero `rocm-xio` or RDMA dependencies**. Uses wave32 + 16-wave coalesced 128-bit (`uint4`) transfers with explicit WGP dual-CU system-scope cache coherency fences and system-scope CQE/doorbell atomics |
| **Multi-page slab streaming engine** | Single 4 KiB block requests (`submit_batches` / `finish_batches`) | Adds **`mflashkv::run_slab_batches()`** (`SlabRequest` / `SlabBatch`): a sliding-window PRP-list multi-page NVMe engine streaming contiguous extents up to 512 KiB per NVMe command while reusing existing link staging slots (zero kernel ABI changes) |
| **HIP PureLRU (`lru-hip`)** | Not available for AMD HIP | Adds **PureLRU** for **HIP wave32** (`include/mflashkv/lru/hip.hpp`, `make lru-hip`) with butterfly-shuffle reductions and lockstep `__syncthreads()` pair merges for RDNA2/3/3.5/4 |
| **NVMe SSD compatibility** | Targets enterprise drives with onboard DRAM | Adds **`enable_hmb=1`** (allocates up to 64 MiB Host Memory Buffer for DRAM-less consumer NVMe drives) and clearer `-ENOSPC` controller queue-limit diagnostics |
| **Doorbell & Linux 6.12+/7.x support** | Requires direct GPU MMIO BAR mapping (`*HostRegisterIoMemory`) and pre-6.19 `dma_buf` ops | Adds opt-in **`shadow_db=1`** host-DRAM shadow doorbell with an adaptive per-queue kernel watcher thread (works on consumer PCIe root complexes and Linux 6.12+/7.x kernels where direct GPU→NVMe MMIO BAR mapping is unavailable), plus Linux 6.19+/7.x `dma_buf_attach_ops.invalidate_mappings` compatibility |
| **Queue reuse, tests & benchmarking** | Local DRAM queues are reset on close (upstream since 2026-12); no HIP local tests or benchmarks | Keeps that reuse behaviour through upstream's queue recycling, so repeated runs and container restarts reuse the same QID cleanly; adds **`bench_local`** (multi-queue 4 KiB + slab benchmark), **`test_local_mock`** (no-SSD userspace mock-NVMe GPU test), and **`test_lru`** (HIP PureLRU hardware test) |

---

## Verified Hardware Benchmarks

Measured on **Arch Linux (`7.3.8-arch1-1`)**, **ROCm 7.x**, **`WD_BLACK SN850X 1000GB`** (PCIe Gen4 x4, formatted to native 4096 B LBAs, `shadow_db=1`, `queue_count=8`, `queue_depth=256`, `hbm=0`) via `bench_local 0 0 4 64`:

| Workload | RDNA4 (`gfx1201`, Radeon AI PRO R9700) | RDNA2 (`gfx1036`, Radeon 610M iGPU) |
|---|---|---|
| **64 MiB Slab Read** (1Q, 128 KiB PRP-list) | **6.77 GB/s avg / 7.14 GB/s best** (`9.40 ms`) | **6.87 GB/s avg / 6.93 GB/s best** (`9.69 ms`) |
| **16 MiB KV Slab Restore** (1Q, 128 KiB) | **6.64 GB/s avg / 6.99 GB/s best** (`2.40 ms`) | **6.72 GB/s avg / 7.06 GB/s best** (`2.38 ms`) |
| **16 MiB KV Slab Restore** (1Q, 64 KiB) | **6.58 GB/s avg / 7.02 GB/s best** (`2.39 ms`) | **6.65 GB/s avg / 7.05 GB/s best** (`2.38 ms`) |
| **64 MiB Slab Write** (1Q, 128 KiB, no-FUA) | **6.03 GB/s** (`11.12 ms`) | **4.25 GB/s** (`15.77 ms`) |
| **4 KiB Random Read** (4Q, Pipelined, 4096 blks) | **441 kIOPS** (`1.80 GB/s`, `9.30 ms`) | **437 kIOPS** (`1.79 GB/s`, `9.38 ms`) |
| **4 KiB Seq Read** (4Q, Pipelined, 64 MiB) | **1.98 GB/s avg / 1.99 GB/s best** (`33.78 ms`) | **1.96 GB/s avg / 1.97 GB/s best** (`34.10 ms`) |
| **Integrity Check** (4 KiB + 128 KiB slabs) | **`mismatches=0`** | **`mismatches=0`** |

- **HIP PureLRU (`lru/hip/test_lru`) on RDNA4 (`gfx1201`)**: 5/5 tests passed (including 50-step randomized 8192-key / 1024-slot stress verified against CPU reference + GPU `LruView`), **`74.43 µs/batch` (`3.44 M keys/s`)** at 1024 slots / 256 keys per batch.
- **No-SSD Userspace Mock NVMe Test (`test_local_mock`)**: 6/6 tests passed (`3144` NVMe commands, `0` faults, `0` protocol violations) on both `gfx1201` (RDNA4) and `gfx1036` (RDNA2, `d256` and `d2048`).

---

## What It Can Be Used For

- **Cold KV-Cache Tiering for [Radiance](https://github.com/stilldeadcode/radiance):** Spill idle conversation KV caches from `VRAM → Host RAM → Raw NVMe` and restore cold prefixes directly onto the GPU via `run_slab_batches()` (for contiguous layer-major KV extents) or `submit_batches()`/`finish_batches()` (for 4 KiB pages) without filesystem or OS page-cache overhead.
- **3-Tier LLM Offload (`VRAM → Bounded Host RAM → Raw NVMe`):** Offload massive Per-Layer Embedding (PLE) tables or MoE expert weights directly to a dedicated NVMe SSD with predictable per-step latency.
- **Accessible AMD Workstation & Homelab Research:** Run GPU-initiated NVMe I/O on Radeon AI PRO R9700 / RX 9070 (RDNA4), RX 7900 / W7900 (RDNA3), and RX 6800/6900 (RDNA2) with off-the-shelf M.2 NVMe SSDs and no RDMA NIC or `rocm-xio` required.

---

## What It Translates To in Practice

For a single user running an AI agent, adding a raw-NVMe cold KV tier alongside VRAM + host RAM does **not** make a single conversation longer than the model's context window or speed up active decode — instead, it turns **session switching, subagents, and returning to old threads** from tens of seconds of re-prefill into near-instant resumes.

| Scenario (Agent Workload) | VRAM only | With Raw-NVMe Cold KV Tier (MFlashKV) |
|---|---|---|
| **Simultaneous warm 100K-tok threads** | Limited by VRAM / RAM budget | **Hundreds of threads** kept warm across server uptime |
| **Resuming an older 100K-tok thread** | Evicted → tens of seconds cold prefill | Reload KV slabs directly off NVMe → **~0.6–1.0 s** TTFT |
| **Resuming an older 250K-tok thread** | Evicted → ~1+ min cold prefill | Reload KV slabs directly off NVMe → **~1.5–2.5 s** TTFT |
| **Heavy subagent / cron fan-out** | Subagents evict your main thread's KV | Main threads spill cleanly to NVMe and snap back when resumed |

---

## Quick User Guide: AMD RDNA + Normal NVMe Hardware

This guide walks through configuring `MFlashKV-PLE-RDNA` in **local mode** (`TRANSPORT=local` + `make hip-local`) on a Linux workstation (e.g., Arch Linux with Linux 6.12+/7.x) with an AMD RDNA2/RDNA3/RDNA4 GPU and a **dedicated, spare NVMe SSD**.

> **Warning: Use a dedicated spare NVMe SSD—never your OS drive.**
> Unbinding a controller removes all `/dev/nvme*` block devices and filesystems on that drive while the module is loaded. Read-only access preserves existing data, but **any write (`write`, `bench_local`, or application writes) directly overwrites raw 4 KiB LBAs starting at LBA 0 and will destroy partitions/filesystems on that drive.**

### Prerequisites

- **OS / Kernel:** Linux x86-64 with `getconf PAGESIZE` = `4096` and matching kernel headers (on Arch Linux: `sudo pacman -S linux-headers`).
- **GPU & ROCm:** AMD RDNA4 (`gfx1200`/`gfx1201`), RDNA3 (`gfx1100`/`gfx1101`/`gfx1102`), or RDNA2 (`gfx1030`/`gfx1031`/`gfx1032`/`gfx1036`) GPU + ROCm `hipcc` (tested with ROCm 7.x / AMD clang 24).
- **NVMe SSD:** Any dedicated NVMe drive you can safely take offline (consumer or enterprise, DRAM or DRAM-less).

### Step 1: Identify your spare NVMe SSD (`BDF` and `Serial`)

Find the PCI Bus-Device-Function (`SSD_BDF`) and serial number (`SSD_SERIAL`) of your spare NVMe drive, and confirm nothing is mounted or swapping on it:

```bash
lsblk -o NAME,SIZE,MODEL,SERIAL,MOUNTPOINTS
nvme list   # optional, if nvme-cli is installed
```

Suppose your spare drive is `nvme1`:

```bash
export SSD_DEV=nvme1
export SSD_BDF=$(basename "$(readlink -f /sys/class/nvme/${SSD_DEV}/device)")
export SSD_SERIAL=$(cat "/sys/class/nvme/${SSD_DEV}/serial" | xargs)
echo "Target SSD: BDF=$SSD_BDF  SERIAL=$SSD_SERIAL"

# Double-check nothing on this controller is mounted or used as swap
findmnt -S "/dev/${SSD_DEV}*" || true
swapon --show | grep "$SSD_DEV" || true
```

### Step 2: Ensure 4 KiB Native LBA Format & Unbind the SSD

MFlashKV addresses raw **4096-byte LBAs**. Many consumer NVMe SSDs ship formatted to 512-byte sectors by default (`lbads=9`); check the active LBA format with `nvme-cli` and switch to 4096-byte LBAs (`lbads=12`, **destructive — erases the drive**) if needed before unbinding:

```bash
# Check available LBA formats (look for lbads=12 and in_use=yes)
sudo nvme id ns "/dev/${SSD_DEV}n1" | tail -n 5

# If 4096 B (lbads=12) is not active (e.g. lbaf=1 on WD_BLACK SN850X), format it:
# sudo nvme format "/dev/${SSD_DEV}n1" --lbaf=1 --force
```

Unmount any filesystems on the drive, then unbind it from Linux's native `nvme` driver:

```bash
echo "$SSD_BDF" | sudo tee /sys/bus/pci/drivers/nvme/unbind
```

### Step 3: Build the local kernel module, HIP initiator, and HIP PureLRU

No RDMA, OFED, or `rocm-xio` packages are needed for local mode. See the **[Per-RDNA Build Guide](docs/RDNA_BUILD_GUIDE.md)** for full per-generation recipes (RDNA 4, RDNA 3.5, RDNA 3, RDNA 2, distro kernel headers, and troubleshooting).

```bash
# 1. Build the local NVMe target kernel module + target_ctl (same for all RDNA generations)
make target TRANSPORT=local

# 2. Build libmflashkv_hip.a and local tools (read, write, bench_local, test_local_mock)
#    Adjust ARCH for your GPU:
#      RDNA4:   gfx1201 (Radeon AI PRO R9700 / RX 9070 XT), gfx1200 (RX 9070), gfx12-generic
#      RDNA3.5: gfx1151 (Strix Halo), gfx1150 (Strix Point), gfx11-generic
#      RDNA3:   gfx1100 (RX 7900 XTX/XT / W7900), gfx1101, gfx1102, gfx1103, gfx11-generic
#      RDNA2:   gfx1030 (RX 6800/6900), gfx1031, gfx1032, gfx1036, gfx10-3-generic
make -j hip-local ARCH=gfx1201 DEPTH=256

#    Or build a single fat binary covering RDNA4 + RDNA3/3.5 + RDNA2:
# make -j hip-local ARCH="gfx12-generic gfx11-generic gfx10-3-generic" DEPTH=256

# 3. (Optional) Build standalone HIP PureLRU
make -j lru-hip ARCH=gfx1201
```

If `hipcc` is not in your `PATH`, pass `HIPCC=/path/to/hipcc`. Artifacts are written to `build/hip-local/<ARCH>/d<DEPTH>/` (`libmflashkv_hip.a`, `read`, `write`, `bench_local`) and `build/lru/hip/<ARCH>/libmflashkv_lru_hip.a`.

### Step 4: Load `mflashkv_target.ko`

Load the kernel module for your unbound SSD. Choose flags matching your SSD and kernel:

| Module parameter | When to set it |
|---|---|
| `bdfs="$SSD_BDF" serials="$SSD_SERIAL"` | **Required.** Authenticates the exact controller to claim (all NVMe PCI vendors are accepted by default unless restricted via `vendor_ids=...`). |
| `enable_hmb=1` | Recommended for **DRAM-less NVMe SSDs** (allocates up to 64 MiB Host Memory Buffer for FTL metadata). Harmless no-op if the drive does not request HMB. |
| `shadow_db=1` | **Recommended on consumer AMD platforms and Linux 6.12+/7.x** where direct GPU→NVMe MMIO BAR writes (`hipHostRegisterIoMemory`) are unavailable across the PCIe root complex. |
| `queue_count=8` | Consumer NVMe drives typically support 4–16 I/O queue pairs (not the enterprise default of 160). If too high, `dmesg` reports the drive's exact limit. |
| `queue_depth=256` | Matches `DEPTH=256` from the HIP build (valid values: `256`, `512`, `1024`, `2048`). |

```bash
sudo insmod target/mflashkv_target.ko \
    bdfs="$SSD_BDF" \
    serials="$SSD_SERIAL" \
    enable_hmb=1 \
    shadow_db=1 \
    queue_count=8 \
    queue_depth=256

# Verify takeover and HMB / queue setup in kernel logs
dmesg | grep -i mflashkv | tail -n 20
ls -l /dev/mflashkv_target
```

> **Tip:** Keep the default DRAM staging (`hbm=0`) on consumer RDNA workstations.

### Step 5: Smoke tests and benchmarks

**No-SSD userspace mock NVMe test** (safe to run without unbinding a drive or loading `mflashkv_target.ko`):

```bash
build/hip-local/gfx1201/d256/test_local_mock 0
```

**Safe read-only SSD test** (reads 4 KiB LBA 0 from controller `0`, QID `1`, on GPU `0` without modifying the SSD):

```bash
sudo build/hip-local/gfx1201/d256/read --local 0 0 1 0 /tmp/lba0.bin
ls -lh /tmp/lba0.bin
```

**Multi-queue throughput & IOPS benchmark** (**destructive — overwrites the first `SIZE_MB` of the SSD**):

```bash
# Usage: bench_local [GPU=0] [INDEX=0] [QUEUES=4] [SIZE_MB=64]
sudo build/hip-local/gfx1201/d256/bench_local 0 0 4 64
```

`bench_local` validates data integrity and reports sequential/random 4 KiB IOPS as well as multi-page slab streaming bandwidth (`run_slab_batches`). Note that opening `/dev/mflashkv_target` requires `CAP_SYS_RAWIO` (use `sudo` on the host or `--cap-add=SYS_RAWIO` in Docker).

### Step 6: Using `/dev/mflashkv_target` inside Docker (e.g., Radiance)

Pass the AMD ROCm devices, the target character device, `CAP_SYS_RAWIO` (required to claim a queue and map doorbells), and unlimited `memlock`:

```bash
docker run \
    --device /dev/kfd \
    --device /dev/dri \
    --device /dev/mflashkv_target \
    --cap-add SYS_RAWIO \
    --ulimit memlock=-1 \
    ...
```

### Step 7: Clean shutdown and restoring the SSD to Linux

Close all processes using `/dev/mflashkv_target`, stop the target controller, unload the module, and rebind the native `nvme` driver:

```bash
sudo target/target_ctl stop 0
sudo rmmod mflashkv_target
echo "$SSD_BDF" | sudo tee /sys/bus/pci/drivers/nvme/bind

# Confirm the drive is back under Linux
lsblk -o NAME,SIZE,MODEL,SERIAL
```

---

## Architecture & Build Matrix

The HIP library uses upstream's unified C++ API: include `<mflashkv/io.hpp>` (the build defines `MFLASHKV_BACKEND_HIP`) and call `mflashkv::open_local_link`, `submit_batches`, `finish_batches` and `run_slab_batches`. Upstream's experimental Shared mode (borrowed Linux poll queues, x86-64 Linux 5.15/6.8, see [target/README.md](target/README.md#shared-mode)) is CUDA-only: `open_local_link` on HIP returns `-EINVAL` for a Shared target, and the module rejects `shadow_db=1` together with `shared=`.

| Component | Requirements | Command |
|---|---|---|
| **HIP local (RDNA2/3/3.5/4)** | Linux x86-64, AMD RDNA2/3/3.5/4 GPU, ROCm `hipcc`, C++17 (no `rocm-xio` or RDMA required) | `make -j hip-local ARCH=gfx1201 DEPTH=256` |
| **HIP PureLRU (RDNA2/3/3.5/4)** | AMD RDNA2/3/3.5/4 GPU (wave32 + cooperative launch), ROCm `hipcc`, C++17 | `make -j lru-hip ARCH=gfx1201` |
| **SSD target (local)** | Linux kernel headers matching running kernel (no OFED / RDMA required) | `make target TRANSPORT=local` |

### HIP PureLRU

[PureLRU for HIP](include/mflashkv/lru/hip.hpp) is a standalone, high-performance GPU LRU cache manager for RDNA2/3/4 workloads (requires wave32 and `hipDeviceAttributeCooperativeLaunch = 1`). It tracks integer keys and physical slots on the GPU; the application owns the data and decides how to fill misses.

```sh
make lru-hip ARCH=gfx1201   # or gfx1100, gfx1030, "gfx12-generic gfx11-generic gfx10-3-generic"
build/lru/hip/gfx1201/test_lru 0   # run hardware correctness + throughput test
```

Include `<mflashkv/lru/hip.hpp>` and link `build/lru/hip/<ARCH>/libmflashkv_lru_hip.a`. The API lives in `mflashkv::hip` (`create_lru`, `seed_lru`, `access_lru`, `lru_view`, `destroy_lru`).
