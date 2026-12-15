# RDNA Build Guide (Kernel Module, HIP Initiator & PureLRU)

This guide covers building and loading **every component** of `MFlashKV-PLE-RDNA` across all AMD RDNA GPU generations (**RDNA 4, RDNA 3.5, RDNA 3, RDNA 2, and experimental RDNA 1**):

1. **Kernel Module (`target/mflashkv_target.ko` + `target/target_ctl`)** — *GPU-generation agnostic* (depends on your Linux kernel headers, not your RDNA version).
2. **HIP Local NVMe Initiator (`libmflashkv_hip.a` + `read`, `write`, `bench_local`, `test_local_mock`)** — *RDNA-target specific* (`ARCH=...`, `DEPTH=...`).
3. **HIP PureLRU (`libmflashkv_lru_hip.a` + `test_lru`)** — *RDNA-target specific* (`ARCH=...`), requires Wave32 + cooperative grid launch.

---

## 1. Detect Your GPU Target (`gfx` Architecture)

Check what ROCm reports for your GPU(s):

```bash
rocminfo | grep -E "Name:|Marketing Name:"
```

If `hipcc` is installed outside your default `PATH` (for example `/opt/rocm/bin/hipcc` or a Python venv), set `HIPCC` once and pass it to `make`:

```bash
export ROCM=/opt/rocm
export HIPCC="$ROCM/bin/hipcc"
export LD_LIBRARY_PATH="$ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

To auto-detect the installed GPU at build time on the same machine, you can pass `ARCH=native` (the default). For reproducible builds, multi-GPU machines, or container images, pass explicit `ARCH=...` values from the table below.

---

## 2. Complete RDNA Generation Matrix

| RDNA Generation | `--offload-arch` (`ARCH`) Targets | Generic Fat Target | Representative GPUs / APUs | `hip-local` Status | `lru-hip` Status | Recommended ROCm |
|---|---|---|---|---|---|---|
| **RDNA 4** | `gfx1201`, `gfx1200` | `gfx12-generic` | Radeon AI PRO R9700, RX 9070 XT, RX 9070, RX 9060 XT | **HW Verified** (`gfx1201`) | **HW Verified** (`gfx1201`, `3.44 M keys/s`) | ROCm 6.4+ / 7.x |
| **RDNA 3.5** | `gfx1151`, `gfx1150`, `gfx1152`, `gfx1153` | `gfx11-generic` | Ryzen AI Max "Strix Halo" (`gfx1151`), Ryzen AI 300 "Strix Point" (`gfx1150`), Krackan Point (`gfx1152`/`gfx1153`) | **Compile Verified** | **Compile Verified** (requires `coopLaunch=1`) | ROCm 6.3+ / 7.x |
| **RDNA 3** | `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103` | `gfx11-generic` | RX 7900 XTX/XT/GRE / W7900 (`gfx1100`), RX 7800/7700 XT / W7700 (`gfx1101`), RX 7600/XT (`gfx1102`), Phoenix/Hawk Point iGPU (`gfx1103`) | **Compile & ISA Verified** | **Compile Verified** (dGPUs: `coopLaunch=1`; small iGPUs may lack `coopLaunch`) | ROCm 6.0+ / 7.x |
| **RDNA 2** | `gfx1030`, `gfx1031`, `gfx1032`, `gfx1034`, `gfx1035`, `gfx1036` | `gfx10-3-generic` | RX 6950/6900/6800 XT / W6800 (`gfx1030`), RX 6750/6700 XT (`gfx1031`), RX 6650/6600 XT (`gfx1032`), RX 6500/6400 (`gfx1034`), Rembrandt (`gfx1035`), Ryzen 7000/9000 iGPU (`gfx1036`) | **HW Verified** (`gfx1036`, `d256` & `d2048`) | **Compile Verified** (`gfx1036` 1-CU iGPU returns `hipErrorNotSupported` due to `coopLaunch=0`) | ROCm 6.0+ / 7.x |
| **RDNA 1** *(experimental)* | `gfx1010`, `gfx1011`, `gfx1012` | `gfx10-1-generic` | RX 5700 XT / 5700 (`gfx1010`), RX 5600 XT (`gfx1011`), RX 5500 XT (`gfx1012`) | **Compile Verified** *(untested on HW)* | **Compile Verified** *(untested on HW)* | ROCm build with `gfx101x` runtime support |

> **Important (`DEPTH` vs `queue_depth`):**
> `DEPTH` in `make hip-local DEPTH=<N>` sets the maximum NVMe queue depth supported by the compiled HIP kernels (`256`, `512`, `1024`, or `2048`). It must be **greater than or equal to** the `queue_depth=` parameter passed to `mflashkv_target.ko`. For consumer NVMe SSDs, **`DEPTH=256`** with **`queue_depth=256`** is recommended (lowest LDS usage, ~2.5 KiB/workgroup, full Gen4 line rate on 128 KiB slabs).

---

## 3. Build the Kernel Module (`mflashkv_target.ko`) — All RDNA Generations

The Linux kernel module does **not** depend on your RDNA version, ROCm, OFED, or `rocm-xio` when built with `TRANSPORT=local`. Build it once per running Linux kernel.

### 3.1 Install Kernel Headers & Build Tools

- **Arch Linux / CachyOS / EndeavourOS:**
  ```bash
  # Match your running kernel package (linux-headers, linux-lts-headers, linux-zen-headers, etc.)
  sudo pacman -S --needed base-devel linux-headers nvme-cli
  ```
- **Ubuntu / Debian:**
  ```bash
  sudo apt-get update
  sudo apt-get install -y build-essential "linux-headers-$(uname -r)" nvme-cli
  ```
- **Fedora / RHEL / Rocky / AlmaLinux:**
  ```bash
  sudo dnf install -y gcc make "kernel-devel-$(uname -r)" nvme-cli
  ```
- **openSUSE:**
  ```bash
  sudo zypper install -y gcc make kernel-default-devel nvme-cli
  ```

### 3.2 Build `mflashkv_target.ko` and `target_ctl`

```bash
make target TRANSPORT=local
```

This produces:
- `target/mflashkv_target.ko` — out-of-tree Linux kernel module (tested up through Linux `7.3.x`)
- `target/target_ctl` — userspace control CLI (`stop`, `status`, etc.)

> **Clang-built kernels (e.g., CachyOS LTO / custom LLVM kernels):**
> If your kernel was built with Clang (`grep -i clang /proc/version`), pass `LLVM=1`:
> ```bash
> make -C target TRANSPORT=local LLVM=1
> ```
>
> **Custom kernel build tree:**
> Override `KDIR=/path/to/kernel/build` if building for a non-running kernel.

### 3.3 Prepare the Dedicated Spare NVMe SSD & Load the Module

> **Warning:** Never bind your OS/root NVMe drive. Formatting to 4 KiB LBAs or running writes/benchmarks destroys all data on the target drive.

```bash
# 1. Identify your SPARE NVMe drive (example: nvme0) and verify nothing is mounted on it
lsblk -o NAME,SIZE,MODEL,SERIAL,MOUNTPOINTS
export SSD_DEV=nvme0
export SSD_BDF=$(basename "$(readlink -f /sys/class/nvme/${SSD_DEV}/device)")
export SSD_SERIAL=$(cat "/sys/class/nvme/${SSD_DEV}/serial" | xargs)
findmnt -S "/dev/${SSD_DEV}*" || true

# 2. Ensure native 4096-byte LBA format (lbads=12, in_use=yes)
sudo nvme id ns "/dev/${SSD_DEV}n1" | tail -n 5
# If active format is 512 B (lbads=9), format to the 4 KiB lbaf index (e.g., lbaf=1 on WD_BLACK SN850X):
# sudo nvme format "/dev/${SSD_DEV}n1" --lbaf=1 --force

# 3. Unbind from Linux's native nvme driver
echo "$SSD_BDF" | sudo tee /sys/bus/pci/drivers/nvme/unbind

# 4. Load mflashkv_target.ko
sudo insmod target/mflashkv_target.ko \
    bdfs="$SSD_BDF" \
    serials="$SSD_SERIAL" \
    enable_hmb=1 \
    shadow_db=1 \
    queue_count=8 \
    queue_depth=256

# 5. Verify takeover
dmesg | grep -i mflashkv | tail -n 10
ls -l /dev/mflashkv_target
```

Key module parameters for consumer/workstation RDNA systems:
- `shadow_db=1`: **Required on most consumer AMD PCIe root complexes and Linux 6.12+/7.x** where direct GPU→NVMe MMIO BAR mapping (`hipHostRegisterIoMemory`) is unavailable. Exposes a host-DRAM shadow doorbell page polled by a kernel watcher thread.
- `enable_hmb=1`: Allocates up to 64 MiB Host Memory Buffer for DRAM-less NVMe drives; harmless no-op on DRAM-equipped drives (e.g., SN850X).
- `hbm=0` *(default)*: Uses host DRAM staging slots (always use `hbm=0` on consumer RDNA).
- `queue_count=8`, `queue_depth=256`: Safe defaults for consumer NVMe controllers (most support 4–16 I/O queue pairs; if too high, `dmesg` prints the controller's hardware limit).
- **Permissions:** Opening `/dev/mflashkv_target` requires `CAP_SYS_RAWIO` (`sudo` on the host, or `--device=/dev/mflashkv_target --cap-add=SYS_RAWIO --ulimit memlock=-1` in Docker).

### 3.4 Optional: Persistent Boot Service & Auto-Rebuild Across Kernel Updates

Because `mflashkv_target.ko` is out-of-tree, a kernel upgrade invalidates the built `.ko`. On `systemd` distros, install a small wrapper script + unit that matches the SSD by serial number (refusing any mounted drive), automatically runs `make -C <repo>/target TRANSPORT=local` whenever `$(uname -r)` changes, and loads the module before `docker.service`:

```bash
# Example /etc/mflashkv-target.conf
SSD_SERIAL="25161X800225"
REPO_DIR="/path/to/MFlashKV-PLE-RDNA"
QUEUE_COUNT=8
QUEUE_DEPTH=256
ENABLE_HMB=1
SHADOW_DB=1
DEV_GROUP="wheel"
```

Also raise `memlock` limits for your user/group (e.g., `/etc/security/limits.d/99-mflashkv-memlock.conf` with `@wheel - memlock unlimited`) if launching host processes directly.

---

## 4. Per-RDNA-Generation Build Recipes (`hip-local` & `lru-hip`)

Always validate your GPU build with `test_local_mock` first — it runs the full GPU NVMe state machine against a userspace RAM-backed mock controller with **no SSD and no kernel module required**.

### 4.1 RDNA 4 (`gfx1201`, `gfx1200`, `gfx12-generic`)

**GPUs:** Radeon AI PRO R9700, RX 9070 XT (`gfx1201`), RX 9070 / RX 9060 XT (`gfx1200` / `gfx1201` — check `rocminfo`).

```bash
# Exact target (example: Radeon AI PRO R9700 / RX 9070 XT)
make -j hip-local ARCH=gfx1201 DEPTH=256
make -j lru-hip   ARCH=gfx1201

# Or generic RDNA 4 build covering all gfx120x SKUs:
make -j hip-local ARCH=gfx12-generic DEPTH=256
make -j lru-hip   ARCH=gfx12-generic

# Verify without SSD (mock NVMe + PureLRU)
build/hip-local/gfx1201/d256/test_local_mock 0
build/lru/hip/gfx1201/test_lru 0

# Real SSD read-only test & 64 MiB multi-queue + slab benchmark (destructive!)
sudo build/hip-local/gfx1201/d256/read --local 0 0 1 0 /tmp/lba0.bin
sudo build/hip-local/gfx1201/d256/bench_local 0 0 4 64
```

**RDNA 4 notes:**
- Emits native `global_inv scope:SCOPE_SYS` / `scope:SCOPE_SYS` system-scope atomics and fences.
- Hardware-verified on Radeon AI PRO R9700 (`gfx1201`) + WD_BLACK SN850X at **7.14 GB/s** slab read, **6.03 GB/s** slab write, **441 kIOPS** 4 KiB random read, and **3.44 M keys/s** `PureLRU`.

---

### 4.2 RDNA 3.5 (`gfx1151`, `gfx1150`, `gfx1152`, `gfx1153`, `gfx11-generic`)

**APUs:** Ryzen AI Max / Max+ "Strix Halo" (`gfx1151`), Ryzen AI 300 "Strix Point" (`gfx1150`), Krackan Point (`gfx1152`, `gfx1153`).

```bash
# Strix Halo (Ryzen AI Max+ 395 / Radeon 8060S)
make -j hip-local ARCH=gfx1151 DEPTH=256
make -j lru-hip   ARCH=gfx1151

# Strix Point (Ryzen AI 9 HX 370 / Radeon 890M)
make -j hip-local ARCH=gfx1150 DEPTH=256
make -j lru-hip   ARCH=gfx1150

# Generic RDNA 3 / 3.5 build
make -j hip-local ARCH=gfx11-generic DEPTH=256
make -j lru-hip   ARCH=gfx11-generic

# Verify without SSD
build/hip-local/gfx1151/d256/test_local_mock 0
build/lru/hip/gfx1151/test_lru 0
```

**RDNA 3.5 notes:**
- Requires **ROCm 6.3+ / 7.x** for native `gfx1150`/`gfx1151` codegen.
- Unified memory APUs share host DRAM with the GPU: keep `hbm=0` and `shadow_db=1` in `mflashkv_target.ko`.
- `test_lru` automatically checks `hipDeviceAttributeCooperativeLaunch`; if an APU SKU reports `coopLaunch=0`, `create_lru()` returns `hipErrorNotSupported` while `hip-local` continues to work normally.

---

### 4.3 RDNA 3 (`gfx1100`, `gfx1101`, `gfx1102`, `gfx1103`, `gfx11-generic`)

**GPUs:**
- `gfx1100`: RX 7900 XTX, RX 7900 XT, RX 7900 GRE, Radeon PRO W7900 / W7800
- `gfx1101`: RX 7800 XT, RX 7700 XT, Radeon PRO W7700
- `gfx1102`: RX 7600 XT, RX 7600, Radeon PRO W7600 / W7500
- `gfx1103`: Ryzen 7040 / 8040 ("Phoenix" / "Hawk Point") Radeon 780M / 760M iGPU

```bash
# Example: RX 7900 XTX / W7900 (replace gfx1100 with gfx1101 / gfx1102 / gfx1103 as needed)
make -j hip-local ARCH=gfx1100 DEPTH=256
make -j lru-hip   ARCH=gfx1100

# Or single generic RDNA 3 binary covering gfx1100/1101/1102/1103:
make -j hip-local ARCH=gfx11-generic DEPTH=256
make -j lru-hip   ARCH=gfx11-generic

# Verify without SSD
build/hip-local/gfx1100/d256/test_local_mock 0
build/lru/hip/gfx1100/test_lru 0
```

**RDNA 3 notes:**
- Emits `buffer_gl1_inv` / `buffer_gl0_inv` WGP dual-CU cache invalidation and `glc` system-scope CQE loads.
- If an older ROCm runtime does not recognize `gfx1101`/`gfx1102`/`gfx1103` natively, either upgrade to ROCm 6.3+/7.x (`ARCH=gfx11-generic`) or build for the overridden target matching `HSA_OVERRIDE_GFX_VERSION` (e.g., `HSA_OVERRIDE_GFX_VERSION=11.0.0` with `ARCH=gfx1100`).

---

### 4.4 RDNA 2 (`gfx1030`, `gfx1031`, `gfx1032`, `gfx1034`, `gfx1035`, `gfx1036`, `gfx10-3-generic`)

**GPUs:**
- `gfx1030`: RX 6950 XT, RX 6900 XT, RX 6800 XT, RX 6800, Radeon PRO W6800 / V620
- `gfx1031`: RX 6750 XT, RX 6700 XT, RX 6700
- `gfx1032`: RX 6650 XT, RX 6600 XT, RX 6600, Radeon PRO W6600
- `gfx1034`: RX 6500 XT, RX 6400
- `gfx1035`: Ryzen 6000 ("Rembrandt") Radeon 680M / 660M iGPU
- `gfx1036`: Ryzen 7000 / 9000 ("Raphael" / "Granite Ridge") Radeon 610M iGPU

```bash
# Example: RX 6800/6900 XT (gfx1030)
make -j hip-local ARCH=gfx1030 DEPTH=256
make -j lru-hip   ARCH=gfx1030

# Example: Ryzen 7000/9000 iGPU (gfx1036, hardware-verified)
make -j hip-local ARCH=gfx1036 DEPTH=256

# Or single generic RDNA 2 binary covering all gfx103x GPUs:
make -j hip-local ARCH=gfx10-3-generic DEPTH=256
make -j lru-hip   ARCH=gfx10-3-generic

# Verify without SSD (use GPU index 1 if iGPU is secondary behind a dGPU)
build/hip-local/gfx1030/d256/test_local_mock 0
build/lru/hip/gfx1030/test_lru 0
```

**RDNA 2 notes:**
- Emits `buffer_gl1_inv` / `buffer_gl0_inv` fences and `glc dlc` system-scope CQE loads across WGP dual-CU L0 caches.
- **ROCm SKU override:** On ROCm versions that only ship runtime libraries for `gfx1030`, RX 6700/6600/6500 (`gfx1031`/`gfx1032`/`gfx1034`) users should either use ROCm 6.3+/7.x with `ARCH=gfx10-3-generic` or set `HSA_OVERRIDE_GFX_VERSION=10.3.0` and compile with `ARCH=gfx1030`.
- **Small iGPUs (`gfx1036`, 1 CU):** `hip-local` and `run_slab_batches` are hardware-verified at **7.06 GB/s** slab read and **437 kIOPS** 4 KiB random read. `lru-hip` requires `cooperativeLaunch=1` and cleanly returns `hipErrorNotSupported` on 1-CU iGPUs.
- **Multi-GPU selection:** On systems with both a dGPU (GPU 0) and an RDNA2 iGPU (GPU 1), pass `ROCR_VISIBLE_DEVICES=1` (and GPU index `0` to the CLI) or pass GPU index `1` directly.

---

### 4.5 RDNA 1 (`gfx1010`, `gfx1011`, `gfx1012`, `gfx10-1-generic`) — Experimental

**GPUs:** RX 5700 XT / 5700 (`gfx1010`), RX 5600 XT (`gfx1011`), RX 5500 XT (`gfx1012`).

```bash
make -j hip-local ARCH=gfx1010 DEPTH=256
make -j lru-hip   ARCH=gfx1010

# Or generic RDNA 1 target:
make -j hip-local ARCH=gfx10-1-generic DEPTH=256
make -j lru-hip   ARCH=gfx10-1-generic

# Always test mock NVMe first on experimental targets!
build/hip-local/gfx1010/d256/test_local_mock 0
build/lru/hip/gfx1010/test_lru 0
```

**RDNA 1 caveats:**
- Compiles cleanly on ROCm 6.x/7.x (Wave32), but is **not yet hardware-verified**.
- Recent upstream ROCm releases no longer officially support RDNA 1 in the runtime; you will need a ROCm/HIP runtime build that retains `gfx1010`/`gfx1012` support (e.g., distro ROCm packages with `gfx1010` enabled). Avoid blindly setting `HSA_OVERRIDE_GFX_VERSION=10.3.0` unless your runtime specifically supports it, as RDNA 1 lacks several RDNA 2 ISA instructions.

---

### 4.6 Universal Multi-RDNA Fat Binary (RDNA 4 + RDNA 3/3.5 + RDNA 2)

To build a single `libmflashkv_hip.a`, `libmflashkv_lru_hip.a`, and set of CLI tools that run across **all** RDNA 2, RDNA 3, RDNA 3.5, and RDNA 4 GPUs (ideal for Docker images or multi-GPU hosts):

```bash
make -j hip-local ARCH="gfx12-generic gfx11-generic gfx10-3-generic" DEPTH=256
make -j lru-hip   ARCH="gfx12-generic gfx11-generic gfx10-3-generic"
```

Artifacts are written to:
- `build/hip-local/gfx12-generic+gfx11-generic+gfx10-3-generic/d256/`
- `build/lru/hip/gfx12-generic+gfx11-generic+gfx10-3-generic/`

If you need queues deeper than 256 (e.g., enterprise SSDs with `queue_depth=1024` or `2048`), change `DEPTH=256` to `DEPTH=2048`.

---

## 5. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `hipErrorNoBinaryForGpu` (`209`) | Binary was compiled for a different `ARCH` than the runtime GPU (or `HSA_OVERRIDE_GFX_VERSION` changed the reported arch) | Match `ARCH` to `rocminfo` (or build with the fat generic targets in §4.6). |
| `open_local_link: Operation not permitted` | `mflashkv_target.ko` enforces `CAP_SYS_RAWIO` | Run with `sudo` on the host, or `--cap-add=SYS_RAWIO --ulimit memlock=-1` in Docker. |
| `insmod: ERROR: could not insert module ... Key was rejected by service` | UEFI Secure Boot requires signed kernel modules | Disable Secure Boot or sign `target/mflashkv_target.ko` with your enrolled MOK key. |
| `insmod` fails with `-ENOSPC` in `dmesg` | `queue_count` exceeds the consumer NVMe SSD's hardware I/O queue limit | Lower `queue_count` (e.g., `queue_count=4` or `queue_count=8`) to match the limit printed in `dmesg`. |
| `hipHostRegisterIoMemory` fails or NVMe commands time out on consumer board | Direct GPU→NVMe PCIe MMIO BAR mapping unsupported on root complex / Linux 6.12+/7.x | Reload `mflashkv_target.ko` with `shadow_db=1`. |
| Corrupted reads or LBA out-of-range on 512 B drive | SSD is formatted to 512 B LBAs (`lbads=9`) instead of 4096 B (`lbads=12`) | Format the spare SSD to 4 KiB native LBAs (`sudo nvme format /dev/nvmeXn1 --lbaf=<4k_idx> --force`) before unbinding. |
| `create_lru` returns `hipErrorNotSupported` (`801`) | GPU has `hipDeviceAttributeCooperativeLaunch = 0` (e.g., 1-CU `gfx1036` iGPU) | Expected for `lru-hip`; `hip-local` and `run_slab_batches` do not need cooperative launch. |
| `make target` fails with compiler/ABI mismatch | Kernel built with Clang or newer GCC than default `cc` | Install matching `linux-headers` / compiler; pass `LLVM=1` for Clang-built kernels. |
