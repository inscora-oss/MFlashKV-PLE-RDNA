.DEFAULT_GOAL := help
.PHONY: help hip hip-local lru-hip cuda cuda-local lru-cuda musa ascend ascend950 all examples target target-hbm clean

help:
	@echo "make hip-local                 Build AMD HIP (RDNA2/3/4) with local NVMe + slab support only"
	@echo "make lru-hip                   Build the standalone AMD HIP PureLRU library (RDNA2/3/4)"
	@echo "make hip XIO=ROCM_XIO_TREE     Build the AMD HIP library with local + RoCE support"
	@echo "make target TRANSPORT=local    Build the local NVMe SSD target kernel module without RDMA dependencies"
	@echo "make target TRANSPORT=verbs    Build the SSD target with local and RoCE access"
	@echo "make target TRANSPORT=urma     Build the SSD target for Ascend"
	@echo "make cuda                      Build the CUDA library and read/write examples"
	@echo "make cuda-local                Build CUDA with local NVMe support only"
	@echo "make lru-cuda                  Build the standalone CUDA PureLRU library"
	@echo "make musa                      Build the MUSA library and read/write examples"
	@echo "make ascend                    Build the Ascend library and read/write examples"
	@echo "make target-hbm                Build the CUDA HBM target and owner"

cuda musa ascend hip:
	$(MAKE) -C src/$@ $(if $(BUILD),BUILD="$(abspath $(BUILD))")

hip-local:
	$(MAKE) -C src/hip LOCAL_ONLY=1 $(if $(BUILD),BUILD="$(abspath $(BUILD))")

lru-hip:
	$(MAKE) -C lru/hip $(if $(BUILD),BUILD="$(abspath $(BUILD))")

cuda-local:
	$(MAKE) -C src/cuda LOCAL_ONLY=1 $(if $(BUILD),BUILD="$(abspath $(BUILD))")

lru-cuda:
	$(MAKE) -C lru/cuda $(if $(BUILD),BUILD="$(abspath $(BUILD))")

ascend950: ascend

all examples:
	@echo "Choose a backend with 'make hip-local', 'make hip', 'make cuda', 'make musa' or 'make ascend'." >&2
	@exit 2

target:
	$(MAKE) -C target
target-hbm:
	$(MAKE) -C target hbm
clean:
	rm -rf build
