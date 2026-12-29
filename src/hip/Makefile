ROOT := ../..
HIPCC ?= hipcc
# A built ROCm/rocm-xio tree (only needed when LOCAL_ONLY != 1).
XIO ?= $(HOME)/rocm-xio
XIO_BUILD ?= $(XIO)/build
XIO_LIB ?= $(XIO_BUILD)/librocm-xio.a
# rocm-xio's queue pair layout depends on the RDMA providers it was built
# with, so this build takes the same provider defines from its CMake cache.
XIO_DEFS ?= $(shell sed -n -e 's/^\(GDA_[A-Z0-9]*\):BOOL=ON$$/-D\1/p' \
	-e 's/^\(IONIC_FW_VERSION\):STRING=\(.*\)$$/-D\1=\2/p' $(XIO_BUILD)/CMakeCache.txt 2>/dev/null)
XIO_INCLUDES ?= -I$(XIO)/src/include -I$(XIO)/src/common -I$(XIO)/src/endpoints/rdma-ep \
	$(if $(wildcard $(XIO_BUILD)/_deps/rdma-core/install/include),-I$(XIO_BUILD)/_deps/rdma-core/install/include)
XIO_LIBS ?= -lhsa-runtime64 -lhsakmt -ldl -lpthread
# GPU architectures to generate code for, space separated.
# Examples:
#   RDNA4:   gfx1201 (RX 9070 XT / Radeon AI PRO R9700), gfx1200 (RX 9070), gfx12-generic
#   RDNA3.5: gfx1151 (Strix Halo), gfx1150 (Strix Point), gfx11-generic
#   RDNA3:   gfx1100 (RX 7900 XTX/XT), gfx1101, gfx1102, gfx1103, gfx11-generic
#   RDNA2:   gfx1030 (RX 6800/6900), gfx1031, gfx1032, gfx1036, gfx10-3-generic
#   RDNA1:   gfx1010, gfx1012, gfx10-1-generic (experimental)
ARCH ?= native
# Largest queue depth a link may use (storage sizing); each link runs at the
# depth its endpoint reports (256, 512, 1024 or 2048, at most DEPTH).
DEPTH ?= 2048
empty :=
space := $(empty) $(empty)
ifeq ($(origin BUILD),undefined)
BUILD := $(ROOT)/build/$(if $(filter 1,$(LOCAL_ONLY)),hip-local,hip)/$(subst $(space),+,$(strip $(ARCH)))/d$(DEPTH)
else ifeq ($(LOCAL_ONLY),1)
override BUILD := $(BUILD)/hip-local
endif
# Keep the public layout and SDK headers in sync with every caller.
override CPPFLAGS += -DMFLASHKV_BACKEND_HIP -I$(ROOT)/include -DMFLASHKV_IO_DEPTH=$(DEPTH)
ARCH_FLAGS := $(addprefix --offload-arch=,$(ARCH))
HIPFLAGS := -x hip -std=c++17 -O2 -Wall -Wextra -fPIC $(ARCH_FLAGS) -MMD -MP
OBJECTS := $(BUILD)/local_host.o $(BUILD)/batch_kernels.o
ifeq ($(LOCAL_ONLY),1)
override CPPFLAGS += -DMFLASHKV_HIP_LOCAL_ONLY
LINK_FLAGS := $(ARCH_FLAGS)
LINK_LIBS := -lpthread
else
override CPPFLAGS += $(XIO_INCLUDES) $(XIO_DEFS)
HIPFLAGS += -fgpu-rdc
OBJECTS += $(BUILD)/host.o
LINK_FLAGS := --hip-link -fgpu-rdc $(ARCH_FLAGS)
LINK_LIBS := $(XIO_LIB) $(XIO_LIBS)
endif

EXAMPLES := $(addprefix $(BUILD)/,read write bench_local test_local_mock)

.PHONY: all
all: $(BUILD)/libmflashkv_hip.a $(EXAMPLES)
$(BUILD):
	mkdir -p $@

$(BUILD)/%.o: %.cc Makefile | $(BUILD)
	$(HIPCC) $(CPPFLAGS) $(HIPFLAGS) -c $< -o $@
$(BUILD)/%.o: %.hip Makefile | $(BUILD)
	$(HIPCC) $(CPPFLAGS) $(HIPFLAGS) -c $< -o $@
$(BUILD)/%.o: $(ROOT)/examples/hip/%.cc Makefile | $(BUILD)
	$(HIPCC) $(CPPFLAGS) $(HIPFLAGS) -c $< -o $@
$(BUILD)/libmflashkv_hip.a: $(OBJECTS)
	$(RM) $@
	$(AR) rcs $@ $^

$(EXAMPLES): $(BUILD)/%: $(BUILD)/%.o $(BUILD)/libmflashkv_hip.a
	$(HIPCC) $(LINK_FLAGS) $(LDFLAGS) $^ $(LINK_LIBS) $(LDLIBS) -o $@

-include $(wildcard $(BUILD)/*.d)
