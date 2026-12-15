ROOT := ../..
HIPCC ?= hipcc
# RDNA4 (gfx1201, gfx1200, gfx12-generic), RDNA3.5 (gfx1151, gfx1150),
# RDNA3 (gfx1100, gfx1101, gfx1102, gfx1103, gfx11-generic),
# RDNA2 (gfx1030, gfx1031, gfx1032, gfx1036, gfx10-3-generic), or space-separated list.
ARCH ?= native
empty :=
space := $(empty) $(empty)
BUILD ?= $(ROOT)/build/lru/hip/$(subst $(space),+,$(strip $(ARCH)))
ARCH_FLAGS := $(addprefix --offload-arch=,$(ARCH))
HIPFLAGS := -x hip -std=c++17 -O3 -Wall -Wextra -fPIC $(ARCH_FLAGS) -MMD -MP

.PHONY: all
all: $(BUILD)/libmflashkv_lru_hip.a $(BUILD)/test_lru

$(BUILD):
	mkdir -p $@

$(BUILD)/lru.o: lru.hip lru.hpp Makefile | $(BUILD)
	$(HIPCC) -I$(ROOT)/include $(HIPFLAGS) -c $< -o $@

$(BUILD)/test_lru.o: test_lru.cc Makefile | $(BUILD)
	$(HIPCC) -I$(ROOT)/include $(HIPFLAGS) -c $< -o $@

$(BUILD)/libmflashkv_lru_hip.a: $(BUILD)/lru.o
	$(RM) $@
	$(AR) rcs $@ $^

$(BUILD)/test_lru: $(BUILD)/test_lru.o $(BUILD)/libmflashkv_lru_hip.a
	$(HIPCC) $(ARCH_FLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

-include $(BUILD)/lru.d
