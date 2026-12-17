# SPDX-License-Identifier: Apache-2.0
# deepseek-v4-in-c -- usage: make tui | make demo | make test | make e2e | make prefill | make clean

CC       ?= cc
CFLAGS   ?= -O3 -std=gnu99 -Wall -Wextra -Wpointer-arith -Wshadow -Wvla \
            -Wno-unused-parameter -march=native -fopenmp -pthread -ffp-contract=off -flto=auto
INCS     := -Ibuild \
            -Isrc/00_base -Isrc/10_compute -Isrc/20_runtime \
            -Isrc/40_io -Isrc/50_loader -Isrc/60_cache -Isrc/70_decode \
            -Isrc/80_prefill
LDFLAGS  ?= -lm -fopenmp -pthread
VK_LDFLAGS ?= -lvulkan
DEPFLAGS := -MMD -MP

# Plain `make` has always run the test suite; keep that behaviour.
.DEFAULT_GOAL := test

BIN := bin
OBJ := build/obj

ENGINE_SRC  := $(filter-out src/90_cli/%,$(wildcard src/*/*.c))
ENGINE_OBJ  := $(patsubst src/%.c,$(OBJ)/src/%.o,$(ENGINE_SRC))
CLI_SRC     := $(wildcard src/90_cli/*.c)
SERVE_OBJ   := $(patsubst src/%.c,$(OBJ)/src/%.o,$(CLI_SRC))

TESTS    := quant matmul ops hc rope attn compress indexer layer kv
TEST_BIN := $(addprefix $(BIN)/test_,$(TESTS))
TEST_OBJ := $(addprefix $(OBJ)/tests/unit/test_,$(addsuffix .o,$(TESTS)))
REF_OBJ  := $(OBJ)/tests/unit/ref_kernels.o

# Prefill GEMM shaders, embedded into dsv4_prefill_vk_init.o.
VK_SPV   := build/gemm_fp8.spv build/gemm_bf16.spv build/gemm_fp4.spv \
            build/swiglu.spv
VK_SPV_H := $(patsubst build/%.spv,build/%_spv.h,$(VK_SPV))

# Qwen4 direct-GGUF engine (src_qwen4) + Python OpenAI server (server/).
Q4_INCS  := -Isrc_qwen4/00_base -Isrc_qwen4/10_compute -Isrc_qwen4/20_runtime \
            -Isrc_qwen4/40_io -Isrc_qwen4/50_loader -Isrc_qwen4/60_cache \
            -Isrc_qwen4/70_decode -Isrc_qwen4/80_prefill -Isrc_qwen4/85_vulkan \
            -Isrc_qwen4/90_cli
Q4_SRC   := $(wildcard src_qwen4/*/*.c)
Q4_OBJ   := $(patsubst src_qwen4/%.c,build/q4obj/%.o,$(Q4_SRC))
MODEL    ?= $(HOME)/colibri-models/qwen4-35b
HOST     ?= 127.0.0.1
PORT     ?= 8080
CTX      ?= 65536
TUI      ?= 1

.PHONY: test serve server dummy-server qwen4 qwen4-vk qwen4-cpu tui demo e2e prefill bench-qwen4 bench-qwen4-decode bench-qwen4-64 kv clean
.SECONDARY: $(TEST_OBJ) $(REF_OBJ)

test: $(TEST_BIN)
	@set -e; for t in $(TEST_BIN); do echo; ./$$t; done

serve: $(BIN)/dsv4-serve

qwen4: $(BIN)/qwen4
qwen4-vk: $(BIN)/qwen4-vk
qwen4-cpu: $(BIN)/qwen4-cpu

# Whole-prefill Vulkan backend is the default qwen4 build.
Q4_VK_SHADERS := gemm gemm_q4k gemm_q5k gemm_q6k gemm_101 gemm_q8 gemm_bf16 gemm_f32 \
                 gemm_i8_101 gemm_i8_q8 gemm_i8_q4k gemm_i8_q5k gemm_i8_q6k act_pack \
                 embed rmsnorm hc_act hc_gate hc_combine silu_mul \
                 moe_sh_gate gdn_conv gdn_qknorm gdn_recur sa_prep sa_pool \
                 sa_index sa_attend moe_router moe_clear moe_count \
                 moe_prefix moe_scatter moe_gather moe_combine ple_select \
                 ple_decode ple_post ple_conv ple_hist
Q4_VK_SPV := $(patsubst %,build/q4vk/%.spv,$(Q4_VK_SHADERS))
Q4_VK_HDRS := $(patsubst %,build/q4vk/%_spv.h,$(Q4_VK_SHADERS))
Q4_VK_OBJ := $(patsubst src_qwen4/%.c,build/q4vkobj/%.o,$(Q4_SRC))

$(BIN)/qwen4-vk: $(Q4_VK_OBJ)
	@mkdir -p $(BIN)
	$(CC) $^ -o $@ $(LDFLAGS) $(VK_LDFLAGS)

$(Q4_VK_OBJ): build/q4vkobj/%.o: src_qwen4/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -DQ4_ENABLE_VK -Ibuild/q4vk $(DEPFLAGS) $(Q4_INCS) -c $< -o $@

build/q4vk/%.spv: src_qwen4/85_vulkan/shaders/%.comp src_qwen4/85_vulkan/shaders/q4_common.glsl src_qwen4/85_vulkan/shaders/gemm_body.glsl src_qwen4/85_vulkan/shaders/gemm_i8_body.glsl
	@mkdir -p build/q4vk
	glslc -O --target-env=vulkan1.0 -Isrc_qwen4/85_vulkan/shaders -o $@ $<

build/q4vk/%_spv.h: build/q4vk/%.spv tools/spv_to_header.py
	python3 tools/spv_to_header.py $< $@ q4vk_$*_spv

build/q4vkobj/85_vulkan/q4_vk.o: $(Q4_VK_HDRS)

$(BIN)/qwen4: $(Q4_VK_OBJ)
	@mkdir -p $(BIN)
	$(CC) $^ -o $@ $(LDFLAGS) $(VK_LDFLAGS)

$(BIN)/qwen4-cpu: $(Q4_OBJ)
	@mkdir -p $(BIN)
	$(CC) $^ -o $@ $(LDFLAGS)

$(Q4_OBJ): build/q4obj/%.o: src_qwen4/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEPFLAGS) $(Q4_INCS) -c $< -o $@

server: qwen4
	python3 server/qwen4_server.py --model $(MODEL) --host $(HOST) --port $(PORT) --ctx $(CTX) --engine $(BIN)/qwen4 $(if $(filter 0,$(TUI)),--no-tui,)

dummy-server:
	python3 server/dummy_server.py

tui: serve
	python3 tui/dsv4_tui.py

demo:
	python3 tui/dsv4_tui.py --demo

e2e: $(BIN)/dsv4-serve
	python3 bench/e2e.py

prefill: $(BIN)/dsv4-serve
	python3 bench/prefill.py

bench-qwen4: qwen4
	python3 bench/qwen4_prefill.py --model $(MODEL) --engine $(BIN)/qwen4 \
		--lengths $(or $(LENGTHS),1024) --batches $(or $(BATCHES),1024) \
		--repeats $(or $(REPEATS),2) --warmup $(or $(WARMUP),1)

bench-qwen4-decode: qwen4
	python3 bench/qwen4_decode.py --model $(MODEL) --engine $(BIN)/qwen4 \
		--prompt-lengths $(if $(DECODE_LENGTHS),$(DECODE_LENGTHS),64) \
		--decode-tokens $(or $(DECODE_TOKENS),64) \
		--repeats $(or $(REPEATS),3) --warmup $(or $(WARMUP),1)

# Fixed regression/headline benchmark: prefill 64, decode 64.
bench-qwen4-64: qwen4
	python3 bench/qwen4_decode.py --model $(MODEL) --engine $(BIN)/qwen4 \
		--prompt-lengths 64 --decode-tokens 64 \
		--repeats $(or $(REPEATS),3) --warmup $(or $(WARMUP),1)

# Precompute the KV state for the /tools preamble. Always rebuild: the
# preamble or model may have changed, and a stale file is cheap to replace.
kv: $(BIN)/dsv4-serve
	python3 tools/build_kv_prefix.py

$(BIN)/dsv4-serve: $(SERVE_OBJ) $(ENGINE_OBJ)
	@mkdir -p $(BIN)
	$(CC) $^ -o $@ $(LDFLAGS) $(VK_LDFLAGS)

# Prefill GEMM shaders, embedded into dsv4_prefill_vk_init.o.
$(VK_SPV): build/%.spv: src/10_compute/shaders/%.comp
	@mkdir -p build
	glslc -O --target-env=vulkan1.3 -o $@ $<

$(VK_SPV_H): build/%_spv.h: build/%.spv tools/spv_to_header.py
	python3 tools/spv_to_header.py $< $@ $*_spv

$(OBJ)/src/80_prefill/dsv4_prefill_vk_init.o: $(VK_SPV_H)

$(BIN)/test_%: $(OBJ)/tests/unit/test_%.o $(REF_OBJ) $(ENGINE_OBJ)
	@mkdir -p $(BIN)
	$(CC) $^ -o $@ $(LDFLAGS) $(VK_LDFLAGS)

$(OBJ)/src/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEPFLAGS) $(INCS) -c $< -o $@

$(OBJ)/tests/%.o: tests/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEPFLAGS) $(INCS) -c $< -o $@

clean:
	rm -rf $(BIN) build

-include $(ENGINE_OBJ:.o=.d) $(TEST_OBJ:.o=.d) $(REF_OBJ:.o=.d) \
         $(SERVE_OBJ:.o=.d) $(Q4_OBJ:.o=.d) $(Q4_VK_OBJ:.o=.d)
