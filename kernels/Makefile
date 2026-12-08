CC_GCC ?= gcc
CC_CLANG ?= clang
BASE_CFLAGS = -std=c11 -O3 -Wall -Wextra -Werror -ffp-contract=off -Iinclude -Isrc
SAN_CFLAGS = -std=c11 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -Wall -Wextra -Werror -ffp-contract=off -Iinclude -Isrc
AVX2_FLAGS = -mavx2 -mfma -mbmi2
SSE42_FLAGS = -msse4.2
OUT_DIR = ../target/kr-kernels

REF_SRCS = ref/dense_ref.c ref/lexical_ref.c ref/bitmap_crc_ref.c ref/tensor_ref.c
AVX2_SRCS = src/dense_avx2.c src/lexical_avx2.c src/bitmap_avx2.c src/tensor_avx2.c
SSE42_SRCS = src/crc32c_sse42.c
DISP_SRCS = src/dispatch.c

.PHONY: all test test-gcc test-clang sanitize-test sanitize-gcc sanitize-clang bench clean

all: $(OUT_DIR)/libkr_kernels.a

$(OUT_DIR)/libkr_kernels.a: $(REF_SRCS) $(AVX2_SRCS) $(SSE42_SRCS) $(DISP_SRCS) include/kr_kernels.h src/kr_kernels_internal.h
	@mkdir -p $(OUT_DIR)/obj
	$(CC_GCC) $(BASE_CFLAGS) -c ref/dense_ref.c -o $(OUT_DIR)/obj/dense_ref.o
	$(CC_GCC) $(BASE_CFLAGS) -c ref/lexical_ref.c -o $(OUT_DIR)/obj/lexical_ref.o
	$(CC_GCC) $(BASE_CFLAGS) -c ref/bitmap_crc_ref.c -o $(OUT_DIR)/obj/bitmap_crc_ref.o
	$(CC_GCC) $(BASE_CFLAGS) -c ref/tensor_ref.c -o $(OUT_DIR)/obj/tensor_ref.o
	$(CC_GCC) $(BASE_CFLAGS) $(AVX2_FLAGS) -c src/dense_avx2.c -o $(OUT_DIR)/obj/dense_avx2.o
	$(CC_GCC) $(BASE_CFLAGS) $(AVX2_FLAGS) -c src/lexical_avx2.c -o $(OUT_DIR)/obj/lexical_avx2.o
	$(CC_GCC) $(BASE_CFLAGS) $(AVX2_FLAGS) -c src/bitmap_avx2.c -o $(OUT_DIR)/obj/bitmap_avx2.o
	$(CC_GCC) $(BASE_CFLAGS) $(AVX2_FLAGS) -c src/tensor_avx2.c -o $(OUT_DIR)/obj/tensor_avx2.o
	$(CC_GCC) $(BASE_CFLAGS) $(SSE42_FLAGS) -c src/crc32c_sse42.c -o $(OUT_DIR)/obj/crc32c_sse42.o
	$(CC_GCC) $(BASE_CFLAGS) -c src/dispatch.c -o $(OUT_DIR)/obj/dispatch.o
	ar rcs $@ $(OUT_DIR)/obj/*.o

define BUILD_TEST
	@mkdir -p $(OUT_DIR)/$1
	$2 $3 -c ref/dense_ref.c -o $(OUT_DIR)/$1/dense_ref.o
	$2 $3 -c ref/lexical_ref.c -o $(OUT_DIR)/$1/lexical_ref.o
	$2 $3 -c ref/bitmap_crc_ref.c -o $(OUT_DIR)/$1/bitmap_crc_ref.o
	$2 $3 -c ref/tensor_ref.c -o $(OUT_DIR)/$1/tensor_ref.o
	$2 $3 $(AVX2_FLAGS) -c src/dense_avx2.c -o $(OUT_DIR)/$1/dense_avx2.o
	$2 $3 $(AVX2_FLAGS) -c src/lexical_avx2.c -o $(OUT_DIR)/$1/lexical_avx2.o
	$2 $3 $(AVX2_FLAGS) -c src/bitmap_avx2.c -o $(OUT_DIR)/$1/bitmap_avx2.o
	$2 $3 $(AVX2_FLAGS) -c src/tensor_avx2.c -o $(OUT_DIR)/$1/tensor_avx2.o
	$2 $3 $(SSE42_FLAGS) -c src/crc32c_sse42.c -o $(OUT_DIR)/$1/crc32c_sse42.o
	$2 $3 -c src/dispatch.c -o $(OUT_DIR)/$1/dispatch.o
	$2 $3 tests/test_kernels.c $(OUT_DIR)/$1/*.o -lm -o $(OUT_DIR)/$1/test_kernels
endef

test-gcc:
	$(call BUILD_TEST,gcc,$(CC_GCC),$(BASE_CFLAGS))
	$(OUT_DIR)/gcc/test_kernels

test-clang:
	$(call BUILD_TEST,clang,$(CC_CLANG),$(BASE_CFLAGS))
	$(OUT_DIR)/clang/test_kernels

test: test-gcc test-clang

build-gcc-san:
	$(call BUILD_TEST,gcc-san,$(CC_GCC),$(SAN_CFLAGS))

build-clang-san:
	$(call BUILD_TEST,clang-san,$(CC_CLANG),$(SAN_CFLAGS))

sanitize-gcc:
	@if printf 'int main(void){return 0;}\n' | $(CC_GCC) -x c - -fsanitize=address,undefined -o /tmp/kr-k-san-gcc >/dev/null 2>&1; then \
		rm -f /tmp/kr-k-san-gcc; \
		$(MAKE) build-gcc-san; \
		KR_TEST_CASES=$${KR_TEST_CASES:-200000} UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 $(OUT_DIR)/gcc-san/test_kernels; \
	else \
		rm -f /tmp/kr-k-san-gcc; \
		if [ "$${KR_REQUIRE_SANITIZERS:-0}" = "1" ]; then echo "FAIL gcc sanitizer"; exit 1; else echo "SKIP gcc sanitizer"; fi; \
	fi

sanitize-clang:
	@if printf 'int main(void){return 0;}\n' | $(CC_CLANG) -x c - -fsanitize=address,undefined -o /tmp/kr-k-san-clang >/dev/null 2>&1; then \
		rm -f /tmp/kr-k-san-clang; \
		$(MAKE) build-clang-san; \
		KR_TEST_CASES=$${KR_TEST_CASES:-200000} UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 $(OUT_DIR)/clang-san/test_kernels; \
	else \
		rm -f /tmp/kr-k-san-clang; \
		if [ "$${KR_REQUIRE_SANITIZERS:-0}" = "1" ]; then echo "FAIL clang sanitizer"; exit 1; else echo "SKIP clang sanitizer"; fi; \
	fi

sanitize-test: sanitize-gcc sanitize-clang

bench: all
	$(CC_GCC) $(BASE_CFLAGS) bench/kbench.c $(OUT_DIR)/libkr_kernels.a -lm -o $(OUT_DIR)/kbench
	$(OUT_DIR)/kbench

clean:
	rm -rf $(OUT_DIR)
