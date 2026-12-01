CC_GCC ?= gcc
CC_CLANG ?= clang
CFLAGS = -std=c11 -O3 -mavx2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L -D_GNU_SOURCE
SAN_CFLAGS = -std=c11 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -mavx2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L -D_GNU_SOURCE
LDFLAGS = -pthread

OUT_DIR = ../../target/kr-bench
SRC = membw.c

.PHONY: both gcc clang sanitize clean

both: gcc clang

gcc: $(OUT_DIR)/membw-gcc

clang: $(OUT_DIR)/membw-clang

$(OUT_DIR)/membw-gcc: $(SRC)
	@mkdir -p $(OUT_DIR)
	$(CC_GCC) $(CFLAGS) -o $@ $< $(LDFLAGS)

$(OUT_DIR)/membw-clang: $(SRC)
	@mkdir -p $(OUT_DIR)
	$(CC_CLANG) $(CFLAGS) -o $@ $< $(LDFLAGS)

$(OUT_DIR)/membw-gcc-san: $(SRC)
	@mkdir -p $(OUT_DIR)
	$(CC_GCC) $(SAN_CFLAGS) -o $@ $< $(LDFLAGS)

$(OUT_DIR)/membw-clang-san: $(SRC)
	@mkdir -p $(OUT_DIR)
	$(CC_CLANG) $(SAN_CFLAGS) -o $@ $< $(LDFLAGS)

sanitize: $(OUT_DIR)/membw-gcc-san $(OUT_DIR)/membw-clang-san
	UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 $(OUT_DIR)/membw-gcc-san --selftest
	UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 $(OUT_DIR)/membw-clang-san --selftest

clean:
	rm -rf $(OUT_DIR)
