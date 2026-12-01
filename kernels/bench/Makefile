CC_GCC ?= gcc
CC_CLANG ?= clang
CFLAGS = -std=c11 -O3 -mavx2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L -D_GNU_SOURCE
LDFLAGS = -pthread

OUT_DIR = ../../target/kr-bench
SRC = membw.c

.PHONY: both gcc clang clean

both: gcc clang

gcc: $(OUT_DIR)/membw-gcc

clang: $(OUT_DIR)/membw-clang

$(OUT_DIR)/membw-gcc: $(SRC)
	@mkdir -p $(OUT_DIR)
	$(CC_GCC) $(CFLAGS) -o $@ $< $(LDFLAGS)

$(OUT_DIR)/membw-clang: $(SRC)
	@mkdir -p $(OUT_DIR)
	$(CC_CLANG) $(CFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -rf $(OUT_DIR)
