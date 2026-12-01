CC_GCC ?= gcc
CC_CLANG ?= clang
CFLAGS = -std=c11 -O3 -mavx2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L -D_GNU_SOURCE
SAN_CFLAGS = -std=c11 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -mavx2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L -D_GNU_SOURCE
LDFLAGS = -pthread

OUT_DIR = ../../target/kr-bench
SRC = membw.c

.PHONY: both gcc clang sanitize sanitize-gcc sanitize-clang clean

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

sanitize-gcc:
	@if printf 'int main(void){return 0;}\n' | $(CC_GCC) -x c - -fsanitize=address,undefined -o /tmp/kr-san-probe-gcc >/dev/null 2>&1; then \
		rm -f /tmp/kr-san-probe-gcc; \
		$(MAKE) $(OUT_DIR)/membw-gcc-san; \
		UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 $(OUT_DIR)/membw-gcc-san --selftest; \
	else \
		rm -f /tmp/kr-san-probe-gcc; \
		if [ "$${KR_REQUIRE_SANITIZERS:-0}" = "1" ]; then \
			echo "FAIL gcc: sanitizer runtime not installed"; exit 1; \
		else \
			echo "SKIP gcc: sanitizer runtime not installed"; \
		fi; \
	fi

sanitize-clang:
	@if printf 'int main(void){return 0;}\n' | $(CC_CLANG) -x c - -fsanitize=address,undefined -o /tmp/kr-san-probe-clang >/dev/null 2>&1; then \
		rm -f /tmp/kr-san-probe-clang; \
		$(MAKE) $(OUT_DIR)/membw-clang-san; \
		UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 $(OUT_DIR)/membw-clang-san --selftest; \
	else \
		rm -f /tmp/kr-san-probe-clang; \
		if [ "$${KR_REQUIRE_SANITIZERS:-0}" = "1" ]; then \
			echo "FAIL clang: sanitizer runtime not installed"; exit 1; \
		else \
			echo "SKIP clang: sanitizer runtime not installed"; \
		fi; \
	fi

sanitize:
	@$(MAKE) sanitize-gcc
	@$(MAKE) sanitize-clang

clean:
	rm -rf $(OUT_DIR)
