/*
 * KeyRAG 内存带宽与延迟微基准测试工具（C11，仅依赖 libc 与 pthreads）。
 * 测试项：read_bw（只读流式带宽）、copy_bw（拷贝带宽）、latency（缓存行指针追踪延迟）。
 */

#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif

#include <errno.h>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define MAX_CPUS 256
#define MAX_THREADS_ARG 16
#define FOUR_GIB (4ULL * 1024ULL * 1024ULL * 1024ULL)
#define CACHE_LINE 64U

static volatile int64_t g_sink = 0;

typedef enum {
    KIND_READ_BW = 0,
    KIND_COPY_BW = 1,
    KIND_LATENCY = 2
} bench_kind_t;

typedef struct {
    int use_avx2;
    int hugepages_madvise;
    int quick;
    int selftest;
    int list_points;
    int has_only;
    bench_kind_t only_kind;
    size_t only_size;
    int only_threads;
    int reps;
    double min_rep_ms;
    const char *out_path;
    int thread_counts[MAX_THREADS_ARG];
    int n_thread_counts;
    int cpus[MAX_CPUS];
    int n_cpus;
} config_t;

typedef struct {
    struct node *next;
    uint8_t pad[CACHE_LINE - sizeof(struct node *)];
} lat_node_t;

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static void *alloc_buf(size_t bytes, int hugepages_madvise) {
    size_t map_len = bytes < 4096 ? 4096 : bytes;
    void *p = mmap(NULL, map_len, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        return NULL;
    }
    if (hugepages_madvise) {
#ifdef MADV_HUGEPAGE
        (void)madvise(p, map_len, MADV_HUGEPAGE);
#endif
    }
    /* 预热并提交所有物理页，避免计时阶段缺页中断干扰 */
    volatile uint8_t *vp = (volatile uint8_t *)p;
    for (size_t i = 0; i < map_len; i += 4096) {
        vp[i] = 0;
    }
    return p;
}

static void free_buf(void *p, size_t bytes) {
    if (!p) return;
    size_t map_len = bytes < 4096 ? 4096 : bytes;
    munmap(p, map_len);
}

/* 标量参考只读求和 */
static int64_t read_sum_scalar(const int8_t *buf, size_t len) {
    int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    size_t i = 0;
    for (; i + 4 <= len; i += 4) {
        s0 += buf[i];
        s1 += buf[i + 1];
        s2 += buf[i + 2];
        s3 += buf[i + 3];
    }
    int64_t total = s0 + s1 + s2 + s3;
    for (; i < len; i++) {
        total += buf[i];
    }
    return total;
}

/* AVX2 四路独立累加只读求和：通过 XOR 0x80 偏移将有符号 int8 转为无符号后用 sad_epu8 精确求和 */
static int64_t read_sum_avx2(const int8_t *buf, size_t len) {
    const __m256i bias = _mm256_set1_epi8((char)0x80);
    const __m256i zero = _mm256_setzero_si256();
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    __m256i acc3 = _mm256_setzero_si256();

    size_t i = 0;
    for (; i + 128 <= len; i += 128) {
        __m256i v0 = _mm256_xor_si256(_mm256_load_si256((const __m256i *)(buf + i)), bias);
        __m256i v1 = _mm256_xor_si256(_mm256_load_si256((const __m256i *)(buf + i + 32)), bias);
        __m256i v2 = _mm256_xor_si256(_mm256_load_si256((const __m256i *)(buf + i + 64)), bias);
        __m256i v3 = _mm256_xor_si256(_mm256_load_si256((const __m256i *)(buf + i + 96)), bias);

        acc0 = _mm256_add_epi64(acc0, _mm256_sad_epu8(v0, zero));
        acc1 = _mm256_add_epi64(acc1, _mm256_sad_epu8(v1, zero));
        acc2 = _mm256_add_epi64(acc2, _mm256_sad_epu8(v2, zero));
        acc3 = _mm256_add_epi64(acc3, _mm256_sad_epu8(v3, zero));
    }

    __m256i sum_vec = _mm256_add_epi64(_mm256_add_epi64(acc0, acc1),
                                       _mm256_add_epi64(acc2, acc3));
    int64_t lanes[4];
    _mm256_storeu_si256((__m256i *)lanes, sum_vec);
    uint64_t u_total = (uint64_t)lanes[0] + (uint64_t)lanes[1] +
                       (uint64_t)lanes[2] + (uint64_t)lanes[3];
    int64_t total = (int64_t)(u_total - (uint64_t)i * 128ULL);

    for (; i < len; i++) {
        total += buf[i];
    }
    return total;
}

static void copy_buf_avx2(int8_t * restrict dst, const int8_t * restrict src, size_t len) {
    size_t i = 0;
    for (; i + 128 <= len; i += 128) {
        __m256i v0 = _mm256_load_si256((const __m256i *)(src + i));
        __m256i v1 = _mm256_load_si256((const __m256i *)(src + i + 32));
        __m256i v2 = _mm256_load_si256((const __m256i *)(src + i + 64));
        __m256i v3 = _mm256_load_si256((const __m256i *)(src + i + 96));
        _mm256_store_si256((__m256i *)(dst + i), v0);
        _mm256_store_si256((__m256i *)(dst + i + 32), v1);
        _mm256_store_si256((__m256i *)(dst + i + 64), v2);
        _mm256_store_si256((__m256i *)(dst + i + 96), v3);
    }
    if (i < len) {
        memcpy(dst + i, src + i, len - i);
    }
}

/* 使用 Sattolo 算法构造覆盖全部节点的单环随机排列，确保每步跨越不同缓存行 */
static void build_random_cycle(lat_node_t *nodes, size_t n, uint64_t seed) {
    size_t *perm = malloc(n * sizeof(size_t));
    if (!perm) {
        fprintf(stderr, "OOM in build_random_cycle\n");
        exit(1);
    }
    for (size_t i = 0; i < n; i++) {
        perm[i] = i;
    }
    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;
    for (size_t i = n - 1; i > 0; i--) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        uint64_t r = rng * 0x2545F4914F6CDD1DULL;
        size_t j = (size_t)(r % i);
        size_t tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }
    for (size_t i = 0; i < n; i++) {
        nodes[i].next = (struct node *)&nodes[perm[i]];
    }
    free(perm);
}

static uint64_t chase_pointers(const lat_node_t *start, size_t steps) {
    const lat_node_t *cur = start;
    for (size_t i = 0; i < steps; i++) {
        cur = (const lat_node_t *)cur->next;
    }
    return (uint64_t)(uintptr_t)cur;
}

#if !defined(__linux__)
typedef struct {
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    unsigned count;
    unsigned trip_count;
} kr_barrier_t;

static int kr_barrier_init(kr_barrier_t *b, const void *attr, unsigned count) {
    (void)attr;
    pthread_mutex_init(&b->mutex, NULL);
    pthread_cond_init(&b->cond, NULL);
    b->count = 0;
    b->trip_count = count;
    return 0;
}

static int kr_barrier_wait(kr_barrier_t *b) {
    pthread_mutex_lock(&b->mutex);
    b->count++;
    if (b->count >= b->trip_count) {
        b->count = 0;
        pthread_cond_broadcast(&b->cond);
        pthread_mutex_unlock(&b->mutex);
        return 1;
    }
    pthread_cond_wait(&b->cond, &b->mutex);
    pthread_mutex_unlock(&b->mutex);
    return 0;
}

static int kr_barrier_destroy(kr_barrier_t *b) {
    pthread_cond_destroy(&b->cond);
    pthread_mutex_destroy(&b->mutex);
    return 0;
}
#define pthread_barrier_t kr_barrier_t
#define pthread_barrier_init kr_barrier_init
#define pthread_barrier_wait kr_barrier_wait
#define pthread_barrier_destroy kr_barrier_destroy
#endif

typedef struct {
    int tid;
    int cpu_id;
    int use_avx2;
    int hugepages_madvise;
    bench_kind_t kind;
    size_t size_bytes;
    size_t iters;
    int reps;
    int warmup;
    pthread_barrier_t *barrier;
    double *rep_ns;
    int64_t checksum;
} worker_arg_t;

static void pin_to_cpu(int cpu_id) {
#ifdef __linux__
    if (cpu_id < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET((unsigned)cpu_id, &set);
    (void)sched_setaffinity(0, sizeof(set), &set);
#else
    (void)cpu_id;
#endif
}

static void *worker_fn(void *raw) {
    worker_arg_t *arg = (worker_arg_t *)raw;
    pin_to_cpu(arg->cpu_id);

    int8_t *buf_a = alloc_buf(arg->size_bytes, arg->hugepages_madvise);
    int8_t *buf_b = NULL;
    if (!buf_a) {
        fprintf(stderr, "Failed to allocate buf_a (%zu bytes)\n", arg->size_bytes);
        exit(1);
    }
    for (size_t i = 0; i < arg->size_bytes; i += 64) {
        buf_a[i] = (int8_t)((i >> 6) & 0x7f);
    }

    if (arg->kind == KIND_COPY_BW) {
        buf_b = alloc_buf(arg->size_bytes, arg->hugepages_madvise);
        if (!buf_b) {
            fprintf(stderr, "Failed to allocate buf_b (%zu bytes)\n", arg->size_bytes);
            exit(1);
        }
    }

    int64_t acc = 0;
    int total_passes = arg->warmup + arg->reps;
    for (int r = 0; r < total_passes; r++) {
        pthread_barrier_wait(arg->barrier);
        double t0 = now_ns();
        for (size_t it = 0; it < arg->iters; it++) {
            if (arg->kind == KIND_READ_BW) {
                acc += arg->use_avx2 ? read_sum_avx2(buf_a, arg->size_bytes)
                                     : read_sum_scalar(buf_a, arg->size_bytes);
            } else {
                if (arg->use_avx2) {
                    copy_buf_avx2(buf_b, buf_a, arg->size_bytes);
                } else {
                    memcpy(buf_b, buf_a, arg->size_bytes);
                }
                acc += buf_b[0];
            }
        }
        double t1 = now_ns();
        pthread_barrier_wait(arg->barrier);
        if (r >= arg->warmup && arg->tid == 0) {
            arg->rep_ns[r - arg->warmup] = t1 - t0;
        }
    }

    arg->checksum = acc;
    g_sink ^= acc;
    free_buf(buf_a, arg->size_bytes);
    if (buf_b) free_buf(buf_b, arg->size_bytes);
    return NULL;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void summarize(double *vals, int n, double *med, double *minv, double *maxv) {
    qsort(vals, (size_t)n, sizeof(double), cmp_double);
    *minv = vals[0];
    *maxv = vals[n - 1];
    if (n % 2 == 1) {
        *med = vals[n / 2];
    } else {
        *med = 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
    }
}

/* 估算使单次重复持续至少 min_rep_ms 的缓冲循环次数 */
static size_t calibrate_iters(const config_t *cfg, bench_kind_t kind, size_t size_bytes) {
    if (kind == KIND_LATENCY) {
        size_t nodes = size_bytes / CACHE_LINE;
        lat_node_t *buf = alloc_buf(size_bytes, cfg->hugepages_madvise);
        build_random_cycle(buf, nodes, 42);
        size_t steps = nodes < 1024 ? 4096 : nodes;
        for (int tries = 0; tries < 20; tries++) {
            double t0 = now_ns();
            uint64_t endp = chase_pointers(buf, steps);
            double dt_ms = (now_ns() - t0) / 1e6;
            g_sink ^= (int64_t)endp;
            if (dt_ms >= cfg->min_rep_ms) {
                free_buf(buf, size_bytes);
                return steps;
            }
            double scale = dt_ms > 0.05 ? (cfg->min_rep_ms / dt_ms) * 1.15 : 8.0;
            size_t next_steps = (size_t)((double)steps * scale);
            steps = next_steps > steps ? next_steps : steps * 2;
        }
        free_buf(buf, size_bytes);
        return steps;
    }

    int8_t *a = alloc_buf(size_bytes, cfg->hugepages_madvise);
    int8_t *b = (kind == KIND_COPY_BW) ? alloc_buf(size_bytes, cfg->hugepages_madvise) : NULL;
    size_t iters = 1;
    for (int tries = 0; tries < 20; tries++) {
        double t0 = now_ns();
        for (size_t it = 0; it < iters; it++) {
            if (kind == KIND_READ_BW) {
                g_sink ^= cfg->use_avx2 ? read_sum_avx2(a, size_bytes)
                                        : read_sum_scalar(a, size_bytes);
            } else {
                if (cfg->use_avx2) copy_buf_avx2(b, a, size_bytes);
                else memcpy(b, a, size_bytes);
                g_sink ^= b[0];
            }
        }
        double dt_ms = (now_ns() - t0) / 1e6;
        if (dt_ms >= cfg->min_rep_ms) {
            break;
        }
        double scale = dt_ms > 0.05 ? (cfg->min_rep_ms / dt_ms) * 1.15 : 8.0;
        size_t next_it = (size_t)((double)iters * scale);
        iters = next_it > iters ? next_it : iters * 2;
    }
    free_buf(a, size_bytes);
    if (b) free_buf(b, size_bytes);
    return iters;
}

static void run_bw_point(const config_t *cfg, bench_kind_t kind, int threads, size_t size_bytes,
                         double *out_med, double *out_min, double *out_max, int *out_skipped) {
    uint64_t mult = (kind == KIND_COPY_BW) ? 2ULL : 1ULL;
    uint64_t total_alloc = (uint64_t)threads * mult * (uint64_t)size_bytes;
    if (total_alloc > FOUR_GIB || threads > cfg->n_cpus) {
        *out_skipped = 1;
        *out_med = *out_min = *out_max = 0.0;
        return;
    }
    *out_skipped = 0;

    size_t iters = calibrate_iters(cfg, kind, size_bytes);
    double *rep_ns = calloc((size_t)cfg->reps, sizeof(double));
    double *bw_vals = calloc((size_t)cfg->reps, sizeof(double));
    pthread_t *tids = calloc((size_t)threads, sizeof(pthread_t));
    worker_arg_t *args = calloc((size_t)threads, sizeof(worker_arg_t));
    pthread_barrier_t barrier;
    pthread_barrier_init(&barrier, NULL, (unsigned)threads);

    for (int t = 0; t < threads; t++) {
        args[t].tid = t;
        args[t].cpu_id = cfg->cpus[t];
        args[t].use_avx2 = cfg->use_avx2;
        args[t].hugepages_madvise = cfg->hugepages_madvise;
        args[t].kind = kind;
        args[t].size_bytes = size_bytes;
        args[t].iters = iters;
        args[t].reps = cfg->reps;
        args[t].warmup = 2;
        args[t].barrier = &barrier;
        args[t].rep_ns = rep_ns;
    }

    for (int t = 1; t < threads; t++) {
        pthread_create(&tids[t], NULL, worker_fn, &args[t]);
    }
    worker_fn(&args[0]);
    for (int t = 1; t < threads; t++) {
        pthread_join(tids[t], NULL);
    }
    pthread_barrier_destroy(&barrier);

    double total_bytes = (double)threads * (double)mult * (double)size_bytes * (double)iters;
    for (int r = 0; r < cfg->reps; r++) {
        bw_vals[r] = total_bytes / rep_ns[r]; /* bytes/ns == GB/s (1e9 bytes/s) */
    }
    summarize(bw_vals, cfg->reps, out_med, out_min, out_max);

    free(rep_ns);
    free(bw_vals);
    free(tids);
    free(args);
}

static void run_latency_point(const config_t *cfg, size_t size_bytes,
                              double *out_med, double *out_min, double *out_max, int *out_skipped) {
    if ((uint64_t)size_bytes > FOUR_GIB) {
        *out_skipped = 1;
        *out_med = *out_min = *out_max = 0.0;
        return;
    }
    *out_skipped = 0;
    pin_to_cpu(cfg->cpus[0]);

    size_t nodes = size_bytes / CACHE_LINE;
    size_t steps = calibrate_iters(cfg, KIND_LATENCY, size_bytes);
    lat_node_t *buf = alloc_buf(size_bytes, cfg->hugepages_madvise);
    build_random_cycle(buf, nodes, 0x123456789abcdef0ULL);

    double *ns_per_hop = calloc((size_t)cfg->reps, sizeof(double));
    for (int r = 0; r < cfg->reps + 2; r++) {
        double t0 = now_ns();
        uint64_t endp = chase_pointers(buf, steps);
        double dt = now_ns() - t0;
        g_sink ^= (int64_t)endp;
        if (r >= 2) {
            ns_per_hop[r - 2] = dt / (double)steps;
        }
    }
    summarize(ns_per_hop, cfg->reps, out_med, out_min, out_max);

    free(ns_per_hop);
    free_buf(buf, size_bytes);
}

/* 自动选择 CPU 亲和列表：优先每个物理核取一个逻辑线程，再补充超线程兄弟 */
static void auto_select_cpus(int *out_cpus, int *out_n) {
    long n_online = sysconf(_SC_NPROCESSORS_ONLN);
    if (n_online <= 0) n_online = 1;
    if (n_online > MAX_CPUS) n_online = MAX_CPUS;

    int primary[MAX_CPUS];
    int secondary[MAX_CPUS];
    int n_pri = 0, n_sec = 0;
    int seen[MAX_CPUS] = {0};

    for (int c = 0; c < n_online; c++) {
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        char line[128];
        if (fgets(line, sizeof(line), f)) {
            int first = -1;
            char *p = line;
            while (*p) {
                char *end = NULL;
                long v = strtol(p, &end, 10);
                if (end == p) {
                    p++;
                    continue;
                }
                if (first < 0) first = (int)v;
                if (v >= 0 && v < MAX_CPUS && !seen[v]) {
                    seen[v] = 1;
                    if (v == first) primary[n_pri++] = (int)v;
                    else secondary[n_sec++] = (int)v;
                }
                p = end;
            }
        }
        fclose(f);
    }

    int count = 0;
    for (int i = 0; i < n_pri && count < MAX_CPUS; i++) out_cpus[count++] = primary[i];
    for (int i = 0; i < n_sec && count < MAX_CPUS; i++) out_cpus[count++] = secondary[i];
    if (count == 0) {
        for (int i = 0; i < n_online; i++) out_cpus[count++] = i;
    }
    *out_n = count;
}

static int parse_int_list(const char *s, int *out, int max_n) {
    int n = 0;
    const char *p = s;
    while (*p && n < max_n) {
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) {
            p++;
            continue;
        }
        out[n++] = (int)v;
        p = (*end == ',') ? end + 1 : end;
    }
    return n;
}

static int run_selftest(int use_avx2) {
    /* 1. 验证 read_sum 精确性 */
    const size_t n = 4096 + 19;
    int8_t *src = alloc_buf(n, 0);
    int8_t *dst = alloc_buf(n, 0);
    if (!src || !dst) return 1;

    int64_t expected = 0;
    for (size_t i = 0; i < n; i++) {
        int8_t v = (int8_t)((int)(i % 251) - 125);
        src[i] = v;
        expected += v;
    }
    int64_t got_scalar = read_sum_scalar(src, n);
    if (got_scalar != expected) {
        fprintf(stderr, "selftest fail: scalar sum %lld != %lld\n",
                (long long)got_scalar, (long long)expected);
        return 1;
    }
    if (use_avx2) {
        int64_t got_avx2 = read_sum_avx2(src, n);
        if (got_avx2 != expected) {
            fprintf(stderr, "selftest fail: avx2 sum %lld != %lld\n",
                    (long long)got_avx2, (long long)expected);
            return 1;
        }
    }

    /* 2. 验证 copy 逐字节一致性 */
    if (use_avx2) copy_buf_avx2(dst, src, n);
    else memcpy(dst, src, n);
    if (memcmp(src, dst, n) != 0) {
        fprintf(stderr, "selftest fail: copy mismatch\n");
        return 1;
    }

    /* 3. 验证单环指针排列访问每个节点恰好一次 */
    const size_t nodes_n = 128;
    lat_node_t *nodes = alloc_buf(nodes_n * CACHE_LINE, 0);
    build_random_cycle(nodes, nodes_n, 1337);
    uint8_t *visited = calloc(nodes_n, 1);
    const lat_node_t *cur = &nodes[0];
    for (size_t step = 0; step < nodes_n; step++) {
        size_t idx = (size_t)(cur - nodes);
        if (idx >= nodes_n || visited[idx]) {
            fprintf(stderr, "selftest fail: cycle broken at step %zu\n", step);
            return 1;
        }
        visited[idx] = 1;
        cur = (const lat_node_t *)cur->next;
    }
    if (cur != &nodes[0]) {
        fprintf(stderr, "selftest fail: cycle did not return to start\n");
        return 1;
    }

    /* 4. 验证计时器读数大于零 */
    double t0 = now_ns();
    g_sink ^= (int64_t)chase_pointers(nodes, 4096);
    double dt = now_ns() - t0;
    if (!(dt > 0.0)) {
        fprintf(stderr, "selftest fail: elapsed time <= 0\n");
        return 1;
    }

    free(visited);
    free_buf(nodes, nodes_n * CACHE_LINE);
    free_buf(src, n);
    free_buf(dst, n);
    return 0;
}

static void print_compiler_str(FILE *out) {
#if defined(__clang__)
    fprintf(out, "clang %d.%d.%d", __clang_major__, __clang_minor__, __clang_patchlevel__);
#elif defined(__GNUC__)
    fprintf(out, "gcc %d.%d.%d", __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__);
#else
    fprintf(out, "unknown");
#endif
}

static const char *kind_to_str(bench_kind_t k) {
    switch (k) {
        case KIND_READ_BW: return "read_bw";
        case KIND_COPY_BW: return "copy_bw";
        case KIND_LATENCY: return "latency";
    }
    return "unknown";
}

static int parse_only_spec(const char *s, bench_kind_t *k, size_t *sz, int *th) {
    char buf[128];
    snprintf(buf, sizeof(buf), "%s", s);
    char *c1 = strchr(buf, ':');
    if (!c1) return -1;
    *c1 = '\0';
    char *c2 = strchr(c1 + 1, ':');
    if (!c2) return -1;
    *c2 = '\0';

    if (strcmp(buf, "read_bw") == 0) *k = KIND_READ_BW;
    else if (strcmp(buf, "copy_bw") == 0) *k = KIND_COPY_BW;
    else if (strcmp(buf, "latency") == 0) *k = KIND_LATENCY;
    else return -1;

    char *end1 = NULL, *end2 = NULL;
    unsigned long long parsed_sz = strtoull(c1 + 1, &end1, 10);
    long parsed_th = strtol(c2 + 1, &end2, 10);
    if (!c1[1] || *end1 != '\0' || !c2[1] || *end2 != '\0' || parsed_sz == 0 || parsed_th <= 0) {
        return -1;
    }
    *sz = (size_t)parsed_sz;
    *th = (int)parsed_th;
    return 0;
}

typedef struct {
    bench_kind_t kind;
    size_t size_bytes;
    int threads;
} bench_point_t;

int main(int argc, char **argv) {
    config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.use_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
    cfg.reps = 9;
    cfg.min_rep_ms = 50.0;
    cfg.thread_counts[0] = 1;
    cfg.thread_counts[1] = 4;
    cfg.thread_counts[2] = 8;
    cfg.n_thread_counts = 3;
    auto_select_cpus(cfg.cpus, &cfg.n_cpus);

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--quick") == 0) {
            cfg.quick = 1;
            cfg.reps = 3;
            cfg.min_rep_ms = 10.0;
        } else if (strcmp(argv[i], "--selftest") == 0) {
            cfg.selftest = 1;
        } else if (strcmp(argv[i], "--list-points") == 0) {
            cfg.list_points = 1;
        } else if (strcmp(argv[i], "--only") == 0 && i + 1 < argc) {
            if (parse_only_spec(argv[++i], &cfg.only_kind, &cfg.only_size, &cfg.only_threads) != 0) {
                fprintf(stderr, "Invalid --only spec (expected KIND:SIZE:THREADS)\n");
                return 2;
            }
            cfg.has_only = 1;
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            cfg.out_path = argv[++i];
        } else if (strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            cfg.reps = atoi(argv[++i]);
            if (cfg.reps < 1) cfg.reps = 1;
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            cfg.n_thread_counts = parse_int_list(argv[++i], cfg.thread_counts, MAX_THREADS_ARG);
        } else if (strcmp(argv[i], "--cpus") == 0 && i + 1 < argc) {
            cfg.n_cpus = parse_int_list(argv[++i], cfg.cpus, MAX_CPUS);
        } else if (strcmp(argv[i], "--hugepages=madvise") == 0) {
            cfg.hugepages_madvise = 1;
        } else if (strcmp(argv[i], "--hugepages=off") == 0) {
            cfg.hugepages_madvise = 0;
        } else {
            fprintf(stderr, "Unknown or incomplete flag: %s\n", argv[i]);
            return 2;
        }
    }

    if (cfg.selftest) {
        return run_selftest(cfg.use_avx2);
    }

    static const size_t all_sizes[] = {
        16ULL * 1024,
        32ULL * 1024,
        128ULL * 1024,
        256ULL * 1024,
        1024ULL * 1024,
        4ULL * 1024 * 1024,
        8ULL * 1024 * 1024,
        32ULL * 1024 * 1024,
        128ULL * 1024 * 1024,
        512ULL * 1024 * 1024
    };
    int n_sizes = (int)(sizeof(all_sizes) / sizeof(all_sizes[0]));
    const size_t mt_max_size = 128ULL * 1024 * 1024;

    bench_point_t points[256];
    int n_points = 0;
    if (cfg.has_only) {
        points[n_points++] = (bench_point_t){cfg.only_kind, cfg.only_size, cfg.only_threads};
    } else {
        for (int ti = 0; ti < cfg.n_thread_counts; ti++) {
            int th = cfg.thread_counts[ti];
            for (int si = 0; si < n_sizes; si++) {
                if (th > 1 && all_sizes[si] > mt_max_size) continue;
                points[n_points++] = (bench_point_t){KIND_READ_BW, all_sizes[si], th};
            }
        }
        for (int ti = 0; ti < cfg.n_thread_counts; ti++) {
            int th = cfg.thread_counts[ti];
            for (int si = 0; si < n_sizes; si++) {
                if (th > 1 && all_sizes[si] > mt_max_size) continue;
                points[n_points++] = (bench_point_t){KIND_COPY_BW, all_sizes[si], th};
            }
        }
        for (int si = 0; si < n_sizes; si++) {
            points[n_points++] = (bench_point_t){KIND_LATENCY, all_sizes[si], 1};
        }
    }

    if (cfg.list_points) {
        for (int i = 0; i < n_points; i++) {
            printf("%s:%zu:%d\n", kind_to_str(points[i].kind), points[i].size_bytes, points[i].threads);
        }
        return 0;
    }

    FILE *out = stdout;
    if (cfg.out_path) {
        out = fopen(cfg.out_path, "w");
        if (!out) {
            fprintf(stderr, "Cannot open %s: %s\n", cfg.out_path, strerror(errno));
            return 1;
        }
    }

    fprintf(out, "{\n");
    fprintf(out, "  \"schema\": \"kr-membw/1\",\n");
    fprintf(out, "  \"compiler\": \"");
    print_compiler_str(out);
    fprintf(out, "\",\n");
    fprintf(out, "  \"isa\": \"%s\",\n", cfg.use_avx2 ? "avx2" : "scalar");
    fprintf(out, "  \"hugepages\": \"%s\",\n", cfg.hugepages_madvise ? "madvise" : "off");
    fprintf(out, "  \"cpus\": [");
    for (int i = 0; i < cfg.n_cpus; i++) {
        fprintf(out, "%s%d", i ? ", " : "", cfg.cpus[i]);
    }
    fprintf(out, "],\n");
    fprintf(out, "  \"tests\": [\n");

    for (int i = 0; i < n_points; i++) {
        bench_point_t pt = points[i];
        double med = 0, minv = 0, maxv = 0;
        int skipped = 0;
        if (pt.kind == KIND_LATENCY) {
            run_latency_point(&cfg, pt.size_bytes, &med, &minv, &maxv, &skipped);
        } else {
            run_bw_point(&cfg, pt.kind, pt.threads, pt.size_bytes, &med, &minv, &maxv, &skipped);
        }
        const char *unit = (pt.kind == KIND_LATENCY) ? "ns" : "GB/s";
        fprintf(out, "%s    {\"kind\": \"%s\", \"threads\": %d, \"size_bytes\": %zu, "
                     "\"median\": %.4f, \"min\": %.4f, \"max\": %.4f, "
                     "\"unit\": \"%s\", \"reps\": %d, \"skipped\": %s}",
                i == 0 ? "" : ",\n", kind_to_str(pt.kind), pt.threads, pt.size_bytes,
                med, minv, maxv, unit, cfg.reps, skipped ? "true" : "false");
    }

    fprintf(out, "\n  ]\n}\n");
    if (cfg.out_path) fclose(out);
    return 0;
}
