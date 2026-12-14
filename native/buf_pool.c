// Thread-local bucketed buffer pool for tensor.sdr CPU tensor allocations.
// Eliminates repeated mmap/munmap soft page faults and TLB shootdowns across
// multi-threaded training steps while bounding per-thread retained memory.

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <pthread.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define SDR_BUF_MAGIC 0x5344525442504F4FULL
#define SDR_POOL_MIN_SHIFT 12
#define SDR_POOL_MAX_SHIFT 26
#define SDR_POOL_MIN_BYTES ((size_t)1 << SDR_POOL_MIN_SHIFT) /* 4 KiB */
#define SDR_POOL_MAX_BLOCK ((size_t)1 << SDR_POOL_MAX_SHIFT) /* 64 MiB */
#define SDR_POOL_NUM_BUCKETS 29
#define SDR_POOL_MAX_BYTES ((size_t)128 * 1024 * 1024) /* 128 MiB per thread */
#define SDR_POOL_MAX_BUCKET_COUNT 16

typedef struct SdrBufHdr {
    uint64_t magic;
    uint32_t bucket;
    uint32_t live;
    size_t cap_bytes;
    struct SdrBufHdr *next;
} SdrBufHdr;

_Static_assert(sizeof(SdrBufHdr) <= 64, "SdrBufHdr must fit in 64-byte alignment prefix");

typedef struct SdrTlsPool {
    SdrBufHdr *buckets[SDR_POOL_NUM_BUCKETS];
    uint32_t bucket_counts[SDR_POOL_NUM_BUCKETS];
    uint32_t in_op;
    size_t cached_bytes;
    int64_t cached_blocks;
    int64_t hits;
    int64_t misses;
    int64_t returns;
    int64_t evictions;
} SdrTlsPool;

static pthread_once_t g_pool_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_pool_key;

static void tls_pool_destroy(void *arg) {
    SdrTlsPool *pool = (SdrTlsPool *)arg;
    if (!pool) return;
    pool->in_op = 1;
    for (int b = 0; b < SDR_POOL_NUM_BUCKETS; b++) {
        SdrBufHdr *cur = pool->buckets[b];
        while (cur) {
            SdrBufHdr *nxt = cur->next;
            cur->magic = 0;
            cur->live = 0;
            cur->next = NULL;
            free(cur);
            cur = nxt;
        }
        pool->buckets[b] = NULL;
        pool->bucket_counts[b] = 0;
    }
    free(pool);
}

static void init_pool_key(void) {
    (void)pthread_key_create(&g_pool_key, tls_pool_destroy);
}

static SdrTlsPool *get_tls_pool_existing(void) {
    pthread_once(&g_pool_once, init_pool_key);
    return (SdrTlsPool *)pthread_getspecific(g_pool_key);
}

static SdrTlsPool *get_tls_pool_create(void) {
    pthread_once(&g_pool_once, init_pool_key);
    SdrTlsPool *pool = (SdrTlsPool *)pthread_getspecific(g_pool_key);
    if (!pool) {
        pool = (SdrTlsPool *)calloc(1, sizeof(SdrTlsPool));
        if (pool) {
            if (pthread_setspecific(g_pool_key, pool) != 0) {
                free(pool);
                return NULL;
            }
        }
    }
    return pool;
}

static uint32_t size_to_bucket(size_t nbytes, size_t *out_cap) {
    if (nbytes <= SDR_POOL_MIN_BYTES) {
        *out_cap = SDR_POOL_MIN_BYTES;
        return 0;
    }
    if (nbytes > SDR_POOL_MAX_BLOCK) {
        if (nbytes > SIZE_MAX - 128) {
            *out_cap = nbytes;
            return UINT32_MAX;
        }
        size_t aligned = (nbytes + 63) & ~(size_t)63;
        *out_cap = aligned;
        return UINT32_MAX;
    }
    unsigned long long x = (unsigned long long)(nbytes - 1);
    int msb = 63 - __builtin_clzll(x);
    size_t half_step = (size_t)3 << (msb - 1);
    if (nbytes <= half_step) {
        *out_cap = half_step;
        return (uint32_t)((msb - SDR_POOL_MIN_SHIFT) * 2 + 1);
    } else {
        *out_cap = (size_t)1 << (msb + 1);
        return (uint32_t)((msb - SDR_POOL_MIN_SHIFT + 1) * 2);
    }
}

void sdr_tensor_pool_release(void *user_ptr) {
    if (!user_ptr) return;
    SdrBufHdr *hdr = (SdrBufHdr *)((char *)user_ptr - 64);
    if (hdr->magic != SDR_BUF_MAGIC || hdr->live != 1) {
        return;
    }
    hdr->live = 0;
    uint32_t b = hdr->bucket;
    if (b >= SDR_POOL_NUM_BUCKETS) {
        hdr->magic = 0;
        free(hdr);
        return;
    }
    SdrTlsPool *pool = get_tls_pool_existing();
    if (!pool || pool->in_op ||
        pool->bucket_counts[b] >= SDR_POOL_MAX_BUCKET_COUNT ||
        pool->cached_bytes + hdr->cap_bytes > SDR_POOL_MAX_BYTES) {
        if (pool) pool->evictions++;
        hdr->magic = 0;
        free(hdr);
        return;
    }
    pool->in_op = 1;
    hdr->next = pool->buckets[b];
    pool->buckets[b] = hdr;
    pool->bucket_counts[b]++;
    pool->cached_bytes += hdr->cap_bytes;
    pool->cached_blocks++;
    pool->returns++;
    pool->in_op = 0;
}

void *sdr_tensor_pool_release_ptr(void) {
    return (void *)&sdr_tensor_pool_release;
}

void *sdr_tensor_pool_alloc(int64_t nbytes_i64, int64_t *out_cap) {
    if (nbytes_i64 > INT64_MAX - 128) {
        if (out_cap) *out_cap = 0;
        return NULL;
    }
    size_t req = nbytes_i64 > 0 ? (size_t)nbytes_i64 : 64;
    size_t cap = 0;
    uint32_t b = size_to_bucket(req, &cap);
    if (out_cap) *out_cap = (int64_t)cap;

    SdrTlsPool *pool = b < SDR_POOL_NUM_BUCKETS ? get_tls_pool_create() : get_tls_pool_existing();
    if (b < SDR_POOL_NUM_BUCKETS && pool && !pool->in_op && pool->buckets[b]) {
        pool->in_op = 1;
        SdrBufHdr *hdr = pool->buckets[b];
        pool->buckets[b] = hdr->next;
        pool->bucket_counts[b]--;
        pool->cached_bytes -= hdr->cap_bytes;
        pool->cached_blocks--;
        pool->hits++;
        pool->in_op = 0;
        hdr->live = 1;
        hdr->next = NULL;
        if (out_cap) *out_cap = (int64_t)hdr->cap_bytes;
        return (void *)((char *)hdr + 64);
    }

    if (pool) pool->misses++;
    void *raw = NULL;
    if (posix_memalign(&raw, 64, 64 + cap) != 0 || !raw) {
        return NULL;
    }
    SdrBufHdr *hdr = (SdrBufHdr *)raw;
    hdr->magic = SDR_BUF_MAGIC;
    hdr->bucket = b;
    hdr->live = 1;
    hdr->cap_bytes = cap;
    hdr->next = NULL;
    return (void *)((char *)hdr + 64);
}

void sdr_tensor_pool_clear(void) {
    SdrTlsPool *pool = get_tls_pool_existing();
    if (!pool) return;
    pool->in_op = 1;
    for (int b = 0; b < SDR_POOL_NUM_BUCKETS; b++) {
        SdrBufHdr *cur = pool->buckets[b];
        while (cur) {
            SdrBufHdr *nxt = cur->next;
            cur->magic = 0;
            cur->live = 0;
            cur->next = NULL;
            free(cur);
            cur = nxt;
        }
        pool->buckets[b] = NULL;
        pool->bucket_counts[b] = 0;
    }
    pool->cached_bytes = 0;
    pool->cached_blocks = 0;
    pool->in_op = 0;
}

void sdr_tensor_pool_stats(int64_t *out6) {
    if (!out6) return;
    SdrTlsPool *pool = get_tls_pool_existing();
    if (!pool) {
        for (int i = 0; i < 6; i++) out6[i] = 0;
        return;
    }
    out6[0] = pool->hits;
    out6[1] = pool->misses;
    out6[2] = pool->returns;
    out6[3] = pool->evictions;
    out6[4] = (int64_t)pool->cached_bytes;
    out6[5] = pool->cached_blocks;
}

void sdr_tensor_zero_bytes(void *p, int64_t n) {
    if (p && n > 0) {
        memset(p, 0, (size_t)n);
    }
}

// ============================================================================
// GPU-Sync-Safe Pooled Metal Buffer Cache (Cross-Platform Pure C11)
// ============================================================================
// Tracks per-buffer `(host_live, gpu_pins)` under a lightweight mutex so a
// recycled `id<MTLBuffer>` is NEVER handed out while any encoded or in-flight
// `MTLCommandBuffer` still references it, and NEVER leaks on eviction or clear.
// Uses an injected `release_fn` (`objc_release`) so this file needs zero ObjC
// or Metal headers and compiles identically on Linux and macOS.

#define SDR_MTL_HT_SIZE 1024
#define SDR_MTL_HT_MASK (SDR_MTL_HT_SIZE - 1)
#define SDR_MTL_POOL_MAX_BYTES ((size_t)256 * 1024 * 1024) /* 256 MiB */
#define SDR_MTL_POOL_MAX_BUCKET_COUNT 48

typedef void (*SdrReleaseFn)(void *);

typedef struct SdrMtlEntry {
    void *mtl_buf;
    void *contents;
    SdrReleaseFn release_fn;
    size_t cap_bytes;
    uint32_t bucket;
    uint32_t host_live;
    uint32_t gpu_pins;
    uint32_t in_cache;
    uint64_t generation;
    struct SdrMtlEntry *next;
    struct SdrMtlEntry *hash_next;
} SdrMtlEntry;

typedef struct SdrMtlPool {
    pthread_mutex_t lock;
    SdrMtlEntry *ht[SDR_MTL_HT_SIZE];
    SdrMtlEntry *buckets[SDR_POOL_NUM_BUCKETS];
    uint32_t bucket_counts[SDR_POOL_NUM_BUCKETS];
    size_t cached_bytes;
    int64_t cached_blocks;
    int64_t hits;
    int64_t misses;
    int64_t returns;
    int64_t evictions;
    uint64_t generation;
} SdrMtlPool;

static SdrMtlPool g_mtl_pool = {
    .lock = PTHREAD_MUTEX_INITIALIZER,
    .generation = 1,
};

static inline uint32_t mtl_ptr_hash(void *p) {
    uintptr_t v = (uintptr_t)p;
    v ^= v >> 16;
    v *= (uintptr_t)0x7feb352dU;
    v ^= v >> 15;
    return (uint32_t)(v & SDR_MTL_HT_MASK);
}

static SdrMtlEntry *mtl_ht_find_locked(void *mtl_buf) {
    uint32_t h = mtl_ptr_hash(mtl_buf);
    SdrMtlEntry *cur = g_mtl_pool.ht[h];
    while (cur) {
        if (cur->mtl_buf == mtl_buf) return cur;
        cur = cur->hash_next;
    }
    return NULL;
}

static void mtl_ht_remove_locked(SdrMtlEntry *target) {
    uint32_t h = mtl_ptr_hash(target->mtl_buf);
    SdrMtlEntry **pp = &g_mtl_pool.ht[h];
    while (*pp) {
        if (*pp == target) {
            *pp = target->hash_next;
            target->hash_next = NULL;
            return;
        }
        pp = &(*pp)->hash_next;
    }
}

// Attempt to recycle a ready Metal buffer when both host_live == 0 and gpu_pins == 0.
// If evicted, removes from hash table, frees `e`, and writes the ObjC release callback
// into `*out_rel` so the caller releases outside `g_mtl_pool.lock`.
static void mtl_try_recycle_locked(SdrMtlEntry *e, SdrReleaseFn *out_rel, void **out_buf) {
    *out_rel = NULL;
    *out_buf = NULL;
    if (!e || e->host_live != 0 || e->gpu_pins != 0 || e->in_cache != 0) return;

    uint32_t b = e->bucket;
    if (b >= SDR_POOL_NUM_BUCKETS ||
        e->generation != g_mtl_pool.generation ||
        g_mtl_pool.bucket_counts[b] >= SDR_MTL_POOL_MAX_BUCKET_COUNT ||
        g_mtl_pool.cached_bytes + e->cap_bytes > SDR_MTL_POOL_MAX_BYTES) {
        g_mtl_pool.evictions++;
        *out_rel = e->release_fn;
        *out_buf = e->mtl_buf;
        mtl_ht_remove_locked(e);
        free(e);
        return;
    }

    e->in_cache = 1;
    e->next = g_mtl_pool.buckets[b];
    g_mtl_pool.buckets[b] = e;
    g_mtl_pool.bucket_counts[b]++;
    g_mtl_pool.cached_bytes += e->cap_bytes;
    g_mtl_pool.cached_blocks++;
    g_mtl_pool.returns++;
}

// Try to pop a cached `MTLBuffer` for `nbytes_i64` (writes aligned/bucket capacity to `*out_cap`).
// Returns `mtl_buf` on hit (writing `*out_contents` and `*out_cap`), or NULL on miss.
void *sdr_metal_pool_try_alloc(int64_t nbytes_i64, int64_t *out_cap, void **out_contents) {
    if (out_contents) *out_contents = NULL;
    if (nbytes_i64 > INT64_MAX - 128) {
        if (out_cap) *out_cap = 0;
        return NULL;
    }
    size_t req = nbytes_i64 > 0 ? (size_t)nbytes_i64 : 64;
    size_t cap = 0;
    uint32_t b = size_to_bucket(req, &cap);
    if (out_cap) *out_cap = (int64_t)cap;

    pthread_mutex_lock(&g_mtl_pool.lock);
    if (b < SDR_POOL_NUM_BUCKETS && g_mtl_pool.buckets[b]) {
        SdrMtlEntry *e = g_mtl_pool.buckets[b];
        g_mtl_pool.buckets[b] = e->next;
        e->next = NULL;
        e->in_cache = 0;
        e->host_live = 1;
        g_mtl_pool.bucket_counts[b]--;
        g_mtl_pool.cached_bytes -= e->cap_bytes;
        g_mtl_pool.cached_blocks--;
        g_mtl_pool.hits++;
        if (out_cap) *out_cap = (int64_t)e->cap_bytes;
        if (out_contents) *out_contents = e->contents;
        void *res = e->mtl_buf;
        pthread_mutex_unlock(&g_mtl_pool.lock);
        return res;
    }
    g_mtl_pool.misses++;
    pthread_mutex_unlock(&g_mtl_pool.lock);
    return NULL;
}

// Register a freshly created `MTLBuffer` for host+GPU pooling.
// Returns 1 if registered (caller should use `sdr_metal_pool_release_ptr()` as finalizer),
// or 0 if not poolable (e.g. > 64 MiB or OOM; caller should use `release_fn` directly).
int64_t sdr_metal_pool_register(void *mtl_buf, void *contents, int64_t cap_i64, void *release_fn, int64_t as_scratch) {
    if (!mtl_buf || cap_i64 <= 0) return 0;
    size_t cap = (size_t)cap_i64;
    size_t bucket_cap = 0;
    uint32_t b = size_to_bucket(cap, &bucket_cap);
    if (b >= SDR_POOL_NUM_BUCKETS) return 0;

    SdrMtlEntry *e = (SdrMtlEntry *)calloc(1, sizeof(SdrMtlEntry));
    if (!e) return 0;

    e->mtl_buf = mtl_buf;
    e->contents = contents;
    e->release_fn = (SdrReleaseFn)release_fn;
    e->cap_bytes = cap;
    e->bucket = b;
    e->host_live = as_scratch ? 0 : 1;
    e->gpu_pins = as_scratch ? 1 : 0;
    e->in_cache = 0;

    pthread_mutex_lock(&g_mtl_pool.lock);
    e->generation = g_mtl_pool.generation;
    uint32_t h = mtl_ptr_hash(mtl_buf);
    e->hash_next = g_mtl_pool.ht[h];
    g_mtl_pool.ht[h] = e;
    pthread_mutex_unlock(&g_mtl_pool.lock);
    return 1;
}

// Try to acquire a GPU-only scratch buffer (`host_live = 0, gpu_pins = 1`) from the pool.
void *sdr_metal_pool_try_scratch(int64_t nbytes_i64, int64_t *out_cap) {
    if (nbytes_i64 > INT64_MAX - 128) {
        if (out_cap) *out_cap = 0;
        return NULL;
    }
    size_t req = nbytes_i64 > 0 ? (size_t)nbytes_i64 : 64;
    size_t cap = 0;
    uint32_t b = size_to_bucket(req, &cap);
    if (out_cap) *out_cap = (int64_t)cap;

    pthread_mutex_lock(&g_mtl_pool.lock);
    if (b < SDR_POOL_NUM_BUCKETS && g_mtl_pool.buckets[b]) {
        SdrMtlEntry *e = g_mtl_pool.buckets[b];
        g_mtl_pool.buckets[b] = e->next;
        e->next = NULL;
        e->in_cache = 0;
        e->host_live = 0;
        e->gpu_pins = 1;
        g_mtl_pool.bucket_counts[b]--;
        g_mtl_pool.cached_bytes -= e->cap_bytes;
        g_mtl_pool.cached_blocks--;
        g_mtl_pool.hits++;
        if (out_cap) *out_cap = (int64_t)e->cap_bytes;
        void *res = e->mtl_buf;
        pthread_mutex_unlock(&g_mtl_pool.lock);
        return res;
    }
    g_mtl_pool.misses++;
    pthread_mutex_unlock(&g_mtl_pool.lock);
    return NULL;
}

// Pin a buffer for an upcoming GPU dispatch (must be called while host ForeignPtr is alive).
void sdr_metal_pool_pin(void *mtl_buf) {
    if (!mtl_buf) return;
    pthread_mutex_lock(&g_mtl_pool.lock);
    SdrMtlEntry *e = mtl_ht_find_locked(mtl_buf);
    if (e && !e->in_cache) {
        e->gpu_pins++;
    }
    pthread_mutex_unlock(&g_mtl_pool.lock);
}

// Unpin a buffer after GPU command buffer completion (or aborted dispatch).
// For pooled buffers, decrements `gpu_pins` and recycles once `host_live == 0 && gpu_pins == 0`.
// Note: callers still perform their paired ObjC `release` for retained non-scratch tensors;
// for scratch buffers (`drop_objc_ref == 0`), the pool owns the single ObjC ref directly.
void sdr_metal_pool_unpin(void *mtl_buf) {
    if (!mtl_buf) return;
    SdrReleaseFn rel = NULL;
    void *evicted_buf = NULL;
    pthread_mutex_lock(&g_mtl_pool.lock);
    SdrMtlEntry *e = mtl_ht_find_locked(mtl_buf);
    if (e && e->gpu_pins > 0) {
        e->gpu_pins--;
        if (e->host_live == 0 && e->gpu_pins == 0) {
            mtl_try_recycle_locked(e, &rel, &evicted_buf);
        }
    }
    pthread_mutex_unlock(&g_mtl_pool.lock);
    if (rel && evicted_buf) {
        rel(evicted_buf);
    }
}

// ForeignPtr GC finalizer for pooled `id<MTLBuffer>` handles.
void sdr_metal_pool_release(void *mtl_buf) {
    if (!mtl_buf) return;
    SdrReleaseFn rel = NULL;
    void *evicted_buf = NULL;
    pthread_mutex_lock(&g_mtl_pool.lock);
    SdrMtlEntry *e = mtl_ht_find_locked(mtl_buf);
    if (e && e->host_live == 1) {
        e->host_live = 0;
        if (e->gpu_pins == 0) {
            mtl_try_recycle_locked(e, &rel, &evicted_buf);
        }
    }
    pthread_mutex_unlock(&g_mtl_pool.lock);
    if (rel && evicted_buf) {
        rel(evicted_buf);
    }
}

void *sdr_metal_pool_release_ptr(void) {
    return (void *)&sdr_metal_pool_release;
}

void sdr_metal_pool_clear(void) {
    SdrMtlEntry *to_free = NULL;
    pthread_mutex_lock(&g_mtl_pool.lock);
    g_mtl_pool.generation++;
    for (int b = 0; b < SDR_POOL_NUM_BUCKETS; b++) {
        SdrMtlEntry *cur = g_mtl_pool.buckets[b];
        while (cur) {
            SdrMtlEntry *nxt = cur->next;
            mtl_ht_remove_locked(cur);
            cur->in_cache = 0;
            cur->next = to_free;
            to_free = cur;
            cur = nxt;
        }
        g_mtl_pool.buckets[b] = NULL;
        g_mtl_pool.bucket_counts[b] = 0;
    }
    g_mtl_pool.cached_bytes = 0;
    g_mtl_pool.cached_blocks = 0;
    pthread_mutex_unlock(&g_mtl_pool.lock);

    while (to_free) {
        SdrMtlEntry *nxt = to_free->next;
        if (to_free->release_fn && to_free->mtl_buf) {
            to_free->release_fn(to_free->mtl_buf);
        }
        free(to_free);
        to_free = nxt;
    }
}

void sdr_metal_pool_stats(int64_t *out6) {
    if (!out6) return;
    pthread_mutex_lock(&g_mtl_pool.lock);
    out6[0] = g_mtl_pool.hits;
    out6[1] = g_mtl_pool.misses;
    out6[2] = g_mtl_pool.returns;
    out6[3] = g_mtl_pool.evictions;
    out6[4] = (int64_t)g_mtl_pool.cached_bytes;
    out6[5] = g_mtl_pool.cached_blocks;
    pthread_mutex_unlock(&g_mtl_pool.lock);
}
