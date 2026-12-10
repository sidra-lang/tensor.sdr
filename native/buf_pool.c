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
