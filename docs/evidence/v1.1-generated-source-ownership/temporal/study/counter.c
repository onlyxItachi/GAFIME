/* Linux x86-64, glibc, one synchronous controller. Count successful
   exact-size requests. No callbacks, allocation, logging or unwinding
   from the hooks. Caller buckets are immediate executable mapping only. */
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>

#if !defined(__GLIBC__) || !defined(__x86_64__) || ATOMIC_LONG_LOCK_FREE != 2
#error "Requires Linux x86-64 glibc with lock-free counters"
#endif
extern void *__libc_malloc(size_t);
extern void *__libc_calloc(size_t, size_t);
extern void *__libc_realloc(void *, size_t);

static atomic_ulong target, lo, hi, hits[6];

int ts_begin(unsigned long size, unsigned long first, unsigned long end) {
    if (!size || !first || first >= end || atomic_load(&target)) return 0;
    for (int i = 0; i < 6; ++i) atomic_store(&hits[i], 0);
    atomic_store(&lo, first);
    atomic_store(&hi, end);
    atomic_store(&target, size);
    return 1;
}

int ts_end(unsigned long *out) {
    if (!atomic_exchange(&target, 0)) return 0;
    for (int i = 0; i < 6; ++i) out[i] = atomic_load(&hits[i]);
    return 1;
}

static inline void record(int kind, size_t n, const void *p, uintptr_t pc) {
    if (p && n && n == atomic_load(&target)) {
        int base = (pc >= atomic_load(&lo) && pc < atomic_load(&hi)) ? 0 : 3;
        atomic_fetch_add(&hits[base + kind], 1);
    }
}

#define CALLER ((uintptr_t)__builtin_extract_return_addr(__builtin_return_address(0)))

void *malloc(size_t n) {
    void *p = __libc_malloc(n);
    record(0, n, p, CALLER);
    return p;
}

void *calloc(size_t count, size_t width) {
    void *p = __libc_calloc(count, width);
    if (width && count <= SIZE_MAX / width)
        record(1, count * width, p, CALLER);
    return p;
}

void *realloc(void *old, size_t n) {
    void *p = __libc_realloc(old, n);
    record(2, n, p, CALLER);
    return p;
}
