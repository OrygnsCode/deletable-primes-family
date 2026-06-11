"""GPU deterministic primality test for u64 values below 2^63.

Montgomery-arithmetic Miller-Rabin with the 7-witness Sinclair base set
{2, 325, 9375, 28178, 450775, 9780504, 1795265022}, deterministic for all
n < 2^64 (verified against the Feitsma-Galway SPRP database). We additionally
restrict the engine to n < 2^63 so the single-word Montgomery reduction needs
only one conditional subtract (no 65-bit carries). Every planned family level
stays below 2^63 (largest: base 5 level 27 = 7.45e18).

A small-prime screen (primes through 61) runs in-kernel before Miller-Rabin;
most composites never reach a witness, and those that do usually fail the
first one, so the average cost per candidate is far below a full 7-witness
test.

Contract: input any u64. Output 1 iff prime. Values >= 2^63 raise on the host.
Pinned against ground truth in tests/test_mr.py.
"""
import numpy as np
import cupy as cp

_SRC = r"""
typedef unsigned long long u64;
typedef unsigned int u32;

__constant__ u64 WITNESSES[7] = {2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL,
                                 9780504ULL, 1795265022ULL};
__constant__ u32 SMALL[17] = {3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61};

// (a*b + m*n) / 2^64 with m = a*b*ninv mod 2^64; valid for n < 2^63, a,b < n.
__device__ __forceinline__ u64 mont_mul(u64 a, u64 b, u64 n, u64 ninv) {
    u64 lo = a * b;
    u64 hi = __umul64hi(a, b);
    u64 m  = lo * ninv;
    u64 mn_hi = __umul64hi(m, n);
    u64 carry = (lo != 0ULL) ? 1ULL : 0ULL;   // lo + (m*n)_lo == 2^64 iff lo>0
    u64 r = hi + mn_hi + carry;               // < 2n < 2^64 since n < 2^63
    if (r >= n) r -= n;
    return r;
}

__device__ __forceinline__ u64 add_mod(u64 a, u64 b, u64 n) {
    u64 s = a + b;                            // a,b < n < 2^63: no overflow
    if (s >= n) s -= n;
    return s;
}

extern "C" __global__ void is_prime_u64(
    const u64* __restrict__ nums,
    unsigned char* __restrict__ out,
    const int count
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    u64 n = nums[idx];

    if (n < 2ULL) { out[idx] = 0; return; }
    if (n == 2ULL) { out[idx] = 1; return; }
    if ((n & 1ULL) == 0ULL) { out[idx] = 0; return; }
    #pragma unroll
    for (int i = 0; i < 17; i++) {
        u64 p = (u64)SMALL[i];
        if (n == p) { out[idx] = 1; return; }
        if (n % p == 0ULL) { out[idx] = 0; return; }
    }
    // n is odd, > 61, not divisible by any prime <= 61.

    // ninv = -n^{-1} mod 2^64 (Newton; x=n is correct to 3 bits for odd n)
    u64 x = n;
    for (int i = 0; i < 6; i++) x *= 2ULL - n * x;
    u64 ninv = 0ULL - x;

    u64 r1 = (0ULL - n) % n;                  // 2^64 mod n
    u64 r2 = r1;                              // build 2^128 mod n by doubling
    for (int i = 0; i < 64; i++) r2 = add_mod(r2, r2, n);

    u64 oneM = r1;                            // toMont(1) = 2^64 mod n
    u64 nm1M = n - r1;                        // toMont(n-1) = n - oneM (mod n)

    u64 d = n - 1ULL;
    int s = 0;
    while ((d & 1ULL) == 0ULL) { d >>= 1; s++; }

    #pragma unroll 1
    for (int w = 0; w < 7; w++) {
        u64 a = WITNESSES[w] % n;
        if (a == 0ULL) continue;              // base shares all of n: passes
        u64 aM = mont_mul(a, r2, n, ninv);    // toMont(a)
        // xM = aM^d in Montgomery domain
        u64 xM = oneM;
        u64 base = aM;
        u64 e = d;
        while (e) {
            if (e & 1ULL) xM = mont_mul(xM, base, n, ninv);
            base = mont_mul(base, base, n, ninv);
            e >>= 1;
        }
        if (xM == oneM || xM == nm1M) continue;
        bool passed = false;
        for (int r = 1; r < s; r++) {
            xM = mont_mul(xM, xM, n, ninv);
            if (xM == nm1M) { passed = true; break; }
        }
        if (!passed) { out[idx] = 0; return; }
    }
    out[idx] = 1;
}
"""

_kernel = cp.RawKernel(_SRC, "is_prime_u64")

LIMIT = 1 << 63


def gpu_is_prime(nums, threads_per_block=256):
    """Return a bool array: True where the u64 value is prime. Values must be
    below 2^63."""
    nums = np.asarray(nums, dtype=np.uint64)
    if nums.size and int(nums.max()) >= LIMIT:
        raise ValueError("gpu_is_prime requires values < 2^63")
    if nums.size == 0:
        return np.zeros(0, dtype=bool)
    d_nums = cp.asarray(nums)
    d_out = cp.zeros(len(nums), dtype=cp.uint8)
    blocks = (len(nums) + threads_per_block - 1) // threads_per_block
    _kernel((blocks,), (threads_per_block,), (d_nums, d_out, np.int32(len(nums))))
    return d_out.get().astype(bool)


def gpu_is_prime_device(d_nums, d_out, threads_per_block=256):
    """In-place device variant for the production pipeline: d_nums (uint64)
    and d_out (uint8) are resident cupy arrays."""
    count = int(d_nums.shape[0])
    if count == 0:
        return
    blocks = (count + threads_per_block - 1) // threads_per_block
    _kernel((blocks,), (threads_per_block,), (d_nums, d_out, np.int32(count)))
