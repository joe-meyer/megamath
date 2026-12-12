/* Base-3 PRP test of 2^p - 1 with GMP, two ways:
 *   fold: x = 3; (p-2) times { x = x^2 * 3 mod N }; x = x^2 mod N, reducing by folding (2^p = 1 mod N),
 *         the same algorithm as megamath's examples/mersenne_prp.rs;
 *   powm: mpz_powm(3, N - 1, N), GMP's general modular exponentiation (no use of N's form).
 * No gmp.h on the test machine: the few entry points are declared here against GMP's stable ABI and
 * the program links the installed libgmp.so.10 directly.
 *   gcc -O2 gmp_mersenne.c /usr/lib/x86_64-linux-gnu/libgmp.so.10 -o gmp_mersenne
 *   ./gmp_mersenne 216091 fold
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef unsigned long mp_limb_t;
typedef struct { int _mp_alloc; int _mp_size; mp_limb_t *_mp_d; } __mpz_struct;
typedef __mpz_struct mpz_t[1];

extern const char *const __gmp_version;
void __gmpz_init(mpz_t);
void __gmpz_clear(mpz_t);
void __gmpz_set_ui(mpz_t, unsigned long);
void __gmpz_ui_pow_ui(mpz_t, unsigned long, unsigned long);
void __gmpz_sub_ui(mpz_t, const mpz_t, unsigned long);
void __gmpz_add(mpz_t, const mpz_t, const mpz_t);
void __gmpz_mul(mpz_t, const mpz_t, const mpz_t);
void __gmpz_mul_ui(mpz_t, const mpz_t, unsigned long);
void __gmpz_tdiv_r_2exp(mpz_t, const mpz_t, unsigned long);
void __gmpz_tdiv_q_2exp(mpz_t, const mpz_t, unsigned long);
void __gmpz_powm(mpz_t, const mpz_t, const mpz_t, const mpz_t);
int __gmpz_cmp(const mpz_t, const mpz_t);
int __gmpz_cmp_ui(const mpz_t, unsigned long);
unsigned long __gmpz_get_ui(const mpz_t);
size_t __gmpz_sizeinbase(const mpz_t, int);

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* x mod (2^p - 1) for 0 <= x, by folding; result in [0, N). */
static void fold(mpz_t x, unsigned long p, const mpz_t n, mpz_t hi) {
    while (__gmpz_sizeinbase(x, 2) > p) {
        __gmpz_tdiv_q_2exp(hi, x, p);
        __gmpz_tdiv_r_2exp(x, x, p);
        __gmpz_add(x, x, hi);
    }
    if (__gmpz_cmp(x, n) == 0) __gmpz_set_ui(x, 0);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <odd p >= 5> fold|powm\n", argv[0]);
        return 2;
    }
    unsigned long p = strtoul(argv[1], 0, 10);
    int use_powm = strcmp(argv[2], "powm") == 0;
    mpz_t n, x, hi, e, base;
    __gmpz_init(n); __gmpz_init(x); __gmpz_init(hi); __gmpz_init(e); __gmpz_init(base);
    __gmpz_ui_pow_ui(n, 2, p);
    __gmpz_sub_ui(n, n, 1);

    double t0 = now();
    if (use_powm) {
        __gmpz_sub_ui(e, n, 1);
        __gmpz_set_ui(base, 3);
        __gmpz_powm(x, base, e, n);
    } else {
        __gmpz_set_ui(x, 3);
        unsigned long steps = p - 1;
        for (unsigned long i = 0; i < steps; i++) {
            __gmpz_mul(x, x, x);
            fold(x, p, n, hi);
            if (i + 1 < steps) {
                __gmpz_mul_ui(x, x, 3);
                fold(x, p, n, hi);
            }
        }
    }
    double secs = now() - t0;
    int prime = __gmpz_cmp_ui(x, 1) == 0;
    printf("GMP %s %s: 2^%lu - 1: %s (low 64 bits %016lx), %.1f s, %.3f ms per squaring\n",
           __gmp_version, use_powm ? "powm" : "fold", p, prime ? "probably prime" : "composite",
           __gmpz_get_ui(x), secs, secs * 1000.0 / (double)(p - 1));
    return 0;
}
