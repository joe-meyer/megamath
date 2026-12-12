import random, sys
def field(q):
    M = (1 << q) - 1
    def mul(a, b): return a * b % M
    def shl(a, k):
        k %= q
        return a if k == 0 else ((a << k) & M) | (a >> (q - k))
    def cmul(a, b): return ((a[0]*b[0] - a[1]*b[1]) % M, (a[0]*b[1] + a[1]*b[0]) % M)
    def cpow(b, e):
        r = (1, 0)
        while e:
            if e & 1: r = cmul(r, b)
            b = cmul(b, b); e >>= 1
        return r
    def root(log2n):
        a = 1
        while True:
            g = cpow((a, 1), (M - 1) // 2)
            if cpow(g, 1 << q) != (1, 0): break
            a += 1
        for _ in range(log2n, q + 1): g = cmul(g, g)
        return g
    return dict(q=q, M=M, mul=mul, shl=shl, cmul=cmul, cpow=cpow, root=root)
F31, F61 = field(31), field(61)

def max_bits(log2n): return min(31, (90 - log2n) // 2)
class T:
    def __init__(s, p, log2n):
        s.p, s.log2n, s.n = p, log2n, 1 << log2n
        assert (p >> log2n) >= 8 and -(-p // s.n) <= max_bits(log2n)
    def start(s, j): return (j * s.p + s.n - 1) >> s.log2n
    def bits(s, j): return s.start(j + 1) - s.start(j)
    def sj(s, j): return (s.start(j) << s.log2n) - j * s.p
    def e(s, f): return pow(pow(2, s.log2n, f['q']), f['q'] - 2, f['q'])
    def w(s, f, j): return (s.sj(j) % f['q']) * s.e(f) % f['q']
    def uw(s, f, j): q = f['q']; return (2*q - s.w(f, j) - s.log2n % q) % q
def fwd(f, a, tab, log2n):
    n = len(a)
    for log2h in reversed(range(log2n)):
        h = 1 << log2h
        for i in range(n // 2):
            j = i & (h - 1); i0 = ((i >> log2h) << (log2h + 1)) + j; i1 = i0 + h
            u, v = a[i0], a[i1]; M = f['M']
            a[i0] = ((u[0]+v[0]) % M, (u[1]+v[1]) % M)
            a[i1] = f['cmul'](((u[0]-v[0]) % M, (u[1]-v[1]) % M), tab[j << (log2n - 1 - log2h)])
def inv(f, a, tab, log2n):
    n = len(a)
    for log2h in range(log2n):
        h = 1 << log2h
        for i in range(n // 2):
            j = i & (h - 1); i0 = ((i >> log2h) << (log2h + 1)) + j; i1 = i0 + h
            u = a[i0]; v = f['cmul'](a[i1], tab[j << (log2n - 1 - log2h)]); M = f['M']
            a[i0] = ((u[0]+v[0]) % M, (u[1]+v[1]) % M); a[i1] = ((u[0]-v[0]) % M, (u[1]-v[1]) % M)
M31, M61 = F31['M'], F61['M']
CRT_INV = pow((M61 % M31), M31 - 2, M31)
def crt(r31, r61):
    k = ((r31 - r61 % M31) % M31) * CRT_INV % M31
    return (k - M31, r61 - k + M31) if k >= 1 << 30 else (k, r61 - k)
def split(hi, lo, b):
    low = lo & ((1 << b) - 1)
    d = low - (1 << b) if low >= 1 << (b - 1) else low
    return d, hi * (1 << (61 - b)) + ((lo - d) >> b)
CH = 16
def carry(t, hl):
    n = t.n; chunks = -(-n // CH); words = [0]*n; out = [0]*chunks
    for c in range(chunks):
        cy = 0
        for j in range(c*CH, min(c*CH+CH, n)):
            hi, lo = hl[j]; words[j], cy = split(hi, lo + cy, t.bits(j))
        out[c] = cy
    for c in range(chunks):
        cy = out[(c - 1) % chunks]
        for j in range(c*CH, min(c*CH+CH, n)):
            if cy == 0: break
            words[j], cy = split(0, words[j] + cy, t.bits(j))
        assert cy == 0, "carry ran past chunk"
    return words
def tables(t, f):
    w = f['root'](t.log2n); wi = f['cpow'](w, t.n - 1)
    pw = lambda b: [f['cpow'](b, j) for j in range(t.n // 2)]
    return pw(w), pw(wi)
def square(t, words, tw):
    res = {}
    for f in (F31, F61):
        M = f['M']
        a = [(f['shl'](d % M, t.w(f, j)), 0) for j, d in enumerate(words)]
        fwd(f, a, tw[f['q']][0], t.log2n)
        a = [f['cmul'](x, x) for x in a]
        inv(f, a, tw[f['q']][1], t.log2n)
        assert all(x[1] == 0 for x in a), "imaginary part not zero"
        res[f['q']] = [f['shl'](a[j][0], t.uw(f, j)) for j in range(t.n)]
    return carry(t, [crt(res[31][j], res[61][j]) for j in range(t.n)])
def to_words(t, x):
    # exact sequential balanced conversion (one running carry), then wrap the carry into word 0
    # (2^p = 1); a +-1 wrap carry settles within one more cycle, so the loop is bounded by 2n words
    words, c = [], 0
    for j in range(t.n):
        d, c = split(0, ((x >> t.start(j)) & ((1 << t.bits(j)) - 1)) + c, t.bits(j))
        words.append(d)
    for k in range(2 * t.n):
        if c == 0: break
        j = k % t.n
        d, c = split(0, words[j] + c, t.bits(j))
        words[j] = d
    assert c == 0
    return words
def value(t, words): return sum(d << t.start(j) for j, d in enumerate(words)) % ((1 << t.p) - 1)
random.seed(1)
checked = 0
for p in (89, 127, 521, 1279):
    N = (1 << p) - 1
    for log2n in range(2, 12):
        try: t = T(p, log2n)
        except AssertionError: continue
        tw = {31: tables(t, F31), 61: tables(t, F61)}
        for _ in range(3):
            x = random.randrange(N); w = to_words(t, x)
            assert value(t, w) == x
            for k in range(4):
                w = square(t, w, tw); x = x * x % N
                assert value(t, w) == x, (p, log2n, k)
            checked += 1
for p, want_prime in ((89, True), (127, True), (101, False), (521, True)):
    N = (1 << p) - 1
    t = next(T(p, l) for l in range(2, 24) if (p >> l) >= 8 and -(-p // (1 << l)) <= max_bits(l))
    tw = {31: tables(t, F31), 61: tables(t, F61)}
    w = to_words(t, 3)
    for _ in range(p): w = square(t, w, tw)
    v = value(t, w)
    assert v == pow(3, 1 << p, N) and (v == 9) == want_prime, p
print(f"IBDWT model: {checked} start values x 4 squarings over all lengths match exact arithmetic; PRP-3 known answers for M89, M127, M101, M521 correct")
