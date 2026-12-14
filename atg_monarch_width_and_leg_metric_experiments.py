"""Track 110. Exact finite checks and deterministic binary64 simulations, Python 3.10+.

Run with python3 -B -Werror atg_monarch_width_and_leg_metric_experiments.py.
No external packages, benchmark imports, file I/O or random global state.
"""

from fractions import Fraction as F
from itertools import combinations, product
from math import ceil, cos, isclose, log, sin, sqrt
from random import Random


def square(n, entry):
    return [[entry(i, j) for j in range(n)] for i in range(n)]


def eye(n):
    return square(n, lambda i, j: int(i == j))


def transpose(a):
    return [list(row) for row in zip(*a, strict=True)]


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def mul(a, b):
    columns = transpose(b)
    return [[dot(row, col) for col in columns] for row in a]


def scale(s, a):
    return [[s * x for x in row] for row in a]


def combine(a, b, s=1):
    return square(len(a), lambda i, j: a[i][j] + s * b[i][j])


def sub(a, b):
    return combine(a, b, -1)


def pair(a, b):
    return sum(dot(x, y) for x, y in zip(a, b, strict=True))


def norm(a):
    return sqrt(pair(a, a))


def trace(a):
    return sum(row[i] for i, row in enumerate(a))


def close(x, y):
    assert isclose(x, y, rel_tol=2e-10, abs_tol=2e-10), (x, y)


def matrix_close(a, b):
    close(norm(sub(a, b)), 0)


def eliminate(a):
    """Rational Gauss-Jordan rank and, when possible, inverse."""
    n = len(a)
    rows = [list(map(F, row + unit)) for row, unit in zip(a, eye(n), strict=True)]
    rank = 0
    for j in range(n):
        pivot = next((i for i in range(rank, n) if rows[i][j]), None)
        if pivot is None:
            continue
        rows[pivot], rows[rank] = rows[rank], rows[pivot]
        divisor = rows[rank][j]
        base = rows[rank] = [x / divisor for x in rows[rank]]
        for i, row in enumerate(rows):
            if i != rank and row[j]:
                rows[i] = [x - row[j] * y for x, y in zip(row, base, strict=True)]
        rank += 1
    return rank, [r[n:] for r in rows] if rank == n else None


def inverse(a):
    rank, inv = eliminate(a)
    assert rank == len(a)
    return inv


def blocks(legs):
    n = len(legs[0])
    return square(n * len(legs), lambda i, j:
                  legs[i // n][i % n][j % n] if i // n == j // n else 0)


def stages(left, right):
    """Conjugate the second block diagonal by the two grid transposes."""
    a, b = len(left), len(right)
    order = [k * a + i for i in range(a) for k in range(b)]
    assert sorted(order) == list(range(a * b))
    second = blocks(right)
    return blocks(left), [[second[p][q] for q in order] for p in order]


def witness(n):
    return square(n, lambda i, j: 1 + int(i == j))


def check_width():
    for n in range(9):
        ones = square(n, lambda i, j: F(1, n + 1))
        assert inverse(witness(n)) == sub(eye(n), ones)
    for a, b in product(range(13), repeat=2):
        h = a * b
        macs = sum(b for _ in range(a) for _ in range(b))
        macs += sum(a for _ in range(b) for _ in range(a))
        assert macs == a * b**2 + b * a**2 == h * (a + b)
        assert 2 * macs == 2 * h * (a + b)
        assert (a + b)**2 >= 4 * h and a + b >= 2 * sqrt(h)
        assert ((a + b)**2 == 4 * h) == (a == b) == (a + b == 2 * sqrt(h))
        cubes = a * b**3 + b * a**3
        assert cubes == h * (a*a + b*b) == 2 * h*h + h * (a - b)**2
        if a == b:
            assert cubes == 2 * h*h

    rng = Random(110)

    def signed(n):
        return square(n, lambda i, j: 3 * n if i == j else rng.randint(-2, 2))

    minors = 0
    for a, b in product(range(1, 5), repeat=2):
        h = a * b
        for kind in ("positive", "signed", "singular A", "singular B"):
            make = witness if kind == "positive" else signed
            left, right = [make(b) for _ in range(a)], [make(a) for _ in range(b)]
            if kind == "singular A":
                left[-1][0] = [0] * b
            if kind == "singular B":
                right[-1][0] = [0] * a
            stage_a, stage_b = stages(left, right)
            m = mul(stage_b, stage_a)
            rank, inv = eliminate(m)
            units = all(eliminate(x)[0] == len(x) for x in left + right)
            assert (rank == h) == units == (inv is not None)
            if units:
                rev_a, rev_b = stages(list(map(inverse, left)), list(map(inverse, right)))
                assert inv == mul(rev_a, rev_b)
                assert mul(m, inv) == mul(inv, m) == eye(h)
            else:
                assert rank == h - 1
            if kind == "positive":
                assert rank == h and min(map(min, m)) >= 1
            for i, k in product(range(a), range(b)):
                sl = [[m[r*b + k][i*b + j] for j in range(b)] for r in range(a)]
                assert sl == [[right[k][r][i] * left[i][k][j] for j in range(b)]
                              for r in range(a)]
                for (r, s), (j, q) in product(combinations(range(a), 2),
                                              combinations(range(b), 2)):
                    tile = (sl[r][j], sl[r][q], sl[s][j], sl[s][q])
                    assert tile[0] * tile[3] - tile[1] * tile[2] == 0
                    assert tile != (1, 0, 0, 1)
                    minors += 1
    assert minors > 0
    print(f"Width: 64 exact products, {minors} vanishing slice minors")


def check_psd(a, strict=False):
    """Exact Schur complements, including the zero-pivot case for singular Grams."""
    assert a == transpose(a)
    while a:
        p = a[0][0]
        assert p > 0 if strict else p >= 0
        if not p:
            assert not any(a[0])
        a = [[a[i][j] - (F(a[i][0] * a[0][j], p) if p else 0)
              for j in range(1, len(a))] for i in range(1, len(a))]


def phi(u, q, d):
    return F(trace(mul(mul(d, q), transpose(d))), 2) - pair(u, d)


def check_metric():
    rng = Random(32110)
    for k in range(1, 6):
        def sample():
            return square(k, lambda i, j: F(rng.randint(-9, 9), 4))

        s = square(k, lambda i, j: 0)
        history = []
        for t in range(13):
            u = sample() if t else square(k, lambda i, j: 1)
            if t % 4 == 0:
                gram = scale(F(1, k), mul(transpose(u), u))
                history.append(gram)
                s = combine(scale(F(17, 20), s), gram, F(3, 20))
            expected = square(k, lambda i, j: sum(
                F(3, 20) * F(17, 20)**d * g[i][j] for d, g in enumerate(reversed(history))))
            assert s == expected
            q = combine(eye(k), s)
            check_psd(sub(q, eye(k)))  # All eigenvalues of q are at least one.
            check_psd(q, strict=True)
            if not t:
                # Right Gram of the all-ones matrix has a known spectrum.
                assert [sum(r) for r in q] == [1 + F(3*k, 20)] * k
                for j in range(1, k):
                    z = [int(i == 0) - int(i == j) for i in range(k)]
                    assert [dot(row, z) for row in q] == z
            p = mul(u, inverse(q))
            assert mul(p, q) == u
            assert pair(p, p) <= pair(u, p) <= pair(u, u)
            assert pair(u, p)**2 <= pair(u, u) * pair(p, p)
            assert pair(p, p) == trace(mul(p, transpose(p)))
            z = sample()
            z[0][0] = 1
            for c in (F(1), F(1, 3), F(5, 2)):
                metric = combine(scale(c, eye(k)), s)
                opt = mul(u, inverse(metric))
                for diff in (z, scale(-2, z)):
                    gap = phi(u, metric, combine(opt, diff)) - phi(u, metric, opt)
                    assert 2 * gap == pair(mul(diff, metric), diff) >= c * pair(diff, diff) > 0
                other = combine(scale(c, eye(k)), mul(transpose(z), z))
                inv1, inv2 = inverse(metric), inverse(other)
                delta, change = sub(inv1, inv2), sub(other, metric)
                assert delta == mul(mul(inv1, change), inv2)
                assert c**4 * pair(delta, delta) <= pair(change, change)
    print("Metric: exact EMA, spectral bounds, solve gaps and inverse stability")


def opt_counts(k):
    """Additional scalar operations per square block, benchmark lines 676–680."""
    solve = 2 * k**3 + 2 * k**2 + 3
    refresh = k*k * (2*k + 4) + k + k*(k + 1)//2 + (k - 1)*k*(k + 1)//3
    return solve, refresh


class Arithmetic:
    """Count the executed arithmetic, including each addition to a zero accumulator."""

    def __init__(self):
        self.count = 0

    def add(self, x, y):
        self.count += 1
        return x + y

    def sub(self, x, y):
        self.count += 1
        return x - y

    def mul(self, x, y):
        self.count += 1
        return x * y

    def div(self, x, y):
        self.count += 1
        return x / y

    def sqrt(self, x):
        self.count += 1
        return sqrt(x)


def refresh(u, s):
    k = len(u)
    op = Arithmetic()
    for i, j in product(range(k), repeat=2):
        acc = 0.0
        for row in u:
            acc = op.add(acc, op.mul(row[i], row[j]))
        s[i][j] = op.add(op.mul(0.85, s[i][j]), op.mul(0.15, op.div(acc, k)))
    c = square(k, lambda i, j: 0.0)
    for i in range(k):
        for j in range(i + 1):
            v = op.add(s[i][j], 1.0) if i == j else s[i][j]
            for q in range(j):
                v = op.sub(v, op.mul(c[i][q], c[j][q]))
            c[i][j] = op.sqrt(v) if i == j else op.div(v, c[j][j])
    assert op.count == opt_counts(k)[1]
    return c


def solve(u, c, lr):
    k = len(u)
    op = Arithmetic()
    d = [row.copy() for row in u]
    ss = 0.0
    for row in d:
        for i in range(k):
            for j in range(i):
                row[i] = op.sub(row[i], op.mul(c[i][j], row[j]))
            row[i] = op.div(row[i], c[i][i])
        for i in reversed(range(k)):
            for j in range(i + 1, k):
                row[i] = op.sub(row[i], op.mul(c[j][i], row[j]))
            row[i] = op.div(row[i], c[i][i])
            ss = op.add(ss, op.mul(row[i], row[i]))
    rate = op.div(lr, max(1.0, op.sqrt(op.div(ss, k*k))))
    assert op.count == opt_counts(k)[0]
    # The ordinary AdamW ledger already pays for this last elementwise scaling.
    return d, scale(rate, d)


def cap(d):
    return scale(1 / max(1, norm(d) / len(d)), d)


def check_legs():
    for k in range(101):
        triangle = sum(i + 1 for i in range(k))
        inner = sum(2*j for i in range(k) for j in range(i + 1))
        assert 2 * triangle == k * (k + 1)
        assert 3 * inner == (k - 1) * k * (k + 1)
        passes = sum((2*i + 1) + (2*(k - i - 1) + 1) for i in range(k))
        assert opt_counts(k) == (k * passes + 2 * k*k + 3,
                                 k*k * (2*k + 4) + k + triangle + inner)

    rng = Random(10110)
    for k in [*range(1, 17), 24, 32]:
        u = square(k, lambda i, j: rng.uniform(-2, 2))
        s = square(k, lambda i, j: 0.0)
        c = refresh(u, s)
        q = combine(eye(k), s)
        matrix_close(q, mul(c, transpose(c)))
        d, update = solve(u, c, 0.01)
        matrix_close(mul(d, q), u)
        matrix_close(update, scale(0.01, cap(d)))

    clipped = stale = 0
    for k, initial in product((1, 2, 4, 7), (0.0, 250.0)):
        lr, decay = 0.12, 0.01
        w = square(k, lambda i, j: initial)
        bound = max(norm(w), k / decay)
        s = square(k, lambda i, j: 0.0)
        m = square(k, lambda i, j: 0.0)
        v = square(k, lambda i, j: 0.0)
        prev = square(k, lambda i, j: 0.0)
        for t in range(1, 161):
            u = square(k, lambda i, j: 0.0)
            for i, j in product(range(k), repeat=2):
                g = rng.uniform(-0.25, 0.25) + (1 if (i+j) % 2 else -1) * t / 20
                # A late jump exercises clipping before the next scheduled refresh.
                if initial == 0 and t <= 81:
                    g = 0.0
                m[i][j] = 0.9 * m[i][j] + 0.1 * g
                v[i][j] = 0.999 * v[i][j] + 0.001 * g*g
                u[i][j] = (m[i][j] / (1 - 0.9**t)) / (sqrt(v[i][j] / (1 - 0.999**t)) + 1e-8)
            if (t - 1) % 4 == 0:
                c = refresh(u, s)
                q = combine(eye(k), s)
                matrix_close(q, mul(c, transpose(c)))
            else:
                stale += 1
            d, update = solve(u, c, lr)
            matrix_close(mul(d, q), u)
            assert norm(d) <= norm(u) + 1e-10
            clipped += norm(d) > k
            close(norm(cap(d)), min(norm(d), k))
            assert norm(sub(cap(d), cap(prev))) <= norm(sub(d, prev)) + 1e-10
            matrix_close(update, scale(lr, cap(d)))
            w = sub(scale(1 - lr * decay, w), update)
            assert norm(w) <= bound + 1e-10
            prev = d
        # Constant saturated directions can attain the invariant radius.
        w = square(k, lambda i, j: 1 / decay)
        d = square(k, lambda i, j: -10.0)
        matrix_close(sub(scale(1 - lr * decay, w), scale(lr, cap(d))), w)
    assert 0 < clipped < 1280 and stale == 960
    print(f"LegOpt: exact counts through k=100, 1280 updates ({stale} stale, {clipped} capped)")


def crossing(initial, floor, goal, rho):
    assert floor < goal < initial and 0 < rho < 1
    t = ceil(log((initial - floor) / (goal - floor)) / log(1 / rho))
    assert floor + rho**t * (initial - floor) <= goal
    assert floor + rho**(t-1) * (initial - floor) > goal
    return t


def rotate_metric(g, low, high, angle):
    """Apply a symmetric matrix with prescribed endpoints in a changing basis."""
    c, s = cos(angle), sin(angle)
    x, y = g
    a, b = low * (c*x + s*y), high * (-s*x + c*y)
    return c*a - s*b, s*a + c*b


def check_quadratic():
    for m, big in [(F(1), F(1)), (F(1, 2), F(3)), (F(2), F(6)), (F(5), F(101))]:
        kappa, gamma = big / m, 2 / (big + m)
        rho = (kappa - 1) / (kappa + 1)
        assert 0 <= rho < 1 and rho == (big - m) / (big + m)
        assert 1 - gamma*m == rho and 1 - gamma*big == -rho
        for i in range(101):
            z = m + (big - m) * i / 100
            assert abs(1 - gamma*z) <= rho
        for i in range(-100, 301):
            step = gamma * i / 100
            worst = max(abs(1 - step*m), abs(1 - step*big))
            assert worst >= rho and (worst == rho) == (step == gamma)
        for t in range(15):
            for lam in (m, (m + big)/2, big):
                gap = (1 - gamma*lam)**(2*t)
                assert gap <= rho**(2*t)
                if lam in (m, big):
                    assert gap == rho**(2*t)
        if rho:
            tol = F(1, 1000)
            exact = crossing(F(1), F(0), tol, rho**2)
            assert exact == ceil(log(1 / tol) / (2 * log(1 / rho)))

        for delta in (F(0), F(1, 5)):
            floor = gamma * delta / (1 - rho)
            start = F(9)
            goal = floor + (start - floor) / 17
            t_hit = crossing(start, floor, goal, rho) if rho else 1
            tight = loose = start
            for t in range(t_hit + 3):
                assert loose <= tight == floor + rho**t * (start - floor)
                assert (tight <= goal) == (t >= t_hit)
                tight = rho * tight + gamma * delta
                loose = rho * loose + gamma * delta * (t % 3) / 2
            assert loose <= goal

    # Vary the preconditioner on a quadratic with H = diag(4, 1).
    # z = sqrt(H) (w - w*) and A_t = sqrt(H) Q_t^{-1} sqrt(H).
    gamma, rho, delta = 0.5, 0.5, 0.08
    z = (6.0, -8.0)
    floor = gamma * delta / (1 - rho)
    hit = crossing(10, floor, 0.1, rho)
    for t in range(80):
        r = sqrt(dot(z, z))
        v = rotate_metric(z, 1, 3, 0.17*t)
        error = (delta*cos(t), delta*sin(t))
        z = tuple(x - gamma*(p + e) for x, p, e in zip(z, v, error, strict=True))
        new = sqrt(dot(z, z))
        assert new <= rho*r + gamma*delta + 1e-12
        assert new <= floor + rho**(t+1) * (10 - floor) + 1e-12
        if t + 1 >= hit:
            assert new <= 0.1
    print("Quadratic: sharp endpoint rate, exact crossings and varying metric floor")


def check_pl():
    # f'' lies in [3/4, 5/4] in each coordinate, f(0) = 0.
    def f(point):
        return sum(x*x/2 + 0.5*sin(x/2)**2 for x in point)

    low, high, mu, smooth = 0.7, 1.3, 0.75, 1.25
    gamma = low / (4 * smooth * high**2)
    rho = 1 - gamma * low * mu
    for err in (0.0, 0.04, 0.3):
        x = (3.0, -4.0)
        initial = f(x)
        bias = gamma * (1/low + smooth*gamma) * err**2
        floor = bias / (1 - rho)
        close(floor, (1/low + smooth*gamma) * err**2 / (low*mu))
        goal = floor + 1e-4
        hit = crossing(initial, floor, goal, rho)
        assert hit < 800
        for t in range(800):
            g = tuple(z + 0.25*sin(z) for z in x)
            v = rotate_metric(g, low, high, t * 0.19)
            e = (err*cos(t/100), err*sin(t/100))
            d = tuple(-gamma*(p + q) for p, q in zip(v, e, strict=True))
            y = tuple(z + step for z, step in zip(x, d, strict=True))
            assert f(y) <= f(x) + dot(g, d) + smooth*dot(d, d)/2 + 1e-12
            assert 2*mu*f(x) <= dot(g, g) + 1e-12
            assert low*dot(g, g) <= dot(g, v) + 1e-12
            assert dot(v, v) <= high**2 * dot(g, g) + 1e-12
            close(dot(e, e), err**2)
            assert f(y) <= rho*f(x) + bias + 1e-12
            assert f(y) <= floor + rho**(t+1) * (initial - floor) + 1e-12
            if t + 1 >= hit:
                assert f(y) <= goal
            x = y
        if err:
            assert 0 < f(x) < floor
    print("PL: nonquadratic smooth objective, 2400 inexact or exact steps")


def check_adamw():
    def update(t, x, m, v, a, gamma, decay, eps):
        g = x - a
        m, v = 0.9*m + 0.1*g, 0.999*v + 0.001*g*g
        u = (m / (1 - 0.9**t)) / (sqrt(v / (1 - 0.999**t)) + eps)
        return (1 - gamma*decay)*x - gamma*u, m, v, u

    for a in (-2.0, 2.0):
        # Feed the moment recurrences a hypothetical sequence tending to a.
        gamma, decay, eps = 0.01, 0.01, 1e-8
        m = v = 0.0
        for t in range(1, 50001):
            x = a + 0.99**t
            nxt, m, v, u = update(t, x, m, v, a, gamma, decay, eps)
        close(u, 0.0)
        close(nxt - x, -gamma*decay*a)
        assert abs(nxt - a) > 1e-5
        # A genuine trajectory with a visible, stable decay bias.
        gamma, decay, eps = 0.01, 0.1, 0.1
        x, m, v = a, 0.0, 0.0
        for t in range(1, 25001):
            x, m, v, u = update(t, x, m, v, a, gamma, decay, eps)
            if t == 1:
                close(x - a, -gamma*decay*a)
        assert abs(x - a) > 0.01
        close(decay*x + (x - a)/(abs(x - a) + eps), 0.0)
    print("AdamW: vanishing adaptive displacement and nonzero decay bias")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable verification")
    check_width()
    check_metric()
    check_legs()
    check_quadratic()
    check_pl()
    check_adamw()
    print("Track 110 passed")


if __name__ == "__main__":
    main()
