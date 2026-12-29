"""Data for every plot in the paper. Writes figs/*.dat. Needs numpy only; runs in a few minutes."""
import ctypes
import itertools
import os
import pathlib
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np

if sys.platform == "win32":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)

FIGS = pathlib.Path(__file__).resolve().parent / "figs"
FIGS.mkdir(exist_ok=True)
RNG = np.random.default_rng(20261226)


def save(name, columns, rows):
    with open(FIGS / (name + ".dat"), "w", newline="\n") as f:
        f.write(" ".join(columns) + "\n")
        for row in rows:
            f.write(" ".join("%.8g" % v for v in row) + "\n")


def wrap(x):
    """Distance from x to 2 pi Z."""
    return np.abs((x + np.pi) % (2 * np.pi) - np.pi)


def free_complexity(eps, ts):
    return 0.5 * np.sqrt((wrap(np.outer(ts, eps)) ** 2).sum(axis=1))


def bi_invariant(eps, t):
    """Distance from 1 to exp(-iHt) in SU(2^n) with no penalty: minimal traceless logarithm."""
    lam = np.zeros(1)
    for e in eps:
        lam = np.concatenate([lam + e * t / 2, lam - e * t / 2])
    theta = (lam + np.pi) % (2 * np.pi) - np.pi
    m = int(round(theta.sum() / (2 * np.pi)))
    if m:
        order = np.argsort(theta)
        idx = order[-m:] if m > 0 else order[:-m]
        theta[idx] -= 2 * np.pi * np.sign(m)
    return np.sqrt(np.mean(theta ** 2))


def random_energies(n, rng):
    """Single-particle energies of a random quadratic Majorana Hamiltonian with energies of order one."""
    a = rng.normal(size=(2 * n, 2 * n))
    h = (a - a.T) / np.sqrt(4 * n)
    return np.sort(np.abs(np.linalg.eigvalsh(1j * h)))[::-1][::2]


def tfim_energies(n, field):
    k = np.pi * (2 * np.arange(n) + 1) / n
    return 2 * np.sqrt(1 + field ** 2 - 2 * field * np.cos(k))


# exact complexity against the distance without penalty, one random quadratic Hamiltonian, 12 modes
eps12 = random_energies(12, RNG)
ts = np.linspace(0, 8, 161)
save("growth12", ["t", "exact", "line", "nopenalty"],
     zip(ts, free_complexity(eps12, ts), ts * np.sqrt((eps12 ** 2).sum()) / 2, [bi_invariant(eps12, t) for t in ts]))
with open(FIGS / "growth12.txt", "w") as f:
    f.write("tstar %.4f\nspreadtime %.4f\n" % (np.pi / eps12[0], 2 * np.pi / eps12.sum()))

# long times in the Ising chain
ts = np.linspace(0, 20, 401)
rows = [ts] + [free_complexity(tfim_energies(400, h), ts) / np.sqrt(400) for h in (0.25, 1.0, 2.0)]
save("tfim", ["t", "a", "b", "c"], zip(*rows))

# dispersion and folded angles
k = np.linspace(-np.pi, np.pi, 401)
disp = 2 * np.sqrt(1 + 1.0 - 2 * np.cos(k))
save("folding", ["k", "eps", "t1", "t3"], zip(k, disp, wrap(disp * 0.7), wrap(disp * 3.0)))

# window of linear growth against the time reached without penalty
rows = []
for n in (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256):
    a, b, c = [], [], []
    for _ in range(12):
        e = random_energies(n, RNG)
        a.append(np.pi / e[0])
        b.append(2 * np.pi / (e[0] + e[1]))
        c.append(2 * np.pi / e.sum())
    rows.append((n, np.mean(a), np.mean(b), np.mean(c)))
save("window", ["n", "lower", "upper", "nopenalty"], rows)

# plateau against system size
rows = []
for n in (4, 8, 16, 32, 64, 128, 256):
    vals = free_complexity(random_energies(n, RNG), RNG.uniform(1e3, 1e5, size=4000))
    rows.append((n, vals.mean(), np.percentile(vals, 5), np.percentile(vals, 95), np.pi * np.sqrt(n / 12)))
save("plateau", ["n", "mean", "lo", "hi", "theory"], rows)

# recurrences for commensurate energies
n = 16
ts = np.linspace(0, 2 * np.pi * n, 1201)
save("revival", ["t", "c"], zip(ts / (2 * np.pi * n), free_complexity(np.arange(1, n + 1) / n, ts)))

# spread of the long-time values
vals = free_complexity(random_energies(64, RNG), RNG.uniform(1e3, 1e6, size=40000))
hist, edges = np.histogram(vals, bins=40, density=True)
save("hist", ["x", "p"], zip((edges[:-1] + edges[1:]) / 2, hist))
save("histmark", ["x", "p"], [(np.pi * np.sqrt(64 / 12), 0), (np.pi * np.sqrt(64 / 12), float(hist.max()))])

# ---------------- dense matrices ----------------
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0 + 0j, -1])
I2 = np.eye(2)


def site(n, i, p):
    out = np.eye(1)
    for j in range(n):
        out = np.kron(out, p if j == i else I2)
    return out


def paulis(n):
    return [site(n, i, p) for i in range(n) for p in (X, Y, Z)]


def evolver(H):
    w, v = np.linalg.eigh(H)
    return lambda t: (v * np.exp(-1j * w * t)) @ v.conj().T


def correlator_matrix(ops, U):
    N = U.shape[0]
    moved = [U.conj().T @ O @ U for O in ops]
    a = np.array([np.conj(O).ravel() for O in ops])
    b = np.array([Q.ravel() for Q in moved])
    M = (a @ b.T).real / N
    return (M + M.T) / 2


def one_body(ops, c, U):
    ev = np.clip(np.linalg.eigvalsh(correlator_matrix(ops, U)), -1, 1)
    return np.sqrt((np.arccos(ev) ** 2).sum()) / c


def fixed_basis(ops, c, U):
    ev = np.clip(np.diag(correlator_matrix(ops, U)), -1, 1)
    return np.sqrt((np.arccos(ev) ** 2).sum()) / c


def norm(H):
    return np.sqrt(np.real(np.vdot(H, H)) / H.shape[0])


# two disjoint pairs with random couplings: the basis matters
ops = paulis(4)
C = [RNG.normal(size=(3, 3)) for _ in range(2)]
H = 0
for (i, j), c in zip([(0, 1), (2, 3)], C):
    for a, b in itertools.product(range(3), repeat=2):
        H = H + c[a, b] * ops[3 * i + a] @ ops[3 * j + b]
s = max(np.linalg.svd(c, compute_uv=False)[:2].sum() for c in C)
U = evolver(H)
rows = []
for f in np.linspace(0.02, 1.6, 80):
    t = f * np.pi / (2 * s)
    rows.append((f, one_body(ops, 4, U(t)) / (t * norm(H)), fixed_basis(ops, 4, U(t)) / (t * norm(H))))
save("basis", ["f", "eigen", "fixed"], rows)

# Ising pairs: lower bound, straight path, and the shifted path
H = site(4, 0, Z) @ site(4, 1, Z) + site(4, 2, Z) @ site(4, 3, Z)
U = evolver(H)
rows = []
for t in np.linspace(0.0, np.pi, 126)[1:]:
    shifted = np.sqrt(2) * abs(t - np.pi)
    rows.append((t / (np.pi / 2), one_body(ops, 4, U(t)), np.sqrt(2) * t, min(np.sqrt(2) * t, shifted)))
save("ising", ["t", "lower", "straight", "best"], rows)


# chaotic rings: the bound and the guarantee
def ring(n, rng):
    ops = paulis(n)
    H = 0
    J = 0.0
    for i in range(n):
        c = rng.uniform(-1, 1, size=(3, 3)) / 2
        J = max(J, np.abs(c).max())
        for a, b in itertools.product(range(3), repeat=2):
            H = H + c[a, b] * ops[3 * i + a] @ ops[3 * ((i + 1) % n) + b]
    return ops, H


curves = []
ts = np.linspace(0.005, 0.5, 40)
for n in (4, 6, 8):
    ops, H = ring(n, np.random.default_rng(7))
    U = evolver(H)
    curves.append([one_body(ops, 4, U(t)) / (t * norm(H)) for t in ts])
    if n == 8:
        M4 = 0.0
        for O in ops:
            D = H @ O - O @ H
            D = H @ D - D @ H
            M4 += norm(D) ** 2
        guar = [np.sqrt(max(norm(H) ** 2 - t ** 2 * M4 / 192, 0)) / norm(H) for t in ts]
        A = [np.arccos(np.clip(np.linalg.eigvalsh(correlator_matrix(ops, U(t))), -1, 1)) for t in (0.05, 0.15, 0.3)]
        save("angles", ["i", "a", "b", "c"], zip(range(3 * n), *A))
save("rings", ["t", "n4", "n6", "n8"], zip(ts, *curves))
save("guarantee", ["t", "bound", "guar"], zip(ts, curves[-1], guar))

# interacting fermions: quadratic plus quartic, cost 2 on quartic strings
n = 6
gam = []
for k in range(n):
    for P in (X, Y):
        M = np.eye(1)
        for j in range(n):
            M = np.kron(M, Z if j < k else (P if j == k else I2))
        gam.append(M)
rng = np.random.default_rng(11)
h = rng.normal(size=(2 * n, 2 * n))
h = (h - h.T) / np.sqrt(4 * n)
H2 = sum(1j * h[a, b] / 2 * gam[a] @ gam[b] for a in range(2 * n) for b in range(a + 1, 2 * n))
H4 = 0
for S in itertools.combinations(range(2 * n), 4):
    H4 = H4 + rng.normal() * gam[S[0]] @ gam[S[1]] @ gam[S[2]] @ gam[S[3]]
H4 *= norm(H2) / norm(H4)
ts = np.linspace(0.02, 4.0, 60)
curves = []
for g in (0.0, 0.25, 0.5, 1.0):
    H = H2 + g * H4
    cost = np.sqrt(norm(H2) ** 2 + 2 * g ** 2 * norm(H4) ** 2)
    U = evolver(H)
    curves.append([one_body(gam, np.sqrt(8), U(t)) / (t * cost) for t in ts])
save("quartic", ["t", "g0", "g1", "g2", "g3"], zip(ts, *curves))

# random paths with interacting terms: bound against length
strings, q = [], []
for w in range(2, 2 * n + 1, 2):
    for S in itertools.combinations(range(2 * n), w):
        M = np.eye(2 ** n)
        for a in S:
            M = M @ gam[a]
        if not np.allclose(M, M.conj().T):
            M = 1j * M
        strings.append(M)
        q.append(w / 2)
q = np.array(q)
rng = np.random.default_rng(5)
rows = []
for trial in range(400):
    U, length = np.eye(2 ** n), 0.0
    for step in range(int(rng.integers(1, 6))):
        quad_only = trial % 2 == 0
        pool = 66 if quad_only else len(strings)
        idx = rng.choice(pool, size=int(rng.integers(1, 9)), replace=False)
        c = rng.normal(size=len(idx)) * rng.uniform(0.05, 0.8)
        U = evolver(sum(ci * strings[k] for ci, k in zip(c, idx)))(1.0) @ U
        length += np.sqrt((q[idx] * c * c).sum())
    rows.append((length, one_body(gam, np.sqrt(8), U), int(quad_only)))
save("paths_quad", ["len", "bound"], [r[:2] for r in rows if r[2]])
save("paths_int", ["len", "bound"], [r[:2] for r in rows if not r[2]])
print("largest bound over length", max(r[1] / r[0] for r in rows))
print("done")


# Cheaper interactions and state preparation: exact integer arithmetic, no sampling.
from math import comb, pi, sqrt


def odd_meet(n, r, w):
    """N_r(w): r-subsets of 2n points that meet a fixed w-set in an odd number of points."""
    return sum(comb(w, j) * comb(2 * n - w, r - j) for j in range(1, min(r, w) + 1, 2) if r - j <= 2 * n - w)


def table(name, header, rows):
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs", name), "w", newline="\n") as f:
        f.write(header + "\n")
        for row in rows:
            f.write(" ".join("%.10g" % v for v in row) + "\n")


n = 20
table("cheap_cost.dat", "w half r2 r5 r10",
      [[w, w / 2] + [odd_meet(n, r, w) / odd_meet(n, r, 2) for r in (2, 5, 10)] for w in range(2, 2 * n + 1, 2)])

mu = 1
rows = []
for n in range(6, 201, 2):
    r = next(r for r in range(1, n + 1)
             if all(odd_meet(n, r, w) <= (1 + mu) * odd_meet(n, r, 2) for w in range(4, 2 * n + 1, 2)))
    largest = n - n % 2
    rows.append([n, n * max(2 * pi / n, pi / r), n * 2 * pi * (1 + mu) / largest, (1 + mu + sqrt(mu * (1 + mu))) * pi])
table("cheap_cut.dat", "n lower upper limit", rows)

table("states.dat", "n gauss rank2", [[n, pi / 4 * sqrt(n), pi / 2 * sqrt(2 * n / 2 ** n)] for n in range(1, 41)])
print("cheaper interactions and states: done")
