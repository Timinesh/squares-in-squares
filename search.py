import os

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ.setdefault(_v, "1")
import argparse, csv, math, sys, time
import numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
from scipy.spatial import cKDTree

R2 = math.sqrt(2)
D = np.array([(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)])

DEFAULT_NS = [
    11,
    17,
    18,
    19,
    28,
    29,
    37,
    39,
    41,
    50,
    51,
    53,
    54,
    55,
    66,
    68,
    69,
    70,
    71,
    83,
    84,
    86,
    87,
    88,
    102,
    103,
    105,
    106,
    107,
    108,
    123,
    126,
    127,
    128,
    129,
    130,
    146,
    147,
    150,
    151,
    152,
    153,
    171,
    172,
    175,
    176,
    177,
    178,
    198,
    199,
]


def corn(a):
    x, y, t = a[:, 0], a[:, 1], a[:, 2]
    c, s = np.cos(t), np.sin(t)
    X = x[:, None] + D[None, :, 0] * c[:, None] - D[None, :, 1] * s[:, None]
    Y = y[:, None] + D[None, :, 0] * s[:, None] + D[None, :, 1] * c[:, None]
    return np.stack([X, Y], -1)


def side(a):
    P = corn(a).reshape(-1, 2)
    return max(np.ptp(P[:, 0]), np.ptp(P[:, 1]))


def maxpen(a):
    if len(a) < 2:
        return -1.0
    pr = cKDTree(a[:, :2]).query_pairs(R2 + 1e-6, output_type="ndarray")
    if len(pr) == 0:
        return -1.0
    i, j = pr[:, 0], pr[:, 1]
    C = corn(a)
    best = np.full(len(pr), np.inf)
    for src in (i, j):
        for off in (0, math.pi / 2):
            ang = a[src, 2] + off
            ax = np.stack([np.cos(ang), np.sin(ang)], -1)
            pa = np.einsum("pkc,pc->pk", C[i], ax)
            qa = np.einsum("pkc,pc->pk", C[j], ax)
            best = np.minimum(
                best,
                np.minimum(pa.max(1), qa.max(1)) - np.maximum(pa.min(1), qa.min(1)),
            )
    return best.max()


def norm(a):
    P = corn(a).reshape(-1, 2)
    b = a.copy()
    b[:, 0] -= P[:, 0].min()
    b[:, 1] -= P[:, 1].min()
    return b


def finalize(a):
    for eps in (1e-8, 1e-7, 1e-6, 1e-5):
        b = norm(a).copy()
        b[:, 0] *= 1 + eps
        b[:, 1] *= 1 + eps
        if maxpen(b) <= 0.0:
            return b, side(b)
    return None, None


def choose_axes(v, n, cut):
    x, y, t = v[0::3], v[1::3], v[2::3]
    I, J = np.triu_indices(n, 1)
    m = np.hypot(x[I] - x[J], y[I] - y[J]) < cut
    I, J = I[m], J[m]
    cands = []
    for o, p in ((I, J), (J, I)):
        for k in (0, 1):
            ang = t[o] + k * math.pi / 2
            proj = (x[p] - x[o]) * np.cos(ang) + (y[p] - y[o]) * np.sin(ang)
            dl = t[p] - ang
            hp = 0.5 * (np.abs(np.cos(dl)) + np.abs(np.sin(dl)))
            cands.append(
                (
                    np.abs(proj) - 0.5 - hp,
                    o,
                    p,
                    np.full(len(o), k),
                    np.sign(proj) + (proj == 0),
                )
            )
    G = np.stack([c[0] for c in cands])
    a = G.argmax(0)
    q = np.arange(len(I))
    sel = lambda f: np.stack([c[f] for c in cands])[a, q]
    return sel(1).astype(int), sel(2).astype(int), sel(3).astype(int), sel(4)


def solve(a0, rounds=12, maxiter=60, step=0.08, margin=3e-7):
    n = len(a0)
    v = a0.reshape(-1).copy()
    L = side(a0)
    for _ in range(rounds):
        o, p, k, sg = choose_axes(v, n, R2 + 2 * step + 0.6)

        def cons(z):
            w, Lz = z[:-1], z[-1]
            x, y, t = w[0::3], w[1::3], w[2::3]
            ang = t[o] + k * math.pi / 2
            proj = sg * ((x[p] - x[o]) * np.cos(ang) + (y[p] - y[o]) * np.sin(ang))
            dl = t[p] - ang
            g1 = proj - 0.5 - 0.5 * (np.abs(np.cos(dl)) + np.abs(np.sin(dl))) - margin
            h = 0.5 * (np.abs(np.cos(t)) + np.abs(np.sin(t)))
            return np.concatenate([g1, x - h, Lz - x - h, y - h, Lz - y - h])

        z0 = np.concatenate([v, [L]])
        lo = np.concatenate([v - step, [0]])
        hi = np.concatenate([v + step, [L + 1]])
        res = minimize(
            lambda z: z[-1],
            z0,
            jac=lambda z: np.eye(len(z))[-1],
            method="SLSQP",
            bounds=list(zip(lo, hi)),
            constraints=[{"type": "ineq", "fun": cons}],
            options={"maxiter": maxiter, "ftol": 1e-12},
        )
        done = abs(res.x[-1] - L) < 1e-9
        v, L = res.x[:-1], res.x[-1]
        if done:
            break
    return v.reshape(-1, 3)


def make_move(base, rng):
    a = norm(base).copy()
    n = len(a)
    s = side(a)
    kind = rng.integers(0, 4)
    if kind == 0:
        a[:, 2] += rng.normal(0, rng.uniform(0.02, 0.2), n)
        a[:, :2] += rng.normal(0, rng.uniform(0.005, 0.05), (n, 2))
    elif kind == 1:
        u = rng.uniform(0.002, 0.015)
        a[:, :2] *= 1 - u
        a[:, 2] += rng.normal(0, 0.03, n)
        a[:, :2] += rng.normal(0, 0.01, (n, 2))
    elif kind == 2:
        nx, ny = rng.normal(size=2)
        m = (a[:, 0] - s / 2) * nx + (a[:, 1] - s / 2) * ny > rng.uniform(-s / 4, s / 4)
        if m.sum() >= 1:
            ang = rng.normal(0, 0.06)
            c = a[m, :2].mean(0)
            d = a[m, :2] - c
            ca, sa = math.cos(ang), math.sin(ang)
            a[m, 0] = c[0] + d[:, 0] * ca - d[:, 1] * sa
            a[m, 1] = c[1] + d[:, 0] * sa + d[:, 1] * ca
            a[m, 2] += ang
        a[:, :2] += rng.normal(0, 0.01, (n, 2))
    else:
        g = rng.normal(0, 0.02)
        a[:, 0] += g * (a[:, 1] - s / 2)
        a[:, 2] += rng.normal(0, 0.03, n)
    return a


def work(args):
    n, base, seconds, seed = args
    rng = np.random.default_rng(seed)
    best_a, best_s = base, side(base)
    cur = base
    t0 = time.time()
    tries = 0
    while time.time() - t0 < seconds:
        tries += 1
        try:
            a2 = solve(make_move(cur, rng))
        except Exception:
            continue
        b, s = finalize(a2)
        if b is None:
            continue
        if s < best_s - 1e-7:
            best_a, best_s, cur = b, s, b
        elif s < best_s + 0.003 and rng.random() < 0.3:
            cur = b
        elif rng.random() < 0.2:
            cur = best_a
    return n, best_s, (best_a if best_s < side(base) - 1e-7 else None), tries


PI2 = math.pi / 2


def energy(v, n, L, I, J):

    x, y, t = v[0::3], v[1::3], v[2::3]
    gx = np.zeros(n)
    gy = np.zeros(n)
    gt = np.zeros(n)
    E = 0.0
    ovs = []
    info = []
    for o, p in ((I, J), (J, I)):
        for k in (0, 1):
            ang = t[o] + k * PI2
            c, sn = np.cos(ang), np.sin(ang)
            dx, dy = x[p] - x[o], y[p] - y[o]
            proj = dx * c + dy * sn
            dl = t[p] - ang
            cd, sd = np.cos(dl), np.sin(dl)
            ovs.append(0.5 + 0.5 * (np.abs(cd) + np.abs(sd)) - np.abs(proj))
            info.append((o, p, c, sn, dx, dy, proj, cd, sd))
    OV = np.stack(ovs)
    a = OV.argmin(0)
    ov = OV[a, np.arange(len(I))]
    act = ov > 0
    E += (ov[act] ** 2).sum()
    for ai in range(4):
        m = act & (a == ai)
        if not m.any():
            continue
        o, p, c, sn, dx, dy, proj, cd, sd = [
            q[m] if isinstance(q, np.ndarray) else q for q in info[ai]
        ]
        w = 2 * ov[m]
        sg = np.sign(proj) + (proj == 0)
        np.add.at(gx, p, -w * sg * c)
        np.add.at(gy, p, -w * sg * sn)
        np.add.at(gx, o, w * sg * c)
        np.add.at(gy, o, w * sg * sn)
        dhp = 0.5 * (-np.sign(cd) * sd + np.sign(sd) * cd)
        d_to = -sg * (dx * (-sn) + dy * c) - dhp
        np.add.at(gt, o, w * d_to)
        np.add.at(gt, p, w * dhp)
    h = 0.5 * (np.abs(np.cos(t)) + np.abs(np.sin(t)))
    dh = 0.5 * (-np.sign(np.cos(t)) * np.sin(t) + np.sign(np.sin(t)) * np.cos(t))
    for z, gz in ((x, gx), (y, gy)):
        lo, hi = h - z, z + h - L
        ml, mh = lo > 0, hi > 0
        E += (lo[ml] ** 2).sum() + (hi[mh] ** 2).sum()
        gz[ml] += -2 * lo[ml]
        gz[mh] += 2 * hi[mh]
        gt[ml] += 2 * lo[ml] * dh[ml]
        gt[mh] += 2 * hi[mh] * dh[mh]
    g = np.zeros(3 * n)
    g[0::3], g[1::3], g[2::3] = gx, gy, gt
    return E, g


def relax(n, L, I, J, v0):
    r = minimize(
        energy,
        v0,
        args=(n, L, I, J),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 2000, "ftol": 1e-16, "gtol": 1e-12},
    )
    return r.fun, r.x


def scale_v(v, f):
    w = v.copy()
    w[0::3] *= f
    w[1::3] *= f
    return w


def random_feasible(n, L, I, J, rng, deadline):
    while time.time() < deadline:
        v0 = np.empty(3 * n)
        v0[0::3] = rng.uniform(0.5, L - 0.5, n)
        v0[1::3] = rng.uniform(0.5, L - 0.5, n)
        v0[2::3] = rng.uniform(0, PI2, n)
        E, v = relax(n, L, I, J, v0)
        if E < 1e-13:
            return v
    return None


def global_work(args):

    n, base, seconds, seed = args
    rng = np.random.default_rng(seed)
    I, J = np.triu_indices(n, 1)
    t0 = time.time()
    deadline = t0 + seconds
    base_s = side(base)
    best_a, best_s = base, base_s
    tries = 0
    while time.time() < deadline:
        tries += 1
        if rng.random() < 0.3:
            v = norm(best_a).reshape(-1).copy()
            v += rng.normal(0, 0.02, v.shape)
            L = best_s + 0.002
            E, v = relax(n, L, I, J, v)
            if E >= 1e-13:
                continue
        else:
            L = best_s + 0.2
            v = random_feasible(n, L, I, J, rng, deadline)
            if v is None:
                break
        step = 0.02
        while step > 4e-5 and time.time() < deadline:
            Ln = L - step
            ok = False
            for kick in range(10):
                v0 = scale_v(v, Ln / L)
                if kick:
                    v0 = v0 + rng.normal(0, 0.0025 * kick, v0.shape)
                E, w = relax(n, Ln, I, J, v0)
                if E < 1e-13:
                    ok = True
                    break
            if ok:
                L, v = Ln, w
            else:
                step /= 2
        if L < best_s - 1e-7:
            b, s = finalize(v.reshape(-1, 3))
            if b is not None and s < best_s - 1e-7:
                best_a, best_s = b, s
    return n, best_s, (best_a if best_s < base_s - 1e-7 else None), tries


LOCAL_MAX = 100


def dispatch(args):
    n, base, seconds, seed, gmax = args
    if n > LOCAL_MAX:
        return n, side(base), None, 0
    job = (n, base, seconds, seed)
    return global_work(job) if n <= gmax else work(job)


def read_seed(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    packs = {}
    for n in np.unique(data[:, 1]).astype(int):
        rows = data[data[:, 1] == n]
        packs[n] = rows[np.argsort(rows[:, 2])][:, 3:6].copy()
    return packs


def add_L(a):

    a = norm(a)
    s = side(a)
    f = math.floor(s + 1e-9)
    col = np.array([(s + 0.5, j + 0.5, 0.0) for j in range(f + 1)])
    row = np.array([(i + 0.5, s + 0.5, 0.0) for i in range(f)])
    return np.vstack([a, col, row]) if len(row) else np.vstack([a, col])


def closure(packs, limit=1000):

    sides = {n: side(packs[n]) for n in packs}
    changed = set()
    for _ in range(2):
        for n in range(limit - 1, 0, -1):
            if n in packs and n + 1 in packs and sides[n + 1] < sides[n] - 1e-9:
                packs[n] = packs[n + 1][:n].copy()
                sides[n] = side(packs[n])
                changed.add(n)
        for m in range(1, limit + 1):
            if m not in packs or sides[m] > 32.5:
                continue
            s1 = sides[m] + 1
            cnt = m + 2 * math.floor(sides[m] + 1e-9) + 1
            if not any(
                n in packs and s1 < sides[n] - 1e-9
                for n in range(m + 1, min(cnt, limit) + 1)
            ):
                continue
            ext = add_L(packs[m])
            for n in range(m + 1, min(len(ext), limit) + 1):
                if n in packs and s1 < sides[n] - 1e-9:
                    packs[n] = ext[:n].copy()
                    sides[n] = s1
                    changed.add(n)
    return changed


def merge(seed_path, out_dir):
    packs = read_seed(seed_path)
    seed_sides = {n: side(packs[n]) for n in packs}
    improved = 0
    for n in sorted(packs):
        f = os.path.join(out_dir, f"best_{n}.npy")
        if os.path.exists(f):
            a = np.load(f)
            if len(a) == n and maxpen(a) <= 0.0 and side(a) < seed_sides[n] - 1e-9:
                packs[n] = a
                improved += 1
    changed = closure(packs)
    bad = [n for n in changed if maxpen(packs[n]) > 0.0]
    seed = read_seed(seed_path)
    for n in bad:
        packs[n] = seed[n]
    gained = sum(1 for n in packs if side(packs[n]) < seed_sides[n] - 1e-6)
    tot = sum(side(packs[n]) / math.sqrt(n) - 1 for n in packs)
    out = "submission_improved.csv"
    rid = 0
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "n", "square_id", "x", "y", "angle"])
        for n in sorted(packs):
            for sid, (x, y, t) in enumerate(packs[n]):
                w.writerow(
                    [rid, n, sid, repr(float(x)), repr(float(y)), repr(float(t))]
                )
                rid += 1
    print(
        f"{improved} puzzles improved by search, {gained} better than the seed after carry-over; "
        f"total score {tot:.5f}; wrote {out} ({rid} rows)"
    )


def all_targets():
    skip = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
    for k in range(2, 33):
        skip |= {k * k, k * k - 1, k * k - 2}
    return [n for n in range(2, LOCAL_MAX + 1) if n not in skip]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", default="submission.csv")
    ap.add_argument("--out", default="search_out")
    ap.add_argument("--hours", type=float, default=4.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    ap.add_argument(
        "--slice", type=int, default=240, help="seconds per puzzle per round"
    )
    ap.add_argument(
        "--ns",
        default="",
        help="comma-separated puzzle numbers (default: built-in list)",
    )
    ap.add_argument(
        "--global-max",
        type=int,
        default=75,
        help="use random-start global search up to this n",
    )
    ap.add_argument(
        "--all",
        action="store_true",
        help="search every puzzle up to n=100 not proven optimal; larger n get carry-over from smaller ones",
    )
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.merge_only:
        merge(args.seed, args.out)
        return
    packs = read_seed(args.seed)
    ns = [int(x) for x in args.ns.split(",") if x] or (
        all_targets() if args.all else DEFAULT_NS
    )
    cur = {}
    for n in ns:
        f = os.path.join(args.out, f"best_{n}.npy")
        a = np.load(f) if os.path.exists(f) else packs[n]
        cur[n] = a if (len(a) == n and maxpen(a) <= 0.0) else packs[n]
    deadline = time.time() + args.hours * 3600
    rnd = 0
    log = open(os.path.join(args.out, "log.txt"), "a")
    with Pool(args.workers) as pool:
        while time.time() < deadline:
            rnd += 1
            jobs = [
                (
                    n,
                    cur[n],
                    min(
                        args.slice
                        if n <= args.global_max
                        else max(15, args.slice // 4),
                        max(10, deadline - time.time()),
                    ),
                    int(time.time() * 1000) % 2**31 + n,
                    args.global_max,
                )
                for n in ns
            ]
            for n, s, a, tries in pool.imap_unordered(dispatch, jobs):
                msg = f"round {rnd} n={n} tries={tries} side={s:.6f}"
                if a is not None:
                    cur[n] = a
                    np.save(os.path.join(args.out, f"best_{n}.npy"), a)
                    msg += "  IMPROVED"
                print(msg, flush=True)
                log.write(msg + "\n")
                log.flush()
            merge(args.seed, args.out)
    merge(args.seed, args.out)


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.set_start_method("spawn", force=True)
    main()
