import csv, math
import numpy as np
from scipy.spatial import cKDTree

R2 = math.sqrt(2)
PI4 = math.pi / 4
D = np.array([(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)])
N = 1000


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


def valid(a, tol=1e-9):
    return maxpen(a) <= tol


def norm(a):
    P = corn(a).reshape(-1, 2)
    b = a.copy()
    b[:, 0] -= P[:, 0].min()
    b[:, 1] -= P[:, 1].min()
    return b


def grid(n):
    k = math.ceil(math.sqrt(n))
    i = np.arange(n)
    return np.stack([i % k + 0.5, i // k + 0.5, np.zeros(n)], 1)


def add_L(a):
    a = norm(a)
    s = side(a)
    f = math.floor(s + 1e-9)
    col = np.array([(s + 0.5, j + 0.5, 0.0) for j in range(f + 1)])
    row = np.array([(i + 0.5, s + 0.5, 0.0) for i in range(f)])
    return np.vstack([a, col, row]) if len(row) else np.vstack([a, col])


def gobel(k):
    s = k + 1 / R2
    sq = [(0.5, 0.5, 0.0), (s - 0.5, s - 0.5, 0.0)]
    for c in range(1, k):
        for r in range(1, k - c + 1):
            sq.append((s - c + 0.5, r - 0.5, 0.0))
            sq.append((r - 0.5, s - c + 0.5, 0.0))
    m = math.floor((k - 2) * R2 + 1 + 1e-12)
    slack = (k - 2) * R2 + 1 - m
    for i in range(m):
        u = R2 + 0.5 + i + slack / 2
        sq.append((u / R2, u / R2, PI4))
    return np.array(sq)


def block_fill(w, h, b, cx, cy):
    r = b / R2
    if cx < r - 1e-9 or cy < r - 1e-9 or cx > w - r + 1e-9 or cy > h - r + 1e-9:
        return None
    ii, jj = np.meshgrid(np.arange(b), np.arange(b), indexing="ij")
    u, v = ii.ravel() - (b - 1) / 2, jj.ravel() - (b - 1) / 2
    blk = np.stack(
        [cx + (u - v) * R2 / 2, cy + (u + v) * R2 / 2, np.full(b * b, PI4)], 1
    )
    xs = []
    for fx in (0, 1):
        for fy in (0, 1):
            I, J = np.meshgrid(np.arange(int(w)), np.arange(int(h)), indexing="ij")
            x = (I.ravel() + 0.5) if fx == 0 else (w - I.ravel() - 0.5)
            y = (J.ravel() + 0.5) if fy == 0 else (h - J.ravel() - 0.5)
            ok = (
                (x - 0.5 > -1e-9)
                & (y - 0.5 > -1e-9)
                & (x + 0.5 < w + 1e-9)
                & (y + 0.5 < h + 1e-9)
            )
            ok &= ((x < w / 2) == (fx == 0)) & ((y < h / 2) == (fy == 0))
            x, y = x[ok], y[ok]
            half = b * R2 / 2
            ox = 0.5 + half - np.abs(x - cx)
            oy = 0.5 + half - np.abs(y - cy)
            ou = R2 / 2 + b / 2 - np.abs((x + y) / R2 - (cx + cy) / R2)
            ov = R2 / 2 + b / 2 - np.abs((-x + y) / R2 - (-cx + cy) / R2)
            hit = (ox > 1e-9) & (oy > 1e-9) & (ou > 1e-9) & (ov > 1e-9)
            xs += [(p, q, 0.0) for p, q in zip(x[~hit], y[~hit])]
    return np.vstack([blk, np.array(xs)]) if xs else blk


def build_library():
    lib = []
    for k in range(2, 34):
        lib.append(gobel(k))
    for a in range(1, 24):
        for b in range(1, 40):
            if a - 1 < b / R2 < a + 1:
                s = a + 1 + b / R2
                p = block_fill(s, s, b, s / 2, s / 2)
                if p is not None and valid(p):
                    lib.append(p)
    for a in range(1, 24):
        for b in range(2, 40):
            W, H = a + 0.5 + b / R2, a + 1.5 + b / R2
            r = b / R2
            need = 2 * a * a + 2 * a + b * b
            if H > 33:
                continue
            done = False
            for cx in np.linspace(r, W - r, 7):
                for cy in np.linspace(r, H - r, 7):
                    p = block_fill(W, H, b, cx, cy)
                    if p is not None and len(p) >= need:
                        p = np.vstack(
                            [
                                p,
                                np.array(
                                    [(W + 0.5, j + 0.5, 0.0) for j in range(int(H))]
                                ),
                            ]
                        )
                        if valid(p):
                            lib.append(p)
                            done = True
                            break
                if done:
                    break
    return lib


def main():
    lib = build_library()
    best = {n: (float(math.ceil(math.sqrt(n))), grid(n)) for n in range(1, N + 1)}

    def offer(arr, s=None):
        s = side(arr) if s is None else s
        for n in range(1, min(len(arr), N) + 1):
            if s < best[n][0] - 1e-9:
                best[n] = (s, arr)

    for arr in lib:
        if valid(arr):
            offer(arr)
    for _ in range(2):
        for m in range(1, N + 1):
            s, arr = best[m]
            if s <= 33 and s < math.ceil(math.sqrt(m)) + 1e-9:
                offer(add_L(arr[:m]), s + 1)

    EPS, rid, tot, improved = 1e-7, 0, 0.0, 0
    with open("submission.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "n", "square_id", "x", "y", "angle"])
        for n in range(1, N + 1):
            s0, arr = best[n]
            g = grid(n)
            gs = math.ceil(math.sqrt(n))
            a = g
            if s0 < gs - 1e-9:
                b = norm(arr[:n]).copy()
                b[:, 0] *= 1 + EPS
                b[:, 1] *= 1 + EPS
                if len(b) == n and maxpen(b) <= 0.0 and side(b) < gs - 1e-9:
                    a = b
            if side(a) < gs - 1e-9:
                improved += 1
            tot += side(a) / math.sqrt(n) - 1
            for sid in range(n):
                w.writerow(
                    [
                        rid,
                        n,
                        sid,
                        repr(float(a[sid, 0])),
                        repr(float(a[sid, 1])),
                        repr(float(a[sid, 2])),
                    ]
                )
                rid += 1
    print(f"rows {rid}, puzzles beating the grid {improved}, total score {tot:.4f}")


if __name__ == "__main__":
    main()
