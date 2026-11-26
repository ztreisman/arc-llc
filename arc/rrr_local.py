"""Local RLCT of reduced-rank regression at every point of the true set.

K = ||BA - C||^2, A in R^{H x M}, B in R^{N x H}, rank C = r. A true point w* = (A*, B*)
with B*A* = C is determined up to GL actions by (a, b) = (rank A*, rank B*), with
r <= a <= min(M, H), r <= b <= min(N, H), a + b <= H + r. As a representation of the
A_3 quiver M -> H -> N it splits into intervals [1,3]^r, [1,2]^(a-r), [2,3]^(b-r),
[2,2]^(H-a-b+r), [1,1]^(M-a), [3,3]^(N-b).

Reduction (generalizes the min-norm reduction of rrr_orbit.py):
  1. A* is injective on an a-dim block M_I of M. Near w*, BA = C on M_I solves for B on
     im(A|M_I): N*a equations, N*a coordinates.
  2. On ker A* (dim M-a), BA = 0 reads B_c A_c + L X = 0 with L = C (A|M_I)^{-1} of
     rank r. The im(L) rows solve for r*(M-a) coordinates of X.
  3. What remains is B~ A~ = 0 with B~ (N-r) x (H-a) of rank b-r at w*, A~ = 0 at w*.
     The rank-(b-r) block of B~ solves for (b-r)(M-a) coordinates of A~.
  4. Left: B° A° = 0 at the origin, B° (N-b) x H°, A° H° x (M-a), H° = H-a-b+r.
Each step solves equations for coordinates by an invertible real-analytic change, so
the fiber ideal is (smooth coordinates, NM - (N-b)(M-a) of them) + (entries of B°A°),
and by Lin's additivity and rrr_orbit's count

    2 lambda(w*) = NM - (N-b)(M-a) + min_k g(k; M-a, N-b, H-a-b+r),

with multiplicity = number of minimizing k. The first term is rank Hess K(w*).
At (a, b) = (r, r) this is the global (Aoyagi-Watanabe) value.

Checks:
  1. lambda(r, r) = Aoyagi-Watanabe; min over (a, b) = global; monotone in (a, b).
  2. 2 lambda(w*) = min codim over the components (alpha, beta) of Z whose closure
     contains w* (alpha >= a-r, beta >= b-r), i.e. lct = codim locally.
  3. Numerical, at random w* with ranks (a, b): rank J(w*) = NM - (N-b)(M-a), and
     perturb-and-project from w* (min rank J at landing points) = 2 lambda(w*).
  4. Agreement with the MAIS-O70 candidate formula c_t = hn + t(p-h-n) + t^2 under
     p = M-a, n = N-b, h = H°: g(k) = c_{s-k}. (Identification of their symbols to be
     confirmed from their PDF.)
"""
import itertools
import numpy as np

from rrr_orbit import aoyagi_lambda_general, g
from step0_tangent_excess import jac, num_rank, gauss_newton_project


def admissible(M, N, H, r):
    for a in range(r, min(M, H) + 1):
        for b in range(r, min(N, H) + 1):
            if a + b <= H + r:
                yield a, b


def local_2lambda(M, N, H, r, a, b):
    """(2 lambda at w*, rank Hess at w*, minimizing k's)."""
    Mo, No, Ho = M - a, N - b, H - a - b + r
    s = min(No, Ho)
    vals = [g(k, Mo, No, Ho) for k in range(s + 1)]
    best = min(vals)
    smooth = N * M - No * Mo
    return smooth + best, smooth, [k for k, v in enumerate(vals) if v == best]


def all_components(M, N, H, r):
    """Components of Z: maximal (alpha, beta) with alpha <= M', beta <= N',
    alpha + beta <= H' (step0's `components` assumes alpha + beta = H')."""
    Mp, Np, Hp = M - r, N - r, H - r
    pairs = [(al, be) for al in range(Mp + 1) for be in range(Np + 1) if al + be <= Hp]
    maximal = [(al, be) for al, be in pairs
               if (al + 1, be) not in pairs and (al, be + 1) not in pairs]
    return [(al, be, r * (N + M - r) + Np * al + Mp * be - al * be) for al, be in maximal]


def codim_via_components(M, N, H, r, a, b):
    return min(c for al, be, c in all_components(M, N, H, r)
               if al >= a - r and be >= b - r)


def random_point(M, N, H, r, a, b, rng):
    """Random true point with rank A* = a, rank B* = b, rank C = r."""
    A = np.zeros((H, M)); B = np.zeros((N, H))
    # H blocks: [13: r | 12: a-r | 23: b-r | 22: rest]; M: [13 | 12 | 11]; N: [13 | 23 | 33]
    for i in range(a):            # H13 + H12 <- M13 + M12
        A[i, i] = 1.0
    for i in range(r):            # N13 <- H13
        B[i, i] = 1.0
    for j in range(b - r):        # N23 <- H23
        B[r + j, a + j] = 1.0
    # orthogonal changes of basis keep the nonzero singular values at 1, so eps below
    # stays local (a Gaussian GL change can make w* within 0.1 of a deeper stratum)
    gM, gH, gN = (np.linalg.qr(rng.standard_normal((n, n)))[0] for n in (M, H, N))
    A = gH @ A @ gM
    B = gN @ B @ gH.T
    return A, B, B @ A


def perturb_project_min_rank(A, B, C, rng, n=60, eps_list=(1e-3, 1e-2)):
    best = None
    for eps in eps_list:
        for _ in range(n):
            A1 = A + eps * rng.standard_normal(A.shape)
            B1 = B + eps * rng.standard_normal(B.shape)
            A1, B1, res = gauss_newton_project(A1, B1, C)
            if res > 1e-20:
                continue
            rk = num_rank(jac(A1, B1))[0]
            best = rk if best is None else min(best, rk)
    return best


def main():
    print("1. Local lambda vs global, all cells M,N,H <= 7")
    n_pts = bad_glob = bad_min = bad_mono = bad_comp = 0
    mult2 = 0
    for M, N, H in itertools.product(range(1, 8), repeat=3):
        for r in range(0, min(M, N, H) + 1):
            glob = aoyagi_lambda_general(M, N, H, r) * 2
            loc = {ab: local_2lambda(M, N, H, r, *ab) for ab in admissible(M, N, H, r)}
            bad_glob += loc[(r, r)][0] != glob
            bad_min += min(v[0] for v in loc.values()) != glob
            for (a, b), v in loc.items():
                n_pts += 1
                mult2 += len(v[2]) == 2
                for (a2, b2), v2 in loc.items():
                    if a2 >= a and b2 >= b and v2[0] < v[0]:
                        bad_mono += 1
                bad_comp += v[0] != codim_via_components(M, N, H, r, a, b)
    print(f"   {n_pts} (cell, a, b) points; {mult2} with multiplicity 2")
    print(f"   lambda(r,r) != Aoyagi-Watanabe: {bad_glob}")
    print(f"   min over (a,b) != global:        {bad_min}")
    print(f"   not monotone in (a,b):           {bad_mono}")
    print(f"   != min codim of components through w*: {bad_comp}")

    print("\n2. Numerical: rank J(w*) and perturb-and-project from w*, M,N,H <= 4")
    print("   (M,N,H,r,a,b) | rank J pred/got | 2lam pred / p&p min")
    rng = np.random.default_rng(0)
    n = bad = 0
    for M, N, H in itertools.product(range(1, 5), repeat=3):
        for r in range(0, min(M, N, H) + 1):
            for a, b in admissible(M, N, H, r):
                two_lam, smooth, _ = local_2lambda(M, N, H, r, a, b)
                if two_lam == smooth:          # w* smooth on Z: nothing to test
                    continue
                A, B, C = random_point(M, N, H, r, a, b, rng)
                rkJ = num_rank(jac(A, B))[0]
                pp = perturb_project_min_rank(A, B, C, rng)
                n += 1
                ok = rkJ == smooth and pp == two_lam
                bad += not ok
                if not ok or n % 15 == 0:
                    print(f"   ({M},{N},{H},{r},{a},{b}) | {smooth:2d}/{rkJ:2d} | "
                          f"{two_lam:2d} / {pp}" + ("" if ok else "   <-- MISMATCH"))
    print(f"   {n} singular points tested, {bad} mismatches")

    print("\n3. MAIS-O70 form: g(k; p, n, h) == c_{s-k} with c_t = hn + t(p-h-n) + t^2")
    bad = 0
    for p, nn, h in itertools.product(range(0, 9), repeat=3):
        s = min(nn, h)
        for k in range(s + 1):
            t = s - k
            bad += g(k, p, nn, h) != h * nn + t * (p - h - nn) + t * t
    print(f"   {bad} mismatches")


if __name__ == "__main__":
    main()
