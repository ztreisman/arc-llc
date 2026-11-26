# arc-llc

The local learning coefficient (LLC, λ) is singular learning theory's measure of how
much a trained network's loss landscape actually constrains its weights. It is the
effective parameter count: λ = d/2 for a regular model with d parameters, and smaller
when the minimum is degenerate. Devinterp estimates it with SGLD. Cheaper proxies
exist too: Hessian rank, spectral signatures of activations, and the number of
components a parameter decomposition finds.

This repo tests those estimators on models where λ is known exactly. It uses the
algebraic geometry of arc spaces, which is how λ is defined, to explain where and why
the cheap proxies go wrong.

## Takeaways

1. **The Hessian undercounts λ at regularized or minimum-norm solutions, and the
   missing amount is unused capacity.**
   - Setting: two-layer linear networks (reduced-rank regression, RRR), with hidden
     width H and a teacher of rank r0.
   - λ grows with H, but at the minimum-norm solution the Hessian rank doesn't: it is
     r0(N+M−r0) for every H. The gap is (H−r0)(N−r0) on our 14-cell test grid.
   - The cause is not higher-order (quartic) directions. Several branches of zero-loss
     weights cross at that point, and the Hessian sees the union of their tangent
     spaces ([arc/ §2](arc/README.md)).
2. **The fix (minimum Hessian rank over training restarts) works only under narrow
   conditions** ([arc/ §7](arc/README.md)).
   - Without weight decay, on converged runs, it is exact in 95–100% of cells with
     10–20 restarts.
   - With weight decay it errs in either direction, depending on how you threshold
     the rank.
   - On unconverged runs, adding restarts makes it *worse*.
3. **Parameter decomposition (VPD) counts what the Hessian counts, not 2λ.** On RRR it
   finds exactly r0 components regardless of hidden width, so its description length
   misses λ by up to 16 ([param_decomp_compare/rrr/](param_decomp_compare/rrr/RESULTS.md)).
   - On the Toy Model of Superposition (TMS) the two agree, but only because the
     solution there is Morse–Bott. That makes TMS a calibration case, not a test
     ([param_decomp_compare/](param_decomp_compare/RESULTS.md)).
4. **SGLD LLC estimates are well calibrated when n is large enough.** On TMS they
   converge to the theoretical 7 / 8.5 / 8.5 as n grows (6.90, 8.41, 8.46 at
   n = 5·10⁵). The overshoot in Chen et al.'s Table K.1 is a finite-n effect.
5. **Dead-Direction Signatures (DDS)** rank models correctly within a fixed width
   (17–20 of 20 pairs). They do not read λ's magnitude across widths.
6. **There are two distinct ways the Hessian can miss λ:**
   - crossing branches, as in RRR (item 1);
   - genuinely quartic directions, as in symmetric factorization WWᵀ, the shape of
     TMS's WᵀW. The 1/4-per-direction count of DDS is right there.

   A diagnostic has to say which one it is detecting.

![tms](plots/exp10_tms.png)

## What's in the repo

### Estimators vs ground truth ([RESULTS.md](RESULTS.md))

Four estimators of λ:
- Hessian null space;
- localized SGLD at β = 1/log n;
- volume scaling Vol{K ≤ ε} ~ ε^λ;
- Dead-Direction Signatures (Shirodkar & Narayanan, arXiv:2606.21158).

They are tested on:
- rank-1 matrix factorization;
- the Aoyagi–Watanabe RRR grid;
- a deep-linear bridge;
- the Toy Model of Superposition. We reproduce the k-gon critical points, LLCs and
  phase transitions of Chen et al. (arXiv:2310.06301). For example, the 5→6 Bayesian
  transition comes out at n = 601, as in the paper.

### LLC vs parameter decomposition ([param_decomp_compare/](param_decomp_compare/))

This asks whether λ could serve as a minimum-description-length target for parameter
decomposition. It uses Goodfire's `param-decomp` implementation of VPD (Bushnaq et al.
2026, the successor to SPD), on TMS 5→2 and on RRR. Both studies were pre-registered,
with predictions hashed before any run.

One more TMS finding: at the default importance-minimality coefficient, VPD merges two
near-antipodal features into one component. That is a description *shorter* than the
ground truth, and VPD recovers the ground truth only at ×1/3 of the coefficient.

![spd vs llc](param_decomp_compare/rrr/spd_vs_llc.png)

### Arc spaces: computing λ exactly ([arc/](arc/README.md))

λ (the real log canonical threshold) can be computed by counting *arcs*: formal curves
t ↦ w(t) in weight space along which the loss vanishes to a given order (Mustață;
Ein–Lazarsfeld–Mustață). Each claim in [arc/README.md](arc/README.md) is labelled
proved, verified, partial, or open.

- **RRR, exactly.** Counting arcs by their Smith normal form reproduces Aoyagi–Watanabe's
  formula, including its odd/even case split, which becomes minimizing a quadratic over
  the integers. 2λ turns out to be the codimension of the largest branch of zero-loss
  weights.
- **λ at every zero-loss point, not just one.** Up to symmetry, a zero-loss point of RRR
  is determined by the ranks a, b of its two weight matrices. λ there is the Hessian
  rank plus the same count in smaller dimensions:

      2λ = NM − (N−b)(M−a) + min_k g(k; M−a, N−b, H−a−b+r0).

  The minimum-norm point (a = b = r0) is where λ is smallest. Verified on 8,659 cases
  ([arc/rrr_local.py](arc/rrr_local.py)).
- **Deep linear networks.** A direct proof that λ = codim/2 at depth 3, without the
  blow-up computation it previously relied on. Depth ≥ 4 is open.
- **Real vs complex.** The theorems that compute λ from arcs work over ℂ, but the
  complex answer can be strictly below the true λ. Counting real arcs is the robust
  formulation.

## Quickstart

```bash
pip install torch numpy scipy matplotlib "jax[cpu]"
python3 main.py
```

`main.py` runs experiments 1-10 (~10 min on CPU), prints result tables, and writes
`plots/*.png`, `results/summary.json`, and `results/tables.md`. The scripts in `arc/`
run individually (`python arc/rrr_orbit.py`, etc.). jax is only needed for `arc/`.

## Files

| File | Contents |
|---|---|
| `model.py` | K(w) = ‖AB‖² (numpy + torch), gradient/Hessian utilities, ground truth |
| `estimators.py` | Volume scaling, Hessian branch / multi-restart, SGLD, arc-direction estimators |
| `dds.py` | Dead-Direction Signatures: activation and Fisher-Gram spectral observables |
| `rrr_model.py` | Reduced-rank regression (truth rank r0), Aoyagi-Watanabe closed form, batched localized SGLD |
| `deep_linear.py` | L-layer deep-linear bridge for the DDS counting identity |
| `tms.py` | Toy Model of Superposition: exact population loss, k-gons, SGLD LLC, batched SGD |
| `experiments.py` | Experiments 1-10 |
| `plots.py`, `main.py` | Plotting; run everything |
| `RESULTS.md` | Write-up of the estimator experiments |
| `param_decomp_compare/` | LLC vs VPD parameter decomposition: pre-registrations, drivers, write-ups (TMS 5→2; `rrr/` for reduced-rank regression). Requires a `param-decomp` checkout; see each RESULTS.md |
| `arc/` | Arc-space results: RRR and deep-linear λ by arc counting, tangent excess, real vs complex, the restarts estimator. See `arc/README.md` |
| `notes/dds_arc.tex` | Note relating DDS to the arc-space picture, and where they diverge |
| `arc_llc_context.md` | Original project spec (superseded where noted) |

Feedback and questions are welcome; please open an issue.
