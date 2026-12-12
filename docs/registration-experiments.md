# Registration experiments: simulated views and a rational warp

Two separate questions: can we find enough correspondences under extreme tilt,
and can we model both perspective and smooth deformation? The second has only
been tested on synthetic points and two page photographs. Don't change the default pipeline on this evidence.

## Simulated template views

The strongest result was keeping BRISK + TEBLID and changing what it sees.
On 40 Oxford pairs, simulated views recovered three failures without losing a
previous success. Matching alone went from 63 to 307 ms (median), excluding
view generation, detection and fitting. These are local timings, not targets.

| Pair | Correct matches, original → augmented | Mean error in px, original → augmented |
|---|---:|---:|
| graf 1→5 | 12 → 122 | 35.46 → 1.50 |
| graf 1→6 | 0 → 35 | invalid → 0.91 |
| wall 1→6 | 2 → 69 | invalid → 2.90 |
| boat 1→6 | 47 → 52 | 8.56 → 8.36 |

### Reproduce

- Baseline: `f56aad2`, OpenCV 5.0.0 (`cv2.setNumThreads(1)`), NumPy 2.5.4.
  Use the Oxford VGG *Affine Covariant Features* image sequences with homographies,
  not the cropped patches. In `bark`, `bikes`, `boat`, `graf`, `leuven`, `trees`,
  `ubc`, `wall`, read grayscale `img1` as template and `img2` through `img6` as
  images. `H1toNp` maps template pixels to image N. No data or runner is vendored.
- Keep the original template plus four views. Rotate by 0°, 45°, 90°, 135°
  into the full rotated bounding box (`warpAffine`, replicated borders), round
  width up to even, then halve width with `INTER_AREA`. This borrows the tilt
  idea from Yu & Morel's *ASIFT* (IPOL, 2011), not its full search or descriptor.
- Run `detect_features` separately per view. Undo normalization using the view's
  longest side. Undo horizontal resizing with `x = 2*(x + 0.5) - 0.5`, then undo
  rotation **including** the bounding-box translation. Drop points outside the
  original template, normalize by its longest side, and concatenate points and
  corresponding descriptors. No deduplication or global cap (up to 5 × 2,000).
- Detect the image once. Use `match_features(image, template)` and the default
  `PerspectiveTransform.fit` with template points first. Compare `transform_points`
  against the reference on a 25 × 25 template grid from zero to 0.999 times each
  dimension. Keep only points mapped inside the image by the **reference**.
  Convert errors to pixels at a 1,200-pixel image long side. Success: mean
  Euclidean error < 3 px; invalid fits fail. Count correct matches using the same
  3 px cutoff per correspondence, independently of the estimated warp.

### Controls and next step

| Features | Successes / 40 | Median grid error (px) |
|---|---:|---:|
| BRISK + TEBLID | 36 | 0.99 |
| Same, with simulated views | 39 | 0.93 |
| AKAZE | 36 | 1.00 |
| SIFT + RootSIFT | 35 | 1.13 |
| ORB | 34 | 1.13 |
| ORB + TEBLID | 34 | 1.02 |

Binary alternatives used `_detect_features` and unchanged bit margins (ORB cap
2,000; TEBLID scale 1 for ORB). RootSIFT used precise upscale, 2,000 SIFT features,
resize without extra blur, L1 normalization then square root, mutual L2 neighbors,
ratio < 0.8 and weights `(1 - ratio)²`. This compares pipelines, not descriptors
in isolation. On baseline matches, `USAC_MAGSAC` got 35/40 (3 px threshold at
1,200, 4,000 iterations, confidence 0.999). No reason here to replace the fitter.

**Next:** compare equal *total* descriptor budgets, then test on held-out HPatches
sequences in both directions. The three recoveries were on the same data used to
explore the idea. Check duplicate physical points competing as runner-ups. A retry
only on infinite loss would miss `graf` 1→5 (finite loss 0.877). Measure latency
with and without template reuse before considering a public option.

## One warp instead of perspective followed by Bernstein?

Try a restricted rational Bézier map. For normalized template point `(x,y)`,
let `B` be our tensor-product Bernstein row, `C` a two-column coefficient matrix:

    F(x,y) = (B(x,y) @ C) / (1 + p*x + q*y)

`p=q=0` gives ordinary Bernstein. Affine numerators give a homography normalized
at the origin. Degree 2 uses 20 parameters (18 + 2), versus 26 for a fully free
biquadratic rational patch after fixing scale. This contains both **individual**
models, not every composition: substituting `H` into a biquadratic can require
the fourth power of its denominator. See Barsky, *Parametric Bernstein/Bézier
Curves and Tensor Product Surfaces* (1990), for the general rational form.

For target `t`, cross-multiplying gives linear equations `B @ C - t*(p*x+q*y) = t`.
Useful for initialization, not a geometric objective: it weights squared image
errors by depth squared. Worse, any affine output times any affine denominator
still fits in a biquadratic numerator. The denominator is then unidentifiable.
With 50 uniform points (`default_rng(0)`, float64), the 100 × 20 system for
identity had rank 18. `np.linalg.lstsq` returned `p=q≈-0.569`, giving zero depth
inside the unit square despite exact correspondences.

### Joint fit prototype

Use `RationalBernsteinTransform(degrees=2)` or `-m rational_bernstein -d 2`.
RANSAC solves the cross-multiplied system in float64 with a conditioning ridge
centered on identity, not zero. Scoring rejects nonpositive depth anywhere on
`[0,1]²` (conservative for non-square images); the final fold test is sampled.
`reg` penalizes departures from an affine numerator and the two depth slopes.
IRLS takes one Gauss–Newton step per iteration on geometric residuals, keeping
only improvements. No separate homography fit or second image resampling.

Exploratory comparison: 120 uniform points, Gaussian noise σ=0.001 per axis,
30 random outliers, uniform weights. Median of 10 seeds (0–9), each scored by
mean Euclidean error on a held-out 25 × 25 unit grid at 1,200 px. B2 = ordinary
quadratic Bernstein; H→B2 fits B2 on projected source points. R2 direct repeats
the algebraic solve during IRLS; R2 uses geometric refinement.

| Truth | H | B2 | H→B2 | R2 direct | R2 |
|---|---:|---:|---:|---:|---:|
| Identity | 0.34 | 0.51 | 0.51 | 1.69 | 0.51 |
| Perspective | 0.35 | 3.86 | 0.51 | 0.72 | 0.54 |
| Polynomial | 34.53 | 0.51 | 0.92 | 0.69 | 0.54 |
| Rational | 33.44 | 4.75 | 2.77 | 0.65 | 0.54 |
| Composition | 25.37 | 5.15 | 0.72 | 1.28 | 1.20 |

Rational truth: `(X + (0.1,0.05) + 0.2*(y²,x²)) / (1 + 0.45x - 0.25y)`.
Drop bending for H, or set depth to 1 for polynomial. Composition adds
`0.16*(v²,u²)` to `(u,v)=H(X)`. Each model has an advantage on its own family.
On page1/page2, R2 Dice was 0.442/0.449 vs B2 0.441/0.451. No clear win.

### Legendre comparison

Use `RationalLegendreTransform(degrees=2)` or `-m rational_legendre -d 2`
for the same solver with an orthonormal shifted Legendre numerator. The bending
penalty skips the constant and first-order terms. Identity remains rank deficient.
Median condition number of the quadratic rational design improved from 471 to
322 on 100 noiseless uniform point sets. R2 errors changed by <0.002 px across
these five medians. Coefficient penalties differ by basis: the same `reg` does
not impose the same penalty on a given warp. Legendre coefficients are not
Bernstein control points; do not exchange `matrix_` between the two models.
