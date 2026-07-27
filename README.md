# Diffusion Sensitivity Reproduction

This is a small, dependency free reproduction project inspired by Christopher Scarvelis and Justin Solomon, *Sensitivity Analysis for Diffusion Models*.

The goal is not to reproduce the full paper. The goal is to build a clean first project that tests the main idea in a controlled setting:

> Can a first order sensitivity estimate predict how a diffusion score changes when a training sample is removed, downweighted, or perturbed?

## What This Repo Does

The project uses the closed form score of a Gaussian smoothed empirical data distribution. For training data points \(x_i\), weights \(w_i\), noise level \(\sigma\), and query \(y\), the noised density is

\[
p_\sigma(y) = \sum_i w_i \mathcal{N}(y; x_i, \sigma^2 I)
\]

and the optimal denoising score is

\[
s_\sigma(y) = \nabla_y \log p_\sigma(y)
             = \sum_i r_i(y) \frac{x_i - y}{\sigma^2},
\]

where \(r_i(y)\) is the Gaussian responsibility of training point \(i\).

For a small weight change to point \(k\), the first order score sensitivity is

\[
\frac{\partial s_\sigma(y)}{\partial w_k}
= \frac{K_k(y)}{\sum_j w_j K_j(y)}
  \left(\frac{x_k - y}{\sigma^2} - s_\sigma(y)\right).
\]

The experiments compare this predicted score change with the actual score change after modifying the dataset.

## Experiments

1. **Toy 2D experiment**
   A small 2D mixture dataset is generated. One point is downweighted or removed. The script compares predicted and actual score changes on a grid and along denoising paths.

2. **Image like experiment**
   A tiny synthetic 8 by 8 image dataset is generated with bars, crosses, diagonals, and simple shapes. One image is downweighted. The script compares predicted and actual score changes on noisy image queries.

The project writes JSON metrics and SVG figures to `outputs/`.

## Run

```bash
python3 src/run_experiments.py
```

No external packages are required.

## Outputs

After running the script, expected files include:

```text
outputs/metrics.json
outputs/toy_score_change.svg
outputs/toy_paths.svg
outputs/image_sensitivity.svg
```

## Why This Is Useful for the PhD Application

This is a deliberately small project. It shows a concrete entry point into diffusion sensitivity analysis:

1. implement a closed form score,
2. compute an analytic first order sensitivity,
3. compare the prediction with actual model changes after data interventions,
4. visualize the result in both toy and image like settings.

The next natural step is to replace the closed form score with a neural score model and test whether the same prediction tracks retraining or fine tuning behavior.

## Reference

Christopher Scarvelis and Justin Solomon. *Sensitivity Analysis for Diffusion Models*. Under review, 2025.
