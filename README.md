<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/laplace-logo-dark.svg">
    <img alt="Laplace" src="docs/logo/laplace-logo-light.svg" width="420">
  </picture>
</p>

Laplace fits distributional regression models: every parameter of the distribution of the response (its mean, its scale, its shape, or the probability of a zero) can have its own equation, with explanatory variables, smooth functions, random effects and penalized coefficients. It is a C++20 library with a C interface and an R package on top.

All derivatives are exact, written out in C++ order by order, without automatic differentiation and without finite differences in the fit. The hyperparameters, such as the smoothing parameters and the standard deviations of the random effects, are estimated by marginal likelihood, in which the random effects and the coefficients of the smooths are integrated out by Laplace's approximation. Every fit reports whether it converged. Laplace is in early development: names and functions may still change, and there is no release. The reference manual is at [giovannitinervia9.github.io/Laplace](https://giovannitinervia9.github.io/Laplace/).

## An example in R

This example models the weight of 50 chicks from the `ChickWeight` data set of R. It fits a gamma distribution with mean `mu` and variance `phi` times `mu` squared. The mean depends on the diet, on a smooth function of time and on the chick, and the dispersion `phi` changes smoothly with time too.

```r
library(laplace)

model <- laplace_model(
  response = weight,
  distrib = gamma1_distrib(),
  formula = list(
    mu ~ 1 + Diet + s(Time) + random(1 | Chick),
    phi ~ 1 + s(Time)
  )
)

fit <- laplace(
  model = model,
  data = ChickWeight
)

summary(object = fit)
```

```text
Laplace fit of `weight`, gamma1 distrib, 578 rows
converged: yes      outer criterion: ml()

mu, log link
                     estimate        se    wald        p    lower    upper
  (Intercept)         4.56790  0.018401  248.25  < 1e-16  4.53184  4.60397
  Diet2               0.09044  0.027940    3.24   0.0012  0.03567  0.14520
  Diet3               0.13673  0.028666    4.77  1.8e-06  0.08054  0.19291
  Diet4               0.17856  0.029442    6.06  1.3e-09  0.12085  0.23627

  s(Time)            edf 4.24
    lambda              13932     10873                      3018    64315

  random(1 | Chick)  edf 42, 50 levels
    sigma             0.06421  0.009297                   0.04835  0.08528

phi, log link
               estimate       se   wald       p   lower   upper
  (Intercept)     -3.91  0.06324  -61.8  <1e-16  -4.034  -3.786

  s(Time)      edf 5.52
    lambda        13.85     10.1                  3.316   57.83

log-likelihood, marginal: -2432.833 (df = 10)
fitted in 0.08 s
```

Here `edf` is the number of effective degrees of freedom of a term, `lambda` a smoothing parameter and `sigma` the standard deviation of the random effects. The columns give the standard error, the Wald statistic with its p-value, and the ends of the 95% interval.

## What a model can contain

- **Distributions:** 32 univariate distributions, continuous (on the real line, the positive half-line, a bounded interval or the circle) and discrete; multivariate Gaussian, Student t and power exponential, Dirichlet, multinomial and ordinal distributions; Gaussian and Student t copulas whose margins may be different continuous distributions.
- **Modified distributions:** censoring, truncation, zero inflation and other point masses, transformations of the response, finite mixtures, fixed parameters.
- **Terms of an equation:** linear terms and factors; penalized smooths (P-splines, B-splines, cyclic splines, Fourier and Legendre bases) and tensor products; random effects, nested or crossed, correlated within and between equations, with Gaussian and non-Gaussian distributions; offsets; coefficients shared between equations.
- **Penalties:** ridge, lasso, elastic net, SCAD, MCP, group lasso.
- **Nonlinear terms:** user-defined formulas, and predefined curves such as the logistic, Gompertz and Michaelis-Menten.
- **Break-points:** changes in slope and jumps, with common or subject-specific (random) positions.
- **Time series:** score-driven (GAS) models and hidden Markov models.
- **Inference and diagnostics:** standard errors, hypothesis tests, confidence intervals (Wald, likelihood ratio, score, gradient), information criteria, predictions, residuals, simulation and, in R, plots.

The library contains the most common combinations already compiled. When a model needs another one, `compile_distrib()` in R generates its code, compiles it and loads it, in a few minutes. What it compiles does not depend on the data: it then serves every model of the same form, in later sessions too.

```r
compile_distrib(
  model = model,
  data = data
)
```

Compiling needs `g++`, which on Windows comes with Rtools45. The combinations that are not supported are refused before the fit, with an explanation.

## Status

| Part | What it is | State |
|---|---|---|
| C++ library | Special functions, distributions, optimizers, the fitting engine and the model interface | working, API not stable |
| C interface | One header, `laplace/c/laplace.h`, and a shared library; how other languages use Laplace | working, built and tested on Windows with GCC |
| R package | `R-package/` | in development, not on CRAN; ready for Windows, from source elsewhere |
| GPU | The kernels and the engine run on NVIDIA GPUs through CUDA from C++; the R package uses the CPU only | partial |
| Python package | The same models from Python, through the C interface | planned |
| Bayesian fits | Hamiltonian Monte Carlo on the same derivatives | planned |

Functions are checked against [mpmath](https://mpmath.org) references at 200 bits or more, and derivatives are also checked against finite differences; measurements and choices are in [docs/numerics.md](docs/numerics.md).

## Installing the R package

On Windows, with R 4.6, these two lines install the package with the compiled library inside, and the packages that it needs from CRAN:

```r
options(timeout = 600)
install.packages("laplace", repos = c("https://giovannitinervia9.github.io/Laplace/r", "https://cloud.r-project.org"))
```

The file is about 160 MB, and the first line gives R ten minutes to download it: by default R stops after one. Nothing has to be compiled. Only `compile_distrib()`, for the distributions that the library does not contain, needs [Rtools45](https://cran.r-project.org/bin/windows/Rtools/). The same file is among the [releases](https://github.com/giovannitinervia9/Laplace/releases), with the licences of the software that it contains.

To install from source instead, use R 4.6, Rtools45 and the libraries listed under [Building](#building):

```sh
cmake --preset cpu -DLAPLACE_BUILD_SHARED=ON -DLAPLACE_BUILD_TESTS=OFF -DLAPLACE_BUILD_BENCHMARKS=OFF
cmake --build --preset cpu --target laplace_c laplace_law_kit
mkdir -p R-package/inst/library
cp -r build/cpu/laplace_cpu.dll build/cpu/law_kit R-package/inst/library/
R CMD INSTALL R-package
```

The first command also takes the paths of the libraries, as below. The package then holds the compiled library, and `library(laplace)` is all that a session needs. It imports `ggplot2`, `jsonlite`, `patchwork` and `S7` from CRAN. Formulas written by the user in `nl()` need SymEngine at the first step.

## Building

Requirements: a C++20 compiler (tested with GCC 14.2 for CPU and MSVC 14.44 + CUDA 13.1 for GPU), CMake 3.25 or later, [Kokkos](https://github.com/kokkos/kokkos) 5 (Serial and/or OpenMP for CPU, CUDA for GPU), [Boost](https://www.boost.org) 1.90 or later (headers only, Boost.Math), and [Eigen](https://eigen.tuxfamily.org) 3.4 or later (headers only, required for `Laplace::dense`). Optional: LAPACK/BLAS (used by the sparse factorization when found; own kernels otherwise), [SymEngine](https://github.com/symengine/symengine) 0.15 (`-DLAPLACE_SYMENGINE_ROOT=/path/to/symengine/install`, only for formulas given as text), Python 3 with mpmath and SymPy (to regenerate reference data), and Doxygen (to build the reference manual).

```sh
cmake --preset cpu -DKokkos_ROOT=/path/to/kokkos/install -DBoost_ROOT=/path/to/boost -DEigen3_DIR=/path/to/eigen/share/eigen3/cmake
cmake --build --preset cpu
ctest --preset cpu
```

The option `-DLAPLACE_BUILD_SHARED=ON` adds the shared library of the C interface (target `laplace_c`): `laplace_cpu.dll` on Windows, `liblaplace_cpu.so` on Linux.

Instead of `Boost_ROOT` and `Eigen3_DIR`, `-DLAPLACE_BOOST_INCLUDE` and `-DLAPLACE_EIGEN_INCLUDE` pass header directories directly. Other presets are `cpu-debug` (without optimization) and `cuda` (`CMAKE_CUDA_ARCHITECTURES` defaults to `native`; `-DLAPLACE_CUDA_FMAD=OFF` stops FMA contraction). `LAPLACE_BUILD_TESTS` and `LAPLACE_BUILD_BENCHMARKS` are on by default when Laplace is the top-level project. Compiling the distributions into the fit takes long, and `LAPLACE_LAW_UNITS` chooses which ones are compiled (default: a selection). Build the manual with `doxygen docs/manual/Doxyfile` into `build-docs/html`, and check it with `python -I tools/docs/check_manual.py`.

## Using it from C++

This example fits a Gaussian regression model using `Laplace::fit`.

```cpp
#include <Kokkos_Core.hpp>
#include <laplace/model/fit.hpp>
#include <cstdio>
#include <vector>

namespace lm = laplace::model;

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  lm::data_table data;
  data.add_column("y", std::vector<double>{1.1, 1.9, 3.2, 3.8, 5.3, 5.9, 7.2, 7.8});
  data.add_column("x", std::vector<double>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});

  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");

  const lm::fitted_model f = lm::fit(m, data);
  const lm::result_table& t = f.coefficient_table();
  for (std::size_t i = 0; i < t.row_count(); ++i)
    std::printf("%s | %s | %.4f | %.4f\n", t.text("equation")[i].c_str(), t.text("label")[i].c_str(),
                t.numbers("estimate")[i], t.numbers("standard_error")[i]);
}
```

In CMake (`add_subdirectory(Laplace)` or `FetchContent`), link `Laplace::fit` with `Laplace::catalogue` and `Laplace::compiled_laws` for the models, `Laplace::laplace` alone (headers only) for the functions callable in Kokkos kernels, `Laplace::engine` for a model built with `engine::build_row_model()`, and `Laplace::dense` for the dense linear algebra and the optimizers. Per-observation functions are marked `LAPLACE_HD` and can be called inside Kokkos kernels, on CPU and GPU. For calling Laplace from C or other languages, see the [C interface](https://giovannitinervia9.github.io/Laplace/group__c__interface.html) page.

## Repository layout

```text
include/laplace/       math/ special functions; bijector/ maps and links; distrib/ distributions;
                       pdmat/ covariance structures; basis/ bases of the smooths; penalty/ penalties;
                       optimizers/; dense/, sparse/ linear algebra; formula/ formulas given as text;
                       engine/ fitting engine; model/ models described by name, fits and what follows a fit;
                       c/ the C interface
src/                   the compiled parts of the library
R-package/             the R package
tests/                 the test suite, with the mpmath references in tests/data/reference/
benchmarks/            measurements of accuracy and speed
tools/                 the scripts that write the references
docs/                  the numerics notes and the reference manual
```

## License

Laplace is released under the [MIT License](LICENSE). doctest is MIT-licensed; Kokkos (BSD-3-Clause), Boost (Boost Software License), Eigen (MPL-2.0, compiled with `EIGEN_MPL2_ONLY`) and, optionally, SymEngine (MIT) are external dependencies.
