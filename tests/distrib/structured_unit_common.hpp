// Unit kernels of the elliptical laws over matrix structures other than the log-Cholesky one:
// checks against mpmath and against the block kernel, shared by four test units.
#pragma once

#include "mv_unit_common.hpp"

#include <laplace/bijector/matrix_log.hpp>
#include <laplace/bijector/partial_corr.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/compound_symmetry.hpp>
#include <laplace/pdmat/diagonal.hpp>
#include <laplace/pdmat/factor_analytic.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>

namespace structured_unit_test {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
using mv_unit_test::Case;

using matrix_log = lp::unstructured_pdmat<laplace::bijector::matrix_log_bijector>;
using corr = lp::unstructured_pdmat<laplace::bijector::partial_corr_bijector>;
template <class R>
using scaled = lp::unit_diagonal_scaled_pdmat<R>;

inline std::vector<Case> make_cases(int d, int P, int A, int n_units, bool has_shape, std::mt19937_64& rng) {
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_real_distribution<double> ud(2.0, 12.0);
  std::vector<Case> cases(static_cast<std::size_t>(n_units));
  for (Case& c : cases) {
    c.d = d;
    c.A = A;
    for (int k = 0; k < d; ++k) c.y.push_back(nd(rng));
    for (int k = 0; k < P; ++k) c.par.push_back((k < d ? 1.0 : 0.3) * nd(rng));
    std::vector<double> scale(static_cast<std::size_t>(P), 1.0);
    if (has_shape) scale.back() = c.par.back() = ud(rng);
    c.M.assign(static_cast<std::size_t>(P) * P, 0.0);
    for (int p = 0; p < P; ++p) {
      for (int q = p; q < P; ++q) {
        c.M[static_cast<std::size_t>(p) * P + q] = c.M[static_cast<std::size_t>(q) * P + p] =
            scale[p] * scale[q] * nd(rng);
      }
    }
    for (int k = 0; k < A * P; ++k) c.xi.push_back(nd(rng) * scale[k % P]);
  }
  return cases;
}

template <class Law, class MakeStructure>
void check_mpmath(const char* law, const char* form, const char* label, const double (&bound)[6],
                  const double (&bound_blocks)[6], MakeStructure structure) {
  mv_unit_test::run_mpmath_check<Law>("structured_unit.csv", law, form, label, bound, bound_blocks,
                                      [&](int d, const std::vector<double>&) { return Law{structure(d)}; });
}

template <class Law, class MakeStructure>
void check_blocks(const char* label, std::initializer_list<int> dims, bool has_shape, std::uint64_t seed,
                  const double (&bound)[6], MakeStructure structure) {
  mv_unit_test::run_random_check<Law>(
      label, dims, seed, bound, [&](int d) { return Law{structure(d)}; },
      [&](int d, int A, int n_units, std::mt19937_64& rng) {
        return make_cases(d, d + Law{structure(d)}.theta_size(), A, n_units, has_shape, rng);
      });
}

}  // namespace structured_unit_test
