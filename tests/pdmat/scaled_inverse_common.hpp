// Shared helpers for tests of unit_diagonal_scaled_pdmat over unit_diagonal_inverse_pdmat.
#pragma once

#include <doctest/doctest.h>

#include <laplace/pdmat/unit_diagonal_inverse.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace scaled_inverse_test {

namespace lp = laplace::pdmat;

template <class C>
using scaled_inverse = lp::unit_diagonal_scaled_pdmat<lp::unit_diagonal_inverse_pdmat<C>>;

template <class C>
scaled_inverse<C> make_scaled_inverse(const C& c, bool common = false) {
  return scaled_inverse<C>(lp::unit_diagonal_inverse_pdmat<C>(c), common);
}

// The diagonal of M^-1 is e^(2 s_i); params_from_matrix(M(theta)) gives theta back within `tolerance`.
template <class C>
void check_scales_and_starts(const scaled_inverse<C>& s, const std::vector<double>& theta, double tolerance) {
  static_assert(!scaled_inverse<C>::has_density && scaled_inverse<C>::scale_sign == -1.0);
  const int p = s.dim;
  const int np = lp::packed_size(p);
  std::vector<double> m(np), mi(np), w(std::max(1, s.scratch_size()));

  s.inverse(theta.data(), mi.data(), w.data());
  for (int i = 0; i < p; ++i) {
    const double si = theta[s.common_scale ? 0 : i];
    CHECK(std::fabs(mi[lp::packed_index(i, i)] / std::exp(2.0 * si) - 1.0) <= 1e-15 * 4.0);
  }

  s.matrix(theta.data(), m.data(), w.data());
  std::vector<double> recovered(s.n_params());
  s.params_from_matrix(m.data(), recovered.data());
  for (int k = 0; k < s.n_params(); ++k) CHECK(std::fabs(recovered[k] - theta[k]) <= tolerance);
}

}  // namespace scaled_inverse_test
