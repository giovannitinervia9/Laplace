// Shared helpers for the multivariate power exponential unit tests.
#pragma once

#include "structured_unit_common.hpp"

#include <laplace/distrib/mvpowerexp1.hpp>
#include <laplace/distrib/mvpowerexp2.hpp>

#include <type_traits>

namespace mv_unit_powerexp_test {

inline void draw_shapes(std::vector<mv_unit_test::Case>& cases, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> ub(0.6, 3.0);
  for (mv_unit_test::Case& c : cases) {
    const std::size_t P = c.par.size();
    const std::size_t last = P - 1;
    const double b = ub(rng);
    const double f = b / c.par.back();
    c.par.back() = b;
    for (std::size_t k = 0; k < last; ++k) {
      c.M[last * P + k] *= f;
      c.M[k * P + last] *= f;
    }
    c.M[last * P + last] *= f * f;
    for (int a = 0; a < c.A; ++a) {
      c.xi[static_cast<std::size_t>(a) * P + last] *= f;
    }
  }
}

template <class Distrib>
void check_mpmath(const char* form, const char* label, const double (&bound)[6],
                  const double (&bound_blocks)[6]) {
  mv_unit_test::run_mpmath_check<Distrib>(
      "mv_unit_powerexp.csv", "powerexp", form, label, bound, bound_blocks,
      [](int d, const std::vector<double>&) { return Distrib{mv_unit_test::log_chol(d)}; });
}

template <class Distrib, class MakeStructure>
void check_mpmath(const char* form, const char* label, const double (&bound)[6],
                  const double (&bound_blocks)[6], MakeStructure structure) {
  mv_unit_test::run_mpmath_check<Distrib>(
      "mv_unit_powerexp.csv", "powerexp", form, label, bound, bound_blocks,
      [&](int d, const std::vector<double>&) { return Distrib{structure(d)}; });
}

template <class Distrib, class MakeStructure>
void check_random(const char* label, std::initializer_list<int> dims, std::uint64_t seed,
                  const double (&bound)[6], MakeStructure structure) {
  mv_unit_test::run_random_check<Distrib>(
      label, dims, seed, bound, [&](int d) { return Distrib{structure(d)}; },
      [&](int d, int A, int n_units, std::mt19937_64& rng) {
        using S = decltype(std::declval<Distrib>().structure);
        std::vector<mv_unit_test::Case> cases;
        if constexpr (std::is_same_v<S, mv_unit_test::log_chol>) {
          cases = mv_unit_test::make_elliptical_cases(d, A, n_units, true, rng);
        } else {
          cases = structured_unit_test::make_cases(d, d + Distrib{structure(d)}.theta_size(), A, n_units, true, rng);
        }
        draw_shapes(cases, rng);
        return cases;
      });
}

}  // namespace mv_unit_powerexp_test
