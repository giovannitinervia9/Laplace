// y_free_terms(): the part of the log-density of truncated_distrib and atom_mixture_distrib that does not
// depend on y, computed once.
//   * the overloads given the terms (log_value(y, terms), log_value_dk<K>(y, terms), terms of order four)
//     against the members without them, K = 0..4, on an atom, off it, at and outside the window's ends,
//     over discrete and continuous parents, adjusted and inflated atoms;
//   * the generic expected information, which builds the terms once per call for a law that declares
//     them, against the same sum taken with the members without the terms
//     (detail_generic::expected_info_sum), orders 0..2 in both forms.
// Errors in eps of the largest component of the reference. Both comparisons are exact (zero) on gcc and on
// the CUDA build, measured: the members without the terms build them with the same calls and forward to
// the overloads, and the expected information reads the same values at every point.
#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/gaussian2.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/truncated.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>

#include <doctest/doctest.h>

#include "y_free_terms_common.hpp"

using namespace y_free_terms_test;

TEST_CASE("y_free_terms: the overloads given the terms against the members without them") {
  const ld::poisson_distrib po{2.0};
  const ld::negbin2_distrib nb{2.0, 1.0};
  const ld::gaussian2_distrib ga{0.5, 1.5};
  const double yd[n_y] = {0.0, 1.0, 2.0, 3.0, 9.0};
  const double yc[n_y] = {-1.0, 0.0, 0.5, 3.0, 4.0};
  const double b_exact[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
  check_overloads(tpo{.parent = po, .lower = 1.0, .upper = ld::distrib_infinity}, yd, b_exact, "truncated poisson");
  check_overloads(tnb{.parent = nb, .lower = 2.0, .upper = 8.0}, yd, b_exact, "truncated negbin2");
  check_overloads(tga{.parent = ga, .lower = 0.0, .upper = 3.0}, yc, b_exact, "truncated gaussian2");
  check_overloads(apo{.parent = po, .atom_alr = {0.3}, .point = {0.0}}, yd, b_exact, "adjusted poisson");
  check_overloads(inb{.parent = nb, .atom_alr = {-0.4}, .point = {0.0}}, yd, b_exact, "inflated negbin2");
  check_overloads(mpo{.parent = po, .atom_alr = {0.3, -1.0}, .point = {0.0, 2.0}}, yd, b_exact,
                  "poisson, adjusted at 0 and inflated at 2");
  check_overloads(aga{.parent = ga, .atom_alr = {0.3}, .point = {0.0}}, yc, b_exact, "adjusted gaussian2");
}

TEST_CASE("y_free_terms: the expected information with the terms once against the sum without them") {
  const ld::poisson_distrib po{2.0};
  const ld::gaussian2_distrib ga{0.5, 1.5};
  check_info(tpo{.parent = po, .lower = 1.0, .upper = ld::distrib_infinity}, 0.0, "truncated poisson");
  check_info(tga{.parent = ga, .lower = 0.0, .upper = 3.0}, 0.0, "truncated gaussian2");
  check_info(apo{.parent = po, .atom_alr = {0.3}, .point = {0.0}}, 0.0, "adjusted poisson");
  check_info(mpo{.parent = po, .atom_alr = {0.3, -1.0}, .point = {0.0, 2.0}}, 0.0,
             "poisson, adjusted at 0 and inflated at 2");
}
