// Tests of the vector-unit outer passes (detail/vector_unit_outer.hpp) on
// mvgaussian1, dirichlet, mvgaussian2, and mvstudent_t1:
//   - tau of order 3 equals tau of order 4;
//   - tau_s against central differences in x_s of sum_{pq} Hi_pq H_pq(x) over
//     the full (both triangles) observed information;
//   - T[v_a] against directional central differences of H(x) along v_a;
//   - T[v_a, v_b] against T[v_a] v_b;
//   - q_ab against directional central differences along v_b of v_a' tau(x).
// Host code: kernels are launched only through the library's host functions.

#include <doctest/doctest.h>

#include "vector_unit_checks.hpp"

#include <cstdint>

namespace {

using namespace vector_unit_test;

constexpr double bound_fd = 2e-9;
constexpr double bound_exact = 1e-14;

}  // namespace

TEST_CASE("vector_outer: mvgaussian1 order 3 and 4") {
  const auto c = make_model_mvgaussian1();
  check_outer_fd(c, 2026122251ULL, bound_fd, bound_exact);
}

TEST_CASE("vector_outer: dirichlet order 3 and 4") {
  const auto c = make_model_dirichlet();
  check_outer_fd(c, 2026122252ULL, bound_fd, bound_exact);
}

TEST_CASE("vector_outer: mvgaussian2 order 3 and 4") {
  const auto c = make_model_mvgaussian2();
  check_outer_fd(c, 2026122253ULL, bound_fd, bound_exact);
}

TEST_CASE("vector_outer: mvstudent_t1 order 3 and 4") {
  const auto c = make_model_mvstudent_t1();
  check_outer_fd(c, 2026122254ULL, bound_fd, bound_exact);
}

TEST_CASE("vector_outer: missing components, order 3 and 4") {
  check_outer_fd(with_missing(make_model_mvgaussian1()), 2026122255ULL, bound_fd, bound_exact);
  check_outer_fd(with_missing(make_model_mvgaussian2()), 2026122256ULL, bound_fd, bound_exact);
  check_outer_fd(with_missing(make_model_mvstudent_t1()), 2026122257ULL, bound_fd, bound_exact);
}
