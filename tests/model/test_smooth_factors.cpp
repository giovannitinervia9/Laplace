// The factors of the matrices of the smooths, R'R = S, for every basis, penalty and constraint, and those of a matrix of the
// data with the line of the plan about a direction that has almost no penalty.
#include "penalty_common.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace penalty_test;
using lm::smooth_basis;

namespace {

// 24 rows, two columns that cover their range and a factor of two levels
lm::data_table long_table() {
  numbers y, x, z;
  std::vector<std::int32_t> half;
  for (int i = 0; i < 24; ++i) {
    y.push_back(std::sin(1.0 + i)), x.push_back(i / 23.0), z.push_back(0.5 + 0.5 * std::cos(2.3 * i));
    half.push_back(i % 2);
  }
  lm::data_table t;
  t.add_column("y", std::move(y)), t.add_column("x", std::move(x)), t.add_column("z", std::move(z));
  t.add_factor("half", std::move(half), {"a", "b"});
  return t;
}

lm::lowered_penalties penalties_with(lm::term_sum smooth) {
  return penalties_of(gaussian(lm::intercept_term() + std::move(smooth)), long_table());
}

// the largest |R'R - S| over the largest entry of S, in units of 2^-52
double worst_entry(const lm::block_matrix& m) {
  const auto p = static_cast<std::size_t>(m.size);
  double top = 0.0, worst = 0.0;
  for (const double v : m.entries) top = std::fmax(top, std::fabs(v));
  for (std::size_t i = 0; i < p; ++i)
    for (std::size_t j = 0; j < p; ++j) {
      double s = 0.0;
      for (std::size_t k = 0; k < m.factor.size(); k += p) s += m.factor[k + i] * m.factor[k + j];
      worst = std::fmax(worst, std::fabs(s - m.entries[i * p + j]));
    }
  return worst / top / std::ldexp(1.0, -52);
}

void check_factors(const std::string& what, lm::term_sum smooth, std::size_t matrices = 1) {
  CAPTURE(what);
  const auto p = penalties_with(std::move(smooth));
  REQUIRE(!p.blocks.empty());
  for (const lm::penalized_block& b : p.blocks) {
    REQUIRE(b.matrices.size() == matrices);
    for (const lm::block_matrix& m : b.matrices) {
      REQUIRE(!m.factor.empty());
      REQUIRE(m.factor.size() % static_cast<std::size_t>(m.size) == 0);
      const double worst = worst_entry(m);
      if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) std::printf("factor, %-44s %.3g\n", what.c_str(), worst);
      CHECK(worst <= 100.0);
    }
  }
  CHECK(lm::make_lowered_penalty_terms(p, 0).size() >= 1);  // which compares each factor with its matrix
}

}  // namespace

TEST_CASE("smooth factors: one variable") {
  using lm::smooth_term;
  check_factors("B-spline, order 2", smooth_term("x", {.dimension = 10}));
  check_factors("B-spline, order 1", smooth_term("x", {.dimension = 10, .penalty = lm::derivative_penalty(1)}));
  check_factors("B-spline, order 3", smooth_term("x", {.dimension = 10, .penalty = lm::derivative_penalty(3)}));
  check_factors("B-spline, wider range", smooth_term("x", {.dimension = 8, .range = lm::value_range{-1.0, 3.0}}));
  check_factors("B-spline, differences", smooth_term("x", {.dimension = 10, .penalty = lm::difference_penalty(2)}));
  check_factors("B-spline, oscillator", smooth_term("x", {.dimension = 10, .penalty = lm::oscillator_penalty(1.0)}));
  check_factors("cyclic, order 2", smooth_term("x", {.basis = smooth_basis::cyclic, .dimension = 8, .period = 1.25}));
  check_factors("cyclic, differences",
                smooth_term("x", {.basis = smooth_basis::cyclic, .dimension = 8, .penalty = lm::difference_penalty(1), .period = 1.25}));
  check_factors("Fourier, order 2", smooth_term("x", {.basis = smooth_basis::fourier, .dimension = 7, .period = 1.25}));
  check_factors("Legendre, order 2", smooth_term("x", {.basis = smooth_basis::legendre, .dimension = 7}));
  check_factors("one curve per level", smooth_term("x", {.dimension = 6, .by = "half"}));
}

TEST_CASE("smooth factors: surfaces") {
  const auto surface = [](lm::smooth_margin a, lm::smooth_margin b, bool common = false) {
    return lm::tensor_smooth_term({"x", "z"}, {.margins = {std::move(a), std::move(b)}, .common_to_margins = common});
  };
  check_factors("two B-splines", surface({.dimension = 5}, {.dimension = 6}), 2);
  check_factors("two B-splines, one weight", surface({.dimension = 5}, {.dimension = 6}, true), 1);
  check_factors("differences and an integral", surface({.dimension = 5, .penalty = lm::difference_penalty(2)}, {.dimension = 6}), 2);
  check_factors("a cyclic and a Legendre basis",
                surface({.basis = smooth_basis::cyclic, .dimension = 6, .period = 1.25}, {.basis = smooth_basis::legendre, .dimension = 5}), 2);
}

// A curve without a penalty has R b = 0 up to rounding, so that no weight brings the rounding of S back.
TEST_CASE("smooth factors: a straight line has no penalty") {
  const auto p = penalties_with(lm::smooth_term("x", {.dimension = 10, .penalty = lm::difference_penalty(2)}));
  const lm::block_matrix& m = p.blocks.at(0).matrices.at(0);
  REQUIRE(m.size == 9);  // the last coefficient is left out: the line that ends in zero there
  double worst = 0.0;
  for (std::size_t k = 0; k < m.factor.size(); k += 9) {
    double s = 0.0;
    for (std::size_t j = 0; j < 9; ++j) s += m.factor[k + j] * (static_cast<double>(j) - 9.0);
    worst = std::fmax(worst, std::fabs(s));
  }
  CHECK(worst == 0.0);  // whole numbers
}

TEST_CASE("smooth factors: a matrix of the data, and a direction with almost no penalty") {
  const numbers S{1, 0, 0, 2}, N{1, 1, 1, 1 + 1e-12};  // the table reads them
  lm::data_table t = small_table();
  t.add_auxiliary_matrix("S", lm::dense_matrix(S, 2, 2, lm::matrix_order::row_major));
  t.add_auxiliary_matrix("N", lm::dense_matrix(N, 2, 2, lm::matrix_order::row_major));
  const auto model = [](const std::string& matrix) {
    return gaussian(lm::intercept_term() + lm::penalized_term({"x", "z"}, lm::quadratic_law(matrix)));
  };
  const auto plain = penalties_of(model("S"), t);
  CHECK(plain.blocks.at(0).matrices.at(0).factor.size() == 4);
  for (const lm::lowering_decision& d : plain.decisions) CHECK(d.text.find("almost without a penalty") == std::string::npos);
  const auto near = penalties_of(model("N"), t);
  CHECK(near.blocks.at(0).matrices.at(0).factor.size() == 4);
  CHECK(std::ranges::any_of(near.decisions, [](const lm::lowering_decision& d) {
    return d.text == "The matrix `N` leaves 1 direction almost without a penalty, at most 1e-10 of its largest entry but above the "
                     "rounding. The penalty keeps it: where no penalty is meant, the matrix must be zero up to rounding.";
  }));
}
