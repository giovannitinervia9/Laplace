// lower_plain_model(), smooths: the function left out or the constraint, the rows, the penalties and the defaults, against
// the bases used directly.
#include <doctest/doctest.h>

#include "lower_common.hpp"

#include <laplace/basis/bspline.hpp>
#include <laplace/basis/cyclic_bspline.hpp>
#include <laplace/basis/fourier.hpp>
#include <laplace/basis/legendre.hpp>
#include <laplace/basis/operator.hpp>

#include <algorithm>
#include <cmath>

using namespace lower_test;
namespace lb = laplace::basis;
using lm::smooth_basis;

namespace {

const numbers x{1, 2, 3, 4, 5, 6}, z{0.5, -1.0, 2.0, 0.0, 1.0, -0.5};  // of small_table()

// the rows of a basis as a full matrix, row-major
template <class B>
numbers dense_rows(const B& basis, const numbers& at) {
  const int K = basis.dimension();
  numbers all(at.size() * K, 0.0), row(basis.row_width());
  for (std::size_t i = 0; i < at.size(); ++i) {
    const int first = basis.row(at[i], row.data());
    for (int j = 0; j < basis.row_width(); ++j) all[i * K + (first + j) % K] += row[j];
  }
  return all;
}

// a design block as a full matrix of `columns` columns from the coordinate `first`
numbers dense_rows(const le::design_entries& d, int first, int columns) {
  const std::size_t n = d.value.size() / d.width;
  numbers all(n * columns, 0.0);
  for (const int c : d.coefficient) REQUIRE(c < first + columns);
  for (std::size_t i = 0; i < n; ++i)
    for (int e = 0; e < d.width; ++e)
      if (d.coefficient[i * d.width + e] >= 0) all[i * columns + d.coefficient[i * d.width + e] - first] += d.value[i * d.width + e];
  return all;
}

numbers product(const numbers& a, const numbers& b, int inner) {  // row-major times column-major, row-major
  const std::size_t n = a.size() / inner, q = b.size() / inner;
  numbers c(n * q, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < q; ++j)
      for (int k = 0; k < inner; ++k) c[i * q + j] += a[i * inner + k] * b[j * inner + k];
  return c;
}

double largest_difference(const numbers& a, const numbers& b) {
  REQUIRE(a.size() == b.size());
  double d = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
  return d;
}
double largest(const numbers& a) { return largest_difference(a, numbers(a.size(), 0.0)); }

// T has orthonormal columns, the curves sum to zero over the rows, and rows and penalty are those of the basis times T
void check_transform(const lm::lowered_model& m, const numbers& all, const std::vector<numbers>& penalty) {
  const lm::lowered_smooth& s = m.smooths.at(0);
  const int K = s.columns + 1;
  REQUIRE(s.transform.size() == static_cast<std::size_t>(K) * s.columns);
  CHECK(s.dropped_column == -1);
  numbers identity(s.columns * s.columns, 0.0);
  for (int c = 0; c < s.columns; ++c) identity[c * (s.columns + 1)] = 1.0;
  CHECK(largest_difference(product(s.transform, s.transform, K), identity) < 1e-14);
  const numbers rows = dense_rows(m.spec.design.at(1), s.first, s.columns);
  CHECK(largest_difference(rows, product(all, s.transform, K)) < 1e-14);
  for (int c = 0; c < s.columns; ++c) {
    double sum = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) sum += rows[i * s.columns + c];
    CHECK(std::fabs(sum) < 1e-14 * K);
  }
  REQUIRE(s.penalty.size() == penalty.size());
  for (std::size_t p = 0; p < penalty.size(); ++p) {
    const numbers half = product(penalty[p], s.transform, K);  // S T, row-major; S is symmetric
    numbers column_major(half.size());
    for (int k = 0; k < K; ++k)
      for (int c = 0; c < s.columns; ++c) column_major[c * K + k] = half[k * s.columns + c];
    CHECK(largest_difference(s.penalty[p], product(s.transform, column_major, K)) <= 1e-13 * largest(penalty[p]));
  }
}

template <class B>
numbers penalty_of(const B& basis, const lb::differential_operator& op) {
  numbers s(basis.dimension() * basis.dimension());
  lb::operator_penalty_matrix(basis, op, s.data());
  return s;
}

lm::model_description with_smooth(lm::smooth_options o) { return gaussian(lm::intercept_term() + lm::smooth_term("x", o)); }

}  // namespace

TEST_CASE("lowering: the defaults of a smooth") {
  const auto m = lowered(with_smooth({}));
  const lm::lowered_margin usual{"x", smooth_basis::bspline, 10, 3, 1.0, 6.0, lm::derivative_penalty(2)};
  CHECK(m.smooths.at(0).margins == std::vector<lm::lowered_margin>{usual});
  CHECK(decided(m, "mu", "smooth(x)", "The basis of `x` is B-spline with 10 functions of degree 3 from 1 to 6; its penalty "
                                      "is on the derivative of order 2."));
  CHECK(decided(m, "mu", "smooth(x)",
                "Basis function 10 is left out, because the constant is in the equation or belongs to another term."));
  const auto margin = [](lm::smooth_options o) { return lowered(with_smooth(o)).smooths.at(0).margins.at(0); };
  // what is said moves what is not
  CHECK(margin({.dimension = 3}) == lm::lowered_margin{"x", smooth_basis::bspline, 3, 2, 1.0, 6.0, lm::derivative_penalty(2)});
  CHECK(margin({.dimension = 2}) == lm::lowered_margin{"x", smooth_basis::bspline, 2, 1, 1.0, 6.0, lm::derivative_penalty(1)});
  CHECK(margin({.degree = 1}).penalty == lm::derivative_penalty(1));
  CHECK(margin({.penalty = lm::derivative_penalty(4)}).degree == 4);
  CHECK(margin({.basis = smooth_basis::fourier, .period = 12.0}).dimension == 11);
  CHECK(margin({.basis = smooth_basis::legendre}).degree == 9);
  // a period starts at the smallest value unless its origin is given; that of the penalty is another matter
  CHECK(margin({.basis = smooth_basis::cyclic, .period = 12.0}).upper == 13.0);
  CHECK(margin({.basis = smooth_basis::cyclic, .penalty = lm::harmonic_penalty(6.0), .period = 12.0}).upper == 13.0);
  const auto from_zero = margin({.basis = smooth_basis::fourier, .period = 12.0, .origin = 0.0});
  CHECK(from_zero.lower == 0.0);
  CHECK(from_zero.upper == 12.0);
  CHECK(margin({.basis = smooth_basis::bspline, .penalty = lm::harmonic_penalty(12.0)}).upper == 6.0);
}

TEST_CASE("lowering: a periodic spline loses its last function") {
  const auto m = lowered(with_smooth({.basis = smooth_basis::cyclic, .dimension = 5, .period = 4.0, .origin = 0.5}));
  const auto owner = lb::cyclic_bspline_basis_owner::uniform(0.5, 4.0, 5, 3);  // the rows 5 and 6 are in the second period
  const lm::lowered_smooth& s = m.smooths.at(0);
  CHECK(s.dropped_column == 4);
  CHECK(s.columns == 4);
  const numbers all = dense_rows(owner.host(), x), rows = dense_rows(m.spec.design.at(1), 1, 4);
  const numbers S = penalty_of(owner.host(), lb::derivative_operator(2));
  for (int i = 0; i < 6; ++i)
    for (int c = 0; c < 4; ++c) CHECK(rows[i * 4 + c] == all[i * 5 + c]);
  for (int i = 0; i < 4; ++i)
    for (int c = 0; c < 4; ++c) CHECK(s.penalty[0][i + 4 * c] == S[i + 5 * c]);
}

TEST_CASE("lowering: the constraint of the other bases") {
  const auto fourier = lb::make_fourier_basis(1.0, 5.0, 2);
  check_transform(lowered(with_smooth({.basis = smooth_basis::fourier, .dimension = 5, .period = 5.0})), dense_rows(fourier, x),
                  {penalty_of(fourier, lb::derivative_operator(2))});
  const auto legendre = lb::make_legendre_basis(1.0, 6.0, 4);
  check_transform(lowered(with_smooth({.basis = smooth_basis::legendre, .dimension = 5, .penalty = lm::derivative_penalty(1)})),
                  dense_rows(legendre, x), {penalty_of(legendre, lb::derivative_operator(1))});
}

TEST_CASE("lowering: a penalty that weighs the constant takes the curves with mean zero, not the last function out") {
  const auto m = lowered(with_smooth({.dimension = 6, .penalty = lm::oscillator_penalty(4.0)}));
  const lm::lowered_smooth& s = m.smooths.at(0);
  CHECK(s.dropped_column == -1);
  REQUIRE(s.transform.size() == 30);
  const auto owner = lb::bspline_basis_owner::uniform_clamped(1.0, 6.0, 6, 3);
  CHECK(largest_difference(dense_rows(m.spec.design.at(1), s.first, 5), product(dense_rows(owner.host(), x), s.transform, 6)) < 1e-14);
  const numbers S = penalty_of(owner.host(), lb::oscillator_operator(4.0, 1));
  const numbers half = product(S, s.transform, 6);  // S T, row-major; S is symmetric
  numbers column_major(half.size());
  for (int k = 0; k < 6; ++k)
    for (int c = 0; c < 5; ++c) column_major[c * 6 + k] = half[k * 5 + c];
  CHECK(largest_difference(s.penalty.at(0), product(s.transform, column_major, 6)) <= 1e-13 * largest(S));
  // the others leave the constant free, and keep the sparse rows
  CHECK(lowered(with_smooth({.dimension = 6, .penalty = lm::harmonic_penalty(4.0)})).smooths.at(0).dropped_column == 5);
}

TEST_CASE("lowering: a surface") {
  const auto d = gaussian(lm::intercept_term() +
                          lm::tensor_smooth_term({"x", "z"}, {.margins = {{.dimension = 4}, {.basis = smooth_basis::legendre, .dimension = 3}}}));
  const auto first = lb::bspline_basis_owner::uniform_clamped(1.0, 6.0, 4, 3);
  const auto second = lb::make_legendre_basis(-1.0, 2.0, 2);
  const numbers a = dense_rows(first.host(), x), b = dense_rows(second, z);
  const numbers Sa = penalty_of(first.host(), lb::derivative_operator(2)), Sb = penalty_of(second, lb::derivative_operator(2));
  numbers Ga(16), Gb(9), rows, along_a(144), along_b(144);
  first.host().cross_gram(0, 0, Ga.data());
  second.cross_gram(0, 0, Gb.data());
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 4; ++j)
      for (int k = 0; k < 3; ++k) rows.push_back(a[i * 4 + j] * b[i * 3 + k]);
  for (int j = 0; j < 12; ++j)
    for (int k = 0; k < 12; ++k) {
      along_a[j + 12 * k] = Sa[j / 3 + 4 * (k / 3)] * Gb[j % 3 + 3 * (k % 3)];
      along_b[j + 12 * k] = Ga[j / 3 + 4 * (k / 3)] * Sb[j % 3 + 3 * (k % 3)];
    }
  const auto m = lowered(d);
  check_transform(m, rows, {along_a, along_b});
  CHECK(m.smooths[0].margins.at(1).column == "z");

  // alone in the equation, it keeps the constant and its sparse rows
  const auto alone = lowered(gaussian(lm::tensor_smooth_term(
      {"x", "z"}, {.margins = {{.dimension = 4}, {.basis = smooth_basis::legendre, .dimension = 3}}})));
  CHECK(alone.smooths[0].transform.empty());
  CHECK(alone.smooths[0].columns == 12);
  CHECK(largest_difference(dense_rows(alone.spec.design.at(0), 0, 12), rows) == 0.0);
  CHECK(largest_difference(alone.smooths[0].penalty[1], along_b) <= 1e-15 * largest(along_b));
}

TEST_CASE("lowering: one curve per level of a factor") {
  const auto m = lowered(gaussian(lm::intercept_term() + lm::smooth_term("x", {.dimension = 4, .by = "g"})));
  const lm::lowered_smooth& s = m.smooths.at(0);
  CHECK(s.levels == labels{"a", "b", "c"});
  CHECK(s.curves == 3);
  CHECK(s.columns == 3);
  CHECK(s.first == 1);
  CHECK(m.spec.n_global == 11);
  const auto owner = lb::bspline_basis_owner::uniform_clamped(1.0, 6.0, 4, 3);
  const numbers all = dense_rows(owner.host(), x), rows = dense_rows(m.spec.design.at(1), 1, 9);
  // the functions less their means over all the rows, those of the other levels too
  CHECK(s.dropped_column == -1);
  REQUIRE(s.transform.size() == 12);
  for (int c = 0; c < 9; ++c) {
    double mean = 0.0;
    for (int i = 0; i < 6; ++i) mean += all[i * 4 + c % 3] / 6.0;
    for (int i = 0; i < 6; ++i)
      CHECK(std::fabs(rows[i * 9 + c] - (c / 3 == i / 2 ? all[i * 4 + c % 3] - mean : 0.0)) < 1e-15);
  }
  const numbers S = penalty_of(owner.host(), lb::derivative_operator(2));
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) CHECK(std::fabs(s.penalty.at(0)[i + 3 * j] - S[i + 4 * j]) <= 1e-14 * largest(S));
  CHECK(decided(m, "mu", "smooth(x, by = g)",
                "The curve of each level of `g` has mean zero over all the rows, those of the other levels included."));
  CHECK(m.coordinates[4] == lm::lowered_coordinate{"mu", "smooth(x, by = g)", "g[b], basis[1]", {0}});
  const std::string reminder =
      "The curves of the levels of `g` have no constant of their own, and the equation has no effect of `g`: add a "
      "linear term of this column if the levels differ in their mean.";
  CHECK(decided(m, "mu", "smooth(x, by = g)", reminder));
  CHECK(!decided(lowered(gaussian(lm::intercept_term() + lm::linear_term("g") + lm::smooth_term("x", {.dimension = 4, .by = "g"}))),
                 "mu", "smooth(x, by = g)", reminder));
}

TEST_CASE("lowering: a smooth multiplied by a number, and what a smooth keeps") {
  const auto dropped = [](lm::term_sum mu) {
    std::vector<int> d;
    for (const auto& s : lowered(gaussian(std::move(mu))).smooths) d.push_back(s.dropped_column);
    return d;
  };
  const auto f = lm::smooth_term("x", {.dimension = 4}), by_z = lm::smooth_term("x", {.dimension = 4, .by = "z"});
  // it spans its number, not the constant
  CHECK(dropped(lm::intercept_term() + by_z) == std::vector<int>{-1});
  CHECK(dropped(lm::intercept_term() + lm::linear_term("z") + by_z) == std::vector<int>{3});
  CHECK(dropped(lm::intercept_term() + f + by_z) == std::vector<int>{3, -1});
  // without a constant the first smooth keeps it, and the second does not
  CHECK(dropped(f + lm::smooth_term("z", {.dimension = 4})) == std::vector<int>{-1, 3});
  CHECK(dropped(lm::linear_term("g", {.coding = lm::factor_coding::full}) + f) == std::vector<int>{3});
  // a held coefficient spans nothing
  CHECK(dropped(lm::intercept_term().hold(1.0) + f) == std::vector<int>{-1});
  CHECK(dropped(lm::intercept_term() + lm::linear_term("z").hold("z", 1.0) + by_z) == std::vector<int>{-1});
  CHECK(dropped(lm::linear_term("g", {.coding = lm::factor_coding::full}).hold("g[a]", 0.0) + f) == std::vector<int>{-1});

  const auto m = lowered(gaussian(lm::intercept_term() + by_z));
  const auto owner = lb::bspline_basis_owner::uniform_clamped(1.0, 6.0, 4, 3);
  const numbers all = dense_rows(owner.host(), x), rows = dense_rows(m.spec.design.at(1), 1, 4);
  for (int i = 0; i < 6; ++i)
    for (int c = 0; c < 4; ++c) CHECK(rows[i * 4 + c] == all[i * 4 + c] * z[i]);
  CHECK(decided(m, "mu", "smooth(x, by = z)", "The smooth keeps `z`, which no other term of the equation has."));
}
