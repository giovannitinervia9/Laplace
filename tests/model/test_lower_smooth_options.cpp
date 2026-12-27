// lower_plain_model(), lower_penalties() and lower_new_rows() for the smooth options: difference penalties, common
// smoothing parameters across margins and across levels, hyperparameter names by variable and level, and explicit basis
// range.
#include <doctest/doctest.h>

#include "../engine/engine_models.hpp"
#include "new_rows_common.hpp"
#include "penalty_common.hpp"

#include <laplace/basis/bspline.hpp>
#include <laplace/basis/cyclic_bspline.hpp>
#include <laplace/basis/operator.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace penalty_test;
namespace et = engine_test;
namespace lb = laplace::basis;
using lm::smooth_basis;

namespace {

const numbers x{1, 2, 3, 4, 5, 6}, z{0.5, -1.0, 2.0, 0.0, 1.0, -0.5};  // of small_table()

// D row by row with literal weights {-1, 1}, {1, -2, 1}, {-1, 3, -3, 1}; periodic wraps around K
numbers difference_matrix(int K, int order, bool periodic) {
  const numbers w = order == 1 ? numbers{-1.0, 1.0} : order == 2 ? numbers{1.0, -2.0, 1.0} : numbers{-1.0, 3.0, -3.0, 1.0};
  const int rows = periodic ? K : K - order;
  numbers D(static_cast<std::size_t>(rows) * static_cast<std::size_t>(K), 0.0);
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j <= order; ++j)
      D[static_cast<std::size_t>(r) * static_cast<std::size_t>(K) + static_cast<std::size_t>((r + j) % K)] =
          w[static_cast<std::size_t>(j)];
  return D;
}

// D'D, column-major K by K, from row-major D with K columns
numbers gram_of(const numbers& D, int K) {
  const auto n = static_cast<std::size_t>(K);
  const std::size_t rows = D.size() / n;
  numbers S(n * n, 0.0);
  for (std::size_t j = 0; j < n; ++j)
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t r = 0; r < rows; ++r) S[i + j * n] += D[r * n + i] * D[r * n + j];
  return S;
}

numbers without_last(const numbers& S, int K) {
  const auto n = static_cast<std::size_t>(K);
  numbers kept;
  for (std::size_t j = 0; j + 1 < n; ++j)
    for (std::size_t i = 0; i + 1 < n; ++i) kept.push_back(S[i + j * n]);
  return kept;
}

template <class B>
numbers dense_rows(const B& basis, const numbers& at) {
  const int K = basis.dimension();
  numbers all(at.size() * static_cast<std::size_t>(K), 0.0), row(static_cast<std::size_t>(basis.row_width()));
  for (std::size_t i = 0; i < at.size(); ++i) {
    const int first = basis.row(at[i], row.data());
    for (int j = 0; j < basis.row_width(); ++j)
      all[i * static_cast<std::size_t>(K) + static_cast<std::size_t>((first + j) % K)] += row[static_cast<std::size_t>(j)];
  }
  return all;
}

numbers dense_rows(const le::design_entries& d, int first, int columns) {
  const std::size_t n = d.value.size() / static_cast<std::size_t>(d.width);
  numbers all(n * static_cast<std::size_t>(columns), 0.0);
  for (const int c : d.coefficient) REQUIRE(c < first + columns);
  for (std::size_t i = 0; i < n; ++i)
    for (int e = 0; e < d.width; ++e) {
      const std::size_t idx = i * static_cast<std::size_t>(d.width) + static_cast<std::size_t>(e);
      if (d.coefficient[idx] >= 0)
        all[i * static_cast<std::size_t>(columns) + static_cast<std::size_t>(d.coefficient[idx] - first)] += d.value[idx];
    }
  return all;
}

double largest_difference(const numbers& a, const numbers& b) {
  REQUIRE(a.size() == b.size());
  double d = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
  return d;
}

double largest(const numbers& a) { return largest_difference(a, numbers(a.size(), 0.0)); }

double quadratic_form(const numbers& c, const numbers& S) {
  const std::size_t K = c.size();
  double sum = 0.0;
  for (std::size_t j = 0; j < K; ++j)
    for (std::size_t i = 0; i < K; ++i) sum += c[i] * S[i + j * K] * c[j];
  return sum;
}

}  // namespace

TEST_CASE("lowering: difference penalty on a B-spline basis") {
  const auto owner = lb::bspline_basis_owner::uniform_extended(1.0, 6.0, 7, 3);
  const numbers all = dense_rows(owner.host(), x);
  numbers expected_rows(6 * 6, 0.0);
  for (std::size_t i = 0; i < 6; ++i)
    for (std::size_t j = 0; j < 6; ++j) expected_rows[i * 6 + j] = all[i * 7 + j];

  for (const int order : {1, 2, 3}) {
    CAPTURE(order);
    const auto m = lowered(gaussian(lm::intercept_term() +
                                    lm::smooth_term("x", {.dimension = 7, .penalty = lm::difference_penalty(order)})));
    const lm::lowered_smooth& s = m.smooths.at(0);
    REQUIRE(s.penalty.size() == 1);
    CHECK(s.columns == 6);
    CHECK(s.dropped_column == 6);
    CHECK(largest_difference(dense_rows(m.spec.design.at(1), s.first, s.columns), expected_rows) <= 1e-14);
    CHECK(s.penalty[0] == without_last(gram_of(difference_matrix(7, order, false), 7), 7));
    CHECK(lower_test::decided(m, "mu", "smooth(x)",
                              "The basis of `x` is B-spline with 7 functions of degree 3 from 1 to 6; its penalty is on "
                              "the differences of order " +
                                  std::to_string(order) + " of its coefficients."));
  }
}

TEST_CASE("lowering: difference penalty leaves polynomials of degree below order unpenalized") {
  // knots of uniform_extended(1, 6, 7, 3): t_i = 1 + (i - 3) * 1.25
  numbers knots(11);
  for (int i = 0; i <= 10; ++i) knots[static_cast<std::size_t>(i)] = 1.0 + (i - 3) * 1.25;
  const numbers c0(7, 1.0);
  numbers c1(7);
  for (std::size_t j = 0; j < 7; ++j) c1[j] = (knots[j + 1] + knots[j + 2] + knots[j + 3]) / 3.0;

  for (const int order : {1, 2, 3}) {
    CAPTURE(order);
    const auto m = lowered(gaussian(lm::smooth_term("x", {.dimension = 7, .penalty = lm::difference_penalty(order)})));
    const lm::lowered_smooth& s = m.smooths.at(0);
    REQUIRE(s.columns == 7);
    const numbers rows = dense_rows(m.spec.design.at(0), s.first, s.columns);
    for (std::size_t i = 0; i < 6; ++i) {
      double v0 = 0.0, v1 = 0.0;
      for (std::size_t j = 0; j < 7; ++j) {
        v0 += rows[i * 7 + j] * c0[j];
        v1 += rows[i * 7 + j] * c1[j];
      }
      CHECK(std::fabs(v0 - 1.0) <= 1e-13);
      CHECK(std::fabs(v1 - x[i]) <= 1e-13);
    }
    CHECK(quadratic_form(c0, s.penalty.at(0)) <= 1e-20);
    if (order >= 2)
      CHECK(quadratic_form(c1, s.penalty.at(0)) <= 1e-20);
    else
      CHECK(quadratic_form(c1, s.penalty.at(0)) > 1e-3);
  }
}

TEST_CASE("lowering: difference penalty on a cyclic B-spline basis") {
  const auto m = lowered(gaussian(lm::smooth_term(
      "x", {.basis = smooth_basis::cyclic, .dimension = 6, .penalty = lm::difference_penalty(2), .period = 6.0})));
  const lm::lowered_smooth& s = m.smooths.at(0);
  REQUIRE(s.penalty.size() == 1);
  CHECK(s.columns == 6);
  CHECK(s.penalty[0] == gram_of(difference_matrix(6, 2, true), 6));
  const auto owner = lb::cyclic_bspline_basis_owner::uniform(1.0, 6.0, 6, 3);
  CHECK(largest_difference(dense_rows(m.spec.design.at(0), 0, 6), dense_rows(owner.host(), x)) <= 1e-14);
}

TEST_CASE("lowering: surface with a difference penalty in one margin") {
  const auto m = lowered(gaussian(lm::tensor_smooth_term(
      {"x", "z"}, {.margins = {{.dimension = 4, .penalty = lm::difference_penalty(2)}, {.dimension = 5}}})));
  const lm::lowered_smooth& s = m.smooths.at(0);
  REQUIRE(s.columns == 20);
  REQUIRE(s.penalty.size() == 2);

  const numbers Sa = gram_of(difference_matrix(4, 2, false), 4);
  const auto second = lb::bspline_basis_owner::uniform_clamped(-1.0, 2.0, 5, 3);
  numbers Gb(25), Sb(25);
  second.host().cross_gram(0, 0, Gb.data());
  lb::operator_penalty_matrix(second.host(), lb::derivative_operator(2), Sb.data());

  numbers along_a(400), along_b(400);
  for (std::size_t j = 0; j < 20; ++j)
    for (std::size_t k = 0; k < 20; ++k) {
      along_a[j + 20 * k] = Sa[j / 5 + 4 * (k / 5)] * Gb[j % 5 + 5 * (k % 5)];
      along_b[j + 20 * k] = (j / 5 == k / 5 ? 1.0 : 0.0) * Sb[j % 5 + 5 * (k % 5)];
    }
  CHECK(largest_difference(s.penalty[0], along_a) <= 1e-14);
  CHECK(largest_difference(s.penalty[1], along_b) <= 1e-14);
}

TEST_CASE("lowering and penalties: common_to_margins on a surface") {
  for (const bool with_intercept : {false, true}) {
    CAPTURE(with_intercept);
    const auto make = [&](bool common) {
      const auto surf = lm::tensor_smooth_term(
          {"x", "z"}, {.margins = {{.dimension = 4}, {.dimension = 5}}, .common_to_margins = common});
      return gaussian(with_intercept ? lm::intercept_term() + surf : lm::term_sum(surf));
    };
    const auto d_sep = make(false);
    const auto d_com = make(true);
    const auto low_sep = lowered(d_sep);
    const auto low_com = lowered(d_com);
    const lm::lowered_smooth& sep = low_sep.smooths.at(0);
    const lm::lowered_smooth& com = low_com.smooths.at(0);
    REQUIRE(sep.penalty.size() == 2);
    REQUIRE(com.penalty.size() == 1);
    numbers sum(sep.penalty[0].size());
    for (std::size_t i = 0; i < sum.size(); ++i) sum[i] = sep.penalty[0][i] + sep.penalty[1][i];
    CHECK(largest_difference(com.penalty[0], sum) <= 1e-14 * largest(sum));

    const auto p = lm::lower_penalties(d_com, small_table(), low_com);
    CHECK(coordinate_names(p) == labels{"lambda"});
    check_same_penalty("common_to_margins", terms_at(p, {2.5}), low_com.coordinates.size(),
                       {et::smooth_prior(com.first, com.columns, com.penalty[0], -1, std::log(2.5))});
  }
}

TEST_CASE("lowering and penalties: common_to_levels on a smooth by a factor") {
  const auto d = gaussian(lm::intercept_term() +
                          lm::smooth_term("x", {.dimension = 4, .by = "h", .common_to_levels = true}));
  const auto low = lowered(d);
  const auto p = lm::lower_penalties(d, small_table(), low);
  const lm::lowered_smooth& s = low.smooths.at(0);
  REQUIRE(p.blocks.size() == 1);
  CHECK(p.blocks[0].part.empty());
  CHECK(p.blocks[0].replicates.size() == 2);
  CHECK(p.blocks[0].replicate_labels == labels{"u", "v"});
  CHECK(coordinate_names(p) == labels{"lambda"});
  CHECK(penalty_test::decided(p, "The 2 curves have one smoothing parameter."));
  check_same_penalty("common_to_levels", terms_at(p, {2.5}), low.coordinates.size(),
                     {et::smooth_prior(s.first, s.columns, s.penalty.at(0), -1, std::log(2.5)),
                      et::smooth_prior(s.first + s.columns, s.columns, s.penalty.at(0), -1, std::log(2.5))});
}

TEST_CASE("penalties: hyperparameter names by variable and by level") {
  // smooth by h with lambda and lambda[v]
  {
    const auto d = gaussian(lm::intercept_term() +
                            lm::smooth_term("x", {.dimension = 4,
                                                  .by = "h",
                                                  .hyper = {{"lambda", lm::hold_value(2.0)},
                                                            {"lambda[v]", lm::hold_value(3.0)}}}));
    const auto p = penalties_of(d);
    REQUIRE(p.blocks.size() == 2);
    CHECK(p.blocks[0].table.hyperparameters.at(0).setting.values == numbers{2.0});
    CHECK(p.blocks[1].table.hyperparameters.at(0).setting.values == numbers{3.0});
  }
  // surface in x, z with lambda[z] vs lambda[2]
  {
    const auto by_name = penalties_of(gaussian(lm::intercept_term() +
                                               lm::tensor_smooth_term(
                                                   {"x", "z"}, {.margins = {{.dimension = 4}, {.dimension = 5}},
                                                                .hyper = {{"lambda[z]", lm::hold_value(3.0)}}})));
    const auto by_index = penalties_of(gaussian(lm::intercept_term() +
                                                lm::tensor_smooth_term(
                                                    {"x", "z"}, {.margins = {{.dimension = 4}, {.dimension = 5}},
                                                                 .hyper = {{"lambda[2]", lm::hold_value(3.0)}}})));
    REQUIRE(by_name.blocks.size() == 1);
    CHECK(by_name.blocks[0].table.hyperparameters.at(0).setting.state == lm::hyper_state::estimate);
    CHECK(by_name.blocks[0].table.hyperparameters.at(1).setting.state == lm::hyper_state::hold);
    CHECK(by_name.blocks[0].table.hyperparameters.at(1).setting.values == numbers{3.0});
    CHECK(coordinate_names(by_name) == labels{"lambda[1]"});
    REQUIRE(by_index.blocks.size() == 1);
    CHECK(by_name.blocks[0].table.hyperparameters.size() == by_index.blocks[0].table.hyperparameters.size());
    for (std::size_t k = 0; k < by_name.blocks[0].table.hyperparameters.size(); ++k) {
      CHECK(by_name.blocks[0].table.hyperparameters[k].name == by_index.blocks[0].table.hyperparameters[k].name);
      CHECK(by_name.blocks[0].table.hyperparameters[k].setting == by_index.blocks[0].table.hyperparameters[k].setting);
    }
  }
  // surface by h with lambda[x] and lambda[x, v]
  {
    const auto d = gaussian(lm::intercept_term() +
                            lm::tensor_smooth_term({"x", "z"},
                                                   {.margins = {{.dimension = 4}, {.dimension = 5}},
                                                    .by = "h",
                                                    .hyper = {{"lambda[x]", lm::hold_value(2.0)},
                                                              {"lambda[x, v]", lm::hold_value(5.0)}}}));
    const auto p = penalties_of(d);
    REQUIRE(p.blocks.size() == 2);
    CHECK(p.blocks[0].table.hyperparameters.at(0).setting.values == numbers{2.0});
    CHECK(p.blocks[0].table.hyperparameters.at(1).setting.state == lm::hyper_state::estimate);
    CHECK(p.blocks[1].table.hyperparameters.at(0).setting.values == numbers{5.0});
    CHECK(p.blocks[1].table.hyperparameters.at(1).setting.state == lm::hyper_state::estimate);
  }
  // contradictory: lambda[z] and lambda[2]
  {
    const auto d = gaussian(lm::intercept_term() +
                            lm::tensor_smooth_term({"x", "z"},
                                                   {.margins = {{.dimension = 4}, {.dimension = 5}},
                                                    .hyper = {{"lambda[z]", lm::hold_value(3.0)},
                                                              {"lambda[2]", lm::hold_value(4.0)}}}));
    const auto low = lowered(d);
    try {
      lm::lower_penalties(d, small_table(), low);
      FAIL_CHECK("expected contradictory_statement");
    } catch (const lm::model_error& e) {
      CHECK(static_cast<int>(e.code()) == static_cast<int>(code::contradictory_statement));
    }
  }
  // unknown level: lambda[w] on a smooth by h
  {
    const auto d = gaussian(lm::intercept_term() +
                            lm::smooth_term("x", {.dimension = 4, .by = "h", .hyper = {{"lambda[w]", lm::hold_value(1.0)}}}));
    const auto low = lowered(d);
    try {
      lm::lower_penalties(d, small_table(), low);
      FAIL_CHECK("expected unknown_name");
    } catch (const lm::model_error& e) {
      CHECK(static_cast<int>(e.code()) == static_cast<int>(code::unknown_name));
    }
  }
}

TEST_CASE("lowering: explicit range on a smooth and on a surface margin") {
  const auto wide = lowered(gaussian(lm::smooth_term("x", {.dimension = 6, .range = lm::value_range{0.0, 10.0}})));
  const lm::lowered_smooth& ws = wide.smooths.at(0);
  CHECK(ws.margins.at(0).lower == 0.0);
  CHECK(ws.margins.at(0).upper == 10.0);
  const auto owner = lb::bspline_basis_owner::uniform_clamped(0.0, 10.0, 6, 3);
  CHECK(largest_difference(dense_rows(wide.spec.design.at(0), 0, 6), dense_rows(owner.host(), x)) <= 1e-14);

  const auto exact = lowered(gaussian(lm::intercept_term() +
                                      lm::smooth_term("x", {.dimension = 6, .range = lm::value_range{1.0, 6.0}})));
  const auto plain = lowered(gaussian(lm::intercept_term() + lm::smooth_term("x", {.dimension = 6})));
  REQUIRE(exact.spec.design.size() == plain.spec.design.size());
  for (std::size_t k = 0; k < exact.spec.design.size(); ++k) {
    CHECK(exact.spec.design[k].value == plain.spec.design[k].value);
    CHECK(exact.spec.design[k].coefficient == plain.spec.design[k].coefficient);
  }
  CHECK(exact.smooths.at(0).penalty == plain.smooths.at(0).penalty);

  const auto surf_wide = lowered(gaussian(lm::tensor_smooth_term(
      {"x", "z"}, {.margins = {{.dimension = 4, .range = lm::value_range{0.0, 10.0}}, {.dimension = 5}}})));
  CHECK(surf_wide.smooths.at(0).margins.at(0).lower == 0.0);
  CHECK(surf_wide.smooths.at(0).margins.at(0).upper == 10.0);

  const auto surf_exact = lowered(gaussian(lm::intercept_term() +
                                           lm::tensor_smooth_term(
                                               {"x", "z"},
                                               {.margins = {{.dimension = 4, .range = lm::value_range{1.0, 6.0}},
                                                            {.dimension = 5}}})));
  const auto surf_plain = lowered(gaussian(lm::intercept_term() +
                                           lm::tensor_smooth_term({"x", "z"}, {.margins = {{.dimension = 4}, {.dimension = 5}}})));
  REQUIRE(surf_exact.spec.design.size() == surf_plain.spec.design.size());
  for (std::size_t k = 0; k < surf_exact.spec.design.size(); ++k) {
    CHECK(surf_exact.spec.design[k].value == surf_plain.spec.design[k].value);
    CHECK(surf_exact.spec.design[k].coefficient == surf_plain.spec.design[k].coefficient);
  }
  CHECK(surf_exact.smooths.at(0).penalty == surf_plain.smooths.at(0).penalty);
}

TEST_CASE("new rows: smooth options and values beyond range") {
  new_rows_test::check_rows_of_fit(
      gaussian(lm::intercept_term() + lm::smooth_term("x", {.dimension = 7, .penalty = lm::difference_penalty(2)})));
  new_rows_test::check_rows_of_fit(gaussian(lm::intercept_term() +
                                            lm::smooth_term("x", {.basis = smooth_basis::cyclic,
                                                                  .dimension = 6,
                                                                  .penalty = lm::difference_penalty(2),
                                                                  .period = 10.0})));
  new_rows_test::check_rows_of_fit(gaussian(lm::intercept_term() +
                                            lm::tensor_smooth_term({"x", "z"},
                                                                   {.margins = {{.dimension = 4}, {.dimension = 5}},
                                                                    .common_to_margins = true})));
  new_rows_test::check_rows_of_fit(gaussian(lm::intercept_term() +
                                            lm::smooth_term("x", {.dimension = 5, .by = "g", .common_to_levels = true})));

  const auto d = gaussian(lm::smooth_term("x", {.dimension = 6, .range = lm::value_range{0.0, 10.0}}));
  new_rows_test::check_rows_of_fit(d);

  const lm::data_table fit_data = new_rows_test::fit_table();
  const auto fit = lowered(d, fit_data);
  lm::data_table beyond;
  const numbers x_beyond{-1.5, 12.0};
  beyond.add_column("x", numbers(x_beyond));
  const auto out = lm::lower_new_rows(d, fit, beyond, {0, 1});
  const auto owner = lb::bspline_basis_owner::uniform_clamped(0.0, 10.0, 6, 3);
  CHECK(largest_difference(dense_rows(out.spec.design.at(0), 0, 6), dense_rows(owner.host(), x_beyond)) <= 1e-14);
}
