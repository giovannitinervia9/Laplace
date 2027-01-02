// The information of the units of a block added four at a time (engine/detail/information_of_rows.hpp).
//   - add_information_of_rows() against the sum over the pairs of slots in long double: 1 to 4 rows, 1 to 5 predictors,
//     slots of a predictor next to each other or not;
//   - the row kernels on a Gaussian location-scale model against its closed form, and against the loop over the pairs of
//     entries of one unit (rows_together = false on the same model): blocks of 1 to 9 units, weights, no grouping, one and
//     two, on the stack and in scratch memory, the observed and the expected information;
//   - the same two ways on a model with three predictors;
//   - the models that keep the loop over the pairs.
// An entry can be small beside the terms of its sum, so each error is divided by the sum of their absolute values.
// Host code: the kernels are launched by the library's functions.
#include <doctest/doctest.h>

#include <laplace/engine/detail/information_of_rows.hpp>

#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>

namespace {

namespace le = laplace::engine;
using namespace engine_test;
using numbers = std::vector<double>;

constexpr bool on_host = std::is_same_v<le::row_model_view::mem, Kokkos::HostSpace>;

// mu = the first columns and the random effects, log sigma = a constant and a column: `slots` local slots
le::row_model_spec many_columns(int n, int slots, int groupings, bool weights, std::uint64_t seed) {
  rng r(seed);
  le::row_model_spec s;
  const int of_mu = slots - 2 - groupings;
  s.n_predictors = 2;
  s.distrib = GAUSS;
  s.n_global = of_mu + 2;
  numbers one(n, 1.0);
  for (int j = 0; j < of_mu; ++j) {
    numbers z(n);
    for (double& v : z) v = j == 0 ? 1.0 : r.norm();
    s.design.push_back(le::design_column(0, z, j));
  }
  numbers w(n);
  for (double& v : w) v = r.unif() - 0.5;
  s.design.push_back(le::design_column(1, one, of_mu));
  s.design.push_back(le::design_column(1, w, of_mu + 1));
  for (int i = 0; i < n; ++i) s.y.push_back(r.norm());
  if (weights)
    for (int i = 0; i < n; ++i) s.weight.push_back(0.2 + r.unif());
  if (groupings > 0) {
    s.n_groups = 7, s.group_width = 1;
    for (int i = 0; i < n; ++i) s.group.push_back(static_cast<int>(r.next() % 7));
    s.design.push_back(le::design_group_effect(s, 0, one, 0));
  }
  if (groupings > 1) {
    s.crossed.resize(1);
    s.crossed[0].n_groups = 5, s.crossed[0].width = 1;
    for (int i = 0; i < n; ++i) s.crossed[0].group.push_back(static_cast<int>(r.next() % 5));
    s.design.push_back(le::design_crossed_effect(s, 1, 0, one, 0));
  }
  s.nodes = {link_node(1)};
  s.param_value = {0, 2};
  return s;
}

numbers point_of(int n) {
  numbers x(n);
  for (int j = 0; j < n; ++j) x[j] = 0.3 * std::sin(1.7 * j + 0.4);
  return x;
}

numbers information_at(const le::row_model& m, const numbers& at, le::row_quantity what) {
  Kokkos::View<double*, le::row_model_view::mem> x("x", at.size());
  auto h = Kokkos::create_mirror_view(x);
  for (std::size_t j = 0; j < at.size(); ++j) h(j) = at[j];
  Kokkos::deep_copy(x, h);
  le::row_assembly a;
  le::assemble_row_model<engine_distribs>(m, x, what, a);
  return a.information;
}

// The information of minus the log-density in (mu, log sigma), with e = y - mu and p = exp(-2 log sigma): p, 2 e p and
// 2 e^2 p, or p, 0 and 2 for the expected one; and the sums of the absolute values of the terms.
struct closed_form {
  numbers sum, size;
  closed_form(const le::row_model_spec& s, const le::row_model& m, const numbers& x, bool expected)
      : sum(m.information_row.size()), size(sum.size()) {
    const int n = static_cast<int>(s.y.size()), N = m.n_coordinates();
    std::vector<long double> dense(static_cast<std::size_t>(N) * N), absolute(dense.size());
    for (int i = 0; i < n; ++i) {
      double eta[2] = {};
      for (const auto& d : s.design) eta[d.predictor] += d.value[i] * x[d.coefficient[i]];
      const double e = s.y[i] - eta[0], p = std::exp(-2.0 * eta[1]), wi = s.weight.empty() ? 1.0 : s.weight[i];
      const double w[2][2] = {{p, expected ? 0.0 : 2.0 * e * p}, {expected ? 0.0 : 2.0 * e * p, expected ? 2.0 : 2.0 * e * e * p}};
      for (const auto& a : s.design)
        for (const auto& b : s.design) {
          const long double term = static_cast<long double>(a.value[i]) * b.value[i] * w[a.predictor][b.predictor] * wi;
          const std::size_t at = static_cast<std::size_t>(a.coefficient[i]) * N + b.coefficient[i];
          dense[at] += term, absolute[at] += std::abs(term);
        }
    }
    for (std::size_t q = 0; q < sum.size(); ++q) {
      const std::size_t at = static_cast<std::size_t>(m.information_row[q]) * N + m.information_column[q];
      sum[q] = static_cast<double>(dense[at]), size[q] = static_cast<double>(absolute[at]);
    }
  }
};

double worst(const numbers& got, const numbers& want, const numbers& size) {
  double e = 0.0;
  for (std::size_t q = 0; q < want.size(); ++q) {
    const double d = std::abs(got[q] - want[q]);
    if (d != 0.0) e = std::max(e, d / size[q]);
  }
  return e;
}

double compare_ways(int slots, int groupings, bool weights, int per_block, bool expected) {
  CAPTURE(slots); CAPTURE(groupings); CAPTURE(weights); CAPTURE(per_block); CAPTURE(expected);
  const le::row_model_spec s = many_columns(90, slots, groupings, weights, 11u + static_cast<std::uint64_t>(slots));
  le::row_model m = le::build_row_model(s, 2, per_block);
  REQUIRE(m.view.n_local() == slots);
  CHECK(m.view.rows_together == (on_host && slots >= le::detail_rows::fewest_slots_summed_together));
  const numbers x = point_of(m.n_coordinates());
  const auto what = expected ? le::row_quantity::expected_information : le::row_quantity::observed_information;
  const closed_form reference(s, m, x, expected);
  const numbers together = information_at(m, x, what);
  m.view.rows_together = false;
  const numbers one_by_one = information_at(m, x, what);
  const double to_form = worst(together, reference.sum, reference.size), between = worst(together, one_by_one, reference.size);
  CHECK(to_form <= 1e-14);  // measured 1.1e-15
  CHECK(between <= 1e-14);
  return std::max(to_form, between);
}

}  // namespace

TEST_CASE("information of rows: the function against the sum in long double") {
  rng r(5);
  double e = 0.0;
  for (int predictors = 1; predictors <= 5; ++predictors)
    for (int slots : {1, 2, 5, 8, 13, 40})
      for (int rows = 1; rows <= le::detail_rows::rows_summed_together; ++rows)
        for (const bool mixed : {false, true}) {
          CAPTURE(predictors); CAPTURE(slots); CAPTURE(rows); CAPTURE(mixed);
          const int pairs = predictors * (predictors + 1) / 2, entries = slots * (slots + 1) / 2;
          std::vector<int> predictor(slots);
          for (int s = 0; s < slots; ++s) predictor[s] = mixed ? (3 * s + s / 4) % predictors : s * predictors / slots;
          numbers x(rows * slots), information(rows * pairs), weighted(rows * slots), H(entries, 0.5);
          for (double& v : x) v = r.norm();
          for (double& v : information) v = r.norm();
          le::detail_rows::add_information_of_rows(rows, slots, predictors, predictor.data(), x.data(), information.data(),
                                                   weighted.data(), H.data());
          for (int s = 0; s < slots; ++s)
            for (int t = 0; t <= s; ++t) {
              long double want = 0.5, size = 0.5;
              for (int k = 0; k < rows; ++k) {
                const int a = std::min(predictor[s], predictor[t]), b = std::max(predictor[s], predictor[t]);
                int pair = b - a;  // sorted pairs, the first index slowest
                for (int c = 0; c < a; ++c) pair += predictors - c;
                const long double term = static_cast<long double>(x[k * slots + s]) * information[k * pairs + pair] * x[k * slots + t];
                want += term, size += std::abs(term);
              }
              e = std::max(e, static_cast<double>(std::abs(H[s * (s + 1) / 2 + t] - want) / size));
            }
        }
  MESSAGE("worst error ", e);
  CHECK(e <= 1e-15);
}

TEST_CASE("information of rows: the kernels against the closed form and the loop over the pairs") {
  double e = 0.0;
  for (const int slots : {5, 6, 9, 32, 41})  // 32 is the last size on the stack
    for (int groupings = 0; groupings <= 2; ++groupings)
      for (const bool weights : {false, true})
        for (const int per_block : {1, 2, 3, 4, 5, 7, 9, 25})
          for (const bool expected : {false, true}) e = std::max(e, compare_ways(slots, groupings, weights, per_block, expected));
  MESSAGE("worst error ", e);
}

TEST_CASE("information of rows: three predictors, both ways") {
  le::row_model_spec s = student_spec(200, 3);
  rng r(9);
  const int first = s.n_global;
  for (int j = 0; j < 9; ++j) {  // columns in the three predictors, in turn
    numbers z(200);
    for (double& v : z) v = 0.3 * r.norm();
    s.design.push_back(le::design_column(j % 3, z, first + j));
  }
  s.n_global += 9;
  le::row_model m = le::build_row_model(s, 3);
  REQUIRE(m.view.rows_together == on_host);
  const numbers x = [&] {
    numbers v = point_of(m.n_coordinates());
    for (double& c : v) c *= 0.3;
    return v;
  }();
  const numbers expected = information_at(m, x, le::row_quantity::expected_information);
  numbers diagonal(static_cast<std::size_t>(m.n_coordinates()));
  for (std::size_t q = 0; q < expected.size(); ++q)
    if (m.information_row[q] == m.information_column[q]) diagonal[m.information_row[q]] = expected[q];
  numbers size(expected.size());
  for (std::size_t q = 0; q < size.size(); ++q) size[q] = std::sqrt(diagonal[m.information_row[q]] * diagonal[m.information_column[q]]);
  const numbers observed = information_at(m, x, le::row_quantity::observed_information);
  m.view.rows_together = false;
  CHECK(worst(observed, information_at(m, x, le::row_quantity::observed_information), size) <= 1e-13);
  CHECK(worst(expected, information_at(m, x, le::row_quantity::expected_information), size) <= 1e-13);
}

TEST_CASE("information of rows: the models that keep the loop over the pairs") {
  const auto together = [](const le::row_model_spec& s) { return le::build_row_model(s, 2).view.rows_together; };
  const le::row_model_spec s = many_columns(60, 12, 1, false, 4);
  CHECK(together(s) == on_host);
  le::row_model_spec twice = s;  // two entries on one slot
  twice.design.push_back(twice.design[1]);
  CHECK_FALSE(together(twice));
  le::row_model_spec absent = s;  // a unit that does not read a coefficient
  absent.design[1].coefficient[17] = -1;
  CHECK_FALSE(together(absent));
  le::row_model_spec exchanged = s;  // a unit whose two entries feed each other's slot
  std::swap(exchanged.design[1].coefficient[17], exchanged.design[2].coefficient[17]);
  CHECK_FALSE(together(exchanged));
  CHECK_FALSE(together(many_columns(60, 5, 0, false, 4)));  // few slots
}
