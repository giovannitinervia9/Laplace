// Shared checks for row_model_unit_scores(): sparse row invariants, Richardson-extrapolated central differences of
// row_model_unit_law_values(), and weighted row sums against minus the gradient of assemble_row_model().
#pragma once

#include "unit_values_common.hpp"

#include <laplace/engine/unit_scores.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace unit_scores_test {

namespace le = laplace::engine;
namespace ld = laplace::distrib;

inline std::vector<double> dense(const le::unit_score_rows& r) {
  std::vector<double> out(static_cast<std::size_t>(r.n_rows) * static_cast<std::size_t>(r.n_coordinates), 0.0);
  for (int row = 0; row < r.n_rows; ++row) {
    const std::size_t base = static_cast<std::size_t>(row) * static_cast<std::size_t>(r.n_coordinates);
    for (std::size_t k = r.row_begin[static_cast<std::size_t>(row)];
         k < r.row_begin[static_cast<std::size_t>(row + 1)]; ++k)
      out[base + static_cast<std::size_t>(r.coordinate[k])] = r.value[k];
  }
  return out;
}

inline void check_equal_dense(const std::string& name, const le::unit_score_rows& a, const le::unit_score_rows& b,
                              double bound = 1e-14) {
  unit_values_test::check_error(name, "nested against force_union", unit_values_test::error_of(dense(a), dense(b)),
                                bound);
}

template <class List>
le::unit_score_rows check_scores(const std::string& name, const le::row_model& m, const std::vector<double>& x,
                                 double difference_bound, double sum_bound, double h = 1e-3) {
  const le::unit_score_rows r = le::row_model_unit_scores<List>(m, x);
  const bool by_group = m.latent.n_classes > 0;
  const int expected_rows = by_group ? m.latent.n_groups : m.n_data_units();
  const int N = m.n_coordinates();
  REQUIRE(r.by_group == by_group);
  REQUIRE(r.n_rows == expected_rows);
  REQUIRE(r.n_coordinates == N);
  REQUIRE(r.row_begin.size() == static_cast<std::size_t>(r.n_rows) + 1);
  REQUIRE(r.group.size() == static_cast<std::size_t>(r.n_rows));
  REQUIRE(r.coordinate.size() == r.value.size());
  REQUIRE(r.row_begin.front() == 0);
  REQUIRE(r.row_begin.back() == r.coordinate.size());
  bool ordered = true;
  for (int row = 0; row < r.n_rows; ++row) {
    const std::size_t b = r.row_begin[static_cast<std::size_t>(row)];
    const std::size_t e = r.row_begin[static_cast<std::size_t>(row + 1)];
    if (b > e || e > r.coordinate.size()) {
      ordered = false;
      break;
    }
    for (std::size_t k = b; k < e; ++k) {
      if (r.coordinate[k] < 0 || r.coordinate[k] >= N) ordered = false;
      if (k > b && r.coordinate[k] <= r.coordinate[k - 1]) ordered = false;
    }
  }
  CHECK(ordered);

  const std::vector<double> S = dense(r);
  const auto values_at = [&](const std::vector<double>& y) {
    const le::unit_law_values v = le::row_model_unit_law_values<List>(m, y);
    return by_group ? v.group_log_density : v.log_density;
  };
  double diff_error = 0.0;
  const double steps[3] = {h, 0.5 * h, 0.25 * h};
  std::vector<double> y = x;
  for (int j = 0; j < N; ++j) {
    std::vector<double> d[3];
    for (int k = 0; k < 3; ++k) {
      y[static_cast<std::size_t>(j)] = x[static_cast<std::size_t>(j)] + steps[k];
      const std::vector<double> vp = values_at(y);
      y[static_cast<std::size_t>(j)] = x[static_cast<std::size_t>(j)] - steps[k];
      const std::vector<double> vm = values_at(y);
      d[k].resize(static_cast<std::size_t>(r.n_rows));
      for (int row = 0; row < r.n_rows; ++row)
        d[k][static_cast<std::size_t>(row)] =
            (vp[static_cast<std::size_t>(row)] - vm[static_cast<std::size_t>(row)]) / (2.0 * steps[k]);
    }
    y[static_cast<std::size_t>(j)] = x[static_cast<std::size_t>(j)];
    for (int row = 0; row < r.n_rows; ++row) {
      const auto ri = static_cast<std::size_t>(row);
      const double d1a = (4.0 * d[1][ri] - d[0][ri]) / 3.0;
      const double d1b = (4.0 * d[2][ri] - d[1][ri]) / 3.0;
      const double d2 = (16.0 * d1b - d1a) / 15.0;
      const double s_ij = S[ri * static_cast<std::size_t>(N) + static_cast<std::size_t>(j)];
      const double e = std::abs(s_ij - d2) / (1.0 + std::abs(d2));
      diff_error = std::isfinite(e) ? std::max(diff_error, e) : ld::distrib_infinity;
    }
  }
  unit_values_test::check_error(name, "differences", diff_error, difference_bound);

  const le::unit_law_values v0 = le::row_model_unit_law_values<List>(m, x);
  std::vector<double> sum_w(static_cast<std::size_t>(N), 0.0);
  std::vector<double> abs_w(static_cast<std::size_t>(N), 0.0);
  for (int row = 0; row < r.n_rows; ++row) {
    const double w = by_group ? 1.0 : v0.weight[static_cast<std::size_t>(row)];
    for (std::size_t k = r.row_begin[static_cast<std::size_t>(row)];
         k < r.row_begin[static_cast<std::size_t>(row + 1)]; ++k) {
      const double term = w * r.value[k];
      sum_w[static_cast<std::size_t>(r.coordinate[k])] += term;
      abs_w[static_cast<std::size_t>(r.coordinate[k])] += std::abs(term);
    }
  }
  Kokkos::View<double*, le::row_model_view::mem> xd("unit_scores_x", x.size());
  const auto hx = Kokkos::create_mirror_view(xd);
  for (std::size_t j = 0; j < x.size(); ++j) hx(j) = x[j];
  Kokkos::deep_copy(xd, hx);
  le::row_assembly a;
  le::assemble_row_model<List>(m, xd, le::row_quantity::gradient, a);
  REQUIRE(static_cast<int>(a.gradient.size()) == N);
  double sum_error = 0.0;
  for (int j = 0; j < N; ++j) {
    const auto ji = static_cast<std::size_t>(j);
    const double e = std::abs(sum_w[ji] + a.gradient[ji]) / (1.0 + abs_w[ji]);
    sum_error = std::isfinite(e) ? std::max(sum_error, e) : ld::distrib_infinity;
  }
  unit_values_test::check_error(name, "sum against the gradient", sum_error, sum_bound);
  return r;
}

}  // namespace unit_scores_test
