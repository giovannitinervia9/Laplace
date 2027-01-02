// A matrix without an inverse in the sum over the positions: no value, and no access outside the work arrays.
#include <laplace/engine/break_point_positions.hpp>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace le = laplace::engine;

TEST_CASE("break_point_lu: the rows that it exchanges are complete when it stops early") {
  constexpr int q = 4;
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  for (const double wrong : {0.0, nan})
    for (int stop = 0; stop < q; ++stop) {
      CAPTURE(wrong);
      CAPTURE(stop);
      // The identity matrix, but for a column with no pivot.
      double a[q * q] = {};
      for (int i = 0; i < q; ++i) a[i * q + i] = 1.0;
      for (int i = 0; i < q; ++i)
        if (i >= stop) a[i * q + stop] = wrong;
      int pivot[q];
      std::fill(pivot, pivot + q, 1000000);  // what the caller's array may hold
      CHECK(std::isnan(le::detail::break_point_lu(a, q, pivot)));
      bool inside = true;
      for (const int p : pivot) inside = inside && p >= 0 && p < q;
      REQUIRE(inside);
      double b[q + 2] = {7.0, 1.0, 2.0, 3.0, 4.0, 7.0};
      le::detail::break_point_lu_solve(a, q, pivot, b + 1);
      CHECK(b[0] == 7.0);
      CHECK(b[q + 1] == 7.0);
    }
}

TEST_CASE("break_point_positions_log_density: effects whose variance overflows against the rows have no value") {
  const std::vector<double> z{1.0, 2.0, 3.0, 4.0}, y{0.1, -0.2, 0.3, 1.5}, variance(4, 1e-10);
  const std::vector<double> mean{0.0, 0.0, 1.0, 2.5};
  std::vector<double> covariance(10, 0.0);  // packed by rows: level, slope, change, position
  for (const int i : {0, 2, 5}) covariance[static_cast<std::size_t>(i)] = 1e300;
  covariance[9] = 0.25;
  le::break_point_subject u;
  u.kind = le::break_point_kind::slope;
  u.n_break_points = 1;
  u.n_rows = 4;
  u.z = z.data();
  u.y = y.data();
  u.variance = variance.data();
  u.mean = mean.data();
  u.covariance = covariance.data();
  const int n = le::break_point_node_count(z.data(), 4, -2.5, 7.5, 0.5, 6);
  std::vector<double> x(static_cast<std::size_t>(n)), w(x.size()), work(le::break_point_positions_work_size(4));
  std::vector<int> interval(x.size());
  (void)le::break_point_make_nodes(z.data(), 4, -2.5, 7.5, 0.5, 6, x.data(), w.data(), interval.data());
  le::break_point_nodes nodes[1] = {{n, x.data(), w.data(), interval.data()}};
  CHECK_FALSE(std::isfinite(le::break_point_positions_log_density(u, nodes, 6, work.data())));
}
