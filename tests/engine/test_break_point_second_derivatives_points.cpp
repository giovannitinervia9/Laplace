// The second derivatives of break_point_subjects by weighted points against differences of its gradient, the points held.

#include "break_point_subjects_models.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

namespace break_point_second_points_test {

using namespace break_point_subjects_test;

constexpr double bound = 3e-9;  // of the largest second derivative; 4.2e-10 measured, the error of the differences included

struct comparison {
  double error = 0.0, largest = 0.0;
  bool carried = false;
};

// Differences of the fourth order, made symmetric as the matrix is. With `moved` the matrix is taken away from the
// parameters at which the points were chosen.
comparison compare(const fixture& f, int n_points, double moved = 0.0) {
  const le::row_model m = le::build_row_model(f.spec, 2, 4);
  le::break_point_subjects_options o;
  o.route = le::break_point_route::weighted_points;
  o.n_points = n_points;
  le::break_point_subjects<distribs> c(m, f.terms, f.laws, f.hyper, o);
  c.place_points(to_view(f.u));
  const std::size_t A = f.u.size();
  host_vector u = f.u, H(A * A), d(A * A, 0.0);
  for (std::size_t a = 0; a < A; ++a) u[a] += a % 2 == 0 ? moved : -moved;
  c.second_derivatives(to_view(u), H.data());
  comparison out;
  const auto carried = c.carried();
  out.carried = std::find(carried.begin(), carried.end(), true) != carried.end();
  for (const double v : H) out.largest = std::max(out.largest, std::abs(v));
  constexpr double h = 1e-3;
  c.hold_points(true);
  for (std::size_t a = 0; a < A; ++a)
    for (const auto& [step, weight] : {std::pair{h, 8.0}, {-h, -8.0}, {2.0 * h, -1.0}, {-2.0 * h, 1.0}}) {
      host_vector w = u;
      w[a] += step;
      const lo::optimizer_vector g("g", A);
      REQUIRE(std::isfinite(c.value_gradient(to_view(w), g)));
      for (std::size_t b = 0; b < A; ++b) {
        d[a * A + b] += 0.5 * weight * g(b) / (12.0 * h);
        d[b * A + a] += 0.5 * weight * g(b) / (12.0 * h);
      }
    }
  for (std::size_t i = 0; i < A * A; ++i) {
    const double e = std::abs(d[i] - H[i]) / out.largest;
    if (!(e <= out.error)) out.error = e;
  }
  return out;
}

}  // namespace break_point_second_points_test

using namespace break_point_second_points_test;

TEST_CASE("break_point_subjects: second derivatives by points with Gaussian effects" * doctest::skip(on_device)) {
  for (const auto kind : {le::break_point_kind::slope, le::break_point_kind::jump})
    for (const int K : {1, 2})
      for (const bool fixed_change : {false, true}) {
        const comparison d = compare(gaussian_model(kind, K, fixed_change), 256, 0.05);
        MESSAGE("MEASURE points kind " << static_cast<int>(kind) << " K " << K << " fixed " << fixed_change << " carried " << d.carried << " error "
                                       << d.error << " of " << d.largest);
        CHECK(d.error < bound);
      }
  const comparison d = compare(one_covariance(le::break_point_kind::slope), 256);
  MESSAGE("MEASURE points, one covariance matrix, carried " << d.carried << " error " << d.error << " of " << d.largest);
  CHECK(d.error < bound);
}

// The position and the change hardly vary among the subjects: their derivatives go through the rows.
TEST_CASE("break_point_subjects: second derivatives by points of effects that hardly vary" * doctest::skip(on_device)) {
  for (const bool fixed_change : {false, true}) {
    fixture f = gaussian_model(le::break_point_kind::slope, 2, fixed_change);
    f.u[fixed_change ? 3 : 5] = std::log(0.1);
    f.u.back() = 4.6;
    const comparison d = compare(f, 1024);
    MESSAGE("MEASURE points, carried " << d.carried << " fixed " << fixed_change << " error " << d.error << " of " << d.largest);
    CHECK(d.carried);
    CHECK(d.error < bound);
  }
}

TEST_CASE("break_point_subjects: second derivatives by points with gamma effects and two terms" * doctest::skip(on_device)) {
  for (const double moved : {0.0, 0.05}) {
    const comparison d = compare(two_terms(), 256, moved);
    MESSAGE("MEASURE points, two terms, moved " << moved << " carried " << d.carried << " error " << d.error << " of " << d.largest);
    CHECK(d.error < bound);
  }
}
