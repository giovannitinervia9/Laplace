// The third derivatives of break_point_subjects by weighted points against differences of its second ones.

#include "break_point_subjects_models.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace break_point_third_points_test {

using namespace break_point_subjects_test;

constexpr double bound = 3e-8;  // of the largest; 3.9e-9 measured

struct comparison {
  double error = 0.0, largest = 0.0;
  bool carried = false;
};

// Two directions of the coefficients of the predictor of the break-points and of their positions; differences of the fourth order.
comparison compare(const fixture& f, int n_points) {
  const le::row_model m = le::build_row_model(f.spec, 2, 4);
  le::break_point_subjects_options o;
  o.route = le::break_point_route::weighted_points;
  o.n_points = n_points;
  le::break_point_subjects<distribs> c(m, f.terms, f.laws, f.hyper, o);
  c.place_points(to_view(f.u));
  const std::size_t A = f.u.size(), H0 = f.hyper.size();
  const std::vector<int> b = c.predictor_coefficients();
  host_vector directions, H(A * A), T(A);
  for (std::size_t i = 0; i < b.size(); ++i) directions.insert(directions.end(), {0.1 + 0.05 * static_cast<double>(i), i % 2 == 0 ? -0.15 : 0.1});
  const auto twice = [&](const host_vector& u) {
    c.second_derivatives(to_view(u), H.data());
    double v = 0.0;
    for (std::size_t k = 0; k < 2; ++k)
      for (std::size_t i = 0; i < b.size(); ++i)
        for (std::size_t j = 0; j < b.size(); ++j)
          v += directions[2 * i + k] * directions[2 * j + k] * H[(H0 + static_cast<std::size_t>(b[i])) * A + H0 + static_cast<std::size_t>(b[j])];
    return v;
  };
  (void)twice(f.u);
  c.third_derivatives(to_view(f.u), b, directions, T.data());
  comparison out;
  const auto carried = c.carried();
  out.carried = std::find(carried.begin(), carried.end(), true) != carried.end();
  for (const double v : T) out.largest = std::max(out.largest, std::abs(v));
  constexpr double h = 1e-3;
  for (std::size_t a = 0; a < A; ++a) {
    double d = 0.0;
    for (const auto& [step, weight] : {std::pair{h, 8.0}, {-h, -8.0}, {2.0 * h, -1.0}, {-2.0 * h, 1.0}}) {
      host_vector w = f.u;
      w[a] += step;
      d += weight * twice(w) / (12.0 * h);
    }
    const double e = std::abs(d - T[a]) / out.largest;
    if (!(e <= out.error)) out.error = e;
  }
  return out;
}

}  // namespace break_point_third_points_test

using namespace break_point_third_points_test;

TEST_CASE("break_point_subjects: third derivatives by points" * doctest::skip(on_device)) {
  for (const auto kind : {le::break_point_kind::slope, le::break_point_kind::jump})
    for (const int K : {1, 2})
      for (const bool fixed_change : {false, true}) {
        const comparison d = compare(gaussian_model(kind, K, fixed_change), 256);
        MESSAGE("MEASURE third points kind " << static_cast<int>(kind) << " K " << K << " fixed " << fixed_change << " carried " << d.carried
                                             << " error " << d.error << " of " << d.largest);
        CHECK(d.error < bound);
      }
  // The second position hardly varies among the subjects: one derivative goes through the rows.
  fixture narrow = gaussian_model(le::break_point_kind::slope, 2, true);
  narrow.u[3] = std::log(0.1);
  narrow.u.back() = 4.6;
  const comparison n = compare(narrow, 1024), d = compare(two_terms(), 256);
  MESSAGE("MEASURE third points, narrow " << n.error << " of " << n.largest << ", two terms with gamma effects " << d.error << " of " << d.largest);
  CHECK(n.carried);
  CHECK(n.error < bound);
  CHECK(d.error < bound);
}
