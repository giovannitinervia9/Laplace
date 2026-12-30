// The third and fourth derivatives of break_point_subjects by weighted points against differences of its second and third ones.

#include "break_point_subjects_models.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace break_point_third_points_test {

using namespace break_point_subjects_test;

constexpr double bound_fourth = 3e-7;  // of the largest; 5.6e-8 measured
constexpr double bound = 3e-8;  // of the largest; 5.5e-9 measured

struct comparison {
  double error = 0.0, largest = 0.0;
  double third_error = 0.0, third_largest = 0.0, fourth_error = 0.0, fourth_largest = 0.0;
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

  // An effect whose points move has two estimates of the second derivatives, whose mean H is: star is zero there.
  const host_vector star = out.carried ? host_vector{0.0, 0.0} : host_vector{0.7, -0.4};
  host_vector third(A * 3), fourth(A * A);
  const auto along = [&](std::size_t k, std::size_t i) {  // direction k in entry i
    for (std::size_t j = 0; j < b.size(); ++j)
      if (H0 + static_cast<std::size_t>(b[j]) == i) return directions[2 * j + k];
    return 0.0;
  };
  // At u: the second derivatives along the pairs of directions, then the function whose derivative the fourth ones are.
  const auto below = [&](const host_vector& u) {
    host_vector v(3 + A, 0.0), t(A);
    c.second_derivatives(to_view(u), H.data());
    for (std::size_t i = 0; i < A; ++i)
      for (std::size_t j = 0; j < A; ++j) {
        for (std::size_t k = 0, q = 0; k < 2; ++k)
          for (std::size_t l = 0; l <= k; ++l, ++q) v[q] += along(k, i) * H[i * A + j] * along(l, j);
        for (std::size_t k = 0; k < 2; ++k) v[3 + i] -= star[k] * H[i * A + j] * along(k, j);
      }
    c.third_derivatives(to_view(u), b, directions, t.data());
    for (std::size_t i = 0; i < A; ++i) v[3 + i] += t[i];
    return v;
  };
  (void)below(f.u);
  c.fourth_derivatives(to_view(f.u), b, directions, star, third.data(), fourth.data());
  for (const double v : third) out.third_largest = std::max(out.third_largest, std::abs(v));
  for (const double v : fourth) out.fourth_largest = std::max(out.fourth_largest, std::abs(v));
  for (std::size_t a = 0; a < A; ++a) {
    host_vector d(3 + A, 0.0);
    for (const auto& [step, weight] : {std::pair{h, 8.0}, {-h, -8.0}, {2.0 * h, -1.0}, {-2.0 * h, 1.0}}) {
      host_vector w = f.u;
      w[a] += step;
      const host_vector v = below(w);
      for (std::size_t i = 0; i < v.size(); ++i) d[i] += weight * v[i] / (12.0 * h);
    }
    for (std::size_t q = 0; q < 3; ++q) {
      const double e = std::abs(d[q] - third[a * 3 + q]) / out.third_largest;
      if (!(e <= out.third_error)) out.third_error = e;
    }
    for (std::size_t i = 0; i < A; ++i) {
      const double e = std::abs(d[3 + i] - fourth[a * A + i]) / out.fourth_largest;
      if (!(e <= out.fourth_error)) out.fourth_error = e;
    }
  }
  return out;
}

void check(const comparison& d, const std::string& name) {
  MESSAGE("MEASURE points, " << name << " carried " << d.carried << " third " << d.error << " of " << d.largest << ", in pairs " << d.third_error
                             << " of " << d.third_largest << ", fourth " << d.fourth_error << " of " << d.fourth_largest);
  CHECK(d.error < bound);
  CHECK(d.third_error < bound);
  CHECK(d.fourth_error < bound_fourth);
}

}  // namespace break_point_third_points_test

using namespace break_point_third_points_test;

TEST_CASE("break_point_subjects: third and fourth derivatives by points" * doctest::skip(on_device)) {
  for (const auto kind : {le::break_point_kind::slope, le::break_point_kind::jump})
    for (const int K : {1, 2})
      for (const bool fixed_change : {false, true}) {
        check(compare(gaussian_model(kind, K, fixed_change), 256), "kind " + std::to_string(static_cast<int>(kind)) + " K " + std::to_string(K) +
                                                                       (fixed_change ? " fixed change" : ""));
      }
  // The second position hardly varies among the subjects: one derivative goes through the rows.
  fixture narrow = gaussian_model(le::break_point_kind::slope, 2, true);
  narrow.u[3] = std::log(0.1);
  narrow.u.back() = 4.6;
  const comparison n = compare(narrow, 1024);
  CHECK(n.carried);
  check(n, "narrow");
  check(compare(two_terms(), 256), "two terms with gamma effects");
}
