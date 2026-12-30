// Derivatives of the mean of the effects of break_point_subjects against differences of effect_moments().

#include "break_point_subjects_models.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace break_point_mean_derivatives_test {

using namespace break_point_subjects_test;

constexpr double bound = 2e-8;          // 4.0e-9 measured, the error of the differences included
constexpr double between_routes = 0.1;  // 0.055 measured with 8192 points; it falls as their number to the power -1/2

struct comparison {
  double error = 0.0;
  bool carried = false;
};

// Differences of the fourth order of `mean - constant` of effect_moments(). With `moved` the derivatives are taken
// away from the parameters at which the points or nodes were chosen. The points of a carried position move over the
// values of the explanatory variable, where the change of slope has a kink: the step `h` is then small.
comparison compare(const fixture& f, le::break_point_route route, int n_points, double moved = 0.0, double h = 1e-3) {
  const le::row_model m = le::build_row_model(f.spec, 2, 4);
  le::break_point_subjects_options o;
  o.route = route;
  o.n_points = n_points;
  le::break_point_subjects<distribs> c(m, f.terms, f.laws, f.hyper, o);
  c.place_points(to_view(f.u));
  const std::size_t A = f.u.size();
  const std::size_t G = static_cast<std::size_t>(c.n_subjects());
  const std::size_t D = c.effects().size();
  host_vector u = f.u;
  for (std::size_t a = 0; a < A; ++a) u[a] += a % 2 == 0 ? moved : -moved;

  const auto deriv = c.effect_mean_derivatives(to_view(u));
  REQUIRE(deriv.size() == G);
  host_vector analytic(G * D * A, 0.0);
  for (std::size_t g = 0; g < G; ++g) {
    const std::size_t cols = deriv[g].entry.size();
    REQUIRE(deriv[g].value.size() == D * cols);
    for (std::size_t col = 0; col < cols; ++col) {
      const std::size_t a = deriv[g].entry[col];
      REQUIRE(a < A);
      for (std::size_t i = 0; i < D; ++i) analytic[(g * D + i) * A + a] = deriv[g].value[i * cols + col];
    }
  }

  host_vector diff(G * D * A, 0.0);
  for (std::size_t a = 0; a < A; ++a)
    for (const auto& [step, weight] : {std::pair{h, 8.0}, {-h, -8.0}, {2.0 * h, -1.0}, {-2.0 * h, 1.0}}) {
      host_vector w = u;
      w[a] += step;
      const auto mom = c.effect_moments(to_view(w));
      REQUIRE(mom.size() == G);
      for (std::size_t g = 0; g < G; ++g)
        for (std::size_t i = 0; i < D; ++i) {
          const double val = mom[g].mean[i] - mom[g].constant[i];
          REQUIRE(std::isfinite(val));
          diff[(g * D + i) * A + a] += weight * val / (12.0 * h);
        }
    }

  comparison out;
  const auto carried = c.carried();
  out.carried = std::find(carried.begin(), carried.end(), true) != carried.end();
  for (std::size_t i = 0; i < D; ++i) {
    double scale = 0.0;
    bool any_nan = false;
    for (std::size_t g = 0; g < G; ++g)
      for (std::size_t a = 0; a < A; ++a) {
        const double v = analytic[(g * D + i) * A + a];
        if (std::isnan(v))
          any_nan = true;
        else if (std::abs(v) > scale)
          scale = std::abs(v);
      }
    if (any_nan) {
      out.error = std::numeric_limits<double>::quiet_NaN();
      break;
    }
    if (scale == 0.0) {
      for (std::size_t g = 0; g < G; ++g)
        for (std::size_t a = 0; a < A; ++a) CHECK(diff[(g * D + i) * A + a] == 0.0);
      continue;
    }
    for (std::size_t g = 0; g < G; ++g)
      for (std::size_t a = 0; a < A; ++a) {
        const double e = std::abs(diff[(g * D + i) * A + a] - analytic[(g * D + i) * A + a]) / scale;
        if (!(e <= out.error)) out.error = e;
      }
  }
  return out;
}

// The two routes, which share nothing here: the largest difference, relative to the largest derivative.
// Where the points of two carried positions move, some leave the order of the break-points, and differences of the
// moments by points say nothing.
comparison compare_routes(const fixture& f, int n_points) {
  const le::row_model m = le::build_row_model(f.spec, 2, 4);
  std::vector<std::vector<le::break_point_effect_mean_derivatives>> d;
  comparison out;
  std::size_t D = 0;
  for (const auto route : {le::break_point_route::merged_histories, le::break_point_route::weighted_points}) {
    le::break_point_subjects_options o;
    o.route = route;
    o.n_points = n_points;
    le::break_point_subjects<distribs> c(m, f.terms, f.laws, f.hyper, o);
    c.place_points(to_view(f.u));
    d.push_back(c.effect_mean_derivatives(to_view(f.u)));
    const auto carried = c.carried();
    out.carried = std::find(carried.begin(), carried.end(), true) != carried.end();
    D = c.effects().size();
  }
  double scale = 0.0, largest = 0.0;
  for (std::size_t i = 0; i < D; ++i)
    for (std::size_t g = 0; g < d[0].size(); ++g) {
      const std::size_t cols = d[0][g].entry.size();
      REQUIRE(d[0][g].entry == d[1][g].entry);
      for (std::size_t k = 0; k < cols; ++k) {
        const double e = std::abs(d[0][g].value[i * cols + k] - d[1][g].value[i * cols + k]);
        scale = std::max(scale, std::abs(d[0][g].value[i * cols + k]));
        REQUIRE(std::isfinite(e));
        largest = std::max(largest, e);
      }
    }
  out.error = largest / scale;
  return out;
}

}  // namespace break_point_mean_derivatives_test

using namespace break_point_mean_derivatives_test;

TEST_CASE("break_point_subjects: effect mean derivatives by merged histories" * doctest::test_suite("slow") *
          doctest::skip(on_device)) {
  for (const auto kind : {le::break_point_kind::slope, le::break_point_kind::jump})
    for (const int K : {1, 2})
      for (const bool fixed_change : {false, true}) {
        const bool last_empty = (K == 2) != fixed_change;
        const comparison d =
            compare(gaussian_model(kind, K, fixed_change, last_empty), le::break_point_route::merged_histories, 256, 0.05);
        MESSAGE("MEASURE histories kind " << static_cast<int>(kind) << " K " << K << " fixed " << fixed_change
                                          << " last_empty " << last_empty << " error " << d.error);
        CHECK(d.error < bound);
      }
}

TEST_CASE("break_point_subjects: effect mean derivatives by weighted points" * doctest::skip(on_device)) {
  for (const auto kind : {le::break_point_kind::slope, le::break_point_kind::jump})
    for (const int K : {1, 2})
      for (const bool fixed_change : {false, true}) {
        const bool last_empty = (K == 2) != fixed_change;
        if (kind == le::break_point_kind::slope && K == 2) continue;  // by the other route, below
        const comparison d = compare(gaussian_model(kind, K, fixed_change, last_empty), le::break_point_route::weighted_points,
                                     256, 0.05, kind == le::break_point_kind::slope ? 1e-5 : 1e-3);
        MESSAGE("MEASURE points kind " << static_cast<int>(kind) << " K " << K << " fixed " << fixed_change
                                       << " last_empty " << last_empty << " carried " << d.carried << " error "
                                       << d.error);
        CHECK(d.error < bound);
      }
}

TEST_CASE("break_point_subjects: effect mean derivatives with one covariance matrix" * doctest::skip(on_device)) {
  for (const auto route : {le::break_point_route::merged_histories, le::break_point_route::weighted_points}) {
    const comparison d = compare(one_covariance(le::break_point_kind::slope), route, 256, 0.05, 1e-5);
    MESSAGE("MEASURE one_covariance route " << static_cast<int>(route) << " carried " << d.carried << " error " << d.error);
    CHECK(d.error < bound);
  }
}

// The position and the change hardly vary among the subjects: their derivatives go through the rows.
TEST_CASE("break_point_subjects: effect mean derivatives of effects that hardly vary" * doctest::skip(on_device)) {
  for (const bool fixed_change : {false, true}) {
    fixture f = gaussian_model(le::break_point_kind::slope, 2, fixed_change);
    f.u[fixed_change ? 3 : 5] = std::log(0.1);
    f.u.back() = 4.6;
    const comparison d = compare_routes(f, 8192);
    MESSAGE("MEASURE routes, carried " << d.carried << " fixed " << fixed_change << " error " << d.error);
    CHECK(d.carried);
    CHECK(d.error < between_routes);
  }
}

TEST_CASE("break_point_subjects: effect mean derivatives of two changes of slope by both routes" * doctest::skip(on_device)) {
  for (const bool fixed_change : {false, true}) {
    const comparison d = compare_routes(gaussian_model(le::break_point_kind::slope, 2, fixed_change), 8192);
    MESSAGE("MEASURE routes, two changes, carried " << d.carried << " fixed " << fixed_change << " error " << d.error);
    CHECK(d.error < between_routes);
  }
}

TEST_CASE("break_point_subjects: effect mean derivatives with gamma effects and two terms" * doctest::skip(on_device)) {
  for (const double moved : {0.0, 0.05}) {
    const comparison d = compare(two_terms(), le::break_point_route::weighted_points, 256, moved);
    MESSAGE("MEASURE points, two terms, moved " << moved << " carried " << d.carried << " error " << d.error);
    CHECK(d.error < bound);
  }
}

TEST_CASE("break_point_subjects: effect mean derivatives by merged histories with a standard deviation at zero" *
          doctest::skip(on_device)) {
  const auto run_with = [](double log_sd) {
    fixture f = gaussian_model(le::break_point_kind::slope, 1);
    f.u[1] = log_sd;
    const le::row_model m = le::build_row_model(f.spec, 2, 4);
    le::break_point_subjects_options o;
    o.route = le::break_point_route::merged_histories;
    le::break_point_subjects<distribs> c(m, f.terms, f.laws, f.hyper, o);
    c.place_points(to_view(f.u));
    return c.effect_mean_derivatives(to_view(f.u));
  };
  const auto small = run_with(std::log(1e-9));
  const auto ref = run_with(std::log(1e-7));
  const std::size_t G = small.size();
  REQUIRE(G == ref.size());
  const std::size_t D = 4;
  for (std::size_t g = 0; g < G; ++g) {
    REQUIRE(small[g].entry == ref[g].entry);
    REQUIRE(small[g].value.size() == D * small[g].entry.size());
    for (const double v : small[g].value) CHECK(std::isfinite(v));
    for (const double v : ref[g].value) CHECK(std::isfinite(v));
  }
  double error = 0.0;
  for (std::size_t i = 0; i < D; ++i) {
    if (i == 2) continue;  // the change whose variance goes to zero
    double scale = 0.0;
    for (std::size_t g = 0; g < G; ++g) {
      const std::size_t cols = small[g].entry.size();
      for (std::size_t col = 0; col < cols; ++col) {
        const double v = small[g].value[i * cols + col];
        if (std::abs(v) > scale) scale = std::abs(v);
      }
    }
    REQUIRE(scale > 0.0);
    for (std::size_t g = 0; g < G; ++g) {
      const std::size_t cols = small[g].entry.size();
      for (std::size_t col = 0; col < cols; ++col) {
        const double e = std::abs(small[g].value[i * cols + col] - ref[g].value[i * cols + col]) / scale;
        if (!(e <= error)) error = e;
      }
    }
  }
  MESSAGE("MEASURE histories, near-zero sd, error " << error);
  CHECK(error < bound);
}

TEST_CASE("break_point_subjects: effect_mean_derivatives before place_points is refused" * doctest::skip(on_device)) {
  const fixture f = gaussian_model(le::break_point_kind::slope, 1);
  const le::row_model m = le::build_row_model(f.spec, 2, 4);
  le::break_point_subjects<distribs> c(m, f.terms, f.laws, f.hyper);
  CHECK_THROWS_AS(c.effect_mean_derivatives(to_view(f.u)), le::break_point_refusal);
}
