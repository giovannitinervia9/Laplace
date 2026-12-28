// The exact second derivatives of break_point_subjects against differences of its gradient.

#include "break_point_subjects_models.hpp"

#include <laplace/distrib/univariate_as_multivariate.hpp>
#include <laplace/penalty/independent_product_penalty.hpp>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace break_point_second_test {

using namespace break_point_subjects_test;

constexpr double bound = 1e-8;  // of the largest second derivative; 1.3e-9 measured, the error of the differences included

struct comparison {
  double error = 0.0, largest = 0.0;
};

// Differences of the fourth order.
comparison compare(const fixture& f) {
  const le::row_model m = le::build_row_model(f.spec, 2, 4);
  le::break_point_subjects_options o;
  o.route = le::break_point_route::merged_histories;
  le::break_point_subjects<distribs> c(m, f.terms, f.laws, f.hyper, o);
  c.place_points(to_view(f.u));
  const std::size_t A = f.u.size();
  host_vector H(A * A);
  REQUIRE(c.second_derivatives(to_view(f.u), H.data()));
  comparison out;
  for (const double v : H) out.largest = std::max(out.largest, std::abs(v));
  constexpr double h = 1e-3;
  for (std::size_t a = 0; a < A; ++a) {
    host_vector d(A, 0.0);
    for (const auto& [step, weight] : {std::pair{h, 8.0}, {-h, -8.0}, {2.0 * h, -1.0}, {-2.0 * h, 1.0}}) {
      host_vector w = f.u;
      w[a] += step;
      const lo::optimizer_vector g("g", A);
      REQUIRE(std::isfinite(c.value_gradient(to_view(w), g)));
      for (std::size_t b = 0; b < A; ++b) d[b] += weight * g(b) / (12.0 * h);
    }
    for (std::size_t b = 0; b < A; ++b) out.error = std::max(out.error, std::abs(d[b] - H[a * A + b]) / out.largest);
  }
  return out;
}

// The model with an explanatory variable in the mean and one in the logarithm of the standard deviation, one
// standard deviation for two effects of a penalty, and one for the laws of all the positions, read through its
// logarithm.
fixture wide(le::break_point_kind kind, int K, bool fixed_change) {
  fixture f = gaussian_model(kind, K, fixed_change);
  le::row_model_spec& s = f.spec;
  host_vector wave;
  for (const double z : f.z) wave.push_back(std::sin(3.0 * z));
  const int n_global = s.n_global;
  s.n_global += 2;  // the coordinates of the groups follow
  s.design.push_back(le::design_column(0, wave, n_global));
  s.design.push_back(le::design_column(1, f.z, n_global + 1));
  s.design[2] = le::design_group_effect(s, 0, host_vector(f.z.size(), 1.0), 0);
  s.design[3] = le::design_group_effect(s, 0, f.z, 1);
  using position = ld::univariate_as_multivariate<ld::gaussian1_distrib>;
  std::vector<int> linear{0, 1};
  if (!fixed_change)
    for (int k = 0; k < K; ++k) linear.push_back(2 + 2 * k);
  std::vector<int> source{0, 1, 1, 1};
  source.resize(linear.size());
  f.laws = {le::make_penalty_term(lpen::distrib_penalty<independent>{independent(lpd::diagonal_pdmat(static_cast<int>(linear.size())))},
                                  replicates(s, linear), source)};
  const host_vector c(f.u.begin() + static_cast<std::ptrdiff_t>(f.hyper.size()), f.u.end());
  f.hyper = {{}, {}, {lb::scalar_bijector{lb::scalar_bijector_map::log}}};
  f.u = {std::log(0.7), std::log(0.3), std::log(0.6)};
  for (int k = 0; k < K; ++k)
    f.laws.push_back(le::make_penalty_term(lpen::distrib_penalty<position>{position{}}, replicates(s, {fixed_change ? 2 + k : 3 + 2 * k}), {2}));
  f.u.insert(f.u.end(), c.begin(), c.end());
  f.u.insert(f.u.end(), {0.15, -0.04});
  return f;
}

}  // namespace break_point_second_test

using namespace break_point_second_test;

TEST_CASE("break_point_subjects: exact second derivatives with one break-point" * doctest::skip(on_device)) {
  for (const auto kind : {le::break_point_kind::slope, le::break_point_kind::jump})
    for (const bool fixed_change : {false, true}) {
      const comparison d = compare(wide(kind, 1, fixed_change));
      MESSAGE("MEASURE one kind " << static_cast<int>(kind) << " fixed " << fixed_change << " error " << d.error << " of " << d.largest);
      CHECK(d.error < bound);
    }
  const comparison d = compare(one_covariance(le::break_point_kind::slope));
  MESSAGE("MEASURE one covariance matrix, error " << d.error << " of " << d.largest);
  CHECK(d.error < bound);
}

TEST_CASE("break_point_subjects: exact second derivatives with two break-points" * doctest::skip(on_device)) {
  for (const auto kind : {le::break_point_kind::slope, le::break_point_kind::jump}) {
    const comparison d = compare(wide(kind, 2, kind == le::break_point_kind::jump));
    MESSAGE("MEASURE two kind " << static_cast<int>(kind) << " error " << d.error << " of " << d.largest);
    CHECK(d.error < bound);
  }
}

TEST_CASE("break_point_subjects: by weighted points there are no exact second derivatives" * doctest::skip(on_device)) {
  const fixture f = gaussian_model(le::break_point_kind::slope, 1);
  const le::row_model m = le::build_row_model(f.spec, 2, 4);
  le::break_point_subjects_options o;
  o.route = le::break_point_route::weighted_points;
  o.n_points = 64;
  le::break_point_subjects<distribs> c(m, f.terms, f.laws, f.hyper, o);
  host_vector H(f.u.size() * f.u.size(), 7.0);
  CHECK_FALSE(c.second_derivatives(to_view(f.u), H.data()));
  CHECK(H[0] == 7.0);
}
