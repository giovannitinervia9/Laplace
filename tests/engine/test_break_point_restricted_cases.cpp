// Restricted likelihood of break-point models: the models that are refused, what is done without a request, an end that is not used.
#include "break_point_slopes.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

using namespace break_point_slopes_test;

namespace {

// 10 subjects of 18 units with changes of slope of 1 near 3 and 7, fitted with K changes of slope.
problem several_changes(int K) {
  problem p = slopes(1002, 10, 0.0);
  std::mt19937_64 gen(77);
  const auto normal = [&]() { return laplace::math::Phi_inv((static_cast<double>(gen() >> 11) + 0.5) * 0x1.0p-53); };
  const auto& z = p.terms[0].z;
  for (std::size_t i = 0, g = 0; g < 10; ++g) {
    const double b0 = 1.0 + 0.4 * normal(), one = 3.0 + 0.3 * normal(), two = 7.0 + 0.3 * normal();
    for (int j = 0; j < 18; ++j, ++i)
      p.spec.y[i] = b0 + std::max(z[i] - one, 0.0) + std::max(z[i] - two, 0.0) + 0.3 * normal();
  }
  auto& t = p.terms[0];
  t.n_break_points = K;
  t.group_effect = {-1, 2, -1, 3};
  t.constants = {{0, 3, {}}, {1, 4, {}}, {2, 3, {}}, {3, 2, {}}};
  if (K == 3) {  // the third position takes the effect that is the slope of the subject
    t.group_effect.insert(t.group_effect.end(), {-1, 1});
    t.constants.push_back({4, 3, {}});
    t.constants.push_back({5, 2, {}});
    p.spec.design.erase(p.spec.design.begin() + 3);
  }
  p.laws[0].theta_source = {0, 1, -1, -1};
  p.laws[0].theta_value[2] = p.laws[0].theta_value[3] = 0.3;
  p.n_hyperparameters = 2;
  p.start = {std::log(0.4), std::log(0.1), 1.0, 0.0, 7.0, 1.0, 3.0, std::log(0.3)};
  return p;
}

std::string refusal(const problem& p, le::break_point_route route) {
  le::break_point_fit_options o;
  o.criterion = le::break_point_criterion::restricted_likelihood;
  o.level_intervals = false;
  try {
    const fitted f(p, route, o);
  } catch (const le::break_point_refusal& e) {
    MESSAGE("MEASURE refusal: " << std::string(e.what()));
    return e.what();
  }
  return "";
}

}  // namespace

TEST_CASE("the restricted likelihood asked for by name of models that it does not take" * doctest::skip(on_device)) {
  const std::string by_points = refusal(slopes(1023, 40, 0.35), points);
  CHECK(says(by_points, "This model goes by weighted points"));
  CHECK(says(by_points, "standard deviation of a position is small"));
  CHECK(says(by_points, "Ask for break_point_criterion::maximum_likelihood."));
  for (const int K : {2, 3})
    for (const auto route : {points, histories, le::break_point_route::automatic}) {
      if (K == 2 && route != points) continue;  // computed
      const std::string why = refusal(several_changes(K), route);
      if (K == 3 && route == histories) {  // refused before any criterion is looked at
        CHECK(says(why, "weighted_points"));
        continue;
      }
      CHECK(says(why, "This model goes by weighted points"));
      CHECK(says(why, "Ask for break_point_criterion::maximum_likelihood."));
    }
}

TEST_CASE("an end of the restricted likelihood where the approximation is far off is not the fit" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  le::break_point_fit_options o;
  o.level_intervals = false;
  const problem p = slopes(1001, 40, 0.35);
  const fitted f(p, histories, o);
  MESSAGE("MEASURE far off: laplace_error=" << f.r.laplace_error << " log sd=" << f.r.estimate[3] << " |" << f.r.message);
  CHECK_FALSE(f.r.converged);
  CHECK(std::abs(f.r.laplace_error) > 0.5);
  CHECK(f.r.laplace_draws > 0);
  CHECK(f.r.criterion == le::break_point_criterion::maximum_likelihood);
  CHECK(f.r.maximum_likelihood == nullptr);
  CHECK(f.r.search_ends.size() == 2);
  CHECK(says(f.r.message, "NOT converged."));
  CHECK(says(f.r.message, "above the limit of 0.5. The estimates are those of maximum likelihood"));
  o.criterion = le::break_point_criterion::maximum_likelihood;
  const fitted ml(p, histories, o);
  CHECK(ml.r.converged);
  CHECK(f.r.estimate == ml.r.estimate);
}

TEST_CASE("by weighted points without a criterion asked for: the maximum likelihood, and the message says why" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  // With the variances held and few points the fit is short.
  const problem p = several_changes(2);
  le::break_point_fit_options o;
  o.level_intervals = false;
  o.held = {{0, p.start[0]}, {1, p.start[1]}};
  o.search_points = 64;
  o.first_points = o.last_points = o.max_points = 256;
  const fitted f(p, points, o);
  CHECK(f.r.criterion == le::break_point_criterion::maximum_likelihood);
  CHECK(f.r.integrated.empty());
  CHECK(says(f.r.message, "The criterion is the maximum likelihood: the restricted likelihood is computed by merged histories only. "
                          "This model goes by weighted points"));
}

TEST_CASE("two break-points without a criterion asked for: the restricted likelihood, and its gradient" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  const problem p = several_changes(2);
  le::break_point_fit_options o;
  o.level_intervals = false;
  o.held = {{0, p.start[0]}, {1, p.start[1]}};
  fitted f(p, le::break_point_route::automatic, o);
  MESSAGE("MEASURE two break-points: " << f.r.criterion_value << " laplace_error=" << f.r.laplace_error << " |" << f.r.message);
  CHECK(f.r.converged);
  CHECK(f.r.route == histories);
  CHECK(f.r.criterion == le::break_point_criterion::restricted_likelihood);
  REQUIRE(!f.r.integrated.empty());

  // Every entry that is not integrated, the held variances too, away from the estimate.
  const int H0 = f.c.n_hyperparameters();
  std::vector<int> I, O;
  for (const int q : f.r.integrated) I.push_back(H0 + q);
  for (int a = 0; a < f.c.n_outer(); ++a)
    if (std::find(I.begin(), I.end(), a) == I.end()) O.push_back(a);
  host_vector u = f.r.estimate, theta, g, other;
  for (std::size_t i = 0; i < O.size(); ++i) theta.push_back(u[static_cast<std::size_t>(O[i])] += i % 2 == 0 ? 0.1 : -0.1);
  f.c.place_points(search::view(u));
  le::detail_break_point_restricted::restricted_likelihood<distribs> rl(f.c, I, O, 0.25);
  REQUIRE(rl.begin(u));
  REQUIRE(std::isfinite(rl.value_gradient(theta, g)));
  constexpr double h = 1e-4;
  for (std::size_t i = 0; i < O.size(); ++i) {
    host_vector up = theta, down = theta;
    up[i] += h;
    down[i] -= h;
    const double d = (rl.value_gradient(up, other) - rl.value_gradient(down, other)) / (2.0 * h);
    MESSAGE("MEASURE two break-points, gradient entry " << O[i] << ": " << g[i] << " error " << std::abs(g[i] - d));
    CHECK(std::abs(g[i] - d) < 1e-4);
  }
  const double second = curvature_error(rl, theta);
  MESSAGE("MEASURE two break-points, second derivatives: " << second);
  CHECK(second < 1e-5);
}
