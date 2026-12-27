// Restricted likelihood of break-point models: the models that are refused, what is done without a request, a search that does not settle.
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
      const std::string why = refusal(several_changes(K), route);
      if (K == 3 && route == histories) {  // refused before any criterion is looked at
        CHECK(says(why, "weighted_points"));
        continue;
      }
      CHECK(says(why, "This model has " + std::to_string(K) + " break-points"));
      CHECK(says(why, "Ask for break_point_criterion::maximum_likelihood."));
    }
}

TEST_CASE("a search of the restricted likelihood that does not settle" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  le::break_point_fit_options o;
  o.level_intervals = false;
  const fitted f(slopes(1001, 40, 0.35), histories, o);
  MESSAGE("MEASURE not settled: laplace_error=" << f.r.laplace_error << " log sd=" << f.r.estimate[3] << " |" << f.r.message);
  CHECK_FALSE(f.r.converged);
  CHECK_FALSE(f.r.settled);
  CHECK(f.r.criterion == le::break_point_criterion::restricted_likelihood);
  REQUIRE(f.r.maximum_likelihood != nullptr);
  CHECK(f.r.maximum_likelihood->converged);
  CHECK(says(f.r.message, "NOT converged."));
  CHECK(says(f.r.message, "did not settle"));
}

TEST_CASE("two break-points without a criterion asked for: the maximum likelihood, and the message says why" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  // Without the variances, which are held near their estimates, the fit is short.
  const problem p = several_changes(2);
  le::break_point_fit_options o;
  o.level_intervals = false;
  o.held = {{0, p.start[0]}, {1, p.start[1]}};
  const fitted f(p, le::break_point_route::automatic, o);
  o.criterion = le::break_point_criterion::maximum_likelihood;
  const fitted named(p, le::break_point_route::automatic, o);
  CHECK(f.r.converged);
  CHECK(f.r.criterion == le::break_point_criterion::maximum_likelihood);
  CHECK(f.r.route == histories);
  CHECK(f.r.integrated.empty());
  CHECK(f.r.estimate == named.r.estimate);
  CHECK(f.r.message == named.r.message + " The criterion is the maximum likelihood: the restricted likelihood is computed with one "
        "break-point and by merged histories only. This model has 2 break-points, and the second and third "
        "derivatives that the restricted likelihood needs are differences of the gradient, whose errors are known with one "
        "break-point only.");
}
