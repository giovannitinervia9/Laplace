// Residuals of a Student t copula with continuous margins: each component from its margin, and the row from the scores.
#include "residual_reference.hpp"

#include <laplace/math/normal.hpp>
#include <laplace/math/student.hpp>

#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

using namespace residual_reference_test;

TEST_CASE("residuals of a copula: Student t coupling, with missing components") {
  constexpr std::size_t n = 300;
  et::rng r(51);
  numbers a, b, c;
  for (std::size_t i = 0; i < n; ++i) {
    const double scale = 1.0 / std::sqrt(-0.5 * std::log(r.unif() * r.unif()));  // a Student t with 4 degrees of freedom
    const double z1 = r.norm(), z2 = r.norm(), z3 = r.norm();
    const auto normal_score = [](double t) {
      return std::copysign(laplace::math::Phi_inv_logp(laplace::math::log_student_cdf(-std::fabs(t), 4.0)), t);
    };
    a.push_back(0.5 + normal_score(scale * z1));
    b.push_back(-0.7 * laplace::math::log_student_cdf(-scale * (0.6 * z1 + 0.8 * z2), 4.0));  // exponential
    c.push_back(2.0 + 1.5 * normal_score(scale * (0.48 * z1 + 0.64 * z2 + 0.6 * z3)));
    if (i % 3 == 0) c.back() = std::numeric_limits<double>::quiet_NaN();
    if (i % 30 == 0) b.back() = std::numeric_limits<double>::quiet_NaN();
  }
  lm::data_table t;
  t.add_column("a", numbers(a));
  t.add_column("b", numbers(b));
  t.add_column("c", numbers(c));
  const lm::distrib_description g = lm::named_distrib("gaussian1"), h = lm::named_distrib("gamma1");
  lm::model_description m;
  m.response({"a", "b", "c"}, lm::copula_distrib({g, h, g}, lm::student_coupling(lm::graph_correlation({{1, 2}, {1, 3}, {2, 3}}))));
  const lm::fitted_model f = fitted_columns(m, t, lm::missing_rule::keep_observed);

  const lm::result_table q = f.fitted_value_table({lm::predicted_parameters(), lm::predicted_mean(), lm::predicted_variance()});
  const lm::result_table res = f.residual_table();
  const numbers& correlation = f.correlation_table().numbers("estimate");
  const double nu = q.numbers("nu")[0], rho = correlation[0], r13 = correlation[1], r23 = correlation[2];
  for (std::size_t i = 0; i < n; ++i) {
    const double mu = q.numbers("a.mu")[i], s = q.numbers("a.sigma")[i];
    check_close("a", res.numbers("residual(a)")[i], (a[i] - mu) / s, 1e-12);
    CHECK(std::isnan(res.numbers("residual(b)")[i]) == std::isnan(b[i]));
    CHECK(std::isnan(res.numbers("residual(c)")[i]) == std::isnan(c[i]));
    CHECK(std::isfinite(res.numbers("joint")[i]));
    CHECK(res.text("no_joint_because")[i].empty());
    if (i >= 45 && i % 30 != 0) continue;  // the scores by integration take a hundredth of a second each
    const auto t_score = [&](double z) { return student_score(Phi(-std::fabs(z)), nu, z < 0.0); };
    const double za = t_score((a[i] - mu) / s);
    if (std::isnan(b[i])) {  // one component: the square of its score, whose law is that of its absolute value
      const double tail = 2.0 * Phi(-std::fabs((a[i] - mu) / s));
      check_close("joint of one", res.numbers("joint")[i], score(1.0 - tail, tail), 1e-9);
      continue;
    }
    const double zb = t_score(res.numbers("residual(b)")[i]);
    if (!std::isnan(c[i])) {
      const double zc = t_score(res.numbers("residual(c)")[i]);
      const double det = 1.0 + 2.0 * rho * r13 * r23 - rho * rho - r13 * r13 - r23 * r23;
      const double delta = ((1.0 - r23 * r23) * za * za + (1.0 - r13 * r13) * zb * zb + (1.0 - rho * rho) * zc * zc -
                            2.0 * (rho - r13 * r23) * za * zb - 2.0 * (r13 - rho * r23) * za * zc -
                            2.0 * (r23 - rho * r13) * zb * zc) / det;
      // the radius sqrt(nu) / tan(w^4) of three components has density proportional to cos^2 sin^(nu - 1)
      const auto area = [&](double top) {
        return simpson(0.0, std::pow(top, 0.25), 1500, [&](double w) {
          const double h = w * w * w * w;
          return w == 0.0 ? 0.0 : std::pow(std::sin(h), nu - 1.0) * std::cos(h) * std::cos(h) * 4.0 * w * w * w;
        });
      };
      const double above = area(std::atan2(std::sqrt(nu), std::sqrt(delta))) / area(0.5 * std::numbers::pi);
      check_close("joint of three", res.numbers("joint")[i], score(1.0 - above, above), 1e-8);
      continue;
    }
    const double l = -0.5 * nu * std::log1p((za * za - 2.0 * rho * za * zb + zb * zb) / (1.0 - rho * rho) / nu);
    check_close("joint of two", res.numbers("joint")[i], score(-std::expm1(l), std::exp(l)), 1e-8);
  }
  for (const char* name : {"residual(a)", "residual(b)", "residual(c)", "joint"}) {
    INFO(name);
    CHECK(kolmogorov(res.numbers(name)) < 1.95);
  }

  const lm::result_table response = f.residual_table(lm::residual_kind::response);
  const lm::result_table pearson = f.residual_table(lm::residual_kind::pearson);
  for (const auto& [name, y] : {std::pair{std::string("a"), &a}, std::pair{std::string("b"), &b}, std::pair{std::string("c"), &c}})
    for (std::size_t i = 0; i < n; ++i) {
      const double e = (*y)[i] - q.numbers("mean(" + name + ")")[i];
      if (std::isnan(e)) {
        CHECK(std::isnan(response.numbers("residual(" + name + ")")[i]));
        CHECK(std::isnan(pearson.numbers("residual(" + name + ")")[i]));
        continue;
      }
      check_close("response", response.numbers("residual(" + name + ")")[i], e, 1e-13);
      check_close("pearson", pearson.numbers("residual(" + name + ")")[i], e / std::sqrt(q.numbers("variance(" + name + ")")[i]), 1e-12);
    }
}
