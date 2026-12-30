// fit() with multivariate Student t random effects: against the univariate law, against the Laplace criterion computed
// by hand, and in the Gaussian limit and under the inverse parametrization.
#include "fit_common.hpp"

using namespace fit_test;

namespace {

// 40 groups of 6 rows, with heavy-tailed correlated random intercept and slope.
struct student_data {
  numbers y, x;
  std::vector<int> g;
  labels groups;
  lm::data_table table;

  student_data() {
    et::rng r(77);
    for (int k = 0; k < 40; ++k) {
      groups.push_back("g" + std::to_string(k));
      const double n1 = r.norm(), n2 = r.norm();
      double w = 0.0;
      for (int j = 0; j < 4; ++j) {
        const double z = r.norm();
        w += z * z;
      }
      w /= 4.0;
      const double t1 = n1 / std::sqrt(w), t2 = n2 / std::sqrt(w);
      const double a = 0.7 * t1, b = 0.4 * t1 + 0.4 * t2;
      for (int m = 0; m < 6; ++m) {
        const double xi = r.norm();
        x.push_back(xi);
        g.push_back(k);
        y.push_back(1.0 + a + (0.5 + b) * xi + 0.5 * r.norm());
      }
    }
    table.add_column("y", y);
    table.add_column("x", x);
    table.add_factor("g", g, groups);
  }
};

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};

double hyper(const lm::fitted_model& f, const std::string& name, const std::string& column = "estimate") {
  const auto& t = f.hyper_table();
  return t.numbers(column)[row_of(t, {{"name", name}})];
}

lm::model_description two_effects_model(lm::distrib_description law) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                      lm::random_term("g", {"1", "x"}, {.law = std::move(law)});
  return m;
}

}  // namespace

TEST_CASE("fit: a Student t of one effect is the law of one number") {
  const student_data d;
  const auto make = [](lm::distrib_description law) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g", {.law = std::move(law)});
    return m;
  };
  const lm::fitted_model f_mv = lm::fit(make(lm::mvstudent_distrib()), d.table, tight);
  const lm::fitted_model f_u = lm::fit(make(lm::named_distrib("student_t1")), d.table, tight);

  CHECK(f_mv.certificate().state == lm::certificate_state::converged);
  CHECK(f_u.certificate().state == lm::certificate_state::converged);
  check_close("criterion", f_mv.criterion().value, f_u.criterion().value, 1e-10);
  check_close("nu", hyper(f_mv, "nu"), hyper(f_u, "nu"), 1e-5);
  check_close("scale", hyper(f_mv, "sd[1]"), hyper(f_u, "sigma"), 1e-5);
  check_close("x", coefficient(f_mv, "mu", "x"), coefficient(f_u, "mu", "x"), 1e-7);
}

TEST_CASE("fit: the Laplace criterion of two Student t effects, by hand") {
  const student_data d;
  const lm::fitted_model f = lm::fit(two_effects_model(lm::mvstudent_distrib()), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double intercept = coefficient(f, "mu", "intercept");
  const double slope = coefficient(f, "mu", "x");
  const double s1 = hyper(f, "sd[1]");
  const double s2 = hyper(f, "sd[x]");
  const double r = f.correlation_table().numbers("estimate")[0];
  const double nu = hyper(f, "nu");
  const double sigma = constant(f, "sigma");

  const double pi = std::acos(-1.0);
  const double inv_s2 = 1.0 / (sigma * sigma);
  const double obs_const = std::log(sigma) + 0.5 * std::log(2.0 * pi);
  const double one_minus_r2 = 1.0 - r * r;
  const double det_s = s1 * s1 * s2 * s2 * one_minus_r2;
  const double p11 = 1.0 / (s1 * s1 * one_minus_r2);
  const double p12 = -r / (s1 * s2 * one_minus_r2);
  const double p22 = 1.0 / (s2 * s2 * one_minus_r2);
  const double prior_const =
      std::lgamma(0.5 * (nu + 2.0)) - std::lgamma(0.5 * nu) - std::log(nu * pi) - 0.5 * std::log(det_s);

  double criterion_by_hand = 0.0;
  for (int k = 0; k < 40; ++k) {
    const std::size_t begin = static_cast<std::size_t>(k) * 6;
    const std::size_t end = begin + 6;

    const auto eval = [&](double b1, double b2, double& g1, double& g2, double& h11, double& h12, double& h22) {
      double h = 0.0;
      g1 = 0.0;
      g2 = 0.0;
      h11 = 0.0;
      h12 = 0.0;
      h22 = 0.0;
      for (std::size_t i = begin; i < end; ++i) {
        const double xi = d.x[i];
        const double e = d.y[i] - (intercept + slope * xi) - b1 - b2 * xi;
        h += 0.5 * e * e * inv_s2 + obs_const;
        g1 -= e * inv_s2;
        g2 -= e * xi * inv_s2;
        h11 += inv_s2;
        h12 += xi * inv_s2;
        h22 += xi * xi * inv_s2;
      }
      const double v1 = p11 * b1 + p12 * b2;
      const double v2 = p12 * b1 + p22 * b2;
      const double q = b1 * v1 + b2 * v2;
      const double log_t = prior_const - 0.5 * (nu + 2.0) * std::log1p(q / nu);
      const double c = (nu + 2.0) / (nu + q);
      const double d2 = 2.0 * c / (nu + q);
      h -= log_t;
      g1 += c * v1;
      g2 += c * v2;
      h11 += c * p11 - d2 * v1 * v1;
      h12 += c * p12 - d2 * v1 * v2;
      h22 += c * p22 - d2 * v2 * v2;
      return h;
    };

    double b1 = 0.0, b2 = 0.0;
    double g1 = 0.0, g2 = 0.0, h11 = 0.0, h12 = 0.0, h22 = 0.0;
    double h = eval(b1, b2, g1, g2, h11, h12, h22);
    for (int iter = 0; iter < 50; ++iter) {
      if (std::hypot(g1, g2) <= 1e-12) break;
      const double det = h11 * h22 - h12 * h12;
      double d1 = g1, d2 = g2;
      if (h11 > 0.0 && det > 0.0) {
        d1 = (h22 * g1 - h12 * g2) / det;
        d2 = (-h12 * g1 + h11 * g2) / det;
      }
      if (g1 * d1 + g2 * d2 <= 0.0) {
        d1 = g1;
        d2 = g2;
      }
      double step = 1.0;
      double next_h = h;
      for (int ls = 0; ls < 40; ++ls) {
        double tg1 = 0.0, tg2 = 0.0, th11 = 0.0, th12 = 0.0, th22 = 0.0;
        next_h = eval(b1 - step * d1, b2 - step * d2, tg1, tg2, th11, th12, th22);
        if (next_h <= h + 1e-13 * std::fabs(h)) break;  // near the minimum the decrease is below the rounding of h
        step *= 0.5;
      }
      b1 -= step * d1;
      b2 -= step * d2;
      h = eval(b1, b2, g1, g2, h11, h12, h22);
      if (std::hypot(step * d1, step * d2) <= 1e-13 && std::hypot(g1, g2) <= 1e-11) break;
    }
    const double det_h = h11 * h22 - h12 * h12;
    REQUIRE(std::hypot(g1, g2) <= 1e-10);
    REQUIRE(det_h > 0.0);
    criterion_by_hand += h + 0.5 * std::log(det_h) - std::log(2.0 * pi);
  }

  check_close("Laplace criterion", criterion_by_hand, f.criterion().value, 1e-9);
}

TEST_CASE("fit: many degrees of freedom give the Gaussian law") {
  const student_data d;
  const lm::fitted_model f_t = lm::fit(two_effects_model(lm::mvstudent_distrib().hold("nu", 1e9)), d.table, tight);
  const lm::fitted_model f_g = lm::fit(two_effects_model(lm::mvgaussian_distrib()), d.table, tight);

  CHECK(f_t.certificate().state == lm::certificate_state::converged);
  CHECK(f_g.certificate().state == lm::certificate_state::converged);
  check_close("criterion", f_t.criterion().value, f_g.criterion().value, 1e-6);
  check_close("sd[1]", hyper(f_t, "sd[1]"), hyper(f_g, "sd[1]"), 1e-5);
  check_close("sd[x]", hyper(f_t, "sd[x]"), hyper(f_g, "sd[x]"), 1e-5);
  check_close("correlation", f_t.correlation_table().numbers("estimate")[0], f_g.correlation_table().numbers("estimate")[0],
              1e-5);

  const lm::fitted_model f_t2 =
      lm::fit(two_effects_model(lm::mvstudent2_distrib(lm::unstructured_structure()).hold("nu", 4.0)), d.table, tight);
  const lm::fitted_model f_t1 =
      lm::fit(two_effects_model(lm::mvstudent_distrib(lm::unstructured_structure()).hold("nu", 4.0)), d.table, tight);

  CHECK(f_t2.certificate().state == lm::certificate_state::converged);
  CHECK(f_t1.certificate().state == lm::certificate_state::converged);
  check_close("mvstudent2 against mvstudent criterion", f_t2.criterion().value, f_t1.criterion().value, 1e-8);
}
