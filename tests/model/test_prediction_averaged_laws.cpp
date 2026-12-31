// predict() with non-Gaussian effects averaged over their law: Student t, logistic, Cauchy and gaussian2, against a
// quadrature written here and closed forms.
#include "prediction_error_reference.hpp"

#include <laplace/math/normal.hpp>

#include <cmath>
#include <limits>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

using namespace prediction_error_test;

namespace {

struct groups_data {
  lm::data_table table, more;
  numbers at{-0.7, 0.2, 0.9};
  explicit groups_data(const std::string& law, int levels = 40, int each = 8) {
    et::rng r(404);
    numbers y, x;
    std::vector<int> g;
    labels names;
    for (int k = 0; k < levels; ++k) {
      names.push_back("g" + std::to_string(k));
      const double a = 0.8 * r.norm(), b = 0.5 * a + 0.4 * r.norm();
      for (int i = 0; i < each; ++i) {
        const double v = 2.0 * r.unif() - 1.0, eta = 0.4 + a + (0.6 + b) * v;
        x.push_back(v), g.push_back(k);
        if (law == "gaussian1") y.push_back(eta + std::exp(-0.5 + 0.5 * b) * r.norm());
        else if (law == "bernoulli") y.push_back(r.unif() < 1.0 / (1.0 + std::exp(-eta)) ? 1.0 : 0.0);
        else {
          double count = 0.0;
          for (double t = -std::log(r.unif()); t < std::exp(eta); t -= std::log(r.unif())) ++count;
          y.push_back(count);
        }
      }
    }
    table.add_column("y", std::move(y)), table.add_column("x", std::move(x)), table.add_factor("g", std::move(g), names);
    more.add_column("x", at), more.add_factor("g", std::vector<int>{0, 0, 0}, {"new"});
  }
};

lm::fitted_model fit_with_law(const groups_data& d, const std::string& response, lm::distrib_description law) {
  lm::model_description m;
  m.response("y", lm::named_distrib(response));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g", {.law = std::move(law)});
  return lm::fit(m, d.table);
}

lm::result_table averaged_table(const lm::fitted_model& f, const lm::data_table& more,
                                std::vector<lm::predicted_quantity> quantities, bool standard_errors = false) {
  return f.predict(more, {.quantities = std::move(quantities),
                          .effects = lm::effect_reading::averaged_over_law,
                          .standard_errors = standard_errors});
}

lm::result_table centre(const lm::fitted_model& f, const lm::data_table& more,
                        std::vector<lm::predicted_quantity> quantities = both, bool standard_errors = false) {
  return f.predict(more, {.quantities = std::move(quantities),
                          .effects = lm::effect_reading::at_zero,
                          .standard_errors = standard_errors});
}

bool has_column(const lm::result_table& t, const std::string& name) {
  for (const auto& c : t.columns())
    if (c.name == name) return true;
  return false;
}

void check_drawn(const std::string& label, double value, double exact, double error) {
  CAPTURE(label);
  CAPTURE(value);
  CAPTURE(exact);
  CAPTURE(error);
  CHECK(std::isfinite(error));
  CHECK(error > 0.0);
  CHECK(std::fabs(value - exact) <= 4.5 * error);
}

// Trapezoidal rule over b = s sinh(u), u from -14 to 14 on 4001 points.
template <class H, class P>
double quadrature(double s, const H& h, const P& density) {
  constexpr int steps = 4000;
  constexpr double limit = 14.0, step = 2.0 * limit / steps;
  double sum = 0.0;
  for (int k = 0; k <= steps; ++k) {
    const double u = -limit + k * step;
    const double b = s * std::sinh(u);
    const double p = density(b);
    if (p == 0.0) continue;
    const double w = k == 0 || k == steps ? 0.5 : 1.0;
    sum += w * h(b) * p * s * std::cosh(u);
  }
  return sum * step;
}

double student_t_density(double b, double s, double nu) {
  const double z = b / s;
  const double log_c =
      std::lgamma(0.5 * (nu + 1.0)) - std::lgamma(0.5 * nu) - 0.5 * std::log(nu * std::numbers::pi) - std::log(s);
  return std::exp(log_c - 0.5 * (nu + 1.0) * std::log1p(z * z / nu));
}

double logistic_density(double b, double s) {
  const double z = std::fabs(b / s);
  if (z > 700.0) return 0.0;
  const double e = std::exp(-z);
  return e / (s * (1.0 + e) * (1.0 + e));
}

}  // namespace

TEST_CASE("averaged effects of a Student t law: an identity link") {
  const auto t_density = [](double b) { return student_t_density(b, 0.7, 6.0); };
  check_close("student_t density integral", quadrature(0.7, [](double) { return 1.0; }, t_density), 1.0, 1e-10);
  check_close("logistic density integral",
              quadrature(0.3, [](double) { return 1.0; }, [](double b) { return logistic_density(b, 0.3); }), 1.0, 1e-10);

  const groups_data d("gaussian1");
  const lm::fitted_model f = fit_with_law(d, "gaussian1", lm::named_distrib("student_t1").hold("sigma", 0.7).hold("nu", 6.0));
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table zero = centre(f, d.more, both, true);
  const lm::result_table p = averaged_table(f, d.more, {lm::predicted_parameters(), lm::predicted_probability_at_most(0.5)}, true);
  CHECK_FALSE(has_column(p, "sigma.simulation_error"));

  const double mu_se_exact = std::sqrt(0.7 * 0.7 * 6.0 / (6.0 - 2.0) / 4000.0);
  for (std::size_t i = 0; i < 3; ++i) {
    const double eta = zero.numbers("link(mu)")[i], sigma_y = zero.numbers("sigma")[i];

    const double mu_se = p.numbers("mu.simulation_error")[i];
    check_drawn("mu", p.numbers("mu")[i], eta, mu_se);
    CHECK(mu_se / mu_se_exact >= 0.8);
    CHECK(mu_se / mu_se_exact <= 1.25);

    const auto prob_fn = [&](double b) { return laplace::math::Phi((0.5 - eta - b) / sigma_y); };
    const double prob_exact = quadrature(0.7, prob_fn, t_density);
    const double prob_var = quadrature(
        0.7,
        [&](double b) {
          const double diff = prob_fn(b) - prob_exact;
          return diff * diff;
        },
        t_density);
    const double prob_se = p.numbers("probability(<=0.5).simulation_error")[i];
    const double prob_se_exact = std::sqrt(prob_var / 4000.0);
    check_drawn("probability(<=0.5)", p.numbers("probability(<=0.5)")[i], prob_exact, prob_se);
    CHECK(prob_se / prob_se_exact >= 0.8);
    CHECK(prob_se / prob_se_exact <= 1.25);

    CHECK(std::isnan(p.numbers("mu.standard_error")[i]));
    CHECK(p.text("no_error_because")[i].find("draws") != std::string::npos);
    check_close("sigma", p.numbers("sigma")[i], sigma_y, 1e-13);
    CHECK(std::isfinite(p.numbers("sigma.standard_error")[i]));
  }
}

TEST_CASE("averaged effects of a Student t law: a logit link") {
  const groups_data d("bernoulli");
  const lm::fitted_model f = fit_with_law(d, "bernoulli", lm::named_distrib("student_t1").hold("sigma", 0.7).hold("nu", 6.0));
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table zero = centre(f, d.more);
  const lm::result_table p = averaged_table(f, d.more, {lm::predicted_parameters()}, true);
  const auto t_density = [](double b) { return student_t_density(b, 0.7, 6.0); };
  for (std::size_t i = 0; i < 3; ++i) {
    const double eta = zero.numbers("link(mu)")[i];
    const double exact = quadrature(
        0.7,
        [&](double b) {
          const double t = eta + b;
          return t >= 0.0 ? 1.0 / (1.0 + std::exp(-t)) : std::exp(t) / (1.0 + std::exp(t));
        },
        t_density);
    check_drawn("mu", p.numbers("mu")[i], exact, p.numbers("mu.simulation_error")[i]);
    CHECK(p.text("no_error_because")[i].find("draws") != std::string::npos);
  }
}

TEST_CASE("averaged effects: means that are infinite or do not exist") {
  constexpr double inf = std::numeric_limits<double>::infinity();
  const groups_data dp("poisson");

  {
    const lm::fitted_model f = fit_with_law(dp, "poisson", lm::named_distrib("student_t1").hold("sigma", 0.7).hold("nu", 6.0));
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const lm::result_table zero = centre(f, dp.more);
    const lm::result_table p = averaged_table(
        f, dp.more, {lm::predicted_parameters(), lm::predicted_link_values(), lm::predicted_probability_at_most(2.0)}, true);
    const auto t_density = [](double b) { return student_t_density(b, 0.7, 6.0); };
    for (std::size_t i = 0; i < 3; ++i) {
      const double eta = zero.numbers("link(mu)")[i];
      CHECK(p.numbers("mu")[i] == inf);
      CHECK(std::isnan(p.numbers("mu.simulation_error")[i]));
      CHECK(p.text("no_error_because")[i].find("infinite") != std::string::npos);

      const double prob = p.numbers("probability(<=2)")[i];
      CHECK(std::isfinite(prob));
      const double prob_exact = quadrature(
          0.7,
          [&](double b) {
            if (eta + b > 700.0) return 0.0;
            const double m = std::exp(eta + b);
            return m > 700.0 ? 0.0 : std::exp(-m) * (1.0 + m + 0.5 * m * m);
          },
          t_density);
      check_drawn("probability(<=2)", prob, prob_exact, p.numbers("probability(<=2).simulation_error")[i]);

      CHECK(std::isfinite(p.numbers("link(mu)")[i]));
      check_drawn("link(mu)", p.numbers("link(mu)")[i], eta, p.numbers("link(mu).simulation_error")[i]);
    }
  }

  {
    const lm::fitted_model f = fit_with_law(dp, "poisson", lm::named_distrib("logistic").hold("sigma", 0.3));
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const lm::result_table zero = centre(f, dp.more);
    const lm::result_table p = averaged_table(f, dp.more, {lm::predicted_parameters()});
    for (std::size_t i = 0; i < 3; ++i) {
      const double eta = zero.numbers("link(mu)")[i];
      const double exact = std::exp(eta) * std::numbers::pi * 0.3 / std::sin(std::numbers::pi * 0.3);
      check_drawn("logistic 0.3 mu", p.numbers("mu")[i], exact, p.numbers("mu.simulation_error")[i]);
    }
  }

  {
    const lm::fitted_model f = fit_with_law(dp, "poisson", lm::named_distrib("logistic").hold("sigma", 0.6));
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const lm::result_table p = averaged_table(f, dp.more, {lm::predicted_parameters()});
    for (std::size_t i = 0; i < 3; ++i) {
      CHECK(std::isfinite(p.numbers("mu")[i]));
      CHECK(p.numbers("mu.simulation_error")[i] == inf);
    }
  }

  {
    const lm::fitted_model f = fit_with_law(dp, "poisson", lm::named_distrib("logistic").hold("sigma", 1.2));
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const lm::result_table p = averaged_table(f, dp.more, {lm::predicted_parameters()});
    for (std::size_t i = 0; i < 3; ++i) CHECK(p.numbers("mu")[i] == inf);
  }

  {
    const groups_data dg("gaussian1");
    const lm::fitted_model f = fit_with_law(dg, "gaussian1", lm::named_distrib("cauchy").hold("sigma", 0.5));
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const lm::result_table p = averaged_table(f, dg.more, {lm::predicted_parameters(), lm::predicted_probability_at_most(0.5)});
    for (std::size_t i = 0; i < 3; ++i) {
      CHECK(std::isnan(p.numbers("mu")[i]));
      CHECK(std::isfinite(p.numbers("probability(<=0.5)")[i]));
    }
  }
}

TEST_CASE("averaged effects: a Gaussian effect beside another law") {
  {
    const groups_data dg("gaussian1");
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") +
                        lm::random_term("g", {.law = lm::named_distrib("student_t1").hold("sigma", 0.7).hold("nu", 6.0)});
    m.parameter("sigma") =
        lm::intercept_term() + lm::random_term("g", {.law = lm::named_distrib("gaussian1").hold("sigma", 0.4)});
    const lm::fitted_model f = lm::fit(m, dg.table);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);

    const lm::result_table zero = centre(f, dg.more);
    const lm::result_table p = averaged_table(f, dg.more, {lm::predicted_parameters()}, true);
    CHECK_FALSE(has_column(p, "sigma.simulation_error"));
    for (std::size_t i = 0; i < 3; ++i) {
      check_close("sigma", p.numbers("sigma")[i], std::exp(zero.numbers("link(sigma)")[i] + 0.08), 1e-12);
      CHECK(std::isfinite(p.numbers("sigma.standard_error")[i]));
      check_drawn("mu", p.numbers("mu")[i], zero.numbers("link(mu)")[i], p.numbers("mu.simulation_error")[i]);
      CHECK(std::isnan(p.numbers("mu.standard_error")[i]));
    }
  }

  {
    const groups_data dp("poisson");
    const lm::fitted_model f = fit_with_law(dp, "poisson", lm::named_distrib("gaussian2").hold("v", 0.3));
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const lm::result_table zero = centre(f, dp.more);
    const lm::result_table p = averaged_table(f, dp.more, {lm::predicted_parameters()});
    for (std::size_t i = 0; i < 3; ++i)
      check_drawn("gaussian2 mu", p.numbers("mu")[i], std::exp(zero.numbers("link(mu)")[i] + 0.15),
                  p.numbers("mu.simulation_error")[i]);
  }
}

TEST_CASE("averaged effects: the same numbers at every call and for every level") {
  const groups_data d("gaussian1");
  const lm::fitted_model f = fit_with_law(d, "gaussian1", lm::named_distrib("student_t1").hold("sigma", 0.7).hold("nu", 6.0));
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const std::vector<lm::predicted_quantity> q{lm::predicted_parameters(), lm::predicted_probability_at_most(0.5)};
  const lm::result_table a = averaged_table(f, d.more, q), b = averaged_table(f, d.more, q);
  REQUIRE(a.columns().size() == b.columns().size());
  for (std::size_t k = 0; k < a.columns().size(); ++k) CHECK(a.columns()[k] == b.columns()[k]);

  lm::data_table levels;
  levels.add_column("x", numbers{0.2, 0.2});
  levels.add_factor("g", std::vector<int>{0, 1}, {"g3", "new"});
  const lm::result_table c = averaged_table(f, levels, q);
  for (const auto& col : c.columns()) {
    const numbers& v = c.numbers(col.name);
    REQUIRE(v.size() == 2);
    CHECK(v[0] == v[1]);
  }
}

TEST_CASE("averaged effects joined by a Student t copula: a mean that is infinite") {
  constexpr double inf = std::numeric_limits<double>::infinity();
  const groups_data dp("poisson");
  const numbers xs{-0.7, 0.0, 0.9};
  lm::data_table more;
  more.add_column("x", xs);
  more.add_factor("g", std::vector<int>{0, 0, 0}, {"new"});

  const auto fit_coupled = [&](lm::distrib_description law_b) {
    lm::model_description m;
    m.response("y", lm::named_distrib("poisson"));
    auto u = m.effects("u", {.by = "g"});
    u.coordinate("a", lm::named_distrib("gaussian1").hold("sigma", 0.3));
    u.coordinate("b", std::move(law_b));
    u.joined_by(lm::student_coupling(lm::unstructured_correlation()));
    u.hyper("nu") = lm::hold_value(4.0);
    u.hyper("correlation") = lm::hold_value(0.5);
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + u["a"] + u["b"] * lm::column("x");
    return lm::fit(m, dp.table);
  };

  {
    const lm::fitted_model f = fit_coupled(lm::named_distrib("student_t1").hold("sigma", 0.3).hold("nu", 4.0));
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const lm::result_table p = averaged_table(f, more, {lm::predicted_parameters()});
    for (std::size_t i = 0; i < xs.size(); ++i) {
      if (xs[i] != 0.0) CHECK(p.numbers("mu")[i] == inf);
      else CHECK(std::isfinite(p.numbers("mu")[i]));
    }
  }

  {
    const lm::fitted_model f = fit_coupled(lm::named_distrib("gaussian1").hold("sigma", 0.3));
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const lm::result_table zero = centre(f, more, {lm::predicted_parameters()});
    const lm::result_table p = averaged_table(f, more, {lm::predicted_parameters()});
    for (std::size_t i = 0; i < xs.size(); ++i) {
      CHECK(std::isfinite(p.numbers("mu")[i]));
      CHECK(p.numbers("mu")[i] > zero.numbers("mu")[i]);
    }
  }
}
