// Quantile residuals of the vector laws: each component and the row, against closed forms and integrals of the densities.
#include "residual_reference.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <string>

using namespace residual_reference_test;

namespace {

constexpr double closed_bound = 1e-11;
constexpr double integral_bound = 1e-9;
constexpr double kolmogorov_bound = 1.95;

enum class mixing { none, student, powerexp };

struct pair_data {
  numbers x, y1, y2;
  lm::data_table table;
};

// y1 = 1 + s1 z1, y2 = -0.5 + 0.5 x + s2 z2 with correlation tanh(0.2 + 0.6 x) of the scales; the radius of a Student t
// with 1.5 degrees of freedom, or of a power exponential of shape 1/2
pair_data draw_pairs(int n, mixing kind, std::uint64_t seed) {
  et::rng r(seed);
  pair_data out;
  for (int i = 0; i < n; ++i) {
    const double x = 2.0 * r.unif() - 1.0, rho = std::tanh(0.2 + 0.6 * x);
    double z1 = r.norm(), z2 = r.norm();
    if (kind == mixing::student) {
      // chi-squared(3/2) = 2 Gamma(3/4), by rejection from a Weibull-like proposal (Ahrens and Dieter)
      double g = 0.0;
      for (constexpr double a = 0.75, b = 1.0 + a / std::numbers::e;;) {
        const double p = b * r.unif();
        g = p <= 1.0 ? std::pow(p, 1.0 / a) : -std::log((b - p) / a);
        if (r.unif() <= (p <= 1.0 ? std::exp(-g) : std::pow(g, a - 1.0))) break;
      }
      const double scale = std::sqrt(1.5 / (2.0 * g));
      z1 *= scale, z2 *= scale;
    } else if (kind == mixing::powerexp) {
      const double w = -std::log(r.unif() * r.unif());  // radius / 2 ~ Gamma(2, 1)
      const double scale = 2.0 * w / std::hypot(z1, z2);
      z1 *= scale, z2 *= scale;
    }
    out.x.push_back(x);
    out.y1.push_back(1.0 + 0.8 * z1);
    out.y2.push_back(-0.5 + 0.5 * x + 1.5 * (rho * z1 + std::sqrt(1.0 - rho * rho) * z2));
  }
  out.table.add_column("x", numbers(out.x));
  out.table.add_column("y1", numbers(out.y1));
  out.table.add_column("y2", numbers(out.y2));
  return out;
}

lm::fitted_model fitted_pairs(const pair_data& v, const lm::distrib_description& law, bool equation = true) {
  lm::model_description m;
  m.response(lm::column_response({"y1", "y2"}), law);
  m.parameter("y2.mu") = lm::intercept_term() + lm::linear_term("x");
  if (equation) m.parameter("correlation") = lm::intercept_term() + lm::linear_term("x");
  lm::fitted_model f = lm::fit(m, v.table, {.method = lm::fit_method::penalized_likelihood});
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  return f;
}

struct standardized {
  numbers z1, z2, delta;
};

// From the coefficients of the fit
standardized standardize(const lm::fitted_model& f, const pair_data& v) {
  const auto at = [&](const char* name, const char* part = "intercept") { return coefficient(f, name, part); };
  const double s1 = std::exp(at("sd[y1]")), s2 = std::exp(at("sd[y2]"));
  standardized out;
  for (std::size_t i = 0; i < v.x.size(); ++i) {
    const double rho = std::tanh(at("correlation") + at("correlation", "x") * v.x[i]);
    const double a = (v.y1[i] - at("y1.mu")) / s1, b = (v.y2[i] - at("y2.mu") - at("y2.mu", "x") * v.x[i]) / s2;
    out.z1.push_back(a), out.z2.push_back(b);
    out.delta.push_back((a * a - 2.0 * rho * a * b + b * b) / (1.0 - rho * rho));
  }
  return out;
}

void check_samples(const lm::result_table& t) {
  for (const char* name : {"residual(y1)", "residual(y2)", "joint"}) {
    CAPTURE(name);
    CHECK(kolmogorov(t.numbers(name)) < kolmogorov_bound);
  }
}

}  // namespace

TEST_CASE("residuals of a vector: Gaussian with an equation of the correlation") {
  const pair_data v = draw_pairs(400, mixing::none, 41);
  const lm::fitted_model f = fitted_pairs(v, lm::mvgaussian_distrib());
  const standardized s = standardize(f, v);
  const lm::result_table t = f.residual_table();
  REQUIRE(t.columns().size() == 4);
  CHECK(t.columns()[0].name == "residual(y1)");
  CHECK(t.columns()[1].name == "residual(y2)");
  CHECK(t.columns()[2].name == "joint");
  CHECK(t.columns()[3].name == "no_joint_because");
  for (std::size_t i = 0; i < v.x.size(); ++i) {
    check_close("y1", t.numbers("residual(y1)")[i], s.z1[i], closed_bound);
    check_close("y2", t.numbers("residual(y2)")[i], s.z2[i], closed_bound);
    const double above = std::exp(-0.5 * s.delta[i]);  // chi-squared with two degrees of freedom
    check_close("joint", t.numbers("joint")[i], score(-std::expm1(-0.5 * s.delta[i]), above), closed_bound);
    CHECK(t.text("no_joint_because")[i].empty());
  }
  check_samples(t);

  // the form of the precision is the same law
  const lm::fitted_model g = fitted_pairs(v, lm::mvgaussian2_distrib(), false);
  const lm::fitted_model h = fitted_pairs(v, lm::mvgaussian_distrib(), false);
  const lm::result_table a = g.residual_table(), b = h.residual_table();
  for (const char* name : {"residual(y1)", "residual(y2)", "joint"})
    for (std::size_t i = 0; i < v.x.size(); ++i) check_close(name, a.numbers(name)[i], b.numbers(name)[i], 1e-7);
}

TEST_CASE("residuals of a vector: Student t with fewer than two degrees of freedom") {
  const pair_data v = draw_pairs(400, mixing::student, 42);
  const lm::fitted_model f = fitted_pairs(v, lm::mvstudent_distrib());
  const double nu = std::exp(coefficient(f, "nu", "intercept"));
  CHECK(nu < 2.0);
  const standardized s = standardize(f, v);
  const lm::result_table t = f.residual_table();
  for (std::size_t i = 0; i < v.x.size(); ++i) {
    check_close("y1", t.numbers("residual(y1)")[i], signed_score(student_tail(std::fabs(s.z1[i]), nu), s.z1[i]), integral_bound);
    check_close("y2", t.numbers("residual(y2)")[i], signed_score(student_tail(std::fabs(s.z2[i]), nu), s.z2[i]), integral_bound);
    const double l = -0.5 * nu * std::log1p(s.delta[i] / nu);  // log P(F(2, nu) > delta / 2)
    check_close("joint", t.numbers("joint")[i], score(-std::expm1(l), std::exp(l)), closed_bound);
  }
  check_samples(t);
}

TEST_CASE("residuals of a vector: power exponential") {
  const pair_data v = draw_pairs(400, mixing::powerexp, 43);
  const lm::fitted_model f = fitted_pairs(v, lm::mvpowerexp_distrib());
  const double beta = std::exp(coefficient(f, "beta", "intercept"));
  const standardized s = standardize(f, v);
  const lm::result_table t = f.residual_table();
  // the radius r has density proportional to r exp(-r^(2 beta) / 2), and r = e^h
  const double far = std::log(200.0) / (2.0 * beta);
  const auto radius = [&](double h) { return std::exp(2.0 * h - 0.5 * std::exp(2.0 * beta * h)); };
  const double all = simpson(-20.0, far, 4000, radius);
  for (std::size_t i = 0; i < v.x.size(); ++i) {
    const double from = 0.5 * std::log(s.delta[i]);
    const double above = simpson(from, far, 2000, radius) / all;
    check_close("joint", t.numbers("joint")[i], score(1.0 - above, above), integral_bound);
    for (const auto& [name, z] : {std::pair{"residual(y1)", s.z1[i]}, std::pair{"residual(y2)", s.z2[i]}}) {
      // P(r cos(angle) > c) is acos(c / r) / pi given r; r = c e^(w^2)
      const double c = std::fabs(z), log_c = std::log(c);
      const double tail = simpson(0.0, std::sqrt(far - log_c), 2000, [&](double w) {
        return 2.0 * w * radius(log_c + w * w) * std::acos(std::exp(-w * w)) / std::numbers::pi;
      });
      check_close(name, t.numbers(name)[i], signed_score(tail / all, z), integral_bound);
    }
  }
  check_samples(t);
}

TEST_CASE("residuals of a vector: a diagonal matrix, and a row that the fit leaves out") {
  pair_data v = draw_pairs(80, mixing::none, 44);
  v.y1[7] = v.y2[7] = std::numeric_limits<double>::quiet_NaN();
  lm::data_table t;
  t.add_column("y1", numbers(v.y1));
  t.add_column("y2", numbers(v.y2));
  lm::model_description m;
  m.response(lm::column_response({"y1", "y2"}), lm::mvgaussian_distrib(lm::diagonal_structure()));
  const lm::fitted_model f = lm::fit(m, t, {.method = lm::fit_method::penalized_likelihood, .missing = lm::missing_rule::drop_rows});
  const lm::result_table r = f.residual_table();
  REQUIRE(r.row_count() == 80);
  for (std::size_t i = 0; i < 80; ++i) {
    const double a = r.numbers("residual(y1)")[i], b = r.numbers("residual(y2)")[i];
    if (i == 7) {
      CHECK(std::isnan(a));
      CHECK(std::isnan(b));
      CHECK(std::isnan(r.numbers("joint")[i]));
      CHECK(r.text("no_joint_because")[i] == "the row is not in the fit");
      continue;
    }
    const double q = 0.5 * (a * a + b * b);
    check_close("joint", r.numbers("joint")[i], score(-std::expm1(-q), std::exp(-q)), closed_bound);
  }
}
