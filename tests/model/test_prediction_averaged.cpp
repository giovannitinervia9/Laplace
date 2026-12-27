// predict() with the effects averaged over their law: closed forms, an integral written here, and what is refused.
#include "prediction_error_reference.hpp"

#include <numbers>

using namespace prediction_error_test;

namespace {

const lm::prediction_request averaged{.quantities = both, .effects = lm::effect_reading::averaged_over_law};
const lm::prediction_request centre{.quantities = both, .effects = lm::effect_reading::at_zero, .standard_errors = true};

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
    // a level of the fit, and one that it does not have
    more.add_column("x", at), more.add_factor("g", std::vector<int>{0, 1, 1}, {"g3", "new"});
  }
};

lm::fitted_model lines_of(const groups_data& d, const std::string& law) {
  lm::model_description m;
  m.response("y", lm::named_distrib(law));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g", {"1", "x"});
  return lm::fit(m, d.table);
}

// of the effects at the value x of the slope's column, from the tables of the fit
double variance_at(const lm::fitted_model& f, double x) {
  const lm::result_table h = f.hyper_table(), c = f.correlation_table();
  const double a = h.numbers("estimate")[0], b = h.numbers("estimate")[1];
  return a * a + b * b * x * x + 2.0 * x * a * b * c.numbers("estimate")[0];
}

}  // namespace

TEST_CASE("averaged effects: the mean of a Poisson law") {
  const groups_data d("poisson");
  const lm::fitted_model f = lines_of(d, "poisson");
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  lm::prediction_request request = averaged;
  request.standard_errors = true;
  const lm::result_table p = f.predict(d.more, request), zero = f.predict(d.more, centre);
  CHECK(p.text("covariance")[0] == "conditional");
  for (std::size_t i = 0; i < 3; ++i) {
    const double v = variance_at(f, d.at[i]), eta = zero.numbers("link(mu)")[i];
    REQUIRE(v > 0.0);
    check_close("link", p.numbers("link(mu)")[i], eta, 1e-13);
    check_close("mean", p.numbers("mu")[i], std::exp(eta + 0.5 * v), 1e-12);
    const double error = f.predict(d.more, {.quantities = both, .effects = lm::effect_reading::at_zero, .covariance = conditional})
                             .numbers("link(mu).standard_error")[i];
    check_close("error of the link", p.numbers("link(mu).standard_error")[i], error, 1e-12);
    check_close("error of the mean", p.numbers("mu.standard_error")[i], std::exp(eta + 0.5 * v) * error, 1e-12);
    CHECK(p.text("no_error_because")[i].empty());
  }
}

TEST_CASE("averaged effects: a probability") {
  const groups_data d("bernoulli");
  const lm::fitted_model f = lines_of(d, "bernoulli");
  const lm::result_table p = f.predict(d.more, averaged), zero = f.predict(d.more, centre);
  for (std::size_t i = 0; i < 3; ++i) {
    const double s = std::sqrt(variance_at(f, d.at[i])), eta = zero.numbers("link(mu)")[i];
    double sum = 0.0;  // Simpson's rule on 4000 intervals
    for (int k = 0; k <= 4000; ++k) {
      const double z = -10.0 + 20.0 * k / 4000;
      sum += (k == 0 || k == 4000 ? 1.0 : k % 2 == 1 ? 4.0 : 2.0) * std::exp(-0.5 * z * z) / (1.0 + std::exp(-eta - s * z));
    }
    check_close("probability", p.numbers("mu")[i], sum * 20.0 / 4000 / 3.0 / std::sqrt(2.0 * std::numbers::pi), 1e-11);
  }
}

TEST_CASE("averaged effects: joint effects of a mean and of a scale") {
  const groups_data d("gaussian1");
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  auto b = m.effects("b", {.by = "g"}).coordinate("level").coordinate("scale");
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + b["level"];
  m.parameter("sigma") = lm::intercept_term() + b["scale"];
  const lm::fitted_model f = lm::fit(m, d.table);
  const lm::result_table p = f.predict(d.more, averaged), zero = f.predict(d.more, centre), h = f.hyper_table();
  const double sd = h.numbers("estimate")[1];
  REQUIRE(sd > 0.0);
  for (std::size_t i = 0; i < 3; ++i) {
    check_close("mu", p.numbers("mu")[i], zero.numbers("mu")[i], 1e-13);
    check_close("sigma", p.numbers("sigma")[i], std::exp(zero.numbers("link(sigma)")[i] + 0.5 * sd * sd), 1e-12);
  }
}

#ifdef LAPLACE_TEST_HAS_FORMULA
TEST_CASE("averaged effects: a curve with two random parameters is a mean over draws") {
  et::rng r(77);
  numbers y, x;
  std::vector<int> g;
  labels names;
  for (int k = 0; k < 30; ++k) {
    names.push_back("g" + std::to_string(k));
    const double a = 3.0 + 0.6 * r.norm(), b = 1.0 + 0.3 * r.norm();
    for (int i = 0; i < 12; ++i)
      g.push_back(k), x.push_back(2.0 * r.unif()), y.push_back(a * std::exp(-b * x.back()) + 0.1 * r.norm());
  }
  lm::data_table t, more;
  t.add_column("y", std::move(y)), t.add_column("x", std::move(x)), t.add_factor("g", std::move(g), names);
  const numbers times{0.0, 1.0, 2.0};
  more.add_column("x", times), more.add_factor("g", std::vector<int>{0, 0, 0}, {"new"});
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  const auto by_group = lm::intercept_term() + lm::random_term("g");
  m.parameter("mu") = lm::formula_term("a * exp(-b * x)", {{"a", by_group, lm::identity_map(), 3.0},
                                                           {"b", by_group, lm::identity_map(), 1.0}});
  const lm::fitted_model f = lm::fit(m, t);
  lm::prediction_request request = averaged;
  request.standard_errors = true;
  const lm::result_table p = f.predict(more, request), h = f.hyper_table();
  const double a = coefficient(f, "mu.a", "intercept"), b = coefficient(f, "mu.b", "intercept"), sd = h.numbers("estimate")[1];
  for (std::size_t i = 0; i < 3; ++i) {
    // a and b are independent
    const double at = times[i], exact = a * std::exp(-b * at + 0.5 * sd * sd * at * at);
    const double error = p.numbers("mu.simulation_error")[i];
    CHECK(error > 0.0);
    CHECK(error < 0.02 * std::fabs(exact));
    CHECK(std::fabs(p.numbers("mu")[i] - exact) <= 4.0 * error);
    CHECK(std::isnan(p.numbers("mu.standard_error")[i]));
    CHECK(p.text("no_error_because")[i].find("draws") != std::string::npos);
    CHECK_FALSE(std::isnan(p.numbers("sigma.standard_error")[i]));
  }
}
#endif

TEST_CASE("averaged effects: what is refused") {
  const groups_data d("gaussian1");
  const auto fitted = [&](const lm::random_term_options& law) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::random_term("g", law);
    return lm::fit(m, d.table);
  };
  const lm::fitted_model student = fitted({.law = lm::named_distrib("student_t1").hold("mu", 0.0).hold("nu", 6.0)});
  CHECK(error_of([&] { (void)student.predict(d.more, averaged); }).code() ==
        code::not_applicable);
  lm::prediction_request with_joint = averaged;
  with_joint.covariance = joint;
  CHECK(error_of([&] { (void)fitted({}).predict(d.more, with_joint); }).code() == code::not_applicable);
}
