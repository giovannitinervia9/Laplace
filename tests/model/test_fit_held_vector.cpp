// fit() with a parameter of a vector law held at a value, against the same value as an offset and against the log-density
// written out.
#include "fit_vector_common.hpp"
#include "held_common.hpp"

using namespace held_test;

namespace {

lm::model_description means_of(const fit_vector_test::vector_data& v) {
  lm::model_description m;
  m.response(v.names, lm::mvgaussian_distrib());
  return m;
}

held_fits compare(const std::string& what, const fit_vector_test::vector_data& v, const lm::distrib_description& law,
                  const std::vector<held_parameter>& p) {
  return compare_held(what, means_of(v), law, v.table, p, static_cast<std::size_t>(v.n),
                      {.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12});
}

}  // namespace

TEST_CASE("fit: a Student t law of two responses with its degrees of freedom held") {
  const auto v = fit_vector_test::sample(200, {1.0, 0.0, 0.5, 0.9}, 2, 211, true);
  const std::vector<held_parameter> nu{{"nu", 5.0, std::log(5.0)}};
  const held_fits f = compare("mvstudent, nu", v, lm::mvstudent_distrib(), nu);
  check_answers("mvstudent, nu", f, v.table, nu, 200, false);

  // the log-density at the estimates, with nu = 5
  const numbers& correlations = f.held.correlation_table().numbers("estimate");
  REQUIRE(correlations.size() == 1);
  const double sd_a = std::exp(fit_vector_test::free_value(f.held, "sd[a]")), sd_b = std::exp(fit_vector_test::free_value(f.held, "sd[b]"));
  const double m_a = fit_vector_test::free_value(f.held, "a.mu"), m_b = fit_vector_test::free_value(f.held, "b.mu");
  const double rho = correlations[0], rest = 1.0 - rho * rho;
  double sum = 0.0;
  for (std::size_t i = 0; i < 200; ++i) {
    const double a = (v.y[2 * i] - m_a) / sd_a, b = (v.y[2 * i + 1] - m_b) / sd_b;
    const double q = (a * a - 2.0 * rho * a * b + b * b) / rest;
    sum += -std::log(2.0 * std::numbers::pi * sd_a * sd_b * std::sqrt(rest)) - 3.5 * std::log1p(q / 5.0);
  }
  check_close("mvstudent, nu, log-density written out", f.held.conditional_log_likelihood(), sum, 1e-12);
}

TEST_CASE("fit: a number of the matrix of a vector law held") {
  const auto v = fit_vector_test::sample(200, {1.0, 0.0, 0.5, 0.9}, 2, 212);
  compare("mvgaussian, standard deviation", v, lm::mvgaussian_distrib(), {{"sd[a]", 1.2, std::log(1.2)}});
  compare("mvgaussian, correlation", v, lm::mvgaussian_distrib(), {{"correlation", 0.4, std::atanh(0.4)}});
  compare("mvgaussian2, location", v, lm::mvgaussian2_distrib(), {{"b.mu", -1.1, -1.1}});
}

TEST_CASE("fit: the shape of the vector power exponential held") {
  const auto v = fit_vector_test::sample(200, {1.0, 0.0, 0.5, 0.9}, 2, 213);
  const held_fits f = compare("mvpowerexp, beta", v, lm::mvpowerexp_distrib(), {{"beta", 1.0, 0.0}});
  // at beta = 1 it is the Gaussian law
  const auto g = lm::fit([&] {
    lm::model_description m;
    m.response(v.names, lm::mvgaussian_distrib());
    return m;
  }(), v.table, {.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12});
  check_close("mvpowerexp at 1, Gaussian law", f.held.conditional_log_likelihood(), g.conditional_log_likelihood(), 1e-12);
}
