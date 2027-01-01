// likelihood_ratio_test() of models with break-points of each subject, against the likelihood in closed form of a jump at a
// random position.
#include "on_device.hpp"
#include "break_point_exact.hpp"
#include "fit_common.hpp"

#include <laplace/model/fit_comparison.hpp>

#include <cmath>
#include <numbers>
#include <string>
#include <utility>

using namespace fit_test;
using namespace break_point_exact;

namespace {

struct data {
  jump_data jumps;
  lm::data_table table;
  lm::model_description model;
};

const data& small() {
  static const data d = [] {
    jump_data j = simulate_jumps(
        24, 10, 201, [](et::rng& r, double eta) { return eta + 0.6 * r.norm(); }, 1.0, 1.5, 5.0, 1.0);
    lm::data_table t = table_of(j);
    return data{std::move(j), std::move(t), jump_model(lm::named_distrib("gaussian1"))};
  }();
  return d;
}

double gaussian_log_density(double y, double eta, double other) {
  const double sigma = std::exp(other);
  const double z = (y - eta) / sigma;
  return -other - 0.5 * std::log(2.0 * std::numbers::pi) - 0.5 * z * z;
}

lm::model_description model_with(lm::term_sum change, lm::term_sum position) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() +
                      lm::break_point_term("z", {.kind = lm::jump_change}).change(std::move(change)).position(std::move(position));
  return m;
}
lm::term_sum one() { return lm::intercept_term(); }

}  // namespace

TEST_CASE("likelihood ratio test: a position held at a value, against the closed form" * doctest::skip(on_device)) {
  const data& d = small();
  const lm::fitted_model smaller = lm::fit(model_with(one(), lm::intercept_term().hold(5.2) + lm::random_term("id")), d.table);
  const lm::fitted_model larger = lm::fit(model_with(one(), one() + lm::random_term("id")), d.table);
  CAPTURE(smaller.certificate().reason);
  REQUIRE(smaller.certificate().state == lm::certificate_state::converged);
  CAPTURE(larger.certificate().reason);
  REQUIRE(larger.certificate().state == lm::certificate_state::converged);

  const lm::result_table t = lm::likelihood_ratio_test(smaller, larger);
  const numbers p{0.0, 1.0, 1.5, 5.0, std::log(0.6)};
  numbers q = p;
  q[3] = 5.2;
  const double exact = 2.0 * (maximize_exact(d.jumps, p, {}, gaussian_log_density).log_likelihood -
                              maximize_exact(d.jumps, q, {3}, gaussian_log_density).log_likelihood);
  const double statistic = t.numbers("statistic")[0];
  check_close("statistic", statistic, exact, 1e-5);
  CHECK(t.text("estimation")[0] == "ml");
  CHECK(t.numbers("added_coefficients")[0] == 1.0);
  CHECK(t.numbers("added_hyperparameters")[0] == 0.0);
  CHECK(t.text("reference")[0] == "chi-squared(1)");
  CHECK(t.text("no_p_value_because")[0].empty());
  check_close("p-value", t.numbers("p_value")[0], std::erfc(std::sqrt(statistic / 2.0)), 1e-10);
}

TEST_CASE("likelihood ratio test: one more effect of the subjects" * doctest::skip(on_device)) {
  const jump_data jumps = simulate_jumps(
      24, 10, 201,
      [row = 0, effect = 0.0](et::rng& r, double eta) mutable {
        if (row++ % 10 == 0) effect = 0.9 * r.norm();  // of the change of this subject
        return eta + (eta > 2.0 ? effect : 0.0) + 0.6 * r.norm();
      },
      1.0, 1.5, 5.0, 1.0);
  const lm::data_table table = table_of(jumps);
  const lm::model_description smaller_model = model_with(one(), one() + lm::random_term("id"));
  const lm::model_description larger_model = model_with(one() + lm::random_term("id"), one() + lm::random_term("id"));

  const lm::fitted_model smaller = lm::fit(smaller_model, table);
  const lm::fitted_model larger = lm::fit(larger_model, table);
  CAPTURE(smaller.certificate().reason);
  REQUIRE(smaller.certificate().state == lm::certificate_state::converged);
  CAPTURE(larger.certificate().reason);
  REQUIRE(larger.certificate().state == lm::certificate_state::converged);

  const lm::result_table t = lm::likelihood_ratio_test(smaller, larger);
  const double v = t.numbers("statistic")[0];
  check_close("statistic", v, 2.0 * (smaller.criterion().value - larger.criterion().value), 1e-12);
  CHECK(t.text("reference")[0] == "0.5 chi-squared(0) + 0.5 chi-squared(1)");
  CHECK(t.numbers("added_hyperparameters")[0] == 1.0);
  REQUIRE(v > 0.1);
  check_close("p-value", t.numbers("p_value")[0], 0.5 * std::erfc(std::sqrt(v / 2.0)), 1e-10);

  const lm::fit_options reml{.method = lm::fit_method::marginal_laplace};
  const lm::fitted_model smaller_reml = lm::fit(smaller_model, table, reml);
  const lm::fitted_model larger_reml = lm::fit(larger_model, table, reml);
  CAPTURE(smaller_reml.certificate().reason);
  REQUIRE(smaller_reml.certificate().state == lm::certificate_state::converged);
  CAPTURE(larger_reml.certificate().reason);
  REQUIRE(larger_reml.certificate().state == lm::certificate_state::converged);
  const lm::result_table r = lm::likelihood_ratio_test(smaller_reml, larger_reml);
  CHECK(r.text("estimation")[0] == "reml");
}

TEST_CASE("likelihood ratio test: what break-points of each subject refuse" * doctest::skip(on_device)) {
  const data& d = small();
  const lm::fitted_model ml = lm::fit(d.model, d.table);
  const lm::fitted_model reml = lm::fit(d.model, d.table, {.method = lm::fit_method::marginal_laplace});
  CAPTURE(ml.certificate().reason);
  REQUIRE(ml.certificate().state == lm::certificate_state::converged);
  CAPTURE(reml.certificate().reason);
  REQUIRE(reml.certificate().state == lm::certificate_state::converged);
  CHECK(error_of([&] { (void)lm::likelihood_ratio_test(ml, reml); }).code() == code::not_applicable);

  lm::model_description plain;
  plain.response("y", lm::named_distrib("gaussian1"));
  plain.parameter("mu") = one() + lm::random_term("id");
  const lm::fitted_model without = lm::fit(plain, d.table);
  CAPTURE(without.certificate().reason);
  REQUIRE(without.certificate().state == lm::certificate_state::boundary);  // no variance between the subjects
  const lm::model_error e = error_of([&] { (void)lm::likelihood_ratio_test(without, ml); });
  CHECK(e.code() == code::not_applicable);
  CHECK(e.sentence().find("only one of the two models has break-points of each subject") != std::string::npos);
}
