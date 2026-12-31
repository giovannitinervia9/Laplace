// Setup, options, intervals, saving and refusals for equations on hyperparameters of effects.
#include "hyper_equation_fit_common.hpp"
#include "save_common.hpp"

#include <laplace/model/confidence_intervals.hpp>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

using namespace hyper_equation_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};

constexpr double bound_criterion = 1e-6;
constexpr double bound_estimate = 1e-6;
constexpr double bound_error = 1e-6;
constexpr double normal_975 = 1.959963984540054;

}  // namespace

TEST_CASE("equation of a hyperparameter: starts and names") {
  const grouped_subjects d(31, {0.4, 0.9}, 30, 6, 0.5);
  const lm::model_description m = model_with_sd(lm::intercept_term() + lm::linear_term("in_B"));
  const lm::fitted_model f_ref = lm::fit(m, d.table, tight);
  REQUIRE(f_ref.certificate().state == lm::certificate_state::converged);

  lm::fit_options with_starts = tight;
  with_starts.starts = {{"", "u", "sd[1]: intercept", -0.5}, {"", "u", "sd[1]: in_B", 0.7}};
  const lm::fitted_model f = lm::fit(m, d.table, with_starts);
  print_fit("setup starts", f);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  check_close("criterion with starts", f.criterion().value, f_ref.criterion().value, bound_criterion);

  lm::fit_options bad_name = tight;
  bad_name.starts = {{"", "u", "sd[1]", -0.5}};
  const lm::model_error err_name = error_of([&] { (void)lm::fit(m, d.table, bad_name); });
  CHECK(err_name.code() == code::unknown_name);
  CHECK(std::string(err_name.what()).find("sd[1]: in_B") != std::string::npos);

  const lm::model_description m_held = model_with_sd(lm::intercept_term() + lm::linear_term("in_B").hold(0.5));
  lm::fit_options bad_held = tight;
  bad_held.starts = {{"", "u", "sd[1]: in_B", 0.7}};
  const lm::model_error err_held = error_of([&] { (void)lm::fit(m_held, d.table, bad_held); });
  CHECK(err_held.code() == code::contradictory_statement);
}

TEST_CASE("equation of a hyperparameter: a coefficient that is held") {
  const grouped_subjects d(32, {0.4, 0.9}, 30, 6, 0.5);
  const lm::fitted_model f_free =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table, tight);
  REQUIRE(f_free.certificate().state == lm::certificate_state::converged);

  const lm::fitted_model f_held =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B").hold(0.5)), d.table, tight);
  print_fit("setup held", f_held);
  CHECK(f_held.certificate().state == lm::certificate_state::converged);

  const lm::result_table& h = f_held.hyper_table();
  const std::size_t r0 = row_of_label(f_held, "intercept");
  const std::size_t r1 = row_of_label(f_held, "in_B");
  CHECK(h.text("state")[r0] == "estimated");
  CHECK(h.text("state")[r1] == "held");
  check_close("held estimate", h.numbers("estimate")[r1], 0.5, bound_estimate);
  check_close("held free_estimate", h.numbers("free_estimate")[r1], 0.5, bound_estimate);
  CHECK(std::isnan(h.numbers("free_standard_error")[r1]));
  CHECK(std::isfinite(h.numbers("free_standard_error")[r0]));
  CHECK(f_held.criterion().value >= f_free.criterion().value - 1e-8);

  const double free_b = f_free.hyper_table().numbers("free_estimate")[row_of_label(f_free, "in_B")];
  const lm::fitted_model f_at =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B").hold(free_b)), d.table, tight);
  CHECK(f_at.certificate().state == lm::certificate_state::converged);
  check_close("criterion held at free estimate", f_at.criterion().value, f_free.criterion().value, bound_criterion);
  check_close("constant held at free estimate",
              f_at.hyper_table().numbers("free_estimate")[row_of_label(f_at, "intercept")],
              f_free.hyper_table().numbers("free_estimate")[row_of_label(f_free, "intercept")], bound_estimate);
}

TEST_CASE("equation of a hyperparameter: an offset") {
  grouped_subjects d(32, {0.4, 0.9}, 30, 6, 0.5);
  numbers half_B;
  half_B.reserve(d.indicator[1].size());
  for (const double v : d.indicator[1]) half_B.push_back(0.5 * v);
  d.table.add_column("half_B", std::move(half_B));

  const lm::fitted_model f_held =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B").hold(0.5)), d.table, tight);
  const lm::fitted_model f_off =
      lm::fit(model_with_sd(lm::intercept_term() + lm::offset_term("half_B")), d.table, tight);
  print_fit("setup offset", f_off);
  CHECK(f_held.certificate().state == lm::certificate_state::converged);
  CHECK(f_off.certificate().state == lm::certificate_state::converged);

  check_close("criterion", f_off.criterion().value, f_held.criterion().value, bound_criterion);
  const std::size_t r_off = row_of_label(f_off, "intercept");
  const std::size_t r_held = row_of_label(f_held, "intercept");
  check_close("sd intercept estimate", f_off.hyper_table().numbers("free_estimate")[r_off],
              f_held.hyper_table().numbers("free_estimate")[r_held], bound_estimate);
  check_close("sd intercept error", f_off.hyper_table().numbers("free_standard_error")[r_off],
              f_held.hyper_table().numbers("free_standard_error")[r_held], bound_error);
  check_close("mu intercept", coefficient(f_off, "mu", "intercept"), coefficient(f_held, "mu", "intercept"),
              bound_estimate);
  check_close("mu x", coefficient(f_off, "mu", "x"), coefficient(f_held, "mu", "x"), bound_estimate);
  check_close("sigma", constant(f_off, "sigma"), constant(f_held, "sigma"), bound_estimate);
}

TEST_CASE("equation of a hyperparameter: intervals and covariance") {
  const grouped_subjects d(34, {0.4, 0.9}, 30, 6, 0.5);
  const lm::fitted_model f =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table, tight);
  print_fit("setup intervals", f);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table ci = lm::confidence_intervals(f);
  const lm::named_covariance cc = f.criterion_covariance();
  const std::size_t n = cc.names.row_count();
  for (const std::string& lab : labels{"intercept", "in_B"}) {
    const std::string nm = "sd[1]: " + lab;
    const std::size_t rh = row_of_label(f, lab);
    const double est = f.hyper_table().numbers("free_estimate")[rh];
    const double se = f.hyper_table().numbers("free_standard_error")[rh];

    const std::size_t rci = row_of(ci, {{"equation", ""}, {"term", "u"}, {"name", nm}});
    CHECK(ci.text("lower_state")[rci] == "found");
    CHECK(ci.text("upper_state")[rci] == "found");
    check_close("ci estimate " + lab, ci.numbers("estimate")[rci], est, bound_estimate);
    check_close("ci lower " + lab, ci.numbers("lower")[rci], est - normal_975 * se, bound_estimate);
    check_close("ci upper " + lab, ci.numbers("upper")[rci], est + normal_975 * se, bound_estimate);

    const std::size_t rcc = row_of(cc.names, {{"equation", ""}, {"term", "u"}, {"name", nm}});
    check_close("criterion_covariance " + lab, cc.values[rcc * n + rcc], se * se, bound_error);
  }
}

TEST_CASE("equation of a hyperparameter: saved and read again") {
  const grouped_subjects d(35, {0.4, 0.9}, 30, 6, 0.5);
  const lm::fitted_model f =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table, tight);
  print_fit("setup save interior", f);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  save_test::check_saved(f);

  const grouped_subjects d_end(11, {0.0, 0.8}, 30, 6, 0.5);
  const lm::fitted_model f_end =
      lm::fit(model_with_sd(lm::linear_term("in_A") + lm::linear_term("in_B")), d_end.table, tight);
  print_fit("setup save end", f_end);
  CHECK(f_end.certificate().state == lm::certificate_state::boundary);
  save_test::check_saved(f_end);
}

TEST_CASE("equation of a hyperparameter: a variable that changes inside a level") {
  const grouped_subjects d(36, {0.4, 0.9}, 30, 6, 0.5);
  const lm::model_description m = model_with_sd(lm::intercept_term() + lm::linear_term("x"));
  const lm::model_error err = error_of([&] { (void)lm::fit(m, d.table, tight); });
  CHECK(err.code() == code::not_constant_in_level);
  CHECK(std::string(err.what()).find("x") != std::string::npos);
}

TEST_CASE("equation of a hyperparameter: refused still") {
  const grouped_subjects d(11, {0.4, 0.9}, 10, 6, 0.5);
  lm::model_description m;
  auto u = m.effects("u", {.by = "g", .size = 1});
  u.hyper("sd") = lm::intercept_term() + lm::linear_term("in_B");
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::break_point_term("x") + u[1];
  const lm::model_error err = error_of([&] { (void)lm::fit(m, d.table, tight); });
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) std::printf("refused still: %s\n", err.what());
  CHECK(std::string(err.what()).find("equation of a hyperparameter") != std::string::npos);
}
