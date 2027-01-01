// Intervals and profiles of models with two terms that have a break-point, a jump among them: against fits with the number held.
#include "common_break_point_data.hpp"

#include <laplace/model/confidence_intervals.hpp>
#include <laplace/model/profile.hpp>

using namespace common_break_point_test;

namespace {

constexpr double chi2_95 = 3.841458820694124;

struct two_terms_data {
  numbers y, age, t, t2;
  lm::data_table table;
  explicit two_terms_data(bool second_jump = false) {
    et::rng r(5);
    for (int i = 0; i < 240; ++i) {
      const double a = 20.0 + 50.0 * r.unif();
      const double tv = 10.0 * r.unif();
      const double t2v = 10.0 * r.unif();
      const double e = r.norm();
      age.push_back(a);
      t.push_back(tv);
      t2.push_back(t2v);
      const double y1 = 2.0 + 0.1 * a - 0.25 * std::max(a - 45.0, 0.0) + (tv > 6.0 ? 1.5 : 0.0) + 0.6 * e;
      const double y2 = 2.0 + 0.1 * a + (tv > 6.0 ? 1.5 : 0.0) - (t2v > 3.0 ? 1.2 : 0.0) + 0.6 * e;
      y.push_back(second_jump ? y2 : y1);
    }
    table.add_column("y", y);
    table.add_column("age", age);
    table.add_column("t", t);
    table.add_column("t2", t2);
  }
};

lm::break_point_model_term term_j() { return lm::break_point_term("t", {.kind = lm::jump_change}); }
lm::break_point_model_term term_j2() { return lm::break_point_term("t2", {.kind = lm::jump_change}); }
lm::break_point_model_term term_js() { return lm::break_point_term("age", {.kind = lm::slope_and_jump_change}); }
lm::break_point_model_term term_s() { return lm::break_point_term("age", {.kind = lm::slope_change}); }
lm::plain_term term_a() { return lm::linear_term("age"); }

lm::model_description model_a() { return model_of(one() + term_j() + term_a() + term_js()); }
lm::model_description model_b() { return model_of(one() + term_a() + term_js() + term_j()); }
lm::model_description model_c() { return model_of(one() + term_a() + term_j() + term_j2()); }
lm::model_description model_d() { return model_of(one() + term_j() + term_a() + term_s()); }

lm::fitted_model fit_model(const lm::model_description& m, const two_terms_data& d) {
  const lm::fitted_model f = lm::fit(m, d.table, likelihood_options());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  return f;
}

}  // namespace

TEST_CASE("two terms with a break-point: the interval of the standard deviation") {
  const two_terms_data d1(false);
  const two_terms_data d2(true);

  const lm::fitted_model fa = fit_model(model_a(), d1);
  const lm::fitted_model fb = fit_model(model_b(), d1);
  const lm::fitted_model fc = fit_model(model_c(), d2);
  const lm::fitted_model fd = fit_model(model_d(), d1);

  const auto check_sigma = [](const lm::fitted_model& f, const two_terms_data& d, const std::string& letter) {
    const lm::result_table ci = lm::confidence_intervals(f, d.table, {{"sigma"}}, {.statistic = lm::lrt_statistic{}});
    REQUIRE(ci.row_count() == 1);
    const double n = static_cast<double>(d.y.size());
    const double s = ci.numbers("estimate")[0];
    REQUIRE(ci.text("lower_state")[0] == "found");
    REQUIRE(ci.text("upper_state")[0] == "found");
    for (const char* end_col : {"lower", "upper"}) {
      const double e = ci.numbers(end_col)[0];
      const double exact = 2.0 * (n * std::log(e) + n * s * s / (2.0 * e * e) - n * std::log(s) - 0.5 * n);
      check_close(letter + " sigma " + end_col, exact, chi2_95, 1e-5);
    }
    return ci;
  };

  const lm::result_table ci_a = check_sigma(fa, d1, "a");
  const lm::result_table ci_b = check_sigma(fb, d1, "b");
  (void)check_sigma(fc, d2, "c");
  (void)check_sigma(fd, d1, "d");

  check_close("a vs b sigma lower", ci_a.numbers("lower")[0], ci_b.numbers("lower")[0], 1e-6);
  check_close("a vs b sigma upper", ci_a.numbers("upper")[0], ci_b.numbers("upper")[0], 1e-6);

  const double s_a = ci_a.numbers("estimate")[0];
  for (const lm::interval_statistic& stat :
       {lm::interval_statistic{lm::score_statistic{}}, lm::interval_statistic{lm::gradient_statistic{}}}) {
    lm::result_table ci;
    REQUIRE_NOTHROW(ci = lm::confidence_intervals(fa, d1.table, {{"sigma"}}, {.statistic = stat}));
    REQUIRE(ci.row_count() == 1);
    CHECK(ci.numbers("lower")[0] < s_a);
    CHECK(s_a < ci.numbers("upper")[0]);
  }
}

TEST_CASE("two terms with a break-point: the coefficients") {
  const two_terms_data d1(false);
  const two_terms_data d2(true);

  const lm::fitted_model fa = fit_model(model_a(), d1);
  const lm::fitted_model fc = fit_model(model_c(), d2);

  const auto check_held = [](const lm::fitted_model& f, const two_terms_data& d, const lm::fitted_quantity& q,
                             const auto& model_at, const std::string& label) {
    const lm::result_table ci = lm::confidence_intervals(f, d.table, {q}, {.statistic = lm::lrt_statistic{}});
    REQUIRE(ci.row_count() == 1);
    int found = 0;
    for (const auto& [end_col, state_col] :
         std::vector<std::pair<const char*, const char*>>{{"lower", "lower_state"}, {"upper", "upper_state"}}) {
      if (ci.text(state_col)[0] != "found") continue;
      ++found;
      const lm::fitted_model held = fit_model(model_at(ci.numbers(end_col)[0]), d);
      check_close(label + " " + end_col, 2.0 * (held.criterion().value - f.criterion().value), chi2_95, 1e-5);
    }
    CHECK(found == 2);
  };

  check_held(fa, d1, {"mu", "linear(age)", "age"},
             [](double end) { return model_of(one() + term_j() + lm::linear_term("age").hold(end) + term_js()); },
             "a age");
  check_held(fc, d2, {"mu", "linear(age)", "age"},
             [](double end) { return model_of(one() + lm::linear_term("age").hold(end) + term_j() + term_j2()); },
             "c age");
  check_held(fc, d2, {"mu.change[1]", "intercept", "intercept"},
             [](double end) {
               return model_of(one() + term_a() + term_j().change(lm::intercept_term().hold(end)) + term_j2());
             },
             "c first jump change");
  check_held(fc, d2, {"mu.change[1] (2)", "intercept", "intercept"},
             [](double end) {
               return model_of(one() + term_a() + term_j() + term_j2().change(lm::intercept_term().hold(end)));
             },
             "c second jump change");
}

TEST_CASE("two terms with a break-point: the places" * doctest::test_suite("slow")) {
  const two_terms_data d(false);
  const lm::fitted_model fa = fit_model(model_a(), d);
  const lm::fitted_model fb = fit_model(model_b(), d);

  const auto check_same_place = [&](const lm::fitted_quantity& qa, const lm::fitted_quantity& qb,
                                    const std::string& label) {
    const lm::result_table cia = lm::confidence_intervals(fa, d.table, {qa}, {.statistic = lm::lrt_statistic{}});
    const lm::result_table cib = lm::confidence_intervals(fb, d.table, {qb}, {.statistic = lm::lrt_statistic{}});
    REQUIRE(cia.row_count() >= 1);
    REQUIRE(cia.row_count() == cib.row_count());
    for (std::size_t i = 0; i < cia.row_count(); ++i) {
      check_close(label + " lower " + std::to_string(i), cia.numbers("lower")[i], cib.numbers("lower")[i], 1e-9);
      check_close(label + " upper " + std::to_string(i), cia.numbers("upper")[i], cib.numbers("upper")[i], 1e-9);
    }
    const std::size_t last = cia.row_count() - 1;
    CHECK(cia.numbers("lower")[0] <= cia.numbers("estimate")[0]);
    CHECK(cia.numbers("estimate")[0] <= cia.numbers("upper")[last]);
    CHECK(cib.numbers("lower")[0] <= cib.numbers("estimate")[0]);
    CHECK(cib.numbers("estimate")[0] <= cib.numbers("upper")[last]);
  };

  check_same_place({"mu.position[1]", "intercept", "intercept"}, {"mu.position[1] (2)", "intercept", "intercept"},
                   "jump place");
  check_same_place({"mu.position[1] (2)", "intercept", "intercept"}, {"mu.position[1]", "intercept", "intercept"},
                   "slope and jump place");
}

TEST_CASE("two terms with a break-point: a profile") {
  const two_terms_data d1(false);
  const two_terms_data d2(true);

  const lm::fitted_model fa = fit_model(model_a(), d1);
  const lm::fitted_model fc = fit_model(model_c(), d2);

  const auto check_profile = [](const lm::fitted_model& f, const two_terms_data& d, const std::string& letter) {
    const double n = static_cast<double>(d.y.size());
    const double s = constant(f, "sigma");
    const lm::fitted_profile p = lm::profile(f, d.table, {"sigma"});
    REQUIRE(p.points.row_count() > 0);
    for (std::size_t i = 0; i < p.points.row_count(); ++i) {
      CHECK(p.points.text("state")[i] == "estimated");
      const double v = p.points.numbers("value")[i];
      const double expected = n * std::log(v) + n * s * s / (2.0 * v * v) - n * std::log(s) - 0.5 * n;
      check_close(letter + " profile sigma difference", p.points.numbers("criterion_difference")[i], expected, 1e-6);
    }

    const lm::result_table ci = lm::confidence_intervals(f, d.table, {{"sigma"}}, {.statistic = lm::lrt_statistic{}});
    REQUIRE(ci.row_count() == 1);
    REQUIRE(p.interval.row_count() == 1);
    check_close(letter + " profile lower vs lrt", p.interval.numbers("lower")[0], ci.numbers("lower")[0], 1e-6);
    check_close(letter + " profile upper vs lrt", p.interval.numbers("upper")[0], ci.numbers("upper")[0], 1e-6);
  };

  check_profile(fa, d1, "a");
  check_profile(fc, d2, "c");
}
