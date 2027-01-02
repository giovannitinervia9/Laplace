// Post-fit tests of random effects with a positive law: prediction, simulation, saving, intervals, combinations and starts.
#include "positive_effects_common.hpp"
#include "without_formula.hpp"

#include <laplace/model/confidence_intervals.hpp>
#include <laplace/model/save_fit.hpp>

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace positive_effects_test;

namespace {

constexpr double estimate_bound = 2e-4;

struct new_rows {
  numbers x{-0.5, 0.8, 0.8};
  std::vector<int> g{0, 0, 1};
  labels groups{"g3", "new"};
  lm::data_table table;

  new_rows() {
    table.add_column("x", x);
    table.add_factor("g", g, groups);
  }

  new_rows(const new_rows&) = delete;
  new_rows& operator=(const new_rows&) = delete;
};

template <class F>
void for_three_laws(F&& body) {
  const positive_data d(1, true, false);
  for (const std::string law : {"gamma1", "exponential", "lognormal1"}) {
    const lm::fitted_model f = lm::fit(bare(law, true, true), d.table, tight);
    const lm::fitted_model g = lm::fit(by_formula(law, true, true), d.table, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    REQUIRE(g.certificate().state == lm::certificate_state::converged);
    body(law, d, f, g);
  }
}

}  // namespace

TEST_CASE("predict: positive random effects at seen and unseen levels" * doctest::skip(without_formula)) {
  const new_rows more;
  const lm::prediction_request conditional{.quantities = {lm::predicted_parameters()},
                                           .effects = lm::effect_reading::conditional,
                                           .new_levels = lm::new_level_rule::at_zero,
                                           .standard_errors = true,
                                           .covariance = lm::covariance_kind::with_criterion_uncertainty};
  const lm::prediction_request at_zero{.quantities = {lm::predicted_parameters()},
                                       .effects = lm::effect_reading::at_zero};

  for_three_laws([&](const std::string& law, const positive_data&, const lm::fitted_model& f, const lm::fitted_model& g) {
    const lm::result_table pf = f.predict(more.table, conditional);
    const lm::result_table pg = g.predict(more.table, conditional);
    REQUIRE(pf.row_count() == 3);
    REQUIRE(pg.row_count() == 3);

    for (const std::size_t row : {std::size_t{0}, std::size_t{1}}) {
      const std::string tag = law + " row " + std::to_string(row);
      check_close(tag + " mu", pf.numbers("mu")[row], pg.numbers("mu")[row], estimate_bound);
      check_close(tag + " se", pf.numbers("mu.standard_error")[row], pg.numbers("mu.standard_error")[row], estimate_bound);
    }

    if (law == "lognormal1") {
      const double mean_u = std::exp(hyper(f, "mu") + 0.5 * hyper(f, "v"));
      const double expected =
          coefficient(f, "mu", "intercept") + coefficient(f, "mu", "x") * more.x[2] + more.x[2] * mean_u;
      check_close(law + " row 2 mu", pf.numbers("mu")[2], expected, 1e-10);
    } else {
      check_close(law + " row 2 mu", pf.numbers("mu")[2], pg.numbers("mu")[2], estimate_bound);
      check_close(law + " row 2 se", pf.numbers("mu.standard_error")[2], pg.numbers("mu.standard_error")[2], estimate_bound);
    }

    const lm::result_table p0 = f.predict(more.table, at_zero);
    REQUIRE(p0.row_count() == 3);
    CHECK(p0.numbers("mu")[1] == p0.numbers("mu")[2]);
  });
}

TEST_CASE("simulate: positive random effects match the log-scale formula" * doctest::skip(without_formula)) {
  for_three_laws([](const std::string& law, const positive_data& d, const lm::fitted_model& f, const lm::fitted_model& g) {
    const lm::result_table sf = f.simulate(d.table, 2, 5);
    const lm::result_table sg = g.simulate(d.table, 2, 5);
    std::size_t close = 0, total = 0;
    for (const int s : {1, 2}) {
      const std::string col = "draw[" + std::to_string(s) + "]";
      const auto& a = sf.numbers(col);
      const auto& b = sg.numbers(col);
      REQUIRE(a.size() == b.size());
      total += a.size();
      for (std::size_t i = 0; i < a.size(); ++i) close += std::fabs(a[i] - b[i]) < 1e-3;
    }
    CAPTURE(law);
    CAPTURE(close);
    CAPTURE(total);
    CHECK(static_cast<double>(close) >= 0.99 * static_cast<double>(total));
  });
}

TEST_CASE("save: a fit with positive random effects predicts and simulates identically") {
  const positive_data d(1, true, false);
  const new_rows more;
  const lm::prediction_request req{.quantities = {lm::predicted_parameters()},
                                   .effects = lm::effect_reading::conditional,
                                   .new_levels = lm::new_level_rule::at_zero,
                                   .standard_errors = true,
                                   .covariance = lm::covariance_kind::with_criterion_uncertainty};

  for (const std::string law : {"gamma1", "exponential", "lognormal1", "weibull"}) {
    const lm::fitted_model f = lm::fit(bare(law, true, true), d.table, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const lm::fitted_model again = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(f));

    const lm::result_table p1 = f.predict(more.table, req);
    const lm::result_table p2 = again.predict(more.table, req);
    CAPTURE(law);
    CHECK(p1.numbers("mu") == p2.numbers("mu"));
    CHECK(p1.numbers("mu.standard_error") == p2.numbers("mu.standard_error"));

    const lm::result_table s1 = f.simulate(d.table, 2, 5);
    const lm::result_table s2 = again.simulate(d.table, 2, 5);
    CHECK(s1.numbers("draw[1]") == s2.numbers("draw[1]"));
    CHECK(s1.numbers("draw[2]") == s2.numbers("draw[2]"));
  }
}

TEST_CASE("intervals: positive random effects have positive geometric-mean Wald intervals" * doctest::skip(without_formula)) {
  for_three_laws([](const std::string& law, const positive_data&, const lm::fitted_model& f, const lm::fitted_model&) {
    const lm::result_table ci = lm::confidence_intervals(f, {});
    const auto& ct = f.coefficient_table();
    const std::string effect_term = f.effect_table().text("term")[0];
    std::size_t checked = 0;
    for (std::size_t i = 0; i < ct.row_count(); ++i) {
      if (ct.text("equation")[i] != "mu" || ct.text("term")[i] != effect_term) continue;
      const std::string& label = ct.text("label")[i];
      const std::size_t row = row_of(ci, {{"equation", "mu"}, {"term", effect_term}, {"name", label}});
      const double lower = ci.numbers("lower")[row];
      const double upper = ci.numbers("upper")[row];
      const double est = ci.numbers("estimate")[row];
      CAPTURE(law);
      CAPTURE(label);
      CHECK(lower > 0.0);
      check_close(law + " " + label, std::sqrt(lower * upper), est, 1e-10);
      ++checked;
    }
    CHECK(checked == f.effect_table().row_count());
  });
}

TEST_CASE("combination: a linear combination of a positive random effect" * doctest::skip(without_formula)) {
  for_three_laws([](const std::string& law, const positive_data&, const lm::fitted_model& f, const lm::fitted_model&) {
    const auto& ct = f.coefficient_table();
    const std::size_t last = ct.row_count() - 1;
    const std::string term = ct.text("term")[last];
    const std::string label = ct.text("label")[last];
    const auto comb = f.linear_combinations({{{.equation = "mu", .term = term, .name = label, .weight = 2.0}}});
    REQUIRE(comb.estimates.row_count() == 1);
    REQUIRE(comb.covariance.size() == 1);
    check_close(law + " estimate", comb.estimates.numbers("estimate")[0], 2.0 * ct.numbers("estimate")[last], 1e-10);
    check_close(law + " se", std::sqrt(comb.covariance[0]), 2.0 * ct.numbers("standard_error")[last], 1e-10);
  });
}

TEST_CASE("starts: positive starts reach the same minimum and a negative start is refused") {
  const positive_data d(1, true, false);
  const lm::model_description model = bare("gamma1", true, true);
  const lm::fitted_model f = lm::fit(model, d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const auto& ct = f.coefficient_table();
  const std::size_t last = ct.row_count() - 1;
  const std::string term = ct.text("term")[last];
  const std::string label = ct.text("label")[last];

  lm::fit_options with_starts = tight;
  with_starts.starts = {{"mu", term, label, 0.8}, {"mu", term, "mu", 1.1}, {"mu", term, "phi", 0.4}};
  const lm::fitted_model f_starts = lm::fit(model, d.table, with_starts);
  REQUIRE(f_starts.certificate().state == lm::certificate_state::converged);
  check_close("starts criterion", f_starts.criterion().value, f.criterion().value, 1e-6);

  lm::fit_options bad = tight;
  bad.starts = {{"mu", term, label, -0.8}};
  check_refused(lm::model_error_code::invalid_number, "",
                "start of equation of `mu`, term `random(g: x)`, `" + label + "`: -0.8 is not a positive number",
                [&] { lm::fit(model, d.table, bad); });
}
