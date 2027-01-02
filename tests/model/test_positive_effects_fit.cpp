// Tests of fitting random effects with a positive law against the equivalent formula on the log scale.
#include "positive_effects_common.hpp"
#include "without_formula.hpp"

#include <cmath>
#include <cstddef>
#include <string>

using namespace positive_effects_test;

namespace {

constexpr double estimate_bound = 2e-4;

void compare(const std::string& law) {
  for (const bool slope : {false, true}) {
    for (const bool ml : {true, false}) {
      const std::string tag = law + (slope ? " slope" : " intercept") + (ml ? " ml" : " reml");
      const positive_data d(1, slope, false);
      const lm::fitted_model f_bare = lm::fit(bare(law, slope, ml), d.table, tight);
      const lm::fitted_model f_form = lm::fit(by_formula(law, slope, ml), d.table, tight);
      REQUIRE(f_bare.certificate().state == lm::certificate_state::converged);
      REQUIRE(f_form.certificate().state == lm::certificate_state::converged);

      check_close(tag + ": criterion", f_bare.criterion().value, f_form.criterion().value, 1e-7);
      for (const std::string& label : {"intercept", "x"}) {
        check_close(tag + ": " + label, coefficient(f_bare, "mu", label), coefficient(f_form, "mu", label),
                    estimate_bound);
        check_close(tag + ": " + label + " se", coefficient(f_bare, "mu", label, "standard_error"),
                    coefficient(f_form, "mu", label, "standard_error"), estimate_bound);
      }

      const double c = constant_of_formula(f_form);
      if (law == "lognormal1") {
        check_close(tag + ": mu", hyper(f_bare, "mu"), c, estimate_bound);
        const double sd = hyper(f_form, "sd[1]");
        check_close(tag + ": v", hyper(f_bare, "v"), sd * sd, estimate_bound);
      } else {
        check_close(tag + ": mu", hyper(f_bare, "mu"), std::exp(c), estimate_bound);
        if (law == "gamma1") check_close(tag + ": phi", hyper(f_bare, "phi"), hyper(f_form, "phi"), estimate_bound);
      }

      const lm::result_table e_bare = f_bare.effect_table();
      const lm::result_table e_form = f_form.effect_table();
      REQUIRE(e_bare.row_count() == e_form.row_count());
      const auto& u = e_bare.numbers("estimate");
      const auto& b0 = e_form.numbers("estimate");
      double max_diff = 0.0;
      for (std::size_t i = 0; i < e_bare.row_count(); ++i)
        max_diff = std::fmax(max_diff, relative(u[i], std::exp(c + b0[i])));
      check_close(tag + ": effects", max_diff, 0.0, estimate_bound);
    }
  }
}

}  // namespace

TEST_CASE("fit: positive random effects with gamma1 match the log-scale formula" * doctest::skip(without_formula)) { compare("gamma1"); }

TEST_CASE("fit: positive random effects with exponential match the log-scale formula" * doctest::skip(without_formula)) { compare("exponential"); }

TEST_CASE("fit: positive random effects with lognormal1 match the log-scale formula" * doctest::skip(without_formula)) { compare("lognormal1"); }

TEST_CASE("fit: positive random effects with weibull match the log-scale formula" * doctest::skip(without_formula)) {
  const auto log_weibull = lm::named_distrib("weibull").transformed(lm::log_map());
  for (const bool slope : {false, true}) {
    for (const bool ml : {true, false}) {
      const std::string tag = std::string("weibull") + (slope ? " slope" : " intercept") + (ml ? " ml" : " reml");
      const positive_data d(1, slope, false);
      lm::model_description formula = with_response(false);
      formula.parameter("mu") =
          constant(ml) + slope_of_x(ml) +
          lm::formula_term(slope ? "x * exp(b)" : "exp(b)", {{"b", lm::random_term("g", {.law = log_weibull})}});

      const lm::fitted_model f_bare = lm::fit(bare("weibull", slope, ml), d.table, tight);
      const lm::fitted_model f_form = lm::fit(formula, d.table, tight);
      REQUIRE(f_bare.certificate().state == lm::certificate_state::converged);
      REQUIRE(f_form.certificate().state == lm::certificate_state::converged);

      check_close(tag + ": criterion", f_bare.criterion().value, f_form.criterion().value, 1e-7);
      check_close(tag + ": m", hyper(f_bare, "m"), hyper(f_form, "m"), estimate_bound);
      check_close(tag + ": sigma", hyper(f_bare, "sigma"), hyper(f_form, "sigma"), estimate_bound);

      const lm::result_table e_bare = f_bare.effect_table();
      const lm::result_table e_form = f_form.effect_table();
      REQUIRE(e_bare.row_count() == e_form.row_count());
      const auto& u = e_bare.numbers("estimate");
      const auto& b0 = e_form.numbers("estimate");
      double max_diff = 0.0;
      for (std::size_t i = 0; i < e_bare.row_count(); ++i)
        max_diff = std::fmax(max_diff, relative(u[i], std::exp(b0[i])));
      check_close(tag + ": effects", max_diff, 0.0, estimate_bound);
    }
  }
}

TEST_CASE("fit: gamma1 positive random effects converge in few criterion steps") {
  for (const int seed : {0, 1, 2}) {
    const positive_data d(seed, false, false);
    const lm::fitted_model f = lm::fit(bare("gamma1", false, true), d.table);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    REQUIRE(f.certificate().criterion_search.has_value());
    CAPTURE(seed);
    CHECK(f.certificate().criterion_search->iterations <= 15);
  }
}

TEST_CASE("fit: exponential transformed by log is gamma1 transformed by log with phi held at 1") {
  const positive_data d(1, false, false);
  const auto criterion = [&](const lm::distrib_description& law) {
    lm::model_description m = with_response(false);
    m.parameter("mu") = slope_of_x(true) + effect(law, false);
    const lm::fitted_model f = lm::fit(m, d.table, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    return f.criterion().value;
  };
  check_close("criterion", criterion(lm::named_distrib("exponential").transformed(lm::log_map())),
              criterion(lm::named_distrib("gamma1").transformed(lm::log_map()).hold("phi", 1.0)), 1e-9);
}
