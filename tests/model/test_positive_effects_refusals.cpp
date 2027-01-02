// Refusals and block-form equivalence for random effects with a positive law.
#include "positive_effects_common.hpp"
#include "without_formula.hpp"

#include <string>

using namespace positive_effects_test;

TEST_CASE("refusals: positive random effects with unsupported terms, laws and options") {
  const positive_data d(1, false, false, 8, 5);
  const auto gamma = lm::named_distrib("gamma1");

  {
    lm::model_description m = with_response(false);
    m.parameter("mu") = constant(false) + slope_of_x(false) + effect(gamma, false) + lm::score_driven_term({.order = "t"});
    const lm::model_error error = error_of([&] { (void)lm::check(m, d.table); });
    CHECK(error.code() == lm::model_error_code::unsupported_combination);
    CHECK(error.place().column == "");
    CHECK(std::string(error.what()).find(
              "equation of `mu`, term `random(g)`: its effects have a law of positive values, which does not go with a "
              "score-driven recursion in this version.") != std::string::npos);
  }

  {
    lm::model_description m = with_response(false);
    m.parameter("mu") = constant(false) + slope_of_x(false) + effect(gamma, false) + lm::break_point_term("z");
    check_refused(lm::model_error_code::unsupported_combination, "",
                  "equation of `mu`, term `random(g)`: its effects have a law of positive values, which does not go with a "
                  "break-point term in this version. Transform the law by `log`, and the exponential of the effect has it, or "
                  "use a Gaussian effect",
                  [&] { (void)lm::check(m, d.table); });
  }

  {
    const lm::model_description m = bare("gamma2", false, false);
    check_refused(lm::model_error_code::unsupported_combination, "",
                  "equation of `mu`, term `random(g)`: `gamma2` cannot be the law of an effect: its variance depends on its "
                  "mean on the scale of the search. Give `gamma1`, the same law with other parameters",
                  [&] { (void)lm::check(m, d.table); });
  }

  {
    const lm::model_description m = bare("invgauss", false, false);
    check_refused(lm::model_error_code::unsupported_combination, "",
                  "equation of `mu`, term `random(g)`: `invgauss` cannot be the law of an effect: the law of its logarithm is "
                  "not in this version. Give `gamma1`, `lognormal1` or `weibull`",
                  [&] { (void)lm::check(m, d.table); });
  }

  {
    lm::model_description m = with_response(false);
    m.parameter("mu") = constant(false) + slope_of_x(false) + effect(lm::named_distrib("gamma1").transformed(lm::sqrt_map()), false);
    check_refused(lm::model_error_code::unsupported_combination, "",
                  "equation of `mu`, term `random(g)`: `gamma1` is the law of an effect as it is or transformed by `log`, and "
                  "here the map is `sqrt`. Leave the map out, or give `log`: the exponential of the effect has then the law "
                  "`gamma1`",
                  [&] { (void)lm::check(m, d.table); });
  }

  {
    lm::model_description m = with_response(false);
    auto u = m.effects("u", {.by = "g", .size = 1});
    u.law(gamma);
    m.parameter("mu") = constant(false) + slope_of_x(false) - u[1];
    check_refused(lm::model_error_code::unsupported_combination, "",
                  "equation of `mu`, term `u[1]`: a positive effect is subtracted from the equation, which is not in this "
                  "version. Add it",
                  [&] { (void)lm::check(m, d.table); });
  }

  {
    lm::model_description m = with_response(false);
    auto u = m.effects("u", {.by = "g"});
    u.coordinate("a", lm::named_distrib("exponential"));
    u.coordinate("b", lm::named_distrib("gaussian1"));
    u.joined_by(lm::gaussian_coupling(lm::unstructured_correlation()));
    m.parameter("mu") = constant(false) + slope_of_x(false) + lm::column("x") * u["a"] + u["b"];
    check_refused(lm::model_error_code::unsupported_combination, "",
                  "block `u`: `exponential` cannot be joined by a coupling in this version. Give `gamma1` with `phi` held at "
                  "1, the same law",
                  [&] { (void)lm::check(m, d.table); });
  }

  {
    const lm::model_description m = bare("exponential", false, true);
    lm::fit_options options;
    options.integral = lm::adaptive_quadrature{.points = 9};
    check_refused(lm::model_error_code::unsupported_combination, "",
                  "equation of `mu`, term `random(g)`: with the option `integral`, the points do not take the law "
                  "`exponential` in this version: `gamma1` with `phi` held at 1 is the same law",
                  [&] { (void)lm::check(m, d.table, options); });
  }
}

TEST_CASE("blocks: a single-coordinate block of a positive law matches bare") {
  const positive_data d(1, true, false);
  for (const std::string law : {"gamma1", "lognormal1", "weibull"}) {
    lm::model_description m = with_response(false);
    auto u = m.effects("u", {.by = "g", .size = 1});
    u.law(lm::named_distrib(law));
    m.parameter("mu") = constant(false) + slope_of_x(false) + lm::column("x") * u[1];

    const lm::fitted_model f_block = lm::fit(m, d.table, tight);
    const lm::fitted_model f_bare = lm::fit(bare(law, true, false), d.table, tight);
    REQUIRE(f_block.certificate().state == lm::certificate_state::converged);
    REQUIRE(f_bare.certificate().state == lm::certificate_state::converged);
    check_close(law + ": block criterion", f_block.criterion().value, f_bare.criterion().value, 1e-7);
  }
}

TEST_CASE("refusals: positive random effects with hidden states, latent classes and eight in one equation") {
  numbers y, x;
  std::vector<int> g;
  labels names;
  for (int i = 0; i < 40; ++i) {
    if (i % 5 == 0) names.push_back("g" + std::to_string(i / 5));
    y.push_back(i % 3), x.push_back(0.1 * i), g.push_back(i / 5);
  }
  lm::data_table t;
  t.add_column("y", y), t.add_column("x", x), t.add_factor("g", g, names);
  const auto text_of = [&](const lm::model_description& m) {
    try {
      (void)lm::check(m, t);
    } catch (const lm::model_error& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  const auto two_components = [&](const lm::distrib_description& law) {
    lm::model_description m;
    m.response("y", law);
    m.parameter("mu").component(1) = lm::intercept_term() + effect(lm::named_distrib("gamma1"), false);
    m.parameter("mu").component(2) = lm::intercept_term();
    return m;
  };
  const std::string states = text_of(two_components(lm::named_distrib("poisson").hidden_states(2, {.order = "x"})));
  CHECK_MESSAGE(states.find("its effects have a law of positive values, which does not go with hidden states") != std::string::npos, states);
  const std::string classes = text_of(two_components(lm::named_distrib("poisson").latent_classes(2, {.by = "g"})));
  CHECK_MESSAGE(classes.find("its effects have a law of positive values, which does not go with latent classes") != std::string::npos,
                classes);

  for (const int count : {7, 8}) {
    lm::model_description m = with_response(true);
    lm::term_sum sum = lm::intercept_term() + lm::linear_term("x0");
    std::vector<numbers> columns(static_cast<std::size_t>(count), x);
    lm::data_table with_columns;
    with_columns.add_column("y", y), with_columns.add_factor("g", g, names);
    for (int j = 0; j < count; ++j) {
      for (double& v : columns[static_cast<std::size_t>(j)]) v = std::sin(v * (j + 1));
      with_columns.add_column("x" + std::to_string(j), columns[static_cast<std::size_t>(j)]);
      sum = sum + lm::random_term("g", "x" + std::to_string(j), {.law = lm::named_distrib("exponential")});
    }
    m.parameter("mu") = sum;
    if (count == 7)
      (void)lm::check(m, with_columns);
    else
      check_refused(lm::model_error_code::capacity_exceeded, "",
                    "equation of `mu`: it has 8 positive effects, and the engine holds 7 in one equation. "
                    "Give a Gaussian law to some of them",
                    [&] { (void)lm::check(m, with_columns); });
  }
}

TEST_CASE("fit: a level of a positive effect without rows is at the centre of the law" * doctest::skip(without_formula)) {
  positive_data d(1, false, false, 20, 5);
  d.groups.push_back("empty");
  lm::data_table t;
  t.add_column("y", d.y), t.add_column("x", d.x), t.add_factor("g", d.g, d.groups);
  const lm::fitted_model f = lm::fit(bare("gamma1", false, true), t, tight);
  const lm::fitted_model g = lm::fit(by_formula("gamma1", false, true), t, tight);
  const numbers u = f.effect_table().numbers("estimate"), b = g.effect_table().numbers("estimate");
  REQUIRE(u.size() == b.size());
  check_close("effect of the empty level", u.back(), std::exp(constant_of_formula(g) + b.back()), 1e-4);
}
