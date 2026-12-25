// The scales on which the law reads its parameters: shares and points of mass against their definition, link values where
// the parameter has no digits left, and, where the units are in the program, a point of mass and a number of trials.
#include "after_fit_common.hpp"

#include "../../src/model/after_fit/row_laws.hpp"

#include <laplace/model/validate.hpp>

using namespace after_fit_test;

TEST_CASE("prediction: shares and points of mass on their natural scale") {
  const lm::map_description shares{"alr", {}};
  const std::vector<lm::lowered_parameter> p{{"mu[a]", shares, {}, 0, 0, true}, {"mu[b]", shares, {}, 0, 0, true},
                                             {"mass_at_0", lm::logit_map(), {}, 0, 0, true}, {"sigma", lm::log_map()}};
  const auto v = lm::detail_fit::natural_values(p, {{0.0, 1.0, 800.0, -800.0}, {0.0, -2.0, 799.0, -900.0}, {0.0, 1.0, 2.0, -3.0}, {1.0, 2.0, 3.0, 4.0}});
  CHECK(relative(v[0][0], 1.0 / 3.0) < 1e-15);
  const double sum = 1.0 + std::exp(1.0) + std::exp(-2.0);
  CHECK(relative(v[0][1], std::exp(1.0) / sum) < 1e-15);
  CHECK(relative(v[1][1], std::exp(-2.0) / sum) < 1e-15);
  // far out: no overflow
  CHECK(relative(v[0][2], 1.0 / (1.0 + std::exp(-1.0))) < 1e-15);
  CHECK(relative(v[1][2], std::exp(-1.0) / (1.0 + std::exp(-1.0))) < 1e-15);
  CHECK(v[0][3] == 0.0);
  for (std::size_t i = 0; i < 4; ++i) {
    const double eta = numbers{0.0, 1.0, 2.0, -3.0}[i];
    CHECK(relative(v[2][i], 1.0 / (1.0 + std::exp(-eta))) < 1e-15);
  }
  CHECK(v[3] == numbers{1.0, 2.0, 3.0, 4.0});
}

TEST_CASE("prediction: the weights of the components and the points of mass of each are separate sets of shares") {
  const lm::map_description shares{"alr", {}};
  const std::vector<lm::lowered_parameter> p{{"mass_at_0", shares, {}, 1, 0, true}, {"mass_at_1", shares, {}, 1, 0, true},
                                             {"mass_at_0", shares, {}, 2, 0, true}, {"mass_at_1", shares, {}, 2, 0, true},
                                             {"component_weight", shares, {}, 1, 0, true}};
  const auto v = lm::detail_fit::natural_values(p, {{1.0}, {2.0}, {-1.0}, {0.5}, {0.3}});
  const double one = 1.0 + std::exp(1.0) + std::exp(2.0), two = 1.0 + std::exp(-1.0) + std::exp(0.5);
  CHECK(relative(v[0][0], std::exp(1.0) / one) < 1e-15);
  CHECK(relative(v[1][0], std::exp(2.0) / one) < 1e-15);
  CHECK(relative(v[2][0], std::exp(-1.0) / two) < 1e-15);
  CHECK(relative(v[3][0], std::exp(0.5) / two) < 1e-15);
  CHECK(relative(v[4][0], 1.0 / (1.0 + std::exp(-0.3))) < 1e-15);
  CHECK(lm::detail_fit::column_name(p[3]) == "mass_at_1[2]");
}

TEST_CASE("prediction: a link value is the sum of the equation, not the link of the parameter") {
  // the probability is 1 to the last digit in the third row
  lm::data_table t;
  t.add_column("y", numbers{0.0, 1.0, 1.0});
  t.add_column("x", numbers{-1.0, 0.5, 50.0});
  t.add_column("shift", numbers{0.25, 0.5, 0.0});
  lm::model_description m;
  m.response("y", lm::named_distrib("bernoulli"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::offset_term("shift");
  const lm::lowered_model low = lm::lower_plain_model(m, t, lm::validate(m, t, lm::missing_rule::refuse));
  const auto link = lm::detail_fit::link_values_of_rows(low, {0.5, 2.0}, {0.2, 0.9, 1.0});
  REQUIRE(link.size() == 1);
  CHECK(link[0] == numbers{-1.25, 2.0, 100.5});
}

TEST_CASE("prediction: a point of mass, and a number of trials below the first response") {
  const lm::compiled_form_request rows{};
  const auto compiled = [&](const lm::distrib_description& law) {
    try {
      (void)lm::find_compiled_form(law, rows);
      return true;
    } catch (const lm::model_error&) {
      return false;
    }
  };
  const lm::fit_options likelihood{.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12};
  if (lm::distrib_description law = lm::named_distrib("gamma1").adjusted_at(0.0); compiled(law)) {
    lm::data_table t;
    t.add_column("y", numbers{0.0, 1.5, 2.5, 0.0, 0.8, 3.0, 1.2, 0.9});
    lm::model_description m;
    m.response("y", law);
    const lm::fitted_model f = lm::fit(m, t, likelihood);
    const lm::result_table v = f.fitted_value_table({lm::predicted_parameters(), lm::predicted_link_values()});
    check_close("the mass is the share of zeros", v.numbers("mass_at_0")[0], 0.25, 1e-8);
    check_close("its logit", v.numbers("link(mass_at_0)")[0], std::log(1.0 / 3.0), 1e-7);
    check_close("the mean of the others", v.numbers("mu")[0], 9.9 / 6.0, 1e-8);
    CHECK(f.predict(t).columns() == f.fitted_value_table().columns());
  } else {
    MESSAGE("gamma1-adjusted is not in the program");
  }
  if (compiled(lm::named_distrib("binomial"))) {
    lm::data_table t;
    t.add_column("y", numbers{9.0, 3.0, 5.0, 2.0});
    t.add_column("size", numbers{10.0, 8.0, 9.0, 4.0});
    lm::model_description m;
    m.response("y", lm::named_distrib("binomial")).field("size", "size");
    const lm::fitted_model f = lm::fit(m, t, likelihood);
    lm::data_table fewer;
    fewer.add_column("size", numbers{2.0, 0.0});
    const lm::result_table p = f.predict(fewer);
    for (std::size_t i = 0; i < 2; ++i) check_close("the share of successes", p.numbers("mu")[i], 19.0 / 31.0, 1e-9);
  } else {
    MESSAGE("binomial-plain is not in the program");
  }
}
