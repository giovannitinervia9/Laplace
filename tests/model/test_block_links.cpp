// The link of a parameter of a law of coefficients: the table of the law, the penalty at the same value under two links,
// and what is refused.
#include "equation_common.hpp"
#include "refusal_common.hpp"

#include <laplace/model/validate.hpp>

#include <limits>

using namespace equation_test;

namespace {

lm::block_law_table table_of(lm::distrib_description law) { return lm::describe_block_law({{std::move(law)}, {"a", "b", "c"}}); }

lm::distrib_description gaussian_with(lm::map_description link) {
  return lm::named_distrib("gaussian1").link("sigma", std::move(link));
}

// one effect for each level of g, whose standard deviation has this link and, if asked, an equation
lm::model_description effects_with(std::optional<lm::map_description> link, bool equation) {
  lm::model_description d;
  auto u = d.effects("u", {.by = "g"});
  u.coordinate("level", link ? gaussian_with(*link) : lm::named_distrib("gaussian1"));
  if (equation) u.hyper("level.sigma") = lm::intercept_term() + lm::linear_term("of_g");
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = lm::intercept_term() + u["level"];
  return d;
}

void refused(code c, const std::string& text, const lm::distrib_description& law) {
  check_refused(c, "", text, [&] { table_of(law); });
}

}  // namespace

TEST_CASE("block links: the table of the law") {
  const lm::block_hyperparameter soft = table_of(gaussian_with(lm::softplus_map(1.0))).hyperparameters.at(0);
  CHECK(soft.default_link == lm::softplus_map(1.0));
  CHECK(soft.outer_map == lm::softplus_map(1.0));
  CHECK(soft.link_given);
  CHECK(lm::engine_hyperparameter(soft).max_outer_step == std::numeric_limits<double>::infinity());
  CHECK(lm::hyperparameter_natural_value(soft, 0.0) == doctest::Approx(std::log(2.0)).epsilon(1e-15));

  CHECK_FALSE(lm::engine_hyperparameter(table_of(gaussian_with(lm::log_map())).hyperparameters.at(0)).max_outer_step.has_value());
  const lm::block_hyperparameter plain = table_of(lm::named_distrib("gaussian1")).hyperparameters.at(0);
  CHECK_FALSE(plain.link_given);
  CHECK_FALSE(lm::engine_hyperparameter(plain).max_outer_step.has_value());

  // the other parameters keep theirs
  const auto t = table_of(lm::named_distrib("student_t1").link("nu", lm::softplus_map(2.0))).hyperparameters;
  CHECK(t.at(0) == table_of(lm::named_distrib("student_t1")).hyperparameters.at(0));
  CHECK(t.at(1).default_link == lm::softplus_map(2.0));

  // the standard deviation of a random walk is a parameter of a law of one number too
  const auto walk = table_of(lm::mvgaussian_distrib(lm::random_walk_structure(1)).link("sd", lm::softplus_map(1.0)));
  CHECK(walk.hyperparameters.at(0).outer_map == lm::softplus_map(1.0));
}

TEST_CASE("block links: one penalty on two scales") {
  const lm::lowered_penalties on_log = penalties_of(effects_with({}, false));
  const lm::lowered_penalties on_softplus = penalties_of(effects_with(lm::softplus_map(1.0), false));
  const auto log_terms = lm::make_lowered_penalty_terms(on_log, 0), soft_terms = lm::make_lowered_penalty_terms(on_softplus, 0);
  double value = 0.0, slope = 0.0;
  for (const double sigma : {0.3, 1.0, 4.0}) {
    const numbers x = point_of(5, 1);
    const criterion_sum a = evaluate(log_terms, lm::lowered_outer_hyperparameters(on_log), x, {std::log(sigma)});
    const criterion_sum b = evaluate(soft_terms, lm::lowered_outer_hyperparameters(on_softplus), x, {std::log(std::expm1(sigma))});
    value = std::fmax(value, relative(b.value, a.value));
    slope = std::fmax(slope, relative(b.u.at(0), a.u.at(0) * -std::expm1(-sigma) / sigma));
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) std::printf("one penalty on two scales %.3g %.3g\n", value, slope);
  CHECK(value <= 1e-14);
  CHECK(slope <= 1e-13);
}

TEST_CASE("block links: an equation is on the scale of the link") {
  const lm::lowered_penalties p = penalties_of(effects_with(lm::softplus_map(1.0), true));
  CHECK(coordinate_names(p) == labels{"sigma: intercept", "sigma: of_g"});
  check_values("a standard deviation on the scale of softplus", p, 5, [](const numbers& x, const numbers& u) {
    double s = 0.0;
    for (std::size_t g = 0; g < 3; ++g)
      s += gaussian_part(x[2 + g], std::log1p(std::exp(u[0] + u[1] * (7.0 + static_cast<double>(g)))));
    return s;
  });
}

TEST_CASE("block links: what is refused") {
  refused(code::unknown_name, "`gaussian1` has no parameter `sd`; its parameters are `sigma`",
          lm::named_distrib("gaussian1").link("sd", lm::log_map()));
  refused(code::not_applicable,
          "`mu` of `gaussian1` is the location of a block of coefficients, which can only be held, and takes no link",
          lm::named_distrib("gaussian1").link("mu", lm::identity_map()));
  refused(code::unsupported_combination,
          "`sd` of `mvgaussian`: the law takes it on the scale of `log`, and no other link. Leave the link out",
          lm::mvgaussian_distrib(lm::scaled_identity_structure()).link("sd", lm::log_map()));
  refused(code::unsupported_combination,
          "`sigma` of `group_lasso`: the law takes it on the scale of `log`, and no other link. Leave the link out",
          lm::named_distrib("group_lasso").hold("sigma", 1.0).link("sigma", lm::softplus_map(1.0)));
  refused(code::invalid_number, "the map `softplus`: the sharpness must be positive", gaussian_with(lm::softplus_map(-1.0)));
  refused(code::not_applicable,
          "the link `logit` of `sigma` of `gaussian1` is defined on numbers above 0 and below 1, and the values of `sigma` are "
          "numbers above 0. Choose a link with the domain of the parameter, or leave it out",
          gaussian_with(lm::logit_map()));
  refused(code::not_applicable,
          "the link `identity` of `sigma` of `gaussian1` is defined on the real numbers, and the values of `sigma` are "
          "numbers above 0. Choose a link with the domain of the parameter, or leave it out",
          gaussian_with(lm::identity_map()));
  refused(code::not_applicable,
          "the link `sqrt` of `sigma` of `gaussian1` does not go from minus infinity to infinity, and the search needs that. "
          "Use `log`, or leave the link out",
          gaussian_with(lm::sqrt_map()));

  // one number cannot be on two scales
  lm::distrib_description a = lm::named_distrib("gaussian1").hyper("sigma", lm::shared("s"));
  lm::distrib_description b = a;
  b.link("sigma", lm::softplus_map(1.0));
  check_refused(code::unsupported_combination, "",
                "`a.sigma` and `b.sigma` cannot be one hyperparameter: their laws read it on different scales",
                [&] { lm::describe_block_law({{a, b}, {"a", "b"}}); });

  // the parameters of a response have their link in their equation
  lm::model_description m;
  m.response("y", gaussian_with(lm::softplus_map(1.0)));
  try {
    lm::validate(m, small_table());
    FAIL_CHECK("nothing was refused");
  } catch (const lm::model_validation_error& e) {
    CHECK(std::string(e.what()).find("`sigma` of `gaussian1`: the link of a parameter of a response is given in its equation. "
                                     "Give the link to the equation of `sigma`") != std::string::npos);
  }
}

TEST_CASE("block links: the text of a description") {
  const lm::model_description with = effects_with(lm::softplus_map(1.0), false);
  const std::string text = lm::description_text(with);
  std::string packed = text;
  std::erase_if(packed, [](char c) { return c == ' ' || c == '\n'; });
  CHECK(packed.find("\"links\":{\"sigma\":{\"name\":\"softplus\",\"numbers\":[1]}}") != std::string::npos);
  CHECK(lm::description_from_text(text) == with);
  CHECK(lm::description_text(effects_with({}, false)).find("\"links\"") == std::string::npos);
}
