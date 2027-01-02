// check() of models with a break-point term: the plan against the engine's model of the lowering, what both refuse, and what
// check() alone refuses.
#include "plan_same_common.hpp"

#include <functional>

// check() refuses every such model in the end, because no unit fits it yet; this is its plan before that.
namespace laplace::model::detail_plan {
model_plan plan_without_units(const model_description& model, const data_table& data, const fit_options& options);
}

using namespace plan_same_test;
using namespace lm;

namespace {

const std::string no_unit = "112: no compiled unit fits break-points with the law `gaussian1`";

term_sum one() { return intercept_term(); }
term_sum by_subject() { return one() + random_term("g"); }
break_point_model_term breaks(int count = 1, break_point_change kind = slope_change) {
  return break_point_term("x", {.kind = kind, .count = count}).position(by_subject());
}

model_plan plan_before_units(const model_description& m, const fit_options& options = {}, const data_table& data = same_table()) {
  const catalogue_guard guard;
  enter_form(*m.content().distrib, false, everything(*m.content().distrib));
  return detail_plan::plan_without_units(m, data, options);
}

// Both take the model, and the counts are those of the engine's model.
void check_taken(const std::string& name, const model_description& m) {
  CAPTURE(name);
  lowered_model low;
  try {
    low = lower_plain_model(m, same_table(), validate(m, same_table()));
  } catch (const model_error& error) {
    if (lacks_formulas(error)) return;
    throw;
  }
  lower_penalties(m, same_table(), low);
  const std::vector<std::string> found = refusals(m, same_table());
  REQUIRE(found.size() == 1);
  CHECK(found[0].starts_with(no_unit));
  const model_plan p = plan_before_units(m);
  check_same_counts(p, low.spec);
  CHECK(p.route == fit_route::break_points);
}

model_description with_mean_of(const std::string& law, const term_sum& mean) {
  model_description m = with_law("y", named_distrib(law));
  m.parameter("mu") = mean;
  return m;
}

// check() alone refuses it, once
void check_refused(const model_description& m, code expected, const std::string& text, const fit_options& options = {}) {
  CAPTURE(text);
  const std::vector<std::string> found = refusals(m, same_table(), options);
  REQUIRE(found.size() == 1);
  CAPTURE(found[0]);
  CHECK(found[0].starts_with(std::to_string(static_cast<int>(expected)) + ": "));
  CHECK(found[0].find(text) != std::string::npos);
}

}  // namespace

TEST_CASE("plan of break-points: the counts of the engine's model") {
  check_taken("one", gaussian(one() + linear_term("x") + breaks()));
  check_taken("no other term", gaussian(breaks()));
  check_taken("two, of both kinds", gaussian(one() + breaks(2, slope_and_jump_change).change(by_subject())));
  check_taken("a variable of the subject", gaussian(one() + breaks().change(one() + linear_term("of_g"))));
  model_description m = gaussian(one() + random_term("g", {"1", "x"}) + breaks());
  m.parameter("sigma") = one() + breaks(1, jump_change);
  check_taken("in two equations", m);
  m = gaussian(one());
  auto u = m.effects("u", {.by = "g", .size = 3});
  m.parameter("mu") = one() + u[1] + break_point_term("x").position(one() + u[2]).change(one() + u[3]);
  check_taken("a block", m);
  m = gaussian(one());
  const auto start = m.value("start", one());
  m.parameter("mu") = one() + breaks(2).position(start + random_term("g"));
  check_taken("a declared value read by two positions", m);
  check_taken("beside a formula", gaussian(one() + formula_term("a * exp(-b * x)", {{"a", one()}, {"b", one()}}) + breaks()));
  check_taken("inside a formula", gaussian(formula_term("exp(a) + x", {{"a", one() + breaks()}})));
}

TEST_CASE("plan of break-points: route, roles, starts and remarks") {
  const model_plan p = plan_before_units(gaussian(one() + breaks(2)));
  CHECK(p.route_reason == "a break-point term with effects of `g`");
  CHECK(roles(p) == std::vector<std::string>{
                        "mu: intercept -> criterion", "mu.change[1]: intercept -> criterion",
                        "mu.position[1]: intercept -> criterion", "mu.position[1]: random(g) -> integrated",
                        "mu.change[2]: intercept -> criterion", "mu.position[2]: intercept -> criterion",
                        "mu.position[2]: random(g) -> integrated", "sigma: intercept -> criterion"});
  CHECK(count_of(p, "numbers on the criterion") == 8);  // two sd and six coefficients
  CHECK(count_of(p, "starts") == 10);                   // two places of five
  const auto limit = [&](const char* what) { return std::ranges::find(p.counts, what, &planned_count::what)->limit; };
  CHECK(limit("linear predictors") == 4);
  CHECK(limit("groupings") == 1);
  CHECK(limit("starts") == 100);
  CHECK(p.starts == std::vector<planned_start>{{"mu.change[1]", start_origin::break_point}, {"mu.position[1]", start_origin::break_point},
                                               {"mu.change[2]", start_origin::break_point}, {"mu.position[2]", start_origin::break_point},
                                               {"mu", start_origin::law}, {"sigma", start_origin::law}});
  REQUIRE(p.remarks.size() == 3);
  CHECK(p.remarks[0].starts_with("The fit is by maximum likelihood in the coefficients that the subjects share"));
  CHECK(p.remarks[1] == "The equation of `mu` has a change of slope in `x` and no linear term of it: the slope before the "
                        "first "
                        "break-point is then zero on average.");
  CHECK(p.remarks[2].starts_with("The subjects have fewer than 3 different values of `x` on average"));

  const std::string slow = "The integral over the effects of a subject is computed by weighted points, and the fit can take minutes";
  CHECK(plan_before_units(gaussian(one() + breaks(3))).remarks.at(1).starts_with(slow));

  const model_description plain = gaussian(one() + linear_term("x") + breaks());
  CHECK(plan_before_units(plain).remarks.size() == 2);
  model_description other = with_law("count", named_distrib("poisson"));
  other.parameter("mu") = one() + linear_term("x") + breaks();
  CHECK(plan_before_units(other).remarks.at(1).starts_with(slow));
  fit_options fewer;
  fewer.break_points = break_point_fit_settings{.points = 1024};
  const model_plan few = plan_before_units(other, fewer);
  REQUIRE(few.remarks.size() == plan_before_units(other).remarks.size() + 1);
  fewer.break_points->places = 3;
  CHECK(count_of(plan_before_units(other, fewer), "starts") == 3);
  CHECK(few.remarks.at(2).starts_with("The option `points` asks for 1024 points of each subject, fewer than the 4096"));
  CHECK(plan_before_units(plain, fewer).remarks.size() == 2);  // no points on the faster route
  CHECK(plan_before_units(gaussian(one() + breaks(1, jump_change))).remarks.size() == 2);
  data_table one_subject;
  one_subject.add_column("y", numbers{1.5, 2.0, 0.5});
  one_subject.add_column("x", numbers{1, 2, 3});
  one_subject.add_factor("g", codes{0, 0, 0}, labels{"a"});
  CHECK(plan_before_units(gaussian(one() + breaks(1, jump_change)), {}, one_subject).remarks.size() == 1);

  // a start for the constant of a position is the only one; without a constant a position is not moved
  const model_plan started = plan_before_units(gaussian(one() + breaks(2)), {.starts = {{"mu.position[1]", "intercept", "intercept", 2.0}}});
  CHECK(count_of(started, "starts") == 1);
  CHECK(started.starts[1] == planned_start{"mu.position[1]", start_origin::user});
  CHECK(count_of(plan_before_units(gaussian(one() + breaks().position(random_term("g")))), "starts") == 1);
  CHECK(count_of(plan_before_units(gaussian(one() + breaks(6))), "starts") == 7);
}

TEST_CASE("plan and lowering of break-points: what an equation of a change or of a position takes") {
  const auto refuse = [](const std::string& name, const model_description& m, const std::string& text) {
    check_both_refuse(name, m, code::unsupported_combination, text);
  };
  refuse("smooth", gaussian(one() + breaks().change(smooth_term("x"))), "`smooth(x)` is none of these");
  refuse("offset", gaussian(one() + breaks().change(one() + offset_term("of_g"))), "`offset(of_g)` is none of these");
  refuse("penalized", gaussian(one() + breaks().change(one() + penalized_term("X", ridge_law()))), "is none of these");
  refuse("formula", gaussian(one() + breaks().change(term_sum(formula_term("a * 2", {{"a", one()}})))), "is none of these");
  refuse("break-point", gaussian(one() + breaks().change(one() + breaks())), "is none of these");
  refuse("random slope", gaussian(one() + breaks().change(one() + random_term("g", {"of_g"}))), "multiplies it");
  refuse("two effects", gaussian(one() + breaks().change(one() + random_term("g") + random_term("g", {.law = named_distrib("student_t1")}).named("other"))),
         "the equation of `change[1]` has two effects of the subject");
  const auto block = [](const std::function<term_sum(block_handle&)>& equation) {
    model_description m = with_law("y", named_distrib("gaussian1"));
    auto u = m.effects("u", {.by = "g", .size = 2});
    m.parameter("mu") = equation(u);
    return m;
  };
  refuse("multiplied", block([](auto& u) { return one() + u[1] + breaks().change(one() + u[2] * column("of_g")); }), "multiplies it");
  refuse("subtracted", block([](auto& u) { return one() + u[1] + breaks().change(one() - u[2]); }), "multiplies it");
}

TEST_CASE("plan and lowering of break-points: an effect has one place") {
  const auto block = [](const std::function<term_sum(block_handle&)>& equation) {
    model_description m = with_law("y", named_distrib("gaussian1"));
    auto u = m.effects("u", {.by = "g", .size = 2});
    m.parameter("mu") = equation(u);
    return m;
  };
  const auto refuse = [](const std::string& name, const model_description& m, const std::string& text) {
    check_both_refuse(name, m, code::unsupported_combination, text);
  };
  refuse("rows and term", block([](auto& u) { return one() + u[1] + breaks().position(one() + u[2]).change(one() + u[1]); }),
         "it enters the rows and a break-point");
  refuse("two effects of a break-point", block([](auto& u) { return one() + u[1] + breaks().position(one() + u[2]).change(one() + u[2]); }),
         "it enters two effects of break-points, and with a break-point term each effect has one place. Declare the block");
  refuse("one equation for two", block([](auto& u) { return one() + u[1] + breaks(2).position(one() + u[2]); }),
         "write one for each, with a coordinate of its own");
  model_description m = with_law("y", named_distrib("gaussian1"));
  const auto effect = m.value("effect", random_term("g"));
  m.parameter("mu") = one() + effect + breaks();
  m.parameter("sigma") = one() + effect;
  refuse("two linear predictors", m, "it enters two linear predictors");
  m = with_law("y", named_distrib("gaussian1"));
  const auto shared = m.value("shared", breaks());
  m.parameter("mu") = one() + shared;
  m.parameter("sigma") = one() + shared;
  refuse("a term in two", m, "a break-point term enters one linear predictor");
  // the same effect twice in one predictor is no second place
  check_taken("level and slope", block([](auto& u) { return one() + u[1] + u[1] * column("x") + u[2] + breaks(); }));
}

TEST_CASE("plan and lowering of break-points: what the rest of the model has") {
  const auto refuse = [](const std::string& name, const model_description& m, const std::string& text) {
    check_both_refuse(name, m, code::unsupported_combination, text);
  };
  const std::string smooth = "takes no smooth and no penalized term in this version";
  refuse("smooth", gaussian(one() + smooth_term("x") + breaks()), smooth);
  refuse("surface", gaussian(one() + tensor_smooth_term({"x", "z"}) + breaks()), smooth);
  refuse("smooth of a value", gaussian(one() + smooth_of_term(linear_term("z"), {.range = value_range{-2.0, 3.0}}) + breaks()), smooth);
  model_description m = gaussian(one() + breaks());
  m.parameter("sigma") = one() + penalized_term("X", ridge_law());
  refuse("penalized, in another equation", m, smooth);
  refuse("held effect", gaussian(one() + break_point_term("x").position(one() + random_term("g").hold(0.0))),
         "the effects of the subjects cannot be held at a value");
  refuse("two groupings", gaussian(one() + random_term("h") + breaks()), "here the effects are by `g`, `h`");
  m = with_law("y", named_distrib("gaussian1"));
  auto unit = m.coefficients("free", {.size = 2});
  m.parameter("mu") = one() + unit[1] * column("x") + unit[2] * column("z") + breaks();
  refuse("a block without a grouping", m, "takes no block without a grouping in this version. Give it one with `by`");
  unit.law(flat_law());
  refuse("a flat block", m, "takes no block without a grouping in this version");
  CHECK(refusals(m, same_table()).front().ends_with("in this version"));  // no remedy: a flat block takes no grouping
  m = with_law("y", named_distrib("gaussian1"));
  auto other = m.effects("u", {.by = "first", .size = 1});
  m.parameter("mu") = one() + break_point_term("x").position(one() + other[1].at("second"));
  refuse("a block read through another column", m, "here the effects are by `first`, `second`");
  m = with_law("y", named_distrib("gaussian1").mixture(2));
  m.parameter("mu").per_component() = one() + breaks();
  refuse("components", m, "a law with components");

  const auto rate = [](double by) { return formula_term("a * x + " + std::to_string(by), {{"a", linear_term("z")}}); };
  m = gaussian(one() + rate(1.0) + rate(2.0) + breaks());
  m.parameter("sigma") = one() + rate(3.0);
  check_both_refuse("predictors", m, code::capacity_exceeded, "the model needs 5 linear predictors and one with a break-point term holds 4");
}

TEST_CASE("plan of break-points: the laws of the effects") {
  const std::string kink = "has a kink, and the effects of the subjects have a smooth law";
  check_refused(gaussian(one() + breaks().change(one() + random_term("g", {.law = named_distrib("laplace1").hold("mu", 0.0).hold("sigma", 1.0)}))),
                code::unsupported_combination, kink);
  model_description m = with_law("y", named_distrib("gaussian1"));
  auto u = m.effects("u", {.by = "g", .size = 1});
  u.across_levels(random_walk_structure(1), {.order = "of_g"});
  m.parameter("mu") = one() + u[1] + breaks();
  check_refused(m, code::unsupported_combination, "its law ties the subjects");
  m = with_law("y", named_distrib("gaussian1"));
  auto v = m.effects("v", {.by = "g", .size = 1});
  v.hyper("sd") = one() + linear_term("of_g");
  m.parameter("mu") = one() + v[1] + breaks();
  check_refused(m, code::unsupported_combination, "an equation of a hyperparameter and a break-point term in one model: not verified");
}

TEST_CASE("plan of break-points: roles, starts and options") {
  const model_description plain = gaussian(one() + breaks());
  check_refused(gaussian(one() + linear_term("z").role(integrated) + breaks()), code::not_applicable, "Leave the role out");
  check_refused(gaussian(one() + breaks(2) + break_point_term("z", {.count = 2}).position(by_subject()) +
                         break_point_term("day").position(by_subject())),
                code::capacity_exceeded, "searched from 500 starts, and the limit is 100");
  check_refused(with_mean_of("laplace1", one() + breaks()), code::unsupported_combination,
                "the log-density of `laplace1` has no two continuous derivatives in `mu`");

  const auto with = [&](const fit_options& o, const std::string& name) {
    check_refused(plain, code::not_applicable, "option `" + name + "`: with a break-point term ", o);
  };
  with({.determinant_information = information_kind::observed}, "determinant_information");
  with({.inner_curvature = curvature_kind::observed}, "inner_curvature");
  with({.kink_correction = kink_correction_kind::none}, "kink_correction");
  with({.kink_integral = kink_integral_kind::expectation_propagation}, "kink_integral");
  with({.integral = adaptive_quadrature{}}, "integral");
  with({.kink_orthant_limit = 2}, "kink_orthant_limit");
  check_refused(plain, code::not_applicable,
                "option `least_distinct_values_per_segment`: the model has no break-point at places common to all the rows",
                {.least_distinct_values_per_segment = 5});
  with({.inner_tolerance = 1e-6}, "inner_tolerance");
  with({.selection = marginal_criterion_rule()}, "selection");
  check_refused(plain, code::not_applicable, "option `method`: a model with a break-point term is fitted by maximum likelihood",
                {.method = fit_method::penalized_likelihood});
  check_refused(plain, code::unsupported_combination, "option `device`", {.device = device_kind::gpu});
}

TEST_CASE("validation of break-points: the equations are constant within a subject") {
  const auto refuse = [](const term_sum& position, const term_sum& change, const std::string& text) {
    CAPTURE(text);
    try {
      validate(gaussian(one() + break_point_term("x").position(position).change(change)), same_table());
      FAIL("nothing was refused");
    } catch (const model_validation_error& e) {
      REQUIRE(e.errors().size() == 1);
      CHECK(e.errors()[0].code() == code::not_constant_in_level);
      CHECK(std::string(e.errors()[0].what()).find(text) != std::string::npos);
    }
  };
  const std::string in_level = ": column `z` must have one value in each level of `g`, and in the level `a` it is 0.5 at row 1 and -1 at row 2";
  refuse(by_subject() + linear_term("z"), one(), "term `break_point(x)`, position" + in_level);
  refuse(by_subject(), one() + linear_term("z"), "term `break_point(x)`, change" + in_level);  // the subject is that of the position
  model_description m = with_law("y", named_distrib("gaussian1"));
  auto u = m.effects("u", {.by = "g", .size = 1});
  m.parameter("mu") = one() + break_point_term("x").position(one() + u[1]).change(one() + linear_term("h"));
  CHECK_THROWS_WITH_AS(validate(m, same_table()), doctest::Contains("column `h` must have one value in each level of `g`"),
                       model_validation_error);
}

TEST_CASE("plan of break-points: the restricted likelihood asked for by name") {
  fit_options asked{.method = fit_method::marginal_laplace};
  const model_plan p = plan_before_units(gaussian(one() + breaks()), asked);
  CHECK(p.route == fit_route::break_points);
  CHECK(roles(p) == std::vector<std::string>{"mu: intercept -> integrated", "mu.change[1]: intercept -> integrated",
                                             "mu.position[1]: intercept -> integrated", "mu.position[1]: random(g) -> integrated",
                                             "sigma: intercept -> criterion"});
  CHECK(count_of(p, "numbers on the criterion") == 2);
  CHECK(p.remarks.at(0).starts_with("The fit is by restricted likelihood"));
  CHECK(p.remarks.at(1).starts_with("The intervals of the average positions are by maximum likelihood"));
  CHECK_NOTHROW(plan_before_units(gaussian(one() + linear_term("z").role(integrated) + breaks()), asked));

  model_description other = with_law("count", named_distrib("poisson"));
  other.parameter("mu") = one() + linear_term("x") + breaks();
  CHECK_NOTHROW(plan_before_units(gaussian(one() + breaks(2)), asked));
  check_refused(gaussian(one() + breaks(3)), code::unsupported_combination,
                "with 3 break-points the effects of a subject are integrated by weighted points", asked);
  model_description two = gaussian(one() + breaks());
  two.parameter("sigma") = one() + breaks();
  check_refused(two, code::unsupported_combination, "with several break-point terms", asked);
  check_refused(other, code::unsupported_combination,
                "with the law `poisson` the effects of a subject are integrated by weighted points", asked);
  model_description scale = gaussian(one() + breaks());
  scale.parameter("sigma") = intercept_term().role(integrated);
  check_refused(scale, code::not_applicable, "integrates only the coefficients that feed the location", asked);

  asked.break_points = break_point_fit_settings{.interval = {laplace::engine::wald_statistic{}, 0.95, 30}};
  CHECK(std::ranges::none_of(plan_before_units(gaussian(one() + breaks()), asked).remarks,
                             [](const std::string& r) { return r.starts_with("The intervals of"); }));
}
