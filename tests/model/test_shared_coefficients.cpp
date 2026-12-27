// Coefficients with a shared name: the counts and the roles of the plan, the text, and what is refused.
#include "plan_same_common.hpp"

using namespace plan_same_test;

namespace {

lm::model_description gaussian(lm::term_sum mu, lm::term_sum sigma) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = std::move(mu);
  m.parameter("sigma") = std::move(sigma);
  return m;
}

const lm::term_sum one{lm::intercept_term()};

auto shared_x(const std::string& name = "b") { return lm::linear_term("x").share("x", name); }

void refused(const lm::model_description& m, code expected, const std::string& text) {
  CAPTURE(text);
  const std::vector<std::string> found = refusals(m);
  REQUIRE(found.size() == 1);
  CAPTURE(found.front());
  CHECK(found.front().starts_with(std::to_string(static_cast<int>(expected)) + ": "));
  CHECK(found.front().find(text) != std::string::npos);
}

}  // namespace

TEST_CASE("shared coefficients: the plan counts one number, with the role of a location if it feeds one") {
  const auto m = gaussian(one + shared_x(), one + shared_x());
  check_same("one column", m);
  check_same("a constant", gaussian(lm::intercept_term().share("intercept", "a") + lm::linear_term("x"),
                                    lm::intercept_term().share("intercept", "a")));
  check_same("levels", gaussian(one + lm::linear_term("g").share("g[b]", "u").share("g[c]", "u"), one));
  const lm::model_plan p = plan_of(m);
  CHECK(count_of(p, "numbers on the criterion") == 1);  // the constant of sigma
  int found = 0;
  for (const lm::planned_term& t : p.terms)
    if (t.coefficients == std::vector<std::string>{"x"}) {
      ++found;
      CHECK(t.role == lm::integrated);
      CHECK(t.reason.ends_with("shared as `b`"));
    }
  CHECK(found == 2);
  const auto chosen = [] { return shared_x().role("x", lm::on_criterion); };
  CHECK(count_of(plan_of(gaussian(one + chosen(), one + chosen())), "numbers on the criterion") == 2);
}

TEST_CASE("shared coefficients: one term in the equation of several components or columns") {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1").mixture(2));
  m.parameter("mu").per_component() = one + shared_x();
  check_same("the components", m);
  lm::model_description v;
  v.response(lm::column_response({"y", "y2"}), lm::mvgaussian_distrib());
  v.parameter("mu") = one + shared_x();
  check_same("the columns", v);
  const auto low = lm::lower_plain_model(v, same_table(), lm::validate(v, same_table()));
  int slopes = 0;
  for (const lm::lowered_coordinate& c : low.coordinates) slopes += c.label == "x";
  CHECK(slopes == 1);
}

TEST_CASE("shared coefficients: the text has them, and nothing when there are none") {
  const std::string key = "\"shared_coefficients\"";
  CHECK(lm::description_text(gaussian(one + shared_x(), one + shared_x())).find(key) != std::string::npos);
  CHECK(lm::description_text(gaussian(one + lm::linear_term("x"), one)).find(key) == std::string::npos);
}

TEST_CASE("shared coefficients: refusals") {
  refused(gaussian(one + shared_x(), one), code::missing_statement, "only one coefficient has the shared name `b`");
  refused(gaussian(one + shared_x(), one + shared_x().hold("x", 1.0)), code::contradictory_statement, "another held value");
  refused(gaussian(one + shared_x(), one + shared_x().role(lm::integrated)), code::contradictory_statement, "another role");
  refused(gaussian(one + lm::smooth_term("x").share("basis[1]", "b"), one), code::not_applicable, "of a linear term");
  const auto held = [] { return lm::linear_term("x").hold(1.0).share("x", "b"); };
  const std::vector<std::string> found = refusals(gaussian(one + held(), one));
  REQUIRE(!found.empty());
  CHECK(found.front().find("all its coefficients are held, and some have a shared name") != std::string::npos);
  refused(gaussian(one + lm::linear_term("x").share("x", ""), one), code::empty_name, "is empty");
  const auto wrong = gaussian(one + shared_x(), one + lm::linear_term("z").share("x", "b"));
  const auto rows = lm::validate(wrong, same_table());
  CHECK_THROWS_WITH_AS(lm::lower_plain_model(wrong, same_table(), rows), doctest::Contains("no coefficient `x`"), lm::model_error);

  lm::model_description m = gaussian(one, one);
  auto u = m.effects("u", {.by = "g", .size = 2});
  u.hyper("sd[1]") = lm::intercept_term() + lm::linear_term("of_g").share("of_g", "b");
  m.parameter("mu") = one + u[1] + lm::column("z") * u[2];
  m.parameter("sigma") = one + lm::linear_term("of_g").share("of_g", "b");
  refused(m, code::unsupported_combination, "only the equations of the parameters");
}

TEST_CASE("smooth of a value by a number: the text and the refusals") {
  const auto curve = [](const std::string& by) {
    return lm::smooth_of_term(lm::linear_term("z"), {.range = lm::value_range{-2.0, 3.0}, .by = by});
  };
  CHECK(lm::description_text(gaussian(one + curve("x"), one)).find("\"by\"") != std::string::npos);
  CHECK(lm::description_text(gaussian(one + curve(""), one)) != lm::description_text(gaussian(one + curve("x"), one)));
  refused(gaussian(one + curve("g"), one), code::unsupported_combination, "`g`");
  const std::vector<std::string> unknown = refusals(gaussian(one + curve("no_such_column"), one));
  REQUIRE(!unknown.empty());
  CHECK(unknown.front().find("no_such_column") != std::string::npos);
}
