// units_to_compile(): the units that a model lacks, without its data, against those that check() names with them.
#include "plan_common.hpp"

#include <functional>

using namespace plan_test;

namespace {

using texts = std::vector<std::string>;

// The units that check() names, one after the other: the form of the law is entered and check() is asked again. Its other
// refusals of these models, such as a limit of the engine, are left out: units_to_compile() does not see them.
texts units_of_check(const lm::model_description& m, const lm::data_table& data) {
  const catalogue_guard guard;
  texts units;
  const auto ask = [&] {
    try {
      lm::check(m, data);
    } catch (const lm::model_validation_error& error) {
      for (const lm::model_error& e : error.errors())
        if (!e.place().unit.empty()) units.push_back(e.place().unit);
    }
  };
  ask();
  const auto& law = *m.content().distrib;
  enter_form(law, false, everything(law));
  if (!lm::distrib_catalogue().entry(law.name).vector) enter_form(law, true, everything(law));
  ask();
  return units;
}

// The errors of a call as "code: text"; empty when it throws none.
texts errors_of(const std::function<void()>& call) {
  texts found;
  try {
    call();
  } catch (const lm::model_validation_error& error) {
    for (const lm::model_error& e : error.errors())
      found.push_back(std::to_string(static_cast<int>(e.code())) + ": " + e.what());
  }
  return found;
}

}  // namespace

TEST_CASE("units to compile: those that check() names, for each model of the descriptions") {
  for (const auto& [name, make] : model_description_test::all_models()) {
    CAPTURE(name);
    lm::model_description m = make();
    model_tables::add_response(name, m);
    const lm::data_table data = model_tables::table_of(name);
    const texts expected = units_of_check(m, data);
    CHECK(lm::units_to_compile(m) == expected);
    CHECK(!expected.empty());
  }
}

TEST_CASE("units to compile: those that check() names, for the other forms of a law") {
  const auto same = [](const std::string& unit, const lm::model_description& m) {
    CAPTURE(unit);
    CHECK(lm::units_to_compile(m) == texts{unit});
    CHECK(units_of_check(m, small_table()) == texts{unit});
  };
  same("gamma1-truncated", with_law("y", lm::named_distrib("gamma1").truncated({.to = 10.0})));
  same("poisson-adjusted", with_law("count", lm::named_distrib("poisson").adjusted_at(0.0)));
  same("gaussian1-transformed", with_law("y", lm::named_distrib("gaussian1").transformed(lm::log_map())));
  same("gaussian1-mixture2", with_law("y", lm::named_distrib("gaussian1").mixture(2)));
  same("mvgaussian-diagonal", with_law({"y", "y2"}, lm::mvgaussian_distrib(lm::diagonal_structure())));
  same("mvstudent-scaled", with_law({"y", "y2"}, lm::mvstudent_distrib()));
  same("multinomial-plain", with_law("g", lm::multinomial_distrib()));  // the categories are the levels of `g`
  same("ordinal-plain", with_law("g", lm::ordinal_distrib()));
}

TEST_CASE("units to compile: a form without a unit is refused as check() refuses it") {
  const lm::model_description m = with_law("count", lm::named_distrib("poisson").truncated({.to = 10.0}).inflated_at(0.0));
  const texts expected = errors_of([&] { lm::check(m, small_table()); });
  CHECK(expected.size() == 1);
  CHECK(errors_of([&] { lm::units_to_compile(m); }) == expected);
}

TEST_CASE("units to compile: the names") {
  CHECK(lm::units_to_compile(gaussian(lm::intercept_term())) == texts{"gaussian1-plain"});
  CHECK(lm::units_to_compile(with_law("y", lm::named_distrib("gaussian1"))) == texts{"gaussian1-plain"});
  CHECK(lm::units_to_compile(model_description_test::linear_regression()) == texts{"gaussian1-plain"});

  const auto one = [](const lm::model_description& m) {
    const texts u = lm::units_to_compile(m);
    REQUIRE(u.size() == 1);
    return u[0];
  };
  CHECK(one(model_description_test::interval_censored()).ends_with("-windowed"));
  CHECK(one(model_description_test::zero_inflated()).ends_with("-inflated"));
  CHECK(one(model_description_test::score_driven_scale()).ends_with("-recursion"));
  CHECK(one(model_description_test::latent_classes()).find("-latent") != std::string::npos);
  CHECK(one(model_description_test::hidden_states()).find("-regime") != std::string::npos);
  CHECK(one(model_description_test::smooth_of_predictor()).ends_with("-smooth"));
  CHECK(one(model_description_test::box_cox_shared_effects()).ends_with("-response"));

  const texts bp = lm::units_to_compile(model_description_test::break_points());
  REQUIRE(bp.size() == 2);
  CHECK(bp[1].ends_with("-breakpoint"));
}

TEST_CASE("units to compile: none when the program has them, and only the one that lacks") {
  const catalogue_guard guard;
  const lm::distrib_description gaussian1 = lm::named_distrib("gaussian1");
  enter_form(gaussian1, false, everything(gaussian1));
  CHECK(lm::units_to_compile(gaussian(lm::intercept_term())).empty());

  const texts bp = lm::units_to_compile(model_description_test::break_points());
  REQUIRE(bp.size() == 1);
  CHECK(bp[0].ends_with("-breakpoint"));
}

TEST_CASE("units to compile: the names of the columns do not count") {
  CHECK(lm::units_to_compile(gaussian(lm::intercept_term() + lm::linear_term("a column of no table"))) ==
        texts{"gaussian1-plain"});
  CHECK(lm::units_to_compile(gaussian(lm::intercept_term() + lm::random_term("no grouping"))) ==
        texts{"gaussian1-plain"});
}

TEST_CASE("units to compile: a wrong description is refused as check() refuses it") {
  lm::model_description unknown_param = gaussian(lm::intercept_term());
  unknown_param.parameter("kappa") = lm::intercept_term();

  lm::model_description hidden_kink = with_law("count", lm::named_distrib("poisson").hidden_states(2, {.order = "x"}));
  hidden_kink.parameter("mu").component(1) =
      lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(0.1)}));
  hidden_kink.parameter("mu").component(2) = lm::intercept_term();

  lm::model_description latent_formula = with_law("count", lm::named_distrib("poisson").latent_classes(2, {.by = "g"}));
  latent_formula.parameter("mu").component(1).link(lm::log_map()) =
      lm::formula_term("a + b * x", {{"a", lm::intercept_term()}, {"b", lm::intercept_term()}});
  latent_formula.parameter("mu").component(2) = lm::intercept_term();

  for (const lm::model_description& m : {unknown_param, hidden_kink, latent_formula}) {
    const texts expected = refusals(m);
    CHECK(!expected.empty());
    CHECK(errors_of([&] { lm::units_to_compile(m); }) == expected);
  }
}
