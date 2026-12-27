// The information criteria as a rule: the value of each candidate is that of the table of the fit with the value held, and
// the number of observations is the one that the table takes.
#include "selection_common.hpp"

using namespace selection_test;

namespace {

const std::string strength = "mu, penalized(X), lambda";

lm::fitted_model fit_path(const path_reference& r, const lm::fit_options& o) {
  return lm::fit(
      penalized_model(lm::named_distrib("poisson"), lm::lasso_law({.lambda = lm::candidate_values(r.shuffled())})), r.table, o);
}

double criterion_of(const lm::fitted_model& f, const std::string& name, std::optional<double> observations) {
  const lm::result_table t = f.information_criterion_table(observations);
  const auto& names = t.text("criterion");
  const auto at = std::ranges::find(names, name);
  REQUIRE(at != names.end());
  return t.numbers("value")[static_cast<std::size_t>(at - names.begin())];
}

std::size_t smallest(const numbers& v) { return static_cast<std::size_t>(std::ranges::min_element(v) - v.begin()); }

}  // namespace

TEST_CASE("selection: the information criteria of a Poisson lasso, and the number of observations that changes the choice") {
  const path_reference r("poisson", "lasso");
  struct expected_choice {
    std::string name;
    std::optional<double> observations;
    std::size_t row;
  };
  for (const expected_choice& e : {expected_choice{"conditional_bic", {}, 2}, {"conditional_bic", 2.0, 7},
                                   {"conditional_bic", 1e4, 0}, {"conditional_aic", {}, 3}, {"conditional_aic", 1e4, 3}}) {
    CAPTURE(e.name);
    CAPTURE(e.observations.value_or(0.0));
    const lm::fitted_model f = fit_path(r, by_rule(lm::information_criterion(e.name, e.observations)));
    check_path(f, r, strength, 5e-7);
    const numbers& score = f.selection_table().numbers("rule_value");
    const double price = e.name == "conditional_aic" ? 2.0 : std::log(e.observations.value_or(r.n));
    numbers reference;
    for (std::size_t i = 0; i < score.size(); ++i) {
      CAPTURE(i);
      reference.push_back(price * (1.0 + r.at(i, "nonzero")) - 2.0 * r.at(i, "log_likelihood"));  // the constant counts one
      check_close("criterion", score[i], reference[i], 5e-7);
      CHECK(std::isnan(f.selection_table().numbers("rule_standard_error")[i]));
    }
    CHECK(smallest(reference) == e.row);
    CHECK(chosen_row(f) == e.row);
    CHECK(f.selection()->fits == 9);
    CHECK(f.selection()->rule.observations == e.observations);
    // the result is the fit at the value chosen
    check_close("criterion of the fit chosen", criterion_of(f, e.name, e.observations), score[e.row], 1e-10);
  }
}

TEST_CASE("selection: a lasso without a rule is chosen by conditional_bic with the rows used") {
  const path_reference r("poisson", "lasso");
  lm::fit_options o;
  o.inner_tolerance = o.outer_tolerance = 1e-12;
  const lm::fitted_model f = fit_path(r, o), named = fit_path(r, by_rule(lm::information_criterion("conditional_bic", r.n)));
  CHECK(f.selection()->rule == lm::information_criterion("conditional_bic"));
  CHECK(chosen_row(f) == chosen_row(named));
  CHECK(f.selection_table().numbers("rule_value") == named.selection_table().numbers("rule_value"));
}

TEST_CASE("selection: the information criteria with weights and a scale on the criterion are those of the table") {
  et::rng r(41);
  numbers y, w;
  std::vector<int> g;
  for (int i = 0; i < 60; ++i) {
    g.push_back(i % 6), w.push_back(i % 4 == 0 ? 0.5 : 1.5);
    y.push_back(1.0 + 0.4 * (i % 6 - 2.5) + 0.5 * r.norm());
  }
  lm::data_table t;
  t.add_column("y", y);
  t.add_column("w", w);
  t.add_factor("g", g, labels{"a", "b", "c", "d", "e", "f"});
  const auto model = [](const lm::hyper_setting& sd) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.weights("w");
    m.parameter("mu") = lm::intercept_term() + lm::random_term("g", {"1"}, {.hyper = {{"sd", sd}}});
    return m;
  };
  const numbers sds = {0.02, 0.1, 0.3, 1.0, 5.0};  // the strongest first
  lm::fit_options alone;
  alone.inner_tolerance = alone.outer_tolerance = 1e-12;
  std::vector<lm::fitted_model> held;
  for (const double sd : sds) held.push_back(lm::fit(model(lm::hold_value(sd)), t, alone));
  std::vector<std::size_t> rows;
  for (const std::string name : {"conditional_aic", "conditional_bic"})
    for (const std::optional<double> m : {std::optional<double>(), std::optional(6.0), std::optional(1e9)}) {
      CAPTURE(name);
      CAPTURE(m.value_or(0.0));
      const lm::fitted_model f = lm::fit(model(lm::candidate_values(sds)), t, by_rule(lm::information_criterion(name, m)));
      const numbers& score = f.selection_table().numbers("rule_value");
      REQUIRE(score.size() == sds.size());
      numbers table;
      for (std::size_t i = 0; i < sds.size(); ++i) {
        table.push_back(criterion_of(held[i], name, m));
        check_close("criterion with a scale", score[i], table[i], 1e-7);
      }
      CHECK(chosen_row(f) == smallest(table));
      if (name == "conditional_bic") rows.push_back(chosen_row(f));
    }
  CHECK(rows[2] < rows[1]);  // a larger number chooses a stronger penalty
  // the default is the sum of the weights, 75, and not the 60 rows
  CHECK(criterion_of(held[2], "conditional_bic", {}) == criterion_of(held[2], "conditional_bic", 75.0));
}

TEST_CASE("selection: a difference of coefficients at its kink has no degrees of freedom, and the choice is refused") {
  const path_reference r("poisson", "lasso");
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  const lm::distrib_description law = lm::lasso_law({.lambda = lm::candidate_values({1e3, 1e-3})});
  m.parameter("mu") = lm::intercept_term() + lm::penalized_term("X", law, {.difference_order = 1});
  lm::fit_options o = by_rule(lm::information_criterion("conditional_bic"));
  const lm::model_error e = error_of([&] { (void)lm::fit(m, r.table, o); });
  CAPTURE(std::string(e.what()));
  CHECK(e.code() == code::unsupported_combination);
  CHECK(std::string(e.what()).find("lambda = 1000 are not computed in this version: a penalty on differences of coefficients "
                                   "has one at its kink. Choose by cross-validation") != std::string::npos);
}
