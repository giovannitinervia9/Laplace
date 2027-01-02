// Certificate events for candidates left out of the choice: none when every candidate is kept, and one event with their
// count when some cannot be compared.
#include <laplace/model/save_fit.hpp>

#include <chrono>
#include <filesystem>
#include <string>

#include "selection_common.hpp"

using namespace selection_test;

namespace {

const lm::certificate_event* left_out_event(const lm::fitted_model& f) {
  const lm::certificate_event* found = nullptr;
  int count = 0;
  for (const lm::certificate_event& e : f.certificate().events)
    if (e.kind == lm::certificate_event_kind::points_left_out) {
      found = &e;
      ++count;
    }
  CHECK(count <= 1);
  return found;
}

void check_reasons(const lm::result_table& t) {
  for (std::size_t i = 0; i < t.row_count(); ++i) {
    CAPTURE(i);
    CHECK(t.text("reason")[i].empty() == std::isfinite(t.numbers("rule_value")[i]));
  }
}

}  // namespace

TEST_CASE("selection left out: no event when every candidate is kept") {
  const path_reference r("orthogonal_10", "lasso");
  const lm::model_description m =
      penalized_model(lm::named_distrib("gaussian1"), lm::lasso_law({.lambda = lm::candidate_values(r.strengths)}));
  for (const lm::selection_rule& rule :
       {lm::marginal_criterion_rule(), lm::information_criterion("conditional_bic"), lm::cross_validation({.folds = 2})}) {
    const lm::fitted_model f = lm::fit(m, r.table, by_rule(rule));
    CHECK(left_out_event(f) == nullptr);
    check_reasons(f.selection_table());
  }
}

TEST_CASE("selection left out: candidates left out add one event and the certificate is that of the chosen row") {
  const path_reference counts("poisson", "lasso");
  const lm::model_description m = penalized_model(
      lm::named_distrib("poisson"), lm::lasso_law({.lambda = lm::candidate_values({1e6, 0.6, 0.5})}));
  bool left_out_all_but_one = false;
  for (const int budget : {1, 2, 3, 4}) {
    CAPTURE(budget);
    lm::fit_options o = by_rule(lm::information_criterion("conditional_bic"));
    o.iteration_budget = budget;
    std::optional<lm::fitted_model> fit_result;
    try {
      fit_result.emplace(lm::fit(m, counts.table, o));
    } catch (const lm::model_error&) {
      MESSAGE("budget " << budget << ": model_error");
      continue;
    }
    const lm::fitted_model& f = *fit_result;
    const lm::result_table& t = f.selection_table();
    REQUIRE(t.row_count() == 3);
    check_reasons(t);
    long expected = 0;
    for (const double s : t.numbers("rule_value"))
      if (!std::isfinite(s)) ++expected;
    MESSAGE("budget " << budget << ": left out = " << expected);
    const lm::certificate_event* e = left_out_event(f);
    if (expected == 0) {
      CHECK(e == nullptr);
    } else {
      REQUIRE(e != nullptr);
      CHECK(e->name == "points_left_out");
      CHECK(e->count == expected);
      const std::string prefix = std::to_string(expected) + " of the 3 candidates ";
      CHECK(e->text.starts_with(prefix));
      const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
      const auto file = std::filesystem::temp_directory_path() / ("laplace_selection_left_out_" + std::to_string(ticks));
      lm::save_fitted_model(f, file);
      const lm::fitted_model again = lm::load_fitted_model(file);
      std::filesystem::remove(file);
      const lm::certificate_event* read = left_out_event(again);
      REQUIRE(read != nullptr);
      CHECK(read->text == e->text);
      CHECK(again.selection_table().text("reason") == t.text("reason"));
    }
    if (expected == 2) left_out_all_but_one = true;
    const std::size_t row = chosen_row(f);
    if (t.text("state")[row] == "converged") CHECK(f.certificate().state == lm::certificate_state::converged);
  }
  REQUIRE(left_out_all_but_one);
}

TEST_CASE("selection left out: the reason names the part of the data whose fit failed") {
  numbers y(20, 0.0), X;
  y[7] = 5.0;  // without the part of this row the response is constant, and sigma goes to 0
  for (int i = 0; i < 20; ++i) X.push_back(std::cos(1.3 * i));
  lm::data_table table;
  table.add_column("y", y);
  table.add_matrix("X", X, 20, 1, lm::matrix_order::row_major);
  const lm::model_description m =
      penalized_model(lm::named_distrib("gaussian1"), lm::lasso_law({.lambda = lm::candidate_values({2.0, 1.0})}));
  try {
    const lm::fitted_model f = lm::fit(m, table, by_rule(lm::cross_validation({.folds = 2})));
    FAIL("no candidate can be compared");
  } catch (const lm::model_error& e) {
    const std::string text = e.what();
    CAPTURE(text);
    CHECK(text.find("Without part ") != std::string::npos);
  }
}

TEST_CASE("selection left out: a curvature without a factor at the kinks has its event") {
  constexpr int n = 40;
  numbers y, X;
  y.reserve(n);
  X.reserve(2 * n);
  for (int i = 0; i < n; ++i) {
    const double xi = std::cos(1.3 * i);
    y.push_back(0.1 * xi + std::sin(2.1 * i));
    X.push_back(xi);
    X.push_back(xi);
  }
  lm::data_table table;
  table.add_column("y", y);
  table.add_matrix("X", X, n, 2, lm::matrix_order::row_major);
  const lm::model_description m =
      penalized_model(lm::named_distrib("gaussian1"), lm::lasso_law({.lambda = lm::hold_value(50.0)}));
  lm::fit_options o;
  o.method = lm::fit_method::marginal_laplace;
  o.kink_integral = lm::kink_integral_kind::orthant_sum;
  const lm::fitted_model f = lm::fit(m, table, o);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::not_converged);
  int count = 0;
  for (const lm::certificate_event& e : f.certificate().events)
    if (e.name == "no_curvature_factor_at_kinks") {
      ++count;
      CHECK(e.kind == lm::certificate_event_kind::failed_evaluation);
      CHECK(e.count > 0);
    }
  CHECK(count == 1);
}
