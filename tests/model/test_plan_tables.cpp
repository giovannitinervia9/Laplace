// plan_tables() and certificate_tables() on filled and default structs.
#include <doctest/doctest.h>

#include "../../src/model/plan_tables.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace lm = laplace::model;
namespace lt = laplace::model::detail_tables;
using texts = std::vector<std::string>;
using numbers = std::vector<double>;

constexpr double missing = std::numeric_limits<double>::quiet_NaN();

texts table_names(const std::vector<lt::named_result_table>& tables) {
  texts out;
  out.reserve(tables.size());
  for (const lt::named_result_table& t : tables) out.push_back(t.name);
  return out;
}

texts column_names(const lm::result_table& table) {
  texts out;
  out.reserve(table.columns().size());
  for (const lm::result_column& c : table.columns()) out.push_back(c.name);
  return out;
}

void check_numbers(const numbers& actual, const numbers& expected) {
  REQUIRE(actual.size() == expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    CAPTURE(i);
    if (std::isnan(expected[i])) {
      CHECK(std::isnan(actual[i]));
    } else {
      CHECK(actual[i] == expected[i]);
    }
  }
}

}  // namespace

TEST_CASE("plan_tables: every member of a filled model_plan") {
  lm::model_plan plan;
  plan.route = lm::fit_route::penalized_likelihood;
  plan.route_reason = "no hyperparameters to estimate";
  plan.law.law = "student_t1";
  plan.law.form = "student_t1(windowed)";
  plan.law.cost = "quadrature";
  plan.law.needed = {
      .rows = true,
      .smooth_of_value = false,
      .response_through_node = true,
      .score_recursion = true,
      .hidden_states = 2,
      .latent_classes = 3,
      .vector_response = false,
      .third_cumulant = true,
  };
  plan.law.windowed = true;
  plan.law.held_by_offset = {"nu", "phi"};
  plan.law.expected_information = true;
  plan.step = lm::recursion_step_choice::joint_levels;
  plan.links = {
      {"mu", lm::bounded_map(-2.5, 7.5), false, false},
      {"sigma", lm::log_map(), true, true},
  };
  plan.terms = {
      {"mu", "linear(x, z)", {"x", "z"}, lm::coordinate_role::on_criterion, "user choice"},
      {"sigma", "intercept", {}, std::nullopt, "fixed by law"},
  };
  plan.hyperparameters = {
      {"mu", "smooth(x)", "a", "smoothing", lm::hyper_state::candidates, "shared_s", {"intercept", "linear(z)"}, 7},
  };
  plan.counts = {
      {"predictors", 4, std::nullopt, "mu, sigma"},
      {"hidden_states", 2, 8, "chain"},
  };
  plan.starts = {
      {"mu", lm::start_origin::user},
      {"sigma", lm::start_origin::law},
      {"correlation", lm::start_origin::margins},
      {"mu.Asym", lm::start_origin::curve},
      {"component_weight", lm::start_origin::components},
  };
  plan.options.determinant_information = lm::information_kind::expected;
  plan.options.inner_curvature = lm::curvature_kind::observed;
  plan.options.kink_correction = lm::kink_correction_kind::cubic;
  plan.options.kink_integral = std::nullopt;
  plan.options.kink_orthant_limit = 5;
  plan.options.least_distinct_values_per_segment = 12;
  plan.options.restarts = 10;
  plan.options.selection = lm::cross_validation({.folds = 4, .by = "id", .one_standard_error = true});
  plan.candidate_count = 7;
  plan.fit_count = 36;
  plan.remarks = {"first remark", "second remark"};
  plan.remark_codes = {"first_code", "second_code"};
  plan.rows = {0, 2, 5};

  const std::vector<lt::named_result_table> tables = lt::plan_tables(plan);
  CHECK(table_names(tables) ==
        texts{"summary", "links", "terms", "hyperparameters", "counts", "starts", "remarks", "rows"});

  {
    const lm::result_table& summary = tables[0].table;
    CHECK(column_names(summary) == texts{"name", "text", "number"});
    CHECK(summary.text("name") ==
          texts{"route", "route_reason", "law", "form", "form_cost", "held_by_offset", "windowed",
                "expected_information", "needs_rows", "needs_smooth_of_value", "needs_response_through_node",
                "needs_score_recursion", "needs_hidden_states", "needs_latent_classes", "needs_vector_response",
                "needs_third_cumulant", "recursion_step", "candidate_count", "fit_count",
                "determinant_information", "inner_curvature", "kink_correction", "kink_integral",
                "kink_orthant_limit", "integral_points", "least_distinct_values_per_segment", "restarts", "selection_kind", "selection_folds", "selection_criterion",
                "selection_by", "selection_one_standard_error", "selection_observations", "inner_optimizer", "outer_optimizer"});
    CHECK(summary.text("text") ==
          texts{"penalized_likelihood", "no hyperparameters to estimate", "student_t1", "student_t1(windowed)",
                "quadrature", "nu, phi", "", "", "", "", "", "", "", "", "", "", "joint_levels", "", "", "expected",
                "observed", "cubic", "", "", "", "", "", "cross_validation", "", "", "id", "", "", "", ""});
    check_numbers(summary.numbers("number"),
                  numbers{missing, missing, missing, missing, missing, missing, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0,
                          2.0, 3.0, 0.0, 1.0, missing, 7.0, 36.0, missing, missing, missing, missing, 5.0, 0.0, 12.0, 10.0,
                          missing, 4.0, missing, missing, 1.0, missing, missing, missing});
  }

  {
    const lm::result_table& links = tables[1].table;
    CHECK(column_names(links) == texts{"parameter", "link", "numbers", "by_default", "constant"});
    CHECK(links.text("parameter") == texts{"mu", "sigma"});
    CHECK(links.text("link") == texts{"bounded", "log"});
    CHECK(links.text("numbers") == texts{"-2.5, 7.5", ""});
    check_numbers(links.numbers("by_default"), numbers{0.0, 1.0});
    check_numbers(links.numbers("constant"), numbers{0.0, 1.0});
  }

  {
    const lm::result_table& terms = tables[2].table;
    CHECK(column_names(terms) == texts{"equation", "term", "coefficient", "role", "reason"});
    CHECK(terms.text("equation") == texts{"mu", "mu", "sigma"});
    CHECK(terms.text("term") == texts{"linear(x, z)", "linear(x, z)", "intercept"});
    CHECK(terms.text("coefficient") == texts{"x", "z", ""});
    CHECK(terms.text("role") == texts{"on_criterion", "on_criterion", "held"});
    CHECK(terms.text("reason") == texts{"user choice", "user choice", "fixed by law"});
  }

  {
    const lm::result_table& hyper = tables[3].table;
    CHECK(column_names(hyper) ==
          texts{"equation", "term", "part", "name", "state", "shared_name", "equation_terms", "candidates"});
    CHECK(hyper.text("equation") == texts{"mu"});
    CHECK(hyper.text("term") == texts{"smooth(x)"});
    CHECK(hyper.text("part") == texts{"a"});
    CHECK(hyper.text("name") == texts{"smoothing"});
    CHECK(hyper.text("state") == texts{"candidates"});
    CHECK(hyper.text("shared_name") == texts{"shared_s"});
    CHECK(hyper.text("equation_terms") == texts{"intercept; linear(z)"});
    check_numbers(hyper.numbers("candidates"), numbers{7.0});
  }

  {
    const lm::result_table& counts = tables[4].table;
    CHECK(column_names(counts) == texts{"what", "count", "limit", "detail"});
    CHECK(counts.text("what") == texts{"predictors", "hidden_states"});
    check_numbers(counts.numbers("count"), numbers{4.0, 2.0});
    check_numbers(counts.numbers("limit"), numbers{missing, 8.0});
    CHECK(counts.text("detail") == texts{"mu, sigma", "chain"});
  }

  {
    const lm::result_table& starts = tables[5].table;
    CHECK(column_names(starts) == texts{"parameter", "origin"});
    CHECK(starts.text("parameter") == texts{"mu", "sigma", "correlation", "mu.Asym", "component_weight"});
    CHECK(starts.text("origin") == texts{"user", "law", "margins", "curve", "components"});
  }

  {
    const lm::result_table& remarks = tables[6].table;
    CHECK(column_names(remarks) == texts{"text", "code"});
    CHECK(remarks.text("text") == texts{"first remark", "second remark"});
    CHECK(remarks.text("code") == texts{"first_code", "second_code"});
  }

  {
    const lm::result_table& rows = tables[7].table;
    CHECK(column_names(rows) == texts{"row"});
    check_numbers(rows.numbers("row"), numbers{1.0, 3.0, 6.0});
  }
}

TEST_CASE("plan_tables: default model_plan") {
  const std::vector<lt::named_result_table> tables = lt::plan_tables(lm::model_plan{});
  CHECK(table_names(tables) ==
        texts{"summary", "links", "terms", "hyperparameters", "counts", "starts", "remarks", "rows"});

  CHECK(column_names(tables[0].table) == texts{"name", "text", "number"});
  CHECK(tables[0].table.row_count() == 29);

  CHECK(column_names(tables[1].table) == texts{"parameter", "link", "numbers", "by_default", "constant"});
  CHECK(tables[1].table.row_count() == 0);
  CHECK(tables[1].table.text("parameter").empty());
  CHECK(tables[1].table.numbers("by_default").empty());

  CHECK(column_names(tables[2].table) == texts{"equation", "term", "coefficient", "role", "reason"});
  CHECK(tables[2].table.row_count() == 0);
  CHECK(tables[2].table.text("coefficient").empty());

  CHECK(column_names(tables[3].table) ==
        texts{"equation", "term", "part", "name", "state", "shared_name", "equation_terms", "candidates"});
  CHECK(tables[3].table.row_count() == 0);
  CHECK(tables[3].table.text("equation_terms").empty());

  CHECK(column_names(tables[4].table) == texts{"what", "count", "limit", "detail"});
  CHECK(tables[4].table.row_count() == 0);
  CHECK(tables[4].table.numbers("limit").empty());
  CHECK(tables[4].table.text("what").empty());

  CHECK(column_names(tables[5].table) == texts{"parameter", "origin"});
  CHECK(tables[5].table.row_count() == 0);
  CHECK(tables[5].table.text("origin").empty());

  CHECK(column_names(tables[6].table) == texts{"text", "code"});
  CHECK(tables[6].table.row_count() == 0);
  CHECK(tables[6].table.text("text").empty());
  CHECK(tables[6].table.text("code").empty());

  CHECK(column_names(tables[7].table) == texts{"row"});
  CHECK(tables[7].table.row_count() == 0);
  CHECK(tables[7].table.numbers("row").empty());
}

TEST_CASE("certificate_tables: every member of a filled fit_certificate") {
  lm::fit_certificate cert;
  cert.state = lm::certificate_state::boundary;
  cert.reason = "reached domain boundary";
  cert.reason_code = "at_boundary";
  cert.stopped_by_request = true;
  cert.route = lm::fit_route::penalized_likelihood;
  cert.criterion_search = lm::search_summary{"converged", 12.5, 1e-9, 1e-6, 7, 15, 8, 4};
  cert.coefficient_search = lm::search_summary{"step_limit", 4.25, 2e-5, 1e-7, 12, 30, 14, 9};
  cert.coefficient_curvature = lm::curvature_summary{true, 0.25, 16.0};
  cert.determinant_curvature = lm::curvature_summary{false, -0.5, 8.5};
  cert.criterion_curvature = lm::curvature_summary{true, 1.25, 9.75};
  cert.boundary = {
      {"mu.smooth(x)", "smoothing", 1e-8, -1},
      {"u", "sd[1]", 0.0, 1},
  };
  cert.coefficients_at_kink = {"x1", "x2"};
  cert.break_points = lm::break_point_integration{false, "two break-points", 512, 0.25, 0.125, {"s3", "s9"}, 0.0625, 0.03125, 0.75};
  cert.events = {
      {lm::certificate_event_kind::fallback, "expected_step", 2, "used expected curvature"},
      {lm::certificate_event_kind::inexact_integral, "ep_kink", 1, "used expectation propagation"},
      {lm::certificate_event_kind::failed_evaluation, "bad_point", 3, "criterion was not finite"},
  };
  cert.starts_tried = 4;
  cert.elapsed_seconds = 1.75;

  const std::vector<lt::named_result_table> tables = lt::certificate_tables(cert);
  CHECK(table_names(tables) ==
        texts{"summary", "searches", "curvatures", "boundary", "at_kink", "events", "integration", "few_points"});

  {
    const lm::result_table& integration = tables[6].table;
    CHECK(integration.text("name") ==
          texts{"merged_histories", "no_histories", "points", "numerical_error", "log_likelihood_error", "laplace_error",
                "laplace_error_deviation", "laplace_effective_share"});
    CHECK(integration.text("text") == texts{"", "two break-points", "", "", "", "", "", ""});
    check_numbers(integration.numbers("number"), numbers{0.0, missing, 512.0, 0.25, 0.125, 0.0625, 0.03125, 0.75});
    CHECK(tables[7].table.text("subject") == texts{"s3", "s9"});
  }

  {
    const lm::result_table& summary = tables[0].table;
    CHECK(column_names(summary) == texts{"name", "text", "number"});
    CHECK(summary.text("name") ==
          texts{"state", "reason", "reason_code", "stopped_by_request", "route", "starts_tried", "elapsed_seconds"});
    CHECK(summary.text("text") ==
          texts{"boundary", "reached domain boundary", "at_boundary", "", "penalized_likelihood", "", ""});
    check_numbers(summary.numbers("number"), numbers{missing, missing, missing, 1.0, missing, 4.0, 1.75});
  }

  {
    const lm::result_table& searches = tables[1].table;
    CHECK(column_names(searches) == texts{"search", "status", "value", "decrement", "tolerance", "iterations",
                                          "value_evaluations", "gradient_evaluations", "curvature_evaluations"});
    CHECK(searches.text("search") == texts{"criterion", "coefficients"});
    CHECK(searches.text("status") == texts{"converged", "step_limit"});
    check_numbers(searches.numbers("value"), numbers{12.5, 4.25});
    check_numbers(searches.numbers("decrement"), numbers{1e-9, 2e-5});
    check_numbers(searches.numbers("tolerance"), numbers{1e-6, 1e-7});
    check_numbers(searches.numbers("iterations"), numbers{7.0, 12.0});
    check_numbers(searches.numbers("value_evaluations"), numbers{15.0, 30.0});
    check_numbers(searches.numbers("gradient_evaluations"), numbers{8.0, 14.0});
    check_numbers(searches.numbers("curvature_evaluations"), numbers{4.0, 9.0});
  }

  {
    const lm::result_table& curvatures = tables[2].table;
    CHECK(column_names(curvatures) == texts{"matrix", "positive_definite", "smallest_pivot", "largest_pivot"});
    CHECK(curvatures.text("matrix") == texts{"coefficients", "determinant", "criterion"});
    check_numbers(curvatures.numbers("positive_definite"), numbers{1.0, 0.0, 1.0});
    check_numbers(curvatures.numbers("smallest_pivot"), numbers{0.25, -0.5, 1.25});
    check_numbers(curvatures.numbers("largest_pivot"), numbers{16.0, 8.5, 9.75});
  }

  {
    const lm::result_table& boundary = tables[3].table;
    CHECK(column_names(boundary) == texts{"owner", "name", "value", "direction"});
    CHECK(boundary.text("owner") == texts{"mu.smooth(x)", "u"});
    CHECK(boundary.text("name") == texts{"smoothing", "sd[1]"});
    check_numbers(boundary.numbers("value"), numbers{1e-8, 0.0});
    check_numbers(boundary.numbers("direction"), numbers{-1.0, 1.0});
  }

  {
    const lm::result_table& at_kink = tables[4].table;
    CHECK(column_names(at_kink) == texts{"coefficient"});
    CHECK(at_kink.text("coefficient") == texts{"x1", "x2"});
  }

  {
    const lm::result_table& events = tables[5].table;
    CHECK(column_names(events) == texts{"kind", "name", "count", "text"});
    CHECK(events.text("kind") == texts{"fallback", "inexact_integral", "failed_evaluation"});
    CHECK(events.text("name") == texts{"expected_step", "ep_kink", "bad_point"});
    check_numbers(events.numbers("count"), numbers{2.0, 1.0, 3.0});
    CHECK(events.text("text") ==
          texts{"used expected curvature", "used expectation propagation", "criterion was not finite"});
  }
}

TEST_CASE("certificate_tables: default fit_certificate") {
  const std::vector<lt::named_result_table> tables = lt::certificate_tables(lm::fit_certificate{});
  CHECK(table_names(tables) == texts{"summary", "searches", "curvatures", "boundary", "at_kink", "events"});

  {
    const lm::result_table& summary = tables[0].table;
    CHECK(column_names(summary) == texts{"name", "text", "number"});
    CHECK(summary.text("name") ==
          texts{"state", "reason", "reason_code", "stopped_by_request", "route", "starts_tried", "elapsed_seconds"});
    CHECK(summary.text("text") == texts{"unknown", "", "", "", "marginal_criterion", "", ""});
    check_numbers(summary.numbers("number"), numbers{missing, missing, missing, 0.0, missing, 1.0, 0.0});
  }

  {
    const lm::result_table& searches = tables[1].table;
    CHECK(column_names(searches) == texts{"search", "status", "value", "decrement", "tolerance", "iterations",
                                          "value_evaluations", "gradient_evaluations", "curvature_evaluations"});
    CHECK(searches.row_count() == 0);  // no search has a status
  }

  {
    const lm::result_table& curvatures = tables[2].table;
    CHECK(column_names(curvatures) == texts{"matrix", "positive_definite", "smallest_pivot", "largest_pivot"});
    CHECK(curvatures.text("matrix") == texts{"coefficients"});
    check_numbers(curvatures.numbers("positive_definite"), numbers{0.0});
    check_numbers(curvatures.numbers("smallest_pivot"), numbers{missing});
    check_numbers(curvatures.numbers("largest_pivot"), numbers{missing});
  }

  CHECK(column_names(tables[3].table) == texts{"owner", "name", "value", "direction"});
  CHECK(tables[3].table.row_count() == 0);
  CHECK(tables[3].table.text("owner").empty());
  CHECK(tables[3].table.numbers("value").empty());

  CHECK(column_names(tables[4].table) == texts{"coefficient"});
  CHECK(tables[4].table.row_count() == 0);
  CHECK(tables[4].table.text("coefficient").empty());

  CHECK(column_names(tables[5].table) == texts{"kind", "name", "count", "text"});
  CHECK(tables[5].table.row_count() == 0);
  CHECK(tables[5].table.text("kind").empty());
  CHECK(tables[5].table.numbers("count").empty());
}

TEST_CASE("selection_tables: the rule and the row chosen, and nothing without candidates") {
  const lm::result_table candidates({{"lambda", numbers{4.0, 2.0}}, {"chosen", numbers{0.0, 1.0}}});
  const lm::result_table coefficients({{"candidate", numbers{1.0, 2.0}}, {"label", texts{"x", "x"}}});
  const lm::selection_summary chosen{lm::information_criterion("conditional_bic", 12.0), 1, true, 3, 18446744073709551615u};
  const std::vector<lt::named_result_table> tables = lt::selection_tables(chosen, candidates, coefficients);
  CHECK(table_names(tables) == texts{"summary", "candidates", "coefficients"});
  const lm::result_table& summary = tables[0].table;
  CHECK(summary.text("name") ==
        texts{"kind", "folds", "criterion", "by", "one_standard_error", "observations", "chosen_row", "at_end_of_grid", "fits",
              "seed"});
  CHECK(summary.text("text") ==
        texts{"information_criterion", "", "conditional_bic", "", "", "", "", "", "", "18446744073709551615"});
  check_numbers(summary.numbers("number"), numbers{missing, 0.0, missing, missing, 0.0, 12.0, 2.0, 1.0, 3.0, missing});
  check_numbers(tables[1].table.numbers("lambda"), numbers{4.0, 2.0});
  CHECK(tables[2].table.text("label") == texts{"x", "x"});

  CHECK(lt::selection_tables(std::nullopt, {}, {})[0].table.row_count() == 0);
}
