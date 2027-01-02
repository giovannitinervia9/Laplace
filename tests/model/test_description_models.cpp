// Descriptions of whole models (laplace/model/description.hpp) against the texts of tests/data/model, which were
// written independently of the writer; copies, equality and what a handle edits.
#include <doctest/doctest.h>

#include "description_models.hpp"

#include <fstream>
#include <limits>
#include <sstream>
#include <string>

#ifndef LAPLACE_TEST_MODEL_DIR
#error "LAPLACE_TEST_MODEL_DIR must point to tests/data/model"
#endif

using namespace model_description_test;

TEST_CASE("model description: the text of each model is the frozen one") {
  for (const auto& [name, make] : all_models()) {
    CAPTURE(name);
    std::ifstream file(std::string(LAPLACE_TEST_MODEL_DIR) + "/" + name + ".json");
    REQUIRE(file.is_open());
    std::istringstream text(lm::description_text(make()) + "\n");
    std::string expected, found;
    int line = 0;
    bool more_expected = true, more_found = true;
    while (true) {
      ++line;
      more_expected = static_cast<bool>(std::getline(file, expected));
      more_found = static_cast<bool>(std::getline(text, found));
      if (!more_expected || !more_found || expected != found) break;
    }
    CAPTURE(line);
    CAPTURE(expected);
    CAPTURE(found);
    CHECK((!more_expected && !more_found));
  }
}

TEST_CASE("model description: a copy is equal and any two models differ") {
  const auto& models = all_models();
  for (std::size_t i = 0; i < models.size(); ++i) {
    const lm::model_description a = models[i].second();
    CHECK(a == models[i].second());
    CHECK(lm::description_text(a) == lm::description_text(models[i].second()));
    for (std::size_t j = 0; j < i; ++j) {
      CAPTURE(models[i].first);
      CAPTURE(models[j].first);
      CHECK(texts_and_values_differ(a, models[j].second()));
    }
  }
}

TEST_CASE("model description: a handle edits the model that made it, not a copy") {
  lm::model_description m;
  auto u = m.effects("subject", {.by = "id"});
  u.coordinate("level");
  const lm::model_description before = m;
  lm::model_description copy = m;
  u.coordinate("slope");
  CHECK(m != before);
  CHECK(copy == before);
  CHECK(m.content().blocks.at("subject").coordinates.size() == 2);
  copy.parameter("mu") = lm::intercept_term();
  CHECK(copy != before);
  CHECK(m.content().parameters.empty());
}

TEST_CASE("model description: the order in which equations are written has no meaning") {
  lm::model_description a, b;
  a.parameter("mu") = lm::linear_term("x");
  a.parameter("sigma") = lm::intercept_term();
  b.parameter("sigma") = lm::intercept_term();
  b.parameter("mu") = lm::linear_term("x");
  CHECK(a == b);
  CHECK(lm::description_text(a) == lm::description_text(b));
}

TEST_CASE("model description: numbers and strings in the text") {
  const auto held = [](double v) { return with_law(lm::named_distrib("gaussian1").hold("mu", v)); };
  CHECK(held(0.0) == held(-0.0));
  CHECK(lm::description_text(held(0.0)) == lm::description_text(held(-0.0)));
  CHECK(contains(lm::description_text(held(5.0)), "\"value\": 5\n"));
  CHECK(contains(lm::description_text(held(0.1)), "\"value\": 0.1\n"));
  // the shortest text that reads back as the same double tells neighbours apart
  CHECK(contains(lm::description_text(held(0.1 + 0.2)), "\"value\": 0.30000000000000004\n"));
  const double inf = std::numeric_limits<double>::infinity();
  CHECK(contains(lm::description_text(held(inf)), "\"value\": \"inf\"\n"));
  CHECK(contains(lm::description_text(held(-inf)), "\"value\": \"-inf\"\n"));
  CHECK(refusal([&] { lm::description_text(held(std::numeric_limits<double>::quiet_NaN())); }) ==
        lm::model_error_code::invalid_number);

  const auto text = lm::description_text(with_equation(lm::offset_term("a\"b\\c\nd\te\x01\xc3\xa8")));
  CHECK(contains(text, "\"column\": \"a\\\"b\\\\c\\nd\\te\\u0001\xc3\xa8\"\n"));
  CHECK(contains(lm::description_text(with_equation(lm::offset_term("\r\b\f\x1f"))), "\"\\r\\b\\f\\u001f\""));
}

TEST_CASE("model description: an empty model and an empty equation") {
  CHECK(lm::description_text(lm::model_description{}) == "{\n  \"format\": 1\n}");
  // an equation without terms is not the same as no equation
  lm::model_description a, b;
  a.parameter("mu").link(lm::log_map());
  b.parameter("mu").link(lm::log_map()) = lm::term_sum{};
  CHECK(texts_and_values_differ(a, b));
  CHECK(contains(lm::description_text(b), "\"terms\": []"));
}

TEST_CASE("fit options: the text of every option") {
  CHECK(lm::fit_options_text({}) == "{\n  \"format\": 1\n}");
  lm::fit_options o;
  o.method = lm::fit_method::marginal_laplace;
  o.determinant_information = lm::information_kind::observed;
  o.inner_curvature = lm::curvature_kind::observed_else_expected;
  o.kink_correction = lm::kink_correction_kind::cubic;
  o.kink_integral = lm::kink_integral_kind::orthant_sum;
  o.kink_orthant_limit = 3;
  o.inner_tolerance = 1e-6;
  o.outer_tolerance = 0.5;
  o.iteration_budget = 200;
  o.starts = {{"mu", "smooth(times)", "3", 1.5}};
  o.restarts = 4;
  o.least_distinct_values_per_segment = 12;
  o.selection = lm::cross_validation({.folds = 5});
  o.missing = lm::missing_rule::drop_rows;
  o.memory_limit = 8000000000ull;
  o.seed = 18446744073709551615ull;
  o.threads = 16;
  o.device = lm::device_kind::cpu;
  CHECK(lm::fit_options_text(o) == R"json({
  "format": 1,
  "method": "marginal_laplace",
  "determinant_information": "observed",
  "inner_curvature": "observed_else_expected",
  "kink_correction": "cubic",
  "kink_integral": "orthant_sum",
  "kink_orthant_limit": 3,
  "inner_tolerance": 1e-06,
  "outer_tolerance": 0.5,
  "iteration_budget": 200,
  "starts": [
    {
      "parameter": "mu",
      "term": "smooth(times)",
      "label": "3",
      "value": 1.5
    }
  ],
  "restarts": 4,
  "least_distinct_values_per_segment": 12,
  "selection": {
    "kind": "cross_validation",
    "folds": 5
  },
  "missing": "drop_rows",
  "memory_limit": 8000000000,
  "seed": 18446744073709551615,
  "threads": 16,
  "device": "cpu"
})json");
  const lm::fit_options copy = o;
  CHECK(copy == o);

  // the enumerators that the text above does not contain
  lm::fit_options p;
  p.method = lm::fit_method::penalized_likelihood;
  p.determinant_information = lm::information_kind::expected;
  p.inner_curvature = lm::curvature_kind::observed;
  p.kink_correction = lm::kink_correction_kind::none;
  p.kink_integral = lm::kink_integral_kind::expectation_propagation;
  p.selection = lm::information_criterion("aic");
  p.missing = lm::missing_rule::refuse;
  p.device = lm::device_kind::gpu;
  const std::string text = lm::fit_options_text(p);
  for (const char* part : {"penalized_likelihood", "\"expected\"", "\"observed\"", "\"none\"", "expectation_propagation",
                           "\"criterion\": \"aic\"", "\"refuse\"", "\"gpu\""}) {
    CAPTURE(std::string(part));
    CHECK(contains(text, part));
  }
  p.inner_curvature = lm::curvature_kind::expected;
  CHECK(lm::fit_options_text(p) != text);
  CHECK(lm::cross_validation().folds == 10);

  lm::fit_options breaks;
  breaks.break_points = lm::break_point_fit_settings{};
  CHECK(lm::fit_options_text(breaks) == "{\n  \"format\": 1,\n  \"break_points\": {}\n}");
  breaks.break_points->places = 7;
  breaks.break_points->interval = {laplace::engine::wald_statistic{}, 0.9, 30};
  CHECK(lm::fit_options_text(breaks) ==
        "{\n  \"format\": 1,\n  \"break_points\": {\n    \"places\": 7,\n    \"interval\": {\n"
        "      \"statistic\": \"wald\",\n      \"level\": 0.9\n    }\n  }\n}");
  const lm::fit_options same = breaks;
  CHECK(same == breaks);
  breaks.break_points->interval.statistic = laplace::engine::score_statistic{};
  CHECK(same != breaks);

  const auto rule = [](lm::selection_rule r) {
    lm::fit_options one;
    one.selection = std::move(r);
    return lm::fit_options_text(one);
  };
  CHECK(rule(lm::marginal_criterion_rule()) ==
        "{\n  \"format\": 1,\n  \"selection\": {\n    \"kind\": \"marginal_criterion\"\n  }\n}");
  CHECK(rule(lm::cross_validation({.folds = 5, .by = "hospital", .one_standard_error = true})) ==
        "{\n  \"format\": 1,\n  \"selection\": {\n    \"kind\": \"cross_validation\",\n    \"folds\": 5,\n"
        "    \"by\": \"hospital\",\n    \"one_standard_error\": true\n  }\n}");
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::penalized_term("X", lm::lasso_law({.lambda = lm::candidate_values(lm::grid_from_data(20, 0.25))}));
  std::string compact;
  for (const char c : lm::description_text(m))
    if (c != ' ' && c != '\n') compact += c;
  CHECK(contains(compact, "\"lambda\":{\"state\":\"candidates\",\"grid_from_data\":{\"count\":20,\"ratio\":0.25}}"));
}
