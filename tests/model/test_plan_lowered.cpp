// The counts of check() against the engine's model that lower_plain_model() builds, for the models that both take.
#include "plan_common.hpp"

#include <laplace/engine/row_model.hpp>
#include <laplace/model/plain_lowering.hpp>

using namespace plan_test;

namespace {

void check_counts(const lm::model_description& m, const lm::data_table& data = small_table()) {
  const lm::model_plan p = plan_of(m, data);
  const laplace::engine::row_model_spec spec = lm::lower_plain_model(m, data, p.rows).spec;
  CHECK(count_of(p, "linear predictors") == spec.n_predictors);
  CHECK(count_of(p, "nodes") == static_cast<std::int64_t>(spec.nodes.size()));
  // the ordinary coefficients are the global coordinates, those of a level the width of the first grouping
  CHECK(count_of(p, "coefficients outside groupings") <= spec.n_global);
  if (count_of(p, "groupings") == 0) CHECK(count_of(p, "coefficients outside groupings") == spec.n_global);
}

}  // namespace

TEST_CASE("plan counts: those of the engine's model, for the models of the descriptions") {
  int compared = 0;
  for (const auto& [name, make] : model_description_test::all_models()) {
    lm::model_description m = make();
    model_tables::add_response(name, m);
    const lm::data_table data = model_tables::table_of(name);
    if (!refusals(m, data).empty()) continue;
    try {
      lm::lower_plain_model(m, data, lm::validate(m, data));
    } catch (const lm::model_error&) {
      continue;  // not lowered yet
    }
    CAPTURE(std::string(name));
    check_counts(m, data);
    ++compared;
  }
  CHECK(compared >= 9);
}

TEST_CASE("plan counts: those of the engine's model, for held parameters, links, blocks and factors") {
  using namespace lm;
  model_description m = with_law("y", named_distrib("student_t1").hold("nu", 5.0));
  m.parameter("mu") = intercept_term() + linear_term({"x", "h", "X"});
  m.parameter("sigma").link(softplus_map(1.0)) = intercept_term() + linear_term("z");
  check_counts(m);
  check_counts(gaussian(intercept_term() + smooth_term("x", {.dimension = 5})));
  check_counts(gaussian(intercept_term() + tensor_smooth_term({"x", "z"})));
  m = with_law({"y", "y2"}, mvgaussian_distrib());
  m.parameter("mu") = intercept_term() + linear_term("x");
  check_counts(m);
}

TEST_CASE("plan counts: those of the engine's model, for recursions") {
  using namespace lm;
  check_counts(gaussian(intercept_term() + score_driven_term({.order = "x"})));
  check_counts(gaussian(intercept_term() + score_driven_term({.order = "x", .score_lags = 3, .state_lags = 2})));
  check_counts(gaussian(intercept_term() +
                        score_driven_term({.order = "x"}).coefficient("kappa[1]", intercept_term() + linear_term("z"))));
  model_description m = gaussian(intercept_term());
  auto g = m.score_driven("f", {.order = "x"});
  g.level("mu").inside(linear_term("z"));
  g.level("sigma").score_of("mu", {1, 2});
  m.parameter("mu") = intercept_term() + g["mu"];
  m.parameter("sigma") = intercept_term() + g["sigma"];
  check_counts(m);
}
