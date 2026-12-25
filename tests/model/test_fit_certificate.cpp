// The states of the certificate of a fit.
#include "description_models.hpp"
#include "fit_common.hpp"

using namespace fit_test;

TEST_CASE("fit: a standard deviation that goes to zero is at the boundary") {
  // every group has the same mean: the residuals within a group sum to zero
  numbers y;
  std::vector<int> g;
  for (int k = 0; k < 10; ++k)
    for (const double e : {-1.0, -0.3, 0.4, 0.9}) y.push_back(1.0 + e), g.push_back(k);
  labels names;
  for (int k = 0; k < 10; ++k) names.push_back("g" + std::to_string(k));
  lm::data_table t;
  t.add_column("y", y);
  t.add_factor("g", g, names);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::random_term("g");
  const lm::fitted_model f = lm::fit(m, t);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::boundary);
  REQUIRE(f.certificate().boundary.size() == 1);
  CHECK(f.certificate().boundary[0].name == "sd[1]");
  CHECK(f.certificate().boundary[0].direction == -1);
  CHECK(f.certificate().boundary[0].value < 0.05);
  CHECK(f.hyper_table().text("state")[0] == "boundary");
  CHECK(std::isnan(f.hyper_table().numbers("standard_error")[0]));
  CHECK(std::isfinite(constant(f, "sigma", "standard_error")));
}

TEST_CASE("fit: a smooth that is a straight line has its weight at the boundary") {
  numbers y, x;
  for (int i = 0; i < 80; ++i) x.push_back(i / 79.0), y.push_back(1.0 + 2.0 * x.back() + (i % 2 ? 0.1 : -0.1));
  lm::data_table t;
  t.add_column("y", y);
  t.add_column("x", x);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::smooth_term("x", {.dimension = 8});
  // at the default 1e-6 the rounding of a heavy penalty hides the flat criterion, and the search ends as stalled
  const lm::fitted_model f = lm::fit(m, t, {.outer_tolerance = 1e-5});
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::boundary);
  REQUIRE(f.certificate().boundary.size() == 1);
  CHECK(f.certificate().boundary[0].name == "lambda");
  CHECK(f.certificate().boundary[0].direction == 1);
}

TEST_CASE("fit: a search that runs out of steps has not converged, and gives no standard error") {
  const linear_data d(40);
  const lm::fitted_model f = lm::fit(model_description_test::linear_regression(), d.table,
                                     {.outer_tolerance = 1e-14, .iteration_budget = 1});
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::not_converged);
  CHECK(f.certificate().reason.find("the criterion") != std::string::npos);
  CHECK(std::isnan(coefficient(f, "mu", "x1", "standard_error")));
  CHECK(std::isfinite(coefficient(f, "mu", "x1")));
}

TEST_CASE("fit: two columns that are almost equal are not determined apart") {
  linear_data d(40);
  numbers almost = d.x1;
  for (std::size_t i = 0; i < almost.size(); ++i) almost[i] += 1e-7 * d.x2[i];
  d.table.add_column("almost", almost);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1").hold("sigma", 1.0));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term({"x1", "almost"});
  const lm::fitted_model f = lm::fit(m, d.table);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::unknown);
}
