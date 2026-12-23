// Unit tests for nonlinear_start_values() and fit_inner_from_starts() (engine/nonlinear_start.hpp).

#include <doctest/doctest.h>

#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/nonlinear_models.hpp>
#include <laplace/engine/nonlinear_start.hpp>

#include "nonlinear_start_cases.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lb = laplace::bijector;
namespace lo = laplace::optimizers;
using namespace nonlinear_start_test;

lo::optimizer_vector to_point(const std::vector<double>& v) {
  lo::optimizer_vector x("x0", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

void check_refusal_format(const std::invalid_argument& e) {
  const std::string msg = e.what();
  const std::string prefix = "nonlinear_start_values: ";
  const std::string suffix = "; give x0";
  INFO("message: ", msg);
  CHECK(msg.size() >= prefix.size() + suffix.size());
  CHECK(msg.compare(0, prefix.size(), prefix) == 0);
  CHECK(msg.compare(msg.size() - suffix.size(), suffix.size(), suffix) == 0);
}

}  // namespace

TEST_CASE("nonlinear start: 12 table curves on exact data") {
  const auto& table = le::nonlinear_model_table();
  REQUIRE(table.size() == 12);
  for (const auto& entry : table) {
    const auto c = make_case(entry.kind, nl_response_law::gaussian_exact);
    const auto m = le::build_row_model(c.spec, c.n_params);
    const auto starts = le::nonlinear_start_values<nl_distribs>(m, c.spec, c.curve);

    const std::size_t expected_count =
        (entry.kind == le::nonlinear_model_kind::richards5 || entry.kind == le::nonlinear_model_kind::biexponential) ? 3 : 1;
    INFO("kind: ", entry.name);
    REQUIRE(starts.size() == expected_count);
    for (std::size_t s = 0; s < starts.size(); ++s) {
      CHECK(std::isfinite(starts[s].log_likelihood));
      CHECK(starts[s].x.size() == static_cast<std::size_t>(m.n_coordinates()));
      for (double v : starts[s].x) CHECK(std::isfinite(v));
      CHECK(starts[s].parameter.size() == entry.parameters.size());
      for (double v : starts[s].parameter) CHECK(std::isfinite(v));
      if (s > 0) CHECK(starts[s - 1].log_likelihood >= starts[s].log_likelihood);
    }

    std::printf("MEASURE %s:", entry.name.c_str());
    for (double p : starts[0].parameter) std::printf(" %.6g", p);
    std::printf("\n");
  }
}

TEST_CASE("nonlinear start: held parameter in hill") {
  const auto c = make_case(le::nonlinear_model_kind::hill, nl_response_law::gaussian_exact);
  const auto m = le::build_row_model(c.spec, c.n_params);
  le::nonlinear_start_options opts;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  opts.value = {nan, nan, nan, 2.5};
  opts.n_starts = 3;
  const auto starts = le::nonlinear_start_values<nl_distribs>(m, c.spec, c.curve, {}, opts);
  REQUIRE(!starts.empty());
  for (const auto& st : starts) {
    REQUIRE(st.parameter.size() == 4);
    CHECK(st.parameter[3] == 2.5);
    CHECK(std::abs(st.x[3] - std::log(2.5)) <= 1e-15);
  }
}

TEST_CASE("nonlinear start: projection of nonlinear parameter coefficients") {
  const int n = 60;
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  const std::vector<double> t = make_time_grid(n);
  std::vector<double> y(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const double f = 1.0 / (1.0 + std::exp(-(t[static_cast<std::size_t>(i)] - 5.0) / 0.8));
    y[static_cast<std::size_t>(i)] = f + 1e-3 * std::cos(7.0 * i);
  }

  // Three factor levels on xm, no intercept.
  {
    le::row_model_spec s;
    s.n_predictors = 4;
    s.n_global = 6;
    s.distrib = NL_GAUSS;
    s.y = y;
    std::vector<double> f0(static_cast<std::size_t>(n), 0.0), f1(static_cast<std::size_t>(n), 0.0),
        f2(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
      if (i % 3 == 0) f0[static_cast<std::size_t>(i)] = 1.0;
      else if (i % 3 == 1) f1[static_cast<std::size_t>(i)] = 1.0;
      else f2[static_cast<std::size_t>(i)] = 1.0;
    }
    s.design = {le::design_column(0, one, 0), le::design_column(1, f0, 1), le::design_column(1, f1, 2),
                le::design_column(1, f2, 3), le::design_column(2, one, 4), le::design_column(3, one, 5)};
    s.data_column = {t};
    const int curve = le::add_nonlinear_model(s, le::nonlinear_model_kind::logistic3, {0, 1, 2}, {0});
    le::pointwise_node lnk;
    lnk.kind = le::pointwise_node_kind::link;
    lnk.input[0] = 3;
    lnk.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
    s.nodes.push_back(lnk);
    s.param_value = {curve, 4 + static_cast<int>(s.nodes.size()) - 1};
    const auto m = le::build_row_model(s, 2);
    const auto starts = le::nonlinear_start_values<nl_distribs>(m, s, curve);
    REQUIRE(starts.size() == 1);
    const double xm = starts[0].parameter[1];
    CHECK(std::abs(starts[0].x[1] - xm) <= 1e-12);
    CHECK(std::abs(starts[0].x[2] - xm) <= 1e-12);
    CHECK(std::abs(starts[0].x[3] - xm) <= 1e-12);
  }

  // Intercept + covariate on xm, unpenalized and penalized.
  {
    le::row_model_spec s;
    s.n_predictors = 4;
    s.n_global = 5;
    s.distrib = NL_GAUSS;
    s.y = y;
    std::vector<double> cov(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) cov[static_cast<std::size_t>(i)] = std::sin(0.7 * i);
    s.design = {le::design_column(0, one, 0), le::design_column(1, one, 1), le::design_column(1, cov, 2),
                le::design_column(2, one, 3), le::design_column(3, one, 4)};
    s.data_column = {t};
    const int curve = le::add_nonlinear_model(s, le::nonlinear_model_kind::logistic3, {0, 1, 2}, {0});
    le::pointwise_node lnk;
    lnk.kind = le::pointwise_node_kind::link;
    lnk.input[0] = 3;
    lnk.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
    s.nodes.push_back(lnk);
    s.param_value = {curve, 4 + static_cast<int>(s.nodes.size()) - 1};
    const auto m = le::build_row_model(s, 2);

    const auto starts = le::nonlinear_start_values<nl_distribs>(m, s, curve);
    REQUIRE(starts.size() == 1);
    const double xm = starts[0].parameter[1];
    CHECK(std::abs(starts[0].x[1] - xm) <= 1e-12);
    CHECK(std::abs(starts[0].x[2]) <= 1e-12);

    // Penalize both coordinates of xm's predictor: they must stay 0.
    const std::vector<le::penalty_term> pen = {
        engine_test::univariate_prior(laplace::distrib::gaussian1_distrib{}, 1, 2, 1, {-1}, {1.0})};
    const auto starts_pen = le::nonlinear_start_values<nl_distribs>(m, s, curve, le::penalty_set(pen, {}, m.n_coordinates()));
    REQUIRE(starts_pen.size() == 1);
    CHECK(starts_pen[0].x[1] == 0.0);
    CHECK(starts_pen[0].x[2] == 0.0);
  }
}

TEST_CASE("nonlinear start: linear parameter with intercept and covariate") {
  const int n = 60;
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  const std::vector<double> t = make_time_grid(n);
  std::vector<double> xcov(static_cast<std::size_t>(n)), y(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    xcov[static_cast<std::size_t>(i)] = std::sin(1.3 * i + 0.2);
    const double A = 1.0 + 0.3 * xcov[static_cast<std::size_t>(i)];
    const double f = A / (1.0 + std::exp(-(t[static_cast<std::size_t>(i)] - 5.0) / 0.8));
    y[static_cast<std::size_t>(i)] = f + 1e-3 * std::cos(7.0 * i);
  }
  le::row_model_spec s;
  s.n_predictors = 4;
  s.n_global = 5;
  s.distrib = NL_GAUSS;
  s.y = y;
  s.design = {le::design_column(0, one, 0), le::design_column(0, xcov, 1), le::design_column(1, one, 2),
              le::design_column(2, one, 3), le::design_column(3, one, 4)};
  s.data_column = {t};
  const int curve = le::add_nonlinear_model(s, le::nonlinear_model_kind::logistic3, {0, 1, 2}, {0});
  le::pointwise_node lnk;
  lnk.kind = le::pointwise_node_kind::link;
  lnk.input[0] = 3;
  lnk.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
  s.nodes.push_back(lnk);
  s.param_value = {curve, 4 + static_cast<int>(s.nodes.size()) - 1};
  const auto m = le::build_row_model(s, 2);
  const auto starts = le::nonlinear_start_values<nl_distribs>(m, s, curve);
  REQUIRE(starts.size() == 1);
  CHECK(std::abs(starts[0].x[0] - 1.0) <= 0.05);
  CHECK(std::abs(starts[0].x[1] - 0.3) <= 0.05);
}

TEST_CASE("nonlinear start: free formula not in table") {
  const auto ref_case = make_case(le::nonlinear_model_kind::logistic3, nl_response_law::gaussian_noise);
  const int n = static_cast<int>(ref_case.spec.y.size());
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec s;
  s.n_predictors = 4;
  s.n_global = 4;
  s.distrib = NL_GAUSS;
  s.y = ref_case.spec.y;
  for (int r = 0; r < 4; ++r) s.design.push_back(le::design_column(r, one, r));
  s.data_column = {ref_case.spec.data_column[0]};
  const int curve = le::add_formula_node(s, "B / (1 + exp(-(t - m) * exp(-ls)))", {{"B", 0}, {"m", 1}, {"ls", 2}},
                                         {{"t", 0}});
  le::pointwise_node lnk;
  lnk.kind = le::pointwise_node_kind::link;
  lnk.input[0] = 3;
  lnk.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
  s.nodes.push_back(lnk);
  s.param_value = {curve, 4 + static_cast<int>(s.nodes.size()) - 1};
  const auto m = le::build_row_model(s, 2);

  const auto starts = le::nonlinear_start_values<nl_distribs>(m, s, curve);
  REQUIRE(!starts.empty());
  le::row_model_objective<nl_distribs> obj(m, {});
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-12;
  const auto r_starts = le::fit_inner_from_starts(obj, starts, nt);
  const auto r_truth = le::fit_inner(obj, to_point(ref_case.x_true), nt);
  REQUIRE(lo::optimizer_succeeded(r_starts.optimizer.status));
  REQUIRE(lo::optimizer_succeeded(r_truth.optimizer.status));
  CHECK(std::abs(r_starts.optimizer.value - r_truth.optimizer.value) <= 1e-6 * (1.0 + std::abs(r_truth.optimizer.value)));
}

TEST_CASE("nonlinear start: refusals") {
  // 1. curve index is not a formula node.
  {
    const auto c = make_case(le::nonlinear_model_kind::logistic3, nl_response_law::gaussian_exact);
    const auto m = le::build_row_model(c.spec, c.n_params);
    bool threw = false;
    try {
      (void)le::nonlinear_start_values<nl_distribs>(m, c.spec, 0);
    } catch (const std::invalid_argument& e) {
      threw = true;
      check_refusal_format(e);
    }
    CHECK(threw);
  }

  // 2. a distrib parameter behind another formula node (no inverse).
  {
    const auto ref_case = make_case(le::nonlinear_model_kind::logistic3, nl_response_law::gaussian_exact);
    const int n = static_cast<int>(ref_case.spec.y.size());
    const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
    le::row_model_spec s;
    s.n_predictors = 4;
    s.n_global = 4;
    s.distrib = NL_GAUSS;
    s.y = ref_case.spec.y;
    for (int r = 0; r < 4; ++r) s.design.push_back(le::design_column(r, one, r));
    s.data_column = {ref_case.spec.data_column[0]};
    const int curve = le::add_nonlinear_model(s, le::nonlinear_model_kind::logistic3, {0, 1, 2}, {0});
    const int sig_formula = le::add_formula_node(s, "exp(ls)", {{"ls", 3}});
    s.param_value = {curve, sig_formula};
    const auto m = le::build_row_model(s, 2);
    bool threw = false;
    try {
      (void)le::nonlinear_start_values<nl_distribs>(m, s, curve);
    } catch (const std::invalid_argument& e) {
      threw = true;
      check_refusal_format(e);
    }
    CHECK(threw);
  }

  // 3. formula with no finite point.
  {
    const int n = 60;
    const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
    const std::vector<double> t = make_time_grid(n);
    le::row_model_spec s;
    s.n_predictors = 2;
    s.n_global = 2;
    s.distrib = NL_GAUSS;
    s.y.assign(static_cast<std::size_t>(n), 1.0);
    s.design = {le::design_column(0, one, 0), le::design_column(1, one, 1)};
    s.data_column = {t};
    const int curve = le::add_formula_node(s, "log(-1 - t^2) * B", {{"B", 0}}, {{"t", 0}});
    le::pointwise_node lnk;
    lnk.kind = le::pointwise_node_kind::link;
    lnk.input[0] = 1;
    lnk.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
    s.nodes.push_back(lnk);
    s.param_value = {curve, 2 + static_cast<int>(s.nodes.size()) - 1};
    const auto m = le::build_row_model(s, 2);
    bool threw = false;
    try {
      (void)le::nonlinear_start_values<nl_distribs>(m, s, curve);
    } catch (const std::invalid_argument& e) {
      threw = true;
      check_refusal_format(e);
    }
    CHECK(threw);
  }
}
