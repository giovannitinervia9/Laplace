// Engine tests for a Gaussian copula with two binary components: saturated 2 x 2 table fit and record refusal.
#include "vector_fit_common.hpp"

#include <laplace/distrib/bernoulli.hpp>
#include <laplace/distrib/elliptical_copula.hpp>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace vector_fit_test;
using corr = lp::unstructured_corr_pdmat;
using law_t = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::bernoulli_distrib>;
using bin_list = le::distrib_list<law_t>;

double expit(double x) { return 1.0 / (1.0 + std::exp(-x)); }

le::row_model_spec make_table_spec(int n00, int n01, int n10, int n11) {
  const int n = n00 + n01 + n10 + n11;
  std::vector<double> y;
  y.reserve(static_cast<std::size_t>(2 * n));
  auto add = [&](int count, double a, double b) {
    for (int i = 0; i < count; ++i) {
      y.push_back(a);
      y.push_back(b);
    }
  };
  add(n00, 0.0, 0.0);
  add(n01, 0.0, 1.0);
  add(n10, 1.0, 0.0);
  add(n11, 1.0, 1.0);

  const std::vector<double> one(n, 1.0);
  le::row_model_spec s;
  s.n_predictors = 3;
  s.distrib = 0;
  s.response_dimension = 2;
  s.y = std::move(y);
  s.n_global = 3;
  for (int r = 0; r < 3; ++r) s.design.push_back(le::design_column(r, one, r));
  s.nodes = {make_link_node(0, lb::scalar_bijector_map::logit), make_link_node(1, lb::scalar_bijector_map::logit)};
  s.param_value = {3, 4, 2};
  s.distrib_instance = le::make_row_distrib_instance(law_t(corr(2), {0, 0}));
  return s;
}

}  // namespace

TEST_CASE("engine copula binary: 2 x 2 table start and fit") {
  constexpr int n00 = 45, n01 = 15, n10 = 20, n11 = 40;
  constexpr int n = n00 + n01 + n10 + n11;
  const double p1 = static_cast<double>(n10 + n11) / n;
  const double p2 = static_cast<double>(n01 + n11) / n;

  const le::row_model_spec s = make_table_spec(n00, n01, n10, n11);
  const le::row_model m = le::build_row_model(s, 3, 8);

  const std::vector<double> start = le::row_model_start_value<bin_list>(m);
  CHECK(std::fabs(expit(start[0]) - p1) <= 1e-12);
  CHECK(std::fabs(expit(start[1]) - p2) <= 1e-12);

  le::row_model_objective<bin_list, lo::dense_curvature_matrix> o(m, {});
  const auto fit = le::fit_inner(o, vec(start), tight()).optimizer;
  REQUIRE(lo::optimizer_succeeded(fit.status));

  const double ref_obj = -(n00 * std::log(static_cast<double>(n00) / n) + n01 * std::log(static_cast<double>(n01) / n) +
                           n10 * std::log(static_cast<double>(n10) / n) + n11 * std::log(static_cast<double>(n11) / n));
  const double err_obj = std::fabs(fit.value - ref_obj) / std::fabs(ref_obj);
  const double err_p1 = std::fabs(expit(fit.point(0)) - p1);
  const double err_p2 = std::fabs(expit(fit.point(1)) - p2);
  MESSAGE("objective rel error ", err_obj, "; mean errors ", err_p1, ", ", err_p2);
  CHECK(err_obj <= 1e-14);
  CHECK(err_p1 <= 1e-12);
  CHECK(err_p2 <= 1e-12);
}

TEST_CASE("engine copula binary: non-binary response is refused when the model is built") {
  le::row_model_spec s = make_table_spec(10, 10, 10, 10);
  s.y[0] = 0.5;
  std::string message;
  try {
    (void)le::build_row_model(s, 3, 8);
  } catch (const std::invalid_argument& e) {
    message = e.what();
  }
  INFO(message);
  CHECK(message.find("not one of the component's law") != std::string::npos);
}
