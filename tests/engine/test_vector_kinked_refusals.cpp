// The vector models that have no cubic correction refuse it at the first evaluation, wherever the coordinates are, and
// are evaluated with marginal_kink_correction::none.
#include "copula_instances.hpp"
#include "vector_kinked_common.hpp"

namespace {

using namespace vector_kinked_test;
using copula_test_inst::copula_law;
using copula_test_inst::corr;

template <class List>
void check_refusal(const le::row_model& m, const std::vector<double>& x0) {
  for (const double scale : {1.0 / 25.0, 1.0 / 0.01}) {  // with slopes near their kink, and with none
    le::laplace_marginal_criterion<List> c(m, {engine_test::univariate_prior(ld::laplace1_distrib{}, 1, 1, 1, {-1}, {scale})},
                                           {}, {0}, {}, x0, tight());
    c.set_kink_integral(le::marginal_kink_integral::orthant_sum);
    std::string message;
    try {
      c.value(vec({x0[0]}));
    } catch (const std::invalid_argument& e) {
      message = e.what();
    }
    INFO(message);
    CHECK(message.find("marginal_kink_correction::none") != std::string::npos);
    c.set_kink_correction(le::marginal_kink_correction::none);
    CHECK(std::isfinite(c.value(vec({x0[0]}))));
  }
}

}  // namespace

TEST_CASE("engine vector kinked: the Gaussian copula refuses the cubic correction") {
  constexpr int n = 100;
  engine_test::rng r(2026122365ULL);
  std::vector<double> one(n, 1.0), x(n), y(2 * n);
  for (int i = 0; i < n; ++i) {
    x[i] = r.norm();
    y[2 * i] = std::exp(0.5 + 0.5 * r.norm());
    y[2 * i + 1] = std::exp(0.3 + 0.5 * r.norm());
  }
  le::row_model_spec s;
  s.n_predictors = 5;
  s.distrib = 0;
  s.response_dimension = 2;
  s.y = y;
  s.n_global = 6;
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1),   le::design_column(1, one, 2),
              le::design_column(2, one, 3), le::design_column(3, one, 4), le::design_column(4, one, 5)};
  for (int j = 0; j < 4; ++j) s.nodes.push_back(make_link_node(j, lb::scalar_bijector_map::log));
  s.param_value = {5, 6, 7, 8, 4};
  s.distrib_instance = le::make_row_distrib_instance(copula_law(corr(2), {1, 2}));
  check_refusal<le::distrib_list<copula_law>>(le::build_row_model(s, 5, 8), {0.6, 0.0, -1.2, 0.4, 0.7, 0.0});
}

TEST_CASE("engine vector kinked: a parameter read through a formula refuses the cubic correction") {
  constexpr int n = 100;
  engine_test::rng r(2026122366ULL);
  std::vector<double> one(n, 1.0), x(n), y(2 * n);
  for (int i = 0; i < n; ++i) {
    x[i] = r.norm();
    y[2 * i] = 0.5 + r.norm();
    y[2 * i + 1] = 1.2 + r.norm();
  }
  le::row_model_spec s;
  s.n_predictors = 5;
  s.distrib = 0;
  s.response_dimension = 2;
  s.y = y;
  s.n_global = 6;
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1),   le::design_column(1, one, 2),
              le::design_column(2, one, 3), le::design_column(3, one, 4), le::design_column(4, one, 5)};
  const int mean2 = le::add_formula_node(s, "exp(a)", {{"a", 1}});
  s.param_value = {0, mean2, 2, 3, 4};
  s.distrib_instance = le::make_row_distrib_instance(mvg1_t(log_chol(2)));
  check_refusal<le::distrib_list<mvg1_t>>(le::build_row_model(s, 5, 8), std::vector<double>(6, 0.0));
}
