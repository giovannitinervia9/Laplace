// A censored Weibull through the inner fit.
// The models, the references and the bounds are in censored_fit.hpp.
#include "censored_fit.hpp"

using namespace censored_fit_test;

namespace {
using censored_distribs = le::distrib_list<cens_weibull>;
}

TEST_CASE("engine censored fit: weibull, value against minus_loglik, gradient and curvature against differences") { objective_case<censored_distribs>(WEIBULL); }

TEST_CASE("engine censored fit: weibull, glms fitted by the engine, at a stationary point of minus_loglik") { glm_case<censored_distribs>(WEIBULL); }

TEST_CASE("engine censored fit: weibull, glms started without x0") { start_case<censored_distribs>(WEIBULL); }

TEST_CASE("engine censored fit: weibull, check_observation_rows accepts the simulated sample") { rows_case(WEIBULL); }

TEST_CASE("engine censored fit: weibull, refusals") {
  // The expected curvature of the inner objective is refused.
  {
    const auto m = le::build_row_model(censored_spec(WEIBULL, 100, 0, 1401), 2, 7);
    CHECK_THROWS_AS((le::row_model_objective<censored_distribs, lo::dense_curvature_matrix>(m, {}, {}, le::row_curvature::expected)),
                    std::invalid_argument);
  }

  // A censored Weibull model with a response through a Box-Cox node is refused by check_row_model_distrib.
  {
    const int n = 30;
    std::vector<double> one(n, 1.0), y_pos(n), upper(n);
    for (int i = 0; i < n; ++i) {
      y_pos[i] = 1.0 + 0.1 * static_cast<double>(i);
      upper[i] = y_pos[i] + 0.5;
    }
    le::row_model_spec s;
    s.n_predictors = 3;
    s.distrib = 0;
    s.n_global = 3;
    s.y = y_pos;
    s.data_column = {y_pos, upper};
    s.distrib_data = {1};
    s.design = {
        le::design_column(0, one, 0),
        le::design_column(1, one, 1),
        le::design_column(2, one, 2),
    };
    s.nodes = {
        node(0, lb::scalar_bijector_map::log),
        node(1, lb::scalar_bijector_map::log),
        box_cox_node(2, 0),
        box_cox_jacobian_node(2, 0),
    };
    s.param_value = {3, 4};
    s.response_value = 5;
    s.contribution_value = 6;
    s.distrib_instance = le::make_row_distrib_instance(ld::censored(ld::weibull_distrib{1.0, 1.0}));
    const auto m = le::build_row_model(s, 2, 7);
    using weibull_resp_distribs = le::response_distrib_list<cens_weibull>;
    CHECK_THROWS_AS(le::check_row_model_distrib<weibull_resp_distribs>(m), std::invalid_argument);
  }
}
