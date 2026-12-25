// The plain forms of gamma1 and student_t1 in the catalogue against their lists.
#include "catalogue_form_common.hpp"

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/student_t1.hpp>

namespace {
using namespace catalogue_form_test;
}  // namespace

TEST_CASE("compiled forms: gamma1 and student_t1, plain") {
  check_plain<ld::gamma1_distrib>(
      "gamma1", log_mean_model(200, 10, 42, [](auto& r, double mu) { return mu * r.gamma(4.0) / 4.0; }, {-1.4}));
  // the mean and the scale of gauss_spec(), and nu constant on the log scale: one more global coordinate
  constexpr int n = 200;
  const small_model t = with_group_prior([&] {
    le::row_model_spec s = engine_test::gauss_spec(n, 10, 11);
    s.n_predictors = 3, s.n_global = 5;
    s.design.pop_back();
    s.design.push_back(le::design_column(2, std::vector<double>(n, 1.0), 4));
    s.design.push_back(le::design_group_effect(s, 0, std::vector<double>(n, 1.0), 0));
    s.nodes = {engine_test::link_node(1), engine_test::link_node(2)};
    s.param_value = {0, 3, 4};
    s.y[3] += 6.0, s.y[70] -= 6.0, s.y[131] += 9.0;  // heavier tails than the Gaussian
    return s;
  }(), {1.0, 0.5, -0.3, 0.8, 1.5});
  check_plain<ld::student_t1_distrib>("student_t1", t);
}
