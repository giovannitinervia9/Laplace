// The table of operations against its list on a vector response with a lasso under the cubic correction (the pass against
// a third cumulant), and the refusals of that correction and of the starts of a curve.
#include "law_table_common.hpp"
#include "vector_unit_common.hpp"

#include <laplace/distrib/laplace1.hpp>

namespace {
using namespace law_table_test;
using vector_unit_test::mvg1_t;
using vector_list = le::distrib_list<mvg1_t>;

struct vector_law_case {
  law_case c;
  le::row_model_spec spec;
};

// a lasso on the slopes of the two means, N(0, s^2) on the group effects
vector_law_case make_vector_case(bool node_of_node) {
  auto v = vector_unit_test::make_model_mvgaussian1();
  if (node_of_node) {  // a parameter read through a node of a node has no pass against a third cumulant
    const laplace::bijector::scalar_bijector identity{laplace::bijector::scalar_bijector_map::identity};
    v.spec.nodes = {vector_unit_test::make_link_node(1, identity),
                    vector_unit_test::make_link_node(5, identity)};
    v.spec.param_value[1] = 6;
  }
  v.spec.distrib_instance = le::make_row_distrib_instance(v.law);
  vector_law_case r{{}, v.spec};
  law_case& c = r.c;
  c.name = "mvgaussian1";
  c.model = le::build_row_model(v.spec, 5, 8);
  le::attach_law(c.model, le::law_operations_on<vector_list>());
  c.penalties = {engine_test::univariate_prior(ld::laplace1_distrib{}, 1, 2, 2, {-1}, {1.0 / 25.0}),
                 engine_test::univariate_prior(ld::gaussian1_distrib{}, v.spec.n_global, 16, 1, {0}, {1.0})};
  c.hyperparameters = {{engine_test::log_link()}};
  c.x0.assign(static_cast<std::size_t>(c.model.n_coordinates()), 0.0);
  c.u0 = {std::log(0.5)};
  return r;
}

const auto cubic = [](auto& crit) {
  crit.set_kink_orthant_limit(4);
  crit.set_kink_integral(le::marginal_kink_integral::orthant_sum);
  crit.set_kink_correction(le::marginal_kink_correction::cubic);
};
}  // namespace

TEST_CASE("engine law table: a vector response with the cubic correction, the table equals the list") {
  const law_case c = make_vector_case(false).c;
  compare_rows<vector_list>(c);
  compare_criterion<vector_list>(c, cubic);
}

TEST_CASE("engine law table: a vector response, the refusals of the list") {
  const vector_law_case r = make_vector_case(true);
  check_same_refusal("cubic correction", criterion<vector_list>(r.c, cubic), criterion<le::law_table>(r.c, cubic),
                     "marginal_kink_correction::none");
  law_case smooth = make_vector_case(false).c;  // without the lasso, which refuses the expected information first
  smooth.penalties.erase(smooth.penalties.begin());
  const auto expected = [](auto& crit) {
    crit.set_determinant_information(le::marginal_determinant_information::expected);
  };
  check_same_refusal("expected determinant", criterion<vector_list>(smooth, expected),
                     criterion<le::law_table>(smooth, expected), "the expected information of a multivariate distrib");
  const auto nonlinear = [&]<class L>() {
    return outcome_of([&] {
      (void)le::nonlinear_start_values<L>(r.c.model, r.spec, 5);
      return std::vector<entry>{};
    });
  };
  check_same_refusal("nonlinear start", nonlinear.operator()<vector_list>(), nonlinear.operator()<le::law_table>(),
                     "nonlinear_start_values");
}
