// The table of operations against its list with a lasso: the proximal inner fit, and the criterion under the cubic
// correction, whose Hessian reads the outer pass of order 5.
#include "law_table_common.hpp"

#include <laplace/distrib/laplace1.hpp>

namespace {
using namespace law_table_test;
using engine_test::engine_distribs;

law_case kinked_case() {
  const auto s = engine_test::lasso_spec(200, 7);
  law_case c;
  c.name = "lasso";
  c.model = le::build_row_model(s, 2);
  le::attach_law(c.model, le::law_operations_on<engine_distribs>());
  c.penalties = {engine_test::univariate_prior(ld::laplace1_distrib{}, 1, 6, 1, {-1}, {0.05})};
  c.outer = {0, 8};
  c.x0.assign(9, 0.0);
  c.u0 = {0.9, 0.6};
  return c;
}

template <class L, class Curvature>
outcome composite_fit(const law_case& c) {
  return outcome_of([&] {
    le::row_model_composite_objective<L, Curvature> o(c.model, c.penalties);
    const auto r = le::fit_inner(o, lo::optimizer_point(vec(c.x0)), lo::proximal_newton_optimizer<>{});
    const auto& p = r.optimizer.point;
    return std::vector<entry>{{"point", {p.data(), p.data() + p.extent(0)}},
                              {"value", {r.optimizer.value}},
                              {"iterations", {static_cast<double>(r.optimizer.iterations)}, true}};
  });
}

template <class Curvature>
void compare_composite_fit(const law_case& c) {
  const outcome list = composite_fit<engine_distribs, Curvature>(c);
  check_runs(list);
  check_equal("composite fit", list, composite_fit<le::law_table, Curvature>(c));
}
}  // namespace

TEST_CASE("engine law table: a kinked penalty, the table equals the list") {
  const law_case c = kinked_case();
  compare_composite_fit<lo::sparse_curvature_matrix>(c);
  compare_composite_fit<lo::dense_curvature_matrix>(c);
  for (const auto route : {le::marginal_kink_integral::orthant_sum, le::marginal_kink_integral::expectation_propagation})
    compare_criterion<engine_distribs>(
        c,
        [route](auto& crit) {
          crit.set_kink_orthant_limit(4);
          crit.set_kink_integral(route);
          crit.set_kink_correction(le::marginal_kink_correction::cubic);
        },
        false);  // the outer fit of this model takes 48 s; the vector response with a lasso has one
}
