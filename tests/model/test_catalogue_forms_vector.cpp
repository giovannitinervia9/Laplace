// mvgaussian with standard deviations and correlations against its list.
#include "catalogue_form_common.hpp"

#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/pdmat/unstructured.hpp>

namespace {
using namespace catalogue_form_test;
namespace lp = laplace::pdmat;
using correlation = lp::unstructured_corr_pdmat;
using structure = lp::unit_diagonal_scaled_pdmat<correlation>;
using D = ld::mvgaussian1_distrib<structure>;

// two components: mu_1 = b0 + b1 x + u_g, mu_2 = b2, and the three numbers of the matrix constant
small_model pair_model() {
  constexpr int n = 150, G = 10;
  engine_test::rng r(61);
  le::row_model_spec s;
  std::vector<double> x(n), one(n, 1.0), u(G);
  for (auto& v : u) v = 0.4 * r.norm();
  s.response_dimension = 2, s.y.resize(2 * n), s.group.resize(n);
  for (int i = 0; i < n; ++i) {
    x[i] = r.unif() - 0.5, s.group[i] = i % G;
    const double z = r.norm();
    s.y[2 * i] = 0.5 + 0.8 * x[i] + u[i % G] + 0.7 * z, s.y[2 * i + 1] = -0.2 + 0.6 * z + 0.8 * r.norm();
  }
  s.n_predictors = 5, s.n_global = 6, s.n_groups = G, s.group_width = 1;
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1)};
  for (int p = 1; p < 5; ++p) s.design.push_back(le::design_column(p, one, 1 + p));
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.param_value = {0, 1, 2, 3, 4};
  return with_group_prior(std::move(s), {0.5, 0.8, -0.2, -0.3, 0.0, 0.5});
}
}  // namespace

TEST_CASE("compiled forms: mvgaussian with standard deviations and correlations") {
  const small_model a = pair_model();
  compare_form<le::distrib_list<D>>(list_case(D(structure(correlation(2))), a),
                                    catalogue_case(lm::mvgaussian_distrib(), {}, a));
}
