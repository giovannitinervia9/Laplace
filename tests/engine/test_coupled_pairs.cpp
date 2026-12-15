// Coupling query of penalty evaluators (penalty_evaluator::couples_coordinates)
// and its effect on the sparse Hessian pattern of row_model_objective:
//   - answers of couples_coordinates() on a coupled multivariate Gaussian prior,
//     an independent-product lasso, a univariate Gaussian prior and SCAD;
//   - a separable penalty over one replicate leaves the sparse curvature pattern
//     diagonal on that replicate (0 off-diagonal entries) while a coupled penalty
//     stores all pairs (10 off-diagonal entries for 5 coordinates), and the
//     separable sparse curvature agrees with the dense objective on every stored
//     entry.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/distrib/independent_product.hpp>
#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/univariate_as_multivariate.hpp>
#include <laplace/pdmat/unstructured.hpp>
#include <laplace/penalty/distrib_penalty.hpp>
#include <laplace/penalty/independent_product_penalty.hpp>
#include <laplace/penalty/nonconvex_penalty.hpp>

#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
namespace lpen = laplace::penalty;
using namespace engine_test;

}  // namespace

TEST_CASE("engine coupled pairs: the query's answers") {
  {
    using chol = lp::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
    chol S;
    S.dim = 2, S.b = laplace::bijector::log_cholesky_bijector{2};
    using mvg = ld::mvgaussian1_distrib<chol>;
    const auto term = le::make_penalty_term(lpen::distrib_penalty<mvg>{mvg(S)}, {{0, 1}}, {0, 1, 2});
    CHECK(term.penalty->couples_coordinates());
  }
  {
    using uam = ld::univariate_as_multivariate<ld::laplace1_distrib>;
    using lasso5 = ld::independent_product_distrib<uam>;
    const auto term = le::make_penalty_term(lpen::distrib_penalty<lasso5>{lasso5({{}, 5, 1, nullptr})},
                                            {{0, 1, 2, 3, 4}}, {-1}, {0.5});
    CHECK(!term.penalty->couples_coordinates());
  }
  {
    const auto term = univariate_prior(ld::gaussian1_distrib{}, 0, 5, 1, {-1}, {1.0});
    CHECK(!term.penalty->couples_coordinates());
  }
  {
    const auto term = le::make_penalty_term(lpen::scad_penalty{6}, {{0, 1, 2, 3, 4, 5}}, {-1, -1}, {1.0, 3.7});
    CHECK(!term.penalty->couples_coordinates());
  }
}

TEST_CASE("engine coupled pairs: a separable penalty leaves the pattern diagonal") {
  const auto s = gauss_spec(200, 5, 31);
  const auto m = le::build_row_model(s, 2, 7);
  const int N = m.n_coordinates();

  std::vector<int> rep;
  for (int g = 0; g < 5; ++g) rep.push_back(s.n_global + g * s.group_width);

  using uam = ld::univariate_as_multivariate<ld::gaussian1_distrib>;
  using sep5 = ld::independent_product_distrib<uam>;
  const auto p_sep =
      le::make_penalty_term(lpen::distrib_penalty<sep5>{sep5({{}, 5, 1, nullptr})}, {rep}, {-1}, {0.7});
  REQUIRE(!p_sep.penalty->couples_coordinates());

  using chol = lp::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
  chol S;
  S.dim = 5, S.b = laplace::bijector::log_cholesky_bijector{5};
  using mvg = ld::mvgaussian1_distrib<chol>;
  const int n_th = S.n_params();
  const auto p_cou = le::make_penalty_term(lpen::distrib_penalty<mvg>{mvg(S)}, {rep}, std::vector<int>(n_th, -1),
                                           std::vector<double>(n_th, 0.0));
  REQUIRE(p_cou.penalty->couples_coordinates());

  lo::optimizer_vector x0("x0", N), g("g", N);
  for (int j = 0; j < N; ++j) x0(j) = 0.0;

  auto count_off_diag = [&](const lo::sparse_curvature_matrix& H) {
    int count = 0;
    for (int c = 0; c < H.n; ++c) {
      if (std::find(rep.begin(), rep.end(), c) == rep.end()) continue;
      for (int p = H.col_ptr[c]; p < H.col_ptr[c + 1]; ++p) {
        const int r = H.row_idx[p];
        if (r != c && std::find(rep.begin(), rep.end(), r) != rep.end()) ++count;
      }
    }
    return count;
  };

  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> o_sep(m, {p_sep}, {}, le::row_curvature::observed);
  lo::sparse_curvature_matrix H_sep("H_sep", N, N);
  (void)o_sep.value_gradient_curvature(x0, g, H_sep);
  CHECK(count_off_diag(H_sep) == 0);

  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> o_cou(m, {p_cou}, {}, le::row_curvature::observed);
  lo::sparse_curvature_matrix H_cou("H_cou", N, N);
  (void)o_cou.value_gradient_curvature(x0, g, H_cou);
  CHECK(count_off_diag(H_cou) == 10);

  le::row_model_objective<engine_distribs, lo::dense_curvature_matrix> o_dense(m, {p_sep}, {}, le::row_curvature::observed);
  lo::dense_curvature_matrix H_dense("H_dense", N, N);
  (void)o_dense.value_gradient_curvature(x0, g, H_dense);
  for (int c = 0; c < H_sep.n; ++c)
    for (int p = H_sep.col_ptr[c]; p < H_sep.col_ptr[c + 1]; ++p) {
      const int r = H_sep.row_idx[p];
      const double ref = H_dense(r, c);
      CHECK(std::abs(H_sep.values[p] - ref) <= 1e-14 * std::max(1.0, std::abs(ref)));
    }
}
