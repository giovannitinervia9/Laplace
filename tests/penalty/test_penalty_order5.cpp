// Order 5 derivatives in beta of penalty_evaluator (include/laplace/engine/penalty_term.hpp):
//  - directional contractions of order 5 in beta (at K = 0 and K = 1 in theta) checked against
//    central differences of order 4 in beta;
//  - vanishing of order 5 for a quadratic (Gaussian ridge) penalty;
//  - refusal of order 6 in beta with std::invalid_argument.
#include <doctest/doctest.h>

#include <laplace/distrib/independent_product.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvgaussian2.hpp>
#include <laplace/distrib/univariate_as_multivariate.hpp>
#include <laplace/engine/penalty_term.hpp>
#include <laplace/pdmat/scaled_identity.hpp>
#include <laplace/pdmat/unstructured.hpp>
#include <laplace/penalty/independent_product_penalty.hpp>
#include <laplace/penalty/linear_map_penalty.hpp>
#include <laplace/penalty/nonconvex_penalty.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace penalty_order5_test {

namespace ld = laplace::distrib;
namespace lpen = laplace::penalty;
template <class D>
using uam = ld::univariate_as_multivariate<D>;
template <class... M>
using product = ld::independent_product_distrib<M...>;
template <class... M>
using product_pen = lpen::distrib_penalty<product<M...>>;

using student1_pen = product_pen<uam<ld::student_t1_distrib>>;
using huber_pen = product_pen<uam<ld::pseudohuber_distrib>>;
using ridge1_pen = product_pen<uam<ld::gaussian1_distrib>>;

double contract(const laplace::engine::penalty_evaluator& e, int J, const double* t,
                const std::vector<const double*>& dirs) {
  double sum = 0.0;
  laplace::engine::for_each_penalty_entry(e, J, t, [&](const int* c, double value) {
    double term = value;
    for (int r = 0; r < J; ++r) term *= dirs[r][c[r]];
    sum += term;
  });
  return sum;
}

// Contraction of order 5 in beta against central differences of order 4, for K = 0 and K = 1 in theta.
template <class P>
void check_order5(const P& pen, const std::vector<double>& theta, const std::vector<double>& beta, const char* what) {
  INFO(what);
  laplace::engine::penalty_evaluator_of<P> e(pen);
  e.set_theta(theta.data());
  const int d = e.dim();
  std::vector<double> u(d), w(d);
  for (int j = 0; j < d; ++j) {
    u[j] = 0.3 + 0.17 * j;
    w[j] = (j % 2 == 0 ? 1.0 : -0.6) / (1.0 + j);
  }
  std::vector<double> out;
  auto d4 = [&](const std::vector<double>& b, int K, const int* idx) {
    out.assign(e.tensor_size(4), 0.0);
    if (!e.derivative(4, K, idx, b.data(), out.data())) return 0.0;
    return contract(e, 4, out.data(), {u.data(), u.data(), u.data(), u.data()});
  };
  auto d5 = [&](const std::vector<double>& b, int K, const int* idx, const double* last) {
    out.assign(e.tensor_size(5), 0.0);
    if (!e.derivative(5, K, idx, b.data(), out.data())) return 0.0;
    return contract(e, 5, out.data(), {u.data(), u.data(), u.data(), u.data(), last});
  };
  const std::vector<const std::vector<double>*> lasts = {&u, &w};
  auto run_k = [&](int K, const int* idx) {
    // h = 1e-5 balances central-difference truncation O(h^2 d7) against roundoff O(eps d4 / h)
    // (at h = 1e-3, the O(h^2 d7) truncation error exceeds 1e-6 for student_t1 K=1 and pseudohuber).
    const double h = 1e-5;
    for (const auto* last : lasts) {
      std::vector<double> up(d), dn(d);
      for (int j = 0; j < d; ++j) {
        up[j] = beta[j] + h * (*last)[j];
        dn[j] = beta[j] - h * (*last)[j];
      }
      const double fd = (d4(up, K, idx) - d4(dn, K, idx)) / (2.0 * h);
      const double an = d5(beta, K, idx, last->data());
      INFO("K ", K, " analytic ", an, " differences ", fd);
      CHECK(std::abs(an - fd) <= 1e-6 * std::max(1.0, std::abs(fd)));
    }
  };
  run_k(0, nullptr);
  if (theta.size() >= 1) {
    const int idx1 = 0;
    run_k(1, &idx1);
  }
  std::vector<double> buf(e.tensor_size(5), 0.0);
  CHECK_THROWS_AS(e.derivative(6, 0, nullptr, beta.data(), buf.data()), std::invalid_argument);
}

TEST_CASE("penalty order 5: penalty_evaluator against differences of order 4") {
  check_order5(student1_pen(product<uam<ld::student_t1_distrib>>({{}, 3, 1, nullptr})), {0.8, 3.5}, {0.4, -1.1, 2.3},
               "student t1");
  {
    const huber_pen pen(product<uam<ld::pseudohuber_distrib>>({{}, 3, 1, nullptr}));
    REQUIRE(pen.theta_size() == 2);
    check_order5(pen, {0.9, 1.4}, {0.7, -0.2, 1.5}, "pseudohuber");
  }
  {
    const ridge1_pen pen(product<uam<ld::gaussian1_distrib>>({{}, 3, 1, nullptr}));
    const std::vector<double> theta(pen.theta_size(), 1.3);
    const std::vector<double> beta = {0.2, 0.5, -0.4};
    check_order5(pen, theta, beta, "gaussian");
    laplace::engine::penalty_evaluator_of<ridge1_pen> e(pen);
    e.set_theta(theta.data());
    const int d = e.dim();
    std::vector<double> u(d);
    for (int j = 0; j < d; ++j) u[j] = 0.3 + 0.17 * j;
    std::vector<double> out(e.tensor_size(5), 0.0);
    const double val = e.derivative(5, 0, nullptr, beta.data(), out.data())
                           ? contract(e, 5, out.data(), {u.data(), u.data(), u.data(), u.data(), u.data()})
                           : 0.0;
    CHECK(std::abs(val) <= 1e-12);
  }
}

}  // namespace penalty_order5_test
