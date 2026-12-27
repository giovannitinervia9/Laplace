// distrib_penalty over the multivariate Student t (mvstudent_t1, mvstudent_t2): descriptors; the value and every
// derivative that the engine reads, orders J <= 5 in beta and K <= 2 in the hyperparameters with J + K <= 6, against
// central differences of the order below; the weak-convexity constant against the curvatures; large degrees of freedom
// against the Gaussian penalty.
#include <doctest/doctest.h>

#include <laplace/engine/penalty_term.hpp>
#include <laplace/pdmat/unstructured.hpp>
#include <laplace/pdmat/weighted_sum.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace mvstudent_penalty_test {

namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lpen = laplace::penalty;
using log_chol = laplace::pdmat::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
using ws_t = laplace::pdmat::weighted_sum_psdmat;
template <class M>
using pen = lpen::distrib_penalty<M>;
using t1 = ld::mvstudent_t1_distrib<log_chol>;
using t2 = ld::mvstudent_t2_distrib<log_chol>;
using t2_improper = ld::mvstudent_t2_distrib<ws_t>;
using doubles = std::vector<double>;

template <class P>
constexpr bool described = lpen::penalty<P> && P::kinks == lpen::penalty_kink_geometry::none &&
                           P::prox == lpen::penalty_prox_kind::none &&
                           P::structure == lpen::penalty_structure::coupled && !P::q_linear_in_theta &&
                           P::scale_mixture == lpen::penalty_scale_mixture::inverse_gamma_variance &&
                           P::beta_regularity == ld::infinitely_smooth && P::theta_regularity == ld::infinitely_smooth;
static_assert(described<pen<t1>> && described<pen<t2>> && described<pen<t2_improper>>);
static_assert(pen<t1>::normalization == lpen::penalty_normalization::proper);
static_assert(pen<t2_improper>::normalization == lpen::penalty_normalization::intrinsic);

void report(const std::string& what, double value) {
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) MESSAGE(what, ": ", value);
}

// a rank 2 matrix over three coordinates, with the constants in its null space
ws_t differences() {
  ws_t::host_matrix S("S", 3, 3);
  const double v[3][3] = {{1, -1, 0}, {-1, 2, -1}, {0, -1, 1}};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) S(i, j) = v[i][j];
  return ws_t(std::vector<ws_t::host_matrix>{S});
}

// the derivative of order J in beta along J - 1 times u and `last`, and K in theta along idx
double along(le::penalty_evaluator& e, int J, int K, const int* idx, const doubles& beta, const doubles& u,
             const doubles& last) {
  if (J == 0 && K == 0) return e.value(beta.data());
  doubles out(static_cast<std::size_t>(e.tensor_size(J)), 0.0);
  if (!e.derivative(J, K, idx, beta.data(), out.data())) return 0.0;
  if (J == 0) return out[0];
  double sum = 0.0;
  le::for_each_penalty_entry(e, J, out.data(), [&](const int* c, double value) {
    double term = value;
    for (int r = 0; r < J; ++r) term *= (r + 1 < J ? u : last)[static_cast<std::size_t>(c[r])];
    sum += term;
  });
  return sum;
}

// The largest error of the orders against central differences, in beta and in theta, relative to max(1, |derivative|).
template <class P>
double differences_error(const P& p, const doubles& theta, const doubles& beta) {
  le::penalty_evaluator_of<P> e(p);
  const int d = e.dim(), q = static_cast<int>(theta.size());
  REQUIRE(p.theta_size() == q);
  doubles u(d), last(d);
  for (int j = 0; j < d; ++j) u[j] = 0.7 - 0.45 * j, last[j] = 0.4 + 0.3 * j * j;
  double worst = 0.0;
  const auto compare = [&](double exact, double up, double down, double h) {
    const double fd = (up - down) / (2.0 * h);
    worst = std::max(worst, std::abs(exact - fd) / std::max(1.0, std::abs(exact)));
  };
  constexpr double h = 1e-5;
  e.set_theta(theta.data());
  for (int K = 0; K <= 2; ++K)
    for (int a = 0; a < (K > 0 ? q : 1); ++a)
      for (int b = a; b < (K > 1 ? q : a + 1); ++b) {
        const int idx[2] = {a, b};
        for (int J = 0; J <= std::min(5, 6 - K); ++J) {
          const double exact = along(e, J, K, idx, beta, u, J > 1 ? last : u);
          if (J > 0) {  // in beta, along the last direction
            const doubles& w = J > 1 ? last : u;
            doubles up = beta, down = beta;
            for (int j = 0; j < d; ++j) up[j] += h * w[j], down[j] -= h * w[j];
            compare(exact, along(e, J - 1, K, idx, up, u, u), along(e, J - 1, K, idx, down, u, u), h);
          }
          if (K > 0) {  // in the last hyperparameter of idx
            const int k = idx[K - 1];
            doubles up = theta, down = theta;
            up[k] += h, down[k] -= h;
            e.set_theta(up.data());
            const double plus = along(e, J, K - 1, idx, beta, u, J > 1 ? last : u);
            e.set_theta(down.data());
            const double minus = along(e, J, K - 1, idx, beta, u, J > 1 ? last : u);
            e.set_theta(theta.data());
            compare(exact, plus, minus, h);
          }
        }
      }
  return worst;
}

// v' H v / v' v, H the second derivative of the penalty at beta
template <class P>
double curvature(const P& p, const doubles& theta, const doubles& beta, const doubles& v) {
  le::penalty_evaluator_of<P> e(p);
  e.set_theta(theta.data());
  double s = 0.0;
  for (double x : v) s += x * x;
  return along(e, 2, 0, nullptr, beta, v, v) / s;
}

// The constant rho: -rho is reached at beta = sqrt(3 nu / lambda) v, with v the eigenvector of the largest eigenvalue
// lambda of the matrix of the quadratic form, and no curvature drawn at random is below it.
template <class P>
void check_weak_convexity(const std::string& name, const P& p, const doubles& theta) {
  const int d = p.dim();
  doubles w(static_cast<std::size_t>(p.state_size() + p.scratch_size()));
  const auto st = p.theta_state(theta.data(), w.data());
  doubles v(d);
  for (int j = 0; j < d; ++j) v[j] = 1.0 + 0.37 * j * j - 0.9 * j;
  double lambda = 0.0;
  for (int it = 0; it < 4000; ++it) {  // power iteration on the precision
    doubles z(d, 0.0);
    lambda = 0.0;
    for (int i = 0; i < d; ++i)
      for (int j = 0; j < d; ++j)
        z[i] += st.gauss.quadratic[laplace::pdmat::packed_index(std::max(i, j), std::min(i, j))] * v[j];
    for (double x : z) lambda += x * x;
    lambda = std::sqrt(lambda);
    for (int j = 0; j < d; ++j) v[j] = z[j] / lambda;
  }
  const double rho = p.weak_convexity(theta.data());
  doubles worst = v;
  for (double& x : worst) x *= std::sqrt(3.0 * st.nu / lambda);
  const double error = std::abs(curvature(p, theta, worst, v) + rho) / rho;
  report(name + ", weak convexity", error);
  CHECK(error <= 1e-14);
  double least = 0.0;
  for (int k = 0; k < 400; ++k) {
    doubles b(d), dir(d);
    for (int j = 0; j < d; ++j)
      b[j] = 3.0 * std::sin(1.3 * k + 2.1 * j) * std::cos(0.7 * k), dir[j] = std::cos(0.9 * k + 1.7 * j);
    least = std::min(least, curvature(p, theta, b, dir));
  }
  CHECK(least < 0.0);
  CHECK(least >= -rho * (1.0 + 1e-12));
}

// The largest difference between the orders of the Student t penalty and of the Gaussian one over the same matrix.
template <class T, class G>
double gaussian_gap(const T& t, const G& g, doubles theta, double nu, const doubles& beta) {
  le::penalty_evaluator_of<G> eg(g);
  eg.set_theta(theta.data());
  const int q = static_cast<int>(theta.size()), d = eg.dim();
  theta.push_back(nu);
  le::penalty_evaluator_of<T> et(t);
  et.set_theta(theta.data());
  doubles u(d), last(d);
  for (int j = 0; j < d; ++j) u[j] = 0.7 - 0.45 * j, last[j] = 0.4 + 0.3 * j * j;
  double worst = 0.0;
  for (int K = 0; K <= 2; ++K)
    for (int a = 0; a < (K > 0 ? q : 1); ++a)
      for (int b = a; b < (K > 1 ? q : a + 1); ++b)
        for (int J = 0; J <= std::min(5, 6 - K); ++J) {
          const int idx[2] = {a, b};
          const double x = along(eg, J, K, idx, beta, u, last);
          worst = std::max(worst, std::abs(along(et, J, K, idx, beta, u, last) - x) / std::max(1.0, std::abs(x)));
        }
  return worst;
}

const doubles matrix3 = {0.3, -0.2, 0.4, 0.1, -0.3, 0.2}, beta3 = {0.7, -1.1, 0.4};

doubles with_nu(doubles theta, double nu) {
  theta.push_back(nu);
  return theta;
}

TEST_CASE("distrib_penalty over mvstudent_t: the orders in beta and in the hyperparameters against differences") {
  const pen<t1> p1{t1(log_chol(3))};
  const double mu0[3] = {0.2, 0.5, -0.6};
  const pen<t2> p2(t2(log_chol(3)), mu0);
  const pen<t2_improper> p3{t2_improper(differences())};
  const double e1 = differences_error(p1, with_nu(matrix3, 4.5), beta3);
  const double e2 = differences_error(p2, with_nu(matrix3, 4.5), beta3);
  const double e3 = differences_error(p3, {0.4, 3.0}, beta3);
  report("scale matrix, differences", e1), report("inverse scale matrix, differences", e2);
  report("singular matrix, differences", e3);
  CHECK(e1 <= 1e-9);
  CHECK(e2 <= 1e-9);
  CHECK(e3 <= 1e-9);
}

TEST_CASE("distrib_penalty over mvstudent_t: the value is minus the log-density") {
  // d = 2, Sigma = L L', closed form: Gamma(nu / 2 + 1) / Gamma(nu / 2) = nu / 2
  const pen<t1> p{t1(log_chol(2))};
  const double theta[4] = {0.3, -0.4, -0.2, 3.7}, beta[2] = {1.2, -0.8};
  doubles w(static_cast<std::size_t>(p.state_size() + p.scratch_size()));
  const auto st = p.theta_state(theta, w.data());
  const double a = beta[0] / std::exp(0.3), b = (beta[1] + 0.4 * a) / std::exp(-0.2);
  const double closed = std::log(2.0 * 3.14159265358979323846) + 0.1 + 0.5 * 5.7 * std::log1p((a * a + b * b) / 3.7);
  const double error = std::abs(p.value(st, beta, w.data() + p.state_size()) - closed);
  report("value against the closed form", error);
  CHECK(error <= 1e-14);
}

TEST_CASE("distrib_penalty over mvstudent_t: the weak-convexity constant") {
  check_weak_convexity("scale matrix", pen<t1>{t1(log_chol(3))}, with_nu(matrix3, 4.5));
  check_weak_convexity("inverse scale matrix", pen<t2>{t2(log_chol(3))}, with_nu(matrix3, 1.5));
  check_weak_convexity("singular matrix", pen<t2_improper>{t2_improper(differences())}, {0.4, 3.0});
}

TEST_CASE("distrib_penalty over mvstudent_t: large degrees of freedom give the Gaussian penalty") {
  const pen<t1> p1{t1(log_chol(3))};
  const pen<t2> p2{t2(log_chol(3))};
  const pen<ld::mvgaussian1_distrib<log_chol>> g1{ld::mvgaussian1_distrib<log_chol>(log_chol(3))};
  const pen<ld::mvgaussian2_distrib<log_chol>> g2{ld::mvgaussian2_distrib<log_chol>(log_chol(3))};
  // the difference is of order 1 / nu
  for (const double nu : {1e4, 1e6, 1e8}) {
    const double a = gaussian_gap(p1, g1, matrix3, nu, beta3), b = gaussian_gap(p2, g2, matrix3, nu, beta3);
    report("scale matrix, nu times the difference from the Gaussian", nu * a);
    report("inverse scale matrix, nu times the difference from the Gaussian", nu * b);
    CHECK(nu * a <= 10.0);
    CHECK(nu * b <= 100.0);
  }
}

}  // namespace mvstudent_penalty_test
