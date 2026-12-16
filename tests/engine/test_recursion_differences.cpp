// Finite-difference, host-twin, and inner-fit checks for the recursive row model (gas(1, 1) Student t).
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/distrib/generic_info.hpp>
#include <laplace/engine/inner_fit.hpp>

#include "recursion_models.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
using namespace engine_test;

std::vector<double> perturbed_point(const std::vector<double>& truth) {
  rng r(5);
  std::vector<double> x = truth;
  for (double& v : x) v += 0.05 * r.norm();
  return x;
}

lo::optimizer_vector point(const std::vector<double>& v) {
  lo::optimizer_vector x("x0", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-14;
  return nt;
}

}  // namespace

TEST_CASE("engine: recursion gradient against differences of the value") {
  std::vector<double> truth;
  const le::row_model_spec s = gas_simulated_spec(6, 40, true, 11, &truth);
  const le::row_model m = le::build_row_model(s, 2, 16);
  const int N = m.n_coordinates();
  const std::vector<double> x = perturbed_point(truth);

  const auto g = run(m, x, le::row_quantity::gradient);
  constexpr double h = 1e-5;
  double worst = 0.0, scale = 0.0;
  for (int k = 0; k < N; ++k) {
    std::vector<double> xp = x, xm = x;
    xp[k] += h;
    xm[k] -= h;
    const double fp = run(m, xp, le::row_quantity::value).value;
    const double fm = run(m, xm, le::row_quantity::value).value;
    const double fd = (fp - fm) / (2.0 * h);
    worst = std::max(worst, std::fabs(g.gradient[k] - fd));
    scale = std::max(scale, std::fabs(g.gradient[k]));
  }
  REQUIRE(scale > 0.0);
  CHECK(worst / scale <= 1e-8);
}

TEST_CASE("engine: recursion observed information against differences of the gradient") {
  std::vector<double> truth;
  const le::row_model_spec s = gas_simulated_spec(6, 40, true, 11, &truth);
  const le::row_model m = le::build_row_model(s, 2, 16);
  const int N = m.n_coordinates();
  const std::vector<double> x = perturbed_point(truth);

  const auto H_asm = run(m, x, le::row_quantity::observed_information);
  const std::vector<double> H = dense_information(m, H_asm);

  for (int r = 0; r < N; ++r)
    for (int c = r + 1; c < N; ++c)
      CHECK(H[static_cast<std::size_t>(r) * N + c] == H[static_cast<std::size_t>(c) * N + r]);

  constexpr double h = 1e-5;
  double worst = 0.0, scale = 0.0;
  for (int k = 0; k < N; ++k) {
    std::vector<double> xp = x, xm = x;
    xp[k] += h;
    xm[k] -= h;
    const auto gp = run(m, xp, le::row_quantity::gradient);
    const auto gm = run(m, xm, le::row_quantity::gradient);
    for (int r = 0; r < N; ++r) {
      const double fd = (gp.gradient[r] - gm.gradient[r]) / (2.0 * h);
      const double entry = H[static_cast<std::size_t>(r) * N + k];
      worst = std::max(worst, std::fabs(entry - fd));
      scale = std::max(scale, std::fabs(entry));
    }
  }
  REQUIRE(scale > 0.0);
  CHECK(worst / scale <= 1e-6);
}

TEST_CASE("engine: recursion expected information against a host twin") {
  std::vector<double> truth;
  const le::row_model_spec s = gas_simulated_spec(6, 40, true, 11, &truth);
  const le::row_model m = le::build_row_model(s, 2, 16);
  const int N = m.n_coordinates();
  const int n = static_cast<int>(s.y.size());
  const int R = s.n_predictors;
  const int NQ = R + 1;
  const std::vector<double> x = perturbed_point(truth);

  const auto E_asm = run(m, x, le::row_quantity::expected_information);
  const std::vector<double> E = dense_information(m, E_asm);

  const std::vector<double> z0 = le::recursion_path<recursive_distribs>(m, x);
  constexpr double h = 1e-6;
  std::vector<double> Z(static_cast<std::size_t>(n) * N, 0.0);
  for (int k = 0; k < N; ++k) {
    std::vector<double> xp = x, xm = x;
    xp[k] += h;
    xm[k] -= h;
    const std::vector<double> zp = le::recursion_path<recursive_distribs>(m, xp);
    const std::vector<double> zm = le::recursion_path<recursive_distribs>(m, xm);
    for (int t = 0; t < n; ++t) Z[static_cast<std::size_t>(t) * N + k] = (zp[t] - zm[t]) / (2.0 * h);
  }

  std::vector<double> twin(static_cast<std::size_t>(N) * N, 0.0);
  std::vector<double> K(static_cast<std::size_t>(NQ) * N, 0.0);
  std::vector<double> tmp(N, 0.0);
  for (int t = 0; t < n; ++t) {
    std::fill(K.begin(), K.end(), 0.0);
    for (const auto& d : s.design)
      for (int j = 0; j < d.width; ++j) {
        const int c = d.coefficient[static_cast<std::size_t>(t) * d.width + j];
        if (c >= 0) K[static_cast<std::size_t>(d.predictor) * N + c] += d.value[static_cast<std::size_t>(t) * d.width + j];
      }
    for (int k = 0; k < N; ++k) K[static_cast<std::size_t>(R) * N + k] = Z[static_cast<std::size_t>(t) * N + k];

    double eta[4] = {};
    for (int r = 0; r < R; ++r)
      for (int k = 0; k < N; ++k) eta[r] += K[static_cast<std::size_t>(r) * N + k] * x[k];

    const double mu = eta[0] + z0[t];
    const double sigma = std::exp(eta[1]);
    const held_student dist =
        ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{mu, sigma, 5.0}, 5.0);
    const auto I = ld::distrib_expected_info<0>(dist);
    const double Imat[2][2] = {{I.v[0], I.v[1]}, {I.v[1], I.v[2]}};

    double J[2][5] = {};
    J[0][0] = 1.0;
    J[0][4] = 1.0;
    J[1][1] = sigma;

    double Mt[5][5] = {};
    for (int p = 0; p < NQ; ++p)
      for (int q = 0; q < NQ; ++q) {
        double v = 0.0;
        for (int a = 0; a < 2; ++a)
          for (int b = 0; b < 2; ++b) v += J[a][p] * Imat[a][b] * J[b][q];
        Mt[p][q] = v;
      }

    for (int p = 0; p < NQ; ++p) {
      for (int k = 0; k < N; ++k) {
        double v = 0.0;
        for (int q = 0; q < NQ; ++q) v += Mt[p][q] * K[static_cast<std::size_t>(q) * N + k];
        tmp[k] = v;
      }
      for (int r = 0; r < N; ++r) {
        const double kr = K[static_cast<std::size_t>(p) * N + r];
        if (kr == 0.0) continue;
        for (int c = 0; c < N; ++c) twin[static_cast<std::size_t>(r) * N + c] += kr * tmp[c];
      }
    }
  }

  double worst = 0.0, scale = 0.0;
  for (std::size_t idx = 0; idx < E.size(); ++idx) {
    worst = std::max(worst, std::fabs(E[idx] - twin[idx]));
    scale = std::max(scale, std::fabs(E[idx]));
  }
  REQUIRE(scale > 0.0);
  CHECK(worst / scale <= 1e-7);
}

TEST_CASE("engine: recursion inner fit") {
  std::vector<double> truth;
  const le::row_model_spec s = gas_simulated_spec(6, 40, false, 12, &truth);
  const le::row_model m = le::build_row_model(s, 2, 16);
  const int N = m.n_coordinates();

  le::row_model_objective<recursive_distribs, lo::dense_curvature_matrix> obj(m, {});
  const auto rep = le::fit_inner(obj, point(truth), tight());
  REQUIRE(lo::optimizer_succeeded(rep.optimizer.status));

  std::vector<double> xhat(N);
  for (int k = 0; k < N; ++k) xhat[k] = rep.optimizer.point(k);

  constexpr double h = 1e-5;
  for (int k = 0; k < N; ++k) {
    std::vector<double> xp = xhat, xm = xhat;
    xp[k] += h;
    xm[k] -= h;
    const double fp = run(m, xp, le::row_quantity::value).value;
    const double fm = run(m, xm, le::row_quantity::value).value;
    const double fd = (fp - fm) / (2.0 * h);
    CHECK(std::fabs(fd) < 1e-6);
  }
}
