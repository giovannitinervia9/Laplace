// One law of the set of coded_normal_score_penalty, beside a Gaussian one with correlation: the scores against integrals
// of the density, every order against differences of the exact order below.
#pragma once

#include <doctest/doctest.h>

#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/generic_normal_score.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/engine/penalty_term.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

namespace coded_normal_score_laws_test {

namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lpen = laplace::penalty;
namespace lpd = laplace::pdmat;

// Largest errors of a law: of a probability, and of each total order relative to the largest number up to that order (with
// Gaussian laws the penalty is quadratic, and its high orders are 0).
struct law_bounds {
  double probability;
  double order[6];     // P, total orders 1 to 6
  double criterion[2]; // C, total orders 1 and 2
};

// Difference of f at x with five points.
inline double difference(const std::function<double(double)>& f, double x, double h) {
  return (8.0 * (f(x + h) - f(x - h)) - (f(x + 2.0 * h) - f(x - 2.0 * h))) / (12.0 * h);
}

template <class D>
void check_law(const char* name, std::vector<double> parameters, const law_bounds& bound) {
  constexpr int P = D::n_params;
  REQUIRE(static_cast<int>(parameters.size()) == P);
  const D law = ld::distrib_with_params(D{}, parameters.data());
  const double quarter = ld::distrib_quantile(law, 0.25), scale = ld::distrib_quantile(law, 0.75) - quarter;
  const double probability[4] = {0.1, 0.35, 0.6, 0.9};

  // the probability between two points, by the scores and by the integral of the density (Simpson, 2000 panels)
  double worst = 0.0, y[4];
  for (int i = 0; i < 4; ++i) y[i] = ld::distrib_quantile(law, probability[i]);
  const auto Phi = [](double z) { return 0.5 * std::erfc(-z / std::sqrt(2.0)); };
  for (int i = 0; i < 4; ++i) {
    const double z = ld::distrib_normal_score(law, y[i]);
    worst = std::max(worst, std::abs(Phi(z) - probability[i]));
    if (i == 0) continue;
    const int n = 2000;
    const double h = (y[i] - y[i - 1]) / n;
    double s = 0.0;
    for (int q = 0; q <= n; ++q)
      s += (q == 0 || q == n ? 1.0 : q % 2 == 1 ? 4.0 : 2.0) * std::exp(law.logpdf(y[i - 1] + q * h));
    worst = std::max(worst, std::abs(Phi(z) - Phi(ld::distrib_normal_score(law, y[i - 1])) - s * h / 3.0));
  }
  MESSAGE(std::string(name), ": probability ", worst);
  CHECK(worst <= bound.probability);

  // coordinate 0 has the law, coordinate 1 is Gaussian
  using coupling = ld::mvgaussian1_distrib<lpd::ar1_pdmat>;
  using pen = lpen::coded_normal_score_penalty<coupling, ld::gaussian1_distrib, D>;
  le::penalty_evaluator_of<pen> e(pen(coupling(lpd::ar1_pdmat(2)), {1, 0}));
  std::vector<double> theta = parameters;
  for (const double v : {0.1, 0.9, 0.5}) theta.push_back(v);

  // the entry of coordinate 0 alone, which is the first of every order; a structural zero is 0
  const auto entry = [&](bool criterion, int J, int K, const int* idx, const std::vector<double>& t, double b0) {
    const double b[2] = {b0, 0.7};
    e.set_theta(t.data());
    if (J + K == 0) return criterion ? e.criterion_term(b) : e.value(b);
    std::vector<double> out(static_cast<std::size_t>(std::max(2, e.tensor_size(J))), 0.0);
    const bool written = criterion ? e.criterion_term_derivative(J, K, idx, b, out.data())
                                   : e.derivative(J, K, idx, b, out.data());
    return written ? out[0] : 0.0;
  };
  double error[2][7] = {}, size[2][7] = {};
  for (int i = 0; i < 4; ++i)
    for (int c = 0; c < 2; ++c)
      for (int J = 0; J <= (c == 0 ? 5 : 2); ++J)
        for (int K = 0; K <= 2; ++K) {
          const int N = J + K;
          if (N < 1 || N > (c == 0 ? 6 : 2)) continue;
          for (int p = 0; p < (K >= 1 ? P : 1); ++p)
            for (int q = p; q < (K == 2 ? P : p + 1); ++q) {
              const int idx[2] = {p, q};
              const double exact = entry(c == 1, J, K, idx, theta, y[i]);
              // the difference is in b where there is an order in b, otherwise in the last parameter; every order is
              // measured in units of the scale of what it differentiates
              double unit = 1.0;
              for (int r = 0; r < J; ++r) unit *= scale;
              const auto size_of = [&](int a) { return std::max(0.1, std::abs(theta[static_cast<std::size_t>(a)])); };
              if (K >= 1) unit *= size_of(p);
              if (K == 2) unit *= size_of(q);
              double by_difference;
              if (J >= 1) {
                by_difference = difference([&](double b0) { return entry(c == 1, J - 1, K, idx, theta, b0); }, y[i],
                                           2e-3 * std::min(scale, std::abs(y[i] - law.support_lower())));
              } else {
                const int a = K == 2 ? q : p;
                by_difference = difference(
                    [&](double v) {
                      std::vector<double> t = theta;
                      t[static_cast<std::size_t>(a)] = v;
                      return entry(c == 1, 0, K - 1, idx, t, y[i]);
                    },
                    theta[static_cast<std::size_t>(a)], 1e-3 * size_of(a));
              }
              error[c][N] = std::max(error[c][N], unit * std::abs(exact - by_difference));
              size[c][N] = std::max(size[c][N], unit * std::abs(exact));
            }
        }
  for (int N = 1; N <= 6; ++N) {
    for (int c = 0; c < 2; ++c) size[c][N] = std::max(size[c][N], size[c][N - 1]);
    MESSAGE(std::string(name), ": P, order ", N, ": ", error[0][N] / size[0][N]);
    CHECK(error[0][N] <= bound.order[N - 1] * size[0][N]);
    if (N > 2) continue;
    MESSAGE(std::string(name), ": C, order ", N, ": ", error[1][N] / size[1][N]);
    CHECK(error[1][N] <= bound.criterion[N - 1] * size[1][N]);
  }
}

}  // namespace coded_normal_score_laws_test
