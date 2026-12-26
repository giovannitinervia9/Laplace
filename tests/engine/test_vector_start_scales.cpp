// Engine vector-response fits across variable scale ratios and direct checks of
// row_model_start_value() at ratio 1 and with a constant component.
#include "vector_start_scales.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

using vector_fit_test::log_chol;
using vector_fit_test::mvg1_t;
using vector_fit_test::mvg2_t;
using vector_fit_test::mvt1_t;

TEST_CASE("engine vector start scales: mvgaussian1") {
  start_scales_test::check_scales<mvg1_t, false>(
      "mvgaussian1", [](int d) { return mvg1_t(log_chol(d)); }, 5);
}

TEST_CASE("engine vector start scales: mvgaussian2") {
  start_scales_test::check_scales<mvg2_t, false>(
      "mvgaussian2", [](int d) { return mvg2_t(log_chol(d)); }, 5);
}

TEST_CASE("engine vector start scales: mvstudent_t1") {
  start_scales_test::check_scales<mvt1_t, true>(
      "mvstudent_t1", [](int d) { return mvt1_t(log_chol(d)); }, 5);
}

TEST_CASE("engine vector start scales: at ratio 1 the start is the sample covariance") {
  namespace le = laplace::engine;
  constexpr int d = 3, n = 200;
  const auto data = start_scales_test::make_sample(d, 1.0, true, false, n);
  std::vector<double> mean(d, 0.0), cov(static_cast<std::size_t>(d) * d, 0.0);
  for (int i = 0; i < n; ++i)
    for (int a = 0; a < d; ++a) mean[a] += data.y[static_cast<std::size_t>(i) * d + a] / n;
  for (int i = 0; i < n; ++i)
    for (int a = 0; a < d; ++a)
      for (int b = 0; b < d; ++b)
        cov[static_cast<std::size_t>(a) * d + b] +=
            (data.y[static_cast<std::size_t>(i) * d + a] - mean[a]) *
            (data.y[static_cast<std::size_t>(i) * d + b] - mean[b]) / n;

  const auto u1 = vector_fit_test::log_chol_coordinates(cov, d);
  const auto u2 = vector_fit_test::log_chol_coordinates(vector_fit_test::spd_inverse(cov, d), d);
  const auto m1 = start_scales_test::make_model<mvg1_t, false>(mvg1_t(log_chol(d)), data.y, data.x);
  const auto m2 = start_scales_test::make_model<mvg2_t, false>(mvg2_t(log_chol(d)), data.y, data.x);
  const auto st1 = le::row_model_start_value<le::distrib_list<mvg1_t>>(m1);
  const auto st2 = le::row_model_start_value<le::distrib_list<mvg2_t>>(m2);

  double worst = 0.0;
  auto compare = [&](double got, double want) {
    const double e = std::fabs(got - want) / (1.0 + std::fabs(want));
    CHECK(e <= 1e-13);
    worst = std::fmax(worst, e);
  };
  for (int a = 0; a < d; ++a) {
    compare(st1[a], mean[a]);
    compare(st2[a], mean[a]);
  }
  for (std::size_t k = 0; k < u1.size(); ++k) {
    compare(st1[d + k], u1[k]);
    compare(st2[d + k], u2[k]);
  }
  if (start_scales_test::print_errors()) std::printf("vector start scales at ratio 1: starts %.2e\n", worst);
}

TEST_CASE("engine vector start scales: a constant component") {
  namespace le = laplace::engine;
  namespace lp = laplace::pdmat;
  constexpr int d = 3, n = 200;
  auto data = start_scales_test::make_sample(d, 1.0, true, false, n);
  for (int i = 0; i < n; ++i) data.y[static_cast<std::size_t>(i) * d + 1] = 0.1;

  std::vector<double> mean(d, 0.0), var(d, 0.0);
  for (int i = 0; i < n; ++i)
    for (int a = 0; a < d; ++a) mean[a] += data.y[static_cast<std::size_t>(i) * d + a] / n;
  for (int i = 0; i < n; ++i)
    for (int a = 0; a < d; ++a) {
      const double diff = data.y[static_cast<std::size_t>(i) * d + a] - mean[a];
      var[a] += diff * diff / n;
    }
  const double v = *std::max_element(var.begin(), var.end());

  const auto m1 = start_scales_test::make_model<mvg1_t, false>(mvg1_t(log_chol(d)), data.y, data.x);
  const auto m2 = start_scales_test::make_model<mvg2_t, false>(mvg2_t(log_chol(d)), data.y, data.x);
  const auto st1 = le::row_model_start_value<le::distrib_list<mvg1_t>>(m1);
  const auto st2 = le::row_model_start_value<le::distrib_list<mvg2_t>>(m2);

  CHECK(std::fabs(st1[d + lp::packed_index(1, 1)] - 0.5 * std::log(1e-6 * v)) <= 1e-12);
  for (double x : st2) CHECK(std::isfinite(x));
}
