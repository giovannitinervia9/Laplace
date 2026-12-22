// Inner fits of multivariate Gaussian models (mvgaussian1 and mvgaussian2 over log-Cholesky)
// on the Iris data and on a simulated 6-dimensional sample, checked against the closed-form
// MLEs, plus refusal checks for invalid model specifications.
#include "vector_fit_common.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using namespace vector_fit_test;

constexpr double bound_estimate = 1e-13;
constexpr double bound_value = 5e-14;

using iris_distribs = le::distrib_list<mvg1_t, mvg2_t>;

template <class D>
void check_grouped_gaussian_fit(const std::string& label, int distrib_index, const std::vector<double>& y,
                                const std::vector<int>& group, int G, int d) {
  constexpr bool is_precision = std::is_same_v<D, mvg2_t>;
  const int n = static_cast<int>(group.size());
  const int P = d + d * (d + 1) / 2;
  const int R = P;

  le::row_model_spec s;
  s.n_predictors = R;
  s.distrib = distrib_index;
  s.response_dimension = d;
  s.y = y;
  s.n_global = G * R;
  for (int r = 0; r < R; ++r) add_factor_design(s, r, group, G, G * r);
  s.param_value.resize(static_cast<std::size_t>(P));
  for (int j = 0; j < P; ++j) s.param_value[static_cast<std::size_t>(j)] = j;
  s.distrib_instance = le::make_row_distrib_instance(D(log_chol(d)));

  const le::row_model m = le::build_row_model(s, P, 8);
  double obj = 0.0;
  const std::vector<double> est = fit_from_data<iris_distribs>(m, obj);

  // Closed-form group means, covariances (divisor n_g), and log-Cholesky coordinates.
  const double log_2pi = std::log(2.0 * std::numbers::pi);
  std::vector<std::vector<double>> group_params(static_cast<std::size_t>(G),
                                                std::vector<double>(static_cast<std::size_t>(P), 0.0));
  double ref_obj = 0.0;
  for (int g = 0; g < G; ++g) {
    int ng = 0;
    std::vector<double> mean(static_cast<std::size_t>(d), 0.0);
    for (int i = 0; i < n; ++i) {
      if (group[static_cast<std::size_t>(i)] != g) continue;
      ++ng;
      for (int a = 0; a < d; ++a) mean[static_cast<std::size_t>(a)] += y[static_cast<std::size_t>(i) * d + a];
    }
    for (int a = 0; a < d; ++a) mean[static_cast<std::size_t>(a)] /= static_cast<double>(ng);

    std::vector<double> S(static_cast<std::size_t>(d) * d, 0.0);
    for (int i = 0; i < n; ++i) {
      if (group[static_cast<std::size_t>(i)] != g) continue;
      for (int a = 0; a < d; ++a) {
        const double ra = y[static_cast<std::size_t>(i) * d + a] - mean[static_cast<std::size_t>(a)];
        for (int b = 0; b < d; ++b) {
          const double rb = y[static_cast<std::size_t>(i) * d + b] - mean[static_cast<std::size_t>(b)];
          S[static_cast<std::size_t>(a) * d + b] += ra * rb;
        }
      }
    }
    for (double& v : S) v /= static_cast<double>(ng);

    const std::vector<double> L = cholesky(S, d);
    ref_obj += 0.5 * static_cast<double>(ng) * (static_cast<double>(d) * log_2pi + log_det_from_chol(L, d) + d);

    const std::vector<double> mat = is_precision ? spd_inverse(S, d) : S;
    const std::vector<double> theta = log_chol_coordinates(mat, d);
    for (int a = 0; a < d; ++a) group_params[static_cast<std::size_t>(g)][static_cast<std::size_t>(a)] = mean[static_cast<std::size_t>(a)];
    for (std::size_t k = 0; k < theta.size(); ++k)
      group_params[static_cast<std::size_t>(g)][static_cast<std::size_t>(d) + k] = theta[k];
  }

  std::vector<double> closed(static_cast<std::size_t>(G * R), 0.0);
  for (int r = 0; r < R; ++r) {
    closed[static_cast<std::size_t>(G * r)] = group_params[0][static_cast<std::size_t>(r)];
    for (int g = 1; g < G; ++g)
      closed[static_cast<std::size_t>(G * r + g)] =
          group_params[static_cast<std::size_t>(g)][static_cast<std::size_t>(r)] -
          group_params[0][static_cast<std::size_t>(r)];
  }

  double est_err = 0.0;
  for (std::size_t j = 0; j < closed.size(); ++j)
    est_err = std::max(est_err, std::abs(est[j] - closed[j]) / (1.0 + std::abs(closed[j])));
  const double val_err = std::abs(obj - ref_obj) / std::abs(ref_obj);

  MESSAGE(label, ": max relative estimate error ", est_err, ", objective ", obj, " against ", ref_obj,
          " (relative ", val_err, ")");
  CHECK(est_err <= bound_estimate);
  CHECK(val_err <= bound_value);
}

}  // namespace

TEST_CASE("engine vector: iris fit against closed form for mvgaussian1 and mvgaussian2") {
  const std::vector<double> y = read_iris();
  std::vector<int> species(150, 0);
  for (int i = 50; i < 100; ++i) species[static_cast<std::size_t>(i)] = 1;
  for (int i = 100; i < 150; ++i) species[static_cast<std::size_t>(i)] = 2;

  check_grouped_gaussian_fit<mvg1_t>("iris mvgaussian1", 0, y, species, 3, 4);
  check_grouped_gaussian_fit<mvg2_t>("iris mvgaussian2", 1, y, species, 3, 4);
}

TEST_CASE("engine vector: simulated d=6 Gaussian fit against closed form for mvgaussian1 and mvgaussian2") {
  constexpr int d = 6;
  constexpr int n = 200;
  engine_test::rng r(2026122201ULL);

  const double mean[d] = {0.4, -0.7, 1.2, -0.3, 0.8, -1.1};
  double A[d * d] = {};
  for (int i = 0; i < d; ++i) {
    A[i * d + i] = 0.6 + 0.1 * static_cast<double>(i);
    for (int j = 0; j < i; ++j) A[i * d + j] = ((i + j) % 2 == 0 ? 0.18 : -0.14) / static_cast<double>(1 + i - j);
  }

  std::vector<double> y(static_cast<std::size_t>(n) * d, 0.0);
  double z[d];
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < d; ++j) z[j] = r.norm();
    for (int a = 0; a < d; ++a) {
      double v = mean[a];
      for (int b = 0; b <= a; ++b) v += A[a * d + b] * z[b];
      y[static_cast<std::size_t>(i) * d + a] = v;
    }
  }
  const std::vector<int> one_group(n, 0);

  check_grouped_gaussian_fit<mvg1_t>("sim d=6 mvgaussian1", 0, y, one_group, 1, d);
  check_grouped_gaussian_fit<mvg2_t>("sim d=6 mvgaussian2", 1, y, one_group, 1, d);
}

TEST_CASE("engine vector: refusals on missing instance, bad y length, and dimension mismatch") {
  constexpr int d = 4;
  constexpr int P = d + d * (d + 1) / 2;
  constexpr int n = 20;

  auto base_spec = [&]() {
    le::row_model_spec s;
    s.n_predictors = P;
    s.distrib = 0;
    s.response_dimension = d;
    s.y.assign(static_cast<std::size_t>(n) * d, 0.1);
    s.n_global = P;
    const std::vector<double> one(n, 1.0);
    for (int r = 0; r < P; ++r) s.design.push_back(le::design_column(r, one, r));
    s.param_value.resize(P);
    for (int j = 0; j < P; ++j) s.param_value[static_cast<std::size_t>(j)] = j;
    return s;
  };

  // No distrib_instance.
  {
    const le::row_model m = le::build_row_model(base_spec(), P, 8);
    CHECK_THROWS_AS((le::row_model_objective<iris_distribs, lo::sparse_curvature_matrix>(m, {})),
                    std::invalid_argument);
  }

  // y with n * d + 1 numbers.
  {
    le::row_model_spec s = base_spec();
    s.y.push_back(0.0);
    s.distrib_instance = le::make_row_distrib_instance(mvg1_t(log_chol(d)));
    CHECK_THROWS_AS(le::build_row_model(s, P, 8), std::invalid_argument);
  }

  // response_dimension = 5 with a law of dimension 4 (refused at objective construction).
  {
    le::row_model_spec s = base_spec();
    s.response_dimension = 5;
    s.y.assign(static_cast<std::size_t>(n) * 5, 0.1);
    s.distrib_instance = le::make_row_distrib_instance(mvg1_t(log_chol(4)));
    const le::row_model m = le::build_row_model(s, P, 8);
    CHECK_THROWS_AS((le::row_model_objective<iris_distribs, lo::sparse_curvature_matrix>(m, {})),
                    std::invalid_argument);
  }
}
