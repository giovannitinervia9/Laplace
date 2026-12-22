// Tests of the vector-unit row kernels (detail/vector_unit_rows.hpp) on
// mvgaussian1, dirichlet, mvgaussian2, and mvstudent_t1:
//   - value against minus the weighted sum of logpdf computed on the host;
//   - gradient against central differences of value (step 1e-5, Richardson once);
//   - observed information against central differences of gradient (step 1e-5, Richardson once);
//   - expected information for mvgaussian1 against host sum of w_i J_i' I_i J_i;
//   - consistency of shared outputs across quantities and model validation refusals.
// Host code: kernels are launched only through the library's host functions.

#include <doctest/doctest.h>

#include "vector_unit_common.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
using namespace vector_unit_test;

constexpr double bound_fd = 2e-9;
constexpr double bound_exact = 1e-14;
constexpr double fd_step = 1e-5;

// Evaluates -sum_i w_i logpdf(y_i; theta_i) on the host directly from the spec.
template <class D>
double host_value(const le::row_model_spec& s, const D& law, const std::vector<double>& x) {
  const int n = static_cast<int>(s.y.size());
  const int R = s.n_predictors;
  const int P = static_cast<int>(s.param_value.size());
  const int d = law.dim();
  const int dx = law.param_size(0);
  std::vector<double> eta(R), theta(P), yi(d);
  std::vector<double> ws(static_cast<std::size_t>(law.state_size() + law.scratch_size()));

  double total = 0.0;
  for (int i = 0; i < n; ++i) {
    for (int r = 0; r < R; ++r) {
      eta[r] = (!s.offset.empty() && !s.offset[r].empty()) ? s.offset[r][i] : 0.0;
    }
    for (const auto& blk : s.design) {
      for (int j = 0; j < blk.width; ++j) {
        const int c = blk.coefficient[static_cast<std::size_t>(i) * blk.width + j];
        if (c >= 0) eta[blk.predictor] += blk.value[static_cast<std::size_t>(i) * blk.width + j] * x[c];
      }
    }
    for (int j = 0; j < P; ++j) {
      const int v = s.param_value[j];
      theta[j] = v < R ? eta[v] : s.nodes[v - R].link.inverse(eta[s.nodes[v - R].input[0]]);
    }
    yi[0] = s.y[i];
    for (int k = 1; k < d; ++k) yi[k] = s.data_column[s.distrib_data[k - 1]][i];
    const double wi = s.weight.empty() ? 1.0 : s.weight[i];
    const auto st = law.theta_state(theta.data() + dx, ws.data());
    total -= wi * law.logpdf(st, yi.data(), theta.data());
  }
  return total;
}

// Builds the dense host expected information sum_i w_i J_i' I(theta_i) J_i.
template <class D>
std::vector<double> host_expected_info(const le::row_model_spec& s, const D& law, const std::vector<double>& x) {
  const int n = static_cast<int>(s.y.size());
  const int R = s.n_predictors;
  const int P = static_cast<int>(s.param_value.size());
  const int N = static_cast<int>(x.size());
  std::vector<double> eta(R), theta(P), g1(P);
  std::vector<double> I_th(static_cast<std::size_t>(P) * P);
  std::vector<double> ws(static_cast<std::size_t>(ld::mv_unit_expected_info_scratch_size(law)));
  std::vector<double> J(static_cast<std::size_t>(P) * N);
  std::vector<double> H(static_cast<std::size_t>(N) * N, 0.0);

  for (int i = 0; i < n; ++i) {
    for (int r = 0; r < R; ++r) {
      eta[r] = (!s.offset.empty() && !s.offset[r].empty()) ? s.offset[r][i] : 0.0;
    }
    for (const auto& blk : s.design) {
      for (int j = 0; j < blk.width; ++j) {
        const int c = blk.coefficient[static_cast<std::size_t>(i) * blk.width + j];
        if (c >= 0) eta[blk.predictor] += blk.value[static_cast<std::size_t>(i) * blk.width + j] * x[c];
      }
    }
    for (int j = 0; j < P; ++j) {
      const int v = s.param_value[j];
      if (v < R) {
        theta[j] = eta[v];
        g1[j] = 1.0;
      } else {
        const auto& nd = s.nodes[v - R];
        const double u = eta[nd.input[0]];
        theta[j] = nd.link.inverse(u);
        g1[j] = nd.link.inverse_d1(u);
      }
    }
    ld::mv_unit_expected_info(law, theta.data(), I_th.data(), ws.data());
    std::fill(J.begin(), J.end(), 0.0);
    for (const auto& blk : s.design) {
      for (int j = 0; j < blk.width; ++j) {
        const int c = blk.coefficient[static_cast<std::size_t>(i) * blk.width + j];
        if (c < 0) continue;
        const double val = blk.value[static_cast<std::size_t>(i) * blk.width + j];
        for (int p = 0; p < P; ++p) {
          const int v = s.param_value[p];
          const int rp = v < R ? v : s.nodes[v - R].input[0];
          if (rp == blk.predictor) J[static_cast<std::size_t>(p) * N + c] += g1[p] * val;
        }
      }
    }
    const double wi = s.weight.empty() ? 1.0 : s.weight[i];
    for (int a = 0; a < N; ++a) {
      for (int b = 0; b < N; ++b) {
        double sum = 0.0;
        for (int p = 0; p < P; ++p) {
          const double jpa = J[static_cast<std::size_t>(p) * N + a];
          if (jpa == 0.0) continue;
          for (int q = 0; q < P; ++q) {
            sum += jpa * I_th[static_cast<std::size_t>(p) * P + q] * J[static_cast<std::size_t>(q) * N + b];
          }
        }
        H[static_cast<std::size_t>(a) * N + b] += wi * sum;
      }
    }
  }
  return H;
}

template <class D>
void check_model_rows(const vector_case<D>& c) {
  const int N = c.model.n_coordinates();
  const auto av = run_vector_rows<D, le::row_quantity::value>(c.model, c.law, c.x);
  const auto ag = run_vector_rows<D, le::row_quantity::gradient>(c.model, c.law, c.x);
  const auto ah = run_vector_rows<D, le::row_quantity::observed_information>(c.model, c.law, c.x);

  const double v_ref = host_value(c.spec, c.law, c.x);
  const double err_v = std::abs(av.value - v_ref) / std::max(1.0, std::abs(v_ref));
  const double err_vg = std::abs(ag.value - av.value) / std::max(1.0, std::abs(av.value));
  const double err_vh = std::abs(ah.value - av.value) / std::max(1.0, std::abs(av.value));
  const double err_gh = normwise_rel_error(ah.gradient, ag.gradient);
  print_error(c.name, "value", err_v);
  CHECK_MESSAGE(err_v <= bound_exact, c.name << " value error: " << err_v);
  CHECK_MESSAGE(err_vg <= bound_exact, c.name << " value(grad) error: " << err_vg);
  CHECK_MESSAGE(err_vh <= bound_exact, c.name << " value(obs) error: " << err_vh);
  CHECK_MESSAGE(err_gh <= bound_exact, c.name << " grad(obs) error: " << err_gh);

  // Gradient vs central differences of value with one Richardson extrapolation.
  std::vector<double> g_fd(N, 0.0);
  std::vector<double> xp = c.x, xm = c.x;
  for (int j = 0; j < N; ++j) {
    xp[j] = c.x[j] + fd_step;
    xm[j] = c.x[j] - fd_step;
    const double d1 = (run_vector_rows<D, le::row_quantity::value>(c.model, c.law, xp).value -
                       run_vector_rows<D, le::row_quantity::value>(c.model, c.law, xm).value) /
                      (2.0 * fd_step);
    xp[j] = c.x[j] + 0.5 * fd_step;
    xm[j] = c.x[j] - 0.5 * fd_step;
    const double d2 = (run_vector_rows<D, le::row_quantity::value>(c.model, c.law, xp).value -
                       run_vector_rows<D, le::row_quantity::value>(c.model, c.law, xm).value) /
                      fd_step;
    xp[j] = c.x[j];
    xm[j] = c.x[j];
    g_fd[j] = (4.0 * d2 - d1) / 3.0;
  }
  const double err_g = normwise_rel_error(ag.gradient, g_fd);
  print_error(c.name, "gradient_fd", err_g);
  CHECK_MESSAGE(err_g <= bound_fd, c.name << " gradient FD error: " << err_g);

  // Observed information vs central differences of gradient with one Richardson extrapolation.
  const std::vector<double> H_obs = expand_information(c.model, ah.information);
  std::vector<double> H_fd(static_cast<std::size_t>(N) * N, 0.0);
  for (int j = 0; j < N; ++j) {
    xp[j] = c.x[j] + fd_step;
    xm[j] = c.x[j] - fd_step;
    const auto gp1 = run_vector_rows<D, le::row_quantity::gradient>(c.model, c.law, xp).gradient;
    const auto gm1 = run_vector_rows<D, le::row_quantity::gradient>(c.model, c.law, xm).gradient;
    xp[j] = c.x[j] + 0.5 * fd_step;
    xm[j] = c.x[j] - 0.5 * fd_step;
    const auto gp2 = run_vector_rows<D, le::row_quantity::gradient>(c.model, c.law, xp).gradient;
    const auto gm2 = run_vector_rows<D, le::row_quantity::gradient>(c.model, c.law, xm).gradient;
    xp[j] = c.x[j];
    xm[j] = c.x[j];
    for (int i = 0; i < N; ++i) {
      const double d1 = (gp1[i] - gm1[i]) / (2.0 * fd_step);
      const double d2 = (gp2[i] - gm2[i]) / fd_step;
      H_fd[static_cast<std::size_t>(i) * N + j] = (4.0 * d2 - d1) / 3.0;
    }
  }
  const double err_h = normwise_rel_error(H_obs, H_fd);
  print_error(c.name, "observed_info_fd", err_h);
  CHECK_MESSAGE(err_h <= bound_fd, c.name << " observed info FD error: " << err_h);
}

template <class D>
void check_model_expected(const vector_case<D>& c) {
  const auto ae = run_vector_rows<D, le::row_quantity::expected_information>(c.model, c.law, c.x);
  const std::vector<double> H_exp = expand_information(c.model, ae.information);
  const std::vector<double> H_ref = host_expected_info(c.spec, c.law, c.x);
  const double err_e = normwise_rel_error(H_exp, H_ref);
  print_error(c.name, "expected_info", err_e);
  CHECK_MESSAGE(err_e <= bound_exact, c.name << " expected info error: " << err_e);
}

}  // namespace

TEST_CASE("vector_rows: mvgaussian1 value, gradient, observed and expected information") {
  const auto c = make_model_mvgaussian1();
  check_model_rows(c);
  check_model_expected(c);
}

TEST_CASE("vector_rows: dirichlet value, gradient, observed and expected information") {
  const auto c = make_model_dirichlet();
  check_model_rows(c);
  check_model_expected(c);
}

TEST_CASE("vector_rows: mvgaussian2 value, gradient and observed information") {
  const auto c = make_model_mvgaussian2();
  check_model_rows(c);
}

TEST_CASE("vector_rows: mvstudent_t1 value, gradient, observed and expected information") {
  const auto c = make_model_mvstudent_t1();
  check_model_rows(c);
  check_model_expected(c);
}

TEST_CASE("vector_rows: refusals") {
  const auto c_dir = make_model_dirichlet();
  CHECK_THROWS_AS(
      (run_vector_rows<dir_t, le::row_quantity::complete_data_information>(c_dir.model, c_dir.law, c_dir.x)),
      std::invalid_argument);

  const auto c_mvg = make_model_mvgaussian1();
  const int d = c_mvg.law.dim();
  const int P = static_cast<int>(c_mvg.spec.param_value.size());

  SUBCASE("wrong record size") {
    auto v = c_mvg.model.view;
    v.unit_record_size = d + 1;
    CHECK_THROWS_AS(le::detail_vector::check_vector_model("test", v, P, d), std::invalid_argument);
  }
  SUBCASE("P exceeds row_param_capacity") {
    CHECK_THROWS_AS(
        le::detail_vector::check_vector_model("test", c_mvg.model.view, le::row_param_capacity + 1, d),
        std::invalid_argument);
  }
  SUBCASE("has_response, has_contribution, smooth_node") {
    auto v1 = c_mvg.model.view;
    v1.has_response = true;
    CHECK_THROWS_AS(le::detail_vector::check_vector_model("test", v1, P, d), std::invalid_argument);

    auto v2 = c_mvg.model.view;
    v2.has_contribution = true;
    CHECK_THROWS_AS(le::detail_vector::check_vector_model("test", v2, P, d), std::invalid_argument);

    auto v3 = c_mvg.model.view;
    v3.smooth_node = 0;
    CHECK_THROWS_AS(le::detail_vector::check_vector_model("test", v3, P, d), std::invalid_argument);
  }
  SUBCASE("non-link node") {
    auto v = c_mvg.model.view;
    v.n_nodes = 1;
    v.nodes[0].kind = le::pointwise_node_kind::logistic_curve;
    v.nodes[0].input[0] = 0;
    v.param_value[0] = static_cast<signed char>(v.R);
    CHECK_THROWS_AS(le::detail_vector::check_vector_model("test", v, P, d), std::invalid_argument);
  }
}
