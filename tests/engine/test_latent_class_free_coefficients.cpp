// Latent-class outer passes above the stack's 8 directions (scratch route): g3 with the 11 global coordinates
// estimated on the Laplace criterion (12 outer directions) against central differences, and an order-4 outer pass
// with 9 scaled directions against the 2-direction pass.
#include "latent_class_wide.hpp"

#include <laplace/engine/marginal_criterion.hpp>

#include <cmath>
#include <numeric>

namespace {
using namespace latent_class_test;
namespace lo = laplace::optimizers;

lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("v", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}
}  // namespace

TEST_CASE("latent class free coefficients: g3 criterion gradient and Hessian with 12 outer directions") {
  const auto s = wide_spec("g3");
  const auto m = le::build_row_model(s, g3_mixture::n_params);
  const outer_reference r = read_outer_reference("g3", "ordinary");
  const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};
  std::vector<int> outer_coords(11);
  std::iota(outer_coords.begin(), outer_coords.end(), 0);  // the 11 global coordinates
  const int A = 12;

  std::vector<double> u0(static_cast<std::size_t>(A));
  u0[0] = std::log(0.4);
  for (int j = 0; j < 11; ++j) u0[static_cast<std::size_t>(1 + j)] = r.x[static_cast<std::size_t>(j)];

  le::laplace_marginal_criterion<latent_list<g3_mixture>> crit(m, pen, hyper, outer_coords, {}, r.x, tight());
  lo::optimizer_vector g("g", A);
  lo::dense_curvature_matrix H("H", A, A);
  const double v0 = crit.value_gradient_curvature(vec(u0), g, H);
  REQUIRE(std::isfinite(v0));

  constexpr double h = 1e-5;
  std::vector<double> g_got(static_cast<std::size_t>(A)), g_fd(static_cast<std::size_t>(A));
  std::vector<double> H_got(static_cast<std::size_t>(A) * A), H_fd(static_cast<std::size_t>(A) * A);
  for (int a = 0; a < A; ++a) {
    g_got[static_cast<std::size_t>(a)] = g(a);
    for (int b = 0; b < A; ++b) H_got[static_cast<std::size_t>(a) * A + b] = H(a, b);
  }

  for (int a = 0; a < A; ++a) {
    std::vector<double> up = u0, um = u0;
    up[static_cast<std::size_t>(a)] += h;
    um[static_cast<std::size_t>(a)] -= h;
    lo::optimizer_vector gp("gp", A), gm("gm", A);
    const double vp = crit.value_gradient(vec(up), gp);
    const double vm = crit.value_gradient(vec(um), gm);
    REQUIRE(std::isfinite(vp));
    REQUIRE(std::isfinite(vm));
    g_fd[static_cast<std::size_t>(a)] = (vp - vm) / (2.0 * h);
    for (int b = 0; b < A; ++b) H_fd[static_cast<std::size_t>(b) * A + a] = (gp(b) - gm(b)) / (2.0 * h);
  }

  const double eg = object_error(g_got, g_fd);
  const double eH = object_error(H_got, H_fd);
  MESSAGE("g3 free coefficients (12 dirs): g fd error " << eg << ", H fd error " << eH);
  CHECK(eg <= 1e-9);
  CHECK(eH <= 3e-9);
}

TEST_CASE("latent class free coefficients: order-4 outer pass with 9 directions against 2 directions") {
  const auto m = le::build_row_model(wide_spec("g3"), g3_mixture::n_params);
  const outer_reference r = read_outer_reference("g3", "ordinary");
  const int N = m.n_coordinates();
  std::vector<double> Hi(static_cast<std::size_t>(N) * N, 0.0);
  for (int row = 0; row < N; ++row)
    for (int col = 0; col < N; ++col)
      Hi[static_cast<std::size_t>(row) * N + col] = (row == col ? r.d[row] : 0.0) + r.w[row] * r.w[col];

  const std::vector<std::vector<double>> base = {r.v0, r.v1};
  const std::vector<double> out2 = outer4_test::run_outer_order4<latent_list<g3_mixture>>(m, r.x, Hi, base);
  const le::outer_pass_layout lo2{N, 2, m.view.information_size};

  const double scales[9] = {1.0, -0.5, 2.0, -1.25, 0.75, -0.25, 1.5, -2.0, 0.5};
  std::vector<std::vector<double>> dirs9(9, std::vector<double>(static_cast<std::size_t>(N)));
  for (int a = 0; a < 9; ++a)
    for (int s = 0; s < N; ++s)
      dirs9[static_cast<std::size_t>(a)][static_cast<std::size_t>(s)] =
          scales[a] * base[static_cast<std::size_t>(a % 2)][static_cast<std::size_t>(s)];

  const std::vector<double> out9 = outer4_test::run_outer_order4<latent_list<g3_mixture>>(m, r.x, Hi, dirs9);
  const le::outer_pass_layout lo9{N, 9, m.view.information_size};

  const std::vector<double> tau2(out2.begin(), out2.begin() + N);
  const std::vector<double> tau9(out9.begin(), out9.begin() + N);
  CHECK(object_error(tau9, tau2) <= 1e-13);

  const int info = m.view.information_size;
  for (int a = 0; a < 9; ++a) {
    const int ba = a % 2;
    std::vector<double> got(static_cast<std::size_t>(info)), ref(static_cast<std::size_t>(info));
    for (int q = 0; q < info; ++q) {
      got[static_cast<std::size_t>(q)] = out9[static_cast<std::size_t>(lo9.third_direction(a) + q)];
      ref[static_cast<std::size_t>(q)] = scales[a] * out2[static_cast<std::size_t>(lo2.third_direction(ba) + q)];
    }
    CHECK(object_error(got, ref) <= 1e-13);
  }

  for (int a = 0; a < 9; ++a)
    for (int b = a; b < 9; ++b) {
      const int ab9 = le::packed_pair(a, b, 9);
      const int ba = a % 2, bb = b % 2;
      const int ab2 = ba <= bb ? le::packed_pair(ba, bb, 2) : le::packed_pair(bb, ba, 2);
      const double got = out9[static_cast<std::size_t>(lo9.fourth_pair(ab9))];
      const double ref = scales[a] * scales[b] * out2[static_cast<std::size_t>(lo2.fourth_pair(ab2))];
      CHECK(std::abs(got - ref) <= 1e-13 * std::max(1.0, std::abs(ref)));
    }
}
