// The declaration of a kink of finite slope (include/laplace/penalty/core.hpp:
// penalty_kink_slope_kind, penalty_kink_slope, the members kink_slope(theta, j)):
//  - the descriptor kink_slope_kind of every penalty of the catalogue, and its
//    consistency with kinks (none exactly when kinks is none), by static_assert;
//  - inside a Kokkos kernel (a named function with external linkage), for each
//    penalty with kinks of finite slope: the declared location and rate against
//    the expected ones, and against the penalty's own value along the kink's
//    coordinate s_j (beta_j, or row j of D beta through a difference map), on 7
//    points s_j = c_j + i h, i = -3..3: the one-sided first derivatives at c_j
//    (second-order one-sided differences) differ by 2 * rate, and the remainder
//    pen - rate |s_j - c_j| has matching one-sided second derivatives. The two
//    one-sided formulas share their h^2 term, so their difference is O(h^3) for
//    a smooth remainder and exact (up to rounding) for a polynomial one;
//  - coordinates of a product without a kink: rate 0 and no jump;
//  - indices out of range: rate 0;
//  - penalty_evaluator (engine/penalty_term.hpp): kink_slope_kind() and
//    kink_slope(j) at the current theta, and the refusal of an infinite slope.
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

namespace kink_slope_test {

namespace ld = laplace::distrib;
namespace lpen = laplace::penalty;
using log_chol = laplace::pdmat::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
using iso = laplace::pdmat::scaled_identity_pdmat;
template <class D>
using uam = ld::univariate_as_multivariate<D>;
template <class... M>
using product = ld::independent_product_distrib<M...>;
template <class... M>
using product_pen = lpen::distrib_penalty<product<M...>>;
using kind = lpen::penalty_kink_slope_kind;

using lasso1_pen = product_pen<uam<ld::laplace1_distrib>>;
using lasso2_pen = product_pen<uam<ld::laplace2_distrib>>;
using enet_pen = product_pen<uam<ld::enet_distrib>>;
using powerexp_pen = product_pen<uam<ld::powerexp_distrib>>;
using student1_pen = product_pen<uam<ld::student_t1_distrib>>;
using student2_pen = product_pen<uam<ld::student_t2_distrib>>;
using huber_pen = product_pen<uam<ld::pseudohuber_distrib>>;
using ridge1_pen = product_pen<uam<ld::gaussian1_distrib>>;
using ridge2_pen = product_pen<uam<ld::gaussian2_distrib>>;
using mixed_pen = product_pen<uam<ld::enet_distrib>, ld::mvgaussian2_distrib<log_chol>, uam<ld::pseudohuber_distrib>>;
using lasso_cusp_pen = product_pen<uam<ld::laplace1_distrib>, uam<ld::powerexp_distrib>>;
using mvg1_pen = lpen::distrib_penalty<ld::mvgaussian1_distrib<log_chol>>;
using mvg2_pen = lpen::distrib_penalty<ld::mvgaussian2_distrib<log_chol>>;
using mvpe1_pen = lpen::distrib_penalty<ld::mvpowerexp1_distrib<iso>>;
using mvpe2_pen = lpen::distrib_penalty<ld::mvpowerexp2_distrib<iso>>;
using diag_lasso = lpen::linear_map_penalty<lasso2_pen, lpen::diagonal_map>;
using fused_lasso = lpen::linear_map_penalty<lasso1_pen, lpen::difference_map<1>>;
using fused2_enet = lpen::linear_map_penalty<enet_pen, lpen::difference_map<2>>;
using fused_cusp = lpen::linear_map_penalty<powerexp_pen, lpen::difference_map<1>>;
using diag_ridge = lpen::linear_map_penalty<ridge1_pen, lpen::diagonal_map>;
using diag_mcp = lpen::linear_map_penalty<lpen::mcp_penalty, lpen::diagonal_map>;
using fused_scad = lpen::linear_map_penalty<lpen::scad_penalty, lpen::difference_map<1>>;

template <class P>
constexpr bool consistent = (P::kinks == lpen::penalty_kink_geometry::none) == (P::kink_slope_kind == kind::none);

static_assert(lasso1_pen::kink_slope_kind == kind::finite && lasso2_pen::kink_slope_kind == kind::finite &&
              enet_pen::kink_slope_kind == kind::finite && mixed_pen::kink_slope_kind == kind::finite);
static_assert(lpen::scad_penalty::kink_slope_kind == kind::finite && lpen::mcp_penalty::kink_slope_kind == kind::finite);
static_assert(diag_lasso::kink_slope_kind == kind::finite && fused_lasso::kink_slope_kind == kind::finite &&
              fused2_enet::kink_slope_kind == kind::finite && diag_mcp::kink_slope_kind == kind::finite &&
              fused_scad::kink_slope_kind == kind::finite);
static_assert(powerexp_pen::kink_slope_kind == kind::infinite && lasso_cusp_pen::kink_slope_kind == kind::infinite &&
              mvpe1_pen::kink_slope_kind == kind::infinite && mvpe2_pen::kink_slope_kind == kind::infinite &&
              fused_cusp::kink_slope_kind == kind::infinite);
static_assert(student1_pen::kink_slope_kind == kind::none && student2_pen::kink_slope_kind == kind::none &&
              huber_pen::kink_slope_kind == kind::none && ridge1_pen::kink_slope_kind == kind::none &&
              ridge2_pen::kink_slope_kind == kind::none && mvg1_pen::kink_slope_kind == kind::none &&
              mvg2_pen::kink_slope_kind == kind::none && diag_ridge::kink_slope_kind == kind::none);
static_assert(consistent<lasso1_pen> && consistent<lasso2_pen> && consistent<enet_pen> && consistent<powerexp_pen> &&
              consistent<student1_pen> && consistent<student2_pen> && consistent<huber_pen> &&
              consistent<ridge1_pen> && consistent<ridge2_pen> && consistent<mixed_pen> &&
              consistent<lasso_cusp_pen> && consistent<mvg1_pen> && consistent<mvg2_pen> && consistent<mvpe1_pen> &&
              consistent<mvpe2_pen> && consistent<diag_lasso> && consistent<fused_lasso> &&
              consistent<fused2_enet> && consistent<fused_cusp> && consistent<diag_ridge> &&
              consistent<diag_mcp> && consistent<fused_scad> && consistent<lpen::scad_penalty> &&
              consistent<lpen::mcp_penalty>);

constexpr int n_points = 7;  // s_j = c_j + i h, i = -3..3
constexpr double step = 1e-2;

template <class T>
Kokkos::View<T*> upload(const std::vector<T>& h, const char* name) {
  Kokkos::View<T*> d(name, h.size());
  Kokkos::deep_copy(d, Kokkos::View<const T*, Kokkos::HostSpace>(h.data(), h.size()));
  return d;
}

// What a kernel returns per kink k: location, rate and the 7 values.
struct kink_rows {
  std::vector<double> location, rate, f;
};

// For each kink k: a_k (the coordinate s_k = a_k . beta) and v_k (a direction
// with a_k . v_k = 1 that moves no other kink coordinate), rows of nk x p.
template <class P>
kink_rows run_kinks(const P& pen, const std::vector<double>& theta, const std::vector<double>& base,
                    const std::vector<double>& a, const std::vector<double>& v, int nk) {
  const int p = pen.dim();
  const int ws = pen.state_size() + pen.scratch_size();
  const auto th = upload(theta, "theta");
  const auto b = upload(base, "base");
  const auto da = upload(a, "a");
  const auto dv = upload(v, "v");
  Kokkos::View<double**, Kokkos::LayoutRight> work("work", nk, ws + p + 1);
  Kokkos::View<double**, Kokkos::LayoutRight> out("out", nk, 2 + n_points);
  Kokkos::parallel_for(
      "kink_slope_eval", Kokkos::RangePolicy<>(0, nk), KOKKOS_LAMBDA(int k) {
        double* w = &work(k, 0);
        double* beta = w + ws;
        const auto st = pen.theta_state(th.data(), w);
        double* scratch = w + pen.state_size();
        const lpen::penalty_kink_slope ks = pen.kink_slope(th.data(), k);
        double s0 = 0.0;
        for (int i = 0; i < p; ++i) s0 += da(k * p + i) * b(i);
        for (int i = 0; i < n_points; ++i) {
          const double t = ks.location - s0 + (i - 3) * step;
          for (int r = 0; r < p; ++r) beta[r] = b(r) + t * dv(k * p + r);
          out(k, 2 + i) = pen.value(st, beta, scratch);
        }
        out(k, 0) = ks.location;
        out(k, 1) = ks.rate;
      });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  kink_rows r;
  for (int k = 0; k < nk; ++k) {
    r.location.push_back(h(k, 0));
    r.rate.push_back(h(k, 1));
    for (int i = 0; i < n_points; ++i) r.f.push_back(h(k, 2 + i));
  }
  return r;
}

// e_j as a and v for per-coordinate kinks
void unit_directions(int p, std::vector<double>& a, std::vector<double>& v) {
  a.assign(p * p, 0.0);
  for (int j = 0; j < p; ++j) a[j * p + j] = 1.0;
  v = a;
}

// The checks on the host; worst errors, relative to max(1, |pen(c)|), returned in err[0..1].
void check_rows(const kink_rows& r, const std::vector<double>& loc, const std::vector<double>& rate,
                const std::string& label, double* err) {
  const double h = step;
  err[0] = err[1] = 0.0;
  for (std::size_t k = 0; k < loc.size(); ++k) {
    INFO(label << ", kink " << k);
    CHECK(r.location[k] == doctest::Approx(loc[k]).epsilon(1e-15).scale(1.0));
    CHECK(r.rate[k] == doctest::Approx(rate[k]).epsilon(1e-15));
    const double* f = &r.f[k * n_points + 3];  // f[i], i = -3..3
    const double scale = std::fmax(1.0, std::fabs(f[0]));
    const double d1p = (-3.0 * f[0] + 4.0 * f[1] - f[2]) / (2.0 * h);
    const double d1m = (3.0 * f[0] - 4.0 * f[-1] + f[-2]) / (2.0 * h);
    const double jump = std::fabs(d1p - d1m - 2.0 * rate[k]) / scale;
    double g[7];
    for (int i = -3; i <= 3; ++i) g[i + 3] = f[i] - rate[k] * std::fabs(i * h);
    const double* q = g + 3;
    const double d2p = (2.0 * q[0] - 5.0 * q[1] + 4.0 * q[2] - q[3]) / (h * h);
    const double d2m = (2.0 * q[0] - 5.0 * q[-1] + 4.0 * q[-2] - q[-3]) / (h * h);
    const double second = std::fabs(d2p - d2m) / scale;
    err[0] = std::fmax(err[0], jump);
    err[1] = std::fmax(err[1], second);
  }
  MESSAGE(label << ": jump of the first derivative against 2 rate " << err[0]
                << ", one-sided second derivatives of the remainder " << err[1]);
}

// Bounds: twice the worst measured on gcc, the h^3 term of the one-sided formulas on a smooth remainder (pseudohuber
// in the mixed product), rounding below 1e-9 on the polynomial remainders.
constexpr double jump_bound = 2.5e-7;
constexpr double second_bound = 3e-5;

TEST_CASE("penalty kink slope: products of univariate laws (laplace1, laplace2, enet, mixed)") {
  std::vector<double> a, v, err(2);
  {
    const std::vector<int> sets = {0, 1, 1, 0};
    const std::vector<double> theta = {0.7, 1.9}, mu0 = {0.3, -0.5, 1.1, 0.0}, base = {0.9, -1.2, 0.4, 2.0};
    const auto dsets = upload(sets, "sets");
    const auto dmu0 = upload(mu0, "mu0");
    const lasso1_pen pen(product<uam<ld::laplace1_distrib>>({{}, 4, 2, dsets.data()}), dmu0.data());
    unit_directions(4, a, v);
    std::vector<double> rate(4);
    for (int j = 0; j < 4; ++j) rate[j] = 1.0 / theta[sets[j]];
    check_rows(run_kinks(pen, theta, base, a, v, 4), mu0, rate, "laplace1, two sets, mu0", err.data());
    CHECK(err[0] <= jump_bound);
    CHECK(err[1] <= second_bound);
  }
  {
    const std::vector<double> theta = {0.8, 1.5, 2.2}, base = {0.5, -0.7, 1.3};
    const lasso2_pen pen(product<uam<ld::laplace2_distrib>>({{}, 3, 3, nullptr}));
    unit_directions(3, a, v);
    check_rows(run_kinks(pen, theta, base, a, v, 3), {0.0, 0.0, 0.0}, theta, "laplace2, a set per copy", err.data());
    CHECK(err[0] <= jump_bound);
    CHECK(err[1] <= second_bound);
  }
  {
    // theta = (lambda, alpha, 3 for copy 0 of Q, 3 for copy 1, sigma, nu); coordinates 0, 1
    // enet (rate lambda alpha), 2..5 two Gaussian copies, 6 pseudohuber (no kink)
    const std::vector<double> theta = {1.3, 0.4, 0.3, -0.2, 0.4, -0.1, 0.2, 0.1, 0.9, 1.6};
    const std::vector<double> mu0 = {0.2, 0.3, -0.6, 0.1, 0.3, 0.4, -0.3};
    const std::vector<double> base = {0.7, -1.1, 0.4, 0.9, -0.2, 1.2, 0.5};
    const auto dmu0 = upload(mu0, "mu0");
    const ld::mvgaussian2_distrib<log_chol> g{log_chol(2)};
    const mixed_pen pen(product<uam<ld::enet_distrib>, ld::mvgaussian2_distrib<log_chol>, uam<ld::pseudohuber_distrib>>(
                            {{}, 2, 1, nullptr}, {g, 2, 2, nullptr}, {{}, 1, 1, nullptr}),
                        dmu0.data());
    unit_directions(7, a, v);
    const double r = 1.3 * 0.4;
    check_rows(run_kinks(pen, theta, base, a, v, 7), {0.2, 0.3, 0, 0, 0, 0, 0}, {r, r, 0, 0, 0, 0, 0},
               "enet x mvgaussian2 x pseudohuber", err.data());
    CHECK(err[0] <= jump_bound);
    CHECK(err[1] <= second_bound);
  }
}

TEST_CASE("penalty kink slope: SCAD and MCP") {
  std::vector<double> a, v, err(2);
  unit_directions(3, a, v);
  const std::vector<double> base = {0.6, -2.5, 0.05};
  {
    const std::vector<double> theta = {1.2, 3.7};
    check_rows(run_kinks(lpen::scad_penalty{3}, theta, base, a, v, 3), {0, 0, 0}, {1.2, 1.2, 1.2}, "scad",
               err.data());
    CHECK(err[0] <= jump_bound);
    CHECK(err[1] <= second_bound);
  }
  {
    const std::vector<double> theta = {0.9, 2.5};
    check_rows(run_kinks(lpen::mcp_penalty{3}, theta, base, a, v, 3), {0, 0, 0}, {0.9, 0.9, 0.9}, "mcp", err.data());
    CHECK(err[0] <= jump_bound);
    CHECK(err[1] <= second_bound);
  }
  const lpen::scad_penalty s{3};
  const double theta[2] = {1.2, 3.7};
  CHECK(s.kink_slope(theta, 3).rate == 0.0);
  CHECK(s.kink_slope(theta, -1).rate == 0.0);
}

TEST_CASE("penalty kink slope: linear maps (diagonal and first differences)") {
  std::vector<double> a, v, err(2);
  {
    // laplace2 with a rate per coordinate through W = diag(w), mu0 on u = W beta
    const std::vector<double> theta = {1.1, 0.7, 1.6}, mu0 = {0.4, -0.6, 0.2}, wts = {0.5, 2.0, 1.3};
    const std::vector<double> base = {0.3, 0.8, -1.0};
    const auto dmu0 = upload(mu0, "mu0");
    const auto dw = upload(wts, "w");
    lpen::diagonal_map map(wts.data(), 3);
    map.weights = dw.data();
    const diag_lasso pen(lasso2_pen(product<uam<ld::laplace2_distrib>>({{}, 3, 3, nullptr}), dmu0.data()), map);
    unit_directions(3, a, v);
    std::vector<double> loc(3), rate(3);
    for (int j = 0; j < 3; ++j) {
      loc[j] = mu0[j] / wts[j];
      rate[j] = wts[j] * theta[j];
    }
    check_rows(run_kinks(pen, theta, base, a, v, 3), loc, rate, "diagonal map over laplace2", err.data());
    CHECK(err[0] <= jump_bound);
    CHECK(err[1] <= second_bound);
  }
  {
    const std::vector<double> theta = {1.0, 3.0}, wts = {0.8, 1.7}, base = {0.2, -0.4};
    const auto dw = upload(wts, "w");
    lpen::diagonal_map map(wts.data(), 2);
    map.weights = dw.data();
    const diag_mcp pen(lpen::mcp_penalty{2}, map);
    unit_directions(2, a, v);
    check_rows(run_kinks(pen, theta, base, a, v, 2), {0, 0}, {0.8, 1.7}, "diagonal map over mcp", err.data());
    CHECK(err[0] <= jump_bound);
    CHECK(err[1] <= second_bound);
  }
  {
    // fused lasso, p = 5: the kinks sit on the rows u_k = beta_{k+1} - beta_k, at mu0_k;
    // a_k = e_{k+1} - e_k, v_k = sum_{i > k} e_i moves u_k alone
    const int p = 5, m = 4;
    const std::vector<double> theta = {0.6}, mu0 = {0.2, -0.1, 0.0, 0.3}, base = {0.1, 0.5, -0.3, 0.4, 0.9};
    const auto dmu0 = upload(mu0, "mu0");
    const fused_lasso pen(lasso1_pen(product<uam<ld::laplace1_distrib>>({{}, m, 1, nullptr}), dmu0.data()),
                          lpen::difference_map<1>(p));
    a.assign(m * p, 0.0);
    v.assign(m * p, 0.0);
    for (int k = 0; k < m; ++k) {
      a[k * p + k] = -1.0;
      a[k * p + k + 1] = 1.0;
      for (int i = k + 1; i < p; ++i) v[k * p + i] = 1.0;
    }
    const double r = 1.0 / 0.6;
    check_rows(run_kinks(pen, theta, base, a, v, m), mu0, {r, r, r, r}, "first differences over laplace1",
               err.data());
    CHECK(err[0] <= jump_bound);
    CHECK(err[1] <= second_bound);
    const double th[1] = {0.6};
    const fused_lasso host_pen(lasso1_pen(product<uam<ld::laplace1_distrib>>({{}, m, 1, nullptr})),
                               lpen::difference_map<1>(p));
    CHECK(host_pen.kink_slope(th, m).rate == 0.0);  // rows 0..m-1 only
  }
}

TEST_CASE("penalty kink slope: penalty_evaluator") {
  namespace le = laplace::engine;
  const std::vector<int> sets = {0, 1, 1};
  const std::vector<double> mu0 = {0.3, -0.5, 1.1}, theta = {0.7, 1.9};
  const lasso1_pen lasso(product<uam<ld::laplace1_distrib>>({{}, 3, 2, sets.data()}), mu0.data());
  le::penalty_evaluator_of<lasso1_pen> e(lasso);
  e.set_theta(theta.data());
  CHECK(e.kink_slope_kind() == kind::finite);
  for (int j = 0; j < 3; ++j) {
    const auto k = e.kink_slope(j);
    const auto r = lasso.kink_slope(theta.data(), j);
    CHECK(k.location == r.location);
    CHECK(k.rate == r.rate);
    CHECK(k.rate == doctest::Approx(1.0 / theta[sets[j]]).epsilon(1e-15));
  }
  CHECK(e.kink_slope(3).rate == 0.0);

  le::penalty_evaluator_of<lpen::scad_penalty> s(lpen::scad_penalty{2});
  const double ts[2] = {1.2, 3.7};
  s.set_theta(ts);
  CHECK(s.kink_slope(1).rate == 1.2);

  le::penalty_evaluator_of<student1_pen> t(student1_pen(product<uam<ld::student_t1_distrib>>({{}, 2, 1, nullptr})));
  const double tt[2] = {1.0, 4.0};
  t.set_theta(tt);
  CHECK(t.kink_slope_kind() == kind::none);
  CHECK(t.kink_slope(0).rate == 0.0);

  le::penalty_evaluator_of<powerexp_pen> pe(powerexp_pen(product<uam<ld::powerexp_distrib>>({{}, 2, 1, nullptr})));
  const double tp[2] = {1.0, 0.5};
  pe.set_theta(tp);
  CHECK(pe.kink_slope_kind() == kind::infinite);
  CHECK_THROWS_AS(pe.kink_slope(0), std::invalid_argument);
}

// D beta and D' g through the evaluator against the dense D of each penalty (host pointers only: the
// evaluator's map members run on the host)
template <class P>
void check_kink_map(const P& pen, int dim, int rows, const std::vector<double>& D, const char* what) {
  INFO(what);
  laplace::engine::penalty_evaluator_of<P> e(pen);
  REQUIRE(e.kink_map_rows() == rows);
  const std::vector<double> beta = {0.7, -1.3, 0.25, 2.0, -0.4};
  const std::vector<double> g = {1.5, -0.2, 0.9, -1.1, 0.3};
  std::vector<double> s(rows + 1, 0.0), t(dim + 1, 0.0);
  e.kink_map_apply(beta.data(), s.data());
  e.kink_map_apply_transpose(g.data(), t.data());
  for (int i = 0; i < rows; ++i) {
    double r = 0.0;
    for (int j = 0; j < dim; ++j) r += D[i * dim + j] * beta[j];
    CHECK(s[i] == doctest::Approx(r).epsilon(1e-15));
  }
  for (int j = 0; j < dim; ++j) {
    double r = 0.0;
    for (int i = 0; i < rows; ++i) r += D[i * dim + j] * g[i];
    CHECK(t[j] == doctest::Approx(r).epsilon(1e-15));
  }
}

TEST_CASE("penalty kink slope: the kink map of penalty_evaluator over the catalogue") {
  auto identity = [](int p) {
    std::vector<double> D(p * p, 0.0);
    for (int i = 0; i < p; ++i) D[i * p + i] = 1.0;
    return D;
  };
  check_kink_map(lasso1_pen(product<uam<ld::laplace1_distrib>>({{}, 3, 1, nullptr})), 3, 3, identity(3), "laplace1");
  check_kink_map(lasso2_pen(product<uam<ld::laplace2_distrib>>({{}, 4, 1, nullptr})), 4, 4, identity(4), "laplace2");
  check_kink_map(enet_pen(product<uam<ld::enet_distrib>>({{}, 2, 1, nullptr})), 2, 2, identity(2), "enet");
  check_kink_map(lpen::scad_penalty{3}, 3, 3, identity(3), "scad");
  check_kink_map(lpen::mcp_penalty{2}, 2, 2, identity(2), "mcp");
  check_kink_map(powerexp_pen(product<uam<ld::powerexp_distrib>>({{}, 2, 1, nullptr})), 2, 2, identity(2),
                 "powerexp (infinite slope, per coordinate)");
  // a diagonal map keeps the kinks per coordinate: the kink map is the identity, not W
  const std::vector<double> wts = {0.5, 2.0, 1.3};
  lpen::diagonal_map dmap(wts.data(), 3);
  check_kink_map(diag_lasso(lasso2_pen(product<uam<ld::laplace2_distrib>>({{}, 3, 1, nullptr})), dmap), 3, 3,
                 identity(3), "diagonal map over laplace2");
  // first and second differences: D is (p - K) x p
  {
    const int p = 5;
    std::vector<double> D1(4 * p, 0.0), D2(3 * p, 0.0);
    for (int k = 0; k < 4; ++k) D1[k * p + k] = -1.0, D1[k * p + k + 1] = 1.0;
    for (int k = 0; k < 3; ++k) D2[k * p + k] = 1.0, D2[k * p + k + 1] = -2.0, D2[k * p + k + 2] = 1.0;
    check_kink_map(fused_lasso(lasso1_pen(product<uam<ld::laplace1_distrib>>({{}, 4, 1, nullptr})),
                               lpen::difference_map<1>(p)),
                   p, 4, D1, "first differences over laplace1");
    check_kink_map(fused2_enet(enet_pen(product<uam<ld::enet_distrib>>({{}, 3, 1, nullptr})), lpen::difference_map<2>(p)),
                   p, 3, D2, "second differences over enet");
  }
  // no kinks: no rows
  check_kink_map(ridge1_pen(product<uam<ld::gaussian1_distrib>>({{}, 3, 1, nullptr})), 3, 0, {}, "gaussian1");
  // radial kinks have no linear map
  static_assert(mvpe1_pen::kinks == lpen::penalty_kink_geometry::radial);
  laplace::engine::penalty_evaluator_of<mvpe1_pen> r(mvpe1_pen(ld::mvpowerexp1_distrib<iso>(iso(3))));
  double b[3] = {0.1, 0.2, 0.3}, o[3];
  CHECK_THROWS_AS((void)r.kink_map_rows(), std::invalid_argument);
  CHECK_THROWS_AS(r.kink_map_apply(b, o), std::invalid_argument);
  CHECK_THROWS_AS(r.kink_map_apply_transpose(b, o), std::invalid_argument);
}

// the gradient of the smooth remainder r = pen - sum_j rate_j |s_j - c_j| through kink_remainder_derivative
// against central differences of r, at points on and off the kinks (r is smooth across them)
template <class P>
void check_remainder(const P& pen, const std::vector<double>& theta, const std::vector<double>& beta,
                     const std::vector<double>& closed, const char* what) {
  INFO(what);
  laplace::engine::penalty_evaluator_of<P> e(pen);
  e.set_theta(theta.data());
  const int d = e.dim(), rows = e.kink_map_rows();
  auto r = [&](std::vector<double> b) {
    std::vector<double> sv(rows);
    e.kink_map_apply(b.data(), sv.data());
    double v = e.value(b.data());
    for (int j = 0; j < rows; ++j) {
      const auto k = e.kink_slope(j);
      v -= k.rate * std::abs(sv[j] - k.location);
    }
    return v;
  };
  std::vector<double> g(d);
  REQUIRE(e.kink_remainder_derivative(1, 0, nullptr, beta.data(), g.data()));
  const double h = 1e-6;
  for (int j = 0; j < d; ++j) {
    auto up = beta, dn = beta;
    up[j] += h, dn[j] -= h;
    const double fd = (r(up) - r(dn)) / (2 * h);
    INFO("coordinate ", j, " remainder gradient ", g[j], " differences ", fd);
    CHECK(std::abs(g[j] - fd) <= 1e-7 * std::max(1.0, std::abs(fd)));
    // the closed form of the remainder's gradient
    INFO("closed form ", closed[j]);
    CHECK(std::abs(g[j] - closed[j]) <= 1e-14 * std::max(1.0, std::abs(closed[j])));
  }
}

TEST_CASE("penalty kink slope: the smooth remainder's gradient through penalty_evaluator") {
  // laplace1 with locations, one coordinate at its kink
  const std::vector<double> mu0 = {0.3, -0.5, 1.1};
  check_remainder(lasso1_pen(product<uam<ld::laplace1_distrib>>({{}, 3, 1, nullptr}), mu0.data()), {0.7},
                  {0.3, 0.2, 0.4}, {0.0, 0.0, 0.0}, "laplace1 with a location");
  check_remainder(enet_pen(product<uam<ld::enet_distrib>>({{}, 2, 1, nullptr})), {3.0, 0.6}, {0.0, -0.8},
                  {0.0, 3.0 * 0.4 * -0.8}, "enet, one coordinate at 0 (remainder lambda (1 - alpha) beta^2 / 2)");
  check_remainder(lpen::scad_penalty{2}, {1.2}, {0.0, 0.5}, {0.0, 0.0}, "scad, inside the first branch");
  // a diagonal map with a location and unequal weights: kinks at mu0_j / w_j, the second one hit
  static const std::vector<double> wts = {0.5, 2.0, 1.3}, m3 = {0.4, -0.1, 0.05};
  check_remainder(diag_lasso(lasso2_pen(product<uam<ld::laplace2_distrib>>({{}, 3, 1, nullptr}), m3.data()),
                             lpen::diagonal_map(wts.data(), 3)),
                  {25.0}, {0.3, -0.1 / 2.0, 0.6}, {0.0, 0.0, 0.0}, "diagonal map over laplace2");
  // first differences with a location, the second difference at its kink
  static const std::vector<double> m4 = {-0.8, 0.1, 0.0};
  check_remainder(fused_lasso(lasso1_pen(product<uam<ld::laplace1_distrib>>({{}, 3, 1, nullptr}), m4.data()),
                              lpen::difference_map<1>(4)),
                  {0.5}, {0.2, -0.3, -0.2, 0.7}, {0.0, 0.0, 0.0, 0.0}, "first differences over laplace1");
  // second differences over enet with a location: the remainder is c |D beta - mu0|^2 / 2, c = lambda (1 - alpha),
  // its gradient D' c (D beta - mu0) by the chain rule; the second difference at its kink
  {
    static const std::vector<double> m5 = {0.1, 0.0, -0.3};
    const std::vector<double> b5 = {0.3, -0.1, -0.3, -0.5, 0.4};  // D b5 = {0.2, 0, 1.1}: row 1 at its kink
    const double c = 2.0 * (1.0 - 0.7);
    std::vector<double> r(3), closed(5, 0.0);
    for (int k = 0; k < 3; ++k) r[k] = c * (b5[k] - 2.0 * b5[k + 1] + b5[k + 2] - m5[k]);
    for (int k = 0; k < 3; ++k) closed[k] += r[k], closed[k + 1] -= 2.0 * r[k], closed[k + 2] += r[k];
    check_remainder(fused2_enet(enet_pen(product<uam<ld::enet_distrib>>({{}, 3, 1, nullptr}), m5.data()),
                                lpen::difference_map<2>(5)),
                    {2.0, 0.7}, b5, closed, "second differences over enet with a location");
  }
  // a kink of infinite slope has no smooth remainder
  laplace::engine::penalty_evaluator_of<powerexp_pen> pe(powerexp_pen(product<uam<ld::powerexp_distrib>>({{}, 2, 1, nullptr})));
  const double tp[2] = {1.0, 0.5}, b[2] = {0.1, 0.2};
  double o[2];
  pe.set_theta(tp);
  CHECK_THROWS_AS(pe.kink_remainder_derivative(1, 0, nullptr, b, o), std::invalid_argument);
}

}  // namespace kink_slope_test
