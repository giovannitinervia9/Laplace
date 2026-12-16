// Where the engine keeps the sums of a block (row_accumulator_route): on the thread's stack at the fixed
// capacities, or in a buffer of the block's own size per thread in team scratch memory.
//   - the two routes on one model at the stack capacities (32 local slots in the row kernels, 16 slots and
//     4 directions in the outer passes), the scratch route forced by detail_scratch::force_scratch_route:
//     the same numbers, exactly on one host thread;
//   - a model beyond the capacities (40 local slots, 6 directions) against a host reference written from
//     the definitions: the derivatives of -log f of a Gaussian in (mu, log sigma) to order four in closed
//     form, the passes of outer_rows.hpp's header on dense N x N arrays;
//   - a complete REML fit with 41 local slots and 5 outer coordinates (a Gaussian linear model with five
//     blocks of coefficients, each with its own Gaussian prior, sigma held): the Laplace criterion is exact
//     there, so it is checked against the log marginal likelihood of y ~ N(0, sigma^2 I + sum tau_k^2 Z_k Z_k')
//     computed by a dense Cholesky factorization on the host;
//   - the refusals: a scratch_memory_limit too small for the information kernel or for the order-four pass,
//     and one thread above a team's level-1 scratch.
// Host code: the kernels are launched by the library's functions.
#include <doctest/doctest.h>

#include <laplace/distrib/gaussian1.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
using namespace engine_test;

// ------------------------------------------------- the wide Gaussian location-scale model
// mu = x_0 + sum_{k < L - 4} z_k x_{k+1} + u_g (one random intercept, n / 20 groups),
// log sigma = x_{L-3} + w x_{L-2}; every slot in every unit's row: L local slots.
struct wide_case {
  le::row_model_spec s;
  le::row_model m;
  int n = 0, N = 0, I = 0, A = 0;
  std::vector<double> xh, hih, vh;  // x, Hi on the information layout, V (N x A, column-major)
};

wide_case make_wide(int L, int A, int n) {
  wide_case c;
  rng r(777u + static_cast<std::uint64_t>(L));
  const int pm = L - 3, G = std::max(1, n / 20);
  auto& s = c.s;
  s.n_predictors = 2;
  s.distrib = GAUSS;
  s.n_global = pm + 2;
  s.n_groups = G, s.group_width = 1;
  s.group.resize(n), s.y.resize(n);
  std::vector<double> one(n, 1.0), w(n);
  std::vector<std::vector<double>> z(pm - 1, std::vector<double>(n));
  for (int i = 0; i < n; ++i) {
    for (auto& zk : z) zk[i] = r.unif() - 0.5;
    w[i] = r.unif() - 0.5;
    s.group[i] = static_cast<int>(r.next() % G);
    s.y[i] = 1.0 + 0.5 * z[0][i] + std::exp(0.2 * w[i]) * r.norm();
  }
  s.design = {le::design_column(0, one, 0)};
  for (int k = 0; k < pm - 1; ++k) s.design.push_back(le::design_column(0, z[k], 1 + k));
  s.design.push_back(le::design_column(1, one, pm));
  s.design.push_back(le::design_column(1, w, pm + 1));
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.nodes = {link_node(1)};
  s.param_value = {0, 2};
  c.m = le::build_row_model(s, 2);
  c.n = n, c.A = A, c.N = c.m.n_coordinates(), c.I = c.m.view.information_size;
  c.xh.assign(c.N, 0.0);
  c.xh[0] = 1.0;
  for (int k = 1; k < pm; ++k) c.xh[k] = 0.3 / k;
  c.xh[pm] = 0.1, c.xh[pm + 1] = 0.2;
  for (int g = 0; g < G; ++g) c.xh[s.n_global + g] = 0.1 * r.norm();
  c.hih.resize(c.I);
  for (int q = 0; q < c.I; ++q)
    c.hih[q] = c.m.information_row[q] == c.m.information_column[q] ? 1e-2 : 1e-4 * std::cos(0.37 * q);
  c.vh.resize(static_cast<std::size_t>(c.N) * std::max(A, 1));
  for (int a = 0; a < A; ++a)
    for (int j = 0; j < c.N; ++j) c.vh[a * c.N + j] = std::sin(0.11 * (j + 1) * (a + 1)) / (1.0 + 0.01 * j);
  return c;
}

// the outputs of the kernels: information kernel (value, gradient, information), value kernel, order-4 pass
struct wide_outputs {
  le::row_assembly info, value;
  std::vector<double> pass;
};

wide_outputs run_wide(const wide_case& c) {
  Kokkos::View<double*, le::row_model_view::mem> x("x", c.N), Hi("Hi", c.I);
  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> V("V", c.N, std::max(c.A, 1));
  auto hx = Kokkos::create_mirror_view(x);
  for (int j = 0; j < c.N; ++j) hx(j) = c.xh[j];
  Kokkos::deep_copy(x, hx);
  auto hh = Kokkos::create_mirror_view(Hi);
  for (int q = 0; q < c.I; ++q) hh(q) = c.hih[q];
  Kokkos::deep_copy(Hi, hh);
  auto hv = Kokkos::create_mirror_view(V);
  for (int a = 0; a < c.A; ++a)
    for (int j = 0; j < c.N; ++j) hv(j, a) = c.vh[a * c.N + j];
  Kokkos::deep_copy(V, hv);
  wide_outputs o;
  le::assemble_row_model<engine_distribs>(c.m, x, le::row_quantity::observed_information, o.info);
  le::assemble_row_model<engine_distribs>(c.m, x, le::row_quantity::value, o.value);
  le::assemble_outer_row_model<engine_distribs>(c.m, 4, x, Hi, V, c.A, o.pass);
  return o;
}

std::vector<double> flatten(const wide_outputs& o) {
  std::vector<double> v{o.info.value, o.value.value};
  v.insert(v.end(), o.info.gradient.begin(), o.info.gradient.end());
  v.insert(v.end(), o.info.information.begin(), o.info.information.end());
  v.insert(v.end(), o.pass.begin(), o.pass.end());
  return v;
}

double rel_max(const std::vector<double>& got, const std::vector<double>& want) {
  double m = 0.0, d = 0.0;
  for (std::size_t k = 0; k < want.size(); ++k) m = std::max(m, std::abs(want[k])), d = std::max(d, std::abs(got[k] - want[k]));
  return d / std::max(m, 1e-300);
}

// The host reference: -l = s + (y - mu)^2 e^{-2 s} / 2 + log(2 pi) / 2 in (mu, s = log sigma) and its derivatives
// to order four; value, gradient, information, tau, T[v_a], T[v_a, v_b], q_ab from their definitions.
struct wide_reference {
  double value = 0.0;
  std::vector<double> gradient, information, tau, ta, tab, q;
};

wide_reference reference_of(const wide_case& c) {
  const auto& s = c.s;
  const int N = c.N, A = c.A, n = c.n;
  std::vector<double> Hd(static_cast<std::size_t>(N) * N, 0.0);
  for (int q = 0; q < c.I; ++q) {
    const int r = c.m.information_row[q], cc = c.m.information_column[q];
    Hd[r * N + cc] = Hd[cc * N + r] = c.hih[q];
  }
  struct ent {
    int c, p;
    double v;
  };
  wide_reference ref;
  ref.gradient.assign(N, 0.0), ref.tau.assign(N, 0.0), ref.q.assign(A * (A + 1) / 2, 0.0);
  std::vector<double> H(static_cast<std::size_t>(N) * N, 0.0), TA(static_cast<std::size_t>(A) * N * N, 0.0),
      TAB(static_cast<std::size_t>(A * (A + 1) / 2) * N, 0.0);
  std::vector<ent> e;
  for (int i = 0; i < n; ++i) {
    e.clear();
    for (const auto& col : s.design)
      for (int j = 0; j < col.width; ++j) {
        const int cf = col.coefficient[static_cast<std::size_t>(i) * col.width + j];
        if (cf >= 0) e.push_back({cf, col.predictor, col.value[static_cast<std::size_t>(i) * col.width + j]});
      }
    double eta[2] = {0.0, 0.0};
    for (const auto& x : e) eta[x.p] += x.v * c.xh[x.c];
    const double rr = s.y[i] - eta[0], w = std::exp(-2.0 * eta[1]);
    ref.value += eta[1] + 0.5 * rr * rr * w + 0.5 * std::log(2.0 * std::numbers::pi);
    const double d1[2] = {-rr * w, 1.0 - rr * rr * w};
    const double d2[2][2] = {{w, 2 * rr * w}, {2 * rr * w, 2 * rr * rr * w}};
    // with k the number of indices equal to 1 (log sigma): L3 = 0, -2w, -4rw, -4r^2w; L4 = 0, 0, 4w, 8rw, 8r^2w
    const double l3[4] = {0.0, -2 * w, -4 * rr * w, -4 * rr * rr * w};
    const double l4[5] = {0.0, 0.0, 4 * w, 8 * rr * w, 8 * rr * rr * w};
    for (const auto& x : e) ref.gradient[x.c] += x.v * d1[x.p];
    for (const auto& x1 : e)
      for (const auto& x2 : e) H[x1.c * N + x2.c] += x1.v * x2.v * d2[x1.p][x2.p];
    double M[2][2] = {{0, 0}, {0, 0}};
    for (const auto& x1 : e)
      for (const auto& x2 : e) M[x1.p][x2.p] += x1.v * Hd[x1.c * N + x2.c] * x2.v;
    for (const auto& x : e)
      for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) ref.tau[x.c] += x.v * l3[a + b + x.p] * M[a][b];
    std::vector<double> xi(static_cast<std::size_t>(A) * 2, 0.0);
    for (int a = 0; a < A; ++a)
      for (const auto& x : e) xi[a * 2 + x.p] += x.v * c.vh[a * N + x.c];
    for (int a = 0; a < A; ++a) {
      double C[2][2];
      for (int p1 = 0; p1 < 2; ++p1)
        for (int p2 = 0; p2 < 2; ++p2) C[p1][p2] = l3[p1 + p2] * xi[a * 2] + l3[p1 + p2 + 1] * xi[a * 2 + 1];
      for (const auto& x1 : e)
        for (const auto& x2 : e) TA[(static_cast<std::size_t>(a) * N + x1.c) * N + x2.c] += x1.v * x2.v * C[x1.p][x2.p];
    }
    int ab = 0;
    for (int a = 0; a < A; ++a)
      for (int b = a; b < A; ++b, ++ab) {
        for (const auto& x : e) {
          double z = 0.0;
          for (int p1 = 0; p1 < 2; ++p1)
            for (int p2 = 0; p2 < 2; ++p2) z += l3[p1 + p2 + x.p] * xi[a * 2 + p1] * xi[b * 2 + p2];
          TAB[static_cast<std::size_t>(ab) * N + x.c] += x.v * z;
        }
        double qv = 0.0;
        for (int t = 0; t < 2; ++t)
          for (int u = 0; u < 2; ++u) {
            double nn = 0.0;
            for (int p1 = 0; p1 < 2; ++p1)
              for (int p2 = 0; p2 < 2; ++p2) nn += l4[p1 + p2 + t + u] * M[p1][p2];
            qv += nn * xi[a * 2 + t] * xi[b * 2 + u];
          }
        ref.q[ab] += qv;
      }
  }
  ref.information.resize(c.I);
  for (int q = 0; q < c.I; ++q) ref.information[q] = H[c.m.information_row[q] * N + c.m.information_column[q]];
  ref.ta.resize(static_cast<std::size_t>(A) * c.I);
  for (int a = 0; a < A; ++a)
    for (int q = 0; q < c.I; ++q)
      ref.ta[a * c.I + q] = TA[(static_cast<std::size_t>(a) * N + c.m.information_row[q]) * N + c.m.information_column[q]];
  ref.tab = TAB;
  return ref;
}

bool one_host_thread() {
  return std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace> &&
         Kokkos::DefaultExecutionSpace().concurrency() == 1;
}

// sets the hook that forces the scratch route for its lifetime, and clears it whatever leaves the scope
struct forced_scratch_route {
  forced_scratch_route() { le::detail_scratch::force_scratch_route = true; }
  ~forced_scratch_route() { le::detail_scratch::force_scratch_route = false; }
  forced_scratch_route(const forced_scratch_route&) = delete;
  forced_scratch_route& operator=(const forced_scratch_route&) = delete;
};

// runs the model through the route the engine picks, then through the scratch route forced
void compare_routes(const wide_case& c, const char* what) {
  const auto a = flatten(run_wide(c));
  const auto b = [&] {
    const forced_scratch_route forced;
    return flatten(run_wide(c));
  }();
  REQUIRE(a.size() == b.size());
  int differ = 0;
  for (std::size_t k = 0; k < a.size(); ++k) differ += a[k] != b[k];
  const double r = rel_max(b, a);
  MESSAGE(std::string(what), ": ", a.size(), " numbers, ", differ, " differ, max relative ", r);
  if (one_host_thread()) CHECK(differ == 0);
  CHECK(r <= 1e-14);
}

}  // namespace

TEST_CASE("engine accumulators: the stack and the scratch routes agree at the stack capacities") {
  {
    const auto c = make_wide(32, 4, 4000);  // the row kernels at 32 slots (the passes take the scratch route)
    CHECK(le::detail_scratch::rows_route(c.m) == le::row_accumulator_route::stack);
    compare_routes(c, "row kernels at 32 local slots");
  }
  {
    const auto c = make_wide(16, 4, 4000);  // the passes at 16 slots and 4 directions
    // on a device the stack route is taken when the frame fits the share of memory; a share of 0 sends it to the buffer
    auto m0 = c.m;
    m0.view.device_stack_memory_share = 0.0;
    CHECK(le::detail_outer::outer_route(m0, 4) == (le::detail_outer::outer_host_exec ? le::row_accumulator_route::stack : le::row_accumulator_route::scratch));
    MESSAGE("outer route at the default share: ", le::detail_outer::outer_route(c.m, 4) == le::row_accumulator_route::stack ? "stack" : "scratch");
    compare_routes(c, "outer passes at 16 local slots and 4 directions");
  }
}

#if defined(KOKKOS_ENABLE_CUDA)
TEST_CASE("engine accumulators: an outer pass after a release raises the stack limit again") {
  auto c = make_wide(5, 1, 4000);  // the smallest L the wide model allows
  // the whole memory as the share: at 0.25 this kernel's frame does not fit an RTX 4070 SUPER beside the suite
  c.m.view.device_stack_memory_share = 1.0;
  laplace::release_device_stack_reservation();  // both passes start from the default limit
  run_wide(c);
  if (c.m.view.outer_route_taken != le::row_accumulator_route::stack) {
    MESSAGE("the pass takes the scratch route on this device: the raise after a release is not exercised");
    return;
  }
  std::size_t lim1 = 0, lim2 = 0;
  cudaDeviceGetLimit(&lim1, cudaLimitStackSize);
  CHECK(lim1 > laplace::detail_device_stack::cuda_default_stack_bytes);
  CHECK(laplace::release_device_stack_reservation());
  run_wide(c);
  cudaDeviceGetLimit(&lim2, cudaLimitStackSize);
  MESSAGE("stack limit after the first pass ", lim1, ", after the pass that follows a release ", lim2);
  CHECK(lim2 == lim1);
  CHECK(c.m.view.outer_route_taken == le::row_accumulator_route::stack);
  laplace::release_device_stack_reservation();  // give the reservation back to the cases that follow
}
#endif

TEST_CASE("engine accumulators: a model beyond the stack capacities against the closed-form host reference") {
  const auto c = make_wide(40, 6, 3000);
  CHECK(le::detail_scratch::rows_route(c.m) == le::row_accumulator_route::scratch);
  const auto o = run_wide(c);
  const auto ref = reference_of(c);
  const le::outer_pass_layout lo{c.N, c.A, c.I};
  const std::vector<double> tau(o.pass.begin(), o.pass.begin() + c.N);
  std::vector<double> ta(static_cast<std::size_t>(c.A) * c.I), tab(ref.tab.size()), q(ref.q.size());
  for (int a = 0; a < c.A; ++a)
    for (int k = 0; k < c.I; ++k) ta[a * c.I + k] = o.pass[lo.third_direction(a) + k];
  for (std::size_t k = 0; k < tab.size(); ++k) tab[k] = o.pass[lo.third_pair(0) + k];
  for (std::size_t k = 0; k < q.size(); ++k) q[k] = o.pass[lo.fourth_pair(0) + k];
  const double e[8] = {std::abs(o.info.value - ref.value) / std::abs(ref.value), std::abs(o.value.value - ref.value) / std::abs(ref.value),
                       rel_max(o.info.gradient, ref.gradient), rel_max(o.info.information, ref.information), rel_max(tau, ref.tau),
                       rel_max(ta, ref.ta), rel_max(tab, ref.tab), rel_max(q, ref.q)};
  MESSAGE("L = 40, A = 6: value ", e[0], " (value kernel ", e[1], "), gradient ", e[2], ", information ", e[3], ", tau ", e[4],
          ", T[v] ", e[5], ", T[v, v] ", e[6], ", q ", e[7]);
  for (double v : e) CHECK(v <= 1e-13);
}

namespace {

// y ~ N(0, sigma^2 I + sum_k tau_k^2 Z_k Z_k'), Z_k the k-th block of B columns: minus the log marginal likelihood and
// its gradient in u_k = log tau_k, by a dense Cholesky factorization on the host.
struct marginal_reference {
  double V = 0.0;
  std::vector<double> gradient;
};

marginal_reference dense_marginal(const std::vector<std::vector<double>>& Z, const std::vector<double>& y, double sigma,
                                  int K, int B, const std::vector<double>& u) {
  const int n = static_cast<int>(y.size());
  std::vector<double> C(static_cast<std::size_t>(n) * n, 0.0);
  for (int i = 0; i < n; ++i) C[i * n + i] = sigma * sigma;
  for (int k = 0; k < K; ++k) {
    const double t2 = std::exp(2.0 * u[k]);
    for (int j = 0; j < B; ++j) {
      const auto& z = Z[k * B + j];
      for (int i = 0; i < n; ++i)
        for (int l = 0; l <= i; ++l) C[i * n + l] += t2 * z[i] * z[l];
    }
  }
  // C = R R' in the lower triangle
  for (int j = 0; j < n; ++j) {
    double d = C[j * n + j];
    for (int k = 0; k < j; ++k) d -= C[j * n + k] * C[j * n + k];
    d = std::sqrt(d);
    C[j * n + j] = d;
    for (int i = j + 1; i < n; ++i) {
      double v = C[i * n + j];
      for (int k = 0; k < j; ++k) v -= C[i * n + k] * C[j * n + k];
      C[i * n + j] = v / d;
    }
  }
  auto solve = [&](std::vector<double> b) {  // C^{-1} b
    for (int i = 0; i < n; ++i) {
      for (int k = 0; k < i; ++k) b[i] -= C[i * n + k] * b[k];
      b[i] /= C[i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
      for (int k = i + 1; k < n; ++k) b[i] -= C[k * n + i] * b[k];
      b[i] /= C[i * n + i];
    }
    return b;
  };
  marginal_reference r;
  double logdet = 0.0;
  for (int i = 0; i < n; ++i) logdet += 2.0 * std::log(C[i * n + i]);
  const auto a = solve(y);
  double yCy = 0.0;
  for (int i = 0; i < n; ++i) yCy += y[i] * a[i];
  r.V = 0.5 * logdet + 0.5 * yCy + 0.5 * n * std::log(2.0 * std::numbers::pi);
  // dV/du_k = tau_k^2 sum_j (z' C^{-1} z - (z' a)^2), z the columns of block k
  r.gradient.assign(K, 0.0);
  for (int k = 0; k < K; ++k) {
    const double t2 = std::exp(2.0 * u[k]);
    for (int j = 0; j < B; ++j) {
      const auto& z = Z[k * B + j];
      const auto cz = solve(z);
      double zcz = 0.0, za = 0.0;
      for (int i = 0; i < n; ++i) zcz += z[i] * cz[i], za += z[i] * a[i];
      r.gradient[k] += t2 * (zcz - za * za);
    }
  }
  return r;
}

}  // namespace

TEST_CASE("engine accumulators: a complete REML fit with 41 local slots and 5 outer coordinates against the dense marginal "
          "likelihood") {
  const int n = 300, K = 5, B = 8, P = K * B;  // coordinates 0 .. 39 the five blocks, 40 log sigma (held)
  const double sigma = 0.7;
  const std::vector<double> tau_true{0.2, 0.5, 1.0, 0.1, 0.8};
  rng r(4242u);
  std::vector<std::vector<double>> Z(P, std::vector<double>(n));
  for (auto& z : Z)
    for (double& v : z) v = r.norm();
  std::vector<double> y(n, 0.0);
  for (int k = 0; k < K; ++k)
    for (int j = 0; j < B; ++j) {
      const double b = tau_true[k] * r.norm();
      for (int i = 0; i < n; ++i) y[i] += Z[k * B + j][i] * b;
    }
  for (double& v : y) v += sigma * r.norm();
  le::row_model_spec s;
  s.n_predictors = 2;
  s.distrib = GAUSS;
  s.y = y;
  s.n_global = P + 1;
  for (int c = 0; c < P; ++c) s.design.push_back(le::design_column(0, Z[c], c));
  s.design.push_back(le::design_column(1, std::vector<double>(n, 1.0), P));
  s.nodes = {link_node(1)};
  s.param_value = {0, 2};
  const auto m = le::build_row_model(s, 2);
  REQUIRE(m.view.n_local() == 41);
  std::vector<le::penalty_term> pens;
  std::vector<le::penalty_hyperparameter> hyper;
  for (int k = 0; k < K; ++k) {
    pens.push_back(univariate_prior(laplace::distrib::gaussian1_distrib{}, k * B, B, 1, {k}, {1.0}));
    hyper.push_back({log_link()});
  }
  std::vector<double> x0(P + 1, 0.0);
  x0[P] = std::log(sigma);
  lo::newton_optimizer<> inner;
  inner.stop_rule.tolerance = 1e-15;
  le::laplace_marginal_criterion<engine_distribs> crit(m, pens, hyper, {}, {P}, x0, inner);
  REQUIRE(crit.n_outer() == K);
  // the criterion and its gradient at a point away from the optimum
  const std::vector<double> u1{std::log(0.3), std::log(0.3), std::log(0.3), std::log(0.3), std::log(0.3)};
  {
    lo::optimizer_vector uv("u", K), g("g", K);
    for (int k = 0; k < K; ++k) uv(k) = u1[k];
    const double V = crit.value_gradient(uv, g);
    const auto ref = dense_marginal(Z, y, sigma, K, B, u1);
    double ge = 0.0, gs = 0.0;
    for (int k = 0; k < K; ++k) ge = std::max(ge, std::abs(g(k) - ref.gradient[k])), gs = std::max(gs, std::abs(ref.gradient[k]));
    MESSAGE("at u = log 0.3: V - V_dense ", V - ref.V, " (V ", V, "), max |gradient - dense| ", ge, " (max |gradient| ", gs, ")");
    CHECK(std::abs(V - ref.V) <= 1e-13 * std::abs(ref.V));
    CHECK(ge <= 1e-13 * gs);
  }
  // the complete fit, and the dense gradient at its optimum
  lo::optimizer_vector u0("u0", K);
  for (int k = 0; k < K; ++k) u0(k) = 0.0;
  lo::newton_optimizer<> outer;
  outer.stop_rule.tolerance = 1e-12;
  const auto fit = le::fit_marginal(crit, u0, outer);
  REQUIRE(lo::optimizer_succeeded(fit.optimizer.status));
  std::vector<double> uh(K);
  for (int k = 0; k < K; ++k) uh[k] = fit.optimizer.point(k);
  const auto ref = dense_marginal(Z, y, sigma, K, B, uh);
  double gmax = 0.0;
  for (double v : ref.gradient) gmax = std::max(gmax, std::abs(v));
  MESSAGE("complete fit in ", fit.optimizer.iterations, " outer iterations: V - V_dense ", fit.optimizer.value - ref.V,
          ", max |dense gradient| at the optimum ", gmax, "; routes: rows ", static_cast<int>(fit.counts.inner_kernels.accumulator_route_used),
          ", passes ", static_cast<int>(fit.counts.outer_accumulator_route_used));
  CHECK(std::abs(fit.optimizer.value - ref.V) <= 1e-13 * std::abs(ref.V));
  CHECK(gmax <= 1e-10);
  CHECK(fit.counts.inner_kernels.accumulator_route_used == le::row_accumulator_route::scratch);
  CHECK(fit.counts.outer_accumulator_route_used == le::row_accumulator_route::scratch);
}

TEST_CASE("engine accumulators: the refusals of the scratch route") {
  // the information kernel: a scratch_memory_limit below what it needs
  auto c = make_wide(40, 6, 2000);
  c.s.scratch_memory_limit = 1000;
  try {
    (void)le::build_row_model(c.s, 2);
    FAIL("build_row_model accepted a model whose information kernel does not fit");
  } catch (const std::invalid_argument& e) {
    const std::string w = e.what();
    MESSAGE(w);
    CHECK(w.find("build_row_model: the information kernel of this model (40 local slots) needs") == 0);
    CHECK(w.find("bytes of scratch per thread") != std::string::npos);
    CHECK(w.find("the scratch_memory_limit is 0.00100 MB") != std::string::npos);
  }
  // the order-four pass: a limit the information kernel fits and the pass does not
  const std::size_t rows = le::row_block_scratch_bytes(c.m.view, le::row_quantity::observed_information);
  const std::size_t threads = le::detail_scratch::holding_threads(c.m.view.n_blocks, le::row_scratch_team_size(rows));
  c.s.scratch_memory_limit = threads * rows;
  const auto m = le::build_row_model(c.s, 2);
  Kokkos::View<double*, le::row_model_view::mem> x("x", m.n_coordinates()), Hi("Hi", m.view.information_size);
  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> V("V", m.n_coordinates(), 6);
  std::vector<double> out;
  try {
    le::assemble_outer_row_model<engine_distribs>(m, 4, x, Hi, V, 6, out);
    FAIL("assemble_outer_row_model accepted a pass that does not fit");
  } catch (const std::invalid_argument& e) {
    const std::string w = e.what();
    MESSAGE(w);
    CHECK(w.find("assemble_outer_row_model: the order-four pass of this model (40 local slots, 6 outer directions, R = 2) needs") == 0);
  }
  // one thread above a team's level-1 scratch
  const std::size_t cap = le::detail_scratch::team_scratch_max();
  CHECK(le::row_scratch_team_size(cap) >= 1);
  CHECK(le::row_scratch_team_size(cap + 8) == 0);
  CHECK_THROWS_WITH_AS(le::detail_scratch::check_scratch("probe", "information kernel", cap + 8, 1, 1, 0),
                       doctest::Contains("probe: one thread of the information kernel needs"), std::invalid_argument);
}

TEST_CASE("engine scratch route: the buffer is the model's, sized by the launch, and freed with the model") {
  auto c = make_wide(40, 6, 2000);
  const auto& m = c.m;
  CHECK(m.view.scratch_buffer.extent(0) == 0);

  Kokkos::View<double*, le::row_model_view::mem> x("x", m.n_coordinates());
  le::row_assembly a;
  le::assemble_row_model<engine_distribs>(m, x, le::row_quantity::observed_information, a);
  const std::size_t bytes = le::row_block_scratch_bytes(m.view, le::row_quantity::observed_information);
  const int slots = le::detail_scratch::scratch_slots(m.view.n_blocks, le::detail_scratch::scratch_token());
  const std::size_t expected = static_cast<std::size_t>(slots) * le::detail_scratch::slot_doubles(bytes);
  CHECK(m.view.scratch_buffer.extent(0) == expected);

  Kokkos::View<double*, le::row_model_view::mem> Hi("Hi", m.view.information_size);
  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> V("V", m.n_coordinates(), 6);
  std::vector<double> out;
  le::assemble_outer_row_model<engine_distribs>(m, 4, x, Hi, V, 6, out);
  CHECK(m.view.scratch_buffer.extent(0) >= expected);

  const double* const before = m.view.scratch_buffer.data();
  le::row_assembly a2;
  le::assemble_row_model<engine_distribs>(m, x, le::row_quantity::observed_information, a2);
  CHECK(m.view.scratch_buffer.data() == before);
  if (std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>) {
    CHECK(a2.value == a.value);
    REQUIRE(a2.gradient.size() == a.gradient.size());
    for (std::size_t j = 0; j < a.gradient.size(); ++j) CHECK(a2.gradient[j] == a.gradient[j]);
    REQUIRE(a2.information.size() == a.information.size());
    for (std::size_t k = 0; k < a.information.size(); ++k) CHECK(a2.information[k] == a.information[k]);
  }

  {
    le::row_model_view w = m.view;
    const auto* p = m.view.scratch_buffer.data();
    CHECK(w.scratch_buffer.data() == p);
  }
}
