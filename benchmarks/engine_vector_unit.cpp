// Speed benchmark of the vector-unit row and outer passes
// (detail/vector_unit_rows.hpp, detail/vector_unit_outer.hpp) for
// mvgaussian1, mvgaussian2 (d = 4, P = R = 14, 42 global coefficients, direct)
// and mvstudent_t1 (d = 4, P = R = 15, 45 global coefficients, log link on nu)
// at n = 150 and n = 20000: ms per pass, best of 5, in one table. The last two
// columns are the pass of the third moment (detail/vector_unit_cumulants.hpp)
// alone, with 2 directions, a mean vector and a third cumulant over 3 vectors:
// order 4 gives the vector phi, order 5 also the pairs h_ab and k_ab. The rows
// "miss k" have k missing components in every unit.
//
//   engine_vector_unit [--kokkos-num-threads=n]

#include <laplace/basis/legendre.hpp>
#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvgaussian2.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/engine/detail/vector_unit_outer.hpp>
#include <laplace/engine/detail/vector_unit_rows.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
namespace lb = laplace::bijector;

using log_chol = lp::unstructured_pdmat<lb::log_cholesky_bijector>;
using mvg1_t = ld::mvgaussian1_distrib<log_chol>;
using mvg2_t = ld::mvgaussian2_distrib<log_chol>;
using mvt1_t = ld::mvstudent_t1_distrib<log_chol>;
using mem = le::row_model_view::mem;

double rand_uniform(std::mt19937_64& rng, double lo, double hi) {
  const double u = static_cast<double>((rng() >> 11) + 1) * (1.0 / 9007199254740994.0);
  return lo + (hi - lo) * u;
}

double rand_normal(std::mt19937_64& rng) {
  const double u1 = rand_uniform(rng, 0.0, 1.0);
  const double u2 = rand_uniform(rng, 0.0, 1.0);
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.2831853071795864769 * u2);
}

le::row_model build_bench_model(int n, int d, int P, bool log_link_last, int mean_node, std::uint64_t seed,
                                int missing) {
  std::mt19937_64 rng(seed);
  const int R = mean_node == 2 ? P + 2 : P;
  const int J = mean_node == 3 ? 8 : 0;
  le::row_model_spec s;
  s.n_predictors = R;
  s.n_global = 3 * R + J;
  s.y.resize(n);
  s.data_column.assign(d - 1, std::vector<double>(n));
  s.distrib_data.resize(d - 1);
  for (int k = 0; k < d - 1; ++k) s.distrib_data[k] = k;

  std::vector<double> one(n, 1.0);
  std::vector<std::vector<double>> x1(R, std::vector<double>(n));
  std::vector<std::vector<double>> x2(R, std::vector<double>(n));
  for (int i = 0; i < n; ++i) {
    for (int r = 0; r < R; ++r) {
      x1[r][i] = rand_uniform(rng, -1.0, 1.0);
      x2[r][i] = rand_uniform(rng, -1.0, 1.0);
    }
    s.y[i] = 0.2 * x1[0][i] + rand_normal(rng);
    for (int k = 1; k < d; ++k) s.data_column[k - 1][i] = 0.2 * x1[k][i] + rand_normal(rng);
  }
  // with missing > 0, that many components of every unit are missing, in turn
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < missing; ++k) {
      const int j = (i + 2 * k) % d;
      (j == 0 ? s.y : s.data_column[j - 1])[i] = std::nan("");
    }
  for (int r = 0; r < R; ++r) {
    s.design.push_back(le::design_column(r, one, 3 * r));
    s.design.push_back(le::design_column(r, x1[r], 3 * r + 1));
    s.design.push_back(le::design_column(r, x2[r], 3 * r + 2));
  }
  s.param_value.resize(P);
  for (int j = 0; j < P; ++j) s.param_value[j] = j;
  if (log_link_last) {
    le::pointwise_node nd;
    nd.kind = le::pointwise_node_kind::link;
    nd.input[0] = P - 1;
    nd.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
    s.nodes.push_back(nd);
    s.param_value[P - 1] = R + static_cast<int>(s.nodes.size()) - 1;
  }
#ifdef LAPLACE_BENCH_FORMULA
  if (mean_node == 1) {
    s.param_value[0] = le::add_formula_node(s, "exp(a)", {{"a", 0}});
  } else if (mean_node == 2) {
    s.param_value[0] = le::add_formula_node(s, "a + b * c", {{"a", 0}, {"b", P}, {"c", P + 1}});
  }
#endif
  if (mean_node == 3) {
    le::pointwise_node sm;
    sm.kind = le::pointwise_node_kind::smooth_of_value;
    sm.input[0] = 0;
    s.smooths.resize(1);
    s.smooths[0].coefficient_first = 3 * R;
    s.smooths[0].basis = le::smooth_basis_kind::legendre;
    s.smooths[0].legendre = laplace::basis::make_legendre_basis(-6.0, 6.0, J - 1);
    s.nodes.push_back(sm);
    s.param_value[0] = R + static_cast<int>(s.nodes.size()) - 1;
  } else if (mean_node == 4) {
    le::pointwise_node nd;
    nd.kind = le::pointwise_node_kind::link;
    nd.input[0] = 0;
    nd.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
    s.nodes.push_back(nd);
    s.param_value[0] = R + static_cast<int>(s.nodes.size()) - 1;
  }
  return le::build_row_model(s, P);
}

template <class Fn>
double best_of_5_ms(const le::row_model_view::dview& acc, Fn&& fn, double& sink) {
  Kokkos::deep_copy(acc, 0.0);
  fn();  // warm-up (reserves scratch buffer)
  Kokkos::fence();

  double best = 1e300;
  for (int rep = 0; rep < 5; ++rep) {
    Kokkos::deep_copy(acc, 0.0);
    Kokkos::fence();
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    Kokkos::fence();
    const double ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    best = std::min(best, ms);
  }
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), acc);
  if (h.extent(0) > 0) sink += h(0);
  return best;
}

template <class D>
void bench_law(const char* name, int n, const D& law, bool log_link_last, int mean_node, std::uint64_t seed,
               double& sink, int missing = 0) {
  const int d = law.dim();
  const int P = ld::mv_unit_kernel<D>(law).param_size();
  const le::row_model m = build_bench_model(n, d, P, log_link_last, mean_node, seed, missing);
  const int N = m.n_coordinates();
  const int I = m.view.information_size;

  std::mt19937_64 rng(seed + 100);
  Kokkos::View<double*, mem> x("x", N), Hi("Hi", I);
  Kokkos::View<double**, Kokkos::LayoutLeft, mem> V("V", N, 1), W("W", N, 6);
  auto hx = Kokkos::create_mirror_view(x);
  for (int j = 0; j < N; ++j) hx(j) = rand_uniform(rng, -0.2, 0.2);
  if (log_link_last) hx(3 * (P - 1)) = 1.7;
  Kokkos::deep_copy(x, hx);

  auto hh = Kokkos::create_mirror_view(Hi);
  for (int q = 0; q < I; ++q) {
    hh(q) = (m.information_row[q] == m.information_column[q]) ? 0.5 : rand_uniform(rng, -0.05, 0.05);
  }
  Kokkos::deep_copy(Hi, hh);

  auto hv = Kokkos::create_mirror_view(V);
  for (int j = 0; j < N; ++j) hv(j, 0) = rand_uniform(rng, -0.5, 0.5);
  Kokkos::deep_copy(V, hv);
  auto hw = Kokkos::create_mirror_view(W);
  for (int a = 0; a < 6; ++a)
    for (int j = 0; j < N; ++j) hw(j, a) = rand_uniform(rng, -0.5, 0.5);
  Kokkos::deep_copy(W, hw);
  Kokkos::View<double*, mem> kappa("kappa", 27);
  Kokkos::deep_copy(kappa, 0.1);

  le::row_model_view::dview acc_v("acc_v", 1);
  le::row_model_view::dview acc_g("acc_g", 1 + N);
  le::row_model_view::dview acc_h("acc_h", 1 + N + I);
  const le::outer_pass_layout lo3{N, 0, I};
  const le::outer_pass_layout lo4{N, 1, I};
  le::row_model_view::dview acc_o3("acc_o3", lo3.size(3));
  le::row_model_view::dview acc_o4("acc_o4", lo4.size(4));

  const double tv =
      best_of_5_ms(acc_v, [&]() { le::assemble_vector_rows<D, le::row_quantity::value>(m.view, law, x, acc_v); }, sink);
  const double tg = best_of_5_ms(
      acc_g, [&]() { le::assemble_vector_rows<D, le::row_quantity::gradient>(m.view, law, x, acc_g); }, sink);
  const double th = best_of_5_ms(
      acc_h, [&]() { le::assemble_vector_rows<D, le::row_quantity::observed_information>(m.view, law, x, acc_h); },
      sink);
  const double to3 = best_of_5_ms(
      acc_o3, [&]() { le::assemble_vector_outer_rows<D, 3>(m.view, law, x, Hi, V, 0, acc_o3); }, sink);
  const double to4 = best_of_5_ms(
      acc_o4, [&]() { le::assemble_vector_outer_rows<D, 4>(m.view, law, x, Hi, V, 1, acc_o4); }, sink);

  std::printf("%6d  %-20s  %9.3f  %9.3f  %9.3f  %9.3f  %9.3f", n, name, tv, tg, th, to3, to4);
  if (le::detail_vector::vector_model_has_cumulants<D>(m)) {
    const le::outer_pass_layout loc{N, 2, I};
    le::row_model_view::dview acc_c4("acc_c4", loc.size(4) + N), acc_c5("acc_c5", loc.size(5) + N);
    const double tc4 = best_of_5_ms(
        acc_c4, [&]() { le::assemble_vector_cumulant_rows<D, 4>(m.view, law, x, Hi, W, 2, 3, kappa, acc_c4); }, sink);
    const double tc5 = best_of_5_ms(
        acc_c5, [&]() { le::assemble_vector_cumulant_rows<D, 5>(m.view, law, x, Hi, W, 2, 3, kappa, acc_c5); }, sink);
    std::printf("  %9.3f  %9.3f", tc4, tc5);
  }
  std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard kokkos(argc, argv);
  std::printf("Kokkos execution space: %s\n", Kokkos::DefaultExecutionSpace::name());
  std::printf("%6s  %-20s  %9s  %9s  %9s  %9s  %9s  %9s  %9s\n", "n", "law", "value_ms", "grad_ms", "obs_ms", "outer3_ms",
              "outer4_ms", "moment4_ms", "moment5_ms");

  double sink = 0.0;
  constexpr int d = 4;
  const mvg1_t law_g1{log_chol(d)};
  const mvg2_t law_g2{log_chol(d)};
  const mvt1_t law_t1{log_chol(d)};

  for (int n : {150, 20000}) {
    bench_law("mvgaussian1", n, law_g1, false, 0, 2026122201ULL + n, sink);
    bench_law("mvgaussian2", n, law_g2, false, 0, 2026122202ULL + n, sink);
    bench_law("mvstudent_t1", n, law_t1, true, 0, 2026122203ULL + n, sink);
    bench_law("mvgaussian1 miss 1", n, law_g1, false, 0, 2026122201ULL + n, sink, 1);
    bench_law("mvgaussian1 miss 2", n, law_g1, false, 0, 2026122201ULL + n, sink, 2);
    bench_law("mvgaussian2 miss 1", n, law_g2, false, 0, 2026122202ULL + n, sink, 1);
    bench_law("mvgaussian2 miss 2", n, law_g2, false, 0, 2026122202ULL + n, sink, 2);
    bench_law("mvstudent_t1 miss 1", n, law_t1, true, 0, 2026122203ULL + n, sink, 1);
    bench_law("mvgaussian1+link", n, law_g1, false, 4, 2026122204ULL + n, sink);
#ifdef LAPLACE_BENCH_FORMULA
    bench_law("mvgaussian1+exp", n, law_g1, false, 1, 2026122205ULL + n, sink);
    bench_law("mvgaussian1+loading", n, law_g1, false, 2, 2026122206ULL + n, sink);
#endif
    bench_law("mvgaussian1+smooth", n, law_g1, false, 3, 2026122207ULL + n, sink);
  }
  if (sink == 1e300) std::printf("sink %.3e\n", sink);
  return 0;
}
