// Speed of unit-level derivatives for elliptical_copula_distrib compared with
// log_cholesky_map::fill, marginal evaluations alone, mv_unit_kernel<mvgaussian1>
// over log-Cholesky, and (for unstructured_corr) the general block kernel on
// unit_diagonal_scaled_pdmat, in ns per unit (best of 5 repetitions of >= 0.1 s).
//
//   distrib_copula_unit [--all] [--kokkos-num-threads=n]
#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/distrib/elliptical_copula.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/generic_normal_score.hpp>
#include <laplace/distrib/multivariate_unit.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/log_cholesky_map.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;

using log_chol = lp::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
using mvg_lc_law = ld::mvgaussian1_distrib<log_chol>;
using scaled_corr_law = ld::mvgaussian1_distrib<lp::unit_diagonal_scaled_pdmat<lp::unstructured_corr_pdmat>>;
using Exec = Kokkos::DefaultExecutionSpace;
using Vec = Kokkos::View<double*, Kokkos::LayoutRight>;
using Mat = Kokkos::View<double**, Kokkos::LayoutRight>;

template <class Kernel>
double time_kernel_ord2(const Kernel& kern, const Mat& y, const Mat& par, double& sink) {
  const int n = static_cast<int>(y.extent(0));
  const int P = kern.param_size();
  const int w_sz = std::max(1, kern.scratch_size(2, 0));
  Mat work("work", n, w_sz);
  Mat g_buf("g", n, P);
  Mat H_buf("H", n, P * P);

  double best = 1e300;
  for (int rep = 0; rep < 5; ++rep) {
    int iters = 0;
    Kokkos::fence();
    const auto t0 = std::chrono::steady_clock::now();
    double elapsed = 0.0;
    do {
      double part = 0.0;
      Kokkos::parallel_reduce(
          "copula_unit_ord2", Kokkos::RangePolicy<Exec>(0, n),
          KOKKOS_LAMBDA(int i, double& acc) {
            const auto u = kern.prepare(&y(i, 0), &par(i, 0), 2, 0, &work(i, 0));
            const double v = kern.value(u);
            kern.d1(u, &g_buf(i, 0));
            kern.d2(u, &H_buf(i, 0));
            acc += v + g_buf(i, 0) + H_buf(i, 0);
          },
          part);
      Kokkos::fence();
      sink += part;
      ++iters;
      elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    } while (elapsed < 0.1);
    best = std::min(best, elapsed * 1e9 / (static_cast<double>(iters) * n));
  }
  return best;
}

template <class Kernel>
double time_kernel_ord3(const Kernel& kern, const Mat& y, const Mat& par, const Mat& M, double& sink) {
  const int n = static_cast<int>(y.extent(0));
  const int P = kern.param_size();
  const int w_sz = std::max(1, kern.scratch_size(3, 0));
  Mat work("work", n, w_sz);
  Mat c3_buf("c3", n, P);

  double best = 1e300;
  for (int rep = 0; rep < 5; ++rep) {
    int iters = 0;
    Kokkos::fence();
    const auto t0 = std::chrono::steady_clock::now();
    double elapsed = 0.0;
    do {
      double part = 0.0;
      Kokkos::parallel_reduce(
          "copula_unit_ord3", Kokkos::RangePolicy<Exec>(0, n),
          KOKKOS_LAMBDA(int i, double& acc) {
            auto u = kern.prepare(&y(i, 0), &par(i, 0), 3, 0, &work(i, 0));
            kern.d3_contracted(u, &M(i, 0), &c3_buf(i, 0), nullptr);
            acc += c3_buf(i, 0);
          },
          part);
      Kokkos::fence();
      sink += part;
      ++iters;
      elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    } while (elapsed < 0.1);
    best = std::min(best, elapsed * 1e9 / (static_cast<double>(iters) * n));
  }
  return best;
}

template <class Kernel>
double time_kernel_ord4(const Kernel& kern, const Mat& y, const Mat& par, const Mat& M, const Mat& xi, double& sink) {
  constexpr int A = 2;
  constexpr int nAB = A * (A + 1) / 2;
  const int n = static_cast<int>(y.extent(0));
  const int P = kern.param_size();
  const int w_sz = std::max(1, kern.scratch_size(4, A));
  Mat work("work", n, w_sz);
  Mat c3_buf("c3", n, P);
  Mat C_buf("C", n, A * P * P);
  Mat n_buf("n", n, nAB);

  double best = 1e300;
  for (int rep = 0; rep < 5; ++rep) {
    int iters = 0;
    Kokkos::fence();
    const auto t0 = std::chrono::steady_clock::now();
    double elapsed = 0.0;
    do {
      double part = 0.0;
      Kokkos::parallel_reduce(
          "copula_unit_ord4", Kokkos::RangePolicy<Exec>(0, n),
          KOKKOS_LAMBDA(int i, double& acc) {
            auto u = kern.prepare(&y(i, 0), &par(i, 0), 4, A, &work(i, 0));
            kern.set_directions(u, &xi(i, 0));
            kern.d3_contracted(u, &M(i, 0), &c3_buf(i, 0), &C_buf(i, 0));
            kern.d4_contracted(u, &M(i, 0), &n_buf(i, 0));
            acc += c3_buf(i, 0) + C_buf(i, 0) + n_buf(i, 0);
          },
          part);
      Kokkos::fence();
      sink += part;
      ++iters;
      elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    } while (elapsed < 0.1);
    best = std::min(best, elapsed * 1e9 / (static_cast<double>(iters) * n));
  }
  return best;
}

template <class S>
double time_map_fill(const S& structure, const Vec& eta, int order, int n, double& sink) {
  const lp::log_cholesky_map<S> map(structure);
  const int t_sz = map.table_size(order);
  const int w_sz = std::max(1, map.scratch_size(order));
  Mat table("table", n, t_sz);
  Mat ws("ws", n, w_sz);

  double best = 1e300;
  for (int rep = 0; rep < 5; ++rep) {
    int iters = 0;
    Kokkos::fence();
    const auto t0 = std::chrono::steady_clock::now();
    double elapsed = 0.0;
    do {
      double part = 0.0;
      Kokkos::parallel_reduce(
          "copula_map_fill", Kokkos::RangePolicy<Exec>(0, n),
          KOKKOS_LAMBDA(int i, double& acc) {
            map.fill(eta.data(), order, &table(i, 0), &ws(i, 0));
            acc += table(i, 0) + table(i, t_sz - 1);
          },
          part);
      Kokkos::fence();
      sink += part;
      ++iters;
      elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    } while (elapsed < 0.1);
    best = std::min(best, elapsed * 1e9 / (static_cast<double>(iters) * n));
  }
  return best;
}

template <class Margin, int Order>
double time_margins(int d, const Mat& y, const Mat& par, double& sink) {
  const int n = static_cast<int>(y.extent(0));

  double best = 1e300;
  for (int rep = 0; rep < 5; ++rep) {
    int iters = 0;
    Kokkos::fence();
    const auto t0 = std::chrono::steady_clock::now();
    double elapsed = 0.0;
    do {
      double part = 0.0;
      Kokkos::parallel_reduce(
          "copula_margins", Kokkos::RangePolicy<Exec>(0, n),
          KOKKOS_LAMBDA(int i, double& acc) {
            double s = 0.0;
            for (int k = 0; k < d; ++k) {
              const Margin dk{par(i, 2 * k), par(i, 2 * k + 1)};
              const double yk = y(i, k);
              s += dk.logpdf(yk);
              const double zk = ld::distrib_normal_score(dk, yk);
              s += zk;
              const auto f1 = dk.template logpdf_dk<1>(yk);
              const auto z1 = ld::distrib_normal_score_d1(dk, yk, zk);
              s += f1[0] + z1[0];
              const auto f2 = dk.template logpdf_dk<2>(yk);
              const auto z2 = ld::distrib_normal_score_d2(dk, yk, zk, z1);
              s += f2[0] + z2[0];
              if constexpr (Order >= 3) {
                const auto f3 = dk.template logpdf_dk<3>(yk);
                const auto z3 = ld::distrib_normal_score_d3(dk, yk, zk, z1, z2);
                s += f3[0] + z3[0];
                if constexpr (Order >= 4) {
                  const auto f4 = dk.template logpdf_dk<4>(yk);
                  const auto z4 = ld::distrib_normal_score_d4(dk, yk, zk, z1, z2, z3);
                  s += f4[0] + z4[0];
                }
              }
            }
            acc += s;
          },
          part);
      Kokkos::fence();
      sink += part;
      ++iters;
      elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    } while (elapsed < 0.1);
    best = std::min(best, elapsed * 1e9 / (static_cast<double>(iters) * n));
  }
  return best;
}

void fill_M_xi(int P, int n, std::mt19937_64& rng, Mat& M, Mat& xi) {
  std::normal_distribution<double> nd(0.0, 1.0);
  auto hM = Kokkos::create_mirror_view(M);
  auto hxi = Kokkos::create_mirror_view(xi);
  std::vector<double> B(static_cast<std::size_t>(P) * P);
  const double inv_s = 1.0 / std::sqrt(static_cast<double>(P));
  for (int i = 0; i < n; ++i) {
    for (double& v : B) v = nd(rng) * inv_s;
    for (int r = 0; r < P; ++r) {
      for (int c = r; c < P; ++c) {
        double s = 0.0;
        for (int k = 0; k < P; ++k) {
          const double sgn = (k >= P - 2) ? -1.0 : 1.0;
          s += B[static_cast<std::size_t>(r) * P + k] * sgn * B[static_cast<std::size_t>(c) * P + k];
        }
        hM(i, r * P + c) = hM(i, c * P + r) = s;
      }
    }
    for (int k = 0; k < P; ++k) {
      hxi(i, k) = nd(rng);
      hxi(i, P + k) = nd(rng);
    }
  }
  Kokkos::deep_copy(M, hM);
  Kokkos::deep_copy(xi, hxi);
}

std::vector<double> make_common_eta(int q) {
  std::vector<double> eta(static_cast<std::size_t>(q));
  if (q == 1) {
    eta[0] = 0.4;
  } else {
    for (int k = 0; k < q; ++k) eta[static_cast<std::size_t>(k)] = 0.25 * std::sin(static_cast<double>(k + 1));
  }
  return eta;
}

template <class Margin>
void fill_copula_inputs(int d, int q, const std::vector<double>& eta, int n, std::uint64_t seed, Mat& y, Mat& par,
                        Mat& M, Mat& xi) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_real_distribution<double> u_sig(0.5, 2.0);
  std::uniform_real_distribution<double> u_mu(0.5, 3.0);
  std::uniform_real_distribution<double> u_phi(0.2, 1.5);

  auto hy = Kokkos::create_mirror_view(y);
  auto hp = Kokkos::create_mirror_view(par);
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < d; ++k) {
      if constexpr (std::is_same_v<Margin, ld::gaussian1_distrib>) {
        const double mu = nd(rng);
        const double sigma = u_sig(rng);
        hp(i, 2 * k) = mu;
        hp(i, 2 * k + 1) = sigma;
        hy(i, k) = mu + sigma * nd(rng);
      } else {
        const double mu = u_mu(rng);
        const double phi = u_phi(rng);
        hp(i, 2 * k) = mu;
        hp(i, 2 * k + 1) = phi;
        std::gamma_distribution<double> gd(1.0 / phi, mu * phi);
        hy(i, k) = std::max(1e-6, gd(rng));
      }
    }
    for (int k = 0; k < q; ++k) hp(i, 2 * d + k) = eta[static_cast<std::size_t>(k)];
  }
  Kokkos::deep_copy(y, hy);
  Kokkos::deep_copy(par, hp);
  fill_M_xi(2 * d + q, n, rng, M, xi);
}

void fill_mvg_lc_inputs(int d, int n, std::uint64_t seed, Mat& y, Mat& par, Mat& M, Mat& xi) {
  const int P = d + d * (d + 1) / 2;
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  auto hy = Kokkos::create_mirror_view(y);
  auto hp = Kokkos::create_mirror_view(par);
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < d; ++k) {
      hy(i, k) = nd(rng);
      hp(i, k) = nd(rng);
    }
    int pos = d;
    for (int r = 0; r < d; ++r) {
      for (int j = 0; j <= r; ++j) hp(i, pos++) = (r == j ? 0.2 : 0.3) * nd(rng);
    }
  }
  Kokkos::deep_copy(y, hy);
  Kokkos::deep_copy(par, hp);
  fill_M_xi(P, n, rng, M, xi);
}

void fill_scaled_corr_inputs(int d, const std::vector<double>& eta, int n, std::uint64_t seed, Mat& y, Mat& par,
                             Mat& M, Mat& xi) {
  const int q = static_cast<int>(eta.size());
  const int P = 2 * d + q;
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  auto hy = Kokkos::create_mirror_view(y);
  auto hp = Kokkos::create_mirror_view(par);
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < d; ++k) {
      hy(i, k) = nd(rng);
      hp(i, k) = nd(rng);
      hp(i, d + k) = 0.2 * nd(rng);
    }
    for (int k = 0; k < q; ++k) hp(i, 2 * d + k) = eta[static_cast<std::size_t>(k)];
  }
  Kokkos::deep_copy(y, hy);
  Kokkos::deep_copy(par, hp);
  fill_M_xi(P, n, rng, M, xi);
}

template <class S, class Margin>
void run_config(int d, const char* margin_name, const char* struct_name, bool run_all, std::uint64_t seed_base,
                double& sink) {
  constexpr int n = 2000;
  const S structure(d);
  const int q = structure.n_params();
  const std::vector<double> eta_host = make_common_eta(q);
  Vec eta_dev("eta", q);
  auto heta = Kokkos::create_mirror_view(eta_dev);
  for (int k = 0; k < q; ++k) heta(k) = eta_host[static_cast<std::size_t>(k)];
  Kokkos::deep_copy(eta_dev, heta);

  using Copula = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<S>, Margin>;
  std::vector<int> codes(static_cast<std::size_t>(d), 0);
  const Copula cop_law(structure, codes.data(), d, Margin{});
  const ld::mv_unit_kernel<Copula> cop_kern(cop_law);
  const int P = cop_kern.param_size();

  Mat y("y", n, d), par("par", n, P), M("M", n, P * P), xi("xi", n, 2 * P);
  fill_copula_inputs<Margin>(d, q, eta_host, n, seed_base, y, par, M, xi);

  const mvg_lc_law lc_law{log_chol(d)};
  const ld::mv_unit_kernel<mvg_lc_law> lc_kern(lc_law);
  const int P_lc = lc_kern.param_size();
  Mat y_lc("y_lc", n, d), par_lc("par_lc", n, P_lc), M_lc("M_lc", n, P_lc * P_lc), xi_lc("xi_lc", n, 2 * P_lc);
  fill_mvg_lc_inputs(d, n, seed_base + 100ULL, y_lc, par_lc, M_lc, xi_lc);

  constexpr bool is_unstructured_corr = std::is_same_v<S, lp::unstructured_corr_pdmat>;

  auto print_row = [&](int order, double t_cop, double t_map, double t_mar, double t_lc, double t_blk) {
    const double share = 100.0 * t_map / t_cop;
    if (t_blk >= 0.0) {
      std::printf("%3d %2d %-9s %-17s | %10.1f %9.1f %5.1f%% %10.1f %10.1f %11.1f\n", order, d, margin_name,
                  struct_name, t_cop, t_map, share, t_mar, t_lc, t_blk);
    } else {
      std::printf("%3d %2d %-9s %-17s | %10.1f %9.1f %5.1f%% %10.1f %10.1f %11s\n", order, d, margin_name,
                  struct_name, t_cop, t_map, share, t_mar, t_lc, "-");
    }
    std::fflush(stdout);
  };

  // Order 2: value, d1, d2
  {
    const double t_cop = time_kernel_ord2(cop_kern, y, par, sink);
    const double t_map = time_map_fill(structure, eta_dev, 2, n, sink);
    const double t_mar = time_margins<Margin, 2>(d, y, par, sink);
    const double t_lc = time_kernel_ord2(lc_kern, y_lc, par_lc, sink);
    double t_blk = -1.0;
    if constexpr (is_unstructured_corr) {
      const scaled_corr_law blk_law{lp::unit_diagonal_scaled_pdmat<lp::unstructured_corr_pdmat>(structure)};
      const ld::mv_unit_block_kernel<scaled_corr_law> blk_kern{blk_law};
      const int nb = (d == 2) ? n : 200;
      const int P_sc = blk_kern.param_size();
      Mat yb("yb", nb, d), parb("parb", nb, P_sc), Mb("Mb", nb, P_sc * P_sc), xib("xib", nb, 2 * P_sc);
      fill_scaled_corr_inputs(d, eta_host, nb, seed_base + 200ULL, yb, parb, Mb, xib);
      t_blk = time_kernel_ord2(blk_kern, yb, parb, sink);
    }
    print_row(2, t_cop, t_map, t_mar, t_lc, t_blk);
  }

  // Order 3: prepare(3, 0), d3_contracted (A = 0)
  {
    const double t_cop = time_kernel_ord3(cop_kern, y, par, M, sink);
    const double t_map = time_map_fill(structure, eta_dev, 3, n, sink);
    const double t_mar = time_margins<Margin, 3>(d, y, par, sink);
    const double t_lc = time_kernel_ord3(lc_kern, y_lc, par_lc, M_lc, sink);
    double t_blk = -1.0;
    if constexpr (is_unstructured_corr) {
      const scaled_corr_law blk_law{lp::unit_diagonal_scaled_pdmat<lp::unstructured_corr_pdmat>(structure)};
      const ld::mv_unit_block_kernel<scaled_corr_law> blk_kern{blk_law};
      const int nb = (d == 2) ? n : 50;
      const int P_sc = blk_kern.param_size();
      Mat yb("yb", nb, d), parb("parb", nb, P_sc), Mb("Mb", nb, P_sc * P_sc), xib("xib", nb, 2 * P_sc);
      fill_scaled_corr_inputs(d, eta_host, nb, seed_base + 300ULL, yb, parb, Mb, xib);
      t_blk = time_kernel_ord3(blk_kern, yb, parb, Mb, sink);
    }
    print_row(3, t_cop, t_map, t_mar, t_lc, t_blk);
  }

  // Order 4: prepare(4, 2), set_directions, d3_contracted, d4_contracted (A = 2)
  {
    const double t_cop = time_kernel_ord4(cop_kern, y, par, M, xi, sink);
    const double t_map = time_map_fill(structure, eta_dev, 4, n, sink);
    const double t_mar = time_margins<Margin, 4>(d, y, par, sink);
    const double t_lc = time_kernel_ord4(lc_kern, y_lc, par_lc, M_lc, xi_lc, sink);
    double t_blk = -1.0;
    if constexpr (is_unstructured_corr) {
      if (d < 4 || run_all) {
        const scaled_corr_law blk_law{lp::unit_diagonal_scaled_pdmat<lp::unstructured_corr_pdmat>(structure)};
        const ld::mv_unit_block_kernel<scaled_corr_law> blk_kern{blk_law};
        const int nb = (d == 2) ? 200 : 20;
        const int P_sc = blk_kern.param_size();
        Mat yb("yb", nb, d), parb("parb", nb, P_sc), Mb("Mb", nb, P_sc * P_sc), xib("xib", nb, 2 * P_sc);
        fill_scaled_corr_inputs(d, eta_host, nb, seed_base + 400ULL, yb, parb, Mb, xib);
        t_blk = time_kernel_ord4(blk_kern, yb, parb, Mb, xib, sink);
      }
    }
    print_row(4, t_cop, t_map, t_mar, t_lc, t_blk);
  }
}

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  {
    bool run_all = false;
    for (int i = 1; i < argc; ++i) {
      if (std::strcmp(argv[i], "--all") == 0) run_all = true;
    }

    double sink = 0.0;
    std::printf("# distrib_copula_unit (%s), ns/unit\n", Exec::name());
    std::printf("%3s %2s %-9s %-17s | %10s %9s %6s %10s %10s %11s\n", "ord", "d", "margins", "structure", "copula",
                "map", "map%", "margins", "mvg_lc", "block");
    std::fflush(stdout);

    for (int d : {2, 4, 8}) {
      run_config<lp::ar1_pdmat, ld::gaussian1_distrib>(d, "gaussian1", "ar1", run_all, 1000ULL + d, sink);
      run_config<lp::ar1_pdmat, ld::gamma1_distrib>(d, "gamma1", "ar1", run_all, 2000ULL + d, sink);
    }
    for (int d : {2, 4}) {
      run_config<lp::unstructured_corr_pdmat, ld::gaussian1_distrib>(d, "gaussian1", "unstructured_corr", run_all,
                                                                     3000ULL + d, sink);
      run_config<lp::unstructured_corr_pdmat, ld::gamma1_distrib>(d, "gamma1", "unstructured_corr", run_all,
                                                                  4000ULL + d, sink);
    }

    if (sink == 12345.6789) std::printf("%g\n", sink);
  }
  Kokkos::finalize();
  return 0;
}
