// Speed of unit-level derivatives (mv_unit_kernel and mv_unit_block_kernel) and
// mv_unit_expected_info for mvgaussian1, mvgaussian2, mvstudent_t1,
// mvstudent_t2, mvpowerexp1, mvpowerexp2, multinomial and dirichlet on the
// default execution space, in ns per unit (best of 5 repetitions of at least
// 0.1 s).
//
//   distrib_mv_unit [--kokkos-num-threads=n]
#include <laplace/distrib/dirichlet.hpp>
#include <laplace/distrib/multinomial.hpp>
#include <laplace/distrib/multivariate_unit.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvgaussian2.hpp>
#include <laplace/distrib/mvpowerexp1.hpp>
#include <laplace/distrib/mvpowerexp2.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/distrib/mvstudent_t2.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
using log_chol = lp::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
using Exec = Kokkos::DefaultExecutionSpace;
using Mat = Kokkos::View<double**, Kokkos::LayoutRight>;

template <class Kernel>
double time_order(const Kernel& kern, const Mat& y, const Mat& par, int order, double& sink) {
  const int n = int(y.extent(0));
  const int P = kern.param_size();
  const int w_sz = kern.scratch_size(order, 0);
  Mat work("work", n, w_sz);
  Mat g_buf("g", n, order >= 1 ? P : 1);
  Mat H_buf("H", n, order >= 2 ? P * P : 1);

  double best = 1e300;
  for (int rep = 0; rep < 5; ++rep) {
    int iters = 0;
    Kokkos::fence();
    const auto t0 = std::chrono::steady_clock::now();
    double elapsed = 0.0;
    do {
      double part = 0.0;
      Kokkos::parallel_reduce(
          "mv_unit_order", Kokkos::RangePolicy<Exec>(0, n),
          KOKKOS_LAMBDA(int i, double& acc) {
            const auto u = kern.prepare(&y(i, 0), &par(i, 0), order, 0, &work(i, 0));
            double s = kern.value(u);
            if (order >= 1) {
              kern.d1(u, &g_buf(i, 0));
              s += g_buf(i, 0);
            }
            if (order >= 2) {
              kern.d2(u, &H_buf(i, 0));
              s += H_buf(i, 0);
            }
            acc += s;
          },
          part);
      Kokkos::fence();
      sink += part;
      ++iters;
      elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    } while (elapsed < 0.1);
    best = std::min(best, elapsed * 1e9 / (double(iters) * n));
  }
  return best;
}

template <class Kernel>
double time_c34(const Kernel& kern, const Mat& y, const Mat& par, const Mat& M, const Mat& xi, int A, double& sink) {
  const int n = int(y.extent(0));
  const int P = kern.param_size();
  const int nAB = A * (A + 1) / 2;
  const int w_sz = kern.scratch_size(4, A);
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
          "mv_unit_c34", Kokkos::RangePolicy<Exec>(0, n),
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
    best = std::min(best, elapsed * 1e9 / (double(iters) * n));
  }
  return best;
}

template <class Distrib>
double time_info(const Distrib& law, const Mat& par, int P, double& sink) {
  const int n = int(par.extent(0));
  const int w_sz = ld::mv_unit_expected_info_scratch_size(law);
  Mat work("work", n, w_sz);
  Mat I_buf("I", n, P * P);

  double best = 1e300;
  for (int rep = 0; rep < 5; ++rep) {
    int iters = 0;
    Kokkos::fence();
    const auto t0 = std::chrono::steady_clock::now();
    double elapsed = 0.0;
    do {
      double part = 0.0;
      Kokkos::parallel_reduce(
          "mv_unit_info", Kokkos::RangePolicy<Exec>(0, n),
          KOKKOS_LAMBDA(int i, double& acc) {
            ld::mv_unit_expected_info(law, &par(i, 0), &I_buf(i, 0), &work(i, 0));
            acc += I_buf(i, 0);
          },
          part);
      Kokkos::fence();
      sink += part;
      ++iters;
      elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    } while (elapsed < 0.1);
    best = std::min(best, elapsed * 1e9 / (double(iters) * n));
  }
  return best;
}

void fill_inputs(int d, int P, int n, bool has_shape, std::uint64_t seed, Mat& y, Mat& par, Mat& M, Mat& xi1,
                 Mat& xi2, double shape_scale = 1.0) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_real_distribution<double> ud(3.0, 10.0);

  auto hy = Kokkos::create_mirror_view(y);
  auto hp = Kokkos::create_mirror_view(par);
  auto hM = Kokkos::create_mirror_view(M);
  auto hxi1 = Kokkos::create_mirror_view(xi1);
  auto hxi2 = Kokkos::create_mirror_view(xi2);

  std::vector<double> B(std::size_t(P) * P);
  const double inv_s = 1.0 / std::sqrt(double(P));
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < d; ++k) {
      hy(i, k) = nd(rng);
      hp(i, k) = nd(rng);
    }
    int pos = d;
    for (int r = 0; r < d; ++r) {
      for (int j = 0; j <= r; ++j) {
        hp(i, pos++) = (r == j ? 0.2 : 0.3) * nd(rng);
      }
    }
    double nu = 1.0;
    if (has_shape) {
      nu = ud(rng) * shape_scale;
      hp(i, pos) = nu;
    }

    for (double& v : B) v = nd(rng) * inv_s;
    for (int r = 0; r < P; ++r) {
      const double sr = (has_shape && r == P - 1) ? nu : 1.0;
      for (int c = r; c < P; ++c) {
        const double sc = (has_shape && c == P - 1) ? nu : 1.0;
        double s = 0.0;
        for (int k = 0; k < P; ++k) {
          const double sgn = (k >= P - 2) ? -1.0 : 1.0;
          s += B[std::size_t(r) * P + k] * sgn * B[std::size_t(c) * P + k];
        }
        hM(i, r * P + c) = hM(i, c * P + r) = sr * s * sc;
      }
    }
    for (int k = 0; k < P; ++k) {
      const double sk = (has_shape && k == P - 1) ? nu : 1.0;
      hxi1(i, k) = nd(rng) * sk;
      hxi2(i, k) = nd(rng) * sk;
      hxi2(i, P + k) = nd(rng) * sk;
    }
  }
  Kokkos::deep_copy(y, hy);
  Kokkos::deep_copy(par, hp);
  Kokkos::deep_copy(M, hM);
  Kokkos::deep_copy(xi1, hxi1);
  Kokkos::deep_copy(xi2, hxi2);
}

template <class Distrib>
void run_law(const char* name, bool has_shape, std::uint64_t seed_base, double& sink, double shape_scale = 1.0) {
  for (int d : {2, 3, 4, 6}) {
    const Distrib law{log_chol(d)};
    const ld::mv_unit_kernel<Distrib> kern(law);
    const int P = kern.param_size();
    const int n = d <= 4 ? 2000 : 300;

    Mat y("y", n, d), par("par", n, P), M("M", n, P * P), xi1("xi1", n, P), xi2("xi2", n, 2 * P);
    fill_inputs(d, P, n, has_shape, seed_base + std::uint64_t(d), y, par, M, xi1, xi2, shape_scale);

    const double o0 = time_order(kern, y, par, 0, sink);
    const double o1 = time_order(kern, y, par, 1, sink);
    const double o2 = time_order(kern, y, par, 2, sink);
    const double c1 = time_c34(kern, y, par, M, xi1, 1, sink);
    const double c2 = time_c34(kern, y, par, M, xi2, 2, sink);
    double inf = std::nan("");  // the power exponential declares no expected information
    if constexpr (ld::mv_unit_has_expected_info<Distrib>) inf = time_info(law, par, P, sink);
    std::printf("%-13s %-6s %2d %3d %4d | %9.1f %9.1f %9.1f %10.1f %10.1f %9.1f\n", name, "kernel", d, P, n, o0, o1,
                o2, c1, c2, inf);
    std::fflush(stdout);

    if (d == 2 || d == 4) {
      const ld::mv_unit_block_kernel<Distrib> blk{law};
      const int nb = 20;
      Mat yb("yb", nb, d), parb("parb", nb, P), Mb("Mb", nb, P * P), xi1b("xi1b", nb, P), xi2b("xi2b", nb, 2 * P);
      fill_inputs(d, P, nb, has_shape, seed_base + 100ULL + std::uint64_t(d), yb, parb, Mb, xi1b, xi2b, shape_scale);

      const double bo0 = time_order(blk, yb, parb, 0, sink);
      const double bo1 = time_order(blk, yb, parb, 1, sink);
      const double bo2 = time_order(blk, yb, parb, 2, sink);
      const double bc1 = time_c34(blk, yb, parb, Mb, xi1b, 1, sink);
      const double bc2 = time_c34(blk, yb, parb, Mb, xi2b, 2, sink);
      std::printf("%-13s %-6s %2d %3d %4d | %9.1f %9.1f %9.1f %10.1f %10.1f %9s\n", name, "blocks", d, P, nb, bo0, bo1,
                  bo2, bc1, bc2, "-");
      std::fflush(stdout);
    }
  }
}

void fill_simplex_inputs(int c, int P, int n, bool is_dirichlet, double N_trials, std::uint64_t seed, Mat& y, Mat& par,
                         Mat& M, Mat& xi1, Mat& xi2) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_real_distribution<double> ud_phi(2.0, 20.0);
  std::uniform_real_distribution<double> ud_u(0.0, 1.0);

  auto hy = Kokkos::create_mirror_view(y);
  auto hp = Kokkos::create_mirror_view(par);
  auto hM = Kokkos::create_mirror_view(M);
  auto hxi1 = Kokkos::create_mirror_view(xi1);
  auto hxi2 = Kokkos::create_mirror_view(xi2);

  std::vector<double> B(std::size_t(P) * P);
  std::vector<double> mu(c);
  const double inv_s = 1.0 / std::sqrt(double(P));
  for (int i = 0; i < n; ++i) {
    double m_max = 0.0;
    for (int k = 0; k < c - 1; ++k) {
      hp(i, k) = nd(rng);
      if (hp(i, k) > m_max) m_max = hp(i, k);
    }
    double phi = 1.0;
    if (is_dirichlet) {
      phi = ud_phi(rng);
      hp(i, c - 1) = phi;
    }

    double s = 0.0;
    for (int j = 0; j < c; ++j) {
      mu[j] = std::exp((j < c - 1 ? hp(i, j) : 0.0) - m_max);
      s += mu[j];
    }
    for (int j = 0; j < c; ++j) mu[j] /= s;

    if (is_dirichlet) {
      for (;;) {
        double ys = 0.0;
        for (int j = 0; j < c; ++j) {
          std::gamma_distribution<double> gd(phi * mu[j], 1.0);
          hy(i, j) = gd(rng);
          ys += hy(i, j);
        }
        if (!(ys > 0.0)) continue;
        bool ok = true;
        for (int j = 0; j < c; ++j) {
          hy(i, j) /= ys;
          if (!(hy(i, j) > 0.0)) ok = false;
        }
        if (ok) break;
      }
    } else {
      for (int j = 0; j < c; ++j) hy(i, j) = 0.0;
      const int n_int = int(std::llround(N_trials));
      for (int t = 0; t < n_int; ++t) {
        const double u = ud_u(rng);
        double acc = 0.0;
        int j = 0;
        for (; j + 1 < c; ++j) {
          acc += mu[j];
          if (u <= acc) break;
        }
        hy(i, j) += 1.0;
      }
    }

    for (double& v : B) v = nd(rng) * inv_s;
    for (int r = 0; r < P; ++r) {
      const double sr = (is_dirichlet && r == P - 1) ? phi : 1.0;
      for (int col = r; col < P; ++col) {
        const double sc = (is_dirichlet && col == P - 1) ? phi : 1.0;
        double acc = 0.0;
        for (int k = 0; k < P; ++k) {
          const double sgn = (k >= P - 2) ? -1.0 : 1.0;
          acc += B[std::size_t(r) * P + k] * sgn * B[std::size_t(col) * P + k];
        }
        hM(i, r * P + col) = hM(i, col * P + r) = sr * acc * sc;
      }
    }
    for (int k = 0; k < P; ++k) {
      const double sk = (is_dirichlet && k == P - 1) ? phi : 1.0;
      hxi1(i, k) = nd(rng) * sk;
      hxi2(i, k) = nd(rng) * sk;
      hxi2(i, P + k) = nd(rng) * sk;
    }
  }
  Kokkos::deep_copy(y, hy);
  Kokkos::deep_copy(par, hp);
  Kokkos::deep_copy(M, hM);
  Kokkos::deep_copy(xi1, hxi1);
  Kokkos::deep_copy(xi2, hxi2);
}

template <class Distrib>
void run_simplex_law(const char* name, bool is_dirichlet, std::uint64_t seed_base, double& sink) {
  constexpr double N_trials = 50.0;
  for (int c : {3, 5}) {
    Distrib law{};
    if constexpr (Distrib::kind == ld::distrib_kind::continuous) {
      law = Distrib(c);
    } else {
      law = Distrib(c, N_trials);
    }
    const ld::mv_unit_kernel<Distrib> kern(law);
    const int P = kern.param_size();
    const int n = 2000;

    Mat y("y", n, c), par("par", n, P), M("M", n, P * P), xi1("xi1", n, P), xi2("xi2", n, 2 * P);
    fill_simplex_inputs(c, P, n, is_dirichlet, N_trials, seed_base + std::uint64_t(c), y, par, M, xi1, xi2);

    const double o0 = time_order(kern, y, par, 0, sink);
    const double o1 = time_order(kern, y, par, 1, sink);
    const double o2 = time_order(kern, y, par, 2, sink);
    const double c1 = time_c34(kern, y, par, M, xi1, 1, sink);
    const double c2 = time_c34(kern, y, par, M, xi2, 2, sink);
    std::printf("%-13s %-6s %2d %3d %4d | %9.1f %9.1f %9.1f %10.1f %10.1f %9s\n", name, "kernel", c, P, n, o0, o1, o2,
                c1, c2, "-");
    std::fflush(stdout);

    const ld::mv_unit_block_kernel<Distrib> blk{law};
    const int nb = 20;
    Mat yb("yb", nb, c), parb("parb", nb, P), Mb("Mb", nb, P * P), xi1b("xi1b", nb, P), xi2b("xi2b", nb, 2 * P);
    fill_simplex_inputs(c, P, nb, is_dirichlet, N_trials, seed_base + 100ULL + std::uint64_t(c), yb, parb, Mb, xi1b,
                        xi2b);

    const double bo0 = time_order(blk, yb, parb, 0, sink);
    const double bo1 = time_order(blk, yb, parb, 1, sink);
    const double bo2 = time_order(blk, yb, parb, 2, sink);
    const double bc1 = time_c34(blk, yb, parb, Mb, xi1b, 1, sink);
    const double bc2 = time_c34(blk, yb, parb, Mb, xi2b, 2, sink);
    std::printf("%-13s %-6s %2d %3d %4d | %9.1f %9.1f %9.1f %10.1f %10.1f %9s\n", name, "blocks", c, P, nb, bo0, bo1,
                bo2, bc1, bc2, "-");
    std::fflush(stdout);
  }
}

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  {
    double sink = 0.0;
    std::printf("# distrib_mv_unit (%s), ns/unit\n", Exec::name());
    std::printf("%-13s %-6s %2s %3s %4s | %9s %9s %9s %10s %10s %9s\n", "law", "route", "d", "P", "n", "ord0", "ord1",
                "ord2", "c34(A=1)", "c34(A=2)", "info");
    std::fflush(stdout);

    run_law<ld::mvgaussian1_distrib<log_chol>>("mvgaussian1", false, 1000ULL, sink);
    run_law<ld::mvgaussian2_distrib<log_chol>>("mvgaussian2", false, 2000ULL, sink);
    run_law<ld::mvstudent_t1_distrib<log_chol>>("mvstudent_t1", true, 3000ULL, sink);
    run_law<ld::mvstudent_t2_distrib<log_chol>>("mvstudent_t2", true, 4000ULL, sink);
    run_law<ld::mvpowerexp1_distrib<log_chol>>("mvpowerexp1", true, 7000ULL, sink, 0.25);
    run_law<ld::mvpowerexp2_distrib<log_chol>>("mvpowerexp2", true, 8000ULL, sink, 0.25);
    run_simplex_law<ld::multinomial_distrib>("multinomial", false, 5000ULL, sink);
    run_simplex_law<ld::dirichlet_distrib>("dirichlet", true, 6000ULL, sink);

    if (sink == 12345.6789) std::printf("%g\n", sink);
  }
  Kokkos::finalize();
  return 0;
}
