// Shared finite-difference checks for the vector-unit row and outer passes.
#pragma once

#include <doctest/doctest.h>

#include "vector_instances.hpp"
#include "vector_unit_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace vector_unit_test {

inline constexpr double fd_step = 1e-5;

// Checks consistency of value and gradient across row quantities, and compares
// gradient and observed information against central differences (Richardson once).
template <class D>
void check_rows_fd(const vector_case<D>& c, double bound_fd, double bound_exact) {
  const int N = c.model.n_coordinates();
  const auto av = run_vector_rows<D, le::row_quantity::value>(c.model, c.law, c.x);
  const auto ag = run_vector_rows<D, le::row_quantity::gradient>(c.model, c.law, c.x);
  const auto ah = run_vector_rows<D, le::row_quantity::observed_information>(c.model, c.law, c.x);

  const double err_vg = std::abs(ag.value - av.value) / std::max(1.0, std::abs(av.value));
  const double err_vh = std::abs(ah.value - av.value) / std::max(1.0, std::abs(av.value));
  const double err_gh = normwise_rel_error(ah.gradient, ag.gradient);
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

// Full trace sum_{r, c} Hi_{rc} H_{rc} from two vectors in the information layout.
inline double full_info_inner_product(const le::row_model& m, const std::vector<double>& hi,
                                      const std::vector<double>& info) {
  double sum = 0.0;
  for (std::size_t q = 0; q < m.information_row.size(); ++q) {
    const double mult = (m.information_row[q] == m.information_column[q]) ? 1.0 : 2.0;
    sum += mult * hi[q] * info[q];
  }
  return sum;
}

// Checks order-3 and order-4 outer passes against consistency identities and central differences.
template <class D>
void check_outer_fd(const vector_case<D>& c, std::uint64_t seed, double bound_fd, double bound_exact) {
  std::mt19937_64 rng(seed);
  const int N = c.model.n_coordinates();
  const int I = c.model.view.information_size;
  constexpr int nA = 2;
  const le::outer_pass_layout lo{N, nA, I};

  std::vector<double> hi(I);
  for (int q = 0; q < I; ++q) {
    hi[q] = (c.model.information_row[q] == c.model.information_column[q]) ? rand_uniform(rng, 0.2, 0.8)
                                                                          : rand_uniform(rng, -0.15, 0.15);
  }
  std::vector<double> V(static_cast<std::size_t>(nA) * N);
  for (int a = 0; a < nA; ++a)
    for (int j = 0; j < N; ++j) V[static_cast<std::size_t>(a) * N + j] = rand_uniform(rng, -0.5, 0.5);

  const std::vector<double> out3 = run_vector_outer<D, 3>(c.model, c.law, c.x, hi, V, 0);
  const std::vector<double> out4 = run_vector_outer<D, 4>(c.model, c.law, c.x, hi, V, nA);

  const std::vector<double> tau3(out3.begin(), out3.begin() + N);
  const std::vector<double> tau4(out4.begin(), out4.begin() + N);
  const double err_tau34 = normwise_rel_error(tau3, tau4);
  print_error(c.name, "tau_3_vs_4", err_tau34);
  CHECK_MESSAGE(err_tau34 <= bound_exact, c.name << " order 3 vs 4 tau error: " << err_tau34);

  // 1. tau_s against central difference in x_s of full_trace(Hi, H(x)), Richardson once.
  std::vector<double> tau_fd(N, 0.0);
  std::vector<double> xp = c.x, xm = c.x;
  for (int s = 0; s < N; ++s) {
    xp[s] = c.x[s] + fd_step;
    xm[s] = c.x[s] - fd_step;
    const double fp1 = full_info_inner_product(
        c.model, hi, run_vector_rows<D, le::row_quantity::observed_information>(c.model, c.law, xp).information);
    const double fm1 = full_info_inner_product(
        c.model, hi, run_vector_rows<D, le::row_quantity::observed_information>(c.model, c.law, xm).information);
    const double d1 = (fp1 - fm1) / (2.0 * fd_step);

    xp[s] = c.x[s] + 0.5 * fd_step;
    xm[s] = c.x[s] - 0.5 * fd_step;
    const double fp2 = full_info_inner_product(
        c.model, hi, run_vector_rows<D, le::row_quantity::observed_information>(c.model, c.law, xp).information);
    const double fm2 = full_info_inner_product(
        c.model, hi, run_vector_rows<D, le::row_quantity::observed_information>(c.model, c.law, xm).information);
    const double d2 = (fp2 - fm2) / fd_step;

    xp[s] = c.x[s];
    xm[s] = c.x[s];
    tau_fd[s] = (4.0 * d2 - d1) / 3.0;
  }
  const double err_tau = normwise_rel_error(tau4, tau_fd);
  print_error(c.name, "tau_fd", err_tau);
  CHECK_MESSAGE(err_tau <= bound_fd, c.name << " tau FD error: " << err_tau);

  // 2. T[v_a] against directional central difference of H(x) along v_a, Richardson once.
  std::vector<std::vector<double>> Tv_dense(nA);
  for (int a = 0; a < nA; ++a) {
    const int off = lo.third_direction(a);
    const std::vector<double> Tv_info(out4.begin() + off, out4.begin() + off + I);
    Tv_dense[a] = expand_information(c.model, Tv_info);

    std::vector<double> x1p(N), x1m(N), x2p(N), x2m(N);
    for (int j = 0; j < N; ++j) {
      const double vj = V[static_cast<std::size_t>(a) * N + j];
      x1p[j] = c.x[j] + fd_step * vj;
      x1m[j] = c.x[j] - fd_step * vj;
      x2p[j] = c.x[j] + 0.5 * fd_step * vj;
      x2m[j] = c.x[j] - 0.5 * fd_step * vj;
    }
    const auto Hp1 = run_vector_rows<D, le::row_quantity::observed_information>(c.model, c.law, x1p).information;
    const auto Hm1 = run_vector_rows<D, le::row_quantity::observed_information>(c.model, c.law, x1m).information;
    const auto Hp2 = run_vector_rows<D, le::row_quantity::observed_information>(c.model, c.law, x2p).information;
    const auto Hm2 = run_vector_rows<D, le::row_quantity::observed_information>(c.model, c.law, x2m).information;
    std::vector<double> Tv_fd_info(I);
    for (int q = 0; q < I; ++q) {
      const double d1 = (Hp1[q] - Hm1[q]) / (2.0 * fd_step);
      const double d2 = (Hp2[q] - Hm2[q]) / fd_step;
      Tv_fd_info[q] = (4.0 * d2 - d1) / 3.0;
    }
    const std::vector<double> Tv_fd = expand_information(c.model, Tv_fd_info);
    const double err_Tv = normwise_rel_error(Tv_dense[a], Tv_fd);
    print_error(c.name, "T[v_" + std::to_string(a) + "]_fd", err_Tv);
    CHECK_MESSAGE(err_Tv <= bound_fd, c.name << " T[v_" << a << "] FD error: " << err_Tv);
  }

  // 3. T[v_a, v_b] against T[v_a] * v_b.
  {
    int ab = 0;
    for (int a = 0; a < nA; ++a) {
      for (int b = a; b < nA; ++b, ++ab) {
        const int off = lo.third_pair(ab);
        const std::vector<double> Tvv(out4.begin() + off, out4.begin() + off + N);
        std::vector<double> Tvv_ref(N, 0.0);
        for (int r = 0; r < N; ++r) {
          double sum = 0.0;
          for (int k = 0; k < N; ++k) {
            sum += Tv_dense[a][static_cast<std::size_t>(r) * N + k] * V[static_cast<std::size_t>(b) * N + k];
          }
          Tvv_ref[r] = sum;
        }
        const double err_Tvv = normwise_rel_error(Tvv, Tvv_ref);
        print_error(c.name, "T[v_" + std::to_string(a) + ",v_" + std::to_string(b) + "]", err_Tvv);
        CHECK_MESSAGE(err_Tvv <= bound_exact, c.name << " T[v_" << a << ", v_" << b << "] error: " << err_Tvv);
      }
    }
  }

  // 4. q_ab against directional central difference along v_b of v_a' tau(x), Richardson once.
  {
    const int nAB = lo.n_pairs();
    std::vector<double> q_got(nAB), q_fd(nAB);
    int ab = 0;
    for (int a = 0; a < nA; ++a) {
      for (int b = a; b < nA; ++b, ++ab) {
        q_got[ab] = out4[lo.fourth_pair(ab)];
        std::vector<double> x1p(N), x1m(N), x2p(N), x2m(N);
        for (int j = 0; j < N; ++j) {
          const double vj = V[static_cast<std::size_t>(b) * N + j];
          x1p[j] = c.x[j] + fd_step * vj;
          x1m[j] = c.x[j] - fd_step * vj;
          x2p[j] = c.x[j] + 0.5 * fd_step * vj;
          x2m[j] = c.x[j] - 0.5 * fd_step * vj;
        }
        const auto tp1 = run_vector_outer<D, 3>(c.model, c.law, x1p, hi, V, 0);
        const auto tm1 = run_vector_outer<D, 3>(c.model, c.law, x1m, hi, V, 0);
        const auto tp2 = run_vector_outer<D, 3>(c.model, c.law, x2p, hi, V, 0);
        const auto tm2 = run_vector_outer<D, 3>(c.model, c.law, x2m, hi, V, 0);
        auto dot_va = [&](const std::vector<double>& tau) {
          double s = 0.0;
          for (int j = 0; j < N; ++j) s += V[static_cast<std::size_t>(a) * N + j] * tau[j];
          return s;
        };
        const double d1 = (dot_va(tp1) - dot_va(tm1)) / (2.0 * fd_step);
        const double d2 = (dot_va(tp2) - dot_va(tm2)) / fd_step;
        q_fd[ab] = (4.0 * d2 - d1) / 3.0;
      }
    }
    const double err_q = normwise_rel_error(q_got, q_fd);
    print_error(c.name, "q_ab_fd", err_q);
    CHECK_MESSAGE(err_q <= bound_fd, c.name << " q_ab FD error: " << err_q);
  }
}

}  // namespace vector_unit_test
