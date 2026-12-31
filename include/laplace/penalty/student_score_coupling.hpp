// student_score_coupling<E>: multivariate Student t coupling on normal scores x in R^d
// for normal_score_penalty, with E = mvstudent_t1_distrib<S> or mvstudent_t2_distrib<S>.
//
// Each coordinate x_k is mapped to its Student score zeta_k = G(x_k, nu) = T_nu^-1(Phi(x_k)).
// The log-density of x under the Student t copula with scale or inverse-scale structure
// S(eta) and degrees of freedom nu > 0 is
//   l(x; eta, nu) = F(zeta; eta, nu) + sum_k log phi(x_k),
//   F(zeta; eta, nu) = log t_d(zeta; 0, S(eta), nu) - sum_k log t_1(zeta_k; 0, 1, nu).
//
// This is the density of the normal scores x, not of the Student scores zeta. So the change of variable from b to x, the
// criterion term of normal_score_penalty, has no nu in it: nu is all in l, directly and through every zeta_k.
//
// Hyperparameters are eta (the matrix structure parameters) followed by nu at index
// theta_size() - 1. Derivatives of l up to total order 4 (at most order 2 in (eta, nu))
// follow from the multivariate Faà di Bruno formula applied to F(G(x, nu); eta, nu) plus
// the standard normal log-density derivatives in x.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/generic_student_score.hpp>
#include <laplace/distrib/multivariate_core.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/distrib/mvstudent_t2.hpp>
#include <laplace/pdmat/core.hpp>

#include <type_traits>

namespace laplace::penalty {

namespace detail_student_score_coupling {

constexpr int max_order = 4;
constexpr double largest_score = 1e37;  // the fourth derivatives hold the eighth power of a score, which overflows above 3e38

// Place of d^(j+c) zeta / dx^j dnu^c among the 12 numbers of a coordinate (c = 0..2, j + c <= 4).
LAPLACE_HD constexpr int score_at(int j, int c) { return c * (11 - c) / 2 + j; }

// Call f(a, m) for every set partition of N positions (1 <= N <= 4), where a[p] is the
// block number of position p and m is the number of blocks (restricted growth strings).
template <int N, class F>
LAPLACE_HD void each_partition(const F& f) {
  static_assert(N >= 1 && N <= max_order, "each_partition requires 1 <= N <= 4");
  int a[4] = {0, 0, 0, 0};
  while (true) {
    int m = 0;
    for (int p = 0; p < N; ++p) m = a[p] + 1 > m ? a[p] + 1 : m;
    f(static_cast<const int*>(a), m);
    int i = N - 1;
    for (; i > 0; --i) {
      int top = 0;
      for (int p = 0; p < i; ++p) top = a[p] > top ? a[p] : top;
      if (a[i] <= top) {
        ++a[i];
        break;
      }
      a[i] = 0;
    }
    if (i == 0) return;
  }
}

// Total doubles to store symmetric tensors of orders 1 to 4 over dimension d.
LAPLACE_HD constexpr int tensors_size(int d) {
  return d + d * (d + 1) / 2 + d * (d + 1) * (d + 2) / 6 + d * (d + 1) * (d + 2) * (d + 3) / 24;
}

// Offset of the order-m tensor (1 <= m <= 4) inside a tensors_size(d) buffer.
LAPLACE_HD constexpr int tensor_at(int d, int m) {
  int off = 0;
  if (m >= 2) off += d;
  if (m >= 3) off += d * (d + 1) / 2;
  if (m >= 4) off += d * (d + 1) * (d + 2) / 6;
  return off;
}

// Entry of the order-m tensor at the m coordinates k[0..m-1] in any order.
LAPLACE_HD double entry(const double* tensors, int d, int m, const int* k) {
  int sorted[4];
  for (int i = 0; i < m; ++i) {
    const int v = k[i];
    int j = i;
    while (j > 0 && sorted[j - 1] > v) {
      sorted[j] = sorted[j - 1];
      --j;
    }
    sorted[j] = v;
  }
  return tensors[tensor_at(d, m) + distrib::detail_mv::block_position(d, m, sorted)];
}

template <class E>
struct is_student : std::false_type {};

template <class S>
struct is_student<distrib::mvstudent_t1_distrib<S>> : std::true_type {};

template <class S>
struct is_student<distrib::mvstudent_t2_distrib<S>> : std::true_type {};

// Extract d^(j+c) zeta / dx^j dnu^c for j + c == N and c <= 2 from the (mu, sigma, nu)
// tensor of order N of the Student score of standard normal.
template <int N>
LAPLACE_HD void store_score_order(const distrib::sym_tensor<3, N>& t, double* sk) {
  constexpr int max_c = N < 2 ? N : 2;
  for (int c = 0; c <= max_c; ++c) {
    const int j = N - c;
    int idx[N];
    for (int r = 0; r < j; ++r) idx[r] = 0;
    for (int r = j; r < N; ++r) idx[r] = 2;
    const double sign = (j % 2 == 0) ? 1.0 : -1.0;
    sk[score_at(j, c)] = sign * t[distrib::sym_tensor_position<3, N>(idx)];
  }
}

}  // namespace detail_student_score_coupling

/**
 * \ingroup penalty_normal_score
 * \brief Multivariate Student t coupling on normal scores \f$x \in \mathbb{R}^d\f$ for \ref normal_score_penalty.
 *
 * Maps each normal score \f$x_k\f$ to the Student score \f$\zeta_k = T_\nu^{-1}(\Phi(x_k))\f$ and evaluates
 * the copula-induced log-density
 * \f[
 *   \ell(x; \eta, \nu) = \log t_d(\zeta; 0, S(\eta), \nu) - \sum_{k=0}^{d-1} \log t_1(\zeta_k; 0, 1, \nu)
 *                        + \sum_{k=0}^{d-1} \log \phi(x_k),
 * \f]
 * together with its derivatives up to total order 4 (at most order 2 in \f$(\eta, \nu)\f$). Hyperparameters
 * are the matrix parameters \f$\eta\f$ followed by the degrees of freedom \f$\nu\f$ at index `theta_size() - 1`.
 *
 * \tparam E Proper multivariate Student t law (`distrib::mvstudent_t1_distrib<S>` or `distrib::mvstudent_t2_distrib<S>`).
 */
template <class E>
struct student_score_coupling {
  static_assert(detail_student_score_coupling::is_student<E>::value,
                "student_score_coupling: E must be mvstudent_t1_distrib<S> or mvstudent_t2_distrib<S>");

  /// Underlying multivariate Student t distribution.
  E law{};

  /// Normalization class: proper.
  static constexpr distrib::distrib_normalization normalization = distrib::distrib_normalization::proper;

  /// Default constructor.
  student_score_coupling() = default;
  /**
   * \brief Construct from a multivariate Student t distribution.
   * \param e Underlying multivariate Student t law.
   */
  LAPLACE_HD explicit student_score_coupling(const E& e) : law(e) {}

  /**
   * \brief Precomputed state at fixed \f$(\eta, \nu)\f$.
   */
  struct state_type {
    /// Precomputed state of the underlying multivariate Student t law.
    typename E::state_type law;
    /// Degrees of freedom \f$\nu > 0\f$.
    double nu;
  };

  /// \return Dimension \f$d\f$ of the normal score vector.
  LAPLACE_HD int dim() const { return law.dim(); }
  /// \return Number of coupling hyperparameters: \f$\eta\f$ followed by \f$\nu\f$.
  LAPLACE_HD int theta_size() const { return law.theta_size(); }
  /// \return Doubles of the state written by `theta_state()`.
  LAPLACE_HD int state_size() const { return law.state_size(); }
  /// \return Doubles of scratch `w` required by `logpdf()` and `logpdf_dy_dk()`.
  LAPLACE_HD int scratch_size() const {
    const int d = dim();
    return law.scratch_size() + 2 * d + detail_student_score_coupling::tensors_size(d);
  }
  /// \return Doubles needed to cache the Student scores and their derivatives for all coordinates (`12 * dim()`).
  LAPLACE_HD int score_size() const { return 12 * dim(); }

  /**
   * \brief Compute the coupling state at \f$(\eta, \nu)\f$.
   * \param theta Coupling parameters \f$\eta\f$ followed by \f$\nu\f$, length `theta_size()`.
   * \param w Caller workspace of at least `state_size() + scratch_size()` doubles.
   * \return Precomputed state.
   */
  LAPLACE_HD state_type theta_state(const double* theta, double* w) const {
    return state_type{law.theta_state(theta, w), theta[law.theta_size() - 1]};
  }

  /**
   * \brief Fill the cached Student scores and their derivatives up to total order `L` for every coordinate.
   *
   * For each coordinate \f$k\f$, writes into `s + 12 * k` the derivatives
   * \f$\partial^{j+c}\zeta_k / \partial x_k^j \partial\nu^c\f$ at `score_at(j, c)` for
   * \f$j + c \le L\f$ and \f$c \le 2\f$. When \f$|\zeta_k|\f$ exceeds `largest_score` or is
   * infinite, only \f$\zeta_k\f$ is written.
   *
   * \tparam L Maximum total derivative order (`0 <= L <= 4`).
   * \param st State from `theta_state()`.
   * \param x Normal score vector, length `dim()`.
   * \param s Output score buffer of `score_size()` doubles.
   */
  template <int L>
  LAPLACE_HD void fill_scores(const state_type& st, const double* x, double* s) const {
    static_assert(L >= 0 && L <= detail_student_score_coupling::max_order,
                  "student_score_coupling::fill_scores requires 0 <= L <= 4");
    const distrib::gaussian1_distrib g{0.0, 1.0};
    const int d = dim();
    for (int k = 0; k < d; ++k) {
      double* sk = s + 12 * k;
      const double z = distrib::distrib_student_score(g, x[k], st.nu);
      sk[0] = z;
      if (z != z) {
        for (int q = 1; q < 12; ++q) sk[q] = z;
        continue;
      }
      if (Kokkos::fabs(z) > detail_student_score_coupling::largest_score) continue;
      if constexpr (L >= 1) {
        const auto t1 = distrib::distrib_student_score_d1(g, x[k], st.nu, z);
        detail_student_score_coupling::store_score_order<1>(t1, sk);
        if constexpr (L >= 2) {
          const auto t2 = distrib::distrib_student_score_d2(g, x[k], st.nu, z, t1);
          detail_student_score_coupling::store_score_order<2>(t2, sk);
          if constexpr (L >= 3) {
            const auto t3 = distrib::distrib_student_score_d3(g, x[k], st.nu, z, t1, t2);
            detail_student_score_coupling::store_score_order<3>(t3, sk);
            if constexpr (L >= 4) {
              const auto t4 = distrib::distrib_student_score_d4(g, x[k], st.nu, z, t1, t2, t3);
              detail_student_score_coupling::store_score_order<4>(t4, sk);
            }
          }
        }
      }
    }
  }

  /**
   * \brief Test whether every cached Student score is within `largest_score` in magnitude.
   *
   * NaN counts as in range so that it propagates through subsequent evaluations.
   *
   * \param s Score buffer filled by `fill_scores()`.
   * \return `true` if no coordinate has \f$|\zeta_k| > 10^{37}\f$.
   */
  LAPLACE_HD bool in_range(const double* s) const {
    const int d = dim();
    for (int k = 0; k < d; ++k) {
      if (Kokkos::fabs(s[12 * k]) > detail_student_score_coupling::largest_score) return false;
    }
    return true;
  }

  /**
   * \brief Evaluate the log-density \f$\ell(x; \eta, \nu)\f$ of the normal scores.
   * \param st State from `theta_state()`.
   * \param x Normal score vector, length `dim()`.
   * \param s Score buffer filled by `fill_scores<0>()` (or higher).
   * \param w Scratch of `scratch_size()` doubles.
   * \return Log-density value.
   */
  LAPLACE_HD double logpdf(const state_type& st, const double* x, const double* s, double* w) const {
    constexpr double half_log_2pi = 0.91893853320467274178;
    const int d = dim();
    double* zeta = w + law.scratch_size();
    double* zeros = zeta + d;
    const distrib::student_t1_distrib t1{0.0, 1.0, st.nu};
    double sum = 0.0;
    for (int k = 0; k < d; ++k) {
      zeta[k] = s[12 * k];
      zeros[k] = 0.0;
      sum -= t1.logpdf(zeta[k]) + 0.5 * x[k] * x[k] + half_log_2pi;
    }
    return law.logpdf(st.law, zeta, zeros) + sum;
  }

  /**
   * \brief Evaluate derivatives of \f$\ell(x; \eta, \nu)\f$: order `J` in \f$x\f$ and order `K` in \f$(\eta, \nu)\f$ along ascending `idx`.
   *
   * Always writes `out` as one dense block over `dim()`, with tuples in the order of
   * `distrib::detail_mv::next_block_tuple(dim(), J, t)` starting from all zeros (`J = 0`: one scalar).
   *
   * \tparam J Derivative order in \f$x\f$ (\f$J \ge 0\f$).
   * \tparam K Derivative order in \f$(\eta, \nu)\f$ (\f$0 \le K \le 2\f$, \f$1 \le J + K \le 4\f$).
   * \param st State from `theta_state()`.
   * \param x Normal score vector, length `dim()`.
   * \param s Score buffer filled by `fill_scores<L>()` with \f$L \ge J + K\f$.
   * \param idx Ascending tuple of `K` coupling parameter indices (unused when `K == 0`).
   * \param out Output buffer of `distrib::sym_tensor_size(dim(), J)` doubles.
   * \param w Scratch of `scratch_size()` doubles.
   */
  template <int J, int K>
  LAPLACE_HD void logpdf_dy_dk(const state_type& st, const double* x, const double* s, const int* idx, double* out,
                               double* w) const {
    static_assert(J >= 0 && K >= 0 && K <= 2 && J + K >= 1 && J + K <= detail_student_score_coupling::max_order,
                  "student_score_coupling::logpdf_dy_dk requires 0 <= K <= 2 and 1 <= J + K <= 4");
    const int d = dim();
    const int n_out = distrib::sym_tensor_size(d, J);
    for (int i = 0; i < n_out; ++i) out[i] = 0.0;

    double* zeta = w + law.scratch_size();
    double* zeros = zeta + d;
    double* tensors = zeros + d;
    for (int k = 0; k < d; ++k) {
      zeta[k] = s[12 * k];
      zeros[k] = 0.0;
    }

    const int nu_at = theta_size() - 1;
    constexpr int n_masks = 1 << K;
    for (int mask = 0; mask < n_masks; ++mask) {
      bool valid = true;
      int direct[K > 0 ? K : 1] = {};
      int kd = 0;
      if constexpr (K > 0) {
        for (int r = 0; r < K; ++r) {
          if ((mask & (1 << r)) != 0) {
            direct[kd++] = idx[r];
          } else if (idx[r] != nu_at) {
            valid = false;
            break;
          }
        }
      }
      if (!valid) continue;

      if (kd == 0) {
        add_direct<J, K, 0>(st, s, zeta, zeros, direct, out, tensors, w);
      } else if constexpr (K >= 1) {
        if (kd == 1) {
          add_direct<J, K, 1>(st, s, zeta, zeros, direct, out, tensors, w);
        } else if constexpr (K >= 2) {
          add_direct<J, K, 2>(st, s, zeta, zeros, direct, out, tensors, w);
        }
      }
    }

    if constexpr (K == 0 && J == 1) {
      for (int k = 0; k < d; ++k) out[k] -= x[k];
    } else if constexpr (K == 0 && J == 2) {
      for (int k = 0; k < d; ++k) out[pdmat::packed_index(k, k)] -= 1.0;
    }
  }

 private:
  template <int M, int N, int KD>
  LAPLACE_HD void fill_F_tensors(const state_type& st, const double* zeta, const double* zeros, const int* direct,
                                 bool all_nu, double* tensors, double* w) const {
    const int d = dim();
    double* tm = tensors + detail_student_score_coupling::tensor_at(d, M);
    if (!law.template logpdf_dy_dk<M, KD>(st.law, zeta, zeros, direct, tm, w)) {
      const int sz = distrib::sym_tensor_size(d, M);
      for (int i = 0; i < sz; ++i) tm[i] = 0.0;
    }
    if (all_nu) {
      const distrib::student_t1_distrib t1{0.0, 1.0, st.nu};
      constexpr int nu_pos = distrib::sym_tensor_size(3, KD) - 1;
      for (int k = 0; k < d; ++k) {
        int diag[M];
        for (int r = 0; r < M; ++r) diag[r] = k;
        tm[distrib::detail_mv::block_position(d, M, diag)] -= t1.template logpdf_dy_dk<M, KD>(zeta[k])[nu_pos];
      }
    }
    if constexpr (M < N) {
      fill_F_tensors<M + 1, N, KD>(st, zeta, zeros, direct, all_nu, tensors, w);
    }
  }

  template <int J, int K, int KD>
  LAPLACE_HD void add_direct(const state_type& st, const double* s, const double* zeta, const double* zeros,
                             const int* direct, double* out, double* tensors, double* w) const {
    constexpr int N = J + K - KD;
    const int d = dim();
    const int nu_at = theta_size() - 1;
    bool all_nu = true;
    for (int r = 0; r < KD; ++r) {
      if (direct[r] != nu_at) all_nu = false;
    }

    if constexpr (N == 0) {
      double v = 0.0;
      if (law.template logpdf_dk<K>(st.law, zeta, zeros, direct, &v, w)) {
        out[0] += v;
      }
      if (all_nu) {
        const distrib::student_t1_distrib t1{0.0, 1.0, st.nu};
        constexpr int nu_pos = distrib::sym_tensor_size(3, K) - 1;
        for (int k = 0; k < d; ++k) {
          out[0] -= t1.template logpdf_dk<K>(zeta[k])[nu_pos];
        }
      }
    } else {
      fill_F_tensors<1, N, KD>(st, zeta, zeros, direct, all_nu, tensors, w);

      auto eval_tuple = [&](const int* t_coords) -> double {
        double acc = 0.0;
        detail_student_score_coupling::each_partition<N>([&](const int* a, int m) {
          int kb[4] = {-1, -1, -1, -1};
          int jb[4] = {0, 0, 0, 0};
          int cb[4] = {0, 0, 0, 0};
          for (int p = 0; p < N; ++p) {
            const int b = a[p];
            if constexpr (J > 0) {
              if (p < J) {
                const int coord = t_coords[p];
                if (kb[b] < 0) {
                  kb[b] = coord;
                } else if (kb[b] != coord) {
                  return;
                }
                ++jb[b];
                continue;
              }
            }
            ++cb[b];
          }

          double fixed_prod = 1.0;
          int free_block[2] = {-1, -1};
          int n_free = 0;
          for (int b = 0; b < m; ++b) {
            if (jb[b] > 0) {
              fixed_prod *= s[12 * kb[b] + detail_student_score_coupling::score_at(jb[b], cb[b])];
            } else {
              free_block[n_free++] = b;
            }
          }

          if (n_free == 0) {
            acc += detail_student_score_coupling::entry(tensors, d, m, kb) * fixed_prod;
          } else if (n_free == 1) {
            const int f0 = free_block[0];
            const int sc0 = detail_student_score_coupling::score_at(0, cb[f0]);
            for (int u = 0; u < d; ++u) {
              kb[f0] = u;
              acc += detail_student_score_coupling::entry(tensors, d, m, kb) * fixed_prod * s[12 * u + sc0];
            }
          } else {
            const int f0 = free_block[0];
            const int f1 = free_block[1];
            const int sc0 = detail_student_score_coupling::score_at(0, cb[f0]);
            const int sc1 = detail_student_score_coupling::score_at(0, cb[f1]);
            for (int u = 0; u < d; ++u) {
              kb[f0] = u;
              const double pu = fixed_prod * s[12 * u + sc0];
              for (int v = 0; v < d; ++v) {
                kb[f1] = v;
                acc += detail_student_score_coupling::entry(tensors, d, m, kb) * pu * s[12 * v + sc1];
              }
            }
          }
        });
        return acc;
      };

      if constexpr (J == 0) {
        out[0] += eval_tuple(nullptr);
      } else {
        int t[J];
        for (int r = 0; r < J; ++r) t[r] = 0;
        int q = 0;
        do {
          out[q++] += eval_tuple(t);
        } while (distrib::detail_mv::next_block_tuple(d, J, t));
      }
    }
  }
};

}  // namespace laplace::penalty
