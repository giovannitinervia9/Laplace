// graph_pdmat: a p x p positive definite matrix M with unit diagonal and
// M_ij = 0 for every pair (i, j) that is not an edge of an undirected graph
// on 0..p-1 (p <= 16; interface in core.hpp).
//
// Parameters: one unconstrained parameter theta_(ij) per edge (i, j), i > j,
// ordered by rows of the strict lower triangle.
//
// Map: T is unit lower triangular with T_ij = theta_(ij) on an edge and
// T_ij = -sum_{l < j} T_il T_jl on a non-edge (filled row by row, column by
// column). With r_i = 1 + sum_{l < i} T_il^2 and L_ij = T_ij / sqrt(r_i),
// M = L L^T is positive definite with M_ii = 1 and M_ij = 0 on every non-edge,
// and every such matrix is reached once.
//
// Derivatives along a sorted tuple of K positions are carried over the 2^K
// subset masks using leibniz, sqrt_solve, div_solve and log_subtuple from
// bijector/coupled.hpp. M^-1 and its derivatives use detail_pdmat::generic_inverse.
#pragma once

#include <laplace/bijector/coupled.hpp>
#include <laplace/pdmat/core.hpp>
#include <laplace/pdmat/detail/from_matrix.hpp>

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace laplace::pdmat {

/// \ingroup pdmat
/// \brief Maximum matrix dimension supported by \ref graph_pdmat.
constexpr int graph_dim_capacity = 16;

/**
 * \ingroup pdmat
 * \brief Structured positive definite correlation matrix with zeros off an undirected graph.
 *
 * Maps one unconstrained parameter per edge of a graph on \f$\{0, \dots, p - 1\}\f$
 * (\f$1 \le p \le 16\f$) to a positive definite matrix \f$M(\theta)\f$ with unit diagonal
 * (\f$M_{ii} = 1\f$) and \f$M_{ij} = 0\f$ for every pair \f$(i, j)\f$ that is not an edge.
 *
 * The edge list is stored inline as a 128-bit mask so the structure is trivially copyable
 * into Kokkos device kernels.
 *
 * \see pdmat, pdmat_orders, pdmat_structure
 */
struct graph_pdmat : pdmat_orders<graph_pdmat> {
  /// \brief Matrix dimension \f$p\f$ (\f$1 \le p \le 16\f$).
  int dim = 1;
  /// \brief 128-bit mask of edges in the strict lower triangle: bit \f$i(i-1)/2 + j\f$ (\f$i > j\f$).
  unsigned long long edge_mask[2] = {0ULL, 0ULL};

  /// \brief Compile-time descriptor: \c true, diagonal entries are identically 1.
  static constexpr bool unit_diagonal = true;
  /// \brief Compile-time descriptor: \c false, inverse uses the generic route from the Cholesky factor.
  static constexpr bool closed_inverse = false;
  /// \brief Compile-time descriptor: \c true, exact closed-form Cholesky factor is implemented.
  static constexpr bool closed_factor = true;
  /// \brief Compile-time descriptor: \c false, no density or log-Jacobian is supplied.
  static constexpr bool has_density = false;

  /**
   * \ingroup pdmat
   * \brief Default constructor initializing a 1x1 graph with no edges.
   */
  graph_pdmat() = default;

  /**
   * \ingroup pdmat
   * \brief Constructs a graph-structured correlation matrix of dimension \p p with the given \p edges.
   *
   * Host-only constructor. Throws \c std::invalid_argument if \p p is outside \f$[1, 16]\f$,
   * if any vertex index is outside \f$[0, p - 1]\f$, if an edge is a self-loop (\f$i = j\f$),
   * or if an edge is listed more than once (in either order).
   *
   * \param p Matrix dimension (\f$1 \le p \le 16\f$).
   * \param edges List of undirected edges \f$(i, j)\f$.
   */
  graph_pdmat(int p, const std::vector<std::pair<int, int>>& edges) : dim(p) {
    if (p < 1 || p > graph_dim_capacity) {
      throw std::invalid_argument("graph_pdmat: dimension must be between 1 and 16");
    }
    for (const auto& e : edges) {
      int i = e.first;
      int j = e.second;
      if (i < 0 || i >= p || j < 0 || j >= p) {
        throw std::invalid_argument("graph_pdmat: edge vertex index out of range");
      }
      if (i == j) {
        throw std::invalid_argument("graph_pdmat: self-loop edge is not allowed");
      }
      if (i < j) {
        const int tmp = i;
        i = j;
        j = tmp;
      }
      const int b = i * (i - 1) / 2 + j;
      const unsigned long long bit = 1ULL << (b & 63);
      if (edge_mask[b >> 6] & bit) {
        throw std::invalid_argument("graph_pdmat: duplicate edge");
      }
      edge_mask[b >> 6] |= bit;
    }
  }

  /**
   * \ingroup pdmat
   * \brief Tests whether the undirected pair \f$(i, j)\f$ is an edge of the graph.
   *
   * \param i First vertex index.
   * \param j Second vertex index.
   * \return \c true if \f$(i, j)\f$ is an edge, \c false otherwise.
   */
  LAPLACE_HD bool has_edge(int i, int j) const {
    if (i == j) return false;
    if (i < j) {
      const int tmp = i;
      i = j;
      j = tmp;
    }
    if (j < 0 || i >= dim) return false;
    const int b = i * (i - 1) / 2 + j;
    return (edge_mask[b >> 6] & (1ULL << (b & 63))) != 0ULL;
  }

  /**
   * \ingroup pdmat
   * \brief Number of parameters \f$q\f$, equal to the number of edges in the graph.
   * \return Number of edges.
   */
  LAPLACE_HD int n_params() const { return popcount64(edge_mask[0]) + popcount64(edge_mask[1]); }

  /**
   * \ingroup pdmat
   * \brief Doubles of caller scratch buffer \c w required by any function of this structure.
   * \return Number of scratch doubles required.
   */
  LAPLACE_HD int scratch_size() const {
    return detail_pdmat::generic_inverse_scratch(dim) +
           (2 * packed_size(dim) + 2) * bijector::detail_coupled::max_masks;
  }

  /**
   * \ingroup pdmat
   * \brief Computes starting parameters \f$\theta\f$ from a target packed matrix \f$\hat{M}\f$.
   *
   * Host-only function. Forms the correlation matrix of \f$\hat{M}\f$, floors eigenvalues as
   * in \ref unstructured_pdmat, computes its lower Cholesky factor \f$A\f$, and sets
   * \f$\theta_{(ij)} = A_{ij} / A_{ii}\f$ on each edge \f$(i, j)\f$. Exact when \f$\hat{M}\f$
   * already has the graph's zero pattern.
   *
   * \param m_hat Target symmetric \f$p \times p\f$ matrix in packed lower-triangular storage.
   * \param theta Output array of \c n_params() doubles inside the domain.
   * \see matrix(), pdmat
   */
  void params_from_matrix(const double* m_hat, double* theta) const {
    namespace dp = detail_pdmat;
    std::vector<double> v = dp::correlation_of(dim, m_hat);
    if (dp::floor_eigenvalues(dim, v.data())) v = dp::correlation_of(dim, v.data());
    std::vector<double> A(packed_size(dim), 0.0);
    for (int j = 0; j < dim; ++j) {
      double s = v[packed_index(j, j)];
      for (int k = 0; k < j; ++k) s -= A[packed_index(j, k)] * A[packed_index(j, k)];
      A[packed_index(j, j)] = std::sqrt(s > 0.0 ? s : 1e-12);
      for (int i = j + 1; i < dim; ++i) {
        double t = v[packed_index(i, j)];
        for (int k = 0; k < j; ++k) t -= A[packed_index(i, k)] * A[packed_index(j, k)];
        A[packed_index(i, j)] = t / A[packed_index(j, j)];
      }
    }
    int pos = 0;
    for (int i = 1; i < dim; ++i)
      for (int j = 0; j < i; ++j)
        if (has_edge(i, j)) theta[pos++] = A[packed_index(i, j)] / A[packed_index(i, i)];
  }

  /**
   * \ingroup pdmat
   * \brief Evaluates the packed lower Cholesky factor \f$L(\theta)\f$.
   *
   * \param theta Array of \c n_params() parameters.
   * \param l Output buffer of at least \f$p(p + 1)/2\f$ doubles for packed lower triangle.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \see matrix(), inverse(), log_det(), cholesky_dk()
   */
  LAPLACE_HD void cholesky(const double* theta, double* l, double* w) const {
    double* T = w;
    fill_T0(theta, T);
    for (int i = 0; i < dim; ++i) {
      double sum2 = 0.0;
      for (int j = 0; j < i; ++j) {
        const double tij = T[packed_index(i, j)];
        sum2 += tij * tij;
      }
      const double inv_h = 1.0 / Kokkos::sqrt(1.0 + sum2);
      for (int j = 0; j < i; ++j) l[packed_index(i, j)] = T[packed_index(i, j)] * inv_h;
      l[packed_index(i, i)] = inv_h;
    }
  }

  /**
   * \ingroup pdmat
   * \brief Evaluates the packed correlation matrix \f$M(\theta) = L L^\top\f$.
   *
   * Diagonal entries are exact \f$1.0\f$ and non-edge entries are exact \f$0.0\f$.
   *
   * \param theta Array of \c n_params() parameters.
   * \param m Output buffer of at least \f$p(p + 1)/2\f$ doubles for packed lower triangle.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \see cholesky(), inverse(), log_det(), matrix_dk()
   */
  LAPLACE_HD void matrix(const double* theta, double* m, double* w) const {
    const int np = packed_size(dim);
    double* L = w;
    cholesky(theta, L, w + np);
    for (int i = 0; i < dim; ++i) {
      for (int j = 0; j < i; ++j) {
        if (!has_edge(i, j)) {
          m[packed_index(i, j)] = 0.0;
          continue;
        }
        double s = 0.0;
        for (int k = 0; k <= j; ++k) s += L[packed_index(i, k)] * L[packed_index(j, k)];
        m[packed_index(i, j)] = s;
      }
      m[packed_index(i, i)] = 1.0;
    }
  }

  /**
   * \ingroup pdmat
   * \brief Evaluates the log-determinant \f$\log \det M(\theta) = -\sum_i \log(1 + \sum_{l<i} T_{il}^2)\f$.
   *
   * \param theta Array of \c n_params() parameters.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return Log-determinant of \f$M(\theta)\f$.
   * \see matrix(), log_det_dk()
   */
  LAPLACE_HD double log_det(const double* theta, double* w) const {
    double* T = w;
    fill_T0(theta, T);
    double s = 0.0;
    for (int i = 1; i < dim; ++i) {
      double sum2 = 0.0;
      for (int l = 0; l < i; ++l) {
        const double til = T[packed_index(i, l)];
        sum2 += til * til;
      }
      s += Kokkos::log1p(sum2);
    }
    return -s;
  }

  /**
   * \ingroup pdmat
   * \brief Evaluates the packed inverse matrix \f$M^{-1}(\theta)\f$ via the generic Cholesky route.
   *
   * \param theta Array of \c n_params() parameters.
   * \param m Output buffer of at least \f$p(p + 1)/2\f$ doubles for packed lower triangle.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \see matrix(), cholesky(), log_det(), inverse_dk()
   */
  LAPLACE_HD void inverse(const double* theta, double* m, double* w) const {
    detail_pdmat::generic_inverse(*this, theta, m, w);
  }

  /**
   * \ingroup pdmat
   * \brief Partial derivative of the Cholesky factor \f$L(\theta)\f$ of order \f$K\f$.
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param theta Array of \c n_params() parameters.
   * \param idx Sorted tuple of \f$K\f$ parameter indices.
   * \param l Output buffer of at least \f$p(p + 1)/2\f$ doubles for packed lower triangle.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return \c true if computed; \c false when the graph has no edges.
   * \see cholesky(), pdmat_orders::cholesky_d1()
   */
  template <int K>
  LAPLACE_HD bool cholesky_dk(const double* theta, const int (&idx)[K], double* l, double* w) const {
    if (n_params() == 0) return false;
    namespace dc = bijector::detail_coupled;
    constexpr int F = (1 << K) - 1, M = dc::max_masks;
    const int np = packed_size(dim);
    double* T = w;
    double* L = T + np * M;
    double* r = L + np * M;
    double* h = r + M;
    fill_TL<K>(theta, idx, T, L, r, h);
    for (int e = 0; e < np; ++e) l[e] = L[e * M + F];
    return true;
  }

  /**
   * \ingroup pdmat
   * \brief Partial derivative of \f$M(\theta)\f$ of order \f$K\f$.
   *
   * Diagonal and non-edge entries are identically \f$0.0\f$.
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param theta Array of \c n_params() parameters.
   * \param idx Sorted tuple of \f$K\f$ parameter indices.
   * \param m Output buffer of at least \f$p(p + 1)/2\f$ doubles for packed lower triangle.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return \c true if computed; \c false when the graph has no edges.
   * \see matrix(), pdmat_orders::matrix_d1()
   */
  template <int K>
  LAPLACE_HD bool matrix_dk(const double* theta, const int (&idx)[K], double* m, double* w) const {
    if (n_params() == 0) return false;
    namespace dc = bijector::detail_coupled;
    constexpr int F = (1 << K) - 1, M = dc::max_masks;
    const int np = packed_size(dim);
    double* T = w;
    double* L = T + np * M;
    double* r = L + np * M;
    double* h = r + M;
    fill_TL<K>(theta, idx, T, L, r, h);
    for (int i = 0; i < dim; ++i) {
      for (int j = 0; j < i; ++j) {
        if (!has_edge(i, j)) {
          m[packed_index(i, j)] = 0.0;
          continue;
        }
        double s = 0.0;
        for (int k = 0; k <= j; ++k) s += dc::leibniz(L + packed_index(i, k) * M, L + packed_index(j, k) * M, F);
        m[packed_index(i, j)] = s;
      }
      m[packed_index(i, i)] = 0.0;
    }
    return true;
  }

  /**
   * \ingroup pdmat
   * \brief Partial derivative of \f$\log \det M(\theta)\f$ of order \f$K\f$.
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param theta Array of \c n_params() parameters.
   * \param idx Sorted tuple of \f$K\f$ parameter indices.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return Value of the derivative.
   * \see log_det(), pdmat_orders::log_det_d1()
   */
  template <int K>
  LAPLACE_HD double log_det_dk(const double* theta, const int (&idx)[K], double* w) const {
    if (n_params() == 0) return 0.0;
    namespace dc = bijector::detail_coupled;
    constexpr int NM = 1 << K, F = NM - 1, M = dc::max_masks;
    const int np = packed_size(dim);
    double* T = w;
    double* r = T + np * M;
    double* lr = r + M;
    fill_T<K>(theta, idx, T);
    double sum = 0.0;
    for (int i = 1; i < dim; ++i) {
      for (int S = 0; S < NM; ++S) {
        double s = S == 0 ? 1.0 : 0.0;
        for (int l = 0; l < i; ++l) {
          const double* til = T + packed_index(i, l) * M;
          s += dc::leibniz(til, til, S);
        }
        r[S] = s;
      }
      dc::log_subtuple<K>(r, lr);
      sum -= lr[F];
    }
    return sum;
  }

  /**
   * \ingroup pdmat
   * \brief Partial derivative of \f$M^{-1}(\theta)\f$ of order \f$K\f$ via the generic Cholesky route.
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param theta Array of \c n_params() parameters.
   * \param idx Sorted tuple of \f$K\f$ parameter indices.
   * \param m Output buffer of at least \f$p(p + 1)/2\f$ doubles for packed lower triangle.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return \c true if computed; \c false and buffer left untouched if structurally zero.
   * \see inverse(), pdmat_orders::inverse_d1()
   */
  template <int K>
  LAPLACE_HD bool inverse_dk(const double* theta, const int (&idx)[K], double* m, double* w) const {
    return detail_pdmat::generic_inverse_dk(*this, theta, idx, m, w);
  }

 private:
  LAPLACE_HD static int popcount64(unsigned long long x) {
    int c = 0;
    while (x) {
      x &= x - 1;
      ++c;
    }
    return c;
  }

  LAPLACE_HD void fill_T0(const double* theta, double* T) const {
    int pos = 0;
    for (int i = 0; i < dim; ++i) {
      for (int j = 0; j < i; ++j) {
        if (has_edge(i, j)) {
          T[packed_index(i, j)] = theta[pos++];
        } else {
          double s = 0.0;
          for (int l = 0; l < j; ++l) s += T[packed_index(i, l)] * T[packed_index(j, l)];
          T[packed_index(i, j)] = -s;
        }
      }
      T[packed_index(i, i)] = 1.0;
    }
  }

  template <int K>
  LAPLACE_HD void fill_T(const double* theta, const int (&idx)[K], double* T) const {
    namespace dc = bijector::detail_coupled;
    constexpr int NM = 1 << K, M = dc::max_masks;
    int pos = 0;
    for (int i = 0; i < dim; ++i) {
      for (int j = 0; j < i; ++j) {
        double* tij = T + packed_index(i, j) * M;
        if (has_edge(i, j)) {
          const int pidx = pos++;
          tij[0] = theta[pidx];
          for (int S = 1; S < NM; ++S) {
            if ((S & (S - 1)) == 0) {
              tij[S] = idx[dc::lowest_bit(S)] == pidx ? 1.0 : 0.0;
            } else {
              tij[S] = 0.0;
            }
          }
        } else {
          for (int S = 0; S < NM; ++S) {
            double s = 0.0;
            for (int l = 0; l < j; ++l) {
              s += dc::leibniz(T + packed_index(i, l) * M, T + packed_index(j, l) * M, S);
            }
            tij[S] = -s;
          }
        }
      }
      double* tii = T + packed_index(i, i) * M;
      tii[0] = 1.0;
      for (int S = 1; S < NM; ++S) tii[S] = 0.0;
    }
  }

  template <int K>
  LAPLACE_HD void fill_TL(const double* theta, const int (&idx)[K], double* T, double* L, double* r, double* h) const {
    namespace dc = bijector::detail_coupled;
    constexpr int NM = 1 << K, M = dc::max_masks;
    fill_T<K>(theta, idx, T);
    for (int i = 0; i < dim; ++i) {
      for (int S = 0; S < NM; ++S) {
        double s = S == 0 ? 1.0 : 0.0;
        for (int l = 0; l < i; ++l) {
          const double* til = T + packed_index(i, l) * M;
          s += dc::leibniz(til, til, S);
        }
        r[S] = s;
      }
      for (int S = 0; S < NM; ++S) dc::sqrt_solve(r, h, S);
      for (int j = 0; j <= i; ++j) {
        const double* tij = T + packed_index(i, j) * M;
        double* lij = L + packed_index(i, j) * M;
        for (int S = 0; S < NM; ++S) dc::div_solve(tij, h, lij, S);
      }
    }
  }
};

static_assert(pdmat_structure<graph_pdmat>);

}  // namespace laplace::pdmat
