#pragma once

// The step types of the recursive engine (laplace::engine): functions of the
// lagged state, driving score, and coordinate inputs that advance a series
// state z_{t+1} = Phi(w_t). One function per derivative order, each computing
// only its own order.

#include <laplace/engine/pointwise_node.hpp>

#include <type_traits>

namespace laplace::engine {

/**
 * \ingroup engine_nodes_recursion
 * \brief Kind of a recursion step.
 *
 * Selects which recursion step type descriptor is used to advance the state along a series.
 * `gas` is the score-driven filter with one lag in the state and one in the score,
 * \f$\Phi(z, u, \kappa, \xi) = \kappa u + \xi z\f$.
 * `gas_pq` is the score-driven filter with \f$p\f$ lags of the score and \f$q\f$ of the state, in observer form
 * (gas_pq_step_type).
 * `gas_joint` is the joint score-driven filter over multiple levels and scores declared as a list of terms
 * (gas_joint_step_type).
 *
 * \see gas_step_type, gas_pq_step_type, gas_joint_step_type, library_step_types, visit_step_type(), declare_step(), \ref engine_nodes_recursion
 */
enum class recursion_step_kind : int { gas = 0, gas_pq = 1, gas_joint = 2 };

/**
 * \ingroup engine_nodes_recursion
 * \brief Step type descriptor for the one-lag score-driven filter \f$\Phi(z, u, \kappa, \xi) = \kappa u + \xi z\f$.
 *
 * Reads four inputs \f$w = (z, u, \kappa, \xi)\f$ in `w[0..3]` (state \f$z\f$, driving score \f$u\f$,
 * loading \f$\kappa\f$, persistence \f$\xi\f$) and provides its value and packed partial derivatives
 * of orders 1 to 5 in lexicographic order over the sorted index tuples \f$(i_1 \le \dots \le i_k)\f$,
 * with packed tensor sizes 4, 10, 20, 35, and 56. Orders 3 to 5 are identically zero.
 *
 * \see recursion_step_kind, library_step_types, node_declaration, node_input_declaration, \ref engine_nodes_recursion
 */
struct gas_step_type {
  /// Step kind tag matching `recursion_step_kind::gas`.
  static constexpr recursion_step_kind kind = recursion_step_kind::gas;
  /// Number of step inputs (`4`): \f$w = (z, u, \kappa, \xi)\f$ in this order.
  static constexpr int n_inputs = 4;
  /// Number of state variables (`1`): \f$z\f$ is a single scalar.
  static constexpr int n_states = 1;
  /// Number of model-coordinate inputs (`2`): \f$\kappa\f$ and \f$\xi\f$, read through their value indices.
  static constexpr int n_coordinate_inputs = 2;
  /// Number of state lags (`1`).
  static constexpr int lag = 1;
  /// Maximum derivative order implemented (`5`).
  static constexpr int max_order = 5;
  /// Highest derivative order with nonzero entries (`2`); orders 3 to 5 are identically zero.
  static constexpr int max_nonzero_order = 2;
  /// Locality of the step (`node_locality::recursive`).
  static constexpr node_locality locality = node_locality::recursive;

  /**
   * \ingroup engine_nodes_recursion
   * \brief Declares input `j` of the `gas` recursion step.
   *
   * Every input is `distrib::infinitely_smooth` with `node_kink_placement::none` and
   * `node_between_kinks::smooth`. Inputs `0` (\f$z\f$) and `1` (\f$u\f$) are `linear` because
   * for fixed coordinates the step is linear in the state and the score, while inputs `2`
   * (\f$\kappa\f$) and `3` (\f$\xi\f$) are `nonlinear`.
   *
   * \param j Zero-based input index (`0`, `1`, `2`, or `3`).
   * \return Input declaration for input `j`.
   */
  static node_input_declaration input_declaration(int j) {
    node_input_declaration d;
    // For fixed coordinates the step is linear in the state and the score.
    if (j == 0 || j == 1) d.linearity = node_linearity::linear;
    return d;
  }

  /**
   * \ingroup engine_nodes_recursion
   * \brief Evaluates \f$\Phi(z, u, \kappa, \xi) = \kappa u + \xi z\f$ at `w[0..3]`.
   * \param w Input array \f$(z, u, \kappa, \xi)\f$ of length 4.
   * \return Step value.
   */
  LAPLACE_HD static double value(const double* w) { return w[2] * w[1] + w[3] * w[0]; }

  /**
   * \ingroup engine_nodes_recursion
   * \brief Evaluates the first partial derivatives of \f$\Phi\f$ into `f[0..3]`.
   *
   * Writes \f$(\xi, \kappa, u, z)\f$ in the input order \f$(z, u, \kappa, \xi)\f$.
   *
   * \param w Input array \f$(z, u, \kappa, \xi)\f$ of length 4.
   * \param f Output array of length 4.
   */
  LAPLACE_HD static void d1(const double* w, double* f) {
    f[0] = w[3];
    f[1] = w[2];
    f[2] = w[1];
    f[3] = w[0];
  }

  /**
   * \ingroup engine_nodes_recursion
   * \brief Evaluates the packed second partial derivatives of \f$\Phi\f$ into `f[0..9]`.
   *
   * Entries follow the sorted pairs (0,0), (0,1), (0,2), (0,3), (1,1), (1,2), (1,3), (2,2), (2,3),
   * (3,3). Every entry is zero except (0,3) = 1 for \f$(z, \xi)\f$ and (1,2) = 1 for \f$(u, \kappa)\f$.
   * The first argument (the input array \f$w\f$) is unused.
   *
   * \param f Output array of length 10.
   */
  LAPLACE_HD static void d2(const double*, double* f) {
    for (int k = 0; k < detail_node::packed_size(4, 2); ++k) f[k] = 0.0;
    f[3] = 1.0;
    f[5] = 1.0;
  }

  /**
   * \ingroup engine_nodes_recursion
   * \brief Evaluates the packed third partial derivatives of \f$\Phi\f$ into `f[0..19]` (all zero).
   *
   * The first argument (the input array \f$w\f$) is unused.
   *
   * \param f Output array of length 20.
   */
  LAPLACE_HD static void d3(const double*, double* f) {
    for (int k = 0; k < detail_node::packed_size(4, 3); ++k) f[k] = 0.0;
  }

  /**
   * \ingroup engine_nodes_recursion
   * \brief Evaluates the packed fourth partial derivatives of \f$\Phi\f$ into `f[0..34]` (all zero).
   *
   * The first argument (the input array \f$w\f$) is unused.
   *
   * \param f Output array of length 35.
   */
  LAPLACE_HD static void d4(const double*, double* f) {
    for (int k = 0; k < detail_node::packed_size(4, 4); ++k) f[k] = 0.0;
  }

  /**
   * \ingroup engine_nodes_recursion
   * \brief Evaluates the packed fifth partial derivatives of \f$\Phi\f$ into `f[0..55]` (all zero).
   *
   * The first argument (the input array \f$w\f$) is unused.
   *
   * \param f Output array of length 56.
   */
  LAPLACE_HD static void d5(const double*, double* f) {
    for (int k = 0; k < detail_node::packed_size(4, 5); ++k) f[k] = 0.0;
  }
};

/**
 * \ingroup engine_nodes_recursion
 * \brief Step type descriptor for the score-driven filter with \f$p\f$ score lags and \f$q\f$ state lags in observer form.
 *
 * With \f$S = \max(p, q)\f$ states \f$z = (z_0, \dots, z_{S-1})\f$, driving score \f$u\f$, and coordinate inputs
 * \f$(\kappa_1, \dots, \kappa_p, \xi_1, \dots, \xi_q)\f$, reads \f$n_{\mathrm{in}} = S + 1 + p + q\f$ inputs in the
 * order \f$w = (z_0, \dots, z_{S-1}, u, \kappa_1, \dots, \kappa_p, \xi_1, \dots, \xi_q)\f$ and computes, for
 * \f$k = 0, \dots, S - 1\f$ (with \f$\kappa_{k+1} = 0\f$ for \f$k \ge p\f$, \f$\xi_{k+1} = 0\f$ for \f$k \ge q\f$,
 * and \f$z_S = 0\f$),
 * \f$\Phi_k(w) = \xi_{k+1} z_0 + z_{k+1} + \kappa_{k+1} u\f$.
 *
 * First partial derivatives are written densely as an \f$S \times n_{\mathrm{in}}\f$ row-major array, second partial
 * derivatives are given as a sparse list of nonzero entries, and orders 3 to 5 are identically zero.
 *
 * \see recursion_step_kind, library_step_types, node_declaration, node_input_declaration, \ref engine_nodes_recursion
 */
struct gas_pq_step_type {
  /// Step kind tag matching `recursion_step_kind::gas_pq`.
  static constexpr recursion_step_kind kind = recursion_step_kind::gas_pq;
  /// Maximum number of lags for \f$p\f$ and \f$q\f$, each in \f$[1, \mathrm{max\_lags}]\f$.
  static constexpr int max_lags = 4;
  /// Maximum state dimension \f$S = \max(p, q)\f$.
  static constexpr int max_states = 4;
  /// Maximum number of step inputs at the lag caps (\f$S + 1 + p + q \le 4 + 1 + 4 + 4\f$).
  static constexpr int n_inputs = 13;
  /// Maximum number of nonzero second partial derivatives (\f$p + q \le 2 S \le 8\f$).
  static constexpr int max_d2_entries = 8;
  /// Number of state lags (`1`).
  static constexpr int lag = 1;
  /// Maximum derivative order implemented (`5`).
  static constexpr int max_order = 5;
  /// Highest derivative order with nonzero entries (`2`); orders 3 to 5 are identically zero.
  static constexpr int max_nonzero_order = 2;
  /// Locality of the step (`node_locality::recursive`).
  static constexpr node_locality locality = node_locality::recursive;

  /**
   * \ingroup engine_nodes_recursion
   * \brief Declares input `j` of the `gas_pq` recursion step.
   *
   * Every input is `distrib::infinitely_smooth` with `node_kink_placement::none`, `node_between_kinks::smooth`,
   * and `node_linearity::linear` because the step is linear in each input when the others are held fixed.
   *
   * \param j Zero-based input index.
   * \return Input declaration for input `j`.
   */
  static node_input_declaration input_declaration(int j) {
    (void)j;
    node_input_declaration d;
    d.linearity = node_linearity::linear;
    return d;
  }

  /**
   * \ingroup engine_nodes_recursion
   * \brief Returns the state dimension \f$S = \max(p, q)\f$.
   * \param p Number of score lags, \f$1 \le p \le\f$ `max_lags`.
   * \param q Number of state lags, \f$1 \le q \le\f$ `max_lags`.
   * \return State dimension \f$S\f$.
   */
  LAPLACE_HD static int n_states(int p, int q) { return p > q ? p : q; }

  /**
   * \ingroup engine_nodes_recursion
   * \brief Returns the number of step inputs \f$S + 1 + p + q\f$.
   * \param p Number of score lags, \f$1 \le p \le\f$ `max_lags`.
   * \param q Number of state lags, \f$1 \le q \le\f$ `max_lags`.
   * \return Number of inputs \f$n_{\mathrm{in}}\f$.
   */
  LAPLACE_HD static int n_step_inputs(int p, int q) { return n_states(p, q) + 1 + p + q; }

  /**
   * \ingroup engine_nodes_recursion
   * \brief Evaluates \f$\Phi_k(w)\f$ for \f$k = 0, \dots, S - 1\f$ into `phi[0..S-1]`.
   * \param p Number of score lags.
   * \param q Number of state lags.
   * \param w Input array \f$(z_0, \dots, z_{S-1}, u, \kappa_1, \dots, \kappa_p, \xi_1, \dots, \xi_q)\f$.
   * \param phi Output array of length \f$S\f$.
   */
  LAPLACE_HD static void value(int p, int q, const double* w, double* phi) {
    const int S = n_states(p, q);
    for (int k = 0; k < S; ++k) {
      phi[k] = (k < q ? w[S + 1 + p + k] * w[0] : 0.0) + (k + 1 < S ? w[k + 1] : 0.0) +
               (k < p ? w[S + 1 + k] * w[S] : 0.0);
    }
  }

  /**
   * \ingroup engine_nodes_recursion
   * \brief Evaluates the first partial derivatives \f$\partial \Phi_k / \partial w_j\f$ into `f[k * n + j]`.
   *
   * Every entry of the \f$S \times n\f$ array (`n = n_step_inputs(p, q)`) is written, including zeros.
   *
   * \param p Number of score lags.
   * \param q Number of state lags.
   * \param w Input array of length \f$n\f$.
   * \param f Output array of length \f$S \cdot n\f$, row-major by output \f$k\f$.
   */
  LAPLACE_HD static void d1(int p, int q, const double* w, double* f) {
    const int S = n_states(p, q);
    const int n = n_step_inputs(p, q);
    for (int k = 0; k < S * n; ++k) f[k] = 0.0;
    for (int k = 0; k < S; ++k) {
      if (k < q) {
        f[k * n + 0] += w[S + 1 + p + k];
        f[k * n + S + 1 + p + k] = w[0];
      }
      if (k + 1 < S) f[k * n + k + 1] = 1.0;
      if (k < p) {
        f[k * n + S] = w[S + 1 + k];
        f[k * n + S + 1 + k] = w[S];
      }
    }
  }

  /**
   * \ingroup engine_nodes_recursion
   * \brief Writes the nonzero second partial derivatives of \f$\Phi\f$ as a sparse list of `(k, j, l, v)` with `j < l`.
   * \param p Number of score lags.
   * \param q Number of state lags.
   * \param k Output array of output component indices (length at least `max_d2_entries`).
   * \param j Output array of first input indices (length at least `max_d2_entries`).
   * \param l Output array of second input indices, `j[m] < l[m]` (length at least `max_d2_entries`).
   * \param v Output array of partial derivative values (length at least `max_d2_entries`).
   * \return Number of nonzero second partial entries written (`p + q`).
   */
  LAPLACE_HD static int d2_sparse(int p, int q, int* k, int* j, int* l, double* v) {
    const int S = n_states(p, q);
    int count = 0;
    for (int r = 0; r < S; ++r) {
      if (r < q) {
        k[count] = r;
        j[count] = 0;
        l[count] = S + 1 + p + r;
        v[count] = 1.0;
        ++count;
      }
      if (r < p) {
        k[count] = r;
        j[count] = S;
        l[count] = S + 1 + r;
        v[count] = 1.0;
        ++count;
      }
    }
    return count;
  }
};

/**
 * \ingroup engine_nodes_recursion
 * \brief The layout of a `gas_joint` step: levels, scores, and terms (see gas_joint_step_type).
 *
 * \see gas_joint_step_type, \ref engine_nodes_recursion
 */
struct joint_step_layout {
  int n_levels = 1, n_scores = 1, n_states = 1, n_terms = 0;
  int level_offset[4] = {0, 0, 0, 0};  ///< \f$o_k\f$: first state component of level \f$k\f$
  int level_states[4] = {1, 1, 1, 1};  ///< \f$S_k\f$: state components of level \f$k\f$
  int term_target[16] = {};            ///< target level of each term, in \f$[0, K)\f$
  int term_source_kind[16] = {};       ///< 0 for a level source, 1 for a score source
  int term_source[16] = {};            ///< source level or score index of each term
  int term_lag[16] = {};               ///< lag of each term, 1 to 8
};

/**
 * \ingroup engine_nodes_recursion
 * \brief Step type descriptor for the joint score-driven filter over multiple levels and scores.
 *
 * Declared by a joint_step_layout with \f$K\f$ levels (\f$1 \le K \le 4\f$), \f$n_u\f$ scores
 * (\f$K \le n_u \le 4\f$), \f$S = \sum_k S_k \le 8\f$ state components, and \f$n_\theta \le 16\f$ terms.
 * Reads \f$n_{\mathrm{in}} = S + n_u + n_\theta\f$ inputs in the order
 * \f$w = (z_0, \dots, z_{S-1}, u_0, \dots, u_{n_u - 1}, \theta_0, \dots, \theta_{n_\theta - 1})\f$
 * and computes, for each component \f$s = o_k + m\f$ (\f$0 \le m < S_k\f$),
 * \f$\Phi_s(w) = (\mathrm{LV}_s + \mathrm{SH}_s) + \mathrm{SC}_s\f$, where \f$\mathrm{LV}_s\f$ sums
 * \f$\theta_e z_{o_{\mathrm{source}}}\f$ over level-source terms targeting \f$s\f$, \f$\mathrm{SH}_s = z_{s+1}\f$
 * when \f$m + 1 < S_k\f$ (else 0), and \f$\mathrm{SC}_s\f$ sums \f$\theta_e u_{\mathrm{source}}\f$ over
 * score-source terms targeting \f$s\f$.
 *
 * First partial derivatives are written densely as an \f$S \times n_{\mathrm{in}}\f$ row-major array, second partial
 * derivatives are given as a sparse list of nonzero entries, and orders 3 to 5 are identically zero.
 *
 * \see joint_step_layout, recursion_step_kind, library_step_types, node_declaration, node_input_declaration, \ref engine_nodes_recursion
 */
struct gas_joint_step_type {
  /// Step kind tag matching `recursion_step_kind::gas_joint`.
  static constexpr recursion_step_kind kind = recursion_step_kind::gas_joint;
  /// Maximum number of filtered levels \f$K\f$.
  static constexpr int max_levels = 4;
  /// Maximum total state dimension \f$S = \sum_k S_k\f$.
  static constexpr int max_states = 8;
  /// Maximum number of coefficient terms \f$n_\theta\f$.
  static constexpr int max_terms = 16;
  /// Maximum number of step inputs at the caps (\f$S + n_u + n_\theta \le 8 + 4 + 16\f$).
  static constexpr int n_inputs = 28;
  /// Maximum number of nonzero second partial derivatives (\f$n_\theta \le 16\f$).
  static constexpr int max_d2_entries = 16;
  /// Number of state lags (`1`).
  static constexpr int lag = 1;
  /// Maximum derivative order implemented (`5`).
  static constexpr int max_order = 5;
  /// Highest derivative order with nonzero entries (`2`); orders 3 to 5 are identically zero.
  static constexpr int max_nonzero_order = 2;
  /// Locality of the step (`node_locality::recursive`).
  static constexpr node_locality locality = node_locality::recursive;

  /**
   * \ingroup engine_nodes_recursion
   * \brief Declares input `j` of the `gas_joint` recursion step.
   *
   * Every input is `distrib::infinitely_smooth` with `node_kink_placement::none`, `node_between_kinks::smooth`,
   * and `node_linearity::linear` because the step is linear in each input when the others are held fixed.
   *
   * \param j Zero-based input index.
   * \return Input declaration for input `j`.
   */
  static node_input_declaration input_declaration(int j) {
    (void)j;
    node_input_declaration d;
    d.linearity = node_linearity::linear;
    return d;
  }

  /**
   * \ingroup engine_nodes_recursion
   * \brief Returns the state dimension \f$S\f$ of layout `g`.
   * \param g Joint step layout.
   * \return State dimension \f$S\f$.
   */
  LAPLACE_HD static int n_states(const joint_step_layout& g) { return g.n_states; }

  /**
   * \ingroup engine_nodes_recursion
   * \brief Returns the number of step inputs \f$S + n_u + n_\theta\f$ of layout `g`.
   * \param g Joint step layout.
   * \return Number of inputs \f$n_{\mathrm{in}}\f$.
   */
  LAPLACE_HD static int n_step_inputs(const joint_step_layout& g) { return g.n_states + g.n_scores + g.n_terms; }

  /**
   * \ingroup engine_nodes_recursion
   * \brief Returns the state component index \f$o_{\mathrm{target}} + \mathrm{lag} - 1\f$ of term `e`.
   * \param g Joint step layout.
   * \param e Zero-based term index.
   * \return State component index in \f$[0, S)\f$.
   */
  LAPLACE_HD static int component(const joint_step_layout& g, int e) {
    return g.level_offset[g.term_target[e]] + g.term_lag[e] - 1;
  }

  /**
   * \ingroup engine_nodes_recursion
   * \brief Returns the step input index of the source of term `e`.
   * \param g Joint step layout.
   * \param e Zero-based term index.
   * \return Input index: \f$o_{\mathrm{source}}\f$ for a level source, \f$S + \mathrm{source}\f$ for a score source.
   */
  LAPLACE_HD static int source_input(const joint_step_layout& g, int e) {
    return g.term_source_kind[e] == 0 ? g.level_offset[g.term_source[e]] : g.n_states + g.term_source[e];
  }

  /**
   * \ingroup engine_nodes_recursion
   * \brief Returns the step input index \f$S + n_u + e\f$ of the coefficient of term `e`.
   * \param g Joint step layout.
   * \param e Zero-based term index.
   * \return Input index of \f$\theta_e\f$.
   */
  LAPLACE_HD static int coefficient_input(const joint_step_layout& g, int e) {
    return g.n_states + g.n_scores + e;
  }

  /**
   * \ingroup engine_nodes_recursion
   * \brief Evaluates \f$\Phi_s(w)\f$ for \f$s = 0, \dots, S - 1\f$ into `phi[0..S-1]`.
   * \param g Joint step layout.
   * \param w Input array \f$(z_0, \dots, z_{S-1}, u_0, \dots, u_{n_u - 1}, \theta_0, \dots, \theta_{n_\theta - 1})\f$.
   * \param phi Output array of length \f$S\f$.
   */
  LAPLACE_HD static void value(const joint_step_layout& g, const double* w, double* phi) {
    for (int k = 0; k < g.n_levels; ++k) {
      const int ok = g.level_offset[k];
      const int Sk = g.level_states[k];
      for (int m = 0; m < Sk; ++m) {
        const int s = ok + m;
        double lv = 0.0;
        for (int e = 0; e < g.n_terms; ++e) {
          if (g.term_source_kind[e] == 0 && component(g, e) == s) {
            lv += w[coefficient_input(g, e)] * w[source_input(g, e)];
          }
        }
        const double sh = m + 1 < Sk ? w[s + 1] : 0.0;
        double sc = 0.0;
        for (int e = 0; e < g.n_terms; ++e) {
          if (g.term_source_kind[e] == 1 && component(g, e) == s) {
            sc += w[coefficient_input(g, e)] * w[source_input(g, e)];
          }
        }
        phi[s] = (lv + sh) + sc;
      }
    }
  }

  /**
   * \ingroup engine_nodes_recursion
   * \brief Evaluates the first partial derivatives \f$\partial \Phi_s / \partial w_j\f$ into `f[s * n + j]`.
   *
   * Every entry of the \f$S \times n\f$ array (`n = n_step_inputs(g)`) is written, including zeros.
   *
   * \param g Joint step layout.
   * \param w Input array of length \f$n\f$.
   * \param f Output array of length \f$S \cdot n\f$, row-major by output \f$s\f$.
   */
  LAPLACE_HD static void d1(const joint_step_layout& g, const double* w, double* f) {
    const int S = g.n_states;
    const int n = n_step_inputs(g);
    for (int idx = 0; idx < S * n; ++idx) f[idx] = 0.0;
    for (int k = 0; k < g.n_levels; ++k) {
      const int ok = g.level_offset[k];
      const int Sk = g.level_states[k];
      for (int m = 0; m < Sk; ++m) {
        const int s = ok + m;
        for (int e = 0; e < g.n_terms; ++e) {
          if (g.term_source_kind[e] == 0 && component(g, e) == s) {
            const int si = source_input(g, e);
            const int ti = coefficient_input(g, e);
            f[s * n + si] += w[ti];
            f[s * n + ti] = w[si];
          }
        }
        if (m + 1 < Sk) f[s * n + s + 1] = 1.0;
        for (int e = 0; e < g.n_terms; ++e) {
          if (g.term_source_kind[e] == 1 && component(g, e) == s) {
            const int si = source_input(g, e);
            const int ti = coefficient_input(g, e);
            f[s * n + si] += w[ti];
            f[s * n + ti] = w[si];
          }
        }
      }
    }
  }

  /**
   * \ingroup engine_nodes_recursion
   * \brief Writes the nonzero second partial derivatives of \f$\Phi\f$ as a sparse list of `(k, j, l, v)` with `j < l`.
   * \param g Joint step layout.
   * \param k Output array of output component indices (length at least `max_d2_entries`).
   * \param j Output array of first input indices (length at least `max_d2_entries`).
   * \param l Output array of second input indices, `j[m] < l[m]` (length at least `max_d2_entries`).
   * \param v Output array of partial derivative values (length at least `max_d2_entries`).
   * \return Number of nonzero second partial entries written (`g.n_terms`).
   */
  LAPLACE_HD static int d2_sparse(const joint_step_layout& g, int* k, int* j, int* l, double* v) {
    const int S = g.n_states;
    int count = 0;
    for (int s = 0; s < S; ++s) {
      for (int e = 0; e < g.n_terms; ++e) {
        if (g.term_source_kind[e] == 0 && component(g, e) == s) {
          k[count] = s;
          j[count] = source_input(g, e);
          l[count] = coefficient_input(g, e);
          v[count] = 1.0;
          ++count;
        }
      }
      for (int e = 0; e < g.n_terms; ++e) {
        if (g.term_source_kind[e] == 1 && component(g, e) == s) {
          k[count] = s;
          j[count] = source_input(g, e);
          l[count] = coefficient_input(g, e);
          v[count] = 1.0;
          ++count;
        }
      }
    }
    return count;
  }
};

/**
 * \ingroup engine_nodes_recursion
 * \brief Compile-time list of recursion step types.
 *
 * \tparam Ts Step type descriptors.
 * \see library_step_types, visit_step_type(), \ref engine_nodes_recursion
 */
template <class... Ts>
struct step_type_list {};

/**
 * \ingroup engine_nodes_recursion
 * \brief Recursion step types of the library in the order of their `recursion_step_kind` values.
 *
 * Checked at compile time to follow `recursion_step_kind` order (`gas_step_type`, `gas_pq_step_type`,
 * `gas_joint_step_type`). Host helpers dispatch from `recursion_step_kind` through this list.
 *
 * \see step_type_list, gas_step_type, gas_pq_step_type, gas_joint_step_type, visit_step_type(), \ref engine_nodes_recursion
 */
using library_step_types = step_type_list<gas_step_type, gas_pq_step_type, gas_joint_step_type>;

namespace detail_step {
template <class... Ts>
constexpr bool kinds_in_order(step_type_list<Ts...>) {
  int k = 0;
  return ((static_cast<int>(Ts::kind) == k++) && ...);
}
static_assert(kinds_in_order(library_step_types{}), "library_step_types must follow recursion_step_kind");

template <class F, class... Ts>
void visit_in(step_type_list<Ts...>, recursion_step_kind kind, F&& f) {
  (void)((kind == Ts::kind ? (f(static_cast<const Ts*>(nullptr)), true) : false) || ...);
}
}  // namespace detail_step

/**
 * \ingroup engine_nodes_recursion
 * \brief Calls `f` on the host with a null `const T*` for the step type `T` matching `kind`.
 *
 * Folds over `library_step_types` and invokes `f(static_cast<const T*>(nullptr))` for the entry
 * whose `T::kind == kind`.
 *
 * \tparam F Host callable taking a null `const T*` pointer.
 * \param kind Kind of the recursion step to dispatch on.
 * \param f Callable invoked with the matching type tag pointer.
 * \see library_step_types, declare_step(), declare_step_input(), \ref engine_nodes_recursion
 */
template <class F>
void visit_step_type(recursion_step_kind kind, F&& f) {
  detail_step::visit_in(library_step_types{}, kind, f);
}

/**
 * \ingroup engine_nodes_recursion
 * \brief Returns the static capability declaration of recursion step `kind`, on the host.
 *
 * Dispatches on `kind` via visit_step_type() over `library_step_types`.
 *
 * \param kind Kind of the recursion step.
 * \return `node_declaration` with `n_inputs`, `max_order`, and `locality` from the matching step
 *         type, and every other member left at its default.
 * \see node_declaration, declare_step_input(), visit_step_type(), \ref engine_nodes_recursion
 */
inline node_declaration declare_step(recursion_step_kind kind) {
  node_declaration d;
  visit_step_type(kind, [&](auto p) {
    using T = std::remove_cv_t<std::remove_pointer_t<decltype(p)>>;
    d.n_inputs = T::n_inputs;
    d.max_order = T::max_order;
    d.locality = T::locality;
  });
  return d;
}

/**
 * \ingroup engine_nodes_recursion
 * \brief Returns the declaration of input `j` of recursion step `kind`, on the host.
 *
 * Dispatches on `kind` via visit_step_type() to `T::input_declaration(j)`.
 *
 * \param kind Kind of the recursion step.
 * \param j Zero-based input index.
 * \return `node_input_declaration` for input `j` of `kind`.
 * \see node_input_declaration, declare_step(), visit_step_type(), \ref engine_nodes_recursion
 */
inline node_input_declaration declare_step_input(recursion_step_kind kind, int j) {
  node_input_declaration d;
  visit_step_type(kind, [&](auto p) {
    using T = std::remove_cv_t<std::remove_pointer_t<decltype(p)>>;
    d = T::input_declaration(j);
  });
  return d;
}

}  // namespace laplace::engine
