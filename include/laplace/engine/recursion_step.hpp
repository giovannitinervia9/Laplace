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
 * `regime2` is the two-state hidden Markov chain, whose state is the predicted log-odds of state 0 of a two-component
 * finite mixture (regime2_step_type).
 * `regime` is the hidden Markov chain of 2 to 4 states on the vector route, whose state is the vector of the predicted
 * log-ratios of a finite mixture (regime_step_type).
 *
 * \see gas_step_type, gas_pq_step_type, gas_joint_step_type, library_step_types, visit_step_type(), declare_step(), \ref engine_nodes_recursion
 */
enum class recursion_step_kind : int { gas = 0, gas_pq = 1, gas_joint = 2, regime2 = 3, regime = 4 };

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

namespace detail_regime {
// sigma^(n)(x), n = 0 .. 5, from s = sigma(x) and c = sigma(-x), each formed directly, v = s c:
// sigma' = v, sigma'' = v (c - s), sigma''' = v (1 - 6 v), sigma'''' = v (c - s)(1 - 12 v),
// sigma^(5) = v (1 - 30 v + 120 v^2)
LAPLACE_HD void logistic_derivatives(double x, double* g) {
  const double s = 1.0 / (1.0 + Kokkos::exp(-x)), c = 1.0 / (1.0 + Kokkos::exp(x)), v = s * c;
  g[0] = s;
  g[1] = v;
  g[2] = v * (c - s);
  g[3] = v * (1.0 - 6.0 * v);
  g[4] = v * (c - s) * (1.0 - 12.0 * v);
  g[5] = v * (1.0 - v * (30.0 - 120.0 * v));
}

// What every derivative of the regime step reads at one input w = (z, s, gamma_0, gamma_1).
struct regime2_parts {
  double sz[6], sz_minus, s0[6], s1[6];  // sigma^(n) at z, sigma(-z), d^n sigma(gamma_0), d^n sigma(-gamma_1)
  double p, pbar, amb, q, qbar;          // p = s + sigma(z), 1 - p, a - b, q, 1 - q
  double logit[6];                       // logit^(k)(q), k = 1 .. 5
};

LAPLACE_HD regime2_parts regime2_prepare(const double* w, int max_k) {
  regime2_parts r;
  logistic_derivatives(w[0], r.sz);
  logistic_derivatives(w[2], r.s0);
  logistic_derivatives(-w[3], r.s1);  // b = Gamma_10 = 1 - Gamma_11 = sigma(-gamma_1): odd orders change sign
  r.s1[1] = -r.s1[1], r.s1[3] = -r.s1[3], r.s1[5] = -r.s1[5];
  r.sz_minus = 1.0 / (1.0 + Kokkos::exp(w[0]));
  r.p = w[1] + r.sz[0];
  r.pbar = r.sz_minus - w[1];
  const double a = r.s0[0], b = r.s1[0];
  const double abar = 1.0 / (1.0 + Kokkos::exp(w[2])), bbar = 1.0 / (1.0 + Kokkos::exp(-w[3]));
  r.amb = a - b;
  r.q = r.p * a + r.pbar * b;
  r.qbar = r.p * abar + r.pbar * bbar;
  double fact = 1.0, iq = 1.0, iqb = 1.0;  // (k - 1)!, q^-k, (1 - q)^-k
  for (int k = 1; k <= max_k; ++k) {
    iq /= r.q;
    iqb /= r.qbar;
    r.logit[k] = fact * ((k % 2 == 1 ? iq : -iq) + iqb);
    fact *= k;
  }
  return r;
}

// The partial of q over the multiset with mz z's, ms s's, n0 gamma_0's and n1 gamma_1's (total >= 1).
LAPLACE_HD double regime2_dq(const regime2_parts& r, int mz, int ms, int n0, int n1) {
  if (ms >= 2 || (n0 > 0 && n1 > 0) || (ms == 1 && mz > 0)) return 0.0;
  if (n0 == 0 && n1 == 0) return ms == 1 ? r.amb : r.sz[mz] * r.amb;
  if (n0 > 0) {
    if (ms == 1) return r.s0[n0];
    return mz == 0 ? r.p * r.s0[n0] : r.sz[mz] * r.s0[n0];
  }
  if (ms == 1) return -r.s1[n1];
  return mz == 0 ? r.pbar * r.s1[n1] : -r.sz[mz] * r.s1[n1];
}

// One component of the derivative of order m (1 to 5) of Phi = logit(q) over the sorted inputs idx[0 .. m-1]:
// sum_k logit^(k)(q) B(S, k), with B(T, k) = sum over B holding the least position of T of dq(B) B(T \ B, k - 1).
LAPLACE_HD double regime2_entry(const regime2_parts& r, const int* idx, int m) {
  constexpr int max_masks = 32;
  const int full = (1 << m) - 1;
  double dq[max_masks], B[max_masks], Bn[max_masks];
  for (int T = 1; T <= full; ++T) {
    int c[4] = {0, 0, 0, 0};
    for (int j = 0; j < m; ++j)
      if (T & (1 << j)) ++c[idx[j]];
    dq[T] = regime2_dq(r, c[0], c[1], c[2], c[3]);
  }
  for (int T = 1; T <= full; ++T) B[T] = dq[T];  // k = 1
  double total = r.logit[1] * B[full];
  for (int k = 2; k <= m; ++k) {
    for (int T = 1; T <= full; ++T) {
      const int low = T & -T, rest = T ^ low;
      double s = 0.0;
      // B = low | sub with sub a proper subset of rest (T \ B must be nonempty)
      for (int sub = rest; ; sub = (sub - 1) & rest) {
        const int Bm = low | sub;
        if (Bm != T) s += dq[Bm] * B[T ^ Bm];
        if (sub == 0) break;
      }
      Bn[T] = s;
    }
    for (int T = 1; T <= full; ++T) B[T] = Bn[T];
    total += r.logit[k] * B[full];
  }
  return total;
}

// Fills the packed derivative of order m over the 4 inputs, sorted tuples in lexicographic order.
LAPLACE_HD void regime2_fill(const double* w, int m, double* f) {
  const regime2_parts r = regime2_prepare(w, m);
  int idx[5] = {0, 0, 0, 0, 0};
  int k = 0;
  for (;;) {
    f[k++] = regime2_entry(r, idx, m);
    int j = m - 1;
    while (j >= 0 && idx[j] == 3) --j;
    if (j < 0) break;
    ++idx[j];
    for (int l = j + 1; l < m; ++l) idx[l] = idx[j];
  }
}
}  // namespace detail_regime

/**
 * \ingroup engine_nodes_recursion
 * \brief Step type descriptor for a two-state hidden Markov chain, whose state is the predicted log-odds of state 0.
 *
 * With the emissions as the components of a two-component finite mixture (distrib::finite_mixture_distrib) whose
 * log-ratio coordinate \f$u_t = \log(\pi_{t|t-1}(0) / \pi_{t|t-1}(1))\f$ is the state, the mixture's log-density is
 * the term \f$\log p(y_t \mid y_{1:t-1})\f$ of the exact log-likelihood, and the score \f$s\f$ of the log-ratio
 * coordinate gives the filtered probability \f$p = s + \sigma(u_t)\f$ of state 0, with \f$\sigma(x) = 1/(1 + e^{-x})\f$.
 * Reads four inputs \f$w = (z, s, \gamma_0, \gamma_1)\f$ (state, score, and the transition coordinates on the
 * stay chart, \f$\Gamma_{00} = \sigma(\gamma_0)\f$, \f$\Gamma_{11} = \sigma(\gamma_1)\f$; a symmetric chain feeds
 * both from one value) and computes the next state
 * \f[
 * \Phi(w) = \operatorname{logit}(q), \qquad q = p\,\sigma(\gamma_0) + (1 - p)\,\sigma(-\gamma_1),
 * \f]
 * the predicted log-odds of state 0. Its packed partial derivatives of orders 1 to 5 follow the layout of
 * gas_step_type; every order is nonzero.
 *
 * \see recursion_step_kind, library_step_types, distrib::finite_mixture_distrib, \ref engine_nodes_recursion
 */
struct regime2_step_type {
  /// Step kind tag matching `recursion_step_kind::regime2`.
  static constexpr recursion_step_kind kind = recursion_step_kind::regime2;
  /// Number of inputs \f$(z, s, \gamma_0, \gamma_1)\f$.
  static constexpr int n_inputs = 4;
  /// Number of states.
  static constexpr int n_states = 1;
  /// Number of coordinate inputs (\f$\gamma_0, \gamma_1\f$).
  static constexpr int n_coordinate_inputs = 2;
  /// Lag of the state.
  static constexpr int lag = 1;
  /// Largest derivative order provided.
  static constexpr int max_order = 5;
  /// Largest order with a nonzero derivative.
  static constexpr int max_nonzero_order = 5;
  /// Locality of the step (`node_locality::recursive`).
  static constexpr node_locality locality = node_locality::recursive;

  /**
   * \brief Declares input `j` of the step: every input is smooth and nonlinear.
   * \param j Zero-based input index (`0` to `3`).
   * \return Input declaration for input `j`.
   */
  static node_input_declaration input_declaration(int j) { (void)j; return node_input_declaration{}; }

  /**
   * \brief Evaluates \f$\Phi(w) = \log q - \log(1 - q)\f$, with \f$q\f$ and \f$1 - q\f$ formed directly.
   * \param w Input array \f$(z, s, \gamma_0, \gamma_1)\f$ of length 4.
   * \return Step value.
   */
  LAPLACE_HD static double value(const double* w) {
    const detail_regime::regime2_parts r = detail_regime::regime2_prepare(w, 0);
    return Kokkos::log(r.q) - Kokkos::log(r.qbar);
  }
  /// First partial derivatives into `f[0..3]`.
  LAPLACE_HD static void d1(const double* w, double* f) { detail_regime::regime2_fill(w, 1, f); }
  /// Packed second partial derivatives into `f[0..9]`.
  LAPLACE_HD static void d2(const double* w, double* f) { detail_regime::regime2_fill(w, 2, f); }
  /// Packed third partial derivatives into `f[0..19]`.
  LAPLACE_HD static void d3(const double* w, double* f) { detail_regime::regime2_fill(w, 3, f); }
  /// Packed fourth partial derivatives into `f[0..34]`.
  LAPLACE_HD static void d4(const double* w, double* f) { detail_regime::regime2_fill(w, 4, f); }
  /// Packed fifth partial derivatives into `f[0..55]`.
  LAPLACE_HD static void d5(const double* w, double* f) { detail_regime::regime2_fill(w, 5, f); }
};

namespace detail_regime {
// The K-state chain (regime_step_type), K = 2 .. 4, S = K - 1. Inputs w = (z_0 .. z_{S-1}, s_0 .. s_{S-1}, gamma),
// gamma_{e(j,m)} for row j and column m != j in row-major order (e = j S + (m < j ? m : m - 1)).
struct regimek_parts {
  int K = 2, S = 1;
  double pi[4], p[4];   // predicted law pi(z) (softmax of (z, 0)), filtered law p
  double G[4][4];       // transition matrix, rows softmax of (0 at the diagonal, -gamma_jm)
  double q[4];          // q_k = sum_j p_j G_jk
  double dlog[4][6];    // log^(j)(q_k) = (-1)^(j-1) (j-1)! q_k^-j, j = 1 .. 5
};

// softmax of a[0 .. n-1], shifted by the largest entry
LAPLACE_HD void regimek_softmax(const double* a, int n, double* out) {
  double mx = a[0];
  for (int i = 1; i < n; ++i) mx = a[i] > mx ? a[i] : mx;
  double sum = 0.0;
  for (int i = 0; i < n; ++i) sum += (out[i] = Kokkos::exp(a[i] - mx));
  for (int i = 0; i < n; ++i) out[i] /= sum;
}

// index of the highest set bit of T > 0
LAPLACE_HD int regimek_high_bit(int T) {
  int b = 0;
  while (T >>= 1) ++b;
  return b;
}

LAPLACE_HD int regimek_n_inputs(int K) { return 2 * (K - 1) + K * (K - 1); }

LAPLACE_HD regimek_parts regimek_prepare(int K, const double* w, int max_m) {
  regimek_parts r;
  r.K = K, r.S = K - 1;
  const int S = r.S;
  double a[4];
  for (int k = 0; k < S; ++k) a[k] = w[k];
  a[S] = 0.0;
  regimek_softmax(a, K, r.pi);
  double ssum = 0.0;
  for (int k = 0; k < S; ++k) r.p[k] = w[S + k] + r.pi[k], ssum += w[S + k];
  r.p[S] = r.pi[S] - ssum;
  for (int j = 0; j < K; ++j) {
    for (int m = 0; m < K; ++m) a[m] = m == j ? 0.0 : -w[2 * S + j * S + (m < j ? m : m - 1)];
    regimek_softmax(a, K, r.G[j]);
  }
  for (int k = 0; k < K; ++k) {
    double v = 0.0;
    for (int j = 0; j < K; ++j) v += r.p[j] * r.G[j][k];
    r.q[k] = v;
    double fact = 1.0, iq = 1.0;  // (j - 1)!, q^-j
    for (int j = 1; j <= max_m; ++j) {
      iq /= v;
      r.dlog[k][j] = (j % 2 == 1 ? fact : -fact) * iq;
      fact *= j;
    }
  }
  return r;
}

// One component of the derivative of order m (1 to 5) of Phi_k = log q_k - log q_S over the sorted inputs
// idx[0 .. m-1]. The partials of q over every subset T of the m positions come from the softmax partials of pi
// (z positions) and of the rows of G (gamma positions of one row), by the Leibniz recursion
// d_{T+b} pi_j = delta_{j b} d_T pi_j - sum_{U subset T} d_U pi_j d_{T \ U} pi_b (for G with the sign of -gamma);
// then d_T log q = sum_j log^(j)(q) B_j(T), B_1 = dq, B_j(T) = sum over B holding the least position of T of
// dq(B) B_{j-1}(T \ B).
LAPLACE_HD double regimek_entry(const regimek_parts& r, int k_out, const int* idx, int m) {
  constexpr int MM = 32;
  const int S = r.S, K = r.K;
  const int full = (1 << m) - 1;
  int kind[5], var[5], row[5];  // 0 z, 1 s, 2 gamma; z/s index or gamma column; gamma row
  for (int i = 0; i < m; ++i) {
    const int v = idx[i];
    if (v < S) kind[i] = 0, var[i] = v, row[i] = -1;
    else if (v < 2 * S) kind[i] = 1, var[i] = v - S, row[i] = -1;
    else {
      const int e = v - 2 * S, j = e / S, c = e % S;
      kind[i] = 2, row[i] = j, var[i] = c < j ? c : c + 1;
    }
  }
  int zmask = 0, smask = 0, gmask = 0;
  for (int i = 0; i < m; ++i) (kind[i] == 0 ? zmask : kind[i] == 1 ? smask : gmask) |= 1 << i;
  // softmax partials of pi over z-only masks, of G's row over gamma masks of that row
  double Dz[MM][4], Dg[MM][4];
  for (int j = 0; j < K; ++j) Dz[0][j] = r.pi[j];
  for (int T = 1; T <= full; ++T) {
    if ((T & ~zmask) == 0) {
      int b = regimek_high_bit(T);
      const int Tp = T ^ (1 << b), vb = var[b];
      for (int j = 0; j < K; ++j) {
        double v = j == vb ? Dz[Tp][j] : 0.0;
        for (int U = Tp; ; U = (U - 1) & Tp) {
          v -= Dz[U][j] * Dz[Tp ^ U][vb];
          if (U == 0) break;
        }
        Dz[T][j] = v;
      }
    } else if ((T & ~gmask) == 0) {
      int b = regimek_high_bit(T);
      const int Tp = T ^ (1 << b), cb = var[b], rb = row[b];
      bool one_row = true;
      for (int i = 0; i < m; ++i)
        if ((T & (1 << i)) && row[i] != rb) one_row = false;
      if (!one_row) continue;
      for (int j = 0; j < K; ++j) {
        // d/d(-gamma) of the row's softmax, so d/dgamma carries a minus sign
        double v = j == cb ? (Tp ? Dg[Tp][j] : r.G[rb][j]) : 0.0;
        for (int U = Tp; ; U = (U - 1) & Tp) {
          const double gu = U ? Dg[U][j] : r.G[rb][j];
          const double gr = (Tp ^ U) ? Dg[Tp ^ U][cb] : r.G[rb][cb];
          v -= gu * gr;
          if (U == 0) break;
        }
        Dg[T][j] = -v;
      }
    }
  }
  // dq over every nonempty mask, for q_{k_out} and q_S
  double dqa[MM], dqb[MM];
  for (int T = 1; T <= full; ++T) {
    const int A = T & (zmask | smask), B = T & gmask;
    double pa[4];  // d_A p_j
    bool zero = false;
    if (A & smask) {
      if (A != (A & smask) || (A & (A - 1))) zero = true;  // an s with anything else in A, or two s's
      else {
        const int i = regimek_high_bit(A);
        for (int j = 0; j < S; ++j) pa[j] = j == var[i] ? 1.0 : 0.0;
        pa[S] = -1.0;
      }
    } else if (A) {
      for (int j = 0; j < K; ++j) pa[j] = Dz[A][j];
    } else {
      for (int j = 0; j < K; ++j) pa[j] = r.p[j];
    }
    if (zero) { dqa[T] = dqb[T] = 0.0; continue; }
    if (B == 0) {
      double va = 0.0, vb = 0.0;
      for (int j = 0; j < K; ++j) va += pa[j] * r.G[j][k_out], vb += pa[j] * r.G[j][S];
      dqa[T] = va, dqb[T] = vb;
    } else {
      const int rb = row[regimek_high_bit(B)];
      bool one_row = true;
      for (int i = 0; i < m; ++i)
        if ((B & (1 << i)) && row[i] != rb) one_row = false;
      if (!one_row) { dqa[T] = dqb[T] = 0.0; continue; }
      dqa[T] = pa[rb] * Dg[B][k_out];
      dqb[T] = pa[rb] * Dg[B][S];
    }
  }
  double total = 0.0;
  for (int side = 0; side < 2; ++side) {
    const double* dq = side == 0 ? dqa : dqb;
    const int kq = side == 0 ? k_out : S;
    double Bc[MM], Bn[MM];
    for (int T = 1; T <= full; ++T) Bc[T] = dq[T];
    double t = r.dlog[kq][1] * Bc[full];
    for (int j = 2; j <= m; ++j) {
      for (int T = 1; T <= full; ++T) {
        const int low = T & -T, rest = T ^ low;
        double s = 0.0;
        for (int sub = rest; ; sub = (sub - 1) & rest) {
          const int Bm = low | sub;
          if (Bm != T) s += dq[Bm] * Bc[T ^ Bm];
          if (sub == 0) break;
        }
        Bn[T] = s;
      }
      for (int T = 1; T <= full; ++T) Bc[T] = Bn[T];
      t += r.dlog[kq][j] * Bc[full];
    }
    total += side == 0 ? t : -t;
  }
  return total;
}

// Number of sorted m-tuples over n inputs, C(n + m - 1, m).
LAPLACE_HD constexpr int regimek_tuples(int n, int m) {
  int c = 1;
  for (int i = 1; i <= m; ++i) c = c * (n + i - 1) / i;
  return c;
}

// Fills the derivative of order m: for each output k < S, the sorted tuples in lexicographic order at
// f[k * regimek_tuples(n, m) + t].
LAPLACE_HD void regimek_fill(int K, const double* w, int m, double* f) {
  const regimek_parts r = regimek_prepare(K, w, m);
  const int n = regimek_n_inputs(K), nt = regimek_tuples(n, m);
  for (int k = 0; k < r.S; ++k) {
    int idx[5] = {0, 0, 0, 0, 0};
    int t = 0;
    for (;;) {
      f[k * nt + t++] = regimek_entry(r, k, idx, m);
      int j = m - 1;
      while (j >= 0 && idx[j] == n - 1) --j;
      if (j < 0) break;
      ++idx[j];
      for (int l = j + 1; l < m; ++l) idx[l] = idx[j];
    }
  }
}
}  // namespace detail_regime

/**
 * \ingroup engine_nodes_recursion
 * \brief Step type descriptor for a hidden Markov chain of \f$K\f$ states (\f$2 \le K \le 4\f$), whose state is the
 * vector of the predicted log-ratios of a \f$K\f$-component finite mixture.
 *
 * With \f$S = K - 1\f$, the state is \f$z_k = \log(\pi_{t|t-1}(k) / \pi_{t|t-1}(S))\f$, \f$k < S\f$, the
 * mixture's log-ratio coordinates (distrib::finite_mixture_distrib), and the scores \f$s_k\f$ of those coordinates
 * give the filtered law \f$p_k = s_k + \pi_k(z)\f$, \f$p_S = \pi_S(z) - \sum_k s_k\f$. Each row of the transition
 * matrix is a softmax with its diagonal entry as reference, \f$\gamma_{jm} = \log(\Gamma_{jj} / \Gamma_{jm})\f$
 * for \f$m \ne j\f$. Reads \f$n = 2S + KS\f$ inputs \f$w = (z_0, \dots, z_{S-1}, s_0, \dots, s_{S-1}, \gamma)\f$,
 * \f$\gamma\f$ row-major with the diagonal skipped, and computes
 * \f[
 * \Phi_k(w) = \log q_k - \log q_S, \qquad q_k = \sum_j p_j \Gamma_{jk}, \qquad k < S.
 * \f]
 * At \f$K = 2\f$ this is regime2_step_type with \f$\gamma_0 = \gamma_{01}\f$, \f$\gamma_1 = \gamma_{10}\f$. Since
 * \f$q_k\f$ lies between the smallest and the largest entry of column \f$k\f$ of \f$\Gamma\f$, the rounding error
 * of \f$p\f$ reaches \f$\Phi\f$ and its derivatives amplified by at most that column's ratio.
 * The derivative of order \f$m\f$ is written, for each output \f$k\f$, as the sorted \f$m\f$-tuples of inputs in
 * lexicographic order (`regime_step_type::n_tuples(K, m)` of them) at `f[k * n_tuples(K, m) + t]`; every order
 * is nonzero.
 *
 * \see recursion_step_kind, regime2_step_type, distrib::finite_mixture_distrib, \ref engine_nodes_recursion
 */
struct regime_step_type {
  /// Step kind tag matching `recursion_step_kind::regime`.
  static constexpr recursion_step_kind kind = recursion_step_kind::regime;
  /// Largest number of states.
  static constexpr int max_states_K = 4;
  /// Largest number of inputs (at \f$K = 4\f$: \f$2 \cdot 3 + 4 \cdot 3\f$).
  static constexpr int n_inputs = 18;
  /// Lag of the state.
  static constexpr int lag = 1;
  /// Largest derivative order provided.
  static constexpr int max_order = 5;
  /// Largest order with a nonzero derivative.
  static constexpr int max_nonzero_order = 5;
  /// Locality of the step (`node_locality::recursive`).
  static constexpr node_locality locality = node_locality::recursive;

  /// Declares input `j` of the step: every input is smooth and nonlinear.
  static node_input_declaration input_declaration(int j) { (void)j; return node_input_declaration{}; }
  /// Number of inputs \f$2(K - 1) + K(K - 1)\f$.
  LAPLACE_HD static int n_step_inputs(int K) { return detail_regime::regimek_n_inputs(K); }
  /// Number of sorted \f$m\f$-tuples of inputs per output.
  LAPLACE_HD static int n_tuples(int K, int m) { return detail_regime::regimek_tuples(n_step_inputs(K), m); }

  /**
   * \brief Evaluates \f$\Phi_k(w) = \log q_k - \log q_S\f$ into `phi[0 .. K-2]`.
   * \param K Number of states.
   * \param w Input array of length `n_step_inputs(K)`.
   * \param phi Output array of length \f$K - 1\f$.
   */
  LAPLACE_HD static void value(int K, const double* w, double* phi) {
    const detail_regime::regimek_parts r = detail_regime::regimek_prepare(K, w, 0);
    for (int k = 0; k < K - 1; ++k) phi[k] = Kokkos::log(r.q[k]) - Kokkos::log(r.q[K - 1]);
  }
  /// First partial derivatives, `f[k * n + j]`.
  LAPLACE_HD static void d1(int K, const double* w, double* f) { detail_regime::regimek_fill(K, w, 1, f); }
  /// Second partial derivatives, sorted pairs per output.
  LAPLACE_HD static void d2(int K, const double* w, double* f) { detail_regime::regimek_fill(K, w, 2, f); }
  /// Third partial derivatives, sorted triples per output.
  LAPLACE_HD static void d3(int K, const double* w, double* f) { detail_regime::regimek_fill(K, w, 3, f); }
  /// Fourth partial derivatives, sorted quadruples per output.
  LAPLACE_HD static void d4(int K, const double* w, double* f) { detail_regime::regimek_fill(K, w, 4, f); }
  /// Fifth partial derivatives, sorted quintuples per output.
  LAPLACE_HD static void d5(int K, const double* w, double* f) { detail_regime::regimek_fill(K, w, 5, f); }
};

namespace detail_step {
// The steps of the scalar route (gas, regime2), chosen at run time by the recursion's step kind, so that the
// scalar passes compile once for both.
LAPLACE_HD double scalar_value(int step, const double* w) {
  return step == 3 ? regime2_step_type::value(w) : gas_step_type::value(w);
}
LAPLACE_HD void scalar_d1(int step, const double* w, double* f) {
  if (step == 3) regime2_step_type::d1(w, f); else gas_step_type::d1(w, f);
}
LAPLACE_HD void scalar_d2(int step, const double* w, double* f) {
  if (step == 3) regime2_step_type::d2(w, f); else gas_step_type::d2(w, f);
}
// Orders 3 and 4 of gas are zero: these write nothing for gas, and the callers skip their terms.
LAPLACE_HD bool scalar_d3(int step, const double* w, double* f) {
  if (step != 3) return false;
  regime2_step_type::d3(w, f);
  return true;
}
LAPLACE_HD bool scalar_d4(int step, const double* w, double* f) {
  if (step != 3) return false;
  regime2_step_type::d4(w, f);
  return true;
}
}  // namespace detail_step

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
 * `gas_joint_step_type`, `regime2_step_type`, `regime_step_type`). Host helpers dispatch from `recursion_step_kind` through this list.
 *
 * \see step_type_list, gas_step_type, gas_pq_step_type, gas_joint_step_type, visit_step_type(), \ref engine_nodes_recursion
 */
using library_step_types =
    step_type_list<gas_step_type, gas_pq_step_type, gas_joint_step_type, regime2_step_type, regime_step_type>;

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
