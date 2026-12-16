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
 *
 * \see gas_step_type, library_step_types, visit_step_type(), declare_step(), \ref engine_nodes_recursion
 */
enum class recursion_step_kind : int { gas = 0 };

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
 * Checked at compile time to follow `recursion_step_kind` order (`gas_step_type`). Host helpers
 * dispatch from `recursion_step_kind` through this list.
 *
 * \see step_type_list, gas_step_type, visit_step_type(), \ref engine_nodes_recursion
 */
using library_step_types = step_type_list<gas_step_type>;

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
