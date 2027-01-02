#pragma once

// The row kernels of the general route (laplace::engine; plan, sections 7.8
// and 7.9): one kernel for each quantity, which computes that quantity and
// nothing above it, a template on the distrib D and on the number R of linear
// predictors, chosen on the host by a switch over a list of distribs given
// by the caller (distrib_list) and over R = 1, ..., 4.
//
//   value                  f(x) = -sum_i w_i l_i
//   gradient               also grad f
//   observed_information   also the Hessian of f
//   expected_information   also sum_i w_i J_i' I(theta_i) J_i, J_i = d theta_i / d x
//
// with l_i the log-density (or log-mass) of unit i at theta_i, the
// parameters of the distrib, and w_i its weight. For one unit, with eta the
// linear predictors and theta = theta(eta) through the nodes,
//
//   d l / d eta_a        = l_j theta_j,a
//   d2 l / d eta_a eta_b = l_j theta_j,ab + l_jk theta_j,a theta_k,b
//   E[-d2 l / d eta_a eta_b] = I_jk theta_j,a theta_k,b
//
// (sums over the parameters j, k): the second derivatives of the nodes
// multiply the score, whose expectation is zero, so the expected information
// needs the nodes to order one only. I(theta) is the distrib's own
// expected_info() when it has one and the library's generic sum or integral
// otherwise (distrib_expected_info<0> of generic_info.hpp: the negative
// binomials and the beta-binomial have no member). A linear predictor is a stored design
// row times x, so the derivatives in x are those in eta times the row.
//
// The output (row_assembly) is the gradient in the numbering of x and the
// information in the layout of row_model.hpp (information_position): with one
// grouping, the arrowhead.

#include <laplace/core/config.hpp>
#include <laplace/core/device_stack.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/distrib/multivariate_core.hpp>
#include <laplace/distrib/multivariate_unit.hpp>
#include <laplace/engine/predictor_tensor.hpp>
#include <laplace/engine/row_model.hpp>
#include <laplace/engine/row_space.hpp>
#include <laplace/engine/coordinate_chart.hpp>

#include <Kokkos_Core.hpp>
#include <Kokkos_ScatterView.hpp>

#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_row_kernels
 * \brief Type list of distributions selectable at runtime by row_model_spec::distrib.
 *
 * A list may name multivariate distribs, whose models read `response_dimension` numbers per unit; their passes are
 * those of assemble_vector_rows().
 *
 * \tparam Ds Distribution types satisfying \ref distrib_core.
 * \see assemble_row_model(), row_model_objective, \ref engine
 */
template <class... Ds>
struct distrib_list {};

/**
 * \ingroup engine_row_kernels
 * \brief Type list of distributions selectable at runtime by row_model_spec::distrib that also compiles the kernels
 *        of models with a `smooth_of_value` node.
 *
 * Behaves like distrib_list and is selected at runtime by row_model_spec::distrib in the same way, while also
 * compiling the kernels of models with a pointwise_node_kind::smooth_of_value node. A model with such a node is
 * accepted only with this list. Compiling those kernels adds one more kernel per distribution, order, and
 * information kind, so name this list only in code that fits smooth models.
 *
 * \tparam Ds Distribution types satisfying \ref distrib_core.
 * \see distrib_list, distrib_list_compiles_smooth_v, \ref engine
 */
template <class... Ds>
struct smooth_distrib_list : distrib_list<Ds...> {};

/**
 * \ingroup engine_row_kernels
 * \brief Whether a type list compiles the kernels of models with a `smooth_of_value` node: `true` for
 *        smooth_distrib_list, `false` for distrib_list.
 *
 * \tparam List `distrib_list` or smooth_distrib_list type.
 */
template <class List>
inline constexpr bool distrib_list_compiles_smooth_v = false;

/**
 * \ingroup engine_row_kernels
 * \brief Type list of distributions selectable at runtime by row_model_spec::distrib that also compiles the kernels
 *        of models whose response comes through a node (row_model_spec::response_value).
 *
 * Behaves like distrib_list; a model with a response through a node is accepted only with this list, and only for a
 * continuous distrib, whose kernels are compiled at \f$P + 1\f$ inputs. Name this list only in code that fits such
 * models.
 *
 * \tparam Ds Distribution types satisfying \ref distrib_core.
 * \see distrib_list, distrib_list_compiles_response_v, \ref engine
 */
template <class... Ds>
struct response_distrib_list : distrib_list<Ds...> {};

/**
 * \ingroup engine_row_kernels
 * \brief Whether a type list compiles the kernels of models with a response through a node: `true` for
 *        response_distrib_list, `false` otherwise.
 *
 * \tparam List A distrib list type.
 */
template <class List>
inline constexpr bool distrib_list_compiles_response_v = false;

/**
 * \ingroup engine_nodes_recursion
 * \brief A distrib_list whose distribs also get the kernels of a recursive model (row_reduction_kind::recursion).
 *
 * The passes of a recursion are compiled only for the distribs of such a list, so that the kernels of every other
 * model carry none of their code; a recursive model assembled through a plain distrib_list is refused.
 * \tparam Ds Distribution types satisfying \ref distrib_core.
 * \see distrib_list, distrib_list_compiles_recursion_v, row_reduction, \ref engine_nodes_recursion
 */
template <class... Ds>
struct recursive_distrib_list : distrib_list<Ds...> {};

/**
 * \ingroup engine_nodes_recursion
 * \brief A distrib_list whose distribs also get the kernels of a hidden Markov chain, and of no other recursion.
 *
 * Each distrib must be a finite_mixture_distrib of \f$K = 2\f$ to \f$4\f$ components. With \f$K = 2\f$ the list compiles
 * `recursion_step_kind::regime2` and `recursion_step_kind::regime`, with more components `regime` alone, from \f$K\f$
 * linear predictors on. A chain runs the same operations as through a recursive_distrib_list, which compiles the
 * score-driven recursions too and takes longer to compile. A model with a score-driven recursion is refused.
 * \tparam Ds Finite mixtures of 2 to 4 components.
 * \see recursive_distrib_list, distrib_list_hidden_chains_only_v, \ref engine_nodes_recursion
 */
template <class... Ds>
struct hidden_chain_distrib_list : distrib_list<Ds...> {};

struct row_model;
namespace detail_recursion {
template <class D>
void assemble_recursive(const row_model& m, const D& instance, const Kokkos::View<const double*, Kokkos::DefaultExecutionSpace::memory_space>& x,
                        row_quantity q, const Kokkos::View<double*, Kokkos::DefaultExecutionSpace::memory_space>& acc);
}  // namespace detail_recursion

/**
 * \ingroup engine_nodes_recursion
 * \brief Whether a type list compiles the kernels of models with a recursion: `true` for
 *        recursive_distrib_list and for hidden_chain_distrib_list, `false` otherwise.
 *
 * \tparam List A distrib list type.
 * \see recursive_distrib_list, distrib_list_hidden_chains_only_v, \ref engine_nodes_recursion
 */
template <class List>
inline constexpr bool distrib_list_compiles_recursion_v = false;

/**
 * \ingroup engine_nodes_recursion
 * \brief Whether the recursions that a type list compiles are the hidden Markov chains alone: `true` for
 *        hidden_chain_distrib_list, `false` otherwise.
 *
 * \tparam List A distrib list type.
 * \see hidden_chain_distrib_list, \ref engine_nodes_recursion
 */
template <class List>
inline constexpr bool distrib_list_hidden_chains_only_v = false;

/**
 * \ingroup engine_latent_class
 * \brief A distrib_list whose distribs also get the kernels of a latent class per group
 *        (row_reduction_kind::log_sum_exp); each must be a finite_mixture_distrib.
 *
 * The passes of a latent-class model are compiled only for the distribs of such a list, so that the kernels of every
 * other model carry none of their code; a latent-class model assembled through another list is refused.
 * \tparam Ds finite_mixture_distrib types.
 * \see distrib_list_compiles_latent_v, \ref engine_latent_class
 */
template <class... Ds>
struct latent_class_distrib_list : distrib_list<Ds...> {};

/**
 * \ingroup engine_latent_class
 * \brief Whether a type list compiles the kernels of a latent class per group: `true` for latent_class_distrib_list,
 *        `false` otherwise.
 * \tparam List A distrib list type.
 * \see latent_class_distrib_list, \ref engine_latent_class
 */
template <class List>
inline constexpr bool distrib_list_compiles_latent_v = false;

namespace detail_latent {
template <class D>
void assemble_latent(const row_model& m, const D& instance, const Kokkos::View<const double*, Kokkos::DefaultExecutionSpace::memory_space>& x,
                     row_quantity q, const Kokkos::View<double*, Kokkos::DefaultExecutionSpace::memory_space>& acc);
}  // namespace detail_latent

/// \cond LAPLACE_INTERNAL
template <class... Ds>
inline constexpr bool distrib_list_compiles_latent_v<latent_class_distrib_list<Ds...>> = true;
template <class... Ds>
inline constexpr bool distrib_list_compiles_smooth_v<smooth_distrib_list<Ds...>> = true;
template <class... Ds>
inline constexpr bool distrib_list_compiles_response_v<response_distrib_list<Ds...>> = true;
template <class... Ds>
inline constexpr bool distrib_list_compiles_recursion_v<recursive_distrib_list<Ds...>> = true;
template <class... Ds>
inline constexpr bool distrib_list_compiles_recursion_v<hidden_chain_distrib_list<Ds...>> = true;
template <class... Ds>
inline constexpr bool distrib_list_hidden_chains_only_v<hidden_chain_distrib_list<Ds...>> = true;
/// \endcond

namespace detail_recursion {
template <class D>
struct chain_law;

// the type under which the passes of a recursion take the law D of a list, and void when the list compiles no recursion
template <class List, class D>
using law_or_chain = std::conditional_t<distrib_list_hidden_chains_only_v<List>, chain_law<D>, D>;
template <class List, class D>
using law_in_passes = std::conditional_t<distrib_list_compiles_recursion_v<List>, law_or_chain<List, D>, void>;
}  // namespace detail_recursion

/**
 * \ingroup engine_row_kernels
 * \brief Host result of a row kernel evaluation.
 *
 * Holds the objective value \f$f(x) = -\sum_i w_i \ell_i(x)\f$, and when requested by `row_quantity`,
 * the gradient in coordinate order and the information matrix in the layout of row_model_view::information_position().
 *
 * \see row_model_view, assemble_row_model(), \ref engine
 */
struct row_assembly {
  double value = 0.0;
  std::vector<double> gradient;
  std::vector<double> information;
};

namespace detail_rows {

// The distrib the model holds (row_model::distrib_instance). An empty one stands for D{} only for a law
// built as the aggregate of its parameters and data fields; a law that declares at_unit() holds more (a
// window, a map, held values, atom points) and is refused without its instance. Refused too when the
// instance is of another type.
template <class D>
D model_instance(const row_model& m) {
  static_assert(std::is_trivially_copyable_v<D>,
                "a distrib of the row kernels is copied by value into them and must be trivially copyable");
  D d{};
  if (m.distrib_instance.bytes.empty()) {
    if constexpr (distrib::declares_at_unit<D>)
      throw std::invalid_argument("row model: the distrib at index " + std::to_string(m.distrib) +
                                  " of the list holds more than its parameters and data fields: give "
                                  "row_model_spec::distrib_instance");
    return d;
  }
  if (m.distrib_instance.bytes.size() != sizeof(D) || m.distrib_instance.type_hash != typeid(D).hash_code())
    throw std::invalid_argument("row model: the distrib instance is not of the distrib the model names");
  std::memcpy(static_cast<void*>(&d), m.distrib_instance.bytes.data(), sizeof(D));
  return d;
}

template <class D>
LAPLACE_HD double log_density(const D& d, double y) {
  if constexpr (D::kind == distrib::distrib_kind::continuous) return d.logpdf(y);
  else return d.logpmf(y);
}
template <class D>
LAPLACE_HD auto log_density_d1(const D& d, double y) {
  if constexpr (D::kind == distrib::distrib_kind::continuous) return d.logpdf_d1(y);
  else return d.logpmf_d1(y);
}
template <class D>
LAPLACE_HD auto log_density_d2(const D& d, double y) {
  if constexpr (D::kind == distrib::distrib_kind::continuous) return d.logpdf_d2(y);
  else return d.logpmf_d2(y);
}

template <class D>
LAPLACE_HD auto log_density_d3(const D& d, double y) {
  if constexpr (D::kind == distrib::distrib_kind::continuous) return d.logpdf_d3(y);
  else return d.logpmf_d3(y);
}
template <class D>
LAPLACE_HD auto log_density_d4(const D& d, double y) {
  if constexpr (D::kind == distrib::distrib_kind::continuous) return d.logpdf_d4(y);
  else return d.logpmf_d4(y);
}
template <class D>
LAPLACE_HD auto log_density_d5(const D& d, double y) {
  if constexpr (D::kind == distrib::distrib_kind::continuous) return d.logpdf_d5(y);
  else return d.logpmf_d5(y);
}

// The storage order of the values of a kernel that needs derivatives to order K
template <int K>
inline constexpr int value_order = K > 2 ? K : 2;

}  // namespace detail_rows
}  // namespace laplace::engine

#include <laplace/engine/detail/formula_rows.hpp>

namespace laplace::engine {
namespace detail_rows {

// One node of type T of unit i, to derivative order K: its value, then each order's derivatives in
// the node's inputs carried to the rows by the chain rule (one order at a time).
template <class T, int R, int K>
LAPLACE_HD void walk_node_of_type(const row_model_view& M, int i, const pointwise_node& nd,
                                  predictor_value<R, value_order<K>>* val, predictor_value<R, value_order<K>>& o) {
  static_assert(K <= T::max_order, "the node type has no derivatives of this order");
  using V = predictor_value<R, value_order<K>>;
  constexpr int n = T::n_inputs;
  const V* in[n];
  double x[n];
  for (int j = 0; j < n; ++j) in[j] = &val[nd.input[j]], x[j] = in[j]->v;
  double t = 0.0;
  if constexpr (T::reads_data_column) {
    t = M.data(i, nd.data_column);
  }
  o.v = T::value(nd, x, t);
  if constexpr (K >= 1) {
    double f1[detail_node::packed_size(n, 1)];
    T::d1(nd, x, t, f1);
    chain_rule_d1<R, n>(in, f1, o);
    if constexpr (K >= 2) {
      double f2[detail_node::packed_size(n, 2)];
      T::d2(nd, x, t, f2);
      chain_rule_d2<R, n>(in, f1, f2, o);
      if constexpr (K >= 3) {
        double f3[detail_node::packed_size(n, 3)];
        T::d3(nd, x, t, f3);
        chain_rule_d3<R, n>(in, f1, f2, f3, o);
        if constexpr (K >= 4) {
          double f4[detail_node::packed_size(n, 4)];
          T::d4(nd, x, t, f4);
          chain_rule_d4<R, n>(in, f1, f2, f3, f4, o);
          if constexpr (K >= 5) {
            double f5[detail_node::packed_size(n, 5)];
            T::d5(nd, x, t, f5);
            chain_rule_d5<R, n>(in, f1, f2, f3, f4, f5, o);
          }
        }
      }
    }
  }
}

// The smooth node is not walked by its type: walk_nodes() places its value as a unit in p (route b2)
template <class T, int R, int K>
LAPLACE_HD void walk_node_or_skip(const row_model_view& M, int i, const pointwise_node& nd,
                                  predictor_value<R, value_order<K>>* val, predictor_value<R, value_order<K>>& o) {
  if constexpr (T::kind == pointwise_node_kind::formula) {
    walk_formula_node<R, K>(M, i, nd, val, o);
  } else if constexpr (T::kind != pointwise_node_kind::smooth_of_value) {
    walk_node_of_type<T, R, K>(M, i, nd, val, o);
  }
}

template <int R, int K, class... Ts>
LAPLACE_HD void walk_node_in(node_type_list<Ts...>, const row_model_view& M, int i, const pointwise_node& nd,
                             predictor_value<R, value_order<K>>* val, predictor_value<R, value_order<K>>& o) {
  (void)((nd.kind == Ts::kind ? (walk_node_or_skip<Ts, R, K>(M, i, nd, val, o), true) : false) || ...);
}

// The walk of the pointwise nodes of unit i, to derivative order K. In a smooth model (M.smooth_node >= 0,
// run at R = M.R + 1, route b2) the smooth node's output zeta = r(u)' c, with c read from the block's local
// coordinates xl, is the unit value of the last direction, p_{R-1}: the walk composes every node in
// p = (eta, zeta), and smooth_p_inputs() carries p to the bases. Only the kernels instantiated with Smooth
// compile the smooth node's value.
template <int R, int K, bool Smooth = false>
LAPLACE_HD void walk_nodes(const row_model_view& M, int i, predictor_value<R, value_order<K>>* val,
                           const double* xl = nullptr) {
  for (int k = 0; k < M.n_nodes; ++k) {
    if constexpr (Smooth) {
      if (k == M.smooth_node) {
        const pointwise_node& nd = M.nodes[k];
        val[M.R + k] =
            linear_predictor_value<R, value_order<K>>(R - 1, smooth_of_value_node_type::value_at(M.smooth, val[nd.input[0]].v, xl));
        continue;
      }
    }
    walk_node_in<R, K>(library_node_types{}, M, i, M.nodes[k], val, val[M.R + k]);
  }
}

LAPLACE_HD constexpr int lower_index(int r, int c) { return r * (r + 1) / 2 + c; }

template <class T>
LAPLACE_HD double node_value_of_type(const row_model_view& M, int i, const pointwise_node& nd, const double* v) {
  double x[T::n_inputs];
  for (int j = 0; j < T::n_inputs; ++j) x[j] = v[nd.input[j]];
  double t = 0.0;
  if constexpr (T::reads_data_column) {
    t = M.data(i, nd.data_column);
  }
  return T::value(nd, x, t);
}

template <class T>
LAPLACE_HD double node_value_or_skip(const row_model_view& M, int i, const pointwise_node& nd, const double* v) {
  if constexpr (T::kind == pointwise_node_kind::formula) {
    return formula_node_value(M, i, nd, v);
  } else if constexpr (T::kind != pointwise_node_kind::smooth_of_value) {
    return node_value_of_type<T>(M, i, nd, v);
  } else {
    return 0.0;  // never reached: walk_node_values() computes the smooth node
  }
}

template <class... Ts>
LAPLACE_HD double node_value_in(node_type_list<Ts...>, const row_model_view& M, int i, const pointwise_node& nd,
                                const double* v) {
  double o = 0.0;
  (void)((nd.kind == Ts::kind ? (o = node_value_or_skip<Ts>(M, i, nd, v), true) : false) || ...);
  return o;
}

// The walk of the pointwise nodes of unit i for the values alone (the value kernel): plain numbers,
// no derivatives and no supports. Only the kernels instantiated with Smooth compile the smooth node's value, and only
// those with Wide read the nodes of a model with row_model_view::has_wide_layer.
template <bool Smooth = false, bool Wide = false>
LAPLACE_HD void walk_node_values(const row_model_view& M, int i, double* v, const double* xl = nullptr) {
  for (int k = 0; k < M.n_nodes; ++k) {
    const pointwise_node& nd = Wide ? M.node(k) : M.nodes[k];
    if constexpr (Smooth) {
      if (k == M.smooth_node) {
        v[M.R + k] = smooth_of_value_node_type::value_at(M.smooth, v[nd.input[0]], xl);
        continue;
      }
      if (M.smooths && nd.kind == pointwise_node_kind::smooth_of_value) {
        v[M.R + k] = smooth_of_value_node_type::value_at(M.smooths->block[M.smooths->of_node[k]], v[nd.input[0]], xl);
        continue;
      }
    }
    v[M.R + k] = node_value_in(library_node_types{}, M, i, nd, v);
  }
}

// The smooth node of unit i at u0 (route b2), for a pass of order KC: the rows r^(k)(u0), k = 0..KC, of its
// basis on the active columns, rho_k = r^(k)(u0)' c (rho_0 = zeta), and the leaf list over the bases
// b = (eta_0..eta_{RL-1}, t_0..t_{KC-1}): the design entries e < W, then the channel entries, entry
// W + k w + m on coordinate first_k + m of c (a global coordinate, hence a local slot), with value r^(k)_m(u0)
// and base RL + k.
template <int KC>
struct smooth_unit_rows {
  double r[KC + 1][smooth_row_capacity];
  double rho[KC + 1];
  int first[KC + 1];
  int w, cf, W, RL, i;
  const row_model_view* M;
  LAPLACE_HD int n() const { return W + KC * w; }
  LAPLACE_HD int slot(int e) const { return e < W ? M->design_slot(i, e) : cf + first[(e - W) / w] + (e - W) % w; }
  LAPLACE_HD double value(int e) const { return e < W ? M->design_value(i, e) : r[(e - W) / w][(e - W) % w]; }
  LAPLACE_HD int base(int e) const { return e < W ? M->entry_predictor(e) : RL + (e - W) / w; }
};

template <int KC>
LAPLACE_HD void smooth_unit_rows_at(const row_model_view& M, int i, int RL, double u0, const double* xl,
                                    smooth_unit_rows<KC>& S) {
  const smooth_of_value_block& sb = M.smooth;
  S.M = &M, S.i = i, S.W = M.width, S.RL = RL, S.cf = sb.coefficient_first;
  S.w = smooth_of_value_node_type::row_width(sb);
  for (int k = 0; k <= KC; ++k) {
    S.first[k] = smooth_of_value_node_type::row(sb, k, u0, S.r[k]);
    double v = 0.0;
    for (int m = 0; m < S.w; ++m) v += S.r[k][m] * xl[S.cf + S.first[k] + m];
    S.rho[k] = v;
  }
}

// The chain rule of orders 1 to KC (unused f's may be null)
template <int R, int n, int KC, class V>
LAPLACE_HD void chain_rule_upto(const V* const* in, const double* f1, const double* f2, const double* f3,
                                const double* f4, const double* f5, V& o) {
  chain_rule_d1<R, n>(in, f1, o);
  if constexpr (KC >= 2) {
    chain_rule_d2<R, n>(in, f1, f2, o);
  }
  if constexpr (KC >= 3) {
    chain_rule_d3<R, n>(in, f1, f2, f3, o);
  }
  if constexpr (KC >= 4) {
    chain_rule_d4<R, n>(in, f1, f2, f3, f4, o);
  }
  if constexpr (KC >= 5) {
    chain_rule_d5<R, n>(in, f1, f2, f3, f4, f5, o);
  }
}

// The same with the unpacked arrays of orders 3 to KC in work (detail_tensor::chain_rule_work_doubles(n, KC) doubles)
template <int R, int n, int KC, class V>
LAPLACE_HD void chain_rule_upto(const V* const* in, const double* f1, const double* f2, const double* f3,
                                const double* f4, const double* f5, V& o, double* work) {
  (void)work;
  chain_rule_d1<R, n>(in, f1, o);
  if constexpr (KC >= 2) {
    chain_rule_d2<R, n>(in, f1, f2, o);
  }
  if constexpr (KC >= 3) {
    chain_rule_d3<R, n>(in, f1, f2, f3, o, work);
  }
  if constexpr (KC >= 4) {
    chain_rule_d4<R, n>(in, f1, f2, f3, f4, o, work);
  }
  if constexpr (KC >= 5) {
    chain_rule_d5<R, n>(in, f1, f2, f3, f4, f5, o, work);
  }
}

// The entry of order m (1 to 5) of value v at packed position x
template <class V>
LAPLACE_HD double tensor_entry(const V& v, int m, int x) {
  switch (m) {
    case 1: return v.d1[x];
    case 2: return v.d2[x];
    case 3: return v.d3[x];
    case 4: return v.d4[x];
    default: return v.d5[x];
  }
}

// The packed position, among the sorted tuples of m indices below N, of the sorted tuple x
template <int N>
LAPLACE_HD int packed_entry(const int* x, int m) {
  switch (m) {
    case 1: return x[0];
    case 2: return packed_pair(x[0], x[1], N);
    case 3: return packed_triple<N>(x[0], x[1], x[2]);
    case 4: return packed_quad<N>(x[0], x[1], x[2], x[3]);
    default: return packed_quint<N>(x[0], x[1], x[2], x[3], x[4]);
  }
}

// zeta = s(u; c) as a function of the NB = RL + KC bases b = (eta_0..eta_{RL-1}, t_0..t_{KC-1}), RL = Rp - 1, to
// order KC, written into z (route b2). zeta is the Taylor node f(u, t) = g(u) + sum_k t_k h_k(u) at t = 0, with
// g(u) = s(u0) + sum_{j >= 1} rho_j (u - u0)^j / j! and h_k(u) = (u - u0)^k / k! (smooth_of_value_node_type),
// and u, the walk's value in p, depends on eta only (it is below the smooth node). So an entry of zeta over a
// sorted tuple of bases with no channel is the entry of g(u) over the same eta indices; with one channel t_k
// (the tuple's last index, the channels being the last bases) it is the entry of h_k(u) over the other indices
// (h_0 = 1: the entry of t_0 alone is 1, the others 0); with two or more channels it is 0. g(u) and h_k(u)
// are composed in p by the chain rule of a node of one input (g^(j)(u0) = rho_j, h_k^(j)(u0) = 1 if j = k
// else 0), in the type of u, so that only z is a value over the NB bases.
template <int Rp, int KC, class UV>
LAPLACE_HD void smooth_zeta(const UV& u, const smooth_unit_rows<KC>& S,
                            predictor_value<Rp - 1 + KC, value_order<KC>>& z) {
  constexpr int RL = Rp - 1, NB = RL + KC;
  const UV* in[1] = {&u};
  double f[5][1];
  UV g, h[KC];
  for (int m = 0; m < 5; ++m) f[m][0] = m < KC ? S.rho[m + 1] : 0.0;
  chain_rule_upto<Rp, 1, KC>(in, f[0], f[1], f[2], f[3], f[4], g);
  for (int k = 1; k < KC; ++k) {
    for (int m = 0; m < 5; ++m) f[m][0] = m + 1 == k ? 1.0 : 0.0;
    chain_rule_upto<Rp, 1, KC>(in, f[0], f[1], f[2], f[3], f[4], h[k]);
  }
  z.v = S.rho[0];
  unsigned channels = 0u;
  for (int k = 0; k < KC; ++k) channels |= 1u << (RL + k);
  z.support = u.support | channels;
  for (int m = 1; m <= KC; ++m) {
    // the sorted tuples of m bases in lexicographic order, which is the packed order (predictor_tensor.hpp)
    int x[5] = {0, 0, 0, 0, 0};
    for (int pos = 0;; ++pos) {
      int nch = 0;
      for (int j = 0; j < m; ++j) nch += x[j] >= RL ? 1 : 0;
      double v = 0.0;
      if (nch == 0) {
        v = tensor_entry(g, m, packed_entry<Rp>(x, m));
      } else if (nch == 1) {
        const int k = x[m - 1] - RL;
        if (m == 1) v = k == 0 ? 1.0 : 0.0;
        else if (k > 0) v = tensor_entry(h[k], m - 1, packed_entry<Rp>(x, m - 1));
      }
      switch (m) {
        case 1: z.d1[pos] = v; break;
        case 2: z.d2[pos] = v; break;
        case 3: z.d3[pos] = v; break;
        case 4: z.d4[pos] = v; break;
        default: z.d5[pos] = v; break;
      }
      int j = m - 1;
      while (j >= 0 && x[j] == NB - 1) --j;
      if (j < 0) break;
      ++x[j];
      for (int l = j + 1; l < m; ++l) x[l] = x[j];
    }
  }
}

// p = (eta_0..eta_{RL-1}, zeta) over the bases, as the chain rule from p reads it: units for the eta (E, RL of
// them) and zeta (z)
template <int Rp, int KC, class UV>
LAPLACE_HD void smooth_p_inputs(const UV& u, const smooth_unit_rows<KC>& S,
                                predictor_value<Rp - 1 + KC, value_order<KC>>* E,
                                predictor_value<Rp - 1 + KC, value_order<KC>>& z,
                                const predictor_value<Rp - 1 + KC, value_order<KC>>** pin) {
  constexpr int RL = Rp - 1;
  for (int r = 0; r < RL; ++r) E[r] = linear_predictor_value<RL + KC, value_order<KC>>(r, 0.0), pin[r] = &E[r];
  smooth_zeta<Rp, KC>(u, S, z);
  pin[RL] = &z;
}

// The row kernels' spread for a unit of a smooth model (route b2), which does not depend on the distrib:
// g1 = dl/dp and h2 (observed: d2 l / dp2 packed; expected: the weighted information in p, packed) carried
// to the bases by one chain rule, then spread over the leaf list into gl and Hl as the design entries are in
// the body of assemble_rows(). KC = 1 (gradient, expected information: only J = dp/db) or 2 (observed).
template <int Rp, int KC, bool Hess, bool Observed, class UV>
LAPLACE_HD_NOINLINE void smooth_spread_rows(const row_model_view& M, int i, const double* xl, const UV& u, double wi,
                                            const double* g1, const double* h2, double* gl, double* Hl) {
  constexpr int RL = Rp - 1, NB = RL + KC;
  using VB = predictor_value<NB, value_order<KC>>;
  smooth_unit_rows<KC> S;
  smooth_unit_rows_at<KC>(M, i, RL, u.v, xl, S);
  VB E[RL > 0 ? RL : 1], z;
  const VB* pin[Rp];
  smooth_p_inputs<Rp, KC>(u, S, E, z, pin);
  VB ob;
  chain_rule_d1<NB, Rp>(pin, g1, ob);
  for (int e = 0; e < S.n(); ++e) {
    const int s = S.slot(e);
    if (s >= 0) gl[s] -= wi * S.value(e) * ob.d1[S.base(e)];
  }
  if constexpr (Hess) {
    double info[NB * (NB + 1) / 2];
    if constexpr (Observed) {
      chain_rule_d2<NB, Rp>(pin, g1, h2, ob);
      for (int q = 0; q < NB * (NB + 1) / 2; ++q) info[q] = -wi * ob.d2[q];
    } else {
      // J' I J: the expected information has no term in the second derivatives of p
      for (int a = 0; a < NB; ++a)
        for (int c = a; c < NB; ++c) {
          double t = 0.0;
          for (int p = 0; p < Rp; ++p)
            for (int q = 0; q < Rp; ++q)
              t += h2[p <= q ? packed_pair(p, q, Rp) : packed_pair(q, p, Rp)] * pin[p]->d1[a] * pin[q]->d1[c];
          info[packed_pair(a, c, NB)] = t;
        }
    }
    for (int e1 = 0; e1 < S.n(); ++e1) {
      const int s1 = S.slot(e1);
      if (s1 < 0) continue;
      const double v1 = S.value(e1);
      const int p1 = S.base(e1);
      for (int e2 = 0; e2 <= e1; ++e2) {
        const int s2 = S.slot(e2);
        if (s2 < 0) continue;
        const int p2 = S.base(e2);
        double c = v1 * S.value(e2) * info[p1 <= p2 ? packed_pair(p1, p2, NB) : packed_pair(p2, p1, NB)];
        if (e1 != e2 && s1 == s2) c *= 2.0;  // both orders of the pair fall on the diagonal
        Hl[s1 >= s2 ? lower_index(s1, s2) : lower_index(s2, s1)] += c;
      }
    }
  } else {
    (void)h2, (void)Hl;
  }
}

// rows of a run-time length in one flat buffer, p[r][c] = p[r * ld + c]: the scratch route's two-index sums
struct scratch_rows {
  double* p;
  int ld;
  KOKKOS_INLINE_FUNCTION double* operator[](int r) const { return p + r * ld; }
};

template <class D, row_quantity Q, bool Resp = false>
struct kernel_sizes {
  static constexpr int P = D::n_params + (Resp ? 1 : 0);  // the distrib's inputs in the node layer: theta, then y
  static constexpr int K = Q == row_quantity::value ? 0 : (Q == row_quantity::observed_information ? 2 : 1);
  static constexpr bool want_g = Q != row_quantity::value;
  static constexpr bool want_h = Q == row_quantity::observed_information || Q == row_quantity::expected_information;
  static constexpr int LC = row_stack_local_capacity;
  static constexpr int NH = want_h ? LC * (LC + 1) / 2 : 1;
  static constexpr int NT = want_h ? static_cast<int>(information_rows_doubles(LC, 10)) : 1;  // four units of at most 4 predictors
};

}  // namespace detail_rows

}  // namespace laplace::engine

// the node layer's run-time form: E, P and the inputs of a node at run time, its arrays in a workspace
// (with several smooths, over the list of the entries that can differ from zero)
#include <laplace/engine/detail/smooth_list_rows.hpp>
#include <laplace/engine/detail/runtime_rows.hpp>
// a response through a node: the distrib's tensors at P + 1 inputs (theta, y)
#include <laplace/engine/detail/response_input.hpp>

namespace laplace::engine::detail_rows {

// The unit's response, log-density and its derivatives of order K, read by the bodies of the row kernels and
// of the outer pass. Without a response node (Resp false) they are the distrib's own at the data y, the code of
// every other model; with one, y is the value th[P] and the derivatives are in (theta, y) at P + 1 inputs. The
// contribution value c = th[P + 1] (forward() writes it when the model has one) enters the value here; its
// derivatives are added by the node layer after the chain rule (add_contribution).
template <bool Resp, class D>
LAPLACE_HD double unit_response(const double* th, const double* rec) {
  if constexpr (Resp) return th[D::n_params];
  else return rec[0];
}
template <bool Resp, class D>
LAPLACE_HD double unit_log_density(const row_model_view& M, const D& d, double y, const double* th) {
  if constexpr (Resp) return log_density(d, y) + (M.has_contribution ? th[D::n_params + 1] : 0.0);
  else return (void)M, (void)th, log_density(d, y);
}
template <int K, bool Resp, class D>
LAPLACE_HD auto unit_log_density_dk(const row_model_view& M, const D& d, double y) {
  if constexpr (Resp) return (void)M, response_input_dk<K>(d, y);
  else if constexpr (K == 1) return (void)M, log_density_d1(d, y);
  else if constexpr (K == 2) return (void)M, log_density_d2(d, y);
  else if constexpr (K == 3) return (void)M, log_density_d3(d, y);
  else if constexpr (K == 4) return (void)M, log_density_d4(d, y);
  else return (void)M, log_density_d5(d, y);
}

}  // namespace laplace::engine::detail_rows

namespace laplace::engine {

namespace detail_layer {

// The node layer (plan composer_1c_plan.md): the part of a unit's work that does not depend on the distrib.
// forward() computes eta from the design, walks the nodes and returns theta; backward() carries the distrib's
// derivatives in theta to the E linear predictors (chain rule from P to E) and spreads them over the design
// entries. Both are compiled once per (P, order) and shared by every distrib with P parameters; E (M.R, plus one
// in a smooth model, route b2) is chosen by a switch inside them, so that a distrib's body has none. The values
// of the walk pass from forward() to backward() in a buffer the body keeps on its stack, sized for E = 4.
inline constexpr int layer_compile_time_capacity = 4;

template <int K>
inline constexpr std::size_t value_buffer_bytes =
    (layer_compile_time_capacity + row_node_capacity) * sizeof(predictor_value<layer_compile_time_capacity, detail_rows::value_order<K>>);

// the number E of directions of model M's unit tensors: its linear predictors, plus zeta for each smooth
LAPLACE_HD int layer_directions(const row_model_view& M) { return M.R + M.n_smooths; }

template <int E, int P, int K, bool Smooth>
LAPLACE_HD void forward_at(const row_model_view& M, int i, const double* xl, unsigned char* buf, double* th) {
  using V = predictor_value<E, detail_rows::value_order<K>>;
  V* const val = reinterpret_cast<V*>(buf);
  double eta[E];
  for (int r = 0; r < E; ++r) eta[r] = M.has_offset && r < M.R ? M.offset(i, r) : 0.0;  // E = M.R + 1 in a smooth model
  for (int e = 0; e < M.width; ++e) {
    const int s = M.design_slot(i, e);
    if (s >= 0) eta[M.entry_predictor(e)] += M.design_value(i, e) * xl[s];
  }
  for (int r = 0; r < E; ++r) val[r] = linear_predictor_value<E, detail_rows::value_order<K>>(r, eta[r]);
  detail_rows::walk_nodes<E, K, Smooth>(M, i, val, xl);
  for (int j = 0; j < P; ++j) th[j] = val[M.param_value[j]].v;
  if (M.has_contribution) th[P] = val[M.param_value[P]].v;  // a response model: P = n_params + 1, th has P + 1
}

// eta, the walk of unit i to order K and theta; the values stay in buf for backward()
template <int P, int K, bool Smooth>
LAPLACE_HD_NOINLINE void forward(const row_model_view& M, int i, const double* xl, unsigned char* buf, double* th) {
  switch (layer_directions(M)) {
    case 1: if constexpr (!Smooth) forward_at<1, P, K, Smooth>(M, i, xl, buf, th); break;
    case 2: forward_at<2, P, K, Smooth>(M, i, xl, buf, th); break;
    case 3: forward_at<3, P, K, Smooth>(M, i, xl, buf, th); break;
    default: forward_at<4, P, K, Smooth>(M, i, xl, buf, th); break;
  }
}

// all values of unit i (predictors and nodes), plain numbers, no derivatives
template <bool Smooth>
LAPLACE_HD void forward_all_values(const row_model_view& M, int i, const double* xl, double* v) {
  const int E = layer_directions(M);
  for (int r = 0; r < E; ++r) v[r] = M.has_offset && r < M.R ? M.offset(i, r) : 0.0;
  for (int e = 0; e < M.width; ++e) {
    const int s = M.design_slot(i, e);
    if (s >= 0) v[M.entry_predictor(e)] += M.design_value(i, e) * xl[s];
  }
  detail_rows::walk_node_values<Smooth>(M, i, v, xl);
}

// the values alone (the value kernel): plain numbers, no derivatives
template <int P, bool Smooth>
LAPLACE_HD void forward_values(const row_model_view& M, int i, const double* xl, double* th) {
  double v[row_value_capacity];
  forward_all_values<Smooth>(M, i, xl, v);
  for (int j = 0; j < P; ++j) th[j] = v[M.param_value[j]];
  if (M.has_contribution) th[P] = v[M.param_value[P]];
}

// A response through a node with a contribution value c (the log Jacobian of the transformed response): c is part
// of the unit's log-density but not an input of the distrib, so its derivatives in the E directions, which the walk
// has already computed, are added to the unit's tensor of order k after the distrib's chain rule. c is the value
// param_value[P], P the layer's inputs (n_params + 1); n is the size of the order-k block.
LAPLACE_HD void add_contribution(double* out, const double* c, int n) {
  for (int q = 0; q < n; ++q) out[q] += c[q];
}

// The row kernels' backward pass of unit i at E directions: l1 = dl/dtheta and h (observed information: d2 l
// packed; expected: the distrib's information I packed; else unused) carried to eta, then spread into gl and Hl
template <int E, int P, row_quantity Q, bool Smooth>
LAPLACE_HD void row_backward_at(const row_model_view& M, int i, const double* xl, const unsigned char* buf,
                                double wi, const double* l1, const double* h, double* gl, double* Hl, double* kept) {
  constexpr int R = E, NP = R * (R + 1) / 2;
  constexpr bool want_h = Q == row_quantity::observed_information || Q == row_quantity::expected_information;
  constexpr int K = Q == row_quantity::observed_information ? 2 : 1;
  using V = predictor_value<R>;
  const V* const val = reinterpret_cast<const V*>(buf);
  const V* pin[P];
  for (int j = 0; j < P; ++j) pin[j] = &val[M.param_value[j]];
  V out;
  chain_rule_d1<R, P>(pin, l1, out);
  const V* const cv = M.has_contribution ? &val[M.param_value[P]] : nullptr;  // never in a smooth model
  if (cv) add_contribution(out.d1, cv->d1, R);
  if constexpr (Smooth) {
    // a smooth model (route b2): out is in p = (eta, zeta); the spread over the bases and the leaf list does not
    // depend on the distrib (detail_rows::smooth_spread_rows)
    const auto& uv = val[M.nodes[M.smooth_node].input[0]];
    if constexpr (!want_h) {
      detail_rows::smooth_spread_rows<R, K, false, false>(M, i, xl, uv, wi, out.d1, nullptr, gl, Hl);
    } else if constexpr (Q == row_quantity::observed_information) {
      chain_rule_d2<R, P>(pin, l1, h, out);
      detail_rows::smooth_spread_rows<R, K, true, true>(M, i, xl, uv, wi, out.d1, out.d2, gl, Hl);
    } else {
      double ip[NP];  // the weighted expected information in p
      for (int ra = 0; ra < R; ++ra)
        for (int rb = ra; rb < R; ++rb) {
          double t = 0.0;
          for (int j = 0; j < P; ++j)
            for (int k = 0; k < P; ++k)
              t += h[j <= k ? packed_pair(j, k, P) : packed_pair(k, j, P)] * pin[j]->d1[ra] * pin[k]->d1[rb];
          ip[packed_pair(ra, rb, R)] = wi * t;
        }
      detail_rows::smooth_spread_rows<R, K, true, false>(M, i, xl, uv, wi, out.d1, ip, gl, Hl);
    }
    return;
  }
  for (int e = 0; e < M.width; ++e) {
    const int s = M.design_slot(i, e);
    if (s >= 0) gl[s] -= wi * M.design_value(i, e) * out.d1[M.entry_predictor(e)];
  }
  if constexpr (want_h) {
    double info[NP];  // the information of the unit in eta, packed on sorted pairs
    if constexpr (Q == row_quantity::observed_information) {
      chain_rule_d2<R, P>(pin, l1, h, out);
      if (cv) add_contribution(out.d2, cv->d2, NP);
      for (int q = 0; q < NP; ++q) info[q] = -wi * out.d2[q];
    } else {
      for (int ra = 0; ra < R; ++ra)
        for (int rb = ra; rb < R; ++rb) {
          double t = 0.0;
          for (int j = 0; j < P; ++j)
            for (int k = 0; k < P; ++k)
              t += h[j <= k ? packed_pair(j, k, P) : packed_pair(k, j, P)] * pin[j]->d1[ra] * pin[k]->d1[rb];
          info[packed_pair(ra, rb, R)] = wi * t;
        }
    }
    if (kept != nullptr) {
      for (int q = 0; q < NP; ++q) kept[q] = info[q];
      return;
    }
    for (int e1 = 0; e1 < M.width; ++e1) {
      const int s1 = M.design_slot(i, e1);
      if (s1 < 0) continue;
      const double v1 = M.design_value(i, e1);
      const int p1 = M.entry_predictor(e1);
      for (int e2 = 0; e2 <= e1; ++e2) {
        const int s2 = M.design_slot(i, e2);
        if (s2 < 0) continue;
        const int p2 = M.entry_predictor(e2);
        double c = v1 * M.design_value(i, e2) * info[p1 <= p2 ? packed_pair(p1, p2, R) : packed_pair(p2, p1, R)];
        if (e1 != e2 && s1 == s2) c *= 2.0;  // both orders of the pair fall on the diagonal
        Hl[s1 >= s2 ? detail_rows::lower_index(s1, s2) : detail_rows::lower_index(s2, s1)] += c;
      }
    }
  } else {
    (void)h, (void)Hl, (void)kept;
  }
}

// `kept`: when it is given, the unit's information in its predictors is written there and not spread into Hl
template <int P, row_quantity Q, bool Smooth>
LAPLACE_HD_NOINLINE void row_backward(const row_model_view& M, int i, const double* xl, const unsigned char* buf,
                                      double wi, const double* l1, const double* h, double* gl, double* Hl,
                                      double* kept = nullptr) {
  switch (layer_directions(M)) {
    case 1: if constexpr (!Smooth) row_backward_at<1, P, Q, Smooth>(M, i, xl, buf, wi, l1, h, gl, Hl, kept); break;
    case 2: row_backward_at<2, P, Q, Smooth>(M, i, xl, buf, wi, l1, h, gl, Hl, kept); break;
    case 3: row_backward_at<3, P, Q, Smooth>(M, i, xl, buf, wi, l1, h, gl, Hl, kept); break;
    default: row_backward_at<4, P, Q, Smooth>(M, i, xl, buf, wi, l1, h, gl, Hl, kept); break;
  }
}

}  // namespace detail_layer

namespace detail_rows {

// whether distrib D has an expected information: a multivariate one when it declares it, a univariate one unless it is
// censored (the generic routes compute it for a distrib that declares none)
template <class D>
constexpr bool distrib_has_expected_information() {
  if constexpr (distrib::multivariate_distrib<D>) return distrib::mv_unit_has_expected_info<D>;
  else return !distrib::distrib_is_censored<D>();
}

// refuses the expected information that `who` was asked for where distrib D has none
template <class D>
void check_kernel_expected_information(const char* who) {
  if constexpr (!distrib_has_expected_information<D>())
    throw std::invalid_argument(std::string(who) +
                                ": this distrib has no expected information: it is censored, or it is a multivariate "
                                "distrib that declares none; use the observed information");
  else
    (void)who;
}

}  // namespace detail_rows

/**
 * \ingroup engine_row_kernels
 * \brief Executes the Kokkos row kernel for distribution `D`, \f$R\f$ predictors, and quantity `Q`, adding into `acc`.
 *
 * Launches one work item per unit block over `M.n_blocks` on `row_model_view::exec` using
 * `Kokkos::Experimental::ScatterView`. Evaluates pointwise nodes only up to order 0 (`value`),
 * 1 (`gradient` or `expected_information`), or 2 (`observed_information`). `acc` must have length
 * \f$1\f$ (`value`), \f$1 + N\f$ (`gradient`), or \f$1 + N + \f$ `row_model_view::information_size`
 * (`observed_information` or `expected_information`), where \f$N = \f$ `M.n_coordinates()`.
 * Throws `std::invalid_argument` for `Q = row_quantity::expected_information` on a distrib without
 * an expected information (censored, or a multivariate one that declares none).
 *
 * \tparam D Distribution type satisfying \ref distrib_core (`D::n_params <= row_param_capacity`).
 * \tparam Q Quantity to assemble (`row_quantity`).
 * \tparam Smooth Whether the model has a smooth_of_value node (`M.smooth_node >= 0`); a smooth model's kernel is
 *         a separate instantiation, so that the kernels of the other models carry none of its code or stack.
 * \tparam Resp Whether the model's response comes through a node (`M.has_response`); its kernel composes the
 *         distrib at \f$P + 1\f$ inputs and is a separate instantiation too (never with `Smooth`).
 * \param M Built device model view.
 * \param instance The distrib the model holds; each unit's law is distrib::distrib_at_unit(instance,
 *        theta, fields), with the fields read from the unit's record after its response.
 * \param x Device view of coordinates of length \f$N\f$.
 * \param acc Device accumulator view initialized by the caller; contributions are added into it.
 *
 * \see assemble_row_model(), row_quantity, row_model_view, \ref engine
 */
template <class D, row_quantity Q, bool Smooth = false, bool Resp = false>
void assemble_rows(const row_model_view& M, const D& instance,
                   const Kokkos::View<const double*, row_model_view::mem>& x, const row_model_view::dview& acc) {
  if ((M.smooth_node >= 0) != Smooth)
    throw std::invalid_argument("assemble_rows: Smooth must say whether the model has a smooth_of_value node");
  if (M.has_response != Resp)
    throw std::invalid_argument("assemble_rows: Resp must say whether the model has a response through a node");
  static_assert(!(Smooth && Resp), "a response through a node with a smooth_of_value node is not in this version");
  static_assert(!(Resp && Q == row_quantity::expected_information),
                "the expected information with a transformed response is not in this version");
  if constexpr (Q == row_quantity::expected_information)
    detail_rows::check_kernel_expected_information<D>("assemble_rows");
  using exec = row_model_view::exec;
  using SV = Kokkos::Experimental::ScatterView<double*, typename row_model_view::dview::array_layout, exec>;
  // the sizes are members of a type, not local constants: nvcc refuses a local constant that an
  // extended lambda first reads inside if constexpr
  using S = detail_rows::kernel_sizes<D, Q, Resp>;
  static_assert(S::P <= row_param_capacity, "the distrib has more parameters than row_param_capacity");
  const int N = M.n_coordinates();
  const exec space = detail_row_space::row_space(detail_row_space::pass_work<D>(M));
  SV sv(space, acc);
  const int Lh = M.n_local();
  // the node layer's run-time form (detail_runtime) runs on the scratch route only, its workspace after the sums
  const bool rt = S::want_g && row_runtime_layer(M);
  if (Lh <= S::LC && !detail_scratch::force_scratch_route && !rt) {
    // the stack route: the block's sums in arrays of row_stack_local_capacity
#define LAPLACE_ENGINE_ROWS_RT 0
    detail_device_stack::clear_device_launch_error();
    Kokkos::parallel_for(
        "laplace::engine::assemble_rows", Kokkos::RangePolicy<exec>(space, 0, M.n_blocks), LAPLACE_KERNEL_LAMBDA(const int b) {
          auto a = sv.access();
          (void)N, (void)instance;  // captured here: nvcc refuses a first capture inside if constexpr
          const int L = M.n_local();
          double xl[S::LC];
          for (int s = 0; s < L; ++s) xl[s] = x(M.global_index(s, b));
          double f = 0.0, gl[S::want_g ? S::LC : 1], Hl[S::NH];
#if !defined(KOKKOS_ENABLE_CUDA)
          double four[S::NT];
#endif
#ifndef LAPLACE_DOXYGEN  // the body is not documented
#include <laplace/engine/detail/row_block_body.inc>
#endif
        });
    detail_device_stack::check_device_launch("laplace::engine::assemble_rows");
#undef LAPLACE_ENGINE_ROWS_RT
  } else {
    // the scratch route: one block per thread, its sums in a slot of the model's scratch buffer (row_model_view::scratch_buffer)
    using team_policy = Kokkos::TeamPolicy<exec>;
    using member = typename team_policy::member_type;
    const std::size_t bytes = row_block_scratch_bytes(M, Q);
    const int ts = row_scratch_team_size(bytes);
    if (ts == 0) throw std::invalid_argument("assemble_rows: a thread's scratch buffer exceeds a team's level-1 scratch");
    team_policy pol(space, (M.n_blocks + ts - 1) / ts, ts);
    const detail_scratch::scratch_token token(space);
    const int slots = detail_scratch::scratch_slots(M.n_blocks, token);
    detail_scratch::reserve_scratch(M, bytes, slots);
    const row_model_view::dview buf = M.scratch_buffer;
    const std::size_t stride = detail_scratch::slot_doubles(bytes);
    const bool by_token = slots < M.n_blocks;
#define LAPLACE_ENGINE_ROWS_RT 1
    detail_device_stack::clear_device_launch_error();
    Kokkos::parallel_for(
        "laplace::engine::assemble_rows_scratch", pol, LAPLACE_KERNEL_LAMBDA(const member& t) {
          const int b = t.league_rank() * t.team_size() + t.team_rank();
          if (b >= M.n_blocks) return;
          auto a = sv.access();
          (void)N, (void)instance, (void)bytes, (void)rt, (void)stride, (void)by_token;
          const int L = M.n_local();
          const int slot = by_token ? token.acquire() : b;
          double* const xl = buf.data() + static_cast<std::size_t>(slot) * stride;
          for (int s = 0; s < L; ++s) xl[s] = x(M.global_index(s, b));
          double f = 0.0;
          double* const gl = xl + L;
          double* const Hl = gl + (S::want_g ? L : 0);
          double* const ws = Hl + (S::want_h ? L * (L + 1) / 2 : 0);  // the run-time layer's workspace
#if !defined(KOKKOS_ENABLE_CUDA)
          double* const four = ws;  // never with that layer
#endif
#ifndef LAPLACE_DOXYGEN  // the body is not documented
#include <laplace/engine/detail/row_block_body.inc>
#endif
          if (by_token) token.release(slot);
        });
    detail_device_stack::check_device_launch("laplace::engine::assemble_rows_scratch");
#undef LAPLACE_ENGINE_ROWS_RT
  }
  sv.contribute_into(space, acc);
  space.fence("laplace::engine::assemble_rows");
}

namespace detail_rows {

template <class D, bool Smooth, bool Resp = false>
void run_quantity_as(const row_model& m, const D& instance, const Kokkos::View<const double*, row_model_view::mem>& x,
                     row_quantity q, const row_model_view::dview& acc) {
  switch (q) {
    case row_quantity::value: assemble_rows<D, row_quantity::value, Smooth, Resp>(m.view, instance, x, acc); break;
    case row_quantity::gradient: assemble_rows<D, row_quantity::gradient, Smooth, Resp>(m.view, instance, x, acc); break;
    case row_quantity::observed_information:
      assemble_rows<D, row_quantity::observed_information, Smooth, Resp>(m.view, instance, x, acc);
      break;
    case row_quantity::expected_information:
      if constexpr (Resp)
        throw std::invalid_argument("assemble_row_model: the expected information with a transformed response is not "
                                    "in this version");
      else
        assemble_rows<D, row_quantity::expected_information, Smooth>(m.view, instance, x, acc);
      break;
    case row_quantity::complete_data_information:  // refused by assemble_row_model_x before any kernel
      throw std::invalid_argument("assemble_row_model: the complete-data information is defined for a latent class per "
                                  "group only");
  }
}

// a model with a response through a node needs the kernels that only a response_distrib_list compiles, and a
// continuous distrib
template <class D>
void check_response_compiled(const row_model& m, bool compiled, const char* where) {
  if (!m.view.has_response) return;
  if (!compiled)
    throw std::invalid_argument(std::string(where) +
                                ": the model has a response through a node, whose kernels are compiled only for a "
                                "response_distrib_list: name the distribs in a response_distrib_list");
  if (D::kind != distrib::distrib_kind::continuous)
    throw std::invalid_argument(std::string(where) + ": a response through a node needs a continuous distrib");
  if (distrib::distrib_has_response_bounds<D>())
    throw std::invalid_argument(std::string(where) +
                                ": a response through a node needs a distrib whose data fields hold no point of the "
                                "response's scale: the node would not move the ends of the interval or of the window");
}

// the same for the distrib of the list that model m names; an index outside the list is refused elsewhere
template <class List>
bool model_distrib_has_expected_information(const row_model& m) {
  bool has = true;
  [&]<class... Ds>(distrib_list<Ds...>) {
    int k = 0;
    ((has = has && (k++ != m.distrib || distrib_has_expected_information<Ds>())), ...);
  }(List{});
  return has;
}

// refuses the expected information that `who` was asked for where the distrib of model m has none
template <class List>
void check_expected_information(const row_model& m, const std::string& who) {
  if (!model_distrib_has_expected_information<List>(m))
    throw std::invalid_argument(who + ": the distrib of the model (number " + std::to_string(m.distrib) +
                                " of its list) has no expected information: it is censored, or it is a multivariate "
                                "distrib that declares none; use the observed information");
}

// whether the distrib of the list that model m names is a multivariate distrib
template <class List>
bool model_distrib_is_vector(const row_model& m) {
  bool vec = false;
  [&]<class... Ds>(distrib_list<Ds...>) {
    int k = 0;
    ((vec = vec || (k++ == m.distrib && distrib::multivariate_distrib<Ds>)), ...);
  }(List{});
  return vec;
}

// a model with a smooth_of_value node needs the kernels that only a smooth_distrib_list compiles
inline void check_smooth_compiled(const row_model& m, bool compiled, const char* where) {
  if (m.view.smooth_node >= 0 && !compiled)
    throw std::invalid_argument(std::string(where) +
                                ": the model has a smooth_of_value node, whose kernels are compiled only for a "
                                "smooth_distrib_list: name the distribs in a smooth_distrib_list");
}

// whether model m was built for distrib D: its parameter count, its data fields (the record's width) and
// the type of the instance it holds
template <class D>
void check_distrib(const row_model& m) {
  if (m.view.P != D::n_params) throw std::invalid_argument("row model: the model was built for another distrib");
  constexpr int Q = distrib::distrib_n_data<D>();
  static_assert(Q <= row_data_capacity, "the distrib declares more data fields than row_data_capacity");
  const D instance = model_instance<D>(m);
  if (m.view.unit_record_size != distrib::distrib_unit_record_size(instance)) {
    std::string names;
    if constexpr (Q > 0)
      for (int j = 0; j < Q; ++j) names += std::string(j ? ", " : " (") + D::data_fields[j].name + (j + 1 == Q ? ")" : "");
    throw std::invalid_argument("row model: the distrib declares " + std::to_string(Q) + " data field" +
                                (Q == 1 ? "" : "s") + names + " and the model gives " +
                                std::to_string(m.view.unit_record_size - 1) + " (row_model_spec::distrib_data)");
  }
}

// RecursionLaw: detail_recursion::law_in_passes of the list and D
template <class D, bool CompileSmooth, bool CompileResp = false, class RecursionLaw = void, bool CompileLatent = false>
void run_distrib(const row_model& m, const Kokkos::View<const double*, row_model_view::mem>& x, row_quantity q,
                 const row_model_view::dview& acc) {
  check_distrib<D>(m);
  if (m.latent.n_classes > 0) {  // a latent class per group: the passes of detail/latent_class_passes.hpp
    if constexpr (CompileLatent) {
      detail_latent::assemble_latent<D>(m, model_instance<D>(m), x, q, acc);
      return;
    } else {
      throw std::invalid_argument("assemble_row_model: the model has a latent class per group, whose kernels are "
                                  "compiled only for a latent_class_distrib_list: name the distribs in a "
                                  "latent_class_distrib_list");
    }
  }
  if (m.rec.n_series > 0) {  // a recursive model: the passes of detail/recursion_passes.hpp
    if constexpr (!std::is_void_v<RecursionLaw>) {
      detail_recursion::assemble_recursive<RecursionLaw>(m, RecursionLaw{model_instance<D>(m)}, x, q, acc);
      return;
    } else {
      throw std::invalid_argument("assemble_row_model: the model has a recursion, whose kernels are compiled only "
                                  "for a recursive_distrib_list: name the distribs in a recursive_distrib_list, or the "
                                  "mixtures of a hidden Markov chain in a hidden_chain_distrib_list");
    }
  }
  check_smooth_compiled(m, CompileSmooth, "assemble_row_model");
  check_response_compiled<D>(m, CompileResp, "assemble_row_model");
  const D instance = model_instance<D>(m);
  if constexpr (CompileResp && D::kind == distrib::distrib_kind::continuous) {
    if (m.view.has_response) {  // a response through a node: the kernels at P + 1 inputs
      run_quantity_as<D, false, true>(m, instance, x, q, acc);
      return;
    }
  }
  if constexpr (CompileSmooth) {
    if (m.view.smooth_node >= 0) {  // a smooth model's kernels are instantiated with Smooth
      run_quantity_as<D, true>(m, instance, x, q, acc);
      return;
    }
  }
  run_quantity_as<D, false>(m, instance, x, q, acc);
}

// Overloads for multivariate distributions (defined in detail/vector_unit_rows.hpp).
template <distrib::multivariate_distrib D>
void check_distrib(const row_model& m);

template <distrib::multivariate_distrib D>
void check_response_compiled(const row_model& m, bool compiled, const char* where);

template <distrib::multivariate_distrib D, bool CompileSmooth, bool CompileResp = false, class RecursionLaw = void,
          bool CompileLatent = false>
void run_distrib(const row_model& m, const Kokkos::View<const double*, row_model_view::mem>& x, row_quantity q,
                 const row_model_view::dview& acc);

}  // namespace detail_rows

/**
 * \ingroup engine_row_kernels
 * \brief Checks that a built model fits the distrib it indexes in `List`.
 *
 * Throws `std::invalid_argument`, with the reason, if `m.distrib` is outside `List`, if `m.view.P` is not
 * the distrib's `n_params`, if the number of data fields the model gives (`row_model_spec::distrib_data`)
 * is not the number the distrib declares (distrib::distrib_n_data(), 0 when it declares none), or if the
 * model has a smooth_of_value node and `List` is not a smooth_distrib_list. The objectives call it at
 * construction and assemble_row_model() before every launch. Runs on the host.
 *
 * \tparam List `distrib_list` of distribution types that `m.distrib` may index (smooth_distrib_list for a model
 *         with a smooth_of_value node).
 * \param m Built model from build_row_model().
 * \see assemble_row_model(), row_model_spec, \ref engine
 */
template <class List>
void check_row_model_distrib(const row_model& m) {
  bool found = false;
  [&]<class... Ds>(distrib_list<Ds...>) {
    int k = 0;
    ((k++ == m.distrib ? (detail_rows::check_distrib<Ds>(m),
                          detail_rows::check_response_compiled<Ds>(m, distrib_list_compiles_response_v<List>, "row model"),
                          found = true)
                       : false),
     ...);
  }(List{});
  if (!found) throw std::invalid_argument("row model: the distrib index is outside the list");
  detail_rows::check_smooth_compiled(
      m, distrib_list_compiles_smooth_v<List> || detail_rows::model_distrib_is_vector<List>(m), "row model");
}

namespace detail_rows {

template <class List>
void assemble_row_model_x(const row_model& m, const Kokkos::View<const double*, row_model_view::mem>& x, row_quantity q,
                          row_assembly& out) {
  const int N = m.n_coordinates();
  const int I = m.view.information_size;
  const bool g = q != row_quantity::value;
  const bool h = q == row_quantity::observed_information || q == row_quantity::expected_information ||
                 q == row_quantity::complete_data_information;
  if (q == row_quantity::complete_data_information && m.latent.n_classes == 0)
    throw std::invalid_argument("assemble_row_model: the complete-data information is defined for a latent class per "
                                "group only (row_reduction_kind::log_sum_exp)");
  if (q == row_quantity::expected_information) check_expected_information<List>(m, "assemble_row_model");
  const int size = 1 + (g ? N : 0) + (h ? I : 0);
  row_model_view::dview acc("laplace::engine::row_assembly", size);
  bool found = false;
  [&]<class... Ds>(distrib_list<Ds...>) {
    int k = 0;
    ((k++ == m.distrib ? (detail_rows::run_distrib<Ds, distrib_list_compiles_smooth_v<List>,
                                                   distrib_list_compiles_response_v<List>,
                                                   detail_recursion::law_in_passes<List, Ds>,
                                                   distrib_list_compiles_latent_v<List>>(m, x, q, acc),
                          found = true)
                        : false),
     ...);
  }(List{});
  if (!found) throw std::invalid_argument("assemble_row_model: the distrib index is outside the list");
  auto hacc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), acc);
  out.value = hacc(0);
  out.gradient.assign(g ? N : 0, 0.0);
  for (int j = 0; g && j < N; ++j) out.gradient[j] = hacc(1 + j);
  out.information.assign(h ? I : 0, 0.0);
  for (int j = 0; h && j < I; ++j) out.information[j] = hacc(1 + N + j);
}

}  // namespace detail_rows

/**
 * \ingroup engine_row_kernels
 * \brief Runs the row kernel of quantity `q` at device coordinates `x` and copies the result to the host.
 *
 * Switches on `m.distrib` within `List` and on `m.view.R` in \f$\{1, 2, 3, 4\}\f$, allocates a zeroed
 * device accumulator, launches assemble_rows(), and copies the assembled value, gradient, and
 * arrowhead information into `out`. Throws `std::invalid_argument` if `m.distrib` is out of range,
 * the model does not fit the distrib (check_row_model_distrib()), `m.view.R` is outside \f$[1, 4]\f$,
 * `q == row_quantity::expected_information` on a distrib without an expected information (censored,
 * or a multivariate one that declares none), or if the model has a smooth_of_value node and `List` is
 * not a smooth_distrib_list. Runs on the host.
 * On a model with coordinate charts (row_model::chart_instances), `x` holds the free coordinates y; the
 * kernels run at x = h(y) and the gradient and information are returned in y (coordinate_chart.hpp).
 *
 * \tparam List `distrib_list` of distribution types that `m.distrib` may index (smooth_distrib_list for a model
 *         with a smooth_of_value node).
 * \param m Built model from build_row_model().
 * \param x Device view of coordinates of length `m.n_coordinates()`.
 * \param q Quantity to evaluate.
 * \param out Host row_assembly populated with the kernel output.
 *
 * \see assemble_rows(), distrib_list, row_assembly, \ref engine
 */
template <class List>
void assemble_row_model(const row_model& m, const Kokkos::View<const double*, row_model_view::mem>& x, row_quantity q,
                        row_assembly& out) {
  if (m.chart_instances.empty()) {
    detail_rows::assemble_row_model_x<List>(m, x, q, out);
    return;
  }
  const int N = m.n_coordinates();
  auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), x);
  std::vector<double> y(hy.data(), hy.data() + N), xx(static_cast<std::size_t>(N));
  row_chart_values(m, y.data(), xx.data());
  Kokkos::View<double*, row_model_view::mem> xd("laplace::engine::chart_x", N);
  auto hx = Kokkos::create_mirror_view(xd);
  for (int j = 0; j < N; ++j) hx(j) = xx[static_cast<std::size_t>(j)];
  Kokkos::deep_copy(xd, hx);
  detail_rows::assemble_row_model_x<List>(m, xd, q, out);
  if (q == row_quantity::value) return;
  const auto d = row_chart_tensors(m, y.data(), q == row_quantity::observed_information ? 2 : 1);
  row_chart_inner(m, d, q, out.gradient, out.information);
}

}  // namespace laplace::engine

#include <laplace/engine/detail/recursion_passes.hpp>
#include <laplace/engine/detail/latent_class_passes.hpp>
#include <laplace/engine/detail/vector_unit_rows.hpp>
