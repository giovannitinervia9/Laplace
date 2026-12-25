#pragma once

// The law of every unit of a built model at given coordinates (laplace::engine): the natural parameters that the law is
// evaluated at and the unit's log-density, which the row passes compute and do not keep.
//
// One kernel per law, over the blocks of the model, on the scratch route of the row passes. For unit i it computes the
// linear predictors (with the filtered state added in a recursion, whose path pass runs first), walks the nodes for
// their values alone (detail_rows::walk_node_values(), the walk of the value pass) and builds the law of the unit
// (distrib::distrib_at_unit(), or distrib::mv_unit_incomplete_kernel for a vector response). A latent class per group
// adds a second kernel over the groups.
//
// Every kind of model takes the same kernel, so a list needs to be of a particular kind for a recursion alone, whose
// path pass is compiled only for a recursive_distrib_list.

#include <laplace/engine/coordinate_chart.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/math/log_sum_exp_tensor.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_unit_values
 * \brief The parameters of the law of every unit and its log-density, on the host, in the order of the data.
 *
 * Tables are stored by rows: entry \f$(i, j)\f$ of a table with \f$c\f$ columns is at \f$i c + j\f$. The tables that
 * do not concern the model are empty.
 * \see row_model_unit_law_values(), \ref engine_unit_values
 */
struct unit_law_values {
  int n_units = 0;       ///< \f$n\f$
  int n_params = 0;      ///< \f$P\f$, the parameters of the law
  int n_components = 0;  ///< \f$K\f$, the components of a finite_mixture_distrib; 0 for another law
  int n_groups = 0;      ///< \f$G\f$, the groups of a latent class; 0 without one

  /// \f$n \times P\f$: the natural parameters of each unit's law, in the order of the law's parameters. In a recursion
  /// they are the filtered ones, given the past of the series.
  std::vector<double> parameters;
  /// \f$n\f$: \f$\ell_i\f$, the log-density (or log-mass) of each unit, not multiplied by its weight; in a recursion,
  /// given the past of the series. With a response through a node it is the log-density of the transformed response plus
  /// the contribution value of the model (row_model_spec::contribution_value), the log Jacobian of the transformation.
  std::vector<double> log_density;
  /// \f$n\f$: \f$w_i\f$, the weight of each unit, 1 in a model without weights.
  std::vector<double> weight;
  /// \f$n\f$, with a response through a node: the response at which the law is evaluated.
  std::vector<double> transformed_response;
  /// \f$n \times K\f$, for a finite_mixture_distrib: the log-density \f$\ell_{ik}\f$ of each component.
  std::vector<double> component_log_density;
  /// \f$G\f$, with a latent class: \f$F_g = \log \sum_k \pi_k(u_g) \prod_{i \in g} f(y_i; \theta_{ik})^{w_i}\f$, the
  /// contribution of each group to the log-likelihood; 0 for a group without units.
  std::vector<double> group_log_density;
  /// \f$G \times K\f$, with a latent class: the probability of each class given the group's responses; NaN for a group
  /// without units.
  std::vector<double> class_probability;
};

namespace detail_unit_values {

using mem = row_model_view::mem;
using xview = Kokkos::View<const double*, mem>;
using table = row_model_view::d2view;

// the results on the device, by sorted unit (and by group)
struct device_tables {
  table parameters, component;
  row_model_view::dview log_density, response;
};

// Runs body(b, ws) for every block b of M; ws holds `doubles` numbers of the thread, in a slot of the scratch buffer.
template <class Body>
void for_each_block(const char* name, const row_model_view& M, int doubles, const Body& body) {
  if (M.n_blocks == 0) return;
  using team_policy = Kokkos::TeamPolicy<row_model_view::exec>;
  using member = typename team_policy::member_type;
  const std::size_t bytes = sizeof(double) * static_cast<std::size_t>(std::max(doubles, 1));
  detail_scratch::check_scratch("row_model_unit_law_values", "pass of the values of the units", bytes, M.n_blocks,
                                M.n_coordinates(), M.scratch_memory_limit);
  const int ts = row_scratch_team_size(bytes);
  const int n_blocks = M.n_blocks;
  team_policy pol((n_blocks + ts - 1) / ts, ts);
  const detail_scratch::scratch_token token;
  const int slots = detail_scratch::scratch_slots(n_blocks, token);
  detail_scratch::reserve_scratch(M, bytes, slots);
  const row_model_view::dview buf = M.scratch_buffer;
  const std::size_t stride = detail_scratch::slot_doubles(bytes);
  const bool by_token = slots < n_blocks;
  detail_device_stack::clear_device_launch_error();
  Kokkos::parallel_for(name, pol, KOKKOS_LAMBDA(const member& t) {
    const int b = t.league_rank() * t.team_size() + t.team_rank();
    if (b >= n_blocks) return;
    const int slot = by_token ? token.acquire() : b;
    body(b, buf.data() + static_cast<std::size_t>(slot) * stride);
    if (by_token) token.release(slot);
  });
  detail_device_stack::check_device_launch(name);
}

// All the values of sorted unit i (predictors, then nodes) at the local coordinates xl, with the filtered states of a
// recursion read from its store. gas, gas_pq and regime2 have one state that enters, on the state's predictor.
// Wide: the nodes may be those of a model with a wide layer (a vector response).
template <bool Wide = false>
LAPLACE_HD void unit_values(const row_model_view& M, const detail_recursion::recursion_view& rv, int i,
                            const double* xl, double* v) {
  detail_vector::unit_links::eval_eta(M, i, xl, v);
  if (rv.n_series > 0) {
    if (rv.step == 2 || rv.step == 4) {
      for (int k = 0; k < rv.n_levels; ++k) v[rv.score_predictor[k]] += rv.store(i, rv.level_offset[k]);
    } else {
      v[rv.state_predictor] += rv.store(i, 0);
    }
  }
  detail_rows::walk_node_values<true, Wide>(M, i, v, xl);
}

template <class D>
constexpr int mixture_components() {
  if constexpr (detail_latent::latent_mixture_distrib<D>) return D::n_components;
  else return 0;
}

// the log-densities of the components of a finite mixture, each with the contribution c
template <class D>
LAPLACE_HD void component_log_densities(const D& d, double y, double c, double* out) {
  if constexpr (detail_latent::latent_mixture_distrib<D>) {
    for (int k = 0; k < D::n_components; ++k) out[k] = detail_rows::log_density(d.component[k], y) + c;
  } else {
    (void)d, (void)y, (void)c, (void)out;
  }
}

template <class D>
void evaluate_units(const row_model& m, const D& instance, const xview& x, const device_tables& o) {
  static_assert(D::n_params <= row_param_capacity, "the distrib has more parameters than row_param_capacity");
  const row_model_view M = m.view;
  const detail_recursion::recursion_view rv = m.rec;
  for_each_block(
      "laplace::engine::unit_law_values", M, M.n_local(), KOKKOS_LAMBDA(const int b, double* xl) {
        constexpr int P = D::n_params;
        const int L = M.n_local();
        for (int s = 0; s < L; ++s) xl[s] = x(M.global_index(s, b));
        for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
          double v[row_value_capacity], th[P];
          unit_values(M, rv, i, xl, v);
          for (int j = 0; j < P; ++j) o.parameters(i, j) = th[j] = v[M.param_value[j]];
          const double* const rec = &M.unit_record(i, 0);
          const D d = distrib::distrib_at_unit(instance, th, rec + 1);
          const double y = M.has_response ? v[M.param_value[P]] : rec[0];
          const double c = M.has_contribution ? v[M.param_value[P + 1]] : 0.0;
          if (M.has_response) o.response(i) = y;
          o.log_density(i) = detail_rows::log_density(d, y) + c;
          component_log_densities(d, y, c, o.component.data() + static_cast<std::size_t>(i) * o.component.extent(1));
        }
      });
}

template <distrib::multivariate_distrib D>
void evaluate_units(const row_model& m, const D& law, const xview& x, const device_tables& o) {
  const row_model_view M = m.view;
  const detail_recursion::recursion_view rv;  // a vector response has no recursion
  const distrib::mv_unit_incomplete_kernel<D> kernel(law, M.has_missing);
  for_each_block(
      "laplace::engine::unit_law_values_vector", M,
      M.n_local() + M.R + M.n_nodes + M.P + static_cast<int>(kernel.scratch_size(0, 0)),
      KOKKOS_LAMBDA(const int b, double* xl) {
        const int L = M.n_local();
        for (int s = 0; s < L; ++s) xl[s] = x(M.global_index(s, b));
        double* const v = xl + L;
        double* const th = v + M.R + M.n_nodes;
        for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
          unit_values<true>(M, rv, i, xl, v);
          for (int j = 0; j < M.P; ++j) o.parameters(i, j) = th[j] = v[M.parameter_value(j)];
          const auto u = kernel.prepare(&M.unit_record(i, 0), th, 0, 0, th + M.P);
          o.log_density(i) = kernel.value(u);
        }
      });
}

// F_g and the probabilities of the classes of every group, from the components' log-densities
template <class D>
void evaluate_groups(const row_model& m, const D& instance, const device_tables& o, const row_model_view::dview& F,
                     const table& prob) {
  const row_model_view M = m.view;
  const Kokkos::View<int*, mem> gb = m.latent.group_block;
  Kokkos::parallel_for(
      "laplace::engine::group_law_values", Kokkos::RangePolicy<row_model_view::exec>(0, m.latent.n_groups),
      KOKKOS_LAMBDA(const int g) {
        constexpr int K = D::n_components;
        const int b0 = gb(g), b1 = gb(g + 1);
        for (int k = 0; k < K; ++k) prob(g, k) = Kokkos::Experimental::quiet_NaN_v<double>;
        if (b0 == b1) return;
        const int first = M.block_begin(b0);
        double A[K], p[K];
        distrib::distrib_at_unit(instance, &o.parameters(first, 0), &M.unit_record(first, 0) + 1).log_weights(A);
        for (int i = first; i < M.block_end(b1 - 1); ++i) {
          const double wi = M.has_weight ? M.weight(i) : 1.0;
          for (int k = 0; k < K; ++k) A[k] += wi * o.component(i, k);
        }
        int c;
        F(g) = math::log_sum_exp_value(K, A, c, p);
        for (int k = 0; k < K; ++k) prob(g, k) = p[k];
      });
}

// The path pass stops a series at the first unit whose scaled score does not exist; the units after it keep a NaN.
inline void clear_states(const row_model& m) {
  const auto store = m.rec.store;
  const int S = m.rec.n_states;
  Kokkos::parallel_for(
      "laplace::engine::clear_states", Kokkos::RangePolicy<row_model_view::exec>(0, m.view.n),
      KOKKOS_LAMBDA(const int i) {
        for (int j = 0; j < S; ++j) store(i, j) = Kokkos::Experimental::quiet_NaN_v<double>;
      });
}

template <class View>
std::vector<double> host_rows(const View& v) {  // the rows of a view one after the other
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
  return std::vector<double>(h.data(), h.data() + h.size());
}

// a table by sorted unit, in the order of the data
template <class View>
std::vector<double> in_data_order(const row_model& m, const View& v) {
  const std::vector<double> h = host_rows(v);
  const std::size_t n = m.order.size(), c = n == 0 ? 0 : h.size() / n;
  std::vector<double> out(h.size());
  for (std::size_t p = 0; p < n; ++p)
    std::copy_n(h.begin() + static_cast<std::ptrdiff_t>(p * c), c,
                out.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(m.order[p]) * c));
  return out;
}

template <class D, bool CompileRec>
unit_law_values evaluate_law(const row_model& m, const xview& x) {
  const char* const who = "row_model_unit_law_values";
  detail_rows::check_distrib<D>(m);
  detail_rows::check_response_compiled<D>(m, true, who);
  const D instance = detail_rows::model_instance<D>(m);
  constexpr int K = mixture_components<D>();
  if (m.latent.n_classes > 0 && K != m.latent.n_classes)
    throw std::invalid_argument(std::string(who) + ": a latent class per group needs a finite_mixture_distrib with the "
                                "model's latent_classes components");
  if (m.rec.n_series > 0) {
    if constexpr (CompileRec) {
      clear_states(m);
      (void)detail_recursion::recursive_path<D>(m, instance, x);  // leaves the states in the recursion's store
    } else {
      throw std::invalid_argument(std::string(who) + ": the model has a recursion, whose kernels are compiled only for "
                                  "a recursive_distrib_list: name the distribs in a recursive_distrib_list");
    }
  }
  const int n = m.view.n;
  device_tables o;
  o.parameters = table("unit_parameters", n, m.view.P);
  o.log_density = row_model_view::dview("unit_log_density", n);
  o.component = table("unit_component", n, K);
  if (m.view.has_response) o.response = row_model_view::dview("unit_response", n);
  evaluate_units(m, instance, x, o);

  unit_law_values r;
  r.n_units = n, r.n_params = m.view.P, r.n_components = K;
  r.parameters = in_data_order(m, o.parameters);
  r.log_density = in_data_order(m, o.log_density);
  r.weight = m.view.has_weight ? in_data_order(m, m.view.weight) : std::vector<double>(static_cast<std::size_t>(n), 1.0);
  r.component_log_density = in_data_order(m, o.component);
  if (m.view.has_response) r.transformed_response = in_data_order(m, o.response);
  if constexpr (K > 0) {
    if (m.latent.n_classes > 0) {
      r.n_groups = m.latent.n_groups;
      const row_model_view::dview F("group_log_density", r.n_groups);
      const table prob("class_probability", r.n_groups, K);
      evaluate_groups(m, instance, o, F, prob);
      r.group_log_density = host_rows(F), r.class_probability = host_rows(prob);
    }
  }
  return r;
}

// at the natural coordinates x, after the coordinate charts
template <class List>
unit_law_values unit_law_values_x(const row_model& m, const xview& x) {
  unit_law_values r;
  bool found = false;
  [&]<class... Ds>(distrib_list<Ds...>) {
    int k = 0;
    ((k++ == m.distrib ? (r = evaluate_law<Ds, distrib_list_compiles_recursion_v<List>>(m, x), found = true) : false),
     ...);
  }(List{});
  if (!found) throw std::invalid_argument("row_model_unit_law_values: the distrib index is outside the list");
  return r;
}

}  // namespace detail_unit_values

/**
 * \ingroup engine_unit_values
 * \brief The parameters of the law of every unit of model `m` and the unit's log-density, at the coordinates `x`.
 *
 * The values are those of the value pass of assemble_row_model(): minus the sum of `weight` times `log_density` is its
 * value, except with a latent class per group, where the units of a group are dependent, `log_density` is the marginal
 * one of each unit and minus the sum of `group_log_density` is the value.
 *
 * Serves every model of build_row_model(). A smooth of a value, a response through a node and a latent class need no
 * list of their kind; a recursion needs a recursive_distrib_list. On law_table the law must compile everything that the
 * model needs, as for the other passes. In a series whose scaled score does not exist at a unit, where the value pass
 * gives \f$+\infty\f$, the units after that one are NaN. A recursive model keeps its states in `m`, so two calls on it
 * must not run at the same time.
 *
 * Throws `std::invalid_argument` if `x` does not have `m.n_coordinates()` numbers, if `m.distrib` is outside `List`, if
 * the model does not fit its law, or if it has a recursion and `List` is not a recursive_distrib_list;
 * law_capability_error on law_table when the law does not compile what the model needs. Runs on the host.
 * \tparam List A distrib list type that `m.distrib` indexes, or law_table (law_operations.hpp).
 * \param m Built model from build_row_model().
 * \param x Coordinates; on a model with coordinate charts, the free ones, as in assemble_row_model().
 * \return The values, in the order of the data.
 * \see unit_law_values, assemble_row_model(), recursion_path(), \ref engine_unit_values
 */
template <class List>
unit_law_values row_model_unit_law_values(const row_model& m, const std::vector<double>& x) {
  const std::vector<double> natural = row_model_chart_values(m, x);  // refuses an x of another length
  Kokkos::View<double*, row_model_view::mem> xd("laplace::engine::unit_law_values_x", natural.size());
  const auto h = Kokkos::create_mirror_view(xd);
  for (std::size_t j = 0; j < natural.size(); ++j) h(j) = natural[j];
  Kokkos::deep_copy(xd, h);
  return detail_unit_values::unit_law_values_x<List>(m, xd);
}

}  // namespace laplace::engine
