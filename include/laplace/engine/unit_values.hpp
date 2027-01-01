#pragma once

// The law of every unit of a built model at given coordinates (laplace::engine): the natural parameters that the law is
// evaluated at and the unit's log-density, which the row passes compute and do not keep.
//
// One kernel per law, over the blocks of the model, on the scratch route of the row passes. For unit i it computes the
// linear predictors (with the filtered state added in a recursion, whose path pass runs first), walks the nodes for
// their values alone (detail_rows::walk_node_values(), the walk of the value pass) and builds the law of the unit
// (distrib::distrib_at_unit(), or distrib::mv_unit_incomplete_kernel for a vector response). A latent class per group
// adds a second kernel over the groups, a hidden Markov chain one over the series, backward in time.
//
// Every kind of model takes the same kernel, so a list needs to be of a particular kind for a recursion alone, whose
// path pass is compiled only for a recursive_distrib_list or a hidden_chain_distrib_list.

#include <laplace/core/config.hpp>
#include <laplace/distrib/generic_rng.hpp>
#include <laplace/engine/coordinate_chart.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/math/log_sum_exp_tensor.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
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
  int n_levels = 0;      ///< \f$M\f$, the levels of a recursion; 0 without one

  /// \f$n \times P\f$: the natural parameters of each unit's law, in the order of the law's parameters. In a recursion
  /// they are the filtered ones, given the past of the series.
  std::vector<double> parameters;
  /// \f$n\f$: \f$\ell_i\f$, the log-density (or log-mass) of each unit, not multiplied by its weight; in a recursion,
  /// given the past of the series. With a response through a node it is the log-density of the transformed response plus
  /// the contribution value of the model (row_model_spec::contribution_value), the log Jacobian of the transformation.
  /// NaN at a unit without a response (row_recursion::no_response), as its entries of component_log_density.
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
  /// without units and for one whose responses have probability 0 in every class.
  std::vector<double> class_probability;
  /// \f$n \times M\f$, in a recursion: what each filtered level adds to its linear predictor at the unit, given the past
  /// of the series. In a hidden Markov chain of \f$K\f$ states the \f$M = K - 1\f$ levels are the logarithms of the
  /// predicted probabilities of the states over that of the last one.
  std::vector<double> recursion_level;
  /// \f$n \times K\f$, for a finite_mixture_distrib: the weight \f$\pi_{ik}\f$ of each component. In a hidden Markov
  /// chain, the probability of each state given the responses of the series before the unit.
  std::vector<double> component_weight;
  /// \f$n \times K\f$, for a finite_mixture_distrib without a latent class per group: the probability of each component
  /// given the unit's response, \f$\pi_{ik} e^{\ell_{ik}} / \sum_j \pi_{ij} e^{\ell_{ij}}\f$. In a hidden Markov chain, the
  /// probability of each state given the responses of the series up to the unit. NaN, not 0, for a unit whose log-density
  /// is \f$-\infty\f$ in every component: the condition has probability 0. At a unit without a response of a hidden
  /// Markov chain, component_weight.
  std::vector<double> component_probability;
  /// \f$n \times K\f$, in a hidden Markov chain: the probability of each state given all the responses of the series. NaN
  /// in the whole of a series that has a unit whose log-density is \f$-\infty\f$ in every component. Like every number
  /// here it takes the coordinates as known: at estimates, it does not contain their uncertainty.
  std::vector<double> state_probability;
};

namespace detail_unit_values {

using mem = row_model_view::mem;
using xview = Kokkos::View<const double*, mem>;
using table = row_model_view::d2view;

// the results on the device, by sorted unit (and by group)
struct device_tables {
  table parameters, component;
  table level, weight, posterior;  // of the recursion, of a mixture
  table transition;                // n x K^2, a chain: the matrix that takes the unit's state to the next one, by rows
  row_model_view::dview log_density, response;
};

// Runs body(b, ws) for every block b of M; ws holds `doubles` numbers of the thread, in a slot of the scratch buffer.
template <class Body>
void for_each_block(const char* name, const row_model_view& M, int doubles, const Body& body,
                    const char* who = "row_model_unit_law_values") {
  if (M.n_blocks == 0) return;
  using team_policy = Kokkos::TeamPolicy<row_model_view::exec>;
  using member = typename team_policy::member_type;
  const std::size_t bytes = sizeof(double) * static_cast<std::size_t>(std::max(doubles, 1));
  detail_scratch::check_scratch(who, "pass of the values of the units", bytes, M.n_blocks,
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
  Kokkos::parallel_for(name, pol, LAPLACE_KERNEL_LAMBDA(const member& t) {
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

// p_k = e^{A_k} / sum_j e^{A_j}, NaN when every A_k is -infinity; returns the log of the sum
LAPLACE_HD double posterior_probabilities(int K, const double* A, double* p) {
  int c;
  const double F = math::log_sum_exp_value(K, A, c, p);
  if (F == -Kokkos::Experimental::infinity_v<double>)
    for (int k = 0; k < K; ++k) p[k] = Kokkos::Experimental::quiet_NaN_v<double>;
  return F;
}

// The transition matrix G (K x K, by rows) that the step of a hidden Markov chain uses at sorted unit i, with values v
// and local coordinates xl (regime2_prepare(), regimek_prepare(); a coefficient of regime is step_coefficient()).
LAPLACE_HD void transition_matrix(const detail_recursion::recursion_view& rv, int K, int i, const double* v,
                                  const double* xl, double* G) {
  if (rv.step == 3) {
    const double g0 = v[rv.step_value[0]], g1 = v[rv.step_value[1]];
    G[0] = 1.0 / (1.0 + Kokkos::exp(-g0)), G[1] = 1.0 / (1.0 + Kokkos::exp(g0));
    G[2] = 1.0 / (1.0 + Kokkos::exp(g1)), G[3] = 1.0 / (1.0 + Kokkos::exp(-g1));
    return;
  }
  for (int j = 0, e = 0; j < K; ++j) {
    double a[math::log_sum_exp_max_terms];
    for (int k = 0; k < K; ++k) {
      a[k] = 0.0;
      if (k == j) continue;
      for (int c = 0; c < detail_recursion::coefficient_row_size(rv, e); ++c) {
        const auto r = detail_recursion::coefficient_row(rv, i, e, c);
        a[k] -= r.value * xl[r.slot];
      }
      ++e;
    }
    detail_regime::regimek_softmax(a, K, G + j * K);
  }
}

// The weights and the probabilities of the components of sorted unit i, whose log-densities are in o.component
template <class D>
LAPLACE_HD void component_probabilities(const detail_recursion::recursion_view& rv, const D& d, int i, const double* v,
                                        const double* xl, const device_tables& o) {
  if constexpr (detail_latent::latent_mixture_distrib<D>) {
    constexpr int K = D::n_components;
    double A[K], p[K];
    d.log_weights(A);
    for (int k = 0; k < K; ++k) o.weight(i, k) = Kokkos::exp(A[k]), A[k] += o.component(i, k);
    (void)posterior_probabilities(K, A, p);
    for (int k = 0; k < K; ++k) o.posterior(i, k) = p[k];
    if (rv.n_series > 0 && (rv.step == 3 || rv.step == 4)) transition_matrix(rv, K, i, v, xl, &o.transition(i, 0));
  } else {
    (void)rv, (void)d, (void)i, (void)v, (void)xl, (void)o;
  }
}

template <class D>
void evaluate_units(const row_model& m, const D& instance, const xview& x, const device_tables& o) {
  static_assert(D::n_params <= row_param_capacity, "the distrib has more parameters than row_param_capacity");
  const row_model_view M = m.view;
  const detail_recursion::recursion_view rv = m.rec;
  for_each_block(
      "laplace::engine::unit_law_values", M, M.n_local(), LAPLACE_KERNEL_LAMBDA(const int b, double* xl) {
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
          const bool silent = detail_recursion::is_silent_unit(rv, i);
          const double nan = Kokkos::Experimental::quiet_NaN_v<double>;
          double* const component = o.component.data() + static_cast<std::size_t>(i) * o.component.extent(1);
          const int K = static_cast<int>(o.component.extent(1));
          if (M.has_response) o.response(i) = silent ? nan : y;
          o.log_density(i) = silent ? nan : detail_rows::log_density(d, y) + c;
          if (!silent) component_log_densities(d, y, c, component);
          for (int k = 0; k < K && silent; ++k) component[k] = 0.0;  // the probabilities are then the weights
          component_probabilities(rv, d, i, v, xl, o);
          for (int k = 0; k < K && silent; ++k) component[k] = nan;
          if (rv.n_series > 0)
            for (int k = 0; k < rv.n_levels; ++k) o.level(i, k) = rv.store(i, rv.level_offset[k]);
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
      LAPLACE_KERNEL_LAMBDA(const int b, double* xl) {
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
      LAPLACE_KERNEL_LAMBDA(const int g) {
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
        F(g) = posterior_probabilities(K, A, p);
        for (int k = 0; k < K; ++k) prob(g, k) = p[k];
      });
}

// The probabilities of the states of a hidden Markov chain given the whole of each series, backward from its last unit,
// where they are the filtered ones p. With G the transition matrix of unit t,
//   gamma_t(j) = sum_k gamma_{t+1}(k) p_t(j) G_jk / sum_i p_t(i) G_ik.
// The sum below the line has the products above it, so the gamma_t(j) add up to one within rounding. A state k that the
// chain cannot reach has gamma_{t+1}(k) = 0 and is left out. A series with a NaN in p is NaN throughout.
inline void smooth_states(const row_model& m, int K, const device_tables& o, const table& gamma) {
  const detail_recursion::recursion_view rv = m.rec;
  Kokkos::parallel_for(
      "laplace::engine::smoothed_states", Kokkos::RangePolicy<row_model_view::exec>(0, rv.n_series),
      LAPLACE_KERNEL_LAMBDA(const int s) {
        const int first = rv.series_begin(s), end = rv.series_begin(s + 1);
        double next[4];
        bool defined = true;
        for (int q = first; q < end; ++q) defined = defined && o.posterior(rv.units(q), 0) == o.posterior(rv.units(q), 0);
        for (int q = end - 1; q >= first; --q) {
          const int i = rv.units(q);
          double g[4] = {0.0, 0.0, 0.0, 0.0};
          for (int j = 0; j < K && (q == end - 1 || !defined); ++j)
            g[j] = defined ? o.posterior(i, j) : Kokkos::Experimental::quiet_NaN_v<double>;
          for (int k = 0; k < K && q < end - 1 && defined; ++k) {
            if (next[k] == 0.0) continue;
            double total = 0.0;
            for (int j = 0; j < K; ++j) total += o.posterior(i, j) * o.transition(i, j * K + k);
            for (int j = 0; j < K; ++j) g[j] += next[k] * (o.posterior(i, j) * o.transition(i, j * K + k) / total);
          }
          for (int j = 0; j < K; ++j) gamma(i, j) = next[j] = g[j];
        }
      });
}

// The path pass stops a series at the first unit whose scaled score does not exist; the units after it keep a NaN.
inline void clear_states(const row_model& m) {
  const auto store = m.rec.store;
  const int S = m.rec.n_states;
  Kokkos::parallel_for(
      "laplace::engine::clear_states", Kokkos::RangePolicy<row_model_view::exec>(0, m.view.n),
      LAPLACE_KERNEL_LAMBDA(const int i) {
        for (int j = 0; j < S; ++j) store(i, j) = Kokkos::Experimental::quiet_NaN_v<double>;
      });
}

template <class View>
std::vector<double> host_rows(const View& v) {  // the rows of a view one after the other
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
  return std::vector<double>(h.data(), h.data() + h.size());
}

// a table by sorted unit, in the order of the data, without the units added before the series
template <class View>
std::vector<double> in_data_order(const row_model& m, const View& v) {
  const std::vector<double> h = host_rows(v);
  const std::size_t n = m.order.size(), c = n == 0 ? 0 : h.size() / n;
  std::vector<double> out(h.size());
  for (std::size_t p = 0; p < n; ++p)
    std::copy_n(h.begin() + static_cast<std::ptrdiff_t>(p * c), c,
                out.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(m.order[p]) * c));
  out.resize(static_cast<std::size_t>(m.n_data_units()) * c);
  return out;
}

[[noreturn]] inline void refuse_uncompiled_recursion(const char* who) {
  throw std::invalid_argument(std::string(who) + ": the model has a recursion, whose kernels are compiled only for "
                              "a recursive_distrib_list: name the distribs in a recursive_distrib_list, or the mixtures "
                              "of a hidden Markov chain in a hidden_chain_distrib_list");
}

// RecursionLaw: detail_recursion::law_in_passes of the list and D
template <class D, class RecursionLaw>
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
    if constexpr (!std::is_void_v<RecursionLaw>) {
      clear_states(m);
      // leaves the states in the recursion's store
      (void)detail_recursion::recursive_path<RecursionLaw>(m, RecursionLaw{instance}, x);
    } else {
      refuse_uncompiled_recursion(who);
    }
  }
  const int n = m.view.n;
  device_tables o;
  o.parameters = table("unit_parameters", n, m.view.P);
  o.log_density = row_model_view::dview("unit_log_density", n);
  o.component = table("unit_component", n, K);
  o.weight = table("unit_component_weight", n, K);
  o.posterior = table("unit_component_probability", n, K);
  const bool chain = K > 0 && m.rec.n_series > 0 && (m.rec.step == 3 || m.rec.step == 4);
  if (chain) o.transition = table("unit_transition", n, K * K);
  if (m.rec.n_series > 0) o.level = table("unit_level", n, m.rec.n_levels);
  if (m.view.has_response) o.response = row_model_view::dview("unit_response", n);
  evaluate_units(m, instance, x, o);

  unit_law_values r;
  r.n_units = m.n_data_units(), r.n_params = m.view.P, r.n_components = K;
  r.parameters = in_data_order(m, o.parameters);
  r.log_density = in_data_order(m, o.log_density);
  r.weight = m.view.has_weight ? in_data_order(m, m.view.weight) : std::vector<double>(static_cast<std::size_t>(r.n_units), 1.0);
  r.component_log_density = in_data_order(m, o.component);
  if (m.view.has_response) r.transformed_response = in_data_order(m, o.response);
  if (m.rec.n_series > 0) r.n_levels = m.rec.n_levels, r.recursion_level = in_data_order(m, o.level);
  r.component_weight = in_data_order(m, o.weight);
  if (m.latent.n_classes == 0) r.component_probability = in_data_order(m, o.posterior);
  if (chain) {
    const table gamma("unit_state_probability", n, K);
    smooth_states(m, K, o, gamma);
    r.state_probability = in_data_order(m, gamma);
  }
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

// A draw of the law of one unit. A mixture draws its component, then a value of that component.
template <class D, class Gen>
LAPLACE_HD double draw_of_law(const D& d, Gen& gen) {
  constexpr int K = mixture_components<D>();
  if constexpr (K > 0) {
    double lpi[K];
    d.log_weights(lpi);
    double u = distrib::open_unit_uniform(gen);
    int k = 0;
    for (; k + 1 < K; ++k) {
      const double p = math::exp(lpi[k]);
      if (u < p) break;
      u -= p;
    }
    return distrib::distrib_rng(d.component[k], gen);
  } else {
    return distrib::distrib_rng(d, gen);
  }
}

// What the path passes of a recursion call to replace the response of a unit by a draw. The place of the unit in the data
// gives its uniform numbers, so that they depend neither on the order of the series nor on the threads. D: the law without
// the type of a hidden chain.
template <class D>
struct response_draws {
  static constexpr bool active = true;
  row_model_view::d2view record;
  row_model_view::iview place;  // of each sorted unit in the data
  int n_params;
  std::uint64_t seed, first;
  template <class L>
  LAPLACE_HD void operator()(const L& law, const double* theta, int i) const {
    double y = math::detail::quiet_nan();
    bool finite = true;
    for (int j = 0; j < n_params; ++j) finite = finite && Kokkos::isfinite(theta[j]);
    if (finite) {  // a search on a law without parameters would not end
      distrib::counter_uniform_source source{seed, first + static_cast<std::uint64_t>(place(i))};
      y = draw_of_law(static_cast<const D&>(law), source);
    }
    record(i, 0) = y;
  }
};

template <class D, class RecursionLaw>
std::vector<double> draw_series(const row_model& m, const xview& x, std::uint64_t seed, std::uint64_t first) {
  const char* const who = "row_model_simulated_responses";
  detail_rows::check_distrib<D>(m);
  detail_rows::check_response_compiled<D>(m, true, who);
  const D instance = detail_rows::model_instance<D>(m);
  if (m.rec.n_series == 0)
    throw std::invalid_argument(std::string(who) +
                                ": the model has neither a recursion nor a hidden chain, whose responses are drawn one "
                                "after the other; draw those of the other models from the laws of their units");
  if constexpr (std::is_void_v<RecursionLaw>) {
    refuse_uncompiled_recursion(who);
  } else {
    const auto record = m.view.unit_record;
    Kokkos::parallel_for(
        "laplace::engine::clear_responses", Kokkos::RangePolicy<row_model_view::exec>(0, m.view.n),
        LAPLACE_KERNEL_LAMBDA(const int i) { record(i, 0) = math::detail::quiet_nan(); });
    Kokkos::View<int*, Kokkos::HostSpace> place_h("laplace::engine::response_place", m.order.size());
    for (std::size_t p = 0; p < m.order.size(); ++p) place_h(p) = m.order[p];
    const row_model_view::iview place = Kokkos::create_mirror_view_and_copy(mem(), place_h);
    (void)detail_recursion::recursive_path<RecursionLaw>(
        m, RecursionLaw{instance}, x, response_draws<D>{record, place, m.view.P, seed, first});
    const std::vector<double> rows = in_data_order(m, m.view.unit_record);
    const int n = m.n_data_units(), stride = m.view.unit_record_size;
    std::vector<double> y(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) y[static_cast<std::size_t>(i)] = rows[static_cast<std::size_t>(i) * stride];
    return y;
  }
}

// at the natural coordinates x, after the coordinate charts
template <class List>
unit_law_values unit_law_values_x(const row_model& m, const xview& x) {
  unit_law_values r;
  bool found = false;
  [&]<class... Ds>(distrib_list<Ds...>) {
    int k = 0;
    ((k++ == m.distrib ? (r = evaluate_law<Ds, detail_recursion::law_in_passes<List, Ds>>(m, x), found = true) : false),
     ...);
  }(List{});
  if (!found) throw std::invalid_argument("row_model_unit_law_values: the distrib index is outside the list");
  return r;
}

// at the natural coordinates x, after the coordinate charts
template <class List>
std::vector<double> simulated_responses_x(const row_model& m, const xview& x, std::uint64_t seed, std::uint64_t first) {
  std::vector<double> y;
  bool found = false;
  [&]<class... Ds>(distrib_list<Ds...>) {
    int k = 0;
    ((k++ == m.distrib
          ? (y = draw_series<Ds, detail_recursion::law_in_passes<List, Ds>>(m, x, seed, first), found = true)
          : false),
     ...);
  }(List{});
  if (!found) throw std::invalid_argument("row_model_simulated_responses: the distrib index is outside the list");
  return y;
}

// applies the coordinate charts and copies the natural coordinates to the device
inline Kokkos::View<double*, mem> natural_coordinates(const row_model& m, const std::vector<double>& x) {
  const std::vector<double> natural = row_model_chart_values(m, x);  // refuses an x of another length
  Kokkos::View<double*, mem> xd("laplace::engine::unit_law_values_x", natural.size());
  const auto h = Kokkos::create_mirror_view(xd);
  for (std::size_t j = 0; j < natural.size(); ++j) h(j) = natural[j];
  Kokkos::deep_copy(xd, h);
  return xd;
}

}  // namespace detail_unit_values

/**
 * \ingroup engine_unit_values
 * \brief The parameters of the law of every unit of model `m` and the unit's log-density, at the coordinates `x`.
 *
 * The values are those of the value pass of assemble_row_model(): minus the sum of `weight` times `log_density` is its
 * value (a unit without a response, whose log-density is NaN here, adds 0), except with a latent class per group, where the units of a group are dependent, `log_density` is the marginal
 * one of each unit and minus the sum of `group_log_density` is the value.
 *
 * Serves every model of build_row_model(). A smooth of a value, a response through a node and a latent class need no
 * list of their kind; a recursion needs a recursive_distrib_list, a hidden chain that or a
 * hidden_chain_distrib_list. On law_table the law must compile everything that the
 * model needs, as for the other passes. In a series whose scaled score does not exist at a unit, where the value pass
 * gives \f$+\infty\f$, the units after that one are NaN. A recursive model keeps its states in `m`, so two calls on it
 * must not run at the same time.
 *
 * Throws `std::invalid_argument` if `x` does not have `m.n_coordinates()` numbers, if `m.distrib` is outside `List`, if
 * the model does not fit its law, or if it has a recursion and `List` compiles none (distrib_list_compiles_recursion_v);
 * law_capability_error on law_table when the law does not compile what the model needs. Runs on the host.
 * \tparam List A distrib list type that `m.distrib` indexes, or law_table (law_operations.hpp).
 * \param m Built model from build_row_model().
 * \param x Coordinates; on a model with coordinate charts, the free ones, as in assemble_row_model().
 * \return The values, in the order of the data.
 * \see unit_law_values, assemble_row_model(), recursion_path(), \ref engine_unit_values
 */
template <class List>
unit_law_values row_model_unit_law_values(const row_model& m, const std::vector<double>& x) {
  return detail_unit_values::unit_law_values_x<List>(m, detail_unit_values::natural_coordinates(m, x));
}

/**
 * \ingroup engine_unit_values
 * \brief Draws of the responses of a model `m` with a recursion or a hidden chain, at the coordinates `x`.
 *
 * Draws the responses row after row in each series: the law of a row is that of the filter given the responses drawn
 * before it, so the draws have the joint law of the model; no state of a chain is drawn. The response of unit \f$i\f$
 * of the data uses the uniform numbers of the counter `first + i` of `seed`. A unit marked in
 * `row_recursion::no_response` has no draw and is NaN. Where the score or the state of a row does not exist the later
 * responses of the series are NaN.
 *
 * The responses in `m` are replaced by the draws (copies of a row_model share them): give a model built for this.
 *
 * Throws `std::invalid_argument` if the model has neither a recursion nor a hidden chain, and what
 * row_model_unit_law_values() throws; law_capability_error on law_table when the law does not compile what the model
 * needs. Runs on the host.
 * \tparam List A distrib list type that `m.distrib` indexes, or law_table (law_operations.hpp).
 * \param m Built model from build_row_model(), whose responses are overwritten.
 * \param x Coordinates; on a model with coordinate charts, the free ones, as in assemble_row_model().
 * \param seed Seed of the counter uniform source.
 * \param first Counter offset of unit 0 of the data.
 * \return The drawn responses, in the order of the data.
 * \see row_model_unit_law_values(), recursion_path(), \ref engine_unit_values
 */
template <class List>
std::vector<double> row_model_simulated_responses(const row_model& m, const std::vector<double>& x,
                                                  std::uint64_t seed, std::uint64_t first) {
  return detail_unit_values::simulated_responses_x<List>(m, detail_unit_values::natural_coordinates(m, x), seed, first);
}

}  // namespace laplace::engine
