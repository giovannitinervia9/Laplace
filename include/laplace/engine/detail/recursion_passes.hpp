#pragma once

// The passes of a recursive model (row_reduction_kind::recursion): the value, gradient and information of
// F(x) = -sum_t l_t over the leaves q_t = (eta_lin_t, z_t) of each unit, E + 1 of them, with E the linear
// predictors. Every node value and the distrib read eta = eta_lin + e_G z, so a value's derivative in the leaf a
// is its derivative in the predictor c(a) = a (a < E) or G (a = E, the state). The step Phi(z, u, kappa, xi)
// declares its partials (gas_step_type); the scaled score u = K^{-d} dl/deta_G (recursion_score.hpp), or for
// regime2 the log-ratio of the two densities, and the two step values are composed by the chain rule:
//   grad_q Phi   = sum_j Phi_j grad_q w_j,
//   hess_q Phi   = sum_j Phi_j hess_q w_j + sum_jk Phi_jk grad_q w_j grad_q w_k'.
// A (one thread per series, in order): z_1 = 0, z_{t+1} = Phi; B (one thread per unit): p_t = grad_q Phi_t and
// l_z,t; C (one thread per series): Z_{t+1} = sum_{a<E} p_a X_a + p_E Z_t forward, lambda_t = -l_z,t +
// p_E lambda_{t+1} backward; D (one thread per block, as the row kernels): g_t = -grad_q l_t and
// M_t = -hess_q l_t + lambda_{t+1} hess_q Phi_t (observed) or C' J' I J C (expected given the past), then
// gl += K_t' g_t, Hl += K_t' M_t K_t with K_t = (X_t; Z_t). Passes A and B keep the unit's slot values on the
// thread's stack or in a scratch slot (the stack or the scratch route, as the row kernels); C writes Z_{t+1}
// straight into the store; D takes the stack route or the scratch route as the row kernels do.
// When a grouping varies within a series (recursion_view::crossed), Z_t depends on every coordinate that an earlier
// unit of its series reads: D then runs one thread per series over the series' slot set S_s, carrying Z_t itself
// (C keeps only its backward sweep), and writes the clique of S_s through pair_position.
// The start and the level enter only z_1, Z_1 and the +1 of the level's slot in each Z update.

#include <laplace/core/config.hpp>
#include <laplace/engine/detail/recursion_regime_terms.hpp>
#include <laplace/engine/recursion_score.hpp>
#include <laplace/engine/recursion_step.hpp>
#include <laplace/engine/row_kernels.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace laplace::engine::detail_recursion {

using exec = row_model_view::exec;
using xview = Kokkos::View<const double*, row_model_view::mem>;

template <int E, int K>
using leaf_value = predictor_value<E, detail_rows::value_order<K>>;

// the predictor that leaf a reads: itself, or the state's predictor G for the state leaf (a = E)
LAPLACE_HD int leaf_predictor(int a, int E, int G) { return a < E ? a : G; }

// eta of sorted unit i with the state z added to predictor G, the walk of the nodes to order K, theta, and the
// local slots' values xl of the unit's block
template <int E, int P, int K>
LAPLACE_HD void unit_forward(const row_model_view& M, const recursion_view& rv, const xview& x, int i, double z,
                             double* xl, leaf_value<E, K>* val, double* th) {
  const int b = rv.block_of(i);
  const int L = M.n_local();
  for (int s = 0; s < L; ++s) xl[s] = x(M.global_index(s, b));
  double eta[E];
  for (int r = 0; r < E; ++r) eta[r] = M.has_offset ? M.offset(i, r) : 0.0;
  for (int e = 0; e < M.width; ++e) {
    const int s = M.design_slot(i, e);
    if (s >= 0) eta[M.entry_predictor(e)] += M.design_value(i, e) * xl[s];
  }
  eta[rv.state_predictor] += z;
  for (int r = 0; r < E; ++r) val[r] = linear_predictor_value<E, detail_rows::value_order<K>>(r, eta[r]);
  detail_rows::walk_nodes<E, K, false>(M, i, val, xl);
  for (int j = 0; j < P; ++j) th[j] = val[M.param_value[j]].v;
}

// the log-density of sorted unit i and its derivatives in eta to order T (in out.d1 .. out.dT, T <= K): all 0 at a unit
// that gives no information (is_silent_unit()), whose y is not read
template <int E, int P, int K, int T = K, class D>
LAPLACE_HD double unit_eta_tensors(const row_model_view& M, const recursion_view& rv, int i, const D& d, double y,
                                   const leaf_value<E, K>* val, leaf_value<E, K>& out) {
  if (is_silent_unit(rv, i)) {
    clear_unit_value(out);
    return 0.0;
  }
  const leaf_value<E, K>* pin[P];
  for (int j = 0; j < P; ++j) pin[j] = &val[M.param_value[j]];
  const double f = detail_rows::log_density(d, y);
  const auto l1 = detail_rows::log_density_d1(d, y);
  chain_rule_d1<E, P>(pin, l1.v, out);
  if constexpr (T >= 2) {
    const auto l2 = detail_rows::log_density_d2(d, y);
    chain_rule_d2<E, P>(pin, l1.v, l2.v, out);
    if constexpr (T >= 3) {
      const auto l3 = detail_rows::log_density_d3(d, y);
      chain_rule_d3<E, P>(pin, l1.v, l2.v, l3.v, out);
      if constexpr (T >= 4) {
        const auto l4 = detail_rows::log_density_d4(d, y);
        chain_rule_d4<E, P>(pin, l1.v, l2.v, l3.v, l4.v, out);
        if constexpr (T >= 5) {
          const auto l5 = detail_rows::log_density_d5(d, y);
          chain_rule_d5<E, P>(pin, l1.v, l2.v, l3.v, l4.v, l5.v, out);
        }
      }
    }
  }
  return f;
}

LAPLACE_HD int sorted_pair(int a, int b, int n) { return a <= b ? packed_pair(a, b, n) : packed_pair(b, a, n); }

// The step's inputs w = (z, u, kappa, xi) and their gradients in the E + 1 leaves (dw[j][a]); with Hess, their
// Hessians packed on sorted leaf pairs (hw[j][.]). u, du (E) and hu (E(E + 1)/2 packed, with Hess) are the scaled
// score (or, for regime2, the log-ratio of the two densities) and its derivatives in the E predictors
// (recursion_score.hpp, recursion_regime_terms.hpp); val holds the walk's values.
template <int E, int K, bool Hess>
LAPLACE_HD void step_inputs(const recursion_view& rv, double z, double u, const double* du, const double* hu,
                            const leaf_value<E, K>* val, double* w, double (*dw)[E + 1],
                            double (*hw)[(E + 1) * (E + 2) / 2]) {
  constexpr int NQ = E + 1;
  const int G = rv.state_predictor;
  const leaf_value<E, K>& kv = val[rv.step_value[0]];
  const leaf_value<E, K>& xv = val[rv.step_value[1]];
  w[0] = z, w[1] = u, w[2] = kv.v, w[3] = xv.v;
  for (int a = 0; a < NQ; ++a) {
    const int ca = leaf_predictor(a, E, G);
    dw[0][a] = a == E ? 1.0 : 0.0;
    dw[1][a] = du[ca];
    dw[2][a] = kv.d1[ca];
    dw[3][a] = xv.d1[ca];
  }
  if constexpr (Hess) {
    for (int a = 0; a < NQ; ++a)
      for (int b = a; b < NQ; ++b) {
        const int ca = leaf_predictor(a, E, G), cb = leaf_predictor(b, E, G), q = packed_pair(a, b, NQ);
        hw[0][q] = 0.0;
        hw[1][q] = hu[sorted_pair(ca, cb, E)];
        hw[2][q] = kv.d2[sorted_pair(ca, cb, E)];
        hw[3][q] = xv.d2[sorted_pair(ca, cb, E)];
      }
  } else {
    (void)hu;
  }
}

// The coordinate of local slot l in block b
LAPLACE_HD double slot_coordinate(const row_model_view& M, const xview& x, int l, int b) {
  return x(M.global_index(l, b));
}

// Coefficient e of the vector-state step at sorted position i of block b: its slot's coordinate plus its
// explanatory-variable terms
LAPLACE_HD double step_coefficient(const row_model_view& M, const recursion_view& rv, const xview& x, int i, int e,
                                   int b) {
  double v = slot_coordinate(M, x, rv.term_slot[e], b);
  for (int c = 1; c < coefficient_row_size(rv, e); ++c) {
    const coefficient_row_entry r = coefficient_row(rv, i, e, c);
    v += r.value * slot_coordinate(M, x, r.slot, b);
  }
  return v;
}

// Runs body(k, xl) for k in [0, n), where xl holds L = M.n_local() doubles for the thread: on its stack (the stack
// route, L <= row_stack_local_capacity and the scratch route not forced) or in a slot of the model's scratch buffer
// (the scratch route)
template <class Body>
void recursion_for_with_xl(const row_model_view& M, const char* name, int n, const Body& body) {
  if (n == 0) return;
  if (M.n_local() <= row_stack_local_capacity && !detail_scratch::force_scratch_route) {
    Kokkos::parallel_for(name, Kokkos::RangePolicy<exec>(0, n), LAPLACE_KERNEL_LAMBDA(const int k) {
      double xl[row_stack_local_capacity];
      body(k, xl);
    });
  } else {
    using team_policy = Kokkos::TeamPolicy<exec>;
    using member = typename team_policy::member_type;
    const std::size_t bytes = sizeof(double) * static_cast<std::size_t>(M.n_local());
    const int ts = row_scratch_team_size(bytes);
    if (ts == 0)
      throw std::invalid_argument("assemble_row_model: a thread's scratch buffer exceeds a team's level-1 scratch");
    team_policy pol((n + ts - 1) / ts, ts);
    const detail_scratch::scratch_token token;
    const int slots = detail_scratch::scratch_slots(n, token);
    detail_scratch::reserve_scratch(M, bytes, slots);
    const row_model_view::dview buf = M.scratch_buffer;
    const std::size_t stride = detail_scratch::slot_doubles(bytes);
    const bool by_token = slots < n;
    Kokkos::parallel_for(name, pol, LAPLACE_KERNEL_LAMBDA(const member& t) {
      const int k = t.league_rank() * t.team_size() + t.team_rank();
      if (k >= n) return;
      const int slot = by_token ? token.acquire() : k;
      double* const xl = buf.data() + static_cast<std::size_t>(slot) * stride;
      body(k, xl);
      if (by_token) token.release(slot);
    });
  }
}

// The same, with body(k, xl, fs) accumulating into the reduction fs; returns the reduced sum
template <class Body>
double recursion_reduce_with_xl(const row_model_view& M, const char* name, int n, const Body& body) {
  if (n == 0) return 0.0;
  double F = 0.0;
  if (M.n_local() <= row_stack_local_capacity && !detail_scratch::force_scratch_route) {
    Kokkos::parallel_reduce(
        name, Kokkos::RangePolicy<exec>(0, n),
        LAPLACE_KERNEL_LAMBDA(const int k, double& fs) {
          double xl[row_stack_local_capacity];
          body(k, xl, fs);
        },
        F);
  } else {
    const std::size_t bytes = sizeof(double) * static_cast<std::size_t>(M.n_local());
    const int ts = row_scratch_team_size(bytes);
    if (ts == 0)
      throw std::invalid_argument("assemble_row_model: a thread's scratch buffer exceeds a team's level-1 scratch");
    const detail_scratch::scratch_token token;
    const int slots = detail_scratch::scratch_slots(n, token);
    detail_scratch::reserve_scratch(M, bytes, slots);
    const row_model_view::dview buf = M.scratch_buffer;
    const std::size_t stride = detail_scratch::slot_doubles(bytes);
    const bool by_token = slots < n;
    Kokkos::parallel_reduce(
        name, Kokkos::RangePolicy<exec>(0, n),
        LAPLACE_KERNEL_LAMBDA(const int k, double& fs) {
          const int slot = by_token ? token.acquire() : k;
          double* const xl = buf.data() + static_cast<std::size_t>(slot) * stride;
          body(k, xl, fs);
          if (by_token) token.release(slot);
        },
        F);
  }
  return F;
}

// Runs body(item, ws) for item in [0, n_items): on the stack route ws is an array of StackDoubles doubles on the
// thread's stack; on the scratch route a slot of `doubles` doubles of M.scratch_buffer (one thread per item, teams
// of row_scratch_team_size(sizeof(double) * doubles), a scratch_token when the items outnumber the slots). The stack
// route is taken when `fits_stack` (the widths within the stack capacities) and detail_scratch::force_scratch_route
// is false, and on CUDA when the kernel's frame fits row_model_spec::device_stack_memory_share of the device. Returns
// the route taken. Throws std::runtime_error when the device refuses to launch the kernel.
template <int StackDoubles, class Body>
row_accumulator_route recursion_outer_launch(const char* name, const row_model_view& M, int n_items,
                                             std::size_t doubles, bool fits_stack, int n_coordinates, const Body& body,
                                             const char* who = "assemble_outer_row_model") {
  bool stack = fits_stack && !detail_scratch::force_scratch_route;
  auto kernel = LAPLACE_KERNEL_LAMBDA(const int item) {
    double ws[StackDoubles];
    body(item, ws);
  };
#if defined(KOKKOS_ENABLE_CUDA)
  if constexpr (std::is_same_v<exec, Kokkos::Cuda>) {
    if (stack) {
      const std::size_t own = detail_scratch::cuda_range_kernel_local_bytes<std::decay_t<decltype(kernel)>>();
      const std::size_t need = detail_scratch::power_of_two_above(
          std::max(own, sizeof(double) * static_cast<std::size_t>(StackDoubles)));
      stack = own > 0 && detail_scratch::device_stack_fits(need, M.device_stack_memory_share);
      if (stack) detail_device_stack::raise_device_stack(need);
    }
  }
#endif
  if (stack) {
    detail_device_stack::clear_device_launch_error();
    Kokkos::parallel_for(name, Kokkos::RangePolicy<exec>(0, n_items), kernel);
    detail_device_stack::check_device_launch(name);
    return row_accumulator_route::stack;
  }
  using team_policy = Kokkos::TeamPolicy<exec>;
  using member = typename team_policy::member_type;
  const std::size_t bytes = sizeof(double) * doubles;
  const int ts = row_scratch_team_size(bytes);
  if (ts == 0)
    throw std::invalid_argument(std::string(who) + ": a thread's scratch buffer exceeds a team's level-1 scratch");
  detail_scratch::check_scratch(who, std::string("pass ") + name, bytes, n_items, n_coordinates,
                                M.scratch_memory_limit);
  const detail_scratch::scratch_token token;
  const int slots = detail_scratch::scratch_slots(n_items, token);
  detail_scratch::reserve_scratch(M, bytes, slots);
  const row_model_view::dview buf = M.scratch_buffer;
  const std::size_t stride = detail_scratch::slot_doubles(bytes);
  const bool by_token = slots < n_items;
  team_policy pol((n_items + ts - 1) / ts, ts);
  detail_device_stack::clear_device_launch_error();
  Kokkos::parallel_for(
      std::string(name) + "_scratch", pol, LAPLACE_KERNEL_LAMBDA(const member& t) {
        const int item = t.league_rank() * t.team_size() + t.team_rank();
        if (item >= n_items) return;
        const int slot = by_token ? token.acquire() : item;
        body(item, buf.data() + static_cast<std::size_t>(slot) * stride);
        if (by_token) token.release(slot);
      });
  detail_device_stack::check_device_launch(name);
  return row_accumulator_route::scratch;
}

// What the path passes do with the law of a row before they read its response: nothing in a fit. With `active` true they
// call draw(d, theta, i) at the sorted unit i, except where it has no response; the call writes M.unit_record(i, 0).
struct no_draws {
  static constexpr bool active = false;
  template <class D>
  LAPLACE_HD void operator()(const D&, const double*, int) const {}
};

// Pass A: the path z_t of every series, stored at the store's column 0; returns F = -sum_t l_t
template <class D, int E, class Draw = no_draws>
double path_pass(const row_model_view& M, const recursion_view& rv, const D& instance, const xview& x,
                 const Draw& draw = {}) {
  constexpr int P = D::n_params;
  return recursion_reduce_with_xl(
      M, "laplace::engine::recursion_path", rv.n_series, LAPLACE_KERNEL_LAMBDA(const int s, double* xl, double& fs) {
        (void)draw;  // captured here: nvcc refuses a first capture inside `if constexpr`
        double th[P], sw[scaled_score_ws_doubles(E, P)];
        leaf_value<E, 1> val[E + row_node_capacity];
        leaf_value<E, 1> out;
        // z_1: 0 (stationary), the start slots' coordinates in the first unit's block (free), or data (given)
        double z = 0.0;
        if (rv.start == 1 && rv.series_begin(s) < rv.series_begin(s + 1))
          for_each_start_slot(rv, s, 0, rv.start_slot, [&](int l, double a) {
            z += a * slot_coordinate(M, x, l, rv.block_of(rv.units(rv.series_begin(s))));
          });
        else if (rv.start == 2)
          z = rv.start_given(s);
        for (int k = rv.series_begin(s); k < rv.series_begin(s + 1); ++k) {
          const int i = rv.units(k);
          rv.store(i, 0) = z;
          unit_forward<E, P, 1>(M, rv, x, i, z, xl, val, th);
          const double* rec = &M.unit_record(i, 0);
          const D d = distrib::distrib_at_unit(instance, th, rec + 1);
          if constexpr (Draw::active) {
            if (!is_silent_unit(rv, i)) draw(d, th, i);
          }
          const leaf_value<E, 1>* pin[P];
          for (int j = 0; j < P; ++j) pin[j] = &val[M.param_value[j]];
          double u = 0.0;
          bool ok = true;
          if (chain_only_v<D> || rv.step == 3) {
            if constexpr (regime_mixture_states<D>() == 2) {
              fs -= regime2_log_ratio<E, P, 0>(rv, i, d, rec[0], z, pin, u, nullptr, nullptr, nullptr, nullptr);
            }
          } else if constexpr (!chain_only_v<D>) {
            fs -= unit_eta_tensors<E, P, 1>(M, rv, i, d, rec[0], val, out);
            ok = scaled_score<E, P, 0>(rv.score_power, rv.state_predictor, d, pin, out, u, nullptr, nullptr, sw);
          }
          if (!ok) {
            fs += Kokkos::Experimental::infinity_v<double>;
            break;
          }
          const double w[4] = {z, u, val[rv.step_value[0]].v, val[rv.step_value[1]].v};
          z = detail_step::scalar_value(rv.step, w);
          if (rv.level_slot >= 0) z += slot_coordinate(M, x, rv.level_slot, rv.block_of(i));
        }
      });
}

// Pass B: p_t = grad_q Phi_t (columns 1 .. E + 1) and the score l_z,t (column E + 2) at the stored path
template <class D, int E>
void step_gradient_pass(const row_model_view& M, const recursion_view& rv, const D& instance, const xview& x) {
  constexpr int P = D::n_params, NQ = E + 1, NQP = NQ * (NQ + 1) / 2;
  recursion_for_with_xl(
      M, "laplace::engine::recursion_step_gradient", M.n, LAPLACE_KERNEL_LAMBDA(const int i, double* xl) {
        double th[P], sw[scaled_score_ws_doubles(E, P)];
        leaf_value<E, 2> val[E + row_node_capacity];
        leaf_value<E, 2> out;
        const double z = rv.store(i, 0);
        unit_forward<E, P, 2>(M, rv, x, i, z, xl, val, th);
        const double* rec = &M.unit_record(i, 0);
        const D d = distrib::distrib_at_unit(instance, th, rec + 1);
        const leaf_value<E, 2>* pin[P];
        for (int j = 0; j < P; ++j) pin[j] = &val[M.param_value[j]];
        double u = 0.0, du[E] = {};
        if (chain_only_v<D> || rv.step == 3) {
          if constexpr (regime_mixture_states<D>() == 2) {
            (void)unit_eta_tensors<E, P, 2, 1>(M, rv, i, d, rec[0], val, out);
            (void)regime2_log_ratio<E, P, 1>(rv, i, d, rec[0], z, pin, u, du, nullptr, nullptr, nullptr);
          }
        } else if constexpr (!chain_only_v<D>) {
          (void)unit_eta_tensors<E, P, 2>(M, rv, i, d, rec[0], val, out);
          (void)scaled_score<E, P, 1>(rv.score_power, rv.state_predictor, d, pin, out, u, du, nullptr, sw);
        }
        double w[4], dw[4][NQ], f1[4];
        double (*hw)[NQP] = nullptr;
        step_inputs<E, 2, false>(rv, z, u, du, nullptr, val, w, dw, hw);
        detail_step::scalar_d1(rv.step, w, f1);
        for (int a = 0; a < NQ; ++a) {
          double p = 0.0;
          for (int j = 0; j < 4; ++j) p += f1[j] * dw[j][a];
          rv.store(i, 1 + a) = p;
        }
        rv.store(i, E + 2) = out.d1[rv.state_predictor];
      });
}

// Pass C: with forward, the state's rows Z_t forward over the block's slots (the nested route); with backward, the
// adjoint lambda_{t+1} backward
template <int E>
void forward_backward_pass(const row_model_view& M, const recursion_view& rv, bool forward, bool backward) {
  if (!forward && !backward) return;
  Kokkos::parallel_for(
      "laplace::engine::recursion_rows", Kokkos::RangePolicy<exec>(0, rv.n_series), LAPLACE_KERNEL_LAMBDA(const int s) {
        if (forward) {
          const int L = M.n_local();
          const int k0 = rv.series_begin(s), k1 = rv.series_begin(s + 1);
          if (k0 < k1) {  // Z_1: 0 (stationary, given) or the weights of the start's slots (free)
            const int i0 = rv.units(k0);
            for (int l = 0; l < L; ++l) rv.store(i0, E + 4 + l) = 0.0;
            if (rv.start == 1)
              for_each_start_slot(rv, s, 0, rv.start_slot, [&](int l, double a) { rv.store(i0, E + 4 + l) += a; });
          }
          // Z_{t+1}, written into the next unit's row from Z_t in this unit's row
          for (int k = k0; k + 1 < k1; ++k) {
            const int i = rv.units(k), in = rv.units(k + 1);
            const double pz = rv.store(i, 1 + E);
            for (int l = 0; l < L; ++l) rv.store(in, E + 4 + l) = pz * rv.store(i, E + 4 + l);
            for (int e = 0; e < M.width; ++e) {
              const int l = M.design_slot(i, e);
              if (l >= 0) rv.store(in, E + 4 + l) += rv.store(i, 1 + M.entry_predictor(e)) * M.design_value(i, e);
            }
            if (rv.level_slot >= 0) rv.store(in, E + 4 + rv.level_slot) += 1.0;
          }
        }
        if (!backward) return;
        double lam = 0.0;  // lambda_{T+1}
        for (int k = rv.series_begin(s + 1) - 1; k >= rv.series_begin(s); --k) {
          const int i = rv.units(k);
          rv.store(i, E + 3) = lam;
          lam = -rv.store(i, E + 2) + rv.store(i, 1 + E) * lam;
        }
      });
}

// The contribution of the unit at sorted position i: returns its log-density l_t, writes g (NQ) = -grad_q l_t and,
// with the information, Mt (packed on sorted leaf pairs) = -hess_q l_t + lambda_{t+1} hess_q Phi_t (observed) or
// C' J' I J C (expected given the past); xl receives the values of the block's local slots
template <class D, int E, row_quantity Q>
LAPLACE_HD double unit_terms(const row_model_view& M, const recursion_view& rv, const D& instance, const xview& x,
                             int i, double* xl, double* g, double* Mt) {
  constexpr int P = D::n_params, NQ = E + 1, NQP = NQ * (NQ + 1) / 2;
  constexpr bool want_h = Q == row_quantity::observed_information || Q == row_quantity::expected_information;
  constexpr bool observed = Q == row_quantity::observed_information;
  constexpr int K = observed ? 3 : 1;
  const int G = rv.state_predictor;
  double th[P];
  leaf_value<E, K> val[E + row_node_capacity];
  leaf_value<E, K> out;
  const double z = rv.store(i, 0);
  unit_forward<E, P, K>(M, rv, x, i, z, xl, val, th);
  const double* rec = &M.unit_record(i, 0);
  const D d = distrib::distrib_at_unit(instance, th, rec + 1);
  double l = 0.0;
  if constexpr (observed) {
    if (chain_only_v<D> || rv.step == 3) {
      if constexpr (regime_mixture_states<D>() == 2) {
        l = unit_eta_tensors<E, P, K, 2>(M, rv, i, d, rec[0], val, out);
      }
    } else if constexpr (!chain_only_v<D>) {
      l = unit_eta_tensors<E, P, K>(M, rv, i, d, rec[0], val, out);
    }
  } else {
    l = unit_eta_tensors<E, P, K>(M, rv, i, d, rec[0], val, out);
  }
  for (int q = 0; q < NQ; ++q) g[q] = -out.d1[leaf_predictor(q, E, G)];
  if constexpr (want_h) {
    if constexpr (observed) {
      const leaf_value<E, K>* pin[P];
      for (int j = 0; j < P; ++j) pin[j] = &val[M.param_value[j]];
      double u = 0.0, du[E] = {}, hu[E * (E + 1) / 2] = {}, sw[scaled_score_ws_doubles(E, P)];
      if (chain_only_v<D> || rv.step == 3) {
        if constexpr (regime_mixture_states<D>() == 2) {
          (void)regime2_log_ratio<E, P, 2>(rv, i, d, rec[0], z, pin, u, du, hu, nullptr, nullptr);
        }
      } else if constexpr (!chain_only_v<D>) {
        (void)scaled_score<E, P, 2>(rv.score_power, G, d, pin, out, u, du, hu, sw);
      }
      double w[4], dw[4][NQ], hw[4][NQP], f1[4], f2[10];
      step_inputs<E, K, true>(rv, z, u, du, hu, val, w, dw, hw);
      detail_step::scalar_d1(rv.step, w, f1);
      detail_step::scalar_d2(rv.step, w, f2);
      const double lam = rv.store(i, E + 3);
      for (int p = 0; p < NQ; ++p)
        for (int q = p; q < NQ; ++q) {
          const int pq = packed_pair(p, q, NQ);
          double h = 0.0;
          for (int j = 0; j < 4; ++j) h += f1[j] * hw[j][pq];
          for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k) h += f2[sorted_pair(j, k, 4)] * dw[j][p] * dw[k][q];
          Mt[pq] = -out.d2[sorted_pair(leaf_predictor(p, E, G), leaf_predictor(q, E, G), E)] + lam * h;
        }
    } else {
      const auto I = distrib::distrib_expected_info<0>(d);
      const leaf_value<E, K>* pin[P];
      for (int j = 0; j < P; ++j) pin[j] = &val[M.param_value[j]];
      for (int p = 0; p < NQ; ++p)
        for (int q = p; q < NQ; ++q) {
          const int cp = leaf_predictor(p, E, G), cq = leaf_predictor(q, E, G);
          double t = 0.0;
          for (int j = 0; j < P; ++j)
            for (int k = 0; k < P; ++k) t += I.v[sorted_pair(j, k, P)] * pin[j]->d1[cp] * pin[k]->d1[cq];
          Mt[packed_pair(p, q, NQ)] = is_silent_unit(rv, i) ? 0.0 : t;
        }
    }
  } else {
    (void)Mt;
  }
  return l;
}

// gl += K' g and, with the information, Hl += K' Mt K over m columns; row(q) is the leaf q's row of K (m doubles)
template <int E, bool WantH, class Row>
LAPLACE_HD void leaf_rows_update(int m, const Row& row, const double* g, const double* Mt, double* gl, double* Hl,
                                 double* T) {
  constexpr int NQ = E + 1;
  for (int q = 0; q < NQ; ++q) {
    const double* kq = row(q);
    for (int l = 0; l < m; ++l) gl[l] += kq[l] * g[q];
  }
  if constexpr (WantH) {
    // T = M K, then Hl(r, c) += sum_p K(p, r) T(p, c)
    for (int p = 0; p < NQ; ++p) {
      for (int l = 0; l < m; ++l) {
        double t = 0.0;
        for (int q = 0; q < NQ; ++q) t += Mt[sorted_pair(p, q, NQ)] * row(q)[l];
        T[l] = t;
      }
      const double* kp = row(p);
      for (int r = 0; r < m; ++r) {
        const double kr = kp[r];
        if (kr == 0.0) continue;
        for (int c = 0; c <= r; ++c) Hl[detail_rows::lower_index(r, c)] += kr * T[c];
      }
    }
  } else {
    (void)Mt, (void)Hl, (void)T;
  }
}

// Pass D on block b (the nested route): the block's sums gl (L), Hl (L(L+1)/2, with the information), the leaves'
// rows Kt (NQ x L, row q at Kt + q L), T (L) and the slots' values xl (L), on the thread's stack or in a scratch
// slot; written into a as assemble_rows() writes them
template <class D, int E, row_quantity Q, class Access>
LAPLACE_HD void accumulate_block(const row_model_view& M, const recursion_view& rv, const D& instance, const xview& x,
                                 int b, Access& a, double* xl, double* gl, double* Hl, double* Kt, double* T) {
  constexpr int NQ = E + 1, NQP = NQ * (NQ + 1) / 2;
  constexpr bool want_h = Q == row_quantity::observed_information || Q == row_quantity::expected_information;
  const int N = M.n_coordinates();
  const int L = M.n_local();
  double f = 0.0, g[NQ], Mt[NQP];
  for (int l = 0; l < L; ++l) gl[l] = 0.0;
  if constexpr (want_h) {
    for (int l = 0; l < L * (L + 1) / 2; ++l) Hl[l] = 0.0;
  }
  for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
    f -= unit_terms<D, E, Q>(M, rv, instance, x, i, xl, g, Mt);
    // the rows of the leaves over the local slots: the design rows, then Z_t
    for (int q = 0; q < E; ++q)
      for (int l = 0; l < L; ++l) Kt[q * L + l] = 0.0;
    for (int e = 0; e < M.width; ++e) {
      const int l = M.design_slot(i, e);
      if (l >= 0) Kt[(M.entry_predictor(e)) * L + l] += M.design_value(i, e);
    }
    for (int l = 0; l < L; ++l) Kt[E * L + l] = rv.store(i, E + 4 + l);
    leaf_rows_update<E, want_h>(L, [&](int q) { return Kt + q * L; }, g, Mt, gl, Hl, T);
  }
  a(0) += f;
  for (int l = 0; l < L; ++l) a(1 + M.global_index(l, b)) += gl[l];
  if constexpr (want_h) {
    for (int r = 0; r < L; ++r)
      for (int c = 0; c <= r; ++c) {
        const int pos = M.information_position(b, r, c);
        if (pos >= 0) a(1 + N + pos) += Hl[detail_rows::lower_index(r, c)];
      }
  }
}

// Pass D on series s (the crossed route), its units in order: the series' sums gl (m) and Hl (m(m+1)/2) over its
// m = |S_s| slots, the design rows Kt (E x m), T (m), the state's row Z (m) carried from unit to unit
// (Z_{t+1} = p_E Z_t + sum_{a<E} p_a X_a, so the forward part of pass C is fused here) and xl (L); written into a
// through slots and pair_position
template <class D, int E, row_quantity Q, class Access>
LAPLACE_HD void accumulate_series(const row_model_view& M, const recursion_view& rv, const D& instance, const xview& x,
                                  int s, Access& a, double* xl, double* gl, double* Hl, double* Kt, double* T,
                                  double* Z) {
  constexpr int NQ = E + 1, NQP = NQ * (NQ + 1) / 2;
  constexpr bool want_h = Q == row_quantity::observed_information || Q == row_quantity::expected_information;
  const int N = M.n_coordinates();
  const int sb = rv.slot_begin(s), m = rv.slot_begin(s + 1) - sb;
  double f = 0.0, g[NQ], Mt[NQP];
  for (int l = 0; l < m; ++l) gl[l] = 0.0, Z[l] = 0.0;  // the stationary and the given start depend on no coordinate
  if (rv.start == 1 && rv.series_begin(s) < rv.series_begin(s + 1)) {
    const int i0 = rv.units(rv.series_begin(s));
    for_each_start_slot(rv, s, 0, rv.start_slot, [&](int l, double a) {  // the free start: Z_1 over S_s
      const int p = rv.unit_slot(i0, l);
      if (p >= 0) Z[p] += a;
    });
  }
  if constexpr (want_h) {
    for (int l = 0; l < m * (m + 1) / 2; ++l) Hl[l] = 0.0;
  }
  for (int k = rv.series_begin(s); k < rv.series_begin(s + 1); ++k) {
    const int i = rv.units(k);
    f -= unit_terms<D, E, Q>(M, rv, instance, x, i, xl, g, Mt);
    for (int l = 0; l < E * m; ++l) Kt[l] = 0.0;
    for (int e = 0; e < M.width; ++e) {
      const int l = M.design_slot(i, e);
      if (l >= 0) Kt[M.entry_predictor(e) * m + rv.unit_slot(i, l)] += M.design_value(i, e);
    }
    leaf_rows_update<E, want_h>(m, [&](int q) { return q < E ? Kt + q * m : Z; }, g, Mt, gl, Hl, T);
    const double pz = rv.store(i, 1 + E);
    for (int l = 0; l < m; ++l) Z[l] *= pz;
    for (int e = 0; e < M.width; ++e) {
      const int l = M.design_slot(i, e);
      if (l >= 0) Z[rv.unit_slot(i, l)] += rv.store(i, 1 + M.entry_predictor(e)) * M.design_value(i, e);
    }
    if (rv.level_slot >= 0) {
      const int p = rv.unit_slot(i, rv.level_slot);
      if (p >= 0) Z[p] += 1.0;
    }
  }
  a(0) += f;
  for (int l = 0; l < m; ++l) a(1 + rv.slots(sb + l)) += gl[l];
  if constexpr (want_h) {
    const std::size_t pb = rv.pair_begin(s);
    for (int r = 0; r < m; ++r)
      for (int c = 0; c <= r; ++c)
        a(1 + N + rv.pair_position(pb + detail_rows::lower_index(r, c))) += Hl[detail_rows::lower_index(r, c)];
  }
}

// Doubles of pass D's block arrays over L local slots and NQ leaves: xl, gl, T, Kt and, with the information, Hl
LAPLACE_HD constexpr int recursion_block_doubles(int L, int NQ, bool want_h) {
  return L * (3 + NQ) + (want_h ? L * (L + 1) / 2 : 0);
}

// Whether pass D takes the stack route: `width` slots (the block's, or the largest series slot set) within
// row_stack_local_capacity and not forced to the scratch route; on a device only when a frame of `frame` bytes fits
// row_model_spec::device_stack_memory_share of its memory
inline bool recursion_stack_route(const row_model_view& M, int width, std::size_t frame) {
  if (width > row_stack_local_capacity || detail_scratch::force_scratch_route) return false;
  if constexpr (std::is_same_v<exec, Kokkos::DefaultHostExecutionSpace>) return true;
#if defined(KOKKOS_ENABLE_CUDA)
  return detail_scratch::device_stack_fits(frame, M.device_stack_memory_share);
#else
  (void)M, (void)frame;
  return false;
#endif
}

// Pass D on the crossed route: one thread per series, its arrays on the stack (stack route) or in a slot of the
// model's scratch buffer (scratch route, sized by the largest slot set)
template <class D, int E, row_quantity Q, class SV>
void accumulate_series_pass(const row_model_view& M, const recursion_view& rv, const D& instance, const xview& x,
                            SV& sv) {
  constexpr int LC = row_stack_local_capacity;
  constexpr bool want_h = Q == row_quantity::observed_information || Q == row_quantity::expected_information;
  constexpr int K = Q == row_quantity::observed_information ? 3 : 1;
  const std::size_t frame = sizeof(double) * static_cast<std::size_t>(recursion_series_doubles(LC, LC, E, want_h)) +
                            sizeof(double) * static_cast<std::size_t>(scaled_score_ws_doubles(E, D::n_params)) +
                            sizeof(leaf_value<E, K>) * (E + row_node_capacity + 1);
  if (recursion_stack_route(M, rv.max_slots, frame)) {
    Kokkos::parallel_for(
        "laplace::engine::recursion_accumulate_series", Kokkos::RangePolicy<exec>(0, rv.n_series),
        LAPLACE_KERNEL_LAMBDA(const int s) {
          auto a = sv.access();
          double xl[LC], gl[LC], Hl[want_h ? LC * (LC + 1) / 2 : 1], Kt[E * LC], T[LC], Z[LC];
          accumulate_series<D, E, Q>(M, rv, instance, x, s, a, xl, gl, Hl, Kt, T, Z);
        });
  } else {
    using team_policy = Kokkos::TeamPolicy<exec>;
    using member = typename team_policy::member_type;
    const int S = rv.n_series;
    const std::size_t bytes =
        sizeof(double) * static_cast<std::size_t>(recursion_series_doubles(rv.max_slots, M.n_local(), E, want_h));
    const int ts = row_scratch_team_size(bytes);
    if (ts == 0) throw std::invalid_argument("assemble_row_model: a thread's scratch buffer exceeds a team's level-1 scratch");
    team_policy pol((S + ts - 1) / ts, ts);
    const detail_scratch::scratch_token token;
    const int slots = detail_scratch::scratch_slots(S, token);
    detail_scratch::reserve_scratch(M, bytes, slots);
    const row_model_view::dview buf = M.scratch_buffer;
    const std::size_t stride = detail_scratch::slot_doubles(bytes);
    const bool by_token = slots < S;
    Kokkos::parallel_for(
        "laplace::engine::recursion_accumulate_series_scratch", pol, LAPLACE_KERNEL_LAMBDA(const member& t) {
          const int s = t.league_rank() * t.team_size() + t.team_rank();
          if (s >= S) return;
          auto a = sv.access();
          const int L = M.n_local(), m = rv.max_slots;
          const int slot = by_token ? token.acquire() : s;
          double* const xl = buf.data() + static_cast<std::size_t>(slot) * stride;
          double* const gl = xl + L;
          double* const T = gl + m;
          double* const Z = T + m;
          double* const Kt = Z + m;
          double* const Hl = Kt + E * m;
          accumulate_series<D, E, Q>(M, rv, instance, x, s, a, xl, gl, Hl, Kt, T, Z);
          if (by_token) token.release(slot);
        });
  }
}

// Pass D: the gradient and the information, written into acc as assemble_rows() writes them; block by block
// (nested route) or series by series (crossed route), the arrays on the thread's stack (stack route) or in a slot
// of the model's scratch buffer (scratch route)
template <class D, int E, row_quantity Q>
void accumulate_pass(const row_model_view& M, const recursion_view& rv, const D& instance, const xview& x,
                     const row_model_view::dview& acc) {
  using SV = Kokkos::Experimental::ScatterView<double*, typename row_model_view::dview::array_layout, exec>;
  constexpr int NQ = E + 1, LC = row_stack_local_capacity;
  constexpr bool want_h = Q == row_quantity::observed_information || Q == row_quantity::expected_information;
  constexpr int K = Q == row_quantity::observed_information ? 3 : 1;
  SV sv(acc);
  if (rv.crossed) {
    accumulate_series_pass<D, E, Q>(M, rv, instance, x, sv);
    Kokkos::Experimental::contribute(acc, sv);
    return;
  }
  const std::size_t frame = sizeof(double) * static_cast<std::size_t>(recursion_block_doubles(LC, NQ, want_h)) +
                            sizeof(double) * static_cast<std::size_t>(scaled_score_ws_doubles(E, D::n_params)) +
                            sizeof(leaf_value<E, K>) * (E + row_node_capacity + 1);
  if (recursion_stack_route(M, M.n_local(), frame)) {
    Kokkos::parallel_for(
        "laplace::engine::recursion_accumulate", Kokkos::RangePolicy<exec>(0, M.n_blocks), LAPLACE_KERNEL_LAMBDA(const int b) {
          auto a = sv.access();
          double xl[LC], gl[LC], Hl[want_h ? LC * (LC + 1) / 2 : 1], Kt[NQ * LC], T[LC];
          accumulate_block<D, E, Q>(M, rv, instance, x, b, a, xl, gl, Hl, Kt, T);
        });
  } else {
    using team_policy = Kokkos::TeamPolicy<exec>;
    using member = typename team_policy::member_type;
    const int Lh = M.n_local();
    const std::size_t bytes = sizeof(double) * static_cast<std::size_t>(recursion_block_doubles(Lh, NQ, want_h));
    const int ts = row_scratch_team_size(bytes);
    if (ts == 0) throw std::invalid_argument("assemble_row_model: a thread's scratch buffer exceeds a team's level-1 scratch");
    team_policy pol((M.n_blocks + ts - 1) / ts, ts);
    const detail_scratch::scratch_token token;
    const int slots = detail_scratch::scratch_slots(M.n_blocks, token);
    detail_scratch::reserve_scratch(M, bytes, slots);
    const row_model_view::dview buf = M.scratch_buffer;
    const std::size_t stride = detail_scratch::slot_doubles(bytes);
    const bool by_token = slots < M.n_blocks;
    Kokkos::parallel_for(
        "laplace::engine::recursion_accumulate_scratch", pol, LAPLACE_KERNEL_LAMBDA(const member& t) {
          const int b = t.league_rank() * t.team_size() + t.team_rank();
          if (b >= M.n_blocks) return;
          auto a = sv.access();
          const int L = M.n_local();
          const int slot = by_token ? token.acquire() : b;
          double* const xl = buf.data() + static_cast<std::size_t>(slot) * stride;
          double* const gl = xl + L;
          double* const T = gl + L;
          double* const Kt = T + L;
          double* const Hl = Kt + NQ * L;
          accumulate_block<D, E, Q>(M, rv, instance, x, b, a, xl, gl, Hl, Kt, T);
          if (by_token) token.release(slot);
        });
  }
  Kokkos::Experimental::contribute(acc, sv);
}

template <class D>
void assemble_recursive_vector(const row_model& m, const D& instance, const xview& x, row_quantity q,
                               const row_model_view::dview& acc);
template <class D>
std::vector<double> recursive_vector_path(const row_model& m, const D& instance, const xview& x);
template <class D, class Draw>
std::vector<double> recursive_vector_path(const row_model& m, const D& instance, const xview& x, const Draw& draw);

template <class D, int E>
void assemble_recursive_at(const row_model& m, const D& instance, const xview& x, row_quantity q,
                           const row_model_view::dview& acc) {
  const row_model_view& M = m.view;
  const recursion_view& rv = m.rec;
  const double F = path_pass<D, E>(M, rv, instance, x);
  if (q == row_quantity::value) {
    Kokkos::parallel_for("laplace::engine::recursion_value", Kokkos::RangePolicy<exec>(0, 1),
                         LAPLACE_KERNEL_LAMBDA(const int) { acc(0) += F; });
    return;
  }
  step_gradient_pass<D, E>(M, rv, instance, x);
  forward_backward_pass<E>(M, rv, !rv.crossed, q == row_quantity::observed_information);
  switch (q) {
    case row_quantity::gradient: accumulate_pass<D, E, row_quantity::gradient>(M, rv, instance, x, acc); break;
    case row_quantity::observed_information:
      accumulate_pass<D, E, row_quantity::observed_information>(M, rv, instance, x, acc);
      break;
    default:  // refused for a chain before the passes
      if constexpr (!chain_only_v<D>)
        accumulate_pass<D, E, row_quantity::expected_information>(M, rv, instance, x, acc);
      break;
  }
}

// regime2 reads the two component densities and the mixture's log-ratio coordinate as the predicted log-odds: the law
// must be a two-component finite mixture whose last parameter (its log-ratio coordinate) is fed by the state's
// predictor alone
template <class D>
void check_regime2(const row_model& m) {
  if constexpr (has_mixture_components<D>) {
    if constexpr (D::n_components == 2) {
      const int G = m.rec.state_predictor;
      for (int j = 0; j < D::n_params; ++j)
        if ((m.view.param_value[j] == G) != (j == D::n_params - 1))
          refuse_recursion("regime2: the state's predictor must feed the mixture's log-ratio coordinate (its last "
                           "parameter) and nothing else");
      return;
    }
  }
  refuse_recursion("regime2: the distrib must be a two-component finite mixture (finite_mixture_distrib<D, 2>)");
}

// regime reads the K component densities and the mixture's S log-ratio coordinates as the predicted log-ratios: the law
// must be a finite mixture of K = S + 1 components whose log-ratio coordinate k (parameter n_params - S + k) is fed by
// filtered_predictors[k] alone
template <class D>
void check_regime(const row_model& m) {
  if constexpr (has_mixture_components<D>) {
    const int S = m.rec.n_states;
    if (D::n_components == S + 1) {
      for (int j = 0; j < D::n_params; ++j) {
        const int k = j - (D::n_params - S);  // the log-ratio coordinate of parameter j, or < 0
        for (int c = 0; c < S; ++c)
          if ((m.view.param_value[j] == m.rec.score_predictor[c]) != (k == c))
            refuse_recursion("regime: filtered_predictors[k] must feed the mixture's log-ratio coordinate k and "
                             "nothing else");
      }
      return;
    }
  }
  refuse_recursion("regime: the distrib must be a finite mixture of K = filtered_predictors + 1 components "
                   "(finite_mixture_distrib<D, K>)");
}

// a hidden_chain_distrib_list compiles no score-driven recursion
template <class D>
void check_chain_only(const row_model& m) {
  if constexpr (chain_only_v<D>) {
    static_assert(regime_mixture_states<D>() > 0,
                  "a hidden_chain_distrib_list takes finite_mixture_distrib laws of 2 to 4 components");
    if (m.rec.step != 3 && m.rec.step != 4)
      refuse_recursion("a score-driven recursion (gas, gas_pq, gas_joint) is not compiled for a "
                       "hidden_chain_distrib_list: name the distribs in a recursive_distrib_list");
  } else {
    (void)m;
  }
}

// no pass is compiled for distrib D at R linear predictors
[[noreturn]] inline void refuse_predictor_count(int R) {
  refuse_recursion("no pass is compiled for " + std::to_string(R) + " linear predictors with this distrib: " +
                   (R > 4 ? "more than 4 need a specialization of recursion_max_predictors for it, up to 8"
                          : "a hidden_chain_distrib_list compiles a chain of K states from K linear predictors on; name "
                            "the distribs in a recursive_distrib_list"));
}

// the smallest number of linear predictors compiled for D: a chain of K states has the K - 1 predictors of its states
// and at least one more for its components
template <class D>
constexpr int min_predictors() {
  if constexpr (chain_only_v<D>) return regime_mixture_states<D>();
  else return 1;
}

// calls f(std::integral_constant<int, E>{}) with E = R, one of the numbers of predictors compiled for D on the vector
// route, and refuses any other R
template <class D, int E = min_predictors<D>(), class F>
void at_predictor_count(int R, const F& f) {
  static_assert(recursion_max_predictors<D> >= 4 && recursion_max_predictors<D> <= 8,
                "recursion_max_predictors must be from 4 to 8");
  if constexpr (E > recursion_max_predictors<D>) {
    refuse_predictor_count(R);
  } else if (R == E) {
    f(std::integral_constant<int, E>{});
  } else {
    at_predictor_count<D, E + 1>(R, f);
  }
}

// The same for the scalar route, 1 to 4 linear predictors. Of the chains only that of two states takes this route.
template <class D, class F>
void at_scalar_predictor_count(int R, const F& f) {
  if constexpr (!chain_only_v<D> || regime_mixture_states<D>() == 2) {
    switch (R) {
      case 1:
        if constexpr (!chain_only_v<D>) f(std::integral_constant<int, 1>{});
        else refuse_predictor_count(R);
        break;
      case 2: f(std::integral_constant<int, 2>{}); break;
      case 3: f(std::integral_constant<int, 3>{}); break;
      default: f(std::integral_constant<int, 4>{}); break;
    }
  } else {  // check_regime2 has refused the model
    (void)f;
    refuse_predictor_count(R);
  }
}

// a censored distrib has no expected information to scale its score by, and the scaled score of a finite mixture of
// 3 or more components or with more than 4 linear predictors is not compiled on CUDA (score_scaling_compiled)
template <class D>
void check_score_scaling(const row_model& m) {
  if (distrib::distrib_is_censored<D>() && m.rec.score_power != 0.0)
    refuse_recursion("score_power must be 0 for a censored distrib, which has no expected information to scale the score by");
  const bool compiled = m.view.R > 4 ? score_scaling_compiled<D, 8>() : score_scaling_compiled<D>();
  if (!compiled && m.rec.score_power != 0.0)
    refuse_recursion("score_power must be 0 on CUDA for a finite mixture of 3 or more components and for more than 4 "
                     "linear predictors: the kernel of the scaled score is not compiled there, since it can need more "
                     "than the 512 KB of local memory a CUDA thread may have; use the host");
}

// the recursion's passes for distrib D at the model's number of linear predictors (1 to 4)
template <class D>
void assemble_recursive(const row_model& m, const D& instance, const xview& x, row_quantity q,
                        const row_model_view::dview& acc) {
  check_chain_only<D>(m);
  check_score_scaling<D>(m);
  if (m.rec.step == 3) {
    check_regime2<D>(m);
    if (q == row_quantity::expected_information)
      refuse_recursion("regime2: a hidden Markov chain has no expected information in closed form; use the observed "
                       "information");
  }
  if (m.rec.step == 4) {
    check_regime<D>(m);
    if (q == row_quantity::expected_information)
      refuse_recursion("regime: a hidden Markov chain has no expected information in closed form; use the observed "
                       "information");
  }
  if (m.rec.step == 1 || m.rec.step == 2 || m.rec.step == 4) {
    assemble_recursive_vector<D>(m, instance, x, q, acc);
    return;
  }
  at_scalar_predictor_count<D>(
      m.view.R, [&](auto e) { assemble_recursive_at<D, decltype(e)::value>(m, instance, x, q, acc); });
}

// the filtered path alone, in the units' input order
template <class D, class Draw>
std::vector<double> recursive_path(const row_model& m, const D& instance, const xview& x, const Draw& draw) {
  check_chain_only<D>(m);
  check_score_scaling<D>(m);
  if (m.rec.step == 3) check_regime2<D>(m);
  if (m.rec.step == 4) check_regime<D>(m);
  if (m.rec.step == 1 || m.rec.step == 2 || m.rec.step == 4) return recursive_vector_path<D, Draw>(m, instance, x, draw);
  at_scalar_predictor_count<D>(
      m.view.R, [&](auto e) { (void)path_pass<D, decltype(e)::value>(m.view, m.rec, instance, x, draw); });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m.rec.store);
  std::vector<double> z(m.order.size());
  for (std::size_t p = 0; p < m.order.size(); ++p) z[m.order[p]] = h(p, 0);
  return z;
}

template <class D>
std::vector<double> recursive_path(const row_model& m, const D& instance, const xview& x) {
  return recursive_path<D, no_draws>(m, instance, x, no_draws{});
}

}  // namespace laplace::engine::detail_recursion

namespace laplace::engine {

/**
 * \ingroup engine_nodes_recursion
 * \brief The filtered states \f$z_t\f$ (with `gas_pq`, the first component \f$z_{t,0}\f$, the one that enters
 *        \f$G\f$) of a recursive model at coordinates `x`, one per unit in the order of the data.
 *
 * Runs the recursion's path alone (its first pass). Throws `std::invalid_argument` when the model has no recursion,
 * when `x` does not have `m.n_coordinates()` entries, when `m.distrib` is outside `List`, or when `m` does not
 * match that distrib. Runs on the host.
 * \tparam List `distrib_list` (such as recursive_distrib_list) that `m.distrib` indexes.
 * \param m Built model with a recursion (row_reduction_kind::recursion).
 * \param x Coordinates, `m.n_coordinates()` of them.
 * \return The state of each unit, in the input order of the units, with \f$z_1\f$ the start of its series (row_recursion_start).
 * \see row_recursion, assemble_row_model(), \ref engine_nodes_recursion
 */
template <class List>
std::vector<double> recursion_path(const row_model& m, const std::vector<double>& x) {
  if (m.rec.n_series == 0) throw std::invalid_argument("recursion_path: the model has no recursion");
  if (static_cast<int>(x.size()) != m.n_coordinates())
    throw std::invalid_argument("recursion_path: x needs one entry per coordinate");
  Kokkos::View<double*, row_model_view::mem> xd("laplace::engine::recursion_path_x", x.size());
  auto h = Kokkos::create_mirror_view(xd);
  for (std::size_t k = 0; k < x.size(); ++k) h(k) = x[k];
  Kokkos::deep_copy(xd, h);
  std::vector<double> z;
  bool found = false;
  [&]<class... Ds>(distrib_list<Ds...>) {
    int k = 0;
    ((k++ == m.distrib ? (detail_rows::check_distrib<Ds>(m),
                          z = detail_recursion::recursive_path<detail_recursion::law_or_chain<List, Ds>>(
                              m, {detail_rows::model_instance<Ds>(m)}, xd),
                          found = true)
                       : false),
     ...);
  }(List{});
  if (!found) throw std::invalid_argument("recursion_path: the distrib index is outside the list");
  return z;
}

}  // namespace laplace::engine

#include <laplace/engine/detail/recursion_vector_passes.hpp>
