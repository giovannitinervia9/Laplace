#pragma once

// The row kernels of a latent class per group (row_reduction_kind::log_sum_exp; model in detail/latent_class_model.hpp).
// Group g contributes -F_g to the objective, F_g = LSE_k A_k, A_k = log pi_k(u_g) + sum_{i in g} w_i l_ik, with
// l_ik the log-density of component k at unit i and u_g the weights' coordinates at the group's first unit. With
// p_k = exp(A_k - F_g) the posterior of class k, G_k = -grad A_k over the group's local slots and Gbar = sum_k p_k G_k:
//   gradient    sum_k p_k G_k
//   information sum_k p_k (-hess A_k) - sum_k p_k (G_k - Gbar)(G_k - Gbar)'
//   complete-data information sum_k p_k (-hess A_k) (row_quantity::complete_data_information)
// One thread per group. Sweep 1 over the group's units gives A_k and G_k, differentiating each class only in the
// linear predictors its own parameters reach, with the weights added at the group's first unit; sweep 2 gives
// sum_k p_k (-hess A_k) in the same way. The posterior comes from the A_k shifted by the largest one, so a nearly
// certain class loses nothing.

#include <laplace/core/config.hpp>
#include <laplace/engine/detail/recursion_passes.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/math/log_sum_exp_tensor.hpp>

#include <type_traits>
#include <utility>

namespace laplace::engine::detail_latent {

// The component type of a finite_mixture_distrib
template <class D>
using latent_component_t = std::remove_cvref_t<decltype(std::declval<const D&>().component[0])>;

template <class D>
concept latent_mixture_distrib = requires(const D d, double* p) {
  D::n_components;
  d.component[0];
  d.log_weights(p);
};

// The prior's derivatives in the weight coordinates u (K - 1 of them): d log pi_k / du_j = [j == k] - pi_j and
// d2 log pi_k / du_j du_m = -(pi_j [j == m] - pi_j pi_m), the same for every k.
LAPLACE_HD double log_weight_d1(int k, int j, const double* pi) { return (j == k ? 1.0 : 0.0) - pi[j]; }
LAPLACE_HD double log_weight_d2(int j, int m, const double* pi) { return -((j == m ? pi[j] : 0.0) - pi[j] * pi[m]); }

// the sizes of a pass (members of a type: nvcc refuses a local constant that an extended lambda first reads inside
// if constexpr)
template <class D, row_quantity Q>
struct latent_sizes {
  static constexpr int P = D::n_params, KC = D::n_components, QC = latent_component_t<D>::n_params, A0 = KC * QC;
  static constexpr bool want_g = Q != row_quantity::value;
  static constexpr bool want_h = Q == row_quantity::observed_information || Q == row_quantity::complete_data_information;
};

// the values of class k's predictors and nodes at unit i, with their derivatives to order O in the class's U directions;
// v: the plain values of all the predictors and nodes; val is indexed by the model's value numbers and only the class's
// entries are written
template <int U, int O>
LAPLACE_HD void class_values(const row_model_view& M, int i, const int* dir, unsigned mask, const double* v,
                             predictor_value<U, detail_rows::value_order<O>>* val) {
  constexpr int VO = detail_rows::value_order<O>;
  for (int r = 0; r < M.R; ++r)
    if (dir[r] >= 0) val[r] = linear_predictor_value<U, VO>(dir[r], v[r]);
  for (int j = 0; j < M.n_nodes; ++j)
    if ((mask >> j) & 1u) detail_rows::walk_node_in<U, O>(library_node_types{}, M, i, M.nodes[j], val, val[M.R + j]);
}

// G[s] += c * d(l)/d(slot s), l the class's term at unit i with derivatives f1 (Q of them) in its parameters
template <int U, int Q>
LAPLACE_HD void add_class_gradient_at(const row_model_view& M, int i, int k, const int* dir, unsigned mask,
                                      const double* v, const double* f1, double c, double* G) {
  using V1 = predictor_value<U, detail_rows::value_order<1>>;
  alignas(double) unsigned char vb[row_value_capacity * sizeof(V1)];
  V1* const val = reinterpret_cast<V1*>(vb);
  class_values<U, 1>(M, i, dir, mask, v, val);
  const V1* pin[Q];
  for (int j = 0; j < Q; ++j) pin[j] = &val[M.param_value[k * Q + j]];
  V1 o;
  chain_rule_d1<U, Q>(pin, f1, o);
  for (int e = 0; e < M.width; ++e) {
    const int s = M.design_slot(i, e);
    if (s < 0) continue;
    const int a = dir[M.entry_predictor(e)];
    if (a >= 0) G[s] += c * M.design_value(i, e) * o.d1[a];
  }
}

template <int Q>
LAPLACE_HD_NOINLINE void add_class_gradient(const row_model_view& M, int i, int k, int U, const int* dir,
                                            unsigned mask, const double* v, const double* f1, double c, double* G) {
  switch (U) {
    case 1: add_class_gradient_at<1, Q>(M, i, k, dir, mask, v, f1, c, G); break;
    case 2: add_class_gradient_at<2, Q>(M, i, k, dir, mask, v, f1, c, G); break;
    case 3: add_class_gradient_at<3, Q>(M, i, k, dir, mask, v, f1, c, G); break;
    default: add_class_gradient_at<4, Q>(M, i, k, dir, mask, v, f1, c, G); break;
  }
}

// H += c * hess(l), l the class's term at unit i with derivatives f1, f2 (packed) in its parameters; H is packed lower
template <int U, int Q>
LAPLACE_HD void add_class_hessian_at(const row_model_view& M, int i, int k, const int* dir, unsigned mask,
                                     const double* v, const double* f1, const double* f2, double c, double* H,
                                     const latent_entries& E) {
  using V2 = predictor_value<U, detail_rows::value_order<2>>;
  alignas(double) unsigned char vb[row_value_capacity * sizeof(V2)];
  V2* const val = reinterpret_cast<V2*>(vb);
  class_values<U, 2>(M, i, dir, mask, v, val);
  const V2* pin[Q];
  for (int j = 0; j < Q; ++j) pin[j] = &val[M.param_value[k * Q + j]];
  V2 o;
  chain_rule_d1<U, Q>(pin, f1, o);
  chain_rule_d2<U, Q>(pin, f1, f2, o);
  int* const es = E.slot;
  int* const ea = E.direction;
  double* const ev = E.value;
  int ne = 0;
  for (int e = 0; e < M.width; ++e) {
    const int s = M.design_slot(i, e);
    if (s < 0) continue;
    const int a = dir[M.entry_predictor(e)];
    if (a < 0) continue;
    es[ne] = s, ea[ne] = a, ev[ne] = M.design_value(i, e), ++ne;
  }
  for (int e1 = 0; e1 < ne; ++e1)
    for (int e2 = 0; e2 < ne; ++e2)
      if (es[e1] >= es[e2]) {
        const int a1 = ea[e1], a2 = ea[e2];
        H[detail_rows::lower_index(es[e1], es[e2])] +=
            c * ev[e1] * ev[e2] * o.d2[a1 <= a2 ? packed_pair(a1, a2, U) : packed_pair(a2, a1, U)];
      }
}

template <int Q>
LAPLACE_HD_NOINLINE void add_class_hessian(const row_model_view& M, int i, int k, int U, const int* dir,
                                           unsigned mask, const double* v, const double* f1, const double* f2,
                                           double c, double* H, const latent_entries& E) {
  switch (U) {
    case 1: add_class_hessian_at<1, Q>(M, i, k, dir, mask, v, f1, f2, c, H, E); break;
    case 2: add_class_hessian_at<2, Q>(M, i, k, dir, mask, v, f1, f2, c, H, E); break;
    case 3: add_class_hessian_at<3, Q>(M, i, k, dir, mask, v, f1, f2, c, H, E); break;
    default: add_class_hessian_at<4, Q>(M, i, k, dir, mask, v, f1, f2, c, H, E); break;
  }
}

// G[s] += c * sum_j d log pi_k / du_j X_js
template <int KC>
LAPLACE_HD void add_weight_gradient(const row_model_view& M, int i, int A0, int k, const double* pi, double c,
                                    double* G) {
  for (int e = 0; e < M.width; ++e) {
    const int s = M.design_slot(i, e);
    if (s < 0) continue;
    const int r = M.entry_predictor(e);
    const double ev = M.design_value(i, e);
    for (int j = 0; j + 1 < KC; ++j)
      if (M.param_value[A0 + j] == r) G[s] += c * log_weight_d1(k, j, pi) * ev;
  }
}

// H += c * sum_{j, m} d2 log pi / du_j du_m X_j X_m'   (the same for every class)
template <int KC>
LAPLACE_HD void add_weight_hessian(const row_model_view& M, int i, int A0, const double* pi, double c, double* H,
                                   const latent_entries& E) {
  constexpr int W = KC - 1;
  int* const es = E.slot;
  int* const ej = E.direction;
  double* const ev = E.value;
  int ne = 0;
  for (int e = 0; e < M.width; ++e) {
    const int s = M.design_slot(i, e);
    if (s < 0) continue;
    const int r = M.entry_predictor(e);
    const double val = M.design_value(i, e);
    for (int j = 0; j < W; ++j)
      if (M.param_value[A0 + j] == r) es[ne] = s, ej[ne] = j, ev[ne] = val, ++ne;
  }
  for (int e1 = 0; e1 < ne; ++e1)
    for (int e2 = 0; e2 < ne; ++e2)
      if (es[e1] >= es[e2])
        H[detail_rows::lower_index(es[e1], es[e2])] += c * ev[e1] * ev[e2] * log_weight_d2(ej[e1], ej[e2], pi);
}

template <class D, row_quantity Q>
void assemble_latent_rows(const row_model& m, const D& instance,
                          const Kokkos::View<const double*, row_model_view::mem>& x, const row_model_view::dview& acc) {
  using exec = row_model_view::exec;
  using SV = Kokkos::Experimental::ScatterView<double*, typename row_model_view::dview::array_layout, exec>;
  using S = latent_sizes<D, Q>;
  const row_model_view M = m.view;
  const Kokkos::View<int*, mem> gb = m.latent.group_block;
  const Kokkos::View<int**, Kokkos::LayoutRight, mem> direction = m.latent.direction;
  const Kokkos::View<unsigned*, mem> node_mask = m.latent.node_mask;
  const int U = m.latent.n_directions;
  const int N = M.n_coordinates();
  SV sv(acc);
  const auto body = LAPLACE_KERNEL_LAMBDA(const int g, double* ws) {
    const int b0 = gb(g), b1 = gb(g + 1);
    if (b0 == b1) return;
    auto a = sv.access();
    (void)N, (void)instance, (void)direction, (void)node_mask, (void)U;
    const int L = M.n_local();
    const int first = M.block_begin(b0);
    double* p_ws = ws;
    double* const xl = p_ws;
    p_ws += L;
    double* const G = S::want_g ? p_ws : nullptr;
    if constexpr (S::want_g) {
      p_ws += S::KC * L;
    }
    double* const gl = S::want_g ? p_ws : nullptr;
    if constexpr (S::want_g) {
      p_ws += L;
    }
    double* const Hl = S::want_h ? p_ws : nullptr;
    if constexpr (S::want_h) {
      p_ws += L * (L + 1) / 2;
    }
    const latent_entries E =
        S::want_h ? latent_entry_space(p_ws, S::KC, M.width) : latent_entries{nullptr, nullptr, nullptr};
    (void)p_ws, (void)G, (void)gl, (void)Hl, (void)E;
    for (int s = 0; s < L; ++s) xl[s] = x(M.global_index(s, b0));
    double A[S::KC], pi[S::KC], p[S::KC];
    if constexpr (S::want_g) {
      for (int k = 0; k < S::KC; ++k)
        for (int s = 0; s < L; ++s) G[k * L + s] = 0.0;
    }
    // sweep 1: A_k and G_k
    for (int b = b0; b < b1; ++b)
      for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
        const double* rec = &M.unit_record(i, 0);
        const double wi = M.has_weight ? M.weight(i) : 1.0;
        double v[row_value_capacity];
        detail_layer::forward_all_values<false>(M, i, xl, v);
        double th[S::P];
        for (int j = 0; j < S::P; ++j) th[j] = v[M.param_value[j]];
        const D d = distrib::distrib_at_unit(instance, th, rec + 1);
        const double y = rec[0];
        if (i == first) {
          d.log_weights(A);
          for (int k = 0; k < S::KC; ++k) pi[k] = Kokkos::exp(A[k]);
        }
        for (int k = 0; k < S::KC; ++k) {
          A[k] += wi * detail_rows::log_density(d.component[k], y);
          if constexpr (S::want_g) {
            const auto c1 = detail_rows::log_density_d1(d.component[k], y);
            double f1[S::QC];
            for (int j = 0; j < S::QC; ++j) f1[j] = c1.v[j];
            add_class_gradient<S::QC>(M, i, k, U, &direction(k, 0), node_mask(k), v, f1, -wi, G + k * L);
            if (i == first) add_weight_gradient<S::KC>(M, i, S::A0, k, pi, -1.0, G + k * L);
          }
        }
      }
    int c;
    const double F = math::log_sum_exp_value(S::KC, A, c, p);
    a(0) += -F;
    if constexpr (S::want_g) {
      for (int s = 0; s < L; ++s) {
        double t = 0.0;
        for (int k = 0; k < S::KC; ++k) t += p[k] * G[k * L + s];
        gl[s] = t;
        a(1 + M.global_index(s, b0)) += t;
      }
      if constexpr (S::want_h) {
        for (int s = 0; s < L * (L + 1) / 2; ++s) Hl[s] = 0.0;
        // sweep 2: sum_k p_k (-hess A_k)
        for (int b = b0; b < b1; ++b)
          for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
            const double* rec = &M.unit_record(i, 0);
            const double wi = M.has_weight ? M.weight(i) : 1.0;
            double v[row_value_capacity];
            detail_layer::forward_all_values<false>(M, i, xl, v);
            double th[S::P];
            for (int j = 0; j < S::P; ++j) th[j] = v[M.param_value[j]];
            const D d = distrib::distrib_at_unit(instance, th, rec + 1);
            const double y = rec[0];
            for (int k = 0; k < S::KC; ++k) {
              const auto c1 = detail_rows::log_density_d1(d.component[k], y);
              const auto c2 = detail_rows::log_density_d2(d.component[k], y);
              double f1[S::QC], f2[distrib::sym_tensor_size(S::QC, 2)];
              for (int j = 0; j < S::QC; ++j) f1[j] = c1.v[j];
              for (int j = 0; j < distrib::sym_tensor_size(S::QC, 2); ++j) f2[j] = c2.v[j];
              add_class_hessian<S::QC>(M, i, k, U, &direction(k, 0), node_mask(k), v, f1, f2, -p[k] * wi, Hl, E);
            }
            if (i == first) add_weight_hessian<S::KC>(M, i, S::A0, pi, -1.0, Hl, E);
          }
        // the dense part of the observed information: - sum_k p_k (G_k - Gbar)(G_k - Gbar)'; the complete-data
        // information is sweep 2 alone
        if constexpr (Q == row_quantity::observed_information) {
          for (int r = 0; r < L; ++r)
            for (int s = 0; s <= r; ++s) {
              double t = 0.0;
              for (int k = 0; k < S::KC; ++k) t += p[k] * (G[k * L + r] - gl[r]) * (G[k * L + s] - gl[s]);
              Hl[detail_rows::lower_index(r, s)] -= t;
            }
        }
        for (int r = 0; r < L; ++r)
          for (int s = 0; s <= r; ++s) {
            const int pos = M.information_position(b0, r, s);
            if (pos >= 0) a(1 + N + pos) += Hl[detail_rows::lower_index(r, s)];
          }
      }
    }
  };
  constexpr int StackDoubles = static_cast<int>(
      latent_inner_doubles(S::KC, row_stack_local_capacity, latent_entry_capacity, S::want_g, S::want_h));
  (void)detail_recursion::recursion_outer_launch<StackDoubles>(
      "laplace::engine::assemble_latent_rows", M, m.latent.n_groups,
      latent_inner_doubles(S::KC, M.n_local(), M.width, S::want_g, S::want_h),
      M.n_local() <= row_stack_local_capacity && M.width <= latent_entry_capacity, N, body, "assemble_row_model");
  Kokkos::Experimental::contribute(acc, sv);
}

// The row kernels of a latent-class model of distrib D (a finite_mixture_distrib whose K is the model's)
template <class D>
void assemble_latent(const row_model& m, const D& instance, const Kokkos::View<const double*, row_model_view::mem>& x,
                     row_quantity q, const row_model_view::dview& acc) {
  if constexpr (!latent_mixture_distrib<D>) {
    (void)instance, (void)x, (void)q, (void)acc;
    throw std::invalid_argument("assemble_row_model: a latent class per group needs a finite_mixture_distrib");
  } else {
    if (D::n_components != m.latent.n_classes)
      throw std::invalid_argument("assemble_row_model: the mixture's components are not the model's latent_classes");
    switch (q) {
      case row_quantity::value: assemble_latent_rows<D, row_quantity::value>(m, instance, x, acc); break;
      case row_quantity::gradient: assemble_latent_rows<D, row_quantity::gradient>(m, instance, x, acc); break;
      case row_quantity::observed_information:
        assemble_latent_rows<D, row_quantity::observed_information>(m, instance, x, acc);
        break;
      case row_quantity::complete_data_information:
        assemble_latent_rows<D, row_quantity::complete_data_information>(m, instance, x, acc);
        break;
      case row_quantity::expected_information:
        throw std::invalid_argument("assemble_row_model: the expected information of a latent class per group is not "
                                    "in this version");
    }
  }
}

}  // namespace laplace::engine::detail_latent
