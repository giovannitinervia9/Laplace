#pragma once

// The row kernels of a latent class per group (row_reduction_kind::log_sum_exp; model in detail/latent_class_model.hpp).
// Group g contributes -F_g to the objective, F_g = LSE_k A_k, A_k = log pi_k(u_g) + sum_{i in g} w_i l_ik, with
// l_ik the log-density of component k at unit i and u_g the weights' coordinates at the group's first unit. With
// p_k = exp(A_k - F_g) the posterior of class k, G_k = -grad A_k over the group's local slots and Gbar = sum_k p_k G_k:
//   gradient    sum_k p_k G_k
//   information sum_k p_k (-hess A_k) - sum_k p_k (G_k - Gbar)(G_k - Gbar)'
//   complete-data information sum_k p_k (-hess A_k) (row_quantity::complete_data_information)
// One thread per group. Sweep 1 over the group's units gives A_k and G_k (the chain rule of each class's tensors);
// sweep 2 gives sum_k p_k (-hess A_k) as one ordinary unit call, since the chain rule from theta to eta is linear in
// the distrib's tensors and class k's tensors sit on component k's parameters: they enter scaled by p_k. The
// posterior comes from the A_k shifted by the largest one, so a nearly certain class loses nothing.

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
  static constexpr int LC = row_stack_local_capacity;
  static constexpr bool want_g = Q != row_quantity::value;
  static constexpr bool want_h = Q == row_quantity::observed_information || Q == row_quantity::complete_data_information;
  static constexpr int NH = want_h ? LC * (LC + 1) / 2 : 1;
};

template <class D, row_quantity Q>
void assemble_latent_rows(const row_model& m, const D& instance,
                          const Kokkos::View<const double*, row_model_view::mem>& x, const row_model_view::dview& acc) {
  using exec = row_model_view::exec;
  using SV = Kokkos::Experimental::ScatterView<double*, typename row_model_view::dview::array_layout, exec>;
  using S = latent_sizes<D, Q>;
  const row_model_view M = m.view;
  const Kokkos::View<int*, mem> gb = m.latent.group_block;
  const int N = M.n_coordinates();
  SV sv(acc);
  Kokkos::parallel_for(
      "laplace::engine::assemble_latent_rows", Kokkos::RangePolicy<exec>(0, m.latent.n_groups),
      KOKKOS_LAMBDA(const int g) {
        const int b0 = gb(g), b1 = gb(g + 1);
        if (b0 == b1) return;
        auto a = sv.access();
        (void)N, (void)instance;
        const int L = M.n_local();
        const int first = M.block_begin(b0);
        double xl[S::LC];
        for (int s = 0; s < L; ++s) xl[s] = x(M.global_index(s, b0));
        double A[S::KC], pi[S::KC], p[S::KC];
        double G[S::KC][S::want_g ? S::LC : 1];
        if constexpr (S::want_g) {
          for (int k = 0; k < S::KC; ++k)
            for (int s = 0; s < L; ++s) G[k][s] = 0.0;
        }
        // sweep 1: A_k and G_k
        for (int b = b0; b < b1; ++b)
          for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
            const double* rec = &M.unit_record(i, 0);
            const double wi = M.has_weight ? M.weight(i) : 1.0;
            double th[S::P + 1];
            alignas(double) unsigned char vb[detail_layer::value_buffer_bytes<1>];
            if constexpr (S::want_g) detail_layer::forward<S::P, 1, false>(M, i, xl, vb, th);
            else detail_layer::forward_values<S::P, false>(M, i, xl, th);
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
                double l1[S::P];
                for (int j = 0; j < S::P; ++j) l1[j] = 0.0;
                for (int j = 0; j < S::QC; ++j) l1[k * S::QC + j] = wi * c1.v[j];
                if (i == first)
                  for (int j = 0; j + 1 < S::KC; ++j) l1[S::A0 + j] = log_weight_d1(k, j, pi);
                detail_layer::row_backward<S::P, row_quantity::gradient, false>(M, i, xl, vb, 1.0, l1, nullptr, G[k],
                                                                                 nullptr);
              }
            }
          }
        int c;
        const double F = math::log_sum_exp_value(S::KC, A, c, p);
        a(0) += -F;
        if constexpr (S::want_g) {
          double gl[S::LC];
          for (int s = 0; s < L; ++s) {
            double t = 0.0;
            for (int k = 0; k < S::KC; ++k) t += p[k] * G[k][s];
            gl[s] = t;
            a(1 + M.global_index(s, b0)) += t;
          }
          if constexpr (S::want_h) {
            double Hl[S::NH], gd[S::LC];
            for (int s = 0; s < L * (L + 1) / 2; ++s) Hl[s] = 0.0;
            for (int s = 0; s < L; ++s) gd[s] = 0.0;  // the gradient of sweep 2, not read
            // sweep 2: sum_k p_k (-hess A_k), the class tensors scaled by p_k
            for (int b = b0; b < b1; ++b)
              for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
                const double* rec = &M.unit_record(i, 0);
                const double wi = M.has_weight ? M.weight(i) : 1.0;
                double th[S::P + 1];
                alignas(double) unsigned char vb[detail_layer::value_buffer_bytes<2>];
                detail_layer::forward<S::P, 2, false>(M, i, xl, vb, th);
                const D d = distrib::distrib_at_unit(instance, th, rec + 1);
                const double y = rec[0];
                double l1[S::P], h[S::P * (S::P + 1) / 2];
                for (int j = 0; j < S::P; ++j) l1[j] = 0.0;
                for (int j = 0; j < S::P * (S::P + 1) / 2; ++j) h[j] = 0.0;
                for (int k = 0; k < S::KC; ++k) {
                  const auto c1 = detail_rows::log_density_d1(d.component[k], y);
                  const auto c2 = detail_rows::log_density_d2(d.component[k], y);
                  const double s = p[k] * wi;
                  for (int j = 0; j < S::QC; ++j) {
                    l1[k * S::QC + j] = s * c1.v[j];
                    for (int t = j; t < S::QC; ++t)
                      h[packed_pair(k * S::QC + j, k * S::QC + t, S::P)] = s * c2.v[packed_pair(j, t, S::QC)];
                  }
                }
                if (i == first)
                  for (int j = 0; j + 1 < S::KC; ++j) {
                    l1[S::A0 + j] = p[j] - pi[j];
                    for (int t = j; t + 1 < S::KC; ++t) h[packed_pair(S::A0 + j, S::A0 + t, S::P)] = log_weight_d2(j, t, pi);
                  }
                detail_layer::row_backward<S::P, row_quantity::observed_information, false>(M, i, xl, vb, 1.0, l1, h, gd,
                                                                                             Hl);
              }
            // the dense part of the observed information: - sum_k p_k (G_k - Gbar)(G_k - Gbar)'; the complete-data
            // information is sweep 2 alone
            if constexpr (Q == row_quantity::observed_information) {
              for (int r = 0; r < L; ++r)
                for (int s = 0; s <= r; ++s) {
                  double t = 0.0;
                  for (int k = 0; k < S::KC; ++k) t += p[k] * (G[k][r] - gl[r]) * (G[k][s] - gl[s]);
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
      });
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
