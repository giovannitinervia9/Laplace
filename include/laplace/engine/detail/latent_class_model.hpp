#pragma once

// The device data and the build checks of a latent class per group (row_reduction_kind::log_sum_exp): every unit's
// distrib is a finite_mixture_distrib of K components, and the class is drawn once per group of the first grouping,
// so that each group contributes F_g = log sum_k pi_k(u_g) prod_{i in g} f(y_i; theta_ik)^{w_i}. Included by
// row_model.hpp; the passes are in detail/latent_class_passes.hpp.

#include <Kokkos_Core.hpp>

#include <stdexcept>
#include <string>
#include <vector>

namespace laplace::engine::detail_latent {

using mem = Kokkos::DefaultExecutionSpace::memory_space;

// the most design entries of a unit the outer passes take (their per-unit list lives on the stack)
inline constexpr int latent_entry_capacity = 64;

// n_classes: K (0 without a latent class); group_block: n_groups + 1 offsets, the blocks of group g are
// [group_block(g), group_block(g + 1)) (the units are sorted by group and a block never spans two groups).
struct latent_view {
  int n_classes = 0;
  int n_groups = 0;
  Kokkos::View<int*, mem> group_block;
};

[[noreturn]] inline void refuse_latent(const std::string& why) {
  throw std::invalid_argument("build_row_model: a latent class per group (row_reduction_kind::log_sum_exp): " + why);
}

// The checks that do not need the built view, and the blocks of each group. P: the distrib's parameters; R: the
// linear predictors; order: the unit at each sorted position; bb: the first sorted position of each block.
template <class Spec>
latent_view build_latent_view(const Spec& s, const std::vector<int>& order, const std::vector<int>& bb, int P, int R) {
  const int K = s.latent_classes;
  if (K < 2 || K > 6) refuse_latent("latent_classes must be 2 to 6");
  const int A0 = P - (K - 1);  // the first weight coordinate (mix_alr) among the distrib's parameters
  if (A0 < K || A0 % K != 0)
    refuse_latent("the distrib's parameters are not K components and K - 1 weights (a finite_mixture_distrib of "
                  "latent_classes components)");
  if (s.group.empty() || !s.crossed.empty())
    refuse_latent("the class is drawn once per group of the first grouping: give row_model_spec::group and no "
                  "crossed grouping");
  if (s.response_value >= 0) refuse_latent("a response through a node is not in this version");
  for (const auto& nd : s.nodes)
    if (nd.kind == pointwise_node_kind::smooth_of_value) refuse_latent("a smooth_of_value node is not in this version");
  const int n = static_cast<int>(order.size());
  // the weights are read at the first unit of each group: their predictors must not vary within a group
  for (int j = A0; j < P; ++j) {
    const int r = s.param_value[j];
    if (r < 0 || r >= R) refuse_latent("a weight coordinate (mix_alr) must be fed by a linear predictor");
    for (int i = 1; i < n; ++i) {
      const int u = order[i], v = order[i - 1];
      if (s.group[u] != s.group[v]) continue;
      if (!s.offset.empty() && !s.offset[r].empty() && s.offset[r][u] != s.offset[r][v])
        refuse_latent("the offset of a weight's predictor varies within a group");
      for (const auto& d : s.design) {
        if (d.predictor != r) continue;
        for (int e = 0; e < d.width; ++e) {
          const std::size_t pu = static_cast<std::size_t>(u) * d.width + e, pv = static_cast<std::size_t>(v) * d.width + e;
          if (d.coefficient[pu] != d.coefficient[pv] || d.value[pu] != d.value[pv])
            refuse_latent("the design of a weight's predictor varies within a group");
        }
      }
    }
  }
  latent_view lv;
  lv.n_classes = K, lv.n_groups = s.n_groups;
  Kokkos::View<int*, Kokkos::HostSpace> h("latent_group_block", s.n_groups + 1);
  const int nb = static_cast<int>(bb.size());
  int b = 0;
  for (int g = 0; g < s.n_groups; ++g) {
    h(g) = b;
    while (b < nb && s.group[order[bb[b]]] == g) ++b;
  }
  h(s.n_groups) = b;
  lv.group_block = Kokkos::create_mirror_view_and_copy(mem(), h);
  return lv;
}

}  // namespace laplace::engine::detail_latent
