#pragma once

// The device data and the build checks of a latent class per group (row_reduction_kind::log_sum_exp): every unit's
// distrib is a finite_mixture_distrib of K components, and the class is drawn once per group of the first grouping,
// so that each group contributes F_g = log sum_k pi_k(u_g) prod_{i in g} f(y_i; theta_ik)^{w_i}. Included by
// row_model.hpp; the passes are in detail/latent_class_passes.hpp.

#include <laplace/core/config.hpp>

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace laplace::engine::detail_latent {

using mem = Kokkos::DefaultExecutionSpace::memory_space;

// the design entries of a unit that the passes hold on the thread's stack; above it they take the scratch route
inline constexpr int latent_entry_capacity = 64;

inline constexpr int latent_class_predictor_capacity = 4;  // the most linear predictors one class may reach

// The design entries of one unit that a contraction reads: slot, direction and value
struct latent_entries {
  double* value;
  int* slot;
  int* direction;
};

// Doubles of latent_entries for a unit of `width` entries: a weight's entry may feed all the KC - 1 weights
LAPLACE_HD constexpr std::size_t latent_entry_doubles(int KC, int width) {
  return 2 * static_cast<std::size_t>(KC - 1) * static_cast<std::size_t>(width);
}

// latent_entries over latent_entry_doubles(KC, width) doubles at ws
LAPLACE_HD latent_entries latent_entry_space(double* ws, int KC, int width) {
  int* const slot = reinterpret_cast<int*>(ws + (KC - 1) * width);
  return {ws, slot, slot + (KC - 1) * width};
}

// Doubles of the workspace of one group in an inner pass; G_k and Gbar with want_g, the information and the entries with want_h
LAPLACE_HD constexpr std::size_t latent_inner_doubles(int KC, int L, int width, bool want_g, bool want_h) {
  const std::size_t l = static_cast<std::size_t>(L);
  return l + (want_g ? (static_cast<std::size_t>(KC) + 1) * l : 0) +
         (want_h ? l * (l + 1) / 2 + latent_entry_doubles(KC, width) : 0);
}

// n_classes: K (0 without a latent class); group_block: n_groups + 1 offsets, the blocks of group g are
// [group_block(g), group_block(g + 1)) (the units are sorted by group and a block never spans two groups).
struct latent_view {
  int n_classes = 0;
  int n_groups = 0;
  Kokkos::View<int*, mem> group_block;
  // what class k reads: direction(k, r) is the direction (0 .. n_directions - 1) of linear predictor r among those of class k, -1 when no
  // parameter of the class reaches it; bit j of node_mask(k): node j is on the way from the class's parameters to its predictors.
  // n_directions: the largest number of predictors of a class, the size the passes run at.
  int n_directions = 0;
  Kokkos::View<int**, Kokkos::LayoutRight, mem> direction;
  Kokkos::View<unsigned*, mem> node_mask;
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
  const int Q = A0 / K;
  const int nn = static_cast<int>(s.nodes.size());
  Kokkos::View<int**, Kokkos::LayoutRight, Kokkos::HostSpace> hdir("latent_direction", K, R);
  Kokkos::View<unsigned*, Kokkos::HostSpace> hmask("latent_node_mask", K);
  int max_dir = 0;
  for (int k = 0; k < K; ++k) {
    std::vector<bool> pred(static_cast<std::size_t>(R), false);
    unsigned mask = 0u;
    for (int j = 0; j < Q; ++j) {
      const int v = s.param_value[k * Q + j];
      if (v < R) pred[static_cast<std::size_t>(v)] = true;
      else mask |= 1u << (v - R);
    }
    // every node input has a smaller value index, so one pass from the last node to the first closes the set
    for (int j = nn - 1; j >= 0; --j) {
      if (!((mask >> j) & 1u)) continue;
      const auto& nd = s.nodes[static_cast<std::size_t>(j)];
      if (nd.kind == pointwise_node_kind::formula) {
        for (int inp : s.formulas[static_cast<std::size_t>(nd.formula)].input) {
          if (inp < R) pred[static_cast<std::size_t>(inp)] = true;
          else mask |= 1u << (inp - R);
        }
      } else {
        for (int p = 0; p < nd.n_inputs(); ++p) {
          const int inp = nd.input[p];
          if (inp < R) pred[static_cast<std::size_t>(inp)] = true;
          else mask |= 1u << (inp - R);
        }
      }
    }
    int count = 0;
    for (int r = 0; r < R; ++r) hdir(k, r) = pred[static_cast<std::size_t>(r)] ? count++ : -1;
    if (count > latent_class_predictor_capacity)
      refuse_latent("class " + std::to_string(k) + " reads " + std::to_string(count) +
                    " linear predictors: at most " + std::to_string(latent_class_predictor_capacity) +
                    " in this version");
    if (count > max_dir) max_dir = count;
    hmask(k) = mask;
  }
  lv.n_directions = max_dir > 0 ? max_dir : 1;
  // a formula compiled directly over the R predictors is then read in its own layout
  if (lv.n_directions == R) {
    for (int k = 0; k < K; ++k)
      for (int r = 0; r < R; ++r)
        if (hdir(k, r) >= 0) hdir(k, r) = r;
  }
  lv.direction = Kokkos::create_mirror_view_and_copy(mem(), hdir);
  lv.node_mask = Kokkos::create_mirror_view_and_copy(mem(), hmask);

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
