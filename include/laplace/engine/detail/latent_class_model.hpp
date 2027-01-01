#pragma once

// The device data of a latent class per group (row_reduction_kind::log_sum_exp): every unit's distrib is a
// finite_mixture_distrib of K components, and the class is drawn once per group of the first grouping, so that each
// group contributes F_g = log sum_k pi_k(u_g) prod_{i in g} f(y_i; theta_ik)^{w_i}. Included by row_model.hpp; the
// checks and the building of the data are in src/engine/build_row_model.cpp, the passes in detail/latent_class_passes.hpp.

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

}  // namespace laplace::engine::detail_latent
