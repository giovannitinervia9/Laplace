#pragma once

// The reduction of a row model's units and, for a recursion, its data: the series partition and order, the step,
// and the device view that the recursion's passes read (detail/recursion_passes.hpp). Included by row_model.hpp.

#include <Kokkos_Core.hpp>

#include <laplace/core/config.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_nodes_recursion
 * \brief How a model combines its units into the objective.
 *
 * `sum`: a contribution per unit, summed (every model without a recursion). `recursion`: the units of each series
 * are linked by a recursive step (row_recursion). `weighted_sum` and `log_sum_exp` are declared and refused.
 * \see row_reduction, row_recursion, \ref engine_nodes_recursion
 */
enum class row_reduction_kind : int { sum = 0, recursion = 1, weighted_sum = 2, log_sum_exp = 3 };

/**
 * \ingroup engine_nodes_recursion
 * \brief The start of a recursion's state at the first unit of every series.
 *
 * `stationary`: the fixed point of the step at zero input, \f$z_1 = 0\f$ with the step's level held at zero.
 * `free`: reads `row_recursion::start_slot` in the block of the series' first unit.
 * `given`: reads `row_recursion::start_given`.
 * \see row_recursion, \ref engine_nodes_recursion
 */
enum class row_recursion_start : int { stationary = 0, free = 1, given = 2 };

/**
 * \ingroup engine_nodes_recursion
 * \brief The matrix in the space of a unit's leaves that the information of a recursive model reads.
 *
 * `full`: the full observed leaf matrix (used by row_quantity::observed_information; refused if passed to
 * `row_recursion::expected`). `expected_given_past`: the distrib's expected information at the predictors the
 * recursion produced, with no adjoint term (selected for row_quantity::expected_information). `gauss_newton` and
 * `complete_data` are declared and refused.
 * \see row_recursion, \ref engine_nodes_recursion
 */
enum class row_leaf_matrix : int { full = 0, gauss_newton = 1, expected_given_past = 2, complete_data = 3 };

/**
 * \ingroup engine_nodes_recursion
 * \brief A recursion on a chain: the series, the order within each series and the step.
 *
 * The state \f$z_t\f$ of a series is added to the linear predictor \f$G =\f$ `state_predictor` at unit \f$t\f$ and
 * moves by \f$z_{t+1} = \Phi(z_t, u_t, \kappa_t, \xi_t)\f$, with \f$u_t = \partial\ell_t/\partial\eta_G\f$ the score
 * of the unit's log-density in predictor \f$G\f$ and \f$(\kappa_t, \xi_t)\f$ the values named by `step_value`.
 * With `level_slot` >= 0 the step adds the level \f$\omega_t\f$, the coordinate of that slot in the unit's block.
 * With `step` = 1 (`gas_pq`), `score_lags` is \f$p\f$ and `state_lags` is \f$q\f$ (each 1 to 4), the state is a vector
 * of \f$S = \max(p, q)\f$ numbers whose first enters \f$G\f$, and the step reads its \f$p + q\f$ coordinates
 * \f$(\kappa_1, \dots, \kappa_p, \xi_1, \dots, \xi_q)\f$ from `step_slot` (gas_pq_step_type), leaving `step_value` empty.
 * \see row_reduction, gas_step_type, gas_pq_step_type, \ref engine_nodes_recursion
 */
struct row_recursion {
  std::vector<int> series;      ///< series of each unit in \f$[0, S)\f$
  std::vector<double> order;    ///< position of each unit in its series, strictly increasing within a series
  int lag = 1;                  ///< the lag of the state; only 1
  int step = 0;                 ///< the step type (recursion_step_kind): 0 `gas`, 1 `gas_pq`
  int state_predictor = -1;     ///< \f$G\f$: the linear predictor the state enters, with coefficient 1
  std::vector<int> step_value;  ///< `gas`: the values feeding \f$\kappa\f$, \f$\xi\f$; empty with `gas_pq`
  double score_power = 0.0;     ///< \f$d\f$ of the score \f$\mathcal{I}_{GG}^{-d}\nabla_G\ell\f$, any finite real; 0 by default
  row_recursion_start start = row_recursion_start::stationary;      ///< the start of the state
  row_leaf_matrix expected = row_leaf_matrix::expected_given_past;  ///< what the expected information computes
  bool force_union = false;  ///< take the route of series that cross a grouping on a model where none does (for tests)
  int start_slot = -1;              ///< free start: the local slot whose coordinate is \f$z_1\f$, read in the block of the series' first unit
  std::vector<double> start_given;  ///< given start: \f$z_1\f$ of each series, one finite entry per series
  int level_slot = -1;              ///< the step's level \f$\omega\f$: the local slot read at every unit, added to the step; -1 holds it at 0
  int score_lags = 1;               ///< gas_pq: \f$p\f$, the lags of the score, 1 to 4
  int state_lags = 1;               ///< gas_pq: \f$q\f$, the lags of the state, 1 to 4
  std::vector<int> step_slot;       ///< gas_pq: \f$p + q\f$ local slots, \f$\kappa_1 .. \kappa_p\f$ then \f$\xi_1 .. \xi_q\f$
};

/**
 * \ingroup engine_nodes_recursion
 * \brief The reduction of a row model: its kind and, for a recursion, the recursion's data.
 * \see row_reduction_kind, row_recursion, row_model_spec, \ref engine_nodes_recursion
 */
struct row_reduction {
  row_reduction_kind kind = row_reduction_kind::sum;  ///< `sum`: the fields below are ignored
  row_recursion recursion;                            ///< read when `kind` is `recursion`
};

namespace detail_recursion {

using mem = Kokkos::DefaultExecutionSpace::memory_space;

// The device data of a recursion. units lists the sorted positions of the units series by series, each series in
// its order (series_begin, S + 1 offsets); block_of is the block of each sorted position. store holds, per sorted
// position, z_t (0), p_t = dPhi/dq (1 .. E + 1), the score l_z (E + 2), lambda_{t+1} (E + 3) and the row Z_t over
// the block's L local slots (E + 4 ..), E the linear predictors.
// crossed: some grouping varies within a series (or force_union), and pass D runs per series over the series' slot
// set S_s, the sorted global indices met by its units' blocks: slots (S_s concatenated, slot_begin S + 1 offsets),
// unit_slot (sorted position x L: local slot -> position in S_s, -1 for a slot left unused), pair_position (the
// information position of the pair (r, c), r >= c, of S_s at pair_begin(s) + r(r + 1)/2 + c), max_slots (max |S_s|).
// start, start_slot, level_slot and start_given hold the recursion's start kind, the start and level local slots, and
// the given z_1 per series.
// With gas_pq the store's row of a unit is laid out by recursion_store_columns (z_t (S), P_t (S x NQ), l_z,
// lambda_{t+1} (S), Z_t (S x L)), which reduces to the scalar layout at S = 1 and NQ = E + 1.
struct recursion_view {
  int n_series = 0;  // 0: no recursion
  int step = 0, state_predictor = 0;
  double score_power = 0.0;
  int step_value[2] = {0, 0};
  int start = 0;          // row_recursion_start as an int
  int start_slot = -1;    // free start: local slot of z_1
  int level_slot = -1;    // the level's local slot, or -1
  int score_lags = 1, state_lags = 1, n_states = 1;  // gas_pq: p, q, S = max(p, q); 1, 1, 1 with gas
  int n_step_slots = 0;                               // gas_pq: p + q
  int step_slot[8] = {0, 0, 0, 0, 0, 0, 0, 0};        // gas_pq: the local slots of kappa_1 .. kappa_p, xi_1 .. xi_q
  Kokkos::View<double*, mem> start_given;  // given start: z_1 per series (empty otherwise)
  int stride = 0;
  bool crossed = false;
  int max_slots = 0;
  Kokkos::View<int*, mem> series_begin, units, block_of;
  Kokkos::View<double**, Kokkos::LayoutRight, mem> store;
  Kokkos::View<int*, mem> slot_begin, slots, pair_position;
  Kokkos::View<std::size_t*, mem> pair_begin;
  Kokkos::View<int**, Kokkos::LayoutRight, mem> unit_slot;
};

// The host copies of a recursion's series, for build_row_model: offsets (S + 1), the sorted positions series by
// series, and the block of each sorted position.
struct recursion_series {
  std::vector<int> begin, units, block;
};

// Doubles of pass D's arrays on the crossed route for m series slots and L local slots: xl (L), gl, T, Z (m each),
// the design rows over S_s (E m) and, with the information, Hl (m(m + 1)/2)
LAPLACE_HD constexpr int recursion_series_doubles(int m, int L, int E, bool want_h) {
  return L + m * (3 + E) + (want_h ? m * (m + 1) / 2 : 0);
}

// The store's columns with a vector state: S states, NQ = E + S + n_theta leaves, L local slots (or the largest series
// slot set on the crossed route, where Z is not stored). At S = 1 and NQ = E + 1 they are the scalar passes' columns.
struct recursion_store_columns {
  int S = 1, NQ = 1, L = 0;
  int z = 0, P = 0, lz = 0, lam = 0, Z = 0, total = 0;
  LAPLACE_HD recursion_store_columns(int E, int n_states, int n_theta, int n_local)
      : S(n_states), NQ(E + n_states + n_theta), L(n_local) {
    z = 0;
    P = S;
    lz = P + S * NQ;
    lam = lz + 1;
    Z = lam + S;
    total = Z + S * L;
  }
};

// Doubles of the vector pass D's arrays on the crossed route for m series slots, L local slots, E predictors, S states
// and n_theta step coordinates: xl (L), gl, T (m each), the rows of the design and of theta over S_s ((E + n_theta) m),
// Z (S m) and, with the information, Hl (m(m + 1)/2)
LAPLACE_HD constexpr int recursion_vector_series_doubles(int m, int L, int E, int S, int n_theta, bool want_h) {
  return L + m * (2 + E + n_theta + S) + (want_h ? m * (m + 1) / 2 : 0);
}

inline void refuse_recursion(const std::string& why) {
  throw std::invalid_argument("build_row_model: recursion: " + why);
}

// The checks and the device data of a recursion, called by build_row_model once the units are sorted and blocked.
// gr: the groupings (each with a group per unit); order: the unit at each sorted position; bb, be: the blocks.
template <class Spec, class Grouping>
recursion_view build_recursion_view(const Spec& s, const std::vector<Grouping>& gr, const std::vector<int>& order,
                                    const std::vector<int>& bb, const std::vector<int>& be, int n_values, int L,
                                    recursion_series& host) {
  recursion_view rv;
  const row_reduction& red = s.reduction;
  if (red.kind == row_reduction_kind::sum) return rv;
  if (red.kind != row_reduction_kind::recursion) refuse_recursion("weighted_sum and log_sum_exp are not in this version");
  const row_recursion& c = red.recursion;
  const int n = static_cast<int>(order.size());
  const int R = s.n_predictors;
  if (static_cast<int>(c.series.size()) != n || static_cast<int>(c.order.size()) != n)
    refuse_recursion("series and order need one entry per unit");
  if (c.lag != 1) refuse_recursion("only lag 1 is in this version");
  if (c.state_predictor < 0 || c.state_predictor >= R) refuse_recursion("state_predictor must name a linear predictor");
  if (!std::isfinite(c.score_power)) refuse_recursion("score_power must be finite");
  if (c.start != row_recursion_start::stationary && c.start != row_recursion_start::free &&
      c.start != row_recursion_start::given)
    refuse_recursion("start must be stationary, free or given");
  if (c.start == row_recursion_start::stationary) {
    if (c.start_slot != -1) refuse_recursion("start_slot is read only by the free start");
    if (!c.start_given.empty()) refuse_recursion("start_given is read only by the given start");
    if (c.level_slot != -1)
      refuse_recursion("with the stationary start the level is an intercept on the state's predictor "
                       "(omega = level x (1 - xi)): put the intercept in its design and leave level_slot at -1");
  } else if (c.start == row_recursion_start::free) {
    if (c.start_slot < 0 || c.start_slot >= L) refuse_recursion("start_slot must name a local slot");
    if (!c.start_given.empty()) refuse_recursion("start_given is read only by the given start");
  } else {
    if (c.start_slot != -1) refuse_recursion("start_slot is read only by the free start");
  }
  if (c.level_slot < -1 || c.level_slot >= L) refuse_recursion("level_slot must be -1 or name a local slot");
  if (c.step != 0 && c.step != 1) refuse_recursion("the step must be gas or gas_pq (recursion_step_kind)");
  if (c.step == 0) {
    if (c.step_value.size() != 2) refuse_recursion("gas reads two step values (kappa, xi)");
    for (int v : c.step_value)
      if (v < 0 || v >= n_values) refuse_recursion("a step value must name a value of the model");
    if (!c.step_slot.empty()) refuse_recursion("step_slot is read only by gas_pq");
    if (c.score_lags != 1 || c.state_lags != 1) refuse_recursion("score_lags and state_lags are read only by gas_pq");
  } else {
    if (c.score_lags < 1 || c.score_lags > 4 || c.state_lags < 1 || c.state_lags > 4)
      refuse_recursion("score_lags and state_lags must be 1 to 4");
    if (!c.step_value.empty()) refuse_recursion("gas_pq reads its coordinates from step_slot: leave step_value empty");
    if (static_cast<int>(c.step_slot.size()) != c.score_lags + c.state_lags)
      refuse_recursion("step_slot needs score_lags + state_lags local slots");
    for (int sl : c.step_slot)
      if (sl < 0 || sl >= L) refuse_recursion("a step slot must name a local slot");
  }
  if (c.expected != row_leaf_matrix::expected_given_past)
    refuse_recursion("the expected information is expected_given_past; gauss_newton and complete_data are not in this "
                     "version");
  if (!s.weight.empty()) refuse_recursion("unit weights are not in this version");
  if (s.response_value >= 0) refuse_recursion("a response through a node is not in this version");
  for (const auto& nd : s.nodes)
    if (static_cast<int>(nd.kind) == 2) refuse_recursion("a smooth_of_value node is not in this version");  // pointwise_node_kind::smooth_of_value
  if (R > 4) refuse_recursion("at most 4 linear predictors in this version");
  if (L > 32) refuse_recursion("at most 32 local slots in this version");
  int S = 0;
  for (int k : c.series) {
    if (k < 0) refuse_recursion("a series index below 0");
    S = std::max(S, k + 1);
  }
  if (c.start == row_recursion_start::given) {
    if (static_cast<int>(c.start_given.size()) != S) refuse_recursion("start_given needs one entry per series");
    for (double v : c.start_given)
      if (!std::isfinite(v)) refuse_recursion("start_given must be finite");
  }
  std::vector<int> pos(n);
  for (int p = 0; p < n; ++p) pos[order[p]] = p;
  std::vector<std::vector<int>> members(S);
  for (int i = 0; i < n; ++i) members[c.series[i]].push_back(i);
  std::vector<int> sb(S + 1, 0), units;
  units.reserve(n);
  bool crossed = c.force_union;
  for (int k = 0; k < S; ++k) {
    auto& u = members[k];
    std::stable_sort(u.begin(), u.end(), [&](int a, int b) { return c.order[a] < c.order[b]; });
    for (std::size_t t = 0; t < u.size(); ++t) {
      if (t > 0 && !(c.order[u[t - 1]] < c.order[u[t]])) refuse_recursion("two units of a series share an order");
      for (const auto& g : gr) crossed = crossed || g.group[u[t]] != g.group[u[0]];
      units.push_back(pos[u[t]]);
    }
    sb[k + 1] = static_cast<int>(units.size());
  }
  std::vector<int> blk(n);
  for (std::size_t b = 0; b < bb.size(); ++b)
    for (int p = bb[b]; p < be[b]; ++p) blk[p] = static_cast<int>(b);
  auto to_dev = [](const std::vector<int>& a, const char* name) {
    Kokkos::View<int*, Kokkos::HostSpace> h(name, a.size());
    for (std::size_t k = 0; k < a.size(); ++k) h(k) = a[k];
    return Kokkos::create_mirror_view_and_copy(mem(), h);
  };
  rv.n_series = S;
  rv.step = c.step;
  rv.state_predictor = c.state_predictor;
  rv.score_power = c.score_power;
  if (c.step == 0) {
    rv.step_value[0] = c.step_value[0], rv.step_value[1] = c.step_value[1];
  } else {
    rv.score_lags = c.score_lags;
    rv.state_lags = c.state_lags;
    rv.n_states = std::max(c.score_lags, c.state_lags);
    rv.n_step_slots = c.score_lags + c.state_lags;
    for (int k = 0; k < rv.n_step_slots; ++k) rv.step_slot[k] = c.step_slot[k];
  }
  rv.start = static_cast<int>(c.start);
  rv.start_slot = c.start_slot;
  rv.level_slot = c.level_slot;
  if (c.start == row_recursion_start::given) {
    Kokkos::View<double*, Kokkos::HostSpace> h("laplace::engine::recursion_start_given", c.start_given.size());
    for (std::size_t k = 0; k < c.start_given.size(); ++k) h(k) = c.start_given[k];
    rv.start_given = Kokkos::create_mirror_view_and_copy(mem(), h);
  }
  rv.series_begin = to_dev(sb, "laplace::engine::series_begin");
  rv.units = to_dev(units, "laplace::engine::series_units");
  rv.block_of = to_dev(blk, "laplace::engine::block_of");
  rv.stride = recursion_store_columns(R, rv.n_states, rv.n_step_slots, L).total;
  rv.store = Kokkos::View<double**, Kokkos::LayoutRight, mem>("laplace::engine::recursion_store", n, rv.stride);
  rv.crossed = crossed;
  host.begin = sb, host.units = units, host.block = blk;
  return rv;
}

// The slot set S_s of every series: the sorted global indices of the slots of its units' blocks. gi: blocks x L,
// the global index of each local slot of each block, -1 for a slot left unused.
inline std::vector<std::vector<int>> series_slot_sets(const recursion_series& h, const std::vector<int>& gi, int L) {
  const int S = static_cast<int>(h.begin.size()) - 1;
  std::vector<std::vector<int>> sets(S);
  for (int k = 0; k < S; ++k) {
    auto& a = sets[k];
    int last = -1;
    for (int j = h.begin[k]; j < h.begin[k + 1]; ++j) {
      const int b = h.block[h.units[j]];
      if (b == last) continue;
      last = b;
      for (int t = 0; t < L; ++t)
        if (gi[static_cast<std::size_t>(b) * L + t] >= 0) a.push_back(gi[static_cast<std::size_t>(b) * L + t]);
    }
    std::sort(a.begin(), a.end());
    a.erase(std::unique(a.begin(), a.end()), a.end());
  }
  return sets;
}

// The crossed route's device data from the slot sets and the numbered pairs (where: (column, row) -> position,
// column <= row; it holds every pair of every S_s).
inline void attach_series_slots(recursion_view& rv, const recursion_series& h, const std::vector<std::vector<int>>& sets,
                                const std::vector<int>& gi, int L, const std::map<std::pair<int, int>, int>& where) {
  const int S = static_cast<int>(sets.size());
  const int n = static_cast<int>(h.block.size());
  Kokkos::View<int*, Kokkos::HostSpace> sb("laplace::engine::series_slot_begin", S + 1);
  Kokkos::View<std::size_t*, Kokkos::HostSpace> pb("laplace::engine::series_pair_begin", S + 1);
  sb(0) = 0, pb(0) = 0;
  int ms = 0;
  for (int k = 0; k < S; ++k) {
    const int m = static_cast<int>(sets[k].size());
    ms = std::max(ms, m);
    sb(k + 1) = sb(k) + m;
    pb(k + 1) = pb(k) + static_cast<std::size_t>(m) * (m + 1) / 2;
  }
  Kokkos::View<int*, Kokkos::HostSpace> sl("laplace::engine::series_slots", std::max(sb(S), 1));
  Kokkos::View<int*, Kokkos::HostSpace> pp("laplace::engine::series_pair_position", std::max<std::size_t>(pb(S), 1));
  Kokkos::View<int**, Kokkos::LayoutRight, Kokkos::HostSpace> us("laplace::engine::unit_series_slot", std::max(n, 1),
                                                                 std::max(L, 1));
  for (int k = 0; k < S; ++k) {
    const auto& a = sets[k];
    const int m = static_cast<int>(a.size());
    for (int r = 0; r < m; ++r) {
      sl(sb(k) + r) = a[r];
      for (int c = 0; c <= r; ++c) pp(pb(k) + static_cast<std::size_t>(r) * (r + 1) / 2 + c) = where.at(std::make_pair(a[c], a[r]));
    }
    for (int j = h.begin[k]; j < h.begin[k + 1]; ++j) {
      const int i = h.units[j];
      const int b = h.block[i];
      for (int t = 0; t < L; ++t) {
        const int g = gi[static_cast<std::size_t>(b) * L + t];
        us(i, t) = g < 0 ? -1 : static_cast<int>(std::lower_bound(a.begin(), a.end(), g) - a.begin());
      }
    }
  }
  rv.max_slots = ms;
  rv.slot_begin = Kokkos::create_mirror_view_and_copy(mem(), sb);
  rv.slots = Kokkos::create_mirror_view_and_copy(mem(), sl);
  rv.pair_begin = Kokkos::create_mirror_view_and_copy(mem(), pb);
  rv.pair_position = Kokkos::create_mirror_view_and_copy(mem(), pp);
  rv.unit_slot = Kokkos::create_mirror_view_and_copy(mem(), us);
}

}  // namespace detail_recursion

}  // namespace laplace::engine
