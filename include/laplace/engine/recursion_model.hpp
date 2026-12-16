#pragma once

// The reduction of a row model's units and, for a recursion, its data: the series partition and order, the step,
// and the device view that the recursion's passes read (detail/recursion_passes.hpp). Included by row_model.hpp.

#include <Kokkos_Core.hpp>

#include <algorithm>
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
 * `free` and `given` are declared and refused.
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
 * \see row_reduction, gas_step_type, \ref engine_nodes_recursion
 */
struct row_recursion {
  std::vector<int> series;      ///< series of each unit in \f$[0, S)\f$
  std::vector<double> order;    ///< position of each unit in its series, strictly increasing within a series
  int lag = 1;                  ///< the lag of the state; only 1
  int step = 0;                 ///< the step type (recursion_step_kind): 0, `gas`
  int state_predictor = -1;     ///< \f$G\f$: the linear predictor the state enters, with coefficient 1
  std::vector<int> step_value;  ///< the values feeding the step's coordinate inputs (`gas`: \f$\kappa\f$, \f$\xi\f$)
  double score_power = 0.0;     ///< \f$d\f$ of the score \f$\mathcal{I}^{-d}\nabla\ell\f$; only 0
  row_recursion_start start = row_recursion_start::stationary;      ///< the start of the state
  row_leaf_matrix expected = row_leaf_matrix::expected_given_past;  ///< what the expected information computes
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
struct recursion_view {
  int n_series = 0;  // 0: no recursion
  int step = 0, state_predictor = 0;
  int step_value[2] = {0, 0};
  int stride = 0;
  Kokkos::View<int*, mem> series_begin, units, block_of;
  Kokkos::View<double**, Kokkos::LayoutRight, mem> store;
};

inline void refuse_recursion(const std::string& why) {
  throw std::invalid_argument("build_row_model: recursion: " + why);
}

// The checks and the device data of a recursion, called by build_row_model once the units are sorted and blocked.
// gr: the groupings (each with a group per unit); order: the unit at each sorted position; bb, be: the blocks.
template <class Spec, class Grouping>
recursion_view build_recursion_view(const Spec& s, const std::vector<Grouping>& gr, const std::vector<int>& order,
                                    const std::vector<int>& bb, const std::vector<int>& be, int n_values, int L) {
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
  if (c.step != 0) refuse_recursion("the step must be gas (recursion_step_kind::gas)");
  if (c.state_predictor < 0 || c.state_predictor >= R) refuse_recursion("state_predictor must name a linear predictor");
  if (c.step_value.size() != 2) refuse_recursion("gas reads two step values (kappa, xi)");
  for (int v : c.step_value)
    if (v < 0 || v >= n_values) refuse_recursion("a step value must name a value of the model");
  if (c.score_power != 0.0) refuse_recursion("a scaled score (score_power != 0) is not in this version");
  if (c.start != row_recursion_start::stationary) refuse_recursion("only the stationary start is in this version");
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
  std::vector<int> pos(n);
  for (int p = 0; p < n; ++p) pos[order[p]] = p;
  std::vector<std::vector<int>> members(S);
  for (int i = 0; i < n; ++i) members[c.series[i]].push_back(i);
  std::vector<int> sb(S + 1, 0), units;
  units.reserve(n);
  for (int k = 0; k < S; ++k) {
    auto& u = members[k];
    std::stable_sort(u.begin(), u.end(), [&](int a, int b) { return c.order[a] < c.order[b]; });
    for (std::size_t t = 0; t < u.size(); ++t) {
      if (t > 0 && !(c.order[u[t - 1]] < c.order[u[t]])) refuse_recursion("two units of a series share an order");
      for (const auto& g : gr)
        if (g.group[u[t]] != g.group[u[0]])
          refuse_recursion("a grouping varies within a series (a grouping that crosses the series is not in this "
                           "version)");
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
  rv.step_value[0] = c.step_value[0], rv.step_value[1] = c.step_value[1];
  rv.series_begin = to_dev(sb, "laplace::engine::series_begin");
  rv.units = to_dev(units, "laplace::engine::series_units");
  rv.block_of = to_dev(blk, "laplace::engine::block_of");
  rv.stride = R + 4 + L;
  rv.store = Kokkos::View<double**, Kokkos::LayoutRight, mem>("laplace::engine::recursion_store", n, rv.stride);
  return rv;
}

}  // namespace detail_recursion

}  // namespace laplace::engine
