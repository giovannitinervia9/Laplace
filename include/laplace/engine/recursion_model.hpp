#pragma once

// The reduction of a row model's units and, for a recursion, its data: the series partition and order, the step,
// and the device view that the recursion's passes read (detail/recursion_passes.hpp). Included by row_model.hpp.
// The checks and the building of these data are in src/engine/build_row_model.cpp.

#include <Kokkos_Core.hpp>

#include <laplace/core/config.hpp>
#include <laplace/engine/recursion_step.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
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
 * are linked by a recursive step (row_recursion). `log_sum_exp` gives a latent class per group (row_model_spec::latent_classes, see
 * latent_class_model.hpp); `weighted_sum` is declared and refused.
 * \see row_reduction, row_recursion, \ref engine_nodes_recursion
 */
enum class row_reduction_kind : int { sum = 0, recursion = 1, weighted_sum = 2, log_sum_exp = 3 };

/**
 * \ingroup engine_nodes_recursion
 * \brief The start of a recursion's state at the first unit of every series.
 *
 * `stationary`: the fixed point of the step at zero input, \f$z_1 = 0\f$ with the step's level held at zero; for a
 * hidden Markov chain this is the uniform law on the states, not the stationary law of the chain.
 * `free`: reads `row_recursion::start_slot` in the block of the series' first unit.
 * `given`: reads `row_recursion::start_given`.
 * `stationary_law`: the stationary law of the chain, \f$\pi = \pi \Gamma\f$, a function of the transition coordinates, for
 * `regime` (`step` = 4) with transition probabilities that are constant within a series; refused for the other steps.
 * \see row_recursion, \ref engine_nodes_recursion
 */
enum class row_recursion_start : int { stationary = 0, free = 1, given = 2, stationary_law = 3 };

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
 * \brief Source kind of a term in a `gas_joint` recursion step.
 *
 * `level` reads a filtered level \f$f^{(j)}_t = z_{t, o_j}\f$; `score` reads a driving score \f$u_{t, j}\f$.
 * \see row_recursion_term, row_recursion, \ref engine_nodes_recursion
 */
enum class row_recursion_source : int { level = 0, score = 1 };

/**
 * \ingroup engine_nodes_recursion
 * \brief One coefficient term of a `gas_joint` recursion step.
 *
 * Adds \f$\theta_e \cdot \mathrm{source}\f$ to component \f$o_{\mathrm{target}} + \mathrm{lag} - 1\f$ of the state,
 * where \f$\theta_e\f$ is the coordinate at local slot `slot`.
 * \see row_recursion_source, row_recursion, gas_joint_step_type, \ref engine_nodes_recursion
 */
struct row_recursion_term {
  int target = 0;                                                  ///< the level the term moves, in [0, K)
  row_recursion_source source_kind = row_recursion_source::score;  ///< a level or a score
  int source_index = 0;  ///< a level in [0, K), or a score in [0, K + J) (filtered first, then drivers)
  int lag = 1;           ///< 1 to 8
  int slot = -1;         ///< the local slot of the term's coefficient
};

/**
 * \ingroup engine_nodes_recursion
 * \brief One exogenous covariate term added to a level in a `gas_joint` recursion step.
 *
 * Adds \f$\mathrm{exog}(i, \mathrm{covariate}) \cdot x_{\mathrm{slot}}\f$ to level `level` after the step.
 * \see row_recursion, gas_joint_step_type, \ref engine_nodes_recursion
 */
struct row_recursion_exog_term {
  int level = 0;      ///< the level in [0, K)
  int covariate = 0;  ///< the covariate in [0, n_exog)
  int slot = -1;      ///< the local slot of its coefficient
};

/**
 * \ingroup engine_nodes_recursion
 * \brief One explanatory-variable term of a step coefficient of `gas_pq`, `gas_joint` or `regime`.
 *
 * Adds \f$a_{t,c} \cdot x_{\mathrm{slot}}\f$ to coefficient \f$\theta_{e,t}\f$ of the step, \f$e =\f$ `coefficient` and
 * \f$c =\f$ `covariate`, so that \f$\theta_{e,t} = x_{\mathrm{slot}(e)} + \sum_c a_{t,c} x_{\mathrm{slot}(e,c)}\f$ with
 * \f$\mathrm{slot}(e)\f$ the slot of `row_recursion::step_slot` or of the term. A slot of a grouping gives the
 * coefficient a random effect.
 * \see row_recursion, gas_pq_step_type, gas_joint_step_type, regime_step_type, \ref engine_nodes_recursion
 */
struct row_recursion_coefficient_term {
  int coefficient = 0;  ///< the coefficient: an index of `step_slot` (gas_pq, regime) or of `terms` (gas_joint)
  int covariate = -1;   ///< the covariate in [0, n_coefficient_covariates), or -1 for the constant 1
  int slot = -1;        ///< the local slot of its coordinate
};

/**
 * \ingroup engine_nodes_recursion
 * \brief One explanatory-variable term of the free start of `gas`, `gas_pq` or `gas_joint`.
 *
 * Adds \f$a_{s,c} \cdot x_{\mathrm{slot}}\f$ to the start of level `level` in series \f$s\f$, \f$c =\f$ `covariate`, so that
 * \f$z_{1,k} = x_{\mathrm{slot}(k)} + \sum_c a_{s,c} x_{\mathrm{slot}(k,c)}\f$ with \f$\mathrm{slot}(k)\f$ the start slot of the
 * level. The slots are read in the block of the series' first unit, so a slot of a grouping gives the start a random effect.
 * \see row_recursion, \ref engine_nodes_recursion
 */
struct row_recursion_start_term {
  int level = 0;      ///< the level in [0, K); 0 for `gas` and `gas_pq`
  int covariate = 0;  ///< the covariate in [0, n_start_covariates)
  int slot = -1;      ///< the local slot of its coordinate
};

/**
 * \ingroup engine_nodes_recursion
 * \brief Where the natural start of a step coefficient read from a value goes, declared by the caller.
 *
 * row_model_start_values() places the natural start of a coefficient on the intercept of the linear predictor that its value
 * reaches through link nodes, and refuses a value that goes through another node or a predictor without an intercept. An
 * entry of `row_recursion::step_start_value` says where to place it instead. With `value` \f$\ge 0\f$ the start goes to
 * that value of the model. With `on_coordinates` it goes to the coordinates \f$j\f$ of `coordinate`, which stand for the
 * intercept: \f$x_j = w_j (a - m)\f$, with \f$w_j\f$ the entries of `weight`, \f$a\f$ the start on the scale of the
 * predictor and \f$m\f$ the mean of its offset. With no coordinate, nothing is placed and the caller accepts a zero start.
 * \see row_recursion, row_model_start_values(), \ref engine_nodes_recursion
 */
struct row_step_start_value {
  int value = -1;               ///< the value of the model that takes the start, or -1 for the coefficient's own
  bool on_coordinates = false;  ///< whether `coordinate` and `weight` stand for the intercept of the predictor
  std::vector<int> coordinate;  ///< coordinates in \f$[0, n_{\mathrm{global}})\f$, outside the groupings
  std::vector<double> weight;   ///< one finite weight per coordinate
};

/**
 * \ingroup engine_nodes_recursion
 * \brief A recursion on a chain: the series, the order within each series and the step.
 *
 * The state \f$z_t\f$ of a series is added to the linear predictor \f$G =\f$ `state_predictor` at unit \f$t\f$ and
 * moves by \f$z_{t+1} = \Phi(z_t, u_t, \kappa_t, \xi_t)\f$, with \f$u_t = \partial\ell_t/\partial\eta_G\f$ the score
 * of the unit's log-density in predictor \f$G\f$ and \f$(\kappa_t, \xi_t)\f$ the values named by `step_value`.
 * A free start is linear in the coordinates: the start slot's coordinate plus the terms in `start_terms`.
 * With `level_slot` >= 0 the step adds the level \f$\omega_t\f$, the coordinate of that slot in the unit's block.
 * With `step` = 1 (`gas_pq`), `score_lags` is \f$p\f$ and `state_lags` is \f$q\f$ (each 1 to 4), the state is a vector
 * of \f$S = \max(p, q)\f$ numbers whose first enters \f$G\f$, and the step reads its \f$p + q\f$ coordinates
 * \f$(\kappa_1, \dots, \kappa_p, \xi_1, \dots, \xi_q)\f$ from `step_slot` (gas_pq_step_type).
 * With `step` = 2 (`gas_joint`), \f$K\f$ levels are filtered at once, each added to its predictor in
 * `filtered_predictors` and moved by `terms` (reading scores of `filtered_predictors` then `driver_predictors`),
 * with optional per-level intercepts (`level_slots`), free starts (`start_slots`), and exogenous covariates
 * (`n_exog`, `exog`, `exog_terms`). `state_predictor` must equal `filtered_predictors[0]`; `start_given` holds
 * \f$n_{\mathrm{series}} \times K\f$ values in series-major order; `step_slot`, `score_lags`, `state_lags`,
 * `level_slot`, and `start_slot` are not read.
 * With `step` = 4 (`regime`), a hidden Markov chain of \f$K = S + 1\f$ states (2 to 4): the state is the vector of
 * the \f$S\f$ log-ratio coordinates of a \f$K\f$-component finite mixture, component \f$k\f$ added to
 * `filtered_predictors[k]`, which feeds the mixture's log-ratio coordinate \f$k\f$ alone; the step reads the
 * \f$K S\f$ transition coordinates \f$\gamma_{jm} = \log(\Gamma_{jj}/\Gamma_{jm})\f$ from `step_slot`, row-major with the
 * diagonal skipped (regime_step_type); `start_slots` (free start) and `start_given` (\f$S\f$ per series) as `gas_joint`.
 * With `step` = 1, 2 or 4, `coefficient_terms` add explanatory variables and random effects to the step's
 * coefficients. The coefficient applied to the state and the score of unit \f$t\f$ is the one of unit \f$t\f$, whatever
 * the lag of the term: in a `gas_pq` the term of lag \f$j\f$ adds \f$\kappa_{j,t+1-j} u_{t+1-j}\f$ to \f$z_{t+1}\f$.
 * With `step` = 1 or 2, `step_value` lets a coefficient be a value of the model, a linear predictor or a node, as those
 * of `gas` are: it has one entry per coefficient, the index of the value, or -1 for a coefficient read from its slot. The
 * slot of a coefficient read from a value is -1. The value may read the predictor of the state.
 * \see row_reduction, gas_step_type, gas_pq_step_type, gas_joint_step_type, \ref engine_nodes_recursion
 */
struct row_recursion {
  std::vector<int> series;      ///< series of each unit in \f$[0, S)\f$
  std::vector<double> order;    ///< position of each unit in its series, strictly increasing within a series
  int lag = 1;                  ///< the lag of the state; only 1
  int step = 0;                 ///< the step type (recursion_step_kind): 0 `gas`, 1 `gas_pq`, 2 `gas_joint`, 3 `regime2`, 4 `regime`
  int state_predictor = -1;     ///< \f$G\f$: the linear predictor the state enters, with coefficient 1
  std::vector<int> step_value;  ///< `gas`: the values feeding \f$\kappa\f$, \f$\xi\f$; `gas_pq`, `gas_joint`: empty, or one per coefficient, -1 for its slot
  std::vector<row_step_start_value> step_start_value;  ///< `gas`, `gas_pq`, `gas_joint`: empty, or one per coefficient: where row_model_start_values() places its start
  double score_power = 0.0;     ///< \f$d\f$ of the score \f$\mathcal{I}_{GG}^{-d}\nabla_G\ell\f$, any finite real; 0 by default
  row_recursion_start start = row_recursion_start::stationary;      ///< the start of the state
  row_leaf_matrix expected = row_leaf_matrix::expected_given_past;  ///< what the expected information computes
  bool force_union = false;  ///< take the route of series that cross a grouping on a model where none does (for tests)
  int start_slot = -1;              ///< free start: the local slot whose coordinate is \f$z_1\f$, read in the block of the series' first unit
  std::vector<double> start_given;  ///< given start: \f$z_1\f$ of each series, one finite entry per series (or \f$K\f$ per series for `gas_joint`)
  int level_slot = -1;              ///< the step's level \f$\omega\f$: the local slot read at every unit, added to the step; -1 holds it at 0
  int score_lags = 1;               ///< gas_pq: \f$p\f$, the lags of the score, 1 to 4
  int state_lags = 1;               ///< gas_pq: \f$q\f$, the lags of the state, 1 to 4
  std::vector<int> step_slot;       ///< gas_pq: \f$p + q\f$ local slots, \f$\kappa_1 .. \kappa_p\f$ then \f$\xi_1 .. \xi_q\f$; regime: the \f$K S\f$ transition slots
  std::vector<int> filtered_predictors;           ///< gas_joint: G_1 .. G_K, the predictors of the levels; regime: the S state predictors
  std::vector<int> driver_predictors;             ///< gas_joint: the predictors whose score is loaded with no level
  std::vector<row_recursion_term> terms;          ///< gas_joint: the coefficient terms
  std::vector<int> level_slots;                   ///< gas_joint: one per level (or empty); -1 holds that level at 0
  std::vector<int> start_slots;                   ///< gas_joint, free start: one per level, read in the series' first block
  int n_start_covariates = 0;                     ///< free start of gas, gas_pq, gas_joint: explanatory variables of the start, per series
  std::vector<double> start_covariates;           ///< n_series x n_start_covariates, row-major
  std::vector<row_recursion_start_term> start_terms;  ///< the terms of the start; a level with a term may have the start slot -1
  int n_exog = 0;                                 ///< gas_joint: exogenous covariates per unit
  std::vector<double> exog;                       ///< gas_joint: n_units x n_exog, row-major, units in input order
  std::vector<row_recursion_exog_term> exog_terms;///< gas_joint: the covariates' terms
  int n_coefficient_covariates = 0;               ///< gas_pq, gas_joint, regime: explanatory variables of the coefficients, per unit
  std::vector<double> coefficient_covariates;     ///< n_units x n_coefficient_covariates, row-major, units in input order
  std::vector<row_recursion_coefficient_term> coefficient_terms;  ///< gas_pq, gas_joint, regime: the terms of the coefficients
  /// Units without a response: empty, or one entry per unit, 1 for a unit whose response is not observed and 0 for the
  /// others. Such a unit adds 0 to the log-likelihood and the state moves past it without information: the law of the
  /// state of a hidden Markov chain is that given the observed responses, and the likelihood is theirs, exactly; the
  /// score of a score-driven recursion is taken as 0, a convention, whose result is not the likelihood of the observed
  /// responses. Its entry of the response may be NaN; its design rows and other columns are read.
  std::vector<int> no_response;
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
  // per sorted position: 0 for a unit with a response, 2 for one without (row_recursion::no_response), 1 for one added
  // before the series of a chain that starts from its stationary law (with_start_units()), whose step is the start map
  // of regimek_is_start(); empty (has_marks false) when every unit has a response. The log-density of a marked unit is 0
  bool has_marks = false;
  Kokkos::View<int*, mem> mark;
  int level_slot = -1;    // the level's local slot, or -1
  int score_lags = 1, state_lags = 1, n_states = 1;  // gas_pq: p, q, S = max(p, q); 1, 1, 1 with gas
  int n_step_slots = 0;                               // gas_pq: p + q
  int step_slot[8] = {0, 0, 0, 0, 0, 0, 0, 0};        // gas_pq: the local slots of kappa_1 .. kappa_p, xi_1 .. xi_q
  int n_levels = 1, n_scores = 1, n_terms = 0;        // K, n_u, n_th (gas_pq: 1, 1, p + q)
  int score_predictor[4] = {0, 0, 0, 0};              // G_1 .. G_K then the drivers
  int level_offset[4] = {0, 0, 0, 0}, level_states[4] = {1, 1, 1, 1};
  int term_target[16] = {}, term_source_kind[16] = {}, term_source[16] = {}, term_lag[16] = {}, term_slot[16] = {};
  bool has_term_values = false;  // gas_pq, gas_joint: some coefficient is a value of the model
  int term_value[16] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};  // the value of each, or -1
  int level_slot_of[4] = {-1, -1, -1, -1}, start_slot_of[4] = {-1, -1, -1, -1};
  int n_exog = 0, n_exog_terms = 0;
  int exog_level[16] = {}, exog_covariate[16] = {}, exog_slot[16] = {};
  Kokkos::View<double**, Kokkos::LayoutRight, mem> exog;  // sorted position x n_exog (gas_joint with covariates)
  // the terms of the coefficients: those of coefficient e are coefficient_begin(e) .. coefficient_begin(e + 1) - 1,
  // each a (covariate, slot) row of coefficient_term; coefficient_covariate is sorted position x covariate
  int n_coefficient_terms = 0;
  Kokkos::View<int*, mem> coefficient_begin;
  Kokkos::View<int* [2], Kokkos::LayoutRight, mem> coefficient_term;
  Kokkos::View<double**, Kokkos::LayoutRight, mem> coefficient_covariate;
  Kokkos::View<double*, mem> start_given;  // given start: z_1 per series (empty otherwise)
  // free start: the terms of its explanatory variables, each a (level, covariate, slot) row, and the values, series x covariate
  int n_start_terms = 0;
  Kokkos::View<int* [3], Kokkos::LayoutRight, mem> start_term;
  Kokkos::View<double**, Kokkos::LayoutRight, mem> start_covariate;
  int stride = 0;
  bool crossed = false;
  int max_slots = 0;
  Kokkos::View<int*, mem> series_begin, units, block_of;
  Kokkos::View<double**, Kokkos::LayoutRight, mem> store;
  Kokkos::View<int*, mem> slot_begin, slots, pair_position;
  Kokkos::View<std::size_t*, mem> pair_begin;
  Kokkos::View<int**, Kokkos::LayoutRight, mem> unit_slot;
};

// Calls f(slot, weight) for every coordinate that the free start of level k reads in series s: z_1 of the level is the sum
// of weight times coordinate, which is also its derivative. slot0 is the start slot of the level, or -1.
template <class F>
LAPLACE_HD void for_each_start_slot(const recursion_view& rv, int s, int k, int slot0, const F& f) {
  if (slot0 >= 0) f(slot0, 1.0);
  for (int t = 0; t < rv.n_start_terms; ++t)
    if (rv.start_term(t, 0) == k) f(rv.start_term(t, 2), rv.start_covariate(s, rv.start_term(t, 1)));
}

// whether the unit at sorted position i was added before its series (with_start_units())
LAPLACE_HD bool is_added_unit(const recursion_view& rv, int i) { return rv.has_marks && rv.mark(i) == 1; }

// whether the unit at sorted position i gives no information: it has no response, or it was added before its series
LAPLACE_HD bool is_silent_unit(const recursion_view& rv, int i) { return rv.has_marks && rv.mark(i) != 0; }

// Entry c of the row of coefficient e at sorted position i: theta_{e,i} = sum_c value_c x[slot_c]. Entry 0 is the
// coefficient's own slot with value 1; the others are its explanatory-variable terms. A coefficient read from a value of
// the model has no row: its derivatives go through the predictors.
struct coefficient_row_entry {
  int slot = -1;
  double value = 1.0;
};
LAPLACE_HD int coefficient_row_size(const recursion_view& rv, int e) {
  if (rv.term_value[e] >= 0) return 0;
  return rv.n_coefficient_terms > 0 ? 1 + rv.coefficient_begin(e + 1) - rv.coefficient_begin(e) : 1;
}
LAPLACE_HD coefficient_row_entry coefficient_row(const recursion_view& rv, int i, int e, int c) {
  coefficient_row_entry r;
  if (c == 0) {
    r.slot = rv.term_slot[e];
    return r;
  }
  const int q = rv.coefficient_begin(e) + c - 1;
  const int a = rv.coefficient_term(q, 0);
  r.slot = rv.coefficient_term(q, 1);
  r.value = a >= 0 ? rv.coefficient_covariate(i, a) : 1.0;
  return r;
}

// Copies the joint step layout fields out of a recursion_view for gas_joint_step_type.
LAPLACE_HD joint_step_layout joint_layout(const recursion_view& rv) {
  joint_step_layout g;
  g.n_levels = rv.n_levels;
  g.n_scores = rv.n_scores;
  g.n_states = rv.n_states;
  g.n_terms = rv.n_terms;
  for (int k = 0; k < 4; ++k) {
    g.level_offset[k] = rv.level_offset[k];
    g.level_states[k] = rv.level_states[k];
  }
  for (int e = 0; e < 16; ++e) {
    g.term_target[e] = rv.term_target[e];
    g.term_source_kind[e] = rv.term_source_kind[e];
    g.term_source[e] = rv.term_source[e];
    g.term_lag[e] = rv.term_lag[e];
  }
  return g;
}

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
// slot set on the crossed route, where Z is not stored), and K levels. At S = 1, K = 1 and NQ = E + 1 they are the
// scalar passes' columns.
struct recursion_store_columns {
  int S = 1, NQ = 1, L = 0, K = 1;
  int z = 0, P = 0, lz = 0, lam = 0, Z = 0, total = 0;
  LAPLACE_HD recursion_store_columns(int E, int n_states, int n_theta, int n_local, int n_levels)
      : S(n_states), NQ(E + n_states + n_theta), L(n_local), K(n_levels) {
    z = 0;
    P = S;
    lz = P + S * NQ;
    lam = lz + n_levels;
    Z = lam + S;
    total = Z + S * L;
  }
  LAPLACE_HD recursion_store_columns(int E, int n_states, int n_theta, int n_local)
      : recursion_store_columns(E, n_states, n_theta, n_local, 1) {}
};

// Doubles of the vector pass D's arrays on the crossed route for m series slots, L local slots, E predictors, S states
// and n_theta step coordinates: xl (L), gl, T (m each), the rows of the design and of theta over S_s ((E + n_theta) m),
// Z (S m) and, with the information, Hl (m(m + 1)/2)
LAPLACE_HD constexpr int recursion_vector_series_doubles(int m, int L, int E, int S, int n_theta, bool want_h) {
  return L + m * (2 + E + n_theta + S) + (want_h ? m * (m + 1) / 2 : 0);
}

[[noreturn]] inline void refuse_recursion(const std::string& why) {
  throw std::invalid_argument("build_row_model: recursion: " + why);
}

}  // namespace detail_recursion

}  // namespace laplace::engine
