#pragma once

// The reduction of a row model's units and, for a recursion, its data: the series partition and order, the step,
// and the device view that the recursion's passes read (detail/recursion_passes.hpp). Included by row_model.hpp.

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

// The specification s with one more unit before each series, for the start from the stationary law of a hidden Markov
// chain: a copy of the first unit of the series, placed after the units of the data, whose step gives the law of the
// first state (recursion_view::mark). copied receives the unit that each added one copies. The start becomes
// `stationary`: the state of an added unit is 0 and is not read.
template <class Spec>
Spec with_start_units(const Spec& s, std::vector<int>& copied) {
  const row_recursion& c = s.reduction.recursion;
  if (c.step == 3)
    refuse_recursion("regime2: the start from the stationary law is for regime (recursion_step_kind::regime), which with "
                     "two states and constant transition probabilities is the same chain");
  if (c.step != 4) refuse_recursion("the start from the stationary law is that of a hidden Markov chain (regime)");
  if (!c.coefficient_terms.empty())
    refuse_recursion("the transition probabilities read explanatory variables or random effects through "
                     "coefficient_terms, so the chain has no single stationary law: use the start `stationary` (equal "
                     "probabilities), `free` or `given`");
  if (!c.start_slots.empty()) refuse_recursion("start_slots is read only by the free start");
  if (!c.start_given.empty()) refuse_recursion("start_given is read only by the given start");
  if (s.response_dimension != 1) refuse_recursion("a hidden Markov chain needs one response per unit");
  const std::size_t n = s.y.size();
  if (c.series.size() != n || c.order.size() != n) refuse_recursion("series and order need one entry per unit");
  std::map<int, int> first;  // series -> its first unit
  for (std::size_t i = 0; i < n; ++i) {
    if (c.series[i] < 0) refuse_recursion("a series index below 0");
    if (!std::isfinite(c.order[i])) refuse_recursion("with the start from the stationary law the order must be finite");
    const auto at = first.emplace(c.series[i], static_cast<int>(i)).first;
    if (c.order[i] < c.order[static_cast<std::size_t>(at->second)]) at->second = static_cast<int>(i);
  }
  for (int slot : c.step_slot)
    if (slot >= s.n_global) {  // a coordinate of a grouping: the same one along the series
      const auto constant = [&](const std::vector<int>& group) {
        for (std::size_t i = 0; i < n && group.size() == n; ++i)
          if (group[i] != group[static_cast<std::size_t>(first.at(c.series[i]))]) return false;
        return true;
      };
      bool same = constant(s.group);
      for (const auto& g : s.crossed) same = same && constant(g.group);
      if (!same)
        refuse_recursion("a transition coordinate belongs to a grouping and the groups change within a series, so the "
                         "chain has no single stationary law: use the start `stationary` (equal probabilities), `free` "
                         "or `given`");
    }
  Spec t = s;
  copied.clear();
  for (const auto& [series, unit] : first) copied.push_back(unit);
  // columns of `width` numbers per unit, n units; one of another size is left as it is for the checks of the model
  const auto extend = [&](auto& v, std::size_t width) {
    if (width == 0 || v.size() != n * width) return;
    v.reserve(v.size() + copied.size() * width);
    for (int i : copied)
      for (std::size_t k = 0; k < width; ++k) v.push_back(v[static_cast<std::size_t>(i) * width + k]);
  };
  extend(t.y, 1), extend(t.weight, 1), extend(t.group, 1);
  for (auto& v : t.offset) extend(v, 1);
  for (auto& g : t.crossed) extend(g.group, 1);
  for (auto& v : t.data_column) extend(v, 1);
  for (auto& d : t.design) {
    extend(d.value, static_cast<std::size_t>(d.width));
    extend(d.coefficient, static_cast<std::size_t>(d.width));
  }
  row_recursion& r = t.reduction.recursion;
  extend(r.series, 1), extend(r.order, 1), extend(r.no_response, 1);
  extend(r.coefficient_covariates, static_cast<std::size_t>(std::max(r.n_coefficient_covariates, 0)));
  for (std::size_t k = 0; k < copied.size(); ++k) r.order[n + k] = -std::numeric_limits<double>::infinity();
  r.start = row_recursion_start::stationary;
  return t;
}

// The checks and the device data of a recursion, called by build_row_model once the units are sorted and blocked.
// gr: the groupings (each with a group per unit); order: the unit at each sorted position; bb, be: the blocks;
// n_added: how many of the last units with_start_units() added.
template <class Spec, class Grouping>
recursion_view build_recursion_view(const Spec& s, const std::vector<Grouping>& gr, const std::vector<int>& order,
                                    const std::vector<int>& bb, const std::vector<int>& be, int n_values, int L,
                                    recursion_series& host, int n_added) {
  recursion_view rv;
  const row_reduction& red = s.reduction;
  if (red.kind == row_reduction_kind::sum) return rv;
  if (red.kind != row_reduction_kind::recursion) refuse_recursion("weighted_sum is not in this version");
  const row_recursion& c = red.recursion;
  const int n = static_cast<int>(order.size());
  const int R = s.n_predictors;
  if (static_cast<int>(c.series.size()) != n || static_cast<int>(c.order.size()) != n)
    refuse_recursion("series and order need one entry per unit");
  if (!c.no_response.empty()) {
    if (static_cast<int>(c.no_response.size()) != n) refuse_recursion("no_response needs one entry per unit, or none");
    bool any = false;
    for (int k = 0; k < n; ++k) {
      if (c.no_response[k] != 0 && c.no_response[k] != 1) refuse_recursion("an entry of no_response must be 0 or 1");
      any = any || (k < n - n_added && c.no_response[k] == 0);
    }
    if (!any) refuse_recursion("no unit has a response (no_response is 1 everywhere)");
  }
  if (c.lag != 1) refuse_recursion("only lag 1 is in this version");
  if (c.state_predictor < 0 || c.state_predictor >= R) refuse_recursion("state_predictor must name a linear predictor");
  if (!std::isfinite(c.score_power)) refuse_recursion("score_power must be finite");
  if (c.start != row_recursion_start::stationary && c.start != row_recursion_start::free &&
      c.start != row_recursion_start::given)
    refuse_recursion("start must be stationary, free or given");
  if (c.step < 0 || c.step > 4)
    refuse_recursion("the step must be gas, gas_pq, gas_joint, regime2 or regime (recursion_step_kind)");
  if (c.step == 3) {
    if (c.score_power != 0.0)
      refuse_recursion("regime2 reads the unscaled score (the filtered probability less its prior): score_power must be 0");
    if (c.level_slot != -1) refuse_recursion("regime2 has no level: leave level_slot at -1");
    // the state is the predicted log-odds itself: nothing else may move the state's predictor
    for (const auto& d : s.design)
      if (d.predictor == c.state_predictor)
        refuse_recursion("regime2: the state's predictor carries the predicted log-odds alone; give it no design");
    if (!s.offset.empty() && !s.offset[static_cast<std::size_t>(c.state_predictor)].empty())
      for (double v : s.offset[static_cast<std::size_t>(c.state_predictor)])
        if (v != 0.0) refuse_recursion("regime2: the state's predictor carries the predicted log-odds alone; give it no offset");
  }
  if (c.step == 4) {
    const int Sn = static_cast<int>(c.filtered_predictors.size());
    if (Sn < 1 || Sn > 3) refuse_recursion("regime: 1 to 3 filtered_predictors (a chain of 2 to 4 states)");
    if (c.score_power != 0.0)
      refuse_recursion("regime reads the unscaled scores (the filtered law less its prior): score_power must be 0");
    if (c.state_predictor != c.filtered_predictors[0])
      refuse_recursion("regime requires state_predictor to equal filtered_predictors[0]");
    std::vector<bool> seen(static_cast<std::size_t>(R), false);
    for (int p : c.filtered_predictors) {
      if (p < 0 || p >= R) refuse_recursion("a filtered_predictor must name a linear predictor");
      if (seen[static_cast<std::size_t>(p)]) refuse_recursion("filtered_predictors must not repeat a predictor");
      seen[static_cast<std::size_t>(p)] = true;
      for (const auto& d : s.design)
        if (d.predictor == p)
          refuse_recursion("regime: a state predictor carries its predicted log-ratio alone; give it no design");
      if (!s.offset.empty() && !s.offset[static_cast<std::size_t>(p)].empty())
        for (double v : s.offset[static_cast<std::size_t>(p)])
          if (v != 0.0)
            refuse_recursion("regime: a state predictor carries its predicted log-ratio alone; give it no offset");
    }
    if (!c.driver_predictors.empty() || !c.terms.empty() || !c.level_slots.empty() || c.n_exog != 0 ||
        !c.exog.empty() || !c.exog_terms.empty())
      refuse_recursion("regime has no drivers, terms, levels or exogenous terms");
    if (!c.step_value.empty())
      refuse_recursion("regime reads its transition coordinates from step_slot (and their explanatory variables from "
                       "coefficient_terms): leave step_value empty");
    if (static_cast<int>(c.step_slot.size()) != (Sn + 1) * Sn)
      refuse_recursion("regime: step_slot needs K (K - 1) local slots, the transition coordinates");
    for (int sl : c.step_slot)
      if (sl < 0 || sl >= L) refuse_recursion("a step slot must name a local slot");
    if (c.score_lags != 1 || c.state_lags != 1) refuse_recursion("score_lags and state_lags are read only by gas_pq");
    if (c.level_slot != -1 || c.start_slot != -1)
      refuse_recursion("regime has no level, and its free start reads start_slots: leave level_slot and start_slot at -1");
    if (c.start == row_recursion_start::free) {
      if (static_cast<int>(c.start_slots.size()) != Sn)
        refuse_recursion("with the free start, start_slots must have one entry per state component");
      for (int sl : c.start_slots)
        if (sl < 0 || sl >= L) refuse_recursion("a start_slots entry must name a local slot");
      if (!c.start_given.empty()) refuse_recursion("start_given is read only by the given start");
    } else {
      if (!c.start_slots.empty()) refuse_recursion("start_slots is read only by the free start");
      if (c.start == row_recursion_start::stationary && !c.start_given.empty())
        refuse_recursion("start_given is read only by the given start");
    }
  }
  const auto has_start_term = [&](int k) {
    for (const auto& st : c.start_terms)
      if (st.level == k) return true;
    return false;
  };
  if (c.start_terms.empty()) {
    if (c.n_start_covariates != 0 || !c.start_covariates.empty())
      refuse_recursion("start_covariates are read by start_terms, and there are none");
  } else {
    if (c.step > 2) refuse_recursion("start_terms are read by gas, gas_pq and gas_joint");
    if (c.start != row_recursion_start::free) refuse_recursion("start_terms are read only by the free start");
    const int n_start_levels = c.step == 2 ? static_cast<int>(c.filtered_predictors.size()) : 1;
    for (const auto& st : c.start_terms) {
      if (st.level < 0 || st.level >= n_start_levels) refuse_recursion("a start term must name a level");
      if (st.covariate < 0 || st.covariate >= c.n_start_covariates)
        refuse_recursion("a start term covariate must be in [0, n_start_covariates)");
      if (st.slot < 0 || st.slot >= L) refuse_recursion("a start term slot must name a local slot");
    }
    for (double v : c.start_covariates)
      if (!std::isfinite(v)) refuse_recursion("start_covariates values must be finite");
  }
  if (c.step != 2 && c.step != 4) {
    if (c.start == row_recursion_start::stationary) {
      if (c.start_slot != -1) refuse_recursion("start_slot is read only by the free start");
      if (!c.start_given.empty()) refuse_recursion("start_given is read only by the given start");
      if (c.level_slot != -1)
        refuse_recursion("with the stationary start the level is an intercept on the state's predictor "
                         "(omega = level x (1 - xi)): put the intercept in its design and leave level_slot at -1");
    } else if (c.start == row_recursion_start::free) {
      if ((c.start_slot < 0 && !(c.start_slot == -1 && has_start_term(0))) || c.start_slot >= L)
        refuse_recursion("start_slot must name a local slot");
      if (!c.start_given.empty()) refuse_recursion("start_given is read only by the given start");
    } else {
      if (c.start_slot != -1) refuse_recursion("start_slot is read only by the free start");
    }
    if (c.level_slot < -1 || c.level_slot >= L) refuse_recursion("level_slot must be -1 or name a local slot");
  }
  // gas_pq, gas_joint: whether coefficient e is read from a value; from_value checks the entries, of n_coef coefficients
  const auto from_value = [&](std::size_t e) { return !c.step_value.empty() && c.step_value[e] >= 0; };
  const auto check_step_values = [&](std::size_t n_coef) {
    if (!c.step_value.empty() && c.step_value.size() != n_coef)
      refuse_recursion("step_value must be empty or have one entry per coefficient of the step");
    for (int v : c.step_value)
      if (v < -1 || v >= n_values)
        refuse_recursion("a step value must name a value of the model, or be -1 for a coefficient read from its slot");
  };
  if (!c.step_start_value.empty()) {
    if (c.step == 3 || c.step == 4) refuse_recursion("step_start_value is not read by regime2 and regime");
    if (c.step_start_value.size() != c.step_value.size())
      refuse_recursion("step_start_value must be empty or have one entry per entry of step_value");
    for (std::size_t e = 0; e < c.step_start_value.size(); ++e) {
      const row_step_start_value& w = c.step_start_value[e];
      if (w.value < -1 || w.value >= n_values) refuse_recursion("a step start value must name a value of the model, or be -1");
      if (!from_value(e) && (w.value >= 0 || w.on_coordinates))
        refuse_recursion("a step start value is declared for a coefficient read from its slot");
      if (w.coordinate.size() != w.weight.size() || (!w.on_coordinates && !w.coordinate.empty()))
        refuse_recursion("a step start value needs one weight per coordinate, and on_coordinates to read them");
      for (int j : w.coordinate)
        if (j < 0 || j >= s.n_global) refuse_recursion("a step start value must name coordinates outside the groupings");
      for (double v : w.weight)
        if (!std::isfinite(v)) refuse_recursion("the weights of a step start value must be finite");
    }
  }
  const auto check_step_slot = [&](std::size_t e, int slot, const char* message) {
    if (from_value(e)) {
      if (slot != -1) refuse_recursion("a coefficient read from a value has slot -1");
    } else if (slot < 0 || slot >= L) {
      refuse_recursion(message);
    }
  };
  if (c.step == 0 || c.step == 3) {
    if (c.step_value.size() != 2)
      refuse_recursion(c.step == 0 ? "gas reads two step values (kappa, xi)"
                                   : "regime2 reads two step values (gamma_0, gamma_1)");
    for (int v : c.step_value)
      if (v < 0 || v >= n_values) refuse_recursion("a step value must name a value of the model");
    if (!c.step_slot.empty()) refuse_recursion("step_slot is read only by gas_pq");
    if (c.score_lags != 1 || c.state_lags != 1) refuse_recursion("score_lags and state_lags are read only by gas_pq");
  } else if (c.step == 1) {
    if (c.score_lags < 1 || c.score_lags > 4 || c.state_lags < 1 || c.state_lags > 4)
      refuse_recursion("score_lags and state_lags must be 1 to 4");
    if (static_cast<int>(c.step_slot.size()) != c.score_lags + c.state_lags)
      refuse_recursion("step_slot needs score_lags + state_lags local slots");
    check_step_values(c.step_slot.size());
    for (std::size_t e = 0; e < c.step_slot.size(); ++e)
      check_step_slot(e, c.step_slot[e], "a step slot must name a local slot");
  } else if (c.step == 2) {
    const int K_lev = static_cast<int>(c.filtered_predictors.size());
    const int J_drv = static_cast<int>(c.driver_predictors.size());
    if (K_lev < 1 || K_lev > 4) refuse_recursion("gas_joint requires 1 to 4 filtered_predictors");
    const int n_u = K_lev + J_drv;
    if (n_u > R) refuse_recursion("filtered_predictors and driver_predictors exceed the number of linear predictors");
    std::vector<bool> pred_seen(static_cast<std::size_t>(R), false);
    for (int p : c.filtered_predictors) {
      if (p < 0 || p >= R) refuse_recursion("a filtered_predictor must name a linear predictor");
      if (pred_seen[static_cast<std::size_t>(p)])
        refuse_recursion("filtered_predictors and driver_predictors must not repeat a predictor");
      pred_seen[static_cast<std::size_t>(p)] = true;
    }
    for (int p : c.driver_predictors) {
      if (p < 0 || p >= R) refuse_recursion("a driver_predictor must name a linear predictor");
      if (pred_seen[static_cast<std::size_t>(p)])
        refuse_recursion("filtered_predictors and driver_predictors must not repeat a predictor");
      pred_seen[static_cast<std::size_t>(p)] = true;
    }
    if (c.state_predictor != c.filtered_predictors[0])
      refuse_recursion("gas_joint requires state_predictor to equal filtered_predictors[0]");
    if (!c.step_slot.empty()) refuse_recursion("gas_joint reads its coordinates from terms: leave step_slot empty");
    if (c.score_lags != 1 || c.state_lags != 1)
      refuse_recursion("score_lags and state_lags are not read by gas_joint: leave them at 1");
    if (c.level_slot != -1 || c.start_slot != -1)
      refuse_recursion("level_slot and start_slot are not read by gas_joint: use level_slots and start_slots");
    if (c.terms.empty() || c.terms.size() > 16) refuse_recursion("gas_joint requires 1 to 16 terms");
    check_step_values(c.terms.size());
    int Sk[4] = {0, 0, 0, 0};
    for (std::size_t e = 0; e < c.terms.size(); ++e) {
      const auto& tm = c.terms[e];
      if (tm.target < 0 || tm.target >= K_lev) refuse_recursion("a term target must name a level in [0, K)");
      if (tm.source_kind != row_recursion_source::level && tm.source_kind != row_recursion_source::score)
        refuse_recursion("a term source_kind must be level or score");
      if (tm.source_kind == row_recursion_source::level) {
        if (tm.source_index < 0 || tm.source_index >= K_lev)
          refuse_recursion("a level-source term's source_index must be in [0, K)");
      } else {
        if (tm.source_index < 0 || tm.source_index >= n_u)
          refuse_recursion("a score-source term's source_index must be in [0, K + J)");
      }
      if (tm.lag < 1 || tm.lag > 8) refuse_recursion("a term lag must be 1 to 8");
      check_step_slot(e, tm.slot, "a term slot must name a local slot");
      for (std::size_t e2 = 0; e2 < e; ++e2) {
        const auto& prev = c.terms[e2];
        if (prev.target == tm.target && prev.source_kind == tm.source_kind && prev.source_index == tm.source_index &&
            prev.lag == tm.lag)
          refuse_recursion("two terms share the same (target, source_kind, source_index, lag)");
      }
      if (tm.lag > Sk[tm.target]) Sk[tm.target] = tm.lag;
    }
    int S_tot = 0;
    for (int k = 0; k < K_lev; ++k) {
      if (Sk[k] == 0) refuse_recursion("every level must be targeted by at least one term");
      S_tot += Sk[k];
    }
    if (S_tot > 8) refuse_recursion("gas_joint total state dimension exceeds 8");
    if (!c.level_slots.empty() && static_cast<int>(c.level_slots.size()) != K_lev)
      refuse_recursion("level_slots must be empty or have one entry per level");
    for (int sl : c.level_slots) {
      if (sl < -1 || sl >= L) refuse_recursion("a level_slots entry must be -1 or name a local slot");
      if (c.start == row_recursion_start::stationary && sl != -1)
        refuse_recursion(
            "with the stationary start a constant level is an intercept on the level's predictor: put it in the design");
    }
    if (c.start == row_recursion_start::free) {
      if (static_cast<int>(c.start_slots.size()) != K_lev)
        refuse_recursion("with the free start, start_slots must have one entry per level");
      for (int k = 0; k < K_lev; ++k) {
        const int sl = c.start_slots[static_cast<std::size_t>(k)];
        if ((sl < 0 && !(sl == -1 && has_start_term(k))) || sl >= L)
          refuse_recursion("a start_slots entry must name a local slot");
      }
      if (!c.start_given.empty()) refuse_recursion("start_given is read only by the given start");
    } else {
      if (!c.start_slots.empty()) refuse_recursion("start_slots is read only by the free start");
      if (c.start == row_recursion_start::stationary && !c.start_given.empty())
        refuse_recursion("start_given is read only by the given start");
    }
    if (c.n_exog < 0) refuse_recursion("n_exog must be non-negative");
    if (c.exog.size() != static_cast<std::size_t>(n) * static_cast<std::size_t>(c.n_exog))
      refuse_recursion("exog must have n_units * n_exog entries");
    for (double v : c.exog)
      if (!std::isfinite(v)) refuse_recursion("exog values must be finite");
    if (c.exog_terms.size() > 16) refuse_recursion("gas_joint allows at most 16 exog_terms");
    for (const auto& et : c.exog_terms) {
      if (et.level < 0 || et.level >= K_lev) refuse_recursion("an exog term level must be in [0, K)");
      if (et.covariate < 0 || et.covariate >= c.n_exog)
        refuse_recursion("an exog term covariate must be in [0, n_exog)");
      if (et.slot < 0 || et.slot >= L) refuse_recursion("an exog term slot must name a local slot");
    }
  }
  if (c.n_coefficient_covariates < 0) refuse_recursion("n_coefficient_covariates must be non-negative");
  if (c.coefficient_covariates.size() !=
      static_cast<std::size_t>(n) * static_cast<std::size_t>(c.n_coefficient_covariates))
    refuse_recursion("coefficient_covariates must have n_units * n_coefficient_covariates entries");
  for (double v : c.coefficient_covariates)
    if (!std::isfinite(v)) refuse_recursion("coefficient_covariates values must be finite");
  if (!c.coefficient_terms.empty()) {
    if (c.step == 0 || c.step == 3)
      refuse_recursion("coefficient_terms are read by gas_pq, gas_joint and regime: gas and regime2 read their "
                       "coefficients from step_value, where a linear predictor carries the explanatory variables");
    const int n_coef = static_cast<int>(c.step == 2 ? c.terms.size() : c.step_slot.size());
    for (const auto& ct : c.coefficient_terms) {
      if (ct.coefficient < 0 || ct.coefficient >= n_coef)
        refuse_recursion("a coefficient term must name a coefficient of the step");
      if (c.step != 4 && from_value(static_cast<std::size_t>(ct.coefficient)))
        refuse_recursion("coefficient_terms on a coefficient read from a value: put the explanatory variables in the "
                         "value's linear predictor");
      if (ct.covariate < -1 || ct.covariate >= c.n_coefficient_covariates)
        refuse_recursion("a coefficient term covariate must be -1 or in [0, n_coefficient_covariates)");
      if (ct.slot < 0 || ct.slot >= L) refuse_recursion("a coefficient term slot must name a local slot");
    }
  }
  if (c.expected != row_leaf_matrix::expected_given_past)
    refuse_recursion("the expected information is expected_given_past; gauss_newton and complete_data are not in this "
                     "version");
  if (!s.weight.empty()) refuse_recursion("unit weights are not in this version");
  if (s.response_value >= 0) refuse_recursion("a response through a node is not in this version");
  for (const auto& nd : s.nodes)
    if (static_cast<int>(nd.kind) == 2) refuse_recursion("a smooth_of_value node is not in this version");  // pointwise_node_kind::smooth_of_value
  if (R > 8) refuse_recursion("at most 8 linear predictors in this version");
  if (R > 4 && c.step == 0)
    refuse_recursion("gas: at most 4 linear predictors; gas_pq with one lag of the score and one of the state takes up to "
                     "8 for a distrib whose recursion_max_predictors says so");
  if (R > 4 && c.step == 3)
    refuse_recursion("regime2: at most 4 linear predictors; regime with two states takes up to 8 for a distrib whose "
                     "recursion_max_predictors says so");
  int S = 0;
  for (int k : c.series) {
    if (k < 0) refuse_recursion("a series index below 0");
    S = std::max(S, k + 1);
  }
  if (c.start_covariates.size() != static_cast<std::size_t>(S) * static_cast<std::size_t>(c.n_start_covariates))
    refuse_recursion("start_covariates must have n_series * n_start_covariates entries");
  if (c.start == row_recursion_start::given) {
    const int K_lev = c.step == 2 || c.step == 4 ? static_cast<int>(c.filtered_predictors.size()) : 1;
    if (static_cast<int>(c.start_given.size()) != S * K_lev)
      refuse_recursion(c.step == 2 || c.step == 4 ? "start_given needs n_series * n_levels entries"
                                   : "start_given needs one entry per series");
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
  if (c.step == 1 || c.step == 2)
    for (std::size_t e = 0; e < c.step_value.size(); ++e) {
      rv.term_value[e] = c.step_value[e];
      rv.has_term_values = rv.has_term_values || c.step_value[e] >= 0;
    }
  if (c.step == 0 || c.step == 3) {
    rv.step_value[0] = c.step_value[0], rv.step_value[1] = c.step_value[1];
  } else if (c.step == 1) {
    rv.score_lags = c.score_lags;
    rv.state_lags = c.state_lags;
    rv.n_states = std::max(c.score_lags, c.state_lags);
    rv.n_step_slots = c.score_lags + c.state_lags;
    for (int k = 0; k < rv.n_step_slots; ++k) rv.step_slot[k] = c.step_slot[k];
    rv.n_levels = 1;
    rv.n_scores = 1;
    rv.score_predictor[0] = c.state_predictor;
    rv.n_terms = c.score_lags + c.state_lags;
    for (int i = 0; i < c.score_lags; ++i) {
      rv.term_target[i] = 0;
      rv.term_source_kind[i] = 1;
      rv.term_source[i] = 0;
      rv.term_lag[i] = i + 1;
      rv.term_slot[i] = c.step_slot[i];
    }
    for (int j = 0; j < c.state_lags; ++j) {
      const int e = c.score_lags + j;
      rv.term_target[e] = 0;
      rv.term_source_kind[e] = 0;
      rv.term_source[e] = 0;
      rv.term_lag[e] = j + 1;
      rv.term_slot[e] = c.step_slot[e];
    }
    rv.level_offset[0] = 0;
    rv.level_states[0] = rv.n_states;
    rv.level_slot_of[0] = c.level_slot;
    rv.start_slot_of[0] = c.start_slot;
  } else if (c.step == 4) {
    // the chain as S levels of one component each, scored at their own predictors, the K S transition coordinates
    // as the terms' slots (their targets and sources are not read: regime_step_type replaces gas_joint's step)
    const int Sn = static_cast<int>(c.filtered_predictors.size());
    rv.n_levels = Sn;
    rv.n_scores = Sn;
    rv.n_states = Sn;
    for (int k = 0; k < Sn; ++k) {
      rv.score_predictor[k] = c.filtered_predictors[k];
      rv.level_offset[k] = k;
      rv.level_states[k] = 1;
      rv.level_slot_of[k] = -1;
      rv.start_slot_of[k] = c.start == row_recursion_start::free ? c.start_slots[k] : -1;
    }
    rv.n_terms = (Sn + 1) * Sn;
    rv.n_step_slots = rv.n_terms;
    for (int e = 0; e < rv.n_terms; ++e) rv.term_slot[e] = c.step_slot[e];
  } else {
    const int K_lev = static_cast<int>(c.filtered_predictors.size());
    const int J_drv = static_cast<int>(c.driver_predictors.size());
    rv.n_levels = K_lev;
    rv.n_scores = K_lev + J_drv;
    for (int k = 0; k < K_lev; ++k) rv.score_predictor[k] = c.filtered_predictors[k];
    for (int j = 0; j < J_drv; ++j) rv.score_predictor[K_lev + j] = c.driver_predictors[j];
    rv.n_terms = static_cast<int>(c.terms.size());
    rv.n_step_slots = rv.n_terms;
    int Sk[4] = {0, 0, 0, 0};
    for (int e = 0; e < rv.n_terms; ++e) {
      const auto& tm = c.terms[e];
      rv.term_target[e] = tm.target;
      rv.term_source_kind[e] = static_cast<int>(tm.source_kind);
      rv.term_source[e] = tm.source_index;
      rv.term_lag[e] = tm.lag;
      rv.term_slot[e] = tm.slot;
      if (tm.lag > Sk[tm.target]) Sk[tm.target] = tm.lag;
    }
    int off = 0;
    for (int k = 0; k < K_lev; ++k) {
      rv.level_offset[k] = off;
      rv.level_states[k] = Sk[k];
      off += Sk[k];
    }
    rv.n_states = off;
    for (int k = 0; k < K_lev; ++k) {
      rv.level_slot_of[k] = c.level_slots.empty() ? -1 : c.level_slots[k];
      rv.start_slot_of[k] = c.start == row_recursion_start::free ? c.start_slots[k] : -1;
    }
    rv.n_exog = c.n_exog;
    rv.n_exog_terms = static_cast<int>(c.exog_terms.size());
    for (int t = 0; t < rv.n_exog_terms; ++t) {
      rv.exog_level[t] = c.exog_terms[t].level;
      rv.exog_covariate[t] = c.exog_terms[t].covariate;
      rv.exog_slot[t] = c.exog_terms[t].slot;
    }
    if (c.n_exog > 0) {
      Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> hx(
          "laplace::engine::recursion_exog", n, c.n_exog);
      for (int i = 0; i < n; ++i)
        for (int col = 0; col < c.n_exog; ++col)
          hx(pos[i], col) = c.exog[static_cast<std::size_t>(i) * static_cast<std::size_t>(c.n_exog) + col];
      rv.exog = Kokkos::create_mirror_view_and_copy(mem(), hx);
    }
  }
  rv.n_coefficient_terms = static_cast<int>(c.coefficient_terms.size());
  if (rv.n_coefficient_terms > 0) {
    std::vector<int> cb(static_cast<std::size_t>(rv.n_terms) + 1, 0);
    Kokkos::View<int* [2], Kokkos::LayoutRight, Kokkos::HostSpace> ht("laplace::engine::recursion_coefficient_term",
                                                                      c.coefficient_terms.size());
    int q = 0;
    for (int e = 0; e < rv.n_terms; ++e) {
      for (const auto& ct : c.coefficient_terms)
        if (ct.coefficient == e) ht(q, 0) = ct.covariate, ht(q, 1) = ct.slot, ++q;
      cb[static_cast<std::size_t>(e) + 1] = q;
    }
    Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> hc("laplace::engine::recursion_coefficient_covariate",
                                                                      n, c.n_coefficient_covariates);
    for (int i = 0; i < n; ++i)
      for (int col = 0; col < c.n_coefficient_covariates; ++col)
        hc(pos[i], col) = c.coefficient_covariates[static_cast<std::size_t>(i) *
                                                       static_cast<std::size_t>(c.n_coefficient_covariates) + col];
    rv.coefficient_begin = to_dev(cb, "laplace::engine::recursion_coefficient_begin");
    rv.coefficient_term = Kokkos::create_mirror_view_and_copy(mem(), ht);
    rv.coefficient_covariate = Kokkos::create_mirror_view_and_copy(mem(), hc);
  }
  rv.start = static_cast<int>(c.start);
  rv.start_slot = c.start_slot;
  rv.n_start_terms = static_cast<int>(c.start_terms.size());
  if (rv.n_start_terms > 0) {
    Kokkos::View<int* [3], Kokkos::LayoutRight, Kokkos::HostSpace> ht("laplace::engine::recursion_start_term",
                                                                      c.start_terms.size());
    for (int t = 0; t < rv.n_start_terms; ++t)
      ht(t, 0) = c.start_terms[t].level, ht(t, 1) = c.start_terms[t].covariate, ht(t, 2) = c.start_terms[t].slot;
    Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> hc("laplace::engine::recursion_start_covariate", S,
                                                                      c.n_start_covariates);
    for (int k = 0; k < S; ++k)
      for (int col = 0; col < c.n_start_covariates; ++col)
        hc(k, col) = c.start_covariates[static_cast<std::size_t>(k) * static_cast<std::size_t>(c.n_start_covariates) + col];
    rv.start_term = Kokkos::create_mirror_view_and_copy(mem(), ht);
    rv.start_covariate = Kokkos::create_mirror_view_and_copy(mem(), hc);
  }
  rv.level_slot = c.level_slot;
  if (c.start == row_recursion_start::given) {
    Kokkos::View<double*, Kokkos::HostSpace> h("laplace::engine::recursion_start_given", c.start_given.size());
    for (std::size_t k = 0; k < c.start_given.size(); ++k) h(k) = c.start_given[k];
    rv.start_given = Kokkos::create_mirror_view_and_copy(mem(), h);
  }
  rv.series_begin = to_dev(sb, "laplace::engine::series_begin");
  rv.units = to_dev(units, "laplace::engine::series_units");
  rv.block_of = to_dev(blk, "laplace::engine::block_of");
  if (n_added > 0 || !c.no_response.empty()) {
    std::vector<int> mark(static_cast<std::size_t>(n), 0);
    for (int k = 0; k < n; ++k)
      mark[static_cast<std::size_t>(pos[k])] = k >= n - n_added ? 1 : c.no_response.empty() || c.no_response[k] == 0 ? 0 : 2;
    rv.has_marks = true;
    rv.mark = to_dev(mark, "laplace::engine::unit_marks");
  }
  rv.stride = recursion_store_columns(R, rv.n_states, rv.n_step_slots, L, rv.n_levels).total;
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
