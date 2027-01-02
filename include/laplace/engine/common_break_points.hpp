#pragma once

// Search for break-points common to all the rows of a model (laplace::engine).
//
// A common break-point term adds to one linear predictor, for unit j with explanatory variable z_j and finite
// increasing places psi_1 < ... < psi_K shared by all the units,
//
//   sum_k { delta_kj (z_j - psi_k)_+ + gamma_kj 1(z_j > psi_k) }
//
// where a unit with z_j = psi_k lies on the left. A slope change carries a working column
//
//   w_kj = -delta_kj { 1(z_j > psi_k) + a_k 1(z_j = psi_k) },   a_k in [0, 1],
//
// whose coordinate g_k is the local step in psi_k and is zero at the end of the search. A change with a jump has no
// derivative in psi_k. When the marginal criterion integrates its coefficients the working column is the change of the
// predictor over one interval between neighbouring values of z, with coordinate 0 in every fit, and the determinant of
// the criterion counts it (laplace_marginal_criterion::count_held_coordinates). The search settles the
// places by Muggeo-style iterations with one-sided slope checks at values of z, proposes single places and pairs
// through the score scan of break_point_scan.hpp (falling back to direct fits when a model has no scan), and
// optionally alternates with the Laplace marginal criterion. Host only.

#include <laplace/engine/break_point_scan.hpp>
#include <laplace/engine/inner_curvature.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/unit_values.hpp>
#include <laplace/optimizers/newton.hpp>
#include <laplace/optimizers/proximal_newton.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_break_point_scan
 * \brief What scan_break_points() reads of a fitted model.
 * \see fitted_row_derivatives_of_predictor()
 */
struct fitted_row_derivatives {
  predictor_row_derivatives rows;  ///< derivatives of the rows in the predictor
  symmetric_entries penalty;       ///< second derivatives of the penalties
  std::vector<int> held;           ///< coordinates held, those at a kink of a penalty included
  row_quantity information = row_quantity::expected_information;  ///< the information used
};

/**
 * \ingroup engine_break_point_scan
 * \brief The derivatives of a fitted model that a scan of the places of one more break-point reads.
 *
 * With them scan_break_points() scans a model without break-points, or with some: scan_one_more_break_point() does it for
 * the places that find_common_break_points() has found.
 *
 * \tparam List `distrib_list` of the distributions the model may name.
 * \param spec Specification of the fitted model.
 * \param build Builds the model of a specification (and attaches its law).
 * \param x Its \f$N\f$ coordinates at the fit.
 * \param penalties Its penalties.
 * \param hyperparameters Natural values of their hyperparameters, in order.
 * \param held Coordinates held in the fit.
 * \param predictor Linear predictor that receives the change.
 * \param information `row_quantity::expected_information`, replaced by the observed one where the law has none, or
 *        `row_quantity::observed_information`.
 * \param curvature Curvature that says which coordinates are at a kink of a penalty.
 * \return The derivatives, for scan_break_points().
 * \throws std::invalid_argument as with_row_effects() and row_derivatives_of_predictor().
 * \see scan_break_points(), scan_one_more_break_point(), \ref engine_break_point_scan
 */
template <class List>
fitted_row_derivatives fitted_row_derivatives_of_predictor(
    const row_model_spec& spec, const std::function<row_model(const row_model_spec&)>& build, const std::vector<double>& x,
    const std::vector<penalty_term>& penalties, const std::vector<double>& hyperparameters, const std::vector<int>& held,
    int predictor, row_quantity information = row_quantity::expected_information,
    row_curvature curvature = row_curvature::observed_else_expected) {
  fitted_row_derivatives out;
  out.information = information;
  const row_model with_rows = build(with_row_effects(spec, predictor));
  if (information == row_quantity::expected_information) {
    try {
      out.rows = row_derivatives_of_predictor<List>(with_rows, x, information);
    } catch (const std::invalid_argument&) {
      out.information = row_quantity::observed_information;
    }
  }
  if (out.information != row_quantity::expected_information)
    out.rows = row_derivatives_of_predictor<List>(with_rows, x, out.information);

  const int N = static_cast<int>(x.size());
  const bool kinked = std::any_of(penalties.begin(), penalties.end(), [](const penalty_term& p) {
    return p.penalty && (p.penalty->kinks() != penalty::penalty_kink_geometry::none || p.penalty->beta_regularity() < 2);
  });
  if (!kinked) {
    const penalty_set all(penalties, hyperparameters, N);
    out.penalty = penalty_curvature(all, [&](int j) { return x[static_cast<std::size_t>(j)]; }, N);
    out.held = held;
  } else {
    const row_model model = build(spec);  // the objective keeps its address
    row_model_composite_objective<List, optimizers::sparse_curvature_matrix> objective(model, penalties, hyperparameters,
                                                                                      curvature, held);
    optimizers::optimizer_vector xv("laplace::engine::fitted_row_derivatives::x", x.size());
    for (int j = 0; j < N; ++j) xv(j) = x[static_cast<std::size_t>(j)];
    factorized_inner_curvature<List> factorized(objective, optimizers::optimizer_point(xv), held);
    out.penalty = factorized.penalty_curvature();
    for (int j = 0; j < N; ++j)
      if (factorized.is_held(j)) out.held.push_back(j);
  }
  return out;
}

/**
 * \ingroup engine_common_break_points
 * \brief Design entries of one break-point change in a common_break_point_term.
 * \see common_break_point_term, find_common_break_points(), \ref engine_common_break_points
 */
struct common_break_point_change {
  std::vector<int> slope_entries;  ///< indices into row_model_spec::design, multiplied by \f$(z - \psi)_+\f$
  std::vector<int> jump_entries;   ///< indices into row_model_spec::design, multiplied by \f$\mathbf{1}(z > \psi)\f$
  int working_entry = -1;  ///< index of the entry of the working column; needed for a slope, and for a kind with a jump when the marginal criterion integrates its coefficients; else -1
};

/**
 * \ingroup engine_common_break_points
 * \brief One common break-point term on an explanatory variable `z` in one linear predictor.
 * \see common_break_point_problem, find_common_break_points(), \ref engine_common_break_points
 */
struct common_break_point_term {
  break_point_kind kind = break_point_kind::slope;  ///< break-point kind
  std::vector<double> z;                            ///< explanatory variable (length \f$n\f$)
  std::vector<common_break_point_change> change;    ///< \f$K\f$ changes, in the order of the places
  bool same_equation = true;  ///< the changes have the same columns, so that they may exchange their coefficients
  std::vector<double> start;  ///< \f$K\f$ increasing places, or empty to let the search choose them
};

/**
 * \ingroup engine_common_break_points
 * \brief Problem specification for find_common_break_points().
 * \see common_break_point_options, common_break_points, find_common_break_points(), \ref engine_common_break_points
 */
struct common_break_point_problem {
  row_model_spec spec;                                    ///< values of the equations in the entries of the changes
  std::function<row_model(const row_model_spec&)> build;  ///< builds the model of a specification (and attaches its law)
  std::vector<common_break_point_term> terms;             ///< common break-point terms
  std::vector<penalty_term> penalties;                    ///< penalty terms
  std::vector<penalty_hyperparameter> hyperparameters;    ///< outer hyperparameters of the penalties
  std::vector<double> hyperparameter_start;               ///< free values, one per hyperparameter
  std::vector<int> on_criterion;                          ///< coordinates estimated on the marginal criterion
  std::vector<int> fixed;                                 ///< coordinates held at their value in `start`
  std::vector<double> start;                              ///< \f$N\f$ starting values
  bool marginal = false;  ///< hyperparameters and `on_criterion` are estimated by the marginal criterion; false: \f$F\f$ alone
};

/**
 * \ingroup engine_common_break_points
 * \brief What the callback of a search reads after every fit.
 * \see common_break_point_options, find_common_break_points(), \ref engine_common_break_points
 */
struct common_break_point_progress {
  int round = 0;               ///< rounds begun: 0 while the starting places are chosen
  long fits = 0;               ///< fits of \f$F\f$ so far
  long criterion_fits = 0;     ///< fits of the marginal criterion so far
  bool on_criterion = false;   ///< the last fit was one of the criterion
  double value = std::numeric_limits<double>::quiet_NaN();  ///< its value, \f$F\f$ or \f$V\f$; NaN when it failed
  std::vector<std::vector<double>> place;  ///< `[term][k]` the places of that fit, infinite where not chosen yet
};

/**
 * \ingroup engine_common_break_points
 * \brief Options controlling find_common_break_points().
 * \tparam List `distrib_list` of the distributions the model may name.
 * \see find_common_break_points(), \ref engine_common_break_points
 */
template <class List>
struct common_break_point_options {
  break_point_place_options places;  ///< candidate place rules (`least_values`, `places_per_interval`, `limit`)
  bool trial = true;                 ///< try other places for one and for two break-points at a time
  double place_tolerance = 1e-7;     ///< stopping tolerance on a step, as a share of the range of \f$z\f$
  int round_limit = 30;              ///< maximum alternation rounds when `marginal` is true
  int step_limit = 60;               ///< maximum settling steps per call
  row_quantity scan_information = row_quantity::expected_information;  ///< observed where the law has no expected one
  row_curvature inner_curvature = row_curvature::observed_else_expected;  ///< curvature of the fits of \f$F\f$ (for those of the criterion: `configure`)
  optimizers::newton_optimizer<> inner;                                ///< inner Newton optimizer options
  optimizers::newton_optimizer<> outer;                                ///< outer Newton optimizer options
  std::optional<inner_optimizer_options> inner_optimizer;              ///< the optimizer that runs before `inner` in the fits of \f$F\f$ (for those of the criterion: `configure`); empty: none
  std::optional<optimizers::smooth_optimizer_choice> outer_optimizer;  ///< the optimizer of the criterion, with the tolerance, the budget and the trace of `outer`; empty: `outer` itself
  std::function<void(laplace_marginal_criterion<List>&)> configure;    ///< called on every criterion built, may be empty
  /// called after every fit; a stop, from here or from the `trace` of `inner` or `outer`, ends the search; may be empty
  std::function<optimizers::optimizer_request(const common_break_point_progress&)> trace;
};

/**
 * \ingroup engine_common_break_points
 * \brief Termination status of find_common_break_points(); `stopped`: a callback asked to stop.
 * \see common_break_points, find_common_break_points(), \ref engine_common_break_points
 */
enum class common_break_point_status : int { converged, not_settled, at_limit, not_located, fit_failed, stopped };

/**
 * \ingroup engine_common_break_points
 * \brief Result returned by find_common_break_points().
 * \see find_common_break_points(), common_break_point_status, \ref engine_common_break_points
 */
struct common_break_points {
  common_break_point_status status = common_break_point_status::converged;
  std::string message;                           ///< empty when `converged`
  /// with `fit_failed`, the status of the last fit that failed; `start_not_admissible` also for a value that is not finite
  optimizers::optimizer_status failure = optimizers::optimizer_status::converged;
  /// status of the first fit of the criterion, without the changes; `converged` when `marginal` is false. A failure there
  /// does not end the search, which goes on from the values in the problem
  optimizers::optimizer_status first_criterion_fit = optimizers::optimizer_status::converged;
  std::vector<std::vector<double>> place;        ///< `[term][k]` final break-point places
  std::vector<std::vector<double>> share;        ///< `[term][k]` share (0 off values of \f$z\f$ and for kinds with a jump)
  std::vector<std::vector<double>> lower;        ///< `[term][k]` interval lower end \f$z_{(m)}\f$ for kinds with a jump; empty for a slope
  std::vector<std::vector<double>> upper;        ///< `[term][k]` interval upper end \f$z_{(m+1)}\f$ for kinds with a jump; empty for a slope
  std::vector<std::vector<char>> on_value;       ///< `[term][k]` 1 when the place is a value of \f$z\f$, else 0
  std::vector<std::vector<char>> at_limit;       ///< `[term][k]` 1 when the place is held back by the limits of the search
  std::vector<std::vector<char>> located;        ///< `[term][k]` 0 when the data do not locate the place of a slope; 1 for the kinds with a jump
  std::vector<double> step;                      ///< last \f$g_k\f$ of every place of a slope, in term order (0 for a jump)
  std::vector<double> x;                         ///< model coordinates at the end
  std::vector<double> hyperparameter;            ///< free hyperparameter values at the end
  double objective = std::numeric_limits<double>::quiet_NaN();  ///< \f$F\f$ at the end
  double criterion = std::numeric_limits<double>::quiet_NaN();  ///< \f$V\f$ at the end (NaN without the marginal criterion)
  row_model_spec spec;                           ///< specification with the columns at the final places and shares
  int rounds = 0;                                ///< number of rounds performed
  long fits = 0;                                 ///< number of inner objective fits performed
  long criterion_fits = 0;                       ///< number of marginal criterion fits performed
  long scans = 0;                                ///< number of score scans performed
  std::vector<int> places_tried;                 ///< per term, different places fitted in the last trial of one place
  std::vector<int> places_possible;              ///< per term, places that trial could choose from
  bool trial_by_scan = true;                     ///< false when the places were fitted one by one: no scan for the model, or a coefficient of a change held away from 0
};

inline row_model_spec with_break_point_columns(const common_break_point_problem& problem,
                                               const std::vector<std::vector<double>>& place,
                                               const std::vector<std::vector<double>>& share,
                                               const std::vector<double>& x);

namespace detail_common_break_points {

inline int spec_n_rows(const row_model_spec& spec) {
  if (spec.response_dimension < 1) return 0;
  return static_cast<int>(spec.y.size()) / spec.response_dimension;
}

inline int spec_n_coordinates(const row_model_spec& spec) {
  int N = spec.n_global;
  if (!spec.group.empty()) {
    N += spec.n_groups * spec.group_width;
    for (const auto& cr : spec.crossed)
      if (cr.block < 0) N += cr.n_groups * cr.width;
  }
  return N;
}

// Constant-coefficient columns of an entry: pairs (column index c, coordinate).
inline std::vector<std::pair<int, int>> constant_columns_of_entry(const design_entries& d, int n) {
  std::vector<std::pair<int, int>> out;
  const int w = d.width;
  if (w < 1 || static_cast<int>(d.coefficient.size()) != n * w || static_cast<int>(d.value.size()) != n * w)
    return out;
  for (int c = 0; c < w; ++c) {
    const int coord = d.coefficient[static_cast<std::size_t>(c)];
    if (coord < 0) continue;
    bool constant = true;
    for (int j = 1; j < n; ++j) {
      if (d.coefficient[static_cast<std::size_t>(j) * w + c] != coord) {
        constant = false;
        break;
      }
    }
    if (constant) out.push_back({c, coord});
  }
  return out;
}

// The value in row j of the equation written by `entries`, at the coordinates x.
inline double equation_value(const row_model_spec& spec, const std::vector<int>& entries, int j,
                             const std::vector<double>& x) {
  double v = 0.0;
  for (int ei : entries) {
    const auto& d = spec.design[static_cast<std::size_t>(ei)];
    for (int c = 0; c < d.width; ++c) {
      const std::size_t q = static_cast<std::size_t>(j) * d.width + c;
      if (d.coefficient[q] >= 0) v += d.value[q] * x[static_cast<std::size_t>(d.coefficient[q])];
    }
  }
  return v;
}

// The middles of the intervals before and after the interval of psi, `values` sorted and different; half an interval
// outside the values where there is no interval.
inline std::pair<double, double> neighbour_middles(const std::vector<double>& values, double psi) {
  const std::size_t M = values.size();
  const std::size_t m = static_cast<std::size_t>(std::upper_bound(values.begin(), values.end(), psi) - values.begin());
  if (m < 1 || m >= M)
    throw std::invalid_argument("with_break_point_columns: the place of a jump has no value of z on one side");
  const double lo = values[m - 1], hi = values[m];
  return {m > 1 ? 0.5 * (values[m - 2] + lo) : lo - 0.5 * (hi - lo),
          m + 1 < M ? 0.5 * (hi + values[m + 1]) : hi + 0.5 * (hi - lo)};
}

struct term_info {
  int predictor = -1;
  int K = 0;
  int offset = 0;
  std::vector<double> z_vals;
  double range = 0.0;
  std::vector<std::vector<int>> own;  // [k] unique coordinates in order of first appearance
  std::vector<int> working_coord;     // [k] working coordinate, or -1
};

struct problem_meta {
  int n = 0;
  int N = 0;
  int total_K = 0;
  bool has_kinked = false;
  std::vector<term_info> terms;
  std::vector<int> flat_term;            // [idx] term index
  std::vector<int> flat_k;               // [idx] change index within term
  std::vector<char> in_fixed;            // [N]
  std::vector<char> in_on_criterion;     // [N]
  std::vector<char> read_by_term_pred;   // [N]
  std::vector<char> in_kinked_penalty;   // [N]
};

inline bool admissible_sorted(const std::vector<double>& z_vals, const std::vector<double>& places, int least_values) {
  const int K = static_cast<int>(places.size());
  if (K == 0) return true;
  const int V = static_cast<int>(z_vals.size());
  int prev_n = 0;
  for (int k = 0; k < K; ++k) {
    if (!std::isfinite(places[static_cast<std::size_t>(k)])) return false;
    if (k > 0 && !(places[static_cast<std::size_t>(k)] > places[static_cast<std::size_t>(k - 1)])) return false;
    const int nk = static_cast<int>(std::upper_bound(z_vals.begin(), z_vals.end(), places[static_cast<std::size_t>(k)]) -
                                    z_vals.begin());
    if (k == 0) {
      if (nk < least_values) return false;
    } else {
      if (nk - prev_n < least_values) return false;
    }
    prev_n = nk;
  }
  if (V - prev_n < least_values) return false;
  return true;
}

inline double snap_to_z(const term_info& ti, double psi) {
  if (!std::isfinite(psi)) return psi;
  const double tol = 1e-12 * ti.range;
  const auto it = std::lower_bound(ti.z_vals.begin(), ti.z_vals.end(), psi);
  double best = psi;
  double best_dist = tol;
  if (it != ti.z_vals.end()) {
    const double d = std::abs(*it - psi);
    if (d <= best_dist) {
      best_dist = d;
      best = *it;
    }
  }
  if (it != ti.z_vals.begin()) {
    const double prev = *(it - 1);
    const double d = std::abs(prev - psi);
    if (d <= best_dist) {
      best = prev;
    }
  }
  return best;
}

inline bool is_on_z(const term_info& ti, double psi) {
  if (!std::isfinite(psi)) return false;
  return std::binary_search(ti.z_vals.begin(), ti.z_vals.end(), psi);
}

inline double nearest_z(const term_info& ti, double psi) {
  const auto it = std::lower_bound(ti.z_vals.begin(), ti.z_vals.end(), psi);
  if (it == ti.z_vals.end()) return ti.z_vals.back();
  if (it == ti.z_vals.begin()) return *it;
  const double hi = *it;
  const double lo = *(it - 1);
  return (hi - psi < psi - lo) ? hi : lo;
}

inline std::vector<std::vector<double>> unflatten(const problem_meta& meta, const std::vector<double>& flat) {
  std::vector<std::vector<double>> out(meta.terms.size());
  for (std::size_t t = 0; t < meta.terms.size(); ++t) {
    const int off = meta.terms[t].offset;
    const int K = meta.terms[t].K;
    out[t].assign(flat.begin() + off, flat.begin() + off + K);
  }
  return out;
}

inline std::vector<double> natural_hyperparameters(const common_break_point_problem& problem,
                                                   const std::vector<double>& u) {
  std::vector<double> h(problem.hyperparameters.size());
  for (std::size_t a = 0; a < problem.hyperparameters.size(); ++a) h[a] = problem.hyperparameters[a].map.inverse(u[a]);
  return h;
}

template <class List>
problem_meta validate_and_analyze(const common_break_point_problem& problem,
                                  const common_break_point_options<List>& options) {
  if (problem.terms.empty()) throw std::invalid_argument("find_common_break_points: at least one term is required");
  if (!problem.build) throw std::invalid_argument("find_common_break_points: build must not be empty");
  if (problem.spec.response_dimension < 1 || problem.spec.y.empty())
    throw std::invalid_argument("find_common_break_points: spec has no response rows");
  if (options.places.least_values < 1)
    throw std::invalid_argument("find_common_break_points: least_values must be at least 1");
  if (options.places.places_per_interval < 1)
    throw std::invalid_argument("find_common_break_points: places_per_interval must be at least 1");
  if (options.places.limit < 2) throw std::invalid_argument("find_common_break_points: limit must be at least 2");
  if (!std::isfinite(options.place_tolerance) || options.place_tolerance <= 0.0)
    throw std::invalid_argument("find_common_break_points: place_tolerance must be positive and finite");
  if (options.round_limit < 1) throw std::invalid_argument("find_common_break_points: round_limit must be at least 1");
  if (options.step_limit < 1) throw std::invalid_argument("find_common_break_points: step_limit must be at least 1");

  problem_meta meta;
  meta.n = spec_n_rows(problem.spec);
  meta.N = spec_n_coordinates(problem.spec);
  if (static_cast<int>(problem.start.size()) != meta.N)
    throw std::invalid_argument("find_common_break_points: start must have length N");
  for (double v : problem.start)
    if (!std::isfinite(v)) throw std::invalid_argument("find_common_break_points: start contains a non-finite value");
  if (problem.hyperparameter_start.size() != problem.hyperparameters.size())
    throw std::invalid_argument("find_common_break_points: hyperparameter_start has the wrong length");
  for (double v : problem.hyperparameter_start)
    if (!std::isfinite(v))
      throw std::invalid_argument("find_common_break_points: hyperparameter_start contains a non-finite value");
  if (!problem.marginal && !problem.on_criterion.empty())
    throw std::invalid_argument("find_common_break_points: on_criterion must be empty when marginal is false");

  meta.in_fixed.assign(static_cast<std::size_t>(meta.N), 0);
  for (int c : problem.fixed) {
    if (c < 0 || c >= meta.N)
      throw std::invalid_argument("find_common_break_points: a fixed coordinate is outside [0, N)");
    meta.in_fixed[static_cast<std::size_t>(c)] = 1;
  }
  meta.in_on_criterion.assign(static_cast<std::size_t>(meta.N), 0);
  for (int c : problem.on_criterion) {
    if (c < 0 || c >= meta.N)
      throw std::invalid_argument("find_common_break_points: an on_criterion coordinate is outside [0, N)");
    meta.in_on_criterion[static_cast<std::size_t>(c)] = 1;
  }
  meta.in_kinked_penalty.assign(static_cast<std::size_t>(meta.N), 0);
  for (const auto& pt : problem.penalties) {
    if (!pt.penalty) continue;
    const bool kinked = pt.penalty->kinks() != penalty::penalty_kink_geometry::none || pt.penalty->beta_regularity() < 2;
    if (kinked) {
      meta.has_kinked = true;
      for (const auto& rep : pt.replicates)
        for (int c : rep)
          if (c >= 0 && c < meta.N) meta.in_kinked_penalty[static_cast<std::size_t>(c)] = 1;
    }
  }

  const int n_design = static_cast<int>(problem.spec.design.size());
  std::vector<char> used_entry(static_cast<std::size_t>(n_design), 0);
  std::vector<char> term_pred_used(static_cast<std::size_t>(std::max(1, problem.spec.n_predictors)), 0);

  meta.terms.resize(problem.terms.size());
  int offset = 0;
  for (std::size_t t = 0; t < problem.terms.size(); ++t) {
    const auto& term = problem.terms[t];
    auto& ti = meta.terms[t];
    if (static_cast<int>(term.z.size()) != meta.n)
      throw std::invalid_argument("find_common_break_points: z has the wrong length");
    for (double v : term.z)
      if (!std::isfinite(v)) throw std::invalid_argument("find_common_break_points: z contains a non-finite value");
    const int K = static_cast<int>(term.change.size());
    if (K < 1 || K > 5) throw std::invalid_argument("find_common_break_points: K must lie in [1, 5]");

    ti.K = K;
    ti.offset = offset;
    ti.z_vals = term.z;
    std::sort(ti.z_vals.begin(), ti.z_vals.end());
    ti.z_vals.erase(std::unique(ti.z_vals.begin(), ti.z_vals.end()), ti.z_vals.end());
    const int V = static_cast<int>(ti.z_vals.size());
    if (V < (K + 1) * options.places.least_values)
      throw std::invalid_argument(
          "find_common_break_points: fewer different values of z than (K + 1) times least_values");
    ti.range = ti.z_vals.back() - ti.z_vals.front();

    ti.own.resize(static_cast<std::size_t>(K));
    ti.working_coord.assign(static_cast<std::size_t>(K), -1);

    auto claim_entry = [&](int ei) {
      if (ei < 0 || ei >= n_design)
        throw std::invalid_argument("find_common_break_points: a design entry index is out of range");
      if (used_entry[static_cast<std::size_t>(ei)])
        throw std::invalid_argument("find_common_break_points: a design entry index is used twice");
      used_entry[static_cast<std::size_t>(ei)] = 1;
      const int p = problem.spec.design[static_cast<std::size_t>(ei)].predictor;
      if (ti.predictor < 0) ti.predictor = p;
      else if (ti.predictor != p)
        throw std::invalid_argument("find_common_break_points: entries of one term are in different predictors");
    };

    for (int k = 0; k < K; ++k) {
      const auto& ch = term.change[static_cast<std::size_t>(k)];
      if (term.kind == break_point_kind::slope) {
        if (ch.slope_entries.empty())
          throw std::invalid_argument("find_common_break_points: a slope change must have slope_entries");
        if (ch.working_entry < 0)
          throw std::invalid_argument("find_common_break_points: a slope change must have a working_entry");
        if (!ch.jump_entries.empty())
          throw std::invalid_argument("find_common_break_points: a slope change must not have jump_entries");
      } else if (term.kind == break_point_kind::jump) {
        if (!ch.slope_entries.empty())
          throw std::invalid_argument("find_common_break_points: a jump change must not have slope_entries");
        if (ch.jump_entries.empty())
          throw std::invalid_argument("find_common_break_points: a jump change must have jump_entries");
      } else {
        if (ch.slope_entries.empty() || ch.jump_entries.empty())
          throw std::invalid_argument(
              "find_common_break_points: a slope_and_jump change must have both slope_entries and jump_entries");
      }

      for (int ei : ch.slope_entries) claim_entry(ei);
      for (int ei : ch.jump_entries) claim_entry(ei);
      if (ch.working_entry >= 0) {
        claim_entry(ch.working_entry);
        const auto& wd = problem.spec.design[static_cast<std::size_t>(ch.working_entry)];
        if (wd.width != 1)
          throw std::invalid_argument("find_common_break_points: a working entry must have width 1");
        if (static_cast<int>(wd.coefficient.size()) != meta.n || static_cast<int>(wd.value.size()) != meta.n)
          throw std::invalid_argument("find_common_break_points: a working entry has the wrong length");
        const int gc = wd.coefficient[0];
        if (gc < 0 || gc >= meta.N)
          throw std::invalid_argument("find_common_break_points: a working entry has an invalid coordinate");
        for (int j = 1; j < meta.n; ++j)
          if (wd.coefficient[static_cast<std::size_t>(j)] != gc)
            throw std::invalid_argument(
                "find_common_break_points: a working entry must have the same coordinate in every row");
        ti.working_coord[static_cast<std::size_t>(k)] = gc;
      }

      // Build own[k]: unique coordinates in order of first appearance over slope_entries then jump_entries, rows, cols.
      std::vector<char> seen(static_cast<std::size_t>(meta.N), 0);
      auto collect_own = [&](const std::vector<int>& entries) {
        for (int ei : entries) {
          const auto& d = problem.spec.design[static_cast<std::size_t>(ei)];
          const int w = d.width;
          for (int j = 0; j < meta.n; ++j) {
            for (int c = 0; c < w; ++c) {
              const int coord = d.coefficient[static_cast<std::size_t>(j) * w + c];
              if (coord < 0) continue;
              if (coord >= meta.N)
                throw std::invalid_argument("find_common_break_points: a change entry coordinate is outside [0, N)");
              if (!seen[static_cast<std::size_t>(coord)]) {
                seen[static_cast<std::size_t>(coord)] = 1;
                ti.own[static_cast<std::size_t>(k)].push_back(coord);
              }
            }
          }
        }
      };
      collect_own(ch.slope_entries);
      collect_own(ch.jump_entries);

      if (problem.marginal) {
        if (term.kind == break_point_kind::slope) {
          const bool g_on = meta.in_on_criterion[static_cast<std::size_t>(ti.working_coord[static_cast<std::size_t>(k)])] != 0;
          for (int ei : ch.slope_entries) {
            const auto cols = constant_columns_of_entry(problem.spec.design[static_cast<std::size_t>(ei)], meta.n);
            for (const auto& [col, coord] : cols) {
              (void)col;
              if (meta.in_fixed[static_cast<std::size_t>(coord)]) continue;
              const bool c_on = meta.in_on_criterion[static_cast<std::size_t>(coord)] != 0;
              if (c_on != g_on)
                throw std::invalid_argument(
                    "find_common_break_points: the working coordinate of a slope must be in on_criterion exactly when "
                    "the coordinates of the constant-coefficient columns of its slope_entries that are not fixed are");
            }
          }
        }
      }
      if (term.kind != break_point_kind::slope) {
        int integrated = 0, on_criterion = 0;
        auto count_columns = [&](const std::vector<int>& entries) {
          for (int ei : entries)
            for (const auto& [col, coord] :
                 constant_columns_of_entry(problem.spec.design[static_cast<std::size_t>(ei)], meta.n)) {
              (void)col;
              if (meta.in_fixed[static_cast<std::size_t>(coord)]) continue;
              ++(meta.in_on_criterion[static_cast<std::size_t>(coord)] ? on_criterion : integrated);
            }
        };
        if (problem.marginal) {
          count_columns(ch.slope_entries);
          count_columns(ch.jump_entries);
        }
        if (integrated > 0 && on_criterion > 0)
          throw std::invalid_argument(
              "find_common_break_points: the coefficients of a jump must be all on the criterion or all integrated");
        if (integrated == 0 && ch.working_entry >= 0)
          throw std::invalid_argument(
              "find_common_break_points: a jump whose coefficients are not integrated by the marginal criterion must "
              "not have a working_entry");
        if (integrated > 0) {
          if (ch.working_entry < 0)
            throw std::invalid_argument(
                "find_common_break_points: a jump whose coefficients are integrated by the marginal criterion must have "
                "a working_entry, the column that the determinant counts");
          const int gc = ti.working_coord[static_cast<std::size_t>(k)];
          bool read = meta.in_on_criterion[static_cast<std::size_t>(gc)] != 0;
          for (const auto& pt : problem.penalties)
            for (const auto& rep : pt.replicates) read = read || std::find(rep.begin(), rep.end(), gc) != rep.end();
          if (read)
            throw std::invalid_argument(
                "find_common_break_points: the working coordinate of a jump must be read by no penalty and must not be "
                "on the criterion");
          if (meta.has_kinked)
            throw std::invalid_argument(
                "find_common_break_points: a jump counted by the marginal criterion with a penalty with kinks is not in "
                "this version");
        }
      }

      meta.flat_term.push_back(static_cast<int>(t));
      meta.flat_k.push_back(k);
    }

    if (term.same_equation) {
      const std::size_t len0 = ti.own[0].size();
      for (int k = 1; k < K; ++k)
        if (ti.own[static_cast<std::size_t>(k)].size() != len0)
          throw std::invalid_argument(
              "find_common_break_points: with same_equation the changes of a term must have the same number of coordinates");
    }

    if (!term.start.empty()) {
      if (static_cast<int>(term.start.size()) != K)
        throw std::invalid_argument("find_common_break_points: term start must have length K");
      for (int k = 0; k < K; ++k) {
        if (!std::isfinite(term.start[static_cast<std::size_t>(k)]))
          throw std::invalid_argument("find_common_break_points: term start contains a non-finite value");
        if (k > 0 && !(term.start[static_cast<std::size_t>(k)] > term.start[static_cast<std::size_t>(k - 1)]))
          throw std::invalid_argument("find_common_break_points: term start must be strictly increasing");
      }
      if (!admissible_sorted(ti.z_vals, term.start, options.places.least_values))
        throw std::invalid_argument("find_common_break_points: term start is not admissible");
    }

    if (ti.predictor >= 0 && ti.predictor < static_cast<int>(term_pred_used.size()))
      term_pred_used[static_cast<std::size_t>(ti.predictor)] = 1;
    offset += K;
  }
  meta.total_K = offset;

  meta.read_by_term_pred.assign(static_cast<std::size_t>(meta.N), 0);
  for (const auto& d : problem.spec.design) {
    if (d.predictor < 0 || d.predictor >= static_cast<int>(term_pred_used.size()) ||
        !term_pred_used[static_cast<std::size_t>(d.predictor)])
      continue;
    for (int coord : d.coefficient)
      if (coord >= 0 && coord < meta.N) meta.read_by_term_pred[static_cast<std::size_t>(coord)] = 1;
  }

  return meta;
}

struct f_fit_result {
  bool ok = false;
  double value = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> x;
  std::vector<double> ll_gradient;
};

struct search_state {
  std::vector<double> place;           // [total_K]
  std::vector<double> share;           // [total_K]
  std::vector<double> x;               // [N]
  std::vector<double> hyperparameter;  // [n_hyp]
  double objective = std::numeric_limits<double>::quiet_NaN();
  double criterion = std::numeric_limits<double>::quiet_NaN();
};

struct settle_outcome {
  bool settled = false;
  bool fit_failed = false;
  std::vector<char> at_limit;  // [total_K]
  std::vector<double> step;    // [total_K]
};

template <class List>
struct search_context {
  const common_break_point_problem& problem;
  const common_break_point_options<List>& options;
  problem_meta meta;
  row_quantity scan_info;
  long fits = 0;
  long criterion_fits = 0;
  long scans = 0;
  std::vector<int> places_tried;
  std::vector<int> places_possible;
  bool trial_by_scan = true;
  int round = 0;
  bool stopped = false;  // a callback asked to stop: every fit after it fails at once
  int held_place = -1;   // a place that stays where it is while the others are searched (common_break_point_interval_of)

  optimizers::optimizer_status failure = optimizers::optimizer_status::converged;  // of the last fit that failed

  // after a fit: notes a stop of its optimizer, and tells the callback
  void report(optimizers::optimizer_status status, bool on_criterion, double value, const std::vector<double>& flat_places) {
    if (status == optimizers::optimizer_status::stopped_by_request) stopped = true;
    if (!optimizers::optimizer_succeeded(status))
      failure = status;
    else if (!std::isfinite(value))
      failure = optimizers::optimizer_status::start_not_admissible;
    if (stopped || !options.trace) return;
    if (options.trace({round, fits, criterion_fits, on_criterion, value, unflatten(meta, flat_places)}) ==
        optimizers::optimizer_request::stop)
      stopped = true;
  }

  search_context(const common_break_point_problem& p, const common_break_point_options<List>& o, problem_meta m)
      : problem(p), options(o), meta(std::move(m)), scan_info(o.scan_information),
        places_tried(p.terms.size(), 0), places_possible(p.terms.size(), 0) {
    // the scan measures effects that start at 0, so a change with a coefficient held elsewhere is searched by fits
    for (const auto& ti : meta.terms)
      for (const auto& own : ti.own)
        for (int c : own)
          if (meta.in_fixed[static_cast<std::size_t>(c)] && p.start[static_cast<std::size_t>(c)] != 0.0) trial_by_scan = false;
  }

  bool admissible_all(const std::vector<double>& flat_places) const {
    for (std::size_t t = 0; t < meta.terms.size(); ++t) {
      const auto& ti = meta.terms[t];
      std::vector<double> active;
      active.reserve(static_cast<std::size_t>(ti.K));
      for (int k = 0; k < ti.K; ++k) {
        const double v = flat_places[static_cast<std::size_t>(ti.offset + k)];
        if (std::isfinite(v)) active.push_back(v);
      }
      if (!admissible_sorted(ti.z_vals, active, options.places.least_values)) return false;
    }
    return true;
  }

  std::vector<int> held_for_f(const std::vector<double>& flat_places, const std::vector<char>& free_working) const {
    std::vector<char> h(static_cast<std::size_t>(meta.N), 0);
    for (int c = 0; c < meta.N; ++c) {
      if (meta.in_fixed[static_cast<std::size_t>(c)]) h[static_cast<std::size_t>(c)] = 1;
      if (meta.in_on_criterion[static_cast<std::size_t>(c)] && !meta.read_by_term_pred[static_cast<std::size_t>(c)])
        h[static_cast<std::size_t>(c)] = 1;
    }
    for (int idx = 0; idx < meta.total_K; ++idx) {
      const int t = meta.flat_term[static_cast<std::size_t>(idx)];
      const int k = meta.flat_k[static_cast<std::size_t>(idx)];
      const auto& ti = meta.terms[static_cast<std::size_t>(t)];
      const bool active = std::isfinite(flat_places[static_cast<std::size_t>(idx)]);
      const int gc = ti.working_coord[static_cast<std::size_t>(k)];
      if (gc >= 0) {
        if (!active || !free_working[static_cast<std::size_t>(idx)]) {
          if (!meta.in_kinked_penalty[static_cast<std::size_t>(gc)]) h[static_cast<std::size_t>(gc)] = 1;
        }
      }
      if (!active) {
        for (int c : ti.own[static_cast<std::size_t>(k)]) {
          if (!meta.in_kinked_penalty[static_cast<std::size_t>(c)]) h[static_cast<std::size_t>(c)] = 1;
        }
      }
    }
    std::vector<int> out;
    for (int c = 0; c < meta.N; ++c)
      if (h[static_cast<std::size_t>(c)]) out.push_back(c);
    return out;
  }

  std::vector<double> prepare_x0_for_f(const std::vector<double>& flat_places, const std::vector<double>& x0) const {
    std::vector<double> out = x0;
    for (int c : problem.fixed) out[static_cast<std::size_t>(c)] = problem.start[static_cast<std::size_t>(c)];
    for (int idx = 0; idx < meta.total_K; ++idx) {
      const int t = meta.flat_term[static_cast<std::size_t>(idx)];
      const int k = meta.flat_k[static_cast<std::size_t>(idx)];
      const auto& ti = meta.terms[static_cast<std::size_t>(t)];
      const int gc = ti.working_coord[static_cast<std::size_t>(k)];
      if (gc >= 0) out[static_cast<std::size_t>(gc)] = 0.0;
      if (!std::isfinite(flat_places[static_cast<std::size_t>(idx)])) {
        for (int c : ti.own[static_cast<std::size_t>(k)]) out[static_cast<std::size_t>(c)] = 0.0;
      }
    }
    return out;
  }

  const inner_optimizer_options* chosen_inner() const { return options.inner_optimizer ? &*options.inner_optimizer : nullptr; }

  f_fit_result objective_fit(const std::vector<double>& flat_places, const std::vector<double>& flat_shares,
                             const std::vector<double>& x0, const std::vector<double>& hyper_u,
                             const std::vector<char>& free_working) {
    f_fit_result res;
    if (stopped) return res;
    ++fits;
    const auto p_nested = unflatten(meta, flat_places);
    const auto s_nested = unflatten(meta, flat_shares);
    const row_model_spec spec = with_break_point_columns(problem, p_nested, s_nested, x0);
    const row_model model = problem.build(spec);
    const std::vector<double> h_nat = natural_hyperparameters(problem, hyper_u);
    const std::vector<int> held = held_for_f(flat_places, free_working);
    const std::vector<double> x0_clean = prepare_x0_for_f(flat_places, x0);

    optimizers::optimizer_vector x0v("laplace::engine::common_bp::x0", static_cast<std::size_t>(meta.N));
    for (int j = 0; j < meta.N; ++j) x0v(j) = x0_clean[static_cast<std::size_t>(j)];
    optimizers::optimizer_vector gv("laplace::engine::common_bp::g", static_cast<std::size_t>(meta.N));

    if (!meta.has_kinked) {
      row_model_objective<List, optimizers::sparse_curvature_matrix> obj(
          model, problem.penalties, h_nat, options.inner_curvature, held);
      const inner_fit_report rep = fit_inner_with(obj, optimizers::optimizer_point(x0v), options.inner, chosen_inner());
      report(rep.optimizer.status, false, rep.optimizer.value, flat_places);
      if (!optimizers::optimizer_succeeded(rep.optimizer.status) || !std::isfinite(rep.optimizer.value)) return res;
      (void)obj.value_gradient(optimizers::optimizer_point(rep.optimizer.point), gv);
      res.ok = true;
      res.value = rep.optimizer.value;
      res.x.resize(static_cast<std::size_t>(meta.N));
      for (int j = 0; j < meta.N; ++j) res.x[static_cast<std::size_t>(j)] = rep.optimizer.point(j);
      res.ll_gradient = obj.last_assembly().gradient;
      return res;
    }

    row_model_composite_objective<List, optimizers::sparse_curvature_matrix> obj(
        model, problem.penalties, h_nat, options.inner_curvature, held);
    optimizers::proximal_newton_optimizer<> prox;
    prox.stop_rule = options.inner.stop_rule;
    prox.max_iterations = std::max(prox.max_iterations, options.inner.max_iterations);
    if (options.inner_optimizer)
      if (const auto* s = std::get_if<optimizers::proximal_newton_settings>(&options.inner_optimizer->choice))
        prox = optimizers::make_optimizer(*s, options.inner_optimizer->limits);
    prox.trace = options.inner.trace;
    const inner_fit_report rep = fit_inner_with(obj, optimizers::optimizer_point(x0v), prox, chosen_inner());
    report(rep.optimizer.status, false, rep.optimizer.value, flat_places);
    if (!optimizers::optimizer_succeeded(rep.optimizer.status) || !std::isfinite(rep.optimizer.value)) return res;
    (void)obj.value_gradient(optimizers::optimizer_point(rep.optimizer.point), gv);
    res.ok = true;
    res.value = rep.optimizer.value;
    res.x.resize(static_cast<std::size_t>(meta.N));
    for (int j = 0; j < meta.N; ++j) res.x[static_cast<std::size_t>(j)] = rep.optimizer.point(j);
    res.ll_gradient = obj.smooth().last_assembly().gradient;
    return res;
  }

  // The fits of F at given places, shares and working coordinates 0, kept while the hyperparameters and the coordinates
  // that only the criterion moves stay the same: the trials of a search come back to the same places.
  std::vector<double> known_at;
  std::map<std::vector<double>, f_fit_result> known_fits;
  std::set<std::vector<double>> settled_from;  // the starts that settle() has followed to their end

  void keep_known_fits_of(const search_state& st) {
    std::vector<double> at = st.hyperparameter;
    for (int c : problem.on_criterion)
      if (!meta.read_by_term_pred[static_cast<std::size_t>(c)]) at.push_back(st.x[static_cast<std::size_t>(c)]);
    if (at == known_at) return;
    known_at = std::move(at);
    known_fits.clear();
    settled_from.clear();
  }

  f_fit_result fit_at_places(const std::vector<double>& flat_places, const std::vector<double>& x0, const search_state& st) {
    const auto it = known_fits.find(flat_places);
    if (it != known_fits.end()) return it->second;
    f_fit_result fr = objective_fit(flat_places, std::vector<double>(static_cast<std::size_t>(meta.total_K), 0.0), x0,
                                    st.hyperparameter, std::vector<char>(static_cast<std::size_t>(meta.total_K), 0));
    if (fr.ok) known_fits.emplace(flat_places, fr);
    return fr;
  }

  bool one_sided_f(const std::vector<double>& flat_places, const std::vector<double>& x,
                   std::vector<double>& G0, std::vector<double>& G1) {
    const std::vector<double> s0(static_cast<std::size_t>(meta.total_K), 0.0);
    const std::vector<double> s1(static_cast<std::size_t>(meta.total_K), 1.0);
    const auto p_nested = unflatten(meta, flat_places);

    std::vector<double> x_zero_g = x;
    for (int idx = 0; idx < meta.total_K; ++idx) {
      const int gc = meta.terms[static_cast<std::size_t>(meta.flat_term[static_cast<std::size_t>(idx)])]
                         .working_coord[static_cast<std::size_t>(meta.flat_k[static_cast<std::size_t>(idx)])];
      if (gc >= 0) x_zero_g[static_cast<std::size_t>(gc)] = 0.0;
    }

    auto eval_grad = [&](const std::vector<double>& shares, std::vector<double>& out_g) -> bool {
      const row_model_spec spec = with_break_point_columns(problem, p_nested, unflatten(meta, shares), x_zero_g);
      const row_model model = problem.build(spec);
      Kokkos::View<double*, row_model_view::mem> xd("laplace::engine::common_bp::one_sided_x", meta.N);
      auto hx = Kokkos::create_mirror_view(xd);
      for (int j = 0; j < meta.N; ++j) hx(j) = x_zero_g[static_cast<std::size_t>(j)];
      Kokkos::deep_copy(xd, hx);
      row_assembly a;
      assemble_row_model<List>(model, xd, row_quantity::gradient, a);
      out_g.assign(static_cast<std::size_t>(meta.total_K), 0.0);
      for (int idx = 0; idx < meta.total_K; ++idx) {
        const int gc = meta.terms[static_cast<std::size_t>(meta.flat_term[static_cast<std::size_t>(idx)])]
                           .working_coord[static_cast<std::size_t>(meta.flat_k[static_cast<std::size_t>(idx)])];
        if (gc >= 0 && std::isfinite(flat_places[static_cast<std::size_t>(idx)])) {
          const double v = a.gradient[static_cast<std::size_t>(gc)];
          if (!std::isfinite(v)) return false;
          out_g[static_cast<std::size_t>(idx)] = v;
        }
      }
      return true;
    };

    return eval_grad(s0, G0) && eval_grad(s1, G1);
  }

  // Marginal criterion helper: constructs outer_coords and fixed_coords for a given set of active places and
  // free_outer_working mask (for slopes whose working coordinate is in on_criterion), and the working coordinates of
  // the active jumps, held at 0 and counted in the determinant.
  void marginal_lists(const std::vector<double>& flat_places, const std::vector<char>& free_outer_working,
                      std::vector<int>& outer_coords, std::vector<int>& fixed_coords,
                      std::vector<int>& counted_coords) const {
    std::vector<char> to_fix(static_cast<std::size_t>(meta.N), 0);
    for (int c : problem.fixed) to_fix[static_cast<std::size_t>(c)] = 1;

    counted_coords.clear();
    std::vector<char> leave_outer(static_cast<std::size_t>(meta.N), 0);
    for (int idx = 0; idx < meta.total_K; ++idx) {
      const int t = meta.flat_term[static_cast<std::size_t>(idx)];
      const int k = meta.flat_k[static_cast<std::size_t>(idx)];
      const auto& ti = meta.terms[static_cast<std::size_t>(t)];
      const bool active = std::isfinite(flat_places[static_cast<std::size_t>(idx)]);
      const int gc = ti.working_coord[static_cast<std::size_t>(k)];
      if (!active) {
        for (int c : ti.own[static_cast<std::size_t>(k)]) {
          if (!meta.in_kinked_penalty[static_cast<std::size_t>(c)]) {
            leave_outer[static_cast<std::size_t>(c)] = 1;
            to_fix[static_cast<std::size_t>(c)] = 1;
          }
        }
        if (gc >= 0 && !meta.in_kinked_penalty[static_cast<std::size_t>(gc)]) {
          leave_outer[static_cast<std::size_t>(gc)] = 1;
          to_fix[static_cast<std::size_t>(gc)] = 1;
        }
      } else if (gc >= 0 && problem.terms[static_cast<std::size_t>(t)].kind != break_point_kind::slope) {
        to_fix[static_cast<std::size_t>(gc)] = 1;
        counted_coords.push_back(gc);
      } else if (gc >= 0 && meta.in_on_criterion[static_cast<std::size_t>(gc)]) {
        if (!free_outer_working[static_cast<std::size_t>(idx)]) {
          leave_outer[static_cast<std::size_t>(gc)] = 1;
          to_fix[static_cast<std::size_t>(gc)] = 1;
        }
      }
    }

    outer_coords.clear();
    for (int c : problem.on_criterion) {
      if (!leave_outer[static_cast<std::size_t>(c)] && !to_fix[static_cast<std::size_t>(c)]) outer_coords.push_back(c);
    }
    fixed_coords.clear();
    for (int c = 0; c < meta.N; ++c)
      if (to_fix[static_cast<std::size_t>(c)]) fixed_coords.push_back(c);
  }

  struct v_fit_result {
    bool ok = false;
    double value = std::numeric_limits<double>::quiet_NaN();
    double inner_f = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> x;
    std::vector<double> hyperparameter;
  };

  v_fit_result marginal_fit(const std::vector<double>& flat_places, const std::vector<double>& flat_shares,
                            const std::vector<double>& x0, const std::vector<double>& hyper_u,
                            const std::vector<char>& free_outer_working) {
    v_fit_result res;
    if (stopped) return res;
    ++criterion_fits;
    const auto p_nested = unflatten(meta, flat_places);
    const auto s_nested = unflatten(meta, flat_shares);
    const row_model_spec spec = with_break_point_columns(problem, p_nested, s_nested, x0);
    const row_model model = problem.build(spec);

    std::vector<int> outer_coords, fixed_coords, counted_coords;
    marginal_lists(flat_places, free_outer_working, outer_coords, fixed_coords, counted_coords);

    std::vector<double> x0_clean = prepare_x0_for_f(flat_places, x0);

    laplace_marginal_criterion<List> crit(model, problem.penalties, problem.hyperparameters, outer_coords, fixed_coords,
                                          x0_clean, options.inner);
    if (options.configure) options.configure(crit);
    if (!counted_coords.empty()) crit.count_held_coordinates(counted_coords);

    const int n_hyp = static_cast<int>(problem.hyperparameters.size());
    const int n_out = crit.n_outer();
    optimizers::optimizer_vector u0("laplace::engine::common_bp::u0", static_cast<std::size_t>(n_out));
    for (int a = 0; a < n_hyp; ++a) u0(a) = hyper_u[static_cast<std::size_t>(a)];
    for (std::size_t i = 0; i < outer_coords.size(); ++i)
      u0(n_hyp + static_cast<int>(i)) = x0_clean[static_cast<std::size_t>(outer_coords[i])];

    if (n_out == 0) {
      const double v = crit.value(optimizers::optimizer_point(u0));
      report(crit.stop_requested() ? optimizers::optimizer_status::stopped_by_request : optimizers::optimizer_status::converged, true, v,
             flat_places);
      if (!std::isfinite(v)) return res;
      res.ok = true;
      res.value = v;
      res.inner_f = crit.inner_value();
      res.x = crit.inner_point();
      res.hyperparameter = hyper_u;
      return res;
    }

    const marginal_fit_report rep =
        options.outer_optimizer
            ? fit_marginal(crit, optimizers::optimizer_point(u0),
                           optimizers::chosen_optimizer{*options.outer_optimizer,
                                                        {options.outer.stop_rule.tolerance, options.outer.max_iterations},
                                                        options.outer.trace})
            : fit_marginal(crit, optimizers::optimizer_point(u0), options.outer);
    report(rep.optimizer.status, true, rep.optimizer.value, flat_places);
    if (!optimizers::optimizer_succeeded(rep.optimizer.status) || !std::isfinite(rep.optimizer.value)) return res;
    if (!rep.criterion_at_optimum) {
      const double v_check = crit.value(optimizers::optimizer_point(rep.optimizer.point));
      if (!std::isfinite(v_check)) {
        failure = optimizers::optimizer_status::start_not_admissible;
        return res;
      }
    }
    res.ok = true;
    res.value = rep.optimizer.value;
    res.inner_f = crit.inner_value();
    res.x = crit.inner_point();
    res.hyperparameter.resize(static_cast<std::size_t>(n_hyp));
    for (int a = 0; a < n_hyp; ++a) res.hyperparameter[static_cast<std::size_t>(a)] = rep.optimizer.point(a);
    for (std::size_t i = 0; i < outer_coords.size(); ++i)
      res.x[static_cast<std::size_t>(outer_coords[i])] = rep.optimizer.point(n_hyp + static_cast<int>(i));
    return res;
  }

  bool one_sided_v(const std::vector<double>& flat_places, const std::vector<double>& base_shares,
                   const search_state& st, const std::vector<char>& movable,
                   std::vector<double>& G0, std::vector<double>& G1) {
    std::vector<double> s0 = base_shares;
    std::vector<double> s1 = base_shares;
    for (int idx = 0; idx < meta.total_K; ++idx) {
      if (movable[static_cast<std::size_t>(idx)]) {
        s0[static_cast<std::size_t>(idx)] = 0.0;
        s1[static_cast<std::size_t>(idx)] = 1.0;
      }
    }
    const auto p_nested = unflatten(meta, flat_places);
    std::vector<int> outer_coords, fixed_coords, counted_coords;
    marginal_lists(flat_places, movable, outer_coords, fixed_coords, counted_coords);

    std::vector<double> x0_clean = prepare_x0_for_f(flat_places, st.x);
    const int n_hyp = static_cast<int>(problem.hyperparameters.size());
    const int n_out = n_hyp + static_cast<int>(outer_coords.size());
    optimizers::optimizer_vector u("laplace::engine::common_bp::u_os", static_cast<std::size_t>(n_out));
    for (int a = 0; a < n_hyp; ++a) u(a) = st.hyperparameter[static_cast<std::size_t>(a)];
    std::map<int, int> coord_to_outer_idx;
    for (std::size_t i = 0; i < outer_coords.size(); ++i) {
      const int c = outer_coords[i];
      u(n_hyp + static_cast<int>(i)) = x0_clean[static_cast<std::size_t>(c)];
      coord_to_outer_idx[c] = n_hyp + static_cast<int>(i);
    }

    auto eval_grad = [&](const std::vector<double>& shares, std::vector<double>& out_g) -> bool {
      const row_model_spec spec = with_break_point_columns(problem, p_nested, unflatten(meta, shares), st.x);
      const row_model model = problem.build(spec);
      laplace_marginal_criterion<List> crit(model, problem.penalties, problem.hyperparameters, outer_coords,
                                            fixed_coords, x0_clean, options.inner);
      if (options.configure) options.configure(crit);
      if (!counted_coords.empty()) crit.count_held_coordinates(counted_coords);
      optimizers::optimizer_vector g("laplace::engine::common_bp::g_os", static_cast<std::size_t>(n_out));
      const double v = crit.value_gradient(optimizers::optimizer_point(u), g);
      if (!std::isfinite(v)) return false;
      out_g.assign(static_cast<std::size_t>(meta.total_K), 0.0);
      for (int idx = 0; idx < meta.total_K; ++idx) {
        if (!movable[static_cast<std::size_t>(idx)]) continue;
        const int gc = meta.terms[static_cast<std::size_t>(meta.flat_term[static_cast<std::size_t>(idx)])]
                           .working_coord[static_cast<std::size_t>(meta.flat_k[static_cast<std::size_t>(idx)])];
        const auto it = coord_to_outer_idx.find(gc);
        if (it == coord_to_outer_idx.end()) return false;
        const double gv = g(it->second);
        if (!std::isfinite(gv)) return false;
        out_g[static_cast<std::size_t>(idx)] = gv;
      }
      return true;
    };

    return eval_grad(s0, G0) && eval_grad(s1, G1);
  }

  // Generic settle iteration (section 5) templated over an evaluator.
  template <class Eval>
  settle_outcome settle(search_state& st, double& cur_value, Eval& eval) {
    settle_outcome out;
    out.at_limit.assign(static_cast<std::size_t>(meta.total_K), 0);
    out.step.assign(static_cast<std::size_t>(meta.total_K), 0.0);

    bool any_movable = false;
    for (int idx = 0; idx < meta.total_K; ++idx)
      if (eval.movable[static_cast<std::size_t>(idx)]) any_movable = true;
    if (!any_movable) {
      out.settled = true;
      return out;
    }

    // Snap movable places that are already within 1e-12 * range(z) of a value of z.
    for (int idx = 0; idx < meta.total_K; ++idx) {
      if (!eval.movable[static_cast<std::size_t>(idx)]) continue;
      const auto& ti = meta.terms[static_cast<std::size_t>(meta.flat_term[static_cast<std::size_t>(idx)])];
      st.place[static_cast<std::size_t>(idx)] = snap_to_z(ti, st.place[static_cast<std::size_t>(idx)]);
    }

    std::vector<double> prev_step(static_cast<std::size_t>(meta.total_K), 0.0);
    std::vector<double> G0(static_cast<std::size_t>(meta.total_K), 0.0);
    std::vector<double> G1(static_cast<std::size_t>(meta.total_K), 0.0);

    for (int iter = 0; iter < options.step_limit; ++iter) {
      std::vector<char> step_movable = eval.movable;
      bool any_on_z = false;
      for (int idx = 0; idx < meta.total_K; ++idx) {
        if (!step_movable[static_cast<std::size_t>(idx)]) continue;
        const auto& ti = meta.terms[static_cast<std::size_t>(meta.flat_term[static_cast<std::size_t>(idx)])];
        if (is_on_z(ti, st.place[static_cast<std::size_t>(idx)])) {
          any_on_z = true;
        } else {
          st.share[static_cast<std::size_t>(idx)] = 0.0;
        }
      }

      if (any_on_z) {
        if (!eval.one_sided(st.place, st.share, st, G0, G1)) {
          out.settled = false;
          return out;
        }
        for (int idx = 0; idx < meta.total_K; ++idx) {
          if (!step_movable[static_cast<std::size_t>(idx)]) continue;
          const auto& ti = meta.terms[static_cast<std::size_t>(meta.flat_term[static_cast<std::size_t>(idx)])];
          if (!is_on_z(ti, st.place[static_cast<std::size_t>(idx)])) continue;
          const double g0 = G0[static_cast<std::size_t>(idx)];
          const double g1 = G1[static_cast<std::size_t>(idx)];
          if (g1 <= 0.0 && 0.0 <= g0) {
            const double denom = g0 - g1;
            double a = (denom != 0.0) ? (g0 / denom) : 0.0;
            if (a < 0.0) a = 0.0;
            if (a > 1.0) a = 1.0;
            st.share[static_cast<std::size_t>(idx)] = a;
            step_movable[static_cast<std::size_t>(idx)] = 0;
          } else if (g0 < 0.0 && (g1 <= 0.0 || std::abs(g0) >= std::abs(g1))) {
            st.share[static_cast<std::size_t>(idx)] = 0.0;
          } else {
            st.share[static_cast<std::size_t>(idx)] = 1.0;
          }
        }
      }

      bool any_step_movable = false;
      for (int idx = 0; idx < meta.total_K; ++idx)
        if (step_movable[static_cast<std::size_t>(idx)]) any_step_movable = true;
      if (!any_step_movable) {
        std::fill(out.step.begin(), out.step.end(), 0.0);
        out.settled = true;
        return out;
      }

      std::vector<double> g_vec, x_new;
      if (!eval.free_fit(st.place, st.share, st, step_movable, g_vec, x_new)) {
        out.settled = false;
        return out;
      }

      std::vector<double> step(static_cast<std::size_t>(meta.total_K), 0.0);
      double max_rel = 0.0;
      for (int idx = 0; idx < meta.total_K; ++idx) {
        if (!step_movable[static_cast<std::size_t>(idx)]) continue;
        const int t = meta.flat_term[static_cast<std::size_t>(idx)];
        const int k = meta.flat_k[static_cast<std::size_t>(idx)];
        const auto& ti = meta.terms[static_cast<std::size_t>(t)];
        double r_k = 1.0;
        if (ti.own[static_cast<std::size_t>(k)].size() == 1) {
          const int dc = ti.own[static_cast<std::size_t>(k)][0];
          const double d_old = st.x[static_cast<std::size_t>(dc)];
          const double d_new = x_new[static_cast<std::size_t>(dc)];
          if (d_new != 0.0) {
            const double ratio = d_old / d_new;
            if (ratio > 0.0 && ratio < 10.0) r_k = ratio;
          }
        }
        step[static_cast<std::size_t>(idx)] = g_vec[static_cast<std::size_t>(idx)] * r_k;
        max_rel = std::max(max_rel, std::abs(step[static_cast<std::size_t>(idx)]) / ti.range);
      }
      out.step = step;

      if (max_rel <= options.place_tolerance) {
        out.settled = true;
        return out;
      }

      const double eps = 1e-12 * (1.0 + std::abs(cur_value));
      bool accepted = false;
      std::vector<double> best_q = st.place;
      search_state best_st = st;
      double best_val = cur_value;

      for (int p = 0; p <= 13; ++p) {
        const double alpha = std::ldexp(1.0, -p);
        std::vector<double> q = st.place;
        for (int idx = 0; idx < meta.total_K; ++idx) {
          if (!step_movable[static_cast<std::size_t>(idx)]) continue;
          const auto& ti = meta.terms[static_cast<std::size_t>(meta.flat_term[static_cast<std::size_t>(idx)])];
          q[static_cast<std::size_t>(idx)] = snap_to_z(ti, st.place[static_cast<std::size_t>(idx)] +
                                                               alpha * step[static_cast<std::size_t>(idx)]);
        }
        if (!admissible_all(q)) continue;
        search_state trial_st = st;
        double trial_val = std::numeric_limits<double>::quiet_NaN();
        if (eval.held_fit(q, trial_st, trial_val) && trial_val < cur_value - eps) {
          accepted = true;
          best_q = std::move(q);
          best_st = std::move(trial_st);
          best_val = trial_val;
          break;
        }
      }

      // Opposite-sign step snap to nearest value of z.
      if (iter > 0) {
        for (int idx = 0; idx < meta.total_K; ++idx) {
          if (!step_movable[static_cast<std::size_t>(idx)]) continue;
          if (!(prev_step[static_cast<std::size_t>(idx)] * step[static_cast<std::size_t>(idx)] < 0.0)) continue;
          const auto& ti = meta.terms[static_cast<std::size_t>(meta.flat_term[static_cast<std::size_t>(idx)])];
          const std::vector<double>& base_q = accepted ? best_q : st.place;
          const double nz = nearest_z(ti, base_q[static_cast<std::size_t>(idx)]);
          if (nz == base_q[static_cast<std::size_t>(idx)]) continue;
          std::vector<double> cand_q = base_q;
          cand_q[static_cast<std::size_t>(idx)] = nz;
          if (!admissible_all(cand_q)) continue;
          search_state trial_st = accepted ? best_st : st;
          double trial_val = std::numeric_limits<double>::quiet_NaN();
          const double threshold = accepted ? best_val : (cur_value - eps);
          if (eval.held_fit(cand_q, trial_st, trial_val) && trial_val < threshold) {
            accepted = true;
            best_q = std::move(cand_q);
            best_st = std::move(trial_st);
            best_val = trial_val;
          }
        }
      }

      // If nothing was accepted, try moving each movable place to the next value of z strictly beyond it.
      if (!accepted) {
        double lowest_val = cur_value - eps;
        for (int idx = 0; idx < meta.total_K; ++idx) {
          if (!step_movable[static_cast<std::size_t>(idx)]) continue;
          const double sk = step[static_cast<std::size_t>(idx)];
          if (sk == 0.0) continue;
          const auto& ti = meta.terms[static_cast<std::size_t>(meta.flat_term[static_cast<std::size_t>(idx)])];
          const double pk = st.place[static_cast<std::size_t>(idx)];
          double next_v = std::numeric_limits<double>::quiet_NaN();
          if (sk > 0.0) {
            const auto it = std::upper_bound(ti.z_vals.begin(), ti.z_vals.end(), pk);
            if (it != ti.z_vals.end()) next_v = *it;
          } else {
            const auto it = std::lower_bound(ti.z_vals.begin(), ti.z_vals.end(), pk);
            if (it != ti.z_vals.begin()) next_v = *(it - 1);
          }
          if (!std::isfinite(next_v)) continue;
          std::vector<double> cand_q = st.place;
          cand_q[static_cast<std::size_t>(idx)] = next_v;
          if (!admissible_all(cand_q)) continue;
          search_state trial_st = st;
          double trial_val = std::numeric_limits<double>::quiet_NaN();
          if (eval.held_fit(cand_q, trial_st, trial_val) && trial_val < lowest_val) {
            accepted = true;
            lowest_val = trial_val;
            best_q = std::move(cand_q);
            best_st = std::move(trial_st);
            best_val = trial_val;
          }
        }
      }

      if (!accepted) {
        bool any_at_lim = false;
        for (int idx = 0; idx < meta.total_K; ++idx) {
          if (!step_movable[static_cast<std::size_t>(idx)]) continue;
          const auto& ti = meta.terms[static_cast<std::size_t>(meta.flat_term[static_cast<std::size_t>(idx)])];
          const double sk = step[static_cast<std::size_t>(idx)];
          if (std::abs(sk) <= options.place_tolerance * ti.range) continue;
          const double pk = st.place[static_cast<std::size_t>(idx)];
          bool next_admissible = false;
          if (sk > 0.0) {
            const auto it = std::upper_bound(ti.z_vals.begin(), ti.z_vals.end(), pk);
            if (it != ti.z_vals.end()) {
              std::vector<double> cand_q = st.place;
              cand_q[static_cast<std::size_t>(idx)] = *it;
              next_admissible = admissible_all(cand_q);
            }
          } else {
            const auto it = std::lower_bound(ti.z_vals.begin(), ti.z_vals.end(), pk);
            if (it != ti.z_vals.begin()) {
              std::vector<double> cand_q = st.place;
              cand_q[static_cast<std::size_t>(idx)] = *(it - 1);
              next_admissible = admissible_all(cand_q);
            }
          }
          if (!next_admissible) {
            out.at_limit[static_cast<std::size_t>(idx)] = 1;
            any_at_lim = true;
          }
        }
        out.settled = (!any_at_lim) && (max_rel <= 1e-3);
        return out;
      }

      st = std::move(best_st);
      st.place = std::move(best_q);
      for (int idx = 0; idx < meta.total_K; ++idx)
        if (eval.movable[static_cast<std::size_t>(idx)]) st.share[static_cast<std::size_t>(idx)] = 0.0;
      cur_value = best_val;
      prev_step = step;
    }

    // Reached step_limit: refresh shares if any movable place sits on a value of z.
    bool any_on_z = false;
    for (int idx = 0; idx < meta.total_K; ++idx) {
      if (!eval.movable[static_cast<std::size_t>(idx)]) continue;
      const auto& ti = meta.terms[static_cast<std::size_t>(meta.flat_term[static_cast<std::size_t>(idx)])];
      if (is_on_z(ti, st.place[static_cast<std::size_t>(idx)])) any_on_z = true;
    }
    if (any_on_z && eval.one_sided(st.place, st.share, st, G0, G1)) {
      for (int idx = 0; idx < meta.total_K; ++idx) {
        if (!eval.movable[static_cast<std::size_t>(idx)]) continue;
        const auto& ti = meta.terms[static_cast<std::size_t>(meta.flat_term[static_cast<std::size_t>(idx)])];
        if (!is_on_z(ti, st.place[static_cast<std::size_t>(idx)])) continue;
        const double g0 = G0[static_cast<std::size_t>(idx)];
        const double g1 = G1[static_cast<std::size_t>(idx)];
        if (g1 <= 0.0 && 0.0 <= g0) {
          const double denom = g0 - g1;
          double a = (denom != 0.0) ? (g0 / denom) : 0.0;
          if (a < 0.0) a = 0.0;
          if (a > 1.0) a = 1.0;
          st.share[static_cast<std::size_t>(idx)] = a;
        }
      }
    }
    out.settled = false;
    return out;
  }

  struct f_evaluator {
    search_context& ctx;
    std::vector<char> movable;

    explicit f_evaluator(search_context& c) : ctx(c), movable(static_cast<std::size_t>(c.meta.total_K), 0) {
      for (int idx = 0; idx < c.meta.total_K; ++idx) {
        const int t = c.meta.flat_term[static_cast<std::size_t>(idx)];
        if (c.problem.terms[static_cast<std::size_t>(t)].kind == break_point_kind::slope)
          movable[static_cast<std::size_t>(idx)] = idx != c.held_place;
      }
    }

    bool held_fit(const std::vector<double>& q, search_state& st, double& val) {
      const f_fit_result r = ctx.fit_at_places(q, st.x, st);
      if (!r.ok) return false;
      st.x = r.x;
      st.objective = r.value;
      val = r.value;
      return true;
    }

    bool free_fit(const std::vector<double>& q, const std::vector<double>& shares, const search_state& st,
                  const std::vector<char>& step_movable, std::vector<double>& g_vec, std::vector<double>& x_new) {
      const f_fit_result r = ctx.objective_fit(q, shares, st.x, st.hyperparameter, step_movable);
      if (!r.ok) return false;
      x_new = r.x;
      g_vec.assign(static_cast<std::size_t>(ctx.meta.total_K), 0.0);
      for (int idx = 0; idx < ctx.meta.total_K; ++idx) {
        if (!step_movable[static_cast<std::size_t>(idx)]) continue;
        const int gc = ctx.meta.terms[static_cast<std::size_t>(ctx.meta.flat_term[static_cast<std::size_t>(idx)])]
                           .working_coord[static_cast<std::size_t>(ctx.meta.flat_k[static_cast<std::size_t>(idx)])];
        g_vec[static_cast<std::size_t>(idx)] = r.x[static_cast<std::size_t>(gc)];
      }
      return true;
    }

    bool one_sided(const std::vector<double>& q, const std::vector<double>&, const search_state& st,
                   std::vector<double>& G0, std::vector<double>& G1) {
      return ctx.one_sided_f(q, st.x, G0, G1);
    }
  };

  struct v_evaluator {
    search_context& ctx;
    std::vector<char> movable;

    explicit v_evaluator(search_context& c) : ctx(c), movable(static_cast<std::size_t>(c.meta.total_K), 0) {
      for (int idx = 0; idx < c.meta.total_K; ++idx) {
        const int t = c.meta.flat_term[static_cast<std::size_t>(idx)];
        const int k = c.meta.flat_k[static_cast<std::size_t>(idx)];
        if (c.problem.terms[static_cast<std::size_t>(t)].kind != break_point_kind::slope) continue;
        const int gc = c.meta.terms[static_cast<std::size_t>(t)].working_coord[static_cast<std::size_t>(k)];
        if (gc >= 0 && c.meta.in_on_criterion[static_cast<std::size_t>(gc)]) movable[static_cast<std::size_t>(idx)] = 1;
      }
    }

    bool held_fit(const std::vector<double>& q, search_state& st, double& val) {
      const std::vector<char> none_free(static_cast<std::size_t>(ctx.meta.total_K), 0);
      std::vector<double> shares = st.share;
      for (int idx = 0; idx < ctx.meta.total_K; ++idx)
        if (movable[static_cast<std::size_t>(idx)]) shares[static_cast<std::size_t>(idx)] = 0.0;
      const v_fit_result r = ctx.marginal_fit(q, shares, st.x, st.hyperparameter, none_free);
      if (!r.ok) return false;
      st.x = r.x;
      st.hyperparameter = r.hyperparameter;
      st.criterion = r.value;
      st.objective = r.inner_f;
      val = r.value;
      return true;
    }

    bool free_fit(const std::vector<double>& q, const std::vector<double>& shares, const search_state& st,
                  const std::vector<char>& step_movable, std::vector<double>& g_vec, std::vector<double>& x_new) {
      const v_fit_result r = ctx.marginal_fit(q, shares, st.x, st.hyperparameter, step_movable);
      if (!r.ok) return false;
      x_new = r.x;
      g_vec.assign(static_cast<std::size_t>(ctx.meta.total_K), 0.0);
      for (int idx = 0; idx < ctx.meta.total_K; ++idx) {
        if (!step_movable[static_cast<std::size_t>(idx)]) continue;
        const int gc = ctx.meta.terms[static_cast<std::size_t>(ctx.meta.flat_term[static_cast<std::size_t>(idx)])]
                           .working_coord[static_cast<std::size_t>(ctx.meta.flat_k[static_cast<std::size_t>(idx)])];
        g_vec[static_cast<std::size_t>(idx)] = r.x[static_cast<std::size_t>(gc)];
      }
      return true;
    }

    bool one_sided(const std::vector<double>& q, const std::vector<double>& shares, const search_state& st,
                   std::vector<double>& G0, std::vector<double>& G1) {
      return ctx.one_sided_v(q, shares, st, movable, G0, G1);
    }
  };

  struct place_proposal {
    std::vector<double> places;
    double fall = 0.0;
  };

  // Build candidate design matrix from constant-coefficient columns of the change entries.
  void build_candidate_design(int t, int ref_k, break_point_candidates& cand) const {
    const auto& term = problem.terms[static_cast<std::size_t>(t)];
    const auto& ch = term.change[static_cast<std::size_t>(ref_k)];
    const int n = meta.n;

    auto extract_cols = [&](const std::vector<int>& entries) {
      std::vector<std::vector<double>> cols;
      for (int ei : entries) {
        const auto& d = problem.spec.design[static_cast<std::size_t>(ei)];
        const auto cc = constant_columns_of_entry(d, n);
        for (const auto& [col, coord] : cc) {
          (void)coord;
          std::vector<double> v(static_cast<std::size_t>(n));
          for (int j = 0; j < n; ++j) v[static_cast<std::size_t>(j)] = d.value[static_cast<std::size_t>(j) * d.width + col];
          cols.push_back(std::move(v));
        }
      }
      return cols;
    };

    std::vector<std::vector<double>> cols;
    if (term.kind == break_point_kind::slope) {
      cols = extract_cols(ch.slope_entries);
    } else if (term.kind == break_point_kind::jump) {
      cols = extract_cols(ch.jump_entries);
    } else {
      auto sc = extract_cols(ch.slope_entries);
      auto jc = extract_cols(ch.jump_entries);
      if (!sc.empty() && sc.size() == jc.size()) {
        bool equal = true;
        for (std::size_t c = 0; equal && c < sc.size(); ++c)
          for (int j = 0; equal && j < n; ++j)
            if (sc[c][static_cast<std::size_t>(j)] != jc[c][static_cast<std::size_t>(j)]) equal = false;
        if (equal) cols = std::move(sc);
      }
    }

    if (cols.empty()) {
      cand.design.clear();
      cand.design_width = 1;
      return;
    }
    const int q = static_cast<int>(cols.size());
    cand.design_width = q;
    cand.design.resize(static_cast<std::size_t>(n) * q);
    for (int j = 0; j < n; ++j)
      for (int c = 0; c < q; ++c)
        cand.design[static_cast<std::size_t>(j) * q + c] = cols[static_cast<std::size_t>(c)][static_cast<std::size_t>(j)];
  }

  // Insert new place(s) into term t, returning candidate places and adjusted x0.
  void apply_places_to_term(int t, const std::vector<int>& removed_k, const std::vector<double>& new_vals,
                            const std::vector<double>& base_places, const std::vector<double>& base_x,
                            std::vector<double>& cand_places, std::vector<double>& cand_x) const {
    const auto& term = problem.terms[static_cast<std::size_t>(t)];
    const auto& ti = meta.terms[static_cast<std::size_t>(t)];
    cand_places = base_places;
    cand_x = base_x;
    for (int idx = 0; idx < meta.total_K; ++idx) {
      const int gc = meta.terms[static_cast<std::size_t>(meta.flat_term[static_cast<std::size_t>(idx)])]
                         .working_coord[static_cast<std::size_t>(meta.flat_k[static_cast<std::size_t>(idx)])];
      if (gc >= 0) cand_x[static_cast<std::size_t>(gc)] = 0.0;
    }

    if (!term.same_equation) {
      for (std::size_t i = 0; i < removed_k.size(); ++i) {
        const int k = removed_k[i];
        cand_places[static_cast<std::size_t>(ti.offset + k)] = new_vals[i];
        for (int c : ti.own[static_cast<std::size_t>(k)]) cand_x[static_cast<std::size_t>(c)] = 0.0;
      }
      return;
    }

    std::vector<std::pair<double, int>> items;
    items.reserve(static_cast<std::size_t>(ti.K));
    for (int k = 0; k < ti.K; ++k) {
      if (std::find(removed_k.begin(), removed_k.end(), k) != removed_k.end()) continue;
      const double v = base_places[static_cast<std::size_t>(ti.offset + k)];
      if (std::isfinite(v)) items.push_back({v, k});
    }
    for (double nv : new_vals) items.push_back({nv, -1});
    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    while (static_cast<int>(items.size()) < ti.K)
      items.push_back({std::numeric_limits<double>::infinity(), -1});

    const std::size_t n_own = ti.own[0].size();
    for (int k = 0; k < ti.K; ++k) {
      cand_places[static_cast<std::size_t>(ti.offset + k)] = items[static_cast<std::size_t>(k)].first;
      const int old_k = items[static_cast<std::size_t>(k)].second;
      for (std::size_t i = 0; i < n_own; ++i) {
        const int dst = ti.own[static_cast<std::size_t>(k)][i];
        cand_x[static_cast<std::size_t>(dst)] =
            (old_k >= 0) ? base_x[static_cast<std::size_t>(ti.own[static_cast<std::size_t>(old_k)][i])] : 0.0;
      }
    }
  }

  // The places that the changes `removed_k` of term t may take, the other changes staying at `flat_places`; at most `limit`.
  break_point_places free_places(int t, const std::vector<int>& removed_k, const std::vector<double>& flat_places, int limit,
                                 break_point_place_options& po, std::vector<double>& other_active) const {
    const auto& term = problem.terms[static_cast<std::size_t>(t)];
    const auto& ti = meta.terms[static_cast<std::size_t>(t)];
    other_active.clear();
    for (int k = 0; k < ti.K; ++k) {
      const double v = flat_places[static_cast<std::size_t>(ti.offset + k)];
      if (std::isfinite(v) && std::find(removed_k.begin(), removed_k.end(), k) == removed_k.end()) other_active.push_back(v);
    }
    po = options.places;
    po.limit = limit;
    if (removed_k.size() == 1 && !term.same_equation) {
      const int k = removed_k[0];
      if (k > 0 && std::isfinite(flat_places[static_cast<std::size_t>(ti.offset + k - 1)]))
        po.lower = std::nextafter(flat_places[static_cast<std::size_t>(ti.offset + k - 1)],
                                  std::numeric_limits<double>::infinity());
      if (k + 1 < ti.K && std::isfinite(flat_places[static_cast<std::size_t>(ti.offset + k + 1)]))
        po.upper = std::nextafter(flat_places[static_cast<std::size_t>(ti.offset + k + 1)],
                                  -std::numeric_limits<double>::infinity());
    }
    if (held_place >= ti.offset && held_place < ti.offset + ti.K) {  // the places keep their order about the held one
      const double held = flat_places[static_cast<std::size_t>(held_place)];
      if (ti.offset + removed_k.back() < held_place)
        po.upper = std::min(po.upper, std::nextafter(held, -std::numeric_limits<double>::infinity()));
      else if (ti.offset + removed_k.front() > held_place)
        po.lower = std::max(po.lower, std::nextafter(held, std::numeric_limits<double>::infinity()));
    }
    return places_between_values(term.z, term.kind == break_point_kind::slope ? break_point_kind::slope : break_point_kind::jump,
                                 other_active, po);
  }

  // The places of one change with a jump, or of two of a term, by the loss that they give with every coefficient held at the
  // fit `cs`, best first. A change gives a row 0 when z <= v and delta (z - psi) + gamma when z > v: with changes k (and l)
  // moved to v (and w > v), a row has one of two (three) values of the predictor whatever the places, so as many
  // log-densities a row and their running sums give all the losses. For two changes every w keeps its best v, which leaves
  // `least_values` values of z between them. The penalties of the coefficients are left out: gamma moves by
  // delta (v - psi) with v, and the fit that follows decides.
  std::vector<std::vector<double>> places_by_held_loss(int t, const std::vector<int>& moved, const search_state& cs,
                                                       const std::vector<double>& places, std::size_t how_many) const {
    const auto& term = problem.terms[static_cast<std::size_t>(t)];
    const std::size_t offset = static_cast<std::size_t>(meta.terms[static_cast<std::size_t>(t)].offset);
    std::vector<double> without = cs.place;
    for (int k : moved) without[offset + static_cast<std::size_t>(k)] = std::numeric_limits<double>::infinity();
    const std::vector<double> no_share(static_cast<std::size_t>(meta.total_K), 0.0);
    row_model_spec spec = with_break_point_columns(problem, unflatten(meta, without), unflatten(meta, no_share), cs.x);
    const std::size_t n = static_cast<std::size_t>(meta.n);
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return term.z[a] < term.z[b]; });

    // sum[q][i]: the loss of the first i rows with the first q of the moved changes in every row; after: that of the others
    // with all of them
    const std::size_t m = moved.size();
    std::vector<std::vector<double>> sum(m + 1, std::vector<double>(n + 1, 0.0));
    std::vector<double> after(n + 1, 0.0);
    try {
      for (std::size_t q = 0; q <= m; ++q) {
        if (q > 0) {
          const auto& ch = term.change[static_cast<std::size_t>(moved[q - 1])];
          const double psi = cs.place[offset + static_cast<std::size_t>(moved[q - 1])];
          for (int e : ch.jump_entries)
            spec.design[static_cast<std::size_t>(e)].value = problem.spec.design[static_cast<std::size_t>(e)].value;
          for (int e : ch.slope_entries) {
            const auto& own = problem.spec.design[static_cast<std::size_t>(e)];
            auto& d = spec.design[static_cast<std::size_t>(e)];
            const std::size_t w = static_cast<std::size_t>(own.width);
            for (std::size_t j = 0; j < n; ++j)
              for (std::size_t c = 0; c < w; ++c) d.value[j * w + c] = own.value[j * w + c] * (term.z[j] - psi);
          }
        }
        const unit_law_values law = row_model_unit_law_values<List>(problem.build(spec), cs.x);
        for (std::size_t i = 0; i < n; ++i)
          sum[q][i + 1] = sum[q][i] - law.weight[order[i]] * law.log_density[order[i]];
        for (std::size_t i = n; q == m && i-- > 0;)
          after[i] = after[i + 1] - law.weight[order[i]] * law.log_density[order[i]];
      }
    } catch (const std::invalid_argument&) {
      return {};  // a law without the values of its units: the places of the scan stay
    }

    // rows and different values of z up to every place
    std::vector<std::size_t> rows(places.size()), values(places.size());
    for (std::size_t c = 0, i = 0, different = 0; c < places.size(); ++c) {
      for (; i < n && term.z[order[i]] <= places[c]; ++i) different += i == 0 || term.z[order[i]] != term.z[order[i - 1]];
      rows[c] = i, values[c] = different;
    }
    std::vector<std::pair<double, std::vector<double>>> loss;
    if (m == 1) {
      for (std::size_t c = 0; c < places.size(); ++c) loss.push_back({sum[0][rows[c]] + after[rows[c]], {places[c]}});
    } else {
      double best = std::numeric_limits<double>::infinity();
      std::size_t at = 0;
      for (std::size_t c = 0, a = 0; c < places.size(); ++c) {
        for (; a < c && values[a] + static_cast<std::size_t>(options.places.least_values) <= values[c]; ++a) {
          const double h = sum[0][rows[a]] - sum[1][rows[a]];
          if (h < best) best = h, at = a;
        }
        loss.push_back({best + sum[1][rows[c]] + after[rows[c]], {places[at], places[c]}});
      }
    }
    std::erase_if(loss, [](const auto& l) { return !std::isfinite(l.first); });
    const std::size_t kept = std::min(how_many, loss.size());
    std::partial_sort(loss.begin(), loss.begin() + static_cast<std::ptrdiff_t>(kept), loss.end());
    std::vector<std::vector<double>> out;
    for (std::size_t i = 0; i < kept; ++i) out.push_back(std::move(loss[i].second));
    return out;
  }

  // Adds the three quartiles of the possible places to the starts of one place, and counts the starts.
  std::vector<place_proposal> with_quartiles(int t, const std::vector<int>& removed_k, const std::vector<double>& flat_places,
                                             std::vector<place_proposal> starts) {
    break_point_place_options po;
    std::vector<double> others;
    const break_point_places all =
        free_places(t, removed_k, flat_places, std::max(2, places_possible[static_cast<std::size_t>(t)]), po, others);
    for (std::size_t q = 1; q <= 3 && !all.place.empty(); ++q) {
      const double v = all.place[q * (all.place.size() - 1) / 4];
      if (std::none_of(starts.begin(), starts.end(), [&](const place_proposal& s) { return s.places[0] == v; }))
        starts.push_back({{v}, 0.0});
    }
    places_tried[static_cast<std::size_t>(t)] = static_cast<int>(starts.size());
    return starts;
  }

  std::map<std::pair<int, std::vector<int>>, std::vector<double>> last_without;  // by term and changes left out, the coefficients

  std::vector<place_proposal> propose(int t, const std::vector<int>& removed_k, const search_state& st,
                                      double& F0_out, std::vector<double>& x0_out) {
    std::vector<place_proposal> out;
    const auto& term = problem.terms[static_cast<std::size_t>(t)];
    const auto& ti = meta.terms[static_cast<std::size_t>(t)];
    const int how_many = static_cast<int>(removed_k.size());

    std::vector<double> rem_places = st.place;
    for (int k : removed_k)
      rem_places[static_cast<std::size_t>(ti.offset + k)] = std::numeric_limits<double>::infinity();
    const std::vector<double> zero_s(static_cast<std::size_t>(meta.total_K), 0.0);
    const std::vector<char> none_free(static_cast<std::size_t>(meta.total_K), 0);

    // from the last fit without these changes: the present one has a scale too small for it
    std::vector<double>& last_x = last_without[{t, removed_k}];
    f_fit_result base_fit;
    if (!last_x.empty()) {
      for (int c : problem.on_criterion)
        if (!meta.read_by_term_pred[static_cast<std::size_t>(c)]) last_x[static_cast<std::size_t>(c)] = st.x[static_cast<std::size_t>(c)];
      base_fit = fit_at_places(rem_places, last_x, st);
    }
    if (!base_fit.ok) base_fit = fit_at_places(rem_places, st.x, st);
    if (!base_fit.ok) return out;
    last_x = base_fit.x;
    F0_out = base_fit.value;
    x0_out = base_fit.x;

    std::vector<double> other_active;
    break_point_place_options po;
    const break_point_places bp = free_places(t, removed_k, rem_places, options.places.limit, po, other_active);
    const break_point_kind place_kind =
        (term.kind == break_point_kind::slope) ? break_point_kind::slope : break_point_kind::jump;
    if (how_many == 1) {
      places_possible[static_cast<std::size_t>(t)] = bp.possible;
      places_tried[static_cast<std::size_t>(t)] = static_cast<int>(bp.place.size());
    }
    if (bp.place.empty()) return out;

    if (trial_by_scan) {
      try {
        const row_model_spec spec_rem =
            with_break_point_columns(problem, unflatten(meta, rem_places), unflatten(meta, zero_s), x0_out);
        const fitted_row_derivatives fitted = fitted_row_derivatives_of_predictor<List>(
            spec_rem, problem.build, x0_out, problem.penalties, natural_hyperparameters(problem, st.hyperparameter),
            held_for_f(rem_places, none_free), ti.predictor, scan_info, options.inner_curvature);
        const predictor_row_derivatives& rows = fitted.rows;
        const symmetric_entries& pen_curv = fitted.penalty;
        const std::vector<int>& scan_held = fitted.held;
        scan_info = fitted.information;

        break_point_candidates cand;
        cand.kind = term.kind;
        cand.z = term.z;
        cand.place = bp.place;
        build_candidate_design(t, removed_k[0], cand);

        const break_point_scan scan = scan_break_points(rows, pen_curv, scan_held, cand);
        ++scans;

        if (how_many == 1) {
          const auto best = best_break_point_places(scan, 5);
          std::vector<place_proposal> joined;
          for (const auto& pr : best)
            joined.push_back({{scan.place[static_cast<std::size_t>(pr.place[0])]}, pr.fall});

          if (bp.possible > static_cast<int>(bp.place.size())) {
            const int n_refine = std::min(3, static_cast<int>(best.size()));
            for (int m = 0; m < n_refine; ++m) {
              const int c_idx = best[static_cast<std::size_t>(m)].place[0];
              break_point_place_options po2 = po;
              if (c_idx > 0) po2.lower = std::max(po2.lower, bp.place[static_cast<std::size_t>(c_idx - 1)]);
              if (c_idx + 1 < static_cast<int>(bp.place.size()))
                po2.upper = std::min(po2.upper, bp.place[static_cast<std::size_t>(c_idx + 1)]);
              const break_point_places bp2 = places_between_values(term.z, place_kind, other_active, po2);
              if (bp2.place.empty()) continue;
              break_point_candidates cand2 = cand;
              cand2.place = bp2.place;
              const break_point_scan scan2 = scan_break_points(rows, pen_curv, scan_held, cand2);
              ++scans;
              const auto best2 = best_break_point_places(scan2, 5);
              for (const auto& pr : best2)
                joined.push_back({{scan2.place[static_cast<std::size_t>(pr.place[0])]}, pr.fall});
            }
            std::sort(joined.begin(), joined.end(), [](const place_proposal& a, const place_proposal& b) {
              if (a.fall != b.fall) return a.fall > b.fall;
              return a.places < b.places;
            });
            std::vector<place_proposal> unique_top;
            for (const auto& pr : joined) {
              bool dup = false;
              for (const auto& u : unique_top)
                if (u.places == pr.places) {
                  dup = true;
                  break;
                }
              if (!dup) {
                unique_top.push_back(pr);
                if (unique_top.size() == 5) break;
              }
            }
            return with_quartiles(t, removed_k, rem_places, std::move(unique_top));
          }
          return with_quartiles(t, removed_k, rem_places, std::move(joined));
        } else {
          const auto best = best_break_point_pairs(scan, term.z, 5, options.places.least_values);
          for (const auto& pr : best)
            out.push_back({{scan.place[static_cast<std::size_t>(pr.place[0])],
                            scan.place[static_cast<std::size_t>(pr.place[1])]},
                           pr.fall});
          return out;
        }
      } catch (const std::invalid_argument&) {
        trial_by_scan = false;
      }
    }

    // Fallback when scan is not available: one place at a time only, fitting 20 evenly spread places per zoom level.
    if (how_many != 1) return out;
    break_point_place_options po_all = po;
    po_all.limit = std::max(2, bp.possible);
    const break_point_places all_bp = places_between_values(term.z, place_kind, other_active, po_all);
    const int M = static_cast<int>(all_bp.place.size());
    if (M == 0) return out;
    places_possible[static_cast<std::size_t>(t)] = M;
    places_tried[static_cast<std::size_t>(t)] = 0;

    std::map<int, double> fitted;
    int lo_i = 0, hi_i = M - 1;
    for (;;) {
      std::vector<int> grid;
      if (hi_i - lo_i + 1 <= 20) {
        for (int idx = lo_i; idx <= hi_i; ++idx) grid.push_back(idx);
      } else {
        for (int j = 0; j < 20; ++j) {
          const int idx = lo_i + static_cast<int>(std::llround(static_cast<double>(j) * (hi_i - lo_i) / 19.0));
          if (grid.empty() || idx > grid.back()) grid.push_back(idx);
        }
      }

      int best_g = -1;
      double best_f = std::numeric_limits<double>::infinity();
      for (int g = 0; g < static_cast<int>(grid.size()); ++g) {
        const int idx = grid[static_cast<std::size_t>(g)];
        double fv = std::numeric_limits<double>::infinity();
        const auto it = fitted.find(idx);
        if (it != fitted.end()) {
          fv = it->second;
        } else {
          std::vector<double> cand_p, cand_x;
          apply_places_to_term(t, removed_k, {all_bp.place[static_cast<std::size_t>(idx)]}, rem_places, x0_out,
                               cand_p, cand_x);
          const f_fit_result fr = fit_at_places(cand_p, cand_x, st);
          ++places_tried[static_cast<std::size_t>(t)];
          fv = fr.ok ? fr.value : std::numeric_limits<double>::infinity();
          fitted[idx] = fv;
        }
        if (fv < best_f) {
          best_f = fv;
          best_g = g;
        }
      }
      if (best_g < 0 || !std::isfinite(best_f)) break;
      const int left_i = (best_g > 0) ? grid[static_cast<std::size_t>(best_g - 1)] : lo_i;
      const int right_i = (best_g + 1 < static_cast<int>(grid.size())) ? grid[static_cast<std::size_t>(best_g + 1)] : hi_i;
      if (right_i - left_i <= 2 || (left_i == lo_i && right_i == hi_i)) break;
      lo_i = left_i;
      hi_i = right_i;
    }

    std::vector<std::pair<double, int>> ranked;
    for (const auto& [idx, fv] : fitted)
      if (std::isfinite(fv)) ranked.push_back({fv, idx});
    std::sort(ranked.begin(), ranked.end());
    const int n_keep = std::min(3, static_cast<int>(ranked.size()));
    for (int i = 0; i < n_keep; ++i)
      out.push_back({{all_bp.place[static_cast<std::size_t>(ranked[static_cast<std::size_t>(i)].second)]},
                     F0_out - ranked[static_cast<std::size_t>(i)].first});
    return out;
  }

  bool try_proposals(int t, const std::vector<int>& removed_k, search_state& st, settle_outcome& last_settle) {
    double F0 = 0.0;
    std::vector<double> x0;
    const auto props = propose(t, removed_k, st, F0, x0);
    if (props.empty()) return false;

    struct fitted_cand {
      double value;
      search_state state;
    };
    std::vector<fitted_cand> cands;
    const bool with_jump = problem.terms[static_cast<std::size_t>(t)].kind != break_point_kind::slope;
    const bool one_by_scan = removed_k.size() == 1 && trial_by_scan;
    // a fit at new places, from the fit without the moved changes; false when it fails or when the places are not admissible
    const auto fit_at = [&](const std::vector<double>& places, const search_state& from, const std::vector<int>& moved,
                            search_state& cs) {
      std::vector<double> cand_p, cand_x;
      apply_places_to_term(t, moved, places, from.place, x0, cand_p, cand_x);
      if (!admissible_all(cand_p)) return false;
      const f_fit_result fr = fit_at_places(cand_p, cand_x, st);
      if (!fr.ok) return false;
      cs = st;
      cs.place = std::move(cand_p);
      cs.share.assign(static_cast<std::size_t>(meta.total_K), 0.0);
      cs.x = fr.x;
      cs.objective = fr.value;
      return true;
    };
    if (with_jump && trial_by_scan) {
      // From the present fit, from every place or pair of the scan and from the quartiles: rank all the places, or all the
      // pairs, at the fit, fit the best five, go on from the best.
      using places_of = std::vector<double>;
      std::map<places_of, search_state> fitted;  // by the places of the moved changes
      std::set<places_of> ranked;
      const std::size_t offset = static_cast<std::size_t>(meta.terms[static_cast<std::size_t>(t)].offset);
      places_of here;
      for (int k : removed_k) here.push_back(st.place[offset + static_cast<std::size_t>(k)]);
      break_point_place_options po;
      std::vector<double> others;
      const std::vector<double> all =
          free_places(t, removed_k, st.place, std::max(2, places_possible[static_cast<std::size_t>(t)]), po, others).place;
      const auto fit_new = [&](const places_of& v) {
        if (fitted.count(v)) return;
        search_state cs;
        if (!fit_at(v, st, removed_k, cs)) cs.objective = std::numeric_limits<double>::infinity();
        fitted.emplace(v, std::move(cs));
      };
      std::vector<places_of> starts;
      if (std::all_of(here.begin(), here.end(), [](double v) { return std::isfinite(v); })) {
        fitted.emplace(here, st);
        starts.push_back(here);
      }
      for (const auto& pr : props) starts.push_back(pr.places);
      if (removed_k.size() == 2 && !all.empty()) {
        const auto quartile = [&](std::size_t q) { return all[q * (all.size() - 1) / 4]; };
        for (const auto& [a, b] : {std::pair{1, 2}, std::pair{1, 3}, std::pair{2, 3}}) starts.push_back({quartile(a), quartile(b)});
      }
      for (places_of cur : starts) {
        fit_new(cur);
        while (std::isfinite(fitted.at(cur).objective) && ranked.insert(cur).second) {
          const search_state& cs = fitted.at(cur);
          std::vector<int> moved;  // the changes at these places: a fit puts those of one equation in order
          for (double v : cur) {
            const auto at = std::find(cs.place.begin() + static_cast<std::ptrdiff_t>(offset), cs.place.end(), v);
            moved.push_back(static_cast<int>(at - cs.place.begin()) - static_cast<int>(offset));
          }
          places_of best = cur;
          for (const places_of& v : places_by_held_loss(t, moved, cs, all, 5)) {
            fit_new(v);
            if (fitted.at(v).objective < fitted.at(best).objective) best = v;
          }
          if (!(fitted.at(best).objective < cs.objective - 1e-6 - 1e-10 * std::abs(cs.objective))) break;
          cur = best;
        }
      }
      fitted.erase(here);
      if (removed_k.size() == 1) places_tried[static_cast<std::size_t>(t)] = static_cast<int>(fitted.size());
      for (auto& [v, cs] : fitted)
        if (cs.objective <= st.objective + 2.0) cands.push_back({cs.objective, std::move(cs)});
    } else {
      for (const auto& pr : props) {
        search_state cs;
        if (!fit_at(pr.places, st, removed_k, cs)) continue;
        // The fall of the scan is a quadratic approximation, far too small for a large change: only the fit decides. A
        // single slope moves from every start to its own minimum, however high the start is.
        if (!one_by_scan && cs.objective > st.objective + 2.0) continue;
        cands.push_back({cs.objective, std::move(cs)});
      }
    }
    if (cands.empty()) return false;

    std::sort(cands.begin(), cands.end(),
              [](const fitted_cand& a, const fitted_cand& b) { return a.value < b.value; });
    const int n_try = (one_by_scan && !with_jump) ? static_cast<int>(cands.size()) : std::min(3, static_cast<int>(cands.size()));
    const double improve_thresh = st.objective - 1e-6 - 1e-10 * std::abs(st.objective);
    f_evaluator eval(*this);
    for (int i = 0; i < n_try; ++i) {
      search_state cs = cands[static_cast<std::size_t>(i)].state;
      if (!settled_from.insert(cs.place).second) continue;
      double val = cs.objective;
      const settle_outcome so = settle(cs, val, eval);
      if (val < improve_thresh) {
        st = std::move(cs);
        last_settle = so;
        return true;
      }
    }
    return false;
  }

  bool is_held(int t, int k) const { return meta.terms[static_cast<std::size_t>(t)].offset + k == held_place; }

  settle_outcome search_f(search_state& st) {
    keep_known_fits_of(st);
    f_evaluator eval(*this);
    // the hyperparameters may have moved since the last fit of F: F and x are taken again at these places
    double val = std::numeric_limits<double>::quiet_NaN();
    if (!eval.held_fit(st.place, st, val)) {
      settle_outcome failed;
      failed.at_limit.assign(static_cast<std::size_t>(meta.total_K), 0);
      failed.step.assign(static_cast<std::size_t>(meta.total_K), 0.0);
      st.objective = val;
      return failed;
    }
    settle_outcome so = settle(st, val, eval);
    if (!options.trial) return so;

    for (int outer_try = 0; outer_try < 50; ++outer_try) {
      bool improved = false;
      for (int t = 0; t < static_cast<int>(meta.terms.size()) && !improved; ++t) {
        const int K = meta.terms[static_cast<std::size_t>(t)].K;
        for (int k = 0; k < K && !improved; ++k) {
          if (is_held(t, k)) continue;
          if (try_proposals(t, {k}, st, so)) improved = true;
        }
      }
      if (improved) continue;

      for (int t = 0; t < static_cast<int>(meta.terms.size()) && !improved; ++t) {
        const auto& term = problem.terms[static_cast<std::size_t>(t)];
        const int K = meta.terms[static_cast<std::size_t>(t)].K;
        if (!term.same_equation || K < 2) continue;
        for (int k = 0; k < K && !improved; ++k) {
          for (int l = k + 1; l < K && !improved; ++l) {
            // two places on the two sides of a held one are tried one by one only
            const int h = held_place - meta.terms[static_cast<std::size_t>(t)].offset;
            if (h >= k && h <= l) continue;
            if (try_proposals(t, {k, l}, st, so)) improved = true;
          }
        }
      }
      if (!improved) break;
    }
    return so;
  }

  bool initialize_places(search_state& st) {
    st.place.assign(static_cast<std::size_t>(meta.total_K), std::numeric_limits<double>::infinity());
    st.share.assign(static_cast<std::size_t>(meta.total_K), 0.0);
    keep_known_fits_of(st);

    for (int t = 0; t < static_cast<int>(meta.terms.size()); ++t) {
      const auto& term = problem.terms[static_cast<std::size_t>(t)];
      const auto& ti = meta.terms[static_cast<std::size_t>(t)];
      if (!term.start.empty()) {
        for (int k = 0; k < ti.K; ++k)
          st.place[static_cast<std::size_t>(ti.offset + k)] = term.start[static_cast<std::size_t>(k)];
      }
    }

    for (int t = 0; t < static_cast<int>(meta.terms.size()); ++t) {
      const auto& term = problem.terms[static_cast<std::size_t>(t)];
      const auto& ti = meta.terms[static_cast<std::size_t>(t)];
      if (!term.start.empty()) continue;

      bool fallback_quantiles = false;
      for (int k = 0; k < ti.K; ++k) {
        double F0 = 0.0;
        std::vector<double> x0;
        const auto props = propose(t, {k}, st, F0, x0);
        double best_val = std::numeric_limits<double>::infinity();
        std::vector<double> best_p, best_x;
        for (const auto& pr : props) {
          std::vector<double> cand_p, cand_x;
          apply_places_to_term(t, {k}, pr.places, st.place, x0, cand_p, cand_x);
          if (!admissible_all(cand_p)) continue;
          const f_fit_result fr = fit_at_places(cand_p, cand_x, st);
          if (fr.ok && fr.value < best_val) {
            best_val = fr.value;
            best_p = std::move(cand_p);
            best_x = fr.x;
          }
        }
        if (!std::isfinite(best_val)) {
          fallback_quantiles = true;
          break;
        }
        st.place = std::move(best_p);
        st.x = std::move(best_x);
        st.objective = best_val;
      }

      if (fallback_quantiles) {
        const int V = static_cast<int>(ti.z_vals.size());
        for (int k = 0; k < ti.K; ++k) {
          const int idx = ((k + 1) * V) / (ti.K + 1) - 1;
          const double lo = ti.z_vals[static_cast<std::size_t>(idx)];
          const double hi = ti.z_vals[static_cast<std::size_t>(idx + 1)];
          st.place[static_cast<std::size_t>(ti.offset + k)] = 0.5 * (lo + hi);
        }
      }
    }

    const f_fit_result init_fit = fit_at_places(st.place, st.x, st);
    if (!init_fit.ok) return false;
    st.x = init_fit.x;
    st.objective = init_fit.value;
    return true;
  }

  // Brings a state to the lowest F near it, the numbers that only the criterion moves held: on the marginal criterion the
  // places found are the lowest of V and not of F. `moved`: the places are not those of a search.
  bool settle_f(search_state& st, bool moved = false) {
    f_evaluator free_places(*this);
    double value = std::numeric_limits<double>::quiet_NaN();
    if (!free_places.held_fit(st.place, st, value)) return false;
    if (problem.marginal || moved) (void)settle(st, value, free_places);
    return true;
  }

  // Calls inspect(factorized curvature) with the working coordinates `free_working` free, at the values `st`; false when the
  // curvature has no factorization.
  template <class Inspect>
  bool with_curvature(const search_state& st, const std::vector<char>& free_working, Inspect&& inspect) const {
    const row_model_spec spec =
        with_break_point_columns(problem, unflatten(meta, st.place), unflatten(meta, st.share), st.x);
    const row_model model = problem.build(spec);
    const std::vector<double> h_nat = natural_hyperparameters(problem, st.hyperparameter);
    const std::vector<int> held = held_for_f(st.place, free_working);

    optimizers::optimizer_vector xv("laplace::engine::common_bp::loc_x", static_cast<std::size_t>(meta.N));
    for (int j = 0; j < meta.N; ++j) xv(j) = st.x[static_cast<std::size_t>(j)];
    for (int idx = 0; idx < meta.total_K; ++idx)
      if (free_working[static_cast<std::size_t>(idx)]) xv(working_coordinate(idx)) = 0.0;

    try {
      if (!meta.has_kinked) {
        row_model_objective<List, optimizers::sparse_curvature_matrix> obj(
            model, problem.penalties, h_nat, options.inner_curvature, held);
        factorized_inner_curvature<List> fic(obj, optimizers::optimizer_point(xv), held, free_direction_rule::hold);
        inspect(fic);
      } else {
        row_model_composite_objective<List, optimizers::sparse_curvature_matrix> obj(
            model, problem.penalties, h_nat, options.inner_curvature, held);
        factorized_inner_curvature<List> fic(obj, optimizers::optimizer_point(xv), held, free_direction_rule::hold);
        inspect(fic);
      }
    } catch (const std::invalid_argument&) {
      return false;
    }
    return true;
  }

  int working_coordinate(int idx) const {
    return meta.terms[static_cast<std::size_t>(meta.flat_term[static_cast<std::size_t>(idx)])]
        .working_coord[static_cast<std::size_t>(meta.flat_k[static_cast<std::size_t>(idx)])];
  }

  // 1 for the places of the changes of slope, the only ones with a derivative
  std::vector<char> slope_places() const {
    std::vector<char> out(static_cast<std::size_t>(meta.total_K), 0);
    for (int idx = 0; idx < meta.total_K; ++idx)
      out[static_cast<std::size_t>(idx)] =
          problem.terms[static_cast<std::size_t>(meta.flat_term[static_cast<std::size_t>(idx)])].kind == break_point_kind::slope;
    return out;
  }

  // Check whether every slope place is located by the data (section 6).
  std::vector<int> check_not_located(const search_state& st) const {
    const std::vector<char> free_working = slope_places();
    std::vector<int> slope_indices;
    for (int idx = 0; idx < meta.total_K; ++idx)
      if (free_working[static_cast<std::size_t>(idx)]) slope_indices.push_back(idx);
    if (slope_indices.empty()) return {};

    std::vector<int> bad;
    const bool factorized = with_curvature(st, free_working, [&](factorized_inner_curvature<List>& fic) {
      std::vector<double> diag_info(static_cast<std::size_t>(meta.N), 0.0);
      const auto& info = fic.log_likelihood_information();
      for (std::size_t q = 0; q < info.value.size(); ++q)
        if (info.row[q] == info.column[q]) diag_info[static_cast<std::size_t>(info.row[q])] += info.value[q];
      for (int idx : slope_indices) {
        const int gc = working_coordinate(idx);
        const double w = diag_info[static_cast<std::size_t>(gc)];
        const double v = fic.inverse_curvature_entry(gc, gc);
        if (!(w > 0.0) || !(v > 0.0) || !(1.0 / (v * w) >= 1e-3)) bad.push_back(idx);
      }
    });
    return factorized ? bad : slope_indices;
  }

  std::string format_place_list(const std::vector<int>& indices) const {
    std::ostringstream os;
    for (std::size_t i = 0; i < indices.size(); ++i) {
      if (i > 0) os << ", ";
      const int idx = indices[i];
      os << "term " << (meta.flat_term[static_cast<std::size_t>(idx)] + 1) << " place "
         << (meta.flat_k[static_cast<std::size_t>(idx)] + 1);
    }
    return os.str();
  }
};

}  // namespace detail_common_break_points

/**
 * \ingroup engine_common_break_points
 * \brief Returns a copy of `problem.spec` with the break-point columns evaluated at `place` and `share`.
 *
 * Each slope entry is multiplied by \f$(z_j - \psi_k)_+\f$, each jump entry by \f$\mathbf{1}(z_j > \psi_k)\f$, and
 * each slope working column is filled with \f$-\delta_{kj}\{\mathbf{1}(z_j > \psi_k) + a_k \mathbf{1}(z_j = \psi_k)\}\f$,
 * with \f$\delta_{kj}\f$ read at `x` from the equation values in `problem.spec`. The working column of a change with a
 * jump is the change of the predictor over one interval,
 * \f[ \frac{\delta_{kj}\{(z_j - c_+)_+ - (z_j - c_-)_+\} + \gamma_{kj}\{\mathbf{1}(z_j > c_+) - \mathbf{1}(z_j > c_-)\}}
 * {c_+ - c_-}, \f]
 * where \f$c_-\f$ and \f$c_+\f$ are the middles of the intervals between neighbouring values of \f$z\f$ before and after
 * the interval of \f$\psi_k\f$; beside the first or the last interval, where one of them is missing, it is half an
 * interval outside the values. Its share is not read. Non-finite places are inactive and produce zero columns.
 *
 * \param problem Problem specification carrying the equation values in its design entries.
 * \param place Break-point places `[term][k]`.
 * \param share Shares `[term][k]` in \f$[0, 1]\f$.
 * \param x Coordinate vector of length \f$N\f$ used to evaluate \f$\delta_{kj}\f$.
 * \return Modified `row_model_spec`.
 * \throws std::invalid_argument when the place of a change with a jump and a working column has no value of \f$z\f$
 *         on one side.
 * \see find_common_break_points(), \ref engine_common_break_points
 */
inline row_model_spec with_break_point_columns(const common_break_point_problem& problem,
                                               const std::vector<std::vector<double>>& place,
                                               const std::vector<std::vector<double>>& share,
                                               const std::vector<double>& x) {
  const int n = detail_common_break_points::spec_n_rows(problem.spec);
  row_model_spec out = problem.spec;

  for (std::size_t t = 0; t < problem.terms.size(); ++t) {
    const auto& term = problem.terms[t];
    const std::size_t K = term.change.size();
    const bool with_jump = term.kind != break_point_kind::slope;
    std::vector<double> values;  // the different values of z, for the working columns of jumps
    if (with_jump && std::any_of(term.change.begin(), term.change.end(), [](const auto& c) { return c.working_entry >= 0; })) {
      values = term.z;
      std::sort(values.begin(), values.end());
      values.erase(std::unique(values.begin(), values.end()), values.end());
    }
    for (std::size_t k = 0; k < K; ++k) {
      const auto& ch = term.change[k];
      const double psi = place[t][k];
      const double a_k = share[t][k];
      const bool active = std::isfinite(psi);

      if (ch.working_entry >= 0) {
        auto& wd = out.design[static_cast<std::size_t>(ch.working_entry)];
        if (!active) {
          std::fill(wd.value.begin(), wd.value.end(), 0.0);
        } else if (with_jump) {
          const auto [before, after] = detail_common_break_points::neighbour_middles(values, psi);
          const double width = after - before;
          for (int j = 0; j < n; ++j) {
            const double zj = term.z[static_cast<std::size_t>(j)];
            double change = 0.0;
            if (zj > before) {
              if (!ch.slope_entries.empty())
                change = detail_common_break_points::equation_value(problem.spec, ch.slope_entries, j, x) *
                         (std::max(zj - after, 0.0) - (zj - before));
              if (zj <= after) change -= detail_common_break_points::equation_value(problem.spec, ch.jump_entries, j, x);
            }
            wd.value[static_cast<std::size_t>(j)] = change / width;
          }
        } else {
          for (int j = 0; j < n; ++j) {
            const double zj = term.z[static_cast<std::size_t>(j)];
            const double w_factor = (zj > psi ? 1.0 : 0.0) + (zj == psi ? a_k : 0.0);
            if (w_factor == 0.0) {
              wd.value[static_cast<std::size_t>(j)] = 0.0;
              continue;
            }
            const double delta = detail_common_break_points::equation_value(problem.spec, ch.slope_entries, j, x);
            wd.value[static_cast<std::size_t>(j)] = -delta * w_factor;
          }
        }
      }

      for (int ei : ch.slope_entries) {
        auto& d = out.design[static_cast<std::size_t>(ei)];
        const int w = d.width;
        if (!active) {
          std::fill(d.value.begin(), d.value.end(), 0.0);
        } else {
          for (int j = 0; j < n; ++j) {
            const double zj = term.z[static_cast<std::size_t>(j)];
            const double h = (zj > psi) ? (zj - psi) : 0.0;
            for (int c = 0; c < w; ++c) d.value[static_cast<std::size_t>(j) * w + c] *= h;
          }
        }
      }

      for (int ei : ch.jump_entries) {
        auto& d = out.design[static_cast<std::size_t>(ei)];
        const int w = d.width;
        if (!active) {
          std::fill(d.value.begin(), d.value.end(), 0.0);
        } else {
          for (int j = 0; j < n; ++j) {
            const double ind = (term.z[static_cast<std::size_t>(j)] > psi) ? 1.0 : 0.0;
            for (int c = 0; c < w; ++c) d.value[static_cast<std::size_t>(j) * w + c] *= ind;
          }
        }
      }
    }
  }
  return out;
}

namespace detail_common_break_points {
// the state at which a search ended; refuses a result of another problem
inline search_state state_of(const common_break_point_problem& problem, const problem_meta& meta, const common_break_points& found,
                             const std::string& who) {
  bool belongs = found.place.size() == problem.terms.size() && found.x.size() == static_cast<std::size_t>(meta.N) &&
                 found.hyperparameter.size() == problem.hyperparameters.size();
  for (std::size_t t = 0; belongs && t < problem.terms.size(); ++t)
    belongs = found.place[t].size() == problem.terms[t].change.size() && found.share[t].size() == found.place[t].size();
  if (!belongs) throw std::invalid_argument(who + "the places found are not those of this problem");
  search_state st;
  for (std::size_t t = 0; t < found.place.size(); ++t) {
    st.place.insert(st.place.end(), found.place[t].begin(), found.place[t].end());
    st.share.insert(st.share.end(), found.share[t].begin(), found.share[t].end());
  }
  st.x = found.x;
  st.hyperparameter = found.hyperparameter;
  return st;
}
}  // namespace detail_common_break_points

/**
 * \ingroup engine_common_break_points
 * \brief Whether find_common_break_points() takes these places as the `start` of a term.
 * \param z Explanatory variable, one value per row.
 * \param place Places to check, in increasing order.
 * \param least_values Different values of \f$z\f$ that must lie before the first place, between two places and after
 *        the last one; a value equal to a place lies before it.
 * \return `true` when the places are finite and strictly increasing and leave that many values on every side.
 * \throws std::invalid_argument when `z` contains a non-finite value or `least_values < 1`.
 * \see common_break_point_term, break_point_place_options, \ref engine_common_break_points
 */
inline bool break_point_places_are_admissible(std::vector<double> z, const std::vector<double>& place,
                                              int least_values = break_point_place_options{}.least_values) {
  if (least_values < 1) throw std::invalid_argument("break_point_places_are_admissible: least_values must be at least 1");
  for (double v : z)
    if (!std::isfinite(v)) throw std::invalid_argument("break_point_places_are_admissible: z contains a non-finite value");
  std::sort(z.begin(), z.end());
  z.erase(std::unique(z.begin(), z.end()), z.end());
  return detail_common_break_points::admissible_sorted(z, place, least_values);
}

/**
 * \ingroup engine_common_break_points
 * \brief Scans the places of one more break-point in a term whose break-points find_common_break_points() has found.
 *
 * The score statistic of every place is that of scan_break_points() at the fit with the places found, whose working columns
 * are among the columns of the model: the covariance counts the uncertainty of the places of the slopes, but not that of
 * jumps, which have none, nor of a place at a limit or not located. The numbers that only the marginal criterion moves are
 * taken as known. The new change has the design of the first one of the term.
 *
 * The largest statistic goes to largest_score_curve_bound() or largest_score_normal_draws(). For a bootstrap, call this
 * function and find_common_break_points() with the same options on the data and on every simulated response, since the
 * search does not always end at the lowest place.
 *
 * \tparam List `distrib_list` of the distributions the model may name.
 * \param problem The problem given to find_common_break_points().
 * \param options The options given to it.
 * \param found What it returned.
 * \param term Index of the term.
 * \param place Increasing candidate places; empty: for `slope` evenly_spaced_places(), for the kinds with a jump the middles of
 *        the intervals between neighbouring values of \f$z\f$, at most `options.places.limit`. Those too near a place found,
 *        or an end, are left out by `options.places.least_values`.
 * \return The scan.
 * \throws std::invalid_argument when the term does not exist; when `found` does not belong to `problem` or has no fit; when no
 *         place is left; when the changes of the term have different equations or coefficients that vary by row; with a
 *         penalty that has a kink; and when the model has no scan (with_row_effects()).
 * \see scan_break_points(), find_common_break_points(), \ref engine_break_point_scan
 */
template <class List>
break_point_scan scan_one_more_break_point(const common_break_point_problem& problem,
                                           const common_break_point_options<List>& options, const common_break_points& found,
                                           int term, const std::vector<double>& place = {}) {
  using namespace detail_common_break_points;
  const std::string who = "scan_one_more_break_point: ";
  if (term < 0 || term >= static_cast<int>(problem.terms.size())) throw std::invalid_argument(who + "the term does not exist");
  const common_break_point_term& bt = problem.terms[static_cast<std::size_t>(term)];
  if (!bt.same_equation) throw std::invalid_argument(who + "the changes of the term have different equations");
  search_context<List> ctx(problem, options, validate_and_analyze<List>(problem, options));
  if (ctx.meta.has_kinked) throw std::invalid_argument(who + "a penalty with a kink has no score statistic");
  search_state st = state_of(problem, ctx.meta, found, who);
  if (found.status == common_break_point_status::fit_failed || found.status == common_break_point_status::stopped ||
      !std::all_of(st.place.begin(), st.place.end(), [](double v) { return std::isfinite(v); }))
    throw std::invalid_argument(who + "the search of the places did not end with a fit");
  if (!ctx.settle_f(st)) throw std::invalid_argument(who + "the fit at the places found failed");

  break_point_candidates cand;
  cand.kind = bt.kind;
  cand.z = bt.z;
  ctx.build_candidate_design(term, 0, cand);
  if (cand.design.empty()) throw std::invalid_argument(who + "the coefficients of the change vary by row, or its parts differ");
  const term_info& ti = ctx.meta.terms[static_cast<std::size_t>(term)];
  const auto first = st.place.begin() + ti.offset;
  const std::vector<double> others(first, first + ti.K);
  if (place.empty() && bt.kind != break_point_kind::slope) {
    cand.place = places_between_values(bt.z, break_point_kind::jump, others, options.places).place;
  } else {
    for (double c : place.empty() ? evenly_spaced_places(bt.z) : place) {
      std::vector<double> all = others;
      all.insert(std::upper_bound(all.begin(), all.end(), c), c);
      if (admissible_sorted(ti.z_vals, all, options.places.least_values)) cand.place.push_back(c);
    }
  }
  if (cand.place.empty()) throw std::invalid_argument(who + "no place is far enough from those found and from the ends");

  std::vector<char> free_working = ctx.slope_places();
  for (std::size_t t = 0, idx = 0; t < found.place.size(); ++t)
    for (std::size_t k = 0; k < found.place[t].size(); ++k, ++idx)
      if (found.at_limit[t][k] || !found.located[t][k]) free_working[idx] = 0;
  const fitted_row_derivatives fitted = fitted_row_derivatives_of_predictor<List>(
      with_break_point_columns(problem, unflatten(ctx.meta, st.place), unflatten(ctx.meta, st.share), st.x), problem.build, st.x,
      problem.penalties, natural_hyperparameters(problem, st.hyperparameter), ctx.held_for_f(st.place, free_working), ti.predictor,
      options.scan_information, options.inner_curvature);
  return scan_break_points(fitted.rows, fitted.penalty, fitted.held, cand);
}

/**
 * \ingroup engine_common_break_points
 * \brief Searches for common break-point places, coordinates, and optional marginal hyperparameters.
 *
 * Initializes any unspecified places from score scans (or direct fits when no scan is available), settles slope
 * places by working-column iterations with one-sided kink checks, tests alternative single places and pairs when
 * `options.trial` is true, and when `problem.marginal` is true alternates with the Laplace marginal criterion.
 *
 * \tparam List `distrib_list` of the distributions the model may name.
 * \param problem Problem specification.
 * \param options Search options.
 * \return Final places, shares, coordinates, hyperparameters, objective, criterion, status, and counts.
 * \throws std::invalid_argument on any invalid problem or option specification.
 * \see with_break_point_columns(), common_break_point_problem, common_break_point_options, common_break_points,
 *      \ref engine_common_break_points
 */
template <class List>
common_break_points find_common_break_points(const common_break_point_problem& problem,
                                             const common_break_point_options<List>& options = {}) {
  using namespace detail_common_break_points;
  problem_meta meta = validate_and_analyze<List>(problem, options);
  search_context<List> ctx(problem, options, std::move(meta));

  search_state st;
  st.x = problem.start;
  st.hyperparameter = problem.hyperparameter_start;
  st.place.assign(static_cast<std::size_t>(ctx.meta.total_K), std::numeric_limits<double>::infinity());
  st.share.assign(static_cast<std::size_t>(ctx.meta.total_K), 0.0);

  optimizers::optimizer_status first_criterion_fit = optimizers::optimizer_status::converged;
  if (problem.marginal) {
    const std::vector<char> none_free(static_cast<std::size_t>(ctx.meta.total_K), 0);
    const auto init_v = ctx.marginal_fit(st.place, st.share, st.x, st.hyperparameter, none_free);
    if (!init_v.ok) first_criterion_fit = ctx.failure;
    if (init_v.ok) {
      st.hyperparameter = init_v.hyperparameter;
      st.x = init_v.x;
      st.criterion = init_v.value;
    }
  }

  bool fit_failed = !ctx.initialize_places(st);
  settle_outcome last_so;
  last_so.at_limit.assign(static_cast<std::size_t>(ctx.meta.total_K), 0);
  last_so.step.assign(static_cast<std::size_t>(ctx.meta.total_K), 0.0);
  bool rounds_converged = !problem.marginal;
  int rounds_done = 0;

  bool any_outer_slope = false;
  for (int idx = 0; idx < ctx.meta.total_K; ++idx) {
    const int t = ctx.meta.flat_term[static_cast<std::size_t>(idx)];
    const int k = ctx.meta.flat_k[static_cast<std::size_t>(idx)];
    if (problem.terms[static_cast<std::size_t>(t)].kind != break_point_kind::slope) continue;
    const int gc = ctx.meta.terms[static_cast<std::size_t>(t)].working_coord[static_cast<std::size_t>(k)];
    if (gc >= 0 && ctx.meta.in_on_criterion[static_cast<std::size_t>(gc)]) any_outer_slope = true;
  }

  const int max_rounds = problem.marginal ? options.round_limit : 1;
  for (int rnd = 0; rnd < max_rounds && !fit_failed && !ctx.stopped; ++rnd) {
    ctx.round = ++rounds_done;
    const std::vector<double> prev_places = st.place;
    const std::vector<double> prev_hyper = st.hyperparameter;
    const std::vector<double> prev_x = st.x;

    last_so = ctx.search_f(st);
    if (!std::isfinite(st.objective)) {
      fit_failed = true;
      break;
    }

    if (problem.marginal) {
      if (any_outer_slope) {
        typename search_context<List>::v_evaluator veval(ctx);
        double v_val = std::numeric_limits<double>::quiet_NaN();
        if (!veval.held_fit(st.place, st, v_val)) {
          fit_failed = true;
          break;
        }
        last_so = ctx.settle(st, v_val, veval);
        st.criterion = v_val;
      } else {
        const std::vector<char> none_free(static_cast<std::size_t>(ctx.meta.total_K), 0);
        const auto vf = ctx.marginal_fit(st.place, st.share, st.x, st.hyperparameter, none_free);
        if (!vf.ok) {
          fit_failed = true;
          break;
        }
        st.hyperparameter = vf.hyperparameter;
        st.x = vf.x;
        st.criterion = vf.value;
        st.objective = vf.inner_f;
        for (int idx = 0; idx < ctx.meta.total_K; ++idx) {
          const int t = ctx.meta.flat_term[static_cast<std::size_t>(idx)];
          const int k = ctx.meta.flat_k[static_cast<std::size_t>(idx)];
          const int gc = ctx.meta.terms[static_cast<std::size_t>(t)].working_coord[static_cast<std::size_t>(k)];
          if (gc >= 0) {
            last_so.step[static_cast<std::size_t>(idx)] = st.x[static_cast<std::size_t>(gc)];
            st.x[static_cast<std::size_t>(gc)] = 0.0;
          }
        }
      }

      // Ensure all working coordinates are 0 in st.x after step is recorded.
      for (int idx = 0; idx < ctx.meta.total_K; ++idx) {
        const int t = ctx.meta.flat_term[static_cast<std::size_t>(idx)];
        const int k = ctx.meta.flat_k[static_cast<std::size_t>(idx)];
        const int gc = ctx.meta.terms[static_cast<std::size_t>(t)].working_coord[static_cast<std::size_t>(k)];
        if (gc >= 0) st.x[static_cast<std::size_t>(gc)] = 0.0;
      }

      bool conv = true;
      for (int idx = 0; idx < ctx.meta.total_K; ++idx) {
        const auto& ti = ctx.meta.terms[static_cast<std::size_t>(ctx.meta.flat_term[static_cast<std::size_t>(idx)])];
        if (std::abs(st.place[static_cast<std::size_t>(idx)] - prev_places[static_cast<std::size_t>(idx)]) >
            options.place_tolerance * ti.range) {
          conv = false;
          break;
        }
      }
      for (std::size_t a = 0; conv && a < st.hyperparameter.size(); ++a) {
        if (std::abs(st.hyperparameter[a] - prev_hyper[a]) > 1e-6 * (1.0 + std::abs(st.hyperparameter[a])))
          conv = false;
      }
      for (int c : problem.on_criterion) {
        if (!conv) break;
        if (ctx.meta.read_by_term_pred[static_cast<std::size_t>(c)]) continue;
        if (std::abs(st.x[static_cast<std::size_t>(c)] - prev_x[static_cast<std::size_t>(c)]) >
            1e-6 * (1.0 + std::abs(st.x[static_cast<std::size_t>(c)])))
          conv = false;
      }
      if (conv) {
        rounds_converged = true;
        break;
      }
    }
  }

  common_break_points res;
  res.place = unflatten(ctx.meta, st.place);
  res.share = unflatten(ctx.meta, st.share);
  res.lower.resize(problem.terms.size());
  res.upper.resize(problem.terms.size());
  res.on_value.resize(problem.terms.size());
  for (std::size_t t = 0; t < problem.terms.size(); ++t) {
    const auto& term = problem.terms[t];
    const auto& ti = ctx.meta.terms[t];
    res.on_value[t].assign(static_cast<std::size_t>(ti.K), 0);
    if (term.kind == break_point_kind::slope) {
      for (int k = 0; k < ti.K; ++k) {
        const double pk = res.place[t][static_cast<std::size_t>(k)];
        const bool on = is_on_z(ti, pk);
        res.on_value[t][static_cast<std::size_t>(k)] = on ? 1 : 0;
        if (!on) res.share[t][static_cast<std::size_t>(k)] = 0.0;
      }
    } else {
      res.lower[t].resize(static_cast<std::size_t>(ti.K), std::numeric_limits<double>::quiet_NaN());
      res.upper[t].resize(static_cast<std::size_t>(ti.K), std::numeric_limits<double>::quiet_NaN());
      for (int k = 0; k < ti.K; ++k) {
        res.share[t][static_cast<std::size_t>(k)] = 0.0;
        const double pk = res.place[t][static_cast<std::size_t>(k)];
        if (std::isfinite(pk)) {
          const int nk = static_cast<int>(std::upper_bound(ti.z_vals.begin(), ti.z_vals.end(), pk) - ti.z_vals.begin());
          if (nk >= 1 && nk < static_cast<int>(ti.z_vals.size())) {
            res.lower[t][static_cast<std::size_t>(k)] = ti.z_vals[static_cast<std::size_t>(nk - 1)];
            res.upper[t][static_cast<std::size_t>(k)] = ti.z_vals[static_cast<std::size_t>(nk)];
          }
        }
      }
    }
  }

  res.step = last_so.step;
  res.first_criterion_fit = first_criterion_fit;
  if (fit_failed && !ctx.stopped) res.failure = ctx.failure;
  res.x = st.x;
  res.hyperparameter = st.hyperparameter;
  res.objective = st.objective;
  res.criterion = problem.marginal ? st.criterion : std::numeric_limits<double>::quiet_NaN();
  res.spec = with_break_point_columns(problem, res.place, res.share, res.x);
  res.rounds = rounds_done;
  res.fits = ctx.fits;
  res.criterion_fits = ctx.criterion_fits;
  res.scans = ctx.scans;
  res.places_tried = ctx.places_tried;
  res.places_possible = ctx.places_possible;
  res.trial_by_scan = ctx.trial_by_scan;

  std::vector<int> at_limit_indices;
  for (int idx = 0; idx < ctx.meta.total_K; ++idx)
    if (last_so.at_limit[static_cast<std::size_t>(idx)]) at_limit_indices.push_back(idx);

  res.at_limit.resize(problem.terms.size());
  res.located.resize(problem.terms.size());
  for (std::size_t t = 0; t < problem.terms.size(); ++t) {
    res.at_limit[t].assign(static_cast<std::size_t>(ctx.meta.terms[t].K), 0);
    res.located[t].assign(static_cast<std::size_t>(ctx.meta.terms[t].K), 1);
  }
  const auto cell = [&](std::vector<std::vector<char>>& v, int idx) -> char& {
    return v[static_cast<std::size_t>(ctx.meta.flat_term[static_cast<std::size_t>(idx)])]
            [static_cast<std::size_t>(ctx.meta.flat_k[static_cast<std::size_t>(idx)])];
  };
  for (int idx : at_limit_indices) cell(res.at_limit, idx) = 1;
  std::vector<int> not_loc;
  if (!fit_failed && !ctx.stopped) not_loc = ctx.check_not_located(st);
  for (int idx : not_loc) cell(res.located, idx) = 0;

  if (ctx.stopped) {
    res.status = common_break_point_status::stopped;
    res.message = "the search was stopped by a callback: the places are those reached until then.";
  } else if (fit_failed) {
    res.status = common_break_point_status::fit_failed;
    res.message = "the fit of the model failed at the places reached by the search.";
  } else if (!at_limit_indices.empty()) {
    res.status = common_break_point_status::at_limit;
    res.message = "the places " + ctx.format_place_list(at_limit_indices) +
                  " are as close to each other, or to the end of the values, as the search admits: the data support "
                  "fewer break-points.";
  } else {
    if (!not_loc.empty()) {
      res.status = common_break_point_status::not_located;
      res.message = "the places " + ctx.format_place_list(not_loc) + " are not located by the data.";
    } else if (!last_so.settled || !rounds_converged) {
      res.status = common_break_point_status::not_settled;
      res.message = "the search ended before the places settled.";
    } else {
      res.status = common_break_point_status::converged;
      res.message.clear();
    }
  }

  return res;
}

}  // namespace laplace::engine
