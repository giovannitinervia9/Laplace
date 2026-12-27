#pragma once

// Score scan over candidate places of a common break-point in one linear predictor (laplace::engine).
//
// Given a fitted row model with coefficients b, this header evaluates what adding one or more candidate columns
// in a single linear predictor would contribute at many candidate places c at once, without refitting the model
// at each place: a change of slope (z - c)_+, a level jump 1(z > c), or both, optionally multiplied by the q
// columns of a design matrix.
//
// First, with_row_effects() and row_derivatives_of_predictor() obtain the per-row score s_j, curvature W_j,
// and mixed second derivatives A_{j.} with b in one row-kernel pass. Then scan_break_points() sweeps the places
// in reverse order to form the score vector U, the covariance matrix J, and the quadratic statistics T_c
// without catastrophic cancellation. Finally, best_break_point_places() and best_break_point_pairs() pick local
// maxima of the quadratic fall, and largest_score_curve_bound() and largest_score_normal_draws() compute p-values
// for the largest statistic. Host only.

#include <laplace/distrib/generic_rng.hpp>
#include <laplace/engine/break_point_histories.hpp>
#include <laplace/engine/inner_curvature.hpp>
#include <laplace/sparse/sparse_ldlt.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace laplace::engine {

namespace detail_break_point_scan {

// Column-by-column Cholesky factorization A = L L' of a p x p symmetric matrix (row-major with stride `stride`),
// writing lower-triangular L (p x p, row-major). Returns false if any scale[j] is not positive or any pivot
// falls at or below rel_tol * scale[j] (including NaN).
inline bool cholesky_factor(int p, const double* A, int stride, double* L, const double* scale, double rel_tol) {
  for (int i = 0; i < p * p; ++i) L[i] = 0.0;
  for (int j = 0; j < p; ++j) {
    if (!(scale[j] > 0.0)) return false;
    double d = A[static_cast<std::size_t>(j) * stride + j];
    for (int k = 0; k < j; ++k) {
      const double ljk = L[static_cast<std::size_t>(j) * p + k];
      d -= ljk * ljk;
    }
    if (!(d > rel_tol * scale[j])) return false;
    const double ljj = std::sqrt(d);
    L[static_cast<std::size_t>(j) * p + j] = ljj;
    for (int i = j + 1; i < p; ++i) {
      double s = A[static_cast<std::size_t>(i) * stride + j];
      for (int k = 0; k < j; ++k)
        s -= L[static_cast<std::size_t>(i) * p + k] * L[static_cast<std::size_t>(j) * p + k];
      L[static_cast<std::size_t>(i) * p + j] = s / ljj;
    }
  }
  return true;
}

// Forward substitution solving L x = b for a p x p row-major lower-triangular matrix L.
inline void solve_lower(int p, const double* L, const double* b, double* x) {
  for (int i = 0; i < p; ++i) {
    double s = b[i];
    for (int k = 0; k < i; ++k) s -= L[static_cast<std::size_t>(i) * p + k] * x[k];
    x[i] = s / L[static_cast<std::size_t>(i) * p + i];
  }
}

}  // namespace detail_break_point_scan

/**
 * \ingroup engine_break_point_scan
 * \brief Copies `spec` and appends one unit-level effect per row to linear predictor `predictor`.
 *
 * Adds a grouping of \f$n\f$ groups of width \f$1\f$ where row \f$i\f$ belongs to group \f$i\f$: if `spec.group`
 * is empty it becomes the first grouping, otherwise it is appended to `spec.crossed` with `block = -1`. Its
 * coordinates follow all existing coordinates of `spec`, and a width-1 design block with value \f$1\f$ feeds
 * `predictor` with coordinate \f$N + i\f$ on row \f$i\f$.
 *
 * \param spec Base model specification.
 * \param predictor Target linear predictor index in \f$[0,\f$ `spec.n_predictors`\f$)\f$.
 * \return Model specification augmented with one effect per row.
 * \throws std::invalid_argument when `predictor` is out of range, `spec.reduction.kind` is not
 *         `row_reduction_kind::sum`, `spec.response_dimension < 1`, or `spec` already has
 *         `row_grouping_capacity` groupings.
 * \see row_derivatives_of_predictor(), \ref engine_break_point_scan
 */
inline row_model_spec with_row_effects(const row_model_spec& spec, int predictor) {
  if (predictor < 0 || predictor >= spec.n_predictors)
    throw std::invalid_argument("with_row_effects: predictor is outside [0, n_predictors)");
  if (spec.reduction.kind != row_reduction_kind::sum)
    throw std::invalid_argument("with_row_effects: a recursion and a latent class have no row by row second derivative");
  if (spec.response_dimension < 1)
    throw std::invalid_argument("with_row_effects: response_dimension must be at least 1");
  const int n_groupings = spec.group.empty() ? 0 : 1 + static_cast<int>(spec.crossed.size());
  if (n_groupings >= row_grouping_capacity)
    throw std::invalid_argument("with_row_effects: the model already has the maximum number of groupings and has no "
                                "room for the grouping of the rows");

  const int n = static_cast<int>(spec.y.size()) / spec.response_dimension;
  int N = spec.n_global;
  if (!spec.group.empty()) {
    N += spec.n_groups * spec.group_width;
    for (const auto& cr : spec.crossed)
      if (cr.block < 0) N += cr.n_groups * cr.width;
  }

  row_model_spec out = spec;
  std::vector<int> row_group(static_cast<std::size_t>(n));
  std::iota(row_group.begin(), row_group.end(), 0);
  if (out.group.empty()) {
    out.group = std::move(row_group);
    out.n_groups = n;
    out.group_width = 1;
  } else {
    row_grouping g;
    g.group = std::move(row_group);
    g.n_groups = n;
    g.width = 1;
    g.block = -1;
    out.crossed.push_back(std::move(g));
  }

  design_entries d;
  d.predictor = predictor;
  d.width = 1;
  d.value.assign(static_cast<std::size_t>(n), 1.0);
  d.coefficient.resize(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) d.coefficient[static_cast<std::size_t>(i)] = N + i;
  out.design.push_back(std::move(d));
  return out;
}

/**
 * \ingroup engine_break_point_scan
 * \brief Per-row first, second, and mixed derivatives of the weighted log-likelihood in one linear predictor.
 *
 * Holds the score \f$s_j\f$, negative second derivative \f$W_j\f$, and sparse row-major mixed negative second
 * derivatives \f$A_{j.}\f$ with the \f$N\f$ model coordinates, together with the gradient and information matrix
 * of minus the weighted log-likelihood over the \f$N\f$ model coordinates.
 *
 * \see row_derivatives_of_predictor(), scan_break_points(), \ref engine_break_point_scan
 */
struct predictor_row_derivatives {
  int rows = 0;                   ///< number of rows \f$n\f$
  int coordinates = 0;            ///< number of model coordinates \f$N\f$, excluding the row effects
  std::vector<double> score;      ///< per-row score \f$s_j\f$ (length \f$n\f$)
  std::vector<double> curvature;  ///< per-row curvature \f$W_j\f$ (length \f$n\f$)
  std::vector<int> start;         ///< row offsets of \f$A\f$ (length \f$n + 1\f$)
  std::vector<int> coordinate;    ///< column coordinates of the entries of \f$A\f$
  std::vector<double> mixed;      ///< nonzero entries of \f$A\f$
  std::vector<double> gradient;   ///< gradient of minus the log-likelihood in the \f$N\f$ coordinates
  symmetric_entries information;  ///< \f$N \times N\f$ information of minus the log-likelihood
};

/**
 * \ingroup engine_break_point_scan
 * \brief Assembles the per-row derivatives in one linear predictor at `x` in a single kernel call.
 *
 * Evaluates `with_rows` (built from with_row_effects()) at \f$(x, 0)\f$ with `assemble_row_model<List>()` and
 * separates the \f$N \times N\f$ model information, the per-row curvatures \f$W_j\f$, and the mixed derivatives
 * \f$A_{j.}\f$ sorted by row.
 *
 * \tparam List `distrib_list` containing the distribution indexed by `with_rows`.
 * \param with_rows Model built from with_row_effects().
 * \param x Model coordinate vector of length \f$N =\f$ `with_rows.n_coordinates() - with_rows.view.n`.
 * \param information Either `row_quantity::observed_information` or `row_quantity::expected_information`.
 * \return The assembled per-row and model-coordinate derivatives.
 * \throws std::invalid_argument when `information` is the expected one and the law has none (a censored law, for example), and
 *         when `x` has the wrong length or `information` is not observed or expected
 *         information.
 * \see with_row_effects(), scan_break_points(), \ref engine_break_point_scan
 */
template <class List>
predictor_row_derivatives row_derivatives_of_predictor(const row_model& with_rows, const std::vector<double>& x,
                                                       row_quantity information) {
  if (information != row_quantity::observed_information && information != row_quantity::expected_information)
    throw std::invalid_argument("row_derivatives_of_predictor: information must be observed_information or "
                                "expected_information");
  if (information == row_quantity::expected_information)
    detail_rows::check_expected_information<List>(with_rows, "row_derivatives_of_predictor");
  const int n = with_rows.view.n;
  const int total = with_rows.n_coordinates();
  const int N = total - n;
  if (N < 0 || static_cast<int>(x.size()) != N)
    throw std::invalid_argument("row_derivatives_of_predictor: x must have length with_rows.n_coordinates() - n");

  Kokkos::View<double*, row_model_view::mem> xd("laplace::engine::row_derivatives_of_predictor::x", total);
  auto hx = Kokkos::create_mirror_view(xd);
  for (int j = 0; j < N; ++j) hx(j) = x[static_cast<std::size_t>(j)];
  for (int j = N; j < total; ++j) hx(j) = 0.0;
  Kokkos::deep_copy(xd, hx);

  row_assembly a;
  assemble_row_model<List>(with_rows, xd, information, a);

  predictor_row_derivatives out;
  out.rows = n;
  out.coordinates = N;
  out.score.resize(static_cast<std::size_t>(n), 0.0);
  out.curvature.assign(static_cast<std::size_t>(n), 0.0);
  out.start.assign(static_cast<std::size_t>(n) + 1, 0);
  out.gradient.resize(static_cast<std::size_t>(N), 0.0);
  out.information.n = N;

  for (int c = 0; c < N; ++c) out.gradient[static_cast<std::size_t>(c)] = a.gradient[static_cast<std::size_t>(c)];
  for (int j = 0; j < n; ++j) out.score[static_cast<std::size_t>(j)] = -a.gradient[static_cast<std::size_t>(N + j)];

  const std::size_t n_info = a.information.size();
  for (std::size_t q = 0; q < n_info; ++q) {
    const int r = with_rows.information_row[q];
    if (r < 0) continue;
    const int c = with_rows.information_column[q];
    if (c < 0) continue;
    const double v = a.information[q];
    if (r < N) {
      out.information.row.push_back(r);
      out.information.column.push_back(c);
      out.information.value.push_back(v);
    } else if (c >= N) {
      if (r == c) out.curvature[static_cast<std::size_t>(r - N)] = v;
    } else {
      if (v != 0.0) ++out.start[static_cast<std::size_t>(r - N) + 1];
    }
  }

  for (int j = 0; j < n; ++j) out.start[static_cast<std::size_t>(j) + 1] += out.start[static_cast<std::size_t>(j)];
  const int nnz = out.start[static_cast<std::size_t>(n)];
  out.coordinate.resize(static_cast<std::size_t>(nnz));
  out.mixed.resize(static_cast<std::size_t>(nnz));

  std::vector<int> pos = out.start;
  for (std::size_t q = 0; q < n_info; ++q) {
    const int r = with_rows.information_row[q];
    if (r < N) continue;
    const int c = with_rows.information_column[q];
    if (c < 0 || c >= N) continue;
    const double v = a.information[q];
    if (v == 0.0) continue;
    const int dst = pos[static_cast<std::size_t>(r - N)]++;
    out.coordinate[static_cast<std::size_t>(dst)] = c;
    out.mixed[static_cast<std::size_t>(dst)] = v;
  }

  return out;
}

/**
 * \ingroup engine_break_point_scan
 * \brief Options controlling candidate break-point placement in places_between_values().
 * \see places_between_values(), \ref engine
 */
struct break_point_place_options {
  int least_values = 3;         ///< distinct values of \f$z\f$ on each side of a place and between it and other break-points
  int places_per_interval = 3;  ///< candidate places per interval between neighbouring values, for `slope` and `slope_and_jump`
  int limit = 200;              ///< maximum number of places returned
  double lower = -std::numeric_limits<double>::infinity();  ///< lower bound on returned places
  double upper = std::numeric_limits<double>::infinity();   ///< upper bound on returned places
};

/**
 * \ingroup engine_break_point_scan
 * \brief Candidate break-point places returned by places_between_values().
 * \see places_between_values(), \ref engine_break_point_scan
 */
struct break_point_places {
  std::vector<double> place;  ///< selected candidate places, strictly increasing
  int possible = 0;           ///< total number of admissible places before applying `limit`
};

/**
 * \ingroup engine_break_point_scan
 * \brief Builds candidate break-point places between the distinct values of an explanatory variable `z`.
 *
 * With distinct sorted values \f$v_0 < \dots < v_{V-1}\f$, each admissible interval \f$[v_m, v_{m+1})\f$ yields
 * its midpoint for `jump`, or \f$v_m + (j / P)(v_{m+1} - v_m)\f$ for \f$j = 0, \dots, P - 1\f$ for `slope` and
 * `slope_and_jump`. An interval is kept when at least `least_values` distinct values lie on each side and
 * between it and every value in `others`, and each candidate lies in `[lower, upper]`. If more than `limit`
 * candidates remain, `limit` evenly indexed ones are returned.
 *
 * \param z Values of the explanatory variable.
 * \param kind Break-point kind.
 * \param others Existing break-point places to stay separated from.
 * \param options Placement options.
 * \return Selected places and the total count of admissible places.
 * \throws std::invalid_argument when `z` is empty or contains a non-finite value, `least_values < 1`,
 *         `places_per_interval < 1`, or `limit < 2`.
 * \see evenly_spaced_places(), \ref engine_break_point_scan
 */
inline break_point_places places_between_values(const std::vector<double>& z, break_point_kind kind,
                                                const std::vector<double>& others = {},
                                                const break_point_place_options& options = {}) {
  if (z.empty()) throw std::invalid_argument("places_between_values: z must not be empty");
  for (double v : z)
    if (!std::isfinite(v)) throw std::invalid_argument("places_between_values: z contains a non-finite value");
  if (options.least_values < 1)
    throw std::invalid_argument("places_between_values: least_values must be at least 1");
  if (options.places_per_interval < 1)
    throw std::invalid_argument("places_between_values: places_per_interval must be at least 1");
  if (options.limit < 2) throw std::invalid_argument("places_between_values: limit must be at least 2");

  std::vector<double> v = z;
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
  const int V = static_cast<int>(v.size());

  std::vector<int> other_counts;
  other_counts.reserve(others.size());
  for (double o : others)
    other_counts.push_back(static_cast<int>(std::upper_bound(v.begin(), v.end(), o) - v.begin()));

  std::vector<double> cand;
  for (int m = 0; m + 1 < V; ++m) {
    const int left = m + 1;
    if (left < options.least_values || V - left < options.least_values) continue;
    bool separated = true;
    for (int ko : other_counts) {
      if (std::abs(left - ko) < options.least_values) {
        separated = false;
        break;
      }
    }
    if (!separated) continue;

    const double lo = v[static_cast<std::size_t>(m)];
    const double hi = v[static_cast<std::size_t>(m + 1)];
    if (kind == break_point_kind::jump) {
      double c = lo + 0.5 * (hi - lo);
      if (!(c < hi)) c = lo;
      if (c >= options.lower && c <= options.upper && (cand.empty() || c > cand.back())) cand.push_back(c);
    } else {
      const int P = options.places_per_interval;
      for (int j = 0; j < P; ++j) {
        double c = lo + (static_cast<double>(j) / static_cast<double>(P)) * (hi - lo);
        if (!(c < hi)) c = lo;
        if (c >= options.lower && c <= options.upper && (cand.empty() || c > cand.back())) cand.push_back(c);
      }
    }
  }

  break_point_places out;
  out.possible = static_cast<int>(cand.size());
  if (out.possible <= options.limit) {
    out.place = std::move(cand);
  } else {
    out.place.reserve(static_cast<std::size_t>(options.limit));
    for (int k = 0; k < options.limit; ++k) {
      const int idx = static_cast<int>(std::llround(
          static_cast<double>(k) * static_cast<double>(out.possible - 1) / static_cast<double>(options.limit - 1)));
      out.place.push_back(cand[static_cast<std::size_t>(idx)]);
    }
  }
  return out;
}

/**
 * \ingroup engine_break_point_scan
 * \brief Builds `number` evenly spaced places between the trimmed extremes of `z`.
 *
 * With \f$z_{(0)} \le \dots \le z_{(n-1)}\f$ the sorted values of all rows and \f$k = \lfloor s\, n \rfloor\f$ where \f$s\f$ is `edge_share`,
 * returns `number` evenly spaced values from \f$z_{(k)}\f$ to \f$z_{(n-1-k)}\f$, both ends included.
 *
 * \param z Values of the explanatory variable.
 * \param number Number of places to return (at least 2).
 * \param edge_share Fraction of observations trimmed from each end, in \f$[0, 0.5)\f$.
 * \return Strictly increasing vector of `number` places.
 * \throws std::invalid_argument when `z` is empty or contains a non-finite value, `number < 2`, `edge_share`
 *         is outside \f$[0, 0.5)\f$, or the two ends are equal.
 * \see places_between_values(), \ref engine_break_point_scan
 */
inline std::vector<double> evenly_spaced_places(const std::vector<double>& z, int number = 50,
                                                double edge_share = 0.05) {
  if (z.empty()) throw std::invalid_argument("evenly_spaced_places: z must not be empty");
  for (double v : z)
    if (!std::isfinite(v)) throw std::invalid_argument("evenly_spaced_places: z contains a non-finite value");
  if (number < 2) throw std::invalid_argument("evenly_spaced_places: number must be at least 2");
  if (!std::isfinite(edge_share) || edge_share < 0.0 || edge_share >= 0.5)
    throw std::invalid_argument("evenly_spaced_places: edge_share must lie in [0, 0.5)");

  std::vector<double> s = z;
  std::sort(s.begin(), s.end());
  const int n = static_cast<int>(s.size());
  const int k = static_cast<int>(std::floor(edge_share * static_cast<double>(n)));
  const double lo = s[static_cast<std::size_t>(k)];
  const double hi = s[static_cast<std::size_t>(n - 1 - k)];
  if (!(lo < hi)) throw std::invalid_argument("evenly_spaced_places: the two ends are equal");

  std::vector<double> out(static_cast<std::size_t>(number));
  for (int i = 0; i < number; ++i)
    out[static_cast<std::size_t>(i)] =
        (i == number - 1) ? hi : lo + (hi - lo) * static_cast<double>(i) / static_cast<double>(number - 1);
  return out;
}

/**
 * \ingroup engine_break_point_scan
 * \brief Candidate break-point places, explanatory variable, and optional interaction design for scan_break_points().
 * \see scan_break_points(), \ref engine_break_point_scan
 */
struct break_point_candidates {
  break_point_kind kind = break_point_kind::slope;  ///< break-point kind
  std::vector<double> z;                            ///< explanatory variable (length \f$n\f$)
  std::vector<double> place;                        ///< strictly increasing candidate places
  std::vector<double> design;                       ///< \f$n \times q\f$ design matrix by rows; empty for one column of ones
  int design_width = 1;                             ///< number of design columns \f$q \ge 1\f$
};

/**
 * \ingroup engine_break_point_scan
 * \brief Result of scanning candidate break-point places with scan_break_points().
 *
 * With \f$C\f$ places and \f$p = n_d q\f$ columns per place, where \f$n_d\f$ is `break_point_effect_count(kind)`,
 * `score` holds the \f$C p\f$ score entries \f$U\f$, `covariance` holds the symmetric \f$(C p) \times (C p)\f$
 * matrix \f$J\f$ by rows, and `statistic[c]` holds \f$T_c = U_c^\top J_{cc}^{-1} U_c\f$ (or \f$0\f$ where place
 * \f$c\f$ is not usable).
 *
 * \see scan_break_points(), best_break_point_places(), best_break_point_pairs(), largest_score_curve_bound(),
 *      largest_score_normal_draws(), \ref engine_break_point_scan
 */
struct break_point_scan {
  break_point_kind kind = break_point_kind::slope;  ///< break-point kind
  int block = 1;                                    ///< columns per place \f$p\f$
  std::vector<double> place;                        ///< candidate places (length \f$C\f$)
  std::vector<double> score;                        ///< score vector \f$U\f$ (length \f$C p\f$)
  std::vector<double> covariance;                   ///< symmetric covariance matrix \f$J\f$, \f$(C p) \times (C p)\f$ by rows
  std::vector<double> statistic;                    ///< test statistics \f$T_c\f$; \f$0\f$ where not usable
  std::vector<char> usable;                         ///< `1` where \f$J_{cc}\f$ passed the pivot rule, `0` otherwise
  int left_out = 0;                                 ///< number of places that are not usable
  double largest = 0.0;                             ///< largest \f$T_c\f$ among usable places
  int best = -1;                                    ///< index of the place achieving `largest`, or `-1` if none is usable
};

/**
 * \ingroup engine_break_point_scan
 * \brief Computes the score vector, covariance matrix, and per-place test statistics across all candidate places.
 *
 * Combines `rows.information` and `penalty`, restricts to coordinates not in `held`, factorizes \f$H\f$ with
 * `sparse::sparse_ldlt`, and sweeps the candidate places from last to first to form \f$U\f$, \f$J\f$, and
 * \f$T_c = U_c^\top J_{cc}^{-1} U_c\f$ without expanding \f$(z - c)(z - d)\f$. A place is marked usable when
 * every Cholesky pivot of \f$J_{cc}\f$ exceeds \f$10^{-8}\f$ times the unadjusted diagonal \f$\sum_j W_j x_{cj}^2\f$
 * and that diagonal is positive.
 *
 * \param rows Per-row derivatives from row_derivatives_of_predictor().
 * \param penalty Second derivative of the penalties (dimension \f$N\f$).
 * \param held Indices of held coordinates in \f$[0, N)\f$.
 * \param candidates Candidate places, explanatory variable, and optional design columns.
 * \param penalized_gradient Gradient \f$G\f$ of the penalized objective at the point (length \f$N\f$, or empty for zero).
 * \return Scan results containing \f$U\f$, \f$J\f$, \f$T_c\f$, usability flags, and the best place.
 * \throws std::invalid_argument on inconsistent dimensions, invalid places or held indices, or a curvature matrix
 *         that is not positive definite.
 * \see row_derivatives_of_predictor(), best_break_point_places(), best_break_point_pairs(), \ref engine_break_point_scan
 */
inline break_point_scan scan_break_points(const predictor_row_derivatives& rows, const symmetric_entries& penalty,
                                          const std::vector<int>& held, const break_point_candidates& candidates,
                                          const std::vector<double>& penalized_gradient = {}) {
  const int n = rows.rows;
  const int N = rows.coordinates;
  if (static_cast<int>(candidates.z.size()) != n)
    throw std::invalid_argument("scan_break_points: z has the wrong length");
  for (double zv : candidates.z)
    if (!std::isfinite(zv)) throw std::invalid_argument("scan_break_points: z contains a non-finite value");
  if (candidates.design_width < 1)
    throw std::invalid_argument("scan_break_points: design_width must be at least 1");
  const int q = candidates.design_width;
  if (candidates.design.empty()) {
    if (q != 1) throw std::invalid_argument("scan_break_points: design is empty while design_width is not 1");
  } else {
    if (static_cast<int>(candidates.design.size()) != n * q)
      throw std::invalid_argument("scan_break_points: design has the wrong length");
  }
  if (candidates.place.empty()) throw std::invalid_argument("scan_break_points: no candidate place was given");
  const int C = static_cast<int>(candidates.place.size());
  for (int c = 0; c < C; ++c) {
    if (!std::isfinite(candidates.place[static_cast<std::size_t>(c)]))
      throw std::invalid_argument("scan_break_points: a candidate place is not finite");
    if (c > 0 && !(candidates.place[static_cast<std::size_t>(c)] > candidates.place[static_cast<std::size_t>(c - 1)]))
      throw std::invalid_argument("scan_break_points: candidate places must be strictly increasing");
  }
  if (penalty.n != N)
    throw std::invalid_argument("scan_break_points: penalty has a different dimension from rows");
  if (rows.information.n != N)
    throw std::invalid_argument("scan_break_points: rows.information has a different dimension from rows.coordinates");
  if (!penalized_gradient.empty() && static_cast<int>(penalized_gradient.size()) != N)
    throw std::invalid_argument("scan_break_points: penalized_gradient has the wrong length");

  std::vector<char> is_held(static_cast<std::size_t>(N), 0);
  for (int h : held) {
    if (h < 0 || h >= N)
      throw std::invalid_argument("scan_break_points: a held coordinate is outside [0, N)");
    is_held[static_cast<std::size_t>(h)] = 1;
  }

  sparse::sparse_ldlt ldlt;
  if (N > 0) {
    symmetric_entries diag;
    diag.n = N;
    diag.row.resize(static_cast<std::size_t>(N));
    diag.column.resize(static_cast<std::size_t>(N));
    diag.value.assign(static_cast<std::size_t>(N), 0.0);
    for (int j = 0; j < N; ++j) {
      diag.row[static_cast<std::size_t>(j)] = j;
      diag.column[static_cast<std::size_t>(j)] = j;
    }
    const symmetric_entries summed =
        detail_inner_curvature::sum(detail_inner_curvature::sum(diag, rows.information), penalty);

    std::vector<int> col_ptr(static_cast<std::size_t>(N) + 1, 0);
    std::vector<int> row_idx;
    std::vector<double> values;
    row_idx.reserve(summed.value.size());
    values.reserve(summed.value.size());
    for (std::size_t idx = 0; idx < summed.value.size(); ++idx) {
      const int r = summed.row[idx], c = summed.column[idx];
      if (is_held[static_cast<std::size_t>(r)] || is_held[static_cast<std::size_t>(c)]) {
        if (r != c) continue;
        row_idx.push_back(r);
        values.push_back(1.0);
      } else {
        row_idx.push_back(r);
        values.push_back(summed.value[idx]);
      }
      ++col_ptr[static_cast<std::size_t>(c) + 1];
    }
    for (int c = 0; c < N; ++c) col_ptr[static_cast<std::size_t>(c) + 1] += col_ptr[static_cast<std::size_t>(c)];
    if (ldlt.factorize(N, col_ptr.data(), row_idx.data(), values.data()) !=
        sparse::sparse_ldlt_outcome::positive_definite)
      throw std::invalid_argument("scan_break_points: the curvature at the point is not positive definite");
  }

  const bool has_slope =
      candidates.kind == break_point_kind::slope || candidates.kind == break_point_kind::slope_and_jump;
  const bool has_jump =
      candidates.kind == break_point_kind::jump || candidates.kind == break_point_kind::slope_and_jump;
  const int p = break_point_effect_count(candidates.kind) * q;
  const int M = C * p;
  const int jump_off = has_slope ? q : 0;

  std::vector<int> order(static_cast<std::size_t>(n));
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return candidates.z[static_cast<std::size_t>(a)] < candidates.z[static_cast<std::size_t>(b)];
  });

  const std::size_t qq = static_cast<std::size_t>(q) * q;
  std::vector<double> W0(qq, 0.0), W1(qq, 0.0), W2(qq, 0.0);
  std::vector<double> s0(static_cast<std::size_t>(q), 0.0), s1(static_cast<std::size_t>(q), 0.0);
  std::vector<double> B0(static_cast<std::size_t>(q) * N, 0.0), B1(static_cast<std::size_t>(q) * N, 0.0);

  std::vector<double> all_W0(static_cast<std::size_t>(C) * qq, 0.0);
  std::vector<double> all_W1(static_cast<std::size_t>(C) * qq, 0.0);
  std::vector<double> all_W2(static_cast<std::size_t>(C) * qq, 0.0);
  std::vector<double> B(static_cast<std::size_t>(M) * N, 0.0);  // column-major: column col at B[col * N ..]

  break_point_scan out;
  out.kind = candidates.kind;
  out.block = p;
  out.place = candidates.place;
  out.score.assign(static_cast<std::size_t>(M), 0.0);
  out.covariance.assign(static_cast<std::size_t>(M) * M, 0.0);
  out.statistic.assign(static_cast<std::size_t>(C), 0.0);
  out.usable.assign(static_cast<std::size_t>(C), 0);

  int r_idx = n - 1;
  for (int c = C - 1; c >= 0; --c) {
    const double pc = candidates.place[static_cast<std::size_t>(c)];
    if (c < C - 1) {
      const double h = candidates.place[static_cast<std::size_t>(c + 1)] - pc;
      const double h2 = h * h;
      for (std::size_t ab = 0; ab < qq; ++ab) {
        W2[ab] += 2.0 * h * W1[ab] + h2 * W0[ab];
        W1[ab] += h * W0[ab];
      }
      for (int a = 0; a < q; ++a) {
        s1[static_cast<std::size_t>(a)] += h * s0[static_cast<std::size_t>(a)];
        double* b1 = B1.data() + static_cast<std::size_t>(a) * N;
        const double* b0 = B0.data() + static_cast<std::size_t>(a) * N;
        for (int k = 0; k < N; ++k) b1[k] += h * b0[k];
      }
    }

    while (r_idx >= 0 && candidates.z[static_cast<std::size_t>(order[static_cast<std::size_t>(r_idx)])] > pc) {
      const int j = order[static_cast<std::size_t>(r_idx--)];
      const double dz = candidates.z[static_cast<std::size_t>(j)] - pc;
      const double wj = rows.curvature[static_cast<std::size_t>(j)];
      const double sj = rows.score[static_cast<std::size_t>(j)];
      const int a_start = rows.start[static_cast<std::size_t>(j)];
      const int a_end = rows.start[static_cast<std::size_t>(j) + 1];
      for (int a = 0; a < q; ++a) {
        const double da =
            candidates.design.empty() ? 1.0 : candidates.design[static_cast<std::size_t>(j) * q + a];
        s0[static_cast<std::size_t>(a)] += sj * da;
        s1[static_cast<std::size_t>(a)] += dz * sj * da;
        const double wda = wj * da;
        for (int b = 0; b < q; ++b) {
          const double db =
              candidates.design.empty() ? 1.0 : candidates.design[static_cast<std::size_t>(j) * q + b];
          const double t = wda * db;
          const std::size_t ab = static_cast<std::size_t>(a) * q + b;
          W0[ab] += t;
          W1[ab] += dz * t;
          W2[ab] += dz * dz * t;
        }
        double* b0 = B0.data() + static_cast<std::size_t>(a) * N;
        double* b1 = B1.data() + static_cast<std::size_t>(a) * N;
        for (int e = a_start; e < a_end; ++e) {
          const int coord = rows.coordinate[static_cast<std::size_t>(e)];
          if (is_held[static_cast<std::size_t>(coord)]) continue;
          const double v = da * rows.mixed[static_cast<std::size_t>(e)];
          b0[coord] += v;
          b1[coord] += dz * v;
        }
      }
    }

    const std::size_t w_off = static_cast<std::size_t>(c) * qq;
    std::copy(W0.begin(), W0.end(), all_W0.begin() + static_cast<std::ptrdiff_t>(w_off));
    std::copy(W1.begin(), W1.end(), all_W1.begin() + static_cast<std::ptrdiff_t>(w_off));
    std::copy(W2.begin(), W2.end(), all_W2.begin() + static_cast<std::ptrdiff_t>(w_off));

    const int col_base = c * p;
    if (has_slope) {
      for (int a = 0; a < q; ++a) {
        const int col = col_base + a;
        out.score[static_cast<std::size_t>(col)] = s1[static_cast<std::size_t>(a)];
        if (N > 0)
          std::copy(B1.data() + static_cast<std::size_t>(a) * N,
                    B1.data() + static_cast<std::size_t>(a + 1) * N,
                    B.data() + static_cast<std::size_t>(col) * N);
      }
    }
    if (has_jump) {
      for (int a = 0; a < q; ++a) {
        const int col = col_base + jump_off + a;
        out.score[static_cast<std::size_t>(col)] = s0[static_cast<std::size_t>(a)];
        if (N > 0)
          std::copy(B0.data() + static_cast<std::size_t>(a) * N,
                    B0.data() + static_cast<std::size_t>(a + 1) * N,
                    B.data() + static_cast<std::size_t>(col) * N);
      }
    }
  }

  // Raw W x_c x_d blocks for every pair of places c <= d, read at the later place d.
  std::vector<double> raw_diag(static_cast<std::size_t>(M), 0.0);
  for (int c = 0; c < C; ++c) {
    const double pc = candidates.place[static_cast<std::size_t>(c)];
    for (int d = c; d < C; ++d) {
      const double h = candidates.place[static_cast<std::size_t>(d)] - pc;
      const double* wd0 = all_W0.data() + static_cast<std::size_t>(d) * qq;
      const double* wd1 = all_W1.data() + static_cast<std::size_t>(d) * qq;
      const double* wd2 = all_W2.data() + static_cast<std::size_t>(d) * qq;
      const int row_base = c * p;
      const int col_base = d * p;

      auto write_block = [&](int r_off, int c_off, auto entry) {
        for (int a = 0; a < q; ++a) {
          for (int b = 0; b < q; ++b) {
            const int r = row_base + r_off + a;
            const int k = col_base + c_off + b;
            const double val = entry(static_cast<std::size_t>(a) * q + b);
            out.covariance[static_cast<std::size_t>(r) * M + k] = val;
            out.covariance[static_cast<std::size_t>(k) * M + r] = val;
          }
        }
      };

      if (has_slope)
        write_block(0, 0, [&](std::size_t ab) { return wd2[ab] + h * wd1[ab]; });
      if (has_slope && has_jump) {
        write_block(0, jump_off, [&](std::size_t ab) { return wd1[ab] + h * wd0[ab]; });
        write_block(jump_off, 0, [&](std::size_t ab) { return wd1[ab]; });
      }
      if (has_jump)
        write_block(jump_off, jump_off, [&](std::size_t ab) { return wd0[ab]; });
    }
  }
  for (int k = 0; k < M; ++k) raw_diag[static_cast<std::size_t>(k)] = out.covariance[static_cast<std::size_t>(k) * M + k];

  // Adjust U by B' H^-1 G and J by -B' H^-1 B.
  if (N > 0) {
    if (!penalized_gradient.empty()) {
      std::vector<double> HinvG = penalized_gradient;
      for (int k = 0; k < N; ++k)
        if (is_held[static_cast<std::size_t>(k)]) HinvG[static_cast<std::size_t>(k)] = 0.0;
      ldlt.solve(HinvG.data());
      for (int col = 0; col < M; ++col) {
        const double* bcol = B.data() + static_cast<std::size_t>(col) * N;
        double dot = 0.0;
        for (int k = 0; k < N; ++k) dot += bcol[k] * HinvG[static_cast<std::size_t>(k)];
        out.score[static_cast<std::size_t>(col)] += dot;
      }
    }

    std::vector<double> HinvB = B;
    for (int col = 0; col < M; ++col) ldlt.solve(HinvB.data() + static_cast<std::size_t>(col) * N);

    for (int r = 0; r < M; ++r) {
      const double* br = B.data() + static_cast<std::size_t>(r) * N;
      for (int k = 0; k <= r; ++k) {
        const double* hbk = HinvB.data() + static_cast<std::size_t>(k) * N;
        double adj = 0.0;
        for (int i = 0; i < N; ++i) adj += br[i] * hbk[i];
        const double val = out.covariance[static_cast<std::size_t>(r) * M + k] - adj;
        out.covariance[static_cast<std::size_t>(r) * M + k] = val;
        out.covariance[static_cast<std::size_t>(k) * M + r] = val;
      }
    }
  }

  // Per-place usability and quadratic statistic T_c.
  std::vector<double> L(static_cast<std::size_t>(p) * p);
  std::vector<double> tmp(static_cast<std::size_t>(p));
  for (int c = 0; c < C; ++c) {
    const int base = c * p;
    const double* jcc = out.covariance.data() + static_cast<std::size_t>(base) * M + base;
    if (!detail_break_point_scan::cholesky_factor(p, jcc, M, L.data(), raw_diag.data() + base, 1e-8)) {
      out.usable[static_cast<std::size_t>(c)] = 0;
      out.statistic[static_cast<std::size_t>(c)] = 0.0;
      ++out.left_out;
      continue;
    }
    out.usable[static_cast<std::size_t>(c)] = 1;
    detail_break_point_scan::solve_lower(p, L.data(), out.score.data() + base, tmp.data());
    double tc = 0.0;
    for (int k = 0; k < p; ++k) tc += tmp[static_cast<std::size_t>(k)] * tmp[static_cast<std::size_t>(k)];
    out.statistic[static_cast<std::size_t>(c)] = tc;
    if (out.best < 0 || tc > out.largest) {
      out.largest = tc;
      out.best = c;
    }
  }

  return out;
}

/**
 * \ingroup engine_break_point_scan
 * \brief One proposed place or pair of places from a break-point scan, with its quadratic fall.
 * \see best_break_point_places(), best_break_point_pairs(), \ref engine_break_point_scan
 */
struct break_point_proposal {
  std::vector<int> place;  ///< indices into break_point_scan::place, strictly increasing
  double fall = 0.0;       ///< predicted fall of the quadratic model of the objective
};

/**
 * \ingroup engine_break_point_scan
 * \brief Returns up to `number` local maxima of the single-place quadratic fall \f$T_c / 2\f$, by decreasing fall.
 *
 * A usable place is a local maximum when its fall is not below that of the nearest usable place on each side.
 * Ties keep the smaller place index.
 *
 * \param scan Result of scan_break_points().
 * \param number Maximum number of proposals to return (at least 1).
 * \return Local-maximum proposals ordered by decreasing fall.
 * \throws std::invalid_argument when `number < 1`.
 * \see best_break_point_pairs(), scan_break_points(), \ref engine_break_point_scan
 */
inline std::vector<break_point_proposal> best_break_point_places(const break_point_scan& scan, int number) {
  if (number < 1) throw std::invalid_argument("best_break_point_places: number must be at least 1");
  const int C = static_cast<int>(scan.place.size());
  std::vector<int> u;
  u.reserve(static_cast<std::size_t>(C));
  for (int c = 0; c < C; ++c)
    if (scan.usable[static_cast<std::size_t>(c)]) u.push_back(c);

  std::vector<break_point_proposal> out;
  for (std::size_t k = 0; k < u.size(); ++k) {
    const double f = 0.5 * scan.statistic[static_cast<std::size_t>(u[k])];
    if (k > 0 && f < 0.5 * scan.statistic[static_cast<std::size_t>(u[k - 1])]) continue;
    if (k + 1 < u.size() && f < 0.5 * scan.statistic[static_cast<std::size_t>(u[k + 1])]) continue;
    out.push_back({{u[k]}, f});
  }
  std::sort(out.begin(), out.end(), [](const break_point_proposal& a, const break_point_proposal& b) {
    if (a.fall != b.fall) return a.fall > b.fall;
    return a.place < b.place;
  });
  if (static_cast<int>(out.size()) > number) out.resize(static_cast<std::size_t>(number));
  return out;
}

/**
 * \ingroup engine_break_point_scan
 * \brief Returns up to `number` local maxima of the pair quadratic fall, by decreasing fall.
 *
 * Evaluates every pair \f$c < d\f$ of usable places with at least `least_values` distinct values of `z` in
 * \f$(p_c, p_d]\f$ (where \f$p_c\f$ and \f$p_d\f$ are `scan.place[c]` and `scan.place[d]`) whose \f$2p \times 2p\f$ covariance block passes Cholesky factorization
 * with pivots exceeding \f$10^{-8}\f$ times the block's diagonal entries. Keeps only pairs whose fall is not
 * below that of the admissible neighbouring pairs \f$(c - 1, d)\f$, \f$(c + 1, d)\f$, \f$(c, d - 1)\f$, and
 * \f$(c, d + 1)\f$. Ties keep the lexicographically first index pair.
 *
 * \param scan Result of scan_break_points().
 * \param z Values of the explanatory variable.
 * \param number Maximum number of proposals to return (at least 1).
 * \param least_values Minimum number of distinct values of `z` in \f$(p_c, p_d]\f$ (at least 1).
 * \return Local-maximum pair proposals ordered by decreasing fall.
 * \throws std::invalid_argument when `number < 1`, `least_values < 1`, or `z` is empty or contains a non-finite value.
 * \see best_break_point_places(), scan_break_points(), \ref engine_break_point_scan
 */
inline std::vector<break_point_proposal> best_break_point_pairs(const break_point_scan& scan,
                                                                const std::vector<double>& z, int number,
                                                                int least_values = 3) {
  if (number < 1) throw std::invalid_argument("best_break_point_pairs: number must be at least 1");
  if (least_values < 1) throw std::invalid_argument("best_break_point_pairs: least_values must be at least 1");
  if (z.empty()) throw std::invalid_argument("best_break_point_pairs: z must not be empty");
  for (double v : z)
    if (!std::isfinite(v)) throw std::invalid_argument("best_break_point_pairs: z contains a non-finite value");

  const int C = static_cast<int>(scan.place.size());
  const int p = scan.block;
  const int M = C * p;
  if (C < 2) return {};

  std::vector<double> v = z;
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());

  std::vector<int> count(static_cast<std::size_t>(C));
  for (int c = 0; c < C; ++c)
    count[static_cast<std::size_t>(c)] =
        static_cast<int>(std::upper_bound(v.begin(), v.end(), scan.place[static_cast<std::size_t>(c)]) - v.begin());

  const int p2 = 2 * p;
  std::vector<char> valid(static_cast<std::size_t>(C) * C, 0);
  std::vector<double> falls(static_cast<std::size_t>(C) * C, 0.0);
  std::vector<double> Jb(static_cast<std::size_t>(p2) * p2);
  std::vector<double> Lb(static_cast<std::size_t>(p2) * p2);
  std::vector<double> Ub(static_cast<std::size_t>(p2));
  std::vector<double> scale(static_cast<std::size_t>(p2));
  std::vector<double> tmp(static_cast<std::size_t>(p2));

  for (int i = 0; i < C; ++i) {
    if (!scan.usable[static_cast<std::size_t>(i)]) continue;
    for (int j = i + 1; j < C; ++j) {
      if (!scan.usable[static_cast<std::size_t>(j)]) continue;
      if (count[static_cast<std::size_t>(j)] - count[static_cast<std::size_t>(i)] < least_values) continue;

      const int idx[2] = {i * p, j * p};
      for (int a = 0; a < 2; ++a) {
        for (int r = 0; r < p; ++r) {
          Ub[static_cast<std::size_t>(a * p + r)] = scan.score[static_cast<std::size_t>(idx[a] + r)];
          for (int b = 0; b < 2; ++b) {
            for (int k = 0; k < p; ++k) {
              Jb[static_cast<std::size_t>(a * p + r) * p2 + (b * p + k)] =
                  scan.covariance[static_cast<std::size_t>(idx[a] + r) * M + (idx[b] + k)];
            }
          }
        }
      }
      for (int k = 0; k < p2; ++k) scale[static_cast<std::size_t>(k)] = Jb[static_cast<std::size_t>(k) * p2 + k];
      if (!detail_break_point_scan::cholesky_factor(p2, Jb.data(), p2, Lb.data(), scale.data(), 1e-8)) continue;
      detail_break_point_scan::solve_lower(p2, Lb.data(), Ub.data(), tmp.data());
      double s2 = 0.0;
      for (int k = 0; k < p2; ++k) s2 += tmp[static_cast<std::size_t>(k)] * tmp[static_cast<std::size_t>(k)];
      valid[static_cast<std::size_t>(i) * C + j] = 1;
      falls[static_cast<std::size_t>(i) * C + j] = 0.5 * s2;
    }
  }

  std::vector<break_point_proposal> out;
  for (int i = 0; i < C; ++i) {
    for (int j = i + 1; j < C; ++j) {
      if (!valid[static_cast<std::size_t>(i) * C + j]) continue;
      const double f = falls[static_cast<std::size_t>(i) * C + j];
      const int nbr[4][2] = {{i - 1, j}, {i + 1, j}, {i, j - 1}, {i, j + 1}};
      bool local_max = true;
      for (const auto& nb : nbr) {
        const int ni = nb[0], nj = nb[1];
        if (ni >= 0 && nj < C && ni < nj && valid[static_cast<std::size_t>(ni) * C + nj] &&
            f < falls[static_cast<std::size_t>(ni) * C + nj]) {
          local_max = false;
          break;
        }
      }
      if (local_max) out.push_back({{i, j}, f});
    }
  }

  std::sort(out.begin(), out.end(), [](const break_point_proposal& a, const break_point_proposal& b) {
    if (a.fall != b.fall) return a.fall > b.fall;
    return a.place < b.place;
  });
  if (static_cast<int>(out.size()) > number) out.resize(static_cast<std::size_t>(number));
  return out;
}

/**
 * \ingroup engine_break_point_scan
 * \brief Upper bound on the p-value of the largest score statistic from the curve length of the correlation path.
 *
 * With \f$t = \sqrt{\max_c T_c}\f$ and \f$L = \sum \arccos R_{c, c+1}\f$ summed over consecutive usable places,
 * returns \f$\min(1, 2\Phi(-t) + (L / \pi) \exp(-t^2 / 2))\f$. Returns `1.0` when no place is usable.
 *
 * \param scan Result of scan_break_points() with `block == 1` and `kind != break_point_kind::jump`.
 * \return Upper bound on the p-value, in \f$[0, 1]\f$.
 * \throws std::invalid_argument when `scan.block != 1` or `scan.kind == break_point_kind::jump`.
 * \see largest_score_normal_draws(), scan_break_points(), \ref engine_break_point_scan
 */
inline double largest_score_curve_bound(const break_point_scan& scan) {
  if (scan.block != 1 || scan.kind == break_point_kind::jump)
    throw std::invalid_argument("largest_score_curve_bound: requires block == 1 and kind other than jump");

  const int C = static_cast<int>(scan.place.size());
  std::vector<int> u;
  u.reserve(static_cast<std::size_t>(C));
  for (int c = 0; c < C; ++c)
    if (scan.usable[static_cast<std::size_t>(c)]) u.push_back(c);
  if (u.empty()) return 1.0;

  double L = 0.0;
  for (std::size_t k = 0; k + 1 < u.size(); ++k) {
    const int c = u[k], d = u[k + 1];
    const double jcc = scan.covariance[static_cast<std::size_t>(c) * C + c];
    const double jdd = scan.covariance[static_cast<std::size_t>(d) * C + d];
    const double jcd = scan.covariance[static_cast<std::size_t>(c) * C + d];
    const double r = std::clamp(jcd / std::sqrt(jcc * jdd), -1.0, 1.0);
    L += std::acos(r);
  }

  constexpr double pi = 3.141592653589793238462643383279502884;
  constexpr double inv_sqrt2 = 0.707106781186547524400844362104849039;
  const double t = std::sqrt(std::max(0.0, scan.largest));
  return std::min(1.0, std::erfc(t * inv_sqrt2) + (L / pi) * std::exp(-0.5 * t * t));
}

/**
 * \ingroup engine_break_point_scan
 * \brief Monte Carlo p-value of the largest score statistic from draws of \f$\mathcal{N}(0, J)\f$.
 *
 * Standardizes \f$J\f$ over the usable places into \f$R\f$ with identity diagonal blocks, factors \f$R = F F^\top\f$
 * by complete-pivoting Cholesky stopping once the largest remaining diagonal is at most \f$10^{-10}\f$, and runs
 * `draws` independent normal draws keyed by `(seed, draw)` in parallel on the host. Returns
 * \f$(1 + \#\{\max_c \|\zeta_c\|^2 \ge T_{\max}\}) / (1 + D)\f$, where \f$T_{\max}\f$ is `scan.largest` and \f$D\f$ is `draws`, or `1.0` when no place is usable.
 *
 * \param scan Result of scan_break_points().
 * \param draws Number of Monte Carlo draws (at least 1).
 * \param seed Seed for `distrib::counter_uniform_source`.
 * \return Estimated p-value in \f$(0, 1]\f$.
 * \throws std::invalid_argument when `draws < 1` or a usable place's covariance block is not positive definite.
 * \see largest_score_curve_bound(), scan_break_points(), \ref engine_break_point_scan
 */
inline double largest_score_normal_draws(const break_point_scan& scan, int draws = 10000, std::uint64_t seed = 1) {
  if (draws < 1) throw std::invalid_argument("largest_score_normal_draws: draws must be at least 1");

  const int C = static_cast<int>(scan.place.size());
  const int p = scan.block;
  const int M = C * p;
  std::vector<int> u;
  u.reserve(static_cast<std::size_t>(C));
  for (int c = 0; c < C; ++c)
    if (scan.usable[static_cast<std::size_t>(c)]) u.push_back(c);
  if (u.empty()) return 1.0;

  const int U = static_cast<int>(u.size());
  const int D = U * p;
  const std::size_t pp = static_cast<std::size_t>(p) * p;

  // Cholesky factors L_a of each usable diagonal block J_{u[a], u[a]}.
  std::vector<double> L(static_cast<std::size_t>(U) * pp);
  std::vector<double> scale(static_cast<std::size_t>(p));
  for (int a = 0; a < U; ++a) {
    const int base = u[static_cast<std::size_t>(a)] * p;
    const double* jaa = scan.covariance.data() + static_cast<std::size_t>(base) * M + base;
    for (int k = 0; k < p; ++k) scale[static_cast<std::size_t>(k)] = jaa[static_cast<std::size_t>(k) * M + k];
    if (!detail_break_point_scan::cholesky_factor(p, jaa, M, L.data() + static_cast<std::size_t>(a) * pp, scale.data(),
                                                  0.0))
      throw std::invalid_argument("largest_score_normal_draws: a usable place has a non-positive definite covariance block");
  }

  // Standardized correlation matrix R with blocks L_a^-1 J_{u[a], u[b]} L_b^-T.
  std::vector<double> R(static_cast<std::size_t>(D) * D, 0.0);
  std::vector<double> col_in(static_cast<std::size_t>(p)), col_out(static_cast<std::size_t>(p));
  std::vector<double> Y(pp), Z(pp);
  for (int a = 0; a < U; ++a) {
    for (int k = 0; k < p; ++k) R[static_cast<std::size_t>(a * p + k) * D + (a * p + k)] = 1.0;
    const double* La = L.data() + static_cast<std::size_t>(a) * pp;
    const int base_a = u[static_cast<std::size_t>(a)] * p;
    for (int b = 0; b < a; ++b) {
      const double* Lb = L.data() + static_cast<std::size_t>(b) * pp;
      const int base_b = u[static_cast<std::size_t>(b)] * p;
      // Y = L_a^-1 J_{u[a], u[b]}
      for (int k = 0; k < p; ++k) {
        for (int r = 0; r < p; ++r)
          col_in[static_cast<std::size_t>(r)] =
              scan.covariance[static_cast<std::size_t>(base_a + r) * M + (base_b + k)];
        detail_break_point_scan::solve_lower(p, La, col_in.data(), col_out.data());
        for (int r = 0; r < p; ++r) Y[static_cast<std::size_t>(r) * p + k] = col_out[static_cast<std::size_t>(r)];
      }
      // Z = Y L_b^-T  <=>  L_b Z[r, :]^T = Y[r, :]^T
      for (int r = 0; r < p; ++r)
        detail_break_point_scan::solve_lower(p, Lb, Y.data() + static_cast<std::size_t>(r) * p,
                                             Z.data() + static_cast<std::size_t>(r) * p);
      for (int r = 0; r < p; ++r) {
        for (int k = 0; k < p; ++k) {
          const double val = Z[static_cast<std::size_t>(r) * p + k];
          R[static_cast<std::size_t>(a * p + r) * D + (b * p + k)] = val;
          R[static_cast<std::size_t>(b * p + k) * D + (a * p + r)] = val;
        }
      }
    }
  }

  // Complete-pivoting Cholesky R = F F' stopping when the largest remaining diagonal is at most 1e-10.
  std::vector<int> perm(static_cast<std::size_t>(D));
  std::iota(perm.begin(), perm.end(), 0);
  std::vector<double> diag(static_cast<std::size_t>(D));
  for (int i = 0; i < D; ++i) diag[static_cast<std::size_t>(i)] = R[static_cast<std::size_t>(i) * D + i];

  std::vector<double> F_cols;
  int r = 0;
  for (int k = 0; k < D; ++k) {
    int best_pos = k;
    double piv = diag[static_cast<std::size_t>(perm[static_cast<std::size_t>(k)])];
    for (int m = k + 1; m < D; ++m) {
      const double dm = diag[static_cast<std::size_t>(perm[static_cast<std::size_t>(m)])];
      if (dm > piv) {
        piv = dm;
        best_pos = m;
      }
    }
    if (!(piv > 1e-10)) break;
    std::swap(perm[static_cast<std::size_t>(k)], perm[static_cast<std::size_t>(best_pos)]);
    const int pk = perm[static_cast<std::size_t>(k)];
    const double sq = std::sqrt(piv);

    F_cols.resize(static_cast<std::size_t>(k + 1) * D, 0.0);
    double* fcol = F_cols.data() + static_cast<std::size_t>(k) * D;
    fcol[pk] = sq;
    for (int m = k + 1; m < D; ++m) {
      const int pm = perm[static_cast<std::size_t>(m)];
      double s = R[static_cast<std::size_t>(pm) * D + pk];
      for (int t = 0; t < k; ++t)
        s -= F_cols[static_cast<std::size_t>(t) * D + pm] * F_cols[static_cast<std::size_t>(t) * D + pk];
      const double val = s / sq;
      fcol[pm] = val;
      diag[static_cast<std::size_t>(pm)] -= val * val;
    }
    r = k + 1;
  }

  // Pack F row-major (D x r) for contiguous inner products inside the draw loop.
  std::vector<double> F_row(static_cast<std::size_t>(D) * r);
  for (int i = 0; i < D; ++i)
    for (int t = 0; t < r; ++t)
      F_row[static_cast<std::size_t>(i) * r + t] = F_cols[static_cast<std::size_t>(t) * D + i];

  long long ge = 0;
  Kokkos::parallel_reduce(
      "laplace::engine::largest_score_normal_draws",
      Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, draws),
      [&](int i, long long& count) {
        distrib::counter_uniform_source src{seed, static_cast<std::uint64_t>(i)};
        std::vector<double> g(static_cast<std::size_t>(r));
        for (int t = 0; t < r; ++t) g[static_cast<std::size_t>(t)] = distrib::standard_normal_by_inversion(src);
        double mx = 0.0;
        for (int a = 0; a < U; ++a) {
          double s2 = 0.0;
          for (int j = 0; j < p; ++j) {
            const double* frow = F_row.data() + static_cast<std::size_t>(a * p + j) * r;
            double zval = 0.0;
            for (int t = 0; t < r; ++t) zval += frow[t] * g[static_cast<std::size_t>(t)];
            s2 += zval * zval;
          }
          if (s2 > mx) mx = s2;
        }
        if (mx >= scan.largest) ++count;
      },
      ge);

  return static_cast<double>(1 + ge) / static_cast<double>(1 + draws);
}

}  // namespace laplace::engine
