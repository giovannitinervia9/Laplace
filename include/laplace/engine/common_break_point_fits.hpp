#pragma once

// Fits with the place of one common break-point held, and the variances of linear sums of coordinates (laplace::engine).
//
// Each fit holds one break-point at a given place while searching the remaining coefficients and places again; the numbers
// that only the marginal criterion moves stay at their estimates. For every fit that succeeds, the inverse of the curvature
// with that place held and the other slope places free gives the variance w' P w of each requested linear sum w. Host only.

#include <laplace/engine/common_break_point_interval.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_common_break_points
 * \brief Result of one fit with a common break-point held at `place`.
 * \see fits_with_place_held()
 */
struct held_place_fit {
  double place = std::numeric_limits<double>::quiet_NaN();  ///< where the place is held
  bool ok = false;                                          ///< the fit succeeded
  double value = std::numeric_limits<double>::quiet_NaN();  ///< the smallest minus log-likelihood, penalties included
  std::vector<std::vector<double>> places;                  ///< `[term][k]` all the places of this fit
  std::vector<double> x;                                    ///< its coordinates
  std::vector<double> variance;  ///< of each sum asked, by the inverse of the curvature with the place held; NaN without a factor
};

/**
 * \ingroup engine_common_break_points
 * \brief Fits the model with one common break-point held at each value in `place`, and computes the variances of sums of coordinates.
 *
 * The places are visited from the one nearest to the estimate outwards, each fit starting from the state of its neighbour that
 * succeeded; the returned vector is in the order of `place`. After each fit that succeeds, `sums` is called with the fit
 * (its `places` and `x` filled) to obtain the weight maps of the sums whose variances \f$w^\top P w\f$ are computed from the
 * inverse curvature with the held place fixed and the other slope places free.
 *
 * \tparam List `distrib_list` of the distributions the model may name.
 * \param problem The problem given to find_common_break_points().
 * \param options The options given to it.
 * \param found What it returned.
 * \param term Index of the term.
 * \param change Index of the break-point in the term, in increasing order of the places.
 * \param place Places at which the break-point is held.
 * \param sums Callable returning the weight maps of the sums whose variances are needed at a fit.
 * \param iteration_budget Maximum number of inner optimizer iterations per fit.
 * \return One held_place_fit per entry of `place`, in the same order.
 * \throws std::invalid_argument when `term` or `change` does not exist, when `iteration_budget < 1`, when `place` contains a
 *         non-finite value, or when `found` does not belong to `problem`.
 * \see held_place_fit, common_break_point_interval_of(), \ref engine_common_break_points
 */
template <class List>
std::vector<held_place_fit> fits_with_place_held(
    const common_break_point_problem& problem, const common_break_point_options<List>& options,
    const common_break_points& found, int term, int change, const std::vector<double>& place,
    const std::function<std::vector<std::map<int, double>>(const held_place_fit&)>& sums, int iteration_budget = 50) {
  using namespace detail_common_break_points;
  if (term < 0 || term >= static_cast<int>(problem.terms.size()) || change < 0 ||
      change >= static_cast<int>(problem.terms[static_cast<std::size_t>(term)].change.size()))
    throw std::invalid_argument("fits_with_place_held: the break-point does not exist");
  if (iteration_budget < 1) throw std::invalid_argument("fits_with_place_held: iteration_budget must be at least 1");
  for (double b : place)
    if (!std::isfinite(b)) throw std::invalid_argument("fits_with_place_held: place contains a non-finite value");

  common_break_point_options<List> opt = options;
  opt.inner.max_iterations = iteration_budget;
  problem_meta meta = validate_and_analyze<List>(problem, opt);
  search_state start = state_of(problem, meta, found, "fits_with_place_held: ");

  std::vector<held_place_fit> out(place.size());
  for (std::size_t i = 0; i < place.size(); ++i) out[i].place = place[i];
  const double estimate = found.place[static_cast<std::size_t>(term)][static_cast<std::size_t>(change)];
  if (place.empty() || found.status == common_break_point_status::fit_failed ||
      found.status == common_break_point_status::stopped || !std::isfinite(estimate))
    return out;

  search_context<List> ctx(problem, opt, std::move(meta));
  const term_info& ti = ctx.meta.terms[static_cast<std::size_t>(term)];
  ctx.keep_known_fits_of(start);

  const int idx = ti.offset + change;
  const interval_statistic statistic = lrt_statistic{};
  place_profile<List> profile(ctx, statistic, idx);

  std::vector<std::size_t> order(place.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return place[a] < place[b]; });

  const auto evaluate = [&](std::size_t pos, search_state& last) {
    const std::size_t i = order[pos];
    const auto p = profile.at(place[i], last);
    if (!p.ok) return;
    last = p.state;
    held_place_fit& fit = out[i];
    fit.ok = true;
    fit.value = p.value;
    fit.places = unflatten(ctx.meta, p.state.place);
    fit.x = p.state.x;
    const std::vector<std::map<int, double>> ws = sums ? sums(fit) : std::vector<std::map<int, double>>{};
    fit.variance.assign(ws.size(), std::numeric_limits<double>::quiet_NaN());
    if (ws.empty()) return;
    std::vector<char> free = ctx.slope_places();
    free[static_cast<std::size_t>(idx)] = 0;
    (void)ctx.with_curvature(p.state, free, [&](factorized_inner_curvature<List>& c) {
      std::vector<double> w(static_cast<std::size_t>(ctx.meta.N), 0.0);
      for (std::size_t r = 0; r < ws.size(); ++r) {
        std::fill(w.begin(), w.end(), 0.0);
        for (const auto& [j, a] : ws[r])
          if (j >= 0 && j < ctx.meta.N) w[static_cast<std::size_t>(j)] += a;
        const std::vector<double> pw = c.inverse_curvature_times(w);
        double v = 0.0;
        for (const auto& [j, a] : ws[r])
          if (j >= 0 && j < ctx.meta.N) v += a * pw[static_cast<std::size_t>(j)];
        if (std::isfinite(v)) fit.variance[r] = std::max(v, 0.0);
      }
    });
  };

  const std::size_t from = static_cast<std::size_t>(
      std::lower_bound(order.begin(), order.end(), estimate, [&](std::size_t a, double val) { return place[a] < val; }) -
      order.begin());
  search_state last = start;
  for (std::size_t pos = from; pos < order.size() && !ctx.stopped; ++pos) evaluate(pos, last);
  last = start;
  for (std::size_t pos = from; pos-- > 0 && !ctx.stopped;) evaluate(pos, last);
  return out;
}

}  // namespace laplace::engine
