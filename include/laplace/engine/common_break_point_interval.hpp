#pragma once

// Confidence set of a break-point common to all the rows of a model (laplace::engine).
//
// For a place b of one break-point, M_p(b) is the smallest minus log-likelihood, penalties included, with that place at b
// and the other coefficients and places searched again; the numbers that only the marginal criterion moves stay at their
// estimates. The set holds the b that a statistic does not reject. It can have separate pieces, so the statistic is
// computed over the whole range of the places and every crossing of the limit is refined. For a change of slope M_p is
// continuous, with corners at the values of z; with a jump it is a step function with no derivative, so the likelihood
// ratio is the only statistic, compared with another law (likelihood_ratio_law). Host only.

#include <laplace/engine/common_break_points.hpp>
#include <laplace/engine/interval_request.hpp>
#include <laplace/math/incomplete_inverse.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_common_break_points
 * \brief The law of twice the increase of the minimized function at the true value of a quantity.
 */
enum class likelihood_ratio_law {
  chi_squared,  ///< chi-squared with one degree of freedom
  hansen        ///< that of the place of a small jump, \f$P(x) = (1 - e^{-x/2})^2\f$ (Hansen, 2000)
};

/**
 * \ingroup engine_common_break_points
 * \brief The quantile of a likelihood-ratio law: the values of a quantity with a smaller statistic are not rejected.
 *
 * \f$-2 \log(1 - \sqrt{\ell})\f$ for `hansen`, with \f$\ell\f$ the level: 7.352 at 0.95, where a chi-squared gives 3.841.
 * \param law Which law.
 * \param level The confidence level, between 0 and 1.
 * \throws std::invalid_argument when `level` is not between 0 and 1.
 */
inline double likelihood_ratio_limit(likelihood_ratio_law law, double level) {
  if (!(level > 0.0 && level < 1.0)) throw std::invalid_argument("likelihood_ratio_limit: level must be between 0 and 1");
  if (law == likelihood_ratio_law::hansen) return -2.0 * std::log1p(-std::sqrt(level));
  return 2.0 * math::gamma_p_inv(0.5, level);
}

/// \ingroup engine_common_break_points
/// \brief One piece of a confidence set: the places from `lower` to `upper`.
struct break_point_set_piece {
  double lower = std::numeric_limits<double>::quiet_NaN();  ///< lowest place
  double upper = std::numeric_limits<double>::quiet_NaN();  ///< highest place
  bool lower_found = true;  ///< false when the first place that the search admits is not rejected: `lower` is that place
  bool upper_found = true;  ///< false when the last place is not rejected: `upper` is the value of \f$z\f$ that the places stay below
};

/// \ingroup engine_common_break_points
/// \brief How common_break_point_interval_of() ended.
enum class common_break_point_interval_status {
  computed,     ///< the pieces are those of the statistic
  lower_place,  ///< computed, but a place has a smaller minus log-likelihood than the estimate, which is not the lowest
  fit_failed,   ///< the fits at some places failed: those places were left out
  no_estimate,  ///< the search of the places had failed or was stopped, or its last fit cannot be repeated: no piece
  no_variance,  ///< the Wald statistic has no positive variance at the estimate: no piece
  stopped       ///< a callback asked to stop: no piece
};

/**
 * \ingroup engine_common_break_points
 * \brief Confidence set of the place of a common break-point.
 * \see common_break_point_interval_of()
 */
struct common_break_point_interval {
  common_break_point_interval_status status = common_break_point_interval_status::computed;
  std::string message;                                           ///< empty when `computed`
  optimizers::optimizer_status failure = optimizers::optimizer_status::converged;  ///< with `fit_failed`, that of the last failed fit
  double estimate = std::numeric_limits<double>::quiet_NaN();    ///< the place given by the search
  std::vector<break_point_set_piece> piece;                      ///< the pieces, in increasing order
  likelihood_ratio_law law = likelihood_ratio_law::chi_squared;  ///< the law that the statistic is compared with
  bool law_is_known = true;  ///< false for `slope_and_jump`, whose law is not known: that of a jump is used in its place
  double limit = std::numeric_limits<double>::quiet_NaN();     ///< its quantile at the level of the request
  double variance = std::numeric_limits<double>::quiet_NaN();  ///< variance of the place at the estimate; NaN with a jump
  double lowest = std::numeric_limits<double>::quiet_NaN();    ///< the smallest minus log-likelihood met, penalties included
  double lowest_place = std::numeric_limits<double>::quiet_NaN();  ///< its place
  int places_tried = 0;     ///< places of the first pass over the range (0 for Wald)
  int places_possible = 0;  ///< places that it could choose from; more than tried: a narrow piece may have been missed
  long fits = 0;            ///< fits made
};

/**
 * \ingroup engine_common_break_points
 * \brief Checks that a request can be answered for a break-point of this kind.
 * \param request The request.
 * \param kind The kind of the break-point.
 * \throws std::invalid_argument for a level that is not between 0 and 1; for an iteration budget below 1; for a Wald, score
 *         or gradient statistic of a kind with a jump; and for a Wald statistic with a Student t reference or with the
 *         uncertainty of the criterion, which are not computed for a place.
 */
inline void check_common_break_point_interval_request(const interval_request& request, break_point_kind kind) {
  const std::string who = "common_break_point_interval_of: ";
  if (!(request.level > 0.0 && request.level < 1.0)) throw std::invalid_argument(who + "level must be between 0 and 1");
  if (request.iteration_budget < 1) throw std::invalid_argument(who + "iteration_budget must be at least 1");
  if (kind != break_point_kind::slope && !std::holds_alternative<lrt_statistic>(request.statistic))
    throw std::invalid_argument(who +
                                "the likelihood changes by steps with the place of a jump and has no derivative there: only "
                                "lrt_statistic can be used");
  if (const auto* w = std::get_if<wald_statistic>(&request.statistic)) {
    if (w->reference != wald_reference::chi_squared)
      throw std::invalid_argument(who + "the Wald statistic of a place has the chi-squared reference only");
    if (w->covariance == covariance_kind::with_criterion_uncertainty)
      throw std::invalid_argument(who + "the variance of a place holds the numbers of the criterion at their estimates");
  }
}

namespace detail_common_break_points {

// The fits with one place held, and the statistics there.
template <class List>
struct place_profile {
  // One place: the lowest F with it, and for a change of slope the slope and the variance on its right [0] and left [1].
  struct point {
    bool ok = false;
    double place = 0.0;
    bool on_value = false;
    double value = std::numeric_limits<double>::infinity();
    std::array<double, 2> slope{}, variance{};
    search_state state;
  };

  search_context<List>& ctx;
  const interval_statistic& statistic;
  int idx;            // the held place
  double base = 0.0;  // F at its lowest, and the place there
  double centre = 0.0;
  double limit = 0.0;
  bool with_derivatives;  // the statistic reads the slope
  int failed = 0;

  place_profile(search_context<List>& c, const interval_statistic& s, int i)
      : ctx(c), statistic(s), idx(i),
        with_derivatives(std::holds_alternative<score_statistic>(s) || std::holds_alternative<gradient_statistic>(s)) {}

  const term_info& term() const {
    return ctx.meta.terms[static_cast<std::size_t>(ctx.meta.flat_term[static_cast<std::size_t>(idx)])];
  }

  // the state `from` with the place at b, and the others of its term moved as little as the search admits
  search_state moved_to(double b, const search_state& from) const {
    search_state st = from;
    const term_info& ti = term();
    const std::size_t off = static_cast<std::size_t>(ti.offset);
    const int L = ctx.options.places.least_values, h = idx - ti.offset;
    const auto below = [&](double psi) {
      return static_cast<int>(std::upper_bound(ti.z_vals.begin(), ti.z_vals.end(), psi) - ti.z_vals.begin());
    };
    const auto middle_after = [&](int m) {  // the middle of the interval with m values before it
      return 0.5 * (ti.z_vals[static_cast<std::size_t>(m - 1)] + ti.z_vals[static_cast<std::size_t>(m)]);
    };
    st.place[static_cast<std::size_t>(idx)] = b;
    st.share.assign(st.share.size(), 0.0);
    int m = below(b);
    for (int k = h + 1; k < ti.K; ++k) {
      double& p = st.place[off + static_cast<std::size_t>(k)];
      if (below(p) < m + L) p = middle_after(m + L);
      m = below(p);
    }
    m = below(b);
    for (int k = h - 1; k >= 0; --k) {
      double& p = st.place[off + static_cast<std::size_t>(k)];
      if (below(p) > m - L) p = middle_after(m - L);
      m = below(p);
    }
    return st;
  }

  double variance_at(const search_state& st) {
    double v = std::numeric_limits<double>::infinity();
    const int gc = ctx.working_coordinate(idx);
    (void)ctx.with_curvature(st, ctx.slope_places(),
                             [&](factorized_inner_curvature<List>& fic) { v = fic.inverse_curvature_entry(gc, gc); });
    return v;
  }

  point at(double b, const search_state& from) {
    point p;
    p.place = b;
    p.on_value = is_on_z(term(), b);
    p.state = moved_to(b, from);
    ctx.known_fits.clear();  // no other fit is made with the place at b
    ctx.settled_from.clear();
    ctx.held_place = idx;
    p.state.objective = std::numeric_limits<double>::quiet_NaN();
    (void)ctx.search_f(p.state);
    if (!std::isfinite(p.state.objective) && !ctx.stopped) {
      // the coefficients at another place can be far from those here, with a place near an end above all: from the start of
      // the problem, but for the coordinates that no fit of F moves
      p.state = moved_to(b, from);
      p.state.x = ctx.problem.start;
      for (int c : ctx.problem.on_criterion)
        if (!ctx.meta.read_by_term_pred[static_cast<std::size_t>(c)]) p.state.x[static_cast<std::size_t>(c)] = from.x[static_cast<std::size_t>(c)];
      p.state.objective = std::numeric_limits<double>::quiet_NaN();
      (void)ctx.search_f(p.state);
    }
    ctx.held_place = -1;
    p.ok = std::isfinite(p.state.objective);
    if (p.ok) p.value = p.state.objective;
    if (p.ok && with_derivatives) {
      std::vector<double> g0, g1;
      p.ok = ctx.one_sided_f(p.state.place, p.state.x, g0, g1);
      for (int side = 0; p.ok && side < 2; ++side) {
        if (side == 1 && !p.on_value) {
          p.slope[1] = p.slope[0], p.variance[1] = p.variance[0];
          break;
        }
        p.slope[static_cast<std::size_t>(side)] = (side == 0 ? g0 : g1)[static_cast<std::size_t>(idx)];
        search_state st = p.state;
        st.share[static_cast<std::size_t>(idx)] = side;
        p.variance[static_cast<std::size_t>(side)] = std::holds_alternative<score_statistic>(statistic) ? variance_at(st) : 1.0;
      }
    }
    if (!p.ok) ++failed;
    return p;
  }

  bool accepted(const point& p, int side) const {
    const auto s = static_cast<std::size_t>(side);
    return interval_statistic_value(statistic, p.place - centre, {base, 0.0, 0.0}, {p.value, p.slope[s], p.variance[s]})
               .value <= limit;
  }

  // a corner of the profile that is a minimum has 0 among its slopes
  bool accepted_between_sides(const point& p) const {
    return with_derivatives && p.on_value && p.slope[1] <= 0.0 && p.slope[0] >= 0.0;
  }
};

// The set of the accepted entries of a sequence of places in increasing order: `cross(i)` gives the limit between entries i
// and i + 1, of which one is accepted.
template <class Cross>
std::vector<break_point_set_piece> pieces_of(const std::vector<char>& in, double first, double last, Cross&& cross) {
  std::vector<break_point_set_piece> out;
  for (std::size_t i = 0; i < in.size(); ++i) {
    if (!in[i]) continue;
    if (i == 0 || !in[i - 1]) {
      out.emplace_back();
      out.back().lower_found = i > 0;
      out.back().lower = i > 0 ? cross(i - 1) : first;
    }
    if (i + 1 == in.size() || !in[i + 1]) {
      out.back().upper_found = i + 1 < in.size();
      out.back().upper = i + 1 < in.size() ? cross(i) : last;
    }
  }
  return out;
}

}  // namespace detail_common_break_points

/**
 * \ingroup engine_common_break_points
 * \brief The places of a common break-point that a statistic does not reject at a level.
 *
 * With \f$M_p(b)\f$ the smallest minus log-likelihood (penalties included) with the place at \f$b\f$, the coefficients
 * and the other places being searched again, the statistics are those of interval_statistic_value(). They are computed at
 * up to `options.places.limit` places over the whole range that the search admits, and every crossing of the limit is
 * refined; the Wald interval is the estimate and its standard error. The numbers that only the marginal criterion moves
 * stay at their estimates.
 *
 * The variance of the Wald and score statistics is the entry of the place in the inverse of the curvature of the minimized
 * function with the working column of the place, \f$-\delta\,\mathbf{1}(z > b)\f$, among the columns. The second derivative
 * of the predictor in the place and the change is left out; at the estimate its sum over the rows is zero.
 *
 * For a change of slope the limit is the quantile of a chi-squared law with one degree of freedom, and a corner of the
 * profile has the two statistics of its two sides. For the kinds with a jump \f$M_p\f$ is constant between two
 * neighbouring values of the explanatory variable, only the likelihood ratio exists, its limit is that of
 * `likelihood_ratio_law::hansen`, and the ends of the pieces are values of the explanatory variable. A
 * `slope_and_jump` is evaluated at the middle of every interval, as in the search.
 *
 * \tparam List `distrib_list` of the distributions the model may name.
 * \param problem The problem given to find_common_break_points().
 * \param options The options given to it. The callback is called after every fit.
 * \param found What it returned.
 * \param term Index of the term.
 * \param change Index of the break-point in the term, in increasing order of the places. The order is kept: with the place
 *        at \f$b\f$ the earlier ones are searched below it and the later ones above.
 * \param request The statistic, the level and the largest number of steps of one fit.
 * \return The pieces, with the law and the limit used.
 * \throws std::invalid_argument when `term` or `change` does not exist, when `found` does not belong to `problem`, and as
 *         check_common_break_point_interval_request().
 * \see find_common_break_points(), interval_request, \ref engine_common_break_points
 */
template <class List>
common_break_point_interval common_break_point_interval_of(const common_break_point_problem& problem,
                                                           const common_break_point_options<List>& options,
                                                           const common_break_points& found, int term, int change,
                                                           const interval_request& request = {lrt_statistic{}}) {
  using namespace detail_common_break_points;
  using status = common_break_point_interval_status;
  if (term < 0 || term >= static_cast<int>(problem.terms.size()) || change < 0 ||
      change >= static_cast<int>(problem.terms[static_cast<std::size_t>(term)].change.size()))
    throw std::invalid_argument("common_break_point_interval_of: the break-point does not exist");
  const break_point_kind kind = problem.terms[static_cast<std::size_t>(term)].kind;
  check_common_break_point_interval_request(request, kind);

  common_break_point_options<List> opt = options;
  opt.inner.max_iterations = request.iteration_budget;
  problem_meta meta = validate_and_analyze<List>(problem, opt);
  bool belongs = found.place.size() == problem.terms.size() && found.x.size() == static_cast<std::size_t>(meta.N) &&
                 found.hyperparameter.size() == problem.hyperparameters.size();
  for (std::size_t t = 0; belongs && t < problem.terms.size(); ++t)
    belongs = found.place[t].size() == problem.terms[t].change.size() && found.share[t].size() == found.place[t].size();
  if (!belongs) throw std::invalid_argument("common_break_point_interval_of: the places found are not those of this problem");

  common_break_point_interval out;
  const bool with_jump = kind != break_point_kind::slope;
  out.law = with_jump ? likelihood_ratio_law::hansen : likelihood_ratio_law::chi_squared;
  out.law_is_known = kind != break_point_kind::slope_and_jump;
  out.limit = likelihood_ratio_limit(out.law, request.level);
  out.estimate = found.place[static_cast<std::size_t>(term)][static_cast<std::size_t>(change)];
  const auto no_piece = [&](status s, const char* why) {
    out.status = s;
    out.message = why;
    out.piece.clear();
    return out;
  };
  if (found.status == common_break_point_status::fit_failed || found.status == common_break_point_status::stopped ||
      !std::isfinite(out.estimate))
    return no_piece(status::no_estimate, "the search of the places did not end with a fit.");

  search_context<List> ctx(problem, opt, std::move(meta));
  const term_info& ti = ctx.meta.terms[static_cast<std::size_t>(term)];
  search_state start;
  for (std::size_t t = 0; t < found.place.size(); ++t) {
    start.place.insert(start.place.end(), found.place[t].begin(), found.place[t].end());
    start.share.insert(start.share.end(), found.share[t].begin(), found.share[t].end());
  }
  start.x = found.x;
  start.hyperparameter = found.hyperparameter;
  ctx.keep_known_fits_of(start);

  using profile_type = place_profile<List>;
  profile_type profile(ctx, request.statistic, ti.offset + change);
  profile.limit = out.limit;
  if (!with_jump) {
    const double v = profile.variance_at(start);
    if (v > 0.0 && std::isfinite(v)) out.variance = v;
  }
  if (std::holds_alternative<wald_statistic>(request.statistic)) {
    if (!std::isfinite(out.variance)) return no_piece(status::no_variance, "the place has no positive variance at the estimate.");
    const double half = std::sqrt(out.limit * out.variance);
    out.piece = {{out.estimate - half, out.estimate + half}};
    return out;
  }

  // The lowest F of the model, with this place free too: on the marginal criterion it can be beside the estimate.
  typename search_context<List>::f_evaluator free_places(ctx);
  search_state low = start;
  const auto settle_from = [&](const search_state& from) {
    low = from;
    double value = std::numeric_limits<double>::quiet_NaN();
    if (!free_places.held_fit(low.place, low, value)) return false;
    if (problem.marginal || &from != &start) (void)ctx.settle(low, value, free_places);
    profile.base = low.objective;
    profile.centre = low.place[static_cast<std::size_t>(profile.idx)];
    return true;
  };
  if (!settle_from(start))
    return ctx.stopped ? no_piece(status::stopped, "a callback asked to stop.")
                       : no_piece(status::no_estimate, "the fit at the places of the search failed.");

  // The places: those that leave `least_values` values for every other break-point of the term.
  const int L = opt.places.least_values, V = static_cast<int>(ti.z_vals.size());
  break_point_place_options po = opt.places;
  po.lower = ti.z_vals[static_cast<std::size_t>((change + 1) * L - 1)];
  const double upper_end = ti.z_vals[static_cast<std::size_t>(V - (ti.K - change) * L)];  // the places are below it
  po.upper = std::nextafter(upper_end, -std::numeric_limits<double>::infinity());
  const auto& z = problem.terms[static_cast<std::size_t>(term)].z;
  const break_point_places tried = places_between_values(z, with_jump ? break_point_kind::jump : kind, {}, po);
  out.places_tried = static_cast<int>(tried.place.size());
  out.places_possible = tried.possible;

  std::vector<double> grid = tried.place;
  const double width = opt.place_tolerance * ti.range;
  if (!with_jump && !grid.empty() && grid.back() < upper_end - width) grid.push_back(upper_end - width);
  const auto here = std::lower_bound(grid.begin(), grid.end(), profile.centre);
  if (!with_jump && (here == grid.end() || *here != profile.centre)) grid.insert(here, profile.centre);

  // From the estimate outwards, each fit starting at the one before.
  std::vector<typename profile_type::point> points(grid.size());
  const std::size_t from = static_cast<std::size_t>(std::lower_bound(grid.begin(), grid.end(), profile.centre) - grid.begin());
  search_state last = low;
  for (std::size_t i = from; i < grid.size() && !ctx.stopped; ++i) {
    points[i] = profile.at(grid[i], last);
    if (points[i].ok) last = points[i].state;
  }
  last = low;
  for (std::size_t i = from; i-- > 0 && !ctx.stopped;) {
    points[i] = profile.at(grid[i], last);
    if (points[i].ok) last = points[i].state;
  }
  if (ctx.stopped) return no_piece(status::stopped, "a callback asked to stop.");
  std::erase_if(points, [](const auto& p) { return !p.ok; });
  if (points.empty()) {
    out.failure = ctx.failure;
    return no_piece(status::fit_failed, "every fit with the place held failed.");
  }

  const double fall = 1e-6 + 1e-10 * std::abs(profile.base);  // the rule of the search for a lower place
  const auto lowest = std::min_element(points.begin(), points.end(), [](const auto& a, const auto& b) { return a.value < b.value; });
  const double lowest_value = lowest->value;
  if (lowest_value < profile.base - fall && settle_from(search_state(lowest->state))) {
    out.status = status::lower_place;
    out.message = "a place has a smaller minus log-likelihood than the estimate: the search did not end at the lowest one.";
    if (!with_jump) {
      auto p = profile.at(profile.centre, low);
      const auto spot = std::lower_bound(points.begin(), points.end(), p.place, [](const auto& q, double b) { return q.place < b; });
      if (p.ok && (spot == points.end() || spot->place != p.place)) points.insert(spot, std::move(p));
    }
  }
  profile.base = std::min(profile.base, lowest_value);

  if (with_jump) {
    // every interval between two neighbouring values, by the number m of its left end in `every`
    break_point_place_options all = po;
    all.limit = std::max(2, tried.possible);
    const std::vector<double> every = places_between_values(z, break_point_kind::jump, {}, all).place;
    const auto number_of = [&](double b) {
      return static_cast<std::ptrdiff_t>(std::lower_bound(every.begin(), every.end(), b) - every.begin());
    };
    const auto left_end = [&](std::ptrdiff_t m) {
      return *(std::upper_bound(ti.z_vals.begin(), ti.z_vals.end(), every[static_cast<std::size_t>(m)]) - 1);
    };
    std::vector<char> in;
    for (const auto& p : points) in.push_back(profile.accepted(p, 0));
    const auto cross = [&](std::size_t i) {
      std::ptrdiff_t a = number_of(points[i].place), b = number_of(points[i + 1].place);
      search_state st = points[i].state;
      while (b - a > 1) {
        const std::ptrdiff_t m = a + (b - a) / 2;
        const auto p = profile.at(every[static_cast<std::size_t>(m)], st);
        if (p.ok) st = p.state;
        ((p.ok && profile.accepted(p, 0)) == (in[i] != 0) ? a : b) = m;
      }
      return left_end(b);
    };
    out.piece = pieces_of(in, left_end(number_of(points.front().place)), upper_end, cross);
  } else {
    // a place gives one entry, or at a value of z three: its left, the corner, its right; the left of the first is outside the range
    std::vector<char> in;
    std::vector<std::size_t> of;
    const auto add = [&](std::size_t i, bool yes) { in.push_back(yes), of.push_back(i); };
    for (std::size_t i = 0; i < points.size(); ++i) {
      const auto& p = points[i];
      const bool corner = p.place == profile.centre || profile.accepted_between_sides(p);
      if (p.on_value && i > 0) add(i, profile.accepted(p, 1));
      if (p.on_value || corner) add(i, corner || profile.accepted(p, 0));
      if (p.on_value || !corner) add(i, profile.accepted(p, 0));
    }
    const auto cross = [&](std::size_t e) {
      const auto& left = points[of[e]];
      double a = left.place, b = points[of[e + 1]].place;
      search_state st = left.state;
      // ponytail: bisection, about 17 fits a crossing; a root finder of higher order if the time of an interval matters
      while (b - a > width) {
        const double m = 0.5 * (a + b);
        const auto p = profile.at(m, st);
        if (p.ok) st = p.state;
        ((p.ok && profile.accepted(p, 0)) == (in[e] != 0) ? a : b) = m;
      }
      return in[e] ? a : b;
    };
    out.piece = pieces_of(in, points.front().place, upper_end, cross);
  }
  if (ctx.stopped) return no_piece(status::stopped, "a callback asked to stop.");
  if (profile.failed > 0) {
    out.status = status::fit_failed;
    out.failure = ctx.failure;
    out.message = std::to_string(profile.failed) + " fits with the place held failed: those places were left out.";
  }
  out.lowest = profile.base;
  out.lowest_place = profile.centre;
  out.fits = ctx.fits;
  return out;
}

}  // namespace laplace::engine
