#pragma once

// Maximum likelihood for a model whose subjects have random break-points: rounds of a search with the points of
// break_point_subjects.hpp held fixed, several starts, and a check with other points (laplace::engine). Host only.

#include <laplace/engine/break_point_subjects.hpp>
#include <laplace/engine/interval_request.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/engine/weighted_points.hpp>
#include <laplace/optimizers/bfgs.hpp>
#include <laplace/optimizers/objective.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_break_point_subjects
 * \brief What fit_break_points() is doing.
 */
enum class break_point_stage : int {
  starts,     ///< the search with few points from every start
  finish,     ///< the searches from the best starts, with more points
  check,      ///< the search with other points
  limits,     ///< the hyperparameters whose likelihood may level off
  intervals   ///< the held fits of the intervals
};

/**
 * \ingroup engine_break_point_subjects
 * \brief State of a fit, for `break_point_fit_options::progress`.
 */
struct break_point_progress {
  break_point_stage stage = break_point_stage::starts;  ///< what the fit is doing
  int rounds = 0;               ///< choices of the points so far, the present one included; in the intervals, those for the present side
  int n_points = 0;             ///< points of each subject; normals of a history for merged_histories
  double log_likelihood = 0.0;  ///< at the last accepted point
};

/**
 * \ingroup engine_break_point_subjects
 * \brief An entry of the outer vector that a fit leaves at a given value.
 */
struct break_point_held {
  int entry = 0;       ///< entry of the outer vector, a hyperparameter or a shared coefficient
  double value = 0.0;  ///< its value
};

/**
 * \ingroup engine_break_point_subjects
 * \brief Settings of fit_break_points().
 */
struct break_point_fit_options {
  int search_points = 256;         ///< points of each subject in the search from every start
  int first_points = 1024;         ///< points in the search from the best starts
  int last_points = 4096;          ///< points at the end, doubled up to `max_points` while the check fails
  int max_points = 16384;          ///< largest number of points
  int n_finished = 3;              ///< starts that go on after the first search
  int max_rounds = 30;             ///< choices of the points in one search
  double keep_share = 0.25;        ///< a trial is refused where a subject keeps less than this part of its effective share
  double tolerance = 0.1;          ///< largest accepted numerical error of an estimate, in standard errors
  double min_effective_points = 100.0;  ///< a subject with fewer effective points is reported as doubtful
  bool level_intervals = true;          ///< whether the result has the interval of the average level of every position; without them the message says so
  interval_request interval{lrt_statistic{}, 0.95, 30};  ///< statistic, level and, in `iteration_budget`, the choices of the points in one held search
  std::vector<break_point_held> held;   ///< entries left at a value, in every start, in the fit and in its intervals
  /// Called after every accepted step of the optimizer and after every choice of the points, and between them while the
  /// limits are looked for, in the thread that called the fit; when it returns `optimizer_request::stop` the fit ends at
  /// the last accepted point, with `break_point_fit_result::stopped`, and it is not called again; one that returns
  /// nothing always proceeds; empty: none.
  optimizers::request_callback<break_point_progress> progress;
};

/**
 * \ingroup engine_break_point_subjects
 * \brief How the search of one end of a break_point_interval ended.
 */
enum class break_point_limit_state : int {
  not_computed,      ///< the search was stopped
  found,             ///< `value` is the limit
  open,              ///< the log-likelihood never falls far enough before the end of the range
  searches_ran_out,  ///< all the searches allowed were made before one settled at the limit
  failed             ///< a search ended where the likelihood is not finite, or had no first step
};

/**
 * \ingroup engine_break_point_subjects
 * \brief One end of a break_point_interval.
 */
struct break_point_limit {
  double value = std::numeric_limits<double>::quiet_NaN();  ///< the limit; infinite where the side is open, NaN where no limit was found
  break_point_limit_state state = break_point_limit_state::not_computed;  ///< how the search ended
  bool two_starts = false;     ///< whether a second start, with widely spread positions, was compared
  double loss = 0.0;           ///< loss of log-likelihood at the last held fit
  double likelihood_ratio = std::numeric_limits<double>::quiet_NaN();  ///< twice the loss of log-likelihood at the limit, or at the end of the range where the side is open; NaN for a Wald limit, which needs no held fit
  bool from_inflection = false;  ///< a score limit beyond which the profile was seen not convex with a likelihood ratio still below the quantile; false means not seen
  int searches = 0;            ///< held fits
  int rounds = 0;              ///< choices of the points in them
};

/**
 * \ingroup engine_break_point_subjects
 * \brief Profile interval of a linear combination of the outer vector: the values at which the log-likelihood, with
 *        everything else estimated again, is within half the quantile of a chi-squared law with one degree of freedom of
 *        its maximum: 1.92 at the confidence level 0.95.
 */
struct break_point_interval {
  int term = -1;                     ///< break_point_term of the position, or \f$-1\f$
  int break_point = 0;               ///< break-point of the term
  std::vector<double> weights;       ///< the combination: one weight for each entry of the outer vector
  interval_request request;          ///< that of the options
  double estimate = 0.0;             ///< its estimate
  double standard_error = std::numeric_limits<double>::quiet_NaN();  ///< from the second derivatives at the estimates
  break_point_limit lower, upper;    ///< the two ends
  std::string message;               ///< what the interval is about and what is open or missing, in words
  bool stopped = false;              ///< whether `progress` asked to stop before both ends were done
  std::vector<double> higher;        ///< outer vector of a held fit above the maximum; empty when there is none
};

/**
 * \ingroup engine_break_point_subjects
 * \brief Result of fit_break_points().
 */
struct break_point_fit_result {
  bool converged = false;                  ///< whether the search settled, the check with other points held and the data determine every entry
  bool settled = false;                    ///< whether the last searches settled; not enough to have converged
  bool stopped = false;                    ///< whether `progress` asked to stop. Before the end of the search the fit has not converged and `estimate` is the best so far; during the intervals `levels` has those that were done
  int sent_on = 0;                         ///< fits that went on from a higher maximum found by an interval: 0 or 1
  int not_finite = -1;                     ///< first subject whose log-density is not finite, at the first start or at `estimate`; \f$-1\f$: none
  std::string message;                     ///< what was checked, and what is wrong or doubtful, in words
  std::vector<double> estimate;            ///< outer vector (break_point_subjects)
  std::vector<double> standard_error;      ///< one for each entry, NaN where the likelihood has no curvature
  double log_likelihood = -std::numeric_limits<double>::infinity();  ///< at `estimate`
  double log_likelihood_error = 0.0;       ///< its numerical standard error, from the effective shares
  double numerical_error = 0.0;            ///< largest difference of an estimate between two sets of points, in standard errors; 0 where the second set accepts the estimates without a step, infinite without standard errors
  int n_points = 0;                        ///< points of each subject at the end; normals of a history for merged_histories
  int rounds = 0;                          ///< choices of the points in all the searches
  std::vector<double> maxima;              ///< log-likelihood reached from each start by the first search, NaN where it failed
  std::vector<int> at_limit;               ///< entries whose likelihood levels off on one side, for example the logarithm of a variance that goes to zero
  std::vector<int> undetermined;           ///< entries in which the likelihood has no curvature
  std::vector<int> held;                   ///< entries left at a value by the settings; without a standard error, and in neither of the two lists above
  std::vector<int> doubtful;               ///< subjects with too few effective points
  std::vector<break_point_subject_report> subjects;  ///< one for each subject, at `estimate`
  /// \f$M\f$, by rows, with \f$MM^\top\f$ the covariance matrix of `estimate`, from the second derivatives that gave
  /// `standard_error`: zero in the rows of `at_limit`.
  std::vector<double> covariance_root;
  std::vector<break_point_interval> levels;  ///< average level of every position over the subjects; empty when the fit did not converge or `level_intervals` leaves them out
};

/**
 * \ingroup engine_break_point_subjects
 * \brief Starts for fit_break_points(): copies of one outer vector with the levels of the positions moved over the
 *        range of their explanatory variable.
 *
 * The level of a position is the coefficient of its entry of `constants` without values. The levels of a term take
 * every increasing choice of `n_places` places that divide the range evenly; those of several terms are combined.
 *
 * \param terms The break-points of the model.
 * \param n_hyperparameters Number of free hyperparameters, the first entries of an outer vector.
 * \param start Outer vector that gives all the other entries.
 * \param n_places Number of places.
 * \param max_starts Largest number of starts; above it the function throws `std::invalid_argument`.
 */
inline std::vector<std::vector<double>> break_point_starts(const std::vector<break_point_term>& terms, int n_hyperparameters,
                                                           const std::vector<double>& start, int n_places = 5,
                                                           int max_starts = 100) {
  std::vector<std::vector<double>> out{start};
  for (const auto& t : terms) {
    const int block = break_point_effect_count(t.kind) + 1;
    std::vector<std::size_t> level;
    for (int k = 0; k < t.n_break_points; ++k)
      for (const auto& c : t.constants)
        if (c.effect == (k + 1) * block - 1 && c.value.empty())
          level.push_back(static_cast<std::size_t>(n_hyperparameters + c.coefficient));
    const int K = static_cast<int>(level.size());
    if (K != t.n_break_points || t.z.empty()) continue;  // a position without a level of its own keeps its start
    if (K > n_places) throw std::invalid_argument("break_point_starts: fewer places than break-points in a term");
    const auto [lo, hi] = std::minmax_element(t.z.begin(), t.z.end());
    std::vector<int> at;
    for (int k = 0; k < K; ++k) at.push_back(k);
    std::vector<std::vector<double>> next;
    for (;;) {
      for (auto u : out) {
        for (int k = 0; k < K; ++k)
          u[level[static_cast<std::size_t>(k)]] = *lo + (*hi - *lo) * (at[static_cast<std::size_t>(k)] + 1.0) / (n_places + 1.0);
        next.push_back(std::move(u));
      }
      if (static_cast<int>(next.size()) > max_starts) throw std::invalid_argument("break_point_starts: more than max_starts starts");
      int k = K - 1;
      while (k >= 0 && at[static_cast<std::size_t>(k)] == n_places - K + k) --k;
      if (k < 0) break;
      ++at[static_cast<std::size_t>(k)];
      for (int j = k + 1; j < K; ++j) at[static_cast<std::size_t>(j)] = at[static_cast<std::size_t>(j - 1)] + 1;
    }
    out = std::move(next);
  }
  return out;
}

namespace detail_break_point_fit {

// Standard error of the log-likelihood that comes from the points, 0 for merged histories.
template <class List>
double numerical_error(const break_point_subjects<List>& c) {
  if (c.route() == break_point_route::merged_histories) return 0.0;
  double v = 0.0;
  for (const auto& r : c.reports()) v += (1.0 / r.effective_share - 1.0) / c.n_points();
  return std::sqrt(v);
}

// The objective inside one round, in the coordinates w of u = u0 + M w: not finite where a subject has lost too
// much of the effective share of its points.
template <class List>
struct round_objective {
  break_point_subjects<List>& c;
  double keep_share;
  const std::vector<double>& u0;
  const std::vector<double>& M;
  optimizers::optimizer_vector u, g;

  void move(const optimizers::optimizer_point& w) const {
    const std::size_t A = u0.size();
    for (std::size_t a = 0; a < A; ++a) {
      double t = u0[a];
      for (std::size_t b = 0; b < A; ++b) t += M[a * A + b] * w(b);
      u(a) = t;
    }
  }
  double kept(double v) const {
    for (const auto& r : c.reports())
      if (r.effective_share < keep_share * r.placed_share) return std::numeric_limits<double>::infinity();
    return v;
  }
  double value(const optimizers::optimizer_point& w) {
    move(w);
    return kept(c.value(u));
  }
  double value_gradient(const optimizers::optimizer_point& w, const optimizers::optimizer_vector& out) {
    move(w);
    const double v = kept(c.value_gradient(u, g));
    const std::size_t A = u0.size();
    for (std::size_t b = 0; b < A; ++b) {
      double t = 0.0;
      for (std::size_t a = 0; a < A; ++a) t += M[a * A + b] * g(a);
      out(b) = t;
    }
    return v;
  }
};

template <class List>
class search {
 public:
  using vec = std::vector<double>;
  struct state {
    vec u;
    double value = std::numeric_limits<double>::infinity();
    bool settled = false;
  };

  search(break_point_subjects<List>& c, const break_point_fit_options& o) : c_(c), o_(o) { forget(); }
  int rounds() const { return rounds_; }
  bool stopped() const { return stopped_; }
  void stage(break_point_stage s) { stage_ = s; }
  // Tells the caller of the fit where it is; once it asks to stop, no search goes on and it is not called again.
  optimizers::optimizer_request tell(double value) {
    const int n = c_.route() == break_point_route::merged_histories ? c_.n_normals() : c_.n_points();
    if (o_.progress && !stopped_) stopped_ = o_.progress({stage_, rounds_, n, -value}) == optimizers::optimizer_request::stop;
    return stopped_ ? optimizers::optimizer_request::stop : optimizers::optimizer_request::proceed;
  }
  const vec& standard_errors() const { return se_; }
  bool measured() const { return measured_; }

  static optimizers::optimizer_vector view(const vec& u) {
    optimizers::optimizer_vector v("u", u.size());
    std::copy(u.begin(), u.end(), v.data());
    return v;
  }

  // Rounds from u until a new choice of the points moves no estimate by more than half the tolerance, or gains
  // less than `gain` in the log-likelihood twice in a row.
  state run(vec u, std::uint64_t seed, double gain, int max_rounds) {
    state s;
    s.u = std::move(u);
    const std::size_t A = s.u.size();
    int still = 0;
    for (int r = 0; r < max_rounds && !stopped_; ++r) {
      ++rounds_;
      const auto x = view(s.u);
      c_.place_points(x, r > 0, seed);
      const double before = c_.value(x);
      if (!std::isfinite(before)) return s;
      const vec old = s.u;
      round_objective<List> f{c_, o_.keep_share, old, M_, optimizers::optimizer_vector("u", A), optimizers::optimizer_vector("g", A)};
      optimizers::bfgs_optimizer<> bfgs;
      bfgs.stop_rule.tolerance = 1e-4;  // of the log-likelihood: about a hundredth of a standard error
      if (o_.progress) bfgs.trace = [this](const optimizers::optimizer_trace_point& p) { return tell(p.value); };
      const auto report = bfgs.run(f, view(vec(A, 0.0)));
      f.move(report.point);
      s.u.assign(f.u.data(), f.u.data() + A);
      s.value = report.value;
      (void)tell(s.value);
      still = before - s.value < std::max(gain, noise_ * numerical_error(c_)) ? still + 1 : 0;
      const bool ended = optimizers::optimizer_succeeded(report.status);
      if (still >= 2 || (measured_ && ended && moved(old, s.u, se_) < 0.5 * o_.tolerance)) {
        s.settled = ended;  // a search whose trials were refused gains nothing either, and has found no maximum
        return s;
      }
    }
    return s;
  }

  // Largest difference of two outer vectors in standard errors, over the entries that have one; infinite without any.
  static double moved(const vec& a, const vec& b, const vec& se) {
    double m = -1.0;
    for (std::size_t i = 0; i < a.size(); ++i)
      if (std::isfinite(se[i])) m = std::max(m, std::abs(a[i] - b[i]) / se[i]);
    return m < 0.0 ? std::numeric_limits<double>::infinity() : m;
  }

  // Hyperparameters whose likelihood levels off in one direction, as for the logarithm of a standard deviation that
  // goes to zero: each goes back to the last unit step where the likelihood is within a small loss of the one at u,
  // and stays there, at u itself when no step back is that good. Beyond it the likelihood keeps no curvature in that
  // entry and may have kinks in the others, and the points of an effect that hardly varies refuse the moves of its
  // constant part and give it a second derivative that is mostly their noise. Flat means flat over the next two
  // steps. Returns the loss: 0.01, or twice the numerical error of the log-likelihood. An entry held already, perhaps
  // with fewer points and a larger loss, goes on while one of the next two steps gains more than the loss; `changed`
  // tells whether any entry was held or moved.
  double hold_limits(vec& u, std::uint64_t seed, bool& changed) {
    changed = false;
    const auto value = [&](const vec& x) {
      if (stopped_) return std::numeric_limits<double>::infinity();
      c_.place_points(view(x), true, seed);
      const double v = c_.value(view(x));
      (void)tell(v);
      return std::isfinite(v) ? v : std::numeric_limits<double>::infinity();
    };
    double here = value(u);
    const double loss = std::max(0.01, 2.0 * numerical_error(c_));
    for (std::size_t a = 0; a < static_cast<std::size_t>(c_.n_hyperparameters()); ++a) {
      if (fixed_[a]) continue;
      for (int k = 0; held_[a] != 0.0 && k < 15; ++k) {
        vec one = u, two = u;
        one[a] += held_[a];
        two[a] += 2.0 * held_[a];
        const double v = value(one);
        if (std::min(v, value(two)) >= here - loss) break;
        u = one;
        here = v;
        changed = true;
      }
      for (const double d : {-1.0, 1.0}) {
        const auto lost = [&](double h) {
          vec x = u;
          x[a] += h;
          return !(value(x) - here < loss);
        };
        if (held_[a] != 0.0 || lost(d) || lost(2.0 * d)) continue;
        int back = 0;
        while (back < 15 && !lost(-(back + 1.0) * d)) ++back;
        if (back == 15) continue;  // flat on both sides: the data do not determine it
        u[a] -= back * d;
        held_[a] = d;
        changed = true;
      }
    }
    place(u, seed);
    return loss;
  }
  bool held(std::size_t a) const { return held_[a] != 0.0; }
  // Whether going back from a limit, or further, now gives more than `gain`.
  bool limits_moved(const vec& u, std::uint64_t seed, double gain) {
    place(u, seed);
    const double here = c_.value(view(u));
    bool moved = false;
    for (std::size_t a = 0; a < held_.size(); ++a) {
      if (held_[a] == 0.0) continue;
      for (const double h : {-1.0, 1.0, 2.0}) {
        if (stopped_) return false;
        vec x = u;
        x[a] += h * held_[a];
        place(x, seed);
        const double v = c_.value(view(x));
        (void)tell(v);
        moved = moved || v < here - gain;
      }
    }
    place(u, seed);
    return moved;
  }
  void place(const vec& u, std::uint64_t seed) { c_.place_points(view(u), true, seed); }

  void forget() {
    const std::size_t A = static_cast<std::size_t>(c_.n_outer());
    held_.resize(A, 0.0);
    fixed_.resize(A, 0);
    measured_ = false;
    se_.assign(A, std::numeric_limits<double>::quiet_NaN());
    M_.assign(A * A, 0.0);
    for (std::size_t a = 0; a < A; ++a) M_[a * A + a] = held_[a] == 0.0 && !fixed_[a] ? 1.0 : 0.0;
  }

  vec second_derivatives(const vec& u) {
    const std::size_t A = u.size();
    vec H(A * A);
    c_.hold_points(true);
    for (std::size_t a = 0; a < A; ++a) {
      if (fixed_[a]) continue;
      const double h = 1e-4 * std::max(1.0, std::abs(u[a]));
      optimizers::optimizer_vector up("g", A), down("g", A);
      vec w = u;
      w[a] = u[a] + h;
      (void)c_.value_gradient(view(w), up);
      w[a] = u[a] - h;
      (void)c_.value_gradient(view(w), down);
      for (std::size_t b = 0; b < A; ++b) H[a * A + b] = (up(b) - down(b)) / (2.0 * h);
    }
    c_.hold_points(false);
    return H;
  }

  // The second derivatives H at u, by central differences of the gradient at the points now chosen: the standard
  // errors, from the diagonal of the inverse, and M with M'HM = I, in whose coordinates a search is short. An
  // entry whose own second derivative is not positive has no standard error and keeps its coordinate; no entry has
  // one when the matrix of the others is not positive definite.
  void measure(const vec& u) {
    forget();
    const std::size_t A = u.size();
    const vec H = second_derivatives(u);
    std::vector<std::size_t> kept;
    for (std::size_t a = 0; a < A; ++a)
      if (!held(a) && !fixed_[a] && H[a * A + a] > 1e-6) kept.push_back(a);
    const std::size_t n = kept.size();
    vec L;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j <= i; ++j) L.push_back(0.5 * (H[kept[i] * A + kept[j]] + H[kept[j] * A + kept[i]]));
    if (n == 0 || !detail_weighted_points::cholesky(L.data(), static_cast<int>(n))) return;
    vec t(n);
    for (std::size_t i = 0; i < n; ++i) {
      double v = 0.0;
      for (std::size_t a = i; a < n; ++a) {
        t[a] = a == i ? 1.0 : 0.0;
        for (std::size_t k = i; k < a; ++k) t[a] -= L[a * (a + 1) / 2 + k] * t[k];
        t[a] /= L[a * (a + 1) / 2 + a];
        v += t[a] * t[a];
        M_[kept[i] * A + kept[a]] = t[a];  // row i of the transpose of L^-1
      }
      se_[kept[i]] = std::sqrt(v);
    }
    measured_ = true;
  }

  const vec& root() const { return M_; }
  // The second derivatives of a fit: with other points they may not be those of a maximum.
  void adopt(const vec& root, const vec& se) {
    M_ = root;
    se_ = se;
    measured_ = true;
  }

  // The variance of weights'u from the last second derivatives, and in v how u moves with it: v = V weights divided
  // by that variance, where V = M M' is the covariance matrix.
  double along(const vec& weights, vec& v) const {
    const std::size_t A = weights.size();
    vec t(A, 0.0);
    double variance = 0.0;
    for (std::size_t b = 0; b < A; ++b) {
      for (std::size_t a = 0; a < A; ++a) t[b] += M_[a * A + b] * weights[a];
      variance += t[b] * t[b];
    }
    v.assign(A, 0.0);
    for (std::size_t a = 0; a < A; ++a)
      for (std::size_t b = 0; b < A; ++b) v[a] += M_[a * A + b] * t[b] / variance;
    return variance;
  }
  // From now on a search keeps weights'u where it is: every column of M loses its part along v (from along()).
  void hold(const vec& weights, const vec& v) {
    const std::size_t A = weights.size();
    for (std::size_t b = 0; b < A; ++b) {
      double t = 0.0;
      for (std::size_t a = 0; a < A; ++a) t += weights[a] * M_[a * A + b];
      for (std::size_t a = 0; a < A; ++a) M_[a * A + b] -= v[a] * t;
    }
  }
  // From now on a gain below the numerical error of the log-likelihood counts as none.
  void within_noise() { noise_ = 1.0; }
  // An entry that the settings of the fit leave at its value: it never moves.
  void fix(std::size_t a) {
    fixed_[a] = 1;
    M_[a * se_.size() + a] = 0.0;
  }
  bool fixed(std::size_t a) const { return fixed_[a] != 0; }
  // The shortest move of the free entries by which weights'u grows by one.
  vec straight(const vec& weights) const {
    vec d(weights.size(), 0.0);
    double ww = 0.0;
    for (std::size_t a = 0; a < d.size(); ++a) ww += fixed_[a] ? 0.0 : weights[a] * weights[a];
    for (std::size_t a = 0; a < d.size(); ++a) d[a] = fixed_[a] ? 0.0 : weights[a] / ww;
    return d;
  }
  // An entry at a limit stays where it is, also in the second derivatives.
  void stay(std::size_t a) { held_[a] = -1.0; }
  // An entry without a standard error, whose coordinate is empty, moves again.
  void let_go(std::size_t a) {
    held_[a] = 0.0;
    M_[a * se_.size() + a] = 1.0;
  }

  // The slope and the curvature of the profile in weights'u at a held fit u. H may be indefinite as a whole; it must be
  // positive definite in the directions that keep weights'u. The error of u enters the slope at the second order.
  struct profile_shape {
    double slope = std::numeric_limits<double>::quiet_NaN();
    double curvature = std::numeric_limits<double>::quiet_NaN();
    bool good = false;
  };
  profile_shape shape(const vec& u, const vec& weights, std::uint64_t seed) {
    profile_shape out;
    const std::size_t A = u.size();
    place(u, seed);
    optimizers::optimizer_vector g("g", A);
    (void)c_.value_gradient(view(u), g);
    vec H = second_derivatives(u);
    for (std::size_t a = 0; a < A; ++a)
      for (std::size_t b = a + 1; b < A; ++b) H[a * A + b] = H[b * A + a] = 0.5 * (H[a * A + b] + H[b * A + a]);
    std::vector<std::size_t> F;
    std::size_t p = A;
    double max_w = 0.0;
    for (std::size_t a = 0; a < A; ++a) {
      if (fixed_[a]) continue;
      if (held_[a] != 0.0 && weights[a] == 0.0) continue;
      if (weights[a] == 0.0 && !(H[a * A + a] > 1e-6)) continue;
      F.push_back(a);
      if (std::abs(weights[a]) > max_w) {
        max_w = std::abs(weights[a]);
        p = a;
      }
    }
    if (p == A || !(max_w > 0.0)) return out;
    const double wp = weights[p];
    vec v(A, 0.0);
    v[p] = 1.0 / wp;
    if (F.size() > 1) {
      std::vector<std::size_t> others;
      others.reserve(F.size() - 1);
      for (const std::size_t a : F)
        if (a != p) others.push_back(a);
      const std::size_t m = others.size();
      const auto Hzz = [&](std::size_t a, std::size_t b) {
        const double ra = weights[a] / wp, rb = weights[b] / wp;
        return H[a * A + b] - ra * H[p * A + b] - rb * H[a * A + p] + ra * rb * H[p * A + p];
      };
      vec L;
      L.reserve(m * (m + 1) / 2);
      for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j <= i; ++j) L.push_back(Hzz(others[i], others[j]));
      if (!detail_weighted_points::cholesky(L.data(), static_cast<int>(m))) return out;
      vec y(m, 0.0);
      for (std::size_t i = 0; i < m; ++i) {
        const std::size_t a = others[i];
        const double ra = weights[a] / wp;
        double sum = (H[a * A + p] - ra * H[p * A + p]) / wp;
        for (std::size_t k = 0; k < i; ++k) sum -= L[i * (i + 1) / 2 + k] * y[k];
        y[i] = sum / L[i * (i + 1) / 2 + i];
      }
      for (std::size_t i = m; i-- > 0;) {
        double sum = y[i];
        for (std::size_t k = i + 1; k < m; ++k) sum -= L[k * (k + 1) / 2 + i] * y[k];
        y[i] = sum / L[i * (i + 1) / 2 + i];
      }
      for (std::size_t i = 0; i < m; ++i) {
        const std::size_t a = others[i];
        v[a] -= y[i];
        v[p] += y[i] * (weights[a] / wp);
      }
    }
    double slope = 0.0, curvature = 0.0;
    for (std::size_t a = 0; a < A; ++a) {
      slope += v[a] * g(a);
      for (std::size_t b = 0; b < A; ++b) curvature += v[a] * H[a * A + b] * v[b];
    }
    if (std::isfinite(slope) && std::isfinite(curvature)) {
      out.slope = slope;
      out.curvature = curvature;
      out.good = true;
    }
    return out;
  }

 private:
  break_point_subjects<List>& c_;
  const break_point_fit_options& o_;
  int rounds_ = 0;
  bool measured_ = false;
  bool stopped_ = false;
  break_point_stage stage_ = break_point_stage::starts;
  double noise_ = 0.0;
  vec se_, M_, held_;
  std::vector<char> fixed_;
};

inline std::string list_of(const std::vector<int>& v) {
  std::string s;
  for (std::size_t i = 0; i < v.size() && i < 10; ++i) s += (i ? ", " : "") + std::to_string(v[i]);
  return v.size() > 10 ? s + " and " + std::to_string(v.size() - 10) + " more" : s;
}
inline std::string number(double x) {
  char b[32];
  std::snprintf(b, sizeof b, "%.3g", x);
  return b;
}

// The estimates, without intervals.
template <class List>
break_point_fit_result maximize(break_point_subjects<List>& c, std::vector<std::vector<double>> starts, const break_point_fit_options& o) {
  using search = detail_break_point_fit::search<List>;
  using state = typename search::state;
  if (starts.empty()) throw std::invalid_argument("fit_break_points: no start");
  for (const auto& u : starts)
    if (static_cast<int>(u.size()) != c.n_outer()) throw std::invalid_argument("fit_break_points: a start of the wrong length");
  const bool histories = c.route() == break_point_route::merged_histories;
  const std::uint64_t seed = 1;
  int normals = c.n_normals();
  search s(c, o);
  break_point_fit_result out;
  for (const auto& h : o.held) {
    if (h.entry < 0 || h.entry >= c.n_outer() || !std::isfinite(h.value)) throw std::invalid_argument("fit_break_points: a held entry that does not exist, or whose value is not finite");
    s.fix(static_cast<std::size_t>(h.entry));
  }
  for (int a = 0; a < c.n_outer(); ++a)
    if (s.fixed(static_cast<std::size_t>(a))) out.held.push_back(a);
  if (static_cast<int>(out.held.size()) == c.n_outer()) throw std::invalid_argument("fit_break_points: every entry is held");
  for (auto& u : starts)
    for (const auto& h : o.held) u[static_cast<std::size_t>(h.entry)] = h.value;

  c.set_accuracy(o.search_points, normals);
  std::vector<state> found;
  for (std::size_t i = 0; i < starts.size(); ++i) {
    const auto& u = starts[i];
    const auto same = std::find(starts.begin(), starts.begin() + static_cast<std::ptrdiff_t>(i), u) - starts.begin();
    if (static_cast<std::size_t>(same) < i) {  // held entries can make two starts equal
      out.maxima.push_back(out.maxima[static_cast<std::size_t>(same)]);
      continue;
    }
    if (s.stopped()) {
      out.maxima.push_back(std::numeric_limits<double>::quiet_NaN());
      continue;
    }
    found.push_back(s.run(u, seed, 0.1, 6));
    const double v = found.back().value;
    out.maxima.push_back(std::isfinite(v) ? -v : std::numeric_limits<double>::quiet_NaN());
  }
  const auto better = [](const state& a, const state& b) { return a.value < b.value; };
  std::stable_sort(found.begin(), found.end(), better);
  if (!std::isfinite(found[0].value)) {
    std::vector<int> bad;
    c.place_points(search::view(starts[0]));
    (void)c.value(search::view(starts[0]));
    for (int g = 0; g < c.n_subjects(); ++g)
      if (!std::isfinite(c.reports()[static_cast<std::size_t>(g)].log_density)) bad.push_back(g);
    if (!bad.empty()) out.not_finite = bad[0];
    out.stopped = s.stopped();
    out.estimate = starts[0];
    out.rounds = s.rounds();
    out.message = "Not started: from every start the likelihood is zero or not a number. At the first start this happens for "
                  "subjects " + detail_break_point_fit::list_of(bad) + ": a unit that the distribution makes impossible there, or "
                  "break-points that cannot be in order.";
    return out;
  }
  found.resize(std::min(found.size(), static_cast<std::size_t>(std::max(1, o.n_finished))));
  const auto halt = [&](const state& best) {
    c.place_points(search::view(best.u));
    out.stopped = true;
    out.estimate = best.u;
    out.log_likelihood = -c.value(search::view(best.u));
    out.standard_error.assign(best.u.size(), std::numeric_limits<double>::quiet_NaN());
    out.covariance_root.clear();
    out.log_likelihood_error = detail_break_point_fit::numerical_error(c);
    out.n_points = histories ? c.n_normals() : c.n_points();
    out.rounds = s.rounds();
    out.subjects = c.reports();
    out.message = "NOT converged. Stopped on request after " + std::to_string(out.rounds) + " rounds: the estimates are the best so far, and nothing was checked.";
    return out;
  };
  if (s.stopped()) return halt(found[0]);
  s.stage(break_point_stage::finish);
  c.set_accuracy(o.first_points, normals);
  for (auto& f : found) {
    if (s.stopped()) break;
    s.forget();
    c.place_points(search::view(f.u));
    s.measure(f.u);
    const state t = s.run(f.u, seed, 0.02, o.max_rounds);
    f = std::isfinite(t.value) ? t : f;
  }
  state best = *std::min_element(found.begin(), found.end(), better);

  int points = histories ? o.first_points : o.last_points;
  const bool exact = histories && c.n_break_points() == 1;  // one break-point: no history is merged
  bool limits = false;
  if (s.stopped()) return halt(best);
  s.stage(break_point_stage::limits);
  double level_off = s.hold_limits(best.u, seed, limits);
  s.measure(best.u);
  std::vector<double> first = best.u;  // the estimates of the last pair of computations: best.u holds the second ones
  // The result is judged with the second derivatives at its own estimates.
  bool judged = false;
  const auto judge = [&] {
    s.stage(break_point_stage::limits);
    if (std::isfinite(best.value) && s.limits_moved(best.u, seed + 1, 2.0 * level_off)) best.settled = false;
    s.measure(best.u);
    if (!exact) out.numerical_error = search::moved(first, best.u, s.standard_errors());
    judged = true;
  };
  for (int passes = 0;;) {
    c.set_accuracy(points, normals);
    judged = false;
    if (s.stopped()) return halt(best);
    s.stage(break_point_stage::finish);
    best = s.run(best.u, seed, 0.005, o.max_rounds);
    if (!std::isfinite(best.value)) break;
    if (s.stopped()) return halt(best);
    // An entry may reach its limit only now; the search then goes on without it.
    if (passes < 5) {
      s.stage(break_point_stage::limits);
      level_off = s.hold_limits(best.u, seed, limits);
      if (limits) {
        s.measure(best.u);
        ++passes;
        continue;
      }
    }
    if (s.stopped()) return halt(best);
    if (exact) break;
    first = best.u;
    s.stage(break_point_stage::check);
    if (histories) c.set_accuracy(points, 2 * normals);
    const state again = s.run(best.u, seed + 1, 0.005, o.max_rounds);
    out.numerical_error = search::moved(best.u, again.u, s.standard_errors());
    best.settled = best.settled && again.settled && std::isfinite(again.value);
    if (std::isfinite(again.value)) {
      best.u = again.u;
      best.value = again.value;
    }
    if (histories) normals *= 2;
    const bool last = histories ? normals >= 32 : 2 * points > o.max_points;
    if (out.numerical_error <= o.tolerance || last) judge();
    if (out.numerical_error <= o.tolerance || last) break;
    if (!histories) points *= 2;
    if (s.measured()) continue;
    c.set_accuracy(points, normals);  // with more points the second derivatives may be those of a maximum
    s.place(best.u, seed);
    s.measure(best.u);
  }

  if (!judged && !s.stopped()) judge();
  if (s.stopped()) return halt(best);
  out.settled = best.settled;
  out.estimate = best.u;
  out.standard_error = s.standard_errors();
  out.covariance_root = s.root();
  out.log_likelihood = -c.value(search::view(best.u));
  out.n_points = histories ? normals : points;
  out.rounds = s.rounds();
  out.subjects = c.reports();
  for (int g = c.n_subjects(); g-- > 0;)
    if (!std::isfinite(out.subjects[static_cast<std::size_t>(g)].log_density)) out.not_finite = g;
  double least = 1.0;
  for (int g = 0; g < c.n_subjects() && !histories; ++g) {
    const double share = out.subjects[static_cast<std::size_t>(g)].effective_share;
    least = std::min(least, share);
    if (share * points < o.min_effective_points) out.doubtful.push_back(g);
  }
  out.log_likelihood_error = detail_break_point_fit::numerical_error(c);
  for (std::size_t a = 0; a < out.standard_error.size() && s.measured(); ++a)
    if (!std::isfinite(out.standard_error[a]) && !s.fixed(a)) (s.held(a) ? out.at_limit : out.undetermined).push_back(static_cast<int>(a));
  out.converged = best.settled && out.numerical_error <= o.tolerance && s.measured() && out.undetermined.empty() &&
                  std::isfinite(out.log_likelihood);

  using detail_break_point_fit::list_of;
  using detail_break_point_fit::number;
  out.message = out.converged ? "Converged." : "NOT converged.";
  if (!best.settled) out.message += " The search did not settle: its last steps were refused, or the estimates still moved when the points were chosen again.";
  if (!std::isfinite(out.log_likelihood)) out.message += " The likelihood is zero or not a number at the last estimate.";
  if (!exact && s.measured())
    out.message += " Computed again with " + std::string(histories ? "twice the normals" : "other points") + ", the estimates move by at most " +
                   number(out.numerical_error) + " standard errors" +
                   (out.numerical_error <= o.tolerance ? " (limit " + number(o.tolerance) + ")."
                                                       : ", above the limit of " + number(o.tolerance) + ": the numerical error is too large.");
  if (!s.measured()) out.message += " The second derivatives at the estimate are not those of a maximum, so there are no standard errors.";
  if (!out.undetermined.empty())
    out.message += " The data do not determine the entries " + list_of(out.undetermined) + ": the likelihood has no curvature in them.";
  if (!out.held.empty()) out.message += " The entries " + list_of(out.held) + " were held at the values given.";
  if (!out.at_limit.empty())
    out.message += " The entries " + list_of(out.at_limit) +
                   " are at a limit, without a standard error: the likelihood levels off on one side, and going further changes it by less than " +
                   number(2.0 * level_off) + ". For the logarithm of a standard "
                   "deviation it means an effect that does not vary among the subjects.";
  if (!out.doubtful.empty())
    out.message += " Doubtful subjects: " + list_of(out.doubtful) + ". Few of their points carry the value (the least effective share is " +
                   number(least) + " of " + std::to_string(points) +
                   " points): their units are far from what the model expects, and their log-likelihood, and so the estimates, may be wrong.";
  return out;
}

}  // namespace detail_break_point_fit

/**
 * \ingroup engine_break_point_subjects
 * \brief Weights of the average level of a position over the subjects of the data: \f$\bar w_q\f$, the mean over the
 *        subjects of the values of each entry of `constants` that names the position.
 *
 * \param t The term.
 * \param k Break-point of the term.
 * \param n_hyperparameters Number of free hyperparameters, the first entries of an outer vector.
 * \param n_outer Length of an outer vector.
 * \return One weight for each entry of the outer vector.
 */
inline std::vector<double> break_point_level_weights(const break_point_term& t, int k, int n_hyperparameters, int n_outer) {
  std::vector<double> w(static_cast<std::size_t>(n_outer), 0.0);
  const int position = (k + 1) * (break_point_effect_count(t.kind) + 1) - 1;
  for (const auto& c : t.constants) {
    if (c.effect != position) continue;
    double mean = c.value.empty() ? 1.0 : 0.0;
    for (const double v : c.value) mean += v / static_cast<double>(c.value.size());
    w[static_cast<std::size_t>(n_hyperparameters + c.coefficient)] += mean;
  }
  return w;
}

namespace detail_break_point_fit {

// The hyperparameters of u changed so that a position has standard deviation d: Newton steps on the logarithm of the
// deviation along its own gradient, the shortest change. Returns false where the law does not reach it.
template <class List>
bool spread_position(break_point_subjects<List>& c, std::vector<double>& u, int term, int k, double d, const std::vector<int>& held) {
  const std::size_t H = static_cast<std::size_t>(c.n_hyperparameters());
  const auto off = [&](const std::vector<double>& x) { return std::log(d / c.position_deviation(search<List>::view(x), term, k)); };
  std::vector<double> x = u, g(H);
  for (int tries = 0; tries < 8; ++tries) {
    const double miss = off(x);
    if (!std::isfinite(miss)) return false;
    if (std::abs(miss) < 0.1) {
      u = x;
      return true;
    }
    double gg = 0.0;
    for (std::size_t a = 0; a < H; ++a) {
      if (std::count(held.begin(), held.end(), static_cast<int>(a))) continue;
      std::vector<double> y = x;
      y[a] += 1e-4;
      g[a] = (miss - off(y)) / 1e-4;
      gg += g[a] * g[a];
    }
    if (!(gg > 1e-8) || !std::isfinite(gg)) return false;
    for (std::size_t a = 0; a < H; ++a) x[a] += miss * g[a] / gg;
  }
  return false;
}

// Root of the quantile of a chi-squared law with one degree of freedom.
inline double confidence_root(double level) {
  if (!(level > 0.0 && level < 1.0)) throw std::invalid_argument("break_point_fit_options: interval.level is not between 0 and 1");
  return math::Phi_inv(0.5 + 0.5 * level);
}

inline void check_interval_request(const interval_request& r) {
  (void)confidence_root(r.level);
  if (r.iteration_budget < 1) throw std::invalid_argument("break_point_fit_options: interval.iteration_budget must be at least 1");
  if (const auto* w = std::get_if<wald_statistic>(&r.statistic)) {
    if (w->covariance == covariance_kind::with_criterion_uncertainty)
      throw std::invalid_argument("break-point fits have one likelihood for every number: there is no other uncertainty to add");
    if (w->reference == wald_reference::satterthwaite)
      throw std::invalid_argument("break-point fits have one likelihood for every number: there are no degrees of freedom");
  }
}

// One end of a score or gradient interval, starting from the end of the likelihood ratio.
template <class List>
void statistic_limit(search<List>& s, const break_point_fit_options& o,
                     const std::vector<double>& weights, const std::vector<double>& v,
                     std::vector<std::pair<double, std::vector<double>>>& path, double top, double noise, double end,
                     double sign, double target, double close, double variance, break_point_limit& L,
                     break_point_interval& out) {
  using vec = std::vector<double>;
  const double est = out.estimate;
  const double q = target * target;
  const std::string where = sign < 0.0 ? "lower" : "upper";
  const bool score = std::holds_alternative<score_statistic>(o.interval.statistic);
  const int budget = o.interval.iteration_budget;
  const double d_end = std::abs(end - est);
  double lowest_higher = 0.0;

  struct eval_point {
    double t = 0.0;
    double value = std::numeric_limits<double>::quiet_NaN();
    double slope = std::numeric_limits<double>::quiet_NaN();
    double curvature = std::numeric_limits<double>::quiet_NaN();
    double T = std::numeric_limits<double>::quiet_NaN();
    interval_statistic_result stat{};
    double f = std::numeric_limits<double>::quiet_NaN();
    bool ok = false;
    bool inside = false;
  };

  const auto held = [&](double t) {
    eval_point p;
    p.t = t;
    const auto* nearest = &path[0];
    double best_dist = std::abs(t - path[0].first);
    for (std::size_t i = 1; i < path.size(); ++i) {
      const double dist = std::abs(t - path[i].first);
      if (dist < best_dist) {
        best_dist = dist;
        nearest = &path[i];
      }
    }
    vec u = nearest->second;
    const double move = t - nearest->first;
    const vec along = std::abs(move) < std::sqrt(variance) ? v : s.straight(weights);  // farther out the others do not follow v
    for (std::size_t a = 0; a < u.size(); ++a) u[a] += along[a] * move;
    auto r1 = s.run(u, 1, 0.01, budget);
    ++L.searches;
    if (s.stopped() || !std::isfinite(r1.value)) return p;
    if (!r1.settled) {
      const auto r2 = s.run(r1.u, 1, 0.01, budget);
      ++L.searches;
      if (s.stopped() || !std::isfinite(r2.value)) return p;
      if (!r2.settled && !(std::abs(r2.value - r1.value) < noise)) return p;
      r1 = r2;
    }
    const double loss = r1.value - top;
    if (loss < -noise && (out.higher.empty() || loss < lowest_higher)) {
      out.higher = r1.u;
      lowest_higher = loss;
    }
    path.emplace_back(t, r1.u);
    const auto sh = s.shape(r1.u, weights, 1);
    if (!sh.good) return p;
    p.value = r1.value;
    p.slope = sh.slope;
    p.curvature = sh.curvature;
    p.T = 2.0 * (r1.value - top);
    p.stat = interval_statistic_value(o.interval.statistic, t - est, {top, 0.0, 0.0}, {r1.value, sh.slope, 1.0 / sh.curvature});
    p.inside = p.stat.state == interval_statistic_state::computed && p.stat.value < q;
    const double d = std::abs(t - est);
    const double x = d * d;
    if (score)
      p.f = x * (sh.curvature / (sh.slope * sh.slope) - 1.0 / q);
    else
      p.f = q - sh.slope * (t - est);
    p.ok = true;
    return p;
  };

  struct seen_point {
    double t;
    bool not_convex;
    double T;
  };
  std::vector<seen_point> seen;

  // An open side starts near the estimate: farther out the profile can be flat again, with a small statistic.
  double t = L.state == break_point_limit_state::found ? L.value : est + sign * target * std::sqrt(variance);
  if (sign * (t - end) > 0.0) t = end;
  double d_in = 0.0, f_in = score ? variance : q;
  double d_prev = 0.0, f_prev = 0.0;
  bool has_out = false;
  double d_out = 0.0, f_out = 0.0;
  double true_in = f_in, true_out = 0.0;  // f_in and f_out before the halving, which only serves the choice of the next fit
  int in_streak = 0, out_streak = 0, failures = 0;

  for (int iter = 0; iter < 12; ++iter) {
    const eval_point p = held(t);
    if (s.stopped()) return;
    if (!p.ok && ++failures < 4) {  // a fit too far out: half the way back to the last point inside
      t = est + sign * 0.5 * (d_in + std::abs(t - est));
      continue;
    }
    if (!p.ok) {
      L.state = break_point_limit_state::failed;
      L.value = std::numeric_limits<double>::quiet_NaN();
      L.likelihood_ratio = std::numeric_limits<double>::quiet_NaN();
      L.from_inflection = false;
      out.message += " No " + where + " limit was found: a search with this value held failed.";
      return;
    }
    L.loss = p.value - top;
    seen.push_back({p.t, p.stat.state == interval_statistic_state::not_convex, p.T});

    const double d = std::abs(t - est);
    if (p.inside) {
      d_prev = d_in;
      f_prev = f_in;
      d_in = d;
      f_in = true_in = p.f;
      ++in_streak;
      out_streak = 0;
      if (has_out && in_streak >= 2) f_out *= 0.5;
    } else {
      d_out = d;
      f_out = true_out = p.f;
      has_out = true;
      ++out_streak;
      in_streak = 0;
      if (out_streak >= 2) f_in *= 0.5;
    }

    if (p.inside && t == end && !has_out) {
      L.state = break_point_limit_state::open;
      L.value = sign * std::numeric_limits<double>::infinity();
      L.likelihood_ratio = std::max(0.0, p.T);
      L.from_inflection = false;
      out.message += " The data give no " + where + " limit: at " + number(end) + ", the end of the range, the " +
                     std::string(score ? "score" : "gradient") + " statistic is only " + number(p.stat.value) +
                     " (a limit needs " + number(q) + ").";
      return;
    }

    double d_secant = std::numeric_limits<double>::quiet_NaN();
    double d_next = std::numeric_limits<double>::quiet_NaN();
    if (has_out) {
      const double x_in = d_in * d_in, x_out = d_out * d_out;
      const auto secant = [&](double a, double b) { return std::sqrt(x_in + (x_out - x_in) * a / (a - b)); };
      const double d_steer = secant(f_in, f_out);
      d_secant = secant(true_in, true_out);
      const double lo_d = std::min(d_in, d_out), hi_d = std::max(d_in, d_out);
      const double margin = 0.05 * (hi_d - lo_d);
      if (d_steer > lo_d + margin && d_steer < hi_d - margin)
        d_next = d_steer;
      else
        d_next = 0.5 * (lo_d + hi_d);
    } else {
      const double x_prev = d_prev * d_prev, x_in = d_in * d_in;
      const double x_sec = x_in + (x_in - x_prev) * f_in / (f_prev - f_in);
      if (std::isfinite(x_sec) && x_sec >= 0.0) d_secant = std::sqrt(x_sec);
      d_next = std::isfinite(d_secant) ? std::clamp(d_secant, 1.1 * d, 2.0 * d) : 2.0 * d;
      if (d_next > d_end) d_next = d_end;
    }

    const double t_secant = est + sign * d_secant;
    const bool near_stat = p.stat.state == interval_statistic_state::computed && std::abs(std::sqrt(p.stat.value) - target) < close;
    const bool small_step = has_out && std::abs(t_secant - t) < 0.01 * d;
    if (std::isfinite(d_secant) && (near_stat || small_step)) {
      double d_val = d_secant;
      if (has_out) d_val = std::clamp(d_val, std::min(d_in, d_out), std::max(d_in, d_out));
      if (d_val > d_end) d_val = d_end;
      L.value = est + sign * d_val;
      L.state = break_point_limit_state::found;
      const double h = sign * (L.value - t);
      const double s1 = sign * p.slope;
      const double T_end = 2.0 * (p.value + s1 * h + (score ? 0.5 * p.curvature * h * h : 0.0) - top);
      L.likelihood_ratio = std::max(0.0, T_end);
      L.from_inflection = false;
      if (score) {
        for (const auto& sp : seen)
          if (sign * (sp.t - L.value) > 0.0 && sp.not_convex && sp.T < q) L.from_inflection = true;
        if (!L.from_inflection && T_end < q) {
          const double s2 = s1 + p.curvature * h;
          const double k = p.curvature;
          const double gap = q - T_end;
          const double disc = s2 * s2 + k * gap;
          if (disc >= 0.0) {
            const double step = gap / (s2 + std::sqrt(disc));
            if (step > 0.0 && std::isfinite(step)) {
              double probe_t = L.value + sign * step;
              if (sign * (probe_t - end) > 0.0) probe_t = end;
              if (sign * (probe_t - L.value) > 0.0) {
                const eval_point probe = held(probe_t);
                if (s.stopped()) return;
                if (probe.ok && probe.stat.state == interval_statistic_state::not_convex && probe.T < q)
                  L.from_inflection = true;
              }
            }
          }
        }
        if (L.from_inflection)
          out.message += " The " + where + " limit comes from the inflection of the profile, an effect of the scale: the likelihood ratio there is " +
                         number(L.likelihood_ratio) + " (its quantile is " + number(q) + ").";
      }
      return;
    }

    t = d_next >= d_end ? end : est + sign * d_next;
  }

  L.state = break_point_limit_state::searches_ran_out;
  L.value = std::numeric_limits<double>::quiet_NaN();
  L.likelihood_ratio = std::numeric_limits<double>::quiet_NaN();
  L.from_inflection = false;
  out.message += " No " + where + " limit was found: " + std::to_string(L.searches) +
                 " searches with this value held, all that are allowed, ran out before one settled at the limit.";
}

}  // namespace detail_break_point_fit

/**
 * \ingroup engine_break_point_subjects
 * \brief Interval of \f$m = w^\top u\f$, a linear combination of the entries of the outer vector, by one of the four
 *        statistics of `interval_request` (likelihood ratio by default, Wald, score or gradient).
 *
 * At each value of \f$m\f$ all the other directions of \f$u\f$ are estimated again. Let \f$r(m)\f$ be the root of twice
 * the loss of log-likelihood from its maximum. A likelihood-ratio limit is where \f$r\f$ is the normal quantile of
 * `interval.level`, \f$1.96\f$ at \f$0.95\f$. It is found by Newton steps, whose
 * derivative is that of the likelihood along any direction in which \f$m\f$ grows by one, and the last step is not
 * fitted again when \f$r\f$ is within 0.05 of that value (less below the level 0.95, in proportion).
 *
 * With a position (`term` not negative), one more search at the limit starts from positions whose standard deviation
 * is the distance of \f$m\f$ from its estimate, since the likelihood at a held level may have one maximum where the
 * positions hardly vary and another where they do. In that search the hyperparameters that the fit left at a limit
 * move again. When it ends higher the limit is looked for again from there. The limit is then checked by one fit half
 * as far again from the estimate, which with a position starts from a standard deviation of half the range: when it
 * loses less than at the limit, by more than the numerical error, the search goes on from it.
 *
 * With `score_statistic` or `gradient_statistic` the search starts from the end of the likelihood ratio; with
 * `wald_statistic` the limits come from the standard error, and the searches run only when `level_intervals` is true,
 * as a check against a lower maximum.
 *
 * \param c The model of the fit.
 * \param fit A fit that converged.
 * \param weights The combination \f$w\f$, for example from break_point_level_weights(), or 1 at one hyperparameter.
 * \param lo, hi Range of \f$m\f$: the search does not leave it.
 * \param o Settings of the fit.
 * \param term, k The position whose level \f$m\f$ is, or \f$-1\f$.
 * \return The interval; its `message` is about the two sides.
 */
template <class List>
break_point_interval break_point_profile_interval(break_point_subjects<List>& c, const break_point_fit_result& fit,
                                                  const std::vector<double>& weights, double lo, double hi,
                                                  const break_point_fit_options& o = {}, int term = -1, int k = 0) {
  using search = detail_break_point_fit::search<List>;
  using detail_break_point_fit::number;
  using vec = std::vector<double>;
  detail_break_point_fit::check_interval_request(o.interval);
  const double target = detail_break_point_fit::confidence_root(o.interval.level);
  const bool wald = std::holds_alternative<wald_statistic>(o.interval.statistic);
  const bool score = std::holds_alternative<score_statistic>(o.interval.statistic);
  const bool gradient = std::holds_alternative<gradient_statistic>(o.interval.statistic);
  const bool lrt = !wald && !score && !gradient;
  const int budget = o.interval.iteration_budget;
  const double close = 0.05 * std::min(1.0, target / 1.96);  // of r to its value at a limit
  const std::size_t A = fit.estimate.size();
  if (weights.size() != A || static_cast<int>(A) != c.n_outer() || fit.covariance_root.size() != A * A || fit.standard_error.size() != A) throw std::invalid_argument("break_point_profile_interval: weights of the wrong length");
  const bool limit_of_its_own = std::any_of(fit.at_limit.begin(), fit.at_limit.end(),
                                            [&](int e) { return weights[static_cast<std::size_t>(e)] != 0.0; });
  if (limit_of_its_own && (wald || gradient))
    throw std::invalid_argument(
        "break_point_profile_interval: the combination has an entry at a limit, so its estimate is only where the "
        "search stopped: the Wald and the gradient statistic have no meaning; use lrt_statistic or score_statistic");
  if (c.route() == break_point_route::merged_histories)
    c.set_accuracy(c.n_points(), fit.n_points);
  else
    c.set_accuracy(fit.n_points, c.n_normals());
  break_point_interval out;
  out.term = term;
  out.break_point = k;
  out.weights = weights;
  out.request = o.interval;
  for (std::size_t a = 0; a < A; ++a) out.estimate += weights[a] * fit.estimate[a];
  const double noise = std::max(0.05, 3.0 * fit.log_likelihood_error);

  for (const double sign : {-1.0, 1.0}) {
    break_point_limit& L = sign < 0.0 ? out.lower : out.upper;
    const std::string where = sign < 0.0 ? "lower" : "upper";
    const double end = sign < 0.0 ? lo : hi;
    search s(c, o);
    s.stage(break_point_stage::intervals);
    for (const int e : fit.held) s.fix(static_cast<std::size_t>(e));
    bool limit = false;  // whether the combination has an entry at a limit, where the second derivatives say nothing
    for (const int e : fit.at_limit) {
      s.stay(static_cast<std::size_t>(e));
      limit = limit || weights[static_cast<std::size_t>(e)] != 0.0;
    }
    c.place_points(search::view(fit.estimate));
    const double top = c.value(search::view(fit.estimate));
    s.adopt(fit.covariance_root, fit.standard_error);
    vec v;
    double variance = s.along(weights, v);
    if (limit) {  // a first step of one in the entry, which alone moves
      v = s.straight(weights);
      double vv = 0.0;
      for (const double x : v) vv += x * x;
      variance = 1.0 / (vv * target * target);
    }
    if (!(variance > 0.0)) {
      if (wald && !o.level_intervals) continue;
      L.state = break_point_limit_state::failed;
      out.message += " No " + where + " limit: the second derivatives of the fit do not give its first step.";
      continue;
    }
    if (!limit) out.standard_error = std::sqrt(variance);
    if (wald && !o.level_intervals) continue;
    s.hold(weights, v);
    s.within_noise();

    std::vector<std::pair<double, vec>> path{{out.estimate, fit.estimate}};
    vec from = fit.estimate;
    double at = out.estimate, t = out.estimate + sign * target * std::sqrt(variance);
    double inside = at, r_inside = 0.0, outside = std::numeric_limits<double>::quiet_NaN(), r_outside = 0.0;
    bool compared = false, beyond = false, found = false;
    double again = std::numeric_limits<double>::quiet_NaN();  // the loss of a search at t that did not settle
    bool open = false;
    vec along = v;
    bool doubtful = false;  // whether the search at `outside` did not settle: its loss may be too large
    int closing = 0;        // points inside, one after the other, on the way to a doubtful one
    while (L.searches < 12 && !found && !open && !s.stopped()) {
      bool last = sign * (t - end) >= 0.0;
      if (last) t = end;
      vec u = from;
      for (std::size_t a = 0; a < A; ++a) u[a] += along[a] * (t - at);
      auto best = s.run(u, 1, 0.01, budget);
      ++L.searches;
      for (;;) {
        if (!std::isfinite(best.value) || s.stopped()) break;
        L.loss = best.value - top;
        if (L.loss < -noise && (out.higher.empty() || L.loss < 0.0)) out.higher = best.u;
        const double r = std::sqrt(2.0 * std::max(L.loss, 0.0));
        const bool near = std::abs(r - target) < close;
        if ((near || (last && r < target)) && !compared) {
          compared = true;
          vec wide = best.u;
          L.two_starts = term >= 0 && detail_break_point_fit::spread_position(c, wide, term, k, std::abs(t - out.estimate), fit.held);
          bool released = false;  // a limit of the fit need not be one at this value
          for (const int e : fit.at_limit)
            if (weights[static_cast<std::size_t>(e)] == 0.0) {
              s.let_go(static_cast<std::size_t>(e));
              released = true;
            }
          if (L.two_starts || released) {
            const auto other = s.run(wide, 1, 0.01, budget);
            ++L.searches;
            if (s.stopped()) break;
            if (other.value < best.value - 0.01) {
              best = other;
              inside = out.estimate, r_inside = 0.0, outside = std::numeric_limits<double>::quiet_NaN();
              continue;
            }
          }
        }
        if (near && !last && !beyond) {
          beyond = true;
          const double farther = sign * (t + 0.5 * (t - out.estimate) - end) > 0.0 ? end : t + 0.5 * (t - out.estimate);
          vec x = best.u;
          for (std::size_t a = 0; a < A; ++a) x[a] += v[a] * (farther - t);
          if (term >= 0) (void)detail_break_point_fit::spread_position(c, x, term, k, 0.5 * (hi - lo), fit.held);
          const auto other = s.run(x, 1, 0.01, budget);
          ++L.searches;
          if (s.stopped()) break;
          if (other.value - top < std::min(L.loss, 0.5 * target * target) - noise) {
            best = other;
            t = farther;
            last = sign * (t - end) >= 0.0;
            inside = out.estimate, r_inside = 0.0, outside = std::numeric_limits<double>::quiet_NaN();
            continue;
          }
        }
        if (r < 2.0 * target) {  // further out the search may have ended far from the profile
          from = best.u;
          at = t;
          if (best.settled) path.emplace_back(t, best.u);
        }
        optimizers::optimizer_vector g("g", A);
        s.place(best.u, 1);
        (void)c.value_gradient(search::view(best.u), g);
        double slope = 0.0;
        for (std::size_t a = 0; a < A; ++a) slope += sign * v[a] * g(a);
        const double step = slope > 0.0 && r > 4.0 * close ? (target - r) * r / slope : std::numeric_limits<double>::quiet_NaN();
        if (near) {
          L.value = std::isfinite(step) ? t + sign * step : t;
          found = best.settled || std::abs(L.loss - again) < noise;  // with points a second search from there may only agree
          again = L.loss;
          if (!found) L.value = std::numeric_limits<double>::quiet_NaN();
          break;
        }
        if (r < target && last) {
          open = true;
          L.value = sign * std::numeric_limits<double>::infinity();
          break;
        }
        (r < target ? inside : outside) = t;
        (r < target ? r_inside : r_outside) = r;
        if (r >= target) doubtful = !best.settled;
        closing = r < target && doubtful && std::isfinite(outside) ? closing + 1 : 0;
        double next = t + sign * step;
        if (closing == 2) {  // fitted again from here; far from the estimate the others do not follow v
          next = outside;
          outside = std::numeric_limits<double>::quiet_NaN();
          along = s.straight(weights);
          closing = 0;
        } else if (std::isfinite(outside)) {
          if (!(sign * (next - inside) > 0.0 && sign * (outside - next) > 0.0))
            next = inside + (outside - inside) * (target - r_inside) / (r_outside - r_inside);
        } else if (!(sign * (next - t) > 0.0) || std::abs(next - t) > 3.0 * std::abs(t - out.estimate)) {
          next = t + (t - out.estimate);
        }
        t = next;
        again = std::numeric_limits<double>::quiet_NaN();
        break;
      }
      if (!std::isfinite(best.value)) break;
    }
    L.rounds = s.rounds();
    if (s.stopped()) {
      out.stopped = true;
      out.message += " Stopped on request at the " + where + " limit.";
      return out;
    }
    L.state = open ? break_point_limit_state::open : found ? break_point_limit_state::found
              : L.searches < 12 ? break_point_limit_state::failed : break_point_limit_state::searches_ran_out;
    L.likelihood_ratio = found ? target * target : open ? 2.0 * L.loss : std::numeric_limits<double>::quiet_NaN();
    if (lrt) {
      if (open)
        out.message += " The data give no " + where + " limit: at " + number(end) + ", the end of the range, the log-likelihood is only " +
                       number(L.loss) + " below its maximum (a limit needs " + number(0.5 * target * target) + ").";
      else if (!found)
        out.message += " No " + where + " limit was found: " + (L.state == break_point_limit_state::failed ? "a search with this value held failed." :
                       std::to_string(L.searches) + " searches with this value held, all that are allowed, ran out before one settled at the limit.");
    }
    if (term >= 0 && (found || open) && !L.two_starts)
      out.message += " The " + where + " side was checked from one start only.";
    const break_point_limit by_ratio = L;
    if ((score || gradient) && (found || open) && !(limit_of_its_own && open)) {
      detail_break_point_fit::statistic_limit(s, o, weights, v, path, top, noise, end, sign, target, close, variance, L, out);
      L.rounds = s.rounds();
      if (s.stopped()) {
        out.stopped = true;
        out.message += " Stopped on request at the " + where + " limit.";
        return out;
      }
    }
    if (!lrt) {
      if (by_ratio.state == break_point_limit_state::found)
        out.message += " By the likelihood ratio the " + where + " limit is " + number(by_ratio.value) + ".";
      else if (by_ratio.state == break_point_limit_state::open)
        out.message += " By the likelihood ratio the " + where + " side is open.";
      else
        out.message += " By the likelihood ratio no " + where + " limit was found.";
    }
  }
  if (wald && !out.stopped) {
    if (out.standard_error > 0.0 && std::isfinite(out.standard_error)) {
      for (const double sign : {-1.0, 1.0}) {
        break_point_limit& L = sign < 0.0 ? out.lower : out.upper;
        L.value = out.estimate + sign * target * out.standard_error;
        L.state = break_point_limit_state::found;
        L.likelihood_ratio = std::numeric_limits<double>::quiet_NaN();
        L.from_inflection = false;
      }
      if (!fit.at_limit.empty()) out.message += " The Wald limits take the entries at a limit as known.";
    } else {
      for (const double sign : {-1.0, 1.0}) {
        break_point_limit& L = sign < 0.0 ? out.lower : out.upper;
        L.value = std::numeric_limits<double>::quiet_NaN();
        L.state = break_point_limit_state::failed;
        L.likelihood_ratio = std::numeric_limits<double>::quiet_NaN();
        L.from_inflection = false;
      }
      out.message += " No Wald interval: the fit gives no standard error of this combination.";
    }
  }
  return out;
}

/**
 * \ingroup engine_break_point_subjects
 * \brief Maximizes the marginal likelihood of a model with random break-points.
 *
 * One search is a sequence of rounds: the points of the subjects are chosen at the current estimates and held
 * fixed while bfgs_optimizer moves the outer vector, then they are chosen again. A trial at which a subject keeps
 * less than `keep_share` of the effective share of its points is refused, so a round stays where its points are good.
 *
 * Every start gets a search with few points; the best `n_finished` go on with more, and the best of these to the
 * end. The last estimates are then computed again with other points, chosen from another seed without the previous
 * mixtures. Their difference in standard errors is the numerical error; while it is above `tolerance` the points
 * are doubled. For merged histories the second computation has twice the normals.
 *
 * A fit that converged has in `levels` the interval of the average level of every position
 * (break_point_profile_interval()), unless `level_intervals` is false. `interval` chooses the statistic: the default
 * is `lrt_statistic` (likelihood ratio); `score_statistic` and `gradient_statistic` refine the limits from the held
 * fits of the likelihood ratio; `wald_statistic` takes the limits from the standard error, and the searches still run
 * as a check against a lower maximum. When one of the held fits ends above the maximum, the fit goes on from there,
 * once, and the message says it. `held` leaves entries at a value, and `progress` follows the fit and can end it.
 *
 * \param c The model; its number of points is changed.
 * \param starts One outer vector or more, for example from break_point_starts().
 * \param o Settings.
 * \throws std::invalid_argument without a start of the right length, or for an invalid `interval` request.
 */
template <class List>
break_point_fit_result fit_break_points(break_point_subjects<List>& c, const std::vector<std::vector<double>>& starts,
                                        const break_point_fit_options& o = {}) {
  using detail_break_point_fit::number;
  detail_break_point_fit::check_interval_request(o.interval);
  const int normals = c.n_normals();
  auto out = detail_break_point_fit::maximize(c, starts, o);
  bool moved = false;  // whether the points are at a held fit
  for (int pass = 0; o.level_intervals && out.converged; ++pass) {
    std::vector<double> higher;
    out.levels.clear();
    for (std::size_t i = 0; i < c.terms().size() && higher.empty() && !out.stopped; ++i) {
      const auto& t = c.terms()[i];
      const auto [lo, hi] = std::minmax_element(t.z.begin(), t.z.end());
      for (int k = 0; k < t.n_break_points && higher.empty() && !out.stopped; ++k) {
        auto weights = break_point_level_weights(t, k, c.n_hyperparameters(), c.n_outer());
        auto moving = weights;
        for (const int e : out.held) moving[static_cast<std::size_t>(e)] = 0.0;
        if (std::count(moving.begin(), moving.end(), 0.0) == static_cast<std::ptrdiff_t>(moving.size())) continue;  // no level of its own, or a level held
        moved = true;
        auto level = break_point_profile_interval(c, out, weights, *lo, *hi, o, static_cast<int>(i), k);
        const int position = (k + 1) * (break_point_effect_count(t.kind) + 1) - 1;
        const bool explained = std::any_of(t.constants.begin(), t.constants.end(), [&](const auto& e) { return e.effect == position && !e.value.empty(); });
        const auto side = [](const break_point_limit& l) { return l.state == break_point_limit_state::open ? std::string("open") : std::isfinite(l.value) ? number(l.value) : std::string("not found"); };
        const std::string kind = std::holds_alternative<wald_statistic>(o.interval.statistic)       ? "Wald"
                                 : std::holds_alternative<score_statistic>(o.interval.statistic)    ? "score"
                                 : std::holds_alternative<gradient_statistic>(o.interval.statistic) ? "gradient"
                                                                                                    : "profile";
        level.message = " Break-point " + std::to_string(k + 1) + " of term " + std::to_string(i + 1) + ": average position over the subjects of these data " +
                        number(level.estimate) + ", " + number(100.0 * o.interval.level) + " per cent " + kind + " interval from " + side(level.lower) + " to " + side(level.upper) + "." +
                        (explained ? " It is not the coefficient of the level, which is the position where the explanatory variables are zero." : "") + level.message;
        higher = level.higher;
        out.stopped = level.stopped;
        if (!level.stopped) out.levels.push_back(std::move(level));
      }
    }
    if (out.stopped) {
      out.message += " The intervals of the average positions were stopped on request: only those reported were done.";
      if (!higher.empty()) out.message += " One of them had found a higher maximum: start again from more places.";
      out.converged = higher.empty();
    }
    if (higher.empty() || out.stopped) break;
    if (pass == 1) {
      out.message += " The search of an interval found a higher maximum again: more starts are needed.";
      out.converged = false;
      break;
    }
    c.set_accuracy(c.n_points(), normals);
    out = detail_break_point_fit::maximize(c, {higher}, o);
    out.sent_on = 1;
    moved = false;
    out.message += " The search of an interval found a higher maximum than the starts, and the fit went on from it.";
  }
  if (!out.converged) out.levels.clear();
  if (!out.converged && out.message.rfind("Converged.", 0) == 0) out.message.replace(0, 10, "NOT converged.");
  if (out.converged && !o.level_intervals) out.message += " The intervals of the average positions were left out (level_intervals is false).";
  for (const auto& l : out.levels) out.message += l.message;
  if (moved) c.place_points(detail_break_point_fit::search<List>::view(out.estimate));
  return out;
}

}  // namespace laplace::engine
