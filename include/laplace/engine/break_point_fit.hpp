#pragma once

// Maximum likelihood for a model whose subjects have random break-points: rounds of a search with the points of
// break_point_subjects.hpp held fixed, several starts, and a check with other points (laplace::engine). Host only.

#include <laplace/engine/break_point_subjects.hpp>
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
};

/**
 * \ingroup engine_break_point_subjects
 * \brief Result of fit_break_points().
 */
struct break_point_fit_result {
  bool converged = false;                  ///< whether the search settled, the check with other points held and the data determine every entry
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
  std::vector<int> doubtful;               ///< subjects with too few effective points
  std::vector<break_point_subject_report> subjects;  ///< one for each subject, at `estimate`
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
    for (int r = 0; r < max_rounds; ++r) {
      ++rounds_;
      const auto x = view(s.u);
      c_.place_points(x, r > 0, seed);
      const double before = c_.value(x);
      if (!std::isfinite(before)) return s;
      const vec old = s.u;
      round_objective<List> f{c_, o_.keep_share, old, M_, optimizers::optimizer_vector("u", A), optimizers::optimizer_vector("g", A)};
      optimizers::bfgs_optimizer<> bfgs;
      bfgs.stop_rule.tolerance = 1e-4;  // of the log-likelihood: about a hundredth of a standard error
      const auto report = bfgs.run(f, view(vec(A, 0.0)));
      f.move(report.point);
      s.u.assign(f.u.data(), f.u.data() + A);
      s.value = report.value;
      still = before - s.value < gain ? still + 1 : 0;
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
      c_.place_points(view(x), true, seed);
      const double v = c_.value(view(x));
      return std::isfinite(v) ? v : std::numeric_limits<double>::infinity();
    };
    double here = value(u);
    const double loss = std::max(0.01, 2.0 * numerical_error(c_));
    for (std::size_t a = 0; a < static_cast<std::size_t>(c_.n_hyperparameters()); ++a) {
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
        vec x = u;
        x[a] += h * held_[a];
        place(x, seed);
        moved = moved || c_.value(view(x)) < here - gain;
      }
    }
    place(u, seed);
    return moved;
  }
  void place(const vec& u, std::uint64_t seed) { c_.place_points(view(u), true, seed); }

  void forget() {
    const std::size_t A = static_cast<std::size_t>(c_.n_outer());
    held_.resize(A, 0.0);
    measured_ = false;
    se_.assign(A, std::numeric_limits<double>::quiet_NaN());
    M_.assign(A * A, 0.0);
    for (std::size_t a = 0; a < A; ++a) M_[a * A + a] = held_[a] == 0.0 ? 1.0 : 0.0;
  }

  // The second derivatives H at u, by central differences of the gradient at the points now chosen: the standard
  // errors, from the diagonal of the inverse, and M with M'HM = I, in whose coordinates a search is short. An
  // entry whose own second derivative is not positive has no standard error and keeps its coordinate; no entry has
  // one when the matrix of the others is not positive definite.
  void measure(const vec& u) {
    forget();
    const std::size_t A = u.size();
    vec H(A * A);
    c_.hold_points(true);
    for (std::size_t a = 0; a < A; ++a) {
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
    std::vector<std::size_t> kept;
    for (std::size_t a = 0; a < A; ++a)
      if (!held(a) && H[a * A + a] > 1e-6) kept.push_back(a);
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

 private:
  break_point_subjects<List>& c_;
  const break_point_fit_options& o_;
  int rounds_ = 0;
  bool measured_ = false;
  vec se_, M_, held_;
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

}  // namespace detail_break_point_fit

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
 * \param c The model; its number of points is changed.
 * \param starts One outer vector or more, for example from break_point_starts().
 * \param o Settings.
 * \throws std::invalid_argument without a start of the right length.
 */
template <class List>
break_point_fit_result fit_break_points(break_point_subjects<List>& c, const std::vector<std::vector<double>>& starts,
                                        const break_point_fit_options& o = {}) {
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

  c.set_accuracy(o.search_points, normals);
  std::vector<state> found;
  for (const auto& u : starts) {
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
    out.estimate = starts[0];
    out.rounds = s.rounds();
    out.message = "Not started: from every start the likelihood is zero or not a number. At the first start this happens for "
                  "subjects " + detail_break_point_fit::list_of(bad) + ": a unit that the distribution makes impossible there, or "
                  "break-points that cannot be in order.";
    return out;
  }
  found.resize(std::min(found.size(), static_cast<std::size_t>(std::max(1, o.n_finished))));
  c.set_accuracy(o.first_points, normals);
  for (auto& f : found) {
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
  double level_off = s.hold_limits(best.u, seed, limits);
  s.measure(best.u);
  std::vector<double> first = best.u;  // the estimates of the last pair of computations: best.u holds the second ones
  // The result is judged with the second derivatives at its own estimates.
  bool judged = false;
  const auto judge = [&] {
    if (std::isfinite(best.value) && s.limits_moved(best.u, seed + 1, 2.0 * level_off)) best.settled = false;
    s.measure(best.u);
    if (!exact) out.numerical_error = search::moved(first, best.u, s.standard_errors());
    judged = true;
  };
  for (int passes = 0;;) {
    c.set_accuracy(points, normals);
    judged = false;
    best = s.run(best.u, seed, 0.005, o.max_rounds);
    if (!std::isfinite(best.value)) break;
    // An entry may reach its limit only now; the search then goes on without it.
    if (passes < 5) {
      level_off = s.hold_limits(best.u, seed, limits);
      if (limits) {
        s.measure(best.u);
        ++passes;
        continue;
      }
    }
    if (exact) break;
    first = best.u;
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

  if (!judged) judge();
  out.estimate = best.u;
  out.standard_error = s.standard_errors();
  out.log_likelihood = -c.value(search::view(best.u));
  out.n_points = histories ? normals : points;
  out.rounds = s.rounds();
  out.subjects = c.reports();
  double least = 1.0;
  for (int g = 0; g < c.n_subjects() && !histories; ++g) {
    const double share = out.subjects[static_cast<std::size_t>(g)].effective_share;
    least = std::min(least, share);
    if (share * points < o.min_effective_points) out.doubtful.push_back(g);
  }
  out.log_likelihood_error = detail_break_point_fit::numerical_error(c);
  for (std::size_t a = 0; a < out.standard_error.size() && s.measured(); ++a)
    if (!std::isfinite(out.standard_error[a])) (s.held(a) ? out.at_limit : out.undetermined).push_back(static_cast<int>(a));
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

}  // namespace laplace::engine
