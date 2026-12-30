// The quantiles of a law averaged over the Gaussian law of its parameters (predictive_quantile.hpp).
//
// The mean of F(q) is an integral over the directions in which the parameters vary, turned so that the first follows the
// gradient of F: F changes mostly along it, and a trapezoid takes it; the others have few points. Every row starts from a
// coarse rule and goes on to finer ones until two agree. The values tried are quantiles of the law itself, so they are in its
// support, whole for counts, and fall exactly on its points of mass.
#include "predictive_quantile.hpp"

#include "effect_spread.hpp"
#include "../engine_map.hpp"

#include <laplace/math/normal.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <utility>

namespace laplace::model::detail_fit {

namespace {

constexpr double infinite = std::numeric_limits<double>::infinity();
constexpr std::size_t most_points = 50000;       // of a rule
constexpr std::size_t most_evaluations = 1000000;  // in one call of the law
constexpr double agreement = 1e-4;               // of two rules, relative to the smaller tail
constexpr int most_steps = 100;                  // of the search with one rule

const char* const too_uncertain = "the parameters of the row are too uncertain for the integral over them";
const char* const outside = "the uncertainty of the parameters reaches values outside their domain";

// ---- rules for the mean of a function of independent standard Gaussian numbers

struct gaussian_rule {
  std::size_t dimension = 0;
  numbers point;   // by rows
  numbers weight;  // their sum is 1; empty: the rule would have too many points
};

void normalize(numbers& weight) {
  const double sum = std::accumulate(weight.begin(), weight.end(), 0.0);
  for (double& w : weight) w /= sum;
}

// The error falls faster than any power of the step for a smooth function.
gaussian_rule trapezoid(double step) {
  gaussian_rule out{.dimension = 1};
  const int half = static_cast<int>(std::floor(8.5 / step));
  for (int k = -half; k <= half; ++k) {
    out.point.push_back(step * k);
    out.weight.push_back(std::exp(-0.5 * step * k * step * k));
  }
  normalize(out.weight);
  return out;
}

// The Gauss-Hermite rule of n points, n odd: the zeros of the orthonormal polynomial of degree n.
gaussian_rule hermite(int n) {
  // the polynomial at x, and in `squares` the sum of the squares of those of lower degree
  const auto polynomial = [n](double x, double& squares) {
    double before = 0.0, now = 1.0;
    squares = 0.0;
    for (int k = 0; k < n; ++k) {
      squares += now * now;
      const double next = (x * now - std::sqrt(static_cast<double>(k)) * before) / std::sqrt(k + 1.0);
      before = now, now = next;
    }
    return now;
  };
  double squares = 0.0;
  numbers positive;
  constexpr double step = 0.05;
  for (double a = step; a < 2.0 * std::sqrt(static_cast<double>(n)) + 1.0; a += step) {
    double low = a, high = a + step;
    const double at_low = polynomial(low, squares);
    if (at_low * polynomial(high, squares) > 0.0) continue;
    for (int k = 0; k < 60; ++k) {
      const double middle = 0.5 * (low + high);
      (at_low * polynomial(middle, squares) > 0.0 ? low : high) = middle;
    }
    positive.push_back(high);
  }
  gaussian_rule out{.dimension = 1};
  for (std::size_t k = positive.size(); k-- > 0;) out.point.push_back(-positive[k]);
  out.point.push_back(0.0);
  out.point.insert(out.point.end(), positive.begin(), positive.end());
  for (const double x : out.point) {
    polynomial(x, squares);
    out.weight.push_back(1.0 / squares);
  }
  normalize(out.weight);
  return out;
}

gaussian_rule product(const gaussian_rule& a, const gaussian_rule& b) {
  gaussian_rule out{.dimension = a.dimension + b.dimension};
  if (a.weight.size() * b.weight.size() > most_points) return out;
  for (std::size_t i = 0; i < a.weight.size(); ++i)
    for (std::size_t j = 0; j < b.weight.size(); ++j) {
      const auto at = [](const gaussian_rule& r, std::size_t k) { return r.point.begin() + static_cast<std::ptrdiff_t>(k * r.dimension); };
      out.point.insert(out.point.end(), at(a, i), at(a, i + 1));
      out.point.insert(out.point.end(), at(b, j), at(b, j + 1));
      out.weight.push_back(a.weight[i] * b.weight[j]);
    }
  return out;
}

// Smolyak's sum of products of Gauss-Hermite rules of 1, 3, 5, ... points: exact for polynomials of total degree 2 level + 1.
gaussian_rule sparse(std::size_t d, int level) {
  std::vector<gaussian_rule> one;
  for (int i = 0; i <= level; ++i) one.push_back(hermite(2 * i + 1));
  std::map<numbers, double> merged;  // the rules share the centre, which is exactly 0
  numbers x(d);
  bool fits = true;
  const std::function<void(std::size_t, int, double)> points_of = [&](std::size_t k, int left, double weight) {
    if (k == d) {
      // `left` is level - |i|, and its term has the factor (-1)^left binomial(d - 1, left)
      if (left >= static_cast<int>(d)) return;
      double factor = 1.0;
      for (int j = 1; j <= left; ++j) factor *= -(static_cast<double>(d) - j) / j;
      merged[x] += factor * weight;
      fits = fits && merged.size() <= most_points;
      return;
    }
    for (int i = 0; i <= left && fits; ++i)
      for (std::size_t j = 0; j < one[static_cast<std::size_t>(i)].weight.size(); ++j) {
        x[k] = one[static_cast<std::size_t>(i)].point[j];
        points_of(k + 1, left - i, weight * one[static_cast<std::size_t>(i)].weight[j]);
      }
  };
  points_of(0, level, 1.0);
  gaussian_rule out{.dimension = d};
  if (!fits) return out;
  for (const auto& [at, w] : merged) {
    if (std::abs(w) < 1e-15) continue;
    out.point.insert(out.point.end(), at.begin(), at.end());
    out.weight.push_back(w);
  }
  return out;
}

// The rules for a number of directions, from the coarsest; each is made when it is first asked.
class rule_ladder {
 public:
  // null after the last
  const gaussian_rule* rule(std::size_t rank, std::size_t k) {
    std::vector<gaussian_rule>& made = made_[rank];
    while (made.size() <= k) {
      gaussian_rule next;
      std::size_t& tried = tried_[rank];
      do {
        next = made_at(rank, tried++);
        if (next.dimension == 0) return nullptr;
      } while (next.weight.empty());
      made.push_back(std::move(next));
    }
    return &made[k];
  }

 private:
  // without a dimension after the last, without points when it would have too many
  static gaussian_rule made_at(std::size_t rank, std::size_t k) {
    if (rank == 1) return k <= 8 ? trapezoid(std::ldexp(1.0, -static_cast<int>(k))) : gaussian_rule{};
    constexpr int level[] = {1, 2, 4, 6};
    if (k <= (rank > 3 ? 3u : 2u)) return product(trapezoid(k == 0 ? 1.0 : 0.5), sparse(rank - 1, level[k]));
    // ponytail: with four directions or more the finest rule serves standard errors of links up to about 0.3
    if (rank == 2 && k <= 5) {
      const double step = std::ldexp(1.0, 1 - static_cast<int>(k));
      return product(trapezoid(step), trapezoid(2.0 * step));
    }
    if (rank == 3 && k == 3) return product(trapezoid(0.5), product(trapezoid(0.5), trapezoid(0.5)));
    return {};
  }

  std::map<std::size_t, std::vector<gaussian_rule>> made_;
  std::map<std::size_t, std::size_t> tried_;
};

// ---- the search of one row

struct row_search {
  std::size_t row = 0, rank = 0;
  numbers axes;  // P x rank by rows: the link values at z are `value` + axes z
  std::size_t rule = 0;
  double x = 0.0, q = 0.0;                      // the place on the search line and its quantile
  double low = -infinite, high = infinite;      // the bracket on x
  double q_high = 0.0;                          // the quantile at `high`
  double x_before = 0.0, excess_before = nan;   // of the previous step
  double slope = 1.0;                           // of the excess along x
  double width = infinite;                      // of the bracket three steps ago
  double x_solved = nan;                        // the solution of the previous rule
  bool agreed = false;                          // that solution holds with this rule
  bool inside = true;                           // whether the parameters that gave q are in their domain
  int steps = 0;                                // with this rule

  void next_rule() {
    x_solved = x, ++rule;
    low = -infinite, high = infinite, width = infinite, excess_before = nan, agreed = false, steps = 0;
  }
};

struct tail_means {
  double before = 0.0, up_to = 0.0;  // of the smaller tail, at q- and at q
  double invalid = 0.0;              // the weight of the points outside the domain
};

class search {
 public:
  search(const uncertain_laws& laws, double probability)
      : laws_(laws), p_(probability), upper_(probability > 0.5), tail_(upper_ ? 1.0 - probability : probability),
        x0_(math::Phi_inv(probability)), rows_(static_cast<std::size_t>(laws.units.n_units)), P_(laws.value.size()),
        fields_(rows_ > 0 ? laws.units.data.size() / rows_ : 0) {
    for (const map_description& m : laws.link) map_.push_back(detail_lowering::engine_map(m));
    for (const map_description& m : laws.link) plain_.push_back(m == identity_map());
  }

  predictive_quantiles run() {
    predictive_quantiles out{.value = laws_.operations->unit_quantiles(laws_.law, laws_.units, numbers(rows_, p_)),
                             .because = std::vector<std::string>(rows_)};
    if (!(p_ > 0.0 && p_ < 1.0)) return out;
    std::vector<row_search> active = start(out);
    while (!active.empty()) {
      const std::vector<tail_means> mean = means(active);
      std::vector<row_search> left;
      for (std::size_t i = 0; i < active.size(); ++i) {
        row_search& s = active[i];
        const char* failure = nullptr;
        if (step(s, mean[i], failure)) out.value[s.row] = s.q;
        else if (failure) out.value[s.row] = nan, out.because[s.row] = failure;
        else left.push_back(std::move(s));
      }
      active = std::move(left);
      move(active);
      std::erase_if(active, [&](const row_search& s) {
        if (!std::isnan(s.q)) return false;
        out.value[s.row] = nan, out.because[s.row] = s.inside ? too_uncertain : outside;
        return true;
      });
    }
    return out;
  }

 private:
  // The rows whose parameters vary, at the plain quantile; `out` has the answer of the others.
  std::vector<row_search> start(predictive_quantiles& out) const {
    const numbers slope = laws_.operations->unit_probability_derivatives(laws_.law, laws_.units, out.value);
    std::vector<row_search> all;
    for (std::size_t i = 0; i < rows_; ++i) {
      const auto at = [&](std::size_t k) { return laws_.covariance.begin() + static_cast<std::ptrdiff_t>(k * P_ * P_); };
      numbers v(at(i), at(i + 1));
      bool known = std::ranges::none_of(v, [](double e) { return std::isnan(e); });
      for (std::size_t j = 0; j < P_; ++j) known = known && !std::isnan(laws_.value[j][i] + laws_.units.parameters[i * P_ + j]);
      if (!known || std::isnan(out.value[i])) {
        if (known) out.because[i] = "the law of the row has no quantile at this probability";
        out.value[i] = nan;
        continue;
      }
      v = factor_of(std::move(v), P_);
      std::vector<std::size_t> kept;
      for (std::size_t c = 0; c < P_; ++c)
        if (v[c * P_ + c] > 0.0) kept.push_back(c);
      if (kept.empty()) continue;
      row_search s{.row = i, .rank = kept.size()};
      s.axes.resize(P_ * s.rank);
      for (std::size_t j = 0; j < P_; ++j)
        for (std::size_t c = 0; c < s.rank; ++c) s.axes[j * s.rank + c] = kept[c] <= j ? v[j * P_ + kept[c]] : 0.0;
      turn(s, slope);
      s.x = x0_, s.q = out.value[i];
      all.push_back(std::move(s));
    }
    return all;
  }

  // Turns the axes so that F falls fastest along the first and does not change, to first order, along the others.
  void turn(row_search& s, const numbers& slope) const {
    numbers g(s.rank, 0.0);
    for (std::size_t j = 0; j < P_; ++j) {
      const double d = slope[s.row * P_ + j] * (plain_[j] ? 1.0 : map_[j].inverse_d1(laws_.value[j][s.row]));
      for (std::size_t c = 0; c < s.rank; ++c) g[c] -= d * s.axes[j * s.rank + c];
    }
    const double norm = std::sqrt(std::inner_product(g.begin(), g.end(), g.begin(), 0.0));
    if (!(norm > 0.0 && std::isfinite(norm))) return;
    // Householder's reflection that takes the first axis to -sign g, and then the sign of that axis
    const double sign = g[0] < 0.0 ? -1.0 : 1.0;
    numbers h(s.rank);
    for (std::size_t c = 0; c < s.rank; ++c) h[c] = g[c] / norm;
    h[0] += sign;
    const double square = std::inner_product(h.begin(), h.end(), h.begin(), 0.0);
    for (std::size_t j = 0; j < P_; ++j) {
      double along = 0.0;
      for (std::size_t c = 0; c < s.rank; ++c) along += s.axes[j * s.rank + c] * h[c];
      for (std::size_t c = 0; c < s.rank; ++c) s.axes[j * s.rank + c] -= 2.0 * along / square * h[c];
      s.axes[j * s.rank] *= -sign;
    }
  }

  // Adds to `units` the law of the row of s at the point z; false, and the law at the estimates, outside the domain.
  bool add_law(engine::unit_law_rows& units, const row_search& s, const double* z, std::size_t coordinates) const {
    const std::size_t first = units.parameters.size();
    bool inside = true;
    for (std::size_t j = 0; j < P_ && inside; ++j) {
      double u = 0.0;
      for (std::size_t c = 0; c < coordinates; ++c) u += s.axes[j * s.rank + c] * z[c];
      // a parameter that does not vary keeps its digits
      const double theta = u == 0.0 ? laws_.units.parameters[s.row * P_ + j]
                           : plain_[j] ? laws_.value[j][s.row] + u
                                       : map_[j].inverse(laws_.value[j][s.row] + u);
      inside = u == 0.0 || (theta > laws_.lower[j] && theta < laws_.upper[j]);
      units.parameters.push_back(theta);
    }
    const auto copy = [&](numbers& to, const numbers& from, std::size_t width) {
      const auto at = from.begin() + static_cast<std::ptrdiff_t>(s.row * width);
      to.insert(to.end(), at, at + static_cast<std::ptrdiff_t>(width));
    };
    if (!inside) units.parameters.resize(first), copy(units.parameters, laws_.units.parameters, P_);
    if (fields_ > 0) copy(units.data, laws_.units.data, fields_);
    if (!laws_.units.window.empty()) copy(units.window, laws_.units.window, 2);
    ++units.n_units;
    return inside;
  }

  // The means of the tails at the q of every row, with its rule.
  std::vector<tail_means> means(const std::vector<row_search>& active) {
    std::vector<tail_means> out(active.size());
    for (std::size_t from = 0, to = 0; from < active.size(); from = to) {
      engine::unit_law_rows units;
      numbers response;
      std::vector<char> inside;
      for (; to < active.size() && (to == from || response.size() < most_evaluations); ++to) {
        const row_search& s = active[to];
        const gaussian_rule& r = *ladder_.rule(s.rank, s.rule);
        for (std::size_t k = 0; k < r.weight.size(); ++k) {
          inside.push_back(add_law(units, s, r.point.data() + k * s.rank, s.rank));
          response.push_back(s.q);
        }
      }
      const numbers l = laws_.operations->unit_log_probabilities(laws_.law, units, response);
      std::size_t e = 0;
      for (std::size_t i = from; i < to; ++i) {
        double below_before = 0.0, below = 0.0, above_before = 0.0, above = 0.0, valid = 0.0;
        for (const double w : ladder_.rule(active[i].rank, active[i].rule)->weight) {
          const double* of = l.data() + 4 * e;
          if (!inside[e++] || std::isnan(of[1]) || std::isnan(of[3])) {
            out[i].invalid += std::abs(w);
            continue;
          }
          valid += w;
          below_before += w * std::exp(of[0]), below += w * std::exp(of[1]);
          above_before += w * std::exp(of[2]), above += w * std::exp(of[3]);
        }
        // a law whose two tails do not add to 1 has values without a number, which are above every q here
        double lost = valid - (below + above);
        if (std::abs(lost) < 1e-12) lost = 0.0;
        out[i].before = upper_ ? above_before + lost : below_before;
        out[i].up_to = upper_ ? above + lost : below;
      }
    }
    return out;
  }

  double excess(double tail) const {
    if (tail <= 0.0) return upper_ ? infinite : -infinite;
    if (tail >= 1.0) return upper_ ? -infinite : infinite;
    return (upper_ ? -math::Phi_inv(tail) : math::Phi_inv(tail)) - x0_;
  }
  // whether F is at least p, with the rounding of a sum
  bool reaches(double tail) const { return upper_ ? tail <= tail_ * (1.0 + 1e-12) : tail >= tail_ * (1.0 - 1e-12); }

  // Reads the means at the x of the row: true when its q is the answer. Otherwise the next x, or a failure.
  bool step(row_search& s, const tail_means& m, const char*& failure) {
    if (m.invalid > 1e-9 * tail_) return failure = outside, false;
    const bool reached = reaches(m.up_to), jump = reached && !reaches(m.before);
    // where q has a probability of its own, only the jump over p tells the answer
    const double error = m.before == m.up_to ? std::abs(m.up_to - tail_) : infinite;
    if (s.steps == 0 && s.rule > 0) s.agreed = jump || error <= agreement * tail_;
    const double e = excess(m.up_to);
    if (reached) s.high = s.x, s.q_high = s.q;
    else s.low = s.x;
    bool solved = jump || error <= (s.rule == 0 ? 2e-5 : 1e-8) * tail_;
    if (!solved && s.high - s.low <= 1e-10 * std::max(1.0, std::abs(x0_))) solved = true, s.x = s.high, s.q = s.q_high;
    if (solved) {
      if (s.rule > 0 && (s.agreed || std::abs(s.x - s.x_solved) <= 1e-6)) return true;
      s.next_rule();
      if (!ladder_.rule(s.rank, s.rule)) failure = too_uncertain;
      return false;
    }
    if (++s.steps > most_steps) return failure = too_uncertain, false;

    if (std::isfinite(e) && std::isfinite(s.excess_before) && s.x != s.x_before) {
      const double secant = (e - s.excess_before) / (s.x - s.x_before);
      s.slope = secant >= 1e-3 && secant <= 1e3 ? secant : 1.0;
    }
    double next = std::isfinite(e) ? s.x - std::clamp(e / s.slope, -8.0, 8.0) : s.x + (e < 0.0 ? 2.0 : -2.0);
    const double middle = 0.5 * (s.low + s.high);
    if (std::isfinite(middle)) {
      if (s.steps % 3 == 0) {
        if (s.high - s.low > 0.5 * s.width) next = middle;
        s.width = s.high - s.low;
      }
      if (!(next > s.low && next < s.high)) next = middle;
    }
    s.x_before = s.x, s.excess_before = e, s.x = next;
    return false;
  }

  // The quantiles at the places of the rows on the line: those of the law at the estimates at the probability Phi(x), and
  // beyond the probabilities that a number of double precision keeps, those of a law shifted along the first axis.
  void move(std::vector<row_search>& active) const {
    if (active.empty()) return;
    const double top = std::max(5.0, std::abs(x0_));
    engine::unit_law_rows units;
    numbers probability;
    std::vector<char> inside;
    for (const row_search& s : active) {
      const double x = std::clamp(s.x, std::min(-30.0, x0_), top), shift = s.x - x;
      probability.push_back(x == x0_ ? p_ : math::Phi(x));
      inside.push_back(add_law(units, s, &shift, 1));
    }
    const numbers q = laws_.operations->unit_quantiles(laws_.law, units, probability);
    for (std::size_t i = 0; i < active.size(); ++i) active[i].inside = inside[i], active[i].q = inside[i] ? q[i] : nan;
  }

  const uncertain_laws& laws_;
  double p_;
  bool upper_;  // whether the smaller tail is the upper one
  double tail_, x0_;
  std::size_t rows_, P_, fields_;
  std::vector<bijector::scalar_bijector> map_;
  std::vector<char> plain_;
  rule_ladder ladder_;
};

}  // namespace

predictive_quantiles predictive_quantiles_of(const uncertain_laws& laws, double probability) {
  if (laws.units.n_units == 0) return {};
  return search(laws, probability).run();
}

}  // namespace laplace::model::detail_fit
