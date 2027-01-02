// Hyperparameters that go to the end of their domain during the search over a marginal criterion, where the criterion is an
// exponential in them and its second derivative is rounding. Host code: what Newton's method reads there in its place.
#pragma once

#include <laplace/optimizers/objective.hpp>
#include <laplace/optimizers/stop_request.hpp>

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_marginal_laplace
 * \brief An outer coordinate on its way to infinity, where the criterion is \f$a + b\,e^{-r |u|}\f$ along it.
 *
 * Such as the logarithm of the strength of a smooth without effect (\f$r = 1\f$), or of a standard deviation whose estimate is
 * 0 (\f$r = 2\f$).
 */
struct exponential_end {
  int index = 0;       ///< the coordinate
  double rate = 0.0;   ///< \f$r\f$, positive
  double slope = 0.0;  ///< the derivative of the criterion along the coordinate at the point reported
  /// \brief What the criterion still has to fall along the coordinate, \f$|V'| / r\f$.
  double left() const { return std::abs(slope) / rate; }
  /// \brief The second derivative of the exponential, \f$r |V'|\f$.
  double curvature() const { return rate * std::abs(slope); }
};

namespace detail_exponential_end {

inline constexpr double largest = 0.01;       // of V'' (or of |V'|), in units of the log-likelihood: a coordinate nearer is not at its end
inline constexpr double least_rate = 0.4, largest_rate = 8.0;
inline constexpr double same_rate = 0.2;      // relative difference of the rates at two points that are the same rate
inline constexpr double largest_coupling = 0.05;

inline bool is_rate(double r) { return r > least_rate && r < largest_rate; }  // false for NaN

// What the exponential says of V' at `way` from a point where it was `slope`, beside the `found` one. Where both are below the
// tolerance their difference is rounding and the exponential is right; elsewhere a factor of 2 between them says that it is not.
struct slope_check {
  bool holds = true;
  double slope = 0.0;
};
inline slope_check check_slope(const exponential_end& before, double way, double found, double tolerance) {
  const double said = before.slope * std::exp(-before.rate * way);
  const double ratio = found / said;
  if (ratio >= 0.5 && ratio <= 2.0) return {true, found};
  const bool rounding = std::abs(said) <= tolerance * before.rate && std::abs(found - said) <= tolerance * before.rate;
  return {rounding, said};
}

}  // namespace detail_exponential_end

/**
 * \ingroup engine_marginal_laplace
 * \brief The marginal criterion as Newton's method reads it, with the hyperparameters that go to infinity read from the gradient.
 *
 * Towards infinity \f$V = a + b\,e^{-r|u|}\f$ along a hyperparameter \f$u\f$: \f$V'' = r\,|V'|\f$, and the Newton step is
 * \f$1 / r\f$ at every point. The rounding of \f$V''\f$ grows about as \f$e^{2 r |u|}\f$, that of \f$V'\f$ much later, so that a
 * search stalls before it has reached its tolerance, or follows the rounding.
 *
 * A coordinate with a finite `max_component_step()` has an end at a point of the search when
 * - \f$0 < V'' < 0.01\f$, and \f$r = V'' / |V'|\f$ is between 0.4 and 8 and within 20 per cent of its value at the point before;
 * - \f$V'\f$ has kept its sign, and the step went down it;
 * - it is almost free of the others: \f$\sum_b H_{ab}^2 / (V'' |H_{bb}|) < 0.05\f$.
 *
 * Near a minimum \f$V'\f$ goes to 0 and \f$V''\f$ does not, so that \f$r\f$ is not the same at two points. From then on the
 * optimizer receives \f$r |V'| / 2\f$ on the diagonal and 0 beside it. Its step is \f$2 / r\f$ and its decrement
 * \f$|V'| / r\f$, which is all that \f$V\f$ has left along the coordinate. Below half the tolerance, shared among the ends, the
 * coordinate is held: its derivative is given as 0. Its own Hessian is read again when \f$V'\f$ is not within a factor of 2
 * of the exponential, unless the difference is below the tolerance.
 *
 * At a point without an end the objective is the criterion, bit for bit.
 * \tparam C A criterion that is an optimizers::curvature_objective and an optimizers::component_step_objective.
 * \see fit_marginal()
 */
template <class C>
class exponential_end_reader {
 public:
  using curvature_type = optimizers::dense_curvature_matrix;

  /// \brief Reads `criterion`, which must outlive the reader, for a search with this tolerance on the decrement.
  exponential_end_reader(C& criterion, double tolerance) : c_(criterion), tolerance_(tolerance) {}

  /// \brief The criterion.
  double value(const optimizers::optimizer_point& u) { return c_.value(u); }
  /// \brief The criterion and its gradient, as they are.
  double value_gradient(const optimizers::optimizer_point& u, const optimizers::optimizer_vector& g) { return c_.value_gradient(u, g); }
  /// \brief The bound of the criterion on one step.
  double max_component_step(int a) const { return c_.max_component_step(a); }
  /// \brief Whether the criterion was asked to stop.
  bool stop_requested() const
    requires optimizers::stoppable_objective<C>
  {
    return c_.stop_requested();
  }
  /// \brief The criterion, its gradient and its Hessian at the next point of the search, with the ends read from the gradient.
  double value_gradient_curvature(const optimizers::optimizer_point& u, const optimizers::optimizer_vector& g, curvature_type& H) {
    const double f = c_.value_gradient_curvature(u, g, H);
    if (!std::isfinite(f)) return f;
    const int n = static_cast<int>(u.extent(0));
    const bool first = before_.empty();
    if (first) before_.resize(static_cast<std::size_t>(n));
    ends_.clear();
    for (int a = 0; a < n; ++a) {
      coordinate& b = before_[static_cast<std::size_t>(a)];
      const double ratio = H(a, a) / std::abs(g(a)), way = std::abs(u(a) - b.u);
      if (b.end_rate > 0.0) {
        const auto now = detail_exponential_end::check_slope({a, b.end_rate, b.slope}, way, g(a), tolerance_);
        if (now.holds) g(a) = now.slope;
        else b.end_rate = 0.0;
      } else if (!first && std::isfinite(c_.max_component_step(a)) && begins(b, a, u(a), g(a), ratio, H)) {
        b.end_rate = ratio;
      }
      b.u = u(a), b.slope = g(a), b.ratio = ratio;
      if (b.end_rate > 0.0) ends_.push_back({a, b.end_rate, g(a)});
    }
    for (const exponential_end& e : ends_) {
      for (int b = 0; b < n; ++b) H(e.index, b) = H(b, e.index) = 0.0;
      H(e.index, e.index) = 0.5 * e.curvature();
      if (e.left() <= 0.5 * tolerance_ / static_cast<double>(ends_.size())) g(e.index) = 0.0;
    }
    return f;
  }
  /// \brief The ends at the last point where value_gradient_curvature() was finite, by index.
  const std::vector<exponential_end>& ends() const { return ends_; }

 private:
  struct coordinate {
    double u = 0.0, slope = 0.0, ratio = std::numeric_limits<double>::quiet_NaN();
    double end_rate = 0.0;  // 0: not at its end
  };

  static bool begins(const coordinate& before, int a, double u, double slope, double ratio, const curvature_type& H) {
    using namespace detail_exponential_end;
    const double curvature = H(a, a);
    const bool falls = slope * before.slope > 0.0 && (u - before.u) * slope < 0.0;
    if (!falls || !(curvature > 0.0 && curvature < largest) || !is_rate(ratio) || !(std::abs(ratio / before.ratio - 1.0) < same_rate))
      return false;
    double coupling = 0.0;
    for (int b = 0; b < static_cast<int>(H.extent(0)); ++b)
      if (b != a) coupling += H(a, b) * H(a, b) / (curvature * std::abs(H(b, b)));
    return coupling < largest_coupling;
  }

  C& c_;
  double tolerance_;
  std::vector<coordinate> before_;  // the last finite point
  std::vector<exponential_end> ends_;
};

}  // namespace laplace::engine
