#pragma once

#include "fit_setup.hpp"

#include <laplace/optimizers/newton.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace laplace::model::detail_fit {

// The estimates that a search leaves on their way to infinity, as when an explanatory variable separates the zeros and the
// ones of a Bernoulli response. There the part of the function still to be gained falls like exp(-c t), so that a Newton step
// keeps the length 1/c and each one takes the expected gain to about exp(-1) = 0.37 of the one before, in any units. Around
// a minimum with a positive definite second derivative the gain falls to almost nothing in one step.

// Newton steps from the end of a search.
struct tail_of_search {
  // (1/2) g' H^-1 g at the end of the search and after one and two steps; NaN: not computed.
  std::array<double, 3> decrement{};
  std::vector<infinite_estimate> infinite;
};

inline constexpr double tail_decrement_ratio = 0.1;
inline constexpr double tail_step_ratio = 0.8;
inline constexpr double tail_step_share = 1e-6;
// The standard error of such a coefficient grows like exp(c t / 2), by exp(1/2) = 1.65 at each step. Where the function flattens
// along another coordinate the gain falls in the same way, and the steps of a finite coefficient are rounding, of any size
// beside one near zero; its standard error stays as it is.
inline constexpr double tail_error_ratio = 1.3;
// After a search that ended at the rounding, the gains are noise (about 1e-30 on 300 rows) and their ratios say nothing. The
// steps tell: on the way to infinity a step is a sizable part of its coordinate, and in noise about 1e-15 of it.
inline constexpr double tail_smallest_decrement = 1e-28;
inline constexpr double tail_smallest_step = 1e-10;

// The last two decrements of a search, read from its trace. Where the last one is less than a tenth of the one before, the
// search ended as around a minimum, and no coefficient is on its way to infinity.
class decrement_watch {
 public:
  optimizers::optimizer_trace around(optimizers::optimizer_trace trace) {
    return [this, inner = std::move(trace)](const optimizers::optimizer_trace_point& p) {
      if (p.iteration == 0) {
        previous_ = nan;
      } else {
        previous_ = last_;
      }
      last_ = p.decrement;
      return inner ? inner(p) : optimizers::optimizer_request::proceed;
    };
  }
  bool may_go_on() const { return !(last_ <= tail_decrement_ratio * previous_); }

 private:
  double previous_ = nan, last_ = nan;
};

inline double curvature_diagonal(const optimizers::dense_curvature_matrix& H, int j) { return H(j, j); }

inline double curvature_diagonal(const optimizers::sparse_curvature_matrix& H, int j) {
  return H.values[static_cast<std::size_t>(H.col_ptr[static_cast<std::size_t>(j)])];
}

// `evaluate(x, g, H)` writes the gradient and the exact second derivative at x, and returns the value.
template <class Curvature, class Evaluate>
tail_of_search tail_after_search(const optimizers::optimizer_point& end, Evaluate&& evaluate) {
  tail_of_search out;
  out.decrement.fill(std::numeric_limits<double>::quiet_NaN());
  const int n = static_cast<int>(end.extent(0));
  if (n == 0) return out;

  optimizers::optimizer_vector x("laplace::model::tail_after_search::x", n);
  Kokkos::deep_copy(x, end);
  optimizers::optimizer_vector g("laplace::model::tail_after_search::g", n);
  optimizers::optimizer_vector d("laplace::model::tail_after_search::d", n);
  optimizers::optimizer_vector before("laplace::model::tail_after_search::before", n);
  Curvature H("laplace::model::tail_after_search::H", n, n);
  using solver_type = typename optimizers::curvature_solver_for<Curvature>::type;
  solver_type solvers[2]{solver_type(n), solver_type(n)};  // of this point and of the one before

  for (int k = 0; k < 3; ++k) {
    const double f = evaluate(x, g, H);
    if (!std::isfinite(f)) return out;
    solver_type& solver = solvers[k % 2];
    if (solver.factorize(H) != optimizers::curvature_factorization::positive_definite || !solver.newton_direction(g, d))
      return out;
    double gd = 0.0, largest_step = 0.0, largest_coordinate = 0.0;
    for (int j = 0; j < n; ++j) {
      gd += g(j) * d(j);
      largest_step = std::max(largest_step, std::abs(d(j)));
      largest_coordinate = std::max(largest_coordinate, std::abs(x(j)));
    }
    out.decrement[static_cast<std::size_t>(k)] = -0.5 * gd;
    if (!(out.decrement[static_cast<std::size_t>(k)] > tail_smallest_decrement) ||
        !(largest_step > tail_smallest_step * largest_coordinate))
      return out;
    if (k > 0 && !(out.decrement[static_cast<std::size_t>(k)] >
                   tail_decrement_ratio * out.decrement[static_cast<std::size_t>(k - 1)]))
      return out;
    if (k == 2) {
      std::vector<double> share(static_cast<std::size_t>(n), 0.0);
      double largest = 0.0;
      for (int j = 0; j < n; ++j) {
        const double s = d(j);
        share[static_cast<std::size_t>(j)] = s * s * curvature_diagonal(H, j);
        largest = std::max(largest, share[static_cast<std::size_t>(j)]);
      }
      for (int j = 0; j < n; ++j) {
        const double s = d(j), b = before(j);
        if (std::abs(s) > tail_step_ratio * std::abs(b) && std::abs(s) > tail_smallest_step * std::abs(x(j)) &&
            share[static_cast<std::size_t>(j)] > tail_step_share * largest) {
          out.infinite.push_back({.coordinate = j, .direction = s > 0.0 ? 1 : -1});
        }
      }
      const auto variance = [&](solver_type& at, int j) {
        Kokkos::deep_copy(g, 0.0);
        g(j) = 1.0;
        return at.newton_direction(g, d) ? -d(j) : std::numeric_limits<double>::quiet_NaN();  // minus a column of the inverse
      };
      std::erase_if(out.infinite, [&](const infinite_estimate& e) {
        return !(variance(solver, e.coordinate) > tail_error_ratio * tail_error_ratio * variance(solvers[1], e.coordinate));
      });
      return out;
    }
    Kokkos::deep_copy(before, d);
    for (int j = 0; j < n; ++j) x(j) += d(j);
  }
  return out;
}

}  // namespace laplace::model::detail_fit
