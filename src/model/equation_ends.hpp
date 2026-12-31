// Directions in which the coefficients of an equation of a hyperparameter go to infinity, while some levels stay finite.
#pragma once

#include <laplace/dense/dense.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <vector>

namespace laplace::model::detail_fit {

// The standard deviation of a group of levels can go to zero, or another hyperparameter to the end of its domain there.
// Then the criterion is flat along a direction of the coefficients: with a constant and a difference both go to infinity
// and their sum, that of the other group, stays finite. So the ends are directions d and not coordinates.

using numbers = std::vector<double>;

// The rows w of an equation (levels by p, by rows) and the block H (p by p) of the second derivative of the criterion in its
// coefficients. The directions d, scaled so that the largest |w'd| is 1, with d'Hd below `limit`, from the eigenvectors of
// H d = lambda M d, M the mean of w w'.
inline std::vector<numbers> flat_directions_of_equation(const numbers& rows, std::size_t p, const numbers& h, double limit) {
  if (p == 0 || rows.empty() || rows.size() % p != 0 || h.size() != p * p) return {};
  const std::size_t n = rows.size() / p;
  numbers s(p, 0.0);
  for (std::size_t g = 0; g < n; ++g)
    for (std::size_t c = 0; c < p; ++c) s[c] = std::max(s[c], std::abs(rows[g * p + c]));
  for (const double sc : s)
    if (!(sc > 0.0)) return {};

  using matrix = Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace>;
  using vector = Kokkos::View<double*, Kokkos::HostSpace>;
  matrix A("laplace::model::equation_ends_a", p, p), M("laplace::model::equation_ends_m", p, p);
  for (std::size_t a = 0; a < p; ++a)
    for (std::size_t b = 0; b < p; ++b) {
      double m = 0.0;
      for (std::size_t g = 0; g < n; ++g) m += rows[g * p + a] * rows[g * p + b];
      M(a, b) = m / (static_cast<double>(n) * s[a] * s[b]);
      A(a, b) = 0.5 * (h[a * p + b] + h[b * p + a]) / (s[a] * s[b]);
    }
  vector values("laplace::model::equation_ends_w", p);
  matrix vectors("laplace::model::equation_ends_v", p, p);
  if (!dense::generalized_symmetric_eigen_decomposition(A, M, values, vectors).success) return {};

  const auto max_move = [&](const numbers& d) {
    double r = 0.0;
    for (std::size_t g = 0; g < n; ++g) {
      double dot = 0.0;
      for (std::size_t c = 0; c < p; ++c) dot += rows[g * p + c] * d[c];
      r = std::max(r, std::abs(dot));
    }
    return r;
  };

  std::vector<numbers> kept;
  for (std::size_t k = 0; k < p; ++k) {
    numbers d(p);
    for (std::size_t a = 0; a < p; ++a) d[a] = vectors(a, k) / s[a];
    const double r = max_move(d);
    if (!(r > 0.0)) continue;
    for (double& x : d) x /= r;
    // generalized_symmetric_eigen_decomposition normalizes to V' M V = I, so v' A v = values(k) and d' H d = values(k) / (r * r)
    if (values(k) / (r * r) < limit) kept.push_back(std::move(d));
  }
  if (kept.empty()) return kept;

  std::vector<std::size_t> still;
  for (std::size_t g = 0; g < n; ++g) {
    bool stays = true;
    for (const numbers& d : kept) {
      double dot = 0.0;
      for (std::size_t c = 0; c < p; ++c) dot += rows[g * p + c] * d[c];
      if (!(std::abs(dot) < 0.05)) {
        stays = false;
        break;
      }
    }
    if (stays) still.push_back(g);
  }

  vector gw("laplace::model::equation_ends_gw", p);
  matrix gv("laplace::model::equation_ends_gv", p, p);
  bool project = false;
  if (!still.empty()) {
    matrix G("laplace::model::equation_ends_g", p, p);
    for (const std::size_t g : still)
      for (std::size_t a = 0; a < p; ++a)
        for (std::size_t b = 0; b < p; ++b) G(a, b) += (rows[g * p + a] * rows[g * p + b]) / (s[a] * s[b]);
    project = dense::symmetric_eigen_decomposition(G, gw, gv).success && gw(p - 1) > 0.0;
  }

  std::vector<numbers> cleaned;
  for (numbers& d : kept) {
    numbers e(p);
    double norm_before = 0.0;
    for (std::size_t a = 0; a < p; ++a) {
      e[a] = d[a] * s[a];
      norm_before += e[a] * e[a];
    }
    norm_before = std::sqrt(norm_before);
    if (project) {
      const double cut = 1e-10 * gw(p - 1);
      for (std::size_t k = 0; k < p; ++k) {
        if (!(gw(k) > cut)) continue;
        double proj = 0.0;
        for (std::size_t a = 0; a < p; ++a) proj += gv(a, k) * e[a];
        for (std::size_t a = 0; a < p; ++a) e[a] -= proj * gv(a, k);
      }
    }
    double norm_after = 0.0, max_e = 0.0;
    for (const double x : e) {
      norm_after += x * x;
      max_e = std::max(max_e, std::abs(x));
    }
    norm_after = std::sqrt(norm_after);
    if (!(norm_after >= 0.5 * norm_before) || !(max_e > 0.0)) continue;
    for (std::size_t a = 0; a < p; ++a) d[a] = std::abs(e[a]) < 1e-9 * max_e ? 0.0 : e[a] / s[a];
    const double r = max_move(d);
    if (!(r > 0.0)) continue;
    for (double& x : d) x /= r;
    cleaned.push_back(std::move(d));
  }
  return cleaned;
}

// The combination d of the directions that moves every level that they move by -1, by least squares; none when there is no
// such combination (largest residual above 1e-6).
inline std::optional<numbers> common_direction(const numbers& rows, std::size_t p, const std::vector<numbers>& directions) {
  if (p == 0 || directions.empty() || rows.empty() || rows.size() % p != 0) return std::nullopt;
  const std::size_t n = rows.size() / p, q = directions.size();
  std::vector<numbers> wd(n, numbers(q, 0.0));
  std::vector<std::size_t> moving;
  for (std::size_t g = 0; g < n; ++g) {
    bool moves = false;
    for (std::size_t k = 0; k < q; ++k) {
      double dot = 0.0;
      for (std::size_t c = 0; c < p; ++c) dot += rows[g * p + c] * directions[k][c];
      wd[g][k] = dot;
      if (std::abs(dot) > 1e-6) moves = true;
    }
    if (moves) moving.push_back(g);
  }
  if (moving.empty()) return std::nullopt;

  using matrix = Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace>;
  matrix N("laplace::model::common_direction_n", q, q), L("laplace::model::common_direction_l", q, q);
  matrix rhs("laplace::model::common_direction_rhs", q, 1);
  double trace = 0.0;
  for (std::size_t a = 0; a < q; ++a) {
    double r = 0.0;
    for (const std::size_t g : moving) r -= wd[g][a];
    rhs(a, 0) = r;
    for (std::size_t b = 0; b <= a; ++b) {
      double dot = 0.0;
      for (const std::size_t g : moving) dot += wd[g][a] * wd[g][b];
      N(a, b) = N(b, a) = dot;
    }
    trace += N(a, a);
  }
  const double bump = 1e-12 * (trace / static_cast<double>(q));
  for (std::size_t a = 0; a < q; ++a) N(a, a) += bump;
  if (!dense::cholesky_decomposition(N, L).success || !dense::cholesky_solve(L, rhs).success) return std::nullopt;

  for (const std::size_t g : moving) {
    double pred = 0.0;
    for (std::size_t k = 0; k < q; ++k) pred += wd[g][k] * rhs(k, 0);
    if (!(std::abs(pred + 1.0) <= 1e-6)) return std::nullopt;
  }

  numbers d(p, 0.0);
  for (std::size_t k = 0; k < q; ++k)
    for (std::size_t a = 0; a < p; ++a) d[a] += rhs(k, 0) * directions[k][a];
  return d;
}

struct equation_end {
  int block = 0, hyperparameter = 0;
  int left_out = 0;    // the coordinate of u that has no row in the covariance matrix for it
  int sign = 0;        // 1 or -1: where the hyperparameter goes, on its free scale; 0: up for some levels and down for others
  numbers direction;   // in u, 0 for the numbers that do not move
};

// whether v'u is not finite there; v in u
inline bool reaches_end(const std::vector<numbers>& directions, const numbers& v) {
  for (const numbers& d : directions) {
    double sum = 0.0, abs_sum = 0.0;
    for (std::size_t a = 0; a < d.size() && a < v.size(); ++a) {
      sum += d[a] * v[a];
      abs_sum += std::abs(d[a] * v[a]);
    }
    if (std::abs(sum) > 1e-9 * abs_sum) return true;
  }
  return false;
}

inline bool reaches_end(const std::vector<numbers>& directions, std::size_t a) {
  for (const numbers& d : directions)
    if (a < d.size() && d[a] != 0.0) return true;
  return false;
}

}  // namespace laplace::model::detail_fit
