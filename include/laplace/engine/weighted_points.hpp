#pragma once

// Points for the integral of a positive function of a few variables: a mixture
// of Student t densities fitted to the function, and draws from it
// (laplace::engine).

#include <laplace/core/config.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/generic_rng.hpp>
#include <laplace/math/incomplete_inverse.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/math/special.hpp>

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <cstdint>

namespace laplace::engine {

/**
 * \ingroup engine_weighted_points
 * \brief Settings of weighted_points_fit().
 */
struct weighted_points_options {
  /// Number of components fitted at each round.
  int n_components = 8;
  /// Number of points drawn at each round.
  int n_draws = 512;
  /// Largest number of rounds.
  int max_rounds = 16;
  /// Rounds made with the whole function (power 1) before stopping.
  int full_rounds = 4;
  /// Expectation-maximization steps of each fit.
  int em_steps = 25;
  /// Share of the draws that comes from the starting density.
  double start_share = 0.1;
  /// Degrees of freedom of every component.
  double dof = 6.0;
  /// Effective number of points asked for before the power of the function grows.
  double needed = 100.0;
};

/**
 * \ingroup engine_weighted_points
 * \brief Result of weighted_points_fit().
 */
struct weighted_points_fit_result {
  /// Components written, 0 when the function was zero at every point.
  int n_components = 0;
  /// Rounds made.
  int rounds = 0;
  /// Power of the function reached: 1 when the mixture was fitted to the function itself.
  double power = 0.0;
  /// Effective share \f$(\sum w)^2 / (n \sum w^2)\f$ of all the points drawn by the fit.
  double effective_share = 0.0;
};

/// \ingroup engine_weighted_points
/// \return Doubles of one component: log weight, log constant, mean, lower Cholesky factor packed by rows.
LAPLACE_HD int weighted_points_component_size(int dim) { return 2 + dim + dim * (dim + 1) / 2; }

/// \ingroup engine_weighted_points
/// \return Largest number of components written by weighted_points_fit().
LAPLACE_HD int weighted_points_mixture_capacity(const weighted_points_options& o) { return 2 * o.n_components; }

/// \ingroup engine_weighted_points
/// \return Doubles of `work` needed by weighted_points_fit().
LAPLACE_HD std::size_t weighted_points_fit_work_size(const weighted_points_options& o, int dim) {
  const std::size_t n = static_cast<std::size_t>(o.n_draws) * static_cast<std::size_t>(o.max_rounds);
  const std::size_t cs = static_cast<std::size_t>(weighted_points_component_size(dim));
  const std::size_t warm = static_cast<std::size_t>(weighted_points_mixture_capacity(o));
  return n * static_cast<std::size_t>(dim + 4) +
         cs * (warm + static_cast<std::size_t>(o.n_components) * static_cast<std::size_t>(o.max_rounds + 1)) +
         static_cast<std::size_t>(o.n_components) * (cs + 2) + static_cast<std::size_t>(dim * (dim + 5));
}

namespace detail_weighted_points {

LAPLACE_HD double log_add(double a, double b) {
  if (a < b) {
    const double t = a;
    a = b;
    b = t;
  }
  if (!(b > -distrib::distrib_infinity)) return a;
  return a + Kokkos::log1p(Kokkos::exp(b - a));
}

LAPLACE_HD bool finite(double v) { return v > -distrib::distrib_infinity && v < distrib::distrib_infinity; }

// Constant of the component from its Cholesky factor.
LAPLACE_HD void set_constant(double* c, int dim, double dof) {
  const double* L = c + 2 + dim;
  double s = 0.0;
  for (int i = 0; i < dim; ++i) s += Kokkos::log(L[i * (i + 1) / 2 + i]);
  c[1] = math::lgamma(0.5 * (dof + dim)) - math::lgamma(0.5 * dof) - 0.5 * dim * Kokkos::log(dof * Kokkos::numbers::pi) - s;
}

// Squared distance |L^-1 (x - mean)|^2; e is scratch of length dim.
LAPLACE_HD double squared_distance(const double* c, int dim, const double* x, double* e) {
  const double* m = c + 2;
  const double* row = m + dim;
  double r2 = 0.0;
  for (int i = 0; i < dim; ++i) {
    double v = x[i] - m[i];
    for (int j = 0; j < i; ++j) v -= row[j] * e[j];
    e[i] = v / row[i];
    r2 += e[i] * e[i];
    row += i + 1;
  }
  return r2;
}

LAPLACE_HD double component_log_density(const double* c, int dim, double dof, const double* x, double* e) {
  return c[1] - 0.5 * (dof + dim) * Kokkos::log1p(squared_distance(c, dim, x, e) / dof);
}

// Log of the sum of the weighted components.
LAPLACE_HD double sum_log_density(const double* comp, int n, int dim, double dof, const double* x, double* e) {
  const int cs = weighted_points_component_size(dim);
  double s = -distrib::distrib_infinity;
  for (int c = 0; c < n; ++c)
    s = log_add(s, comp[c * cs] + component_log_density(comp + c * cs, dim, dof, x, e));
  return s;
}

// Point number r (from 0) of the additive recurrence of dimension dim + 2 with a random shift, turned into a
// draw from start_share * start + (1 - start_share) * mixture.
LAPLACE_HD void draw_point(const double* start, const double* comp, int n, double start_share, int dim, double dof,
                           std::uint64_t seed, int r, double ratio, double* x, double* e) {
  const int cs = weighted_points_component_size(dim);
  distrib::counter_uniform_source src{seed, 0};
  double step = 1.0;
  const auto next = [&]() {
    step *= ratio;
    double u = distrib::open_unit_uniform(src) + static_cast<double>(r + 1) * step;
    u -= Kokkos::floor(u);
    return u < 0x1.0p-53 ? 0x1.0p-53 : (u > 1.0 - 0x1.0p-53 ? 1.0 - 0x1.0p-53 : u);
  };
  double u = next();
  const double* c = start;
  if (n > 0 && u >= start_share) {
    u = (u - start_share) / (1.0 - start_share);
    int k = 0;
    double acc = Kokkos::exp(comp[0]);
    while (k + 1 < n && u >= acc) {
      ++k;
      acc += Kokkos::exp(comp[k * cs]);
    }
    c = comp + k * cs;
  }
  for (int i = 0; i < dim; ++i) e[i] = math::Phi_inv(next());
  const double scale = Kokkos::sqrt(0.5 * dof / math::gamma_p_inv(0.5 * dof, next()));
  const double* row = c + 2 + dim;
  for (int i = 0; i < dim; ++i) {
    double v = 0.0;
    for (int j = 0; j <= i; ++j) v += row[j] * e[j];
    x[i] = c[2 + i] + scale * v;
    row += i + 1;
  }
}

// 1 / g with g the positive root of g^(d + 1) = g + 1, so that successive powers fill [0, 1)^d evenly.
LAPLACE_HD double recurrence_ratio(int d) {
  double g = 2.0;
  for (int i = 0; i < 60; ++i) g = Kokkos::pow(1.0 + g, 1.0 / (d + 1));
  return 1.0 / g;
}

// Lower Cholesky factor in place, packed by rows; false when a pivot is not positive.
LAPLACE_HD bool cholesky(double* a, int dim) {
  for (int i = 0; i < dim; ++i) {
    double* ri = a + i * (i + 1) / 2;
    for (int j = 0; j <= i; ++j) {
      const double* rj = a + j * (j + 1) / 2;
      double v = ri[j];
      for (int k = 0; k < j; ++k) v -= ri[k] * rj[k];
      if (i == j) {
        if (!(v > 0.0)) return false;
        ri[i] = Kokkos::sqrt(v);
      } else {
        ri[j] = v / rj[j];
      }
    }
  }
  return true;
}

}  // namespace detail_weighted_points

/**
 * \ingroup engine_weighted_points
 * \brief Writes the starting density: one Student t with independent scales.
 * \param dim Dimension \f$D\f$.
 * \param mean Centre, length `dim`.
 * \param sd Scales, length `dim`, positive.
 * \param dof Degrees of freedom, the ones of weighted_points_options.
 * \param start Output, weighted_points_component_size() doubles.
 */
LAPLACE_HD void weighted_points_start(int dim, const double* mean, const double* sd, double dof, double* start) {
  start[0] = 0.0;
  double* L = start + 2 + dim;
  for (int i = 0; i < dim; ++i) {
    start[2 + i] = mean[i];
    for (int j = 0; j < i; ++j) *L++ = 0.0;
    *L++ = sd[i];
  }
  detail_weighted_points::set_constant(start, dim, dof);
}

/**
 * \ingroup engine_weighted_points
 * \brief Draws points from \f$g = a\,t_0 + (1 - a)\sum_c \pi_c t_c\f$ and returns \f$\log g\f$ at each.
 *
 * \f$t_0\f$ is `start`, \f$a\f$ is `start_share` and \f$t_c\f$ are the components of the mixture. With
 * `n_components` 0 the points come from `start` alone. The points are those of an additive recurrence with a
 * random shift, so they are the same for the same `seed`.
 *
 * \param o Settings: `start_share` and `dof` are read.
 * \param dim Dimension \f$D\f$.
 * \param start Starting density, from weighted_points_start().
 * \param mixture Components of the mixture.
 * \param n_components Number of components, 0 for none.
 * \param seed Seed of the draws.
 * \param n Number of points.
 * \param x Output, `n * dim` doubles, one point after the other.
 * \param log_g Output, length `n`.
 * \param work Scratch, `dim` doubles.
 */
LAPLACE_HD void weighted_points_draw(const weighted_points_options& o, int dim, const double* start,
                                     const double* mixture, int n_components, std::uint64_t seed, int n, double* x,
                                     double* log_g, double* work) {
  namespace d = detail_weighted_points;
  const double ratio = d::recurrence_ratio(dim + 2);
  const double la = Kokkos::log(o.start_share), lb = Kokkos::log1p(-o.start_share);
  for (int r = 0; r < n; ++r) {
    double* xr = x + static_cast<std::size_t>(r) * static_cast<std::size_t>(dim);
    d::draw_point(start, mixture, n_components, o.start_share, dim, o.dof, seed, r, ratio, xr, work);
    const double l0 = d::component_log_density(start, dim, o.dof, xr, work);
    log_g[r] = n_components == 0
                   ? l0
                   : d::log_add(la + l0, lb + d::sum_log_density(mixture, n_components, dim, o.dof, xr, work));
  }
}

/**
 * \ingroup engine_weighted_points
 * \brief Fits a mixture of Student t densities to a positive function \f$f\f$ of `dim` variables.
 *
 * Rounds of `n_draws` points. The first round draws from `start`, or from the mixture already in `mixture` when
 * `n_warm` is positive (a fit made at nearby parameters). Every point of every round is kept, with weight
 * \f$t_0^{1-a} f^{a}\f$ over the average density of all the rounds so far; the power \f$a\f$ is the
 * largest one that leaves an effective number of points of at least `needed`, and it never decreases. A
 * mixture is fitted to the weighted points by expectation-maximization, and the next round draws from it.
 * The largest weights are cut to the value of the one of rank \f$\max(8, n/40)\f$ in the fit only. The result
 * is the average of the last two mixtures.
 *
 * \param o Settings.
 * \param dim Dimension \f$D\f$.
 * \param log_f Callable `double(const double* x)`: \f$\log f\f$, minus infinity where \f$f = 0\f$.
 * \param start Starting density, from weighted_points_start().
 * \param seed Seed of the draws.
 * \param n_warm Components already in `mixture`, 0 for none.
 * \param mixture Input when `n_warm > 0` and output: weighted_points_mixture_capacity() components.
 * \param work Scratch, weighted_points_fit_work_size() doubles.
 */
template <class LogF>
LAPLACE_HD weighted_points_fit_result weighted_points_fit(const weighted_points_options& o, int dim, const LogF& log_f,
                                                          const double* start, std::uint64_t seed, int n_warm,
                                                          double* mixture, double* work) {
  namespace d = detail_weighted_points;
  const double inf = distrib::distrib_infinity;
  const int J = o.n_components, cs = weighted_points_component_size(dim), np = dim * (dim + 1) / 2;
  const std::size_t cap = static_cast<std::size_t>(o.n_draws) * static_cast<std::size_t>(o.max_rounds);
  double* X = work;
  double* log_v = X + cap * static_cast<std::size_t>(dim);  // log f
  double* log_0 = log_v + cap;                              // log of the starting density
  double* log_m = log_0 + cap;                              // log of the sum over the rounds of their mixtures
  double* W = log_m + cap;
  double* comps = W + cap;                                  // the warm mixture, then J components a round
  double* acc = comps + static_cast<std::size_t>(cs) *
                            static_cast<std::size_t>(weighted_points_mixture_capacity(o) + J * (o.max_rounds + 1));
  double* lr = acc + static_cast<std::size_t>(cs) * static_cast<std::size_t>(J);
  double* dist = lr + J;
  double* m0 = dist + J;
  double* S0 = m0 + dim;
  double* e = S0 + np;
  double* S = e + dim;

  weighted_points_fit_result res;
  const double ratio = d::recurrence_ratio(dim + 2);
  for (int i = 0; i < n_warm * cs; ++i) comps[i] = mixture[i];
  double* cur = comps;  // the mixture the round draws from
  int n_cur = n_warm, full = 0;
  double* next = comps + n_warm * cs;
  double* prev = nullptr;
  int n_prev = 0, n_mix = 0;  // rounds that had a mixture
  std::size_t n = 0;
  double power = 0.0;
  for (int round = 0; round < o.max_rounds; ++round) {
    if (n_cur > 0) {
      ++n_mix;
      for (std::size_t r = 0; r < n; ++r)
        log_m[r] = d::log_add(log_m[r], d::sum_log_density(cur, n_cur, dim, o.dof, X + r * dim, e));
    }
    for (int r = 0; r < o.n_draws; ++r, ++n) {
      double* x = X + n * dim;
      d::draw_point(start, cur, n_cur, o.start_share, dim, o.dof, seed + static_cast<std::uint64_t>(round) + 1, r, ratio,
                    x, e);
      log_v[n] = log_f(static_cast<const double*>(x));
      log_0[n] = d::component_log_density(start, dim, o.dof, x, e);
      log_m[n] = -inf;
      for (double* c = comps; c < next; c += cs)
        log_m[n] = d::log_add(log_m[n], c[0] + d::component_log_density(c, dim, o.dof, x, e));
    }
    res.rounds = round + 1;
    // Average density of the rounds: the start has share 1 in a round without a mixture.
    const double a0 = Kokkos::log(((round + 1 - n_mix) + n_mix * o.start_share) / (round + 1));
    const double a1 = Kokkos::log((1.0 - o.start_share) / (round + 1));
    const auto weigh = [&](double a) {
      double top = -inf;
      for (std::size_t r = 0; r < n; ++r) {
        W[r] = d::finite(log_v[r])
                   ? log_0[r] + a * (log_v[r] - log_0[r]) - d::log_add(a0 + log_0[r], a1 + log_m[r])
                   : -inf;
        if (W[r] > top) top = W[r];
      }
      double s1 = 0.0, s2 = 0.0;
      for (std::size_t r = 0; r < n; ++r) {
        W[r] = Kokkos::exp(W[r] - top);
        s1 += W[r];
        s2 += W[r] * W[r];
      }
      return s2 > 0.0 ? s1 * s1 / s2 : 0.0;
    };
    double ess = weigh(1.0);
    if (ess >= o.needed) {
      power = 1.0;
    } else {
      double lo = 0.0, hi = 1.0;
      for (int i = 0; i < 30; ++i) {
        const double c = 0.5 * (lo + hi);
        if (weigh(c) >= o.needed) lo = c;
        else hi = c;
      }
      if (lo > power) power = lo;
      ess = weigh(power);
    }
    if (!(ess > 0.0)) break;
    res.power = power;
    res.effective_share = ess / static_cast<double>(n);
    // Cut the largest weights, for the fit only: the value of rank max(8, n / 40), by bisection on its logarithm.
    const std::size_t rank = n / 40 > 8 ? n / 40 : 8;
    double lo = -40.0, hi = 0.0;
    for (int i = 0; i < 40; ++i) {
      const double c = 0.5 * (lo + hi), t = Kokkos::exp(c);
      std::size_t above = 0;
      for (std::size_t r = 0; r < n; ++r) above += W[r] >= t ? 1 : 0;
      if (above >= rank) lo = c;
      else hi = c;
    }
    const double cut = Kokkos::exp(lo);
    double s1 = 0.0, s2 = 0.0;
    for (std::size_t r = 0; r < n; ++r) {
      if (W[r] > cut) W[r] = cut;
      s1 += W[r];
      s2 += W[r] * W[r];
    }
    const double n_eff = s1 * s1 / s2;
    for (int i = 0; i < dim; ++i) m0[i] = 0.0;
    for (std::size_t r = 0; r < n; ++r) {
      W[r] /= s1;
      for (int i = 0; i < dim; ++i) m0[i] += W[r] * X[r * dim + i];
    }
    for (int i = 0; i < np; ++i) S0[i] = 0.0;
    for (std::size_t r = 0; r < n; ++r) {
      if (!(W[r] > 0.0)) continue;
      const double* x = X + r * dim;
      for (int i = 0, k = 0; i < dim; ++i)
        for (int j = 0; j <= i; ++j, ++k) S0[k] += W[r] * (x[i] - m0[i]) * (x[j] - m0[j]);
    }
    for (int i = 0; i < dim; ++i) S0[i * (i + 1) / 2 + i] *= 1.0 + 1e-8;
    // Start of the fit: J points taken at equal steps of the cumulated weight, half the overall covariance.
    int n_new = 0;
    {
      for (int i = 0; i < np; ++i) S[i] = 0.5 * S0[i];
      if (!d::cholesky(S, dim)) break;
      double acc_w = 0.0;
      std::size_t r = 0;
      for (int c = 0; c < J; ++c) {
        while (r + 1 < n && acc_w + W[r] < (c + 0.5) / J) acc_w += W[r++];
        double* q = next + n_new * cs;
        q[0] = -Kokkos::log(static_cast<double>(J));
        for (int i = 0; i < dim; ++i) q[2 + i] = X[r * dim + i];
        for (int i = 0; i < np; ++i) q[2 + dim + i] = S[i];
        d::set_constant(q, dim, o.dof);
        ++n_new;
      }
    }
    for (int step = 0; step < o.em_steps; ++step) {
      for (int i = 0; i < n_new * cs; ++i) acc[i] = 0.0;
      for (std::size_t r = 0; r < n; ++r) {
        if (!(W[r] > 1e-12)) continue;
        const double* x = X + r * dim;
        double top = -inf;
        for (int c = 0; c < n_new; ++c) {
          const double* q = next + c * cs;
          dist[c] = d::squared_distance(q, dim, x, e);
          lr[c] = q[0] + q[1] - 0.5 * (o.dof + dim) * Kokkos::log1p(dist[c] / o.dof);
          if (lr[c] > top) top = lr[c];
        }
        double s = 0.0;
        for (int c = 0; c < n_new; ++c) s += Kokkos::exp(lr[c] - top);
        for (int c = 0; c < n_new; ++c) {
          const double p = W[r] * Kokkos::exp(lr[c] - top) / s;
          if (!(p > 1e-14)) continue;
          double* q = acc + c * cs;
          const double g = p * (o.dof + dim) / (o.dof + dist[c]);
          q[0] += p;
          q[1] += g;
          for (int i = 0, k = 0; i < dim; ++i) {
            const double gi = g * (x[i] - m0[i]);
            q[2 + i] += gi;
            for (int j = 0; j <= i; ++j, ++k) q[2 + dim + k] += gi * (x[j] - m0[j]);
          }
        }
      }
      int kept = 0;
      double total = 0.0;
      for (int c = 0; c < n_new; ++c) {
        const double* q = acc + c * cs;
        if (q[0] * n_eff < 3.0) continue;  // a component that rests on fewer than three points is dropped
        const double h = 2.0 * dim / (2.0 * dim + q[0] * n_eff);
        for (int i = 0, k = 0; i < dim; ++i)
          for (int j = 0; j <= i; ++j, ++k)
            S[k] = (1.0 - h) * (q[2 + dim + k] - q[2 + i] * q[2 + j] / q[1]) / q[0] + h * S0[k];
        if (!d::cholesky(S, dim)) continue;
        double* p = next + kept * cs;
        p[0] = q[0];
        for (int i = 0; i < dim; ++i) p[2 + i] = m0[i] + q[2 + i] / q[1];
        for (int i = 0; i < np; ++i) p[2 + dim + i] = S[i];
        d::set_constant(p, dim, o.dof);
        total += q[0];
        ++kept;
      }
      if (kept == 0) {  // one component with the overall mean and covariance
        for (int i = 0; i < np; ++i) next[2 + dim + i] = S0[i];
        if (!d::cholesky(next + 2 + dim, dim)) return res;
        for (int i = 0; i < dim; ++i) next[2 + i] = m0[i];
        next[0] = 0.0;
        d::set_constant(next, dim, o.dof);
        n_new = 1;
        break;
      }
      for (int c = 0; c < kept; ++c) next[c * cs] = Kokkos::log(next[c * cs] / total);
      n_new = kept;
    }
    prev = n_cur > 0 && round > 0 ? cur : nullptr;
    n_prev = prev != nullptr ? n_cur : 0;
    cur = next;
    n_cur = n_new;
    next += n_new * cs;
    if (power == 1.0 && ++full == o.full_rounds) break;
  }
  if (next == comps + n_warm * cs) return res;
  const double half = n_prev > 0 ? -Kokkos::numbers::ln2 : 0.0;
  double* out = mixture;
  for (int k = 0; k < 2; ++k) {
    const double* q = k == 0 ? prev : cur;
    const int m = k == 0 ? n_prev : n_cur;
    for (int c = 0; c < m; ++c, out += cs, q += cs) {
      for (int i = 0; i < cs; ++i) out[i] = q[i];
      out[0] += half;
    }
  }
  res.n_components = n_prev + n_cur;
  return res;
}

}  // namespace laplace::engine
