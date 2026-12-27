// The cdf family of a distribution that has no closed form for it, and the
// dispatchers that take a distribution's own member when it has one
// (laplace::distrib; note/distrib.md section 4). A discrete distribution sums
// its mass, a continuous one integrates its density; the dispatchers choose by
// kind.
//
//   cdf_by_sum(d, y), ccdf_by_sum, log_cdf_by_sum, log_ccdf_by_sum
//   distrib_cdf(d, y), distrib_ccdf, distrib_log_cdf, distrib_log_ccdf
//   log_cdf_dk_by_sum<K>(d, y), log_ccdf_dk_by_sum<K>  the derivatives in the
//                               parameters of log F and log(1 - F), K = 1..6
//   cdf_by_integral(d, y), ccdf_by_integral, log_cdf_by_integral,
//   log_ccdf_by_integral, log_cdf_dk_by_integral<K>, log_ccdf_dk_by_integral<K>
//                               the same for a continuous distribution
//   distrib_log_cdf_dk<K>(d, y), distrib_log_ccdf_dk<K>
//
// With k = floor(y): below the centre the lower tail F(k) = sum_(i <= k) p(i) is
// summed downwards from k, and 1 - F(k) is its complement; from the centre up the
// upper tail 1 - F(k) = sum_(i > k) p(i) is summed upwards from k + 1, and F(k)
// is its complement. Each sum starts at its largest term, p(k) or p(k + 1), and
// adds e^(l(i) - l(start)), so that the logarithm of a tail far below the double
// range is still exact: log(tail) = l(start) + log(sum). A sum stops at the end of
// the support or when the geometric bound t r / (1 - r) on the rest (r the ratio
// of the last two terms, below 1) falls below 2^-60 of the sum: the terms
// decrease away from the mode, and the bound holds for log-concave masses.
// A sum takes at most tail_sum_max_terms (2^26) terms: one that reaches them
// with its stopping test not held and the support not ended is not converged,
// and its value and every derivative are NaN (a negbin2 at mu = 7000,
// theta = 1e-3 needs about 2.6e8 terms, 8 s a call on one host thread at the cap).
// A discrete law that declares atom points (an atom_mixture over a discrete
// parent) may put mass beyond the point where a sum stops, an inflated zero with
// the parent's mass at 300 being the case met: every atom point on the side of y
// the tail holds that the walk did not visit is added once with its whole mass,
// and, in the derivatives, with the Bell polynomial of its own log mass.
//
// Continuous: the side of y that does not hold center() is integrated with
// panels_quad over it, cut at the kinks in y, in panels of width scale(), and
// the density at the end point y is divided out, so that a tail far below the
// double range still gives its logarithm exactly (log S = l(y) + log of the
// integral of f / f(y)). The other side is its complement on the log scale. The
// derivatives in the parameters come from the same identity as the discrete
// ones, d_T F = int f B_T(l), with the Bell polynomial of the derivatives of l
// built on their difference from l(y); it is valid where every parameter is
// smooth, since a parameter that moves a kink of l in y would leave a boundary
// term, and such a component is NaN.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/generic_expectation.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/math/elementary.hpp>

#include <Kokkos_Core.hpp>

namespace laplace::distrib {

namespace detail_generic {

constexpr double log_half = -0.69314718055994530942;

// log(1 - e^x), x <= 0 (Maechler's switch at -log 2)
LAPLACE_HD_FORCEINLINE double log1mexp(double x) {
  return x > log_half ? math::log(-Kokkos::expm1(x)) : Kokkos::log1p(-math::exp(x));
}

// log(e^a + e^b), either end at minus infinity; NaN when either is NaN
LAPLACE_HD_FORCEINLINE double log_add(double a, double b) {
  if (a != a || b != b) return math::detail::quiet_nan();
  if (!(b > -distrib_infinity)) return a;
  if (!(a > -distrib_infinity)) return b;
  const double hi = a > b ? a : b, lo = a > b ? b : a;
  return hi + Kokkos::log1p(math::exp(lo - hi));
}

// --------------------------------------------------------------------- atoms
//
// A law may carry mass on points that its kind does not account for (core.hpp,
// the atom descriptors). Everything below asks through distrib_n_atoms,
// distrib_atom_point and distrib_atom_log_mass, which answer for a family that
// declares nothing, so a family without atoms compiles to what it compiled to
// before and pays nothing.
//
// at_an_atom(d, y), in generic_expectation.hpp, tells whether y is an atom point.

// f(y) relative to e^la, zero at an atom: the integrand of every quadrature of
// the density below
template <class D>
LAPLACE_HD_FORCEINLINE double density_off_atoms(const D& d, double y, double la) {
  if (at_an_atom(d, y)) return 0.0;
  return math::exp(d.logpdf(y) - la);
}

// The cuts a quadrature of the density is given: the kinks of log f in y
// (at most 2, distrib_kinks) followed by the atom points (at most 6, core.hpp),
// so at most 8, which is what panels_quad keeps. Returns the number written.
template <class D>
LAPLACE_HD int density_cuts(const D& d, double* cut) {
  int n = 0;
  if constexpr (requires { d.y_kinks(); }) {
    const distrib_kinks k = d.y_kinks();
    for (int i = 0; i < k.count && n < 8; ++i) cut[n++] = k.point[i];
  }
  for (int i = 0; i < distrib_n_atoms<D>() && n < 8; ++i) {
    const double c = distrib_atom_point(d, i);
    bool seen = false;  // a family that already reports its atoms as kinks
    for (int j = 0; j < n; ++j)
      if (cut[j] == c) seen = true;
    if (!seen) cut[n++] = c;
  }
  return n;
}
static_assert(2 + 6 <= 8, "the cuts of a density quadrature are at most 2 kinks and 6 atoms, panels_quad's budget");

// The log mass the atoms put on one side of y: the lower side (upper = false)
// holds the atoms at or below y, since F(y) = P(Y <= y), and the upper side
// those strictly above it. Writes their indices to on[] and returns the count.
template <class D>
LAPLACE_HD int atoms_on_side(const D& d, double y, bool upper, int* on, double& log_mass) {
  log_mass = -distrib_infinity;
  int n = 0;
  for (int i = 0; i < distrib_n_atoms<D>(); ++i) {
    const double m = distrib_atom_log_mass(d, i);
    if (m == -distrib_infinity) continue;  // a NaN mass is kept, and makes the side NaN through log_add
    const double c = distrib_atom_point(d, i);
    if (upper ? c > y : c <= y) {
      log_mass = log_add(log_mass, m);
      on[n++] = i;
    }
  }
  return n;
}

// log of the mass the law spreads over Lebesgue measure, 1 minus the atoms';
// minus infinity when every bit of the mass is atomic
template <class D>
LAPLACE_HD double log_continuous_mass(const D& d) {
  if constexpr (distrib_n_atoms<D>() == 0) {
    return (void)d, 0.0;
  } else {
    double all = -distrib_infinity;
    for (int i = 0; i < distrib_n_atoms<D>(); ++i) all = log_add(all, distrib_atom_log_mass(d, i));
    if (all != all) return all;
    return !(all > -distrib_infinity) ? 0.0 : (all < 0.0 ? log1mexp(all) : -distrib_infinity);
  }
}

// log(e^lx - e^ly), minus infinity where the difference is not positive; NaN when either is NaN
LAPLACE_HD_FORCEINLINE double log_subtract(double lx, double ly) {
  if (lx != lx || ly != ly) return math::detail::quiet_nan();
  if (!(ly > -distrib_infinity)) return lx;
  if (!(ly < lx)) return -distrib_infinity;
  return lx + log1mexp(ly - lx);
}

// The most terms a tail sum takes (file comment).
inline constexpr long tail_sum_max_terms = 1L << 26;

// Whether a walk from start by step that took every one of its tail_sum_max_terms terms
// also reached the end of the support (the next index lies beyond it).
LAPLACE_HD_FORCEINLINE bool tail_walk_reached_end(double start, int step, double end) {
  const double i = start + step * double(tail_sum_max_terms);
  return step > 0 ? i > end : i < end;
}

// The atom points of a discrete law (discrete_atom_points, generic_expectation.hpp) that a tail walk
// may not reach: the walk stops on a geometric bound that holds for log-concave masses, and an atom far
// from the parent's mass lies beyond it. Each point on the side of y the tail holds (at or below y for
// the lower tail, above it for the upper one) that the walk did not visit is added once with its whole
// mass, as the expectation's sweeps add theirs. The walk visited the integers from first to last, none
// when last lies before first in the walk's direction.
template <class D>
LAPLACE_HD_FORCEINLINE bool tail_atom_unreached(const D& d, int i, double y, bool upper, double first, double last) {
  const double a = distrib_atom_point(d, i);
  if (!(upper ? a > y : a <= y)) return false;
  const bool none = upper ? last < first : last > first;
  const double down = none ? 1.0 : (upper ? first : last), up = none ? 0.0 : (upper ? last : first);
  return discrete_atom_unreached(d, i, down, up);
}

// The centre of a tail sum: the start, whose mass is the largest of the walk's (the masses decrease away
// from the mode), or an atom point on the tail's side of y whose mass is larger still, visited by the
// walk or not. A start on atom points also weighs the first point past them, whose parent's mass may
// exceed theirs. Every term is taken relative to it, so none exceeds one and the logarithm of the sum is
// the centre's log mass plus that of a sum near one: centred on the start, a walk that meets an atom
// e^60 times its start's mass loses 60 eps. Writes the centre's point and returns its log mass.
template <class D>
LAPLACE_HD double tail_centre(const D& d, double y, bool upper, double start, double l_start, double& point) {
  double lc = l_start;
  point = start;
  // a start on atom points: the parent's largest mass on the walk is at the first point past them,
  // which may exceed the atoms' (an adjusted atom far below the parent's mass there)
  {
    const int step = upper ? 1 : -1;
    const double end = upper ? d.support_upper() : d.support_lower();
    double p = start;
    for (int n = 0; n < discrete_atom_points<D>(); ++n) {
      bool on = false;
      for (int i = 0; i < discrete_atom_points<D>(); ++i) on = on || distrib_atom_point(d, i) == p;
      if (!on) break;
      p += step;
    }
    if (p != start && !(upper ? p > end : p < end)) {
      const double lp = log_density(d, p);
      if (lp > -distrib_infinity && !(lp <= lc)) {
        lc = lp;
        point = p;
      }
    }
  }
  for (int i = 0; i < discrete_atom_points<D>(); ++i) {
    const double a = distrib_atom_point(d, i);
    if (!(upper ? a > y : a <= y)) continue;
    const double lm = log_density(d, a);
    if (lm > -distrib_infinity && !(lm <= lc)) {  // a start of mass zero or NaN gives way too; the caller keeps the NaN
      lc = lm;
      point = a;
    }
  }
  return lc;
}

// Whether the integer i is an atom point of a discrete law. The stopping test of log_tail_by_sum is
// not taken on a ratio one of whose two terms sits on an atom point: only the parent's ratio decreases
// geometrically, and the ratio from an atom to the next point (or from a point to an atom below the
// parent's mass there) is not the parent's. Taken on it, the test stopped one point past a visited
// atom whose next term was below 2^-30 of the atom's, and dropped the parent's mass beyond.
template <class D>
LAPLACE_HD_FORCEINLINE bool tail_on_atom_point(const D& d, double i) {
  for (int j = 0; j < discrete_atom_points<D>(); ++j)
    if (distrib_atom_point(d, j) == i) return true;
  return false;
}

// log of the lower tail sum_(i <= y) (upper = false) or of the upper one sum_(i > y), k = floor(y)
template <class D>
LAPLACE_HD double log_tail_by_sum(const D& d, double y, double k, bool upper) {
  const double start = upper ? k + 1.0 : k, end = upper ? d.support_upper() : d.support_lower();
  const int step = upper ? 1 : -1;
  const double ls = log_density(d, start);
  double l0 = ls;  // the centre's log mass
  if constexpr (discrete_atom_points<D>() > 0) {
    double point;
    l0 = tail_centre(d, y, upper, start, ls, point);
  }
  if (ls != ls) return ls;
  double s = 0.0, last = start - step;  // s: the sum relative to the centre; last: the last point visited, none yet
  // a zero mass at the start means an empty walk (unimodal masses)
  if (ls > -distrib_infinity) {
    double prev = 0.0;
    bool ended = false;
    for (long n = 0; n < tail_sum_max_terms; ++n) {
      const double i = start + step * double(n);
      if (upper ? i > end : i < end) {
        ended = true;
        break;
      }
      const double t = math::exp(log_density(d, i) - l0);
      s += t;
      last = i;
      bool test = n > 0;
      if constexpr (discrete_atom_points<D>() > 0) {
        if (test) test = !tail_on_atom_point(d, i) && !tail_on_atom_point(d, i - step);
      }
      if (test) {
        const double r = t / prev;
        if (t == 0.0 || (r < 1.0 && t * r <= 0x1p-60 * s * (1.0 - r))) {
          ended = true;
          break;
        }
      }
      prev = t;
    }
    if (!ended && !tail_walk_reached_end(start, step, end)) return math::detail::quiet_nan();  // not converged
    if constexpr (discrete_atom_points<D>() == 0) return l0 + math::log(s);
  } else if constexpr (discrete_atom_points<D>() == 0) {
    return ls;
  }
  // the unreached atoms, each at most the centre, on the walk's scale
  for (int i = 0; i < discrete_atom_points<D>(); ++i) {
    if (!tail_atom_unreached(d, i, y, upper, start, last)) continue;
    const double lm = log_density(d, distrib_atom_point(d, i));
    if (lm == -distrib_infinity) continue;
    s += math::exp(lm - l0);
  }
  if (s != s) return s;
  return s > 0.0 ? l0 + math::log(s) : -distrib_infinity;
}

// Whether the atom points on the side of y that a cumulative route sums (above y when summed_upper,
// at or below it otherwise) hold more than half of the law's mass: the sum of the law's masses at
// those points, each point once, against 1/2. The other side, which the route asked for would take as
// 1 - S, is then at most 1/2 and loses a factor S / (1 - S) to the complement, without bound as the
// atoms' weight goes to one; it is summed directly instead (side_walks_from_centre). Below the
// criterion S is at most 1/2 plus the parent's share of the summed side.
template <class D>
LAPLACE_HD bool atoms_outweigh_summed_side(const D& d, double y, bool summed_upper) {
  double m = 0.0;
  for (int i = 0; i < discrete_atom_points<D>(); ++i) {
    const double a = distrib_atom_point(d, i);
    if (!(summed_upper ? a > y : a <= y) || !discrete_atom_unreached(d, i, 1.0, 0.0)) continue;  // each point once
    m += math::exp(log_density(d, a));
  }
  return m > 0.5;
}

// The integers [lo, hi] of the side of y that holds center() (above y when upper) and the start m0 of
// its two walks, floor(center()) clamped to the side.
template <class D>
LAPLACE_HD void centre_side_range(const D& d, double y, bool upper, double& lo, double& hi, double& m0) {
  const double k = Kokkos::floor(y);
  lo = upper ? k + 1.0 : d.support_lower();
  hi = upper ? d.support_upper() : k;
  m0 = Kokkos::fmin(Kokkos::fmax(Kokkos::floor(d.center()), lo), hi);
}

// One walk of side_walks_from_centre, away from the mode: from start by step to end (inclusive), terms
// exp(l(i) - l0) added to s, last the last point visited (left as it was when none), with the stopping
// test of log_tail_by_sum. Returns whether the walk ended (by its test or at end) within its budget.
template <class D>
LAPLACE_HD bool tail_walk_from(const D& d, double start, int step, double end, double l0, double& s, double& last) {
  double prev = 0.0;
  for (long n = 0; n < tail_sum_max_terms; ++n) {
    const double i = start + step * double(n);
    if (step > 0 ? i > end : i < end) return true;
    const double t = math::exp(log_density(d, i) - l0);
    s += t;
    last = i;
    if (n > 0 && !tail_on_atom_point(d, i) && !tail_on_atom_point(d, i - step)) {
      const double r = t / prev;
      if (t == 0.0 || (r < 1.0 && t * r <= 0x1p-60 * s * (1.0 - r))) return true;
    }
    prev = t;
  }
  return tail_walk_reached_end(start, step, end);
}

// log of the side of y that holds center() (above y when upper), summed directly for a law whose atom
// points outweigh the other side (atoms_outweigh_summed_side). Every walk of the summed routes runs away
// from the parent's mode, where a term that is zero against the centre ends the walk and no term grows;
// a walk from y towards the mode would have neither. The side is therefore summed as two ordinary walks
// from m0 = floor(center()) clamped to the side, the way the expectation's two sweeps are: from m0 down
// to the side's lower end and from m0 + 1 up to its upper end, each with the stopping test of
// log_tail_by_sum, both centred on tail_centre's largest mass among m0 and the side's atom points; the
// atom points neither walk visited are added once, as log_tail_by_sum adds them.
template <class D>
LAPLACE_HD double side_walks_from_centre(const D& d, double y, bool upper) {
  double lo, hi, m0, point;
  centre_side_range(d, y, upper, lo, hi, m0);
  const double lm0 = log_density(d, m0);
  if (lm0 != lm0) return lm0;
  const double l0 = tail_centre(d, y, upper, m0, lm0, point);
  if (!(l0 > -distrib_infinity)) return -distrib_infinity;
  double s = 0.0, down = m0 + 1.0, up = m0;  // the points visited are [down, up]
  const bool ended_down = tail_walk_from(d, m0, -1, lo, l0, s, down);
  const bool ended_up = tail_walk_from(d, m0 + 1.0, 1, hi, l0, s, up);
  if (!ended_down || !ended_up) return math::detail::quiet_nan();  // not converged
  for (int i = 0; i < discrete_atom_points<D>(); ++i) {
    const double a = distrib_atom_point(d, i);
    if (!(upper ? a > y : a <= y) || !discrete_atom_unreached(d, i, down, up)) continue;
    const double lm = log_density(d, a);
    if (lm == -distrib_infinity) continue;
    s += math::exp(lm - l0);
  }
  if (s != s) return s;
  return s > 0.0 ? l0 + math::log(s) : -distrib_infinity;
}

// log F(k) or log(1 - F(k)) from the cheaper side. The ends are tested on y, which is the same test as
// on k for an integer end and the right one for an atom point off the integers. For a law with atom
// points that outweigh the side summed, the side asked for is summed directly (side_walks_from_centre).
template <class D>
LAPLACE_HD double log_cdf_side_by_sum(const D& d, double y, bool upper) {
  static_assert(D::kind == distrib_kind::discrete, "the cdf by summing the mass is for discrete distributions");
  const double k = Kokkos::floor(y);
  if (y < d.support_lower()) return upper ? 0.0 : -distrib_infinity;
  if (y >= d.support_upper()) return upper ? -distrib_infinity : 0.0;
  const bool lower_side = k < d.center();
  if constexpr (discrete_atom_points<D>() > 0) {
    if (lower_side == upper && atoms_outweigh_summed_side(d, y, !lower_side)) return side_walks_from_centre(d, y, upper);
  }
  const double lt = log_tail_by_sum(d, y, k, !lower_side);
  if (lower_side != upper) return lt;  // the side asked for is the one summed
  return Kokkos::log1p(-math::exp(lt));
}

// The derivatives of a tail in the parameters. With S the tail summed,
// C = c[0..K-1] a sorted multi-index of parameters, T a sub-multiset of C (the
// bits of a mask over the positions of C) and B_T the complete Bell polynomial
// over T of the derivatives of a function (B_T = e^-g d_T e^g, B_empty = 1),
//
//   d_T S = sum_i p(i) B_T(l(i)),       l = log p,
//
// which summed as ratios to S itself would give d_T S / S directly. At high order
// in a tail those ratios are powers of the score (of size ((y - mu)/mu)^K on the
// Poisson) while d_T log S is of the size of d_T l alone, so the step from one to
// the other cancels: measured against the mpmath references of the Poisson's
// log F, up to 4e14 ulp at order 6. The sum is therefore centred on the first
// mass: with A = l(start) and m_i = l(i) - l(start),
//
//   S = e^A W,   W = sum_i e^(m_i),   d_T log S = d_T A + d_T log W,
//
// where d_T A is the mass's own derivative (exact and closed) and the derivatives
// of m_i, which vanish at the start, carry only the variation of l over the tail.
// This fills r[T] = d_T W / W (so r[empty] = 1) and l0[T] = d_T A, and returns
// log S. The walk and its stopping test are those of log_tail_by_sum, with the
// bound taken on the largest of the sums instead of the mass alone and asked for
// twice in a row: the mass decreases geometrically away from the mode and the
// |B_T| grow at most polynomially in i.
//
// A law with atom points is centred on tail_centre instead of the start, the largest mass on the side,
// so A = l(centre) and every term is at most one; its walk also stops where a term off the atom points
// underflows to zero against the centre, the rest being smaller still. The atom points the walk did not reach
// (tail_atom_unreached) are added after it as terms of the same form, e^(m_a) B_T(m) at the point a, so
// the derivatives of their masses enter through the same Bell polynomial as every other term's.
template <int K, class D>
LAPLACE_HD double tail_ratios_by_sum(const D& d, double y, double k, bool upper, const int* c, double* r, double* l0) {
  constexpr int P = D::n_params;
  constexpr int full = (1 << K) - 1;
  constexpr bool atoms = discrete_atom_points<D>() > 0;
  const double start = upper ? k + 1.0 : k, end = upper ? d.support_upper() : d.support_lower();
  const int step = upper ? 1 : -1;
  const double ls = log_density(d, start);
  for (int m = 0; m <= full; ++m) r[m] = l0[m] = 0.0;
  if (ls != ls) {  // a mass that is NaN at the start: every ratio NaN
    for (int m = 0; m <= full; ++m) r[m] = ls;
    return ls;
  }
  double la = ls, centre = start;
  if constexpr (atoms) la = tail_centre(d, y, upper, start, ls, centre);
  if (!(la > -distrib_infinity)) return la;  // no mass on the side
  log_density_partials<P, K> L0;
  L0.fill(d, centre);
  for (int U = 1; U <= full; ++U) l0[U] = l_over(L0, nullptr, 0, c, U);  // d_T A, T not empty
  constexpr int n_partials = log_density_partials<P, K>::offset(K + 1);
  double A[1 << K], sabs[1 << K];
  for (int m = 0; m <= full; ++m) A[m] = sabs[m] = 0.0;
  // B_T(m) at the point i, m = l - l(centre)
  const auto bell_at = [&](double i, double* B) {
    log_density_partials<P, K> L;
    L.fill(d, i);
    for (int j = 0; j < n_partials; ++j) L.v[j] -= L0.v[j];  // the derivatives of m_i
    double mc[1 << K];
    B[0] = 1.0;
    for (int U = 1; U <= full; ++U) mc[U] = l_over(L, nullptr, 0, c, U);
    for (int mask = 1; mask <= full; ++mask) {  // the block that holds the lowest index of T
      const int low = mask & -mask, rest = mask ^ low;
      double acc = 0.0;
      for (int sub = rest;; sub = (sub - 1) & rest) {
        const int U = sub | low;
        acc += mc[U] * B[mask ^ U];
        if (sub == 0) break;
      }
      B[mask] = acc;
    }
  };
  double last = start - step;  // the last point visited, none yet
  if (ls > -distrib_infinity) {  // a zero mass at the start means an empty walk (unimodal masses)
    double prev = 0.0;
    int quiet = 0;
    bool ended = false;
    for (long n = 0; n < tail_sum_max_terms; ++n) {
      const double i = start + step * double(n);
      if (upper ? i > end : i < end) {
        ended = true;
        break;
      }
      const double w = math::exp(log_density(d, i) - la);
      double B[1 << K];
      bell_at(i, B);
      last = i;
      double tmax = 0.0, amax = 0.0;
      for (int m = 0; m <= full; ++m) {
        const double t = w * B[m];
        A[m] += t;
        sabs[m] += Kokkos::fabs(t);
        if (Kokkos::fabs(t) > tmax) tmax = Kokkos::fabs(t);
        if (sabs[m] > amax) amax = sabs[m];
      }
      // on a ratio that touches an atom point no stopping test is taken, as in log_tail_by_sum: an atom's
      // mass is not the parent's, and an adjusted atom far below the parent's mass there underflows to
      // zero against the centre while the parent's terms past it do not
      bool on_atom = false;
      if constexpr (atoms) {
        on_atom = tail_on_atom_point(d, i) || (n > 0 && tail_on_atom_point(d, i - step));
        if (w == 0.0 && !on_atom) {  // below the centre by more than the double range, and the rest smaller still
          ended = true;
          break;
        }
        if (on_atom) quiet = 0;
      }
      if (n > 0 && prev > 0.0 && !on_atom) {
        const double ratio = w / prev;
        bool small = w == 0.0 || (ratio < 1.0 && tmax * ratio <= 0x1p-55 * amax * (1.0 - ratio));
        if constexpr (atoms) {
          // every component against its own sum: the atom dominates the largest sum, and a component
          // that the parent's terms alone carry lies far below it
          if (w != 0.0) {
            small = ratio < 1.0;
            for (int m = 0; m <= full && small; ++m)
              small = Kokkos::fabs(w * B[m]) * ratio <= 0x1p-55 * sabs[m] * (1.0 - ratio);
          }
        }
        if (small) {
          if (++quiet == 2) {
            ended = true;
            break;
          }
        } else {
          quiet = 0;
        }
      }
      prev = w;
    }
    if (!ended && !tail_walk_reached_end(start, step, end)) {  // not converged: every ratio and log S are NaN
      for (int m = 0; m <= full; ++m) r[m] = math::detail::quiet_nan();
      return math::detail::quiet_nan();
    }
  }
  if constexpr (atoms) {
    for (int ia = 0; ia < discrete_atom_points<D>(); ++ia) {
      if (!tail_atom_unreached(d, ia, y, upper, start, last)) continue;
      const double a = distrib_atom_point(d, ia), lm = log_density(d, a);
      if (lm == -distrib_infinity) continue;
      double B[1 << K];
      bell_at(a, B);
      const double w = math::exp(lm - la);  // at most one; NaN for a NaN mass, which every ratio then carries
      for (int m = 0; m <= full; ++m) A[m] += w * B[m];
    }
  }
  if (A[0] != A[0]) {  // a term that is NaN: every ratio NaN
    for (int m = 0; m <= full; ++m) r[m] = A[0];
    return A[0];
  }
  if (!(A[0] > 0.0)) return -distrib_infinity;
  for (int m = 0; m <= full; ++m) r[m] = A[m] / A[0];
  return la + math::log(A[0]);
}

// u[T] = d_T log G from r[T] = d_T G / G, the Bell relation solved for the
// derivatives of log G: r[T] = sum over the sub-multisets U of T that hold T's
// lowest index of u[U] r[T - U], and the term U = T leaves u[T] alone.
template <int K>
LAPLACE_HD void log_tail_dk_from_ratios(const double* r, double* u) {
  constexpr int full = (1 << K) - 1;
  u[0] = 0.0;
  for (int mask = 1; mask <= full; ++mask) {
    const int low = mask & -mask, rest = mask ^ low;
    double acc = r[mask];
    if (rest != 0) {
      for (int sub = (rest - 1) & rest;; sub = (sub - 1) & rest) {
        const int U = sub | low;
        acc -= u[U] * r[mask ^ U];
        if (sub == 0) break;
      }
    }
    u[mask] = acc;
  }
}

// the forward relation, r[T] = d_T G / G = B_T(u) from u[T] = d_T log G
template <int K>
LAPLACE_HD void ratios_from_log_tail_dk(const double* u, double* r) {
  constexpr int full = (1 << K) - 1;
  r[0] = 1.0;
  for (int mask = 1; mask <= full; ++mask) {
    const int low = mask & -mask, rest = mask ^ low;
    double acc = 0.0;
    for (int sub = rest;; sub = (sub - 1) & rest) {
      const int U = sub | low;
      acc += u[U] * r[mask ^ U];
      if (sub == 0) break;
    }
    r[mask] = acc;
  }
}

// d^K log F / dtheta^K (upper = false) or d^K log(1 - F) / dtheta^K (upper = true)
// by summing the mass: one walk per multi-index over the cheaper tail S. When the
// side asked for is the other one, O = 1 - S, its ratios follow from d_T O =
// -d_T S: d_T O / O = -(S/O) d_T S / S, with d_T S / S rebuilt from the
// derivatives of log S, and are small wherever S is (the side summed is the one
// of smaller probability, so S / O <= 1).
template <int K, class D>
LAPLACE_HD sym_tensor<D::n_params, K> log_cdf_side_dk_by_sum(const D& d, double y, bool upper) {
  static_assert(D::kind == distrib_kind::discrete,
                "the derivatives of the log cdf by summing the mass are for discrete distributions");
  constexpr int P = D::n_params;
  constexpr int full = (1 << K) - 1;
  sym_tensor<P, K> t;
  const double k = Kokkos::floor(y);
  const bool empty = upper ? y >= d.support_upper() : y < d.support_lower();  // the ends tested on y, as log_cdf_side_by_sum does
  if (empty) {  // the side asked for has probability 0: its logarithm is -inf
    for (int i = 0; i < sym_tensor<P, K>::size; ++i) t[i] = math::detail::quiet_nan();
    return t;
  }
  if (upper ? y < d.support_lower() : y >= d.support_upper()) return t;  // probability 1, every derivative 0
  const bool lower_side = k < d.center();
  const bool summed_is_asked = lower_side != upper;
  // The derivatives are always taken on the side summed, whose terms are small (the atom's own and a
  // tail), and moved to the side asked for through d F = -d S: summed over the parent's bulk, the
  // derivatives of the side that holds center() cancel to a size the bulk's own derivatives set
  // (1 / sigma^k on a betabinom with small sigma). When the atom points outweigh the side summed, the
  // log of the side asked for, which the factor S / (1 - S) needs, is summed directly
  // (side_walks_from_centre) instead of being formed as log(1 - S).
  bool direct_o = false;
  double log_o_direct = 0.0;
  if constexpr (discrete_atom_points<D>() > 0) {
    if (!summed_is_asked && atoms_outweigh_summed_side(d, y, !lower_side)) {
      direct_o = true;
      log_o_direct = side_walks_from_centre(d, y, upper);
    }
  }
  int c[K];
  for (int j = 0; j < K; ++j) c[j] = 0;
  for (int comp = 0; comp < sym_tensor<P, K>::size; ++comp) {
    double r[1 << K], u[1 << K], l0[1 << K];
    const double log_s = tail_ratios_by_sum<K>(d, y, k, !lower_side, c, r, l0);
    log_tail_dk_from_ratios<K>(r, u);                      // d_T log W
    for (int m = 1; m <= full; ++m) u[m] += l0[m];         // d_T log S = d_T A + d_T log W
    if (!summed_is_asked) {
      const double log_o = direct_o ? log_o_direct : Kokkos::log1p(-math::exp(log_s));
      const double f = -math::exp(log_s - log_o);
      ratios_from_log_tail_dk<K>(u, r);
      for (int m = 1; m <= full; ++m) r[m] *= f;
      log_tail_dk_from_ratios<K>(r, u);
    }
    t[comp] = u[full];
    next_multi_index<P, K>(c);
  }
  return t;
}

// ---------------------------------------------------------------- continuous

// The position of a sorted multi-index of length k in the layout of
// log_density_partials<P, K>, which packs the derivatives order by order; the
// same arithmetic as that type's at(), kept here because the integrals below are
// indexed the same way.
template <int P, int K>
LAPLACE_HD_FORCEINLINE int mi_position(const int* s, int k) {
  int pos = 0, prev = 0;
  for (int j = 0; j < k; ++j) {
    for (int w = prev; w < s[j]; ++w) pos += binomial_coef(P - w + k - j - 2, k - j - 1);
    prev = s[j];
  }
  return log_density_partials<P, K>::offset(k) + pos;
}

// the next sorted multi-index of length k, with k at run time
template <int P>
LAPLACE_HD_FORCEINLINE void next_multi_index_k(int* c, int k) {
  int i = k - 1;
  while (i >= 0 && c[i] == P - 1) --i;
  if (i < 0) return;
  ++c[i];
  for (int j = i + 1; j < k; ++j) c[j] = c[i];
}

// The number of multi-indices of order 0 to K over P parameters, which is the
// length of the arrays below: B[0] and A[0] are the order-0 entry and
// B[1 + mi_position(U)] the one of U.
template <int P, int K>
LAPLACE_HD_FORCEINLINE constexpr int mi_count() {
  return 1 + log_density_partials<P, K>::offset(K + 1);
}

// The Bell recursion over the whole index space, as a table built once per call.
//
// B_U = d_U e^l / e^l, the complete Bell polynomial of the derivatives of l over
// the multiset U, obeys
//   B_U = sum_(V subset of U, V holds U's first slot) l_V B_(U - V),
// which fills B by increasing order. Where the sum is written out at every node
// of a quadrature, finding the positions of V and of U - V costs more than the
// arithmetic, so the positions are computed once into bell_table and the
// per-node loop is then a sequence of multiply-adds: for each multi-index U in
// the order of the layout, count[U] entries, each the position of l_V in the
// partials and the position of B_(U - V) (which is 0, where B is 1, when V is
// all of U).
template <int P, int K>
LAPLACE_HD_FORCEINLINE constexpr int bell_entries() {
  int e = 0;
  for (int k = 1; k <= K; ++k) e += sym_tensor_size(P, k) * (1 << (k - 1));
  return e;
}

template <int P, int K>
struct bell_table {
  static_assert(mi_count<P, K>() <= 256, "the table indexes the multi-indices in one byte");
  unsigned char lv[bell_entries<P, K>()];  // position of l_V in the partials
  unsigned char bw[bell_entries<P, K>()];  // position of B_(U - V), 0 for the empty complement
  unsigned char count[mi_count<P, K>()];   // entries of each multi-index, in layout order
  LAPLACE_HD bell_table() {
    for (int m = 0; m < mi_count<P, K>(); ++m) count[m] = 0;
    int e = 0, c[K];
    for (int k = 1; k <= K; ++k) {
      for (int j = 0; j < k; ++j) c[j] = 0;
      for (int comp = 0; comp < sym_tensor_size(P, k); ++comp) {
        const int rest = (1 << (k - 1)) - 1;  // the slots 1 .. k-1
        int n = 0;
        for (int sub = rest;; sub = (sub - 1) & rest) {
          const int mask = (sub << 1) | 1;
          int vi[K], wi[K];
          int nv = 0, nw = 0;
          for (int i = 0; i < k; ++i) {
            if (mask >> i & 1) vi[nv++] = c[i];
            else wi[nw++] = c[i];
          }
          lv[e] = static_cast<unsigned char>(mi_position<P, K>(vi, nv));
          bw[e] = static_cast<unsigned char>(nw == 0 ? 0 : 1 + mi_position<P, K>(wi, nw));
          ++e;
          ++n;
          if (sub == 0) break;
        }
        count[1 + mi_position<P, K>(c, k)] = static_cast<unsigned char>(n);
        next_multi_index_k<P>(c, k);
      }
    }
  }
};

// B over every multi-index of order 0 to K from the table and the partials L
template <int P, int K, class L>
LAPLACE_HD_FORCEINLINE void bell_all(const bell_table<P, K>& tb, const L& L_, double* B) {
  B[0] = 1.0;
  int e = 0;
  for (int u = 1; u < mi_count<P, K>(); ++u) {
    double acc = 0.0;
    const int n = tb.count[u];
    for (int i = 0; i < n; ++i, ++e) acc += L_.v[tb.lv[e]] * B[tb.bw[e]];
    B[u] = acc;
  }
}

// The derivatives of F in the parameters by quadrature of the density, every
// multi-index of order 0 to K in one pass: A[U] / A[0] = d_U W / W for the
// integral W of f / f(y) over the side of y that does not hold the centre. The
// density at the end point y is divided out, so a tail far below the double
// range still gives its logarithm (log S = l(y) + log W), and the Bell
// polynomial is built on the derivatives of l centred at y, which the caller
// recombines with those of l(y) as the discrete route does.
//
// One quadrature serves every component of every order: the l-partials, six
// derivative tensors per node, are evaluated once instead of once per component
// (decided with Giovanni on 2026-11-15, after the first version, which ran one
// adaptive quadrature per component, measured 94 ms per call at order 6).
template <int K, class D>
LAPLACE_HD double cdf_partials_by_integral(const D& d, double y, bool upper, double* A) {
  constexpr int P = D::n_params;
  constexpr int M = mi_count<P, K>();
  constexpr int n_partials = log_density_partials<P, K>::offset(K + 1);
  for (int m = 0; m < M; ++m) A[m] = 0.0;
  const double lf = d.logpdf(y);
  // where the density at y is zero or not finite nothing can be factored out and
  // the integrand is taken as it is
  const double la = (lf > -distrib_infinity && lf < distrib_infinity) ? lf : 0.0;
  log_density_partials<P, K> L0;
  L0.fill(d, y);
  const bell_table<P, K> tb;
  const auto g = [&](double t, double* out) {
    const double w = density_off_atoms(d, t, la);
    if (!(w > 0.0)) {
      for (int m = 0; m < M; ++m) out[m] = 0.0;
      return;
    }
    log_density_partials<P, K> L;
    L.fill(d, t);
    for (int j = 0; j < n_partials; ++j) L.v[j] -= L0.v[j];
    double B[M];
    bell_all<P, K>(tb, L, B);
    for (int m = 0; m < M; ++m) out[m] = w * B[m];
  };
  const double lo = upper ? y : d.support_lower(), hi = upper ? d.support_upper() : y;
  vec_expectation<M> q;
  double cut[8];
  const int nc = density_cuts(d, cut);
  panels_vec<M>(g, lo, hi, d.center(), d.scale(), cut, nc, q);
  if (q.value[0] != q.value[0]) return q.value[0];
  if (!(q.value[0] > 0.0)) return -distrib_infinity;
  // The per-component stopping test of the rule (the change of the last
  // refinement against that component's own L1 norm) is conservative here: the
  // components it leaves unconverged are the high pure derivatives in the scale
  // in the far tail, where the Bell polynomial carries powers of z that cancel,
  // and they were measured against the Cauchy's closed forms at 1.9e-8 relative
  // at worst and 1e-13 elsewhere. A NaN would poison the whole tensor for a
  // number of that quality, so the value is returned and the flag is not read;
  // what is not usable (an empty or non-finite integral) is caught above.
  for (int m = 0; m < M; ++m) A[m] = q.value[m] / q.value[0];
  return la + math::log(q.value[0]);
}

// log of the integral of the density over (lo, y] (upper = false) or over
// (y, hi) (upper = true): the continuous part of the tail asked for. The side of
// y that does not hold the centre is the one integrated, the other being its
// complement against the continuous mass log_c (which is 0, so the complement is
// log1p(-S) exactly as before, for a law with no atoms). The density at the end
// point y is divided out, so a tail far below the double range still gives its
// logarithm. Returns NaN where the quadrature did not converge.
template <class D>
LAPLACE_HD double log_density_tail_by_integral(const D& d, double y, bool upper, double log_c) {
  const double lo = d.support_lower(), hi = d.support_upper();
  if (y <= lo) return upper ? log_c : -distrib_infinity;
  if (y >= hi) return upper ? -distrib_infinity : log_c;
  const bool lower_side = y < d.center();
  const bool integrated_is_asked = lower_side != upper;
  const double lf = d.logpdf(y);
  const double la = (lf > -distrib_infinity && lf < distrib_infinity) ? lf : 0.0;
  const auto f = [&](double t) { return density_off_atoms(d, t, la); };
  math::quad::quad_result q;
  const double a = lower_side ? lo : y, b = lower_side ? y : hi;
  double cut[8];
  const int nc = density_cuts(d, cut);
  q = math::quad::panels_quad(f, a, b, d.center(), d.scale(), cut, nc);
  if (q.value != q.value || (!q.converged && q.value > 0.0)) return math::detail::quiet_nan();
  // An empty integral is an empty tail on the side integrated, and the whole of
  // the continuous mass on the other: returning minus infinity for both, as this
  // route did before the atoms were added, made log(1 - F) minus infinity just
  // above a finite lower end, where it is log C. A window of denormal width is
  // where the quadrature reaches that case.
  const double log_s = q.value > 0.0 ? la + math::log(q.value) : -distrib_infinity;
  if (integrated_is_asked) return log_s;
  return log_subtract(log_c, log_s);
}

// log F(y) (upper = false) or log(1 - F(y)) (upper = true) by quadrature of the
// density over the side that does not hold the centre, the other side by the
// complement on the log scale, plus the mass of the atoms on the side asked for:
// F(y) = int_lo^y f + sum_(c_i <= y) pi_i, and the complement with the atoms
// strictly above y. The sum is a log-sum-exp against the log integral, so the
// small-probability end keeps its accuracy.
template <class D>
LAPLACE_HD double log_cdf_side_by_integral(const D& d, double y, bool upper) {
  static_assert(D::kind == distrib_kind::continuous,
                "the cdf by quadrature of the density is for continuous distributions");
  if constexpr (distrib_n_atoms<D>() == 0) {
    return log_density_tail_by_integral(d, y, upper, 0.0);
  } else {
    int on[distrib_n_atoms<D>()];
    double log_a;
    atoms_on_side(d, y, upper, on, log_a);
    const double log_c = log_continuous_mass(d);
    if (log_c != log_c || log_a != log_a) return math::detail::quiet_nan();
    const double log_s = !(log_c > -distrib_infinity) ? -distrib_infinity
                                                      : log_density_tail_by_integral(d, y, upper, log_c);
    if (log_s != log_s) return log_s;  // the quadrature did not converge
    return log_add(log_s, log_a);
  }
}

// The derivatives of log G for a G that is a signed sum of terms, from the
// derivatives of each term's logarithm: with w_j = s_j X_j / G the weight of the
// term X_j in G = sum_j s_j X_j,
//
//   d_T G / G = sum_j w_j d_T X_j / X_j,
//
// and the derivatives of log G follow from the Bell relation solved for them.
// The weights sum to one, and every term's ratio at the empty multiset is one,
// so r[0] comes out as one of its own. detail_truncated::log_combine does the
// same for two terms over a whole tensor, after taking the larger term's
// derivatives out.
template <int K>
struct log_sum_ratios {
  static constexpr int full = (1 << K) - 1;
  double r[1 << K];
  LAPLACE_HD void start() {
    for (int m = 0; m <= full; ++m) r[m] = 0.0;
  }
  // a term of weight w whose logarithm has the derivatives u[]
  LAPLACE_HD void add(const double* u, double w) {
    double rx[1 << K];
    ratios_from_log_tail_dk<K>(u, rx);
    for (int m = 0; m <= full; ++m) r[m] += w * rx[m];
  }
  // a term of weight w that does not depend on the parameters
  LAPLACE_HD void add_constant(double w) { r[0] += w; }
  LAPLACE_HD void finish(double* u) const { log_tail_dk_from_ratios<K>(r, u); }
};

// d^K log F / dtheta^K (upper = false) or d^K log(1 - F) / dtheta^K (upper = true)
// by quadrature of the density: one pass for every component, from the
// derivatives of F over all multi-indices. The identity d_T F = int f B_T(l)
// holds where every parameter is smooth: a parameter of finite regularity moves
// a kink of l in y, and differentiating the integrand across it would miss a
// boundary term, so such a component is NaN.
//
// The stack this route needs, which a caller launching it in a kernel has to
// budget for: the frame holds log_density_partials<P, K> for the density at y,
// the A[] table of integral ratios of the same size, and one more set of
// partials per atom, so
//
//   bytes = (2 + n_atoms) * sizeof(log_density_partials<P, K>),
//
// which at order six is 3352 bytes for P = 4 without atoms, 13384 with six
// atoms, and 48040 for P = 8. The tests set the CUDA per-thread stack to 8192
// bytes, enough for P up to 4 with at most one atom; above that the host raises
// cudaLimitStackSize. The limit is not a property of the atoms, the route being
// over 8192 already at P >= 6 with none, and neither streaming the atoms nor a
// static_assert closes it (docs/numerics.md, "The stack the generic derivative
// route needs, and why neither obvious repair closes it").
//
// With atoms the side asked for is G = S + A, the integral of the density over
// it plus the mass of the atoms on it, and the two are combined in ratio space
// by log_sum_ratios. The derivatives of an atom's log mass are logpdf_dk at its
// point, which is what the atom descriptors say they are (core.hpp): there is no
// separate descriptor for them, logpdf returning the log mass there. The mass
// the law spreads over Lebesgue measure, C = 1 - sum_i pi_i, carries derivatives
// of its own, so the complement of the integrated side is C - I and not 1 - I.
template <int K, class D>
LAPLACE_HD sym_tensor<D::n_params, K> log_cdf_side_dk_by_integral(const D& d, double y, bool upper) {
  static_assert(D::kind == distrib_kind::continuous,
                "the derivatives of the log cdf by quadrature are for continuous distributions");
  constexpr int P = D::n_params;
  constexpr int NA = distrib_n_atoms<D>();
  constexpr int full = (1 << K) - 1;
  sym_tensor<P, K> t;
  const double lo = d.support_lower(), hi = d.support_upper();
  // the atoms on the side asked for, and the mass spread over Lebesgue measure
  int on[NA > 0 ? NA : 1];
  int n_on = 0;
  double log_a = -distrib_infinity;
  const double log_c = log_continuous_mass(d);
  log_density_partials<P, K> La[NA > 0 ? NA : 1];
  if constexpr (NA > 0) {
    n_on = atoms_on_side(d, y, upper, on, log_a);
    for (int i = 0; i < NA; ++i) La[i].fill(d, distrib_atom_point(d, i));
  }
  if (log_c != log_c || log_a != log_a) {  // an atom's mass that is NaN
    for (int i = 0; i < sym_tensor<P, K>::size; ++i) t[i] = math::detail::quiet_nan();
    return t;
  }
  // S, the continuous part of the side: nothing, all of C, or the quadrature
  const bool s_zero = (upper ? y >= hi : y <= lo) || !(log_c > -distrib_infinity);
  const bool s_whole = !s_zero && (upper ? y <= lo : y >= hi);
  // the whole side, the atoms included, has probability 0 or 1. Without atoms
  // these are the two tests this route has always made; with them an atom on an
  // end of the support moves both, since F at a finite lower end is the mass
  // sitting there and not zero.
  if (s_zero && !(log_a > -distrib_infinity)) {
    for (int i = 0; i < sym_tensor<P, K>::size; ++i) t[i] = math::detail::quiet_nan();
    return t;
  }
  if (s_whole && n_on == NA) return t;  // every derivative 0
  const bool lower_side = y < d.center();
  const bool integrated_is_asked = lower_side != upper;
  double A[mi_count<P, K>()];
  double log_i = -distrib_infinity, log_s = -distrib_infinity;
  if (s_whole) {
    log_s = log_c;
  } else if (!s_zero) {
    log_i = cdf_partials_by_integral<K>(d, y, !lower_side, A);
    log_s = integrated_is_asked ? log_i : log_subtract(log_c, log_i);
  }
  const double log_g = log_add(log_s, log_a);
  log_density_partials<P, K> L0;
  L0.fill(d, y);
  const double w_i = integrated_is_asked || s_zero || s_whole ? 0.0 : -math::exp(log_i - log_s);
  const double w_c = integrated_is_asked || s_zero || s_whole ? 0.0 : math::exp(log_c - log_s);
  // the descriptors as a value: a static constexpr array cannot be indexed on
  // the device (the same helper the expected information uses)
  constexpr regularity_orders<D> R = regularities_of<D>();
  int c[K];
  for (int j = 0; j < K; ++j) c[j] = 0;
  for (int comp = 0; comp < sym_tensor<P, K>::size; ++comp) {
    bool smooth = true;
    for (int j = 0; j < K; ++j)
      if (R.r[c[j]] != infinitely_smooth) smooth = false;
    if (!smooth) {
      t[comp] = math::detail::quiet_nan();
      next_multi_index<P, K>(c);
      continue;
    }
    // the derivatives of each atom's log mass, logpdf_dk at its point
    double um[NA > 0 ? NA : 1][1 << K];
    if constexpr (NA > 0)
      for (int i = 0; i < NA; ++i) {
        um[i][0] = 0.0;
        for (int m = 1; m <= full; ++m) um[i][m] = l_over(La[i], nullptr, 0, c, m);
      }
    // the derivatives of log C, from C = 1 - sum_i pi_i
    double uc[1 << K];
    for (int m = 0; m <= full; ++m) uc[m] = 0.0;  // C is 1 where there are no atoms
    if constexpr (NA > 0) {
      if (!s_zero) {
        log_sum_ratios<K> acc;
        acc.start();
        acc.add_constant(math::exp(-log_c));
        for (int i = 0; i < NA; ++i) acc.add(um[i], -math::exp(distrib_atom_log_mass(d, i) - log_c));
        acc.finish(uc);
      }
    }
    double r[1 << K], u[1 << K];
    // d_T log S
    if (s_zero) {
      for (int m = 0; m <= full; ++m) u[m] = 0.0;
    } else if (s_whole) {
      for (int m = 0; m <= full; ++m) u[m] = uc[m];
    } else {
      r[0] = 1.0;
      for (int mask = 1; mask <= full; ++mask) {  // the sub-multiset of c that the mask selects
        int idx[K];
        int n = 0;
        for (int i = 0; i < K; ++i)
          if (mask >> i & 1) idx[n++] = c[i];
        r[mask] = A[1 + mi_position<P, K>(idx, n)];
      }
      log_tail_dk_from_ratios<K>(r, u);  // d_T log W
      for (int m = 1; m <= full; ++m) u[m] += l_over(L0, nullptr, 0, c, m);  // + d_T l(y) = d_T log I
      if (!integrated_is_asked) {  // the asked side is C - I
        log_sum_ratios<K> acc;
        acc.start();
        acc.add(uc, w_c);
        acc.add(u, w_i);
        acc.finish(u);
      }
    }
    // d_T log G for G = S + A
    if constexpr (NA > 0) {
      if (n_on > 0) {
        log_sum_ratios<K> acc;
        acc.start();
        if (!s_zero) acc.add(u, math::exp(log_s - log_g));
        for (int j = 0; j < n_on; ++j) acc.add(um[on[j]], math::exp(distrib_atom_log_mass(d, on[j]) - log_g));
        acc.finish(u);
      }
    }
    t[comp] = u[full];
    next_multi_index<P, K>(c);
  }
  return t;
}

}  // namespace detail_generic

/**
 * \ingroup distrib_generic
 * \brief Natural logarithm of cumulative distribution function \f$\log F(y)\f$ for a discrete distribution by summation.
 *
 * For \f$k = \lfloor y \rfloor\f$, evaluates \f$\log \sum_{i \le k} p(i)\f$ by summing the lower tail downwards
 * when \f$k < \mathrm{center}()\f$, or from the upper tail complement \f$\log(1 - e^{\log(1 - F(k))})\f$
 * when \f$k \ge \mathrm{center}()\f$. For a law with atom points (\ref distrib_atoms "the atom descriptors"),
 * the sum of the law's masses at the atom points on the side that would be summed is known before any
 * walk. When they hold more than half of the mass, the side asked for is summed directly as two walks
 * away from the parent's centre, because its complement would be \f$1\f$ minus a number near \f$1\f$.
 * On such a law, the walk's stopping test is not taken on a ratio that involves an atom point. Each tail
 * factors out its dominant term to prevent underflow. Every atom point on the side summed that a walk
 * did not visit is added once with its whole mass. The walk's stopping test holds for log-concave
 * masses, so an atom far from the parent's mass lies beyond it. Terms on a law with atom points are
 * taken relative to the largest mass among the start and the atom points on that side, so a walk
 * meeting a much larger atom keeps its accuracy. When the start sits on atom points, the first support
 * point past them in the walk's direction is also considered, because the parent's mass there may
 * exceed the atom's, and it becomes the centre when its log mass is larger.
 *
 * \tparam D Discrete distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \return The value of \f$\log F(y)\f$.
 *
 * \par Domain and special values
 * - If \f$y\f$ is below `d.support_lower()`, returns \f$-\infty\f$.
 * - If \f$y\f$ is at least `d.support_upper()`, returns \f$0.0\f$.
 * - Returns quiet NaN when the tail sum reaches \f$2^{26}\f$ terms without converging (see \ref distrib_generic_tail_sum_cap "the discrete tail-sum cap on the module page").
 *
 * \par Measured accuracy
 * On the Poisson at \f$\mu\f$ = 0.05, 3.5, 40, 1000 (gcc), worst error 0.60, 2.64, 0.82, 5.91 ulp of \f$\max(|\log F|, 1)\f$ and \f$\max(|\log(1 - F)|, 1)\f$ over both functions.
 * On adjusted and inflated atoms over betabinom (0.3, 0.01, 1000), negbin2 (0.5, 1), poisson (30) and poisson (1000), and two inflated atoms over poisson (30), worst error 6.5 eps of \f$\max(|\log F|, 1)\f$ and \f$\max(|\log(1 - F)|, 1)\f$ over both functions and both the gcc and CUDA builds, against mpmath from the definition.
 *
 * \see log_ccdf_by_sum(), cdf_by_sum(), distrib_log_cdf()
 */
template <class D>
LAPLACE_HD double log_cdf_by_sum(const D& d, double y) { return detail_generic::log_cdf_side_by_sum(d, y, false); }

/**
 * \ingroup distrib_generic
 * \brief Natural logarithm of complementary cumulative distribution function \f$\log(1 - F(y))\f$ for a discrete distribution by summation.
 *
 * For \f$k = \lfloor y \rfloor\f$, evaluates \f$\log \sum_{i > k} p(i)\f$ by summing the upper tail upwards
 * when \f$k \ge \mathrm{center}()\f$, or from the lower tail complement \f$\log(1 - e^{\log F(k)})\f$
 * when \f$k < \mathrm{center}()\f$. For a law with atom points (\ref distrib_atoms "the atom descriptors"),
 * the sum of the law's masses at the atom points on the side that would be summed is known before any
 * walk. When they hold more than half of the mass, the side asked for is summed directly as two walks
 * away from the parent's centre, because its complement would be \f$1\f$ minus a number near \f$1\f$.
 * On such a law, the walk's stopping test is not taken on a ratio that involves an atom point. Each tail
 * factors out its dominant term to prevent underflow. Every atom point on the side summed that a walk
 * did not visit is added once with its whole mass. The walk's stopping test holds for log-concave
 * masses, so an atom far from the parent's mass lies beyond it. Terms on a law with atom points are
 * taken relative to the largest mass among the start and the atom points on that side, so a walk
 * meeting a much larger atom keeps its accuracy. When the start sits on atom points, the first support
 * point past them in the walk's direction is also considered, because the parent's mass there may
 * exceed the atom's, and it becomes the centre when its log mass is larger.
 *
 * \tparam D Discrete distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \return The value of \f$\log(1 - F(y))\f$.
 *
 * \par Domain and special values
 * - If \f$y\f$ is below `d.support_lower()`, returns \f$0.0\f$.
 * - If \f$y\f$ is at least `d.support_upper()`, returns \f$-\infty\f$.
 * - Returns quiet NaN when the tail sum reaches \f$2^{26}\f$ terms without converging (see \ref distrib_generic_tail_sum_cap "the discrete tail-sum cap on the module page").
 *
 * \par Measured accuracy
 * On the Poisson at \f$\mu\f$ = 0.05, 3.5, 40, 1000 (gcc), worst error 0.60, 2.64, 0.82, 5.91 ulp of \f$\max(|\log F|, 1)\f$ and \f$\max(|\log(1 - F)|, 1)\f$ over both functions.
 * On adjusted and inflated atoms over betabinom (0.3, 0.01, 1000), negbin2 (0.5, 1), poisson (30) and poisson (1000), and two inflated atoms over poisson (30), worst error 6.5 eps of \f$\max(|\log F|, 1)\f$ and \f$\max(|\log(1 - F)|, 1)\f$ over both functions and both the gcc and CUDA builds, against mpmath from the definition.
 *
 * \see log_cdf_by_sum(), ccdf_by_sum(), distrib_log_ccdf()
 */
template <class D>
LAPLACE_HD double log_ccdf_by_sum(const D& d, double y) { return detail_generic::log_cdf_side_by_sum(d, y, true); }

/**
 * \ingroup distrib_generic
 * \brief Natural logarithm of cumulative distribution function \f$\log F(y)\f$ for a continuous distribution by quadrature.
 *
 * Integrates the density over the side of \f$y\f$ that does not hold `d.center()`, using
 * laplace::math::quad::panels_quad() split at `d.y_kinks()` when present and at the points of any
 * declared atoms (\ref distrib_atoms "the atom descriptors"), with panel width `d.scale()`.
 * When \f$y < \mathrm{center}()\f$, it integrates the lower tail directly; when \f$y \ge \mathrm{center}()\f$,
 * it integrates the upper tail \f$S\f$ and returns the log-scale complement against the mass the law
 * spreads over Lebesgue measure, \f$C = 1 - \sum_i \pi_i\f$ with \f$\pi_i\f$ the mass of atom \f$i\f$
 * (so \f$\log(1 - e^{\log S})\f$ for a law with no atoms). The masses of the atoms on the side asked
 * for are then added on the log scale, \f$F\f$ being right-continuous, so an atom at \f$y\f$ counts
 * towards \f$F(y)\f$ and not towards its complement.
 * Where \f$\ell(y) = \log f(y)\f$ is finite, the density at the endpoint is divided out, giving
 * \f$\log S = \ell(y) + \log W\f$ with \f$W = \int (f(t)/f(y))\,\mathrm{d}t\f$, so that tails far below
 * the smallest normal `double` keep their logarithm accurately.
 *
 * \tparam D Continuous distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \return The value of \f$\log F(y)\f$.
 *
 * \par Domain and special values
 * - If \f$y\f$ is at most `d.support_lower()`, returns \f$-\infty\f$.
 * - If \f$y\f$ is at least `d.support_upper()`, returns \f$0.0\f$.
 * - If quadrature fails to converge with a positive integral, returns quiet NaN.
 *
 * \par Measured accuracy
 * On Cauchy and logistic distributions (\f$\sigma \in \{0.25, 1, 7\}\f$, \f$y \in [-300, 300]\f$, gcc),
 * worst error relative to \f$\max(|\log F|, 1)\f$ is \f$5.6 \times 10^{-16}\f$ on Cauchy and
 * \f$4.4 \times 10^{-16}\f$ on logistic (test bound 8.0 ulp of \f$\max(|\log F|, 1)\f$).
 *
 * \see log_ccdf_by_integral(), cdf_by_integral(), distrib_log_cdf()
 */
// The same four quantities for a continuous distribution, by quadrature of its
// density over the side of y that does not hold the centre (note/distrib.md
// section 4). They are what a continuous family without a closed cdf inherits.
template <class D>
LAPLACE_HD double log_cdf_by_integral(const D& d, double y) { return detail_generic::log_cdf_side_by_integral(d, y, false); }

/**
 * \ingroup distrib_generic
 * \brief Natural logarithm of complementary cumulative distribution function \f$\log(1 - F(y))\f$ for a continuous distribution by quadrature.
 *
 * Evaluates \f$\log(1 - F(y))\f$ by integrating the upper tail directly when \f$y \ge \mathrm{center}()\f$,
 * or from the lower tail complement \f$\log(1 - e^{\log F(y)})\f$ when \f$y < \mathrm{center}()\f$,
 * using the endpoint-scaled quadrature of log_cdf_by_integral().
 *
 * \tparam D Continuous distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \return The value of \f$\log(1 - F(y))\f$.
 *
 * \par Domain and special values
 * - If \f$y\f$ is at most `d.support_lower()`, returns \f$0.0\f$.
 * - If \f$y\f$ is at least `d.support_upper()`, returns \f$-\infty\f$.
 * - If quadrature fails to converge with a positive integral, returns quiet NaN.
 *
 * \par Measured accuracy
 * On Cauchy and logistic distributions (\f$\sigma \in \{0.25, 1, 7\}\f$, \f$y \in [-300, 300]\f$, gcc),
 * worst error relative to \f$\max(|\log(1 - F)|, 1)\f$ is \f$5.6 \times 10^{-16}\f$ on Cauchy and
 * \f$4.4 \times 10^{-16}\f$ on logistic (test bound 8.0 ulp of \f$\max(|\log(1 - F)|, 1)\f$).
 *
 * \see log_cdf_by_integral(), ccdf_by_integral(), distrib_log_ccdf()
 */
template <class D>
LAPLACE_HD double log_ccdf_by_integral(const D& d, double y) { return detail_generic::log_cdf_side_by_integral(d, y, true); }

/**
 * \ingroup distrib_generic
 * \brief Cumulative distribution function \f$F(y)\f$ for a continuous distribution by quadrature.
 *
 * Computes the exponential of log_cdf_by_integral().
 *
 * \tparam D Continuous distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \return The value of \f$F(y)\f$.
 *
 * \par Domain and special values
 * - If \f$y\f$ is at most `d.support_lower()`, returns \f$0.0\f$.
 * - If \f$y\f$ is at least `d.support_upper()`, returns \f$1.0\f$.
 *
 * \par Measured accuracy
 * That of log_cdf_by_integral(), passed through the exponential.
 *
 * \see log_cdf_by_integral(), ccdf_by_integral(), distrib_cdf()
 */
template <class D>
LAPLACE_HD double cdf_by_integral(const D& d, double y) { return math::exp(log_cdf_by_integral(d, y)); }

/**
 * \ingroup distrib_generic
 * \brief Complementary cumulative distribution function \f$1 - F(y)\f$ for a continuous distribution by quadrature.
 *
 * Computes the exponential of log_ccdf_by_integral().
 *
 * \tparam D Continuous distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \return The value of \f$1 - F(y)\f$.
 *
 * \par Domain and special values
 * - If \f$y\f$ is at most `d.support_lower()`, returns \f$1.0\f$.
 * - If \f$y\f$ is at least `d.support_upper()`, returns \f$0.0\f$.
 *
 * \par Measured accuracy
 * That of log_ccdf_by_integral(), passed through the exponential.
 *
 * \see log_ccdf_by_integral(), cdf_by_integral(), distrib_ccdf()
 */
template <class D>
LAPLACE_HD double ccdf_by_integral(const D& d, double y) { return math::exp(log_ccdf_by_integral(d, y)); }

/**
 * \ingroup distrib_generic
 * \brief Parameter derivatives of order \f$K\f$ of \f$\log F(y)\f$ for a continuous distribution by quadrature.
 *
 * Integrates the side of \f$y\f$ that does not hold `d.center()`, dividing out \f$f(y)\f$ when
 * \f$\ell(y) = \log f(y)\f$ is finite so that \f$\log S = \ell(y) + \log W\f$ with \f$W = \int (f/f(y))\f$.
 * Uses the identity
 * \f[
 * \frac{\partial^{|T|} F}{\partial\theta_T} = \int f \, B_T(\ell),
 * \f]
 * where \f$B_T\f$ is the complete Bell polynomial of the derivatives of \f$\ell\f$ over the parameter
 * multiset \f$T\f$, built on the centred derivatives \f$\ell(t) - \ell(y)\f$ to obtain the ratios
 * \f$\partial_T W / W\f$ and compose them to \f$\partial_T \log S = \partial_T \ell(y) + \partial_T \log W\f$.
 * When \f$y \ge \mathrm{center}()\f$, the requested side \f$F = 1 - S\f$ is obtained from the upper
 * tail \f$S\f$ via \f$\partial_T F / F = -(S/F)\,\partial_T S / S\f$. One quadrature pass serves every
 * component, because the integrands are the Bell polynomials of every multi-index of order at most
 * \f$K\f$ evaluated on shared quadrature nodes.
 *
 * \tparam K Derivative order (\f$1 \le K \le 6\f$).
 * \tparam D Continuous distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \return Packed symmetric tensor `sym_tensor<D::n_params, K>` of derivatives.
 *
 * \par Domain and special values
 * - Quiet NaN in every component when \f$y\f$ is at most `d.support_lower()` (\f$\log F = -\infty\f$).
 * - Zero in every component when \f$y\f$ is at least `d.support_upper()` (\f$F = 1\f$).
 * - Quiet NaN in any component whose parameter has finite regularity: that parameter moves a
 *   non-smooth point of \f$\ell\f$ in \f$y\f$, and differentiating the integrand across it would
 *   leave a boundary term.
 *
 * \par Measured accuracy
 * Against closed forms on Cauchy (orders 1 to 6, \f$\sigma = 0.25\f$, \f$y \in [-40, 25]\f$, gcc),
 * worst error over \f$\max(|f|, 1)\f$ is \f$1.8 \times 10^{-15}\f$, \f$1.4 \times 10^{-14}\f$,
 * \f$5.7 \times 10^{-14}\f$, \f$9.1 \times 10^{-13}\f$, \f$2.2 \times 10^{-11}\f$, and
 * \f$5.8 \times 10^{-10}\f$ (test bounds \f$6 \times 10^{-15}\f$, \f$5 \times 10^{-14}\f$,
 * \f$2 \times 10^{-13}\f$, \f$3 \times 10^{-12}\f$, \f$7 \times 10^{-11}\f$, and
 * \f$2 \times 10^{-9}\f$); on logistic at order 6, \f$1.5 \times 10^{-9}\f$ (test bound \f$5 \times 10^{-9}\f$).
 *
 * \see log_ccdf_dk_by_integral(), log_cdf_by_integral(), distrib_log_cdf_dk()
 */
// the derivatives in the parameters of log F and log(1 - F), K = 1..6, by
// quadrature of f B_T(l): one quadrature per component of the tensor
template <int K, class D>
LAPLACE_HD sym_tensor<D::n_params, K> log_cdf_dk_by_integral(const D& d, double y) {
  return detail_generic::log_cdf_side_dk_by_integral<K>(d, y, false);
}

/**
 * \ingroup distrib_generic
 * \brief Parameter derivatives of order \f$K\f$ of \f$\log(1 - F(y))\f$ for a continuous distribution by quadrature.
 *
 * Applies the one-pass Bell-polynomial quadrature of log_cdf_dk_by_integral() to \f$\log(1 - F(y))\f$,
 * integrating the upper tail directly when \f$y \ge \mathrm{center}()\f$ and taking the complement of
 * the lower tail when \f$y < \mathrm{center}()\f$.
 *
 * \tparam K Derivative order (\f$1 \le K \le 6\f$).
 * \tparam D Continuous distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \return Packed symmetric tensor `sym_tensor<D::n_params, K>` of derivatives.
 *
 * \par Domain and special values
 * - Zero in every component when \f$y\f$ is at most `d.support_lower()` (\f$1 - F = 1\f$).
 * - Quiet NaN in every component when \f$y\f$ is at least `d.support_upper()` (\f$\log(1 - F) = -\infty\f$).
 * - Quiet NaN in any component whose parameter has finite regularity.
 *
 * \par Measured accuracy
 * Same grid, worst errors, and test bounds as log_cdf_dk_by_integral().
 *
 * \see log_cdf_dk_by_integral(), log_ccdf_by_integral(), distrib_log_ccdf_dk()
 */
template <int K, class D>
LAPLACE_HD sym_tensor<D::n_params, K> log_ccdf_dk_by_integral(const D& d, double y) {
  return detail_generic::log_cdf_side_dk_by_integral<K>(d, y, true);
}

/**
 * \ingroup distrib_generic
 * \brief Cumulative distribution function \f$F(y)\f$ for a discrete distribution by summation.
 *
 * Computes the exponential of log_cdf_by_sum().
 *
 * \tparam D Discrete distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \return The value of \f$F(y)\f$.
 *
 * \par Domain and special values
 * - If \f$\lfloor y \rfloor\f$ is below `d.support_lower()`, returns \f$0.0\f$.
 * - If \f$\lfloor y \rfloor\f$ is at least `d.support_upper()`, returns \f$1.0\f$.
 *
 * \par Measured accuracy
 * That of log_cdf_by_sum(), passed through the exponential.
 *
 * \see log_cdf_by_sum(), ccdf_by_sum(), distrib_cdf()
 */
template <class D>
LAPLACE_HD double cdf_by_sum(const D& d, double y) { return math::exp(log_cdf_by_sum(d, y)); }

/**
 * \ingroup distrib_generic
 * \brief Complementary cumulative distribution function \f$1 - F(y)\f$ for a discrete distribution by summation.
 *
 * Computes the exponential of log_ccdf_by_sum().
 *
 * \tparam D Discrete distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \return The value of \f$1 - F(y)\f$.
 *
 * \par Domain and special values
 * - If \f$\lfloor y \rfloor\f$ is below `d.support_lower()`, returns \f$1.0\f$.
 * - If \f$\lfloor y \rfloor\f$ is at least `d.support_upper()`, returns \f$0.0\f$.
 *
 * \par Measured accuracy
 * That of log_ccdf_by_sum(), passed through the exponential.
 *
 * \see log_ccdf_by_sum(), cdf_by_sum(), distrib_ccdf()
 */
template <class D>
LAPLACE_HD double ccdf_by_sum(const D& d, double y) { return math::exp(log_ccdf_by_sum(d, y)); }

/**
 * \ingroup distrib_generic
 * \brief Cumulative distribution function \f$F(y)\f$, dispatching to member or generic route by distribution kind.
 *
 * Calls `d.cdf(y)` if provided by distribution `d`; otherwise calls cdf_by_sum() when `D::kind` is
 * `distrib_kind::discrete` and cdf_by_integral() when it is `distrib_kind::continuous`.
 * The choice is made at compile time.
 *
 * \tparam D Distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \return The value of \f$F(y)\f$.
 *
 * \see cdf_by_sum(), cdf_by_integral(), distrib_ccdf(), distrib_log_cdf()
 */
template <class D>
LAPLACE_HD double distrib_cdf(const D& d, double y) {
  if constexpr (requires { d.cdf(y); }) return d.cdf(y);
  else if constexpr (D::kind == distrib_kind::discrete) return cdf_by_sum(d, y);
  else return cdf_by_integral(d, y);
}

/**
 * \ingroup distrib_generic
 * \brief Complementary cumulative distribution function \f$1 - F(y)\f$, dispatching to member or generic route by distribution kind.
 *
 * Calls `d.ccdf(y)` if provided by distribution `d`; otherwise calls ccdf_by_sum() when `D::kind` is
 * `distrib_kind::discrete` and ccdf_by_integral() when it is `distrib_kind::continuous`.
 * The choice is made at compile time.
 *
 * \tparam D Distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \return The value of \f$1 - F(y)\f$.
 *
 * \see ccdf_by_sum(), ccdf_by_integral(), distrib_cdf(), distrib_log_ccdf()
 */
template <class D>
LAPLACE_HD double distrib_ccdf(const D& d, double y) {
  if constexpr (requires { d.ccdf(y); }) return d.ccdf(y);
  else if constexpr (D::kind == distrib_kind::discrete) return ccdf_by_sum(d, y);
  else return ccdf_by_integral(d, y);
}

/**
 * \ingroup distrib_generic
 * \brief Natural logarithm of cumulative distribution function \f$\log F(y)\f$, dispatching to member or generic route by distribution kind.
 *
 * Calls `d.log_cdf(y)` if provided by distribution `d`; otherwise calls log_cdf_by_sum() when `D::kind` is
 * `distrib_kind::discrete` and log_cdf_by_integral() when it is `distrib_kind::continuous`.
 * The choice is made at compile time.
 *
 * \tparam D Distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \return The value of \f$\log F(y)\f$.
 *
 * \see log_cdf_by_sum(), log_cdf_by_integral(), distrib_cdf(), distrib_log_ccdf()
 */
template <class D>
LAPLACE_HD double distrib_log_cdf(const D& d, double y) {
  if constexpr (requires { d.log_cdf(y); }) return d.log_cdf(y);
  else if constexpr (D::kind == distrib_kind::discrete) return log_cdf_by_sum(d, y);
  else return log_cdf_by_integral(d, y);
}

/**
 * \ingroup distrib_generic
 * \brief Natural logarithm of complementary cumulative distribution function \f$\log(1 - F(y))\f$, dispatching to member or generic route by distribution kind.
 *
 * Calls `d.log_ccdf(y)` if provided by distribution `d`; otherwise calls log_ccdf_by_sum() when `D::kind` is
 * `distrib_kind::discrete` and log_ccdf_by_integral() when it is `distrib_kind::continuous`.
 * The choice is made at compile time.
 *
 * \tparam D Distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \return The value of \f$\log(1 - F(y))\f$.
 *
 * \see log_ccdf_by_sum(), log_ccdf_by_integral(), distrib_ccdf(), distrib_log_cdf()
 */
template <class D>
LAPLACE_HD double distrib_log_ccdf(const D& d, double y) {
  if constexpr (requires { d.log_ccdf(y); }) return d.log_ccdf(y);
  else if constexpr (D::kind == distrib_kind::discrete) return log_ccdf_by_sum(d, y);
  else return log_ccdf_by_integral(d, y);
}

/**
 * \ingroup distrib_generic
 * \brief Parameter derivatives of order \f$K\f$ of \f$\log F(y)\f$ for a discrete distribution by summation.
 *
 * With \f$k = \lfloor y \rfloor\f$ and \f$C\f$ a sorted multi-index of parameters,
 * \f$\partial_C F(k) = \sum_{i \le k} p(i) B_C(l(i))\f$, where \f$B_C\f$ is the complete Bell
 * polynomial of the derivatives of \f$l = \log p\f$ over the sub-multisets of \f$C\f$; the same
 * relation inverted gives the derivatives of \f$\log F\f$. The derivatives are taken from the side
 * summed. When the side asked for is the other one, they are converted through the complement; when
 * the atom points on the side summed hold more than half of the mass, the complement uses the directly
 * summed value of the side asked for, as in log_cdf_by_sum(). Atom points the law declares (\ref distrib_atoms "the atom descriptors")
 * that the walk did not reach enter as terms of the same form, so the derivatives of their log masses
 * come through the same Bell polynomial. For a law with atom points, the stopping test of the
 * derivative walk is taken per component. A term at an atom point, or right after one, neither ends
 * the walk nor takes the stopping test, and it restarts the count of quiet steps (the test must hold
 * on two steps in a row). An atom's mass is not the parent's, so a mass that underflows at an atom
 * point does not end the tail.
 *
 * \tparam K Derivative order (\f$1 \le K \le 6\f$).
 * \tparam D Discrete distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \return Packed symmetric tensor \c sym_tensor<D::n_params, K> of derivatives.
 *
 * \par Domain and special values
 * - Quiet NaN when \f$y\f$ is below `d.support_lower()` (\f$\log F = -\infty\f$).
 * - Zero when \f$y\f$ is at least `d.support_upper()` (\f$F = 1\f$).
 * - Quiet NaN in every component when the tail sum reaches \f$2^{26}\f$ terms without converging (see \ref distrib_generic_tail_sum_cap "the discrete tail-sum cap on the module page").
 *
 * \par Measured accuracy
 * On adjusted and inflated atoms over betabinom (0.3, 0.01, 1000), negbin2 (0.5, 1), poisson (30) and poisson (1000), and two inflated atoms over poisson (30), worst errors
 * against mpmath from the definition, over log_cdf_dk_by_sum() and log_ccdf_dk_by_sum() and across
 * the gcc and CUDA builds, are 17.8, 75.3, 95, and 156 eps of the largest component of each order's
 * tensor at orders 1 to 4, and 110 and 267 eps at orders 5 and 6 measured on the host of both
 * builds. The largest errors are pure derivatives in the betabinom's \f$\sigma\f$. At the edges of
 * an adjusted atom over poisson (30) (atoms at 25, 33, 35, and 70, log-ratios from \f$-800\f$ to
 * \f$-60\f$), against mpmath from the definition, the worst errors over gcc and the CUDA build are
 * 4.87, 7.21, 49.4, and 124 eps of the largest component of each order at orders 1 to 4. A walk
 * that ended at the underflowing atom, as the derivative walk did before these rules, was off by up
 * to \f$5.3 \times 10^{15}\f$ eps at order 2 at log-ratio \f$u = -800\f$, and a walk centred on
 * the atom at 33 returned NaN.
 *
 * \see log_ccdf_dk_by_sum(), log_cdf_by_sum(), distrib_log_cdf_dk()
 */
template <int K, class D>
LAPLACE_HD sym_tensor<D::n_params, K> log_cdf_dk_by_sum(const D& d, double y) {
  return detail_generic::log_cdf_side_dk_by_sum<K>(d, y, false);
}

/**
 * \ingroup distrib_generic
 * \brief Parameter derivatives of order \f$K\f$ of \f$\log(1 - F(y))\f$ for a discrete distribution by summation.
 *
 * The route of log_cdf_dk_by_sum() applied to the upper tail \f$\sum_{i > k} p(i)\f$. Atom points
 * the law declares (\ref distrib_atoms "the atom descriptors") that the walk did not reach enter as
 * terms of the same form, so the derivatives of their log masses come through the same Bell polynomial.
 *
 * \tparam K Derivative order (\f$1 \le K \le 6\f$).
 * \tparam D Discrete distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \return Packed symmetric tensor \c sym_tensor<D::n_params, K> of derivatives.
 *
 * \par Domain and special values
 * - Zero when \f$y\f$ is below `d.support_lower()` (\f$1 - F = 1\f$).
 * - Quiet NaN when \f$y\f$ is at least `d.support_upper()` (\f$\log(1 - F) = -\infty\f$).
 * - Quiet NaN in every component when the tail sum reaches \f$2^{26}\f$ terms without converging (see \ref distrib_generic_tail_sum_cap "the discrete tail-sum cap on the module page").
 *
 * \par Measured accuracy
 * On adjusted and inflated atoms over betabinom (0.3, 0.01, 1000), negbin2 (0.5, 1), poisson (30) and poisson (1000), and two inflated atoms over poisson (30), worst errors
 * against mpmath from the definition, over log_cdf_dk_by_sum() and log_ccdf_dk_by_sum() and across
 * the gcc and CUDA builds, are 17.8, 75.3, 95, and 156 eps of the largest component of each order's
 * tensor at orders 1 to 4, and 110 and 267 eps at orders 5 and 6 measured on the host of both
 * builds. The largest errors are pure derivatives in the betabinom's \f$\sigma\f$. At the edges of
 * an adjusted atom over poisson (30) (atoms at 25, 33, 35, and 70, log-ratios from \f$-800\f$ to
 * \f$-60\f$), against mpmath from the definition, the worst errors over gcc and the CUDA build are
 * 4.87, 7.21, 49.4, and 124 eps of the largest component of each order at orders 1 to 4. A walk
 * that ended at the underflowing atom, as the derivative walk did before these rules, was off by up
 * to \f$5.3 \times 10^{15}\f$ eps at order 2 at log-ratio \f$u = -800\f$, and a walk centred on
 * the atom at 33 returned NaN.
 *
 * \see log_cdf_dk_by_sum(), log_ccdf_by_sum(), distrib_log_ccdf_dk()
 */
template <int K, class D>
LAPLACE_HD sym_tensor<D::n_params, K> log_ccdf_dk_by_sum(const D& d, double y) {
  return detail_generic::log_cdf_side_dk_by_sum<K>(d, y, true);
}

/**
 * \ingroup distrib_generic
 * \brief Parameter derivatives of order \f$K\f$ of \f$\log F(y)\f$, dispatching to member or generic route by distribution kind.
 *
 * Calls the distribution's own `log_cdf_dK(y)` when it has one; otherwise calls log_cdf_dk_by_sum()
 * when `D::kind` is `distrib_kind::discrete` and log_cdf_dk_by_integral() when it is `distrib_kind::continuous`.
 * The choice is made at compile time.
 *
 * \tparam K Derivative order (\f$1 \le K \le 6\f$).
 * \see log_cdf_dk_by_sum(), log_cdf_dk_by_integral(), distrib_log_ccdf_dk()
 */
template <int K, class D>
LAPLACE_HD sym_tensor<D::n_params, K> distrib_log_cdf_dk(const D& d, double y) {
  if constexpr (K == 1) {
    if constexpr (requires { d.log_cdf_d1(y); }) return d.log_cdf_d1(y);
    else if constexpr (D::kind == distrib_kind::discrete) return log_cdf_dk_by_sum<1>(d, y);
    else return log_cdf_dk_by_integral<1>(d, y);
  } else if constexpr (K == 2) {
    if constexpr (requires { d.log_cdf_d2(y); }) return d.log_cdf_d2(y);
    else if constexpr (D::kind == distrib_kind::discrete) return log_cdf_dk_by_sum<2>(d, y);
    else return log_cdf_dk_by_integral<2>(d, y);
  } else if constexpr (K == 3) {
    if constexpr (requires { d.log_cdf_d3(y); }) return d.log_cdf_d3(y);
    else if constexpr (D::kind == distrib_kind::discrete) return log_cdf_dk_by_sum<3>(d, y);
    else return log_cdf_dk_by_integral<3>(d, y);
  } else if constexpr (K == 4) {
    if constexpr (requires { d.log_cdf_d4(y); }) return d.log_cdf_d4(y);
    else if constexpr (D::kind == distrib_kind::discrete) return log_cdf_dk_by_sum<4>(d, y);
    else return log_cdf_dk_by_integral<4>(d, y);
  } else if constexpr (K == 5) {
    if constexpr (requires { d.log_cdf_d5(y); }) return d.log_cdf_d5(y);
    else if constexpr (D::kind == distrib_kind::discrete) return log_cdf_dk_by_sum<5>(d, y);
    else return log_cdf_dk_by_integral<5>(d, y);
  } else {
    if constexpr (requires { d.log_cdf_d6(y); }) return d.log_cdf_d6(y);
    else if constexpr (D::kind == distrib_kind::discrete) return log_cdf_dk_by_sum<6>(d, y);
    else return log_cdf_dk_by_integral<6>(d, y);
  }
}

/**
 * \ingroup distrib_generic
 * \brief Parameter derivatives of order \f$K\f$ of \f$\log(1 - F(y))\f$, dispatching to member or generic route by distribution kind.
 *
 * Calls the distribution's own `log_ccdf_dK(y)` when it has one; otherwise calls log_ccdf_dk_by_sum()
 * when `D::kind` is `distrib_kind::discrete` and log_ccdf_dk_by_integral() when it is `distrib_kind::continuous`.
 * The choice is made at compile time.
 *
 * \tparam K Derivative order (\f$1 \le K \le 6\f$).
 * \see log_ccdf_dk_by_sum(), log_ccdf_dk_by_integral(), distrib_log_cdf_dk()
 */
template <int K, class D>
LAPLACE_HD sym_tensor<D::n_params, K> distrib_log_ccdf_dk(const D& d, double y) {
  if constexpr (K == 1) {
    if constexpr (requires { d.log_ccdf_d1(y); }) return d.log_ccdf_d1(y);
    else if constexpr (D::kind == distrib_kind::discrete) return log_ccdf_dk_by_sum<1>(d, y);
    else return log_ccdf_dk_by_integral<1>(d, y);
  } else if constexpr (K == 2) {
    if constexpr (requires { d.log_ccdf_d2(y); }) return d.log_ccdf_d2(y);
    else if constexpr (D::kind == distrib_kind::discrete) return log_ccdf_dk_by_sum<2>(d, y);
    else return log_ccdf_dk_by_integral<2>(d, y);
  } else if constexpr (K == 3) {
    if constexpr (requires { d.log_ccdf_d3(y); }) return d.log_ccdf_d3(y);
    else if constexpr (D::kind == distrib_kind::discrete) return log_ccdf_dk_by_sum<3>(d, y);
    else return log_ccdf_dk_by_integral<3>(d, y);
  } else if constexpr (K == 4) {
    if constexpr (requires { d.log_ccdf_d4(y); }) return d.log_ccdf_d4(y);
    else if constexpr (D::kind == distrib_kind::discrete) return log_ccdf_dk_by_sum<4>(d, y);
    else return log_ccdf_dk_by_integral<4>(d, y);
  } else if constexpr (K == 5) {
    if constexpr (requires { d.log_ccdf_d5(y); }) return d.log_ccdf_d5(y);
    else if constexpr (D::kind == distrib_kind::discrete) return log_ccdf_dk_by_sum<5>(d, y);
    else return log_ccdf_dk_by_integral<5>(d, y);
  } else {
    if constexpr (requires { d.log_ccdf_d6(y); }) return d.log_ccdf_d6(y);
    else if constexpr (D::kind == distrib_kind::discrete) return log_ccdf_dk_by_sum<6>(d, y);
    else return log_ccdf_dk_by_integral<6>(d, y);
  }
}

namespace detail_generic {
template <class D>
concept has_loses_mass = requires(const D& d) { d.loses_mass(); };
}  // namespace detail_generic

/**
 * \ingroup distrib_generic
 * \brief Whether the distribution may keep a total mass below 1.
 *
 * Returns `d.loses_mass()` when the distribution provides that member, and `false` otherwise.
 *
 * \tparam D Distribution type.
 * \param d Distribution object.
 * \return `true` when the law may keep a total mass below 1, `false` otherwise.
 * \see distrib_log_total_mass()
 */
template <class D>
LAPLACE_HD bool distrib_loses_mass(const D& d) {
  if constexpr (detail_generic::has_loses_mass<D>) {
    return d.loses_mass();
  } else {
    (void)d;
    return false;
  }
}

/**
 * \ingroup distrib_generic
 * \brief Natural logarithm of the total mass kept by the distribution.
 *
 * Returns `distrib_log_cdf(d, d.support_upper())` when distrib_loses_mass(d) is `true`, and `0.0`
 * otherwise.
 *
 * \tparam D Distribution type.
 * \param d Distribution object.
 * \return \f$\log M\f$ where \f$M \le 1\f$ is the total mass kept by \p d.
 * \see distrib_loses_mass(), distrib_log_cdf()
 */
template <class D>
LAPLACE_HD double distrib_log_total_mass(const D& d) {
  return distrib_loses_mass(d) ? distrib_log_cdf(d, d.support_upper()) : 0.0;
}

}  // namespace laplace::distrib
