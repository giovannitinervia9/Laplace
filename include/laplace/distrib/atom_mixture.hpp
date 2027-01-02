// A distribution built from another one by putting mass on points of its own
// choosing (laplace::distrib). The plan is note/piano_wrapper.md section 5bis.
//
// Read it as a draw over K = N + 1 cells, the N atoms and the parent:
//
//   1. pick a cell with probability pi_0, ..., pi_{N-1}, pi_N on the open
//      simplex, the last cell being the parent;
//   2. in cell j < N the observation IS point[j]; in cell N it is drawn from
//      the parent, renormalized away from the adjusted atoms only.
//
// Adjusted and inflated differ in one thing and nothing else: whether the
// parent is renormalized off that point. An adjusted atom takes the parent's
// mass there away, an inflated one leaves it, so the parent's own mass adds to
// the cell's. With R = 1 - sum over the adjusted points of p(c_k; theta),
//
//   adjusted:  q_j = pi_j
//   inflated:  q_j = pi_j + pi_N p(c_j; theta) / R
//   elsewhere: the density is pi_N f(y; theta) / R,
//
// so the mode is one bit per atom and it lives in the type, being part of the
// model and never changing during a fit. R is identically one for a continuous
// parent, which has no mass to remove.
//
// The masses are a point of a simplex and not of a box, so they are not
// declared as parameters: the parameters are the free coordinates of the
// additive log-ratio map (bijector/alr.hpp), the parent's cell being the
// reference,
//
//   atom_alr[j] = log( P(Y = point[j]) / P(Y is not an atom) ),
//
// each on the whole line with an identity link, every point of R^N giving a
// valid distribution. They follow the parent's own parameters in theta.
//
// What this file carries today is the adjusted case over a continuous parent,
// which is the one whose derivative tensor is block diagonal: away from the
// atoms l(y) = log pi_N(u) + log f(y; theta) is a sum of two terms, each in one
// block, so every mixed component vanishes identically, and at an atom
// l = log pi_j(u) alone, where no component with a theta index survives. The
// inflated case and the discrete parent, where R depends on theta and an
// inflated atom is a two-term mixture, are step 4 of the plan.
#pragma once

#include <laplace/bijector/alr.hpp>
#include <laplace/distrib/atom_mixture_info.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/distrib/generic_expectation.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/distrib/generic_rng.hpp>
#include <laplace/distrib/generic_start.hpp>
#include <laplace/distrib/removed_points_info.hpp>
#include <laplace/math/elementary.hpp>

#include <array>
#include <vector>

namespace laplace::distrib {

/**
 * \ingroup distrib_atom_mixture
 * \brief Whether an atom replaces the parent's mass at its point or adds to it.
 */
enum class atom_mode : int {
  adjusted,  ///< The parent is renormalized off the point, so the atom's mass replaces the parent's.
  inflated   ///< The parent keeps its mass at the point, so the atom's mass adds to it.
};

/// \ingroup distrib_atom_mixture
/// \brief Shorthand for atom_mode::adjusted in a template argument list.
inline constexpr atom_mode adjusted = atom_mode::adjusted;
/// \ingroup distrib_atom_mixture
/// \brief Shorthand for atom_mode::inflated in a template argument list.
inline constexpr atom_mode inflated = atom_mode::inflated;

namespace detail_atom_mixture {

// The scratch `alr_bijector::inverse_dk` asks for, as a compile-time bound:
// its own scratch_size(), which is (2 + max_order) * max_masks doubles.
inline constexpr int alr_scratch = (2 + bijector::detail_coupled::max_order) * bijector::detail_coupled::max_masks;

// The names of the free coordinates, one per atom. A descriptor's name is a
// const char*, so they are a table and not a formatted string.
inline constexpr const char* alr_names[6] = {"atom_alr1", "atom_alr2", "atom_alr3",
                                             "atom_alr4", "atom_alr5", "atom_alr6"};

// The descriptors of the whole parameter vector: the parent's first, in their
// order, then one per atom. Appending keeps the parent's tensor layout as a
// leading block.
template <class D, int N>
constexpr std::array<distrib_param_info, D::n_params + N> params_of() {
  std::array<distrib_param_info, D::n_params + N> p{};
  for (int j = 0; j < D::n_params; ++j) p[j] = D::params[j];
  for (int j = 0; j < N; ++j)
    p[D::n_params + j] = {alr_names[j],      -distrib_infinity, distrib_infinity, false,
                          infinitely_smooth, false,             infinitely_smooth};
  return p;
}

// d^K log pi_c / du^K along the sorted tuple idx.
//
// With l = log(1 + sum_b e^{u_b}) the log-sum-exp of the free coordinates,
// log pi_c = u_c - l for an atom and log pi_N = -l for the parent's cell, so
// every derivative of order two and above is -d^K l, the same for every cell,
// and only the first order carries the Kronecker delta. Since dl/du_a = pi_a,
//
//   d^K l / du_{a_1} ... du_{a_K} = d^{K-1} pi_{a_1} / du_{a_2} ... du_{a_K},
//
// which is `alr_bijector::inverse_dk<K-1>` read at component a_1. The scratch
// is the bijector's own (512 doubles); on a device that is 4 KB of thread
// stack, which is measured rather than assumed before this runs in a kernel.
template <int K>
LAPLACE_HD double log_cell_dk(const bijector::alr_bijector& b, const double* u, const double* pi, int c,
                              const int (&idx)[K], double* w) {
  if constexpr (K == 1) {
    if (c != idx[0]) return -pi[idx[0]];
    // 1 - pi_c as the sum of the other cells' masses: formed as a difference it carries eps absolute,
    // which is eps / (1 - pi_c) relative when the cell holds nearly all the mass (7.5e6 eps at u = 15)
    double s = 0.0;
    for (int a = 0; a < b.dim; ++a)
      if (a != c) s += pi[a];
    return s;
  } else {
    int rest[K - 1];
    for (int j = 1; j < K; ++j) rest[j - 1] = idx[j];
    double out[8];
    b.template inverse_dk<K - 1>(u, rest, out, w);
    return -out[idx[0]];
  }
}

// d^S pi_c / du^S along the sorted tuple idx, S = 0 giving pi_c itself. The
// order is a run-time number here because the split between the two blocks of
// a component is, so it dispatches over the orders the bijector carries.
LAPLACE_HD double pi_dk(const bijector::alr_bijector& b, const double* u, const double* pi, int c, int s,
                               const int* idx, double* w) {
  if (s == 0) return pi[c];
  double out[8];
  switch (s) {
    case 1: { const int i[1] = {idx[0]}; b.inverse_dk<1>(u, i, out, w); break; }
    case 2: { const int i[2] = {idx[0], idx[1]}; b.inverse_dk<2>(u, i, out, w); break; }
    case 3: { const int i[3] = {idx[0], idx[1], idx[2]}; b.inverse_dk<3>(u, i, out, w); break; }
    case 4: { const int i[4] = {idx[0], idx[1], idx[2], idx[3]}; b.inverse_dk<4>(u, i, out, w); break; }
    case 5: { const int i[5] = {idx[0], idx[1], idx[2], idx[3], idx[4]}; b.inverse_dk<5>(u, i, out, w); break; }
    default: { const int i[6] = {idx[0], idx[1], idx[2], idx[3], idx[4], idx[5]}; b.inverse_dk<6>(u, i, out, w); break; }
  }
  return out[c];
}

// d^S of the categorical information I_ab = pi_a (delta_ab - pi_b) in the free
// coordinates. Since I_ab is the second derivative of the log-sum-exp,
// d^S I_ab = d^{S+1} pi_a / du_b du_{idx}.
LAPLACE_HD double categorical_info_dk(const bijector::alr_bijector& b, const double* u, const double* pi,
                                             int a, int bb, int s, const int* idx, double* w) {
  int t[7];
  int n = 0;
  t[n++] = bb;
  for (int j = 0; j < s; ++j) t[n++] = idx[j];
  for (int i = 1; i < n; ++i) {  // insertion sort, n at most seven
    const int v = t[i];
    int k = i - 1;
    while (k >= 0 && t[k] > v) { t[k + 1] = t[k]; --k; }
    t[k + 1] = v;
  }
  return pi_dk(b, u, pi, a, n, t, w);
}

// The parent's log F (upper = false) or log(1 - F) derivative tensors for every
// order one to K, laid out one after the other, so that a sub-multiset of a
// component's parent indices can be read without recomputing a tensor.
template <int Q, int K>
struct flat_tensors {
  LAPLACE_HD static constexpr int offset(int t) {
    int o = 0;
    for (int j = 1; j < t; ++j) o += sym_tensor_size(Q, j);
    return o;
  }
  static constexpr int total = offset(K) + sym_tensor_size(Q, K);
  double v[total];

  // the same components written from outside, for a quantity this file builds
  LAPLACE_HD void set(int t, int pos, double value) { v[offset(t) + pos] = value; }

  // the parent's own log value (log density or log mass) at a point, every order
  template <class D, int T>
  LAPLACE_HD void fill_value_order(const D& p, double y) {
    const auto tt = [&] {
      if constexpr (D::kind == distrib_kind::continuous) {
        if constexpr (T == 1) return p.logpdf_d1(y);
        else if constexpr (T == 2) return p.logpdf_d2(y);
        else if constexpr (T == 3) return p.logpdf_d3(y);
        else if constexpr (T == 4) return p.logpdf_d4(y);
        else if constexpr (T == 5) return p.logpdf_d5(y);
        else return p.logpdf_d6(y);
      } else {
        if constexpr (T == 1) return p.logpmf_d1(y);
        else if constexpr (T == 2) return p.logpmf_d2(y);
        else if constexpr (T == 3) return p.logpmf_d3(y);
        else if constexpr (T == 4) return p.logpmf_d4(y);
        else if constexpr (T == 5) return p.logpmf_d5(y);
        else return p.logpmf_d6(y);
      }
    }();
    for (int i = 0; i < tt.size; ++i) v[offset(T) + i] = tt[i];
    if constexpr (T < K) fill_value_order<D, T + 1>(p, y);
  }

  template <class D>
  LAPLACE_HD void fill_value(const D& p, double y) {
    fill_value_order<D, 1>(p, y);
  }

  template <class D, int T>
  LAPLACE_HD void fill_order(const D& p, double y, bool upper) {
    // through the dispatchers, so that a parent without closed cumulative derivatives gets the generic ones
    const auto tt = upper ? distrib_log_ccdf_dk<T>(p, y) : distrib_log_cdf_dk<T>(p, y);
    for (int i = 0; i < tt.size; ++i) v[offset(T) + i] = tt[i];
    if constexpr (T < K) fill_order<D, T + 1>(p, y, upper);
  }

  template <class D>
  LAPLACE_HD void fill(const D& p, double y, bool upper) {
    fill_order<D, 1>(p, y, upper);
  }

  // the component of order t at the sorted multi-index idx
  LAPLACE_HD double at(int t, const int* idx) const {
    int pos = 0, prev = 0;
    for (int j = 0; j < t; ++j) {
      for (int w = prev; w < idx[j]; ++w) pos += binomial_coef(Q - w + t - j - 2, t - j - 1);
      prev = idx[j];
    }
    return v[offset(t) + pos];
  }
};

// y_regularity belongs to a continuous distribution alone, so the wrapper
// inherits it instead of declaring it: a discrete parent has none, and nvcc
// instantiates every static member of a class eagerly, where gcc waits for a
// use, so declaring it unconditionally is an error on one compiler and not the
// other.
template <class D, distrib_kind K>
struct observation_regularity {};

template <class D>
struct observation_regularity<D, distrib_kind::continuous> {
  /// Differentiability order of \f$\log f\f$ in the observation, away from the atoms.
  static constexpr int y_regularity = D::y_regularity;
};

// log of a sum of n terms given on the log scale, the largest factored out; NaN when any term is NaN
// (a cumulative value of the parent that did not converge)
LAPLACE_HD double log_sum_exp(const double* l, int n) {
  for (int i = 0; i < n; ++i)
    if (l[i] != l[i]) return l[i];
  double m = -distrib_infinity;
  for (int i = 0; i < n; ++i) m = l[i] > m ? l[i] : m;
  if (!(m > -distrib_infinity)) return -distrib_infinity;
  if (m == distrib_infinity) return distrib_infinity;
  double s = 0.0;
  for (int i = 0; i < n; ++i) s += math::exp(l[i] - m);
  return m + math::log(s);
}

// What the log value and its derivatives to order N read that does not depend on y: the cells' log masses
// lpi and masses pi, log R, and the derivatives of log R. An evaluation at one point fills only the fields
// it reads.
template <int Q, int N>
struct y_free_values {
  double lpi[7];
  double lr;
  double pi[7];
  flat_tensors<Q, N> rt;
};

// log of the mass of a count law d beyond last, summed upward from last + 1. The sum ends at the end of the
// support, or where the terms still to come, taken as a geometric series of the last ratio, are below 2^-60
// of it; NaN when neither happens within max_terms terms.
template <class D>
LAPLACE_HD double log_mass_beyond(const D& d, double last, int max_terms) {
  const double l0 = d.logpmf(last + 1.0);
  double s = 1.0, prev = 1.0;
  for (int n = 2; n <= max_terms; ++n) {
    if (last + n > d.support_upper()) return l0 + math::log(s);
    const double t = math::exp(d.logpmf(last + n) - l0), r = t / prev;
    s += t;
    if (r < 1.0 && t * r <= 0x1p-60 * s * (1.0 - r)) return l0 + math::log(s);
    prev = t;
  }
  return math::detail::quiet_nan();
}

}  // namespace detail_atom_mixture

/**
 * \ingroup distrib_atom_mixture
 * \brief A parent distribution with mass added on points of its own choosing.
 *
 * \tparam D Parent distribution type.
 * \tparam M One atom_mode per atom; their number is the number of atoms.
 */
template <class D, atom_mode... M>
struct atom_mixture_distrib : detail_atom_mixture::observation_regularity<D, D::kind> {
  static_assert(!distrib_is_censored<D>(),
                "atom_mixture_distrib cannot wrap a censored distribution: build the atom mixture first, then wrap "
                "it in censored_distrib");
  /// Number of atoms the wrapper places.
  static constexpr int n_atom_points = static_cast<int>(sizeof...(M));
  static_assert(n_atom_points >= 1 && n_atom_points <= 6,
                "atom_mixture_distrib carries one to six atoms");
  /// Whether any atom adds to the parent's mass instead of replacing it.
  static constexpr bool any_inflated = ((M == atom_mode::inflated) || ...);
  // A continuous parent took two atoms at most until 2026-11-17, because a
  // declared atom had to be a panel boundary and the only way to say so was
  // y_kinks(), which carries two points. That reason is gone: a quadrature of
  // the density is kept off the atoms by its integrand, which returns zero
  // there, and the panel routines are given the atom points separately. So the
  // limit is six for either kind, the one above (Giovanni, 2026-11-17). Six
  // fits: detail_generic::density_cuts writes the parent's kinks and then the
  // atom points, at most 8, a distrib_kinks never holding more than 2, and
  // panels_quad reads 8 interior cuts into a cut[10] it also puts the centre
  // in and an ends[12], so 9 and 11 of them are used at six atoms
  // (docs/numerics.md, "The generic cumulative routes of a law that carries
  // atoms"). What six costs is the order-6 tensor over D::n_params + 6
  // parameters, binomial(D::n_params + 11, 6) components, which is the user's
  // to pay and not a limit of this file.
  static_assert(D::kind == distrib_kind::discrete || !any_inflated,
                "a continuous parent has no mass at a point to inflate, and inflating one is the same model as "
                "adjusting it: use atom_mode::adjusted, or the factory zero_adjusted");
  // The parent is renormalized off the adjusted points only, so the constant R
  // below is one whenever the parent puts no mass on them, which is every
  // continuous parent. Where it is one the two blocks of the parameters never
  // meet and the closed routes of this file apply; where it is not, the
  // expected information and the cumulative functions are left to the generic
  // routes, which read the derivatives this file supplies.
  /// Whether the parent's cell needs no renormalization, which is what keeps the two blocks apart.
  static constexpr bool unit_renormalization = D::kind == distrib_kind::continuous;
  /// Whether the closed cumulative and quantile routes of this file apply, together with the
  /// block-diagonal expected-information route; expected-information members are declared when
  /// \c closed_routes or \c inflated_info_closed holds.
  static constexpr bool closed_routes = unit_renormalization && !any_inflated;
  /// True when the parent is discrete, every atom is inflated, and the parent has its own
  /// `expected_info()` and `expected_info_dk<4>()`, so that the expected information and its
  /// derivatives to order 4 are computed in closed form from the parent's.
  static constexpr bool inflated_info_closed = D::kind == distrib_kind::discrete &&
                                               ((M == atom_mode::inflated) && ...) &&
                                               detail_atom_mixture::parent_has_expected_info<D>;

 private:
  // A discrete parent with every atom adjusted whose own information takes no sum over its support: the
  // blocks stay apart, and the parent's block is pi_N times the closed information of the parent
  // renormalized off the atom points (removed_points_info.hpp), where that route applies at run time.
  static constexpr bool adjusted_info_closed = D::kind == distrib_kind::discrete &&
                                               ((M == atom_mode::adjusted) && ...) &&
                                               detail_removed_info::support_free_parent<D>;
  static constexpr bool has_removed_points =
      D::kind == distrib_kind::discrete && ((M == atom_mode::adjusted) || ...);

  // The parent's factor of the information's parent block at order K: the parent's own information, or
  // the closed one of the parent renormalized off the atom points (whose route the caller has checked).
  template <int K>
  LAPLACE_HD expected_info_result<D::n_params, K> parent_block_info() const {
    if constexpr (adjusted_info_closed) {
      expected_info_result<D::n_params, K> o;
      detail_removed_info::removed_info<K>(parent, point, n_atom_points, math::detail::quiet_nan(), nullptr, o);
      return o;
    } else {
      return distrib_expected_info<K>(parent);
    }
  }

  // Whether the closed route of the parent block applies at these parameters (always, unless adjusted).
  LAPLACE_HD bool parent_block_closed() const {
    if constexpr (adjusted_info_closed) {
      expected_info_result<D::n_params, 0> o;
      return detail_removed_info::removed_info<0>(parent, point, n_atom_points, math::detail::quiet_nan(), nullptr, o);
    } else {
      return true;
    }
  }

 public:
  /// The wrapped distribution.
  D parent;
  /// Free coordinates of the additive log-ratio map, one per atom, on the whole line.
  double atom_alr[n_atom_points];
  /// Where each atom sits; fixed, and independent of the parameters.
  double point[n_atom_points];

  /// Distribution kind, the parent's.
  static constexpr distrib_kind kind = D::kind;
  /// Number of natural parameters: the parent's, then one free coordinate per atom.
  static constexpr int n_params = D::n_params + n_atom_points;
  /// Number of atoms carrying mass beyond what \c kind implies: none when the parent is discrete, its
  /// support points already being mass.
  static constexpr int n_atoms = D::kind == distrib_kind::continuous ? n_atom_points : 0;
  /// Number of per-unit data fields, the parent's (distrib_n_data()).
  static constexpr int n_data = distrib_n_data<D>();
  /// Whether the unit's data fields hold points of the response's scale, as the parent's (distrib_has_response_bounds()).
  static constexpr bool has_response_bounds = distrib_has_response_bounds<D>();
  /// Descriptors of the data fields, the parent's (null when it has none).
  static constexpr const distrib_data_info* data_fields = distrib_data_fields<D>();

  /**
   * \brief The law of one observation unit: the atom points unchanged, the parent's law of the unit and the unit's log-ratio coordinates.
   * \param theta The unit's parameters: the parent's \f$P\f$, then one coordinate per atom.
   * \param fields The unit's data fields (the parent's).
   * \return A copy of this law with parent distrib_at_unit(parent, theta, fields) and atom_alr[j] =
   *         theta[P + j].
   */
  LAPLACE_HD atom_mixture_distrib at_unit(const double* theta, const double* fields) const {
    atom_mixture_distrib m = *this;
    m.parent = distrib_at_unit(parent, theta, fields);
    for (int j = 0; j < n_atom_points; ++j) m.atom_alr[j] = theta[D::n_params + j];
    return m;
  }
  /**
   * \brief The parameters, the inverse of at_unit() in \f$\theta\f$ (host).
   * \return The parent's \f$P\f$ (distrib_param_values(parent)), then atom_alr.
   */
  std::array<double, n_params> param_values() const {
    std::array<double, n_params> p;
    const auto q = distrib_param_values(parent);
    for (int j = 0; j < D::n_params; ++j) p[j] = q[j];
    for (int j = 0; j < n_atom_points; ++j) p[D::n_params + j] = atom_alr[j];
    return p;
  }

 private:
  static constexpr std::array<distrib_param_info, n_params> params_ =
      detail_atom_mixture::params_of<D, n_atom_points>();

 public:
  /// Descriptors of the parameters, the parent's followed by the free coordinates.
  static constexpr const distrib_param_info* params = params_.data();


  /**
   * \brief Returns the additive log-ratio map over the atoms and the parent's cell.
   * \return An \c alr_bijector of \c n_atom_points + 1 cells.
   */
  LAPLACE_HD bijector::alr_bijector cell_map() const { return bijector::alr_bijector(n_atom_points + 1); }

  /**
   * \brief Writes the log masses of the atoms and of the parent's cell.
   * \param lpi Output buffer of \c n_atom_points + 1 doubles, the parent's cell last.
   */
  LAPLACE_HD void log_cells(double* lpi) const {
    double w[1];
    cell_map().inverse_log(atom_alr, lpi, w);
  }

  /**
   * \brief Position of atom \f$i\f$.
   * \param i Atom index.
   * \return \c point[i].
   */
  LAPLACE_HD double atom_point(int i) const { return point[i]; }

  /**
   * \brief Whether atom \f$i\f$ counts in a tail at \f$y\f$.
   * \param i Atom index. \param y Observation point.
   * \param upper \c true for \f$1 - F\f$, \c false for \f$F\f$.
   * \param before \c true for the limit from the left, which puts an atom at \p y in the upper tail.
   * \return The answer.
   */
  LAPLACE_HD bool atom_on_side(int i, double y, bool upper, bool before) const {
    const bool above = before ? point[i] >= y : point[i] > y;
    return above == upper;
  }

  /**
   * \brief Log mass the law puts on atom \f$i\f$.
   * \param i Atom index.
   * \return \f$\log \pi_i\f$, the parent having no mass at the point.
   */
  LAPLACE_HD double atom_log_mass(int i) const {
    double lpi[7];
    log_cells(lpi);
    return lpi[i];
  }

  /**
   * \brief Index of the atom at \f$y\f$, or \f$-1\f$ when \f$y\f$ is not one.
   * \param y Observation point.
   * \return The atom's index, or \f$-1\f$.
   */
  LAPLACE_HD int atom_at(double y) const {
    for (int i = 0; i < n_atom_points; ++i)
      if (y == point[i]) return i;
    return -1;
  }

  /**
   * \brief The parent's own log density or log mass, by its kind.
   * \param y Observation point.
   * \return \c parent.logpdf(y) for a continuous parent, \c parent.logpmf(y) for a discrete one.
   */
  LAPLACE_HD double parent_log_value(double y) const {
    if constexpr (D::kind == distrib_kind::continuous) return parent.logpdf(y);
    else return parent.logpmf(y);
  }

  /**
   * \brief Evaluates \f$\log R\f$, the mass the parent keeps once the adjusted atoms are taken from it.
   *
   * While the adjusted points hold at most half of the parent's mass, R is one minus their mass. Above that, the
   * complement of the largest mass comes from expm1 of its logarithm. Where the adjusted points are the lowest of
   * the support and hold almost everything, R is the sum of the masses beyond them. Any other set of adjusted
   * points that holds almost all the mass keeps the subtraction, which loses digits.
   * \return Zero whenever the parent puts no mass on an adjusted point, which is every continuous parent.
   */
  LAPLACE_HD double log_renorm() const {
    if constexpr (unit_renormalization) {
      return 0.0;
    } else {
      return parent_kept_mass().log_value;
    }
  }

  /**
   * \brief Evaluates the log-density, or the log mass where the law has one.
   * \param y Observation point.
   * \return The log mass at an atom and \f$\log \pi_N + \log f(y) - \log R\f$ elsewhere. Where \f$R\f$ has
   * underflowed to \f$0\f$ it is \f$-\infty\f$ there, a guard for a line search and not the limit of the law, which
   * can be finite: a Poisson truncated at zero tends to all its mass at \f$y = 1\f$ as \f$\mu \to 0\f$.
   */
  LAPLACE_HD double log_value(double y) const {
    detail_atom_mixture::y_free_values<D::n_params, 1> f;
    fill_y_free<1>(f, 0, atom_at(y), false);
    return log_value(y, f);
  }

  /**
   * \brief Evaluates the part of the log-density and of its derivatives to order \f$N\f$ that does not
   * depend on \f$y\f$: the cells' masses and their logarithms, \f$\log R\f$ and its derivatives.
   *
   * A caller that evaluates the law at many points computes it once and passes it to
   * log_value(double, const T&) and log_value_dk(double, const T&).
   * \tparam N Highest derivative order, \f$1 \le N \le 6\f$.
   * \return The terms.
   */
  template <int N>
  LAPLACE_HD detail_atom_mixture::y_free_values<D::n_params, N> y_free_terms() const {
    static_assert(N >= 1 && N <= 6, "orders one to six");
    detail_atom_mixture::y_free_values<D::n_params, N> f;
    fill_y_free<N>(f, 0, -1, true);
    return f;
  }

  /**
   * \brief Evaluates the log-density given the terms that do not depend on \f$y\f$.
   * \tparam N Order of the terms.
   * \param y Observation point.
   * \param f The terms, from y_free_terms().
   * \return The log mass at an atom and \f$\log \pi_N + \log f(y) - \log R\f$ elsewhere. Where \f$R\f$ has
   * underflowed to \f$0\f$ it is \f$-\infty\f$ there, a guard for a line search and not the limit of the law, which
   * can be finite: a Poisson truncated at zero tends to all its mass at \f$y = 1\f$ as \f$\mu \to 0\f$.
   */
  template <int N>
  LAPLACE_HD double log_value(double y, const detail_atom_mixture::y_free_values<D::n_params, N>& f) const {
    const int i = atom_at(y);
    const double lr = f.lr;
    if (i >= 0) {
      if constexpr (!any_inflated) {
        return f.lpi[i];
      } else {
        constexpr bool md[] = {(M == atom_mode::inflated)...};
        if (!md[i]) return f.lpi[i];
        if (lr == -distrib_infinity) return f.lpi[i];  // the parent gives nothing to the point, as below
        const double a = f.lpi[i], b = f.lpi[n_atom_points] + parent_log_value(point[i]) - lr;
        const double term[2] = {a, b};
        return detail_atom_mixture::log_sum_exp(term, 2);
      }
    }
    // no mass of the parent is left off the adjusted points (its mean has underflowed to 0): an infinite objective for
    // the line search, not the limit of the law, which can be finite (log pi_N at y = 1 for a Poisson adjusted at 0)
    if (lr == -distrib_infinity) return -distrib_infinity;
    return f.lpi[n_atom_points] + parent_log_value(y) - lr;
  }

  /**
   * \brief Evaluates the derivatives of order \f$K\f$ of the log-density in the parameters.
   *
   * Away from the atoms the log-density is a sum of one term in the parent's parameters and one in
   * the free coordinates, so every mixed component is zero; at an atom only the free coordinates
   * appear.
   * \tparam K Derivative order, \f$1 \le K \le 6\f$.
   * \param y Observation point.
   * \return The packed symmetric tensor of order \f$K\f$.
   */
  template <int K>
  LAPLACE_HD sym_tensor<n_params, K> log_value_dk(double y) const {
    static_assert(K >= 1 && K <= 6, "orders one to six");
    detail_atom_mixture::y_free_values<D::n_params, K> f;
    fill_y_free<K>(f, K, atom_at(y), false);
    return log_value_dk<K>(y, f);
  }

  /**
   * \brief Evaluates the derivatives of order \f$K\f$ of the log-density given the terms that do not
   * depend on \f$y\f$.
   * \tparam K Derivative order, \f$1 \le K \le N\f$.
   * \tparam N Order of the terms.
   * \param y Observation point.
   * \param f The terms, from y_free_terms().
   * \return The packed symmetric tensor of order \f$K\f$.
   */
  template <int K, int N>
  LAPLACE_HD sym_tensor<n_params, K> log_value_dk(double y, const detail_atom_mixture::y_free_values<D::n_params, N>& f) const {
    static_assert(K >= 1 && K <= N && N <= 6, "orders one to N, N at most six");
    constexpr int P = n_params, Q = D::n_params;
    sym_tensor<P, K> t;
    const int at = atom_at(y);
    constexpr bool md[] = {(M == atom_mode::inflated)...};
    if constexpr (any_inflated) {
      // an inflated atom is the one case that is a sum rather than a sum of
      // logarithms: the cell's own mass and the parent's share of the point
      if (at >= 0 && md[at]) {
        bool in_sum[6] = {};
        in_sum[at] = true;
        detail_atom_mixture::flat_tensors<Q, K> gt;
        gt.fill_value(parent, point[at]);
        if constexpr (!unit_renormalization) {
          for (int tt = 1; tt <= K; ++tt)
            for (int i = 0; i < sym_tensor_size(Q, tt); ++i)
              gt.set(tt, i, gt.v[gt.offset(tt) + i] - f.rt.v[f.rt.offset(tt) + i]);
        }
        return log_two_part_dk<K>(in_sum, parent_log_value(point[at]) - f.lr, gt);
      }
    }
    const auto b = cell_map();
    const int cell = at >= 0 ? at : n_atom_points;
    double w[detail_atom_mixture::alr_scratch];
    // the parent's tensor, once: away from the atoms it is the whole block in
    // the parent's own parameters, less the renormalization, and at an atom no
    // such component survives
    sym_tensor<Q, K> pt;
    if (at < 0) {
      if constexpr (D::kind == distrib_kind::continuous) pt = parent.template logpdf_dk<K>(y);
      else pt = parent.template logpmf_dk<K>(y);
      if constexpr (!unit_renormalization) {
        bool lost = false;
        for (int i = 0; i < sym_tensor<Q, K>::size; ++i) {
          pt[i] -= f.rt.v[f.rt.offset(K) + i];
          lost = lost || pt[i] != pt[i];
        }
        if constexpr (D::kind != distrib_kind::continuous) {
          // A mean so small that both terms overflow, at a count that keeps its mass as the mean goes to 0 (1, for a
          // law adjusted at 0): the derivative is finite, its digits are lost, and 0 stands for it. A count whose mass
          // goes to 0 is below exp(-100) by then and keeps the NaN.
          if (lost && logpmf(y) > -50.0)
            for (int i = 0; i < sym_tensor<Q, K>::size; ++i)
              if (pt[i] != pt[i]) pt[i] = 0.0;
        }
      }
    }
    int idx[K];
    for (int j = 0; j < K; ++j) idx[j] = 0;
    for (;;) {
      if (idx[0] >= Q) {  // every index a free coordinate
        int u[K];
        for (int j = 0; j < K; ++j) u[j] = idx[j] - Q;
        t[sym_tensor_position<P, K>(idx)] = detail_atom_mixture::log_cell_dk<K>(b, atom_alr, f.pi, cell, u, w);
      } else if (at < 0 && idx[K - 1] < Q) {  // every index a parent parameter
        t[sym_tensor_position<P, K>(idx)] = pt[sym_tensor_position<Q, K>(idx)];
      }  // mixed, or a parent index at an atom: zero
      int j = K - 1;
      while (j >= 0 && idx[j] == P - 1) --j;
      if (j < 0) break;
      const int v = idx[j] + 1;
      for (int m = j; m < K; ++m) idx[m] = v;
    }
    return t;
  }

  /**
   * \brief Derivatives of order \f$J\f$ in \f$y\f$ and \f$K\f$ in the parameters of the log-density.
   *
   * Away from the atoms the log-density is \f$\log \pi_N(u) + \log f(y)\f$ less the renormalization,
   * and neither the cell's mass nor the renormalization depends on \f$y\f$, so for \f$J \ge 1\f$ every
   * component carrying a free coordinate vanishes and what is left is the parent's own tensor over its
   * own parameters. At an atom a derivative in \f$y\f$ has no meaning, the derivative of a mass not
   * being a quantity (\ref distrib_atoms "the atom descriptors"), and every component is a quiet NaN,
   * so that a caller which asks there reads a signal rather than the parent's density derivative.
   * \tparam J Derivative order in \f$y\f$.
   * \tparam K Derivative order in the parameters, with \f$J + K \le 6\f$.
   * \param y Observation point.
   * \return The packed symmetric tensor of order \f$K\f$ holding the \f$J\f$-th derivative in \f$y\f$.
   */
  template <int J, int K>
  LAPLACE_HD sym_tensor<n_params, K> logpdf_dy_dk(double y) const requires(D::kind == distrib_kind::continuous) {
    static_assert(J >= 0 && K >= 0 && J + K <= 6, "total order at most six");
    constexpr int P = n_params, Q = D::n_params;
    sym_tensor<P, K> t;
    if constexpr (J == 0) {
      if constexpr (K == 0) t[0] = logpdf(y);
      else t = log_value_dk<K>(y);
      return t;
    } else {
      if (atom_at(y) >= 0) {
        for (int i = 0; i < sym_tensor<P, K>::size; ++i) t[i] = math::detail::quiet_nan();
        return t;
      }
      const auto pt = parent.template logpdf_dy_dk<J, K>(y);
      if constexpr (K == 0) {
        t[0] = pt[0];
      } else {
        int idx[K];
        for (int j = 0; j < K; ++j) idx[j] = 0;
        for (;;) {
          // only a component whose every index is a parent parameter survives
          if (idx[K - 1] < Q) t[sym_tensor_position<P, K>(idx)] = pt[sym_tensor_position<Q, K>(idx)];
          int j = K - 1;
          while (j >= 0 && idx[j] == P - 1) --j;
          if (j < 0) break;
          const int v = idx[j] + 1;
          for (int m = j; m < K; ++m) idx[m] = v;
        }
      }
      return t;
    }
  }

  /// \brief Evaluates the first derivatives of the log-density. \param y Observation point. \return Order-1 tensor.
  LAPLACE_HD sym_tensor<n_params, 1> logpdf_d1(double y) const requires(D::kind == distrib_kind::continuous) { return log_value_dk<1>(y); }
  /// \brief Derivatives of order 1 of the log-mass. \param y Observation point. \return Order-1 tensor.
  LAPLACE_HD sym_tensor<n_params, 1> logpmf_d1(double y) const requires(D::kind == distrib_kind::discrete) { return log_value_dk<1>(y); }
  /// \brief Evaluates the second derivatives of the log-density. \param y Observation point. \return Order-2 tensor.
  LAPLACE_HD sym_tensor<n_params, 2> logpdf_d2(double y) const requires(D::kind == distrib_kind::continuous) { return log_value_dk<2>(y); }
  /// \brief Derivatives of order 2 of the log-mass. \param y Observation point. \return Order-2 tensor.
  LAPLACE_HD sym_tensor<n_params, 2> logpmf_d2(double y) const requires(D::kind == distrib_kind::discrete) { return log_value_dk<2>(y); }
  /// \brief Evaluates the third derivatives of the log-density. \param y Observation point. \return Order-3 tensor.
  LAPLACE_HD sym_tensor<n_params, 3> logpdf_d3(double y) const requires(D::kind == distrib_kind::continuous) { return log_value_dk<3>(y); }
  /// \brief Derivatives of order 3 of the log-mass. \param y Observation point. \return Order-3 tensor.
  LAPLACE_HD sym_tensor<n_params, 3> logpmf_d3(double y) const requires(D::kind == distrib_kind::discrete) { return log_value_dk<3>(y); }
  /// \brief Evaluates the fourth derivatives of the log-density. \param y Observation point. \return Order-4 tensor.
  LAPLACE_HD sym_tensor<n_params, 4> logpdf_d4(double y) const requires(D::kind == distrib_kind::continuous) { return log_value_dk<4>(y); }
  /// \brief Derivatives of order 4 of the log-mass. \param y Observation point. \return Order-4 tensor.
  LAPLACE_HD sym_tensor<n_params, 4> logpmf_d4(double y) const requires(D::kind == distrib_kind::discrete) { return log_value_dk<4>(y); }
  /// \brief Evaluates the fifth derivatives of the log-density. \param y Observation point. \return Order-5 tensor.
  LAPLACE_HD sym_tensor<n_params, 5> logpdf_d5(double y) const requires(D::kind == distrib_kind::continuous) { return log_value_dk<5>(y); }
  /// \brief Derivatives of order 5 of the log-mass. \param y Observation point. \return Order-5 tensor.
  LAPLACE_HD sym_tensor<n_params, 5> logpmf_d5(double y) const requires(D::kind == distrib_kind::discrete) { return log_value_dk<5>(y); }
  /// \brief Evaluates the sixth derivatives of the log-density. \param y Observation point. \return Order-6 tensor.
  LAPLACE_HD sym_tensor<n_params, 6> logpdf_d6(double y) const requires(D::kind == distrib_kind::continuous) { return log_value_dk<6>(y); }
  /// \brief Derivatives of order 6 of the log-mass. \param y Observation point. \return Order-6 tensor.
  LAPLACE_HD sym_tensor<n_params, 6> logpmf_d6(double y) const requires(D::kind == distrib_kind::discrete) { return log_value_dk<6>(y); }

  /**
   * \brief Evaluates the expected Fisher information for continuous parents with adjusted atoms,
   * discrete parents with all inflated atoms, or discrete support-free parents with all adjusted atoms.
   *
   * When \c closed_routes holds, the two blocks separate: the information in the parent's parameters
   * \f$\theta\f$ is the parent's own scaled by the probability \f$\pi_N\f$ of its cell, since its
   * score is zero at an atom; the information in the free coordinates \f$u\f$ is the categorical one,
   * \f$\mathrm{diag}(\pi) - \pi\pi^\top\f$ over the \f$N\f$ atom masses \f$\pi_j\f$, the same
   * whatever cell the observation falls in; and the block between them is zero, the log-density being
   * a sum.
   *
   * When \c inflated_info_closed holds (a discrete parent with every atom inflated, so that atom
   * \f$c_j\f$ has mass \f$q_j = \pi_j + \pi_N p(c_j)\f$ for parent mass \f$p\f$), summing over the
   * non-atom points gives \f$\pi_N \bigl(I_{\mathrm{parent}} + \sum_j p(c_j)\,\nabla_\theta^2 \log p(c_j)\bigr)\f$
   * (the parent's information with the atom points taken out, scaled by \f$\pi_N\f$) in the parent
   * block, \f$\pi_N \bigl(1 - \sum_j p(c_j)\bigr)(-\nabla_u^2 \log \pi_N)\f$ in the free-coordinate
   * block, and zero across; each atom point then adds \f$q_j(-\nabla^2 \log q_j)\f$, with no sum
   * over the support. At an atom point where the parent has no mass (\f$p(c_j) = 0\f$, outside the
   * support), the parent's log-mass derivatives are not read because every parent term of that atom
   * carries zero parent mass; the atom then adds only its own mass \f$\pi_j\f$.
   *
   * When the parent is discrete, every atom is \c adjusted, and the parent provides its own information
   * to order 4 with \c expected_info_support_free = true, the two blocks separate as in \c closed_routes
   * with the parent block given by \f$\pi_N I_T(\theta)\f$, where \f$I_T\f$ is the closed expected
   * information of the parent renormalized off the atom points (\ref distrib_truncated "the truncated distribution page"),
   * whenever \f$0 < A \le 10\f$ for \f$A = \operatorname{tr} I / (R \operatorname{tr} I_T)\f$ with
   * parent information \f$I\f$ and surviving mass \f$R\f$; otherwise
   * the member falls back at run time to expected_info_by_integral().
   * \return The packed symmetric matrix of order 2.
   */
  LAPLACE_HD sym_tensor<n_params, 2> expected_info() const requires(closed_routes || inflated_info_closed || adjusted_info_closed) {
    constexpr int P = n_params, Q = D::n_params;
    sym_tensor<P, 2> t;
    double pi[7];
    {
      double w[1];
      cell_map().inverse(atom_alr, pi, w);
    }
    if constexpr (inflated_info_closed) {
      detail_atom_mixture::inflated_info_dk<0, n_atom_points>(parent, pi, point,
                                                              [&](int pr, int, double x) { t[pr] = x; });
      return t;
    }
    if (!parent_block_closed()) return expected_info_by_integral<0, generic_info_form<atom_mixture_distrib>()>(*this);
    const auto ip = parent_block_info<0>();
    for (int a = 0; a < Q; ++a)
      for (int b = a; b < Q; ++b) {
        const int idx[2] = {a, b}, pidx[2] = {a, b};
        t[sym_tensor_position<P, 2>(idx)] = pi[n_atom_points] * ip[sym_tensor_position<Q, 2>(pidx)];
      }
    for (int a = 0; a < n_atom_points; ++a)
      for (int b = a; b < n_atom_points; ++b) {
        const int idx[2] = {Q + a, Q + b};
        t[sym_tensor_position<P, 2>(idx)] = pi[a] * ((a == b ? 1.0 : 0.0) - pi[b]);
      }
    return t;
  }

  /**
   * \brief Evaluates the derivatives of order \f$K\f$ of the expected Fisher information for continuous
   * parents with adjusted atoms, discrete parents with all inflated atoms, or discrete support-free
   * parents with all adjusted atoms.
   *
   * When \c closed_routes holds, each parameter appears in one factor only, so a component with some
   * indices in each block is the plain product of the two factors' derivatives, with no Leibniz sum.
   *
   * When \c inflated_info_closed holds, the derivatives follow term by term by Leibniz over the
   * parent and free-coordinate blocks, with complete Bell polynomials for the derivatives of
   * \f$p(c_j)\f$, the cell masses \f$\pi_k\f$, and \f$\log q_j\f$ (solving \f$\partial_S q_j / q_j = B_S(\log q_j)\f$),
   * with no sum over the support, reading the parent's information of orders \f$0\f$ to \f$K\f$ and
   * its log-mass derivatives to order \f$K + 2\f$ at the atom points. Measured accuracy for the
   * inflated case against `mpmath` references across `poisson`, `negbin2`, and `betabinom` in
   * `tests/distrib/test_atom_inflated_info.cpp` (worst over `gcc` and CUDA builds by order \f$0\f$
   * to \f$4\f$, in \f$\varepsilon\f$ of the pair's or order's largest component): \f$11.3\f$,
   * \f$41.8\f$, \f$19.8\f$, \f$30.7\f$, and \f$40.4\,\varepsilon\f$ (\f$4.8\f$, \f$44\f$, \f$16.4\f$,
   * \f$38.5\f$, and \f$560\,\varepsilon\f$ on `betabinom` cells with an atom outside the support,
   * where \f$560\,\varepsilon\f$ is \f$7 \times 10^{-15}\f$ absolute on zero components).
   *
   * When the parent is discrete, every atom is \c adjusted, and the parent provides its own information
   * to order 4 with \c expected_info_support_free = true, the blocks separate as in \c closed_routes
   * with the parent factor given by the closed derivatives of \f$I_T\f$ off the atom points
   * (\ref distrib_truncated "the truncated distribution page") whenever \f$0 < A \le 10\f$, and
   * otherwise the member falls back at run time to expected_info_by_integral(). Measured accuracy for
   * the adjusted case against `mpmath` references across `poisson` and `negbin2` in
   * `tests/distrib/test_removed_points_info.cpp` stays within the test bounds \f$38.6\f$, \f$147\f$,
   * \f$500\f$, \f$1133\f$, and \f$1740\,\varepsilon\f$ (closed route) and \f$22.8\f$, \f$30.3\f$,
   * \f$50.9\f$, \f$64.7\f$, and \f$81.9\,\varepsilon\f$ (generic fallback) across orders \f$0\f$ to
   * \f$4\f$ on `gcc` and CUDA builds.
   * \tparam K Derivative order, \f$1 \le K \le 4\f$.
   * \return The derivatives, one symmetric tensor per parameter pair.
   */
  template <int K>
  LAPLACE_HD expected_info_tensor<n_params, K> expected_info_dk() const requires(closed_routes || inflated_info_closed || adjusted_info_closed) {
    static_assert(K >= 1 && K <= 4, "orders one to four");
    constexpr int P = n_params, Q = D::n_params;
    expected_info_tensor<P, K> t;
    const auto b = cell_map();
    double pi[7];
    {
      double w[1];
      b.inverse(atom_alr, pi, w);
    }
    if constexpr (inflated_info_closed) {
      detail_atom_mixture::inflated_info_dk<K, n_atom_points>(
          parent, pi, point, [&](int pr, int pos, double x) { t.pair[pr][pos] = x; });
      return t;
    }
    if (!parent_block_closed()) return expected_info_by_integral<K, generic_info_form<atom_mixture_distrib>()>(*this);
    double w[detail_atom_mixture::alr_scratch];
    // A component's indices split into the parent's and the free ones, and
    // each variable sits in one factor only, so the two parts are enumerated
    // apart and multiplied: no Leibniz sum, and no component with indices in
    // both blocks of the information, that block being identically zero.
    fill_info<K, 0>(t, b, pi, w);
    return t;
  }

  /// \brief Evaluates the first derivatives of the expected information. \return Order-1 derivatives.
  LAPLACE_HD expected_info_tensor<n_params, 1> expected_info_d1() const requires(closed_routes || inflated_info_closed || adjusted_info_closed) { return expected_info_dk<1>(); }
  /// \brief Evaluates the second derivatives of the expected information. \return Order-2 derivatives.
  LAPLACE_HD expected_info_tensor<n_params, 2> expected_info_d2() const requires(closed_routes || inflated_info_closed || adjusted_info_closed) { return expected_info_dk<2>(); }
  /// \brief Evaluates the third derivatives of the expected information. \return Order-3 derivatives.
  LAPLACE_HD expected_info_tensor<n_params, 3> expected_info_d3() const requires(closed_routes || inflated_info_closed || adjusted_info_closed) { return expected_info_dk<3>(); }
  /// \brief Evaluates the fourth derivatives of the expected information. \return Order-4 derivatives.
  LAPLACE_HD expected_info_tensor<n_params, 4> expected_info_d4() const requires(closed_routes || inflated_info_closed || adjusted_info_closed) { return expected_info_dk<4>(); }

  /**
   * \brief Evaluates \f$\log F(y)\f$ or \f$\log(1 - F(y))\f$.
   *
   * The side asked for is the mass of the atoms that fall on it plus the parent's cell times the
   * parent's own side, summed on the log scale.
   * \param y Observation point.
   * \param upper \c true for \f$\log(1 - F)\f$, \c false for \f$\log F\f$.
   * \param before \c true for the limit from the left, \f$F(y^-)\f$, which leaves out the mass of an atom at \p y.
   * \return The value.
   */
  LAPLACE_HD double log_cdf_tail(double y, bool upper, bool before = false) const requires(closed_routes) {
    double lpi[7], term[8];
    log_cells(lpi);
    int n = 0;
    for (int i = 0; i < n_atom_points; ++i)
      if (atom_on_side(i, y, upper, before)) term[n++] = lpi[i];
    term[n++] = lpi[n_atom_points] + (upper ? distrib_log_ccdf(parent, y) : distrib_log_cdf(parent, y));
    return detail_atom_mixture::log_sum_exp(term, n);
  }

  /// \brief Evaluates \f$\log F(y)\f$. \param y Observation point. \return The value.
  LAPLACE_HD double log_cdf(double y) const requires(closed_routes) { return log_cdf_tail(y, false); }
  /// \brief Evaluates \f$\log(1 - F(y))\f$. \param y Observation point. \return The value.
  LAPLACE_HD double log_ccdf(double y) const requires(closed_routes) { return log_cdf_tail(y, true); }
  /// \brief Evaluates \f$F(y)\f$. \param y Observation point. \return The value.
  LAPLACE_HD double cdf(double y) const requires(closed_routes) { return math::exp(log_cdf(y)); }
  /// \brief Evaluates \f$1 - F(y)\f$. \param y Observation point. \return The value.
  LAPLACE_HD double ccdf(double y) const requires(closed_routes) { return math::exp(log_ccdf(y)); }

  /**
   * \brief Evaluates the derivatives of order \f$K\f$ of \f$\log F\f$ or of \f$\log(1 - F)\f$.
   *
   * The side asked for is \f$A(u) + \pi_N(u) F_p(y; \theta)\f$ with \f$A\f$ the mass of the atoms on
   * it, so each variable sits in one factor and the derivative of the sum over a sub-multiset is a
   * plain product. The components of \f$\log\f$ of that sum follow by the Bell relation of
   * \ref distrib_generic, read in the ratios \f$\partial_T F / F\f$.
   * \tparam K Derivative order, \f$1 \le K \le 6\f$.
   * \param y Observation point.
   * \param upper \c true for \f$\log(1 - F)\f$, \c false for \f$\log F\f$.
   * \param before \c true for the limit from the left, \f$F(y^-)\f$.
   * \return The packed symmetric tensor of order \f$K\f$.
   */
  template <int K>
  LAPLACE_HD sym_tensor<n_params, K> log_cdf_tail_dk(double y, bool upper, bool before = false) const
      requires(closed_routes) {
    static_assert(K >= 1 && K <= 6, "orders one to six");
    static_assert(unit_renormalization && !any_inflated,
                  "the closed cumulative route is for a parent that keeps its whole mass; otherwise the "
                  "generic routes of generic_cdf.hpp read the derivatives this file supplies");
    bool in_sum[6];
    for (int i = 0; i < n_atom_points; ++i) in_sum[i] = atom_on_side(i, y, upper, before);
    detail_atom_mixture::flat_tensors<D::n_params, K> pct;
    const double lg = upper ? distrib_log_ccdf(parent, y) : distrib_log_cdf(parent, y);
    if (lg == -distrib_infinity || lg == 0.0) {
      // the parent has nothing or everything on the side, as at an atom at the end of its support: that does not move
      for (double& v : pct.v) v = 0.0;
    } else {
      pct.fill(parent, y, upper);
    }
    return log_two_part_dk<K>(in_sum, lg, pct);
  }

  /**
   * \brief Evaluates the derivatives of \f$\log(A + \pi_N g)\f$, with \f$A\f$ a sum of cell masses.
   *
   * Both parts of the sum are a product of a function of the free coordinates and one of the parent's
   * parameters, so the derivative over a sub-multiset is a plain product, and the components of the
   * logarithm follow from the Bell relation read in the ratios \f$\partial_T / \cdot\f$.
   * \tparam K Derivative order.
   * \param in_sum Which atoms contribute their mass to \f$A\f$.
   * \param lg \f$\log g\f$, the factor in the parent's parameters.
   * \param gt The derivatives of \f$\log g\f$, orders one to \f$K\f$.
   * \return The packed symmetric tensor of order \f$K\f$.
   */
  template <int K>
  LAPLACE_HD sym_tensor<n_params, K> log_two_part_dk(const bool* in_sum, double lg,
                                                     const detail_atom_mixture::flat_tensors<D::n_params, K>& gt)
      const {
    constexpr int P = n_params, Q = D::n_params, full = (1 << K) - 1;
    sym_tensor<P, K> t;
    const auto b = cell_map();
    double pi[7], lpi[7];
    {
      double w0[1];
      b.inverse(atom_alr, pi, w0);
      b.inverse_log(atom_alr, lpi, w0);
    }
    double term[8];
    int nt = 0;
    for (int i = 0; i < n_atom_points; ++i)
      if (in_sum[i]) term[nt++] = lpi[i];
    term[nt++] = lpi[n_atom_points] + lg;
    const double lF = detail_atom_mixture::log_sum_exp(term, nt);
    if (!(lF > -distrib_infinity)) {  // the quantity is zero
      for (int i = 0; i < sym_tensor<P, K>::size; ++i) t[i] = math::detail::quiet_nan();
      return t;
    }
    if (lF == 0.0) {  // one: every derivative is zero, unless the sum is only rounded to one and g moves
      bool moves = false;
      for (const double v : gt.v) moves = moves || v != 0.0;
      if (!moves) return t;
    }
    const double g = math::exp(lpi[n_atom_points] + lg - lF);
    const auto& pct = gt;
    const bool* on_side = in_sum;
    double w[detail_atom_mixture::alr_scratch];
    const double F = math::exp(lF);
    int c[K];
    for (int j = 0; j < K; ++j) c[j] = 0;
    for (int comp = 0; comp < sym_tensor<P, K>::size; ++comp) {
      // the parent's ratios over the masks that pick only its own slots
      double up[1 << K], rp[1 << K], r[1 << K], uu[1 << K];
      for (int mask = 0; mask <= full; ++mask) {
        int idx[K];
        int nn = 0;
        bool only_parent = true;
        for (int j = 0; j < K; ++j)
          if (mask >> j & 1) {
            if (c[j] >= Q) only_parent = false;
            else idx[nn++] = c[j];
          }
        up[mask] = (mask != 0 && only_parent) ? pct.at(nn, idx) : 0.0;
      }
      detail_generic::ratios_from_log_tail_dk<K>(up, rp);
      for (int mask = 0; mask <= full; ++mask) {
        int uidx[K];
        int nu = 0;
        int pmask = 0;
        for (int j = 0; j < K; ++j)
          if (mask >> j & 1) {
            if (c[j] >= Q) uidx[nu++] = c[j] - Q;
            else pmask |= 1 << j;
          }
        // d_U pi_N / pi_N times the parent's ratio, plus the atoms when no
        // parent index is taken
        const double dpiN = detail_atom_mixture::pi_dk(b, atom_alr, pi, n_atom_points, nu, uidx, w);
        double v = (dpiN / pi[n_atom_points]) * g * rp[pmask];
        if (pmask == 0) {
          double a = 0.0;
          for (int i = 0; i < n_atom_points; ++i)
            if (on_side[i]) a += detail_atom_mixture::pi_dk(b, atom_alr, pi, i, nu, uidx, w);
          v += a / F;
        }
        r[mask] = v;
      }
      detail_generic::log_tail_dk_from_ratios<K>(r, uu);
      t[comp] = uu[full];
      // the next sorted multi-index
      int j = K - 1;
      while (j >= 0 && c[j] == P - 1) --j;
      if (j < 0) break;
      const int nv = c[j] + 1;
      for (int m = j; m < K; ++m) c[m] = nv;
    }
    return t;
  }

  /// \brief First derivatives of \f$\log F\f$. \param y Observation point. \return Order-1 tensor.
  LAPLACE_HD sym_tensor<n_params, 1> log_cdf_d1(double y) const requires(closed_routes) { return log_cdf_tail_dk<1>(y, false); }
  /// \brief Second derivatives of \f$\log F\f$. \param y Observation point. \return Order-2 tensor.
  LAPLACE_HD sym_tensor<n_params, 2> log_cdf_d2(double y) const requires(closed_routes) { return log_cdf_tail_dk<2>(y, false); }
  /// \brief Third derivatives of \f$\log F\f$. \param y Observation point. \return Order-3 tensor.
  LAPLACE_HD sym_tensor<n_params, 3> log_cdf_d3(double y) const requires(closed_routes) { return log_cdf_tail_dk<3>(y, false); }
  /// \brief Fourth derivatives of \f$\log F\f$. \param y Observation point. \return Order-4 tensor.
  LAPLACE_HD sym_tensor<n_params, 4> log_cdf_d4(double y) const requires(closed_routes) { return log_cdf_tail_dk<4>(y, false); }
  /// \brief Fifth derivatives of \f$\log F\f$. \param y Observation point. \return Order-5 tensor.
  LAPLACE_HD sym_tensor<n_params, 5> log_cdf_d5(double y) const requires(closed_routes) { return log_cdf_tail_dk<5>(y, false); }
  /// \brief Sixth derivatives of \f$\log F\f$. \param y Observation point. \return Order-6 tensor.
  LAPLACE_HD sym_tensor<n_params, 6> log_cdf_d6(double y) const requires(closed_routes) { return log_cdf_tail_dk<6>(y, false); }
  /// \brief First derivatives of \f$\log(1 - F)\f$. \param y Observation point. \return Order-1 tensor.
  LAPLACE_HD sym_tensor<n_params, 1> log_ccdf_d1(double y) const requires(closed_routes) { return log_cdf_tail_dk<1>(y, true); }
  /// \brief Second derivatives of \f$\log(1 - F)\f$. \param y Observation point. \return Order-2 tensor.
  LAPLACE_HD sym_tensor<n_params, 2> log_ccdf_d2(double y) const requires(closed_routes) { return log_cdf_tail_dk<2>(y, true); }
  /// \brief Third derivatives of \f$\log(1 - F)\f$. \param y Observation point. \return Order-3 tensor.
  LAPLACE_HD sym_tensor<n_params, 3> log_ccdf_d3(double y) const requires(closed_routes) { return log_cdf_tail_dk<3>(y, true); }
  /// \brief Fourth derivatives of \f$\log(1 - F)\f$. \param y Observation point. \return Order-4 tensor.
  LAPLACE_HD sym_tensor<n_params, 4> log_ccdf_d4(double y) const requires(closed_routes) { return log_cdf_tail_dk<4>(y, true); }
  /// \brief Fifth derivatives of \f$\log(1 - F)\f$. \param y Observation point. \return Order-5 tensor.
  LAPLACE_HD sym_tensor<n_params, 5> log_ccdf_d5(double y) const requires(closed_routes) { return log_cdf_tail_dk<5>(y, true); }
  /// \brief Sixth derivatives of \f$\log(1 - F)\f$. \param y Observation point. \return Order-6 tensor.
  LAPLACE_HD sym_tensor<n_params, 6> log_ccdf_d6(double y) const requires(closed_routes) { return log_cdf_tail_dk<6>(y, true); }

  /**
   * \brief Evaluates the quantile \f$F^{-1}(p)\f$, which is an atom where \f$F\f$ jumps over \f$p\f$.
   *
   * Walks the atoms in the order of their points: where \f$p\f$ falls below the next jump the answer
   * comes from the parent's own quantile at the probability left to its cell, and where it falls
   * inside a jump the answer is the atom.
   * \param p Probability in \f$(0, 1)\f$.
   * \return The quantile.
   */
  LAPLACE_HD double quantile(double p) const requires(closed_routes) {
    if (!(p > 0.0)) return p == 0.0 ? support_lower() : math::detail::quiet_nan();
    if (!(p < 1.0)) return p == 1.0 ? support_upper() : math::detail::quiet_nan();
    double pi[7];
    {
      double w[1];
      cell_map().inverse(atom_alr, pi, w);
    }
    int ord[6];
    for (int i = 0; i < n_atom_points; ++i) ord[i] = i;
    for (int i = 1; i < n_atom_points; ++i) {  // insertion sort by position, six at most
      const int v = ord[i];
      int k = i - 1;
      while (k >= 0 && point[ord[k]] > point[v]) { ord[k + 1] = ord[k]; --k; }
      ord[k + 1] = v;
    }
    double acc = 0.0;  // the mass of the atoms already passed
    for (int k = 0; k < n_atom_points; ++k) {
      const int i = ord[k];
      const double below = acc + pi[n_atom_points] * math::exp(distrib_log_cdf(parent, point[i]));  // F just below the atom
      if (below != below) return below;  // a cumulative value of the parent that did not converge
      if (p <= below) return distrib_quantile(parent, (p - acc) / pi[n_atom_points]);
      if (p <= below + pi[i]) return point[i];
      acc += pi[i];
    }
    return distrib_quantile(parent, (p - acc) / pi[n_atom_points]);
  }

  /**
   * \brief Draws a variate using an explicit uniform generator.
   *
   * Draws a variate: the cell with one uniform number, then, in the cell of the parent, a variate of the
   * parent's own generator (distrib_rng()). With adjusted atoms on a discrete parent, the parent's variate
   * is given that it is at none of them: one inversion of the parent, without rejection, whatever the mass
   * of the points, or the parent's `positive_rng()` where it has one and the only point is 0.
   * \tparam Gen Generator type providing `std::uint64_t urand64()`.
   * \param gen Generator instance.
   * \return A random draw from this distribution.
   */
  template <class Gen>
  LAPLACE_HD double rng(Gen& gen) const {
    double pi[7];
    {
      double w[1];
      cell_map().inverse(atom_alr, pi, w);
    }
    if (pi[n_atom_points] != pi[n_atom_points]) return math::detail::quiet_nan();
    double u = open_unit_uniform(gen);
    for (int i = 0; i < n_atom_points; ++i) {
      if (u < pi[i]) return point[i];
      u -= pi[i];
    }
    if constexpr (has_removed_points && n_atom_points == 1 && detail_generic::draws_positive<D, Gen>) {
      if (point[0] == 0.0) return parent.positive_rng(gen);
    }
    if constexpr (has_removed_points) return draw_off_removed_points(gen);
    else return distrib_rng(parent, gen);
  }

  /**
   * \brief Draws a variate using the default counter source keyed by `(seed, index)`.
   *
   * Draws a variate: the cell with one uniform number, then, in the cell of the parent, a variate of the
   * parent's own generator (distrib_rng()). With adjusted atoms on a discrete parent, the parent's variate
   * is given that it is at none of them: one inversion of the parent, without rejection, whatever the mass
   * of the points, or the parent's `positive_rng()` where it has one and the only point is 0.
   * \param seed Global random seed.
   * \param index Observation index.
   * \return A random draw from this distribution.
   */
  LAPLACE_HD double rng(std::uint64_t seed, std::uint64_t index) const {
    counter_uniform_source src{seed, index};
    return rng(src);
  }

  /**
   * \brief Returns a starting value read from the sample itself.
   *
   * The cells start at the sample frequencies, an empty one at half an observation so that it starts
   * inside its domain, and the parent starts from the observations that are not at an atom. The
   * statistics are the atoms' counts, which no other distribution asks for, so this is the overload
   * of \ref distrib_start that takes the sample.
   * \param y The sample.
   * \return A distribution of the same shape with its parameters set.
   */
  atom_mixture_distrib start_value(const std::vector<double>& y) const { return start_cells(y, nullptr); }
  /**
   * \brief Returns a starting value read from the sample and the units' data fields, for a parent that declares `start_value(y, data)`.
   *
   * Observations at an atom point are counted for the cells as in start_value(const std::vector<double>&)
   * and their rows of \p data are dropped with them; the parent starts from the remaining observations
   * together with their own units' data fields.
   * \param y The sample.
   * \param data The units' data fields, in `data_fields` order.
   * \return A distribution of the same shape with its parameters set.
   * \exception std::invalid_argument When \p data does not hold distrib_n_data() numbers per unit.
   */
  atom_mixture_distrib start_value(const std::vector<double>& y, const std::vector<double>& data) const
    requires detail_start::has_start_from_data<D>
  {
    return start_cells(y, &data);
  }

 private:
  // the cells from the atoms' counts, the parent from the rest of the sample (and of the data, if given)
  atom_mixture_distrib start_cells(const std::vector<double>& y, const std::vector<double>* data) const {
    constexpr int Q = distrib_n_data<D>();
    if (data && data->size() != y.size() * static_cast<std::size_t>(Q))
      throw std::invalid_argument("start_value: data must hold distrib_n_data() numbers per unit");
    int cnt[6] = {};
    std::vector<double> rest, rest_data;
    rest.reserve(y.size());
    for (std::size_t k = 0; k < y.size(); ++k) {
      const int i = atom_at(y[k]);
      if (i >= 0) {
        ++cnt[i];
      } else {
        rest.push_back(y[k]);
        if (data)
          for (int j = 0; j < Q; ++j) rest_data.push_back((*data)[k * Q + j]);
      }
    }
    const double n = y.empty() ? 1.0 : static_cast<double>(y.size());
    const double floor_p = 0.5 / n;  // half an observation, so that an empty cell starts inside
    atom_mixture_distrib out = *this;
    if constexpr (detail_start::has_start_from_data<D>) {
      out.parent = data ? distrib_start_value(parent, rest, rest_data) : distrib_start_value(parent, rest);
    } else {
      out.parent = distrib_start_value(parent, rest);
    }
    double pc = static_cast<double>(rest.size()) / n;
    if (pc < floor_p) pc = floor_p;
    for (int i = 0; i < n_atom_points; ++i) {
      double q = static_cast<double>(cnt[i]) / n;
      if (q < floor_p) q = floor_p;
      out.atom_alr[i] = math::log(q / pc);
    }
    return out;
  }

 public:
  /// \brief Lower end of the support. \return The lesser of the parent's lower end and the atoms.
  LAPLACE_HD double support_lower() const {
    double lo = parent.support_lower();
    for (int i = 0; i < n_atom_points; ++i) lo = point[i] < lo ? point[i] : lo;
    return lo;
  }
  /// \brief Upper end of the support. \return The greater of the parent's upper end and the atoms.
  LAPLACE_HD double support_upper() const {
    double hi = parent.support_upper();
    for (int i = 0; i < n_atom_points; ++i) hi = point[i] > hi ? point[i] : hi;
    return hi;
  }
  /// \brief Whether the parent keeps a total mass below 1 (transformed_distrib). \return The answer.
  LAPLACE_HD bool loses_mass() const { return distrib_loses_mass(parent); }
  /// \brief Rough location, for placing a quadrature. \return The parent's.
  LAPLACE_HD double center() const { return parent.center(); }
  /// \brief Rough spread, for placing a quadrature. \return The parent's.
  LAPLACE_HD double scale() const { return parent.scale(); }
  /**
   * \brief Mean and variance of the mixture of the atoms and the parent's cell.
   *
   * With \f$\pi_i\f$ the masses of the cells, \f$x_i\f$ the atoms and, for the parent's cell, the mean \f$x_N\f$ and the variance
   * \f$v_N\f$ of the parent without its mass at the adjusted points, the mean is \f$\sum_i \pi_i x_i\f$ and the variance
   * \f$\pi_N v_N + \sum_{j < i} \pi_i \pi_j (x_i - x_j)^2\f$. Declared only when the parent declares them.
   *
   * An infinite variance of the parent makes the variance \f$+\infty\f$. A cell whose mass is 0 in double precision does not count.
   *
   * Over a discrete parent with adjusted points \f$v_N\f$ is a difference: when the parent has almost all its mass on those
   * points and the atoms have little, the variance loses digits.
   * \return The two moments.
   */
  LAPLACE_HD distrib_mean_variance mean_and_variance() const
    requires(declares_mean_and_variance<D>)
  {
    constexpr int N = n_atom_points;
    double w[7], q[N], x[N + 1];
    log_cells(w);
    for (int i = 0; i <= N; ++i) w[i] = math::exp(w[i]);
    const distrib_mean_variance p = parent.mean_and_variance();
    double mean_n = p.mean, var_n = p.variance;  // of the parent off the adjusted points
    if constexpr (D::kind == distrib_kind::discrete) {
      constexpr bool md[] = {(M == atom_mode::inflated)...};
      double removed = 0.0, sum = p.mean, last = 0.0;
      int n_removed = 0;
      for (int i = 0; i < N; ++i) {
        const double lq = md[i] ? -distrib_infinity : parent_log_value(point[i]);
        q[i] = math::exp(lq);
        if (q[i] == 0.0) continue;
        removed += q[i];
        sum -= q[i] * point[i];
        last = lq;
        ++n_removed;
      }
      if (n_removed > 0) {
        const double R = n_removed == 1 ? -Kokkos::expm1(last) : 1.0 - removed;
        mean_n = sum / R;
        // the parent's variance is that of the mixture of the removed points and the rest
        if (p.variance < distrib_infinity) {
          double v = p.variance;
          for (int i = 0; i < N; ++i) {
            if (q[i] == 0.0) continue;
            v -= R * q[i] * ((mean_n - point[i]) * (mean_n - point[i]));
            for (int j = 0; j < i; ++j) v -= q[i] * q[j] * ((point[i] - point[j]) * (point[i] - point[j]));
          }
          var_n = v / R;
        }
      }
    } else {
      (void)q;
    }
    for (int i = 0; i < N; ++i) x[i] = point[i];
    x[N] = mean_n;
    // a mass of 0 is skipped: 0 times an infinite moment would be NaN
    distrib_mean_variance r{0.0, w[N] == 0.0 ? 0.0 : w[N] * var_n};
    for (int i = 0; i <= N; ++i) {
      if (w[i] == 0.0) continue;
      r.mean += w[i] * x[i];
      for (int j = 0; j < i; ++j)
        if (w[j] != 0.0 && x[j] != x[i]) r.variance += w[i] * w[j] * ((x[i] - x[j]) * (x[i] - x[j]));
    }
    return r;
  }

  /**
   * \brief Non-smooth points of \f$\log f\f$ in \f$y\f$, the parent's; an atom is not one of them.
   *
   * The continuous part of the mixture is the parent's density times one constant, so it has exactly
   * the parent's kinks and the parent's regularity in \f$y\f$, and \c continuous_order is forwarded
   * as it comes. The atom positions are not reported here: a quadrature of the density is kept off
   * them by its integrand, which returns zero at an atom point, and the panel routines are given
   * those points separately (\ref distrib_atoms "the atom descriptors";
   * `docs/numerics.md`, "The generic cumulative routes of a law that carries atoms"). Reporting them
   * here instead dropped the parent's own kinks, so an atom mixture over \ref laplace::distrib::laplace1_distrib
   * "laplace1_distrib" or \ref laplace::distrib::enet_distrib "enet_distrib" lost the kink at \f$\mu\f$
   * that each of them declares.
   * \return The parent's kinks, or none when it declares none.
   */
  LAPLACE_HD distrib_kinks y_kinks() const {
    if constexpr (requires { parent.y_kinks(); }) return parent.y_kinks();
    else return distrib_kinks{};
  }

  /**
   * \brief Non-smooth points of a parameter placed by the observation.
   * \param j Parameter index.
   * \param y Observation point.
   * \return The parent's for one of its parameters, none for a free coordinate.
   */
  LAPLACE_HD distrib_kinks param_kinks(int j, double y) const {
    if (j < D::n_params) return parent.param_kinks(j, y);
    return distrib_kinks{};
  }

  /// \brief Evaluates the log-density. \param y Observation point. \return The value.
  LAPLACE_HD double logpdf(double y) const requires(D::kind == distrib_kind::continuous) { return log_value(y); }
  /// \brief Evaluates the log-mass. \param y Observation point. \return The value.
  LAPLACE_HD double logpmf(double y) const requires(D::kind == distrib_kind::discrete) { return log_value(y); }
  /// \brief Derivatives of order \f$K\f$ of the log-density. \tparam K Order. \param y Point. \return The tensor.
  template <int K>
  LAPLACE_HD sym_tensor<n_params, K> logpdf_dk(double y) const requires(D::kind == distrib_kind::continuous) {
    return log_value_dk<K>(y);
  }
  /// \brief Derivatives of order \f$K\f$ of the log-mass. \tparam K Order. \param y Point. \return The tensor.
  template <int K>
  LAPLACE_HD sym_tensor<n_params, K> logpmf_dk(double y) const requires(D::kind == distrib_kind::discrete) {
    return log_value_dk<K>(y);
  }

 private:
  // The y-free terms: all of them (all = true), or those that the evaluation at y reads, y being
  // described by its order K (0 for the value) and by the atom at y (at, -1 if none). The value reads the
  // cells' log masses and log R; an order K >= 1 reads pi and, where the parent's tensor enters (away from
  // the atoms and at an inflated atom), the derivatives of log R, and at an inflated atom log R.
  template <int N>
  LAPLACE_HD void fill_y_free(detail_atom_mixture::y_free_values<D::n_params, N>& f, int K, int at, bool all) const {
    constexpr bool md[] = {(M == atom_mode::inflated)...};
    const bool inflated_at = at >= 0 && md[at];
    if (all || K == 0) log_cells(f.lpi);
    if constexpr (unit_renormalization) {
      if (all || K == 0 || inflated_at) f.lr = 0.0;
    } else if (all || K == 0 || at < 0 || inflated_at) {
      const kept_mass kept = parent_kept_mass();
      if (all || K == 0 || inflated_at) f.lr = kept.log_value;
      if (all || (K >= 1 && !(at >= 0 && !inflated_at))) fill_log_renorm<N>(f.rt, kept);
    }
    if (all || (K >= 1 && !inflated_at)) {
      double w[1];
      cell_map().inverse(atom_alr, f.pi, w);
    }
  }

  // R, the mass the parent keeps off the adjusted points. While they hold at most half of the mass it is 1
  // minus their sum. Above that, 1 - p for the point of largest mass p comes from expm1 of its log mass,
  // and the other masses are subtracted from it. Where less than 1/16 of 1 - p is left, and the points are
  // the lowest of the support and reach the parent's centre, the masses beyond them are summed instead
  // (by_tail). Other sets of points keep the subtraction and lose digits there.
  struct kept_mass {
    double value, log_value, last;
    bool by_tail;
    double mass[6];  // of the adjusted points, in their order
  };
  LAPLACE_HD kept_mass parent_kept_mass() const {
    constexpr bool md[] = {(M == atom_mode::inflated)...};
    kept_mass k{};
    double s = 0.0, top = 0.0, lp_top = -distrib_infinity, others = 0.0, last = -distrib_infinity;
    int n = 0;
    for (int i = 0; i < n_atom_points; ++i) {
      if (md[i]) continue;
      const double lp = parent_log_value(point[i]), p = math::exp(lp);
      s += p;
      others += lp > lp_top ? top : p;
      if (lp > lp_top) {
        lp_top = lp;
        top = p;
      }
      last = Kokkos::fmax(last, point[i]);
      k.mass[n++] = p;
    }
    k.last = last;
    k.value = 1.0 - s;
    if (!(s > 0.5)) {
      k.log_value = Kokkos::log1p(-s);
      return k;
    }
    const double off_top = -Kokkos::expm1(lp_top), left = off_top - others;
    if constexpr (D::kind == distrib_kind::discrete && detail_generic::discrete_atom_points<D>() == 0) {
      if (left < 0.0625 * off_top && last - parent.support_lower() + 1.0 == n && last >= parent.center()) {
        const double lt = detail_atom_mixture::log_mass_beyond(parent, last, 4096);
        if (lt == lt) {
          k.log_value = lt;
          k.by_tail = true;
          return k;
        }
      }
    }
    k.value = left;
    k.log_value = math::log(left);
    return k;
  }

  // A draw of the discrete parent given that it is at none of the adjusted points, by one inversion: with R the mass off
  // them and u uniform, the value y has mass u R below it, the points left out; adding back the mass of the points below
  // y gives a probability of the parent. Of the two tails the smaller one is inverted, so that nothing is lost where the
  // points hold nearly all the mass. No rejection.
  template <class Gen>
  LAPLACE_HD double draw_off_removed_points(Gen& gen) const {
    constexpr bool md[] = {(M == atom_mode::inflated)...};
    const kept_mass kept = parent_kept_mass();  // kept.mass: of the adjusted points, in their order
    const double R = math::exp(kept.log_value);
    if (!(R > 0.0)) return math::detail::quiet_nan();  // underflow, as log_value(), and NaN
    double at[6], mass[6];  // the adjusted points in increasing order, by insertion
    int n = 0;
    for (int i = 0; i < n_atom_points; ++i) {
      if (md[i]) continue;
      const double pt = point[i];
      const double ms = kept.mass[n];
      int pos = n;
      while (pos > 0 && at[pos - 1] > pt) {
        at[pos] = at[pos - 1];
        mass[pos] = mass[pos - 1];
        --pos;
      }
      at[pos] = pt;
      mass[pos] = ms;
      ++n;
    }
    const double u = open_unit_uniform(gen), low = u * R, high = (1.0 - u) * R;
    double below = 0.0;  // the mass of the points passed
    int k = 0;
    for (; k < n; ++k) {
      const double before = at[k] - 1.0;
      const double F = before < parent.support_lower() ? 0.0 : math::exp(distrib_log_cdf(parent, before));
      if (F != F) return F;
      if (low <= F - below) break;
      below += mass[k];
    }
    double above = 0.0;
    for (int j = k; j < n; ++j) above += mass[j];
    const double p = low + below, q = high + above;
    double y = p <= q ? distrib_quantile(parent, p) : distrib_quantile_from_log_upper(parent, math::log(q));
    if (y != y) return y;
    // rounding alone can leave the gap between two points
    if (k > 0 && y <= at[k - 1]) y = at[k - 1] + 1.0;
    if (k < n && y >= at[k]) y = at[k] - 1.0;
    const auto removed = [&](double v) {
      for (int j = 0; j < n; ++j)
        if (at[j] == v) return true;
      return false;
    };
    while (removed(y) && y <= parent.support_upper()) y += 1.0;
    while (removed(y) || y > parent.support_upper()) y -= 1.0;
    return y;
  }

  template <int K, int T>
  LAPLACE_HD void fill_log_renorm_by_tail(detail_atom_mixture::flat_tensors<D::n_params, K>& out, double last) const {
    const auto t = log_ccdf_dk_by_sum<T>(parent, last);
    for (int c = 0; c < sym_tensor_size(D::n_params, T); ++c) out.set(T, c, t[c]);
    if constexpr (T < K) fill_log_renorm_by_tail<K, T + 1>(out, last);
  }

  // The derivatives of log R to every order one to K, where R is the mass the
  // parent keeps once the adjusted points are taken from it. R = 1 - sum_k p_k
  // is a sum, so each component goes through the ratios: d_T R / R is minus the
  // sum of p_k times the parent's own ratios at that point, and the Bell
  // relation turns those into the derivatives of the logarithm.
  template <int K>
  LAPLACE_HD void fill_log_renorm(detail_atom_mixture::flat_tensors<D::n_params, K>& out, const kept_mass& kept) const {
    constexpr int Q = D::n_params;
    constexpr bool md[] = {(M == atom_mode::inflated)...};
    if constexpr (D::kind == distrib_kind::discrete) {
      if (kept.by_tail) return fill_log_renorm_by_tail<K, 1>(out, kept.last);
    }
    detail_atom_mixture::flat_tensors<Q, K> pv[6];
    int nadj = 0;
    for (int i = 0; i < n_atom_points; ++i)
      if (!md[i]) {
        pv[nadj].fill_value(parent, point[i]);
        ++nadj;
      }
    const double R = kept.value;
    fill_log_renorm_order<K, 1>(out, pv, kept.mass, nadj, R);
  }

  template <int K, int T>
  LAPLACE_HD void fill_log_renorm_order(detail_atom_mixture::flat_tensors<D::n_params, K>& out,
                                        const detail_atom_mixture::flat_tensors<D::n_params, K>* pv,
                                        const double* mass, int nadj, double R) const {
    constexpr int Q = D::n_params, full = (1 << T) - 1;
    int c[T];
    for (int j = 0; j < T; ++j) c[j] = 0;
    for (int comp = 0; comp < sym_tensor_size(Q, T); ++comp) {
      double rr[1 << T], uu[1 << T], uk[1 << T], rk[1 << T];
      for (int mask = 0; mask <= full; ++mask) rr[mask] = 0.0;
      rr[0] = 1.0;
      for (int k = 0; k < nadj; ++k) {
        for (int mask = 0; mask <= full; ++mask) {
          int idx[T];
          int nn = 0;
          for (int j = 0; j < T; ++j)
            if (mask >> j & 1) idx[nn++] = c[j];
          uk[mask] = mask == 0 ? 0.0 : pv[k].at(nn, idx);
        }
        detail_generic::ratios_from_log_tail_dk<T>(uk, rk);
        for (int mask = 1; mask <= full; ++mask) rr[mask] -= mass[k] * rk[mask] / R;
      }
      detail_generic::log_tail_dk_from_ratios<T>(rr, uu);
      out.set(T, comp, uu[full]);
      int j = T - 1;
      while (j >= 0 && c[j] == Q - 1) --j;
      if (j < 0) break;
      const int v = c[j] + 1;
      for (int m = j; m < T; ++m) c[m] = v;
    }
    if constexpr (T < K) fill_log_renorm_order<K, T + 1>(out, pv, mass, nadj, R);
  }

  // The components of d^K I with exactly S indices among the free coordinates,
  // then the same for S + 1. S is a template parameter because the parent's
  // tensor of order K - S has a type of its own.
  template <int K, int S>
  LAPLACE_HD void fill_info(expected_info_tensor<n_params, K>& t, const bijector::alr_bijector& b, const double* pi,
                            double* w) const {
    constexpr int P = n_params, Q = D::n_params, KT = K - S;
    int uidx[K == 0 ? 1 : K], pidx[K == 0 ? 1 : K], idx[K == 0 ? 1 : K];
    for (int j = 0; j < K; ++j) { uidx[j] = 0; pidx[j] = 0; idx[j] = 0; }
    // the parent's factor at this order, I itself when no index is left to it
    const auto ip0 = parent_block_info<0>();
    [[maybe_unused]] auto ipk = [&] {
      if constexpr (KT >= 1) return parent_block_info<KT>();
      else return 0;
    }();
    for (;;) {  // the free part
      const double dpi = detail_atom_mixture::pi_dk(b, atom_alr, pi, n_atom_points, S, uidx, w);
      for (int j = 0; j < S; ++j) idx[KT + j] = Q + uidx[j];
      for (int j = 0; j < KT; ++j) pidx[j] = 0;
      for (;;) {  // the parent's part
        for (int j = 0; j < KT; ++j) idx[j] = pidx[j];
        const int pos = sym_tensor_position<P, K>(idx);
        // the same indices in an array of the parent's own order, which the
        // packing helper takes by reference to a fixed size
        int pk[KT == 0 ? 1 : KT];
        for (int j = 0; j < KT; ++j) pk[j] = pidx[j];
        for (int a = 0; a < Q; ++a)
          for (int bb = a; bb < Q; ++bb) {
            const int pr[2] = {a, bb};
            double v;
            if constexpr (KT == 0) {
              v = dpi * ip0[sym_tensor_position<Q, 2>(pr)];
            } else {
              v = dpi * ipk.pair[sym_tensor_position<Q, 2>(pr)][sym_tensor_position<Q, KT>(pk)];
            }
            t.pair[sym_tensor_position<P, 2>(pr)][pos] = v;
          }
        if constexpr (KT == 0) {
          // the categorical block, which no parent parameter touches
          for (int a = 0; a < n_atom_points; ++a)
            for (int bb = a; bb < n_atom_points; ++bb) {
              const int pr[2] = {Q + a, Q + bb};
              t.pair[sym_tensor_position<P, 2>(pr)][pos] =
                  detail_atom_mixture::categorical_info_dk(b, atom_alr, pi, a, bb, S, uidx, w);
            }
          break;
        } else {
          int j = KT - 1;
          while (j >= 0 && pidx[j] == Q - 1) --j;
          if (j < 0) break;
          const int v = pidx[j] + 1;
          for (int m = j; m < KT; ++m) pidx[m] = v;
        }
      }
      if constexpr (S == 0) break;
      else {
        int j = S - 1;
        while (j >= 0 && uidx[j] == n_atom_points - 1) --j;
        if (j < 0) break;
        const int v = uidx[j] + 1;
        for (int m = j; m < S; ++m) uidx[m] = v;
      }
    }
    if constexpr (S < K) fill_info<K, S + 1>(t, b, pi, w);
  }
};

/**
 * \ingroup distrib_atom_mixture
 * \brief Builds a distribution with one adjusted atom at zero.
 *
 * The familiar zero-adjusted model: the mass at zero is free, and the parent carries the rest.
 * \tparam D Parent distribution type.
 * \param parent The wrapped distribution.
 * \param atom_alr Log ratio of the mass at zero to the parent's cell.
 * \return The wrapper.
 */
template <class D>
LAPLACE_HD atom_mixture_distrib<D, adjusted> zero_adjusted(const D& parent, double atom_alr) {
  return {.parent = parent, .atom_alr = {atom_alr}, .point = {0.0}};
}

/**
 * \ingroup distrib_atom_mixture
 * \brief Builds a distribution with adjusted atoms at zero and at one.
 *
 * The model the literature writes for a proportion that can be exactly zero or exactly one.
 * \tparam D Parent distribution type.
 * \param parent The wrapped distribution.
 * \param alr_zero Log ratio of the mass at zero to the parent's cell.
 * \param alr_one Log ratio of the mass at one to the parent's cell.
 * \return The wrapper.
 */
template <class D>
LAPLACE_HD atom_mixture_distrib<D, adjusted, adjusted> zero_one_adjusted(const D& parent, double alr_zero,
                                                                         double alr_one) {
  return {.parent = parent, .atom_alr = {alr_zero, alr_one}, .point = {0.0, 1.0}};
}

}  // namespace laplace::distrib
