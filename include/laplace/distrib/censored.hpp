// A distribution for exact, left-, right-, and interval-censored observations, optionally
// over a fixed or per-unit truncation window (laplace::distrib).
//
// One unit whose response Y is known to lie in the closed interval I = [lower, upper] (with
// lower passed as the observation y and upper as a trailing data field) and that is recorded
// only if Y falls in its window W = (entry, exit] contributes
//
//   l(y; theta) = log P(Y in I cap W; theta) - log P(Y in W; theta),
//
// with the log-density (or log-mass) in place of the first term when lower == upper. The
// interval I is intersected with the window W; an interval that holds the whole window
// contributes 0 with zero derivatives.
//
// Composition order: truncate the law first (truncated_distrib or unit_truncated_distrib),
// then wrap it in censored_distrib. Because the value at an observation is a log-probability
// of an interval rather than a density over y, censored_distrib sets is_censored = true and
// exposes no cumulative function, quantile, y-derivatives, or expected information.
#pragma once

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/generic_start.hpp>
#include <laplace/distrib/truncated.hpp>
#include <laplace/distrib/unit_truncated.hpp>
#include <laplace/math/elementary.hpp>

#include <Kokkos_Core.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace laplace::distrib {

template <class D>
struct censored_distrib;

namespace detail_censored {

template <class T>
struct is_censored_distrib : std::false_type {};
template <class D>
struct is_censored_distrib<censored_distrib<D>> : std::true_type {};

template <class D>
constexpr bool any_moves_support() {
  for (int i = 0; i < D::n_params; ++i)
    if (D::params[i].moves_support) return true;
  return false;
}

template <class T>
LAPLACE_HD bool empty_window(const T& w) {
  return !(w.lower_end() <= w.upper_end()) || (w.lower_open && w.lower == w.upper);
}

template <class B>
LAPLACE_HD bool can_complement(const B& b, double w_lo, double y) {
  if constexpr (distrib_n_atoms<B>() > 0) {
    if (y > w_lo) {
      for (int i = 0; i < distrib_n_atoms<B>(); ++i)
        if (distrib_atom_point(b, i) == y) return false;
    }
  }
  return true;
}

}  // namespace detail_censored

/**
 * \ingroup distrib_censored
 * \brief A distribution for exact, left-, right-, and interval-censored observations.
 *
 * The observation \f$y\f$ is the lower end of the closed interval \f$I = [y, \mathrm{upper}]\f$,
 * and \c upper is supplied as a trailing per-unit data field (equal to \f$y\f$ for an exact
 * observation, \f$+\infty\f$ for right-censoring; \f$y = -\infty\f$ for left-censoring).
 * When the parent is a \c truncated_distrib or \c unit_truncated_distrib with window \f$W\f$,
 * the likelihood contribution is \f$\log P(Y \in I \cap W) - \log P(Y \in W)\f$ (with the
 * log-density in place of the first term when \f$y = \mathrm{upper}\f$). An interval holding
 * the whole window contributes 0. Always compose as truncation inside censoring.
 * \tparam D Parent distribution type (not itself censored, and with no circular parameter).
 */
template <class D>
struct censored_distrib : detail_atom_mixture::observation_regularity<D, D::kind> {
  static_assert(!distrib_is_censored<D>(),
                "censored_distrib cannot wrap a distribution that is already censored");
  static_assert(!detail_truncated::any_circular<D>(),
                "censored_distrib cannot wrap a distribution with a circular parameter");

  /// The wrapped distribution.
  D parent;
  /// Upper end of the censoring interval; equal to the observation for an exact observation, +inf for none.
  double upper;

  /// Marks this law as censored: its value is an interval log-probability rather than a density.
  static constexpr bool is_censored = true;
  /// Distribution kind, the parent's.
  static constexpr distrib_kind kind = D::kind;
  /// Number of natural parameters, the parent's.
  static constexpr int n_params = D::n_params;
  /// Descriptors of the parameters, the parent's.
  static constexpr const distrib_param_info* params = D::params;
  /// Number of per-unit data fields: the parent's own followed by `upper`.
  static constexpr int n_data = distrib_n_data<D>() + 1;
  /// The unit's data fields hold points of the response's scale (distrib_has_response_bounds()).
  static constexpr bool has_response_bounds = true;

 private:
  static constexpr std::array<distrib_data_info, n_data> data_fields_ =
      detail_truncated::append_fields<D>(std::array<distrib_data_info, 1>{{
          {"upper",
           "upper end of the interval that holds the response, whose lower end is the observation; equal to it for "
           "an exact observation, +inf for none"},
      }});

  static constexpr bool windowed =
      detail_truncated::is_truncated<D>::value || detail_truncated::is_unit_truncated<D>::value;

  LAPLACE_HD auto interval(double y) const {
    if constexpr (windowed) {
      const bool cut = y <= parent.lower;
      const double lo = cut ? parent.lower : y;
      const double hi = Kokkos::fmin(upper, parent.upper);
      const bool lo_open = cut && parent.lower_open;
      using B = std::decay_t<decltype(parent.parent)>;
      return truncated_distrib<B>{.parent = parent.parent, .lower = lo, .upper = hi, .lower_open = lo_open};
    } else {
      return truncated_distrib<D>{.parent = parent, .lower = y, .upper = upper, .lower_open = false};
    }
  }

  // Log mass of W \ (I cap W) = (W cap (-inf, y)) union (W cap (upper, +inf)), for windowed parents.
  LAPLACE_HD double complement_log_norm(double y) const requires(windowed) {
    using B = std::decay_t<decltype(parent.parent)>;
    double ll = -distrib_infinity;
    if (y > parent.lower) {
      double l_hi = y;
      if constexpr (B::kind == distrib_kind::discrete) {
        l_hi = Kokkos::ceil(y) - 1.0;
      }
      const truncated_distrib<B> left{
          .parent = parent.parent, .lower = parent.lower, .upper = l_hi, .lower_open = parent.lower_open};
      if (!detail_censored::empty_window(left)) ll = left.log_norm();
    }
    double lr = -distrib_infinity;
    if (upper < parent.upper) {
      const truncated_distrib<B> right{
          .parent = parent.parent, .lower = upper, .upper = parent.upper, .lower_open = true};
      if (!detail_censored::empty_window(right)) lr = right.log_norm();
    }
    return detail_truncated::log_combine_value(ll, lr, false);
  }

  // complement_log_norm with its derivatives to order K.
  template <int K>
  LAPLACE_HD detail_truncated::log_term<n_params, K> complement_log_norm_term(double y) const requires(windowed) {
    using B = std::decay_t<decltype(parent.parent)>;
    detail_truncated::log_term<n_params, K> lt;
    lt.lv = -distrib_infinity;
    lt.zero();
    if (y > parent.lower) {
      double l_hi = y;
      if constexpr (B::kind == distrib_kind::discrete) {
        l_hi = Kokkos::ceil(y) - 1.0;
      }
      const truncated_distrib<B> left{
          .parent = parent.parent, .lower = parent.lower, .upper = l_hi, .lower_open = parent.lower_open};
      if (!detail_censored::empty_window(left)) lt = left.template log_norm_term<K>();
    }
    detail_truncated::log_term<n_params, K> rt;
    rt.lv = -distrib_infinity;
    rt.zero();
    if (upper < parent.upper) {
      const truncated_distrib<B> right{
          .parent = parent.parent, .lower = upper, .upper = parent.upper, .lower_open = true};
      if (!detail_censored::empty_window(right)) rt = right.template log_norm_term<K>();
    }
    return detail_truncated::log_combine(lt, rt, false);
  }

 public:
  /// Descriptors of the per-unit data fields: the parent's own followed by `upper`.
  static constexpr const distrib_data_info* data_fields = data_fields_.data();

  /**
   * \brief The law of one observation unit: parent at the unit's parameters and fields, and this unit's `upper`.
   * \param theta The unit's parameters (the parent's).
   * \param fields The unit's data fields: the parent's own, then `upper`.
   * \return A copy of this law configured for the unit.
   */
  LAPLACE_HD censored_distrib at_unit(const double* theta, const double* fields) const {
    censored_distrib c = *this;
    c.parent = distrib_at_unit(parent, theta, fields);
    c.upper = fields[distrib_n_data<D>()];
    return c;
  }

  /// \brief The parameters, the inverse of at_unit() in \f$\theta\f$ (host). \return The parent's, distrib_param_values(parent).
  std::array<double, n_params> param_values() const { return distrib_param_values(parent); }

  /**
   * \brief Evaluates the censored log-likelihood contribution at observation \p y with upper end `upper`.
   * \param y Lower end of the interval (or exact observation when `y == upper`).
   * \return Quiet NaN if `!(y <= upper)`; the parent's log-density or log-mass if `y == upper`;
   *         otherwise \f$\log P(Y \in I \cap W) - \log P(Y \in W)\f$ (quiet NaN if \f$\log P(Y \in W)\f$
   *         is not above \f$-\infty\f$).
   */
  LAPLACE_HD double log_value(double y) const {
    if (!(y <= upper)) return math::detail::quiet_nan();
    if (y == upper) return detail_generic::log_density(parent, y);
    const auto iv = interval(y);
    if constexpr (windowed) {
      const double lw = parent.log_norm();
      if (!(lw > -distrib_infinity)) return math::detail::quiet_nan();
      if (detail_censored::empty_window(iv)) return -distrib_infinity;
      const double li = iv.log_norm();
      if (!(li > -distrib_infinity)) return li;
      if (li - lw > -0.6931471805599453 && detail_censored::can_complement(parent.parent, parent.lower, y)) {
        const double lc = complement_log_norm(y);
        if (lc != lc) return lc;
        if (!(lc > -distrib_infinity)) return 0.0;
        if (lc < lw) return detail_generic::log1mexp(lc - lw);
      }
      return li - lw;
    } else {
      if (detail_censored::empty_window(iv)) return -distrib_infinity;
      return iv.log_norm();
    }
  }

  /**
   * \brief Evaluates the derivatives of order \f$K\f$ of the censored log-likelihood in the parameters.
   * \tparam K Derivative order, \f$1 \le K \le 6\f$.
   * \param y Lower end of the interval (or exact observation when `y == upper`).
   * \return The packed symmetric tensor of order \f$K\f$, with quiet NaN in every component if `!(y <= upper)`.
   */
  // ponytail: a caller that asks for each order apart computes the tails once per order
  template <int K>
  LAPLACE_HD sym_tensor<n_params, K> log_value_dk(double y) const {
    static_assert(K >= 1 && K <= 6, "orders one to six");
    sym_tensor<n_params, K> out;
    if (!(y <= upper)) {
      const double nan = math::detail::quiet_nan();
      for (int i = 0; i < out.size; ++i) out[i] = nan;
      return out;
    }
    if (y == upper) return detail_generic::log_density_dk<K>(parent, y);
    const auto iv = interval(y);
    if constexpr (windowed) {
      const auto wt = parent.template log_norm_term<K>();
      if (!(wt.lv > -distrib_infinity)) {
        const double nan = math::detail::quiet_nan();
        for (int i = 0; i < out.size; ++i) out[i] = nan;
        return out;
      }
      if (detail_censored::empty_window(iv)) return out;
      const double li = iv.log_norm();
      if (li - wt.lv > -0.6931471805599453 && detail_censored::can_complement(parent.parent, parent.lower, y)) {
        const auto ct = complement_log_norm_term<K>(y);
        if (ct.lv != ct.lv) {
          const double nan = math::detail::quiet_nan();
          for (int i = 0; i < out.size; ++i) out[i] = nan;
          return out;
        }
        if (!(ct.lv > -distrib_infinity)) return out;
        if (ct.lv < wt.lv) {
          const double d = ct.lv - wt.lv;
          const double lv = detail_generic::log1mexp(d);
          detail_atom_mixture::flat_tensors<n_params, K> dt;
          for (int i = 0; i < dt.total; ++i) dt.v[i] = ct.t.v[i] - wt.t.v[i];
          detail_truncated::shifted_log_orders<n_params, K, K>(dt, -math::exp(d - lv));
          const int off = dt.offset(K);
          for (int i = 0; i < out.size; ++i) out[i] = dt.v[off + i];
          return out;
        }
      }
      const auto it = iv.template log_norm_term<K>();
      const int off = it.t.offset(K);
      for (int i = 0; i < out.size; ++i) out[i] = it.t.v[off + i] - wt.t.v[off + i];
      return out;
    } else {
      if (detail_censored::empty_window(iv)) return out;
      const auto it = iv.template log_norm_term<K>();
      const int off = it.t.offset(K);
      for (int i = 0; i < out.size; ++i) out[i] = it.t.v[off + i];
      return out;
    }
  }

  /// \brief Evaluates the censored log-likelihood (continuous parent). \param y Lower end. \return The value.
  LAPLACE_HD double logpdf(double y) const requires(D::kind == distrib_kind::continuous) { return log_value(y); }
  /// \brief Evaluates the censored log-likelihood (discrete parent). \param y Lower end. \return The value.
  LAPLACE_HD double logpmf(double y) const requires(D::kind == distrib_kind::discrete) { return log_value(y); }
  /// \brief Derivatives of order \f$K\f$ (continuous parent). \tparam K Order. \param y Lower end. \return The tensor.
  template <int K>
  LAPLACE_HD sym_tensor<n_params, K> logpdf_dk(double y) const requires(D::kind == distrib_kind::continuous) {
    return log_value_dk<K>(y);
  }
  /// \brief Derivatives of order \f$K\f$ (discrete parent). \tparam K Order. \param y Lower end. \return The tensor.
  template <int K>
  LAPLACE_HD sym_tensor<n_params, K> logpmf_dk(double y) const requires(D::kind == distrib_kind::discrete) {
    return log_value_dk<K>(y);
  }

  /// \brief First derivatives (continuous parent). \param y Lower end. \return Order-1 tensor.
  LAPLACE_HD sym_tensor<n_params, 1> logpdf_d1(double y) const requires(D::kind == distrib_kind::continuous) { return log_value_dk<1>(y); }
  /// \brief First derivatives (discrete parent). \param y Lower end. \return Order-1 tensor.
  LAPLACE_HD sym_tensor<n_params, 1> logpmf_d1(double y) const requires(D::kind == distrib_kind::discrete) { return log_value_dk<1>(y); }
  /// \brief Second derivatives (continuous parent). \param y Lower end. \return Order-2 tensor.
  LAPLACE_HD sym_tensor<n_params, 2> logpdf_d2(double y) const requires(D::kind == distrib_kind::continuous) { return log_value_dk<2>(y); }
  /// \brief Second derivatives (discrete parent). \param y Lower end. \return Order-2 tensor.
  LAPLACE_HD sym_tensor<n_params, 2> logpmf_d2(double y) const requires(D::kind == distrib_kind::discrete) { return log_value_dk<2>(y); }
  /// \brief Third derivatives (continuous parent). \param y Lower end. \return Order-3 tensor.
  LAPLACE_HD sym_tensor<n_params, 3> logpdf_d3(double y) const requires(D::kind == distrib_kind::continuous) { return log_value_dk<3>(y); }
  /// \brief Third derivatives (discrete parent). \param y Lower end. \return Order-3 tensor.
  LAPLACE_HD sym_tensor<n_params, 3> logpmf_d3(double y) const requires(D::kind == distrib_kind::discrete) { return log_value_dk<3>(y); }
  /// \brief Fourth derivatives (continuous parent). \param y Lower end. \return Order-4 tensor.
  LAPLACE_HD sym_tensor<n_params, 4> logpdf_d4(double y) const requires(D::kind == distrib_kind::continuous) { return log_value_dk<4>(y); }
  /// \brief Fourth derivatives (discrete parent). \param y Lower end. \return Order-4 tensor.
  LAPLACE_HD sym_tensor<n_params, 4> logpmf_d4(double y) const requires(D::kind == distrib_kind::discrete) { return log_value_dk<4>(y); }
  /// \brief Fifth derivatives (continuous parent). \param y Lower end. \return Order-5 tensor.
  LAPLACE_HD sym_tensor<n_params, 5> logpdf_d5(double y) const requires(D::kind == distrib_kind::continuous) { return log_value_dk<5>(y); }
  /// \brief Fifth derivatives (discrete parent). \param y Lower end. \return Order-5 tensor.
  LAPLACE_HD sym_tensor<n_params, 5> logpmf_d5(double y) const requires(D::kind == distrib_kind::discrete) { return log_value_dk<5>(y); }
  /// \brief Sixth derivatives (continuous parent). \param y Lower end. \return Order-6 tensor.
  LAPLACE_HD sym_tensor<n_params, 6> logpdf_d6(double y) const requires(D::kind == distrib_kind::continuous) { return log_value_dk<6>(y); }
  /// \brief Sixth derivatives (discrete parent). \param y Lower end. \return Order-6 tensor.
  LAPLACE_HD sym_tensor<n_params, 6> logpmf_d6(double y) const requires(D::kind == distrib_kind::discrete) { return log_value_dk<6>(y); }

  /// \brief Lower end of the support, the parent's. \return The value.
  LAPLACE_HD double support_lower() const { return parent.support_lower(); }
  /// \brief Upper end of the support, the parent's. \return The value.
  LAPLACE_HD double support_upper() const { return parent.support_upper(); }
  /// \brief Rough location, the parent's. \return The value.
  LAPLACE_HD double center() const { return parent.center(); }
  /// \brief Rough spread, the parent's. \return The value.
  LAPLACE_HD double scale() const { return parent.scale(); }
  /// \brief Non-smooth points of \f$\log f\f$ in \f$y\f$, the parent's. \return The kinks.
  LAPLACE_HD distrib_kinks y_kinks() const requires(D::kind == distrib_kind::continuous) { return parent.y_kinks(); }
  /**
   * \brief Non-smooth points of a parameter placed by the observation, the parent's.
   * \param j Parameter index.
   * \param y Observation point.
   * \return The parent's kinks.
   */
  LAPLACE_HD distrib_kinks param_kinks(int j, double y) const { return parent.param_kinks(j, y); }

  /**
   * \brief Returns a starting value from the censored sample and the units' data fields.
   *
   * Replaces each informative interval with one representative value (the exact value when
   * `lower == upper`; otherwise, after clamping to the parent's support, the midpoint when both
   * ends are finite — floored for a discrete parent — or the finite end; rows spanning the whole
   * support are dropped along with their parent data fields) and delegates to
   * distrib_start_value() on the parent.
   * \param y Lower ends of the intervals.
   * \param data The units' data fields, \c n_data numbers per unit, unit after unit.
   * \return A copy of this distribution with its parent's parameters set.
   * \exception std::invalid_argument When \p data has the wrong length or no informative unit remains.
   */
  censored_distrib start_value(const std::vector<double>& y, const std::vector<double>& data) const {
    constexpr int Q = distrib_n_data<D>();
    if (data.size() != y.size() * static_cast<std::size_t>(n_data))
      throw std::invalid_argument("censored_distrib::start_value: data must hold n_data numbers per unit");
    const auto th = distrib_param_values(parent);
    std::vector<double> values;
    std::vector<double> parent_data;
    values.reserve(y.size());
    if constexpr (Q > 0) parent_data.reserve(y.size() * static_cast<std::size_t>(Q));
    for (std::size_t i = 0; i < y.size(); ++i) {
      const double* row_fields = data.data() + i * static_cast<std::size_t>(n_data);
      double lo = y[i];
      double hi = row_fields[Q];
      double v = lo;
      if (lo != hi) {
        const D u = distrib_at_unit(parent, th.data(), row_fields);
        const double slo = u.support_lower();
        const double shi = u.support_upper();
        lo = std::fmax(lo, slo);
        hi = std::fmin(hi, shi);
        if (lo <= slo && hi >= shi) continue;
        if (std::isfinite(lo) && std::isfinite(hi)) {
          v = 0.5 * (lo + hi);
          if constexpr (D::kind == distrib_kind::discrete) v = std::floor(v);
        } else if (std::isfinite(lo)) {
          v = lo;
        } else {
          v = hi;
        }
      }
      values.push_back(v);
      if constexpr (Q > 0) {
        for (int j = 0; j < Q; ++j) parent_data.push_back(row_fields[j]);
      }
    }
    if (values.empty())
      throw std::invalid_argument("censored_distrib::start_value: no informative observation remains");
    censored_distrib out = *this;
    out.parent = distrib_start_value(parent, values, parent_data);
    return out;
  }
};

/**
 * \ingroup distrib_censored
 * \brief Builds a prototype \c censored_distrib with `upper` set to \f$+\infty\f$.
 * \tparam D Parent distribution type.
 * \param parent The wrapped distribution.
 * \return The wrapper.
 */
template <class D>
censored_distrib<D> censored(const D& parent) {
  return censored_distrib<D>{.parent = parent, .upper = distrib_infinity};
}

/**
 * \ingroup distrib_censored
 * \brief Validates the observation and data rows of a \c censored_distrib or \c unit_truncated_distrib sample.
 *
 * Checks, in order, that \p y is non-empty and \p data has `distrib_n_data<L>()` values per row, and
 * for each row \f$i\f$ (0-based):
 * 1. no NaN in \p y or any data field;
 * 2. (censored) \f$\mathrm{lower} \le \mathrm{upper}\f$ and not \f$\mathrm{lower} = \mathrm{upper} = \pm\infty\f$;
 * 3. (unit window) \f$\mathrm{entry} < \mathrm{exit}\f$;
 * 4. the censoring interval, the window, and the base law's parameter-independent support share a point
 *    carrying mass or density;
 * 5. (after all rows, for a \c unit_truncated_distrib window over a parent with atom cells) every cell
 *    lies inside the window of at least one row.
 *
 * \tparam L Either `censored_distrib<D>` or `unit_truncated_distrib<D>`.
 * \param law Distribution prototype.
 * \param y Observation vector (lower end of each interval when censored).
 * \param data Per-unit data fields, `distrib_n_data<L>()` numbers per unit, unit after unit.
 * \exception std::invalid_argument Naming the failing row (0-based) and values, or the sample-level error.
 */
template <class L>
void check_observation_rows(const L& law, const std::vector<double>& y, const std::vector<double>& data) {
  constexpr bool is_cens = detail_censored::is_censored_distrib<L>::value;
  constexpr bool is_unit = detail_truncated::is_unit_truncated<L>::value;
  static_assert(is_cens || is_unit,
                "check_observation_rows requires a censored_distrib or unit_truncated_distrib");
  if (y.empty()) throw std::invalid_argument("check_observation_rows: y is empty");
  constexpr int Q = distrib_n_data<L>();
  if (data.size() != y.size() * static_cast<std::size_t>(Q))
    throw std::invalid_argument("check_observation_rows: data length " + std::to_string(data.size()) +
                                " does not match " + std::to_string(y.size()) + " rows with " + std::to_string(Q) +
                                " fields each");

  const auto th = distrib_param_values(law);

  auto check_with_window = [&]<bool HasWindow, bool HasUnitWindow>(auto&& get_window, auto&& get_base) {
    using B = std::decay_t<decltype(get_base(law))>;
    constexpr int n_cells = detail_truncated::cell_points<B>();
    constexpr bool any_moves = detail_censored::any_moves_support<B>();
    std::array<bool, (n_cells > 0 ? n_cells : 1)> cell_seen{};

    for (std::size_t i = 0; i < y.size(); ++i) {
      const double* f = data.data() + i * static_cast<std::size_t>(Q);
      // 1. NaN in y or in a field
      if (std::isnan(y[i]))
        throw std::invalid_argument("check_observation_rows: row " + std::to_string(i) + ": y is NaN");
      for (int j = 0; j < Q; ++j)
        if (std::isnan(f[j]))
          throw std::invalid_argument("check_observation_rows: row " + std::to_string(i) + ": field " +
                                      std::to_string(j) + " is NaN");

      // 2. (censored) lower > upper; lower == upper infinite
      const double lo = y[i];
      const double hi = is_cens ? f[Q - 1] : y[i];
      if constexpr (is_cens) {
        if (lo > hi)
          throw std::invalid_argument("check_observation_rows: row " + std::to_string(i) + ": lower (" +
                                      std::to_string(lo) + ") > upper (" + std::to_string(hi) + ")");
        if (lo == hi && !std::isfinite(lo))
          throw std::invalid_argument("check_observation_rows: row " + std::to_string(i) +
                                      ": lower == upper is infinite (" + std::to_string(lo) + ")");
      }

      // 3. (unit window) entry >= exit
      if constexpr (HasUnitWindow) {
        const int e_idx = is_cens ? Q - 3 : Q - 2;
        const double entry = f[e_idx];
        const double exit = f[e_idx + 1];
        if (entry >= exit)
          throw std::invalid_argument("check_observation_rows: row " + std::to_string(i) + ": entry (" +
                                      std::to_string(entry) + ") >= exit (" + std::to_string(exit) + ")");
      }

      // 4. no common point
      const L u = distrib_at_unit(law, th.data(), f);
      const auto& b = get_base(u);
      const double s_lo = any_moves ? -distrib_infinity : b.support_lower();
      const double s_hi = any_moves ? distrib_infinity : b.support_upper();

      double w_lo = -distrib_infinity;
      double w_hi = distrib_infinity;
      double w_lo_end = -distrib_infinity;
      bool w_lo_open = false;
      if constexpr (HasWindow) {
        const auto& w = get_window(u);
        w_lo = w.lower;
        w_hi = w.upper;
        w_lo_end = w.lower_end();
        w_lo_open = w.lower_open;
      }

      if constexpr (B::kind == distrib_kind::discrete) {
        const double p = std::fmax(std::ceil(std::fmax(lo, s_lo)), w_lo_end);
        const double q = std::floor(std::fmin(hi, std::fmin(s_hi, w_hi)));
        if (!(p <= q))
          throw std::invalid_argument("check_observation_rows: row " + std::to_string(i) +
                                      ": no common discrete point for interval [" + std::to_string(lo) + ", " +
                                      std::to_string(hi) + "] and window (" + std::to_string(w_lo) + ", " +
                                      std::to_string(w_hi) + "]");
      } else {
        const double p = std::fmax(lo, std::fmax(s_lo, w_lo));
        const double q = std::fmin(hi, std::fmin(s_hi, w_hi));
        bool has_atom = false;
        for (int a = 0; a < distrib_n_atoms<B>(); ++a)
          if (distrib_atom_point(b, a) == p) has_atom = true;
        const bool ok = (p < q) || (p == q && (lo == hi || has_atom) && !(w_lo_open && p == w_lo));
        if (!ok)
          throw std::invalid_argument("check_observation_rows: row " + std::to_string(i) +
                                      ": no common point for interval [" + std::to_string(lo) + ", " +
                                      std::to_string(hi) + "] and window (" + std::to_string(w_lo) + ", " +
                                      std::to_string(w_hi) + "]");
      }

      // 5. track cells seen inside the unit window
      if constexpr (HasUnitWindow && n_cells > 0) {
        const auto& w = get_window(u);
        for (int c = 0; c < n_cells; ++c)
          if (w.inside(distrib_atom_point(b, c))) cell_seen[c] = true;
      }
    }

    if constexpr (HasUnitWindow && n_cells > 0) {
      const auto& b0 = get_base(law);
      for (int c = 0; c < n_cells; ++c) {
        if (!cell_seen[c])
          throw std::invalid_argument("check_observation_rows: atom cell at " +
                                      std::to_string(distrib_atom_point(b0, c)) +
                                      " lies inside the window of no row, so its weight would have a zero score everywhere");
      }
    }
  };

  if constexpr (is_unit) {
    check_with_window.template operator()<true, true>([](const L& u) -> const auto& { return u; },
                                                      [](const L& u) -> const auto& { return u.parent; });
  } else {
    using D = std::decay_t<decltype(law.parent)>;
    if constexpr (detail_truncated::is_unit_truncated<D>::value) {
      check_with_window.template operator()<true, true>([](const L& u) -> const auto& { return u.parent; },
                                                        [](const L& u) -> const auto& { return u.parent.parent; });
    } else if constexpr (detail_truncated::is_truncated<D>::value) {
      check_with_window.template operator()<true, false>([](const L& u) -> const auto& { return u.parent; },
                                                         [](const L& u) -> const auto& { return u.parent.parent; });
    } else {
      check_with_window.template operator()<false, false>([](const L& u) -> const auto& { return u; },
                                                          [](const L& u) -> const auto& { return u.parent; });
    }
  }
}

}  // namespace laplace::distrib
