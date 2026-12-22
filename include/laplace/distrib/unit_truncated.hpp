// A distribution with per-unit truncation windows (entry, exit], for exact observations
// with delayed entry (laplace::distrib).
//
// Each unit carries its own window (entry, exit] in two trailing data fields after the
// parent's own data fields. The log-density of unit i is
//
//   l(y; theta) = log f(y; theta) - log P(entry < Y <= exit; theta),
//
// where the window's probability is evaluated at the unit's own parameters. The lower end
// entry is outside the window (detail_truncated::entry_is_outside); -inf means no delayed
// entry and +inf means no right truncation.
#pragma once

#include <laplace/distrib/truncated.hpp>

#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace laplace::distrib {

/**
 * \ingroup distrib_unit_truncated
 * \brief A distribution with per-unit truncation windows \f$(\mathrm{entry}, \mathrm{exit}]\f$.
 *
 * Represents exact observations with delayed entry and optional right truncation, where each
 * observation unit supplies its own window bounds through two trailing data fields (`entry`,
 * `exit`) after the parent's own data fields. The window's probability is taken given the
 * unit's own parameters.
 *
 * Build a prototype with unit_truncated(), which sets the default window to
 * \f$(-\infty, +\infty]\f$; each unit's window is populated by at_unit().
 * \tparam D Parent distribution type.
 */
template <class D>
struct unit_truncated_distrib : truncated_distrib<D> {
  static_assert(!detail_truncated::any_circular<D>(),
                "unit_truncated_distrib cannot wrap a distribution with a circular parameter");

  /// Number of per-unit data fields: the parent's own followed by `entry` and `exit`.
  static constexpr int n_data = distrib_n_data<D>() + 2;
  /// The unit's data fields hold points of the response's scale (distrib_has_response_bounds()).
  static constexpr bool has_response_bounds = true;

 private:
  static constexpr std::array<distrib_data_info, n_data> data_fields_ =
      detail_truncated::append_fields<D>(std::array<distrib_data_info, 2>{{
          {"entry", "lower end of the unit's window, not in it; -inf for none"},
          {"exit", "upper end of the unit's window, in it; +inf for none"},
      }});

 public:
  /// Descriptors of the per-unit data fields: the parent's own followed by `entry` and `exit`.
  static constexpr const distrib_data_info* data_fields = data_fields_.data();

  /**
   * \brief The law of one observation unit: parent at the unit's parameters and fields, and window \f$(\mathrm{entry}, \mathrm{exit}]\f$.
   * \param theta The unit's parameters (the parent's).
   * \param fields The unit's data fields: the parent's \f$Q\f$, then `entry`, then `exit`.
   * \return A copy of this law with parent, `lower`, `upper`, and `lower_open` set for the unit.
   */
  LAPLACE_HD unit_truncated_distrib at_unit(const double* theta, const double* fields) const {
    constexpr int Q = distrib_n_data<D>();
    unit_truncated_distrib u = *this;
    u.parent = distrib_at_unit(this->parent, theta, fields);
    u.lower = fields[Q];
    u.upper = fields[Q + 1];
    u.lower_open = detail_truncated::entry_is_outside;
    return u;
  }

  /**
   * \brief Returns a starting value from the sample and the units' data fields.
   *
   * Starts the parent from \p y and the parent's own fields extracted from \p data, leaving this
   * instance's window unchanged.
   * \param y The sample.
   * \param data The units' data fields, \c n_data numbers per unit, unit after unit.
   * \return A copy of this distribution with its parent's parameters set.
   * \exception std::invalid_argument When \p data does not hold \c n_data numbers per unit.
   */
  unit_truncated_distrib start_value(const std::vector<double>& y, const std::vector<double>& data) const {
    constexpr int Q = distrib_n_data<D>();
    if (data.size() != y.size() * static_cast<std::size_t>(n_data))
      throw std::invalid_argument("unit_truncated_distrib::start_value: data must hold n_data numbers per unit");
    std::vector<double> parent_data;
    if constexpr (Q > 0) {
      parent_data.reserve(y.size() * static_cast<std::size_t>(Q));
      for (std::size_t i = 0; i < y.size(); ++i)
        for (int j = 0; j < Q; ++j)
          parent_data.push_back(data[i * static_cast<std::size_t>(n_data) + static_cast<std::size_t>(j)]);
    }
    unit_truncated_distrib out = *this;
    out.parent = distrib_start_value(this->parent, y, parent_data);
    return out;
  }
};

/**
 * \ingroup distrib_unit_truncated
 * \brief Builds a prototype \c unit_truncated_distrib with window \f$(-\infty, +\infty]\f$.
 * \tparam D Parent distribution type.
 * \param parent The wrapped distribution.
 * \return The wrapper with default window \f$(-\infty, +\infty]\f$.
 */
template <class D>
unit_truncated_distrib<D> unit_truncated(const D& parent) {
  return unit_truncated_distrib<D>{
      truncated_distrib<D>{.parent = parent,
                           .lower = -distrib_infinity,
                           .upper = distrib_infinity,
                           .lower_open = detail_truncated::entry_is_outside}};
}

}  // namespace laplace::distrib
