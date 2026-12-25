// From a law that is a type to its entry in the catalogue of laplace::model: everything that the type declares is read
// from it, and only the meaning of each parameter is given.
#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <laplace/distrib/core.hpp>
#include <laplace/model/distrib_catalogue.hpp>

namespace laplace::model {

namespace detail_register {

template <class D>
concept starts_from_summary = requires(const D d, const distrib::distrib_sample_summary& s) { d.start_value(s); };
template <class D>
concept starts_from_sample = requires(const D d, const std::vector<double>& y) { d.start_value(y); };
template <class D>
concept declares_expected_info = requires(const D d) { d.expected_info(); };
template <class D>
concept declares_value_regularity = requires { D::y_regularity; };

inline std::optional<int> order_or_all(int order) {
  return order == distrib::infinitely_smooth ? std::nullopt : std::optional<int>(order);
}

// a point strictly inside the domain of a parameter
inline double inner_point(const distrib::distrib_param_info& p) {
  const bool from = std::isfinite(p.lower), to = std::isfinite(p.upper);
  if (from && to) return p.lower + 0.5 * (p.upper - p.lower);
  return from ? p.lower + 1.0 : to ? p.upper - 1.0 : 0.0;
}

// a univariate law with every parameter inside its domain and every data field NaN
template <class D>
D inner_law() {
  double theta[D::n_params], fields[distrib::distrib_n_data<D>() + 1];
  for (int j = 0; j < D::n_params; ++j) theta[j] = inner_point(D::params[j]);
  for (double& f : fields) f = std::numeric_limits<double>::quiet_NaN();
  return distrib::distrib_at_unit<D>(D{}, theta, fields);
}

}  // namespace detail_register

/// \ingroup model_catalogue
/// \brief The name of each parameter of a law with its meaning, in the order of the law.
using parameter_meanings = std::vector<std::pair<std::string, std::string>>;

/// \ingroup model_catalogue
/// \brief The catalogue entry of a univariate law that is a type.
///
/// The kind, the parameters with their domains and regularity, the data fields, the ends of the support, and whether
/// the law has a start and an expected information are read from the type. The default links follow from the domains by
/// default_link_map(). The first parameter is marked as the location.
/// \tparam D Univariate distribution type.
/// \param name The name of the law.
/// \param meanings The meaning of each parameter.
/// \return The entry, to be given to distrib_registry::add().
/// \throw laplace::model::model_error If the names in `meanings` are not those of the parameters of `D`, or the ends of
/// the support depend on a parameter.
template <class D>
distrib_catalogue_entry make_catalogue_entry(std::string name, const parameter_meanings& meanings) {
  distrib_catalogue_entry entry;
  entry.name = std::move(name);
  entry.kind = D::kind == distrib::distrib_kind::continuous ? distrib_value_kind::continuous
                                                            : distrib_value_kind::discrete;
  bool matches = meanings.size() == static_cast<std::size_t>(D::n_params);
  for (int j = 0; matches && j < D::n_params; ++j)
    matches = meanings[static_cast<std::size_t>(j)].first == D::params[j].name;
  if (!matches)
    throw model_error(model_error_code::missing_statement, {},
                      "the meanings given for the law `" + entry.name + "` are not those of its parameters");

  for (int j = 0; j < D::n_params; ++j) {
    const distrib::distrib_param_info& p = D::params[j];
    if (p.moves_support)
      throw model_error(model_error_code::not_applicable, {.parameter = p.name},
                        "the support of the law `" + entry.name + "` depends on its parameter `" + p.name + "`");
    entry.parameters.push_back({p.name, p.lower, p.upper, p.circular, default_link_map(p.lower, p.upper, p.circular),
                                meanings[static_cast<std::size_t>(j)].second,
                                detail_register::order_or_all(p.regularity),
                                std::vector<double>(p.axis_kinks.point, p.axis_kinks.point + p.axis_kinks.count),
                                p.axis_kinks.continuous_order, j == 0});
  }

  // the support is read at NaN data fields: an end that comes out NaN is the field itself
  constexpr int n_data = distrib::distrib_n_data<D>();
  for (int j = 0; j < n_data; ++j)
    entry.data_fields.push_back(
        {distrib::distrib_data_fields<D>()[j].name, distrib::distrib_data_fields<D>()[j].meaning});
  const D law = detail_register::inner_law<D>();
  entry.support_lower = law.support_lower();
  entry.support_upper = law.support_upper();
  if (std::isnan(entry.support_upper)) {
    static_assert(n_data <= 1, "make_catalogue_entry: with several data fields the end of the support is ambiguous");
    entry.support_upper = std::numeric_limits<double>::infinity();
    entry.support_upper_field = entry.data_fields.at(0).name;
  }

  entry.has_start_value = detail_register::starts_from_summary<D> || detail_register::starts_from_sample<D>;
  entry.has_expected_info = detail_register::declares_expected_info<D>;
  if constexpr (detail_register::declares_value_regularity<D>)
    entry.value_continuous_order = detail_register::order_or_all(D::y_regularity);
  return entry;
}

}  // namespace laplace::model
