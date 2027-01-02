// The maps of a description as scalar bijectors, and the value of a parameter from its linear predictor.
#include "engine_map.hpp"
#include "map_values.hpp"
#include "name_list.hpp"
#include "shared_rules.hpp"

#include <laplace/model/link_value.hpp>
#include <laplace/model/plain_lowering.hpp>

#include <charconv>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

namespace laplace::model {
namespace detail_lowering {

bijector::scalar_bijector engine_map(const map_description& m) {
  if (m.name == "alr")
    throw model_error(model_error_code::not_applicable, {},
                      "the map `alr` takes all the shares together and has no value for one of them");
  using map = bijector::scalar_bijector_map;
  using bijector::scalar_bijector;
  static const std::map<std::string, map> of_log_odds = {{"probit_log_odds", map::probit_log_odds},
                                                         {"cauchit_log_odds", map::cauchit_log_odds},
                                                         {"cloglog_log_odds", map::cloglog_log_odds},
                                                         {"loglog_log_odds", map::loglog_log_odds}};
  if (const auto at = of_log_odds.find(m.name); at != of_log_odds.end()) return scalar_bijector{at->second};
  const auto known = detail_maps::map_table().find(m.name);
  if (known == detail_maps::map_table().end())
    throw model_error(model_error_code::unknown_name, {}, "there is no map " + detail_names::quoted(m.name));
  if (static_cast<int>(m.numbers.size()) != known->second)
    throw model_error(model_error_code::length_mismatch, {},
                      "the map " + detail_names::quoted(m.name) + " takes " + std::to_string(known->second) +
                          " numbers, not " + std::to_string(m.numbers.size()));
  if (const std::string fault = detail_maps::map_fault(m); !fault.empty())
    throw model_error(model_error_code::invalid_number, {}, "the map " + detail_names::quoted(m.name) + ": " + fault);
  static const std::map<std::string, map> plain = {
      {"identity", map::identity}, {"log", map::log},         {"exp", map::exp},       {"logit", map::logit},
      {"probit", map::probit},     {"cauchit", map::cauchit}, {"cloglog", map::cloglog},
      {"loglog", map::loglog},     {"inverse", map::inverse}, {"inverse_sq", map::inverse_sq},
      {"sqrt", map::sqrt},         {"atanh", map::atanh},     {"asinh", map::asinh}};
  if (const auto at = plain.find(m.name); at != plain.end()) return scalar_bijector{at->second};
  if (m.name == "affine") return scalar_bijector::affine(m.numbers.at(0), m.numbers.at(1));
  if (m.name == "power") return scalar_bijector::power(m.numbers.at(0));
  if (m.name == "softplus") return scalar_bijector::softplus(m.numbers.at(0));
  scalar_bijector b;
  if (m.name == "bounded") {
    b.map = map::bounded, b.lower = m.numbers.at(0), b.upper = m.numbers.at(1);
  } else if (m.name == "lower_bounded") {
    b.map = map::lower_bounded, b.lower = m.numbers.at(0);
  } else if (m.name == "upper_bounded") {
    b.map = map::upper_bounded, b.upper = m.numbers.at(0);
  } else {
    b.map = m.name == "box_cox" ? map::box_cox : map::yeo_johnson, b.exponent = m.numbers.at(0);
  }
  return b;
}

std::optional<std::string> owner_of_mass(const std::string& name) {
  constexpr std::string_view start = "mass_at_";
  const std::size_t at = name.rfind(start);  // what follows is a number, also when a response has such a name
  if (at == std::string::npos || (at > 0 && name[at - 1] != '.')) return std::nullopt;
  const char* const from = name.data() + at + start.size();
  const char* const end = name.data() + name.size();
  double point = 0.0;
  const auto read = std::from_chars(from, end, point);
  if (read.ec != std::errc{} || read.ptr != end) return std::nullopt;
  return name.substr(0, at);
}

bool reads_log_odds(const lowered_parameter& p) { return !p.free_scale && owner_of_mass(p.name); }

map_description map_from_law(const lowered_parameter& p) {
  return reads_log_odds(p) ? detail_shared::log_odds_map(p.link) : p.link;
}

}  // namespace detail_lowering

natural_value link_value(const map_description& link, double eta) {
  const bijector::scalar_bijector map = detail_lowering::engine_map(link);
  return {map.inverse(eta), map.inverse_d1(eta)};
}

}  // namespace laplace::model
