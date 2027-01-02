// The scalar bijector of a map of the description. Private to src/model.
#pragma once

#include <laplace/bijector/scalar.hpp>
#include <laplace/model/distrib_description.hpp>

#include <optional>
#include <string>

namespace laplace::model {

struct lowered_parameter;

namespace detail_lowering {

// Throws a model_error for a name that is not that of a scalar map and for numbers that define none. It also knows the
// maps of detail_shared::log_odds_map().
bijector::scalar_bijector engine_map(const map_description& m);

// Whether the law reads the log-odds of the probability of a point of mass whose equation has another link than the logit.
bool reads_log_odds(const lowered_parameter& p);

// The start of the name of a point of mass: empty, or `<response>.` in a copula; not set for another parameter.
std::optional<std::string> owner_of_mass(const std::string& name);
// The map from what the law reads of `p` to the value of its equation, for a parameter that is not on a free scale.
map_description map_from_law(const lowered_parameter& p);

}  // namespace detail_lowering
}  // namespace laplace::model
