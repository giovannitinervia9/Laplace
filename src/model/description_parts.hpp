// Parts of a description as texts of their own, in the form that they have inside description_text(). Private to src/model.
// The types are those instantiated in description_text.cpp and description_reader.cpp.
#pragma once

#include "json_reader.hpp"

#include <laplace/model/description.hpp>

#include <string>
#include <string_view>

namespace laplace::model::detail_parts {

template <class T>
std::string part_text(const T& part);

template <class T>
T part_from_text(std::string_view text);  // throws as description_from_text()

// The options of an interval, as in the member `interval` of the options of a fit; what is not there stays as in `otherwise`.
engine::interval_request interval_request_from(const detail_json::json_node& at, engine::interval_request otherwise = {});

#define LAPLACE_DESCRIPTION_PARTS(DO) \
  DO(model_term) DO(map_description) DO(distrib_description) DO(structure_description) DO(hyper_setting) DO(smooth_penalty) \
  DO(optimizers::any_optimizer_choice) DO(optimizers::smooth_optimizer_choice)

}  // namespace laplace::model::detail_parts
