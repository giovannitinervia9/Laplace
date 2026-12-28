// Confidence sets of the places of break-points common to all the rows. Private to src/model.
#pragma once

#include "../fit_setup.hpp"

#include <laplace/engine/interval_request.hpp>
#include <laplace/model/profile.hpp>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace laplace::model::detail_fit {

struct opened_places {
  fit_setup setup;
  common_place_problem search;
  engine::common_break_points found;  // the places of the fit, as the search returned them
};
// Prepares the search of the fit again. Refuses other data than those of the fit.
std::unique_ptr<opened_places> open_common_places(const fitted_model& fit, const data_table& data,
                                                  common_place_trace trace = {});

struct place_of_break_point {
  int term = 0, change = 0;
};
// The break-point common to all the rows that the names of coefficient_table() mean; none for any other number.
std::optional<place_of_break_point> find_place(const fitted_model_data& d, const fitted_quantity& q);

// The rows of the confidence set of a place.
struct place_piece {
  double lower = nan, upper = nan;
  std::string lower_state, upper_state;
};
struct place_set {
  double estimate = nan;
  std::vector<place_piece> pieces;
  std::string note;
};
void check_place_request(const fitted_model_data& d, const place_of_break_point& at, const fitted_quantity& q,
                         const engine::interval_request& request);
place_set confidence_set_of(const opened_places& opened, const place_of_break_point& at,
                            const engine::interval_request& request);

}  // namespace laplace::model::detail_fit
