// Shared by the tests of the windowed form of a law (test_catalogue_forms_window_*.cpp).
#pragma once

#include "catalogue_form_common.hpp"

namespace catalogue_form_test {

// the model with its response held within the bounds of the truncation
inline small_model bounded_response(small_model a, double lower, double upper) {
  for (double& y : a.spec.y) y = std::min(std::max(y, lower), upper);
  return a;
}

// the model with the columns of an exact response under the window w
inline small_model in_window(small_model a, const lm::constant_window& w) {
  write_window(a.spec, w);
  return a;
}

}  // namespace catalogue_form_test
