// What the checks of a law of one number and of a law of several numbers share. Private to src/model.
#pragma once

#include "check_law_numbers.hpp"
#include "name_list.hpp"

#include <laplace/model/check_law.hpp>
#include <laplace/model/model_error.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model::detail_check_law {

// The rows of the checks of one law, and the error of the check that fails.
class law_check_report {
 public:
  law_check_report(std::string name, law_check_step step) : name_(std::move(name)), step_(std::move(step)) {}

 protected:
  std::vector<law_check_row> rows_;

  void begin(const std::string& check) {
    current_check_ = check;
    if (step_) step_(check);
  }
  void passed(const std::string& reason = {}) { rows_.push_back({name_, current_check_, true, reason}); }
  void not_checked(const std::string& reason) { rows_.push_back({name_, current_check_, false, reason}); }

  [[noreturn]] void fail(const std::string& place, const std::string& text) const {
    throw model_error(model_error_code::law_check_failed, {},
                      "the law " + detail_names::quoted(name_) + " fails the check of " + current_check_ + ": " + text +
                          ", at " + place,
                      "Correct the source of the law and compile it again");
  }

  // Compares a derivative with component i of the differences; true when they decide. `size`: see tolerance_of().
  bool agrees(const std::string& place, const std::string& what, double value, const central_difference& d,
              std::size_t i, double size) const {
    const double estimate = d.value[i], tolerance = tolerance_of(value, d, i, size);
    if (std::abs(value - estimate) > tolerance)
      fail(place, what + " is " + number_text(value) + ", and the differences of the function of one order less give " +
                      number_text(estimate) + " (they may differ by " + number_text(tolerance) + ")");
    return tolerance <= 0.01 * std::max(std::abs(value), std::abs(estimate)) ||
           tolerance <= 1e-6 * std::max(1.0, d.largest[i]);
  }

  void finish_decided(const std::vector<bool>& decided, const std::vector<std::string>& names) {
    bool any = false;
    std::string undecided;
    for (std::size_t i = 0; i < decided.size(); ++i) {
      if (decided[i]) any = true;
      else undecided += (undecided.empty() ? "" : ", ") + names[i];
    }
    if (!any) not_checked("the differences are too rough");
    else passed(undecided.empty() ? "" : "not decided for " + undecided);
  }

 private:
  std::string name_, current_check_;
  law_check_step step_;
};

std::vector<law_check_row> check_vector_law(const std::string& name, const checkable_vector_law& law,
                                            const law_check_step& step);

}  // namespace laplace::model::detail_check_law
