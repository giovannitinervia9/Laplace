// validate(): the order of the checks, and the errors they collect.
#include <laplace/model/validate.hpp>

#include "name_list.hpp"
#include "ordinal_response.hpp"
#include "validate_checks.hpp"

#include <algorithm>
#include <utility>

namespace laplace::model {

model_validation_error::model_validation_error(std::vector<model_error> errors)
    : model_error(errors.front()), errors_(std::move(errors)), text_(errors_.front().what()) {
  if (errors_.size() == 1) return;
  text_ = "the model has " + std::to_string(errors_.size()) + " errors:";
  for (const model_error& e : errors_) text_ += std::string("\n- ") + e.what();
}

void validate(const model_description& model) {
  detail_validate::model_check(model.content(), nullptr, missing_rule::refuse).run();
}

std::vector<std::int64_t> validate(const model_description& model, const data_table& data, missing_rule missing) {
  return detail_validate::model_check(model.content(), &data, missing).run();
}

namespace detail_validate {

std::vector<std::int64_t> model_check::run() {
  check_law();  // before the response, which takes the columns of some laws out of those of every row
  check_response();
  if (!m_.weights.empty() && use_numeric(m_.weights, {"weights"}) && data_)
    on_rows_.push_back([this] { check_weights_column(); });
  check_equations();
  check_definitions();
  attempt({"response"}, [this] { detail_ordinal::check_threshold_equations(m_, table_); });
  check_joined_terms();
  check_shared_names();
  check_cycles();
  check_unused();
  check_combinations();
  check_counts();
  if (data_) {
    find_kept_rows();
    if (!kept_.empty()) {
      check_gaps();
      check_finite();
      for (const std::function<void()>& check : on_rows_) attempt({}, check);
    }
  }
  if (!found_.empty()) throw model_validation_error(std::move(found_));
  return std::move(kept_);
}

void model_check::refuse(model_error_code code, const check_place& at, const std::string& sentence, std::string remedy,
                         model_error_place where) {
  if (where.parameter.empty()) where.parameter = at.parameter;
  if (where.term.empty()) where.term = at.term;
  model_error error(code, std::move(where), at.where.empty() ? sentence : at.where + ": " + sentence, std::move(remedy));
  // a definition that several equations read is walked once for each of them
  const bool known = std::ranges::any_of(found_, [&](const model_error& e) {
    return e.code() == code && e.sentence() == error.sentence();
  });
  if (!known) found_.push_back(std::move(error));
}

bool model_check::attempt(const check_place& at, const std::function<void()>& call) {
  try {
    call();
    return true;
  } catch (const model_error& e) {
    refuse(e.code(), at, e.sentence(), e.remedy(), e.place());
    return false;
  }
}

}  // namespace detail_validate
}  // namespace laplace::model
