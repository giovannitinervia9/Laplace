// The errors of the C interface: one list per thread.
#include "call_guard.hpp"

#include <laplace/model/model_error.hpp>
#include <laplace/model/validate.hpp>

#include <cstdint>
#include <exception>
#include <new>
#include <utility>
#include <vector>

namespace laplace::c_interface {
namespace {

using enum model::model_error_code;
static_assert(LAPLACE_EMPTY_NAME == int(empty_name) && LAPLACE_DUPLICATE_NAME == int(duplicate_name) &&
              LAPLACE_UNKNOWN_NAME == int(unknown_name) && LAPLACE_LENGTH_MISMATCH == int(length_mismatch) &&
              LAPLACE_WRONG_KIND == int(wrong_kind) && LAPLACE_WRONG_ELEMENT_TYPE == int(wrong_element_type) &&
              LAPLACE_INVALID_SHAPE == int(invalid_shape) && LAPLACE_INVALID_CODE == int(invalid_code) &&
              LAPLACE_DUPLICATE_LABEL == int(duplicate_label) && LAPLACE_UNKNOWN_LABEL == int(unknown_label) &&
              LAPLACE_INVALID_SPARSE_STRUCTURE == int(invalid_sparse_structure) &&
              LAPLACE_MISSING_VALUE == int(missing_value) && LAPLACE_INEXACT_INTEGER == int(inexact_integer));
static_assert(LAPLACE_INVALID_NUMBER == int(invalid_number) &&
              LAPLACE_CONTRADICTORY_STATEMENT == int(contradictory_statement) &&
              LAPLACE_MISSING_STATEMENT == int(missing_statement) && LAPLACE_NOT_APPLICABLE == int(not_applicable) &&
              LAPLACE_OUTSIDE_SUPPORT == int(outside_support) && LAPLACE_BOUNDS_OUT_OF_ORDER == int(bounds_out_of_order) &&
              LAPLACE_CYCLIC_DEFINITION == int(cyclic_definition) && LAPLACE_CAPACITY_EXCEEDED == int(capacity_exceeded) &&
              LAPLACE_UNSUPPORTED_COMBINATION == int(unsupported_combination) &&
              LAPLACE_NOT_CONSTANT_IN_LEVEL == int(not_constant_in_level) &&
              LAPLACE_REPEATED_POSITION == int(repeated_position) && LAPLACE_NOT_IDENTIFIED == int(not_identified) &&
              LAPLACE_NOT_COMPILED == int(not_compiled) &&
              LAPLACE_INTERNAL_ERROR == int(internal_error) && LAPLACE_INVALID_FORMULA == int(invalid_formula) &&
              LAPLACE_INVALID_TEXT == int(invalid_text));

struct stored_error {
  int code = 0;
  std::string text, sentence, remedy;
  model::model_error_place place{};
};

struct thread_errors {
  std::vector<stored_error> errors;
  std::string text;            // of all of them
  bool out_of_memory = false;  // told without allocating
};
thread_local thread_errors last;

constexpr const char* no_memory = "the memory is not enough";

stored_error stored(const model::model_error& e) {
  return {int(e.code()), e.what(), e.sentence(), e.remedy(), e.place()};
}

void store_one(int code, const std::string& text) {
  last.errors = {{code, text, text, {}, {}}};
  last.text = text;
}

}  // namespace

void clear_errors() noexcept {
  last.errors.clear();
  last.text.clear();
  last.out_of_memory = false;
}

int store_current_exception() noexcept {
  try {
    try {
      throw;
    } catch (const model::model_validation_error& e) {
      std::vector<stored_error> found;
      for (const model::model_error& one : e.errors()) found.push_back(stored(one));
      last.errors = std::move(found);
      last.text = e.what();
      return int(e.code());
    } catch (const model::model_error& e) {
      last.errors = {stored(e)};
      last.text = e.what();
      return int(e.code());
    } catch (const call_error& e) {
      store_one(e.code, e.what());
      return e.code;
    } catch (const std::bad_alloc&) {
      throw;
    } catch (const std::length_error&) {  // a container asked for more than can exist
      throw;
    } catch (const std::exception& e) {
      store_one(LAPLACE_INTERNAL_ERROR, std::string("Laplace failed where its checks should have refused: ") + e.what());
    } catch (...) {
      store_one(LAPLACE_INTERNAL_ERROR, "Laplace failed with an unknown exception");
    }
    return LAPLACE_INTERNAL_ERROR;
  } catch (...) {  // no memory, for the work or for the text of its error
    clear_errors();
    last.out_of_memory = true;
    return LAPLACE_OUT_OF_MEMORY;
  }
}

}  // namespace laplace::c_interface

using namespace laplace::c_interface;

const char* laplace_last_error(void) { return last.out_of_memory ? no_memory : last.text.c_str(); }

int laplace_error_count(void) { return last.out_of_memory ? 1 : int(last.errors.size()); }

int laplace_error_at(int index, laplace_error* out) {
  if (!out || index < 0 || index >= laplace_error_count()) return LAPLACE_INVALID_ARGUMENT;
  if (last.out_of_memory) {
    *out = {LAPLACE_OUT_OF_MEMORY, no_memory, no_memory, "", "", "", "", "", 0};
    return LAPLACE_OK;
  }
  const stored_error& e = last.errors[std::size_t(index)];
  *out = {e.code,
          e.text.c_str(),
          e.sentence.c_str(),
          e.remedy.c_str(),
          e.place.parameter.c_str(),
          e.place.term.c_str(),
          e.place.column.c_str(),
          e.place.level.c_str(),
          e.place.row};
  return LAPLACE_OK;
}
