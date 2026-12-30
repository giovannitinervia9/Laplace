// The errors of the C interface: one list per thread.
#include "call_guard.hpp"

#include <laplace/model/model_error.hpp>
#include <laplace/model/validate.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <new>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace laplace::c_interface {
namespace {

const char* name_of(model::model_error_code c) noexcept {
  using enum model::model_error_code;
#define LAPLACE_C_CODE(number, name) \
  case name: static_assert(number == int(name)); return #name
  switch (c) {
    LAPLACE_C_CODE(LAPLACE_EMPTY_NAME, empty_name);
    LAPLACE_C_CODE(LAPLACE_DUPLICATE_NAME, duplicate_name);
    LAPLACE_C_CODE(LAPLACE_UNKNOWN_NAME, unknown_name);
    LAPLACE_C_CODE(LAPLACE_LENGTH_MISMATCH, length_mismatch);
    LAPLACE_C_CODE(LAPLACE_WRONG_KIND, wrong_kind);
    LAPLACE_C_CODE(LAPLACE_WRONG_ELEMENT_TYPE, wrong_element_type);
    LAPLACE_C_CODE(LAPLACE_INVALID_SHAPE, invalid_shape);
    LAPLACE_C_CODE(LAPLACE_INVALID_CODE, invalid_code);
    LAPLACE_C_CODE(LAPLACE_DUPLICATE_LABEL, duplicate_label);
    LAPLACE_C_CODE(LAPLACE_UNKNOWN_LABEL, unknown_label);
    LAPLACE_C_CODE(LAPLACE_INVALID_SPARSE_STRUCTURE, invalid_sparse_structure);
    LAPLACE_C_CODE(LAPLACE_MISSING_VALUE, missing_value);
    LAPLACE_C_CODE(LAPLACE_INEXACT_INTEGER, inexact_integer);
    LAPLACE_C_CODE(LAPLACE_INVALID_NUMBER, invalid_number);
    LAPLACE_C_CODE(LAPLACE_CONTRADICTORY_STATEMENT, contradictory_statement);
    LAPLACE_C_CODE(LAPLACE_MISSING_STATEMENT, missing_statement);
    LAPLACE_C_CODE(LAPLACE_NOT_APPLICABLE, not_applicable);
    LAPLACE_C_CODE(LAPLACE_OUTSIDE_SUPPORT, outside_support);
    LAPLACE_C_CODE(LAPLACE_BOUNDS_OUT_OF_ORDER, bounds_out_of_order);
    LAPLACE_C_CODE(LAPLACE_CYCLIC_DEFINITION, cyclic_definition);
    LAPLACE_C_CODE(LAPLACE_CAPACITY_EXCEEDED, capacity_exceeded);
    LAPLACE_C_CODE(LAPLACE_UNSUPPORTED_COMBINATION, unsupported_combination);
    LAPLACE_C_CODE(LAPLACE_NOT_CONSTANT_IN_LEVEL, not_constant_in_level);
    LAPLACE_C_CODE(LAPLACE_REPEATED_POSITION, repeated_position);
    LAPLACE_C_CODE(LAPLACE_NOT_IDENTIFIED, not_identified);
    LAPLACE_C_CODE(LAPLACE_NOT_COMPILED, not_compiled);
    LAPLACE_C_CODE(LAPLACE_INTERNAL_ERROR, internal_error);
    LAPLACE_C_CODE(LAPLACE_INVALID_FORMULA, invalid_formula);
    LAPLACE_C_CODE(LAPLACE_LIBRARY_NOT_LOADED, library_not_loaded);
    LAPLACE_C_CODE(LAPLACE_INCOMPATIBLE_LIBRARY, incompatible_library);
    LAPLACE_C_CODE(LAPLACE_INVALID_TEXT, invalid_text);
    LAPLACE_C_CODE(LAPLACE_INVALID_FILE, invalid_file);
    LAPLACE_C_CODE(LAPLACE_LAW_CHECK_FAILED, law_check_failed);
  }
#undef LAPLACE_C_CODE
  return "";
}

struct stored_error {
  int code = 0;
  std::string text, sentence, remedy;
  model::model_error_place place{};
  std::string data = "{}";
};

struct thread_errors {
  std::vector<stored_error> errors;
  std::string text;            // of all of them
  bool out_of_memory = false;  // told without allocating
};
#if defined(_WIN32) && defined(__GNUC__)
// Not thread_local: this gcc frees the memory of the variables of a thread before it runs their destructors.
void WINAPI free_errors(void* errors) { delete static_cast<thread_errors*>(errors); }

// Freed when the library is unloaded, which can happen as long as it is not started: Windows then calls free_errors() for
// every thread, and no thread that ends later calls a function that is gone. When the process ends no destructor runs.
struct error_slot {
  const DWORD index = FlsAlloc(free_errors);
  ~error_slot() {
    if (index != FLS_OUT_OF_INDEXES) FlsFree(index);
  }
};

thread_errors& last() noexcept {
  static thread_errors shared;  // for a thread without memory for its own
  static const error_slot slot;
  void* own = FlsGetValue(slot.index);
  if (!own) {
    own = new (std::nothrow) thread_errors;
    if (own && !FlsSetValue(slot.index, own)) {
      free_errors(own);
      own = nullptr;
    }
  }
  return own ? *static_cast<thread_errors*>(own) : shared;
}
#else
thread_errors& last() noexcept {
  thread_local thread_errors errors;
  return errors;
}
#endif

constexpr const char* no_memory = "the memory is not enough";

std::string data_text(const model::model_error_place& p) {
  const auto number = [](double v) -> std::string {
    if (!std::isfinite(v)) return "null";
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    return buf;
  };
  std::string out = "{";
  const auto add_comma = [&] {
    if (out.size() > 1) out += ", ";
  };
  if (!p.missing_parts.empty()) {
    add_comma();
    out += "\"missing_parts\": [";
    for (std::size_t i = 0; i < p.missing_parts.size(); ++i) {
      if (i > 0) out += ", ";
      out += "\"" + p.missing_parts[i] + "\"";
    }
    out += "]";
  }
  if (!p.capacity.counted.empty()) {
    add_comma();
    out += "\"counted\": \"" + p.capacity.counted + "\", \"needed\": " + number(p.capacity.needed) +
           ", \"limit\": " + number(p.capacity.limit);
  }
  out += "}";
  return out;
}

stored_error stored(const model::model_error& e) {
  return {int(e.code()), e.what(), e.sentence(), e.remedy(), e.place(), data_text(e.place())};
}

void store_one(int code, const std::string& text) {
  last().errors = {{code, text, text, {}, {}}};
  last().text = text;
}

}  // namespace

void clear_errors() noexcept {
  last().errors.clear();
  last().text.clear();
  last().out_of_memory = false;
}

int store_current_exception() noexcept {
  try {
    try {
      throw;
    } catch (const model::model_validation_error& e) {
      std::vector<stored_error> found;
      for (const model::model_error& one : e.errors()) found.push_back(stored(one));
      last().errors = std::move(found);
      last().text = e.what();
      return int(e.code());
    } catch (const model::model_error& e) {
      last().errors = {stored(e)};
      last().text = e.what();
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
    last().out_of_memory = true;
    return LAPLACE_OUT_OF_MEMORY;
  }
}

}  // namespace laplace::c_interface

using namespace laplace::c_interface;

const char* laplace_last_error(void) { return last().out_of_memory ? no_memory : last().text.c_str(); }

int laplace_error_count(void) { return last().out_of_memory ? 1 : int(last().errors.size()); }

int laplace_error_at(int index, laplace_error* out) {
  if (!out || index < 0 || index >= laplace_error_count()) return LAPLACE_INVALID_ARGUMENT;
  if (last().out_of_memory) {
    *out = {LAPLACE_OUT_OF_MEMORY, no_memory, no_memory, "", "", "", "", "", 0};
    return LAPLACE_OK;
  }
  const stored_error& e = last().errors[std::size_t(index)];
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

const char* laplace_error_unit(int index) {
  const std::vector<stored_error>& errors = last().errors;
  return index < 0 || std::size_t(index) >= errors.size() ? "" : errors[std::size_t(index)].place.unit.c_str();
}

const char* laplace_error_data(int index) {
  const std::vector<stored_error>& errors = last().errors;
  return index < 0 || std::size_t(index) >= errors.size() ? "{}" : errors[std::size_t(index)].data.c_str();
}

const char* laplace_error_name(int code) {
  switch (code) {
    case LAPLACE_OK: return "ok";
    case LAPLACE_OUT_OF_MEMORY: return "out_of_memory";
    case LAPLACE_INVALID_ARGUMENT: return "invalid_argument";
    case LAPLACE_NOT_STARTED: return "not_started";
    case LAPLACE_BUSY: return "busy";
    case LAPLACE_OTHER_START: return "other_start";
    case LAPLACE_STOPPED: return "stopped";
    default: return name_of(static_cast<laplace::model::model_error_code>(code));
  }
}
