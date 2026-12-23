// Shared by the tests of laplace::model that check refusals: the error a call throws, compared whole.
#pragma once

#include <doctest/doctest.h>

#include <laplace/model/model_error.hpp>

#include <string>
#include <utility>

// Runs `call`, which must throw a model_error with this code, this whole text and this column, and returns it.
template <class F>
laplace::model::model_error check_refused(laplace::model::model_error_code code, const std::string& column,
                                          const std::string& text, F&& call) {
  try {
    std::forward<F>(call)();
  } catch (const laplace::model::model_error& error) {
    CHECK(static_cast<int>(error.code()) == static_cast<int>(code));
    CHECK(std::string(error.what()) == text);
    CHECK(error.place().column == column);
    return error;
  }
  FAIL("nothing was refused; expected: " << text);
  return {code, {}, {}};
}
