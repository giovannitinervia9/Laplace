// Shared helpers for tests of laplace::model::check_law().
#pragma once

#include <doctest/doctest.h>

#include <laplace/model/check_law.hpp>

#include <string>
#include <vector>

namespace lm = laplace::model;
namespace ld = laplace::distrib;

template <class D>
std::vector<lm::law_check_row> rows_of(const D& law = D{}) {
  return lm::check_law("tested", lm::checkable_law_of<D>(law));
}

template <class D>
void check_right(const std::string& not_checked = "", const D& law = D{}) {
  const std::vector<lm::law_check_row> rows = rows_of<D>(law);
  CHECK(!rows.empty());
  std::string skipped;
  std::string reasons;
  for (const lm::law_check_row& r : rows) {
    CHECK(r.law == "tested");
    if (!r.passed) {
      if (!skipped.empty()) skipped += "; ";
      skipped += r.check;
    }
    if (!r.reason.empty()) {
      if (!reasons.empty()) reasons += "\n";
      reasons += r.check + ": " + r.reason;
    }
  }
  INFO(reasons);
  CHECK(skipped == not_checked);
}
