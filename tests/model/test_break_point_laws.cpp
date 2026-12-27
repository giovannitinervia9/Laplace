// The table of laws whose fit with break-points is compiled (laplace/model/break_point_laws.hpp), without any engine
// header: entering a solver, finding it, refusing a duplicate, and listing the laws in alphabetical order.
#include "refusal_common.hpp"

#include <laplace/model/break_point_laws.hpp>

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace {
namespace lm = laplace::model;
using code = lm::model_error_code;
}  // namespace

TEST_CASE("break-point laws: a solver is entered once and found by the name of its law") {
  const auto first = reinterpret_cast<lm::break_point_solver>(std::uintptr_t{16});
  const auto second = reinterpret_cast<lm::break_point_solver>(std::uintptr_t{32});

  CHECK(lm::find_break_point_solver("test_law_b") == nullptr);
  CHECK(lm::enter_break_point_solver("test_law_b", first));
  CHECK(lm::find_break_point_solver("test_law_b") == first);
  CHECK(lm::enter_break_point_solver("test_law_b", first));

  check_refused(code::duplicate_name, "",
                "two units fit break-points for the law `test_law_b`",
                [&] { lm::enter_break_point_solver("test_law_b", second); });

  CHECK(lm::enter_break_point_solver("test_law_a", second));
  const std::vector<std::string> laws = lm::break_point_laws();
  CHECK(std::ranges::is_sorted(laws));
  CHECK(std::ranges::find(laws, "test_law_a") != laws.end());
  CHECK(std::ranges::find(laws, "test_law_b") != laws.end());
}
