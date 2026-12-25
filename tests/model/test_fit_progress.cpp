// The calls of the progress function of fit(), and that it changes no number.
#include "description_models.hpp"
#include "fit_common.hpp"

#include <stdexcept>

using namespace fit_test;

TEST_CASE("fit: the progress function sees both searches and changes no number") {
  const linear_data d(40);
  const auto m = model_description_test::linear_regression();
  std::vector<lm::fit_progress> seen;
  const lm::fitted_model f = lm::fit(m, d.table, {}, [&](const lm::fit_progress& p) {
    seen.push_back(p);
    return lm::fit_request::proceed;
  });
  const lm::fitted_model g = lm::fit(m, d.table);
  CHECK(f.criterion().value == g.criterion().value);
  CHECK(f.coefficient_table().numbers("estimate") == g.coefficient_table().numbers("estimate"));
  const auto of = [&](lm::fit_phase phase) {
    std::vector<lm::fit_progress> p;
    for (const auto& one : seen)
      if (one.phase == phase) p.push_back(one);
    return p;
  };
  const auto outer = of(lm::fit_phase::criterion_search), inner = of(lm::fit_phase::coefficient_search);
  REQUIRE(static_cast<long>(outer.size()) == f.certificate().criterion_search->iterations);
  REQUIRE(!inner.empty());
  for (std::size_t k = 0; k < outer.size(); ++k) CHECK(outer[k].iteration == static_cast<int>(k) + 1);
  CHECK(outer.back().value == f.criterion().value);
  CHECK(inner.front().iteration == 1);
  CHECK(inner.front().coefficient_searches == 1);
  CHECK(std::ranges::is_sorted(seen, {}, &lm::fit_progress::elapsed_seconds));
}

TEST_CASE("fit: an exception of the progress function reaches the caller unchanged, and a stop is refused by name") {
  const linear_data d(40);
  const auto m = model_description_test::linear_regression();
  CHECK_THROWS_WITH_AS(
      lm::fit(m, d.table, {}, [](const lm::fit_progress&) -> lm::fit_request { throw std::invalid_argument("mine"); }), "mine",
      std::invalid_argument);
  CHECK(error_of([&] { lm::fit(m, d.table, {}, [](const lm::fit_progress&) { return lm::fit_request::stop; }); }).code() ==
        code::unsupported_combination);
}
