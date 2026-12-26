// profile(): what it refuses, and its callback.
#include "description_models.hpp"
#include "fit_common.hpp"

#include <laplace/model/profile.hpp>

using namespace fit_test;

TEST_CASE("profile: refusals by name") {
  const linear_data d(40), other(40, 0.8), longer(41);
  const lm::model_description m = model_description_test::linear_regression();
  const lm::fitted_model f = lm::fit(m, d.table);
  const lm::fitted_quantity sigma{"sigma"};
  const auto refused = [&](const lm::fitted_quantity& c) { return error_of([&] { (void)lm::profile(f, d.table, c); }); };
  const std::string term = f.coefficient_table().text("term")[row_of(f.coefficient_table(), {{"label", "x1"}})];
  const lm::model_error integrated = refused({"mu", term, "x1"});
  CHECK(integrated.code() == code::not_applicable);
  CHECK(integrated.remedy().find("on_criterion") != std::string::npos);
  CHECK(refused({"mu", term, "x9"}).code() == code::unknown_name);
  CHECK(refused({"tau"}).code() == code::unknown_name);

  for (const lm::data_table* t : {&other.table, &longer.table})
    CHECK(error_of([&] { (void)lm::profile(f, *t, sigma); }).sentence() == "these are not the data of the fit");
  for (const double level : {0.0, 1.0, std::nan("")})
    CHECK(error_of([&] { (void)lm::profile(f, d.table, sigma, {.level = level}); }).code() == code::invalid_number);
  CHECK(error_of([&] { (void)lm::profile(f, d.table, sigma, {.points = -1}); }).code() == code::invalid_number);

  const lm::fitted_model g = lm::fit(m, d.table, {.method = lm::fit_method::penalized_likelihood});
  CHECK(error_of([&] { (void)lm::profile(g, d.table, sigma); }).code() == code::not_applicable);
  const lm::fitted_model h = lm::fit(m, d.table, {.outer_tolerance = 1e-12, .iteration_budget = 1});
  REQUIRE(h.certificate().state == lm::certificate_state::not_converged);
  CHECK(error_of([&] { (void)lm::profile(h, d.table, sigma); }).code() == code::not_applicable);
}

TEST_CASE("profile: the callback counts the places, and its exception reaches the caller") {
  const linear_data d(40);
  const lm::fitted_model f = lm::fit(model_description_test::linear_regression(), d.table);
  int calls = 0;
  const lm::fitted_profile p = lm::profile(f, d.table, {"sigma"}, {.points = 5}, [&](const lm::fit_progress& at) {
    CHECK(at.iteration == ++calls);
    CHECK(std::isfinite(at.value));
    return lm::fit_request::proceed;
  });
  CHECK(calls == static_cast<int>(p.points.row_count()));
  struct abandoned {};
  CHECK_THROWS_AS((void)lm::profile(f, d.table, {"sigma"}, {}, [](const lm::fit_progress&) -> lm::fit_request { throw abandoned{}; }),
                  abandoned);
  CHECK(error_of([&] {
          (void)lm::profile(f, d.table, {"sigma"}, {}, [](const lm::fit_progress&) { return lm::fit_request::stop; });
        }).code() == code::unsupported_combination);
}
