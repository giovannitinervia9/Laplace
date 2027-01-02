// The optimizer of the estimates in a fit with break-points of each subject, where the effects are integrated by points.
#include "break_point_law_check.hpp"
#include "on_device.hpp"

#include <string>
#include <vector>

using namespace break_point_exact;
namespace lm = laplace::model;
namespace lo = laplace::optimizers;

TEST_CASE("fit, optimizers: break-points of each subject" * doctest::skip(on_device)) {
  const auto draw = [](engine_test::rng& r, double eta) { return eta + 0.6 * r.norm(); };
  const jump_data d = simulate_jumps(20, 10, 101, draw, 1.0, 1.5, 5.0, 1.0);
  const lm::model_description m = jump_model(lm::named_distrib("gaussian1"));
  const lm::data_table t = table_of(d);
  lm::break_point_fit_settings settings;
  settings.intervals = false;
  const lm::fitted_model usual = lm::fit(m, t, {.break_points = settings});
  REQUIRE(usual.certificate().state == lm::certificate_state::converged);
  const lm::fitted_model named = lm::fit(m, t, {.outer_optimizer = lo::bfgs_settings{}, .break_points = settings});
  CHECK(named.criterion().value == usual.criterion().value);
  const auto& se = usual.coefficient_table().numbers("standard_error");
  for (const lo::smooth_optimizer_choice& choice :
       {lo::smooth_optimizer_choice(lo::lbfgs_settings{}), lo::smooth_optimizer_choice(lo::conjugate_gradient_settings{})}) {
    CAPTURE(std::string(lo::optimizer_name(choice)));
    const lm::fitted_model f = lm::fit(m, t, {.outer_optimizer = choice, .break_points = settings});
    CAPTURE(f.certificate().reason);
    CHECK(f.certificate().state == lm::certificate_state::converged);
    const auto &a = f.coefficient_table().numbers("estimate"), &b = usual.coefficient_table().numbers("estimate");
    for (std::size_t j = 0; j < a.size(); ++j) CHECK(std::fabs(a[j] - b[j]) <= 0.1 * se[j]);  // the accuracy the fit asks for
  }
}
