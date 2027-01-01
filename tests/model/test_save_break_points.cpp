// Round-trip saving of a fit with a break-point term.
#include "on_device.hpp"
#include "break_point_exact.hpp"
#include "save_common.hpp"

using namespace save_test;

TEST_CASE("save: a jump at a random position" * doctest::skip(on_device)) {
  const break_point_exact::jump_data j = break_point_exact::simulate_jumps(
      24, 10, 201, [](engine_test::rng& r, double eta) { return eta + 0.6 * r.norm(); }, 1.0, 1.5, 5.0, 1.0);
  const lm::data_table data = break_point_exact::table_of(j);
  const lm::fitted_model fit = lm::fit(break_point_exact::jump_model(lm::named_distrib("gaussian1")), data);
  CAPTURE(fit.certificate().reason);
  CHECK(fit.certificate().state == lm::certificate_state::converged);
  CHECK(fit.subject_break_points().row_count() == 24);
  check_saved(fit, &data);
  CHECK(fit.predict(data).row_count() == data.rows());

  const lm::fitted_model back = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(fit));
  CHECK(same_table(fit.subject_break_points(), back.subject_break_points()));
  CHECK(same_table(fit.break_point_table(), back.break_point_table()));
  REQUIRE(back.certificate().break_points.has_value());
  CHECK(back.certificate().break_points->points == fit.certificate().break_points->points);
  CHECK(back.certificate().break_points->no_histories == fit.certificate().break_points->no_histories);
}
