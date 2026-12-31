// Post-fit tables and saving of a model with random effects joined by a Gaussian coupling.
#include "coupled_effects_common.hpp"
#include "save_common.hpp"

#include <chrono>
#include <filesystem>
#include <string>
#include <system_error>

using namespace coupled_effects_test;

namespace {

struct temp_dir {
  std::filesystem::path path;

  temp_dir() {
    static int counter = 0;
    const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
    path = std::filesystem::temp_directory_path() /
           ("laplace_coupled_save_test_" + std::to_string(ticks) + "_" + std::to_string(++counter));
    std::filesystem::create_directories(path);
  }
  ~temp_dir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
  temp_dir(const temp_dir&) = delete;
  temp_dir& operator=(const temp_dir&) = delete;
};

}  // namespace

TEST_CASE("after fit: coupled effects correlation table, save/load, and law-independent tables") {
  const student_data d;
  const lm::fitted_model f =
      lm::fit(coupled(lm::named_distrib("student_t1"), lm::named_distrib("gaussian1")), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  // 1. correlation_table() and its request form
  const lm::result_table c = f.correlation_table();
  REQUIRE(c.row_count() == 1);
  CHECK(c.text("first")[0] == "a");
  CHECK(c.text("second")[0] == "b");
  check_close("correlation estimate", c.numbers("estimate")[0], hyper(f, "correlation"), 1e-12);

  const lm::result_table cr = f.correlation_table({});
  REQUIRE(cr.row_count() == 1);
  CHECK(cr.text("note")[0] == "between the normal scores of the coefficients, not between the coefficients");

  const lm::result_table cr_sd = f.correlation_table({.standard_deviations = true});
  REQUIRE(cr_sd.row_count() == 1);
  CHECK(cr_sd.text("quantity")[0] == "correlation");
  CHECK(cr_sd.text("note")[0] == "between the normal scores of the coefficients, not between the coefficients");

  // 2. Saved to a file and read back
  const temp_dir dir;
  const std::filesystem::path file = dir.path / "coupled.fit";
  lm::save_fitted_model(f, file);
  const lm::fitted_model loaded = lm::load_fitted_model(file);
  CHECK(save_test::same_table(f.coefficient_table(), loaded.coefficient_table()));
  CHECK(save_test::same_table(f.hyper_table(), loaded.hyper_table()));
  CHECK(save_test::same_table(f.correlation_table(), loaded.correlation_table()));
  CHECK(save_test::same_table(f.correlation_table({.standard_deviations = true}),
                              loaded.correlation_table({.standard_deviations = true})));

  // 3. Tables that do not depend on the kind of law
  const lm::result_table ic = f.information_criterion_table();
  CHECK(ic.row_count() > 0);
  const lm::result_table eff = f.effect_table();
  CHECK(eff.row_count() == 40 * 2);
}

TEST_CASE("after fit: effects joined by a Student t copula") {
  const student_data d;
  const lm::fitted_model f =
      lm::fit(coupled(lm::named_distrib("student_t1"), lm::named_distrib("gaussian1"),
                      lm::student_coupling(lm::unstructured_correlation()), 6.0),
              d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table cr = f.correlation_table({});
  REQUIRE(cr.row_count() == 1);
  CHECK(cr.text("note")[0] == "between the Student t scores of the coefficients, not between the coefficients");

  const lm::result_table ht = f.hyper_table();
  const std::size_t nu_row = row_of(ht, {{"name", "nu"}});
  check_close("nu", ht.numbers("estimate")[nu_row], 6.0, 1e-12);
  CHECK(ht.text("state")[nu_row] == "held");

  const temp_dir dir;
  const std::filesystem::path file = dir.path / "coupled_student.fit";
  lm::save_fitted_model(f, file);
  const lm::fitted_model loaded = lm::load_fitted_model(file);
  CHECK(save_test::same_table(f.hyper_table(), loaded.hyper_table()));
  CHECK(save_test::same_table(f.correlation_table(), loaded.correlation_table()));
}
