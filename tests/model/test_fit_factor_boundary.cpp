// A unique standard deviation of a one-factor structure that goes to zero is reported at the boundary.
#include "after_fit_common.hpp"

using namespace after_fit_test;

namespace {

// With one factor the variance that the loadings give to the first effect would be 0.85 * 0.85 / 0.6 > 1,
// so its unique variance is 0 at the maximum.
struct three_col_data {
  numbers y, x1, x2;
  std::vector<int> g;
  labels names;
  lm::data_table table;

  three_col_data() {
    et::rng r(83);
    const double s1 = std::sqrt(1.0 - 0.7225);
    const double c = (0.6 - 0.7225) / s1;
    const double s2 = std::sqrt(1.0 - 0.7225 - c * c);
    for (int k = 0; k < 80; ++k) {
      names.push_back("g" + std::to_string(k));
      const double z0 = r.norm(), z1 = r.norm(), z2 = r.norm();
      const double b0 = z0;
      const double b1 = 0.85 * z0 + s1 * z1;
      const double b2 = 0.85 * z0 + c * z1 + s2 * z2;
      for (int m = 0; m < 12; ++m) {
        const double a = r.norm(), b = r.norm();
        g.push_back(k);
        x1.push_back(a);
        x2.push_back(b);
        y.push_back(0.5 + 0.3 * a - 0.2 * b + b0 + b1 * a + b2 * b + 0.3 * r.norm());
      }
    }
    table.add_column("y", y);
    table.add_column("x1", x1);
    table.add_column("x2", x2);
    table.add_factor("g", g, names);
  }
};

}  // namespace

TEST_CASE("fit: a unique standard deviation of a factor structure that goes to zero is at the boundary") {
  const three_col_data d;
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x1") + lm::linear_term("x2") +
                      lm::random_term("g", {"1", "x1", "x2"}, {.structure = lm::factor_structure(1)});
  const lm::fitted_model f = lm::fit(m, d.table);
  CAPTURE(f.certificate().reason);
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
    std::printf("reason: %s\n", f.certificate().reason.c_str());
    const lm::result_table& h = f.hyper_table();
    for (std::size_t i = 0; i < h.row_count(); ++i) {
      std::printf("  %-16s %12.6g %12.6g %s\n", h.text("name")[i].c_str(), h.numbers("estimate")[i],
                  h.numbers("standard_error")[i], h.text("state")[i].c_str());
    }
  }
  CHECK(f.certificate().state == lm::certificate_state::boundary);
  REQUIRE(f.certificate().boundary.size() == 1);
  CHECK(f.certificate().boundary[0].direction == -1);
  CHECK(f.certificate().boundary[0].value < 0.05);
  CHECK(f.certificate().boundary[0].name.starts_with("unique_sd"));
  const lm::result_table& h = f.hyper_table();
  int boundary_rows = 0;
  for (std::size_t i = 0; i < h.row_count(); ++i) {
    if (h.text("state")[i] == "boundary") {
      ++boundary_rows;
      CHECK(std::isnan(h.numbers("standard_error")[i]));
    } else {
      CHECK(std::isfinite(h.numbers("standard_error")[i]));
    }
  }
  CHECK(boundary_rows == 1);
}
