// Two Gaussian equations with one curve in a value, against the two responses in one column with one equation, when
// only the second has a constant.
#include "shared_constant_common.hpp"

using namespace shared_constant_test;

namespace {

constexpr double bound_value = 1e-11;
constexpr double bound_estimate = 1e-6;

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};

}  // namespace

TEST_CASE("fit: two Gaussian equations with one curve, a constant only in the second") {
  const curve_data d(150);
  for (const auto role : {lm::integrated, lm::on_criterion}) {
    const auto two = [&](const char* column) {
      lm::model_description m;
      m.response({"a", "b"}, lm::mvgaussian_distrib(lm::scaled_identity_structure()));
      const auto v = m.value("v", curve(column));
      m.parameter("a.mu") = v;
      m.parameter("b.mu") = lm::intercept_term().role(role) + v;
      return lm::fit(m, d.table, tight);
    };
    lm::model_description one;
    one.response("y", lm::named_distrib("gaussian1"));
    one.parameter("mu") = lm::linear_term("second").role(role) + curve("x");
    const lm::fitted_model f = two("x"), stacked = lm::fit(one, d.stacked, tight), turned = two("m");
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    check_close("two equations, stacked: criterion", f.criterion().value, stacked.criterion().value, bound_value);
    check_close("two equations, mirrored: criterion", f.criterion().value, turned.criterion().value, bound_value);
    check_close("two equations, stacked: log lambda", std::log(lambda_of(f)), std::log(lambda_of(stacked)), bound_estimate);
    check_close("two equations, stacked: constant", coefficient(f, "b.mu", "intercept"), coefficient(stacked, "mu", "second"), bound_estimate);
    for (int j = 1; j <= functions; ++j) {
      const std::string k = "basis[" + std::to_string(j) + "]";
      check_close("two equations, stacked: " + k, coefficient(f, "v", k), coefficient(stacked, "mu", k), bound_estimate);
    }
  }
}
