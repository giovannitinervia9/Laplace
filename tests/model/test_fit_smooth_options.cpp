// fit() with difference penalties, common_to_levels and common_to_margins: against the engine run by hand.
#include "fit_common.hpp"

#include <laplace/model/plain_lowering.hpp>
#include <laplace/model/validate.hpp>

#include <cmath>
#include <cstddef>
#include <vector>

using namespace fit_test;

namespace {

// D'D of order 2 for K coefficients, without its last row and column (column-major)
numbers difference2_without_last(int K) {
  const auto n = static_cast<std::size_t>(K);
  const int rows = K - 2;
  numbers D(static_cast<std::size_t>(rows) * n, 0.0);
  for (int r = 0; r < rows; ++r) {
    D[static_cast<std::size_t>(r) * n + static_cast<std::size_t>(r)] = 1.0;
    D[static_cast<std::size_t>(r) * n + static_cast<std::size_t>(r + 1)] = -2.0;
    D[static_cast<std::size_t>(r) * n + static_cast<std::size_t>(r + 2)] = 1.0;
  }
  const std::size_t q = n - 1;
  numbers S(q * q, 0.0);
  for (std::size_t j = 0; j < q; ++j)
    for (std::size_t i = 0; i < q; ++i)
      for (int r = 0; r < rows; ++r)
        S[i + j * q] += D[static_cast<std::size_t>(r) * n + i] * D[static_cast<std::size_t>(r) * n + j];
  return S;
}

lm::data_table smooth_options_data() {
  et::rng r(29);
  const int n = 240;
  const double two_pi = 2.0 * std::acos(-1.0);
  numbers y, x, z;
  std::vector<int> g;
  for (int i = 0; i < n; ++i) {
    const double xi = r.unif();
    const double zi = r.unif();
    const int gi = i % 3;
    x.push_back(xi);
    z.push_back(zi);
    g.push_back(gi);
    y.push_back(0.4 * static_cast<double>(gi) + std::sin(two_pi * xi + static_cast<double>(gi)) + 0.3 * r.norm());
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  t.add_column("x", std::move(x));
  t.add_column("z", std::move(z));
  t.add_factor("g", std::move(g), labels{"a", "b", "c"});
  return t;
}

}  // namespace

TEST_CASE("fit: difference penalty with common_to_levels matches hand_fit and shared()") {
  const lm::data_table t = smooth_options_data();
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") =
      lm::intercept_term() + lm::linear_term("g") +
      lm::smooth_term("x", {.dimension = 9, .penalty = lm::difference_penalty(2), .by = "g", .common_to_levels = true});

  const auto low = lm::lower_plain_model(m, t, lm::validate(m, t, lm::missing_rule::refuse));
  REQUIRE(low.smooths.size() == 1);
  const lm::lowered_smooth& s = low.smooths[0];
  REQUIRE(s.curves == 3);
  REQUIRE(s.columns == 8);
  const int sigma_coord = static_cast<int>(low.coordinates.size()) - 1;
  REQUIRE(low.coordinates[static_cast<std::size_t>(sigma_coord)].equation == "sigma");

  const numbers S = difference2_without_last(9);
  const lm::fit_options o{.starts = {{"mu", s.term, "lambda", 1.0}}};
  hand_fit h(low.spec, "gaussian1",
             {et::smooth_prior(s.first, s.columns, S, 0, 0.0),
              et::smooth_prior(s.first + s.columns, s.columns, S, 0, 0.0),
              et::smooth_prior(s.first + 2 * s.columns, s.columns, S, 0, 0.0)},
             {std::log(1.0)}, {sigma_coord}, laplace::bijector::scalar_bijector{});

  const lm::fitted_model f = lm::fit(m, t, o);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  check_close("criterion", f.criterion().value, h.report.optimizer.value, 1e-12);
  check_close("log lambda", f.hyper_table().numbers("free_estimate")[0], h.u(0), 1e-9);
  for (int j = s.first; j < s.first + s.curves * s.columns; ++j)
    check_close("smooth coefficient", f.coefficient_table().numbers("estimate")[static_cast<std::size_t>(j)],
                h.x(static_cast<std::size_t>(j)), 1e-9);
  check_close("sigma constant", f.coefficient_table().numbers("estimate")[static_cast<std::size_t>(sigma_coord)],
              h.x(static_cast<std::size_t>(sigma_coord)), 1e-9);

  // same model without common_to_levels, using shared("all")
  lm::model_description m_shared;
  m_shared.response("y", lm::named_distrib("gaussian1"));
  m_shared.parameter("mu") =
      lm::intercept_term() + lm::linear_term("g") +
      lm::smooth_term("x", {.dimension = 9,
                            .penalty = lm::difference_penalty(2),
                            .by = "g",
                            .hyper = {{"lambda", lm::shared("all")}}});
  const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};
  const lm::fitted_model f_tight = lm::fit(m, t, tight), f_shared = lm::fit(m_shared, t, tight);
  CAPTURE(f_shared.certificate().reason);
  CHECK(f_shared.certificate().state == lm::certificate_state::converged);
  check_close("shared criterion", f_shared.criterion().value, f_tight.criterion().value, 1e-10);
  check_close("shared log lambda", f_shared.hyper_table().numbers("free_estimate")[0],
              f_tight.hyper_table().numbers("free_estimate")[0], 1e-10);
}

TEST_CASE("fit: surface with common_to_margins matches hand_fit") {
  const lm::data_table t = smooth_options_data();
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") =
      lm::intercept_term() +
      lm::tensor_smooth_term({"x", "z"}, {.margins = {{.dimension = 4}, {.dimension = 4}}, .common_to_margins = true});

  const auto low = lm::lower_plain_model(m, t, lm::validate(m, t, lm::missing_rule::refuse));
  REQUIRE(low.smooths.size() == 1);
  const lm::lowered_smooth& s = low.smooths[0];
  REQUIRE(s.penalty.size() == 1);
  REQUIRE(s.columns == 15);
  const int sigma_coord = static_cast<int>(low.coordinates.size()) - 1;
  REQUIRE(low.coordinates[static_cast<std::size_t>(sigma_coord)].equation == "sigma");

  const lm::fit_options o{.starts = {{"mu", s.term, "lambda", 1.0}}};
  hand_fit h(low.spec, "gaussian1", {et::smooth_prior(s.first, s.columns, s.penalty[0], 0, 0.0)}, {std::log(1.0)},
             {sigma_coord}, laplace::bijector::scalar_bijector{});

  const lm::fitted_model f = lm::fit(m, t, o);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  check_close("criterion", f.criterion().value, h.report.optimizer.value, 1e-12);
  check_close("log lambda", f.hyper_table().numbers("free_estimate")[0], h.u(0), 1e-9);
  for (int j = s.first; j < s.first + s.columns; ++j)
    check_close("surface coefficient", f.coefficient_table().numbers("estimate")[static_cast<std::size_t>(j)],
                h.x(static_cast<std::size_t>(j)), 1e-9);
  check_close("sigma constant", f.coefficient_table().numbers("estimate")[static_cast<std::size_t>(sigma_coord)],
              h.x(static_cast<std::size_t>(sigma_coord)), 1e-9);
}
