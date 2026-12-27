// The automatic starts of a law with components when the law without them has no compiled form, and the same starts against
// those of the law without components fitted to constants, which gamma1 has.
#include "../../src/model/fit_setup.hpp"
#include "fit_common.hpp"

#include <laplace/distrib/gamma1.hpp>
#include <laplace/model/make_catalogue_entry.hpp>
#include <laplace/model/plain_lowering.hpp>
#include <laplace/model/register_law.hpp>
#include <laplace/model/validate.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

using namespace fit_test;

namespace {

namespace ld = laplace::distrib;

// a law of the catalogue that is compiled with two components and in no other form
const std::string& law_with_components_only() {
  static const std::string name = [] {
    lm::distrib_catalogue().add(lm::make_catalogue_entry<ld::gamma1_distrib>("waiting_time", {{"mu", "mean"}, {"phi", "dispersion"}}));
    lm::enter_law_form<ld::finite_mixture_distrib<ld::gamma1_distrib, 2>, le::distrib_list>("waiting_time");
    return std::string("waiting_time");
  }();
  return name;
}

// means of four exponential variables: a gamma law with dispersion 1/4 and mean 1 or 8
numbers waiting_times(int n) {
  et::rng r(57);
  numbers y;
  for (int i = 0; i < n; ++i) {
    const double mean = r.unif() < 0.4 ? 1.0 : 8.0;
    double sum = 0.0;
    for (int j = 0; j < 4; ++j) sum -= std::log(r.unif());
    y.push_back(mean * sum / 4.0);
  }
  return y;
}

lm::model_description two_laws() {
  lm::model_description m;
  m.response("y", lm::named_distrib(law_with_components_only()).mixture(2));
  m.parameter("mu").per_component() = lm::intercept_term();
  m.parameter("phi").per_component() = lm::intercept_term();
  return m;
}

}  // namespace

TEST_CASE("fit: a law compiled with components alone starts from the data") {
  lm::data_table t;
  t.add_column("y", waiting_times(300));
  const lm::model_description m = two_laws();
  CHECK(error_of([] { lm::find_compiled_form(lm::named_distrib(law_with_components_only())); }).code() == code::not_compiled);
  const lm::fitted_model f = lm::fit(m, t);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(std::fabs(constant(f, "mu[1]") - 1.0) < 0.2);
  CHECK(std::fabs(constant(f, "mu[2]") - 8.0) < 1.0);
}

TEST_CASE("fit: the start of a component is that of the law without components on its share of the rows") {
  const numbers y = waiting_times(300);
  lm::data_table t;
  t.add_column("y", y);
  const lm::model_description m = two_laws();
  const lm::lowered_model low = lm::lower_plain_model(m, t, lm::validate(m, t, lm::missing_rule::refuse));
  const std::vector<numbers> starts =
      lm::detail_fit::component_start_values(t, low, lm::find_compiled_form(low.law).form, {.restarts = 1});
  REQUIRE(starts.size() == 1);

  std::vector<std::int64_t> order(y.size());
  std::iota(order.begin(), order.end(), 0);
  std::ranges::stable_sort(order, {}, [&](std::int64_t i) { return y[static_cast<std::size_t>(i)]; });
  lm::model_description plain;
  plain.response("y", lm::named_distrib("gamma1"));
  for (int k = 1; k <= 2; ++k) {
    std::vector<std::int64_t> rows(order.begin() + 150 * (k - 1), order.begin() + 150 * k);
    std::ranges::sort(rows);
    lm::lowered_model part = lm::lower_plain_model(plain, t, rows);
    const numbers x = le::row_model_start_value<le::law_table>(with_compiled_law(part.spec, part.law));
    REQUIRE(part.coordinates.size() == 2);
    for (std::size_t j = 0; j < 2; ++j) {
      const std::string equation = part.coordinates[j].equation + "[" + std::to_string(k) + "]";
      const auto at = std::ranges::find(low.coordinates, equation, &lm::lowered_coordinate::equation);
      REQUIRE(at != low.coordinates.end());
      check_close("start of " + equation, starts[0][static_cast<std::size_t>(at - low.coordinates.begin())], x[j], 1e-14);
    }
  }
}
