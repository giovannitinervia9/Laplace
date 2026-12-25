// fit() finds the starts of a named curve and the interval of a smooth of a value: no option is given.
#include "../../src/model/fitted_model_data.hpp"
#include "fit_common.hpp"

#include <laplace/model/start_values.hpp>
#include <laplace/model/validate.hpp>

using namespace fit_test;

namespace {

lm::data_table curve_table(bool wavy) {
  et::rng r(61);
  numbers y, time;
  for (int i = 0; i < 200; ++i) {
    time.push_back(10.0 * r.unif());
    const double mean = 1.0 + 3.0 / (1.0 + std::exp(-(time.back() - 5.0) / 0.8));
    y.push_back(mean + (wavy ? std::exp(-1.5 + std::sin(2.0 * mean)) : 0.2) * r.norm());
  }
  lm::data_table t;
  t.add_column("y", std::move(y));  // the table owns what is moved into it
  t.add_column("time", std::move(time));
  return t;
}

}  // namespace

TEST_CASE("fit: a named curve starts by itself") {
  const lm::data_table t = curve_table(false);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::curve_term("logistic4", "time");
  const lm::fitted_model f = lm::fit(m, t);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);

  // the engine by hand, from the start of its own search
  const auto low = lm::lower_plain_model(m, t, lm::validate(m, t, lm::missing_rule::refuse));
  const lm::row_model_builder build = [](lm::lowered_model& l) { return with_compiled_law(l.spec, l.law); };
  const numbers x = lm::lowered_start_values(low, lm::lower_penalties(m, t, low), build).at(0);
  const hand_fit h(with_compiled_law(low.spec, low.law), {}, {}, f.data().on_criterion, {}, x);
  check_close("criterion", f.criterion().value, h.report.optimizer.value, 1e-12);
  REQUIRE(f.coefficient_table().row_count() == low.coordinates.size());
  for (std::size_t j = 0; j < low.coordinates.size(); ++j)
    check_close("coefficient", f.coefficient_table().numbers("estimate")[j], h.x(j), 1e-9);
  const numbers& mean = f.row_table().numbers("mu");
  double worst = 0.0;
  for (std::size_t i = 0; i < mean.size(); ++i) {
    numbers time(mean.size());
    t.read_column("time", time);
    worst = std::max(worst, std::fabs(mean[i] - 1.0 - 3.0 / (1.0 + std::exp(-(time[i] - 5.0) / 0.8))));
  }
  CHECK(worst < 0.2);
}

TEST_CASE("fit: a smooth of a curve takes its interval from the start") {
  const lm::data_table t = curve_table(true);
  const auto model = [](std::optional<lm::value_range> range) {
    lm::model_description m;
    const auto eta = m.value("eta", lm::curve_term("logistic4", "time"));
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = eta;
    m.parameter("sigma") = lm::intercept_term() + lm::smooth_of_term(eta, {.dimension = 6, .range = range});
    return m;
  };
  const lm::fitted_model f = lm::fit(model({}), t);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  const auto& margin = f.data().lowered.smooths.at(0).margins.at(0);
  CHECK(margin.lower < 1.0);
  CHECK(margin.upper > 4.0);
  const lm::fitted_model given = lm::fit(model(lm::value_range{margin.lower, margin.upper}), t);
  check_close("criterion with the interval given", f.criterion().value, given.criterion().value, 1e-12);
}
