// fit() on laws with components, when a component closes: no units, a move that never happens, one value of the response.
#include "fit_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

double poisson(et::rng& r, double mean) {
  double k = 0.0, p = r.unif();
  for (const double limit = std::exp(-mean); p > limit; p *= r.unif()) k += 1.0;
  return k;
}

lm::start_value start(const std::string& equation, double value) { return {equation, "intercept", "intercept", value}; }

bool closed_named(const lm::fitted_model& f, const std::string& owner, const std::string& name) {
  return std::ranges::any_of(f.certificate().boundary, [&](const lm::boundary_coordinate& b) {
    return b.owner == owner && b.name == name;
  });
}

}  // namespace

TEST_CASE("fit: a Gaussian component that closes on one value of the response") {
  lm::plain_term in = lm::intercept_term();
  in.role(lm::integrated);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1").mixture(2));
  m.parameter("mu").per_component() = lm::intercept_term();
  m.parameter("sigma").per_component() = in;
  m.component_weight(1) = in;

  for (const double u : {1.0, 1e6, 1e-6}) {
    for (const int same : {1, 4}) {
      et::rng r(5);
      numbers y(100);
      for (int i = 0; i < 100; ++i) y[static_cast<std::size_t>(i)] = u * ((i % 5 == 0 ? 3.0 : 0.0) + r.norm());
      for (int i = 1; i < same; ++i) y[static_cast<std::size_t>(i)] = y[0];
      const double y0 = y[0];
      lm::data_table t;
      t.add_column("y", std::move(y));

      const lm::fitted_model f =
          lm::fit(m, t,
                  {.starts = {start("mu[1]", y0), start("mu[2]", u), start("sigma[1]", std::log(0.01 * u)),
                              start("sigma[2]", std::log(1.5 * u)), start("component_weight[1]", -3.0)}});
      CAPTURE(u);
      CAPTURE(same);
      CAPTURE(f.certificate().reason);
      CHECK(f.certificate().state != lm::certificate_state::converged);
      CHECK(closed_named(f, "component 1", "spread"));
      CHECK_FALSE(closed_named(f, "component 2", "spread"));
      CHECK(f.certificate().reason.find("component 1") != std::string::npos);
    }
  }
}

TEST_CASE("fit: a finite maximum with a small component is not a closed one") {
  lm::plain_term in = lm::intercept_term();
  in.role(lm::integrated);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1").mixture(2));
  m.parameter("mu").per_component() = lm::intercept_term();
  m.parameter("sigma").per_component() = in;
  m.component_weight(1) = in;

  // in the second unit from the maximum of the first: the path of a search depends on the unit, a maximum does not
  std::vector<double> at{NAN, 1.0, std::log(0.1), std::log(1.5), -3.0};
  for (const double u : {1.0, 1e6}) {
    et::rng r(5);
    numbers y(100);
    for (int i = 0; i < 100; ++i) y[static_cast<std::size_t>(i)] = u * ((i % 5 == 0 ? 3.0 : 0.0) + r.norm());
    if (std::isnan(at[0])) at[0] = y[0];
    lm::data_table t;
    t.add_column("y", std::move(y));

    const lm::fitted_model f = lm::fit(
        m, t,
        {.starts = {start("mu[1]", u * at[0]), start("mu[2]", u * at[1]), start("sigma[1]", std::log(u) + at[2]),
                    start("sigma[2]", std::log(u) + at[3]), start("component_weight[1]", at[4])}});
    CAPTURE(u);
    CAPTURE(f.certificate().reason);
    CHECK(f.certificate().state == lm::certificate_state::converged);
    CHECK(f.certificate().boundary.empty());
    std::size_t i = 0;
    for (const char* e : {"mu[1]", "mu[2]", "sigma[1]", "sigma[2]", "component_weight[1]"})
      at[i++] = coefficient(f, e, "intercept");
  }
}

TEST_CASE("fit: a component without units and a move that never happens") {
  lm::plain_term in = lm::intercept_term();
  in.role(lm::integrated);
  lm::model_description m;
  m.response("count", lm::named_distrib("poisson").hidden_states(2, {.order = "time"}));
  m.parameter("mu").per_component() = lm::intercept_term();
  m.transition(1, 2) = in;
  m.transition(2, 1) = in;

  for (const int n : {200, 2000}) {
    et::rng r(61);
    numbers y, time;
    y.reserve(static_cast<std::size_t>(n));
    time.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) y.push_back(poisson(r, i < n / 2 ? 1.0 : 9.0)), time.push_back(i);
    lm::data_table t;
    t.add_column("count", std::move(y));
    t.add_column("time", std::move(time));

    const lm::fitted_model f = lm::fit(m, t);
    CAPTURE(n);
    CAPTURE(f.certificate().reason);
    CHECK(f.certificate().state == lm::certificate_state::boundary);
    CHECK(closed_named(f, "transition[2, 1]", "probability"));
    CHECK_FALSE(closed_named(f, "transition[1, 2]", "probability"));
    const auto it = std::ranges::find_if(f.certificate().boundary, [](const lm::boundary_coordinate& b) {
      return b.owner == "transition[2, 1]" && b.name == "probability";
    });
    REQUIRE(it != f.certificate().boundary.end());
    CHECK(it->value * static_cast<double>(n) < 0.05);

    // the closed move has no error, and the covariance of the others holds it, as the table does
    const auto& error = f.coefficient_table().numbers("standard_error");
    const numbers degrees = f.degrees_of_freedom_table().numbers("degrees_of_freedom");
    const lm::named_covariance v = f.covariance(lm::covariance_kind::conditional);
    REQUIRE(error.size() == 4);
    REQUIRE(v.values.size() == 16);
    int missing = 0;
    for (std::size_t j = 0; j < 4; ++j) {
      CHECK(std::isnan(error[j]) == std::isnan(v.values[5 * j]));
      if (std::isnan(error[j])) ++missing;
      else check_close("standard error", std::sqrt(v.values[5 * j]), error[j], 1e-10);
    }
    CHECK(missing == 1);
    CHECK(degrees.back() == doctest::Approx(3.0));  // of the total
  }
}
