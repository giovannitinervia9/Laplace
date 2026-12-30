// A search over the criterion that stalls beside a point where the curvature of the coefficients is almost singular
// names the affected level and proposes the expected information when the model has one.
#include "fit_common.hpp"

#include <cmath>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

const numbers vanishing_y = {
    37.79, 44.26, 54.23, 61.74, 71.04, 92.83, 107.4, 131.1, 153.2, 191.4, 214.4, 280.1, 42.5,  46.62, 55.41, 61.03,
    70.17, 83.08, 91.67, 100.5, 110.6, 146.2, 156.1, 196.3, 38.04, 43.65, 54.17, 61.27, 77.55, 89.86, 105.4, 117.8,
    145.8, 161.4, 173.3, 199.2, 48.08, 57.79, 64.24, 77.03, 90.77, 99.86, 120.3, 137.2, 159.5, 179.9, 201.2, 233.2,
    43.96, 49.02, 51.14, 57.19, 63.57, 80.4,  85.72, 95.9,  104.2, 120.5, 122.6, 138,   37.27, 36.43, 41.47, 45.95,
    49.43, 51.62, 54.13, 63.04, 60.86, 60.75, 73.32, 73.72, 40.81, 50.73, 61.3,  78.55, 87.43, 111.4, 144.8, 174.6,
    236,   305.7, 377.9, 479.7, 43.24, 51.37, 58.66, 67.79, 81.64, 94.11, 112.7, 135.9, 161.4, 196.6, 234.9, 286.6};

lm::data_table vanishing_sample(bool logs_with_event = false) {
  numbers t;
  std::vector<int> g;
  t.reserve(vanishing_y.size());
  g.reserve(vanishing_y.size());
  for (int i = 0; i < static_cast<int>(vanishing_y.size()); ++i) {
    t.push_back(2.0 * (i % 12) / 11.0);
    g.push_back(i / 12);
  }
  lm::data_table table;
  numbers y = vanishing_y;
  if (logs_with_event)
    for (double& v : y) v = std::log(v);
  table.add_column("y", std::move(y));
  table.add_column("t", std::move(t));
  table.add_factor("g", std::move(g), labels{"a", "b", "c", "d", "e", "f", "g", "h"});
  if (logs_with_event) table.add_column("event", numbers(vanishing_y.size(), 1.0));
  return table;
}

// a constant and a slope for each group in the equations of the mean and of `scale`
lm::model_description vanishing_model(const lm::response_description& response, const std::string& law, const std::string& scale) {
  lm::model_description m;
  m.response(response, lm::named_distrib(law));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("t").role(lm::on_criterion) +
                      lm::random_term("g", {"1", "t"});
  m.parameter(scale) = lm::intercept_term().role(lm::on_criterion) + lm::random_term("g", {"1", "t"});
  return m;
}

bool says_singular(const lm::fitted_model& f) {
  return f.certificate().reason.find("is almost singular") != std::string::npos;
}

lm::data_table smooth_sample(int seed) {
  et::rng r(seed);
  numbers y, z;
  for (int i = 0; i < 150; ++i) {
    const double a = r.unif();
    z.push_back(a);
    y.push_back(std::sin(6.0 * a) + r.norm());
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  t.add_column("z", std::move(z));
  return t;
}

lm::data_table random_constant_sample(int seed, double sd_b, double sd_e) {
  et::rng r(seed);
  numbers y;
  std::vector<int> id;
  labels names;
  for (int g = 0; g < 20; ++g) {
    names.push_back(std::to_string(g + 1));
    const double b = sd_b * r.norm();
    for (int i = 0; i < 10; ++i) {
      id.push_back(g);
      y.push_back(1.0 + b + sd_e * r.norm());
    }
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  t.add_factor("id", std::move(id), std::move(names));
  return t;
}

lm::model_description random_constant_model() {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::random_term("id");
  return m;
}

// Stopping a regular search one or two steps early must not trigger the singular-curvature sentence.
void stopped_before_the_end(const lm::model_description& m, const lm::data_table& d, bool may_end_at_boundary = false) {
  const auto f = lm::fit(m, d);
  REQUIRE(f.certificate().criterion_search);
  const int steps = static_cast<int>(f.certificate().criterion_search->iterations);
  CHECK(!says_singular(f));
  REQUIRE(steps > 1);
  for (const int delta : {1, 2}) {
    const int budget = steps - delta;
    if (budget < 1) continue;
    CAPTURE(budget);
    lm::fit_options o;
    o.iteration_budget = budget;
    const auto g = lm::fit(m, d, o);
    if (!may_end_at_boundary) CHECK(g.certificate().reason_code == "criterion_search_not_converged");
    CHECK(!says_singular(g));
  }
}

}  // namespace

TEST_CASE("fit: a stall beside a point without a mode names the level and proposes the expected information") {
  const auto f = lm::fit(vanishing_model("y", "gamma1", "phi"), vanishing_sample());
  const auto& c = f.certificate();
  MESSAGE(c.reason);
  CHECK(c.reason_code == "criterion_search_not_converged");
  CHECK(says_singular(f));
  CHECK(c.reason.find("of the level `") != std::string::npos);
  CHECK(c.reason.find("` of `g`") != std::string::npos);
  CHECK(c.reason.find("determinant_information = expected") != std::string::npos);
}

TEST_CASE("fit: a censored response has no expected information and gets the sentence without the proposal") {
  const auto f = lm::fit(vanishing_model(lm::right_censored_response("y", "event"), "gaussian1", "sigma"), vanishing_sample(true));
  const auto& c = f.certificate();
  MESSAGE(c.reason);
  CHECK(c.reason_code == "criterion_search_not_converged");
  CHECK(says_singular(f));
  CHECK(c.reason.find("of the level `") != std::string::npos);
  CHECK(c.reason.find("` of `g`") != std::string::npos);
  CHECK(c.reason.find("determinant_information = expected") == std::string::npos);
  CHECK(c.reason.find("is not available for this model") != std::string::npos);
  CHECK(c.reason.find("A model with fewer effects for `g`") != std::string::npos);
}

TEST_CASE("fit: a search stopped just before a regular minimum does not say it") {
  SUBCASE("a smooth") {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::smooth_term("z");
    stopped_before_the_end(m, smooth_sample(1));
  }
  SUBCASE("a random constant with a variance near zero") {
    stopped_before_the_end(random_constant_model(), random_constant_sample(2, 0.02, 1.0), true);
  }
  SUBCASE("a random constant with a very large variance") {
    stopped_before_the_end(random_constant_model(), random_constant_sample(3, 1000.0, 0.1));
  }
}
