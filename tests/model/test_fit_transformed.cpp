// fit() with the law of a transformed variable, against the law itself on the values taken back by the inverse of the map.
// One compiled unit, gaussian1-transformed, serves every map.
#include "fit_common.hpp"

#include <cmath>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};

// z = 0.4 + 0.5 x + an effect of 8 groups + noise, with y = g(z)
struct mapped_data {
  numbers z, y, x;
  double log_slope = 0.0;  // the sum of log |g'(z)|
  lm::data_table table;

  template <class G, class S>
  mapped_data(const G& g, const S& log_slope_of) {
    constexpr int n = 80, groups = 8;
    et::rng r(47);
    numbers effect;
    std::vector<int> group;
    labels names;
    for (int k = 0; k < groups; ++k) effect.push_back(0.6 * r.norm()), names.push_back("g" + std::to_string(k));
    for (int i = 0; i < n; ++i) {
      x.push_back(2.0 * r.unif() - 1.0), group.push_back(i % groups);
      z.push_back(0.4 + 0.5 * x.back() + effect[static_cast<std::size_t>(i % groups)] + 0.5 * r.norm());
      y.push_back(g(z.back())), log_slope += log_slope_of(z.back());
    }
    table.add_column("z", z);
    table.add_column("y", y);
    table.add_column("x", x);
    table.add_factor("group", std::move(group), std::move(names));
  }
};

lm::fitted_model fit_of(const mapped_data& d, const std::string& response, const lm::distrib_description& law) {
  lm::model_description m;
  m.response(response, law);
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("group");
  lm::fitted_model f = lm::fit(m, d.table, tight);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  return f;
}

// The fit of g(X) to y is that of X to z = g^-1(y); the density has the factor 1 / |g'(z)| more.
template <class G, class S>
void check_map(const lm::map_description& map, const G& g, const S& log_slope_of) {
  CAPTURE(map.name);
  const mapped_data d(g, log_slope_of);
  const lm::distrib_description law = lm::named_distrib("gaussian1");
  const lm::fitted_model a = fit_of(d, "y", lm::distrib_description(law).transformed(map)), b = fit_of(d, "z", law);
  check_close(map.name + ", criterion", a.criterion().value, b.criterion().value + d.log_slope, 1e-12);
  check_close(map.name + ", sigma", constant(a, "sigma"), constant(b, "sigma"), 1e-10);
  check_close(map.name + ", sd", a.hyper_table().numbers("estimate")[0], b.hyper_table().numbers("estimate")[0], 1e-10);
  for (const char* column : {"estimate", "standard_error"}) {
    const numbers &p = a.coefficient_table().numbers(column), &q = b.coefficient_table().numbers(column);
    REQUIRE(p.size() == q.size());
    for (std::size_t j = 0; j < p.size(); ++j) check_close(map.name + ", " + column, p[j], q[j], 1e-10);
  }
}

}  // namespace

TEST_CASE("fit: a transformed law is the law on the values taken back by the map, whatever the map") {
  check_map(lm::exp_map(), [](double z) { return std::exp(z); }, [](double z) { return z; });
  check_map(lm::asinh_map(), [](double z) { return std::asinh(z); }, [](double z) { return -0.5 * std::log1p(z * z); });
  check_map(lm::affine_map(1.0, -2.0), [](double z) { return (z - 1.0) / -2.0; }, [](double) { return -std::log(2.0); });
  check_map(
      lm::yeo_johnson_map(0.5),
      [](double z) { return z >= 0.0 ? (std::sqrt(1.0 + z) - 1.0) / 0.5 : -(std::pow(1.0 - z, 1.5) - 1.0) / 1.5; },
      [](double z) { return z >= 0.0 ? -0.5 * std::log1p(z) : 0.5 * std::log1p(-z); });
}
