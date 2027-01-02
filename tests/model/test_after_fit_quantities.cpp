// The mean, the variance, the quantiles and the probabilities of the response, on the rows of a fit and on new ones, against
// the formulas of each law in its parameters.
#include "after_fit_common.hpp"

#include <laplace/math/normal.hpp>

using namespace after_fit_test;

namespace {

constexpr double bound = 1e-13;
using laplace::math::Phi;
using laplace::math::Phi_inv;

double density(double z) { return std::exp(-0.5 * z * z) / std::sqrt(2.0 * std::acos(-1.0)); }

// not `all`, a name that CUDA defines
const std::vector<lm::predicted_quantity> all_quantities{lm::predicted_mean(), lm::predicted_variance(),
                                                         lm::predicted_quantile(0.9), lm::predicted_probability_at_most(3.0)};

struct line_data {
  numbers x, y;
  lm::data_table table, more;
  // y from `draw(i, x)`
  template <class Draw>
  explicit line_data(Draw draw, int n = 60) {
    for (int i = 0; i < n; ++i) x.push_back(static_cast<double>(i % 12) / 12.0), y.push_back(draw(i, x.back()));
    table.add_column("y", y), table.add_column("x", x);
    more.add_column("x", numbers{-0.5, 0.25, 2.0});
  }
};

lm::model_description line_model(lm::distrib_description law) {
  lm::model_description m;
  m.response("y", std::move(law));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  return m;
}

// on the rows of the fit and on new ones: the parameters and the quantities asked, together
template <class Check>
void on_both(const lm::fitted_model& f, const lm::data_table& more, const Check& check) {
  std::vector<lm::predicted_quantity> q{lm::predicted_parameters()};
  q.insert(q.end(), all_quantities.begin(), all_quantities.end());
  check(f.fitted_value_table(q));
  check(f.predict(more, {.quantities = q}));
}

code refusal(const lm::fitted_model& f, const lm::predicted_quantity& q) {
  try {
    f.fitted_value_table({q});
  } catch (const lm::model_error& e) {
    return e.code();
  }
  return code::internal_error;
}

}  // namespace

TEST_CASE("quantities: a Gaussian response, with a row that the fit left out") {
  et::rng r(3);
  line_data d([&](int, double x) { return 2.0 + x + 0.7 * r.norm(); });
  numbers y = d.y;
  y[4] = std::nan("");
  lm::data_table t;
  t.add_column("y", y), t.add_column("x", d.x);
  const lm::fitted_model f = lm::fit(line_model(lm::named_distrib("gaussian1")), t, {.missing = lm::missing_rule::drop_rows});
  on_both(f, d.more, [](const lm::result_table& p) {
    std::size_t missing = 0;
    for (std::size_t i = 0; i < p.row_count(); ++i) {
      const double mu = p.numbers("mu")[i], sigma = p.numbers("sigma")[i];
      if (std::isnan(mu)) {
        CHECK((i == 4 && std::isnan(p.numbers("mean")[i]) && std::isnan(p.numbers("quantile(0.9)")[i])));
        ++missing;
        continue;
      }
      check_close("mean", p.numbers("mean")[i], mu, bound);
      check_close("variance", p.numbers("variance")[i], sigma * sigma, bound);
      check_close("quantile", p.numbers("quantile(0.9)")[i], mu + sigma * Phi_inv(0.9), bound);
      check_close("probability", p.numbers("probability(<=3)")[i], Phi((3.0 - mu) / sigma), bound);
    }
    CHECK(missing == (p.row_count() == 60 ? 1 : 0));
  });
}

TEST_CASE("quantities: the constant bounds of a law are in them, and the limits of a row are not") {
  et::rng r(5);
  numbers entry;
  line_data d([&](int, double x) {
    entry.push_back(0.5 * r.unif());
    double y;
    do y = 1.0 + x + r.norm();
    while (!(y > entry.back()));
    return y;
  });
  d.table.add_column("entry", entry);
  for (const bool limits : {false, true}) {
    lm::model_description m = line_model(lm::named_distrib("gaussian1").truncated({.above = 0.0}));
    if (limits)
      m.response(lm::column_response("y").entry("entry"), lm::named_distrib("gaussian1").truncated({.above = 0.0}));
    const lm::fitted_model f = lm::fit(m, d.table);
    on_both(f, d.more, [](const lm::result_table& p) {
      for (std::size_t i = 0; i < p.row_count(); ++i) {
        const double mu = p.numbers("mu")[i], sigma = p.numbers("sigma")[i], a = -mu / sigma, above = Phi(-a);
        const double ratio = density(a) / above;
        check_close("mean", p.numbers("mean")[i], mu + sigma * ratio, 1e-9);
        check_close("variance", p.numbers("variance")[i], sigma * sigma * (1.0 + a * ratio - ratio * ratio), 1e-8);
        check_close("quantile", p.numbers("quantile(0.9)")[i], mu - sigma * Phi_inv(0.1 * above), 1e-12);
        check_close("probability", p.numbers("probability(<=3)")[i], 1.0 - Phi(-(3.0 - mu) / sigma) / above, 1e-12);
      }
    });
  }
}

TEST_CASE("quantities: counts with zeros in excess, and counts of trials that new rows bring") {
  et::rng r(7);
  line_data d([&](int i, double x) { return i % 4 == 0 ? 0.0 : std::floor(3.0 + 2.0 * x + 2.5 * r.unif()); });
  const lm::fitted_model f = lm::fit(line_model(lm::named_distrib("poisson").inflated_at(0)), d.table);
  on_both(f, d.more, [](const lm::result_table& p) {
    for (std::size_t i = 0; i < p.row_count(); ++i) {
      const double mu = p.numbers("mu")[i], zero = p.numbers("mass_at_0")[i];
      check_close("mean", p.numbers("mean")[i], (1.0 - zero) * mu, 1e-12);
      check_close("variance", p.numbers("variance")[i], (1.0 - zero) * mu * (1.0 + zero * mu), 1e-12);
      const double to_3 = zero + (1.0 - zero) * std::exp(-mu) * (1.0 + mu + mu * mu / 2.0 + mu * mu * mu / 6.0);
      check_close("probability", p.numbers("probability(<=3)")[i], to_3, 1e-12);
      // the smallest count whose probability reaches 0.9
      double k = -1.0, sum = zero, term = (1.0 - zero) * std::exp(-mu);
      do ++k, sum += term, term *= mu / (k + 1.0);
      while (sum < 0.9);
      CHECK(p.numbers("quantile(0.9)")[i] == k);
    }
  });

  line_data b([&](int i, double x) { return std::floor((1.0 + i % 5) * (0.3 + 0.4 * x) + 0.9 * r.unif()); });
  numbers size;
  for (int i = 0; i < 60; ++i) size.push_back(1.0 + i % 5);
  b.table.add_column("n", size), b.more.add_column("n", numbers{4.0, 10.0, 1.0});
  lm::model_description m = line_model(lm::named_distrib("binomial"));
  m.response(lm::column_response("y").field("size", "n"), lm::named_distrib("binomial"));
  const lm::fitted_model g = lm::fit(m, b.table);
  on_both(g, b.more, [&](const lm::result_table& p) {
    const numbers n = p.row_count() == 3 ? numbers{4.0, 10.0, 1.0} : size;
    for (std::size_t i = 0; i < p.row_count(); ++i) {
      const double mu = p.numbers("mu")[i];
      check_close("mean", p.numbers("mean")[i], n[i] * mu, 1e-12);
      check_close("variance", p.numbers("variance")[i], n[i] * mu * (1.0 - mu), 1e-12);
    }
  });
}

TEST_CASE("quantities: the mean of a law with components is that of the mixture") {
  et::rng r(11);
  line_data d([&](int i, double) { return i % 3 == 0 ? std::floor(12.0 + 5.0 * r.unif()) : std::floor(4.0 * r.unif()); }, 90);
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson").mixture(2));
  m.parameter("mu").per_component() = lm::intercept_term();
  const lm::fitted_model f = lm::fit(m, d.table, {.starts = {{"mu[1]", "intercept", "intercept", 0.7}, {"mu[2]", "intercept", "intercept", 2.6}}});
  const lm::result_table p =
      f.fitted_value_table({lm::predicted_parameters(), lm::predicted_mean(), lm::predicted_variance()});
  const auto weight = p.columns();
  std::string first;  // the column with the share of the first component
  for (const auto& c : weight)
    if (c.name.starts_with("component_weight")) {
      first = c.name;
      break;
    }
  REQUIRE(!first.empty());
  const double w = p.numbers(first)[0], a = p.numbers("mu[1]")[0], b = p.numbers("mu[2]")[0];
  const double mean = w * a + (1.0 - w) * b;
  check_close("mean", p.numbers("mean")[0], mean, 1e-12);
  check_close("variance", p.numbers("variance")[0], w * (a + a * a) + (1.0 - w) * (b + b * b) - mean * mean, 1e-11);
}

TEST_CASE("quantities: a vector response has a mean and a variance for each column") {
  et::rng r(13);
  numbers y1, y2;
  for (int i = 0; i < 50; ++i) y1.push_back(1.0 + r.norm()), y2.push_back(-2.0 + 0.5 * y1.back() + 0.4 * r.norm());
  lm::data_table t;
  t.add_column("y1", y1), t.add_column("y2", y2);
  lm::model_description m;
  m.response(lm::column_response({"y1", "y2"}), lm::mvgaussian_distrib());
  const lm::fitted_model f = lm::fit(m, t);
  const lm::result_table p = f.fitted_value_table({lm::predicted_parameters(), lm::predicted_mean(), lm::predicted_variance()});
  for (const std::string& name : {std::string("y1"), std::string("y2")}) {
    check_close("mean", p.numbers("mean(" + name + ")")[7], p.numbers(name + ".mu")[7], bound);
    const double sigma = p.numbers("sd[" + name + "]")[7];
    check_close("variance", p.numbers("variance(" + name + ")")[7], sigma * sigma, bound);
  }
  CHECK(refusal(f, lm::predicted_quantile(0.5)) == code::not_applicable);
  CHECK(refusal(f, lm::predicted_probability_at_most(0.0)) == code::not_applicable);
}

TEST_CASE("quantities: averaged over the law of the effects, and without a standard error") {
  et::rng r(19);
  numbers y;
  std::vector<int> g;
  labels names;
  for (int k = 0; k < 20; ++k) {
    names.push_back("g" + std::to_string(k));
    const double effect = 0.6 * r.norm();
    for (int i = 0; i < 6; ++i) g.push_back(k), y.push_back(std::floor(std::exp(1.0 + effect) + 2.0 * r.unif()));
  }
  lm::data_table t;
  t.add_column("y", y), t.add_factor("g", g, names);
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") = lm::intercept_term() + lm::random_term("g");
  const lm::fitted_model f = lm::fit(m, t);
  const double a = coefficient(f, "mu", "intercept"), sd = f.hyper_table().numbers("estimate").at(0);
  REQUIRE(sd > 0.1);
  lm::prediction_request q{.quantities = {lm::predicted_mean(), lm::predicted_probability_at_most(1.0)},
                           .effects = lm::effect_reading::averaged_over_law};
  const lm::result_table p = f.predict(t, q);
  check_close("mean", p.numbers("mean")[0], std::exp(a + 0.5 * sd * sd), 1e-12);
  double at_most = 0.0;  // the trapezoidal rule, fine enough for rounding
  for (int k = -4000; k <= 4000; ++k) {
    const double z = k / 400.0, mu = std::exp(a + sd * z);
    at_most += density(z) / 400.0 * std::exp(-mu) * (1.0 + mu);
  }
  check_close("probability", p.numbers("probability(<=1)")[0], at_most, 1e-11);
  for (const lm::predicted_quantity& one : {lm::predicted_variance(), lm::predicted_quantile(0.5)}) {
    q.quantities = {one};
    CHECK(fit_test::error_of([&] { f.predict(t, q); }).code() == code::not_applicable);
  }

  const lm::result_table e =
      f.predict(t, {.quantities = {lm::predicted_parameters(), lm::predicted_mean()}, .standard_errors = true});
  CHECK(e.numbers("mean")[3] == e.numbers("mu")[3]);
  CHECK(e.numbers("mu.standard_error")[3] > 0.0);
  check_close("mean standard error", e.numbers("mean.standard_error")[3], e.numbers("mu.standard_error")[3], 1e-13);
  CHECK(e.text("no_error_because")[3].empty());
}

TEST_CASE("quantities: what is refused, and new data without rows") {
  et::rng r(17);
  line_data d([&](int, double x) { return std::exp(0.4 + 0.3 * x + 0.2 * r.norm()); });
  const lm::fitted_model f = lm::fit(line_model(lm::named_distrib("gamma1")), d.table);
  for (const double p : {-0.1, 1.1, std::nan("")}) CHECK(refusal(f, lm::predicted_quantile(p)) == code::invalid_number);
  CHECK(refusal(f, lm::predicted_probability_at_most(std::nan(""))) == code::invalid_number);
  const lm::result_table ends = f.fitted_value_table({lm::predicted_quantile(0.0), lm::predicted_quantile(1.0)});
  CHECK(ends.numbers("quantile(0)")[0] == 0.0);
  CHECK(ends.numbers("quantile(1)")[0] == std::numeric_limits<double>::infinity());

  lm::data_table none;
  none.add_column("x", numbers{std::nan("")});
  const lm::result_table p = f.predict(none, {.quantities = all_quantities, .missing = lm::missing_rule::drop_rows});
  REQUIRE(p.row_count() == 1);
  for (const auto& c : p.columns()) CHECK(std::isnan(p.numbers(c.name)[0]));

  lm::model_description m = line_model(lm::named_distrib("gaussian1"));
  m.response(lm::box_cox_response("y"), lm::named_distrib("gaussian1"));
  const lm::fitted_model g = lm::fit(m, d.table);
  for (const lm::predicted_quantity& q : all_quantities)
    if (q.kind != lm::predicted_quantity_kind::quantile) CHECK(refusal(g, q) == code::not_applicable);
}
