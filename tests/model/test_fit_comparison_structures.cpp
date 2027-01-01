// likelihood_ratio_test() of Gaussian random effects whose covariance matrix in the smaller model is a special case of
// that in the larger one: degrees of freedom, p-values against formulas written here, what is refused, and the law in
// simulated samples.
#include "fit_common.hpp"

#include <laplace/model/fit_comparison.hpp>

#include <numbers>

using namespace fit_test;

namespace {

struct slopes_data {
  lm::data_table table;
  slopes_data() {
    et::rng r(5);
    numbers y, x, z;
    std::vector<int> g;
    labels names;
    for (int k = 0; k < 40; ++k) {
      names.push_back("g" + std::to_string(k));
      const double n1 = r.norm(), n2 = r.norm(), n3 = r.norm();
      const double a = 0.7 * n1, b = 0.4 * n1 + 0.5 * n2, c = 0.6 * n3;
      for (int i = 0; i < 8; ++i) {
        const double xi = 2.0 * r.unif() - 1.0, zi = 2.0 * r.unif() - 1.0;
        g.push_back(k), x.push_back(xi), z.push_back(zi);
        y.push_back(1.0 + 0.6 * xi + a + b * xi + c * zi + 0.5 * r.norm());
      }
    }
    table.add_column("y", std::move(y));
    table.add_column("x", std::move(x));
    table.add_column("z", std::move(z));
    table.add_factor("g", std::move(g), std::move(names));
  }
};

lm::term_sum one() { return lm::intercept_term(); }

lm::model_description gaussian(lm::term_sum mu) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = std::move(mu);
  return m;
}

lm::fit_options options() {
  lm::fit_options o;
  o.method = lm::fit_method::marginal_laplace, o.inner_tolerance = 1e-12, o.outer_tolerance = 1e-10;
  return o;
}

lm::fitted_model fitted(lm::term_sum effects, const slopes_data& d, lm::coordinate_role role = lm::integrated) {
  const lm::term_sum mu = lm::intercept_term().role(role) + lm::linear_term({"x", "z"}).role(role) + effects;
  const lm::fitted_model f = lm::fit(gaussian(mu), d.table, options());
  REQUIRE(f.certificate().state != lm::certificate_state::not_converged);
  return f;
}

lm::random_term_options diagonal() { return {.structure = lm::diagonal_structure()}; }
lm::random_term_options common() { return {.structure = lm::scaled_identity_structure()}; }
lm::plain_term re(lm::column_list columns, lm::random_term_options o = {}) {
  return lm::random_term("g", std::move(columns), std::move(o));
}

double tail(int k, double v) {
  if (k == 0) return 0.0;
  if (k == 1) return std::erfc(std::sqrt(0.5 * v));
  if (k == 2) return std::exp(-0.5 * v);
  if (k == 3) return std::erfc(std::sqrt(0.5 * v)) + std::sqrt(2.0 * v / std::numbers::pi) * std::exp(-0.5 * v);
  REQUIRE(k == 4);
  return std::exp(-0.5 * v) * (1.0 + 0.5 * v);
}

struct test_row {
  double statistic, coefficients, hyperparameters, p;
  std::string reference, reason, estimation;
};

test_row test_of(const lm::fitted_model& smaller, const lm::fitted_model& larger) {
  const lm::result_table t = lm::likelihood_ratio_test(smaller, larger);
  REQUIRE(t.row_count() == 1);
  return {t.numbers("statistic")[0], t.numbers("added_coefficients")[0], t.numbers("added_hyperparameters")[0],
          t.numbers("p_value")[0], t.text("reference")[0], t.text("no_p_value_because")[0], t.text("estimation")[0]};
}

void refused(const std::string& name, const lm::fitted_model& smaller, const lm::fitted_model& larger,
             const std::string& text) {
  CAPTURE(name);
  const lm::model_error e = error_of([&] { (void)lm::likelihood_ratio_test(smaller, larger); });
  CAPTURE(std::string(e.what()));
  CHECK(e.code() == code::not_applicable);
  CHECK(std::string(e.what()).find(text) != std::string::npos);
}

}  // namespace

TEST_CASE("fit comparison: nested covariance matrices of the effects of a level") {
  const slopes_data d;
  struct row {
    std::string name;
    lm::term_sum smaller, larger;
    int c;
    bool more_variance;
  };
  const std::vector<row> cases = {
      {"{1} in {1,x} free", re({"1"}), re({"1", "x"}), 1, true},
      {"{1} in {1,x} diagonal", re({"1"}), re({"1", "x"}, diagonal()), 0, true},
      {"{1,x} diagonal in {1,x} free", re({"1", "x"}, diagonal()), re({"1", "x"}), 1, false},
      {"{1,x,z} diagonal in {1,x,z} free", re({"1", "x", "z"}, diagonal()), re({"1", "x", "z"}), 3, false},
      {"{1,x} common in {1,x} diagonal", re({"1", "x"}, common()), re({"1", "x"}, diagonal()), 1, false},
      {"{1,x,z} common in {1,x,z} diagonal", re({"1", "x", "z"}, common()), re({"1", "x", "z"}, diagonal()), 2, false},
      {"{1,x} common in {1,x} free", re({"1", "x"}, common()), re({"1", "x"}), 2, false},
      {"{1} + {x} in {1,x} free", re({"1"}) + re({"x"}), re({"1", "x"}), 1, false},
      {"{1,x} diagonal in {1,x,z} free", re({"1", "x"}, diagonal()), re({"1", "x", "z"}), 3, true},
      {"{1} + {x} in {1,x,z} diagonal", re({"1"}) + re({"x"}), re({"1", "x", "z"}, diagonal()), 0, true},
  };
  const std::pair<lm::coordinate_role, std::string> roles[] = {{lm::integrated, "reml"}, {lm::on_criterion, "ml"}};
  for (const auto& [role, est] : roles) {
    for (const row& r : cases) {
      CAPTURE(r.name);
      CAPTURE(est);
      const test_row t = test_of(fitted(r.smaller, d, role), fitted(r.larger, d, role));
      const std::string expected_ref =
          r.more_variance
              ? "0.5 chi-squared(" + std::to_string(r.c) + ") + 0.5 chi-squared(" + std::to_string(r.c + 1) + ")"
              : "chi-squared(" + std::to_string(r.c) + ")";
      const double expected_p =
          r.more_variance ? 0.5 * (tail(r.c, t.statistic) + tail(r.c + 1, t.statistic)) : tail(r.c, t.statistic);
      CHECK(t.reference == expected_ref);
      CHECK(t.reason.empty());
      CHECK(t.statistic > 0.0);
      CHECK(t.hyperparameters == static_cast<double>(r.c + (r.more_variance ? 1 : 0)));
      CHECK(t.estimation == est);
      check_close(r.name + ", " + est + ": p-value", t.p, expected_p, 1e-12);
    }
  }
}

TEST_CASE("fit comparison: two independent effects of a level written as one term or as two") {
  const slopes_data d;
  const lm::fitted_model two = fitted(re({"1"}) + re({"x"}), d);
  const lm::fitted_model diag = fitted(re({"1", "x"}, diagonal()), d);
  const lm::fitted_model free = fitted(re({"1", "x"}), d);
  for (const test_row& same : {test_of(two, diag), test_of(diag, two)}) {
    CHECK(std::isnan(same.p));
    CHECK(same.reference.empty());
    CHECK(same.reason == "the two models estimate the same numbers");
    CHECK(std::fabs(same.statistic) <= 1e-6);
  }
  check_close("two terms in free vs diagonal in free", test_of(two, free).statistic, test_of(diag, free).statistic, 1e-6);
  // the two effects in two terms of a larger model
  const lm::fitted_model more = fitted(re({"1", "z"}) + re({"x"}), d), three = fitted(re({"1", "x", "z"}, diagonal()), d);
  const test_row split = test_of(diag, more), joined = test_of(two, more);
  CHECK(split.hyperparameters == 2.0);
  check_close("p of two terms over that of one", split.p / joined.p, 1.0, 1e-8);
  CHECK(split.reference == joined.reference);
  refused("one effect of three", three, two, "which the larger one does not have");
}

TEST_CASE("fit comparison: effects of a level that are not nested") {
  const slopes_data d;
  const lm::fitted_model one_re = fitted(re({"1"}), d);
  const lm::fitted_model diag = fitted(re({"1", "x"}, diagonal()), d);
  const lm::fitted_model free = fitted(re({"1", "x"}), d);
  const lm::fitted_model comm = fitted(re({"1", "x"}, common()), d);
  refused("free in diagonal", free, diag, "whose effects have no covariances");
  refused("diagonal in common", diag, comm, "whose effects have one variance in common");
  refused("one in common", one_re, comm, "whose effects have one variance in common");
  refused("compound symmetry", diag,
          fitted(re({"1", "x", "z"}, {.structure = lm::scaled_structure(lm::compound_symmetry_correlation())}), d),
          "laws that are not written in the same way");
  refused("held sd", fitted(re({"1"}, {.hyper = {{"sd", lm::hold_value(0.5)}}}), d), free,
          "whose numbers are all estimated");
  refused("student_t1", fitted(re({"1"}, {.law = lm::named_distrib("student_t1")}), d), free,
          "compared only for Gaussian effects");
}

TEST_CASE("fit comparison: effects of two equations joined in a block") {
  et::rng r(8);
  numbers y;
  std::vector<int> g;
  labels names;
  for (int k = 0; k < 60; ++k) {
    names.push_back("g" + std::to_string(k));
    const double n1 = r.norm(), n2 = r.norm();
    const double a = 0.6 * n1, b = 0.3 * n1 + 0.3 * n2;
    for (int i = 0; i < 10; ++i)
      g.push_back(k), y.push_back(1.0 + a + std::exp(-0.5 + b) * r.norm());
  }
  lm::data_table data;
  data.add_column("y", std::move(y)), data.add_factor("g", std::move(g), std::move(names));

  const auto fit_of = [&](const lm::model_description& m) {
    const lm::fitted_model f = lm::fit(m, data, options());
    REQUIRE(f.certificate().state != lm::certificate_state::not_converged);
    return f;
  };
  lm::model_description ms;
  ms.response("y", lm::named_distrib("gaussian1"));
  ms.parameter("mu") = one() + lm::random_term("g");
  ms.parameter("sigma") = one() + lm::random_term("g");
  const lm::fitted_model small = fit_of(ms);

  const auto block_fit = [&](lm::structure_description s) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    auto u = m.effects("u", {.by = "g", .size = 2});
    u.law(lm::mvgaussian_distrib(std::move(s)));
    m.parameter("mu") = one() + u[1];
    m.parameter("sigma") = one() + u[2];
    return fit_of(m);
  };
  const lm::fitted_model unstr = block_fit(lm::unstructured_structure());
  const lm::fitted_model diag = block_fit(lm::diagonal_structure());

  const test_row tu = test_of(small, unstr);
  CHECK(tu.reference == "chi-squared(1)");
  CHECK(tu.reason.empty());
  check_close("joined unstructured: p-value", tu.p, tail(1, tu.statistic), 1e-12);

  const test_row td = test_of(small, diag);
  CHECK(td.reason == "the two models estimate the same numbers");
  CHECK(std::fabs(td.statistic) <= 1e-6);

  const test_row tdu = test_of(diag, unstr);
  CHECK(tdu.reference == "chi-squared(1)");
  CHECK(tdu.reason.empty());
  check_close("diagonal block vs unstructured: p-value", tdu.p, tail(1, tdu.statistic), 1e-12);

  lm::model_description mc;
  mc.response("y", lm::named_distrib("gaussian1"));
  auto u = mc.effects("u", {.by = "g"});
  u.coordinate("a", lm::named_distrib("gaussian1"));
  u.coordinate("b", lm::named_distrib("gaussian1"));
  u.joined_by(lm::gaussian_coupling(lm::unstructured_correlation()));
  mc.parameter("mu") = one() + u["a"];
  mc.parameter("sigma") = one() + u["b"];
  const lm::fitted_model coupled = fit_of(mc);
  const test_row tc = test_of(small, coupled);
  CHECK(tc.reference == "chi-squared(1)");
  CHECK(tc.reason.empty());
  check_close("coupled vs unstructured: statistic", tc.statistic, tu.statistic, 1e-5);
}

TEST_CASE("fit comparison: a variance of the smaller model at zero") {
  constexpr std::size_t per = 6;
  et::rng r(6);
  numbers y, x;
  std::vector<int> g;
  labels names;
  for (int k = 0; k < 20; ++k) {
    names.push_back("g" + std::to_string(k));
    numbers xs(per), e(per);
    for (std::size_t m = 0; m < per; ++m) xs[m] = r.norm(), e[m] = 0.5 * r.norm();
    const auto take_out = [&](numbers& v, const numbers& d) {
      double vd = 0.0, dd = 0.0;
      for (std::size_t m = 0; m < per; ++m) vd += v[m] * d[m], dd += d[m] * d[m];
      for (std::size_t m = 0; m < per; ++m) v[m] -= vd / dd * d[m];
    };
    const numbers ones(per, 1.0);
    take_out(xs, ones), take_out(e, ones), take_out(e, xs);
    for (std::size_t m = 0; m < per; ++m)
      y.push_back(1.0 + 0.5 * xs[m] + e[m]), x.push_back(xs[m]), g.push_back(k);
  }
  lm::data_table data;
  data.add_column("y", std::move(y)), data.add_column("x", std::move(x));
  data.add_factor("g", std::move(g), std::move(names));
  const auto line = [] { return one() + lm::linear_term("x"); };
  const lm::fitted_model small = lm::fit(gaussian(line() + re({"1"})), data, options());
  const lm::fitted_model large = lm::fit(gaussian(line() + re({"1", "x"})), data, options());
  REQUIRE(small.certificate().state != lm::certificate_state::not_converged);
  REQUIRE(large.certificate().state != lm::certificate_state::not_converged);
  const test_row t = test_of(small, large);
  CHECK(std::isnan(t.p));
  CHECK(t.reason.find("a variance at zero") != std::string::npos);
}

TEST_CASE("fit comparison: the p-values of nested covariance matrices under the smaller model" *
          doctest::test_suite("slow")) {
  constexpr int samples = 400, levels = 40, each = 6;
  et::rng r(2027);
  const auto share = [&](const std::string& what, double sd_a, double sd_b, const lm::term_sum& smaller,
                         const lm::term_sum& larger) {
    int below05 = 0, below20 = 0, failed = 0, unknown = 0;
    for (int s = 0; s < samples; ++s) {
      numbers y, x;
      std::vector<int> g;
      labels names;
      for (int k = 0; k < levels; ++k) {
        names.push_back("g" + std::to_string(k));
        const double a = sd_a * r.norm(), b = sd_b * r.norm();
        for (int i = 0; i < each; ++i) {
          const double xi = 2.0 * r.unif() - 1.0;
          g.push_back(k), x.push_back(xi);
          y.push_back(1.0 + 0.5 * xi + a + b * xi + r.norm());
        }
      }
      lm::data_table t;
      t.add_column("y", std::move(y)), t.add_column("x", std::move(x));
      t.add_factor("g", std::move(g), std::move(names));
      const lm::term_sum line = one() + lm::linear_term("x");
      const lm::fitted_model small = lm::fit(gaussian(line + smaller), t), large = lm::fit(gaussian(line + larger), t);
      if (small.certificate().state == lm::certificate_state::not_converged ||
          large.certificate().state == lm::certificate_state::not_converged) {
        ++failed;
        continue;
      }
      const test_row one_test = test_of(small, large);
      if (std::isnan(one_test.p)) {
        ++unknown;
        continue;
      }
      below05 += one_test.p < 0.05;
      below20 += one_test.p < 0.2;
    }
    if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr)
      std::printf("%s: below 0.05 %d, below 0.2 %d, not converged %d, unknown %d, of %d\n", what.c_str(), below05,
                  below20, failed, unknown, samples);
    CAPTURE(what);
    CHECK(failed + unknown <= 8);
    const int valid = samples - failed - unknown;
    REQUIRE(valid > 0);
    for (const auto& [q, count] : {std::pair{0.05, below05}, std::pair{0.2, below20}})
      CHECK(std::fabs(static_cast<double>(count) / valid - q) <= 4.0 * std::sqrt(q * (1.0 - q) / samples));
  };
  share("{1} in {1,x} free", 0.7, 0.0, re({"1"}), re({"1", "x"}));
  share("{1,x} diagonal in free", 0.7, 0.9, re({"1", "x"}, diagonal()), re({"1", "x"}));
  share("{1,x} common in diagonal", 0.8, 0.8, re({"1", "x"}, common()), re({"1", "x"}, diagonal()));
  share("{1,x} common in free", 0.8, 0.8, re({"1", "x"}, common()), re({"1", "x"}));
}
