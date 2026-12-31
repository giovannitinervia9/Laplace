// fit() with random effects joined by a Student t copula: limit to the Gaussian coupling, agreement with the
// multivariate Student t, non-independence at zero correlation, small degrees of freedom, and boundary cases.
#include "coupled_effects_common.hpp"

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

using namespace coupled_effects_test;

namespace {

lm::coupling_description student() { return lm::student_coupling(lm::unstructured_correlation()); }

lm::model_description three_joined(lm::distrib_description law_a, lm::distrib_description law_b,
                                   lm::distrib_description law_s) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  auto u = m.effects("u", {.by = "g"});
  u.coordinate("a", std::move(law_a));
  u.coordinate("b", std::move(law_b));
  u.coordinate("s", std::move(law_s));
  u.joined_by(student());
  u.hyper("nu") = lm::hold_value(8.0);
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + u["a"] + u["b"] * lm::column("x");
  m.parameter("sigma") = lm::intercept_term() + u["s"];
  return m;
}

}  // namespace

TEST_CASE("fit: a Student t copula with very many degrees of freedom is the Gaussian one") {
  const student_data d;
  const lm::fitted_model f_t =
      lm::fit(coupled(lm::named_distrib("student_t1"), lm::named_distrib("gaussian1"), student(), 1e8), d.table, tight);
  const lm::fitted_model f_g =
      lm::fit(coupled(lm::named_distrib("student_t1"), lm::named_distrib("gaussian1")), d.table, tight);

  REQUIRE(f_t.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_g.certificate().state == lm::certificate_state::converged);
  check_close("criterion", f_t.criterion().value, f_g.criterion().value, 1e-7);
  for (const std::string& name : {"a.sigma", "a.nu", "b.sigma", "correlation"})
    check_close(name, hyper(f_t, name), hyper(f_g, name), 1e-4);
}

TEST_CASE("fit: Student t effects joined with the same degrees of freedom are a multivariate Student t") {
  const student_data d;
  const lm::fitted_model f_c =
      lm::fit(coupled(lm::named_distrib("student_t1").hold("nu", 5.0), lm::named_distrib("student_t1").hold("nu", 5.0),
                      student(), 5.0),
              d.table, tight);

  lm::model_description m_mv;
  m_mv.response("y", lm::named_distrib("gaussian1"));
  m_mv.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                         lm::random_term("g", {"1", "x"}, {.law = lm::mvstudent_distrib().hold("nu", 5.0)});
  const lm::fitted_model f_mv = lm::fit(m_mv, d.table, tight);

  REQUIRE(f_c.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_mv.certificate().state == lm::certificate_state::converged);

  check_close("criterion", f_c.criterion().value, f_mv.criterion().value, 1e-10);
  check_close("a.sigma", hyper(f_c, "a.sigma"), hyper(f_mv, "sd[1]"), 1e-5);
  check_close("b.sigma", hyper(f_c, "b.sigma"), hyper(f_mv, "sd[x]"), 1e-5);
  check_close("correlation", hyper(f_c, "correlation"), hyper(f_mv, "correlation"), 1e-5);

  for (const std::string& label : {"intercept", "x"}) {
    check_close(label + " estimate", coefficient(f_c, "mu", label), coefficient(f_mv, "mu", label), 1e-5);
    check_close(label + " standard_error", coefficient(f_c, "mu", label, "standard_error"),
                coefficient(f_mv, "mu", label, "standard_error"), 1e-5);
  }

  const lm::result_table corr_c = f_c.correlation_table();
  const lm::result_table corr_mv = f_mv.correlation_table();
  REQUIRE(corr_c.row_count() == 1);
  REQUIRE(corr_mv.row_count() == 1);
  check_close("correlation_table estimate", corr_c.numbers("estimate")[0], corr_mv.numbers("estimate")[0], 1e-5);
  check_close("correlation_table standard_error", corr_c.numbers("standard_error")[0],
              corr_mv.numbers("standard_error")[0], 1e-4);
}

TEST_CASE("fit: at correlation 0 a Student t copula does not give separate laws") {
  const student_data d;
  const auto fit_at_zero = [&](std::optional<double> copula_nu) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    auto u = m.effects("u", {.by = "g"});
    u.coordinate("a", lm::named_distrib("student_t1").hold("sigma", 0.7).hold("nu", 5.0));
    u.coordinate("b", lm::named_distrib("gaussian1").hold("sigma", 0.5));
    if (copula_nu) {
      u.joined_by(student());
      u.hyper("correlation") = lm::hold_value(0.0);
      u.hyper("nu") = lm::hold_value(*copula_nu);
    }
    m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                        u["a"] + u["b"] * lm::column("x");
    return lm::fit(m, d.table, tight);
  };

  const lm::fitted_model f_t3 = fit_at_zero(3.0);
  const lm::fitted_model f_t_large = fit_at_zero(1e8);
  const lm::fitted_model f_sep = fit_at_zero({});

  REQUIRE(f_t3.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_t_large.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_sep.certificate().state == lm::certificate_state::converged);
  CHECK(std::fabs(f_t3.criterion().value - f_sep.criterion().value) > 0.05);
  check_close("criterion", f_t_large.criterion().value, f_sep.criterion().value, 1e-7);
}

TEST_CASE("fit: small degrees of freedom of the copula") {
  const student_data d;
  for (const double nu : {0.5, 1.0, 2.0}) {
    CAPTURE(nu);
    const lm::fitted_model f =
        lm::fit(coupled(lm::named_distrib("gaussian1"), lm::named_distrib("gaussian1"), student(), nu), d.table, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    CHECK(std::isfinite(f.criterion().value));
    const lm::result_table corr = f.correlation_table();
    REQUIRE(corr.row_count() == 1);
    const double r = corr.numbers("estimate")[0];
    CHECK(r > -1.0);
    CHECK(r < 1.0);
    CHECK(std::isfinite(corr.numbers("standard_error")[0]));
  }
}

TEST_CASE("fit: the degrees of freedom of a copula that the data find Gaussian") {
  numbers y, x;
  std::vector<int> g;
  labels groups;
  et::rng r(5);
  for (int k = 0; k < 60; ++k) {
    groups.push_back("g" + std::to_string(k));
    const double n1 = r.norm(), n2 = r.norm();
    const double a = 0.7 * n1, b = 0.5 * (0.5 * n1 + std::sqrt(0.75) * n2);
    for (int m = 0; m < 20; ++m) {
      const double xi = r.norm();
      x.push_back(xi);
      g.push_back(k);
      y.push_back(1.0 + a + (0.5 + b) * xi + 0.5 * r.norm());
    }
  }
  lm::data_table table;
  table.add_column("y", y);
  table.add_column("x", x);
  table.add_factor("g", g, groups);

  const lm::fitted_model f =
      lm::fit(coupled(lm::named_distrib("gaussian1"), lm::named_distrib("gaussian1"), student()), table);
  const lm::certificate_state state = f.certificate().state;
  REQUIRE((state == lm::certificate_state::converged || state == lm::certificate_state::boundary));
  if (state == lm::certificate_state::boundary) {
    CHECK(f.certificate().reason.find("`nu`") != std::string::npos);
    const lm::result_table ht = f.hyper_table();
    CHECK(ht.text("state")[row_of(ht, {{"name", "nu"}})] == "boundary");
  }
  CHECK(hyper(f, "nu") > 5.0);

  const auto notes = [](const lm::fitted_model& fitted) {
    labels texts;
    for (const auto& e : fitted.certificate().events)
      if (e.name == "few_rows_for_student_coupling") texts.push_back(e.text);
    return texts;
  };
  REQUIRE(notes(f).size() == 1);
  CHECK(notes(f)[0].find("a median of 20 rows") != std::string::npos);
  // a value held is not estimated, and nothing is said of it
  CHECK(notes(lm::fit(coupled(lm::named_distrib("gaussian1"), lm::named_distrib("gaussian1"), student(), 8.0), table)).empty());
}

TEST_CASE("fit: a Student t copula with Poisson counts near 50") {
  numbers y, x;
  std::vector<int> g;
  labels groups;
  et::rng r(3);
  for (int k = 0; k < 60; ++k) {
    groups.push_back("g" + std::to_string(k));
    const double n1 = r.norm(), n2 = r.norm(), a = 0.4 * n1, b = 0.3 * (0.5 * n1 + std::sqrt(0.75) * n2);
    for (int m = 0; m < 10; ++m) {
      const double xi = r.norm(), mean = std::exp(3.9 + a + (0.1 + b) * xi);
      x.push_back(xi);
      g.push_back(k);
      y.push_back(std::fmax(0.0, std::round(mean + std::sqrt(mean) * r.norm())));
    }
  }
  lm::data_table table;
  table.add_column("y", y);
  table.add_column("x", x);
  table.add_factor("g", g, groups);

  // from a constant far from the data the search over the effects fails at every nu
  lm::model_description m = coupled(lm::named_distrib("student_t1").hold("nu", 6.0), lm::named_distrib("gaussian1"), student());
  m.response("y", lm::named_distrib("poisson"));
  const lm::fitted_model f = lm::fit(m, table);
  INFO(f.certificate().reason);
  CHECK(f.certificate().state != lm::certificate_state::not_converged);
  check_close("constant", coefficient(f, "mu", "intercept"), 3.9, 0.05);
}

TEST_CASE("fit: a joined effect whose scale goes to 0, with a Student t copula") {
  const student_data d;
  const lm::fitted_model f = lm::fit(
      three_joined(lm::named_distrib("gaussian1"), lm::named_distrib("gaussian1"), lm::named_distrib("logistic")),
      d.table);
  CHECK(f.certificate().state != lm::certificate_state::not_converged);
  CHECK(f.certificate().state == lm::certificate_state::boundary);
  CHECK((hyper(f, "s.sigma") < 1e-3 || f.certificate().reason.find("correlation") != std::string::npos));
}

TEST_CASE("fit: a correlation of 0.45 that is held or given as a start, under a Student t copula") {
  const student_data d;
  const auto model = [](const lm::structure_description& structure, bool held) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    auto u = m.effects("u", {.by = "g"});
    u.coordinate("a", lm::named_distrib("student_t1").hold("sigma", 0.7).hold("nu", 5.0));
    u.coordinate("b", lm::named_distrib("gaussian1").hold("sigma", 0.5));
    u.joined_by(lm::student_coupling(structure));
    u.hyper("nu") = lm::hold_value(6.0);
    if (held) u.hyper("correlation") = lm::hold_value(0.45);
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + u["a"] + u["b"] * lm::column("x");
    return m;
  };
  const lm::fitted_model f_ar1 = lm::fit(model(lm::ar1_correlation(), true), d.table, tight);
  const lm::fitted_model f_free = lm::fit(model(lm::unstructured_correlation(), true), d.table, tight);
  check_close("held, two structures", f_ar1.criterion().value, f_free.criterion().value, 1e-11);
  check_close("held", f_ar1.correlation_table().numbers("estimate")[0], 0.45, 1e-14);

  // With so large a tolerance the search ends where it starts, which for the other parameters is the fit above.
  lm::fit_options at_start = tight;
  at_start.outer_tolerance = 1e8;
  at_start.starts = lm::start_from(f_ar1);
  at_start.starts.push_back({.term = "u", .label = "correlation", .value = 0.45});
  const lm::fitted_model f_start = lm::fit(model(lm::ar1_correlation(), false), d.table, at_start);
  check_close("start", f_start.correlation_table().numbers("estimate")[0], 0.45, 1e-14);
  REQUIRE(f_start.criterion().kind == f_ar1.criterion().kind);
  check_close("criterion at the start", f_start.criterion().value, f_ar1.criterion().value, 1e-11);
}

TEST_CASE("fit: a Student t copula with every hyperparameter by kind, against the two kinds apart") {
  // 40 groups of 12 rows for each kind
  constexpr int n_groups = 40, rows = 12;
  et::rng r(31);
  numbers y[3], x[3], in_a, in_b, x_a, x_b;  // of kind A, of kind B, of both
  std::vector<int> g[3];
  labels names[3];
  for (int k = 0; k < 2 * n_groups; ++k) {
    const int kind = k < n_groups ? 0 : 1;
    const double rho = kind == 0 ? 0.6 : -0.4, z1 = r.norm(), z2 = rho * z1 + std::sqrt(1.0 - rho * rho) * r.norm();
    double w = 0.0;  // effects with a Student t law of 3 degrees of freedom together
    for (int j = 0; j < 3; ++j) {
      const double z = r.norm();
      w += z * z / 3.0;
    }
    const double a = 0.7 * z1 / std::sqrt(w), b = 0.6 * z2 / std::sqrt(w);
    names[2].push_back("g" + std::to_string(k)), names[kind].push_back(names[2].back());
    for (int m = 0; m < rows; ++m) {
      const double xi = r.norm(), value = 1.0 - kind + a + (0.5 + b) * xi + 0.5 * r.norm();
      y[2].push_back(value), y[kind].push_back(value);
      x[2].push_back(xi), x[kind].push_back(xi);
      g[2].push_back(k), g[kind].push_back(k - kind * n_groups);
      in_a.push_back(1.0 - kind), in_b.push_back(kind);
      x_a.push_back((1.0 - kind) * xi), x_b.push_back(kind * xi);
    }
  }
  const auto table_of = [&](int k) {
    lm::data_table t;
    t.add_column("y", y[k]);
    t.add_column("x", x[k]);
    t.add_factor("g", g[k], names[k]);
    if (k == 2) t.add_column("in_A", in_a), t.add_column("in_B", in_b), t.add_column("x_A", x_a), t.add_column("x_B", x_b);
    return t;
  };
  const lm::term_sum kinds = lm::linear_term("in_A") + lm::linear_term("in_B");
  const labels hypers = {"a.sigma", "b.sigma", "correlation", "nu"};
  const auto model = [&](bool by_kind) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1").hold("sigma", 0.5));
    auto u = m.effects("u", {.by = "g"});
    u.coordinate("a", lm::named_distrib("gaussian1"));
    u.coordinate("b", lm::named_distrib("gaussian1"));
    u.joined_by(student());
    if (by_kind)
      for (const std::string& name : hypers) u.hyper(name) = kinds;
    m.parameter("mu") = (by_kind ? kinds + lm::linear_term("x_A") + lm::linear_term("x_B") : lm::intercept_term() + lm::linear_term("x")) +
                        u["a"] + u["b"] * lm::column("x");
    return m;
  };
  const lm::fitted_model f = lm::fit(model(true), table_of(2), tight);
  const lm::fitted_model apart[2] = {lm::fit(model(false), table_of(0), tight), lm::fit(model(false), table_of(1), tight)};
  INFO(f.certificate().reason);
  CHECK(f.certificate().state != lm::certificate_state::not_converged);
  for (const lm::fitted_model& one : apart) CHECK(one.certificate().state != lm::certificate_state::not_converged);
  check_close("criterion against the sum of kinds", f.criterion().value, apart[0].criterion().value + apart[1].criterion().value, 1e-9);
  const lm::result_table& h = f.hyper_table();
  for (const std::string& of : hypers)
    for (int k = 0; k < 2; ++k) {
      const std::size_t i = row_of(h, {{"name", of}, {"label", k == 0 ? "in_A" : "in_B"}});
      check_close(of + (k == 0 ? " A" : " B"), h.numbers("free_estimate")[i], hyper(apart[k], of, "free_estimate"), 1e-4);
    }
}
