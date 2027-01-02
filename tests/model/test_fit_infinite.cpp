// Estimates that go to infinity: detection, certificate, tables, covariance and term tests.
#include "fit_common.hpp"

using namespace fit_test;

namespace {

std::string state_of(const lm::fitted_model& f, const std::string& label, const std::string& equation = "mu") {
  const auto& t = f.coefficient_table();
  return t.text("state")[row_of(t, {{"equation", equation}, {"label", label}})];
}

void check_infinite_certificate(const lm::fitted_model& f) {
  CAPTURE(f.certificate().reason_code);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(f.certificate().reason_code == "estimate_at_infinity");
  CHECK(f.certificate().reason.empty());
  CHECK(f.certificate().boundary.empty());
}

double draw_poisson(et::rng& r, double mu) {
  const double limit = std::exp(-mu);
  double p = 1.0;
  int k = 0;
  do {
    ++k;
    p *= r.unif();
  } while (p > limit);
  return static_cast<double>(k - 1);
}

struct four_level_data {
  lm::data_table full, without_zeros;
};

// Four levels encoded as indicator columns g2, g3, g4. With `random_groups > 0`, adds a factor `h` whose levels are
// balanced across all four levels of g.
four_level_data make_four_level_data(bool bernoulli, int zero_level, int random_groups, std::uint64_t seed) {
  et::rng r(seed);
  const int n = random_groups > 0 ? random_groups * 8 : 240;
  numbers y, g2, g3, g4, y_sub, g2_sub, g3_sub, g4_sub;
  std::vector<int> h, h_sub;
  labels h_names;
  numbers effects(static_cast<std::size_t>(random_groups), 0.0);
  for (int k = 0; k < random_groups; ++k) {
    h_names.push_back("h" + std::to_string(k));
    effects[static_cast<std::size_t>(k)] = 0.8 * r.norm();
  }
  for (int i = 0; i < n; ++i) {
    const int level = (i % 4) + 1;
    const double d2 = level == 2 ? 1.0 : 0.0;
    const double d3 = level == 3 ? 1.0 : 0.0;
    const double d4 = level == 4 ? 1.0 : 0.0;
    const int group = random_groups > 0 ? i / 8 : 0;
    double yi = 0.0;
    if (level != zero_level) {
      const double eta =
          0.2 + 0.6 * d2 - 0.5 * d3 + 0.1 * d4 + (random_groups > 0 ? effects[static_cast<std::size_t>(group)] : 0.0);
      yi = bernoulli ? (r.unif() < 1.0 / (1.0 + std::exp(-eta)) ? 1.0 : 0.0) : draw_poisson(r, std::exp(eta));
    }
    y.push_back(yi), g2.push_back(d2), g3.push_back(d3), g4.push_back(d4);
    if (random_groups > 0) h.push_back(group);
    if (level != zero_level) {
      y_sub.push_back(yi), g2_sub.push_back(d2), g3_sub.push_back(d3), g4_sub.push_back(d4);
      if (random_groups > 0) h_sub.push_back(group);
    }
  }
  four_level_data out;
  out.full.add_column("y", std::move(y));
  out.full.add_column("g2", std::move(g2));
  out.full.add_column("g3", std::move(g3));
  out.full.add_column("g4", std::move(g4));
  out.without_zeros.add_column("y", std::move(y_sub));
  out.without_zeros.add_column("g2", std::move(g2_sub));
  out.without_zeros.add_column("g3", std::move(g3_sub));
  out.without_zeros.add_column("g4", std::move(g4_sub));
  if (random_groups > 0) {
    out.full.add_factor("h", std::move(h), h_names);
    out.without_zeros.add_factor("h", std::move(h_sub), h_names);
  }
  return out;
}

void check_bernoulli_random_g4(lm::coordinate_role role) {
  const four_level_data d = make_four_level_data(true, 4, 30, 102);
  lm::model_description full, ref_model;
  full.response("y", lm::named_distrib("bernoulli"));
  ref_model.response("y", lm::named_distrib("bernoulli"));
  full.parameter("mu") =
      lm::intercept_term().role(role) + lm::linear_term({"g2", "g3", "g4"}).role(role) + lm::random_term("h");
  ref_model.parameter("mu") =
      lm::intercept_term().role(role) + lm::linear_term({"g2", "g3"}).role(role) + lm::random_term("h");
  const lm::fitted_model f = lm::fit(full, d.full);
  const lm::fitted_model ref = lm::fit(ref_model, d.without_zeros);
  REQUIRE(ref.certificate().state == lm::certificate_state::converged);
  check_infinite_certificate(f);
  CHECK(state_of(f, "g4") == "to_minus_infinity");
  CHECK(std::isnan(coefficient(f, "mu", "g4", "standard_error")));
  CHECK(coefficient(f, "mu", "g4") < -10.0);
  for (const std::string& label : {"intercept", "g2", "g3"}) {
    CHECK(state_of(f, label) == "estimated");
    CHECK(coefficient(f, "mu", label) == doctest::Approx(coefficient(ref, "mu", label)).epsilon(1e-4));
    CHECK(coefficient(f, "mu", label, "standard_error") ==
          doctest::Approx(coefficient(ref, "mu", label, "standard_error")).epsilon(1e-3));
  }
  CHECK(f.hyper_table().text("state")[0] == "estimated");
  CHECK(f.hyper_table().numbers("estimate")[0] ==
        doctest::Approx(ref.hyper_table().numbers("estimate")[0]).epsilon(1e-4));
  CHECK(f.hyper_table().numbers("standard_error")[0] ==
        doctest::Approx(ref.hyper_table().numbers("standard_error")[0]).epsilon(1e-3));
}

void check_all_finite_no_infinite(const lm::fitted_model& f, bool require_all_estimated = false) {
  CAPTURE(f.certificate().reason_code);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().reason_code != "estimate_at_infinity");
  const auto& t = f.coefficient_table();
  for (std::size_t i = 0; i < t.row_count(); ++i) {
    CHECK(std::isfinite(t.numbers("standard_error")[i]));
    if (require_all_estimated) CHECK(t.text("state")[i] == "estimated");
  }
}

}  // namespace

TEST_CASE("fit infinite: poisson with one level of all zeros matches the fit without its rows") {
  const four_level_data d = make_four_level_data(false, 4, 0, 101);
  lm::model_description full, ref_model;
  full.response("y", lm::named_distrib("poisson"));
  full.parameter("mu") = lm::intercept_term() + lm::linear_term({"g2", "g3", "g4"});
  ref_model.response("y", lm::named_distrib("poisson"));
  ref_model.parameter("mu") = lm::intercept_term() + lm::linear_term({"g2", "g3"});

  const lm::fitted_model f = lm::fit(full, d.full);
  const lm::fitted_model ref = lm::fit(ref_model, d.without_zeros);
  REQUIRE(ref.certificate().state == lm::certificate_state::converged);
  check_infinite_certificate(f);
  CHECK(state_of(f, "g4") == "to_minus_infinity");
  CHECK(std::isnan(coefficient(f, "mu", "g4", "standard_error")));
  CHECK(coefficient(f, "mu", "g4") < -10.0);
  for (const std::string& label : {"intercept", "g2", "g3"}) {
    CHECK(state_of(f, label) == "estimated");
    CHECK(coefficient(f, "mu", label) == doctest::Approx(coefficient(ref, "mu", label)).epsilon(1e-5));
    CHECK(coefficient(f, "mu", label, "standard_error") ==
          doctest::Approx(coefficient(ref, "mu", label, "standard_error")).epsilon(1e-5));
  }
}

TEST_CASE("fit infinite: bernoulli with random effect and one level of all zeros, coefficients on the criterion") {
  check_bernoulli_random_g4(lm::on_criterion);
}

TEST_CASE("fit infinite: bernoulli with random effect and one level of all zeros, integrated coefficients") {
  check_bernoulli_random_g4(lm::integrated);
}

TEST_CASE("fit infinite: bernoulli with random effect and reference level of all zeros") {
  const four_level_data d = make_four_level_data(true, 1, 30, 107);
  lm::coordinate_role role = lm::on_criterion;
  SUBCASE("coefficients on the criterion") { role = lm::on_criterion; }
  SUBCASE("integrated coefficients") { role = lm::integrated; }
  lm::model_description m;
  m.response("y", lm::named_distrib("bernoulli"));
  m.parameter("mu") =
      lm::intercept_term().role(role) + lm::linear_term({"g2", "g3", "g4"}).role(role) + lm::random_term("h");
  const lm::fitted_model f = lm::fit(m, d.full);
  check_infinite_certificate(f);
  CHECK(state_of(f, "intercept") == "to_minus_infinity");
  CHECK(std::isnan(coefficient(f, "mu", "intercept", "standard_error")));
  for (const std::string& label : {"g2", "g3", "g4"}) {
    CHECK(state_of(f, label) == "to_plus_infinity");
    CHECK(std::isnan(coefficient(f, "mu", label, "standard_error")));
  }
  const lm::named_covariance w = f.criterion_covariance();
  CHECK(std::isfinite(w.values[0]));  // the standard deviation of the effects
  for (std::size_t k = 1; k < w.values.size(); ++k) CHECK(std::isnan(w.values[k]));
}

TEST_CASE("fit infinite: with a reference level of zeros the means of the other levels keep their standard errors") {
  bool random = true;
  lm::coordinate_role role = lm::integrated;
  SUBCASE("poisson, maximum likelihood") { random = false; }
  SUBCASE("bernoulli, coefficients on the criterion") { role = lm::on_criterion; }
  SUBCASE("bernoulli, integrated coefficients") { role = lm::integrated; }
  const four_level_data d = make_four_level_data(random, 1, random ? 30 : 0, 107);
  const auto model = [&](const labels& levels) {
    lm::model_description m;
    m.response("y", lm::named_distrib(random ? "bernoulli" : "poisson"));
    if (random)
      m.parameter("mu") = lm::intercept_term().role(role) + lm::linear_term(levels).role(role) + lm::random_term("h");
    else
      m.parameter("mu") = lm::intercept_term() + lm::linear_term(levels);
    return m;
  };
  const lm::fitted_model f = lm::fit(model({"g2", "g3", "g4"}), d.full);
  const lm::fitted_model ref = lm::fit(model({"g3", "g4"}), d.without_zeros);  // the constant is level 2
  check_infinite_certificate(f);
  lm::data_table grid;  // the four levels
  grid.add_column("g2", numbers{0.0, 1.0, 0.0, 0.0});
  grid.add_column("g3", numbers{0.0, 0.0, 1.0, 0.0});
  grid.add_column("g4", numbers{0.0, 0.0, 0.0, 1.0});
  grid.add_factor("h", std::vector<int>{0, 0, 0, 0}, labels{"h0"});
  const lm::prediction_request request{.effects = lm::effect_reading::at_zero, .standard_errors = true};
  const lm::result_table p = f.predict(grid, request), q = ref.predict(grid, request);
  CHECK(p.numbers("mu")[0] < 1e-4);
  CHECK(std::isnan(p.numbers("mu.standard_error")[0]));
  for (std::size_t i = 1; i < 4; ++i) {
    CAPTURE(i);
    CHECK(p.numbers("mu")[i] == doctest::Approx(q.numbers("mu")[i]).epsilon(1e-4));
    CHECK(p.numbers("mu.standard_error")[i] == doctest::Approx(q.numbers("mu.standard_error")[i]).epsilon(1e-3));
  }
}

TEST_CASE("fit infinite: separated bernoulli predictor, unit and scaled") {
  double scale = 1.0;
  SUBCASE("unit scale") { scale = 1.0; }
  SUBCASE("scaled by 1e6") { scale = 1e6; }
  et::rng r(105);
  numbers x, y;
  for (int i = 0; i < 200; ++i) {
    const double u = r.unif();
    x.push_back(u * scale);
    y.push_back(u > 0.3 ? 1.0 : 0.0);
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  t.add_column("x", std::move(x));
  lm::model_description m;
  m.response("y", lm::named_distrib("bernoulli"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = lm::fit(m, t);
  check_infinite_certificate(f);
  CHECK(state_of(f, "intercept") == "to_minus_infinity");
  CHECK(state_of(f, "x") == "to_plus_infinity");
  CHECK(std::isnan(coefficient(f, "mu", "intercept", "standard_error")));
  CHECK(std::isnan(coefficient(f, "mu", "x", "standard_error")));
}

TEST_CASE("fit infinite: negbin2 on underdispersed counts sends theta to plus infinity") {
  et::rng r(106);
  numbers y;
  for (int i = 0; i < 300; ++i) {
    double s = 0.0;
    for (int k = 0; k < 4; ++k) s += r.unif() < 0.5 ? 1.0 : 0.0;
    y.push_back(s);
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  lm::model_description nb, po;
  nb.response("y", lm::named_distrib("negbin2"));
  nb.parameter("mu") = lm::intercept_term();
  nb.parameter("theta") = lm::intercept_term();
  po.response("y", lm::named_distrib("poisson"));
  po.parameter("mu") = lm::intercept_term();

  const lm::fitted_model f = lm::fit(nb, t);
  const lm::fitted_model fp = lm::fit(po, t);
  REQUIRE(fp.certificate().state == lm::certificate_state::converged);
  check_infinite_certificate(f);
  CHECK(state_of(f, "intercept", "theta") == "to_plus_infinity");
  CHECK(std::isnan(coefficient(f, "theta", "intercept", "standard_error")));
  CHECK(state_of(f, "intercept", "mu") == "estimated");
  CHECK(constant(f, "mu", "standard_error") == doctest::Approx(constant(fp, "mu", "standard_error")).epsilon(1e-4));
}

TEST_CASE("fit infinite: boundary standard deviation alongside an estimate going to infinity") {
  numbers y, g2, g3, g4;
  std::vector<int> h;
  labels h_names;
  for (int k = 0; k < 15; ++k) {
    h_names.push_back("h" + std::to_string(k));
    for (int level = 1; level <= 4; ++level) {
      const double counts[4] = {1.0, 2.0, 3.0, 2.0};
      for (int c = 0; c < 4; ++c) {
        y.push_back(level == 4 ? 0.0 : counts[c]);
        g2.push_back(level == 2 ? 1.0 : 0.0);
        g3.push_back(level == 3 ? 1.0 : 0.0);
        g4.push_back(level == 4 ? 1.0 : 0.0);
        h.push_back(k);
      }
    }
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  t.add_column("g2", std::move(g2));
  t.add_column("g3", std::move(g3));
  t.add_column("g4", std::move(g4));
  t.add_factor("h", std::move(h), h_names);
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term({"g2", "g3", "g4"}) + lm::random_term("h");
  const lm::fitted_model f = lm::fit(m, t);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::boundary);
  REQUIRE(f.certificate().boundary.size() == 1);
  CHECK(f.certificate().boundary[0].name == "sd[1]");
  CHECK(f.certificate().reason.find("g4") == std::string::npos);
  CHECK(state_of(f, "g4") == "to_minus_infinity");
  CHECK(std::isnan(coefficient(f, "mu", "g4", "standard_error")));
}

TEST_CASE("fit infinite: finite estimates do not trigger detection") {
  SUBCASE("one case in 1000 rows in the middle of x") {
    numbers x(1000), y(1000, 0.0);
    for (int i = 0; i < 1000; ++i) x[static_cast<std::size_t>(i)] = (i + 0.5) / 1000.0;
    y[500] = 1.0;
    lm::data_table t;
    t.add_column("y", std::move(y));
    t.add_column("x", std::move(x));
    lm::model_description m;
    m.response("y", lm::named_distrib("bernoulli"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
    const lm::fitted_model f = lm::fit(m, t);
    check_all_finite_no_infinite(f);
  }
  SUBCASE("two rows overlapping by 1e-6 in an otherwise separated x") {
    et::rng r(108);
    numbers x, y;
    x.push_back(0.3 + 5e-7), y.push_back(0.0);
    x.push_back(0.3 - 5e-7), y.push_back(1.0);
    for (int i = 2; i < 200; ++i) {
      const double u = r.unif();
      x.push_back(u);
      y.push_back(u > 0.3 ? 1.0 : 0.0);
    }
    lm::data_table t;
    t.add_column("y", std::move(y));
    t.add_column("x", std::move(x));
    lm::model_description m;
    m.response("y", lm::named_distrib("bernoulli"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
    const lm::fitted_model f = lm::fit(m, t);
    check_all_finite_no_infinite(f);
  }
  SUBCASE("response independent of x with integrated coefficients and random effect, seeds 1 to 20") {
    lm::model_description m;
    m.response("y", lm::named_distrib("bernoulli"));
    m.parameter("mu") =
        lm::intercept_term().role(lm::integrated) + lm::linear_term("x").role(lm::integrated) + lm::random_term("h");
    labels h_names;
    for (int k = 0; k < 20; ++k) h_names.push_back("h" + std::to_string(k));
    for (std::uint64_t seed = 1; seed <= 20; ++seed) {
      CAPTURE(seed);
      et::rng r(seed);
      numbers x, y, u(20);
      std::vector<int> h;
      for (int k = 0; k < 20; ++k) u[static_cast<std::size_t>(k)] = 0.8 * r.norm();
      for (int i = 0; i < 200; ++i) {
        const int g = i / 10;
        x.push_back(r.norm());
        const double eta = 0.2 + u[static_cast<std::size_t>(g)];
        y.push_back(r.unif() < 1.0 / (1.0 + std::exp(-eta)) ? 1.0 : 0.0);
        h.push_back(g);
      }
      lm::data_table t;
      t.add_column("y", std::move(y));
      t.add_column("x", std::move(x));
      t.add_factor("h", std::move(h), h_names);
      const lm::fitted_model f = lm::fit(m, t);
      check_all_finite_no_infinite(f, true);
    }
  }
}

TEST_CASE("fit infinite: columns without effect have finite estimates beside a random effect") {
  et::rng r(3);
  const int groups = 30, rows = 8, columns = 20;
  numbers y;
  std::vector<int> h;
  labels h_names, x_names;
  std::vector<numbers> x(static_cast<std::size_t>(columns));
  for (int k = 0; k < groups; ++k) {
    h_names.push_back("h" + std::to_string(k));
    const double u = 0.6 * r.norm();
    for (int i = 0; i < rows; ++i) {
      h.push_back(k);
      for (numbers& column : x) column.push_back(r.norm());
      y.push_back(draw_poisson(r, std::exp(0.5 + u)));
    }
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  for (int j = 0; j < columns; ++j) {
    x_names.push_back("x" + std::to_string(j));
    t.add_column(x_names.back(), std::move(x[static_cast<std::size_t>(j)]));
  }
  t.add_factor("h", std::move(h), h_names);
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  const auto role = lm::coordinate_role::on_criterion;
  m.parameter("mu") = lm::intercept_term().role(role) + lm::linear_term(x_names).role(role) + lm::random_term("h");
  const lm::fitted_model f = lm::fit(m, t);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  check_all_finite_no_infinite(f, true);
  int small = 0;  // the coefficients below 0.1 of their standard error, which the fit examines for an end at infinity
  for (const std::string& name : x_names)
    small += std::abs(coefficient(f, "mu", name)) < 0.1 * coefficient(f, "mu", name, "standard_error");
  CHECK(small >= 2);
}

TEST_CASE("fit infinite: term_test_table and covariance for a linear term with an infinite estimate") {
  const four_level_data d = make_four_level_data(false, 4, 0, 101);
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term({"g2", "g3", "g4"});
  const lm::fitted_model f = lm::fit(m, d.full);
  check_infinite_certificate(f);

  const lm::result_table tt = f.term_test_table();
  const std::size_t row = row_of(tt, {{"equation", "mu"}, {"kind", "linear"}});
  CHECK(std::isnan(tt.numbers("p_value")[row]));
  CHECK(tt.text("no_test_because")[row].find("goes to infinity") != std::string::npos);

  const lm::named_covariance cov = f.covariance();
  const std::size_t n = cov.names.row_count();
  const std::size_t i_g2 = row_of(cov.names, {{"equation", "mu"}, {"label", "g2"}});
  const std::size_t i_g3 = row_of(cov.names, {{"equation", "mu"}, {"label", "g3"}});
  const std::size_t i_g4 = row_of(cov.names, {{"equation", "mu"}, {"label", "g4"}});
  for (std::size_t b = 0; b < n; ++b) {
    CHECK(std::isnan(cov.values[i_g4 * n + b]));
    CHECK(std::isnan(cov.values[b * n + i_g4]));
  }
  CHECK(std::isfinite(cov.values[i_g2 * n + i_g2]));
  CHECK(std::isfinite(cov.values[i_g3 * n + i_g3]));
  CHECK(std::isfinite(cov.values[i_g2 * n + i_g3]));
}
