// Linear combinations of fitted coefficients: covariance products, finite sums of diverging estimates, term sums, held
// coefficients and refusals.
#include "after_fit_common.hpp"

#include <limits>

using namespace after_fit_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};
constexpr auto joint = lm::covariance_kind::with_criterion_uncertainty;
constexpr auto conditional = lm::covariance_kind::conditional;

struct mixed_data {
  lm::data_table table;
  mixed_data() {
    et::rng r(29);
    numbers y, x1, x2;
    std::vector<int> group;
    labels names;
    for (int k = 0; k < 8; ++k) {
      names.push_back("g" + std::to_string(k));
      for (int i = 0; i < k % 4 + 4; ++i) {
        x1.push_back(r.norm()), x2.push_back(r.norm() + 0.5 * x1.back()), group.push_back(k);
        y.push_back(1.0 + 0.8 * x1.back() - 0.4 * x2.back() + (0.3 * k - 1.0) + 0.7 * r.norm());
      }
    }
    table.add_column("y", std::move(y));
    table.add_column("x1", std::move(x1));
    table.add_column("x2", std::move(x2));
    table.add_factor("g", std::move(group), std::move(names));
  }
};

struct curve_data {
  lm::data_table table;
  curve_data() {
    et::rng r(31);
    numbers y, x, back;
    for (int i = 0; i < 120; ++i) {
      x.push_back(10.0 * r.unif()), back.push_back(10.0 - x.back());
      y.push_back(std::sin(x.back()) + 0.3 * r.norm());
    }
    table.add_column("y", std::move(y));
    table.add_column("x", std::move(x));
    table.add_column("back", std::move(back));
  }
};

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

std::string term_of(const lm::fitted_model& f, const char* label) {
  return f.coefficient_table().text("term")[row_of(f.coefficient_table(), {{"equation", "mu"}, {"label", label}})];
}

std::string state_of(const lm::fitted_model& f, const std::string& label, const std::string& equation = "mu") {
  const auto& t = f.coefficient_table();
  return t.text("state")[row_of(t, {{"equation", equation}, {"label", label}})];
}

lm::weighted_coefficient of(const lm::fitted_model& f, const char* label, double w = 1.0) {
  return {"mu", term_of(f, label), label, w};
}

void check_product(const lm::fitted_model& f, lm::covariance_kind kind) {
  const lm::named_covariance c = f.covariance(kind);
  const std::size_t n = c.names.row_count();
  const lm::result_table& table = f.coefficient_table();
  constexpr std::size_t K = 3;
  std::vector<std::vector<lm::weighted_coefficient>> combinations(K);
  std::vector<numbers> weights(K, numbers(n, 0.0));
  numbers expected_estimates(K, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    const std::string& equation = c.names.text("equation")[i];
    const std::string& term = c.names.text("term")[i];
    const std::string& label = c.names.text("label")[i];
    const std::size_t row = row_of(table, {{"equation", equation}, {"term", term}, {"label", label}});
    const double est = table.numbers("estimate")[row];
    for (std::size_t k = 0; k < K; ++k) {
      const double w = std::sin(1.0 + static_cast<double>(i) + 3.7 * static_cast<double>(k));
      weights[k][i] = w;
      combinations[k].push_back({equation, term, label, w});
      expected_estimates[k] += w * est;
    }
  }
  const lm::combination_estimates got = f.linear_combinations(combinations, kind);
  REQUIRE(got.estimates.row_count() == K);
  REQUIRE(got.covariance.size() == K * K);
  const std::string expected_kind = kind == joint ? "with_criterion_uncertainty" : "conditional";
  for (std::size_t k = 0; k < K; ++k) {
    CHECK(got.estimates.text("covariance")[k] == expected_kind);
    check_close("estimate", got.estimates.numbers("estimate")[k], expected_estimates[k], 1e-10);
  }
  for (std::size_t a = 0; a < K; ++a) {
    for (std::size_t b = 0; b < K; ++b) {
      double expected = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        double row_sum = 0.0;
        for (std::size_t j = 0; j < n; ++j) row_sum += c.values[i * n + j] * weights[b][j];
        expected += weights[a][i] * row_sum;
      }
      check_close("covariance", got.covariance[a * K + b], expected, 1e-10);
    }
  }
}

}  // namespace

TEST_CASE("linear combinations: the product with covariance() on regular fits") {
  SUBCASE("mixed model with default roles") {
    const mixed_data d;
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term({"x1", "x2"}) + lm::random_term("g");
    const lm::fitted_model f = lm::fit(m, d.table, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    check_product(f, joint);
    check_product(f, conditional);
  }
  SUBCASE("mixed model with x1 on the criterion") {
    const mixed_data d;
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") =
        lm::intercept_term() + lm::linear_term({"x1", "x2"}).role("x1", lm::on_criterion) + lm::random_term("g");
    const lm::fitted_model f = lm::fit(m, d.table, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    check_product(f, joint);
    // With `conditional`, P + J W J' for two sums that both read x1, and P for the others.
    const std::vector<std::vector<lm::weighted_coefficient>> sums{
        {of(f, "x1"), of(f, "intercept")}, {of(f, "x1"), of(f, "x2", -1.0)}, {of(f, "intercept")}};
    const numbers got = f.linear_combinations(sums, conditional).covariance;
    const numbers all = f.linear_combinations(sums, joint).covariance;
    for (const std::size_t q : {0, 1, 3, 4}) CHECK(got[q] == all[q]);
    const lm::named_covariance p = f.covariance(conditional);
    const std::size_t n = p.names.row_count(), c = row_of(p.names, {{"label", "intercept"}});
    const std::size_t x2 = row_of(p.names, {{"label", "x2"}});
    check_close("two sums, one with x1", got[2], p.values[c * n + c], 1e-10);
    check_close("two sums, one with x1", got[5], -p.values[c * n + x2], 1e-10);
    check_close("a sum without x1", got[8], p.values[c * n + c], 1e-10);
    CHECK(got[8] < all[8]);
  }
  SUBCASE("smooth on x") {
    const curve_data d;
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::smooth_term("x", {.dimension = 10});
    const lm::fitted_model f = lm::fit(m, d.table, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    check_product(f, joint);
    check_product(f, conditional);
  }
}

TEST_CASE("linear combinations: a finite sum of coefficients that go to infinity") {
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
  REQUIRE(ref.certificate().state == lm::certificate_state::converged);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(f.certificate().reason_code == "estimate_at_infinity");
  CHECK(state_of(f, "intercept") == "to_minus_infinity");
  for (const std::string& label : {"g2", "g3", "g4"}) CHECK(state_of(f, label) == "to_plus_infinity");

  // A = intercept + g2, B = intercept + g3, C = intercept, D = g3 - g2, E = g4 - g3, F = intercept + 0 * g2.
  const lm::combination_estimates got = f.linear_combinations({
      {of(f, "intercept", 1.0), of(f, "g2", 1.0)},
      {of(f, "intercept", 1.0), of(f, "g3", 1.0)},
      {of(f, "intercept", 1.0)},
      {of(f, "g3", 1.0), of(f, "g2", -1.0)},
      {of(f, "g4", 1.0), of(f, "g3", -1.0)},
      {of(f, "intercept", 1.0), of(f, "g2", 0.0)},
  });
  // In ref the constant is level 2: A = intercept, B = intercept + g3, D = g3, E = g4 - g3.
  const lm::combination_estimates want = ref.linear_combinations({
      {of(ref, "intercept", 1.0)},
      {of(ref, "intercept", 1.0), of(ref, "g3", 1.0)},
      {of(ref, "g3", 1.0)},
      {of(ref, "g4", 1.0), of(ref, "g3", -1.0)},
  });
  REQUIRE(got.estimates.row_count() == 6);
  REQUIRE(got.covariance.size() == 36);
  REQUIRE(want.estimates.row_count() == 4);
  REQUIRE(want.covariance.size() == 16);

  constexpr std::size_t in_f[4] = {0, 1, 3, 4};
  for (std::size_t p = 0; p < 4; ++p) {
    CAPTURE(p);
    CHECK(got.estimates.numbers("estimate")[in_f[p]] ==
          doctest::Approx(want.estimates.numbers("estimate")[p]).epsilon(1e-3));
    for (std::size_t q = 0; q < 4; ++q) {
      CAPTURE(q);
      const double a = got.covariance[in_f[p] * 6 + in_f[q]];
      const double b = want.covariance[p * 4 + q];
      const double v_pp = want.covariance[p * 4 + p];
      const double v_qq = want.covariance[q * 4 + q];
      CHECK(std::fabs(a - b) <= 1e-3 * std::sqrt(v_pp * v_qq));
    }
  }
  const double intercept_est = coefficient(f, "mu", "intercept");
  for (const std::size_t k : {std::size_t{2}, std::size_t{5}}) {
    CAPTURE(k);
    for (std::size_t j = 0; j < 6; ++j) {
      CHECK(std::isnan(got.covariance[k * 6 + j]));
      CHECK(std::isnan(got.covariance[j * 6 + k]));
    }
    const double est = got.estimates.numbers("estimate")[k];
    CHECK(std::isfinite(est));
    CHECK(est == intercept_est);
  }
}

TEST_CASE("linear combinations: the diagonal is the square of the standard errors of the sums of terms") {
  SUBCASE("mixed model") {
    const mixed_data d;
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term({"x1", "x2"}) + lm::random_term("g");
    const lm::fitted_model f = lm::fit(m, d.table, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const numbers x1{-1.0, 0.25, 1.5}, x2{0.5, -0.75, 2.0};
    lm::data_table grid;
    grid.add_column("x1", numbers(x1));
    grid.add_column("x2", numbers(x2));
    const labels terms{term_of(f, "intercept"), term_of(f, "x1")};
    std::vector<std::vector<lm::weighted_coefficient>> combinations;
    for (std::size_t r = 0; r < 3; ++r)
      combinations.push_back({of(f, "intercept", 1.0), of(f, "x1", x1[r]), of(f, "x2", x2[r])});
    for (const lm::covariance_kind kind : {joint, conditional}) {
      const lm::result_table sum = f.term_sum_table("mu", terms, grid, kind);
      const lm::combination_estimates got = f.linear_combinations(combinations, kind);
      REQUIRE(got.estimates.row_count() == 3);
      for (std::size_t r = 0; r < 3; ++r) {
        check_close("estimate", got.estimates.numbers("estimate")[r], sum.numbers("estimate")[r], 1e-12);
        check_close("standard error", std::sqrt(got.covariance[r * 3 + r]), sum.numbers("standard_error")[r], 1e-12);
      }
    }
  }
  SUBCASE("poisson with a reference level of zeros") {
    const four_level_data d = make_four_level_data(false, 1, 0, 107);
    lm::model_description m;
    m.response("y", lm::named_distrib("poisson"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term({"g2", "g3", "g4"});
    const lm::fitted_model f = lm::fit(m, d.full);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const numbers g2{1.0, 0.0, 0.0}, g3{0.0, 1.0, 0.0}, g4{0.0, 0.0, 1.0};
    lm::data_table grid;
    grid.add_column("g2", numbers(g2));
    grid.add_column("g3", numbers(g3));
    grid.add_column("g4", numbers(g4));
    const labels terms{term_of(f, "intercept"), term_of(f, "g2")};
    std::vector<std::vector<lm::weighted_coefficient>> combinations;
    for (std::size_t r = 0; r < 3; ++r)
      combinations.push_back({of(f, "intercept", 1.0), of(f, "g2", g2[r]), of(f, "g3", g3[r]), of(f, "g4", g4[r])});
    const lm::result_table sum = f.term_sum_table("mu", terms, grid);
    const lm::combination_estimates got = f.linear_combinations(combinations);
    REQUIRE(got.estimates.row_count() == 3);
    for (std::size_t r = 0; r < 3; ++r) {
      check_close("estimate", got.estimates.numbers("estimate")[r], sum.numbers("estimate")[r], 1e-12);
      check_close("standard error", std::sqrt(got.covariance[r * 3 + r]), sum.numbers("standard_error")[r], 1e-12);
    }
  }
}

TEST_CASE("linear combinations: held coefficients, weights of zero and repeated names") {
  const mixed_data d;
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term({"x1", "x2"}).hold("x2", 0.5) + lm::random_term("g");
  const lm::fitted_model f = lm::fit(m, d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::combination_estimates c = f.linear_combinations({
      {of(f, "x1", 1.0)},
      {of(f, "x2", 2.0)},
      {of(f, "x1", 1.0), of(f, "x2", 1.0)},
      {of(f, "x1", 0.25), of(f, "x1", 0.75)},
      {of(f, "x1", 1.0), of(f, "intercept", 0.0)},
      {},
  });
  REQUIRE(c.estimates.row_count() == 6);
  REQUIRE(c.covariance.size() == 36);
  const numbers& est = c.estimates.numbers("estimate");
  const auto cov = [&](std::size_t a, std::size_t b) { return c.covariance[a * 6 + b]; };

  // Held coefficient x2 = 0.5: variance and covariance with x1 are zero.
  CHECK(est[1] == 1.0);
  CHECK(cov(1, 1) == 0.0);
  CHECK(cov(1, 0) == 0.0);
  CHECK(cov(0, 1) == 0.0);
  // Adding a held coefficient leaves the variance unchanged.
  CHECK(cov(2, 2) == cov(0, 0));
  // Repeated names add their weights.
  check_close("repeated name estimate", est[3], est[0], 1e-15);
  CHECK(cov(3, 3) == cov(0, 0));
  CHECK(cov(3, 0) == cov(0, 0));
  // Zero weight is ignored.
  CHECK(est[4] == est[0]);
  CHECK(cov(4, 4) == cov(0, 0));
  CHECK(cov(4, 0) == cov(0, 0));
  // Empty combination has estimate 0 and variance 0.
  CHECK(est[5] == 0.0);
  CHECK(cov(5, 5) == 0.0);
  CHECK(cov(5, 0) == 0.0);

  // No combinations at all gives 0 rows and an empty matrix.
  const lm::combination_estimates none = f.linear_combinations({});
  CHECK(none.estimates.row_count() == 0);
  CHECK(none.covariance.empty());
}

TEST_CASE("linear combinations: names and weights that are refused") {
  const linear_data d(40);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term({"x1", "x2"});
  const lm::fitted_model f = lm::fit(m, d.table);
  const std::string linear = term_of(f, "x1");

  const auto bad_label = error_of([&] { (void)f.linear_combinations({{{"mu", linear, "x9", 1.0}}}); });
  CHECK(bad_label.code() == code::unknown_name);
  CHECK(bad_label.sentence().find("x1") != std::string::npos);
  CHECK(bad_label.sentence().find("x2") != std::string::npos);

  const auto bad_term = error_of([&] { (void)f.linear_combinations({{{"mu", "no_such_term", "x1", 1.0}}}); });
  CHECK(bad_term.code() == code::unknown_name);

  const auto bad_weight =
      error_of([&] { (void)f.linear_combinations({{of(f, "x1", std::numeric_limits<double>::quiet_NaN())}}); });
  CHECK(bad_weight.code() == code::invalid_number);
}
