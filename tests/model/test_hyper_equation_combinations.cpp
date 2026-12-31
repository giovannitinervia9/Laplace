// Covariance and linear combinations with the coefficients of an equation of a hyperparameter.
#include "hyper_equation_fit_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

using namespace hyper_equation_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};

lm::weighted_coefficient of_sd(const std::string& of_term, const std::string& label, double w) {
  return {"", "u", "sd[1]", w, of_term, label};
}

std::string term_of_sd(const lm::fitted_model& f, const std::string& label) {
  return f.hyper_table().text("of_term")[row_of_label(f, label)];
}

lm::weighted_coefficient of_model(const lm::fitted_model& f, std::size_t j, double w) {
  const lm::result_table& t = f.coefficient_table();
  return {t.text("equation")[j], t.text("term")[j], t.text("label")[j], w};
}

}  // namespace

TEST_CASE("coefficients of an equation of a hyperparameter: a sum against the delta method by hand") {
  const grouped_subjects d(11, {0.4, 0.9}, 30, 6, 0.5);
  const lm::fitted_model f = lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const auto& u = f.data().u;
  REQUIRE(u.size() == 3);

  const auto held = [&](const numbers& v) {
    lm::model_description m;
    auto eff = m.effects("u", {.by = "g", .size = 1});
    eff.hyper("sd") = lm::intercept_term().hold(v[0]) + lm::linear_term("in_B").hold(v[1]);
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + eff[1];
    m.parameter("sigma") = lm::intercept_term().hold(v[2]);
    return lm::fit(m, d.table, tight).data().x;
  };

  const std::size_t N = f.data().x.size();
  constexpr double h = 1e-3;
  std::vector<numbers> J(3, numbers(N, 0.0));
  for (std::size_t a = 0; a < 3; ++a) {
    numbers vp = u, vm = u;
    vp[a] += h;
    vm[a] -= h;
    const numbers xp = held(vp);
    const numbers xm = held(vm);
    REQUIRE(xp.size() == N);
    REQUIRE(xm.size() == N);
    for (std::size_t j = 0; j < N; ++j) J[a][j] = (xp[j] - xm[j]) / (2.0 * h);
  }

  const lm::named_covariance P = f.covariance(lm::covariance_kind::conditional);
  const std::size_t np = P.names.row_count();
  const lm::result_table& ct = f.coefficient_table();
  REQUIRE(ct.row_count() == N);
  std::vector<std::size_t> row_in_P(N, np);
  for (std::size_t r = 0; r < np; ++r) {
    const std::string& eq = P.names.text("equation")[r];
    const std::string& tm = P.names.text("term")[r];
    const std::string& lb = P.names.text("label")[r];
    for (std::size_t j = 0; j < N; ++j)
      if (ct.text("equation")[j] == eq && ct.text("term")[j] == tm && ct.text("label")[j] == lb) row_in_P[j] = r;
  }
  const auto P_at = [&](std::size_t j, std::size_t k) {
    return row_in_P[j] < np && row_in_P[k] < np ? P.values[row_in_P[j] * np + row_in_P[k]] : 0.0;
  };
  REQUIRE(f.data().criterion_covariance.size() == 9);
  const auto W = [&](std::size_t a, std::size_t b) { return f.data().criterion_covariance[b * 3 + a]; };

  const std::size_t jx = row_of(ct, {{"equation", "mu"}, {"label", "x"}});
  std::size_t js = N;
  for (std::size_t j = 0; j < N; ++j)
    if (ct.text("label")[j].find("s33") != std::string::npos) {
      js = j;
      break;
    }
  REQUIRE(js < N);

  const std::string t_int = term_of_sd(f, "intercept");
  const std::string t_inB = term_of_sd(f, "in_B");
  const std::vector<lm::weighted_coefficient> s0{of_model(f, jx, 0.7), of_model(f, js, 1.0)};
  const std::vector<lm::weighted_coefficient> s1{of_model(f, js, 2.0), of_sd(t_int, "intercept", 1.5),
                                                 of_sd(t_inB, "in_B", -0.5)};
  const std::vector<lm::weighted_coefficient> s2{of_sd(t_int, "intercept", 1.0), of_sd(t_inB, "in_B", 1.0)};
  const std::vector<lm::weighted_coefficient> s3{of_model(f, jx, 1.0), of_sd(t_int, "intercept", 0.25),
                                                 of_sd(t_int, "intercept", 0.75)};

  const std::vector<std::vector<std::pair<std::size_t, double>>> w_coef{
      {{jx, 0.7}, {js, 1.0}},
      {{js, 2.0}},
      {},
      {{jx, 1.0}},
  };
  const std::vector<numbers> e_u{
      {0.0, 0.0, 0.0},
      {1.5, -0.5, 0.0},
      {1.0, 1.0, 0.0},
      {1.0, 0.0, 0.0},
  };

  constexpr double bound_sum = 1e-6;
  const lm::combination_estimates got = f.linear_combinations({s0, s1, s2, s3});
  REQUIRE(got.estimates.row_count() == 4);
  REQUIRE(got.covariance.size() == 16);

  const numbers& est = ct.numbers("estimate");
  for (std::size_t p = 0; p < 4; ++p) {
    double hand_est = 0.0;
    for (const auto& [j, wj] : w_coef[p]) hand_est += wj * est[j];
    for (std::size_t a = 0; a < 3; ++a) hand_est += e_u[p][a] * u[a];
    check_close("estimate " + std::to_string(p), got.estimates.numbers("estimate")[p], hand_est, 1e-12);
  }

  std::vector<numbers> v(4, numbers(3, 0.0));
  for (std::size_t p = 0; p < 4; ++p)
    for (std::size_t a = 0; a < 3; ++a) {
      v[p][a] = e_u[p][a];
      for (const auto& [j, wj] : w_coef[p]) v[p][a] += wj * J[a][j];
    }

  for (std::size_t p = 0; p < 4; ++p)
    for (std::size_t q = 0; q < 4; ++q) {
      double hand_cov = 0.0;
      for (const auto& [j, wj] : w_coef[p])
        for (const auto& [k, zk] : w_coef[q]) hand_cov += wj * P_at(j, k) * zk;
      for (std::size_t a = 0; a < 3; ++a)
        for (std::size_t b = 0; b < 3; ++b) hand_cov += v[p][a] * W(a, b) * v[q][b];
      check_close("sum " + std::to_string(p) + " with " + std::to_string(q), got.covariance[p * 4 + q], hand_cov,
                  bound_sum);
    }
}

TEST_CASE("coefficients of an equation of a hyperparameter: rows of covariance()") {
  const grouped_subjects d(11, {0.4, 0.9}, 30, 6, 0.5);
  const lm::fitted_model f = lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::named_covariance all = f.covariance(lm::covariance_kind::with_criterion_uncertainty, {}, true);
  const lm::named_covariance plain = f.covariance();
  const lm::named_covariance w = f.criterion_covariance();

  const std::size_t n = plain.names.row_count();
  const std::size_t m = n + 2;
  REQUIRE(all.names.row_count() == m);
  CHECK(std::ranges::none_of(plain.names.columns(), [](const lm::result_column& c) { return c.name == "name"; }));

  for (std::size_t i = 0; i < n; ++i) {
    CHECK(all.names.text("equation")[i] == plain.names.text("equation")[i]);
    CHECK(all.names.text("term")[i] == plain.names.text("term")[i]);
    CHECK(all.names.text("label")[i] == plain.names.text("label")[i]);
    CHECK(all.names.text("name")[i].empty());
    CHECK(all.names.text("of_term")[i].empty());
  }
  const std::string hyper_labels[2] = {"intercept", "in_B"};
  for (std::size_t k = 0; k < 2; ++k) {
    const std::size_t r = n + k;
    CHECK(all.names.text("equation")[r].empty());
    CHECK(all.names.text("term")[r] == "u");
    CHECK(all.names.text("name")[r] == "sd[1]");
    CHECK(all.names.text("label")[r] == hyper_labels[k]);
    CHECK(all.names.text("of_term")[r] == term_of_sd(f, hyper_labels[k]));
  }

  REQUIRE(all.values.size() == m * m);
  REQUIRE(plain.values.size() == n * n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j)
      check_close("plain block", all.values[i * m + j], plain.values[i * n + j], 1e-13);

  const std::size_t nw = w.names.row_count();
  const std::size_t wr[2] = {row_of(w.names, {{"label", "intercept"}}), row_of(w.names, {{"label", "in_B"}})};
  for (std::size_t a = 0; a < 2; ++a)
    for (std::size_t b = 0; b < 2; ++b)
      check_close("hyper block", all.values[(n + a) * m + (n + b)], w.values[wr[a] * nw + wr[b]], 1e-13);

  std::vector<std::vector<lm::weighted_coefficient>> units(m);
  for (std::size_t i = 0; i < n; ++i)
    units[i] = {{all.names.text("equation")[i], all.names.text("term")[i], all.names.text("label")[i], 1.0}};
  for (std::size_t i = n; i < m; ++i)
    units[i] = {{all.names.text("equation")[i], all.names.text("term")[i], all.names.text("name")[i], 1.0,
                 all.names.text("of_term")[i], all.names.text("label")[i]}};

  const lm::combination_estimates comb = f.linear_combinations(units);
  REQUIRE(comb.covariance.size() == m * m);
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < m; ++j) {
      const double a = all.values[i * m + j];
      const double b = comb.covariance[i * m + j];
      if (std::fabs(a) > 1e-12)
        check_close("unit combination", b, a, 1e-10);
      else
        CHECK(std::fabs(b - a) < 1e-12);
    }

  const lm::named_covariance cu = f.covariance(lm::covariance_kind::with_criterion_uncertainty, {"u"}, true);
  REQUIRE(cu.names.row_count() == 62);
  for (std::size_t a = 0; a < 2; ++a)
    for (std::size_t b = 0; b < 2; ++b)
      check_close("u hyper block", cu.values[(60 + a) * 62 + (60 + b)], all.values[(n + a) * m + (n + b)], 1e-13);

  const lm::result_table& ct = f.coefficient_table();
  const std::string term_x = ct.text("term")[row_of(ct, {{"equation", "mu"}, {"label", "x"}})];
  const lm::named_covariance cx = f.covariance(lm::covariance_kind::with_criterion_uncertainty, {term_x}, true);
  CHECK(cx.names.row_count() == 1);
}

TEST_CASE("coefficients of an equation of a hyperparameter: a group without effects") {
  const grouped_subjects d(11, {0.0, 0.8}, 40, 6, 0.5);
  const lm::fitted_model f = lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table);
  const lm::fitted_model g = lm::fit(model_with_sd(lm::linear_term("in_A") + lm::linear_term("in_B")), d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::boundary);
  REQUIRE(g.certificate().state == lm::certificate_state::boundary);

  const lm::weighted_coefficient c = of_sd(term_of_sd(f, "intercept"), "intercept", 1.0);
  const lm::weighted_coefficient diff = of_sd(term_of_sd(f, "in_B"), "in_B", 1.0);
  const std::size_t jx = row_of(f.coefficient_table(), {{"equation", "mu"}, {"label", "x"}});
  const lm::weighted_coefficient wx = of_model(f, jx, 1.0);

  const lm::combination_estimates comb = f.linear_combinations({{c}, {diff}, {c, diff}, {c, diff, wx}, {c, wx}});
  REQUIRE(comb.estimates.row_count() == 5);
  REQUIRE(comb.covariance.size() == 25);

  const double v2 = comb.covariance[2 * 5 + 2];
  const double v3 = comb.covariance[3 * 5 + 3];
  const double se_g = g.hyper_table().numbers("free_standard_error")[row_of_label(g, "in_B")];
  CHECK(v2 > 0.0);
  check_close("variance of c + d", v2, se_g * se_g, 1e-5);
  CHECK(std::isfinite(v3));
  CHECK(v3 > 0.0);
  CHECK(std::isfinite(comb.covariance[2 * 5 + 3]));
  CHECK(std::isfinite(comb.covariance[3 * 5 + 2]));

  for (const std::size_t r : {std::size_t{0}, std::size_t{1}, std::size_t{4}})
    for (std::size_t col = 0; col < 5; ++col) CHECK(std::isnan(comb.covariance[r * 5 + col]));

  const lm::named_covariance cov = f.covariance(lm::covariance_kind::with_criterion_uncertainty, {}, true);
  const std::size_t m = cov.names.row_count();
  REQUIRE(m >= 2);
  CHECK(std::isnan(cov.values[(m - 2) * m + (m - 2)]));
  CHECK(std::isnan(cov.values[(m - 1) * m + (m - 1)]));
}

TEST_CASE("coefficients of an equation of a hyperparameter: held, and refused") {
  const grouped_subjects d(11, {0.4, 0.9}, 30, 6, 0.5);
  const lm::fitted_model f =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B").hold(0.5)), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const std::string t_int = term_of_sd(f, "intercept");
  const std::string t_inB = term_of_sd(f, "in_B");
  const lm::weighted_coefficient c = of_sd(t_int, "intercept", 1.0);
  const lm::weighted_coefficient d2 = of_sd(t_inB, "in_B", 2.0);
  const double u0 = f.hyper_table().numbers("free_estimate")[row_of_label(f, "intercept")];

  const lm::combination_estimates got = f.linear_combinations({{d2}, {c}, {c, d2}});
  REQUIRE(got.estimates.row_count() == 3);
  REQUIRE(got.covariance.size() == 9);
  const numbers& est = got.estimates.numbers("estimate");
  check_close("held estimate", est[0], 1.0, 1e-12);
  check_close("free estimate", est[1], u0, 1e-12);
  check_close("sum estimate", est[2], u0 + 1.0, 1e-12);

  const double V = got.covariance[1 * 3 + 1];
  CHECK(got.covariance[0 * 3 + 0] == 0.0);
  CHECK(V > 0.0);
  check_close("sum variance", got.covariance[2 * 3 + 2], V, 1e-13);

  const lm::named_covariance plain = f.covariance();
  const lm::named_covariance all = f.covariance(lm::covariance_kind::with_criterion_uncertainty, {}, true);
  CHECK(all.names.row_count() == plain.names.row_count() + 1);

  const auto cond_comb = error_of([&] { (void)f.linear_combinations({{c}}, lm::covariance_kind::conditional); });
  CHECK(cond_comb.code() == code::not_applicable);
  const auto cond_cov = error_of([&] { (void)f.covariance(lm::covariance_kind::conditional, {}, true); });
  CHECK(cond_cov.code() == code::not_applicable);

  const auto bad_label = error_of([&] { (void)f.linear_combinations({{of_sd(t_inB, "x9", 1.0)}}); });
  CHECK(bad_label.code() == code::unknown_name);
  CHECK(std::string(bad_label.what()).find("in_B") != std::string::npos);

  const auto no_label = error_of([&] { (void)f.linear_combinations({{{"", "u", "sd[1]", 1.0, t_inB, ""}}}); });
  CHECK(no_label.code() == code::unknown_name);

  const auto bad_term = error_of([&] { (void)f.linear_combinations({{{"", "v", "sd[1]", 1.0, t_inB, "in_B"}}}); });
  CHECK(bad_term.code() == code::unknown_name);
}
