// fit() with a full break-point model (block effects, slope and jump change, subject covariate in position) against
// the engine solver run by hand, and with an unused level of the grouping.
#include "on_device.hpp"
#include "fit_common.hpp"

#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/model/register_break_point.hpp>
#include <laplace/pdmat/diagonal.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

struct full_data {
  static constexpr int subjects = 20, rows = 12;
  numbers y, z, w, w_subject;
  std::vector<int> subject;

  full_data() {
    et::rng r(301);
    const std::size_t n = static_cast<std::size_t>(subjects * rows);
    y.reserve(n);
    z.reserve(n);
    w.reserve(n);
    w_subject.reserve(static_cast<std::size_t>(subjects));
    subject.reserve(n);
    for (int g = 0; g < subjects; ++g) {
      const double wg = r.unif() - 0.5;
      w_subject.push_back(wg);
      const double level = 1.0 + 0.5 * r.norm();
      const double jump = 1.2 + 0.3 * r.norm();
      const double psi = 5.0 + wg + 0.8 * r.norm();
      for (int j = 0; j < rows; ++j) {
        const double zj = 10.0 * (static_cast<double>(j) + r.unif()) / static_cast<double>(rows);
        const double mu = level + 0.2 * zj + 0.5 * std::max(zj - psi, 0.0) + (zj > psi ? jump : 0.0);
        y.push_back(mu + 0.4 * r.norm());
        z.push_back(zj);
        w.push_back(wg);
        subject.push_back(g);
      }
    }
  }

  lm::data_table table(bool with_empty_level = false) const {
    lm::data_table t;
    numbers yc = y, zc = z, wc = w;
    std::vector<int> id;
    id.reserve(subject.size());
    labels names;
    if (with_empty_level) {
      names.push_back("s1");
      names.push_back("none");
      for (int g = 2; g <= subjects; ++g) names.push_back("s" + std::to_string(g));
      for (const int g : subject) id.push_back(g == 0 ? 0 : g + 1);
    } else {
      for (int g = 1; g <= subjects; ++g) names.push_back("s" + std::to_string(g));
      id = subject;
    }
    t.add_column("y", std::move(yc));
    t.add_column("z", std::move(zc));
    t.add_column("w", std::move(wc));
    t.add_factor("id", std::move(id), std::move(names));
    return t;
  }
};

// `on_criterion`: the slope of the position does not enter the integral of the restricted likelihood
lm::model_description full_model(bool on_criterion = false) {
  auto slope = lm::linear_term("w");
  if (on_criterion) slope.role(lm::coordinate_role::on_criterion);
  lm::model_description m;
  auto u = m.effects("u", {.by = "id", .size = 3});
  u.law(lm::mvgaussian_distrib(lm::diagonal_structure()));
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("z") + u[1] +
                      lm::break_point_term("z", {.kind = lm::slope_and_jump_change})
                          .change(lm::intercept_term())
                          .jump(lm::intercept_term() + u[2])
                          .position(lm::intercept_term() + slope + u[3]);
  return m;
}

lm::fit_options twin_options() {
  lm::fit_options o;
  o.starts = {{"", "u", "sd[1]", 0.5},
              {"", "u", "sd[2]", 0.3},
              {"", "u", "sd[3]", 0.8},
              {"mu", "intercept", "intercept", 1.0},
              {"mu", "linear(z)", "z", 0.2},
              {"sigma", "intercept", "intercept", std::log(0.4)},
              {"mu.change[1]", "intercept", "intercept", 0.5},
              {"mu.jump[1]", "intercept", "intercept", 1.2},
              {"mu.position[1]", "intercept", "intercept", 5.0},
              {"mu.position[1]", "linear(w)", "w", 1.0}};
  o.break_points = lm::break_point_fit_settings{.points = 256, .max_points = 256, .tolerance = 0.5};
  return o;
}

}  // namespace

TEST_CASE("fit: full break-point model matches the engine solver run by hand" * doctest::skip(on_device)) {
  const full_data d;
  const lm::model_description desc = full_model();
  const lm::fit_options opt = twin_options();
  const lm::fitted_model f = lm::fit(desc, d.table(), opt);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  // The same model built by hand for the engine's break-point solver.
  le::row_model_spec s;
  s.n_predictors = 2;
  s.n_global = 7;
  s.n_groups = full_data::subjects;
  s.group_width = 3;
  s.y = d.y;
  s.group = d.subject;
  const numbers one(d.y.size(), 1.0);
  s.design = {le::design_column(0, one, 0), le::design_column(0, d.z, 1), le::design_column(1, one, 2),
              le::design_group_effect(s, 0, one, 0)};
  s.nodes = {et::link_node(1)};
  s.param_value = {0, 2};
  const le::row_model model = with_compiled_law(s, lm::named_distrib("gaussian1"));

  le::break_point_term term;
  term.predictor = 0;
  term.kind = le::break_point_kind::slope_and_jump;
  term.n_break_points = 1;
  term.z = d.z;
  term.group_effect = {-1, 1, 2};
  term.constants = {{0, 3, {}}, {1, 4, {}}, {2, 5, {}}, {2, 6, d.w_subject}};

  using mvg = laplace::distrib::mvgaussian1_distrib<laplace::pdmat::diagonal_pdmat>;
  std::vector<std::vector<int>> columns;
  for (int g = 0; g < full_data::subjects; ++g)
    columns.push_back({s.n_global + 3 * g, s.n_global + 3 * g + 1, s.n_global + 3 * g + 2});

  lm::break_point_problem p;
  p.model = &model;
  p.terms = {term};
  p.penalties = {le::make_penalty_term(laplace::penalty::distrib_penalty<mvg>{mvg(laplace::pdmat::diagonal_pdmat(3))},
                                       columns, {0, 1, 2})};
  p.hyperparameters = std::vector<le::penalty_hyperparameter>(3);
  p.integration.n_points = 256;
  p.starts = {{std::log(0.5), std::log(0.3), std::log(0.8), 1.0, 0.2, std::log(0.4), 0.5, 1.2, 5.0, 1.0}};
  p.fit.criterion = le::break_point_criterion::maximum_likelihood;
  p.fit.search_points = 256;
  p.fit.first_points = 256;
  p.fit.last_points = 256;
  p.fit.max_points = 256;
  p.fit.tolerance = 0.5;
  p.fit.level_intervals = true;
  p.fit.interval = {le::lrt_statistic{}, 0.95, 30};

  const lm::break_point_solver solver = lm::find_break_point_solver("gaussian1");
  REQUIRE(solver != nullptr);
  const lm::break_point_solution hand = solver(p);
  REQUIRE(hand.fit.converged);

  // Estimates, standard errors, log-likelihood and interval ends.
  const lm::result_table& hyp = f.hyper_table();
  const lm::result_table& coefs = f.coefficient_table();
  REQUIRE(hyp.row_count() == 3);
  REQUIRE(coefs.row_count() == 7 + 3 * full_data::subjects);  // the effects by subject follow the 7 shared ones
  for (std::size_t k = 0; k < 3; ++k) {
    check_close("hyper free estimate " + std::to_string(k), hyp.numbers("free_estimate")[k], hand.fit.estimate[k], 1e-12);
    check_close("hyper free se " + std::to_string(k), hyp.numbers("free_standard_error")[k], hand.fit.standard_error[k],
                1e-12);
  }
  for (std::size_t c = 0; c < 7; ++c) {
    check_close("coef estimate " + std::to_string(c), coefs.numbers("estimate")[c], hand.fit.estimate[3 + c], 1e-12);
    check_close("coef se " + std::to_string(c), coefs.numbers("standard_error")[c], hand.fit.standard_error[3 + c], 1e-12);
  }
  check_close("log-likelihood", f.log_likelihood().value, hand.fit.log_likelihood, 1e-12);

  const lm::result_table& bp = f.break_point_table();
  REQUIRE(hand.fit.levels.size() == 1);
  check_close("interval lower", bp.numbers("lower")[0], hand.fit.levels[0].lower.value, 1e-12);
  check_close("interval upper", bp.numbers("upper")[0], hand.fit.levels[0].upper.value, 1e-12);
  check_close("interval se", bp.numbers("standard_error")[0], hand.fit.levels[0].standard_error, 1e-12);
  check_close("average position", bp.numbers("position")[0], hand.fit.levels[0].estimate, 1e-12);
  CHECK(bp.text("note")[0].starts_with("The average over the subjects, whose positions depend on explanatory variables"));

  // Subject moments and row predictors computed from them.
  const lm::result_table& sb = f.subject_break_points();
  const lm::result_table eff = f.effect_table();
  REQUIRE(hand.moments.size() == static_cast<std::size_t>(full_data::subjects));
  int idx_level = -1, idx_change = -1, idx_jump = -1, idx_pos = -1;
  for (std::size_t e = 0; e < hand.effects.size(); ++e) {
    if (hand.effects[e].column == 0) idx_level = static_cast<int>(e);
    if (hand.effects[e].term == 0 && hand.effects[e].effect == 0) idx_change = static_cast<int>(e);
    if (hand.effects[e].term == 0 && hand.effects[e].effect == 1) idx_jump = static_cast<int>(e);
    if (hand.effects[e].term == 0 && hand.effects[e].effect == 2) idx_pos = static_cast<int>(e);
  }
  REQUIRE(idx_level >= 0);
  REQUIRE(idx_change >= 0);
  REQUIRE(idx_jump >= 0);
  REQUIRE(idx_pos >= 0);
  const auto sd_of = [](const le::break_point_effect_moments& m, int e) {
    const auto ue = static_cast<std::size_t>(e);
    return std::sqrt(m.covariance[ue * (ue + 1) / 2 + ue]);
  };
  for (std::size_t g = 0; g < static_cast<std::size_t>(full_data::subjects); ++g) {
    const le::break_point_effect_moments& m = hand.moments[g];
    check_close("change " + std::to_string(g), sb.numbers("change")[g], m.mean[static_cast<std::size_t>(idx_change)], 1e-12);
    check_close("change sd " + std::to_string(g), sb.numbers("change_standard_deviation")[g], sd_of(m, idx_change), 1e-12);
    check_close("jump " + std::to_string(g), sb.numbers("jump")[g], m.mean[static_cast<std::size_t>(idx_jump)], 1e-12);
    check_close("jump sd " + std::to_string(g), sb.numbers("jump_standard_deviation")[g], sd_of(m, idx_jump), 1e-12);
    check_close("position " + std::to_string(g), sb.numbers("position")[g], m.mean[static_cast<std::size_t>(idx_pos)], 1e-12);
    check_close("position sd " + std::to_string(g), sb.numbers("position_standard_deviation")[g], sd_of(m, idx_pos), 1e-12);
    check_close("level effect " + std::to_string(g), eff.numbers("estimate")[3 * g],
                m.mean[static_cast<std::size_t>(idx_level)] - m.constant[static_cast<std::size_t>(idx_level)], 1e-12);
    for (const int e : {idx_level, idx_jump, idx_pos}) {
      const auto column = static_cast<std::size_t>(hand.effects[static_cast<std::size_t>(e)].column);
      check_close("effect sd " + std::to_string(g) + " of column " + std::to_string(column),
                  eff.numbers("standard_error")[3 * g + column], sd_of(m, e), 1e-12);
    }
  }

  const lm::result_table& rows = f.row_table();
  const double b0 = hand.fit.estimate[3], b1 = hand.fit.estimate[4];
  for (std::size_t i = 0; i < d.y.size(); ++i) {
    const auto g = static_cast<std::size_t>(d.subject[i]);
    const le::break_point_effect_moments& m = hand.moments[g];
    const double u1 = m.mean[static_cast<std::size_t>(idx_level)] - m.constant[static_cast<std::size_t>(idx_level)];
    const double chg = m.mean[static_cast<std::size_t>(idx_change)];
    const double jmp = m.mean[static_cast<std::size_t>(idx_jump)];
    const double psi = m.mean[static_cast<std::size_t>(idx_pos)];
    const double mu_hand = b0 + b1 * d.z[i] + u1 + chg * std::max(d.z[i] - psi, 0.0) + (d.z[i] > psi ? jmp : 0.0);
    check_close("row mu " + std::to_string(i), rows.numbers("mu")[i], mu_hand, 1e-14);
  }

  // by restricted likelihood, with the slope of the position on the criterion
  lm::fit_options asked = opt;
  asked.method = lm::fit_method::marginal_laplace;
  const lm::fitted_model r = lm::fit(full_model(true), d.table(), asked);
  CAPTURE(r.certificate().reason);
  REQUIRE(r.certificate().state == lm::certificate_state::converged);
  p.fit.criterion = le::break_point_criterion::restricted_likelihood;
  p.fit.on_criterion = {6};
  const lm::break_point_solution by_hand = solver(p);
  REQUIRE(by_hand.fit.converged);
  REQUIRE(by_hand.fit.integrated == std::vector<int>{0, 1, 3, 4, 5});
  check_close("restricted log-likelihood", r.log_likelihood().value, by_hand.fit.criterion_value, 1e-12);
  for (std::size_t c = 0; c < 7; ++c) {
    check_close("restricted coef " + std::to_string(c), r.coefficient_table().numbers("estimate")[c], by_hand.fit.estimate[3 + c], 1e-12);
    check_close("restricted coef se " + std::to_string(c), r.coefficient_table().numbers("standard_error")[c],
                by_hand.fit.standard_error[3 + c], 1e-12);
    CHECK(r.coefficient_table().text("role")[c] == (c == 2 || c == 6 ? "on_criterion" : "integrated"));
  }
  check_close("its error", r.certificate().break_points->laplace_error, by_hand.fit.laplace_error, 1e-12);
}

TEST_CASE("fit: break-point model drops an unused level of the grouping" * doctest::skip(on_device)) {
  const full_data d;
  const lm::model_description desc = full_model();
  const lm::fit_options opt = twin_options();
  const lm::fitted_model f = lm::fit(desc, d.table(false), opt);
  const lm::fitted_model f2 = lm::fit(desc, d.table(true), opt);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  REQUIRE(f2.certificate().state == lm::certificate_state::converged);

  CHECK(f2.log_likelihood().value == f.log_likelihood().value);
  CHECK(f2.coefficient_table().numbers("estimate") == f.coefficient_table().numbers("estimate"));
  CHECK(f2.hyper_table().numbers("estimate") == f.hyper_table().numbers("estimate"));
  for (const std::string column : {"position", "standard_error", "lower", "upper"})
    CHECK(f2.break_point_table().numbers(column) == f.break_point_table().numbers(column));

  const lm::result_table eff2 = f2.effect_table();
  for (const std::string& level : eff2.text("level")) CHECK(level != "none");
  const bool mentions_none = std::ranges::any_of(
      f2.lowering_decisions(), [](const lm::lowering_decision& dec) { return dec.text.find("none") != std::string::npos; });
  CHECK(mentions_none);
}
