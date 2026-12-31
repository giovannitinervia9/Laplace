// Tests of the positive effects formula node (src/model/positive_effects.hpp): direct program
// evaluation, linearity declarations, refusals, and marginal criterion and fit equivalence.

#include <doctest/doctest.h>

#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/row_model.hpp>
#include <laplace/formula/evaluate.hpp>
#ifdef LAPLACE_TEST_HAS_FORMULA
#include <laplace/formula/compile_formula.hpp>
#endif

#include "../../src/model/positive_effects.hpp"
#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace positive_effects_test {

namespace le = laplace::engine;
namespace lf = laplace::formula;
namespace lm = laplace::model;
namespace lo = laplace::optimizers;
using namespace engine_test;

namespace {

lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("v", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}

double relative_diff(const std::vector<double>& u, const std::vector<double>& v) {
  if (u.size() != v.size()) return std::numeric_limits<double>::infinity();
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < u.size(); ++i) {
    const double diff = std::abs(u[i] - v[i]);
    if (!std::isfinite(diff) || !std::isfinite(v[i])) return std::numeric_limits<double>::infinity();
    num = std::max(num, diff);
    den = std::max(den, std::abs(v[i]));
  }
  if (num == 0.0 && den == 0.0) return 0.0;
  if (den == 0.0) return std::numeric_limits<double>::infinity();
  return num / den;
}

#ifdef LAPLACE_TEST_HAS_FORMULA
std::vector<double> evaluate_host(const lf::formula_program& prog, const std::vector<double>& params,
                                  const std::vector<double>& data) {
  std::vector<double> slots(static_cast<std::size_t>(prog.n_slots), 0.0);
  const int nc = static_cast<int>(prog.constants.size());
  for (int i = 0; i < nc; ++i) slots[static_cast<std::size_t>(i)] = prog.constants[static_cast<std::size_t>(i)];
  for (int q = 0; q < prog.n_data; ++q) slots[static_cast<std::size_t>(nc + q)] = data[static_cast<std::size_t>(q)];
  for (int j = 0; j < prog.n_params; ++j)
    slots[static_cast<std::size_t>(nc + prog.n_data + j)] = params[static_cast<std::size_t>(j)];
  lf::evaluate_formula_instructions(prog.instructions.data(), static_cast<int>(prog.instructions.size()),
                                    slots.data());
  std::vector<double> out(prog.outputs.size());
  for (std::size_t q = 0; q < prog.outputs.size(); ++q)
    out[q] = slots[static_cast<std::size_t>(prog.outputs[q].slot)];
  return out;
}
#endif

// Gaussian response with one positive group effect:
//   y = 1 + 0.5 x + exp(m0 + b_g) + 0.4 norm,  m0 = 0.3,  b_g ~ N(0, 0.5^2),  x ~ U[-1, 1].
// Coordinates: 0 c, 1 slope, 2 m, 3 log sigma, then b_0 .. b_{G-1}.
le::row_model_spec effects_spec(int n, int G, std::uint64_t seed, bool centred, bool use_text) {
  rng r(seed);
  le::row_model_spec m;
  m.n_predictors = centred ? 4 : 3;
  m.distrib = GAUSS;
  m.n_global = 4;
  m.n_groups = G;
  m.group_width = 1;

  std::vector<double> x(static_cast<std::size_t>(n));
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  std::vector<double> b(static_cast<std::size_t>(G));
  for (int g = 0; g < G; ++g) b[static_cast<std::size_t>(g)] = 0.5 * r.norm();

  constexpr double m0 = 0.3;
  m.group.resize(static_cast<std::size_t>(n));
  m.y.resize(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const auto ui = static_cast<std::size_t>(i);
    x[ui] = -1.0 + 2.0 * r.unif();
    m.group[ui] = static_cast<int>(r.next() % static_cast<std::uint64_t>(G));
    const double mu = 1.0 + 0.5 * x[ui] + std::exp(m0 + b[static_cast<std::size_t>(m.group[ui])]);
    m.y[ui] = mu + 0.4 * r.norm();
  }

  m.design.push_back(le::design_column(0, one, 0));
  m.design.push_back(le::design_column(0, x, 1));
  m.design.push_back(le::design_group_effect(m, 1, one, 0));

  int log_sigma_pred = 0;
  std::vector<lm::positive_effect_values> eff;
  if (centred) {
    m.design.push_back(le::design_column(2, one, 2));
    m.design.push_back(le::design_column(3, one, 3));
    log_sigma_pred = 3;
    eff.push_back(lm::positive_effect_values{1, 2, -1});
  } else {
    m.design.push_back(le::design_column(1, one, 2));
    m.design.push_back(le::design_column(2, one, 3));
    log_sigma_pred = 2;
    eff.push_back(lm::positive_effect_values{1, -1, -1});
  }

  int mu_val = -1;
  if (use_text) {
#ifdef LAPLACE_TEST_HAS_FORMULA
    le::row_model_spec tmp;
    tmp.n_predictors = m.n_predictors;
    lm::add_positive_effects_node(tmp, 0, eff);
    const auto& f = tmp.formulas[0];
    std::vector<std::pair<std::string, int>> params;
    for (std::size_t j = 0; j < f.param_names.size(); ++j) params.emplace_back(f.param_names[j], f.input[j]);
    std::vector<std::pair<std::string, int>> data;
    for (std::size_t q = 0; q < f.data_names.size(); ++q) data.emplace_back(f.data_names[q], f.data_column[q]);
    mu_val = le::add_formula_node(m, f.text, params, data);
#else
    throw std::logic_error("effects_spec: use_text requires LAPLACE_TEST_HAS_FORMULA");
#endif
  } else {
    mu_val = lm::add_positive_effects_node(m, 0, eff);
  }

  m.nodes.push_back(link_node(log_sigma_pred));
  const int sigma_val = m.n_predictors + static_cast<int>(m.nodes.size()) - 1;
  m.param_value = {mu_val, sigma_val};
  return m;
}

void unpack_vgc(const lo::optimizer_vector& g, const lo::dense_curvature_matrix& H, std::vector<double>& gv,
                std::vector<double>& hv) {
  const int A = static_cast<int>(g.extent(0));
  gv.resize(static_cast<std::size_t>(A));
  hv.resize(static_cast<std::size_t>(A * A));
  for (int a = 0; a < A; ++a) {
    gv[static_cast<std::size_t>(a)] = g(a);
    for (int b = 0; b < A; ++b) hv[static_cast<std::size_t>(a * A + b)] = H(a, b);
  }
}

}  // namespace

#ifdef LAPLACE_TEST_HAS_FORMULA
TEST_CASE("positive effects: the program against the compiled text") {
  struct effect_case {
    const char* name;
    std::vector<lm::positive_effect_values> effects;
  };
  const std::vector<effect_case> cases = {
      {"plain_col", {{1, -1, 0}}},
      {"plain", {{1, -1, -1}}},
      {"centred_col", {{2, 1, 0}}},
      {"centred", {{2, 1, -1}}},
      {"mixed", {{1, -1, 0}, {3, 2, -1}, {4, -1, -1}}},
      {"seven_plain",
       {{1, -1, 0}, {2, -1, -1}, {3, -1, 1}, {4, -1, -1}, {5, -1, 2}, {6, -1, -1}, {7, -1, 3}}},
      {"three_centred", {{2, 1, -1}, {4, 3, 0}, {6, 5, -1}}},
  };

  rng r(42u);
  double overall_max_rel = 0.0;

  for (const auto& tc : cases) {
    le::row_model_spec empty;
    lm::add_positive_effects_node(empty, 0, tc.effects);
    const auto& f = empty.formulas[0];

    std::vector<int> b_indices;
    int p = 1;
    for (const auto& e : tc.effects) {
      if (e.log_mean >= 0) ++p;
      b_indices.push_back(p++);
    }
    const int n_params = static_cast<int>(f.param_names.size());
    const int n_data = static_cast<int>(f.data_names.size());

    std::vector<std::vector<double>> pts_p(200, std::vector<double>(static_cast<std::size_t>(n_params)));
    std::vector<std::vector<double>> pts_d(200, std::vector<double>(static_cast<std::size_t>(n_data)));
    for (int i = 0; i < 200; ++i) {
      for (int j = 0; j < n_params; ++j)
        pts_p[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = -3.0 + 6.0 * r.unif();
      for (int q = 0; q < n_data; ++q)
        pts_d[static_cast<std::size_t>(i)][static_cast<std::size_t>(q)] = -3.0 + 6.0 * r.unif();
      if (i >= 180 && i < 190) {
        for (int bi : b_indices) pts_p[static_cast<std::size_t>(i)][static_cast<std::size_t>(bi)] = -40.0;
      } else if (i >= 190) {
        for (int bi : b_indices) pts_p[static_cast<std::size_t>(i)][static_cast<std::size_t>(bi)] = -800.0;
      }
    }

    for (int K = 0; K <= 5; ++K) {
      const lf::formula_program prog_node = K <= 4 ? f.program[static_cast<std::size_t>(K)] : f.compile(K);
      const lf::formula_program prog_text = lf::compile_formula(f.text, f.param_names, f.data_names, K);

      INFO(std::string(tc.name), " order ", K);
      REQUIRE(prog_node.outputs.size() == prog_text.outputs.size());
      for (std::size_t q = 0; q < prog_node.outputs.size(); ++q) {
        CHECK(prog_node.outputs[q].order == prog_text.outputs[q].order);
        CHECK(prog_node.outputs[q].position == prog_text.outputs[q].position);
      }

      double case_max_rel = 0.0;
      for (int i = 0; i < 200; ++i) {
        const auto out_node =
            evaluate_host(prog_node, pts_p[static_cast<std::size_t>(i)], pts_d[static_cast<std::size_t>(i)]);
        const auto out_text =
            evaluate_host(prog_text, pts_p[static_cast<std::size_t>(i)], pts_d[static_cast<std::size_t>(i)]);
        for (std::size_t q = 0; q < out_node.size(); ++q) {
          REQUIRE(std::isfinite(out_node[q]));
          REQUIRE(std::isfinite(out_text[q]));
          const double rel = std::abs(out_node[q] - out_text[q]) / std::max(1e-300, std::abs(out_text[q]));
          case_max_rel = std::max(case_max_rel, rel);
        }
      }
      overall_max_rel = std::max(overall_max_rel, case_max_rel);
      CHECK(case_max_rel <= 6e-14);
    }
  }
  std::printf("MEASURE program_vs_text max_rel %.3e\n", overall_max_rel);
}
#endif

TEST_CASE("positive effects: a linear reading of the rest") {
  le::row_model_spec s;
  s.n_predictors = 5;
  const std::vector<lm::positive_effect_values> effects = {{1, -1, 0}, {3, 2, -1}, {4, -1, -1}};
  lm::add_positive_effects_node(s, 0, effects);
  const auto& f = s.formulas[0];
  REQUIRE(f.input.size() == 5);
  CHECK(le::declare_formula_input(f, 0).linearity == le::node_linearity::linear);
  for (int j = 1; j < static_cast<int>(f.input.size()); ++j) {
    CHECK(le::declare_formula_input(f, j).linearity == le::node_linearity::nonlinear);
  }
}

TEST_CASE("positive effects: refusals") {
  const std::vector<lm::positive_effect_values> one_plain = {{1, -1, -1}};
  const std::vector<lm::positive_effect_values> eight_plain(8, lm::positive_effect_values{1, -1, -1});

  CHECK_THROWS_AS(lm::positive_effects_program(one_plain, 6), std::invalid_argument);
  CHECK_THROWS_AS(lm::positive_effects_program(one_plain, -1), std::invalid_argument);
  CHECK_THROWS_AS(lm::positive_effects_program({}, 2), std::invalid_argument);
  CHECK_THROWS_AS(lm::positive_effects_program(eight_plain, 2), std::invalid_argument);

  le::row_model_spec s;
  CHECK_THROWS_AS(lm::add_positive_effects_node(s, 0, {}), std::invalid_argument);
  CHECK_THROWS_AS(lm::add_positive_effects_node(s, 0, eight_plain), std::invalid_argument);
}

#ifdef LAPLACE_TEST_HAS_FORMULA
TEST_CASE("positive effects: the criterion equals that of the formula") {
  constexpr int n = 240;
  constexpr int G = 20;
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
  const std::vector<int> outer_coords = {2, 3};
  const std::vector<double> u0 = {std::log(0.5), 0.3, std::log(0.4)};
  const int A = static_cast<int>(u0.size());

  const std::pair<const char*, bool> forms[] = {{"plain", false}, {"centred", true}};
  for (const auto& [tag, centred] : forms) {
    const le::row_model_spec s_node = effects_spec(n, G, 101u, centred, false);
    const le::row_model_spec s_text = effects_spec(n, G, 101u, centred, true);
    const le::row_model m_node = le::build_row_model(s_node, 2, 7);
    const le::row_model m_text = le::build_row_model(s_text, 2, 7);

    const std::vector<le::penalty_term> pen_node = {group_gaussian_prior(s_node, 0, 0, 0.5)};
    const std::vector<le::penalty_term> pen_text = {group_gaussian_prior(s_text, 0, 0, 0.5)};

    std::vector<double> x0(static_cast<std::size_t>(4 + G), 0.0);
    x0[0] = centred ? 1.0 + std::exp(0.3) : 1.0;
    x0[1] = 0.5;
    x0[2] = 0.3;
    x0[3] = std::log(0.4);

    le::laplace_marginal_criterion<engine_distribs> c_node(m_node, pen_node, hyper, outer_coords, {}, x0, tight());
    le::laplace_marginal_criterion<engine_distribs> c_text(m_text, pen_text, hyper, outer_coords, {}, x0, tight());

    lo::optimizer_vector g_node("gn", A), g_text("gt", A);
    lo::dense_curvature_matrix H_node("Hn", A, A), H_text("Ht", A, A);
    const double v_node = c_node.value_gradient_curvature(vec(u0), g_node, H_node);
    const double v_text = c_text.value_gradient_curvature(vec(u0), g_text, H_text);
    REQUIRE(std::isfinite(v_node));
    REQUIRE(std::isfinite(v_text));

    std::vector<double> gv_node, hv_node, gv_text, hv_text;
    unpack_vgc(g_node, H_node, gv_node, hv_node);
    unpack_vgc(g_text, H_text, gv_text, hv_text);

    const double err_v = relative_diff({v_node}, {v_text});
    const double err_g = relative_diff(gv_node, gv_text);
    const double err_h = relative_diff(hv_node, hv_text);
    std::printf("MEASURE criterion_%s value %.3e\n", tag, err_v);
    std::printf("MEASURE criterion_%s grad %.3e\n", tag, err_g);
    std::printf("MEASURE criterion_%s hess %.3e\n", tag, err_h);
    INFO(std::string(tag));
    CHECK(err_v <= 1e-14);
    CHECK(err_g <= 1e-14);
    CHECK(err_h <= 1e-14);

    lo::newton_optimizer<> outer;
    outer.stop_rule.tolerance = 1e-12;
    le::laplace_marginal_criterion<engine_distribs> cf_node(m_node, pen_node, hyper, outer_coords, {}, x0, tight());
    le::laplace_marginal_criterion<engine_distribs> cf_text(m_text, pen_text, hyper, outer_coords, {}, x0, tight());
    const le::marginal_fit_report r_node = le::fit_marginal(cf_node, vec(u0), outer);
    const le::marginal_fit_report r_text = le::fit_marginal(cf_text, vec(u0), outer);
    CHECK(lo::optimizer_succeeded(r_node.optimizer.status));
    CHECK(lo::optimizer_succeeded(r_text.optimizer.status));

    std::vector<double> opt_node(static_cast<std::size_t>(A)), opt_text(static_cast<std::size_t>(A));
    for (int a = 0; a < A; ++a) {
      opt_node[static_cast<std::size_t>(a)] = r_node.optimizer.point(a);
      opt_text[static_cast<std::size_t>(a)] = r_text.optimizer.point(a);
    }
    const double err_opt = relative_diff(opt_node, opt_text);
    const double err_crit = relative_diff({r_node.optimizer.value}, {r_text.optimizer.value});
    std::printf("MEASURE fit_%s opt %.3e\n", tag, err_opt);
    std::printf("MEASURE fit_%s crit %.3e\n", tag, err_crit);
    CHECK(err_opt <= 1e-12);
    CHECK(err_crit <= 1e-12);
  }
}
#endif

TEST_CASE("positive effects: plain and centred are one model") {
  constexpr int n = 240;
  constexpr int G = 20;
  const le::row_model_spec s_plain = effects_spec(n, G, 202u, false, false);
  const le::row_model_spec s_cent = effects_spec(n, G, 202u, true, false);
  const le::row_model m_plain = le::build_row_model(s_plain, 2, 7);
  const le::row_model m_cent = le::build_row_model(s_cent, 2, 7);

  const std::vector<le::penalty_term> pen_plain = {group_gaussian_prior(s_plain, 0, 0, 0.5)};
  const std::vector<le::penalty_term> pen_cent = {group_gaussian_prior(s_cent, 0, 0, 0.5)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};

  std::vector<double> x0_plain(static_cast<std::size_t>(4 + G), 0.0);
  x0_plain[0] = 1.0;
  x0_plain[1] = 0.5;
  x0_plain[2] = 0.3;
  x0_plain[3] = std::log(0.4);
  std::vector<double> x0_cent = x0_plain;
  x0_cent[0] = 1.0 + std::exp(0.3);

  // Restricted likelihood: c and slope integrated out, outer coordinates {2, 3}.
  const std::vector<int> outer_reml = {2, 3};
  const std::vector<std::vector<double>> pts = {
      {std::log(0.5), 0.3, std::log(0.4)},
      {std::log(0.8), 0.0, std::log(0.6)},
      {std::log(0.3), 0.7, std::log(0.3)},
      {std::log(1.1), -0.4, std::log(0.5)},
      {std::log(0.4), 0.5, std::log(0.8)},
  };

  const int A = 3;
  double max_err_v = 0.0;
  double max_err_g = 0.0;
  double max_err_h = 0.0;
  for (std::size_t p = 0; p < pts.size(); ++p) {
    le::laplace_marginal_criterion<engine_distribs> cp(m_plain, pen_plain, hyper, outer_reml, {}, x0_plain, tight());
    le::laplace_marginal_criterion<engine_distribs> cc(m_cent, pen_cent, hyper, outer_reml, {}, x0_cent, tight());
    lo::optimizer_vector gp("gp", A), gc("gc", A);
    lo::dense_curvature_matrix Hp("Hp", A, A), Hc("Hc", A, A);
    const double vp = cp.value_gradient_curvature(vec(pts[p]), gp, Hp);
    const double vc = cc.value_gradient_curvature(vec(pts[p]), gc, Hc);
    REQUIRE(std::isfinite(vp));
    REQUIRE(std::isfinite(vc));

    std::vector<double> gvp, hvp, gvc, hvc;
    unpack_vgc(gp, Hp, gvp, hvp);
    unpack_vgc(gc, Hc, gvc, hvc);

    const double err_v = relative_diff({vc}, {vp});
    const double err_g = relative_diff(gvc, gvp);
    const double err_h = relative_diff(hvc, hvp);
    max_err_v = std::max(max_err_v, err_v);
    max_err_g = std::max(max_err_g, err_g);
    max_err_h = std::max(max_err_h, err_h);
    INFO("point ", p);
    CHECK(err_v <= 1e-13);
    CHECK(err_g <= 1e-13);
    CHECK(err_h <= 1e-13);
  }
  std::printf("MEASURE plain_vs_centred reml value %.3e\n", max_err_v);
  std::printf("MEASURE plain_vs_centred reml grad %.3e\n", max_err_g);
  std::printf("MEASURE plain_vs_centred reml hess %.3e\n", max_err_h);

  lo::newton_optimizer<> outer;
  outer.stop_rule.tolerance = 1e-12;
  le::laplace_marginal_criterion<engine_distribs> cfp(m_plain, pen_plain, hyper, outer_reml, {}, x0_plain, tight());
  le::laplace_marginal_criterion<engine_distribs> cfc(m_cent, pen_cent, hyper, outer_reml, {}, x0_cent, tight());
  const le::marginal_fit_report rp = le::fit_marginal(cfp, vec(pts[0]), outer);
  const le::marginal_fit_report rc = le::fit_marginal(cfc, vec(pts[0]), outer);
  CHECK(lo::optimizer_succeeded(rp.optimizer.status));
  CHECK(lo::optimizer_succeeded(rc.optimizer.status));

  std::vector<double> opt_p(static_cast<std::size_t>(A)), opt_c(static_cast<std::size_t>(A));
  for (int a = 0; a < A; ++a) {
    opt_p[static_cast<std::size_t>(a)] = rp.optimizer.point(a);
    opt_c[static_cast<std::size_t>(a)] = rc.optimizer.point(a);
  }
  const double err_opt = relative_diff(opt_c, opt_p);
  const double err_crit = relative_diff({rc.optimizer.value}, {rp.optimizer.value});
  std::printf("MEASURE plain_vs_centred fit opt %.3e\n", err_opt);
  std::printf("MEASURE plain_vs_centred fit crit %.3e\n", err_crit);
  CHECK(err_opt <= 1e-11);
  CHECK(err_crit <= 1e-13);

  // Full marginal likelihood: c and slope on the criterion too, outer coordinates {0, 1, 2, 3}.
  const std::vector<int> outer_full = {0, 1, 2, 3};
  const std::vector<std::vector<double>> full_pts = {
      {std::log(0.5), 1.0, 0.5, 0.3, std::log(0.4)},
      {std::log(0.8), 0.7, -0.2, 0.0, std::log(0.6)},
      {std::log(0.3), 1.3, 0.8, 0.7, std::log(0.3)},
      {std::log(1.1), 0.5, 0.1, -0.4, std::log(0.5)},
      {std::log(0.4), 1.1, 0.4, 0.5, std::log(0.8)},
  };
  double max_err_full = 0.0;
  for (std::size_t p = 0; p < full_pts.size(); ++p) {
    const std::vector<double>& up = full_pts[p];
    std::vector<double> uc = up;
    uc[1] = up[1] + std::exp(up[3]);  // c_centred = c + exp(m)

    le::laplace_marginal_criterion<engine_distribs> cp(m_plain, pen_plain, hyper, outer_full, {}, x0_plain, tight());
    le::laplace_marginal_criterion<engine_distribs> cc(m_cent, pen_cent, hyper, outer_full, {}, x0_cent, tight());
    const double vp = cp.value(vec(up));
    const double vc = cc.value(vec(uc));
    REQUIRE(std::isfinite(vp));
    REQUIRE(std::isfinite(vc));
    const double err = relative_diff({vc}, {vp});
    max_err_full = std::max(max_err_full, err);
    INFO("full point ", p);
    CHECK(err <= 1e-13);
  }
  std::printf("MEASURE plain_vs_centred full value %.3e\n", max_err_full);
}

#ifdef LAPLACE_TEST_HAS_FORMULA
TEST_CASE("positive effects: a formula that reads the node") {
  constexpr int n = 240;
  constexpr int G = 20;

  le::row_model_spec s_pos = effects_spec(n, G, 101u, true, false);
  const int mu_pos = le::add_formula_node(s_pos, "v + 0.1 * v^2", {{"v", s_pos.param_value[0]}});
  s_pos.param_value[0] = mu_pos;

  le::row_model_spec s_both = effects_spec(n, G, 101u, true, true);
  const int mu_both = le::add_formula_node(s_both, "v + 0.1 * v^2", {{"v", s_both.param_value[0]}});
  s_both.param_value[0] = mu_both;

  le::row_model_spec s_chain = s_pos;
  for (auto& f : s_chain.formulas) f.substitute = {};

  const le::row_model m_pos = le::build_row_model(s_pos, 2, 7);
  const le::row_model m_both = le::build_row_model(s_both, 2, 7);
  const le::row_model m_chain = le::build_row_model(s_chain, 2, 7);

  const std::vector<le::penalty_term> pen_pos = {group_gaussian_prior(s_pos, 0, 0, 0.5)};
  const std::vector<le::penalty_term> pen_both = {group_gaussian_prior(s_both, 0, 0, 0.5)};
  const std::vector<le::penalty_term> pen_chain = {group_gaussian_prior(s_chain, 0, 0, 0.5)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
  const std::vector<int> outer_coords = {2, 3};

  std::vector<double> x0(static_cast<std::size_t>(4 + G), 0.0);
  x0[0] = 1.0 + std::exp(0.3);
  x0[1] = 0.5;
  x0[2] = 0.3;
  x0[3] = std::log(0.4);

  const std::vector<double> u0 = {std::log(0.5), 0.3, std::log(0.4)};
  const int A = static_cast<int>(u0.size());

  le::laplace_marginal_criterion<engine_distribs> c_pos(m_pos, pen_pos, hyper, outer_coords, {}, x0, tight());
  le::laplace_marginal_criterion<engine_distribs> c_both(m_both, pen_both, hyper, outer_coords, {}, x0, tight());
  le::laplace_marginal_criterion<engine_distribs> c_chain(m_chain, pen_chain, hyper, outer_coords, {}, x0, tight());

  lo::optimizer_vector g_pos("gp", A), g_both("gb", A), g_chain("gc", A);
  lo::dense_curvature_matrix H_pos("Hp", A, A), H_both("Hb", A, A), H_chain("Hc", A, A);
  const double v_pos = c_pos.value_gradient_curvature(vec(u0), g_pos, H_pos);
  const double v_both = c_both.value_gradient_curvature(vec(u0), g_both, H_both);
  const double v_chain = c_chain.value_gradient_curvature(vec(u0), g_chain, H_chain);
  REQUIRE(std::isfinite(v_pos));
  REQUIRE(std::isfinite(v_both));
  REQUIRE(std::isfinite(v_chain));

  std::vector<double> gv_pos, hv_pos, gv_both, hv_both, gv_chain, hv_chain;
  unpack_vgc(g_pos, H_pos, gv_pos, hv_pos);
  unpack_vgc(g_both, H_both, gv_both, hv_both);
  unpack_vgc(g_chain, H_chain, gv_chain, hv_chain);

  const double err_pos_v = relative_diff({v_pos}, {v_both});
  const double err_pos_g = relative_diff(gv_pos, gv_both);
  const double err_pos_h = relative_diff(hv_pos, hv_both);
  std::printf("MEASURE composed_sub value %.3e\n", err_pos_v);
  std::printf("MEASURE composed_sub grad %.3e\n", err_pos_g);
  std::printf("MEASURE composed_sub hess %.3e\n", err_pos_h);
  CHECK(err_pos_v <= 1e-13);
  CHECK(err_pos_g <= 1e-13);
  CHECK(err_pos_h <= 1e-13);

  const double err_ch_v = relative_diff({v_chain}, {v_both});
  const double err_ch_g = relative_diff(gv_chain, gv_both);
  const double err_ch_h = relative_diff(hv_chain, hv_both);
  std::printf("MEASURE composed_chain value %.3e\n", err_ch_v);
  std::printf("MEASURE composed_chain grad %.3e\n", err_ch_g);
  std::printf("MEASURE composed_chain hess %.3e\n", err_ch_h);
  CHECK(err_ch_v <= 1e-13);
  CHECK(err_ch_g <= 1e-13);
  CHECK(err_ch_h <= 1e-13);
}
#endif

}  // namespace positive_effects_test
