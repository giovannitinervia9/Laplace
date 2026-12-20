// The Laplace marginal criterion of a gas_joint recursive row model against mpmath
// (tools/reference/engine_recursive_joint_criterion.py): Student t (nu = 5 held) on a simulated panel of four
// series of 50 points (engine_recursive_joint_criterion_data.csv), one level on the location predictor driven by its own score and the score of the log-scale predictor
// (two scores, so d != 0 runs the joint scaled score), a random intercept per series, d = 0, 0.5 and 1, on the
// three inverse routes. Host code: the kernels are launched by the library's functions.
// This unit: distrib index 0 of recursive_distribs, whose passes are compiled in the explicit-instantiation units.

#include "recursion_joint_outer_common.hpp"

using namespace joint_outer_test;

namespace {

// V, V', V'' and xhat against mpmath (40 against 60 digits), relative to max(1, |ref|): worst on gcc
// 1.8e-16, 7.4e-16, 3.3e-15 and 1.1e-16 (d = 1)
constexpr double joint_criterion_V_bound = 1e-15;
constexpr double joint_criterion_dV_bound = 5e-15;
constexpr double joint_criterion_d2V_bound = 2e-14;
constexpr double joint_criterion_xhat_bound = 1e-15;

// gas_joint Student t (nu = 5 held) on the simulated panel: x = (b0, b1, g0, g1, kappa_own, kappa_cross, xi,
// r_0, .., r_3), f_{t+1} = xi f_t + kappa_own u_{0,t} + kappa_cross u_{1,t}, stationary start
le::row_model_spec joint_criterion_ref_spec(double d) {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_joint_criterion_data.csv");
  if (!f.good()) throw std::runtime_error("cannot read engine_recursive_joint_criterion_data.csv");
  std::string line;
  std::getline(f, line);
  std::vector<int> ser;
  std::vector<double> t, y, z, w;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = engine_test::detail::split_csv(line);
    ser.push_back(std::stoi(c[0]));
    t.push_back(std::stod(c[1]));
    y.push_back(engine_test::detail::parse_hex(c[2]));
    z.push_back(engine_test::detail::parse_hex(c[3]));
    w.push_back(engine_test::detail::parse_hex(c[4]));
  }
  const int n = static_cast<int>(y.size());
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  constexpr auto lvl = le::row_recursion_source::level;
  constexpr auto scr = le::row_recursion_source::score;
  le::row_model_spec s;
  s.n_predictors = 2;
  s.y = y;
  s.n_global = 7;
  s.group = ser;
  s.n_groups = 4;
  s.group_width = 1;
  s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  le::pointwise_node sig;
  sig.kind = le::pointwise_node_kind::link;
  sig.input[0] = 1;
  sig.link = log_link();
  s.nodes = {sig};  // value 2
  s.param_value = {0, 2};
  s.distrib_instance = le::make_row_distrib_instance(
      ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));
  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = ser;
  s.reduction.recursion.order = t;
  s.reduction.recursion.step = 2;
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.filtered_predictors = {0};
  s.reduction.recursion.driver_predictors = {1};
  s.reduction.recursion.terms = {{0, scr, 0, 1, 4}, {0, scr, 1, 1, 5}, {0, lvl, 0, 1, 6}};
  s.reduction.recursion.start = le::row_recursion_start::stationary;
  s.reduction.recursion.score_power = d;
  return s;
}

}  // namespace

TEST_CASE("engine: gas_joint criterion against mpmath") {
  const std::array<double, 3> powers = {0.0, 0.5, 1.0};
  std::map<double, std::array<double, 3>> ref;  // V, V', V''
  std::map<double, std::array<double, 11>> ref_x;
  std::map<double, int> count;
  {
    std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_joint_criterion.csv");
    REQUIRE(f.good());
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      const auto c = engine_test::detail::split_csv(line);
      const double d = std::stod(c[0]);
      const int i = std::stoi(c[2]);
      const double val = engine_test::detail::parse_hex(c[3]) + engine_test::detail::parse_hex(c[4]);
      if (c[1] == "V") ref[d][0] = val;
      else if (c[1] == "dV") ref[d][1] = val;
      else if (c[1] == "d2V") ref[d][2] = val;
      else {
        REQUIRE(c[1] == "xhat");
        REQUIRE((i >= 0 && i < 11));
        ref_x[d][static_cast<std::size_t>(i)] = val;
      }
      ++count[d];
    }
  }
  for (const double d : powers) REQUIRE(count[d] == 14);

  const std::vector<double> x_start = {0.3, -0.3, -1.0, 0.3, 0.1, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0};
  const double u0 = std::log(0.4);
  const std::array<le::latent_inverse_route, 3> routes = {
      le::latent_inverse_route::dense, le::latent_inverse_route::selected, le::latent_inverse_route::automatic};
  for (const double d : powers) {
    const auto s = joint_criterion_ref_spec(d);
    const auto m = le::build_row_model(s, 2);
    const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
    const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
    const auto& r = ref[d];
    for (const auto route : routes) {
      le::laplace_marginal_criterion<recursive_distribs> crit(m, pen, hyper, {}, {}, x_start, tight());
      crit.set_latent_inverse_route(route);
      lo::optimizer_vector g("g", 1);
      lo::dense_curvature_matrix H("H", 1, 1);
      const double v = crit.value_gradient_curvature(vec({u0}), g, H);
      REQUIRE(std::isfinite(v));
      const auto& xhat = crit.inner_point();
      REQUIRE(xhat.size() == 11);
      double err_x = 0.0;
      for (int i = 0; i < 11; ++i) {
        const double ref_i = ref_x[d][static_cast<std::size_t>(i)];
        const double ei = std::abs(xhat[static_cast<std::size_t>(i)] - ref_i) / std::max(1.0, std::abs(ref_i));
        err_x = std::max(err_x, ei);
      }
      const double err_v = std::abs(v - r[0]) / std::max(1.0, std::abs(r[0]));
      const double err_g = std::abs(g(0) - r[1]) / std::max(1.0, std::abs(r[1]));
      const double err_h = std::abs(H(0, 0) - r[2]) / std::max(1.0, std::abs(r[2]));
      MESSAGE("d=", d, " route=", route_label(route), ": V rel ", err_v, " (ref ", r[0], "), V' rel ", err_g, " (ref ",
              r[1], "), V'' rel ", err_h, " (ref ", r[2], "), xhat rel ", err_x);
      CHECK(err_x <= joint_criterion_xhat_bound);
      CHECK(err_v <= joint_criterion_V_bound);
      CHECK(err_g <= joint_criterion_dV_bound);
      CHECK(err_h <= joint_criterion_d2V_bound);
    }
  }
}
