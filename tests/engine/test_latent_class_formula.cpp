// Latent-class models with formula nodes: f2 against mpmath (tools/reference/engine_latent_class_outer.py), a
// class reading a weight's predictor with n_directions == R against a twin with R = 4 and n_directions = 3, and
// refusal when a class reads 5 linear predictors.
#include "latent_class_wide.hpp"

#include <stdexcept>
#include <string>

namespace {
using namespace latent_class_test;

le::row_model_spec f2_spec(const latent_data& d, bool extra_predictor = false) {
  const int n = static_cast<int>(d.y.size());
  int G = 0;
  for (int g : d.group) G = std::max(G, g + 1);
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec m;
  m.y = d.y;
  m.data_column = {d.x};
  m.group = d.group, m.n_groups = G, m.group_width = 1;
  m.reduction.kind = le::row_reduction_kind::log_sum_exp;
  m.n_predictors = extra_predictor ? 8 : 7;
  m.n_global = extra_predictor ? 8 : 7;
  m.distrib = 0;
  m.latent_classes = 2;
  // predictors 0..6: a0, b0, a1, b1, c1, s, a; optional predictor 7: z
  for (int r = 0; r < m.n_predictors; ++r) m.design.push_back(le::design_column(r, one, r));
  m.design.push_back(le::design_group_effect(m, 0, one, 0));
  m.design.push_back(le::design_group_effect(m, 2, one, 0));
  // nodes in order:
  //   0 (val R+0): link exp of 3
  //   1 (val R+1): formula "r * x + c" (or "r * x + c + z")
  //   2 (val R+2): formula "a / (1 + exp(u))"
  //   3 (val R+3): formula "a * exp(-b * x)"
  //   4 (val R+4): link exp of 5
  const int v_eb1 = m.n_predictors + static_cast<int>(m.nodes.size());
  m.nodes.push_back(engine_test::link_node(3));
  int v_u = -1;
  if (extra_predictor) {
    v_u = le::add_formula_node(m, "r * x + c + z", {{"r", v_eb1}, {"c", 4}, {"z", 7}}, {{"x", 0}});
  } else {
    v_u = le::add_formula_node(m, "r * x + c", {{"r", v_eb1}, {"c", 4}}, {{"x", 0}});
  }
  const int v_mu1 = le::add_formula_node(m, "a / (1 + exp(u))", {{"a", 2}, {"u", v_u}});
  const int v_mu0 = le::add_formula_node(m, "a * exp(-b * x)", {{"a", 0}, {"b", 1}}, {{"x", 0}});
  const int v_sig = m.n_predictors + static_cast<int>(m.nodes.size());
  m.nodes.push_back(engine_test::link_node(5));
  m.distrib_instance = le::make_row_distrib_instance(g2_mixture{});
  m.param_value = {v_mu0, v_sig, v_mu1, v_sig, 6};
  return m;
}
}  // namespace

TEST_CASE("latent class formula: f2 against mpmath") {
  const le::row_model m = le::build_row_model(f2_spec(read_data("f2")), g2_mixture::n_params);
  check_reference<g2_mixture>(m, "f2", "ordinary");
}

TEST_CASE("latent class formula: class reading weight predictor (n_directions == R) against twin") {
  const latent_data d = read_data("p2");
  const int n = static_cast<int>(d.y.size());
  int G = 0;
  for (int g : d.group) G = std::max(G, g + 1);
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);

  auto make_spec = [&](bool twin) {
    le::row_model_spec m;
    m.y = d.y;
    m.group = d.group, m.n_groups = G, m.group_width = 1;
    m.reduction.kind = le::row_reduction_kind::log_sum_exp;
    m.n_predictors = twin ? 4 : 3;
    m.n_global = 5;
    m.distrib = 0;
    m.latent_classes = 2;
    m.design = {le::design_column(0, one, 0), le::design_column(0, d.x, 1), le::design_column(1, one, 2),
                le::design_column(1, d.x, 3), le::design_column(2, one, 4)};
    if (twin) m.design.push_back(le::design_column(3, one, 4));
    m.design.push_back(le::design_group_effect(m, 0, one, 0));
    m.design.push_back(le::design_group_effect(m, 1, one, 0));
    const int wp = twin ? 3 : 2;
    const int v_mu0 = le::add_formula_node(m, "exp(a + 0.3 * w)", {{"a", 0}, {"w", wp}});
    const int v_mu1 = le::add_formula_node(m, "exp(c + 0.1 * a + 0.3 * w)", {{"c", 1}, {"a", 0}, {"w", wp}});
    m.distrib_instance = le::make_row_distrib_instance(p2_mixture{});
    m.param_value = {v_mu0, v_mu1, 2};
    return m;
  };

  const le::row_model a = le::build_row_model(make_spec(false), p2_mixture::n_params);
  const le::row_model b = le::build_row_model(make_spec(true), p2_mixture::n_params);
  CHECK(a.latent.n_directions == 3);
  CHECK(a.view.R == 3);
  CHECK(b.latent.n_directions == 3);
  CHECK(b.view.R == 4);

  const outer_reference r = read_outer_reference("p2", "ordinary");
  const int N = a.n_coordinates();
  const auto va = run<p2_mixture>(a, r.x, le::row_quantity::value);
  const auto vb = run<p2_mixture>(b, r.x, le::row_quantity::value);
  CHECK(std::abs(va.value - vb.value) <= 1e-13 * std::max(1.0, std::abs(vb.value)));

  const auto ga = run<p2_mixture>(a, r.x, le::row_quantity::gradient);
  const auto gb = run<p2_mixture>(b, r.x, le::row_quantity::gradient);
  CHECK(object_error(ga.gradient, gb.gradient) <= 1e-13);

  const auto ha = run<p2_mixture>(a, r.x, le::row_quantity::observed_information);
  const auto hb = run<p2_mixture>(b, r.x, le::row_quantity::observed_information);
  CHECK(object_error(dense_information(a, ha), dense_information(b, hb)) <= 1e-13);

  const auto ca = run<p2_mixture>(a, r.x, le::row_quantity::complete_data_information);
  const auto cb = run<p2_mixture>(b, r.x, le::row_quantity::complete_data_information);
  CHECK(object_error(dense_information(a, ca), dense_information(b, cb)) <= 1e-13);

  std::vector<double> Hi(static_cast<std::size_t>(N) * N, 0.0);
  for (int row = 0; row < N; ++row)
    for (int col = 0; col < N; ++col)
      Hi[static_cast<std::size_t>(row) * N + col] = (row == col ? r.d[row] : 0.0) + r.w[row] * r.w[col];
  const std::vector<std::vector<double>> dirs = {r.v0, r.v1};

  const std::vector<double> ta = outer4_test::run_outer_tau<latent_list<p2_mixture>>(a, r.x, Hi);
  const std::vector<double> tb = outer4_test::run_outer_tau<latent_list<p2_mixture>>(b, r.x, Hi);
  CHECK(object_error(ta, tb) <= 1e-13);

  const std::vector<double> oa = outer4_test::run_outer_order4<latent_list<p2_mixture>>(a, r.x, Hi, dirs);
  const std::vector<double> ob = outer4_test::run_outer_order4<latent_list<p2_mixture>>(b, r.x, Hi, dirs);
  const le::outer_pass_layout lo{N, 2, a.view.information_size};
  CHECK(object_error(dense_layout(a, oa.data() + lo.third_direction(0)),
                     dense_layout(b, ob.data() + lo.third_direction(0))) <= 1e-13);
  CHECK(object_error(dense_layout(a, oa.data() + lo.third_direction(1)),
                     dense_layout(b, ob.data() + lo.third_direction(1))) <= 1e-13);
  const std::vector<double> qa = {oa[static_cast<std::size_t>(lo.fourth_pair(0))],
                                  oa[static_cast<std::size_t>(lo.fourth_pair(1))],
                                  oa[static_cast<std::size_t>(lo.fourth_pair(2))]};
  const std::vector<double> qb = {ob[static_cast<std::size_t>(lo.fourth_pair(0))],
                                  ob[static_cast<std::size_t>(lo.fourth_pair(1))],
                                  ob[static_cast<std::size_t>(lo.fourth_pair(2))]};
  CHECK(object_error(qa, qb) <= 1e-13);
}

TEST_CASE("latent class formula: class reading 5 linear predictors is refused") {
  bool threw = false;
  std::string msg;
  try {
    (void)le::build_row_model(f2_spec(read_data("f2"), true), g2_mixture::n_params);
  } catch (const std::invalid_argument& e) {
    threw = true;
    msg = e.what();
  }
  CHECK(threw);
  CHECK(msg.find("class 1 reads 5 linear predictors") != std::string::npos);
}
