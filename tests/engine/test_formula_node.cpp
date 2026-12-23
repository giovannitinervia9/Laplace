// Tests of the formula node: value and derivatives to order 5 against mpmath (direct and
// composite formulas, compile-time and run-time walks), input linearity declarations, twin models
// with link nodes, repeated inputs and chained formulas, and refusals.

#include <doctest/doctest.h>

#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#include "engine_models.hpp"
#include "formula_models.hpp"
#include "wide_models.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace formula_node_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
using namespace engine_test;

using d2view = Kokkos::View<double**, Kokkos::LayoutRight, le::row_model_view::mem>;

constexpr double bound_mpmath = 3e-14;     // worst 1.32e-14, order 5 (gcc)
constexpr double bound_far = 3e-13;        // measured 1.3e-13 (gcc) at |z| = 700, the condition number of exp there
constexpr double bound_twin = 5e-15;       // worst 1.72e-15, the gamma curve's gradient (gcc)
constexpr double bound_composite = 8e-14;  // worst 3.58e-14, order 5 (gcc)

constexpr int n_deriv5_values = 56;  // 1 + 3 + 6 + 10 + 15 + 21
constexpr int deriv5_order_begin[7] = {0, 1, 4, 10, 20, 35, 56};

// Walks all nodes of `M` at each unit via the compile-time node layer (predictor_value<3, 5>)
// and writes the last node's value and derivatives of orders 1 to 5 (56 doubles) to `out`.
void walk_formula_ct_d5_kernel(const le::row_model_view& M, const d2view& out) {
  Kokkos::parallel_for(
      "test_formula_node::walk_ct_d5", M.n, KOKKOS_LAMBDA(const int i) {
        double eta[3] = {0.0, 0.0, 0.0};
        if (M.has_offset) {
          for (int r = 0; r < 3; ++r) eta[r] = M.offset(i, r);
        }
        for (int e = 0; e < M.width; ++e) {
          if (M.design_slot(i, e) >= 0) eta[M.entry_predictor(e)] += M.design_value(i, e);
        }
        le::predictor_value<3, 5> val[le::row_value_capacity];
        for (int r = 0; r < 3; ++r) val[r] = le::linear_predictor_value<3, 5>(r, eta[r]);
        if (M.n_nodes == 1 && M.nodes[0].kind == le::pointwise_node_kind::formula) {
          le::detail_rows::walk_formula_node<3, 5>(M, i, M.nodes[0], val, val[3]);
        } else {
          le::detail_rows::walk_nodes<3, 5, false>(M, i, val);
        }
        const auto& res = val[3 + M.n_nodes - 1];
        out(i, 0) = res.v;
        for (int k = 0; k < 3; ++k) out(i, 1 + k) = res.d1[k];
        for (int k = 0; k < 6; ++k) out(i, 4 + k) = res.d2[k];
        for (int k = 0; k < 10; ++k) out(i, 10 + k) = res.d3[k];
        for (int k = 0; k < 15; ++k) out(i, 20 + k) = res.d4[k];
        for (int k = 0; k < 21; ++k) out(i, 35 + k) = res.d5[k];
      });
}

// Walks all nodes of `M` at each unit via the run-time node layer (E = 3, K = 5) and writes
// the last node's 56 values (value and orders 1 to 5) to `out`.
void walk_formula_rt_d5_kernel(const le::row_model_view& M, const d2view& out) {
  Kokkos::parallel_for(
      "test_formula_node::walk_rt_d5", M.n, KOKKOS_LAMBDA(const int i) {
        constexpr int E = 3;
        constexpr int K = 5;
        constexpr int S = le::detail_runtime::rt_block_offset(E, K + 1);
        double eta[E] = {0.0, 0.0, 0.0};
        if (M.has_offset) {
          for (int r = 0; r < E; ++r) eta[r] = M.offset(i, r);
        }
        for (int e = 0; e < M.width; ++e) {
          if (M.design_slot(i, e) >= 0) eta[M.entry_predictor(e)] += M.design_value(i, e);
        }
        double ws[(E + le::row_node_capacity) * S];
        for (int r = 0; r < E; ++r) {
          double* p = ws + r * S;
          for (int q = 0; q < S; ++q) p[q] = 0.0;
          p[0] = eta[r];
          p[1 + r] = 1.0;
        }
        double work[le::detail_runtime::rt_chain_work_doubles(le::formula_node_input_capacity)];
        for (int k = 0; k < M.n_nodes; ++k) {
          const le::pointwise_node& nd = M.nodes[k];
          double* o = ws + (E + k) * S;
          if (nd.kind == le::pointwise_node_kind::formula) {
            le::detail_runtime::rt_walk_formula_node(M, i, E, K, S, nd, ws, o);
          } else {
            const double* in[1] = {ws + nd.input[0] * S};
            const double x[1] = {in[0][0]};
            double f1[1], f2[1], f3[1], f4[1], f5[1];
            o[0] = le::link_node_type::value(nd, x, 0.0);
            le::link_node_type::d1(nd, x, 0.0, f1);
            le::link_node_type::d2(nd, x, 0.0, f2);
            le::link_node_type::d3(nd, x, 0.0, f3);
            le::link_node_type::d4(nd, x, 0.0, f4);
            le::link_node_type::d5(nd, x, 0.0, f5);
            const double* f[5] = {f1, f2, f3, f4, f5};
            for (int ord = 1; ord <= K; ++ord) {
              le::detail_runtime::rt_chain_rule_order(ord, E, 1, in, f,
                                                      o + le::detail_runtime::rt_block_offset(E, ord), work);
            }
          }
        }
        const double* res = ws + (E + M.n_nodes - 1) * S;
        for (int q = 0; q < S; ++q) out(i, q) = res[q];
      });
}

namespace {

struct logistic_table {
  std::vector<double> A, xm, s, t;
  std::vector<double> ref;  // n_vals per point
  int n = 0;
};

logistic_table read_logistic_table(const std::string& file, int n_vals) {
  logistic_table r;
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/" + file);
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::string tok;
    std::vector<double> v;
    while (std::getline(ss, tok, ',')) v.push_back(std::strtod(tok.c_str(), nullptr));
    REQUIRE(static_cast<int>(v.size()) == 4 + 2 * n_vals);
    r.A.push_back(v[0]);
    r.xm.push_back(v[1]);
    r.s.push_back(v[2]);
    r.t.push_back(v[3]);
    for (int k = 0; k < n_vals; ++k) r.ref.push_back(v[4 + 2 * k] + v[5 + 2 * k]);
    ++r.n;
  }
  return r;
}

le::row_model_spec make_logistic_formula_spec(const std::vector<double>& A, const std::vector<double>& xm,
                                              const std::vector<double>& sc, const std::vector<double>& t) {
  const int n = static_cast<int>(A.size());
  le::row_model_spec s;
  s.n_predictors = 3;
  s.distrib = GAUSS;
  s.n_global = 3;
  s.y.assign(static_cast<std::size_t>(n), 0.0);
  s.design = {le::design_column(0, A, 0), le::design_column(1, xm, 1), le::design_column(2, sc, 2)};
  s.data_column = {t};
  const int v = le::add_formula_node(s, "A * plogis((t - xm) / s)", {{"A", 0}, {"xm", 1}, {"s", 2}}, {{"t", 0}});
  REQUIRE(v == 3);
  s.param_value = {3, 0};
  return s;
}

std::vector<double> perturbed(std::vector<double> x) {
  for (std::size_t j = 0; j < x.size(); ++j) x[j] += 0.05 * std::sin(0.7 * static_cast<double>(j + 1));
  return x;
}

std::vector<double> gauss_point(int G) {
  std::vector<double> x(static_cast<std::size_t>(4 + G), 0.0);
  x[0] = 1.0;
  x[1] = 0.5;
  x[2] = -0.3;
  x[3] = 0.8;
  return perturbed(std::move(x));
}

std::vector<double> gamma_point(int G) {
  std::vector<double> x(static_cast<std::size_t>(4 + G), 0.0);
  x[0] = 3.0;
  x[1] = 5.0;
  x[2] = std::log(1.5);
  x[3] = -2.0;
  return perturbed(std::move(x));
}

std::vector<double> student_point() { return perturbed({1.0, 0.5, -0.3, 0.8, std::log(5.0)}); }

struct composite_case_data {
  std::vector<double> e0, e1, e2, t;
  std::vector<double> ref;  // 56 values per point
  int n = 0;
};

std::map<std::string, composite_case_data> read_composite_reference() {
  std::map<std::string, composite_case_data> cases;
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_formula_node.csv");
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::string tok;
    std::vector<std::string> cols;
    while (std::getline(ss, tok, ',')) cols.push_back(tok);
    REQUIRE(cols.size() == 5 + 2 * n_deriv5_values);
    auto& d = cases[cols[0]];
    d.e0.push_back(std::strtod(cols[1].c_str(), nullptr));
    d.e1.push_back(std::strtod(cols[2].c_str(), nullptr));
    d.e2.push_back(std::strtod(cols[3].c_str(), nullptr));
    d.t.push_back(std::strtod(cols[4].c_str(), nullptr));
    for (int k = 0; k < n_deriv5_values; ++k) {
      const double hi = std::strtod(cols[5 + 2 * k].c_str(), nullptr);
      const double lo = std::strtod(cols[6 + 2 * k].c_str(), nullptr);
      d.ref.push_back(hi + lo);
    }
    ++d.n;
  }
  return cases;
}

le::row_model_spec make_composite_spec(const std::string& name, const composite_case_data& d) {
  le::row_model_spec s;
  s.n_predictors = 3;
  s.distrib = GAUSS;
  s.n_global = 3;
  s.y.assign(static_cast<std::size_t>(d.n), 0.0);
  s.design = {le::design_column(0, d.e0, 0), le::design_column(1, d.e1, 1), le::design_column(2, d.e2, 2)};
  s.data_column = {d.t};
  if (name == "twice") {
    const int v = le::add_formula_node(s, "A * plogis((t - xm) / s)", {{"A", 0}, {"xm", 1}, {"s", 0}}, {{"t", 0}});
    s.param_value = {v, 0};
  } else if (name == "earlier") {
    const int v0 = le::add_formula_node(s, "exp(l)", {{"l", 2}});
    const int v1 = le::add_formula_node(s, "A * plogis((t - xm) / s)", {{"A", 0}, {"xm", 1}, {"s", v0}}, {{"t", 0}});
    s.param_value = {v1, 0};
  } else if (name == "both") {
    const int v0 = le::add_formula_node(s, "exp(a / 2 + sin(b) / 5)", {{"a", 0}, {"b", 2}});
    const int v1 = le::add_formula_node(s, "A * plogis((t - xm) / s) + u * w",
                                        {{"A", v0}, {"xm", 1}, {"s", v0}, {"u", v0}, {"w", 2}}, {{"t", 0}});
    s.param_value = {v1, 0};
  } else if (name == "link") {
    s.nodes = {link_node(2)};  // value 3
    const int v1 = le::add_formula_node(s, "A * plogis((t - xm) / s)", {{"A", 0}, {"xm", 1}, {"s", 3}}, {{"t", 0}});
    s.param_value = {v1, 0};
  } else {
    throw std::invalid_argument("unknown composite case: " + name);
  }
  return s;
}

}  // namespace

TEST_CASE("engine formula node: value and derivatives to order 5 against mpmath") {
  double worst[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double worst_far = 0.0;
  double worst_underflow = 0.0;

  // Orders 0 to 4 from engine_logistic_curve.csv
  {
    const logistic_table r = read_logistic_table("engine_logistic_curve.csv", 35);
    const le::row_model m = le::build_row_model(make_logistic_formula_spec(r.A, r.xm, r.s, r.t), 2, 7);
    d2view out("out_04", r.n, n_deriv5_values);
    le::detail_formula_node::prepare_formula_programs(m, 5, false);
    walk_formula_ct_d5_kernel(m.view, out);
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);

    int n_finite = 0;
    for (int i = 0; i < r.n; ++i) {
      const int row = m.order[static_cast<std::size_t>(i)];
      const double az = std::fabs((r.t[row] - r.xm[row]) / r.s[row]);
      for (int o = 0; o <= 4; ++o) {
        double scale = 0.0;
        for (int k = deriv5_order_begin[o]; k < deriv5_order_begin[o + 1]; ++k) {
          scale = std::fmax(scale, std::fabs(r.ref[static_cast<std::size_t>(35 * row + k)]));
        }
        for (int k = deriv5_order_begin[o]; k < deriv5_order_begin[o + 1]; ++k) {
          const double v = h(i, k);
          const double ref = r.ref[static_cast<std::size_t>(35 * row + k)];
          n_finite += std::isfinite(v) ? 1 : 0;
          if (az > 720.0) {
            worst_underflow = std::fmax(worst_underflow, std::fabs(v - ref));
          } else if (az > 100.0) {
            if (scale > 0.0) worst_far = std::fmax(worst_far, std::fabs(v - ref) / scale);
          } else if (az <= 40.0 && scale > 1e-290) {
            worst[o] = std::fmax(worst[o], std::fabs(v - ref) / scale);
          }
        }
      }
    }
    CHECK(n_finite == r.n * 35);
  }

  // Order 5 from engine_logistic_curve_d5.csv
  {
    const logistic_table r = read_logistic_table("engine_logistic_curve_d5.csv", 21);
    const le::row_model m = le::build_row_model(make_logistic_formula_spec(r.A, r.xm, r.s, r.t), 2, 7);
    d2view out("out_5", r.n, n_deriv5_values);
    le::detail_formula_node::prepare_formula_programs(m, 5, false);
    walk_formula_ct_d5_kernel(m.view, out);
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);

    int n_finite = 0;
    for (int i = 0; i < r.n; ++i) {
      const int row = m.order[static_cast<std::size_t>(i)];
      const double az = std::fabs((r.t[row] - r.xm[row]) / r.s[row]);
      double scale = 0.0;
      for (int k = 0; k < 21; ++k) {
        scale = std::fmax(scale, std::fabs(r.ref[static_cast<std::size_t>(21 * row + k)]));
      }
      for (int k = 0; k < 21; ++k) {
        const double v = h(i, 35 + k);
        n_finite += std::isfinite(v) ? 1 : 0;
        if (az <= 40.0 && scale > 1e-290) {
          const double ref = r.ref[static_cast<std::size_t>(21 * row + k)];
          worst[5] = std::fmax(worst[5], std::fabs(v - ref) / scale);
        }
      }
    }
    CHECK(n_finite == r.n * 21);
  }

  for (int o = 0; o <= 5; ++o) {
    std::printf("MEASURE logistic d%d %.3e\n", o, worst[o]);
    INFO("order ", o);
    CHECK(worst[o] <= bound_mpmath);
  }
  std::printf("MEASURE logistic far %.3e\n", worst_far);
  std::printf("MEASURE logistic underflow %.3e\n", worst_underflow);
  CHECK(worst_far <= bound_far);
  CHECK(worst_underflow < 1e-300);
}

TEST_CASE("engine formula node: the same twice through one data and parameter list") {
  le::row_model_spec s;
  s.n_predictors = 2;
  const int v = le::add_formula_node(s, "a * x + exp(b)", {{"a", 0}, {"b", 1}}, {{"x", 0}});
  REQUIRE(v == 2);
  REQUIRE(s.formulas.size() == 1);
  const auto& f = s.formulas[0];
  CHECK(le::declare_formula_input(f, 0).linearity == le::node_linearity::linear);
  CHECK(le::declare_formula_input(f, 1).linearity == le::node_linearity::nonlinear);
  CHECK_THROWS_AS((void)le::declare_formula_input(f, 2), std::invalid_argument);
}

TEST_CASE("engine formula node: models with link nodes written as formulas") {
  const auto sg = gauss_spec(300, 12, 3u);
  const auto sm = gamma_spec(300, 12, 12u);
  const auto st = student_spec(300, 31u);
  const auto xg = gauss_point(12);
  const auto xm = gamma_point(12);
  const auto xt = student_point();

  for (bool rt : {false, true}) {
    force_runtime_guard g(rt);
    const std::string tag = rt ? "rt_" : "ct_";
    check_twin<engine_distribs>((tag + "gauss").c_str(), sg, 2, xg, 2, true, bound_twin);
    check_twin<engine_distribs>((tag + "gamma").c_str(), sm, 2, xm, 2, true, bound_twin);
    check_twin<engine_distribs>((tag + "student").c_str(), st, 3, xt, 2, true, bound_twin);
  }
}

TEST_CASE("engine formula node: inputs read twice, and a formula of a formula") {
  const auto base = gauss_spec(300, 12, 3u);
  const auto x = gauss_point(12);

  // Variant 1: sigma as exp((c + d) / 2) with both parameters reading predictor 1.
  le::row_model_spec s_twice = base;
  s_twice.nodes.clear();
  const int v_twice = le::add_formula_node(s_twice, "exp((c + d) / 2)", {{"c", 1}, {"d", 1}});
  s_twice.param_value = {0, v_twice};

  // Variant 2: sigma as a * a on an earlier formula exp(c / 2).
  le::row_model_spec s_chain = base;
  s_chain.nodes.clear();
  const int v_half = le::add_formula_node(s_chain, "exp(c / 2)", {{"c", 1}});
  const int v_sq = le::add_formula_node(s_chain, "a * a", {{"a", v_half}});
  s_chain.param_value = {0, v_sq};

  const le::row_model m_base = le::build_row_model(base, 2, 7);
  const le::row_model m_twice = le::build_row_model(s_twice, 2, 7);
  const le::row_model m_chain = le::build_row_model(s_chain, 2, 7);

  for (bool rt : {false, true}) {
    force_runtime_guard g(rt);
    const std::string tag = rt ? "rt_" : "ct_";
    const auto q_base = model_quantities<engine_distribs>(m_base, x, 2, true);
    const auto q_twice = model_quantities<engine_distribs>(m_twice, x, 2, true);
    const auto q_chain = model_quantities<engine_distribs>(m_chain, x, 2, true);
    REQUIRE(q_base.size() == q_twice.size());
    REQUIRE(q_base.size() == q_chain.size());
    for (std::size_t k = 0; k < q_base.size(); ++k) {
      const double e1 = relative_diff(q_twice[k].second, q_base[k].second);
      const double e2 = relative_diff(q_chain[k].second, q_base[k].second);
      std::printf("MEASURE %sinput_twice %s %.3e\n", tag.c_str(), q_base[k].first.c_str(), e1);
      std::printf("MEASURE %sformula_chain %s %.3e\n", tag.c_str(), q_base[k].first.c_str(), e2);
      INFO(tag, "input_twice ", q_base[k].first);
      CHECK(e1 <= bound_twin);
      INFO(tag, "formula_chain ", q_base[k].first);
      CHECK(e2 <= bound_twin);
    }
  }
}

TEST_CASE("engine formula node: refusals") {
  // Nine parameters in add_formula_node.
  {
    le::row_model_spec s;
    s.n_predictors = 9;
    CHECK_THROWS_WITH_AS(
        (void)le::add_formula_node(
            s, "a0+a1+a2+a3+a4+a5+a6+a7+a8",
            {{"a0", 0}, {"a1", 1}, {"a2", 2}, {"a3", 3}, {"a4", 4}, {"a5", 5}, {"a6", 6}, {"a7", 7}, {"a8", 8}}),
        doctest::Contains("at most 8"), std::invalid_argument);
  }

  // Input >= node's own index in build_row_model.
  {
    auto s = gauss_spec(40, 4, 5u);
    s.nodes.clear();
    (void)le::add_formula_node(s, "exp(a)", {{"a", 2}});  // node 0 has value index 2
    s.param_value = {0, 2};
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 7), doctest::Contains("not earlier"), std::invalid_argument);
  }

  // Negative input in build_row_model.
  {
    auto s = gauss_spec(40, 4, 5u);
    s.nodes.clear();
    (void)le::add_formula_node(s, "exp(a)", {{"a", -1}});
    s.param_value = {0, 2};
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 7), doctest::Contains("not earlier"), std::invalid_argument);
  }

  // Data column that does not exist in build_row_model.
  {
    auto s = gauss_spec(40, 4, 5u);
    s.nodes.clear();
    (void)le::add_formula_node(s, "exp(a * d)", {{"a", 1}}, {{"d", 0}});  // s.data_column is empty
    s.param_value = {0, 2};
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 7), doctest::Contains("data column that does not exist"),
                         std::invalid_argument);
  }

  // row_model_start_value on a gauss model whose sigma is a formula.
  {
    const auto s = formula_twin(gauss_spec(40, 4, 5u));
    const le::row_model m = le::build_row_model(s, 2, 7);
    CHECK_THROWS_WITH_AS((void)le::row_model_start_value<engine_distribs>(m),
                         doctest::Contains("has no start from the data"), std::invalid_argument);
  }

  // fit_inner on a gauss model (40 rows) whose sigma is exp(c * log(d)), d = -1 at rows 17 and 31.
  {
    auto s = gauss_spec(40, 4, 5u);
    std::vector<double> d(40, 1.0);
    d[17] = -1.0;
    d[31] = -1.0;
    s.data_column = {d};
    s.nodes.clear();
    const int v = le::add_formula_node(s, "exp(c * log(d))", {{"c", 1}}, {{"d", 0}});
    s.param_value = {0, v};
    const le::row_model m = le::build_row_model(s, 2, 7);

    int first_bad = -1;
    for (int r : m.order) {
      if (r == 17 || r == 31) {
        first_bad = r;
        break;
      }
    }
    REQUIRE((first_bad == 17 || first_bad == 31));
    const std::string expected_msg =
        "not finite at the start: node 0 (formula) gives a value that is not finite at row " +
        std::to_string(first_bad);

    le::row_model_objective<engine_distribs> obj(m, {}, {});
    lo::optimizer_vector xv("x0", m.n_coordinates());
    for (int j = 0; j < m.n_coordinates(); ++j) xv(j) = 0.1;
    CHECK_THROWS_WITH_AS((void)le::fit_inner(obj, lo::optimizer_point(xv)), doctest::Contains(expected_msg.c_str()),
                         std::invalid_argument);
  }
}

TEST_CASE("engine formula node: derivatives of formulas that read a value twice or an earlier node, against mpmath") {
  const auto refs = read_composite_reference();
  const std::pair<std::string, std::string> cases[] = {
      {"twice", "twice"}, {"earlier", "earlier"}, {"both", "both"}, {"link", "earlier"}};

  for (const auto& [name, ref_name] : cases) {
    const auto& d = refs.at(ref_name);
    const le::row_model m = le::build_row_model(make_composite_spec(name, d), 2, 7);
    d2view out_ct("out_ct", d.n, n_deriv5_values);
    d2view out_rt("out_rt", d.n, n_deriv5_values);
    le::detail_formula_node::prepare_formula_programs(m, 5, false);
    walk_formula_ct_d5_kernel(m.view, out_ct);
    walk_formula_rt_d5_kernel(m.view, out_rt);
    auto h_ct = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out_ct);
    auto h_rt = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out_rt);

    auto check_walk = [&](const char* walk, const decltype(h_ct)& h) {
      double worst[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      for (int i = 0; i < d.n; ++i) {
        const int row = m.order[static_cast<std::size_t>(i)];
        for (int o = 0; o <= 5; ++o) {
          double scale = 0.0;
          for (int k = deriv5_order_begin[o]; k < deriv5_order_begin[o + 1]; ++k) {
            scale = std::fmax(scale, std::fabs(d.ref[static_cast<std::size_t>(n_deriv5_values * row + k)]));
          }
          if (!(scale > 1e-290)) continue;
          for (int k = deriv5_order_begin[o]; k < deriv5_order_begin[o + 1]; ++k) {
            const double ref = d.ref[static_cast<std::size_t>(n_deriv5_values * row + k)];
            const double val = h(i, k);
            CHECK(std::isfinite(val));
            worst[o] = std::fmax(worst[o], std::fabs(val - ref) / scale);
          }
        }
      }
      for (int o = 0; o <= 5; ++o) {
        std::printf("MEASURE %s %s d%d %.3e\n", name.c_str(), walk, o, worst[o]);
        INFO(name, " ", std::string(walk), " order ", o);
        CHECK(worst[o] <= bound_composite);
      }
    };

    check_walk("ct", h_ct);
    check_walk("rt", h_rt);
  }
}

}  // namespace formula_node_test
