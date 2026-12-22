// Compiler for graphs of composed formulas, library functions, and a smooth
// (include/laplace/formula/substitute.hpp).
#include <doctest/doctest.h>

#include <Kokkos_Core.hpp>

#include <laplace/distrib/core.hpp>
#include <laplace/formula/compile_formula.hpp>
#include <laplace/formula/evaluate.hpp>
#include <laplace/formula/substitute.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

std::vector<double> evaluate_substituted_single_row(const laplace::formula::formula_program& program,
                                                    const std::vector<double>& param_values,
                                                    const std::vector<double>& data_values) {
  const std::size_t n_outputs = program.outputs.size();
  Kokkos::View<double*, Kokkos::LayoutRight, Kokkos::HostSpace> h_p("sub_p_h", param_values.size());
  Kokkos::View<double*, Kokkos::LayoutRight, Kokkos::HostSpace> h_d("sub_d_h", data_values.size());
  for (std::size_t i = 0; i < param_values.size(); ++i) h_p(i) = param_values[i];
  for (std::size_t i = 0; i < data_values.size(); ++i) h_d(i) = data_values[i];

  Kokkos::View<double*, Kokkos::LayoutRight> d_p("sub_p_d", param_values.size());
  Kokkos::View<double*, Kokkos::LayoutRight> d_d("sub_d_d", data_values.size());
  Kokkos::deep_copy(d_p, h_p);
  Kokkos::deep_copy(d_d, h_d);

  const auto view = laplace::formula::make_formula_program_view(program);
  Kokkos::View<double*, Kokkos::LayoutRight> slots("sub_slots", program.n_slots);
  Kokkos::View<double*, Kokkos::LayoutRight> out("sub_out", n_outputs);

  Kokkos::parallel_for(
      "evaluate_substituted_single_row", Kokkos::RangePolicy<>(0, 1), KOKKOS_LAMBDA(const int) {
        double* s = slots.data();
        laplace::formula::load_formula_constants(view, s);
        for (int j = 0; j < view.n_params; ++j) s[view.param_slot(j)] = d_p(j);
        for (int q = 0; q < view.n_data; ++q) s[view.data_slot(q)] = d_d(q);
        laplace::formula::evaluate_formula_row(view, s);
        for (std::size_t q = 0; q < n_outputs; ++q) out(q) = s[view.outputs(q).slot];
      });
  auto h_out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  std::vector<double> result(n_outputs);
  for (std::size_t q = 0; q < n_outputs; ++q) result[q] = h_out(q);
  return result;
}

namespace {

namespace lf = laplace::formula;

constexpr double pi_val = 3.141592653589793238462643383279502884;
constexpr double val_A = 1.3;
constexpr double val_xm = 0.4;
constexpr double val_s = 0.9;
constexpr double val_e4 = -0.2;
constexpr double val_t = 0.7;

double plogis_val(double x) { return 1.0 / (1.0 + std::exp(-x)); }

double smooth_deriv(double u, int m) { return std::sin(u + 0.5 * static_cast<double>(m) * pi_val); }

double g_deriv(double x, int m) { return std::pow(0.5, m) * std::exp(0.5 * x); }

double L_deriv(double a, double b, int m, int pos) {
  return std::pow(0.3, m - pos) * std::pow(0.7, pos) * std::exp(0.3 * a + 0.7 * b);
}

std::string smooth_ref_text(const std::string& u_expr, int n_channels) {
  std::string out = "sin(" + u_expr + ")";
  long long fact = 1;
  for (int k = 0; k < n_channels; ++k) {
    if (k == 0) {
      out += "+t0";
    } else {
      fact *= k;
      out += "+t" + std::to_string(k) + "*((" + u_expr + ")-u0)^" + std::to_string(k) + "/" + std::to_string(fact);
    }
  }
  return "(" + out + ")";
}

std::vector<lf::graph_value> base_directions() {
  return {
      lf::graph_value{lf::graph_value_kind::direction, {}, {}, {}, {}, {}},  // 0: A
      lf::graph_value{lf::graph_value_kind::direction, {}, {}, {}, {}, {}},  // 1: xm
      lf::graph_value{lf::graph_value_kind::direction, {}, {}, {}, {}, {}},  // 2: s
      lf::graph_value{lf::graph_value_kind::direction, {}, {}, {}, {}, {}},  // 3: e4
  };
}

std::vector<double> direction_values() { return {val_A, val_xm, val_s, val_e4}; }

std::vector<double> data_column_values() { return {val_t}; }

void compare_against_reference(const std::string& label, const lf::substituted_program& sub,
                               const lf::formula_program& ref, const std::vector<double>& ref_params,
                               const std::vector<double>& ref_data,
                               const std::function<double(const lf::library_leaf&)>& eval_leaf, int max_order) {
  REQUIRE(sub.program.n_params == ref.n_params);
  REQUIRE(sub.program.max_order == max_order);
  REQUIRE(sub.program.n_data == static_cast<int>(sub.data_column.size() + sub.leaves.size()));

  const auto dirs = direction_values();
  const auto cols = data_column_values();
  const int n_directions = static_cast<int>(dirs.size());

  std::vector<double> sub_params;
  sub_params.reserve(sub.direction.size());
  for (int d : sub.direction) {
    sub_params.push_back(d < n_directions ? dirs[static_cast<std::size_t>(d)] : 0.0);
  }

  std::vector<double> sub_data;
  sub_data.reserve(sub.data_column.size() + sub.leaves.size());
  for (int col : sub.data_column) {
    sub_data.push_back(cols[static_cast<std::size_t>(col)]);
  }
  for (const auto& leaf : sub.leaves) {
    sub_data.push_back(eval_leaf(leaf));
  }

  const auto sub_out = evaluate_substituted_single_row(sub.program, sub_params, sub_data);
  const auto ref_out = evaluate_substituted_single_row(ref, ref_params, ref_data);

  std::map<std::pair<int, int>, double> sub_map;
  for (std::size_t q = 0; q < sub.program.outputs.size(); ++q) {
    sub_map[{sub.program.outputs[q].order, sub.program.outputs[q].position}] = sub_out[q];
  }
  std::map<std::pair<int, int>, double> ref_map;
  for (std::size_t q = 0; q < ref.outputs.size(); ++q) {
    ref_map[{ref.outputs[q].order, ref.outputs[q].position}] = ref_out[q];
  }

  for (int ord = 0; ord <= max_order; ++ord) {
    const int n_pos = laplace::distrib::sym_tensor_size(sub.program.n_params, ord);
    double max_entry = 0.0;
    double max_diff = 0.0;
    for (int pos = 0; pos < n_pos; ++pos) {
      const auto sit = sub_map.find({ord, pos});
      const auto rit = ref_map.find({ord, pos});
      const double sv = sit != sub_map.end() ? sit->second : 0.0;
      const double rv = rit != ref_map.end() ? rit->second : 0.0;
      max_entry = std::max(max_entry, std::fabs(rv));
      max_diff = std::max(max_diff, std::fabs(sv - rv));
    }
    const double scale = max_entry > 0.0 ? max_entry : 1.0;
    const double rel = max_diff / scale;
    MESSAGE(label << " K=" << max_order << " order=" << ord << " max_rel_diff=" << rel);
    CHECK(rel <= 1e-13);
  }
}

std::vector<lf::graph_value> build_case5_graph() {
  auto g = base_directions();
  // 4: u = A * plogis((t - xm) / s)
  g.push_back(lf::graph_value{lf::graph_value_kind::formula, {0, 1, 2}, "A*plogis((t-xm)/s)", {"A", "xm", "s"}, {"t"},
                              {0}});
  // 5: smooth(u)
  g.push_back(lf::graph_value{lf::graph_value_kind::smooth, {4}, {}, {}, {}, {}});
  // 6: g(e4)
  g.push_back(lf::graph_value{lf::graph_value_kind::library, {3}, {}, {}, {}, {}});
  // 7: L(smooth(u), g(e4))
  g.push_back(lf::graph_value{lf::graph_value_kind::library, {5, 6}, {}, {}, {}, {}});
  return g;
}

std::string substitute_refusal_message(const std::vector<lf::graph_value>& graph, int root, int n_channels,
                                       int max_order) {
  try {
    (void)lf::compile_substituted(graph, root, n_channels, max_order);
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  FAIL("expected std::invalid_argument");
  return {};
}

}  // namespace

TEST_CASE("substituted programs match unrolled reference formulas") {
  const double u_val = val_A * plogis_val((val_t - val_xm) / val_s);

  // (1) formula of a formula: r = (t - xm) / s, root A * plogis(r) + r^2
  {
    auto g = base_directions();
    g.push_back(lf::graph_value{lf::graph_value_kind::formula, {1, 2}, "(t-xm)/s", {"xm", "s"}, {"t"}, {0}});
    g.push_back(lf::graph_value{lf::graph_value_kind::formula, {0, 4}, "A*plogis(r)+r^2", {"A", "r"}, {}, {}});
    for (int K = 0; K <= 5; ++K) {
      const auto sub = lf::compile_substituted(g, 5, K, K);
      const auto ref = lf::compile_formula("A*plogis((t-xm)/s)+((t-xm)/s)^2", {"A", "xm", "s"}, {"t"}, K);
      compare_against_reference("case1_formula_of_formula", sub, ref, {val_A, val_xm, val_s}, {val_t},
                                [](const lf::library_leaf&) { return 0.0; }, K);
    }
  }

  // (2) a library value in a formula: g(xm), root A * plogis(t - g) / g
  {
    auto g = base_directions();
    g.push_back(lf::graph_value{lf::graph_value_kind::library, {1}, {}, {}, {}, {}});
    g.push_back(lf::graph_value{lf::graph_value_kind::formula, {0, 4}, "A*plogis(t-g)/g", {"A", "g"}, {"t"}, {0}});
    for (int K = 0; K <= 5; ++K) {
      const auto sub = lf::compile_substituted(g, 5, K, K);
      const auto ref = lf::compile_formula("A*plogis(t-exp(0.5*xm))/exp(0.5*xm)", {"A", "xm"}, {"t"}, K);
      compare_against_reference(
          "case2_library_in_formula", sub, ref, {val_A, val_xm}, {val_t},
          [](const lf::library_leaf& leaf) {
            REQUIRE(leaf.value == 4);
            REQUIRE(leaf.position == 0);
            return g_deriv(val_xm, leaf.order);
          },
          K);
    }
  }

  // (3) nl of a smooth: z = smooth(A), root z * plogis((t - xm) / s)
  {
    auto g = base_directions();
    g.push_back(lf::graph_value{lf::graph_value_kind::smooth, {0}, {}, {}, {}, {}});
    g.push_back(lf::graph_value{lf::graph_value_kind::formula, {4, 1, 2}, "z*plogis((t-xm)/s)", {"z", "xm", "s"},
                                {"t"}, {0}});
    for (int K = 0; K <= 5; ++K) {
      const auto sub = lf::compile_substituted(g, 5, K, K);
      std::vector<std::string> ref_p = {"A", "xm", "s"};
      std::vector<double> ref_pv = {val_A, val_xm, val_s};
      for (int k = 0; k < K; ++k) {
        ref_p.push_back("t" + std::to_string(k));
        ref_pv.push_back(0.0);
      }
      const auto ref = lf::compile_formula(smooth_ref_text("A", K) + "*plogis((t-xm)/s)", ref_p, {"t", "u0"}, K);
      compare_against_reference(
          "case3_nl_of_smooth", sub, ref, ref_pv, {val_t, val_A},
          [](const lf::library_leaf& leaf) {
            REQUIRE(leaf.value == 4);
            REQUIRE(leaf.position == 0);
            return smooth_deriv(val_A, leaf.order);
          },
          K);
    }
  }

  // (4) a smooth of an nl: u = A * plogis((t - xm) / s), root = smooth(u)
  {
    auto g = base_directions();
    g.push_back(lf::graph_value{lf::graph_value_kind::formula, {0, 1, 2}, "A*plogis((t-xm)/s)", {"A", "xm", "s"},
                                {"t"}, {0}});
    g.push_back(lf::graph_value{lf::graph_value_kind::smooth, {4}, {}, {}, {}, {}});
    for (int K = 0; K <= 5; ++K) {
      const auto sub = lf::compile_substituted(g, 5, K, K);
      std::vector<std::string> ref_p = {"A", "xm", "s"};
      std::vector<double> ref_pv = {val_A, val_xm, val_s};
      for (int k = 0; k < K; ++k) {
        ref_p.push_back("t" + std::to_string(k));
        ref_pv.push_back(0.0);
      }
      const auto ref = lf::compile_formula(smooth_ref_text("A*plogis((t-xm)/s)", K), ref_p, {"t", "u0"}, K);
      compare_against_reference(
          "case4_smooth_of_nl", sub, ref, ref_pv, {val_t, u_val},
          [u_val](const lf::library_leaf& leaf) {
            REQUIRE(leaf.value == 5);
            REQUIRE(leaf.position == 0);
            return smooth_deriv(u_val, leaf.order);
          },
          K);
    }
  }

  // (5) log-density L(smooth(u), g(e4)), K = 0 to 4
  {
    const auto g = build_case5_graph();
    const double s_val = std::sin(u_val);
    const double g_val = std::exp(0.5 * val_e4);
    for (int K = 0; K <= 4; ++K) {
      const auto sub = lf::compile_substituted(g, 7, K, K);
      std::vector<std::string> ref_p = {"A", "xm", "s", "e4"};
      std::vector<double> ref_pv = {val_A, val_xm, val_s, val_e4};
      for (int k = 0; k < K; ++k) {
        ref_p.push_back("t" + std::to_string(k));
        ref_pv.push_back(0.0);
      }
      const std::string ref_text = "exp(0.3*" + smooth_ref_text("A*plogis((t-xm)/s)", K) + "+0.7*exp(0.5*e4))";
      const auto ref = lf::compile_formula(ref_text, ref_p, {"t", "u0"}, K);
      compare_against_reference(
          "case5_log_density", sub, ref, ref_pv, {val_t, u_val},
          [u_val, s_val, g_val](const lf::library_leaf& leaf) {
            if (leaf.value == 5) return smooth_deriv(u_val, leaf.order);
            if (leaf.value == 6) return g_deriv(val_e4, leaf.order);
            REQUIRE(leaf.value == 7);
            return L_deriv(s_val, g_val, leaf.order, leaf.position);
          },
          K);
    }
  }

  // (6) same formula read twice by L: L(v, v) with v = A * plogis((t - xm) / s)
  {
    auto g = base_directions();
    g.push_back(lf::graph_value{lf::graph_value_kind::formula, {0, 1, 2}, "A*plogis((t-xm)/s)", {"A", "xm", "s"},
                                {"t"}, {0}});
    g.push_back(lf::graph_value{lf::graph_value_kind::library, {4, 4}, {}, {}, {}, {}});
    for (int K = 0; K <= 5; ++K) {
      const auto sub = lf::compile_substituted(g, 5, K, K);
      const auto ref =
          lf::compile_formula("exp(0.3*(A*plogis((t-xm)/s))+0.7*(A*plogis((t-xm)/s)))", {"A", "xm", "s"}, {"t"}, K);
      compare_against_reference(
          "case6_repeated_input", sub, ref, {val_A, val_xm, val_s}, {val_t},
          [u_val](const lf::library_leaf& leaf) {
            REQUIRE(leaf.value == 5);
            return L_deriv(u_val, u_val, leaf.order, leaf.position);
          },
          K);
    }
  }
}

TEST_CASE("substituted log-density at order 5 and compilation timings") {
  const auto g = build_case5_graph();
  const double u_val = val_A * plogis_val((val_t - val_xm) / val_s);
  const double s_val = std::sin(u_val);
  const double g_val = std::exp(0.5 * val_e4);

  lf::substituted_program sub5;
  for (int K = 2; K <= 5; ++K) {
    const auto t0 = std::chrono::steady_clock::now();
    auto sub = lf::compile_substituted(g, 7, K, K);
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    MESSAGE("case5 K=" << K << " time_s=" << secs << " instructions=" << sub.program.instructions.size()
                       << " slots=" << sub.program.n_slots << " outputs=" << sub.program.outputs.size());
    if (K == 5) sub5 = std::move(sub);
  }

  std::vector<std::string> ref_p = {"A", "xm", "s", "e4", "t0", "t1", "t2", "t3", "t4"};
  std::vector<double> ref_pv = {val_A, val_xm, val_s, val_e4, 0.0, 0.0, 0.0, 0.0, 0.0};
  const std::string ref_text = "exp(0.3*" + smooth_ref_text("A*plogis((t-xm)/s)", 5) + "+0.7*exp(0.5*e4))";
  const auto ref5 = lf::compile_formula(ref_text, ref_p, {"t", "u0"}, 5);
  compare_against_reference(
      "case5_log_density_order5", sub5, ref5, ref_pv, {val_t, u_val},
      [u_val, s_val, g_val](const lf::library_leaf& leaf) {
        if (leaf.value == 5) return smooth_deriv(u_val, leaf.order);
        if (leaf.value == 6) return g_deriv(val_e4, leaf.order);
        REQUIRE(leaf.value == 7);
        return L_deriv(s_val, g_val, leaf.order, leaf.position);
      },
      5);
}

TEST_CASE("substituted metadata for log-density at order 2") {
  const auto g = build_case5_graph();
  const auto sub = lf::compile_substituted(g, 7, 2, 2);

  const std::vector<int> expected_direction = {0, 1, 2, 3, 4, 5};
  const std::vector<int> expected_data_column = {0};
  const std::vector<lf::library_leaf> expected_leaves = {
      {5, 1, 0}, {5, 2, 0}, {6, 1, 0}, {6, 2, 0}, {7, 0, 0},
      {7, 1, 0}, {7, 1, 1}, {7, 2, 0}, {7, 2, 1}, {7, 2, 2},
  };

  CHECK(sub.direction == expected_direction);
  CHECK(sub.data_column == expected_data_column);
  REQUIRE(sub.leaves.size() == expected_leaves.size());
  for (std::size_t i = 0; i < expected_leaves.size(); ++i) {
    CHECK(sub.leaves[i].value == expected_leaves[i].value);
    CHECK(sub.leaves[i].order == expected_leaves[i].order);
    CHECK(sub.leaves[i].position == expected_leaves[i].position);
  }
  CHECK(sub.program.n_data == static_cast<int>(expected_data_column.size() + expected_leaves.size()));
}

TEST_CASE("substituted compiler refusals") {
  const auto valid = base_directions();

  // max_order outside 0 to 6
  CHECK(!substitute_refusal_message(valid, 0, 0, -1).empty());
  CHECK(!substitute_refusal_message(valid, 0, 0, 7).empty());

  // root outside the graph
  CHECK(!substitute_refusal_message({}, 0, 0, 1).empty());
  CHECK(!substitute_refusal_message(valid, -1, 0, 1).empty());
  CHECK(!substitute_refusal_message(valid, 4, 0, 1).empty());

  // input not earlier (negative, self, later)
  {
    auto g = base_directions();
    g.push_back(lf::graph_value{lf::graph_value_kind::library, {-1}, {}, {}, {}, {}});
    CHECK(substitute_refusal_message(g, 4, 0, 1).find("4") != std::string::npos);
  }
  {
    auto g = base_directions();
    g.push_back(lf::graph_value{lf::graph_value_kind::library, {4}, {}, {}, {}, {}});
    CHECK(substitute_refusal_message(g, 4, 0, 1).find("4") != std::string::npos);
  }
  {
    auto g = base_directions();
    g.push_back(lf::graph_value{lf::graph_value_kind::library, {5}, {}, {}, {}, {}});
    g.push_back(lf::graph_value{lf::graph_value_kind::direction, {}, {}, {}, {}, {}});
    CHECK(substitute_refusal_message(g, 4, 0, 1).find("4") != std::string::npos);
  }

  // smooth with number of inputs other than 1
  {
    auto g = base_directions();
    g.push_back(lf::graph_value{lf::graph_value_kind::smooth, {}, {}, {}, {}, {}});
    CHECK(substitute_refusal_message(g, 4, 1, 1).find("4") != std::string::npos);
  }
  {
    auto g = base_directions();
    g.push_back(lf::graph_value{lf::graph_value_kind::smooth, {0, 1}, {}, {}, {}, {}});
    CHECK(substitute_refusal_message(g, 4, 1, 1).find("4") != std::string::npos);
  }

  // second smooth
  {
    auto g = base_directions();
    g.push_back(lf::graph_value{lf::graph_value_kind::smooth, {0}, {}, {}, {}, {}});
    g.push_back(lf::graph_value{lf::graph_value_kind::smooth, {1}, {}, {}, {}, {}});
    CHECK(substitute_refusal_message(g, 5, 1, 1).find("5") != std::string::npos);
  }

  // library value with no input
  {
    auto g = base_directions();
    g.push_back(lf::graph_value{lf::graph_value_kind::library, {}, {}, {}, {}, {}});
    CHECK(substitute_refusal_message(g, 4, 0, 1).find("4") != std::string::npos);
  }

  // params.size() != input.size()
  {
    auto g = base_directions();
    g.push_back(lf::graph_value{lf::graph_value_kind::formula, {0, 1}, "A", {"A"}, {}, {}});
    CHECK(substitute_refusal_message(g, 4, 0, 1).find("4") != std::string::npos);
  }

  // data.size() != data_column.size()
  {
    auto g = base_directions();
    g.push_back(lf::graph_value{lf::graph_value_kind::formula, {0}, "A+t", {"A"}, {"t"}, {}});
    CHECK(substitute_refusal_message(g, 4, 0, 1).find("4") != std::string::npos);
  }

  // parser errors (syntax, unknown name, unknown function, duplicate declared name)
  {
    auto g = base_directions();
    g.push_back(lf::graph_value{lf::graph_value_kind::formula, {0}, "A+", {"A"}, {}, {}});
    CHECK(substitute_refusal_message(g, 4, 0, 1).find("4") != std::string::npos);
  }
  {
    auto g = base_directions();
    g.push_back(lf::graph_value{lf::graph_value_kind::formula, {0}, "A+foo", {"A"}, {}, {}});
    CHECK(substitute_refusal_message(g, 4, 0, 1).find("4") != std::string::npos);
  }
  {
    auto g = base_directions();
    g.push_back(lf::graph_value{lf::graph_value_kind::formula, {0}, "abs(A)", {"A"}, {}, {}});
    CHECK(substitute_refusal_message(g, 4, 0, 1).find("4") != std::string::npos);
  }
  {
    auto g = base_directions();
    g.push_back(lf::graph_value{lf::graph_value_kind::formula, {0, 1}, "A", {"A", "A"}, {}, {}});
    CHECK(substitute_refusal_message(g, 4, 0, 1).find("4") != std::string::npos);
  }
  {
    auto g = base_directions();
    g.push_back(lf::graph_value{lf::graph_value_kind::formula, {0}, "A", {"A"}, {"A"}, {0}});
    CHECK(substitute_refusal_message(g, 4, 0, 1).find("4") != std::string::npos);
  }
}
