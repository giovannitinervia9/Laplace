// Formula parser, name resolution, built-in functions, domains, and error
// messages (include/laplace/formula/compile_formula.hpp).
#include <doctest/doctest.h>

#include <Kokkos_Core.hpp>

#include <laplace/formula/compile_formula.hpp>
#include <laplace/formula/evaluate.hpp>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

std::vector<double> evaluate_formula_single_row(const laplace::formula::formula_program& program,
                                                const std::vector<double>& param_values,
                                                const std::vector<double>& data_values) {
  const std::size_t n_outputs = program.outputs.size();
  Kokkos::View<double*, Kokkos::LayoutRight, Kokkos::HostSpace> h_p("p_h", param_values.size());
  Kokkos::View<double*, Kokkos::LayoutRight, Kokkos::HostSpace> h_d("d_h", data_values.size());
  for (std::size_t i = 0; i < param_values.size(); ++i) h_p(i) = param_values[i];
  for (std::size_t i = 0; i < data_values.size(); ++i) h_d(i) = data_values[i];

  Kokkos::View<double*, Kokkos::LayoutRight> d_p("p_d", param_values.size());
  Kokkos::View<double*, Kokkos::LayoutRight> d_d("d_d", data_values.size());
  Kokkos::deep_copy(d_p, h_p);
  Kokkos::deep_copy(d_d, h_d);

  const auto view = laplace::formula::make_formula_program_view(program);
  Kokkos::View<double*, Kokkos::LayoutRight> slots("slots", program.n_slots);
  Kokkos::View<double*, Kokkos::LayoutRight> out("out", n_outputs);

  Kokkos::parallel_for(
      "evaluate_formula_single_row", Kokkos::RangePolicy<>(0, 1), KOKKOS_LAMBDA(const int) {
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

double formula_value_on_host(const std::string& text, const std::vector<std::string>& params,
                             const std::vector<double>& param_values,
                             const std::vector<std::string>& data_names = {},
                             const std::vector<double>& data_values = {}) {
  const auto prog = lf::compile_formula(text, params, data_names, 0);
  if (prog.outputs.empty()) return 0.0;
  const auto out = evaluate_formula_single_row(prog, param_values, data_values);
  return out[0];
}

void check_rel(double actual, double expected, double tol = 1e-15) {
  const double scale = std::fabs(expected) > 0.0 ? std::fabs(expected) : 1.0;
  CHECK(std::fabs(actual - expected) <= tol * scale);
}

std::string refusal_message(const std::string& text, const std::vector<std::string>& params,
                            const std::vector<std::string>& data, int max_order = 0) {
  try {
    (void)lf::compile_formula(text, params, data, max_order);
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  FAIL("expected std::invalid_argument for formula: " << text);
  return {};
}

bool starts_with(const std::string& s, const std::string& prefix) {
  return s.rfind(prefix, 0) == 0;
}

}  // namespace

TEST_CASE("formula precedence, whitespace, and numeric literals") {
  check_rel(formula_value_on_host("-x^2", {"x"}, {3.0}), -9.0);
  check_rel(formula_value_on_host("2^3^2", {}, {}), 512.0);
  check_rel(formula_value_on_host("2^-1", {}, {}), 0.5);
  check_rel(formula_value_on_host("2**3", {}, {}), 8.0);
  check_rel(formula_value_on_host("a-b-c", {"a", "b", "c"}, {10.0, 3.0, 2.0}), 5.0);
  check_rel(formula_value_on_host("a/b/c", {"a", "b", "c"}, {12.0, 3.0, 2.0}), 2.0);
  check_rel(formula_value_on_host("-a*b", {"a", "b"}, {2.0, 3.0}), -6.0);
  check_rel(formula_value_on_host("2*-a", {"a"}, {3.0}), -6.0);
  check_rel(formula_value_on_host("(a+b)*c", {"a", "b", "c"}, {2.0, 3.0, 4.0}), 20.0);
  check_rel(formula_value_on_host("+a", {"a"}, {3.5}), 3.5);
  check_rel(formula_value_on_host(" a\t+ b ", {"a", "b"}, {2.0, 3.0}), 5.0);
  check_rel(formula_value_on_host("1.5e-3*a", {"a"}, {4.0}), 1.5e-3 * 4.0);
  check_rel(formula_value_on_host(".5*a", {"a"}, {6.0}), 0.5 * 6.0);
  check_rel(formula_value_on_host("2.*a", {"a"}, {3.5}), 2.0 * 3.5);
  check_rel(formula_value_on_host("1e3*a", {"a"}, {2.5}), 1e3 * 2.5);
}

TEST_CASE("formula names and pi constant") {
  check_rel(formula_value_on_host("E", {"E"}, {2.5}), 2.5);
  check_rel(formula_value_on_host("I", {"I"}, {3.5}), 3.5);
  check_rel(formula_value_on_host("pi", {"pi"}, {7.0}), 7.0);
  check_rel(formula_value_on_host("x.mid", {"x.mid"}, {4.25}), 4.25);
  check_rel(formula_value_on_host(".x", {".x"}, {1.75}), 1.75);
  check_rel(formula_value_on_host("x0", {"x0"}, {5.5}), 5.5);
  check_rel(formula_value_on_host("beta+gamma", {"beta"}, {2.0}, {"gamma"}, {3.0}), 5.0);
  check_rel(formula_value_on_host("pi", {}, {}), 3.14159265358979323846);
}

TEST_CASE("formula built-in functions") {
  const double u = 0.7;
  const double a = 1.7;
  constexpr double tol = 1e-14;

  check_rel(formula_value_on_host("exp(u)", {"u"}, {u}), std::exp(u), tol);
  check_rel(formula_value_on_host("log(u)", {"u"}, {u}), std::log(u), tol);
  check_rel(formula_value_on_host("log1p(u)", {"u"}, {u}), std::log1p(u), tol);
  check_rel(formula_value_on_host("expm1(u)", {"u"}, {u}), std::expm1(u), tol);
  check_rel(formula_value_on_host("sqrt(u)", {"u"}, {u}), std::sqrt(u), tol);
  check_rel(formula_value_on_host("sin(u)", {"u"}, {u}), std::sin(u), tol);
  check_rel(formula_value_on_host("cos(u)", {"u"}, {u}), std::cos(u), tol);
  check_rel(formula_value_on_host("erfc(u)", {"u"}, {u}), std::erfc(u), tol);
  check_rel(formula_value_on_host("plogis(u)", {"u"}, {u}), 1.0 / (1.0 + std::exp(-u)), tol);
  check_rel(formula_value_on_host("pnorm(u)", {"u"}, {u}), 0.5 * std::erfc(-u / std::sqrt(2.0)), tol);
  check_rel(formula_value_on_host("pgumbel(u)", {"u"}, {u}), std::exp(-std::exp(-u)), tol);
  check_rel(formula_value_on_host("pcloglog(u)", {"u"}, {u}), 1.0 - std::exp(-std::exp(u)), tol);
  check_rel(formula_value_on_host("tanh(u)", {"u"}, {u}), std::tanh(u), tol);
  check_rel(formula_value_on_host("softplus(u)", {"u"}, {u}), std::log1p(std::exp(u)), tol);
  check_rel(formula_value_on_host("lgamma(a)", {"a"}, {a}), std::lgamma(a), tol);
  check_rel(formula_value_on_host("exprel(u)", {"u"}, {u}), std::expm1(u) / u, tol);
  check_rel(formula_value_on_host("reciprocal_gamma(a)", {"a"}, {a}), 1.0 / std::tgamma(a), tol);
}

TEST_CASE("formula powers, roots, and undefined domains") {
  CHECK(formula_value_on_host("x^y", {"x", "y"}, {0.0, 2.5}) == 0.0);
  check_rel(formula_value_on_host("x^2", {"x"}, {-3.0}), 9.0);
  CHECK(formula_value_on_host("sqrt(x)", {"x"}, {0.0}) == 0.0);

  const auto prog = lf::compile_formula("x^0.5", {"x"}, {}, 1);
  const auto out = evaluate_formula_single_row(prog, {4.0}, {});
  REQUIRE(prog.outputs.size() == 2);
  CHECK(prog.outputs[1].order == 1);
  CHECK(prog.outputs[1].position == 0);
  check_rel(out[1], 0.25);

  CHECK(!std::isfinite(formula_value_on_host("sqrt(-1)*a", {"a"}, {1.0})));
  CHECK(!std::isfinite(formula_value_on_host("log(-2)*a", {"a"}, {1.0})));
  CHECK(!std::isfinite(formula_value_on_host("a/0", {"a"}, {1.0})));
}

// Constants, the tail of erfc and the functions of a primitive, where SymEngine by itself loses digits, returns a real
// number for an undefined constant, forms huge exact integers or does not return. Expected values: mpmath, 200 bits.
TEST_CASE("formula constants and compositions that need care") {
  check_rel(formula_value_on_host("erfc(-x)", {"x"}, {-6.0}), 2.1519736712498913e-17, 1e-14);
  check_rel(formula_value_on_host("log(1.0000001)*x", {"x"}, {1.0}), 9.999999505838704e-08);
  check_rel(formula_value_on_host("2^0.1234567890123*x", {"x"}, {1.0}), 1.0893418703579705);
  check_rel(formula_value_on_host("sin(sqrt(2)+pi)*x+cos(sqrt(2)+pi)*y+sqrt(2)+pi", {"x", "y"}, {1.0, 1.0}),
            3.4120965752047785);

  const double sin_plogis[3] = {0.543366870598964, 0.20522161611724865, -0.06302595867573499};
  const double cos_sqrt[3] = {0.8537127002247337, -0.4753723325589059, 0.08085997074423168};
  const auto s = evaluate_formula_single_row(lf::compile_formula("sin(plogis(x))", {"x"}, {}, 2), {0.3}, {});
  const auto c = evaluate_formula_single_row(lf::compile_formula("cos(sqrt(x))", {"x"}, {}, 2), {0.3}, {});
  REQUIRE(s.size() == 3);
  REQUIRE(c.size() == 3);
  for (int o = 0; o < 3; ++o) {
    check_rel(s[o], sin_plogis[o], 1e-14);
    check_rel(c[o], cos_sqrt[o], 1e-14);
  }

  CHECK(std::isnan(formula_value_on_host("sqrt(-1)^2*x", {"x"}, {1.0})));
  CHECK(std::isnan(formula_value_on_host("1/0-1/0+x", {"x"}, {1.0})));
  CHECK(formula_value_on_host("x/(x+exp(1000))", {"x"}, {1.0}) == 0.0);
  CHECK(formula_value_on_host("(x/1000)^400", {"x"}, {1000.0}) == 1.0);
  CHECK(formula_value_on_host("(3*x)^9999999999", {"x"}, {0.3}) == 0.0);
  CHECK(std::isinf(formula_value_on_host("2^1000000000*x", {"x"}, {1.0})));
  CHECK(starts_with(refusal_message(std::string(300, '(') + "x" + std::string(300, ')'), {"x"}, {}),
                    "formula: does not parse at character "));
}

TEST_CASE("formula compiler refusals") {
  CHECK(refusal_message("A*foo", {"A", "xm"}, {"t"}) ==
        "formula: unknown name 'foo'; the parameters are A, xm and the data columns are t");
  CHECK(refusal_message("A*foo", {"A", "xm"}, {}) ==
        "formula: unknown name 'foo'; the parameters are A, xm and the data columns are none");
  CHECK(starts_with(refusal_message("abs(A)", {"A"}, {}),
                    "formula: unknown function 'abs'; the functions are "));
  CHECK(refusal_message("A", {"A", "A"}, {}) == "formula: the name 'A' is declared twice");
  CHECK(refusal_message("A", {"A"}, {"A"}) == "formula: the name 'A' is declared twice");
  CHECK(refusal_message("A", {"A"}, {}, 7) == "formula: the order must be between 0 and 6");
  CHECK(refusal_message("A", {"A"}, {}, -1) == "formula: the order must be between 0 and 6");

  struct SyntaxCase {
    const char* text;
    int pos;
  };
  const SyntaxCase syntax_cases[] = {
      {"", 1},
      {"A+", 3},
      {"(A", 3},
      {"A)", 2},
      {"A B", 3},
      {"2A", 2},
      {"A+*A", 3},
      {"exp()", 5},
      {"exp(A,A)", 6},
      {"exp", 4},
      {"A $ A", 3},
      {"1e999*A", 1},
  };
  for (const auto& sc : syntax_cases) {
    const std::string msg = refusal_message(sc.text, {"A", "B"}, {});
    const std::string prefix = "formula: does not parse at character " + std::to_string(sc.pos) + ": ";
    INFO("formula: ", std::string(sc.text), ", message: ", msg);
    CHECK(starts_with(msg, prefix));
  }
}
