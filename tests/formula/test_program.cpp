// Compiled formula programs (include/laplace/formula/compile_formula.hpp and
// include/laplace/formula/evaluate.hpp) against the mpmath/SymPy references
// (tools/reference/formula_reference.py) and structural properties of the
// generated programs, evaluated in Kokkos kernels on the default execution space.
#include <doctest/doctest.h>

#include <Kokkos_Core.hpp>

#include <laplace/distrib/core.hpp>
#include <laplace/formula/compile_formula.hpp>
#include <laplace/formula/evaluate.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> evaluate_formula_at_points(
    const laplace::formula::formula_program& program, const std::vector<std::vector<double>>& points) {
  const std::size_t n_points = points.size();
  const std::size_t n_outputs = program.outputs.size();
  const int n_cols = program.n_params + program.n_data;

  Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> h_pts("formula_pts_h", n_points, n_cols);
  for (std::size_t i = 0; i < n_points; ++i) {
    for (int c = 0; c < n_cols; ++c) h_pts(i, c) = points[i][static_cast<std::size_t>(c)];
  }
  Kokkos::View<double**, Kokkos::LayoutRight> d_pts("formula_pts_d", n_points, n_cols);
  Kokkos::deep_copy(d_pts, h_pts);

  const auto view = laplace::formula::make_formula_program_view(program);
  Kokkos::View<double**, Kokkos::LayoutRight> slots("formula_slots", n_points, program.n_slots);
  Kokkos::View<double**, Kokkos::LayoutRight> out("formula_out", n_points, n_outputs);

  Kokkos::parallel_for(
      "evaluate_formula_at_points", Kokkos::RangePolicy<>(0, n_points), KOKKOS_LAMBDA(const std::size_t i) {
        double* row_slots = slots.extent(1) > 0 ? &slots(i, 0) : nullptr;
        laplace::formula::load_formula_constants(view, row_slots);
        for (int j = 0; j < view.n_params; ++j) row_slots[view.param_slot(j)] = d_pts(i, j);
        for (int q = 0; q < view.n_data; ++q) row_slots[view.data_slot(q)] = d_pts(i, view.n_params + q);
        laplace::formula::evaluate_formula_row(view, row_slots);
        for (std::size_t q = 0; q < n_outputs; ++q) out(i, q) = row_slots[view.outputs(q).slot];
      });
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
}

Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> evaluate_constants_reuse(
    const laplace::formula::formula_program& program, const std::vector<double>& row1,
    const std::vector<double>& row2) {
  const std::size_t n_outputs = program.outputs.size();
  const int n_cols = program.n_params + program.n_data;

  Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> h_rows("reuse_rows_h", 2, n_cols);
  for (int c = 0; c < n_cols; ++c) {
    h_rows(0, c) = row1[static_cast<std::size_t>(c)];
    h_rows(1, c) = row2[static_cast<std::size_t>(c)];
  }
  Kokkos::View<double**, Kokkos::LayoutRight> d_rows("reuse_rows_d", 2, n_cols);
  Kokkos::deep_copy(d_rows, h_rows);

  const auto view = laplace::formula::make_formula_program_view(program);
  Kokkos::View<double*, Kokkos::LayoutRight> slots("reuse_slots", program.n_slots);
  Kokkos::View<double**, Kokkos::LayoutRight> out("reuse_out", 3, n_outputs);

  Kokkos::parallel_for(
      "evaluate_constants_reuse", Kokkos::RangePolicy<>(0, 1), KOKKOS_LAMBDA(const int) {
        double* s = slots.data();
        laplace::formula::load_formula_constants(view, s);
        const int seq[3] = {0, 1, 0};
        for (int step = 0; step < 3; ++step) {
          const int r = seq[step];
          for (int j = 0; j < view.n_params; ++j) s[view.param_slot(j)] = d_rows(r, j);
          for (int q = 0; q < view.n_data; ++q) s[view.data_slot(q)] = d_rows(r, view.n_params + q);
          laplace::formula::evaluate_formula_row(view, s);
          for (std::size_t q = 0; q < n_outputs; ++q) out(step, q) = s[view.outputs(q).slot];
        }
      });
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
}

namespace {

const std::string refdir = LAPLACE_REFERENCE_DIR;
namespace lf = laplace::formula;

struct FormulaSpec {
  const char* name;
  const char* text;
  std::vector<std::string> params;
  std::vector<std::string> data;
};

const std::vector<FormulaSpec>& formula_specs() {
  static const std::vector<FormulaSpec> specs = {
      {"logistic", "A*plogis((t-xm)/s)", {"A", "xm", "s"}, {"t"}},
      {"gompertz", "A*pgumbel((t-xm)/s)", {"A", "xm", "s"}, {"t"}},
      {"weibull", "Asym-Drop*exp(-exp(lrc)*t^pw)", {"Asym", "Drop", "lrc", "pw"}, {"t"}},
      {"hill", "E0+Emax*(x/EC50)^h/(1+(x/EC50)^h)", {"E0", "Emax", "EC50", "h"}, {"x"}},
      {"richards", "c+d*t+A*exp(-r*t-g*softplus((xm-t)/s))", {"c", "d", "A", "xm", "s", "g", "r"}, {"t"}},
      {"gammapulse", "A*b^a*t^(a-1)*exp(-b*t)*reciprocal_gamma(a)", {"A", "a", "b"}, {"t"}},
      {"probit", "A*pnorm((t-xm)/s)", {"A", "xm", "s"}, {"t"}},
      {"compartment", "D*ka*t*exp(-ka*t)*exprel((ka-ke)*t)", {"D", "ka", "ke"}, {"t"}},
      {"nested", "(Vm*z/(Km+z))*plogis((t-xm)/s)", {"Vm", "Km", "xm", "s"}, {"t", "z"}},
      {"elementary",
       "a*log(1+b^2*x)+c*sqrt(1+b^2*x)+sin(a*x)*cos(c)+log1p(b*x)*expm1(-c*x)+erfc(a*x)+tanh(b*x)+lgamma(1+c*x)",
       {"a", "b", "c"},
       {"x"}},
  };
  return specs;
}

std::vector<std::string> split_char(const std::string& s, char sep) {
  std::vector<std::string> parts;
  std::size_t start = 0;
  while (true) {
    const std::size_t pos = s.find(sep, start);
    if (pos == std::string::npos) {
      parts.push_back(s.substr(start));
      break;
    }
    parts.push_back(s.substr(start, pos - start));
    start = pos + 1;
  }
  return parts;
}

std::string strip_cr(std::string line) {
  if (!line.empty() && line.back() == '\r') line.pop_back();
  return line;
}

std::map<std::string, std::vector<std::vector<double>>> read_formula_points(const std::string& path) {
  std::ifstream in(path);
  REQUIRE_MESSAGE(in.good(), "cannot open " << path);
  std::map<std::string, std::vector<std::vector<double>>> pts;
  std::string line;
  std::getline(in, line);  // header
  while (std::getline(in, line)) {
    line = strip_cr(std::move(line));
    if (line.empty()) continue;
    const auto cols = split_char(line, ',');
    REQUIRE(cols.size() == 3);
    const std::string& fname = cols[0];
    const std::size_t idx = static_cast<std::size_t>(std::stoi(cols[1]));
    const auto vals_s = split_char(cols[2], ';');
    std::vector<double> vals;
    vals.reserve(vals_s.size());
    for (const auto& vs : vals_s) vals.push_back(std::strtod(vs.c_str(), nullptr));
    auto& vec = pts[fname];
    if (vec.size() <= idx) vec.resize(idx + 1);
    vec[idx] = std::move(vals);
  }
  return pts;
}

using RefValues = std::map<std::string, std::map<int, std::map<int, std::map<int, double>>>>;

RefValues read_formula_values(const std::string& path) {
  std::ifstream in(path);
  REQUIRE_MESSAGE(in.good(), "cannot open " << path);
  RefValues ref;
  std::string line;
  std::getline(in, line);  // header
  while (std::getline(in, line)) {
    line = strip_cr(std::move(line));
    if (line.empty()) continue;
    const auto cols = split_char(line, ',');
    REQUIRE(cols.size() == 5);
    const std::string& fname = cols[0];
    const int pt = std::stoi(cols[1]);
    const int ord = std::stoi(cols[2]);
    const int pos = std::stoi(cols[3]);
    const double hi = std::strtod(cols[4].c_str(), nullptr);
    ref[fname][pt][ord][pos] = hi;
  }
  return ref;
}

// Bounds, twice the errors measured with gcc or 1.5 times those of the CUDA build where these are larger, in units of 2^-53 times the largest entry of the same order at the same
// point, one row per formula of formula_specs().
constexpr double program_bound[10][7] = {
    {3.0, 7.6, 9.3, 9.6, 51.0, 74.0, 480.0},  // logistic
    {49.0, 52.0, 54.0, 46.0, 61.0, 180.0, 360.0},  // gompertz
    {2.0, 5.0, 28.0, 320.0, 53.0, 200.0, 290.0},  // weibull
    {2.5, 4.0, 55.0, 620.0, 8400.0, 1.7e4, 4.5e5},  // hill
    {3.2, 3.8, 51.0, 52.0, 51.0, 50.0, 82.0},  // richards
    {38.0, 39.0, 37.0, 88.0, 1100.0, 1.3e4, 6.5e4},  // gammapulse
    {5.1, 2.3, 3.7, 8.3, 62.0, 7.2, 130.0},  // probit
    {6.8, 8.3, 9.0, 11.0, 25.0, 85.0, 720.0},  // compartment
    {2.5, 2.5, 3.5, 4.0, 3.5, 6.3, 8.6},  // nested
    {2.4, 3.0, 3.8, 3.3, 15.0, 18.0, 46.0},  // elementary
};

// Bounds, three times the measured errors, at two points where the formula as written cancels, which the program keeps:
// hill at x = 1000, where u/(1+u) is within 3e-5 of 1, and gammapulse at a = 60, b = 3, t = 15, where the derivatives
// in a are sums of large terms of both signs.
constexpr double cancelling_bound[2][7] = {
    {2.0, 280.0, 3.3e5, 7.4e5, 2.8e6, 1.2e8, 7.6e8},  // hill (cancelling)
    {2.0, 12.0, 110.0, 1300.0, 3900.0, 5.3e4, 2.1e7},  // gammapulse (cancelling)
};

double bound_at(std::size_t formula, std::size_t point, int order) {
  if (formula == 3 && point == 4) return cancelling_bound[0][order];
  if (formula == 5 && point == 5) return cancelling_bound[1][order];
  return program_bound[formula][order];
}

}  // namespace

TEST_CASE("formula programs against mpmath, orders 0 to 6") {
  const auto all_points = read_formula_points(refdir + "/formula_points.csv");
  const auto all_values = read_formula_values(refdir + "/formula_values.csv");
  const auto& specs = formula_specs();
  const bool print_err = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  const double eps_scale = std::ldexp(1.0, -53);

  for (std::size_t f = 0; f < specs.size(); ++f) {
    const auto& spec = specs[f];
    const std::string fname(spec.name);
    const auto pts_it = all_points.find(fname);
    REQUIRE_MESSAGE(pts_it != all_points.end(), "missing points for " << fname);
    const auto& pts = pts_it->second;

    const auto prog = lf::compile_formula(spec.text, spec.params, spec.data, 6);
    const auto out = evaluate_formula_at_points(prog, pts);

    std::map<std::pair<int, int>, std::size_t> out_index;
    for (std::size_t q = 0; q < prog.outputs.size(); ++q) {
      out_index[{prog.outputs[q].order, prog.outputs[q].position}] = q;
    }

    const auto val_f_it = all_values.find(fname);
    double worst_err[2][7] = {};  // [0] the ordinary points, [1] the cancelling one
    int worst_pt[2][7] = {};
    int worst_pos[2][7] = {};
    std::size_t n_bad = 0;
    std::size_t n_missing = 0;

    for (std::size_t p = 0; p < pts.size(); ++p) {
      const int pi = static_cast<int>(p);
      const int g = (f == 3 && p == 4) || (f == 5 && p == 5) ? 1 : 0;
      for (int ord = 0; ord <= 6; ++ord) {
        const std::map<int, double>* ref_ord = nullptr;
        if (val_f_it != all_values.end()) {
          const auto pt_it = val_f_it->second.find(pi);
          if (pt_it != val_f_it->second.end()) {
            const auto ord_it = pt_it->second.find(ord);
            if (ord_it != pt_it->second.end()) ref_ord = &ord_it->second;
          }
        }

        double scale = 0.0;
        if (ref_ord != nullptr) {
          for (const auto& kv : *ref_ord) {
            scale = std::max(scale, std::fabs(kv.second));
            if (kv.second != 0.0 && out_index.find({ord, kv.first}) == out_index.end()) ++n_missing;
          }
        }
        if (scale == 0.0) scale = 1.0;

        auto check_entry = [&](int pos, double hi) {
          const auto oit = out_index.find({ord, pos});
          const double y = oit != out_index.end() ? out(p, oit->second) : 0.0;
          if (std::isfinite(hi) && !std::isfinite(y)) {
            ++n_bad;
            return;
          }
          const double err = std::fabs(y - hi) / (scale * eps_scale);
          if (err > worst_err[g][ord]) {
            worst_err[g][ord] = err;
            worst_pt[g][ord] = pi;
            worst_pos[g][ord] = pos;
          }
        };

        if (fname == "richards" && ord >= 4) {
          if (ref_ord != nullptr) {
            for (const auto& kv : *ref_ord) check_entry(kv.first, kv.second);
          }
        } else {
          const int n_pos = laplace::distrib::sym_tensor_size(static_cast<int>(spec.params.size()), ord);
          for (int pos = 0; pos < n_pos; ++pos) {
            double hi = 0.0;
            if (ref_ord != nullptr) {
              const auto it = ref_ord->find(pos);
              if (it != ref_ord->end()) hi = it->second;
            }
            check_entry(pos, hi);
          }
        }
      }
    }

    INFO(fname, ": non-finite errors = ", n_bad, ", missing outputs = ", n_missing);
    CHECK(n_bad == 0);
    CHECK(n_missing == 0);
    for (int g = 0; g < 2; ++g) {
      if (g == 1 && f != 3 && f != 5) continue;
      for (int ord = 0; ord <= 6; ++ord) {
        INFO(fname, " order ", ord, ": max ", worst_err[g][ord], " at point ", worst_pt[g][ord], " pos ",
             worst_pos[g][ord]);
        if (print_err) {
          std::printf("%s%s[%d]: max %.3g at point %d pos %d\n", spec.name, g == 1 ? " (cancelling)" : "", ord,
                      worst_err[g][ord], worst_pt[g][ord], worst_pos[g][ord]);
        }
        CHECK(worst_err[g][ord] <= (g == 0 ? program_bound[f][ord] : cancelling_bound[f == 3 ? 0 : 1][ord]));
      }
    }
  }
}

TEST_CASE("formula programs of a lower order agree with order 6") {
  const auto all_points = read_formula_points(refdir + "/formula_points.csv");
  const auto& specs = formula_specs();
  const int indices[3] = {0, 3, 8};  // logistic, hill, nested

  for (int idx : indices) {
    const auto& spec = specs[static_cast<std::size_t>(idx)];
    const std::string fname(spec.name);
    const auto& pts = all_points.at(fname);

    const auto prog6 = lf::compile_formula(spec.text, spec.params, spec.data, 6);
    const auto out6 = evaluate_formula_at_points(prog6, pts);

    for (int m = 0; m <= 5; ++m) {
      const auto prog_m = lf::compile_formula(spec.text, spec.params, spec.data, m);
      const auto out_m = evaluate_formula_at_points(prog_m, pts);

      std::vector<std::size_t> q6_for_m;
      for (std::size_t q = 0; q < prog6.outputs.size(); ++q) {
        if (prog6.outputs[q].order <= m) q6_for_m.push_back(q);
      }
      REQUIRE_MESSAGE(prog_m.outputs.size() == q6_for_m.size(), fname << " order " << m);
      for (std::size_t q = 0; q < prog_m.outputs.size(); ++q) {
        CHECK(prog_m.outputs[q].order == prog6.outputs[q6_for_m[q]].order);
        CHECK(prog_m.outputs[q].position == prog6.outputs[q6_for_m[q]].position);
      }

      for (std::size_t p = 0; p < pts.size(); ++p) {
        double scale[7] = {};
        for (std::size_t q = 0; q < prog_m.outputs.size(); ++q) {
          const int ord = prog_m.outputs[q].order;
          scale[ord] = std::max(scale[ord], std::fabs(out6(p, q6_for_m[q])));
        }
        for (int ord = 0; ord <= m; ++ord) {
          if (scale[ord] == 0.0) scale[ord] = 1.0;
        }
        for (std::size_t q = 0; q < prog_m.outputs.size(); ++q) {
          const int ord = prog_m.outputs[q].order;
          const double ym = out_m(p, q);
          const double y6 = out6(p, q6_for_m[q]);
          // each program is within its bound of the exact value
          CHECK(std::fabs(ym - y6) <= 2.0 * bound_at(static_cast<std::size_t>(idx), p, ord) * 0x1p-53 * scale[ord]);
        }
      }
    }
  }
}

TEST_CASE("formula outputs are packed as sym_tensor") {
  const auto prog = lf::compile_formula("exp(a+2*b+3*c)", {"a", "b", "c"}, {}, 3);
  REQUIRE(prog.outputs.size() == 1 + 3 + 6 + 10);

  const auto out = evaluate_formula_at_points(prog, {{0.0, 0.0, 0.0}});
  std::map<std::pair<int, int>, double> vals;
  for (std::size_t q = 0; q < prog.outputs.size(); ++q) {
    vals[{prog.outputs[q].order, prog.outputs[q].position}] = out(0, q);
  }

  const double w[3] = {1.0, 2.0, 3.0};
  REQUIRE(vals.count({0, 0}) == 1);
  CHECK(std::fabs(vals[{0, 0}] - 1.0) <= 1e-14);

  for (int i = 0; i < 3; ++i) {
    const int pos = laplace::distrib::sym_tensor_position<3, 1>({i});
    REQUIRE(vals.count({1, pos}) == 1);
    const double expected = w[i];
    CHECK(std::fabs(vals[{1, pos}] - expected) <= 1e-14 * std::fabs(expected));
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = i; j < 3; ++j) {
      const int pos = laplace::distrib::sym_tensor_position<3, 2>({i, j});
      REQUIRE(vals.count({2, pos}) == 1);
      const double expected = w[i] * w[j];
      CHECK(std::fabs(vals[{2, pos}] - expected) <= 1e-14 * std::fabs(expected));
    }
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = i; j < 3; ++j) {
      for (int k = j; k < 3; ++k) {
        const int pos = laplace::distrib::sym_tensor_position<3, 3>({i, j, k});
        REQUIRE(vals.count({3, pos}) == 1);
        const double expected = w[i] * w[j] * w[k];
        CHECK(std::fabs(vals[{3, pos}] - expected) <= 1e-14 * std::fabs(expected));
      }
    }
  }
}

TEST_CASE("formula programs keep only nonzero outputs") {
  const auto lin = lf::compile_formula("a*x+b", {"a", "b"}, {"x"}, 6);
  REQUIRE(lin.outputs.size() == 3);
  CHECK(lin.outputs[0].order == 0);
  CHECK(lin.outputs[0].position == 0);
  CHECK(lin.outputs[1].order == 1);
  CHECK(lin.outputs[1].position == 0);
  CHECK(lin.outputs[2].order == 1);
  CHECK(lin.outputs[2].position == 1);

  const auto out = evaluate_formula_at_points(lin, {{2.0, 3.0, 5.0}});
  CHECK(out(0, 0) == 13.0);
  CHECK(out(0, 1) == 5.0);
  CHECK(out(0, 2) == 1.0);

  for (const auto& spec : formula_specs()) {
    const auto prog = lf::compile_formula(spec.text, spec.params, spec.data, 6);
    const int first_temp = static_cast<int>(prog.constants.size()) + prog.n_data + prog.n_params;
    for (const auto& inst : prog.instructions) {
      CHECK(inst.target >= first_temp);
      CHECK(inst.target < prog.n_slots);
    }
    for (std::size_t q = 1; q < prog.outputs.size(); ++q) {
      const auto prev = std::make_pair(prog.outputs[q - 1].order, prog.outputs[q - 1].position);
      const auto curr = std::make_pair(prog.outputs[q].order, prog.outputs[q].position);
      CHECK(prev < curr);
    }
  }
}

TEST_CASE("formula constants survive from row to row") {
  const auto& spec = formula_specs()[2];  // weibull
  const auto prog = lf::compile_formula(spec.text, spec.params, spec.data, 2);
  const std::vector<double> row1 = {160.0, 115.0, -5.5, 2.5, 6.0};
  const std::vector<double> row2 = {180.0, 90.0, -4.0, 1.8, 15.0};

  const auto res = evaluate_constants_reuse(prog, row1, row2);
  REQUIRE(res.extent(0) == 3);
  REQUIRE(res.extent(1) == prog.outputs.size());
  for (std::size_t q = 0; q < prog.outputs.size(); ++q) {
    const double first = res(0, q);
    const double third = res(2, q);
    CHECK(std::memcmp(&first, &third, sizeof(double)) == 0);
  }
}
