// Special nonlinear models (include/laplace/engine/nonlinear_models.hpp):
// formula text rewriting, log_time helper, and compiled formula evaluation to
// order 6 against mpmath/SymPy reference values (tools/reference/nonlinear_models.py).

#include <doctest/doctest.h>

#include <Kokkos_Core.hpp>

#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/engine/nonlinear_models.hpp>
#include <laplace/formula/compile_formula.hpp>
#include <laplace/formula/evaluate.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> evaluate_nonlinear_model_at_points(
    const laplace::formula::formula_program& program, const std::vector<std::vector<double>>& points) {
  const std::size_t n_points = points.size();
  const std::size_t n_outputs = program.outputs.size();
  const int n_cols = program.n_params + program.n_data;

  Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> h_pts("nl_pts_h", n_points, n_cols);
  for (std::size_t i = 0; i < n_points; ++i) {
    for (int c = 0; c < n_cols; ++c) h_pts(i, c) = points[i][static_cast<std::size_t>(c)];
  }
  Kokkos::View<double**, Kokkos::LayoutRight> d_pts("nl_pts_d", n_points, n_cols);
  Kokkos::deep_copy(d_pts, h_pts);

  const auto view = laplace::formula::make_formula_program_view(program);
  Kokkos::View<double**, Kokkos::LayoutRight> slots("nl_slots", n_points, program.n_slots);
  Kokkos::View<double**, Kokkos::LayoutRight> out("nl_out", n_points, n_outputs);

  Kokkos::parallel_for(
      "evaluate_nonlinear_model_at_points", Kokkos::RangePolicy<>(0, n_points), KOKKOS_LAMBDA(const std::size_t i) {
        double* row_slots = slots.extent(1) > 0 ? &slots(i, 0) : nullptr;
        laplace::formula::load_formula_constants(view, row_slots);
        for (int j = 0; j < view.n_params; ++j) row_slots[view.param_slot(j)] = d_pts(i, j);
        for (int q = 0; q < view.n_data; ++q) row_slots[view.data_slot(q)] = d_pts(i, view.n_params + q);
        laplace::formula::evaluate_formula_row(view, row_slots);
        for (std::size_t q = 0; q < n_outputs; ++q) out(i, q) = row_slots[view.outputs(q).slot];
      });
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
}

namespace {

namespace le = laplace::engine;
namespace lf = laplace::formula;
namespace lb = laplace::bijector;

const std::string refdir = LAPLACE_REFERENCE_DIR;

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

bool reads_identifier(const std::string& formula, const std::string& name) {
  const std::size_t n = formula.size();
  std::size_t i = 0;
  auto is_start = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; };
  auto is_cont = [&](char c) { return is_start(c) || (c >= '0' && c <= '9'); };
  while (i < n) {
    if (is_start(formula[i])) {
      std::size_t j = i + 1;
      while (j < n && is_cont(formula[j])) ++j;
      if (j - i == name.size() && formula.compare(i, j - i, name) == 0) return true;
      i = j;
    } else {
      ++i;
    }
  }
  return false;
}

using PointMap = std::map<std::pair<std::string, int>, std::vector<std::vector<double>>>;
using RefValues = std::map<std::pair<std::string, int>, std::map<int, std::map<int, std::map<int, double>>>>;

PointMap read_model_points(const std::string& path) {
  std::ifstream in(path);
  REQUIRE_MESSAGE(in.good(), "cannot open " << path);
  PointMap pts;
  std::string line;
  std::getline(in, line);  // header
  while (std::getline(in, line)) {
    line = strip_cr(std::move(line));
    if (line.empty()) continue;
    const auto cols = split_char(line, ',');
    REQUIRE(cols.size() == 4);
    const std::string& mname = cols[0];
    const int scale = std::stoi(cols[1]);
    const std::size_t idx = static_cast<std::size_t>(std::stoi(cols[2]));
    const auto vals_s = split_char(cols[3], ';');
    std::vector<double> vals;
    vals.reserve(vals_s.size());
    for (const auto& vs : vals_s) vals.push_back(std::strtod(vs.c_str(), nullptr));
    auto& vec = pts[{mname, scale}];
    if (vec.size() <= idx) vec.resize(idx + 1);
    vec[idx] = std::move(vals);
  }
  return pts;
}

RefValues read_model_values(const std::string& path) {
  std::ifstream in(path);
  REQUIRE_MESSAGE(in.good(), "cannot open " << path);
  RefValues ref;
  std::string line;
  std::getline(in, line);  // header
  while (std::getline(in, line)) {
    line = strip_cr(std::move(line));
    if (line.empty()) continue;
    const auto cols = split_char(line, ',');
    REQUIRE(cols.size() == 6);
    const std::string& mname = cols[0];
    const int scale = std::stoi(cols[1]);
    const int pt = std::stoi(cols[2]);
    const int ord = std::stoi(cols[3]);
    const int pos = std::stoi(cols[4]);
    const double hi = std::strtod(cols[5].c_str(), nullptr);
    ref[{mname, scale}][pt][ord][pos] = hi;
  }
  return ref;
}

// Largest measured error of each order (gcc, units of 2^-53), doubled plus 4. The largest errors of
// compartment1 are at one point, an absorption rate far below the elimination rate at a late time. Four entries
// that a CUDA build exceeds are 1.5 times the error measured there: logistic4, michaelis_menten and hill at
// order 6, richards5 at order 4.
constexpr double bound_scale1[12][7] = {
    {6.8, 6.8, 9.1, 10, 98, 16, 20},
    {7.9, 7.2, 11, 11, 1.1e+02, 26, 96},
    {8, 12, 89, 86, 1.3e+02, 87, 2.3e+02},
    {65, 68, 68, 66, 64, 63, 69},
    {4, 6.2, 3.7e+02, 3.8e+02, 4.2e+02, 3.6e+02, 6.5e+02},
    {6.7, 6.4, 8.1, 31, 37, 9.7e+02, 4.6e+03},
    {8.3, 6, 1.2e+02, 1.2e+02, 1.2e+02, 1e+02, 2.9e+02},
    {7.5, 7.9, 56, 52, 54, 49, 50},
    {4, 5.4, 85, 79, 79, 71, 66},
    {59, 59, 56, 52, 53, 49, 47},
    {1.2e+02, 2e+02, 4.2e+03, 1.5e+05, 1.5e+06, 3.5e+07, 1.6e+09},
    {4.4e+02, 4.4e+02, 4.4e+02, 4.4e+02, 4.3e+02, 4.3e+02, 4.3e+02},
};

constexpr double bound_scale0[12][7] = {
    {6, 6.3, 7.3, 8.1, 7.9, 11, 6.5},
    {4, 4, 5, 5.2, 11, 7.9, 8.6},
    {4, 6.5, 24, 17, 13, 24, 6e+02},
    {4, 5.7, 6.5, 6.5, 5.8, 14, 29},
    {4, 6.8, 5.7, 7.8, 18, 8.5, 5.2},
    {4, 6.4, 9.4, 12, 8.8, 13, 17},
    {4, 7.2, 5.4, 7.3, 43, 31, 18},
    {6.5, 7.9, 9.2, 7.5, 6.3, 10, 5},
    {6, 5, 4.5, 5.2, 7.1, 6.1, 5.8},
    {4, 6.1, 5.4, 7.7, 6.5, 4, 6.2},
    {7.3, 6.1, 12, 9, 15, 17, 44},
    {4, 6.1, 6.1, 6.2, 4, 7, 6.7},
};

}  // namespace

TEST_CASE("nonlinear models: against mpmath to order 6") {
  const auto all_points = read_model_points(refdir + "/nonlinear_models_points.csv");
  const auto all_values = read_model_values(refdir + "/nonlinear_models_values.csv");
  const auto& table = le::nonlinear_model_table();
  REQUIRE(table.size() == 12);
  const double eps_scale = std::ldexp(1.0, -53);

  for (std::size_t m = 0; m < table.size(); ++m) {
    const auto& entry = table[m];
    std::vector<std::string> param_names;
    param_names.reserve(entry.parameters.size());
    for (const auto& p : entry.parameters) param_names.push_back(p.name);

    std::vector<std::size_t> bound_data_idx;
    std::vector<std::string> data_names;
    for (std::size_t k = 0; k < entry.data.size(); ++k) {
      if (reads_identifier(entry.formula, entry.data[k])) {
        bound_data_idx.push_back(k);
        data_names.push_back(entry.data[k]);
      }
    }
    if (entry.reads_log_time) data_names.push_back("log_t");

    for (int scale : {1, 0}) {
      const auto links =
          scale == 1
              ? le::nonlinear_model_default_links(entry.kind)
              : std::vector<lb::scalar_bijector>(entry.parameters.size(),
                                                 lb::scalar_bijector{lb::scalar_bijector_map::identity});
      const std::string text = le::nonlinear_model_formula(entry.kind, links);
      const auto prog = lf::compile_formula(text, param_names, data_names, 6);

      const auto pts_it = all_points.find({entry.name, scale});
      REQUIRE_MESSAGE(pts_it != all_points.end(), "missing points for " << entry.name << " scale " << scale);
      const auto& raw_pts = pts_it->second;

      const std::size_t n_params = entry.parameters.size();
      std::vector<std::vector<double>> eval_pts;
      eval_pts.reserve(raw_pts.size());
      for (const auto& rp : raw_pts) {
        REQUIRE(rp.size() == n_params + entry.data.size());
        std::vector<double> ep;
        ep.reserve(n_params + data_names.size());
        for (std::size_t j = 0; j < n_params; ++j) ep.push_back(rp[j]);
        for (std::size_t k : bound_data_idx) ep.push_back(rp[n_params + k]);
        if (entry.reads_log_time) ep.push_back(le::nonlinear_model_log_time({rp.back()})[0]);
        eval_pts.push_back(std::move(ep));
      }

      const auto out = evaluate_nonlinear_model_at_points(prog, eval_pts);

      std::map<std::pair<int, int>, std::size_t> out_index;
      for (std::size_t q = 0; q < prog.outputs.size(); ++q) {
        out_index[{prog.outputs[q].order, prog.outputs[q].position}] = q;
      }

      const auto val_it = all_values.find({entry.name, scale});
      double worst_err[7] = {};
      int worst_pt[7] = {};
      int worst_pos[7] = {};
      std::size_t n_nonfinite = 0;
      std::size_t n_tiny_bad = 0;

      for (std::size_t p = 0; p < eval_pts.size(); ++p) {
        for (std::size_t q = 0; q < prog.outputs.size(); ++q) {
          if (!std::isfinite(out(p, q))) ++n_nonfinite;
        }
        const int pi = static_cast<int>(p);
        for (int ord = 0; ord <= 6; ++ord) {
          const std::map<int, double>* ref_ord = nullptr;
          if (val_it != all_values.end()) {
            const auto pt_it = val_it->second.find(pi);
            if (pt_it != val_it->second.end()) {
              const auto ord_it = pt_it->second.find(ord);
              if (ord_it != pt_it->second.end()) ref_ord = &ord_it->second;
            }
          }

          double ref_max = 0.0;
          if (ref_ord != nullptr) {
            for (const auto& kv : *ref_ord) ref_max = std::max(ref_max, std::fabs(kv.second));
          }

          auto check_entry = [&](int pos, double hi) {
            const auto oit = out_index.find({ord, pos});
            const double y = oit != out_index.end() ? out(p, oit->second) : 0.0;
            if (!std::isfinite(y)) {
              ++n_nonfinite;
              return;
            }
            if (ref_max < 1e-280) {
              if (!(std::fabs(y) < 1e-270)) ++n_tiny_bad;
              return;
            }
            const double err = std::fabs(y - hi) / (ref_max * eps_scale);
            if (err > worst_err[ord]) {
              worst_err[ord] = err;
              worst_pt[ord] = pi;
              worst_pos[ord] = pos;
            }
          };

          if (entry.kind == le::nonlinear_model_kind::richards5 && ord >= 4) {
            if (ref_ord != nullptr) {
              for (const auto& kv : *ref_ord) check_entry(kv.first, kv.second);
            }
          } else {
            const int n_pos = laplace::distrib::sym_tensor_size(static_cast<int>(n_params), ord);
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

      std::printf("MEASURE %s scale %d:", entry.name.c_str(), scale);
      for (int ord = 0; ord <= 6; ++ord) std::printf(" %.3g (point %d)", worst_err[ord], worst_pt[ord]);
      std::printf("\n");

      INFO(entry.name, " scale ", scale, ": non-finite = ", n_nonfinite, ", tiny-scale failures = ", n_tiny_bad);
      CHECK(n_nonfinite == 0);
      CHECK(n_tiny_bad == 0);

      for (int ord = 0; ord <= 6; ++ord) {
        const double bound = scale == 1 ? bound_scale1[m][ord] : bound_scale0[m][ord];
        INFO(entry.name, " scale ", scale, " order ", ord, ": max ", worst_err[ord], " at point ", worst_pt[ord],
             " pos ", worst_pos[ord]);
        CHECK(worst_err[ord] <= bound);
      }
    }
  }
}

TEST_CASE("nonlinear models: formula text under the links") {
  CHECK(le::nonlinear_model_formula(le::nonlinear_model_kind::hill,
                                    le::nonlinear_model_default_links(le::nonlinear_model_kind::hill)) ==
        "L * plogis(exp(h) * (K - log_t)) + A * plogis(exp(h) * (log_t - K))");

  CHECK(le::nonlinear_model_formula(le::nonlinear_model_kind::biexponential,
                                    le::nonlinear_model_default_links(le::nonlinear_model_kind::biexponential)) ==
        "A1 * exp(-exp(r1) * t) + A2 * exp(-exp(r2) * t)");

  const std::vector<lb::scalar_bijector> id3(3, lb::scalar_bijector{lb::scalar_bijector_map::identity});
  CHECK(le::nonlinear_model_formula(le::nonlinear_model_kind::logistic3, id3) == "A * plogis((t - xm) / s)");
}

TEST_CASE("nonlinear models: log time") {
  const auto res = le::nonlinear_model_log_time({0.0, 1.0});
  REQUIRE(res.size() == 2);
  CHECK(res[0] == -1e5);
  CHECK(res[1] == 0.0);

  CHECK_THROWS_AS((void)le::nonlinear_model_log_time({1.0, -0.5}), std::invalid_argument);
  CHECK_THROWS_AS((void)le::nonlinear_model_log_time({1.0, std::numeric_limits<double>::quiet_NaN()}),
                  std::invalid_argument);
}
