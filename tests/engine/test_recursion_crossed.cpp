// Tests for recursive row models whose series cross a grouping (gas(1, 1) Student t):
// mpmath reference, union vs nested route equivalence, finite differences, host twin,
// inner fit, information sparsity pattern, scratch vs stack route, and scratch refusal.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/distrib/generic_info.hpp>
#include <laplace/engine/inner_fit.hpp>

#include "recursion_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
using namespace engine_test;

lo::optimizer_vector point(const std::vector<double>& v) {
  lo::optimizer_vector x("x0", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-18;
  nt.stop_rule.resolution_multiple = 0.0;
  return nt;
}

// Sets the hook that forces the scratch route for its lifetime, and clears it when leaving the scope.
struct crossed_forced_scratch {
  crossed_forced_scratch() { le::detail_scratch::force_scratch_route = true; }
  ~crossed_forced_scratch() { le::detail_scratch::force_scratch_route = false; }
  crossed_forced_scratch(const crossed_forced_scratch&) = delete;
  crossed_forced_scratch& operator=(const crossed_forced_scratch&) = delete;
};

double worst_relative_diff(const std::vector<double>& a, const std::vector<double>& b) {
  REQUIRE(a.size() == b.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    worst = std::max(worst, std::fabs(a[i] - b[i]) / std::max(1.0, std::fabs(b[i])));
  }
  return worst;
}

void compare_union_and_nested(const le::row_model_spec& s, const std::vector<double>& x, const std::string& label,
                              bool print_errors) {
  le::row_model_spec s2 = s;
  s2.reduction.recursion.force_union = true;

  const le::row_model m = le::build_row_model(s, 2, 16);
  const le::row_model m2 = le::build_row_model(s2, 2, 16);
  CHECK(!m.rec.crossed);
  CHECK(m2.rec.crossed);

  const auto v = run(m, x, le::row_quantity::value);
  const auto v2 = run(m2, x, le::row_quantity::value);
  const double ev = std::fabs(v2.value - v.value) / std::max(1.0, std::fabs(v.value));
  CHECK(ev <= 1e-13);

  const auto g = run(m, x, le::row_quantity::gradient);
  const auto g2 = run(m2, x, le::row_quantity::gradient);
  const double eg = worst_relative_diff(g2.gradient, g.gradient);
  CHECK(eg <= 1e-13);

  const std::vector<double> ho = dense_information(m, run(m, x, le::row_quantity::observed_information));
  const std::vector<double> ho2 = dense_information(m2, run(m2, x, le::row_quantity::observed_information));
  const double eho = worst_relative_diff(ho2, ho);
  CHECK(eho <= 1e-13);

  const std::vector<double> he = dense_information(m, run(m, x, le::row_quantity::expected_information));
  const std::vector<double> he2 = dense_information(m2, run(m2, x, le::row_quantity::expected_information));
  const double ehe = worst_relative_diff(he2, he);
  CHECK(ehe <= 1e-13);

  if (print_errors) {
    MESSAGE(label, ": value ", ev, ", gradient ", eg, ", observed ", eho, ", expected ", ehe);
  }
}

void compare_scratch_and_stack(const le::row_model& m, const std::vector<double>& x, const std::string& label,
                               bool print_errors) {
  CHECK(m.rec.crossed);
  CHECK(m.rec.max_slots <= 32);

  struct quantity_case {
    le::row_quantity q;
    const char* name;
  };
  const quantity_case cases[] = {
      {le::row_quantity::value, "value"},
      {le::row_quantity::gradient, "gradient"},
      {le::row_quantity::observed_information, "observed_information"},
      {le::row_quantity::expected_information, "expected_information"},
  };
  for (const auto& c : cases) {
    const auto stack = run(m, x, c.q);
    le::row_assembly scratch;
    {
      crossed_forced_scratch g;
      scratch = run(m, x, c.q);
    }

    const double ev = std::fabs(scratch.value - stack.value) / std::max(1.0, std::fabs(stack.value));
    CHECK(ev <= 1e-13);
    if (c.q == le::row_quantity::value) {
      if (print_errors) MESSAGE(label, " ", std::string(c.name), ": max relative ", ev);
      continue;
    }

    const double eg = worst_relative_diff(scratch.gradient, stack.gradient);
    CHECK(eg <= 1e-13);
    if (c.q == le::row_quantity::gradient) {
      if (print_errors) MESSAGE(label, " ", std::string(c.name), ": max relative ", eg);
      continue;
    }

    const std::vector<double> hs = dense_information(m, stack);
    const std::vector<double> hr = dense_information(m, scratch);
    const double eh = worst_relative_diff(hr, hs);
    CHECK(eh <= 1e-13);
    if (print_errors) MESSAGE(label, " ", std::string(c.name), ": max relative ", eh);
  }
}

}  // namespace

TEST_CASE("engine: recursion crossed panel against mpmath") {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_gas_crossed.csv");
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  std::vector<double> x0(14, 0.0);
  std::map<std::tuple<std::string, int, int>, double> ref;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = detail::split_csv(line);
    const double v = detail::parse_hex(c[3]) + detail::parse_hex(c[4]);
    if (c[0] == "x0") x0[std::stoi(c[1])] = v;
    else ref[{c[0], std::stoi(c[1]), std::stoi(c[2])}] = v;
  }

  const bool print_errors = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  constexpr double bound = 2e-14;
  constexpr int N = 14;

  double worst_ev = 0.0, worst_eg = 0.0, worst_eh = 0.0;
  for (const int rows_per_block : {3, 16}) {
    const le::row_model m = le::build_row_model(gas_crossed_reference_spec(), 2, rows_per_block);
    CHECK(m.rec.crossed);
    const auto v = run(m, x0, le::row_quantity::value);
    const auto g = run(m, x0, le::row_quantity::gradient);
    const auto H = run(m, x0, le::row_quantity::observed_information);

    const double rv = ref.at({"value", -1, -1});
    const double ev = std::fabs(v.value - rv) / std::max(1.0, std::fabs(rv));

    double eg = 0.0;
    for (int i = 0; i < N; ++i) {
      const double r = ref.at({"grad", i, -1});
      eg = std::max(eg, std::fabs(g.gradient[i] - r) / std::max(1.0, std::fabs(r)));
    }

    const std::vector<double> Hd = dense_information(m, H);
    double eh = 0.0;
    for (int i = 0; i < N; ++i)
      for (int j = i; j < N; ++j) {
        const double r = ref.at({"hess", i, j});
        eh = std::max(eh, std::fabs(Hd[static_cast<std::size_t>(i) * N + j] - r) / std::max(1.0, std::fabs(r)));
      }

    worst_ev = std::max(worst_ev, ev);
    worst_eg = std::max(worst_eg, eg);
    worst_eh = std::max(worst_eh, eh);

    CHECK(ev <= bound);
    CHECK(eg <= bound);
    CHECK(eh <= bound);
  }
  if (print_errors) {
    MESSAGE(std::string("crossed mpmath: value "), worst_ev, ", gradient ", worst_eg, ", observed information ",
            worst_eh);
  }
}

TEST_CASE("engine: recursion union route equals the nested route") {
  const bool print_errors = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  const std::vector<double> x0 = detail::read_gas_reference_x0();
  for (const bool chart : {false, true}) {
    const le::row_model_spec s = gas_reference_spec(chart);
    compare_union_and_nested(s, x0, chart ? std::string("reference atanh") : std::string("reference identity"),
                             print_errors);
  }
  std::vector<double> truth;
  const le::row_model_spec s = gas_simulated_spec(6, 40, true, 31, &truth);
  compare_union_and_nested(s, truth, std::string("simulated"), print_errors);
}

TEST_CASE("engine: recursion crossed gradient against differences") {
  const bool print_errors = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  for (const bool firm_effect : {true, false}) {
    std::vector<double> truth;
    const le::row_model_spec s = gas_crossed_spec(20, 30, 5, 30, firm_effect, 41, &truth);
    const le::row_model m = le::build_row_model(s, 2, 16);
    CHECK(m.rec.crossed);
    CHECK(m.rec.max_slots > 32);

    const int N = m.n_coordinates();
    const auto g = run(m, truth, le::row_quantity::gradient);
    constexpr double h = 1e-5;
    double worst = 0.0, scale = 0.0;
    for (int k = 0; k < N; ++k) {
      std::vector<double> xp = truth, xm = truth;
      xp[k] += h;
      xm[k] -= h;
      const double fp = run(m, xp, le::row_quantity::value).value;
      const double fm = run(m, xm, le::row_quantity::value).value;
      const double fd = (fp - fm) / (2.0 * h);
      worst = std::max(worst, std::fabs(g.gradient[k] - fd));
      scale = std::max(scale, std::fabs(g.gradient[k]));
    }
    REQUIRE(scale > 0.0);
    CHECK(worst / scale <= 1e-8);
    if (print_errors) {
      MESSAGE(std::string(firm_effect ? "firm_effect=true" : "firm_effect=false"), ": gradient rel err ",
              worst / scale);
    }
  }
}

TEST_CASE("engine: recursion crossed observed information against differences") {
  const bool print_errors = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  for (const bool firm_effect : {true, false}) {
    std::vector<double> truth;
    const le::row_model_spec s = gas_crossed_spec(20, 30, 5, 30, firm_effect, 41, &truth);
    const le::row_model m = le::build_row_model(s, 2, 16);
    const int N = m.n_coordinates();

    const auto H_asm = run(m, truth, le::row_quantity::observed_information);
    const std::vector<double> H = dense_information(m, H_asm);

    for (int r = 0; r < N; ++r)
      for (int c = r + 1; c < N; ++c)
        CHECK(H[static_cast<std::size_t>(r) * N + c] == H[static_cast<std::size_t>(c) * N + r]);

    constexpr double h = 1e-5;
    double worst = 0.0, scale = 0.0;
    for (int k = 0; k < N; ++k) {
      std::vector<double> xp = truth, xm = truth;
      xp[k] += h;
      xm[k] -= h;
      const auto gp = run(m, xp, le::row_quantity::gradient);
      const auto gm = run(m, xm, le::row_quantity::gradient);
      for (int r = 0; r < N; ++r) {
        const double fd = (gp.gradient[r] - gm.gradient[r]) / (2.0 * h);
        const double entry = H[static_cast<std::size_t>(r) * N + k];
        worst = std::max(worst, std::fabs(entry - fd));
        scale = std::max(scale, std::fabs(entry));
      }
    }
    REQUIRE(scale > 0.0);
    CHECK(worst / scale <= 1e-6);
    if (print_errors) {
      MESSAGE(std::string(firm_effect ? "firm_effect=true" : "firm_effect=false"), ": observed info rel err ",
              worst / scale);
    }
  }
}

TEST_CASE("engine: recursion crossed expected information against a host twin") {
  const bool print_errors = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  for (const bool firm_effect : {true, false}) {
    std::vector<double> truth;
    const le::row_model_spec s = gas_crossed_spec(20, 30, 5, 30, firm_effect, 41, &truth);
    const le::row_model m = le::build_row_model(s, 2, 16);
    const int N = m.n_coordinates();
    const int n = static_cast<int>(s.y.size());
    const int R = s.n_predictors;
    const int NQ = R + 1;

    const auto E_asm = run(m, truth, le::row_quantity::expected_information);
    const std::vector<double> E = dense_information(m, E_asm);

    const std::vector<double> z0 = le::recursion_path<recursive_distribs>(m, truth);
    constexpr double h = 1e-6;
    std::vector<double> Z(static_cast<std::size_t>(n) * N, 0.0);
    for (int k = 0; k < N; ++k) {
      std::vector<double> xp = truth, xm = truth;
      xp[k] += h;
      xm[k] -= h;
      const std::vector<double> zp = le::recursion_path<recursive_distribs>(m, xp);
      const std::vector<double> zm = le::recursion_path<recursive_distribs>(m, xm);
      for (int t = 0; t < n; ++t) Z[static_cast<std::size_t>(t) * N + k] = (zp[t] - zm[t]) / (2.0 * h);
    }

    std::vector<double> twin(static_cast<std::size_t>(N) * N, 0.0);
    std::vector<double> K(static_cast<std::size_t>(NQ) * N, 0.0);
    std::vector<double> tmp(N, 0.0);
    for (int t = 0; t < n; ++t) {
      std::fill(K.begin(), K.end(), 0.0);
      for (const auto& d : s.design)
        for (int j = 0; j < d.width; ++j) {
          const int c = d.coefficient[static_cast<std::size_t>(t) * d.width + j];
          if (c >= 0) K[static_cast<std::size_t>(d.predictor) * N + c] += d.value[static_cast<std::size_t>(t) * d.width + j];
        }
      for (int k = 0; k < N; ++k) K[static_cast<std::size_t>(R) * N + k] = Z[static_cast<std::size_t>(t) * N + k];

      double eta[4] = {};
      for (int r = 0; r < R; ++r)
        for (int k = 0; k < N; ++k) eta[r] += K[static_cast<std::size_t>(r) * N + k] * truth[k];

      const double mu = eta[0] + z0[t];
      const double sigma = std::exp(eta[1]);
      const held_student dist =
          ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{mu, sigma, 5.0}, 5.0);
      const auto I = ld::distrib_expected_info<0>(dist);
      const double Imat[2][2] = {{I.v[0], I.v[1]}, {I.v[1], I.v[2]}};

      double J[2][5] = {};
      J[0][0] = 1.0;
      J[0][4] = 1.0;
      J[1][1] = sigma;

      double Mt[5][5] = {};
      for (int p = 0; p < NQ; ++p)
        for (int q = 0; q < NQ; ++q) {
          double v = 0.0;
          for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b) v += J[a][p] * Imat[a][b] * J[b][q];
          Mt[p][q] = v;
        }

      for (int p = 0; p < NQ; ++p) {
        for (int k = 0; k < N; ++k) {
          double v = 0.0;
          for (int q = 0; q < NQ; ++q) v += Mt[p][q] * K[static_cast<std::size_t>(q) * N + k];
          tmp[k] = v;
        }
        for (int r = 0; r < N; ++r) {
          const double kr = K[static_cast<std::size_t>(p) * N + r];
          if (kr == 0.0) continue;
          for (int c = 0; c < N; ++c) twin[static_cast<std::size_t>(r) * N + c] += kr * tmp[c];
        }
      }
    }

    double worst = 0.0, scale = 0.0;
    for (std::size_t idx = 0; idx < E.size(); ++idx) {
      worst = std::max(worst, std::fabs(E[idx] - twin[idx]));
      scale = std::max(scale, std::fabs(E[idx]));
    }
    REQUIRE(scale > 0.0);
    CHECK(worst / scale <= 1e-7);
    if (print_errors) {
      MESSAGE(std::string(firm_effect ? "firm_effect=true" : "firm_effect=false"), ": expected info rel err ",
              worst / scale);
    }
  }
}

TEST_CASE("engine: recursion crossed inner fit") {
  for (const bool firm_effect : {true, false}) {
    std::vector<double> truth;
    const le::row_model_spec s = gas_crossed_spec(20, 30, 5, 30, firm_effect, 41, &truth);
    const le::row_model m = le::build_row_model(s, 2, 16);
    const int N = m.n_coordinates();

    // Without Gaussian priors on the year and firm effects, their sums are collinear with the
    // intercept b0 in predictor 0, leaving the observed Hessian singular.
    std::vector<le::penalty_term> pen;
    pen.push_back(group_gaussian_prior(s, 0, -1, 0.3));
    if (firm_effect) {
      pen.push_back(univariate_prior(ld::gaussian1_distrib{}, s.n_global + s.n_groups * s.group_width,
                                     s.crossed[0].n_groups, s.crossed[0].width, {-1}, {0.3}));
    }

    le::row_model_objective<recursive_distribs, lo::dense_curvature_matrix> obj(m, pen);
    const auto rep = le::fit_inner(obj, point(truth), tight());
    REQUIRE(lo::optimizer_succeeded(rep.optimizer.status));

    std::vector<double> xhat(N);
    for (int k = 0; k < N; ++k) xhat[k] = rep.optimizer.point(k);

    constexpr double h = 1e-5;
    for (int k = 0; k < N; ++k) {
      std::vector<double> xp = xhat, xm = xhat;
      xp[k] += h;
      xm[k] -= h;
      const double fp = obj.value(point(xp));
      const double fm = obj.value(point(xm));
      const double fd = (fp - fm) / (2.0 * h);
      CHECK(std::fabs(fd) < 5e-6);  // worst measured 3.18e-6 on CUDA (xi on the atanh chart, h = 1e-5)
    }
  }
}

TEST_CASE("engine: recursion crossed information pattern") {
  constexpr int firms = 20;
  constexpr int years = 30;
  for (const bool firm_effect : {true, false}) {
    const le::row_model_spec s = gas_crossed_spec(firms, years, 5, 30, firm_effect, 43, nullptr);
    const le::row_model m = le::build_row_model(s, 2, 16);

    std::vector<std::set<int>> firm_slots(firms);
    for (int f = 0; f < firms; ++f) {
      for (int g = 0; g < 6; ++g) firm_slots[f].insert(g);
      if (firm_effect) firm_slots[f].insert(6 + years + f);
    }
    for (std::size_t i = 0; i < s.y.size(); ++i) {
      firm_slots[s.reduction.recursion.series[i]].insert(6 + s.group[i]);
    }

    std::set<std::pair<int, int>> expected;
    for (int f = 0; f < firms; ++f) {
      for (const int a : firm_slots[f])
        for (const int b : firm_slots[f]) expected.emplace(std::min(a, b), std::max(a, b));
    }

    CHECK(m.information_row.size() == expected.size());
    std::set<std::pair<int, int>> actual;
    for (std::size_t q = 0; q < m.information_row.size(); ++q) {
      actual.emplace(m.information_column[q], m.information_row[q]);
    }
    CHECK(actual == expected);
  }

  const le::row_model_spec s = gas_simulated_spec(6, 40, true, 31);
  le::row_model_spec s_sum = s;
  s_sum.reduction.kind = le::row_reduction_kind::sum;
  const le::row_model m = le::build_row_model(s, 2, 16);
  const le::row_model m_sum = le::build_row_model(s_sum, 2, 16);
  CHECK(m.information_row == m_sum.information_row);
  CHECK(m.information_column == m_sum.information_column);
}

TEST_CASE("engine: recursion crossed scratch route equals stack route") {
  const bool print_errors = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  {
    const le::row_model m = le::build_row_model(gas_crossed_reference_spec(), 2, 16);
    compare_scratch_and_stack(m, detail::read_gas_crossed_x0(), std::string("reference"), print_errors);
  }
  {
    std::vector<double> truth;
    const le::row_model_spec s = gas_crossed_spec(10, 20, 3, 10, true, 47, &truth);
    const le::row_model m = le::build_row_model(s, 2, 16);
    compare_scratch_and_stack(m, truth, std::string("simulated"), print_errors);
  }
}

TEST_CASE("engine: recursion crossed scratch refusal") {
  le::row_model_spec s = gas_crossed_spec(20, 30, 5, 30, true, 41);
  s.scratch_memory_limit = 1024;
  bool threw = false;
  std::string msg;
  try {
    (void)le::build_row_model(s, 2, 16);
  } catch (const std::invalid_argument& e) {
    threw = true;
    msg = e.what();
  }
  REQUIRE(threw);
  CHECK(msg.find("recursion's series pass") != std::string::npos);
}
