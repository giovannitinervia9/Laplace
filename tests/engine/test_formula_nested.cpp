// Tests of compiled unit log-density programs on nested formula models:
//   - derivatives of orders 3 to 5 of the unit log-density against mpmath central differences;
//   - observed outer passes via the unit program against the node-layer chain rule on nested
//     models (both compile-time and run-time layers) and on a wide formula twin;
//   - which models build a unit program and when prepare_formula_programs compiles it.

#include <doctest/doctest.h>

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#include "engine_models.hpp"
#include "formula_models.hpp"
#include "formula_nested_models.hpp"
#include "wide_models.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace formula_nested_test {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
using namespace engine_test;
using namespace formula_node_test;

using d1view = Kokkos::View<const double*, le::row_model_view::mem>;
using d2view = Kokkos::View<double**, Kokkos::LayoutRight, le::row_model_view::mem>;

constexpr double bound_reference = 1e-13;  // worst 3.5e-14 (gcc)
constexpr double bound_routes = 5e-15;     // worst 1.3e-15 (gcc)

// Evaluates the compiled unit log-density program of order K for each unit of a non-smooth model
// and writes the flat derivative tensor (orders 3 to K) into row i of out.
template <class D, int K>
void eval_nested_unit_program_kernel(const le::row_model_view& M, D instance, const d1view& xd, const d2view& out) {
  Kokkos::parallel_for(
      "test_formula_nested::eval_unit_program", M.n, KOKKOS_LAMBDA(const int i) {
        (void)out;  // nvcc: no first capture inside an if constexpr
        const double* rec = &M.unit_record(i, 0);
        double v[le::row_value_capacity];
        le::detail_layer::forward_all_values<false>(M, i, xd.data(), v);
        double th[D::n_params];
        for (int j = 0; j < D::n_params; ++j) th[j] = v[M.param_value[j]];
        const D d_law = laplace::distrib::distrib_at_unit(instance, th, rec + 1);
        const double y = rec[0];
        const double* dp[5] = {};
        const auto l1 = le::detail_rows::unit_log_density_dk<1, false>(M, d_law, y);
        const auto l2 = le::detail_rows::unit_log_density_dk<2, false>(M, d_law, y);
        const auto l3 = le::detail_rows::unit_log_density_dk<3, false>(M, d_law, y);
        dp[0] = l1.v;
        dp[1] = l2.v;
        dp[2] = l3.v;
        if constexpr (K >= 4) {
          const auto l4 = le::detail_rows::unit_log_density_dk<4, false>(M, d_law, y);
          dp[3] = l4.v;
          if constexpr (K == 5) {
            const auto l5 = le::detail_rows::unit_log_density_dk<5, false>(M, d_law, y);
            dp[4] = l5.v;
            le::detail_layer::unit_program_tensors(M, i, K, v, dp, nullptr, &out(i, 0));
          } else {
            le::detail_layer::unit_program_tensors(M, i, K, v, dp, nullptr, &out(i, 0));
          }
        } else {
          le::detail_layer::unit_program_tensors(M, i, K, v, dp, nullptr, &out(i, 0));
        }
      });
}

namespace {

struct unit_program_mode_guard {
  int prev;
  explicit unit_program_mode_guard(int mode) : prev(le::detail_formula_node::unit_program_mode) {
    le::detail_formula_node::unit_program_mode = mode;
  }
  ~unit_program_mode_guard() { le::detail_formula_node::unit_program_mode = prev; }
  unit_program_mode_guard(const unit_program_mode_guard&) = delete;
  unit_program_mode_guard& operator=(const unit_program_mode_guard&) = delete;
};

struct ref_deriv_entry {
  int order = 0;
  int idx[5] = {};
  double value = 0.0;
};

struct ref_model_data {
  std::vector<std::array<double, 4>> e;
  std::vector<double> t;
  std::vector<double> y;
  std::vector<std::vector<ref_deriv_entry>> derivs;
};

struct ref_file_data {
  std::array<double, 6> beta{};
  std::map<std::string, ref_model_data> models;
};

std::vector<std::string> split(const std::string& line, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string tok;
  while (std::getline(ss, tok, sep)) out.push_back(tok);
  return out;
}

ref_file_data read_unit_program_reference() {
  ref_file_data data;
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_unit_program.csv");
  REQUIRE(f.good());
  std::string line;
  REQUIRE(static_cast<bool>(std::getline(f, line)));
  const auto hdr = split(line, ',');
  REQUIRE(hdr.size() == 7);
  REQUIRE(hdr[0] == "# beta");
  for (int m = 0; m < 6; ++m) data.beta[static_cast<std::size_t>(m)] = std::strtod(hdr[m + 1].c_str(), nullptr);

  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto cols = split(line, ',');
    if (cols[0] == "unit") {
      REQUIRE(cols.size() == 9);
      auto& md = data.models[cols[1]];
      const int idx = std::atoi(cols[2].c_str());
      REQUIRE(idx == static_cast<int>(md.y.size()));
      std::array<double, 4> ev{};
      for (int r = 0; r < 4; ++r) ev[static_cast<std::size_t>(r)] = std::strtod(cols[3 + r].c_str(), nullptr);
      md.e.push_back(ev);
      md.t.push_back(std::strtod(cols[7].c_str(), nullptr));
      md.y.push_back(std::strtod(cols[8].c_str(), nullptr));
      md.derivs.emplace_back();
    } else if (cols[0] == "d") {
      REQUIRE(cols.size() == 6);
      auto& md = data.models.at(cols[1]);
      const int idx = std::atoi(cols[2].c_str());
      const int ord = std::atoi(cols[3].c_str());
      REQUIRE(idx >= 0);
      REQUIRE(idx < static_cast<int>(md.derivs.size()));
      REQUIRE(ord >= 3);
      REQUIRE(ord <= 5);
      const auto parts = split(cols[4], '-');
      REQUIRE(static_cast<int>(parts.size()) == ord);
      ref_deriv_entry ent;
      ent.order = ord;
      for (int j = 0; j < ord; ++j) ent.idx[j] = std::atoi(parts[static_cast<std::size_t>(j)].c_str());
      ent.value = std::strtod(cols[5].c_str(), nullptr);
      md.derivs[static_cast<std::size_t>(idx)].push_back(ent);
    }
  }
  return data;
}

template <class D, int K>
void check_nested_order(const std::string& name, const ref_model_data& md, const std::array<double, 6>& beta) {
  constexpr int NB = 4;
  unit_program_mode_guard ug(2);
  const le::row_model m = le::build_row_model(nested_spec(name, md.e, md.t, md.y), D::n_params, 7);
  le::detail_formula_node::prepare_formula_programs(m, K, true);
  REQUIRE(m.view.unit_formula >= 0);
  REQUIRE(m.formula_storage != nullptr);
  REQUIRE(m.formula_storage->specs[static_cast<std::size_t>(m.view.unit_formula)]
              .program[static_cast<std::size_t>(K)]
              .max_order == K);

  const std::vector<double> x = nested_point(name, beta);
  Kokkos::View<double*, le::row_model_view::mem> xd("x", x.size());
  auto hx = Kokkos::create_mirror_view(xd);
  for (std::size_t j = 0; j < x.size(); ++j) hx(j) = x[j];
  Kokkos::deep_copy(xd, hx);

  const int n = static_cast<int>(md.y.size());
  const int stride = le::detail_runtime::rt_value_stride(NB, K);
  d2view out("out", n, stride);
  eval_nested_unit_program_kernel<D, K>(m.view, D{}, xd, out);
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);

  double worst[6] = {};
  for (int i = 0; i < n; ++i) {
    const int u = m.order[static_cast<std::size_t>(i)];
    for (int ord = 3; ord <= K; ++ord) {
      const int off = le::detail_runtime::rt_block_offset(NB, ord);
      const int sz = le::detail_runtime::rt_tensor_size(NB, ord);
      std::vector<double> ref(static_cast<std::size_t>(sz), 0.0);
      for (const auto& ent : md.derivs[static_cast<std::size_t>(u)]) {
        if (ent.order != ord) continue;
        const int pos = le::detail_runtime::rt_packed_position(ent.idx, ord, NB);
        ref[static_cast<std::size_t>(pos)] = ent.value;
      }
      double scale = 0.0;
      for (double rv : ref) scale = std::fmax(scale, std::fabs(rv));
      for (int p = 0; p < sz; ++p) {
        const double val = h(i, off + p);
        CHECK(std::isfinite(val));
        const double diff = std::fabs(val - ref[static_cast<std::size_t>(p)]);
        worst[ord] = std::fmax(worst[ord], scale > 0.0 ? diff / scale : diff);
      }
    }
  }

  for (int ord = 3; ord <= K; ++ord) {
    std::printf("MEASURE %s K%d d%d %.3e\n", name.c_str(), K, ord, worst[ord]);
    INFO(name, " K=", K, " d", ord);
    CHECK(worst[ord] <= bound_reference);
  }
}

template <class List>
void compare_routes(const std::string& tag, const le::row_model& m, const std::vector<double>& x) {
  std::vector<std::pair<std::string, std::vector<double>>> q1, q2;
  {
    unit_program_mode_guard ug(1);
    q1 = model_quantities<List>(m, x, 5, true);
  }
  {
    unit_program_mode_guard ug(2);
    q2 = model_quantities<List>(m, x, 5, true);
  }
  REQUIRE(q1.size() == q2.size());
  for (std::size_t k = 0; k < q1.size(); ++k) {
    REQUIRE(q1[k].first == q2[k].first);
    const double err = relative_diff(q2[k].second, q1[k].second);
    std::printf("MEASURE %s %s %.3e\n", tag.c_str(), q1[k].first.c_str(), err);
    INFO(tag, " ", q1[k].first);
    CHECK(err <= bound_routes);
  }
}

}  // namespace

TEST_CASE("engine unit program: derivatives of the log-density of a unit against mpmath") {
  const auto ref = read_unit_program_reference();
  check_nested_order<ld::gaussian1_distrib, 3>("nested_gaussian", ref.models.at("nested_gaussian"), ref.beta);
  check_nested_order<ld::gaussian1_distrib, 4>("nested_gaussian", ref.models.at("nested_gaussian"), ref.beta);
  check_nested_order<ld::gaussian1_distrib, 5>("nested_gaussian", ref.models.at("nested_gaussian"), ref.beta);
  check_nested_order<ld::gamma1_distrib, 3>("nested_gamma", ref.models.at("nested_gamma"), ref.beta);
  check_nested_order<ld::gamma1_distrib, 4>("nested_gamma", ref.models.at("nested_gamma"), ref.beta);
  check_nested_order<ld::gamma1_distrib, 5>("nested_gamma", ref.models.at("nested_gamma"), ref.beta);
}

TEST_CASE("engine unit program: outer passes against the chain rule") {
  const auto ref = read_unit_program_reference();
  for (const std::string& name : {std::string("nested_gaussian"), std::string("nested_gamma")}) {
    const auto& md = ref.models.at(name);
    const le::row_model m = le::build_row_model(nested_spec(name, md.e, md.t, md.y), 2, 7);
    const std::vector<double> x = nested_point(name, ref.beta);
    for (bool rt : {false, true}) {
      force_runtime_guard fg(rt);
      const std::string tag = (rt ? "rt_" : "ct_") + name;
      compare_routes<engine_distribs>(tag, m, x);
    }
  }

  {
    const le::row_model m = le::build_row_model(formula_twin(wide_spec(6, 60, 5u)), 6, 7);
    CHECK(le::row_runtime_layer(m.view));
    std::vector<double> x(static_cast<std::size_t>(m.n_coordinates()), 0.0);
    try {
      x = le::row_model_start_value<wide_distribs>(m);
    } catch (const std::exception&) {
    }
    for (std::size_t j = 0; j < x.size(); ++j) x[j] += 0.05 * std::sin(0.7 * static_cast<double>(j + 1));
    compare_routes<wide_distribs>("rt_wide6", m, x);
  }
}

TEST_CASE("engine unit program: which models have one") {
  const auto ref = read_unit_program_reference();
  for (const std::string& name : {std::string("nested_gaussian"), std::string("nested_gamma"),
                                  std::string("smooth_gaussian"), std::string("smooth_gamma")}) {
    const auto& md = ref.models.at(name);
    const le::row_model m = le::build_row_model(nested_spec(name, md.e, md.t, md.y), 2, 7);
    INFO(name);
    CHECK(m.view.unit_formula >= 0);
  }

  {
    const le::row_model m = le::build_row_model(gauss_spec(20, 4, 3u), 2, 7);
    CHECK(m.view.unit_formula == -1);
  }

  {
    unit_program_mode_guard ug(0);
    const auto& md = ref.models.at("smooth_gaussian");
    const le::row_model_spec sp = nested_spec("smooth_gaussian", md.e, md.t, md.y);

    const le::row_model m_obs = le::build_row_model(sp, 2, 7);
    le::detail_formula_node::prepare_formula_programs(m_obs, 4, true);
    REQUIRE(m_obs.formula_storage != nullptr);
    const bool compiled_obs =
        m_obs.formula_storage->specs[static_cast<std::size_t>(m_obs.view.unit_formula)].program[4].max_order == 4;
    CHECK(compiled_obs == le::detail_formula_node::wants_unit_program(true, false, 4, m_obs.view.n, m_obs.view.R));

    // order 5 of a model with a smooth runs over the list of its entries: no program is compiled
    le::detail_formula_node::prepare_formula_programs(m_obs, 5, true);
    CHECK(m_obs.formula_storage->specs[static_cast<std::size_t>(m_obs.view.unit_formula)].program[5].max_order != 5);

    const le::row_model m_exp = le::build_row_model(sp, 2, 7);
    le::detail_formula_node::prepare_formula_programs(m_exp, 4, false);
    REQUIRE(m_exp.formula_storage != nullptr);
    const bool compiled_exp =
        m_exp.formula_storage->specs[static_cast<std::size_t>(m_exp.view.unit_formula)].program[4].max_order == 4;
    CHECK_FALSE(compiled_exp);
  }
}

}  // namespace formula_nested_test
