// Tests for coordinate charts (pacf_ar) on recursive gas_pq row models (Student t, nu = 5):
// outer passes against mpmath (nested and crossed routes), gas_pq(1, 1) on pacf_ar(1) against
// gas(1, 1) with an atanh link node, Laplace marginal criterion against mpmath and central
// differences, a chart coordinate as outer psi or held, starts through the forward map,
// marginal fit convergence with stationary xi, and refusals under a chart.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/outer_rows.hpp>

#include "recursion_models.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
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

// measured on gcc: outer (tau 2.9e-15, T 9.4e-15, TT 3.3e-15, q 1.7e-15); twin 1.0e-15; criterion V 7.4e-15,
// V' 6.7e-13, V'' 1.1e-12, yhat 8.9e-16; differences 4.8e-11 to 4.2e-10; starts 1.1e-16
constexpr double outer_chart_bound = 3e-14;
constexpr double twin_bound = 5e-15;
constexpr double chart_V_bound = 5e-14;
constexpr double chart_dV_bound = 5e-12;
constexpr double chart_d2V_bound = 1e-11;
constexpr double chart_xhat_bound = 1e-14;
constexpr double diff_bound = 3e-9;
constexpr double start_bound = 1e-14;

void add_xi_chart(le::row_model_spec& spec) {
  const int p = spec.reduction.recursion.score_lags;
  const int q = spec.reduction.recursion.state_lags;
  std::vector<int> slots(static_cast<std::size_t>(q));
  for (int j = 0; j < q; ++j)
    slots[static_cast<std::size_t>(j)] = spec.reduction.recursion.step_slot[static_cast<std::size_t>(p + j)];
  spec.charts.push_back({le::row_chart_kind::pacf_ar, std::move(slots)});
}

void make_w_vectors(int N, std::vector<double>& w1, std::vector<double>& w2) {
  w1.resize(static_cast<std::size_t>(N));
  w2.resize(static_cast<std::size_t>(N));
  for (int c = 0; c < N; ++c) {
    w1[static_cast<std::size_t>(c)] = static_cast<double>(c + 1) / static_cast<double>(N) * 0.3;
    w2[static_cast<std::size_t>(c)] = (c % 2 == 0 ? 1.0 : -1.0) * 0.2;
  }
}

void make_v_vectors(int N, std::vector<double>& v1, std::vector<double>& v2) {
  v1.resize(static_cast<std::size_t>(N));
  v2.resize(static_cast<std::size_t>(N));
  for (int c = 0; c < N; ++c) {
    v1[static_cast<std::size_t>(c)] = 0.1 + 0.05 * static_cast<double>(c);
    v2[static_cast<std::size_t>(c)] = (c % 2 == 0 ? 1.0 : -1.0) * 0.15;
  }
}

std::vector<double> dense_outer_w(const std::vector<double>& w1, const std::vector<double>& w2) {
  const int N = static_cast<int>(w1.size());
  std::vector<double> W(static_cast<std::size_t>(N) * N, 0.0);
  for (int r = 0; r < N; ++r)
    for (int c = 0; c < N; ++c)
      W[static_cast<std::size_t>(r) * N + c] =
          w1[static_cast<std::size_t>(r)] * w1[static_cast<std::size_t>(c)] +
          w2[static_cast<std::size_t>(r)] * w2[static_cast<std::size_t>(c)];
  return W;
}

Kokkos::View<double*, le::row_model_view::mem> pack_information(const le::row_model& m,
                                                                const std::vector<double>& W_dense) {
  const int N = m.n_coordinates();
  const std::size_t n_pos = m.information_row.size();
  Kokkos::View<double*, le::row_model_view::mem> Wd("W", n_pos);
  auto h = Kokkos::create_mirror_view(Wd);
  for (std::size_t q = 0; q < n_pos; ++q) {
    const int r = m.information_row[q], c = m.information_column[q];
    h(q) = W_dense[static_cast<std::size_t>(r) * N + c];
  }
  Kokkos::deep_copy(Wd, h);
  return Wd;
}

Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> pack_directions(
    int N, const std::vector<std::vector<double>>& dirs) {
  const int A = static_cast<int>(dirs.size());
  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> V("V", N, A);
  auto h = Kokkos::create_mirror_view(V);
  for (int a = 0; a < A; ++a)
    for (int c = 0; c < N; ++c) h(c, a) = dirs[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)];
  Kokkos::deep_copy(V, h);
  return V;
}

template <class List>
std::vector<double> run_outer_tau(const le::row_model& m, const std::vector<double>& y,
                                  const std::vector<double>& W_dense) {
  const int N = m.n_coordinates();
  Kokkos::View<double*, le::row_model_view::mem> yd("y", N);
  auto hy = Kokkos::create_mirror_view(yd);
  for (int k = 0; k < N; ++k) hy(k) = y[static_cast<std::size_t>(k)];
  Kokkos::deep_copy(yd, hy);
  const auto Wd = pack_information(m, W_dense);
  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> V("V", N, 1);
  std::vector<double> out;
  le::assemble_outer_row_model<List>(m, 3, yd, Wd, V, 0, out);
  return out;
}

template <class List>
std::vector<double> run_outer_order4(const le::row_model& m, const std::vector<double>& y,
                                     const std::vector<double>& W_dense,
                                     const std::vector<std::vector<double>>& dirs) {
  const int N = m.n_coordinates();
  const int A = static_cast<int>(dirs.size());
  Kokkos::View<double*, le::row_model_view::mem> yd("y", N);
  auto hy = Kokkos::create_mirror_view(yd);
  for (int k = 0; k < N; ++k) hy(k) = y[static_cast<std::size_t>(k)];
  Kokkos::deep_copy(yd, hy);
  const auto Wd = pack_information(m, W_dense);
  const auto Vd = pack_directions(N, dirs);
  std::vector<double> out;
  le::assemble_outer_row_model<List>(m, 4, yd, Wd, Vd, A, out);
  return out;
}

template <class List>
le::row_assembly run_list(const le::row_model& m, const std::vector<double>& y, le::row_quantity q) {
  Kokkos::View<double*, le::row_model_view::mem> yd("y", y.size());
  auto h = Kokkos::create_mirror_view(yd);
  for (std::size_t k = 0; k < y.size(); ++k) h(k) = y[k];
  Kokkos::deep_copy(yd, h);
  le::row_assembly a;
  le::assemble_row_model<List>(m, yd, q, a);
  return a;
}

struct gaspq_csv {
  std::map<std::tuple<std::string, int>, double> x0;
};

gaspq_csv read_gaspq_csv() {
  gaspq_csv out;
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_gaspq.csv");
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = detail::split_csv(line);
    if (c[2] != "x0") continue;
    const double v = detail::parse_hex(c[5]) + detail::parse_hex(c[6]);
    const int i = std::stoi(c[3]);
    out.x0[{c[0], i}] = v;
  }
  return out;
}

lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}

lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("u", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

std::string route_label(le::latent_inverse_route r) {
  switch (r) {
    case le::latent_inverse_route::dense:
      return "dense";
    case le::latent_inverse_route::selected:
      return "selected";
    case le::latent_inverse_route::automatic:
      return "automatic";
  }
  return "unknown";
}

// Reference gas_pq(2, 1) Student t (nu = 5) specification on the three-series criterion dataset.
le::row_model_spec gaspq_criterion_spec(double d) {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_criterion_data.csv");
  if (!f.good()) throw std::runtime_error("cannot read engine_recursive_criterion_data.csv");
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
  le::row_model_spec s;
  s.n_predictors = 2;
  s.y = y;
  s.n_global = 7;
  s.group = ser;
  s.n_groups = 3;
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
  s.reduction.recursion.step = 1;
  s.reduction.recursion.score_lags = 2;
  s.reduction.recursion.state_lags = 1;
  s.reduction.recursion.step_slot = {4, 5, 6};
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.score_power = d;
  return s;
}

double max_rel_diff(const std::vector<double>& got, const std::vector<double>& ref) {
  REQUIRE(got.size() == ref.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i)
    worst = std::max(worst, std::fabs(got[i] - ref[i]) / std::max(1.0, std::fabs(ref[i])));
  return worst;
}

}  // namespace

TEST_CASE("engine chart: gas_pq outer passes against mpmath" * doctest::test_suite("slow")) {
  std::map<std::tuple<std::string, int>, double> ref_y;
  std::map<std::tuple<std::string, std::string, int>, double> ref_tau;
  std::map<std::tuple<std::string, std::string, int, int>, double> ref_T;
  std::map<std::tuple<std::string, std::string, int, int>, double> ref_TT;
  std::map<std::tuple<std::string, std::string, int>, double> ref_q;
  {
    std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_gaspq_chart.csv");
    REQUIRE(f.good());
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      const auto c = detail::split_csv(line);
      const double v = detail::parse_hex(c[5]) + detail::parse_hex(c[6]);
      const int i = std::stoi(c[3]);
      const int j = std::stoi(c[4]);
      if (c[2] == "y") ref_y[{c[0], i}] = v;
      else if (c[2] == "tau") ref_tau[{c[0], c[1], i}] = v;
      else if (c[2] == "T") ref_T[{c[0], c[1], i, j}] = v;
      else if (c[2] == "TT") ref_TT[{c[0], c[1], i, j}] = v;
      else if (c[2] == "q") ref_q[{c[0], c[1], i}] = v;
    }
  }

  const std::pair<const char*, double> d_cases[] = {{"0", 0.0}, {"1", 1.0}};

  for (const char* model : {"p2q2_shared_level", "p4q4_free"}) {
    const std::string mname(model);
    for (const auto& dc : d_cases) {
      const std::string dstr(dc.first);
      const double dval = dc.second;
      for (const bool crossed : {false, true}) {
        const std::string rlabel = crossed ? "crossed" : "nested";
        le::row_model_spec s = gaspq_reference_spec(mname, dval, crossed);
        add_xi_chart(s);
        const le::row_model m = le::build_row_model(s, 2, 16);
        CHECK(m.rec.crossed == crossed);
        const int N = m.n_coordinates();

        std::vector<double> y0(static_cast<std::size_t>(N));
        for (int c = 0; c < N; ++c) y0[static_cast<std::size_t>(c)] = ref_y.at({mname, c});
        std::vector<double> w1, w2, v1, v2;
        make_w_vectors(N, w1, w2);
        make_v_vectors(N, v1, v2);
        const std::vector<double> W_dense = dense_outer_w(w1, w2);
        const std::vector<std::vector<double>> dirs = {v1, v2};

        const le::outer_pass_layout lo{N, 2, m.view.information_size};
        const std::vector<double> tau3 = run_outer_tau<recursive_distribs>(m, y0, W_dense);
        REQUIRE(static_cast<int>(tau3.size()) == N);
        const std::vector<double> out = run_outer_order4<recursive_distribs>(m, y0, W_dense, dirs);
        REQUIRE(static_cast<int>(out.size()) == lo.size(4));

        double worst_tau3 = 0.0, worst_tau4 = 0.0;
        for (int c = 0; c < N; ++c) {
          const double r = ref_tau.at({mname, dstr, c});
          const double g3 = tau3[static_cast<std::size_t>(c)];
          const double g4 = out[static_cast<std::size_t>(lo.tau() + c)];
          const double rel3 = std::fabs(g3 - r) / std::max(1.0, std::fabs(r));
          const double rel4 = std::fabs(g4 - r) / std::max(1.0, std::fabs(r));
          worst_tau3 = std::max(worst_tau3, rel3);
          worst_tau4 = std::max(worst_tau4, rel4);
          CHECK(rel3 <= outer_chart_bound);
          CHECK(rel4 <= outer_chart_bound);
        }

        double worst_T = 0.0;
        const int n_pos = static_cast<int>(m.information_row.size());
        for (int a = 0; a < 2; ++a) {
          const int td = lo.third_direction(a);
          for (int q = 0; q < n_pos; ++q) {
            const int row = m.information_row[static_cast<std::size_t>(q)];
            const int col = m.information_column[static_cast<std::size_t>(q)];
            const double r = ref_T.at({mname, dstr, a, row * N + col});
            const double got = out[static_cast<std::size_t>(td + q)];
            const double rel = std::fabs(got - r) / std::max(1.0, std::fabs(r));
            worst_T = std::max(worst_T, rel);
            CHECK(rel <= outer_chart_bound);
          }
        }

        double worst_TT = 0.0;
        for (int ab = 0; ab < 3; ++ab) {
          const int tp = lo.third_pair(ab);
          for (int c = 0; c < N; ++c) {
            const double r = ref_TT.at({mname, dstr, ab, c});
            const double got = out[static_cast<std::size_t>(tp + c)];
            const double rel = std::fabs(got - r) / std::max(1.0, std::fabs(r));
            worst_TT = std::max(worst_TT, rel);
            CHECK(rel <= outer_chart_bound);
          }
        }

        double worst_q = 0.0;
        for (int ab = 0; ab < 3; ++ab) {
          const double r = ref_q.at({mname, dstr, ab});
          const double got = out[static_cast<std::size_t>(lo.fourth_pair(ab))];
          const double rel = std::fabs(got - r) / std::max(1.0, std::fabs(r));
          worst_q = std::max(worst_q, rel);
          CHECK(rel <= outer_chart_bound);
        }

        MESSAGE(mname, " d=", dstr, " ", rlabel, ": tau3=", worst_tau3, ", tau4=", worst_tau4, ", T=", worst_T,
                ", TT=", worst_TT, ", q=", worst_q);
      }
    }
  }
}

TEST_CASE("engine chart: gas_pq (1, 1) with pacf_ar(1) equals gas with the atanh link") {
  const gaspq_csv x0_csv = read_gaspq_csv();
  const std::string mname("p1q1_free");
  const std::pair<const char*, double> d_cases[] = {{"0", 0.0}, {"1", 1.0}};

  for (const auto& dc : d_cases) {
    const std::string dstr(dc.first);
    const double dval = dc.second;

    le::row_model_spec s_pq = gaspq_reference_spec(mname, dval);
    add_xi_chart(s_pq);
    const le::row_model m_pq = le::build_row_model(s_pq, 2, 16);

    le::row_model_spec s_gas = start_reference_spec("free", dval);
    const int k = s_gas.reduction.recursion.step_value[1];
    le::pointwise_node ch;
    ch.kind = le::pointwise_node_kind::link;
    ch.input[0] = k;
    ch.link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::atanh};
    const int new_node_idx = static_cast<int>(s_gas.nodes.size());
    s_gas.nodes.push_back(ch);
    s_gas.reduction.recursion.step_value[1] = s_gas.n_predictors + new_node_idx;
    const le::row_model m_gas = le::build_row_model(s_gas, 2, 16);

    const int N = m_pq.n_coordinates();
    REQUIRE(m_gas.n_coordinates() == N);
    REQUIRE(m_pq.information_row == m_gas.information_row);
    REQUIRE(m_pq.information_column == m_gas.information_column);

    std::vector<double> y(static_cast<std::size_t>(N));
    for (int c = 0; c < N; ++c) y[static_cast<std::size_t>(c)] = x0_csv.x0.at({mname, c});
    const int xi_slot = s_pq.reduction.recursion.step_slot[1];
    y[static_cast<std::size_t>(xi_slot)] = std::atanh(y[static_cast<std::size_t>(xi_slot)]);

    const auto ao_pq = run_list<recursive_distribs>(m_pq, y, le::row_quantity::observed_information);
    const auto ao_gas = run_list<recursive_distribs>(m_gas, y, le::row_quantity::observed_information);
    const auto ae_pq = run_list<recursive_distribs>(m_pq, y, le::row_quantity::expected_information);
    const auto ae_gas = run_list<recursive_distribs>(m_gas, y, le::row_quantity::expected_information);

    const double err_val = std::fabs(ao_pq.value - ao_gas.value) / std::max(1.0, std::fabs(ao_gas.value));
    const double err_grad = max_rel_diff(ao_pq.gradient, ao_gas.gradient);
    const double err_H = max_rel_diff(ao_pq.information, ao_gas.information);
    const double err_Hexp = max_rel_diff(ae_pq.information, ae_gas.information);

    std::vector<double> w1, w2, v1, v2;
    make_w_vectors(N, w1, w2);
    make_v_vectors(N, v1, v2);
    const std::vector<double> W_dense = dense_outer_w(w1, w2);
    const std::vector<std::vector<double>> dirs = {v1, v2};

    const std::vector<double> tau_pq = run_outer_tau<recursive_distribs>(m_pq, y, W_dense);
    const std::vector<double> tau_gas = run_outer_tau<recursive_distribs>(m_gas, y, W_dense);
    const double err_order3 = max_rel_diff(tau_pq, tau_gas);

    const std::vector<double> out_pq = run_outer_order4<recursive_distribs>(m_pq, y, W_dense, dirs);
    const std::vector<double> out_gas = run_outer_order4<recursive_distribs>(m_gas, y, W_dense, dirs);
    const double err_order4 = max_rel_diff(out_pq, out_gas);

    MESSAGE("gas_pq(1,1)+pacf_ar(1) vs gas+atanh d=", dstr, ": value=", err_val, ", grad=", err_grad, ", H=", err_H,
            ", Hexp=", err_Hexp, ", order3=", err_order3, ", order4=", err_order4);
    CHECK(err_val <= twin_bound);
    CHECK(err_grad <= twin_bound);
    CHECK(err_H <= twin_bound);
    CHECK(err_Hexp <= twin_bound);
    CHECK(err_order3 <= twin_bound);
    CHECK(err_order4 <= twin_bound);
  }
}

TEST_CASE("engine chart: gas_pq criterion against mpmath") {
  double ref_V[2] = {};
  double ref_dV[2] = {};
  double ref_d2V[2] = {};
  std::array<std::array<double, 10>, 2> ref_yhat{};
  int count_V[2] = {0, 0}, count_dV[2] = {0, 0}, count_d2V[2] = {0, 0}, count_x[2] = {0, 0};

  {
    std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_gaspq_chart_criterion.csv");
    REQUIRE(f.good());
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      const auto c = engine_test::detail::split_csv(line);
      const int d = std::stoi(c[0]);
      REQUIRE((d == 0 || d == 1));
      const std::string& kind = c[1];
      const int i = std::stoi(c[2]);
      const double val = engine_test::detail::parse_hex(c[3]) + engine_test::detail::parse_hex(c[4]);
      if (kind == "V") {
        ref_V[d] = val;
        ++count_V[d];
      } else if (kind == "dV") {
        ref_dV[d] = val;
        ++count_dV[d];
      } else if (kind == "d2V") {
        ref_d2V[d] = val;
        ++count_d2V[d];
      } else if (kind == "xhat") {
        REQUIRE((i >= 0 && i < 10));
        ref_yhat[d][static_cast<std::size_t>(i)] = val;
        ++count_x[d];
      }
    }
  }
  for (int d = 0; d < 2; ++d) {
    REQUIRE(count_V[d] == 1);
    REQUIRE(count_dV[d] == 1);
    REQUIRE(count_d2V[d] == 1);
    REQUIRE(count_x[d] == 10);
  }

  const std::vector<double> y_start = {0.3, -0.4, -0.2, 0.25, 0.1, 0.05, std::atanh(0.5), 0.0, 0.0, 0.0};
  const double u0 = std::log(0.4);
  const std::array<le::latent_inverse_route, 3> routes = {
      le::latent_inverse_route::dense, le::latent_inverse_route::selected, le::latent_inverse_route::automatic};

  for (int d = 0; d < 2; ++d) {
    le::row_model_spec s = gaspq_criterion_spec(static_cast<double>(d));
    s.charts.push_back({le::row_chart_kind::pacf_ar, {6}});
    const auto m = le::build_row_model(s, 2);
    const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
    const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};

    for (const auto route : routes) {
      le::laplace_marginal_criterion<recursive_distribs> crit(m, pen, hyper, {}, {}, y_start, tight());
      crit.set_latent_inverse_route(route);
      lo::optimizer_vector g("g", 1);
      lo::dense_curvature_matrix H("H", 1, 1);
      const double v = crit.value_gradient_curvature(vec({u0}), g, H);
      REQUIRE(std::isfinite(v));
      const auto& yhat = crit.inner_point();
      REQUIRE(yhat.size() == 10);

      const double err_v = std::abs(v - ref_V[d]) / std::max(1.0, std::abs(ref_V[d]));
      const double err_g = std::abs(g(0) - ref_dV[d]) / std::max(1.0, std::abs(ref_dV[d]));
      const double err_h = std::abs(H(0, 0) - ref_d2V[d]) / std::max(1.0, std::abs(ref_d2V[d]));
      double err_y = 0.0;
      for (int i = 0; i < 10; ++i) {
        const double ei = std::abs(yhat[static_cast<std::size_t>(i)] - ref_yhat[d][static_cast<std::size_t>(i)]) /
                          std::max(1.0, std::abs(ref_yhat[d][static_cast<std::size_t>(i)]));
        err_y = std::max(err_y, ei);
        CHECK(ei <= chart_xhat_bound);
      }
      MESSAGE("d=", d, " route=", route_label(route), ": rel V=", err_v, ", rel V'=", err_g, ", rel V''=", err_h,
              ", max rel yhat=", err_y);
      CHECK(err_v <= chart_V_bound);
      CHECK(err_g <= chart_dV_bound);
      CHECK(err_h <= chart_d2V_bound);
    }
  }
}

TEST_CASE("engine chart: gas_pq criterion against differences") {
  constexpr double h = 1e-5;
  const double u0 = std::log(0.4);
  const std::vector<double> y_start = {0.3, -0.4, -0.2, 0.25, 0.1, 0.05, std::atanh(0.5), 0.0, 0.0, 0.0};

  le::row_model_spec s = gaspq_criterion_spec(1.0);
  s.charts.push_back({le::row_chart_kind::pacf_ar, {6}});
  const auto m = le::build_row_model(s, 2);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};

  le::laplace_marginal_criterion<recursive_distribs> crit(m, pen, hyper, {}, {}, y_start, tight());
  lo::optimizer_vector g("g", 1);
  lo::dense_curvature_matrix H("H", 1, 1);
  const double v0 = crit.value_gradient_curvature(vec({u0}), g, H);
  REQUIRE(std::isfinite(v0));
  const std::vector<double> yhat0 = crit.inner_point();

  le::laplace_marginal_criterion<recursive_distribs> cp(m, pen, hyper, {}, {}, yhat0, tight());
  le::laplace_marginal_criterion<recursive_distribs> cm(m, pen, hyper, {}, {}, yhat0, tight());
  lo::optimizer_vector gp("gp", 1), gm("gm", 1);
  const double vp = cp.value_gradient(vec({u0 + h}), gp);
  const double vm = cm.value_gradient(vec({u0 - h}), gm);
  REQUIRE(std::isfinite(vp));
  REQUIRE(std::isfinite(vm));

  const double fd_g = (vp - vm) / (2.0 * h);
  const double fd_h = (gp(0) - gm(0)) / (2.0 * h);
  const double rel_g = std::abs(g(0) - fd_g) / std::max(1.0, std::abs(g(0)));
  const double rel_h = std::abs(H(0, 0) - fd_h) / std::max(1.0, std::abs(H(0, 0)));
  MESSAGE("criterion differences d=1: V=", v0, ", rel V'=", rel_g, ", rel V''=", rel_h);
  CHECK(rel_g <= diff_bound);
  CHECK(rel_h <= diff_bound);
}

TEST_CASE("engine chart: gas_pq chart coordinate on the criterion and held") {
  constexpr double h = 1e-5;
  const double u0 = std::log(0.4);
  const std::vector<double> y_start = {0.3, -0.4, -0.2, 0.25, 0.1, 0.05, std::atanh(0.5), 0.0, 0.0, 0.0};

  le::row_model_spec s = gaspq_criterion_spec(1.0);
  s.charts.push_back({le::row_chart_kind::pacf_ar, {6}});
  const auto m = le::build_row_model(s, 2);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};

  // (a) Chart coordinate 6 on the outer criterion (psi); outer vector is (u0, y6).
  std::vector<double> yhat_psi;
  {
    const std::vector<double> pt = {u0, 0.4};
    le::laplace_marginal_criterion<recursive_distribs> crit(m, pen, hyper, {6}, {}, y_start, tight());
    lo::optimizer_vector g("g", 2);
    const double v0 = crit.value_gradient(vec(pt), g);
    REQUIRE(std::isfinite(v0));
    yhat_psi = crit.inner_point();

    double worst_rel = 0.0;
    for (int a = 0; a < 2; ++a) {
      std::vector<double> pp = pt, pm = pt;
      pp[static_cast<std::size_t>(a)] += h;
      pm[static_cast<std::size_t>(a)] -= h;
      le::laplace_marginal_criterion<recursive_distribs> cp(m, pen, hyper, {6}, {}, yhat_psi, tight());
      le::laplace_marginal_criterion<recursive_distribs> cm(m, pen, hyper, {6}, {}, yhat_psi, tight());
      const double vp = cp.value(vec(pp));
      const double vm = cm.value(vec(pm));
      REQUIRE(std::isfinite(vp));
      REQUIRE(std::isfinite(vm));
      const double fd = (vp - vm) / (2.0 * h);
      const double rel = std::abs(g(a) - fd) / std::max(1.0, std::abs(g(a)));
      worst_rel = std::max(worst_rel, rel);
      CHECK(rel <= diff_bound);
    }
    MESSAGE("psi={6} at (u0, 0.4): V=", v0, ", worst rel grad=", worst_rel);
  }

  // (b) Chart coordinate 6 held fixed at atanh(0.5), continued from the smooth branch of (a).
  {
    std::vector<double> y_held = yhat_psi;
    y_held[6] = std::atanh(0.5);
    lo::newton_optimizer<> nt = tight();
    nt.stop_rule.tolerance = 1e-12;
    nt.max_iterations = 500;
    le::laplace_marginal_criterion<recursive_distribs> crit(m, pen, hyper, {}, {6}, y_held, nt);
    crit.set_recursion_starts(false);
    lo::optimizer_vector g("g", 1);
    const double v0 = crit.value_gradient(vec({u0}), g);
    INFO("inner_failures=", crit.counts().inner_failures, ", not_pd=", crit.counts().not_positive_definite,
         ", last_failure=", static_cast<int>(crit.counts().last_inner_failure));
    REQUIRE(std::isfinite(v0));
    const std::vector<double> yhat0 = crit.inner_point();

    le::laplace_marginal_criterion<recursive_distribs> cp(m, pen, hyper, {}, {6}, yhat0, nt);
    le::laplace_marginal_criterion<recursive_distribs> cm(m, pen, hyper, {}, {6}, yhat0, nt);
    cp.set_recursion_starts(false);
    cm.set_recursion_starts(false);
    const double vp = cp.value(vec({u0 + h}));
    const double vm = cm.value(vec({u0 - h}));
    REQUIRE(std::isfinite(vp));
    REQUIRE(std::isfinite(vm));
    const double fd = (vp - vm) / (2.0 * h);
    const double rel = std::abs(g(0) - fd) / std::max(1.0, std::abs(g(0)));
    MESSAGE("fixed={6} at u0: V=", v0, ", rel V'=", rel);
    CHECK(rel <= diff_bound);
  }
}

TEST_CASE("engine chart: gas_pq starts through the forward map") {
  le::row_model_spec s = gaspq_reference_spec("p2q2_shared_level", 1.0);
  add_xi_chart(s);
  const le::row_model m = le::build_row_model(s, 2, 16);

  const auto starts = le::row_model_start_values<recursive_distribs>(m);
  REQUIRE(starts.size() == 4u);
  const int xi1_slot = s.reduction.recursion.step_slot[static_cast<std::size_t>(s.reduction.recursion.score_lags)];

  double worst = 0.0;
  for (std::size_t k = 0; k < starts.size(); ++k) {
    for (double v : starts[k]) CHECK(std::isfinite(v));
    const std::vector<double> x = le::row_model_chart_values(m, starts[k]);
    const double err = std::abs(x[static_cast<std::size_t>(xi1_slot)] - le::row_recursion_start_values[k][1]);
    worst = std::max(worst, err);
    CHECK(err <= start_bound);
  }
  MESSAGE("p2q2_shared_level starts forward map max |xi1 - expected|=", worst);
}

TEST_CASE("engine chart: gas_pq fit_marginal converges with xi stationary" * doctest::test_suite("slow")) {
  const double u0 = std::log(0.4);
  const std::vector<double> y_start = {0.3, -0.4, -0.2, 0.25, 0.1, 0.05, std::atanh(0.5), 0.0, 0.0, 0.0};

  le::row_model_spec s = gaspq_criterion_spec(1.0);
  s.charts.push_back({le::row_chart_kind::pacf_ar, {6}});
  const auto m = le::build_row_model(s, 2);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};

  le::laplace_marginal_criterion<recursive_distribs> crit(m, pen, hyper, {}, {}, y_start, tight());
  const auto rep = le::fit_marginal(crit, vec({u0}));
  REQUIRE(lo::optimizer_succeeded(rep.optimizer.status));
  CHECK(std::isfinite(rep.optimizer.value));

  const std::vector<double> xhat = le::row_model_chart_values(m, rep.inner_point);
  CHECK(std::abs(xhat[6]) < 1.0);
  MESSAGE("fit_marginal d=1: V=", rep.optimizer.value, ", u=", rep.optimizer.point(0), ", xi1=", xhat[6],
          ", iters=", rep.optimizer.iterations);
}

TEST_CASE("engine chart: gas_pq refusals under a chart") {
  le::row_model_spec s = gaspq_criterion_spec(1.0);
  s.charts.push_back({le::row_chart_kind::pacf_ar, {6}});
  const auto m = le::build_row_model(s, 2);

  const int N = m.n_coordinates();
  Kokkos::View<double*, le::row_model_view::mem> yd("y", N);
  Kokkos::View<double*, le::row_model_view::mem> hi("hi", m.view.information_size);
  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> v3("v3", N, 1);
  std::vector<double> out;

  CHECK_THROWS_WITH_AS(
      (le::assemble_outer_row_model<recursive_distribs>(m, 3, yd, hi, v3, 0, out,
                                                       le::marginal_determinant_information::expected)),
      "assemble_outer_row_model: under a coordinate chart the expected information is not in this version",
      std::invalid_argument);
}
