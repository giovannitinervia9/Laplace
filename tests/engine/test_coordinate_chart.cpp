// Coordinate charts on row models (coordinate_chart.hpp, row_model.hpp, row_kernels.hpp,
// outer_rows.hpp, inner_fit.hpp): inner objects, outer passes of orders 3 and 4, chart
// values/Jacobian/forward map, unchanged uncharted path, starts, and refusals.
// Host code: kernels are launched only through the library's functions.
#include <doctest/doctest.h>

#include <laplace/bijector/pacf_ar.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/outer_rows.hpp>

#include "engine_models.hpp"
#include "recursion_models.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

namespace le = laplace::engine;
using chart_distribs = le::distrib_list<laplace::distrib::poisson_distrib>;
using dvec = Kokkos::View<double*, le::row_model_view::mem>;
using dmat = Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem>;

// measured on gcc (worst of models A and B): value 1.5e-16, g 1.4e-16, H 1.7e-16, Hexp 1.7e-16, tau 3.9e-16,
// T[v] 3.7e-16, T[v, v] 5.1e-16, q 1.2e-15
constexpr double bound_value = 1e-15;
constexpr double bound_g = 1e-15;
constexpr double bound_H = 1e-15;
constexpr double bound_Hexp = 1e-15;
constexpr double bound_tau = 2e-15;
constexpr double bound_T = 2e-15;
constexpr double bound_TT = 2e-15;
constexpr double bound_q = 5e-15;

using entry_key = std::tuple<std::string, std::string, int, int>;
using entry_map = std::map<entry_key, double>;

struct chart_csv_data {
  entry_map data;
  entry_map ref;
};

const chart_csv_data& load_csv_data() {
  static const chart_csv_data loaded = []() {
    chart_csv_data out;
    {
      std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_coordinate_chart_data.csv");
      if (!f.good()) throw std::runtime_error("cannot read engine_coordinate_chart_data.csv");
      std::string line;
      std::getline(f, line);
      while (std::getline(f, line)) {
        if (line.empty()) continue;
        const auto c = engine_test::detail::split_csv(line);
        out.data[{c[0], c[1], std::stoi(c[2]), std::stoi(c[3])}] = engine_test::detail::parse_hex(c[4]);
      }
    }
    {
      std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_coordinate_chart.csv");
      if (!f.good()) throw std::runtime_error("cannot read engine_coordinate_chart.csv");
      std::string line;
      std::getline(f, line);
      while (std::getline(f, line)) {
        if (line.empty()) continue;
        const auto c = engine_test::detail::split_csv(line);
        out.ref[{c[0], c[1], std::stoi(c[2]), std::stoi(c[3])}] =
            engine_test::detail::parse_hex(c[4]) + engine_test::detail::parse_hex(c[5]);
      }
    }
    return out;
  }();
  return loaded;
}

double get_entry(const entry_map& m, const std::string& model, const std::string& kind, int i, int j = 0) {
  const auto it = m.find({model, kind, i, j});
  if (it == m.end())
    throw std::runtime_error("missing entry (" + model + ", " + kind + ", " + std::to_string(i) + ", " +
                             std::to_string(j) + ")");
  return it->second;
}

le::row_model_spec make_spec_A(bool with_chart = true) {
  const auto& d = load_csv_data().data;
  const int n = 40;
  std::vector<double> one(n, 1.0), t(n), t2(n), s3(n), resp(n);
  for (int i = 0; i < n; ++i) {
    t[i] = get_entry(d, "A", "unit", i);
    t2[i] = t[i] * t[i] - 1.0 / 3.0;
    s3[i] = std::sin(3.0 * t[i]);
    resp[i] = get_entry(d, "A", "resp", i);
  }
  le::row_model_spec s;
  s.distrib = 0;
  s.n_predictors = 1;
  s.n_global = 4;
  s.y = resp;
  s.design = {le::design_column(0, one, 0), le::design_column(0, t, 1), le::design_column(0, t2, 2),
              le::design_column(0, s3, 3)};
  s.nodes = {engine_test::link_node(0)};
  s.param_value = {1};
  if (with_chart) s.charts = {{le::row_chart_kind::pacf_ar, {1, 2, 3}}};
  return s;
}

le::row_model_spec make_spec_B() {
  const auto& d = load_csv_data().data;
  const int n = 48;
  std::vector<double> one(n, 1.0), t(n), resp(n);
  std::vector<int> grp(n);
  for (int i = 0; i < n; ++i) {
    t[i] = get_entry(d, "B", "unit", i);
    resp[i] = get_entry(d, "B", "resp", i);
    grp[i] = static_cast<int>(std::lround(get_entry(d, "B", "group", i)));
  }
  le::row_model_spec s;
  s.distrib = 0;
  s.n_predictors = 1;
  s.n_global = 1;
  s.group = grp;
  s.n_groups = 4;
  s.group_width = 2;
  s.y = resp;
  s.design = {le::design_column(0, one, 0), le::design_group_effect(s, 0, one, 0),
              le::design_group_effect(s, 0, t, 1)};
  s.nodes = {engine_test::link_node(0)};
  s.param_value = {1};
  s.charts = {{le::row_chart_kind::pacf_ar, {1, 2}}};
  return s;
}

std::vector<double> load_vector(const std::string& model, const std::string& kind, int N) {
  const auto& d = load_csv_data().data;
  std::vector<double> out(static_cast<std::size_t>(N));
  for (int i = 0; i < N; ++i) out[static_cast<std::size_t>(i)] = get_entry(d, model, kind, i);
  return out;
}

dvec upload_vec(const std::vector<double>& v, const char* name) {
  dvec dv(name, v.size());
  auto hv = Kokkos::create_mirror_view(dv);
  for (std::size_t i = 0; i < v.size(); ++i) hv(i) = v[i];
  Kokkos::deep_copy(dv, hv);
  return dv;
}

dmat upload_dirs(const std::vector<double>& v1, const std::vector<double>& v2) {
  const int N = static_cast<int>(v1.size());
  dmat V("V", N, 2);
  auto hv = Kokkos::create_mirror_view(V);
  for (int i = 0; i < N; ++i) {
    hv(i, 0) = v1[static_cast<std::size_t>(i)];
    hv(i, 1) = v2[static_cast<std::size_t>(i)];
  }
  Kokkos::deep_copy(V, hv);
  return V;
}

std::vector<double> load_W_layout(const le::row_model& m, const std::string& model) {
  const auto& d = load_csv_data().data;
  const int I = m.view.information_size;
  std::vector<double> W(static_cast<std::size_t>(I), 0.0);
  for (int p = 0; p < I; ++p) {
    const int r = m.information_row[static_cast<std::size_t>(p)];
    const int c = m.information_column[static_cast<std::size_t>(p)];
    W[static_cast<std::size_t>(p)] = get_entry(d, model, "W", r, c);
  }
  return W;
}

double rel_error(const std::vector<double>& got, const std::vector<double>& ref) {
  double max_ref = 0.0;
  for (double v : ref) max_ref = std::max(max_ref, std::abs(v));
  const double scale = std::max(1.0, max_ref);
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) worst = std::max(worst, std::abs(got[i] - ref[i]) / scale);
  return worst;
}

void check_inner_model(const std::string& name, const le::row_model_spec& spec, std::size_t expected_instances) {
  const auto& ref = load_csv_data().ref;
  const le::row_model m = le::build_row_model(spec, 1);
  CHECK(m.chart_instances.size() == expected_instances);
  const int N = m.n_coordinates();
  const int I = m.view.information_size;
  const std::vector<double> y = load_vector(name, "y", N);
  const dvec yd = upload_vec(y, "y");

  le::row_assembly av, ag, ao, ae;
  le::assemble_row_model<chart_distribs>(m, yd, le::row_quantity::value, av);
  le::assemble_row_model<chart_distribs>(m, yd, le::row_quantity::gradient, ag);
  le::assemble_row_model<chart_distribs>(m, yd, le::row_quantity::observed_information, ao);
  le::assemble_row_model<chart_distribs>(m, yd, le::row_quantity::expected_information, ae);

  const double ref_val = get_entry(ref, name, "value", 0);
  const double val_scale = std::max(1.0, std::abs(ref_val));
  double err_val = 0.0;
  for (double v : {av.value, ag.value, ao.value, ae.value}) err_val = std::max(err_val, std::abs(v - ref_val) / val_scale);
  MESSAGE("chart ", name, " value: ", err_val);
  CHECK(err_val <= bound_value);

  std::vector<double> ref_g(static_cast<std::size_t>(N));
  for (int i = 0; i < N; ++i) ref_g[static_cast<std::size_t>(i)] = get_entry(ref, name, "g", i);
  double err_g = rel_error(ag.gradient, ref_g);
  err_g = std::max(err_g, rel_error(ao.gradient, ref_g));
  err_g = std::max(err_g, rel_error(ae.gradient, ref_g));
  MESSAGE("chart ", name, " g: ", err_g);
  CHECK(err_g <= bound_g);

  std::vector<double> ref_H(static_cast<std::size_t>(I)), ref_Hexp(static_cast<std::size_t>(I));
  for (int p = 0; p < I; ++p) {
    const int r = m.information_row[static_cast<std::size_t>(p)];
    const int c = m.information_column[static_cast<std::size_t>(p)];
    ref_H[static_cast<std::size_t>(p)] = get_entry(ref, name, "H", r, c);
    ref_Hexp[static_cast<std::size_t>(p)] = get_entry(ref, name, "Hexp", r, c);
  }
  const double err_H = rel_error(ao.information, ref_H);
  MESSAGE("chart ", name, " H: ", err_H);
  CHECK(err_H <= bound_H);

  const double err_Hexp = rel_error(ae.information, ref_Hexp);
  MESSAGE("chart ", name, " Hexp: ", err_Hexp);
  CHECK(err_Hexp <= bound_Hexp);
}

void check_outer_model(const std::string& name, const le::row_model_spec& spec) {
  const auto& ref = load_csv_data().ref;
  const le::row_model m = le::build_row_model(spec, 1);
  const int N = m.n_coordinates();
  const int I = m.view.information_size;
  const std::vector<double> y = load_vector(name, "y", N);
  const std::vector<double> W = load_W_layout(m, name);
  const std::vector<double> v1 = load_vector(name, "v1", N);
  const std::vector<double> v2 = load_vector(name, "v2", N);
  const dvec yd = upload_vec(y, "y");
  const dvec Wd = upload_vec(W, "W");
  const dmat Vd = upload_dirs(v1, v2);

  std::vector<double> out3, out4;
  le::assemble_outer_row_model<chart_distribs>(m, 3, yd, Wd, Vd, 0, out3);
  le::assemble_outer_row_model<chart_distribs>(m, 4, yd, Wd, Vd, 2, out4);

  const le::outer_pass_layout lo{N, 2, I};
  REQUIRE(static_cast<int>(out3.size()) == lo.size(3));
  REQUIRE(static_cast<int>(out4.size()) == lo.size(4));

  std::vector<double> ref_tau(static_cast<std::size_t>(N));
  for (int i = 0; i < N; ++i) ref_tau[static_cast<std::size_t>(i)] = get_entry(ref, name, "tau", i);
  const std::vector<double> tau3(out3.begin(), out3.begin() + N);
  const std::vector<double> tau4(out4.begin(), out4.begin() + N);
  const double err_tau = rel_error(tau3, ref_tau);
  MESSAGE("chart ", name, " tau: ", err_tau);
  CHECK(err_tau <= bound_tau);
  CHECK(rel_error(tau4, tau3) <= 1e-15);

  std::vector<double> got_T, ref_T;
  got_T.reserve(static_cast<std::size_t>(2 * I));
  ref_T.reserve(static_cast<std::size_t>(2 * I));
  for (int al = 0; al < 2; ++al) {
    const std::string kind = al == 0 ? "T1" : "T2";
    const int off = lo.third_direction(al);
    for (int p = 0; p < I; ++p) {
      const int r = m.information_row[static_cast<std::size_t>(p)];
      const int c = m.information_column[static_cast<std::size_t>(p)];
      got_T.push_back(out4[static_cast<std::size_t>(off + p)]);
      ref_T.push_back(get_entry(ref, name, kind, r, c));
    }
  }
  const double err_T = rel_error(got_T, ref_T);
  MESSAGE("chart ", name, " T: ", err_T);
  CHECK(err_T <= bound_T);

  const char* tt_kinds[3] = {"T11", "T12", "T22"};
  std::vector<double> got_TT, ref_TT;
  got_TT.reserve(static_cast<std::size_t>(3 * N));
  ref_TT.reserve(static_cast<std::size_t>(3 * N));
  for (int ab = 0; ab < 3; ++ab) {
    const int off = lo.third_pair(ab);
    for (int i = 0; i < N; ++i) {
      got_TT.push_back(out4[static_cast<std::size_t>(off + i)]);
      ref_TT.push_back(get_entry(ref, name, tt_kinds[ab], i));
    }
  }
  const double err_TT = rel_error(got_TT, ref_TT);
  MESSAGE("chart ", name, " TT: ", err_TT);
  CHECK(err_TT <= bound_TT);

  const char* q_kinds[3] = {"q11", "q12", "q22"};
  std::vector<double> got_q(3), ref_q(3);
  for (int ab = 0; ab < 3; ++ab) {
    got_q[static_cast<std::size_t>(ab)] = out4[static_cast<std::size_t>(lo.fourth_pair(ab))];
    ref_q[static_cast<std::size_t>(ab)] = get_entry(ref, name, q_kinds[ab], 0);
  }
  const double err_q = rel_error(got_q, ref_q);
  MESSAGE("chart ", name, " q: ", err_q);
  CHECK(err_q <= bound_q);
}

void check_values_jacobian_free(const std::string& name, const le::row_model_spec& spec) {
  const le::row_model m = le::build_row_model(spec, 1);
  const int N = m.n_coordinates();
  const std::vector<double> y = load_vector(name, "y", N);
  const std::vector<double> x = le::row_model_chart_values(m, y);

  std::vector<double> x_direct = y;
  for (const auto& inst : m.chart_instances) {
    const int q = static_cast<int>(inst.coordinates.size());
    laplace::bijector::pacf_ar_bijector b(q);
    std::vector<double> w(static_cast<std::size_t>(b.scratch_size()), 0.0);
    double yl[8] = {}, xl[8] = {};
    for (int a = 0; a < q; ++a) yl[a] = y[static_cast<std::size_t>(inst.coordinates[static_cast<std::size_t>(a)])];
    b.inverse(yl, xl, w.data());
    for (int a = 0; a < q; ++a) x_direct[static_cast<std::size_t>(inst.coordinates[static_cast<std::size_t>(a)])] = xl[a];
  }
  for (int i = 0; i < N; ++i) CHECK(x[static_cast<std::size_t>(i)] == x_direct[static_cast<std::size_t>(i)]);

  const std::vector<double> y_back = le::row_model_chart_free(m, x);
  for (int i = 0; i < N; ++i)
    CHECK(std::abs(y_back[static_cast<std::size_t>(i)] - y[static_cast<std::size_t>(i)]) <= 1e-13);

  const auto jac = le::row_model_chart_jacobian(m, y);
  REQUIRE(jac.size() == m.chart_instances.size());
  const double eps = 1e-6;
  for (std::size_t k = 0; k < m.chart_instances.size(); ++k) {
    const auto& C = m.chart_instances[k].coordinates;
    const int q = static_cast<int>(C.size());
    double max_j = 0.0;
    for (double v : jac[k]) max_j = std::max(max_j, std::abs(v));
    const double scale = std::max(1.0, max_j);
    for (int b = 0; b < q; ++b) {
      std::vector<double> yp = y, ym = y;
      yp[static_cast<std::size_t>(C[static_cast<std::size_t>(b)])] += eps;
      ym[static_cast<std::size_t>(C[static_cast<std::size_t>(b)])] -= eps;
      const std::vector<double> xp = le::row_model_chart_values(m, yp);
      const std::vector<double> xm = le::row_model_chart_values(m, ym);
      for (int a = 0; a < q; ++a) {
        const double fd = (xp[static_cast<std::size_t>(C[static_cast<std::size_t>(a)])] -
                           xm[static_cast<std::size_t>(C[static_cast<std::size_t>(a)])]) /
                          (2.0 * eps);
        const double got = jac[k][static_cast<std::size_t>(a) * q + b];
        CHECK(std::abs(got - fd) / scale <= 1e-8);
      }
    }
  }
}

void check_uncharted_unchanged() {
  const le::row_model m0 = le::build_row_model(make_spec_A(false), 1);
  const le::row_model mA = le::build_row_model(make_spec_A(true), 1);
  const int N = mA.n_coordinates();
  const std::vector<double> y = load_vector("A", "y", N);
  const std::vector<double> x = le::row_model_chart_values(mA, y);
  const dvec xd = upload_vec(x, "x");

  for (le::row_quantity q : {le::row_quantity::value, le::row_quantity::gradient,
                             le::row_quantity::observed_information, le::row_quantity::expected_information}) {
    le::row_assembly o0, oA;
    le::assemble_row_model<chart_distribs>(m0, xd, q, o0);
    le::detail_rows::assemble_row_model_x<chart_distribs>(mA, xd, q, oA);
    CHECK(o0.value == oA.value);
    CHECK(o0.gradient == oA.gradient);
    CHECK(o0.information == oA.information);
  }

  const std::vector<double> W = load_W_layout(mA, "A");
  const std::vector<double> v1 = load_vector("A", "v1", N);
  const std::vector<double> v2 = load_vector("A", "v2", N);
  const dvec Wd = upload_vec(W, "W");
  const dmat Vd = upload_dirs(v1, v2);
  std::vector<double> out0, outA;
  le::assemble_outer_row_model<chart_distribs>(m0, 4, xd, Wd, Vd, 2, out0);
  le::detail_outer::assemble_outer_row_model_x<chart_distribs>(mA, 4, xd, Wd, Vd, 2, outA);
  CHECK(out0 == outA);
}

void check_starts_forward_map() {
  const le::row_model mA = le::build_row_model(make_spec_A(true), 1);
  const std::vector<double> y0 = le::row_model_start_value<chart_distribs>(mA);
  const std::vector<double> nat = le::detail_inner_start::natural_start<chart_distribs>(mA);
  for (double v : y0) CHECK(std::isfinite(v));
  const std::vector<double> x0 = le::row_model_chart_values(mA, y0);
  REQUIRE(x0.size() == nat.size());
  for (std::size_t i = 0; i < x0.size(); ++i) CHECK(std::abs(x0[i] - nat[i]) <= 1e-14);

  const std::vector<double> bad = {0.0, 1.5, 0.0, 0.0};
  CHECK_THROWS_WITH_AS(le::row_model_chart_free(mA, bad), "the start of chart 0 is not stationary",
                       std::invalid_argument);
}

void check_refusals() {
  {
    auto s = make_spec_A(false);
    s.charts = {{le::row_chart_kind::pacf_ar, {}}};
    CHECK_THROWS_WITH_AS(le::build_row_model(s, 1), "row model: chart 0: it needs 1 to 8 slots",
                         std::invalid_argument);
  }
  {
    auto s = make_spec_A(false);
    s.n_global = 10;
    s.charts = {{le::row_chart_kind::pacf_ar, {0, 1, 2, 3, 4, 5, 6, 7, 8}}};
    CHECK_THROWS_WITH_AS(le::build_row_model(s, 1), "row model: chart 0: it needs 1 to 8 slots",
                         std::invalid_argument);
  }
  {
    auto s = make_spec_A(false);
    s.charts = {{le::row_chart_kind::pacf_ar, {1, 4}}};
    CHECK_THROWS_WITH_AS(le::build_row_model(s, 1), "row model: chart 0: a slot outside the block's local slots",
                         std::invalid_argument);
  }
  {
    auto s = make_spec_A(false);
    s.charts = {{le::row_chart_kind::pacf_ar, {1, 1}}};
    CHECK_THROWS_WITH_AS(le::build_row_model(s, 1), "row model: chart 0: a slot appears twice",
                         std::invalid_argument);
  }
  {
    auto s = make_spec_B();
    s.charts = {{le::row_chart_kind::pacf_ar, {0, 1}}};
    CHECK_THROWS_WITH_AS(le::build_row_model(s, 1), "row model: chart 0: slots of the global block and of a grouping",
                         std::invalid_argument);
  }
  {
    auto s = make_spec_A(false);
    s.charts = {{le::row_chart_kind::pacf_ar, {1, 2}}, {le::row_chart_kind::pacf_ar, {2, 3}}};
    CHECK_THROWS_WITH_AS(le::build_row_model(s, 1), "row model: chart 1: a slot of chart 0 too",
                         std::invalid_argument);
  }

  const le::row_model mA = le::build_row_model(make_spec_A(true), 1);
  const int N = mA.n_coordinates();
  const std::vector<double> y = load_vector("A", "y", N);
  const std::vector<double> W = load_W_layout(mA, "A");
  const std::vector<double> v1 = load_vector("A", "v1", N);
  const std::vector<double> v2 = load_vector("A", "v2", N);
  const dvec yd = upload_vec(y, "y");
  const dvec Wd = upload_vec(W, "W");
  const dmat Vd = upload_dirs(v1, v2);
  const dvec kd = upload_vec({1.0}, "kappa");
  std::vector<double> out;

  CHECK_THROWS_WITH_AS((le::assemble_outer_row_model<chart_distribs, 5>(mA, 5, yd, Wd, Vd, 2, out)),
                       "assemble_outer_row_model: under a coordinate chart order 5 is not in this version",
                       std::invalid_argument);
  CHECK_THROWS_WITH_AS((le::assemble_outer_row_model<chart_distribs>(
                           mA, 4, yd, Wd, Vd, 2, out, le::marginal_determinant_information::observed, 1, kd)),
                       "assemble_outer_row_model: under a coordinate chart a third cumulant is not in this version",
                       std::invalid_argument);
  CHECK_THROWS_WITH_AS(
      (le::assemble_outer_row_model<chart_distribs>(mA, 4, yd, Wd, Vd, 2, out,
                                                   le::marginal_determinant_information::expected)),
      "assemble_outer_row_model: under a coordinate chart the expected information is not in this version",
      std::invalid_argument);
}

}  // namespace

TEST_CASE("engine chart: inner objects against the SymPy reference") {
  check_inner_model("A", make_spec_A(), 1u);
  check_inner_model("B", make_spec_B(), 4u);
}

TEST_CASE("engine chart: outer passes against the SymPy reference") {
  check_outer_model("A", make_spec_A());
  check_outer_model("B", make_spec_B());
}

TEST_CASE("engine chart: values, Jacobian and the free map") {
  check_values_jacobian_free("A", make_spec_A());
  check_values_jacobian_free("B", make_spec_B());
}

TEST_CASE("engine chart: a model without charts is unchanged") { check_uncharted_unchanged(); }

TEST_CASE("engine chart: starts through the forward map") { check_starts_forward_map(); }

TEST_CASE("engine chart: refusals") { check_refusals(); }
