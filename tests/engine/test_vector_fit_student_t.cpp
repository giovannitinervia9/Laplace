// Inner fits of multivariate Student t models (mvstudent_t1 and mvstudent_t2 over log-Cholesky):
// equivalence between the scale and inverse-scale parametrizations, and convergence to mvgaussian1
// when nu is held at 1e9.
#include "vector_fit_common.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

using namespace vector_fit_test;

constexpr double bound_t = 1e-13;
constexpr double bound_limit = 5e-8;
constexpr double bound_value = 5e-14;

using student_distribs = le::distrib_list<mvt1_t, mvt2_t, mvg1_t>;

// Builds A = L L' (row-major d x d) from packed log-Cholesky coordinates u.
std::vector<double> matrix_from_log_chol(const std::vector<double>& u, int d) {
  std::vector<double> L(static_cast<std::size_t>(d) * d, 0.0);
  std::size_t pos = 0;
  for (int i = 0; i < d; ++i) {
    for (int j = 0; j < i; ++j) L[static_cast<std::size_t>(i) * d + j] = u[pos++];
    L[static_cast<std::size_t>(i) * d + i] = std::exp(u[pos++]);
  }
  std::vector<double> A(static_cast<std::size_t>(d) * d, 0.0);
  for (int i = 0; i < d; ++i)
    for (int j = 0; j < d; ++j) {
      double s = 0.0;
      const int kmax = std::min(i, j);
      for (int k = 0; k <= kmax; ++k) s += L[static_cast<std::size_t>(i) * d + k] * L[static_cast<std::size_t>(j) * d + k];
      A[static_cast<std::size_t>(i) * d + j] = s;
    }
  return A;
}

void simulate_two_group_student(int d, int n, std::uint64_t seed, std::vector<double>& y, std::vector<int>& group) {
  engine_test::rng r(seed);
  const double mu[2][3] = {{0.5, -0.4, 0.8}, {-0.6, 0.9, -0.2}};
  const double A[2][9] = {
      {0.8, 0.0, 0.0, 0.25, 0.7, 0.0, -0.15, 0.3, 0.9},
      {0.6, 0.0, 0.0, -0.2, 0.95, 0.0, 0.25, -0.2, 0.75},
  };
  y.assign(static_cast<std::size_t>(n) * d, 0.0);
  group.assign(static_cast<std::size_t>(n), 0);
  for (int i = 0; i < n; ++i) {
    const int g = i < n / 2 ? 0 : 1;
    group[static_cast<std::size_t>(i)] = g;
    const double c = 2.0 * r.gamma(2.5);
    const double scale = 1.0 / std::sqrt(c / 5.0);
    double z[3] = {r.norm(), r.norm(), r.norm()};
    for (int a = 0; a < d; ++a) {
      double v = 0.0;
      for (int b = 0; b <= a; ++b) v += A[g][a * d + b] * z[b];
      y[static_cast<std::size_t>(i) * d + a] = mu[g][a] + v * scale;
    }
  }
}

template <class D>
le::row_model build_student_two_group_model(int distrib_index, const std::vector<double>& y,
                                            const std::vector<int>& group, int d, bool hold_nu) {
  const int n = static_cast<int>(group.size());
  const int n_mat = d * (d + 1) / 2;
  const int P = d + n_mat + 1;
  const int R = P;

  le::row_model_spec s;
  s.n_predictors = R;
  s.distrib = distrib_index;
  s.response_dimension = d;
  s.y = y;
  for (int r = 0; r < d + n_mat; ++r) add_factor_design(s, r, group, 2, 2 * r);
  if (hold_nu) {
    s.n_global = 2 * (d + n_mat);
    s.offset.resize(static_cast<std::size_t>(R));
    s.offset[static_cast<std::size_t>(R - 1)].assign(static_cast<std::size_t>(n), std::log(1e9));
  } else {
    s.n_global = 2 * (d + n_mat) + 1;
    s.design.push_back(le::design_column(R - 1, std::vector<double>(static_cast<std::size_t>(n), 1.0), s.n_global - 1));
  }
  s.nodes = {make_link_node(R - 1, lb::scalar_bijector_map::log)};
  s.param_value.resize(static_cast<std::size_t>(P));
  for (int j = 0; j < P - 1; ++j) s.param_value[static_cast<std::size_t>(j)] = j;
  s.param_value[static_cast<std::size_t>(P - 1)] = R;
  s.distrib_instance = le::make_row_distrib_instance(D(log_chol(d)));
  return le::build_row_model(s, P, 8);
}

}  // namespace

TEST_CASE("engine vector: mvstudent_t1 and mvstudent_t2 fit the same law") {
  constexpr int d = 3;
  constexpr int n = 400;
  std::vector<double> y;
  std::vector<int> group;
  simulate_two_group_student(d, n, 2026122202ULL, y, group);

  const le::row_model m1 = build_student_two_group_model<mvt1_t>(0, y, group, d, false);
  const le::row_model m2 = build_student_two_group_model<mvt2_t>(1, y, group, d, false);

  double obj1 = 0.0, obj2 = 0.0;
  const std::vector<double> est1 = fit_from_data<student_distribs>(m1, obj1);
  const std::vector<double> est2 = fit_from_data<student_distribs>(m2, obj2);

  const double val_err = std::abs(obj1 - obj2) / std::abs(obj1);
  double loc_nu_err = 0.0;
  for (int j = 0; j < 2 * d; ++j)
    loc_nu_err = std::max(loc_nu_err, std::abs(est1[static_cast<std::size_t>(j)] - est2[static_cast<std::size_t>(j)]) /
                                          (1.0 + std::abs(est1[static_cast<std::size_t>(j)])));
  loc_nu_err = std::max(loc_nu_err, std::abs(est1[18] - est2[18]) / (1.0 + std::abs(est1[18])));

  double prod_err = 0.0;
  const int n_mat = d * (d + 1) / 2;
  for (int g = 0; g < 2; ++g) {
    std::vector<double> u1(static_cast<std::size_t>(n_mat)), u2(static_cast<std::size_t>(n_mat));
    for (int k = 0; k < n_mat; ++k) {
      const int r = d + k;
      u1[static_cast<std::size_t>(k)] = est1[static_cast<std::size_t>(2 * r)] + (g == 1 ? est1[static_cast<std::size_t>(2 * r + 1)] : 0.0);
      u2[static_cast<std::size_t>(k)] = est2[static_cast<std::size_t>(2 * r)] + (g == 1 ? est2[static_cast<std::size_t>(2 * r + 1)] : 0.0);
    }
    const std::vector<double> S1 = matrix_from_log_chol(u1, d);
    const std::vector<double> Q2 = matrix_from_log_chol(u2, d);
    for (int i = 0; i < d; ++i)
      for (int j = 0; j < d; ++j) {
        double p = 0.0;
        for (int k = 0; k < d; ++k) p += S1[static_cast<std::size_t>(i) * d + k] * Q2[static_cast<std::size_t>(k) * d + j];
        prod_err = std::max(prod_err, std::abs(p - (i == j ? 1.0 : 0.0)));
      }
  }

  MESSAGE("mvstudent_t1 vs mvstudent_t2: obj rel diff ", val_err, ", loc/log_nu rel diff ", loc_nu_err,
          ", max |Sigma1 Q2 - I| ", prod_err);
  CHECK(val_err <= bound_value);
  CHECK(loc_nu_err <= bound_t);
  CHECK(prod_err <= bound_t);
}

TEST_CASE("engine vector: mvstudent_t1 with nu held at 1e9 matches mvgaussian1") {
  // d = 3, n = 400, two groups.
  {
    constexpr int d = 3;
    constexpr int n = 400;
    std::vector<double> y;
    std::vector<int> group;
    simulate_two_group_student(d, n, 2026122202ULL, y, group);

    const le::row_model mt = build_student_two_group_model<mvt1_t>(0, y, group, d, true);

    const int Pg = d + d * (d + 1) / 2;
    le::row_model_spec sg;
    sg.n_predictors = Pg;
    sg.distrib = 2;
    sg.response_dimension = d;
    sg.y = y;
    sg.n_global = 2 * Pg;
    for (int r = 0; r < Pg; ++r) add_factor_design(sg, r, group, 2, 2 * r);
    sg.param_value.resize(static_cast<std::size_t>(Pg));
    for (int j = 0; j < Pg; ++j) sg.param_value[static_cast<std::size_t>(j)] = j;
    sg.distrib_instance = le::make_row_distrib_instance(mvg1_t(log_chol(d)));
    const le::row_model mg = le::build_row_model(sg, Pg, 8);

    double obj_t = 0.0, obj_g = 0.0;
    const std::vector<double> est_t = fit_from_data<student_distribs>(mt, obj_t);
    const std::vector<double> est_g = fit_from_data<student_distribs>(mg, obj_g);

    double err = 0.0;
    for (std::size_t j = 0; j < est_g.size(); ++j)
      err = std::max(err, std::abs(est_t[j] - est_g[j]) / (1.0 + std::abs(est_g[j])));
    MESSAGE("d=3 nu=1e9 limit: max relative estimate diff ", err);
    CHECK(err <= bound_limit);
  }

  // d = 6, n = 200, intercepts only (P = 28 for mvt1, P = 27 for mvg1).
  {
    constexpr int d = 6;
    constexpr int n = 200;
    constexpr int Pg = d + d * (d + 1) / 2;  // 27
    constexpr int Pt = Pg + 1;               // 28
    engine_test::rng r(2026122203ULL);

    const double mean[d] = {0.3, -0.5, 0.9, -0.2, 0.6, -0.8};
    double A[d * d] = {};
    for (int i = 0; i < d; ++i) {
      A[i * d + i] = 0.7 + 0.08 * static_cast<double>(i);
      for (int j = 0; j < i; ++j) A[i * d + j] = ((i + j) % 2 == 0 ? 0.15 : -0.12) / static_cast<double>(1 + i - j);
    }
    std::vector<double> y(static_cast<std::size_t>(n) * d, 0.0);
    double z[d];
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < d; ++j) z[j] = r.norm();
      for (int a = 0; a < d; ++a) {
        double v = mean[a];
        for (int b = 0; b <= a; ++b) v += A[a * d + b] * z[b];
        y[static_cast<std::size_t>(i) * d + a] = v;
      }
    }

    const std::vector<double> one(n, 1.0);
    le::row_model_spec st;
    st.n_predictors = Pt;
    st.distrib = 0;
    st.response_dimension = d;
    st.y = y;
    st.n_global = Pg;
    for (int j = 0; j < Pg; ++j) st.design.push_back(le::design_column(j, one, j));
    st.offset.resize(Pt);
    st.offset[Pt - 1].assign(n, std::log(1e9));
    st.nodes = {make_link_node(Pt - 1, lb::scalar_bijector_map::log)};
    st.param_value.resize(Pt);
    for (int j = 0; j < Pg; ++j) st.param_value[static_cast<std::size_t>(j)] = j;
    st.param_value[Pg] = Pt;
    st.distrib_instance = le::make_row_distrib_instance(mvt1_t(log_chol(d)));
    const le::row_model mt = le::build_row_model(st, Pt, 8);

    le::row_model_spec sg;
    sg.n_predictors = Pg;
    sg.distrib = 2;
    sg.response_dimension = d;
    sg.y = y;
    sg.n_global = Pg;
    for (int j = 0; j < Pg; ++j) sg.design.push_back(le::design_column(j, one, j));
    sg.param_value.resize(Pg);
    for (int j = 0; j < Pg; ++j) sg.param_value[static_cast<std::size_t>(j)] = j;
    sg.distrib_instance = le::make_row_distrib_instance(mvg1_t(log_chol(d)));
    const le::row_model mg = le::build_row_model(sg, Pg, 8);

    double obj_t = 0.0, obj_g = 0.0;
    const std::vector<double> est_t = fit_from_data<student_distribs>(mt, obj_t);
    const std::vector<double> est_g = fit_from_data<student_distribs>(mg, obj_g);

    double err = 0.0;
    for (std::size_t j = 0; j < est_g.size(); ++j)
      err = std::max(err, std::abs(est_t[j] - est_g[j]) / (1.0 + std::abs(est_g[j])));
    MESSAGE("d=6 nu=1e9 limit: max relative estimate diff ", err);
    CHECK(err <= bound_limit);
  }
}
