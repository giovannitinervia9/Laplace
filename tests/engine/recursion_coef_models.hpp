// The models of tools/reference/engine_recursive_coef.py: vector-state recursions whose coefficients carry
// explanatory variables and random effects (row_recursion::coefficient_terms).
#pragma once

#include "recursion_reference_checks.hpp"

#include <map>
#include <string>
#include <utility>
#include <vector>

namespace recursion_coef_test {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
using namespace engine_test;
using namespace recursion_reference;

inline constexpr const char* reference_file = "engine_recursive_coef.csv";

// The columns z (0) and w (1) of the two-series data, row-major, as coefficient covariates.
inline std::vector<double> data_covariates() {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_score_data.csv");
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  std::vector<double> a;
  while (std::getline(f, line)) {
    const auto c = detail::split_csv(line);
    if (c.size() < 5) continue;
    a.push_back(detail::parse_hex(c[2]));
    a.push_back(detail::parse_hex(c[3]));
  }
  return a;
}

// gas_pq(2, 1): kappa_1 with w and a random effect per series, xi_1 with z. Coordinates b0, b1, g0, g1, k1, k2, x1,
// k1w, x1z, then (c_s, r_s) per series, c_s the free start.
inline le::row_model_spec pq_coef_spec(double d, bool crossed) {
  le::row_model_spec s = gaspq_reference_spec("p2q1_free", d, crossed);
  s.n_global = 9;
  s.group_width = 2;
  auto& r = s.reduction.recursion;
  r.start_slot = 9;
  r.n_coefficient_covariates = 2;
  r.coefficient_covariates = data_covariates();
  r.coefficient_terms = {{0, 1, 7}, {2, 0, 8}, {0, -1, 10}};
  return s;
}

// gas_joint with two levels: the persistence of level 0 with z, the cross term of lag 2 with w, the score coefficient
// of level 1 with a random effect per series. Coordinates b0, b1, g0, g1, a00, p0, a11, p1, a01, p0z, a01w, then r_s.
inline le::row_model_spec joint_coef_spec(bool crossed) {
  le::row_model_spec s = joint_reference_spec("j1_cross_stationary", crossed);
  constexpr auto lvl = le::row_recursion_source::level;
  constexpr auto scr = le::row_recursion_source::score;
  s.n_global = 11;
  s.group = s.reduction.recursion.series;
  s.n_groups = 2;
  s.group_width = 1;
  auto& r = s.reduction.recursion;
  r.terms = {{0, scr, 0, 1, 4}, {0, lvl, 0, 1, 5}, {1, scr, 1, 1, 6}, {1, lvl, 1, 1, 7}, {0, scr, 1, 2, 8}};
  r.n_coefficient_covariates = 2;
  r.coefficient_covariates = data_covariates();
  r.coefficient_terms = {{1, 0, 9}, {4, 1, 10}, {2, -1, 11}};
  return s;
}

// gas with predictors on kappa and xi, and the same model as gas_pq(1, 1) with coefficient terms, from a gas(1, 1) of
// recursion_models.hpp with an identity xi and one effect per group on eta_0 (gas_simulated_spec, gas_crossed_spec).
// Coordinates b0, b1, g0, g1, kappa, xi, kappa_w, xi_z, then (u_g, r_g) per group of the first grouping, r_g on kappa,
// then the crossed grouping's. x is the point of the given model on entry and of the twins on return.
inline std::pair<le::row_model_spec, le::row_model_spec> gas_twin_specs(le::row_model_spec a, std::vector<double>& x) {
  const int n = static_cast<int>(a.y.size());
  std::vector<double> z(static_cast<std::size_t>(n)), w(z), both;
  for (int i = 0; i < n; ++i) {
    z[static_cast<std::size_t>(i)] = std::sin(0.9 * i);
    w[static_cast<std::size_t>(i)] = std::cos(1.7 * i + 0.4);
    both.push_back(z[static_cast<std::size_t>(i)]);
    both.push_back(w[static_cast<std::size_t>(i)]);
  }
  const std::vector<double> x_old = x;
  x.assign(x_old.begin(), x_old.begin() + 6);
  x.push_back(0.1);
  x.push_back(-0.08);
  for (int g = 0; g < a.n_groups; ++g) {
    x.push_back(x_old[static_cast<std::size_t>(6 + g)]);
    x.push_back(0.05 * std::sin(2.0 * g + 1.0));
  }
  x.insert(x.end(), x_old.begin() + 6 + a.n_groups, x_old.end());
  a.n_global = 8;
  a.group_width = 2;
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  a.design.resize(6);
  le::row_model_spec b = a;
  a.design.push_back(le::design_column(2, w, 6));
  a.design.push_back(le::design_column(3, z, 7));
  a.design.push_back(le::design_group_effect(a, 2, one, 1));
  b.design.resize(4);  // the columns of eta_0 and eta_1
  b.n_predictors = 2;
  b.param_value = {0, 2};
  for (le::row_model_spec* s : {&a, &b}) {
    s->design.push_back(le::design_group_effect(*s, 0, one, 0));
    if (!s->crossed.empty()) s->design.push_back(le::design_crossed_effect(*s, 1, 0, one, 0));
  }
  auto& r = b.reduction.recursion;
  r.step = 1;
  r.score_lags = r.state_lags = 1;
  r.step_value.clear();
  r.step_slot = {4, 5};
  r.n_coefficient_covariates = 2;
  r.coefficient_covariates = both;
  r.coefficient_terms = {{0, 1, 6}, {1, 0, 7}, {0, -1, 9}};
  return {a, b};
}

// Adds to a recursion one term per coefficient, each on a global slot of its own after the n_global of s, reading a
// covariate column filled with value; the slots of the groupings move by the number of terms.
inline le::row_model_spec with_constant_covariate(le::row_model_spec s, double value) {
  auto& r = s.reduction.recursion;
  const int n_coef = static_cast<int>(r.step == 2 ? r.terms.size() : r.step_slot.size());
  const int first = s.n_global;
  auto move = [&](int& slot) {
    if (slot >= first) slot += n_coef;
  };
  for (auto& t : r.terms) move(t.slot);
  for (int& t : r.step_slot) move(t);
  for (auto& t : r.exog_terms) move(t.slot);
  for (int& t : r.level_slots) move(t);
  for (int& t : r.start_slots) move(t);
  move(r.level_slot);
  move(r.start_slot);
  for (auto& b : s.design)
    for (int& c : b.coefficient) move(c);
  s.n_global += n_coef;
  r.n_coefficient_covariates = 1;
  r.coefficient_covariates.assign(s.y.size(), value);
  for (int e = 0; e < n_coef; ++e) r.coefficient_terms.push_back({e, 0, first + e});
  return s;
}

// The point of the model above: x with extra inserted at the new slots.
inline std::vector<double> with_extra_coordinates(const std::vector<double>& x, int n_global, int n_extra, double extra) {
  std::vector<double> v = x;
  v.insert(v.begin() + n_global, static_cast<std::size_t>(n_extra), extra);
  return v;
}

// A covariate equal to zero leaves the value, the gradient and the information of the coordinates of s bit for bit,
// and gives zero on the added ones.
template <class List>
void check_zero_covariate(const std::string& label, const le::row_model_spec& s, int P, const std::vector<double>& x,
                          bool expected = true) {
  const le::row_model_spec s0 = with_constant_covariate(s, 0.0);
  const int extra = s0.n_global - s.n_global;
  const le::row_model a = le::build_row_model(s, P, 16), b = le::build_row_model(s0, P, 16);
  const std::vector<double> xb = with_extra_coordinates(x, s.n_global, extra, 0.7);
  const int N = a.n_coordinates(), Nb = b.n_coordinates();
  REQUIRE(Nb == N + extra);
  REQUIRE(static_cast<int>(x.size()) == N);
  auto to_b = [&](int i) { return i < s.n_global ? i : i + extra; };
  for (const auto q : {le::row_quantity::value, le::row_quantity::gradient, le::row_quantity::observed_information,
                       le::row_quantity::expected_information}) {
    if (!expected && q == le::row_quantity::expected_information) continue;  // refused by the regime chains
    const auto ra = outer4_test::run_list<List>(a, x, q), rb = outer4_test::run_list<List>(b, xb, q);
    int differ = ra.value == rb.value ? 0 : 1;
    if (q != le::row_quantity::value)
      for (int i = 0; i < N; ++i)
        differ += ra.gradient[static_cast<std::size_t>(i)] != rb.gradient[static_cast<std::size_t>(to_b(i))];
    if (q == le::row_quantity::observed_information || q == le::row_quantity::expected_information) {
      const auto Ha = dense_information(a, ra), Hb = dense_information(b, rb);
      for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
          differ += Ha[static_cast<std::size_t>(i) * N + j] != Hb[static_cast<std::size_t>(to_b(i)) * Nb + to_b(j)];
      for (int e = s.n_global; e < s.n_global + extra; ++e)
        for (int j = 0; j < Nb; ++j) differ += Hb[static_cast<std::size_t>(e) * Nb + j] != 0.0;
    }
    INFO(label, " quantity ", static_cast<int>(q));
    CHECK(differ == 0);
  }
}

// Two models with the same coordinates: worst difference of value, gradient and observed and expected information,
// relative to max(1, |b|).
template <class ListA, class ListB>
double worst_difference(const le::row_model& a, const le::row_model& b, const std::vector<double>& x,
                        bool expected = true) {
  REQUIRE(a.n_coordinates() == b.n_coordinates());
  double worst = 0.0;
  for (const auto q : {le::row_quantity::gradient, le::row_quantity::observed_information,
                       le::row_quantity::expected_information}) {
    if (!expected && q == le::row_quantity::expected_information) continue;
    const auto ra = outer4_test::run_list<ListA>(a, x, q);
    const auto rb = outer4_test::run_list<ListB>(b, x, q);
    worst = std::max(worst, relative_to_one(ra.value, rb.value));
    for (std::size_t i = 0; i < ra.gradient.size(); ++i)
      worst = std::max(worst, relative_to_one(ra.gradient[i], rb.gradient[i]));
    if (q == le::row_quantity::gradient) continue;
    const auto Ha = dense_information(a, ra), Hb = dense_information(b, rb);
    for (std::size_t i = 0; i < Ha.size(); ++i) worst = std::max(worst, relative_to_one(Ha[i], Hb[i]));
  }
  return worst;
}

// max |a - b| / max |b|
inline double worst_relative(const std::vector<double>& a, const std::vector<double>& b) {
  REQUIRE(a.size() == b.size());
  double worst = 0.0, scale = 0.0;
  for (std::size_t k = 0; k < a.size(); ++k) {
    worst = std::max(worst, std::fabs(a[k] - b[k]));
    scale = std::max(scale, std::fabs(b[k]));
  }
  REQUIRE(scale > 0.0);
  return worst / scale;
}

// The outer passes of order 4 with a covariate equal to zero: tau, T[v_a], T[v_a, v_b] and q_ab of the model without
// terms on its coordinates, whatever W and the directions hold on the added ones. Bit for bit on the host. On the device
// the rows are added with atomics, in an order that changes from one launch to the next, so each of these quantities is
// compared within rounding, relative to its largest entry.
template <class List>
void check_zero_covariate_outer(const std::string& label, const le::row_model_spec& s, int P,
                                const std::vector<double>& x) {
  const le::row_model_spec s0 = with_constant_covariate(s, 0.0);
  const int extra = s0.n_global - s.n_global;
  const le::row_model a = le::build_row_model(s, P, 16), b = le::build_row_model(s0, P, 16);
  const int N = a.n_coordinates(), Nb = b.n_coordinates();
  auto to_b = [&](int i) { return i < s.n_global ? i : i + extra; };
  auto widen = [&](const std::vector<double>& v) { return with_extra_coordinates(v, s.n_global, extra, 0.3); };
  std::vector<double> w1, w2, v1, v2;
  outer4_test::make_w_vectors(N, w1, w2);
  outer4_test::make_v_vectors(N, v1, v2);
  const auto oa = outer4_test::run_outer_order4<List>(a, x, outer4_test::dense_outer_w(w1, w2), {v1, v2});
  const auto ob = outer4_test::run_outer_order4<List>(b, widen(x), outer4_test::dense_outer_w(widen(w1), widen(w2)),
                                                      {widen(v1), widen(v2)});
  const le::outer_pass_layout la{N, 2, a.view.information_size}, lb{Nb, 2, b.view.information_size};
  auto ordered = [](int r, int c) { return std::pair<int, int>(std::min(r, c), std::max(r, c)); };
  std::map<std::pair<int, int>, int> at;
  for (std::size_t q = 0; q < b.information_row.size(); ++q)
    at[ordered(b.information_row[q], b.information_column[q])] = static_cast<int>(q);
  int differ = 0;
  double gap = 0.0, scale = 0.0, worst = 0.0;
  auto same = [&](int ia, int ib) {
    const double u = oa[static_cast<std::size_t>(ia)], v = ob[static_cast<std::size_t>(ib)];
    differ += u != v;
    const double d = std::fabs(u - v);
    gap = d <= gap ? gap : d;  // keeps a NaN
    scale = std::max(scale, std::fabs(u));
  };
  auto close_quantity = [&] {
    if (gap != 0.0) worst = gap / scale <= worst ? worst : gap / scale;
    gap = scale = 0.0;
  };
  for (int c = 0; c < N; ++c) same(la.tau() + c, lb.tau() + to_b(c));
  close_quantity();
  for (int d = 0; d < 2; ++d) {
    for (std::size_t q = 0; q < a.information_row.size(); ++q) {
      const int r = to_b(a.information_row[q]), c = to_b(a.information_column[q]);
      same(la.third_direction(d) + static_cast<int>(q), lb.third_direction(d) + at.at(ordered(r, c)));
    }
    close_quantity();
  }
  for (int ab = 0; ab < 3; ++ab) {
    for (int c = 0; c < N; ++c) same(la.third_pair(ab) + c, lb.third_pair(ab) + to_b(c));
    close_quantity();
    same(la.fourth_pair(ab), lb.fourth_pair(ab));
    close_quantity();
  }
  INFO(label, ": ", differ, " entries differ, the largest difference ", worst);
#ifdef KOKKOS_ENABLE_CUDA
  CHECK(worst <= 1e-14);
#else
  CHECK(differ == 0);
#endif
}

}  // namespace recursion_coef_test
