// Shared helpers for the tests of explanatory variables on a recursion's free start (row_recursion::start_terms):
// builds a twin model with start terms whose coordinates map linearly (x_a = J x_b) into a reference model with one
// start coordinate per series, and checks value, gradient, observed and expected information, order-4 outer passes and
// unit scores through the chain rule.
#pragma once

#include "recursion_coef_models.hpp"

#include <laplace/engine/unit_scores.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace start_terms_test {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
using namespace engine_test;
using namespace recursion_reference;

struct start_twin {
  le::row_model_spec b;
  std::vector<double> J;
  int Na = 0;
  int Nb = 0;
};

inline start_twin with_start_terms(const le::row_model_spec& a, int variant) {
  if (variant != 0 && variant != 1) throw std::invalid_argument("with_start_terms: variant must be 0 or 1");
  REQUIRE(a.n_groups == 2);
  REQUIRE(a.group_width >= 1);
  const int N0 = a.n_global;
  const int K = a.group_width;
  const int Na = N0 + 2 * K;

  start_twin tw;
  tw.b = a;
  tw.Na = Na;
  auto& r = tw.b.reduction.recursion;
  r.start_terms.clear();

  if (variant == 0) {
    const double cov[2] = {0.7, -1.3};
    tw.b.group.clear();
    tw.b.n_groups = 0;
    tw.b.group_width = 0;
    tw.b.n_global = N0 + 2 * K;
    tw.Nb = N0 + 2 * K;
    if (r.step == 2) {
      r.start_slots.resize(static_cast<std::size_t>(K));
      for (int k = 0; k < K; ++k) r.start_slots[static_cast<std::size_t>(k)] = N0 + k;
    } else {
      r.start_slot = N0;
    }
    r.n_start_covariates = 1;
    r.start_covariates = {cov[0], cov[1]};
    for (int k = 0; k < K; ++k) r.start_terms.push_back({k, 0, N0 + K + k});

    tw.J.assign(static_cast<std::size_t>(tw.Na) * static_cast<std::size_t>(tw.Nb), 0.0);
    for (int i = 0; i < N0; ++i)
      tw.J[static_cast<std::size_t>(i) * static_cast<std::size_t>(tw.Nb) + static_cast<std::size_t>(i)] = 1.0;
    for (int s = 0; s < 2; ++s) {
      for (int k = 0; k < K; ++k) {
        const std::size_t row = static_cast<std::size_t>(N0 + s * K + k);
        tw.J[row * static_cast<std::size_t>(tw.Nb) + static_cast<std::size_t>(N0 + k)] = 1.0;
        tw.J[row * static_cast<std::size_t>(tw.Nb) + static_cast<std::size_t>(N0 + K + k)] = cov[s];
      }
    }
  } else {
    const double cov[2][2] = {{0.7, 1.5}, {-1.3, -0.4}};
    tw.b.n_global = N0 + K;
    tw.Nb = N0 + 3 * K;
    if (r.step == 2) {
      r.start_slots.assign(static_cast<std::size_t>(K), -1);
    } else {
      r.start_slot = -1;
    }
    r.n_start_covariates = 2;
    r.start_covariates = {cov[0][0], cov[0][1], cov[1][0], cov[1][1]};
    for (int k = 0; k < K; ++k) {
      r.start_terms.push_back({k, 0, N0 + k});
      r.start_terms.push_back({k, 1, N0 + K + k});
    }

    tw.J.assign(static_cast<std::size_t>(tw.Na) * static_cast<std::size_t>(tw.Nb), 0.0);
    for (int i = 0; i < N0; ++i)
      tw.J[static_cast<std::size_t>(i) * static_cast<std::size_t>(tw.Nb) + static_cast<std::size_t>(i)] = 1.0;
    for (int s = 0; s < 2; ++s) {
      for (int k = 0; k < K; ++k) {
        const std::size_t row = static_cast<std::size_t>(N0 + s * K + k);
        tw.J[row * static_cast<std::size_t>(tw.Nb) + static_cast<std::size_t>(N0 + k)] = cov[s][0];
        tw.J[row * static_cast<std::size_t>(tw.Nb) + static_cast<std::size_t>(N0 + K + s * K + k)] = cov[s][1];
      }
    }
  }
  return tw;
}

namespace detail {

inline std::vector<double> mat_vec(const std::vector<double>& J, int Na, int Nb, const std::vector<double>& v) {
  std::vector<double> out(static_cast<std::size_t>(Na), 0.0);
  for (int i = 0; i < Na; ++i) {
    double s = 0.0;
    for (int j = 0; j < Nb; ++j)
      s += J[static_cast<std::size_t>(i) * static_cast<std::size_t>(Nb) + static_cast<std::size_t>(j)] *
           v[static_cast<std::size_t>(j)];
    out[static_cast<std::size_t>(i)] = s;
  }
  return out;
}

inline std::vector<double> mat_t_vec(const std::vector<double>& J, int Na, int Nb, const double* v) {
  std::vector<double> out(static_cast<std::size_t>(Nb), 0.0);
  for (int j = 0; j < Nb; ++j) {
    double s = 0.0;
    for (int i = 0; i < Na; ++i)
      s += J[static_cast<std::size_t>(i) * static_cast<std::size_t>(Nb) + static_cast<std::size_t>(j)] * v[i];
    out[static_cast<std::size_t>(j)] = s;
  }
  return out;
}

inline std::vector<double> jt_m_j(const std::vector<double>& J, int Na, int Nb, const std::vector<double>& Ma) {
  std::vector<double> tmp(static_cast<std::size_t>(Na) * static_cast<std::size_t>(Nb), 0.0);
  for (int i = 0; i < Na; ++i) {
    for (int c = 0; c < Nb; ++c) {
      double s = 0.0;
      for (int p = 0; p < Na; ++p)
        s += Ma[static_cast<std::size_t>(i) * static_cast<std::size_t>(Na) + static_cast<std::size_t>(p)] *
             J[static_cast<std::size_t>(p) * static_cast<std::size_t>(Nb) + static_cast<std::size_t>(c)];
      tmp[static_cast<std::size_t>(i) * static_cast<std::size_t>(Nb) + static_cast<std::size_t>(c)] = s;
    }
  }
  std::vector<double> Mb(static_cast<std::size_t>(Nb) * static_cast<std::size_t>(Nb), 0.0);
  for (int r = 0; r < Nb; ++r) {
    for (int c = 0; c < Nb; ++c) {
      double s = 0.0;
      for (int i = 0; i < Na; ++i)
        s += J[static_cast<std::size_t>(i) * static_cast<std::size_t>(Nb) + static_cast<std::size_t>(r)] *
             tmp[static_cast<std::size_t>(i) * static_cast<std::size_t>(Nb) + static_cast<std::size_t>(c)];
      Mb[static_cast<std::size_t>(r) * static_cast<std::size_t>(Nb) + static_cast<std::size_t>(c)] = s;
    }
  }
  return Mb;
}

inline std::vector<double> j_m_jt(const std::vector<double>& J, int Na, int Nb, const std::vector<double>& Mb) {
  std::vector<double> tmp(static_cast<std::size_t>(Na) * static_cast<std::size_t>(Nb), 0.0);
  for (int i = 0; i < Na; ++i) {
    for (int c = 0; c < Nb; ++c) {
      double s = 0.0;
      for (int j = 0; j < Nb; ++j)
        s += J[static_cast<std::size_t>(i) * static_cast<std::size_t>(Nb) + static_cast<std::size_t>(j)] *
             Mb[static_cast<std::size_t>(j) * static_cast<std::size_t>(Nb) + static_cast<std::size_t>(c)];
      tmp[static_cast<std::size_t>(i) * static_cast<std::size_t>(Nb) + static_cast<std::size_t>(c)] = s;
    }
  }
  std::vector<double> Ma(static_cast<std::size_t>(Na) * static_cast<std::size_t>(Na), 0.0);
  for (int i = 0; i < Na; ++i) {
    for (int p = 0; p < Na; ++p) {
      double s = 0.0;
      for (int c = 0; c < Nb; ++c)
        s += tmp[static_cast<std::size_t>(i) * static_cast<std::size_t>(Nb) + static_cast<std::size_t>(c)] *
             J[static_cast<std::size_t>(p) * static_cast<std::size_t>(Nb) + static_cast<std::size_t>(c)];
      Ma[static_cast<std::size_t>(i) * static_cast<std::size_t>(Na) + static_cast<std::size_t>(p)] = s;
    }
  }
  return Ma;
}

inline std::vector<double> dense_symmetric(const le::row_model& m, const double* packed) {
  const int N = m.n_coordinates();
  std::vector<double> M(static_cast<std::size_t>(N) * static_cast<std::size_t>(N), 0.0);
  for (std::size_t q = 0; q < m.information_row.size(); ++q) {
    const int r = m.information_row[q], c = m.information_column[q];
    M[static_cast<std::size_t>(r) * static_cast<std::size_t>(N) + static_cast<std::size_t>(c)] += packed[q];
    if (r != c)
      M[static_cast<std::size_t>(c) * static_cast<std::size_t>(N) + static_cast<std::size_t>(r)] += packed[q];
  }
  return M;
}

inline std::vector<double> dense_unit_scores(const le::unit_score_rows& r) {
  std::vector<double> out(static_cast<std::size_t>(r.n_rows) * static_cast<std::size_t>(r.n_coordinates), 0.0);
  for (int row = 0; row < r.n_rows; ++row) {
    const std::size_t base = static_cast<std::size_t>(row) * static_cast<std::size_t>(r.n_coordinates);
    for (std::size_t k = r.row_begin[static_cast<std::size_t>(row)];
         k < r.row_begin[static_cast<std::size_t>(row + 1)]; ++k)
      out[base + static_cast<std::size_t>(r.coordinate[k])] = r.value[k];
  }
  return out;
}

template <class List>
void check_start_twin_pair(const std::string& label, le::row_model_spec a, start_twin tw, int P, double start_bound) {
  const int Na = tw.Na;
  const int Nb = tw.Nb;
  std::vector<double> x_b(static_cast<std::size_t>(Nb));
  for (int j = 0; j < Nb; ++j) x_b[static_cast<std::size_t>(j)] = 0.1 + 0.05 * std::sin(1.0 + 1.7 * j);
  const std::vector<double> x_a = mat_vec(tw.J, Na, Nb, x_b);

  std::vector<double> w1, w2, v1_b, v2_b;
  outer4_test::make_w_vectors(Nb, w1, w2);
  outer4_test::make_v_vectors(Nb, v1_b, v2_b);
  const std::vector<double> W_b = outer4_test::dense_outer_w(w1, w2);
  const std::vector<double> W_a = j_m_jt(tw.J, Na, Nb, W_b);
  const std::vector<std::vector<double>> dirs_b = {v1_b, v2_b};
  const std::vector<std::vector<double>> dirs_a = {mat_vec(tw.J, Na, Nb, v1_b), mat_vec(tw.J, Na, Nb, v2_b)};

  for (const bool force_union : {false, true}) {
    a.reduction.recursion.force_union = force_union;
    tw.b.reduction.recursion.force_union = force_union;
    const le::row_model ma = le::build_row_model(a, P, 16);
    const le::row_model mb = le::build_row_model(tw.b, P, 16);
    REQUIRE(ma.n_coordinates() == Na);
    REQUIRE(mb.n_coordinates() == Nb);
    REQUIRE(ma.rec.crossed == force_union);
    REQUIRE(mb.rec.crossed == force_union);

    const auto Fa = outer4_test::run_list<List>(ma, x_a, le::row_quantity::value);
    const auto Fb = outer4_test::run_list<List>(mb, x_b, le::row_quantity::value);
    const double err_F = relative_to_one(Fb.value, Fa.value);

    const auto ga = outer4_test::run_list<List>(ma, x_a, le::row_quantity::gradient);
    const auto gb = outer4_test::run_list<List>(mb, x_b, le::row_quantity::gradient);
    const std::vector<double> ref_g = mat_t_vec(tw.J, Na, Nb, ga.gradient.data());
    double err_g = 0.0;
    for (int j = 0; j < Nb; ++j)
      err_g = std::max(err_g, relative_to_one(gb.gradient[static_cast<std::size_t>(j)],
                                              ref_g[static_cast<std::size_t>(j)]));

    const auto oa_obs = outer4_test::run_list<List>(ma, x_a, le::row_quantity::observed_information);
    const auto ob_obs = outer4_test::run_list<List>(mb, x_b, le::row_quantity::observed_information);
    const std::vector<double> Hb = dense_information(mb, ob_obs);
    const std::vector<double> ref_H = jt_m_j(tw.J, Na, Nb, dense_information(ma, oa_obs));
    double err_Hobs = 0.0;
    for (std::size_t k = 0; k < Hb.size(); ++k) err_Hobs = std::max(err_Hobs, relative_to_one(Hb[k], ref_H[k]));

    const auto oa_exp = outer4_test::run_list<List>(ma, x_a, le::row_quantity::expected_information);
    const auto ob_exp = outer4_test::run_list<List>(mb, x_b, le::row_quantity::expected_information);
    const std::vector<double> Eb = dense_information(mb, ob_exp);
    const std::vector<double> ref_E = jt_m_j(tw.J, Na, Nb, dense_information(ma, oa_exp));
    double err_Hexp = 0.0;
    for (std::size_t k = 0; k < Eb.size(); ++k) err_Hexp = std::max(err_Hexp, relative_to_one(Eb[k], ref_E[k]));

    double err_tau = 0.0, err_T = 0.0, err_TT = 0.0, err_q = 0.0;
    if (!ma.rec.has_term_values) {  // a coefficient read from a value has no outer pass
      const std::vector<double> out_a = outer4_test::run_outer_order4<List>(ma, x_a, W_a, dirs_a);
      const std::vector<double> out_b = outer4_test::run_outer_order4<List>(mb, x_b, W_b, dirs_b);
      const le::outer_pass_layout la{Na, 2, ma.view.information_size};
      const le::outer_pass_layout lb{Nb, 2, mb.view.information_size};
      REQUIRE(static_cast<int>(out_a.size()) == la.size(4));
      REQUIRE(static_cast<int>(out_b.size()) == lb.size(4));

      const std::vector<double> ref_tau = mat_t_vec(tw.J, Na, Nb, out_a.data() + la.tau());
      for (int j = 0; j < Nb; ++j)
        err_tau = std::max(err_tau, relative_to_one(out_b[static_cast<std::size_t>(lb.tau() + j)],
                                                    ref_tau[static_cast<std::size_t>(j)]));

      for (int d = 0; d < 2; ++d) {
        const std::vector<double> Ta = dense_symmetric(ma, out_a.data() + la.third_direction(d));
        const std::vector<double> Tb = dense_symmetric(mb, out_b.data() + lb.third_direction(d));
        const std::vector<double> ref_T = jt_m_j(tw.J, Na, Nb, Ta);
        for (std::size_t k = 0; k < Tb.size(); ++k) err_T = std::max(err_T, relative_to_one(Tb[k], ref_T[k]));
      }

      for (int ab = 0; ab < 3; ++ab) {
        const std::vector<double> ref_tp = mat_t_vec(tw.J, Na, Nb, out_a.data() + la.third_pair(ab));
        for (int j = 0; j < Nb; ++j)
          err_TT = std::max(err_TT, relative_to_one(out_b[static_cast<std::size_t>(lb.third_pair(ab) + j)],
                                                    ref_tp[static_cast<std::size_t>(j)]));
        err_q = std::max(err_q, relative_to_one(out_b[static_cast<std::size_t>(lb.fourth_pair(ab))],
                                                out_a[static_cast<std::size_t>(la.fourth_pair(ab))]));
      }
    }

    const le::unit_score_rows sa = le::row_model_unit_scores<List>(ma, x_a);
    const le::unit_score_rows sb = le::row_model_unit_scores<List>(mb, x_b);
    REQUIRE(sa.n_rows == sb.n_rows);
    REQUIRE(sa.n_coordinates == Na);
    REQUIRE(sb.n_coordinates == Nb);
    const std::vector<double> Sa = dense_unit_scores(sa);
    const std::vector<double> Sb = dense_unit_scores(sb);
    double err_scores = 0.0;
    for (int row = 0; row < sa.n_rows; ++row) {
      const std::vector<double> ref_row =
          mat_t_vec(tw.J, Na, Nb, Sa.data() + static_cast<std::size_t>(row) * static_cast<std::size_t>(Na));
      const std::size_t base_b = static_cast<std::size_t>(row) * static_cast<std::size_t>(Nb);
      for (int j = 0; j < Nb; ++j)
        err_scores = std::max(err_scores,
                              relative_to_one(Sb[base_b + static_cast<std::size_t>(j)],
                                              ref_row[static_cast<std::size_t>(j)]));
    }

    const std::string route = force_union ? "crossed" : "nested";
    MESSAGE(label, " ", route, ": F ", err_F, ", g ", err_g, ", Hobs ", err_Hobs, ", Hexp ", err_Hexp, ", tau ",
            err_tau, ", T ", err_T, ", TT ", err_TT, ", q ", err_q, ", scores ", err_scores);
    INFO(label, " ", route);
    CHECK(err_F <= start_bound);
    CHECK(err_g <= start_bound);
    CHECK(err_Hobs <= start_bound);
    CHECK(err_Hexp <= start_bound);
    CHECK(err_tau <= start_bound);
    CHECK(err_T <= start_bound);
    CHECK(err_TT <= start_bound);
    CHECK(err_q <= start_bound);
    CHECK(err_scores <= start_bound);
  }
}

}  // namespace detail

template <class List>
void check_start_twin(const std::string& label, le::row_model_spec a, int variant, int P, double start_bound) {
  detail::check_start_twin_pair<List>(label, a, with_start_terms(a, variant), P, start_bound);
}

}  // namespace start_terms_test
