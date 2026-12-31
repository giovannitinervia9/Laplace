// Structural identities ("twins") of normal_score_penalty with student_score_coupling:
//   - Student t margins with the same nu give the multivariate Student t (both P + C by hand and score_density);
//   - large nu gives the Gaussian coupling;
//   - permuted coordinates under compound symmetry agree after mapping tuples and hyperparameter indices;
//   - scale (mvstudent_t1) and inverse-scale (mvstudent_t2) parametrizations agree at the identity.
#include <doctest/doctest.h>

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/multivariate_core.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/distrib/mvstudent_t2.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/engine/penalty_term.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/compound_symmetry.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>
#include <laplace/penalty/student_score_coupling.hpp>

#include "../../src/model/block_laws/effect_density_penalty.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace student_score_twins_test {

namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lpen = laplace::penalty;
namespace lpd = laplace::pdmat;

using student_e = ld::mvstudent_t1_distrib<lpd::ar1_pdmat>;
using coupling = lpen::student_score_coupling<student_e>;
template <class P>
using score_density = laplace::model::detail_block::effect_density_penalty<P>;

namespace detail {
// normal_score_penalty does not expose max_dim directly (only its margins member does),
// whereas effect_density_penalty allocates a buffer of size P::max_dim.
template <class P>
struct with_max_dim : P {
  static constexpr int max_dim = decltype(P::margins)::max_dim;
  explicit with_max_dim(const P& p) : P(p) {}
};
}  // namespace detail

// The largest errors measured on gcc are in the comments.
constexpr double bound_student = 1e-12;  // 1.9e-13, fourth order in b far from the centre at nu = 40
constexpr double bound_limit = 2e-7;     // 4.2e-8: the difference of the two couplings is of order 1 / nu
constexpr double bound_nu_d1 = 2e-15;    // 3.8e-16: the derivative in nu is of order 1 / nu^2
constexpr double bound_perm = 2e-15;     // 2.5e-16
constexpr double bound_param = 2e-15;    // 0

template <int J>
void mv_student_dy(const student_e& mv, const student_e::state_type& st, const double* y, const double* zeros,
                   const double* sigma, double* out, double* w) {
  const int sz = ld::sym_tensor_size(3, J);
  if (!mv.template logpdf_dy_dk<J, 0>(st, y, zeros, nullptr, out, w)) {
    std::fill(out, out + sz, 0.0);
    return;
  }
  int t[J] = {};
  int q = 0;
  do {
    double denom = 1.0;
    for (int r = 0; r < J; ++r) denom *= sigma[t[r]];
    out[q] = -out[q] / denom;
    ++q;
  } while (ld::detail_mv::next_block_tuple(3, J, t));
}

TEST_CASE("student score penalty: Student t margins with the same nu give the multivariate Student t") {
  using pen_t =
      lpen::normal_score_penalty<coupling, ld::student_t1_distrib, ld::student_t1_distrib, ld::student_t1_distrib>;
  const student_e mv(lpd::ar1_pdmat(3));
  const pen_t pen(coupling(mv), ld::student_t1_distrib{}, ld::student_t1_distrib{}, ld::student_t1_distrib{});
  le::penalty_evaluator_of<pen_t> ep(pen);
  le::penalty_evaluator_of<score_density<detail::with_max_dim<pen_t>>> es{
      score_density<detail::with_max_dim<pen_t>>(detail::with_max_dim<pen_t>(pen))};

  const double mu[3] = {0.3, -0.5, 0.2};
  const double sigma[3] = {1.2, 0.7, 1.5};
  const double eta = 0.4;
  const double zeros[3] = {0.0, 0.0, 0.0};
  const double sum_log_sigma = std::log(sigma[0]) + std::log(sigma[1]) + std::log(sigma[2]);

  const double y_pts[2][3] = {{0.4, -0.7, 0.3}, {6.0, -5.0, 4.0}};
  const std::string pt_names[2] = {"centre", "far"};
  const double nus[3] = {1.5, 4.0, 40.0};
  const int nu_indices[4] = {2, 5, 8, 10};
  const int eta_index = 9;

  std::vector<double> w_mv(static_cast<std::size_t>(mv.state_size() + mv.scratch_size()), 0.0);
  double* scratch_mv = w_mv.data() + mv.state_size();

  for (const double nu : nus) {
    const double th_pen[11] = {mu[0], sigma[0], nu, mu[1], sigma[1], nu, mu[2], sigma[2], nu, eta, nu};
    const double th_mv[2] = {eta, nu};
    ep.set_theta(th_pen);
    es.set_theta(th_pen);
    const auto st_mv = mv.theta_state(th_mv, w_mv.data());

    for (int p = 0; p < 2; ++p) {
      const double* y = y_pts[p];
      const double b[3] = {mu[0] + sigma[0] * y[0], mu[1] + sigma[1] * y[1], mu[2] + sigma[2] * y[2]};

      const double ref_v = -mv.logpdf(st_mv, y, zeros) + sum_log_sigma;
      const double got_hand_v = ep.value(b) + ep.criterion_term(b);
      const double got_sd_v = es.value(b);
      const double scale_v = std::max(1.0, std::abs(ref_v));
      const double err_hand_v = std::abs(got_hand_v - ref_v) / scale_v;
      const double err_sd_v = std::abs(got_sd_v - ref_v) / scale_v;
      MESSAGE(std::string("mvstudent twin nu="), nu, " ", pt_names[p], " value: hand=", err_hand_v,
              " score_density=", err_sd_v);
      CHECK(err_hand_v <= bound_student);
      CHECK(err_sd_v <= bound_student);

      auto check_b_order = [&](int J, const std::vector<double>& ref_d) {
        const int sz = ep.tensor_size(J);
        std::vector<double> dp(static_cast<std::size_t>(sz), 0.0);
        std::vector<double> ds(static_cast<std::size_t>(sz), 0.0);
        double dc[3] = {};
        if (!ep.derivative(J, 0, nullptr, b, dp.data())) std::fill(dp.begin(), dp.end(), 0.0);
        if (ep.criterion_term_derivative(J, 0, nullptr, b, dc)) {
          int t[4] = {};
          int q = 0;
          do {
            if (t[0] == t[J - 1]) dp[static_cast<std::size_t>(q)] += dc[t[0]];
            ++q;
          } while (ld::detail_mv::next_block_tuple(3, J, t));
        }
        if (!es.derivative(J, 0, nullptr, b, ds.data())) std::fill(ds.begin(), ds.end(), 0.0);

        double max_ref = 0.0, max_hand = 0.0, max_sd = 0.0;
        for (int q = 0; q < sz; ++q) {
          const double r = ref_d[static_cast<std::size_t>(q)];
          max_ref = std::max(max_ref, std::abs(r));
          max_hand = std::max(max_hand, std::abs(dp[static_cast<std::size_t>(q)] - r));
          max_sd = std::max(max_sd, std::abs(ds[static_cast<std::size_t>(q)] - r));
        }
        const double denom = std::max(1.0, max_ref);
        const double eh = max_hand / denom;
        const double ed = max_sd / denom;
        MESSAGE(std::string("mvstudent twin nu="), nu, " ", pt_names[p], " d", J, ": hand=", eh,
                " score_density=", ed);
        CHECK(eh <= bound_student);
        CHECK(ed <= bound_student);
      };

      std::vector<double> ref1(static_cast<std::size_t>(ld::sym_tensor_size(3, 1)), 0.0);
      mv_student_dy<1>(mv, st_mv, y, zeros, sigma, ref1.data(), scratch_mv);
      check_b_order(1, ref1);

      std::vector<double> ref2(static_cast<std::size_t>(ld::sym_tensor_size(3, 2)), 0.0);
      mv_student_dy<2>(mv, st_mv, y, zeros, sigma, ref2.data(), scratch_mv);
      check_b_order(2, ref2);

      std::vector<double> ref3(static_cast<std::size_t>(ld::sym_tensor_size(3, 3)), 0.0);
      mv_student_dy<3>(mv, st_mv, y, zeros, sigma, ref3.data(), scratch_mv);
      check_b_order(3, ref3);

      std::vector<double> ref4(static_cast<std::size_t>(ld::sym_tensor_size(3, 4)), 0.0);
      mv_student_dy<4>(mv, st_mv, y, zeros, sigma, ref4.data(), scratch_mv);
      check_b_order(4, ref4);

      const int mv_nu_idx[1] = {1};
      double mv_dnu = 0.0;
      if (!mv.logpdf_dk<1>(st_mv, y, zeros, mv_nu_idx, &mv_dnu, scratch_mv)) mv_dnu = 0.0;
      const double ref_dnu = -mv_dnu;
      double hand_dnu = 0.0, sd_dnu = 0.0;
      for (const int idx : nu_indices) {
        double vp = 0.0, vc = 0.0, vs = 0.0;
        if (ep.derivative(0, 1, &idx, b, &vp)) hand_dnu += vp;
        if (ep.criterion_term_derivative(0, 1, &idx, b, &vc)) hand_dnu += vc;
        if (es.derivative(0, 1, &idx, b, &vs)) sd_dnu += vs;
      }
      const double scale_nu = std::max(1.0, std::abs(ref_dnu));
      const double err_hand_nu = std::abs(hand_dnu - ref_dnu) / scale_nu;
      const double err_sd_nu = std::abs(sd_dnu - ref_dnu) / scale_nu;
      MESSAGE(std::string("mvstudent twin nu="), nu, " ", pt_names[p], " d/dnu: hand=", err_hand_nu,
              " score_density=", err_sd_nu);
      CHECK(err_hand_nu <= bound_student);
      CHECK(err_sd_nu <= bound_student);

      const int mv_eta_idx[1] = {0};
      double mv_deta = 0.0;
      if (!mv.logpdf_dk<1>(st_mv, y, zeros, mv_eta_idx, &mv_deta, scratch_mv)) mv_deta = 0.0;
      const double ref_deta = -mv_deta;
      double hand_deta = 0.0, c_deta = 0.0, sd_deta = 0.0;
      if (!ep.derivative(0, 1, &eta_index, b, &hand_deta)) hand_deta = 0.0;
      if (ep.criterion_term_derivative(0, 1, &eta_index, b, &c_deta)) hand_deta += c_deta;
      if (!es.derivative(0, 1, &eta_index, b, &sd_deta)) sd_deta = 0.0;
      const double scale_eta = std::max(1.0, std::abs(ref_deta));
      const double err_hand_eta = std::abs(hand_deta - ref_deta) / scale_eta;
      const double err_sd_eta = std::abs(sd_deta - ref_deta) / scale_eta;
      MESSAGE(std::string("mvstudent twin nu="), nu, " ", pt_names[p], " d/deta: hand=", err_hand_eta,
              " score_density=", err_sd_eta);
      CHECK(err_hand_eta <= bound_student);
      CHECK(err_sd_eta <= bound_student);
    }
  }
}

TEST_CASE("student score penalty: a large nu gives the Gaussian coupling") {
  using pen_s =
      lpen::normal_score_penalty<coupling, ld::gamma1_distrib, ld::student_t1_distrib, ld::gaussian1_distrib>;
  using pen_g = lpen::normal_score_penalty<ld::mvgaussian1_distrib<lpd::ar1_pdmat>, ld::gamma1_distrib,
                                           ld::student_t1_distrib, ld::gaussian1_distrib>;

  const pen_s ps(coupling(student_e(lpd::ar1_pdmat(3))), ld::gamma1_distrib{}, ld::student_t1_distrib{},
                 ld::gaussian1_distrib{});
  const pen_g pg(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(3)), ld::gamma1_distrib{},
                 ld::student_t1_distrib{}, ld::gaussian1_distrib{});
  le::penalty_evaluator_of<pen_s> es(ps);
  le::penalty_evaluator_of<pen_g> eg(pg);

  const double th_s[9] = {2.0, 0.5, 0.3, 1.7, 5.0, -0.2, 0.8, 0.4, 1e8};
  const double th_g[8] = {2.0, 0.5, 0.3, 1.7, 5.0, -0.2, 0.8, 0.4};
  const double b[3] = {1.8, 0.6, -0.4};
  es.set_theta(th_s);
  eg.set_theta(th_g);

  const double vs = es.value(b);
  const double vg = eg.value(b);
  const double err_v = std::abs(vs - vg) / std::max(1.0, std::abs(vg));
  MESSAGE(std::string("large nu limit value rel diff: "), err_v);
  CHECK(err_v <= bound_limit);

  for (int J = 0; J <= 4; ++J) {
    for (int K = 0; K <= 2; ++K) {
      if (J + K == 0 || J + K > 4) continue;
      const int sz = es.tensor_size(J);
      double max_err = 0.0, max_ref = 0.0;
      auto compare = [&](const int* idx) {
        std::vector<double> os(static_cast<std::size_t>(sz), 0.0);
        std::vector<double> og(static_cast<std::size_t>(sz), 0.0);
        if (!es.derivative(J, K, idx, b, os.data())) std::fill(os.begin(), os.end(), 0.0);
        if (!eg.derivative(J, K, idx, b, og.data())) std::fill(og.begin(), og.end(), 0.0);
        for (int q = 0; q < sz; ++q) {
          max_err = std::max(max_err, std::abs(os[static_cast<std::size_t>(q)] - og[static_cast<std::size_t>(q)]));
          max_ref = std::max(max_ref, std::abs(og[static_cast<std::size_t>(q)]));
        }
      };
      int idx[2] = {0, 0};
      if (K == 0) {
        compare(idx);
      } else if (K == 1) {
        for (idx[0] = 0; idx[0] < 8; ++idx[0]) compare(idx);
      } else {
        for (idx[0] = 0; idx[0] < 8; ++idx[0]) {
          for (idx[1] = idx[0]; idx[1] < 8; ++idx[1]) compare(idx);
        }
      }
      const double rel = max_err / std::max(1.0, max_ref);
      MESSAGE(std::string("large nu limit ("), J, ", ", K, "): ", rel);
      CHECK(rel <= bound_limit);
    }
  }

  const int nu_idx = 8;
  for (int J = 0; J <= 3; ++J) {
    const int sz = es.tensor_size(J);
    std::vector<double> dnu(static_cast<std::size_t>(sz), 0.0);
    if (!es.derivative(J, 1, &nu_idx, b, dnu.data())) std::fill(dnu.begin(), dnu.end(), 0.0);
    double worst = 0.0;
    for (int q = 0; q < sz; ++q) worst = std::max(worst, std::abs(dnu[static_cast<std::size_t>(q)]));
    MESSAGE(std::string("large nu d/dnu ("), J, ", 1) max abs: ", worst);
    CHECK(worst < bound_nu_d1);
  }
}

TEST_CASE("student score penalty: permuted coordinates") {
  using cs_student = ld::mvstudent_t1_distrib<lpd::compound_symmetry_pdmat>;
  using cs_coupling = lpen::student_score_coupling<cs_student>;
  using pen_a =
      lpen::normal_score_penalty<cs_coupling, ld::gamma1_distrib, ld::student_t1_distrib, ld::gaussian1_distrib>;
  using pen_b =
      lpen::normal_score_penalty<cs_coupling, ld::gaussian1_distrib, ld::gamma1_distrib, ld::student_t1_distrib>;

  const pen_a pa(cs_coupling(cs_student(lpd::compound_symmetry_pdmat(3))), ld::gamma1_distrib{},
                 ld::student_t1_distrib{}, ld::gaussian1_distrib{});
  const pen_b pb(cs_coupling(cs_student(lpd::compound_symmetry_pdmat(3))), ld::gaussian1_distrib{},
                 ld::gamma1_distrib{}, ld::student_t1_distrib{});
  le::penalty_evaluator_of<pen_a> ea(pa);
  le::penalty_evaluator_of<pen_b> eb(pb);

  const double th_a[9] = {2.0, 0.5, 0.3, 1.7, 5.0, -0.2, 0.8, 0.4, 4.5};
  const double th_b[9] = {-0.2, 0.8, 2.0, 0.5, 0.3, 1.7, 5.0, 0.4, 4.5};
  const double b_a[3] = {1.8, 0.6, -0.4};
  const double b_b[3] = {-0.4, 1.8, 0.6};
  const int coord_a_to_b[3] = {1, 2, 0};
  const int theta_a_to_b[9] = {2, 3, 4, 5, 6, 0, 1, 7, 8};

  ea.set_theta(th_a);
  eb.set_theta(th_b);

  const double va = ea.value(b_a);
  const double vb = eb.value(b_b);
  const double err_v = std::abs(va - vb) / std::max(1.0, std::abs(va));
  MESSAGE(std::string("permuted coordinates value rel diff: "), err_v);
  CHECK(err_v <= bound_perm);

  for (int J = 0; J <= 4; ++J) {
    for (int K = 0; K <= 2; ++K) {
      if (J + K == 0 || J + K > 4) continue;
      const int sz = ea.tensor_size(J);
      double max_err = 0.0, max_ref = 0.0;

      auto compare = [&](const int* idx_a) {
        int idx_b[2] = {0, 0};
        for (int r = 0; r < K; ++r) idx_b[r] = theta_a_to_b[idx_a[r]];
        if (K == 2 && idx_b[0] > idx_b[1]) std::swap(idx_b[0], idx_b[1]);

        std::vector<double> oa(static_cast<std::size_t>(sz), 0.0);
        std::vector<double> ob(static_cast<std::size_t>(sz), 0.0);
        if (!ea.derivative(J, K, idx_a, b_a, oa.data())) std::fill(oa.begin(), oa.end(), 0.0);
        if (!eb.derivative(J, K, idx_b, b_b, ob.data())) std::fill(ob.begin(), ob.end(), 0.0);

        if (J == 0) {
          max_err = std::max(max_err, std::abs(oa[0] - ob[0]));
          max_ref = std::max(max_ref, std::abs(oa[0]));
        } else {
          int ta[4] = {};
          int q = 0;
          do {
            int tb[4] = {};
            for (int r = 0; r < J; ++r) tb[r] = coord_a_to_b[ta[r]];
            std::sort(tb, tb + J);
            const int qb = ld::detail_mv::block_position(3, J, tb);
            const double val_a = oa[static_cast<std::size_t>(q)];
            const double val_b = ob[static_cast<std::size_t>(qb)];
            max_err = std::max(max_err, std::abs(val_a - val_b));
            max_ref = std::max(max_ref, std::abs(val_a));
            ++q;
          } while (ld::detail_mv::next_block_tuple(3, J, ta));
        }
      };

      int idx[2] = {0, 0};
      if (K == 0) {
        compare(idx);
      } else if (K == 1) {
        for (idx[0] = 0; idx[0] < 9; ++idx[0]) compare(idx);
      } else {
        for (idx[0] = 0; idx[0] < 9; ++idx[0]) {
          for (idx[1] = idx[0]; idx[1] < 9; ++idx[1]) compare(idx);
        }
      }
      const double rel = max_err / std::max(1.0, max_ref);
      MESSAGE(std::string("permuted coordinates ("), J, ", ", K, "): ", rel);
      CHECK(rel <= bound_perm);
    }
  }
}

TEST_CASE("student score penalty: the two parametrizations") {
  using student_e2 = ld::mvstudent_t2_distrib<lpd::ar1_pdmat>;
  using coupling2 = lpen::student_score_coupling<student_e2>;
  using pen1 = lpen::normal_score_penalty<coupling, ld::gamma1_distrib, ld::gaussian1_distrib>;
  using pen2 = lpen::normal_score_penalty<coupling2, ld::gamma1_distrib, ld::gaussian1_distrib>;

  const pen1 p1(coupling(student_e(lpd::ar1_pdmat(2))), ld::gamma1_distrib{}, ld::gaussian1_distrib{});
  const pen2 p2(coupling2(student_e2(lpd::ar1_pdmat(2))), ld::gamma1_distrib{}, ld::gaussian1_distrib{});
  le::penalty_evaluator_of<pen1> e1(p1);
  le::penalty_evaluator_of<pen2> e2(p2);

  // eta = 0 gives the 2x2 identity in both scale and inverse-scale parametrizations.
  const double th[6] = {1.8, 0.5, -0.2, 0.9, 0.0, 3.5};
  const double b[2] = {1.4, -0.7};
  const int eta_idx = 4;
  e1.set_theta(th);
  e2.set_theta(th);

  const double v1 = e1.value(b);
  const double v2 = e2.value(b);
  const double err_v = std::abs(v1 - v2) / std::max(1.0, std::abs(v1));
  MESSAGE(std::string("two parametrizations value rel diff: "), err_v);
  CHECK(err_v <= bound_param);

  for (int J = 0; J <= 4; ++J) {
    for (int K = 0; K <= 2; ++K) {
      if (J + K == 0 || J + K > 4) continue;
      const int sz = e1.tensor_size(J);
      double max_err = 0.0, max_ref = 0.0;

      auto compare = [&](const int* idx, double sign) {
        std::vector<double> o1(static_cast<std::size_t>(sz), 0.0);
        std::vector<double> o2(static_cast<std::size_t>(sz), 0.0);
        if (!e1.derivative(J, K, idx, b, o1.data())) std::fill(o1.begin(), o1.end(), 0.0);
        if (!e2.derivative(J, K, idx, b, o2.data())) std::fill(o2.begin(), o2.end(), 0.0);
        for (int q = 0; q < sz; ++q) {
          max_err =
              std::max(max_err, std::abs(o1[static_cast<std::size_t>(q)] - sign * o2[static_cast<std::size_t>(q)]));
          max_ref = std::max(max_ref, std::abs(o1[static_cast<std::size_t>(q)]));
        }
      };

      int idx[2] = {0, 0};
      if (K == 0) {
        compare(idx, 1.0);
      } else if (K == 1) {
        for (idx[0] = 0; idx[0] < 6; ++idx[0]) {
          // At eta = 0, d/deta(M^-1) = -d/deta(M).
          compare(idx, idx[0] == eta_idx ? -1.0 : 1.0);
        }
      } else {
        for (idx[0] = 0; idx[0] < 6; ++idx[0]) {
          for (idx[1] = idx[0]; idx[1] < 6; ++idx[1]) {
            if (idx[0] == eta_idx && idx[1] == eta_idx) continue;
            compare(idx, (idx[0] == eta_idx || idx[1] == eta_idx) ? -1.0 : 1.0);
          }
        }
      }
      const double rel = max_err / std::max(1.0, max_ref);
      MESSAGE(std::string("two parametrizations ("), J, ", ", K, "): ", rel);
      CHECK(rel <= bound_param);
    }
  }
}

}  // namespace student_score_twins_test
