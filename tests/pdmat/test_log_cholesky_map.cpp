// Tests for laplace::pdmat::log_cholesky_map (include/laplace/pdmat/log_cholesky_map.hpp).
#include <doctest/doctest.h>

#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/log_cholesky_map.hpp>
#include <laplace/pdmat/matrix_log_corr.hpp>
#include <laplace/pdmat/unit_diagonal_inverse.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

namespace log_cholesky_map_test {

namespace lp = laplace::pdmat;

// Wrapper forwarding unstructured_corr_pdmat with closed_factor = false to exercise the generic route.
struct unstructured_corr_no_factor : lp::pdmat_orders<unstructured_corr_no_factor> {
  lp::unstructured_corr_pdmat base{};
  int dim = 1;

  static constexpr bool unit_diagonal = lp::unstructured_corr_pdmat::unit_diagonal;
  static constexpr bool closed_inverse = lp::unstructured_corr_pdmat::closed_inverse;
  static constexpr bool closed_factor = false;
  static constexpr bool has_density = lp::unstructured_corr_pdmat::has_density;

  unstructured_corr_no_factor() = default;
  LAPLACE_HD explicit unstructured_corr_no_factor(int p) : base(p), dim(p) {}

  LAPLACE_HD int n_params() const { return base.n_params(); }
  LAPLACE_HD int scratch_size() const { return base.scratch_size(); }
  void params_from_matrix(const double* m_hat, double* theta) const { base.params_from_matrix(m_hat, theta); }
  LAPLACE_HD void matrix(const double* t, double* m, double* w) const { base.matrix(t, m, w); }
  LAPLACE_HD double log_det(const double* t, double* w) const { return base.log_det(t, w); }
  LAPLACE_HD void inverse(const double* t, double* m, double* w) const { base.inverse(t, m, w); }
  template <int K>
  LAPLACE_HD bool matrix_dk(const double* t, const int (&idx)[K], double* m, double* w) const {
    return base.template matrix_dk<K>(t, idx, m, w);
  }
  template <int K>
  LAPLACE_HD double log_det_dk(const double* t, const int (&idx)[K], double* w) const {
    return base.template log_det_dk<K>(t, idx, w);
  }
  template <int K>
  LAPLACE_HD bool inverse_dk(const double* t, const int (&idx)[K], double* m, double* w) const {
    return base.template inverse_dk<K>(t, idx, m, w);
  }
};

static_assert(lp::pdmat_structure<unstructured_corr_no_factor>);

template <class S>
void eval_map_batch(const S& s, int order, const std::vector<std::vector<double>>& etas,
                    std::vector<std::vector<double>>& tables) {
  const lp::log_cholesky_map<S> map{s};
  const int n_pts = static_cast<int>(etas.size());
  const int q = map.cols();
  const int tsz = map.table_size(order);
  const int wsz = std::max(1, map.scratch_size(order));

  Kokkos::View<double**, Kokkos::LayoutRight> eta_v("eta", n_pts, std::max(1, q));
  Kokkos::View<double**, Kokkos::LayoutRight> tab_v("tab", n_pts, tsz);
  Kokkos::View<double**, Kokkos::LayoutRight> work("work", n_pts, wsz);

  auto heta = Kokkos::create_mirror_view(eta_v);
  for (int i = 0; i < n_pts; ++i) {
    for (int j = 0; j < q; ++j) heta(i, j) = etas[i][j];
  }
  Kokkos::deep_copy(eta_v, heta);

  Kokkos::parallel_for(
      "log_cholesky_map_fill", n_pts, KOKKOS_LAMBDA(int i) {
        map.fill(&eta_v(i, 0), order, &tab_v(i, 0), &work(i, 0));
      });
  Kokkos::fence();

  auto htab = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), tab_v);
  tables.assign(n_pts, std::vector<double>(tsz));
  for (int i = 0; i < n_pts; ++i) {
    for (int k = 0; k < tsz; ++k) tables[i][k] = htab(i, k);
  }
}

template <class S>
double check_order0_reconstruction(const S& s, const std::vector<double>& eta) {
  const int d = s.dim;
  const int m = lp::packed_size(d);
  std::vector<std::vector<double>> tabs;
  eval_map_batch(s, 0, {eta}, tabs);

  std::vector<double> L(m);
  for (int i = 0; i < d; ++i) {
    for (int j = 0; j < i; ++j) L[lp::packed_index(i, j)] = tabs[0][lp::packed_index(i, j)];
    L[lp::packed_index(i, i)] = std::exp(tabs[0][lp::packed_index(i, i)]);
  }

  std::vector<double> M_ref(m), w(std::max(1, s.scratch_size()));
  s.matrix(eta.data(), M_ref.data(), w.data());

  double max_ref = 0.0;
  double max_err = 0.0;
  for (int i = 0; i < d; ++i) {
    for (int j = 0; j <= i; ++j) {
      double ll = 0.0;
      for (int k = 0; k <= j; ++k) ll += L[lp::packed_index(i, k)] * L[lp::packed_index(j, k)];
      const double ref = M_ref[lp::packed_index(i, j)];
      max_ref = std::fmax(max_ref, std::fabs(ref));
      max_err = std::fmax(max_err, std::fabs(ll - ref));
    }
  }
  return max_err / (max_ref > 0.0 ? max_ref : 1.0);
}

template <class S>
void check_finite_diff(const S& s, const std::vector<double>& eta, double worst_rel[4]) {
  const lp::log_cholesky_map<S> map{s};
  const int q = map.cols();
  const int m = map.rows();
  const double h = 1e-5;

  std::vector<std::vector<double>> etas;
  etas.push_back(eta);
  for (int c = 0; c < q; ++c) {
    auto ep = eta;
    auto em = eta;
    ep[c] += h;
    em[c] -= h;
    etas.push_back(ep);
    etas.push_back(em);
  }

  std::vector<std::vector<double>> tabs;
  eval_map_batch(s, 4, etas, tabs);
  const auto& base = tabs[0];

  for (int K = 1; K <= 4; ++K) {
    const int offK = map.offset(K);
    const int offPrev = map.offset(K - 1);
    const int nK = lp::tuple_count(q, K);

    double max_val = 0.0;
    for (int r = 0; r < nK * m; ++r) max_val = std::fmax(max_val, std::fabs(base[offK + r]));
    const double scale = max_val > 0.0 ? max_val : 1.0;

    // Walk every sorted K-tuple and compare against central difference of the (K-1)-subtuple along idx[K-1].
    std::vector<int> idx(K, 0);
    int rank = 0;
    while (true) {
      const int c = idx[K - 1];
      const int prev_rank = (K == 1) ? 0 : lp::sorted_tuple_rank(q, K - 1, idx.data());
      const auto& tp = tabs[1 + 2 * c];
      const auto& tm = tabs[2 + 2 * c];
      for (int row = 0; row < m; ++row) {
        const double fd = (tp[offPrev + prev_rank * m + row] - tm[offPrev + prev_rank * m + row]) / (2.0 * h);
        const double got = base[offK + rank * m + row];
        worst_rel[K - 1] = std::fmax(worst_rel[K - 1], std::fabs(got - fd) / scale);
      }
      ++rank;
      int pos = K - 1;
      while (pos >= 0 && idx[pos] == q - 1) --pos;
      if (pos < 0) break;
      ++idx[pos];
      for (int j = pos + 1; j < K; ++j) idx[j] = idx[pos];
    }
  }
}

}  // namespace log_cholesky_map_test

TEST_CASE("log_cholesky_map: order 0 reconstructs matrix") {
  namespace lp = laplace::pdmat;
  double worst = 0.0;

  const lp::unstructured_corr_pdmat s_corr(4);
  worst = std::fmax(worst, log_cholesky_map_test::check_order0_reconstruction(s_corr, {0.3, -0.5, 0.7, -0.2, 0.4, -0.6}));

  const lp::ar1_pdmat s_ar1(5);
  worst = std::fmax(worst, log_cholesky_map_test::check_order0_reconstruction(s_ar1, {0.65}));

  const lp::matrix_log_corr_pdmat s_mlog(3);
  worst = std::fmax(worst, log_cholesky_map_test::check_order0_reconstruction(s_mlog, {0.4, -0.35, 0.55}));

  const lp::unit_diagonal_inverse_pdmat<lp::ar1_pdmat> s_uinv(lp::ar1_pdmat(4));
  worst = std::fmax(worst, log_cholesky_map_test::check_order0_reconstruction(s_uinv, {-0.55}));

  MESSAGE("log_cholesky_map order 0 worst relative error: " << worst);
  CHECK(worst <= 1e-14);
}

TEST_CASE("log_cholesky_map: orders 1 to 4 against central differences") {
  namespace lp = laplace::pdmat;
  double worst[4] = {};

  log_cholesky_map_test::check_finite_diff(lp::unstructured_corr_pdmat(4), {0.3, -0.5, 0.7, -0.2, 0.4, -0.6}, worst);
  log_cholesky_map_test::check_finite_diff(lp::ar1_pdmat(5), {0.65}, worst);
  log_cholesky_map_test::check_finite_diff(lp::matrix_log_corr_pdmat(3), {0.4, -0.35, 0.55}, worst);
  log_cholesky_map_test::check_finite_diff(lp::unit_diagonal_inverse_pdmat<lp::ar1_pdmat>(lp::ar1_pdmat(4)), {-0.55},
                                           worst);

  MESSAGE("log_cholesky_map FD worst relative errors: d1=" << worst[0] << " d2=" << worst[1] << " d3=" << worst[2]
                                                           << " d4=" << worst[3]);
  for (int k = 0; k < 4; ++k) CHECK(worst[k] <= 1e-6);
}

TEST_CASE("log_cholesky_map: generic route matches closed factor route") {
  namespace lp = laplace::pdmat;
  std::mt19937_64 rng(2026122301ULL);
  std::uniform_real_distribution<double> ud(-1.5, 1.5);

  double worst[5] = {};
  for (int d : {3, 4}) {
    const lp::unstructured_corr_pdmat s_closed(d);
    const log_cholesky_map_test::unstructured_corr_no_factor s_open(d);
    const lp::log_cholesky_map<lp::unstructured_corr_pdmat> map_c{s_closed};
    const int q = s_closed.n_params();
    const int m = lp::packed_size(d);

    std::vector<std::vector<double>> etas(50, std::vector<double>(q));
    for (auto& e : etas) {
      for (double& v : e) v = ud(rng);
    }

    std::vector<std::vector<double>> tc, to;
    log_cholesky_map_test::eval_map_batch(s_closed, 4, etas, tc);
    log_cholesky_map_test::eval_map_batch(s_open, 4, etas, to);

    for (int i = 0; i < 50; ++i) {
      for (int K = 0; K <= 4; ++K) {
        const int off = map_c.offset(K);
        const int len = lp::tuple_count(q, K) * m;
        double max_ref = 0.0;
        double max_err = 0.0;
        for (int r = 0; r < len; ++r) {
          max_ref = std::fmax(max_ref, std::fabs(tc[i][off + r]));
          max_err = std::fmax(max_err, std::fabs(to[i][off + r] - tc[i][off + r]));
        }
        const double scale = max_ref > 0.0 ? max_ref : 1.0;
        worst[K] = std::fmax(worst[K], max_err / scale);
      }
    }
  }

  MESSAGE("log_cholesky_map generic vs closed worst relative errors: d0="
          << worst[0] << " d1=" << worst[1] << " d2=" << worst[2] << " d3=" << worst[3] << " d4=" << worst[4]);
  for (int K = 0; K <= 4; ++K) CHECK(worst[K] <= 1e-11);
}
