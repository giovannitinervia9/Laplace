// Tests of scalar_bijector{scalar_bijector_map::exp} against log with inverted = true,
// on the host and inside a Kokkos kernel, and exact checks of its values and limits.
#include <doctest/doctest.h>

#include <laplace/bijector/scalar.hpp>
#include <laplace/math/elementary.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <limits>
#include <vector>

namespace lb = laplace::bijector;

using exp_view2 = Kokkos::View<double**, Kokkos::LayoutRight>;

namespace {

inline bool same_or_nan(double a, double b) { return (a == b) || (std::isnan(a) && std::isnan(b)); }

LAPLACE_HD void eval_forward_all(const lb::scalar_bijector& b, const lb::scalar_bijector& binv, double v, double* out) {
  out[0] = b.forward(v);
  out[1] = b.forward_d1(v);
  out[2] = b.forward_d2(v);
  out[3] = b.forward_d3(v);
  out[4] = b.forward_d4(v);
  out[5] = b.forward_d5(v);
  out[6] = b.forward_d6(v);
  out[7] = b.forward_log_jacobian(v);
  out[8] = b.forward_log_jacobian_d1(v);
  out[9] = b.forward_log_jacobian_d2(v);
  out[10] = b.forward_log_jacobian_d3(v);
  out[11] = b.forward_log_jacobian_d4(v);
  out[12] = b.forward_log_jacobian_d5(v);
  out[13] = b.forward_log_jacobian_d6(v);
  out[14] = binv.inverse_distance_upper(v);
  out[15] = binv.inverse_distance_lower(v);
}

LAPLACE_HD void eval_inverse_all(const lb::scalar_bijector& b, double u, double* out) {
  out[0] = b.inverse(u);
  out[1] = b.inverse_d1(u);
  out[2] = b.inverse_d2(u);
  out[3] = b.inverse_d3(u);
  out[4] = b.inverse_d4(u);
  out[5] = b.inverse_d5(u);
  out[6] = b.inverse_d6(u);
  out[7] = b.inverse_log_jacobian(u);
  out[8] = b.inverse_log_jacobian_d1(u);
  out[9] = b.inverse_log_jacobian_d2(u);
  out[10] = b.inverse_log_jacobian_d3(u);
  out[11] = b.inverse_log_jacobian_d4(u);
  out[12] = b.inverse_log_jacobian_d5(u);
  out[13] = b.inverse_log_jacobian_d6(u);
  out[14] = b.inverse_distance_upper(u);
  out[15] = b.inverse_distance_lower(u);
}

}  // namespace

void scalar_exp_forward_kernel(Kokkos::View<double*> vs, exp_view2 out_exp, exp_view2 out_ref) {
  const lb::scalar_bijector b_exp{lb::scalar_bijector_map::exp, false};
  const lb::scalar_bijector b_exp_inv{lb::scalar_bijector_map::exp, true};
  const lb::scalar_bijector b_ref{lb::scalar_bijector_map::log, true};
  const lb::scalar_bijector b_ref_inv{lb::scalar_bijector_map::log, false};
  Kokkos::parallel_for(
      "scalar_exp_forward", vs.extent(0), KOKKOS_LAMBDA(const int i) {
        double a[16], c[16];
        eval_forward_all(b_exp, b_exp_inv, vs(i), a);
        eval_forward_all(b_ref, b_ref_inv, vs(i), c);
        for (int k = 0; k < 16; ++k) {
          out_exp(i, k) = a[k];
          out_ref(i, k) = c[k];
        }
      });
}

void scalar_exp_inverse_kernel(Kokkos::View<double*> us, exp_view2 out_exp, exp_view2 out_ref) {
  const lb::scalar_bijector b_exp{lb::scalar_bijector_map::exp, false};
  const lb::scalar_bijector b_ref{lb::scalar_bijector_map::log, true};
  Kokkos::parallel_for(
      "scalar_exp_inverse", us.extent(0), KOKKOS_LAMBDA(const int i) {
        double a[16], c[16];
        eval_inverse_all(b_exp, us(i), a);
        eval_inverse_all(b_ref, us(i), c);
        for (int k = 0; k < 16; ++k) {
          out_exp(i, k) = a[k];
          out_ref(i, k) = c[k];
        }
      });
}

void scalar_exp_domains_kernel(Kokkos::View<double*> out_exp, Kokkos::View<double*> out_ref) {
  const lb::scalar_bijector b_exp{lb::scalar_bijector_map::exp, false};
  const lb::scalar_bijector b_ref{lb::scalar_bijector_map::log, true};
  Kokkos::parallel_for(
      "scalar_exp_domains", 1, KOKKOS_LAMBDA(const int) {
        out_exp(0) = b_exp.forward_domain_lower();
        out_exp(1) = b_exp.forward_domain_upper();
        out_exp(2) = b_exp.inverse_domain_lower();
        out_exp(3) = b_exp.inverse_domain_upper();
        out_ref(0) = b_ref.forward_domain_lower();
        out_ref(1) = b_ref.forward_domain_upper();
        out_ref(2) = b_ref.inverse_domain_lower();
        out_ref(3) = b_ref.inverse_domain_upper();
      });
}

TEST_CASE("bijector scalar exp: equals inverted log on host and device") {
  const double inf = std::numeric_limits<double>::infinity();
  const std::vector<double> vs = {-800.0, -745.2, -30.0, -1.0, 0.0, 0.7, 30.0, 709.0, 710.0, -inf, inf};
  const std::vector<double> us = {0.0, 5e-324, 1e-300, 0.3, 1.0, 7.0, 1e300, inf, -1.0};

  const lb::scalar_bijector b_exp{lb::scalar_bijector_map::exp, false};
  const lb::scalar_bijector b_exp_inv{lb::scalar_bijector_map::exp, true};
  const lb::scalar_bijector b_ref{lb::scalar_bijector_map::log, true};
  const lb::scalar_bijector b_ref_inv{lb::scalar_bijector_map::log, false};

  // Host checks
  CHECK(b_exp.forward_domain_lower() == b_ref.forward_domain_lower());
  CHECK(b_exp.forward_domain_upper() == b_ref.forward_domain_upper());
  CHECK(b_exp.inverse_domain_lower() == b_ref.inverse_domain_lower());
  CHECK(b_exp.inverse_domain_upper() == b_ref.inverse_domain_upper());

  for (std::size_t i = 0; i < vs.size(); ++i) {
    double a[16], c[16];
    eval_forward_all(b_exp, b_exp_inv, vs[i], a);
    eval_forward_all(b_ref, b_ref_inv, vs[i], c);
    for (int k = 0; k < 16; ++k) {
      INFO("host forward v=" << vs[i] << " slot " << k << " exp=" << a[k] << " ref=" << c[k]);
      CHECK(same_or_nan(a[k], c[k]));
    }
  }
  for (std::size_t i = 0; i < us.size(); ++i) {
    double a[16], c[16];
    eval_inverse_all(b_exp, us[i], a);
    eval_inverse_all(b_ref, us[i], c);
    for (int k = 0; k < 16; ++k) {
      INFO("host inverse u=" << us[i] << " slot " << k << " exp=" << a[k] << " ref=" << c[k]);
      CHECK(same_or_nan(a[k], c[k]));
    }
  }

  // Device checks
  Kokkos::View<double*> d_vs("vs", vs.size()), d_us("us", us.size());
  auto h_vs = Kokkos::create_mirror_view(d_vs);
  for (std::size_t i = 0; i < vs.size(); ++i) h_vs(i) = vs[i];
  Kokkos::deep_copy(d_vs, h_vs);
  auto h_us = Kokkos::create_mirror_view(d_us);
  for (std::size_t i = 0; i < us.size(); ++i) h_us(i) = us[i];
  Kokkos::deep_copy(d_us, h_us);

  exp_view2 fwd_exp("fwd_exp", vs.size(), 16), fwd_ref("fwd_ref", vs.size(), 16);
  exp_view2 inv_exp("inv_exp", us.size(), 16), inv_ref("inv_ref", us.size(), 16);
  Kokkos::View<double*> dom_exp("dom_exp", 4), dom_ref("dom_ref", 4);

  scalar_exp_forward_kernel(d_vs, fwd_exp, fwd_ref);
  scalar_exp_inverse_kernel(d_us, inv_exp, inv_ref);
  scalar_exp_domains_kernel(dom_exp, dom_ref);
  Kokkos::fence();

  auto hf_exp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fwd_exp);
  auto hf_ref = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fwd_ref);
  auto hi_exp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), inv_exp);
  auto hi_ref = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), inv_ref);
  auto hd_exp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom_exp);
  auto hd_ref = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom_ref);

  for (int k = 0; k < 4; ++k) CHECK(hd_exp(k) == hd_ref(k));
  for (std::size_t i = 0; i < vs.size(); ++i) {
    for (int k = 0; k < 16; ++k) {
      INFO("device forward v=" << vs[i] << " slot " << k << " exp=" << hf_exp(i, k) << " ref=" << hf_ref(i, k));
      CHECK(same_or_nan(hf_exp(i, k), hf_ref(i, k)));
    }
  }
  for (std::size_t i = 0; i < us.size(); ++i) {
    for (int k = 0; k < 16; ++k) {
      INFO("device inverse u=" << us[i] << " slot " << k << " exp=" << hi_exp(i, k) << " ref=" << hi_ref(i, k));
      CHECK(same_or_nan(hi_exp(i, k), hi_ref(i, k)));
    }
  }
}

TEST_CASE("bijector scalar exp: exact values and limits") {
  const double inf = std::numeric_limits<double>::infinity();
  const lb::scalar_bijector b{lb::scalar_bijector_map::exp, false};

  CHECK(b.forward(-inf) == 0.0);
  CHECK(b.forward(inf) == inf);
  CHECK(b.forward(710.0) == inf);

  for (double v : {-800.0, -745.2, -30.0, -1.0, 0.0, 0.7, 30.0, 709.0, 710.0, -inf, inf}) {
    const double fv = b.forward(v);
    CHECK(same_or_nan(b.forward_d1(v), fv));
    CHECK(same_or_nan(b.forward_d2(v), fv));
    CHECK(same_or_nan(b.forward_d3(v), fv));
    CHECK(same_or_nan(b.forward_d4(v), fv));
    CHECK(same_or_nan(b.forward_d5(v), fv));
    CHECK(same_or_nan(b.forward_d6(v), fv));
    CHECK(b.forward_log_jacobian(v) == v);
  }

  CHECK(b.inverse(0.0) == -inf);
  CHECK(b.inverse(inf) == inf);
  CHECK(std::isnan(b.inverse(-1.0)));
  CHECK(b.inverse_d1(0.0) == inf);
  CHECK(b.inverse_d2(0.0) == -inf);
  CHECK(b.inverse_d1(inf) == 0.0);

  for (double u : {0.0, 5e-324, 1e-300, 0.3, 1.0, 7.0, 1e300, inf}) {
    CHECK(b.inverse_log_jacobian(u) == -laplace::math::log(u));
  }
  CHECK(std::isnan(b.inverse_log_jacobian(-1.0)));
}
