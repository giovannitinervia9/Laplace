// The engine at order five: the logistic curve's fifth derivatives against mpmath and against central
// differences of its fourth, chain_rule_d5 through two levels of nodes against central differences of
// chain_rule_d4, and chain_rule_d5's two routes (by the shapes of the partitions, for M <= 4 inputs, and by
// their enumeration) against each other on random inputs, all inside Kokkos kernels.
#include <doctest/doctest.h>

#include <laplace/engine/pointwise_node.hpp>
#include <laplace/engine/predictor_tensor.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace {

using dview = Kokkos::View<double**, Kokkos::LayoutRight>;

struct logistic_ref {
  std::vector<double> in;   // A, xm, s, t per point
  std::vector<double> ref;  // 21 values per point (hi + lo)
  int n = 0;
};

logistic_ref read_logistic_ref() {
  logistic_ref r;
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_logistic_curve_d5.csv");
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  while (std::getline(f, line)) {
    std::stringstream ss(line);
    std::string x;
    std::vector<double> v;
    while (std::getline(ss, x, ',')) v.push_back(std::strtod(x.c_str(), nullptr));
    REQUIRE(v.size() == 4 + 42);
    for (int k = 0; k < 4; ++k) r.in.push_back(v[k]);
    for (int k = 0; k < 21; ++k) r.ref.push_back(v[4 + 2 * k] + v[5 + 2 * k]);
    ++r.n;
  }
  return r;
}

}  // namespace

// The curve's d5 at the reference points, and the central differences of its d4 (step h relative to each input)
void logistic_d5_kernel(const dview& in, const dview& d5, const dview& fd, double h) {
  Kokkos::parallel_for(
      "test_order5::logistic", in.extent(0), KOKKOS_LAMBDA(const int i) {
        const double x[3] = {in(i, 0), in(i, 1), in(i, 2)}, t = in(i, 3);
        double f5[21];
        laplace::engine::logistic_curve_d5(x[0], x[1], x[2], t, f5);
        for (int k = 0; k < 21; ++k) d5(i, k) = f5[k];
        // fd(i, k): the derivative of the sorted quadruple (b, c, d, e) of quintuple k along input a = its first
        int k = 0;
        for (int a = 0; a < 3; ++a)
          for (int b = a; b < 3; ++b)
            for (int c = b; c < 3; ++c)
              for (int d = c; d < 3; ++d)
                for (int e = d; e < 3; ++e, ++k) {
                  const int q[4] = {b, c, d, e};
                  const int pos = laplace::distrib::sym_tensor_position<3, 4>(q);
                  double cd[2];  // central differences with steps h and 2 h, then Richardson's extrapolation
                  for (int r = 0; r < 2; ++r) {
                    const double step = (r + 1) * h * (1.0 + Kokkos::fabs(x[a]));
                    double xp[3] = {x[0], x[1], x[2]}, xm[3] = {x[0], x[1], x[2]};
                    xp[a] += step, xm[a] -= step;
                    double fp[15], fm[15];
                    laplace::engine::logistic_curve_d4(xp[0], xp[1], xp[2], t, fp);
                    laplace::engine::logistic_curve_d4(xm[0], xm[1], xm[2], t, fm);
                    cd[r] = (fp[pos] - fm[pos]) / (2.0 * step);
                  }
                  fd(i, k) = (4.0 * cd[0] - cd[1]) / 3.0;
                }
      });
}

namespace {

// Two levels of nodes over R = 2 predictors: i0 = exp(eta0), i1 = logistic(eta0, eta1, eta0; 0.3),
// i2 = exp(eta1) (support eta1 only), o = logistic(i0, i1, i2; 0.7)
template <int K>
using pv = laplace::engine::predictor_value<2, K>;

template <int K>
KOKKOS_INLINE_FUNCTION void exp_node(const pv<K>& x, pv<K>& o) {
  using namespace laplace::engine;
  const pv<K>* in[1] = {&x};
  const double e = Kokkos::exp(x.v);
  o.v = e;
  chain_rule_d1<2, 1>(in, &e, o);
  chain_rule_d2<2, 1>(in, &e, &e, o);
  chain_rule_d3<2, 1>(in, &e, &e, &e, o);
  chain_rule_d4<2, 1>(in, &e, &e, &e, &e, o);
  if constexpr (K >= 5) {
    chain_rule_d5<2, 1>(in, &e, &e, &e, &e, &e, o);
  }
}

template <int K>
KOKKOS_INLINE_FUNCTION void logistic_node(const pv<K>* a, const pv<K>* b, const pv<K>* c, double t, pv<K>& o) {
  using namespace laplace::engine;
  const pv<K>* in[3] = {a, b, c};
  double f1[3], f2[6], f3[10], f4[15];
  o.v = logistic_curve_value(a->v, b->v, c->v, t);
  logistic_curve_d1(a->v, b->v, c->v, t, f1);
  logistic_curve_d2(a->v, b->v, c->v, t, f2);
  logistic_curve_d3(a->v, b->v, c->v, t, f3);
  logistic_curve_d4(a->v, b->v, c->v, t, f4);
  chain_rule_d1<2, 3>(in, f1, o);
  chain_rule_d2<2, 3>(in, f1, f2, o);
  chain_rule_d3<2, 3>(in, f1, f2, f3, o);
  chain_rule_d4<2, 3>(in, f1, f2, f3, f4, o);
  if constexpr (K >= 5) {
    double f5[21];
    logistic_curve_d5(a->v, b->v, c->v, t, f5);
    chain_rule_d5<2, 3>(in, f1, f2, f3, f4, f5, o);
  }
}

template <int K>
KOKKOS_INLINE_FUNCTION pv<K> composite(double e0, double e1) {
  using namespace laplace::engine;
  const pv<K> v0 = linear_predictor_value<2, K>(0, e0), v1 = linear_predictor_value<2, K>(1, e1);
  pv<K> i0, i1, i2, o;
  exp_node<K>(v0, i0);
  logistic_node<K>(&v0, &v1, &v0, 0.3, i1);
  exp_node<K>(v1, i2);
  logistic_node<K>(&i0, &i1, &i2, 0.7, o);
  return o;
}

}  // namespace

// For each point (eta0, eta1): d5 of the composite at its 6 sorted quintuples, and the central difference of the
// d4 of the remaining quadruple along the quintuple's first index
void composite_d5_kernel(const dview& pts, const dview& d5, const dview& fd, double h) {
  Kokkos::parallel_for(
      "test_order5::composite", pts.extent(0), KOKKOS_LAMBDA(const int i) {
        using namespace laplace::engine;
        const double e[2] = {pts(i, 0), pts(i, 1)};
        const pv<5> o = composite<5>(e[0], e[1]);
        int k = 0;
        for (int a = 0; a < 2; ++a)
          for (int b = a; b < 2; ++b)
            for (int c = b; c < 2; ++c)
              for (int d = c; d < 2; ++d)
                for (int g = d; g < 2; ++g, ++k) {
                  d5(i, k) = o.d5[packed_quint<2>(a, b, c, d, g)];
                  const int q = packed_quad<2>(b, c, d, g);
                  double cd[2];  // central differences with steps h and 2 h, then Richardson's extrapolation
                  for (int r = 0; r < 2; ++r) {
                    const double st = (r + 1) * h;
                    double ep[2] = {e[0], e[1]}, em[2] = {e[0], e[1]};
                    ep[a] += st, em[a] -= st;
                    const pv<4> op = composite<4>(ep[0], ep[1]), om = composite<4>(em[0], em[1]);
                    cd[r] = (op.d4[q] - om.d4[q]) / (2.0 * st);
                  }
                  fd(i, k) = (4.0 * cd[0] - cd[1]) / 3.0;
                }
      });
}

TEST_CASE("engine order 5: logistic_curve_d5 against mpmath and against differences of logistic_curve_d4") {
  const logistic_ref r = read_logistic_ref();
  dview in("in", r.n, 4), d5("d5", r.n, 21), fd("fd", r.n, 21);
  auto hin = Kokkos::create_mirror_view(in);
  for (int i = 0; i < r.n; ++i)
    for (int k = 0; k < 4; ++k) hin(i, k) = r.in[4 * i + k];
  Kokkos::deep_copy(in, hin);
  logistic_d5_kernel(in, d5, fd, 1e-4);
  auto h5 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d5);
  auto hfd = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fd);
  double worst_ref = 0.0, worst_fd = 0.0;
  for (int i = 0; i < r.n; ++i) {
    double scale = 0.0;  // the largest fifth derivative at the point
    for (int k = 0; k < 21; ++k) scale = std::fmax(scale, std::fabs(r.ref[21 * i + k]));
    for (int k = 0; k < 21; ++k) {
      const double ref = r.ref[21 * i + k];
      if (scale == 0.0) {
        CHECK(h5(i, k) == 0.0);
        continue;
      }
      worst_ref = std::fmax(worst_ref, std::fabs(h5(i, k) - ref) / scale);
      worst_fd = std::fmax(worst_fd, std::fabs(hfd(i, k) - ref) / scale);
    }
  }
  MESSAGE("logistic_curve_d5: worst error against mpmath ", worst_ref, ", differences of d4 ", worst_fd,
          " (relative to the largest fifth derivative at the point)");
  // measured 3.6e-15 (gcc) and 2.5e-15 (CUDA) against mpmath, 6.6e-12 against the differences
  CHECK(worst_ref < 1e-14);
  CHECK(worst_fd < 3e-11);
}

TEST_CASE("engine order 5: chain_rule_d5 through two levels of nodes against differences of chain_rule_d4") {
  const double p[][2] = {{0.2, -0.4}, {-1.1, 0.7}, {0.9, 1.3}, {0.05, 0.0}};
  const int n = 4;
  dview pts("pts", n, 2), d5("d5", n, 6), fd("fd", n, 6);
  auto hp = Kokkos::create_mirror_view(pts);
  for (int i = 0; i < n; ++i) hp(i, 0) = p[i][0], hp(i, 1) = p[i][1];
  Kokkos::deep_copy(pts, hp);
  composite_d5_kernel(pts, d5, fd, 1e-4);
  auto h5 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d5);
  auto hfd = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fd);
  double worst = 0.0;
  for (int i = 0; i < n; ++i) {
    double scale = 0.0;
    for (int k = 0; k < 6; ++k) scale = std::fmax(scale, std::fabs(h5(i, k)));
    REQUIRE(scale > 0.0);
    for (int k = 0; k < 6; ++k) worst = std::fmax(worst, std::fabs(h5(i, k) - hfd(i, k)) / scale);
  }
  MESSAGE("chain_rule_d5: worst error against differences of chain_rule_d4 ", worst);
  CHECK(worst < 2e-9);  // measured 4.2e-10 on gcc and CUDA
}

// chain_rule_d5's route by shapes against its route by enumeration, on n random cases at M inputs over R
// predictors: random supports (each input depends on a random nonempty subset of the predictors), random
// derivatives inside them and random packed node derivatives. err(i): the largest difference over the case's
// d5, each relative to the sum of the absolute values of the entry's terms; scale(i): the largest such sum.
template <int R, int M>
void chain_rule_routes_kernel(const Kokkos::View<double*>& err, const Kokkos::View<double*>& scale) {
  Kokkos::parallel_for(
      "test_order5::routes", err.extent(0), KOKKOS_LAMBDA(const int i) {
        using namespace laplace::engine;
        using V = predictor_value<R, 5>;
        unsigned long long st = 0x9e3779b97f4a7c15ull * static_cast<unsigned long long>(i + 1) + 1442695040888963407ull;
        auto unif = [&st]() {  // a linear congruential generator, (-1, 1)
          st = st * 6364136223846793005ull + 1442695040888963407ull;
          return static_cast<double>(st >> 11) * (2.0 / 9007199254740992.0) - 1.0;
        };
        V val[M];
        unsigned all = 0;
        for (int p = 0; p < M; ++p) {
          V& v = val[p];
          unsigned su = 0;
          while (su == 0)
            for (int r = 0; r < R; ++r) su |= (unif() > -0.4 ? 1u : 0u) << r;
          v.support = su, all |= su;
          v.v = unif();
          auto in = [su](const int* ix, int m) {
            for (int j = 0; j < m; ++j)
              if (!((su >> ix[j]) & 1u)) return false;
            return true;
          };
          int ix[5];
          for (ix[0] = 0; ix[0] < R; ++ix[0]) {
            v.d1[ix[0]] = in(ix, 1) ? unif() : 0.0;
            for (ix[1] = ix[0]; ix[1] < R; ++ix[1]) {
              v.d2[packed_pair(ix[0], ix[1], R)] = in(ix, 2) ? unif() : 0.0;
              for (ix[2] = ix[1]; ix[2] < R; ++ix[2]) {
                v.d3[packed_triple<R>(ix[0], ix[1], ix[2])] = in(ix, 3) ? unif() : 0.0;
                for (ix[3] = ix[2]; ix[3] < R; ++ix[3]) {
                  v.d4[packed_quad<R>(ix[0], ix[1], ix[2], ix[3])] = in(ix, 4) ? unif() : 0.0;
                  for (ix[4] = ix[3]; ix[4] < R; ++ix[4])
                    v.d5[packed_quint<R>(ix[0], ix[1], ix[2], ix[3], ix[4])] = in(ix, 5) ? unif() : 0.0;
                }
              }
            }
          }
        }
        constexpr int n2 = M * (M + 1) / 2, n3 = n2 * (M + 2) / 3, n4 = n3 * (M + 3) / 4, n5 = n4 * (M + 4) / 5;
        double f1[M], f2[n2], f3[n3], f4[n4], f5[n5];
        for (int k = 0; k < M; ++k) f1[k] = unif();
        for (int k = 0; k < n2; ++k) f2[k] = unif();
        for (int k = 0; k < n3; ++k) f3[k] = unif();
        for (int k = 0; k < n4; ++k) f4[k] = unif();
        for (int k = 0; k < n5; ++k) f5[k] = unif();
        const V* pin[M];
        for (int p = 0; p < M; ++p) pin[p] = &val[p];
        V a, b, c;
        a.support = b.support = c.support = all;
        for (int k = 0; k < V::n_quints; ++k) a.d5[k] = b.d5[k] = c.d5[k] = 0.0;
        detail_tensor::chain_rule_d5_shapes<R, M, 5>(pin, f1, f2, f3, f4, f5, a);
        detail_tensor::chain_rule_d5_partitions<R, M, 5>(pin, f1, f2, f3, f4, f5, b);
        // the same sum on the absolute values: for each entry, the sum of the absolute values of its terms
        for (int p = 0; p < M; ++p) {
          V& v = val[p];
          for (int k = 0; k < R; ++k) v.d1[k] = Kokkos::fabs(v.d1[k]);
          for (int k = 0; k < V::n_pairs; ++k) v.d2[k] = Kokkos::fabs(v.d2[k]);
          for (int k = 0; k < V::n_triples; ++k) v.d3[k] = Kokkos::fabs(v.d3[k]);
          for (int k = 0; k < V::n_quads; ++k) v.d4[k] = Kokkos::fabs(v.d4[k]);
          for (int k = 0; k < V::n_quints; ++k) v.d5[k] = Kokkos::fabs(v.d5[k]);
        }
        for (int k = 0; k < M; ++k) f1[k] = Kokkos::fabs(f1[k]);
        for (int k = 0; k < n2; ++k) f2[k] = Kokkos::fabs(f2[k]);
        for (int k = 0; k < n3; ++k) f3[k] = Kokkos::fabs(f3[k]);
        for (int k = 0; k < n4; ++k) f4[k] = Kokkos::fabs(f4[k]);
        for (int k = 0; k < n5; ++k) f5[k] = Kokkos::fabs(f5[k]);
        detail_tensor::chain_rule_d5_partitions<R, M, 5>(pin, f1, f2, f3, f4, f5, c);
        double e = 0.0, sc = 0.0;  // the largest difference relative to the sum of the absolute values of the terms
        for (int k = 0; k < V::n_quints; ++k)
          if (c.d5[k] > 0.0) e = Kokkos::fmax(e, Kokkos::fabs(a.d5[k] - b.d5[k]) / c.d5[k]);
        for (int k = 0; k < V::n_quints; ++k) sc = Kokkos::fmax(sc, c.d5[k]);
        err(i) = e, scale(i) = sc;
      });
}

namespace {

template <int R, int M>
double chain_rule_routes_worst(int n) {
  Kokkos::View<double*> err("err", n), scale("scale", n);
  chain_rule_routes_kernel<R, M>(err, scale);
  auto he = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), err);
  auto hs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), scale);
  double worst = 0.0;
  for (int i = 0; i < n; ++i) {
    REQUIRE(hs(i) > 0.0);
    worst = std::fmax(worst, he(i));
  }
  return worst;
}

template <int R>
double chain_rule_routes_worst_over_m(int n) {
  return std::fmax(std::fmax(chain_rule_routes_worst<R, 1>(n), chain_rule_routes_worst<R, 2>(n)),
                   std::fmax(chain_rule_routes_worst<R, 3>(n), chain_rule_routes_worst<R, 4>(n)));
}

}  // namespace

TEST_CASE("engine order 5: chain_rule_d5 by shapes against chain_rule_d5 by enumeration, M = 1 to 4, R = 1 to 4") {
  const int n = 200;
  const double worst = std::fmax(std::fmax(chain_rule_routes_worst_over_m<1>(n), chain_rule_routes_worst_over_m<2>(n)),
                                 std::fmax(chain_rule_routes_worst_over_m<3>(n), chain_rule_routes_worst_over_m<4>(n)));
  MESSAGE("chain_rule_d5: the two routes differ by at most ", worst, " of the sum of the absolute values of an entry's terms");
  CHECK(worst < 3e-14);  // measured 8.2e-15 on gcc and CUDA
}
