// Accuracy and cost of gaussian_laplace_cumulants (include/laplace/math/gaussian_laplace.hpp),
// the cumulants to order 7 of the law proportional to N(beta; m, Sigma) exp(-sum_i lam_i |beta_i|).
//
// acc <csv>: every row of the mpmath references (tools/reference/gaussian_laplace_cumulants.py,
// gaussian_laplace_cumulants.csv or gaussian_laplace_cumulants_k45.csv) evaluated in a Kokkos
// kernel on the default execution space, one team of one thread per row, beside
// gaussian_laplace_mean and gaussian_laplace_cov. Prints by k and order: the largest error of a
// component in units of prod_q sd_{t_q} (sd the law's standard deviations; the scale of a cumulant
// of that order), the largest error in eps of the order's largest component (rows whose order's
// largest component is below 1e-6 of that scale excluded, the odd orders of a symmetric law), the
// worst row and tuple; the error of log I; and the largest difference of orders 1 and 2 from
// gaussian_laplace_mean and gaussian_laplace_cov, in the same units. At k >= 5 only log I and
// orders 1 and 2 are measured (orders 3..7 are NaN there by the function's domain).
//
// time <reps> [kmax]: ns per call at k = 1..kmax (default 5) and orders 2, 4 and 7 (one-factor
// correlation 0.5, lam sd = 2, m at the kinks), against gaussian_laplace_cov; orders 4 and 7 are not
// offered at k = 5 and reported so. reps copies of the case in one parallel_for, so with OMP_NUM_THREADS=1 it is
// one gcc thread.
#include <laplace/math/gaussian_laplace.hpp>

#include <Kokkos_Core.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace lm = laplace::math;
namespace dm = laplace::math::detail_mvnormal;

using Rows = Kokkos::View<double**, Kokkos::LayoutRight>;
using Team = Kokkos::TeamPolicy<Kokkos::Schedule<Kokkos::Dynamic>>;

namespace {

constexpr int R = 7;

// columns for a file of KM slots: k, m, sd, l, lam, hi, lo, kap
struct Layout {
  int KM, nkap;
  int m() const { return 1; }
  int sd() const { return 1 + KM; }
  int l() const { return 1 + 2 * KM; }
  int lam() const { return 1 + 3 * KM; }
  int hi() const { return 1 + 4 * KM; }
  int kap() const { return 3 + 4 * KM; }
};

struct CumulantsKernel {
  Rows x, y, w;
  int KM, nkap, order;
  int what = 0;  // 0: cumulants, mean and cov; 1: cumulants only; 2: cov only
  // y: log I, kap[nkap], log I (mean), mean[KM], log I (cov), cov[KM (KM + 1) / 2]
  KOKKOS_INLINE_FUNCTION void operator()(const Team::member_type& t) const {
    const int i = t.league_rank();
    const int k = int(x(i, 0));
    double m[5], lam[5], S[15];
    for (int p = 0; p < k; ++p) {
      m[p] = x(i, 1 + p);
      lam[p] = x(i, 1 + 3 * KM + p);
      for (int q = 0; q <= p; ++q)
        S[p * (p + 1) / 2 + q] = x(i, 1 + KM + p) * x(i, 1 + KM + q) * (p == q ? 1.0 : x(i, 1 + 2 * KM + p) * x(i, 1 + 2 * KM + q));
    }
    const int o1 = 1 + nkap, o2 = o1 + 1 + KM;
    // orders 3..7 are offered for k <= 4 only (NaN beyond): at k >= 5 the cumulants to order 2
    const int ord = k <= 4 ? order : (order < 2 ? order : 2);
    if (what != 2) y(i, 0) = lm::gaussian_laplace_cumulants(k, ord, m, S, lam, &y(i, 1), &w(i, 0));
    if (what == 0) y(i, o1) = lm::gaussian_laplace_mean(k, m, S, lam, &y(i, o1 + 1), &w(i, 0));
    if (what != 1) y(i, o2) = lm::gaussian_laplace_cov(k, m, S, lam, &y(i, o2 + 1), &w(i, 0));
  }
};

std::vector<std::vector<double>> read_rows(const char* path, int& KM) {
  std::ifstream f(path);
  if (!f.good()) {
    std::fprintf(stderr, "cannot read %s\n", path);
    std::exit(1);
  }
  std::string line;
  std::getline(f, line);
  KM = std::atoi(line.c_str() + line.find("m[") + 2);
  std::vector<std::vector<double>> v;
  while (std::getline(f, line)) {
    std::vector<double> r;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) r.push_back(std::strtod(tok.c_str(), nullptr));
    if (!r.empty()) v.push_back(r);
  }
  return v;
}

int accuracy(const char* path) {
  int KM = 0;
  const auto rows = read_rows(path, KM);
  const Layout L{KM, dm::tuples_upto(KM, R)};
  const int ny = 1 + L.nkap + 1 + KM + 1 + KM * (KM + 1) / 2;
  Rows x("x", rows.size(), rows[0].size()), y("y", rows.size(), ny),
      w("w", rows.size(), lm::gaussian_laplace_scratch(KM, R));
  auto h = Kokkos::create_mirror_view(x);
  for (std::size_t i = 0; i < rows.size(); ++i)
    for (std::size_t j = 0; j < rows[i].size(); ++j) h(i, j) = rows[i][j];
  Kokkos::deep_copy(x, h);
  const auto a = std::chrono::steady_clock::now();
  Kokkos::parallel_for("gl_cumulants", Team(int(rows.size()), 1), CumulantsKernel{x, y, w, KM, L.nkap, R});
  Kokkos::fence();
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
  auto yh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
  const double eps = 0x1p-52;
  // by k (1..5) and order (0 = log I, 1..7): worst error in scale units, in eps of the largest, worst row and tuple
  double es[6][R + 1] = {}, ee[6][R + 1] = {}, agree[6] = {};
  int ws[6][R + 1], we[6][R + 1], wt[6][R + 1][R] = {};
  for (int k = 0; k < 6; ++k)
    for (int o = 0; o <= R; ++o) ws[k][o] = we[k][o] = -1;
  int nan_rows = 0;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    const int k = int(r[0]);
    const double* ref = &r[L.kap()];
    double sd[5];
    for (int p = 0; p < k; ++p) {
      int tt[2] = {p, p};
      sd[p] = std::sqrt(ref[dm::tuples_upto(k, 1) + dm::tuple_rank(k, 2, tt)]);
    }
    const double eL = std::fabs(yh(i, 0) - r[L.hi()] - r[L.hi() + 1]);
    if (!(eL <= es[k][0])) es[k][0] = eL, ws[k][0] = int(i);
    const int omax = k <= 4 ? R : 2;
    for (int o = 1; o <= omax; ++o) {
      double big = 0.0, sbig = 0.0;
      int t[R] = {};
      int pos = dm::tuples_upto(k, o - 1);
      do {
        double sc = 1.0;
        for (int q = 0; q < o; ++q) sc *= sd[t[q]];
        big = std::fmax(big, std::fabs(ref[pos]));
        sbig = std::fmax(sbig, sc);
        ++pos;
      } while (dm::next_tuple(k, o, t));
      for (int q = 0; q < o; ++q) t[q] = 0;
      pos = dm::tuples_upto(k, o - 1);
      do {
        double sc = 1.0;
        for (int q = 0; q < o; ++q) sc *= sd[t[q]];
        const double d = std::fabs(yh(i, 1 + pos) - ref[pos]);
        if (!(d == d)) ++nan_rows;
        if (!(d / sc <= es[k][o])) {
          es[k][o] = d / sc, ws[k][o] = int(i);
          for (int q = 0; q < o; ++q) wt[k][o][q] = t[q];
        }
        if (big > 1e-6 * sbig && !(d / (big * eps) <= ee[k][o])) ee[k][o] = d / (big * eps), we[k][o] = int(i);
        ++pos;
      } while (dm::next_tuple(k, o, t));
    }
    // orders 1 and 2 against gaussian_laplace_mean and gaussian_laplace_cov
    const int o1 = 1 + L.nkap, o2 = o1 + 1 + KM;
    double g = std::fmax(std::fabs(yh(i, o1) - yh(i, 0)), std::fabs(yh(i, o2) - yh(i, 0)));
    for (int p = 0; p < k; ++p) {
      g = std::fmax(g, std::fabs(yh(i, o1 + 1 + p) - yh(i, 1 + 1 + p)) / sd[p]);
      for (int q = 0; q <= p; ++q) {
        int tt[2] = {q, p};
        g = std::fmax(g, std::fabs(yh(i, o2 + 1 + p * (p + 1) / 2 + q) - yh(i, 1 + dm::tuples_upto(k, 1) + dm::tuple_rank(k, 2, tt))) /
                             (sd[p] * sd[q]));
      }
    }
    agree[k] = std::fmax(agree[k], g);
  }
  std::printf("%s: %zu rows, %.2f s in the kernel, %d NaN components\n", path, rows.size(), secs, nan_rows);
  std::printf("k  order  err/scale  row  tuple     err/eps(largest)  row\n");
  for (int k = 1; k <= KM; ++k) {
    if (ws[k][0] < 0) continue;
    std::printf("%d  logI   %9.2e  %3d\n", k, es[k][0], ws[k][0]);
    for (int o = 1; o <= R; ++o) {
      if (k > 4 && o > 2) {
        std::printf("%d  %5d  not offered (NaN for k >= 5)\n", k, o);
        continue;
      }
      char tb[16] = {};
      for (int q = 0; q < o; ++q) tb[q] = char('0' + wt[k][o][q]);
      std::printf("%d  %5d  %9.2e  %3d  %-8s  %9.3g         %3d\n", k, o, es[k][o], ws[k][o], tb, ee[k][o], we[k][o]);
    }
    std::printf("%d  orders 1, 2 against gaussian_laplace_mean, gaussian_laplace_cov: %.2e\n", k, agree[k]);
  }
  return 0;
}

int timing(int reps, int kmax) {
  std::printf("k  order  ns_per_call  cov_ns_per_call  (%d copies in one parallel_for, %s)\n", reps,
              Kokkos::DefaultExecutionSpace::name());
  for (int k = 1; k <= kmax; ++k) {
    const int KM = 5;
    Rows x("x", reps, 1 + 4 * KM), y("y", reps, 1 + dm::tuples_upto(KM, R) + 2 + KM + KM * (KM + 1) / 2),
        w("w", reps, lm::gaussian_laplace_scratch(KM, R));
    auto h = Kokkos::create_mirror_view(x);
    for (int i = 0; i < reps; ++i) {
      h(i, 0) = k;
      for (int p = 0; p < k; ++p) {
        h(i, 1 + p) = 0.0;
        h(i, 1 + KM + p) = 1.0;
        h(i, 1 + 2 * KM + p) = std::sqrt(0.5);
        h(i, 1 + 3 * KM + p) = 2.0;
      }
    }
    Kokkos::deep_copy(x, h);
    auto run = [&](CumulantsKernel f) {
      if (k == 1) Kokkos::parallel_for("warm", Team(1, 1), f);  // one functor type: warm once
      Kokkos::fence();
      const auto a = std::chrono::steady_clock::now();
      Kokkos::parallel_for("gl_cumulants_time", Team(reps, 1), f);
      Kokkos::fence();
      return 1e9 * std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count() / reps;
    };
    const int nk = dm::tuples_upto(KM, R);
    const double c = run(CumulantsKernel{x, y, w, KM, nk, 2, 2});
    for (int order : {2, 4, 7}) {
      if (k > 4 && order > 2) {
        std::printf("%d  %5d  not offered  %15.4g\n", k, order, c);
        continue;
      }
      std::printf("%d  %5d  %11.4g  %15.4g\n", k, order, run(CumulantsKernel{x, y, w, KM, nk, order, 1}), c);
      std::fflush(stdout);
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  if (argc > 2 && !std::strcmp(argv[1], "acc")) return accuracy(argv[2]);
  if (argc > 1 && !std::strcmp(argv[1], "time")) return timing(argc > 2 ? std::atoi(argv[2]) : 64, argc > 3 ? std::atoi(argv[3]) : 5);
  std::fprintf(stderr, "usage: math_gaussian_laplace_cumulants acc <csv> | time [copies [kmax]]\n");
  return 1;
}
