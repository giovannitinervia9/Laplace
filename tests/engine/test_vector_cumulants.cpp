// The terms of the outer passes of order 4 and 5 that read a third moment (detail/vector_unit_cumulants.hpp), against
// central differences of the passes of order 3 and 4:
//   h_ab = d/dt q_ab(Hi; x + t m),
//   k_ab = sum_l d/dt q_ab(K_l; x + t w_l),   K_l = sum_jk kappa_jkl w_j w_k',
//   phi  = 3 d/dt tau(Hi; x + t m) + sum_l d/dt tau(K_l; x + t w_l).

#include <doctest/doctest.h>

#include "vector_unit_checks.hpp"

#include <cstdint>

namespace {

using namespace vector_unit_test;

constexpr double bound_fd = 1.4e-9;
constexpr double bound_exact = 1e-13;
constexpr int nJ = 3;

template <class T>
Kokkos::View<const double*, le::row_model_view::mem> to_device(const char* name, const T& v) {
  Kokkos::View<double*, le::row_model_view::mem> d(name, v.size());
  auto h = Kokkos::create_mirror_view(d);
  for (std::size_t i = 0; i < v.size(); ++i) h(i) = v[i];
  Kokkos::deep_copy(d, h);
  return d;
}

// the output of the pass alone, on zeros; V holds nA directions, m and the J vectors, column-major
template <class D, int Order>
std::vector<double> run_cumulants(const vector_case<D>& c, const std::vector<double>& hi, const std::vector<double>& V, int nA,
                                  int J, const std::vector<double>& kappa) {
  const int N = c.model.n_coordinates();
  const int total = le::outer_pass_layout{N, nA, c.model.view.information_size}.size(Order) + (J > 0 ? N : 0);
  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> Vd("V", N, nA + 1 + J);
  auto hv = Kokkos::create_mirror_view(Vd);
  for (int a = 0; a < nA + 1 + J; ++a)
    for (int j = 0; j < N; ++j) hv(j, a) = V[static_cast<std::size_t>(a) * N + j];
  Kokkos::deep_copy(Vd, hv);
  le::row_model_view::dview acc("acc", total);
  le::assemble_vector_cumulant_rows<D, Order>(c.model.view, c.law, to_device("x", c.x), to_device("hi", hi), Vd, nA, J,
                                              to_device("kappa", kappa), acc);
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), acc);
  return std::vector<double>(h.data(), h.data() + total);
}

template <class D>
void check_cumulants(const vector_case<D>& c, std::uint64_t seed, int nA) {
  std::mt19937_64 rng(seed);
  const int N = c.model.n_coordinates(), I = c.model.view.information_size;
  const le::outer_pass_layout lo{N, nA, I};
  const int nAA = lo.n_pairs();
  std::vector<double> hi(I), V(static_cast<std::size_t>(nA + 1 + nJ) * N), kappa(nJ * nJ * nJ);
  for (int q = 0; q < I; ++q)
    hi[q] = c.model.information_row[q] == c.model.information_column[q] ? rand_uniform(rng, 0.2, 0.8)
                                                                         : rand_uniform(rng, -0.15, 0.15);
  for (double& v : V) v = rand_uniform(rng, -0.5, 0.5);
  for (int j = 0; j < nJ; ++j)
    for (int k = j; k < nJ; ++k)
      for (int l = k; l < nJ; ++l) {
        const double v = j < k && k < l ? 0.0 : rand_uniform(rng, -1.0, 1.0);
        const int p[3] = {j, k, l};
        const int perm[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
        for (const auto& s : perm) kappa[(p[s[0]] * nJ + p[s[1]]) * nJ + p[s[2]]] = v;
      }
  auto column = [&](int a) { return V.data() + static_cast<std::size_t>(a) * N; };

  const std::vector<double> o4 = run_cumulants<D, 4>(c, hi, V, nA, nJ, kappa);
  const std::vector<double> o5 = run_cumulants<D, 5>(c, hi, V, nA, nJ, kappa);
  auto part = [](const std::vector<double>& o, int first, int count) {
    return std::vector<double>(o.begin() + first, o.begin() + first + count);
  };
  const auto phi = part(o4, lo.fourth_third_moment(4), N), phi5 = part(o5, lo.fourth_third_moment(5), N);
  const auto h = part(o5, lo.fifth_mean_pair(0), nAA), k = part(o5, lo.fifth_cumulant_pair(0), nAA);

  // the derivative along v of the pass of order 4 with the matrix `mat`: tau (N numbers), then the q_ab
  auto derivative = [&](const std::vector<double>& mat, const double* v) {
    auto at = [&](double t) {
      std::vector<double> xt = c.x;
      for (int j = 0; j < N; ++j) xt[j] += t * v[j];
      const auto o = run_vector_outer<D, 4>(c.model, c.law, xt, mat, V, nA);
      auto r = part(o, lo.tau(), N);
      r.insert(r.end(), o.begin() + lo.fourth_pair(0), o.begin() + lo.fourth_pair(0) + nAA);
      return r;
    };
    const auto p1 = at(fd_step), m1 = at(-fd_step), p2 = at(0.5 * fd_step), m2 = at(-0.5 * fd_step);
    std::vector<double> d(p1.size());
    for (std::size_t i = 0; i < d.size(); ++i)
      d[i] = (4.0 * (p2[i] - m2[i]) / fd_step - (p1[i] - m1[i]) / (2.0 * fd_step)) / 3.0;
    return d;
  };
  const auto dm = derivative(hi, column(nA));
  std::vector<double> phi_fd(N), h_fd(dm.begin() + N, dm.end()), k_fd(nAA, 0.0);
  for (int j = 0; j < N; ++j) phi_fd[j] = 3.0 * dm[j];
  for (int l = 0; l < nJ; ++l) {
    std::vector<double> K(I, 0.0);
    for (int q = 0; q < I; ++q)
      for (int j = 0; j < nJ; ++j)
        for (int kk = 0; kk < nJ; ++kk)
          K[q] += kappa[(j * nJ + kk) * nJ + l] * column(nA + 1 + j)[c.model.information_row[q]] *
                  column(nA + 1 + kk)[c.model.information_column[q]];
    const auto d = derivative(K, column(nA + 1 + l));
    for (int j = 0; j < N; ++j) phi_fd[j] += d[j];
    for (int ab = 0; ab < nAA; ++ab) k_fd[ab] += d[N + ab];
  }
  const std::string label = c.name + " A=" + std::to_string(nA);
  auto check = [&](const char* what, const std::vector<double>& got, const std::vector<double>& ref, double bound) {
    const double e = normwise_rel_error(got, ref);
    print_error(label, what, e);
    CHECK_MESSAGE(e <= bound, label << " " << what << " error: " << e);
  };
  check("phi_fd", phi, phi_fd, bound_fd);
  check("h_fd", h, h_fd, bound_fd);
  check("k_fd", k, k_fd, bound_fd);
  check("phi order 5", phi5, phi, bound_exact);
  check("h without cumulants", part(run_cumulants<D, 5>(c, hi, V, nA, 0, {}), lo.fifth_mean_pair(0), nAA), h, bound_exact);
}

template <class D>
void check_both_routes(const vector_case<D>& c, std::uint64_t seed) {
  check_cumulants(c, seed, 2);                     // the pairs of directions
  check_cumulants(c, seed + 1, c.model.view.R + 1);  // the pairs of predictors
}

}  // namespace

TEST_CASE("vector_cumulants: mvgaussian1") { check_both_routes(make_model_mvgaussian1(), 2026122371ULL); }
TEST_CASE("vector_cumulants: mvgaussian2") { check_both_routes(make_model_mvgaussian2(), 2026122373ULL); }
TEST_CASE("vector_cumulants: mvstudent_t1") { check_both_routes(make_model_mvstudent_t1(), 2026122375ULL); }
TEST_CASE("vector_cumulants: missing components") {
  check_cumulants(with_missing(make_model_mvgaussian1()), 2026122379ULL, 2);
  check_cumulants(with_missing(make_model_mvgaussian2()), 2026122380ULL, 2);
  check_cumulants(with_missing(make_model_mvstudent_t1()), 2026122381ULL, 2);
}
TEST_CASE("vector_cumulants: dirichlet") { check_both_routes(make_model_dirichlet(), 2026122377ULL); }
