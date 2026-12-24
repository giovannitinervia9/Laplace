// multinomial_distrib with size = 0, where each unit has as many trials as its counts sum to: units of 1, 3, 50 and 0
// trials under one law, against mpmath references of the log-mass and against the law that is given the number.
#include "mv_unit_common.hpp"
#include "mv_unit_triples_common.hpp"

#include <laplace/distrib/multinomial.hpp>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace multinomial_trials_test {

using law_t = laplace::distrib::multinomial_distrib;
using mv_unit_test::Case;
using mv_unit_test::Outputs;

// Three times the errors measured on gcc (the same with 1 to 12 threads), at least 4, in units of 2^-52 of the largest
// entry of the output: value, d1, d2, c3, C, n; then orders 4 and 5 along triples, and the expected information.
constexpr double bound_kernel[6] = {8, 4, 5, 4, 4, 9};
constexpr double bound_blocks[6] = {8, 4, 4, 5, 5, 7};
constexpr double bound_d4 = 65;
constexpr double bound_d5 = 100;
constexpr double bound_info = 4;

std::string reference(const char* file) { return std::string(LAPLACE_REFERENCE_DIR) + file; }

double total(const std::vector<double>& y) {
  double s = 0.0;
  for (double v : y) s += v;
  return s;
}

// The expected information of one unit, through the function that sees its counts or the one that does not.
std::vector<double> information(const law_t& law, const Case& cs, bool with_counts) {
  const int P = law.dim() - 1;
  Kokkos::View<double*> y("y", cs.y.size()), par("par", P), I("I", P * P);
  Kokkos::View<double*> w("w", laplace::distrib::mv_unit_expected_info_scratch_size(law));
  auto hy = Kokkos::create_mirror_view(y);
  auto hp = Kokkos::create_mirror_view(par);
  for (std::size_t j = 0; j < cs.y.size(); ++j) hy(j) = cs.y[j];
  for (int p = 0; p < P; ++p) hp(p) = cs.par[p];
  Kokkos::deep_copy(y, hy);
  Kokkos::deep_copy(par, hp);
  Kokkos::parallel_for(
      "multinomial_trials_information", 1, KOKKOS_LAMBDA(int) {
        if (with_counts)
          laplace::distrib::mv_unit_expected_info(law, y.data(), par.data(), I.data(), w.data());
        else
          laplace::distrib::mv_unit_expected_info(law, par.data(), I.data(), w.data());
      });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), I);
  return std::vector<double>(h.data(), h.data() + P * P);
}

// Draws of units 0 to n - 1, unit i with trials(i) = i % 7 given as an argument or as the size of its law.
struct draws {
  bool as_argument;
  Kokkos::View<double[2]> x;
  Kokkos::View<double**, Kokkos::LayoutRight> y;
  KOKKOS_INLINE_FUNCTION void operator()(int i) const {
    const double n = i % 7;
    if (as_argument)
      law_t(3, 0.0).rng({}, x.data(), 7u, std::uint64_t(i), n, &y(i, 0));
    else
      law_t(3, n).rng({}, x.data(), 7u, std::uint64_t(i), &y(i, 0));
  }
};

std::vector<double> draw(bool as_argument, int n) {
  Kokkos::View<double[2]> x("x");
  auto hx = Kokkos::create_mirror_view(x);
  hx(0) = 0.3, hx(1) = -0.2;
  Kokkos::deep_copy(x, hx);
  Kokkos::View<double**, Kokkos::LayoutRight> y("y", n, 3);
  Kokkos::parallel_for("multinomial_trials_draws", n, draws{as_argument, x, y});
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
  return std::vector<double>(h.data(), h.data() + 3 * n);
}

}  // namespace multinomial_trials_test

using namespace multinomial_trials_test;

TEST_CASE("multinomial with the trials of each unit: derivatives to order 4 against mpmath") {
  mv_unit_test::run_mpmath_check<law_t>("mv_unit_trials.csv", "multinomial", "mean", "multinomial trials", bound_kernel,
                                        bound_blocks, [](int c, const std::vector<double>&) { return law_t(c, 0.0); });
}

TEST_CASE("multinomial with the trials of each unit: orders 4 and 5 along triples against mpmath") {
  mv_unit_triples_test::run_triples_check<law_t>(
      "multinomial", "mean", "multinomial trials", bound_d4, bound_d5, [](int c, int) { return law_t(c, 0.0); },
      "/mv_unit_trials_triples.csv");
}

TEST_CASE("multinomial with the trials of each unit: the same bits as the law that is given the number") {
  for (const Case& cs : mv_unit_test::read_cases(reference("/mv_unit_trials.csv"), "multinomial", "mean")) {
    const double n = total(cs.y);
    if (n == 0.0) continue;
    Outputs a, b;
    bool guard = false;
    mv_unit_test::evaluate_cases(laplace::distrib::mv_unit_kernel<law_t>(law_t(cs.d, n)), {cs}, cs.d, cs.A, a, guard);
    mv_unit_test::evaluate_cases(laplace::distrib::mv_unit_kernel<law_t>(law_t(cs.d, 0.0)), {cs}, cs.d, cs.A, b, guard);
    CHECK(a.value == b.value);
    CHECK(a.d1 == b.d1);
    CHECK(a.d2 == b.d2);
    CHECK(a.c3 == b.c3);
    CHECK(a.C == b.C);
    CHECK(a.n == b.n);
    CHECK(information(law_t(cs.d, n), cs, false) == information(law_t(cs.d, 0.0), cs, true));
  }
  for (mv_unit_triples_test::Case cs :
       mv_unit_triples_test::read_cases(reference("/mv_unit_trials_triples.csv"), "multinomial", "mean")) {
    const double n = total(cs.y);
    if (n == 0.0) continue;
    for (int order : {4, 5}) {
      std::vector<std::vector<double>> a, b;
      bool guard = false;
      mv_unit_triples_test::evaluate_triples(law_t(cs.d, n), {cs}, false, order, 2, 0, a, guard);
      mv_unit_triples_test::evaluate_triples(law_t(cs.d, 0.0), {cs}, false, order, 2, 0, b, guard);
      CHECK(a == b);
    }
  }
}

TEST_CASE("multinomial with the trials of each unit: expected information") {
  // given the number of trials the second derivatives do not depend on the counts, so their mpmath values are the
  // reference
  double worst = 0.0;
  for (const Case& cs : mv_unit_test::read_cases(reference("/mv_unit_trials.csv"), "multinomial", "mean")) {
    std::vector<double> ref = mv_unit_test::unpack_sym(cs.d2, cs.d - 1);
    for (double& v : ref) v = -v;
    const std::vector<double> got = information(law_t(cs.d, 0.0), cs, true);
    worst = std::fmax(worst, mv_unit_test::normwise_ulp(got.data(), ref.data(), int(ref.size())));
    if (total(cs.y) == 0.0)
      for (double v : got) CHECK(v == 0.0);
    // without the counts the number of trials is not known
    for (double v : information(law_t(cs.d, 0.0), cs, false)) CHECK(std::isnan(v));
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) std::printf("multinomial trials information | %.3g\n", worst);
  CHECK_MESSAGE(worst <= bound_info, "expected information: " << worst << " ulp");
}

TEST_CASE("multinomial with the trials of each unit: support, moments, draws and start") {
  const law_t own(3, 0.0), five(3, 5.0);
  const std::vector<double> x = {0.3, -0.2}, zero = {0, 0, 0}, y5 = {1, 4, 0}, y6 = {1, 4, 1};
  CHECK(own.in_support(y5.data()));
  CHECK(own.in_support(y6.data()));
  CHECK(own.in_support(zero.data()));
  CHECK(five.in_support(y5.data()));
  CHECK(!five.in_support(y6.data()));
  CHECK(!five.in_support(zero.data()));
  for (const std::vector<double>& y : std::vector<std::vector<double>>{
           {1.5, 2, 0}, {-1, 2, 0}, {INFINITY, 0, 0}, {std::nan(""), 1, 0}}) {
    CHECK(!own.in_support(y.data()));
    CHECK(own.logpmf({}, y.data(), x.data()) == -INFINITY);
  }
  CHECK(own.logpmf({}, zero.data(), x.data()) == 0.0);

  std::vector<double> mean(3), cov(6), w(3), y(3);
  own.mean(nullptr, x.data(), mean.data());
  own.covariance(nullptr, x.data(), cov.data(), w.data());
  own.rng({}, x.data(), 1u, 1u, y.data());
  for (double v : mean) CHECK(std::isnan(v));
  for (double v : cov) CHECK(std::isnan(v));
  for (double v : y) CHECK(std::isnan(v));

  constexpr int n = 700;
  const std::vector<double> given = draw(true, n), fixed = draw(false, n);
  for (int i = 0; i < n; ++i) {
    CHECK(given[3 * i] + given[3 * i + 1] + given[3 * i + 2] == i % 7);
    if (i % 7 == 0) continue;  // a law of size 0 does not draw
    for (int j = 0; j < 3; ++j) CHECK(given[3 * i + j] == fixed[3 * i + j]);
  }

  // the start: the log-ratios of the pooled counts, whatever the numbers of trials
  const std::vector<double> sample = {1, 4, 0, 10, 20, 5, 0, 0, 0, 2, 0, 1};
  double start[2];
  own.start_value(laplace::distrib::summarize_mv_sample(sample.data(), 4, 3), nullptr, start);
  CHECK(std::fabs(start[0] - std::log(13.0 / 6.0)) <= 1e-15);
  CHECK(std::fabs(start[1] - std::log(24.0 / 6.0)) <= 1e-15);
}
