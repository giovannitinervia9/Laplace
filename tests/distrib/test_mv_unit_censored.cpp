// Units of a multivariate Gaussian with censored components, by covariance and by precision.
#include "mv_unit_missing_common.hpp"

#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mv_censored.hpp>

namespace {
namespace mt = mv_unit_missing_test;
namespace ld = laplace::distrib;
using mv_unit_test::Case;
using mv_unit_test::log_chol;
using mv_unit_test::Outputs;
using Cov = ld::mv_censored_distrib<ld::mvgaussian1_distrib<log_chol>>;
using Prec = ld::mv_censored_distrib<ld::mvgaussian2_distrib<log_chol>>;

const double inf = std::numeric_limits<double>::infinity();
const double nan_ = std::numeric_limits<double>::quiet_NaN();

// Where the errors on the card are larger, 1.5 times those.
// value, gradient, Hessian, c3, C, n in units of 2^-52 of the largest entry: 3 times the largest errors measured with gcc
constexpr double bound_cov[6] = {4.2, 130, 2500, 45000, 44000, 9.2e5};
constexpr double bound_prec[6] = {8.1, 240, 3500, 5.1e5, 1.5e6, 1.3e8};
constexpr double bound_cov_near[6] = {15, 91, 6500, 5.6e5, 7.7e5, 1.6e8};
constexpr double bound_prec_near[6] = {17, 180, 50000, 7.3e6, 2.0e7, 9.1e9};
constexpr double bound_cov_far[6] = {1.9, 140, 2100, 7.3e4, 7.0e4, 4.4e6};
constexpr double bound_prec_far[6] = {1.9, 100, 3200, 1.9e5, 7.5e4, 3.9e6};

template <class C>
C make_law(int d) {
  return C(typename C::uncensored_type{log_chol(d)});
}

template <class C>
void check_reference(const char* law, const char* form, const char* label, const double bound[6]) {
  std::map<int, std::vector<Case>> by_d;
  for (const Case& c :
       mv_unit_test::read_cases(std::string(LAPLACE_REFERENCE_DIR) + "/mv_unit_censored.csv", law, form))
    by_d[c.d].push_back(c);
  REQUIRE(!by_d.empty());
  double w[6] = {};
  for (const auto& [d, cs] : by_d) {
    const ld::mv_unit_kernel<C> k(make_law<C>(d));
    Outputs out;
    bool guard = false;
    mv_unit_test::evaluate_cases(k, cs, d, cs[0].A, out, guard);
    CHECK(guard);
    for (std::size_t i = 0; i < cs.size(); ++i) {
      double e[6] = {};
      mt::worst_errors(out, i, cs[i], k.param_size(), e);
      if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr)
        std::printf("%s d %d case %zu: value %.3g d1 %.3g d2 %.3g c3 %.3g C %.3g n %.3g\n", label, d, i, e[0], e[1], e[2],
                    e[3], e[4], e[5]);
      for (int q = 0; q < 6; ++q) w[q] = std::fmax(w[q], e[q]);
    }
  }
  for (int k = 0; k < 6; ++k) CHECK_MESSAGE(w[k] <= bound[k], std::string(label) << " output " << k << ": " << w[k]);
}

// Records with every component observed against the kernel of the uncensored law: the same bits.
template <class C>
void check_all_observed() {
  using D = typename C::uncensored_type;
  std::mt19937_64 rng(20261226);
  auto cs = mv_unit_test::make_elliptical_cases(3, 2, 3, false, rng);
  Outputs plain, cens;
  bool g1 = false, g2 = false;
  mv_unit_test::evaluate_cases(ld::mv_unit_kernel<D>(D{log_chol(3)}), cs, 3, 2, plain, g1);
  for (Case& c : cs) {
    const std::vector<double> y = c.y;
    c.y.insert(c.y.end(), y.begin(), y.end());
  }
  mv_unit_test::evaluate_cases(ld::mv_unit_kernel<C>(make_law<C>(3)), cs, 3, 2, cens, g2);
  CHECK(g1);
  CHECK(g2);
  CHECK(plain.value == cens.value);
  CHECK(plain.d1 == cens.d1);
  CHECK(plain.d2 == cens.d2);
  CHECK(plain.c3 == cens.c3);
  CHECK(plain.C == cens.C);
  CHECK(plain.n == cens.n);
}

// One component: the value and the gradient of the univariate censored Gaussian, sigma = exp(sign lambda).
template <class C>
double univariate_gap(double sign) {
  std::vector<Case> cs;
  const double ends[5][2] = {{-inf, -0.4}, {0.9, inf}, {-0.2, 0.7}, {-inf, -7.0}, {3.0, 3.1}};
  for (const auto& e : ends) {
    Case c;
    c.d = 1;
    c.A = 1;
    c.y = {e[0], e[1]};
    c.par = {0.3, sign * std::log(1.4)};
    c.M = {1, 0.2, 0.2, 1};
    c.xi = {1, 1};
    cs.push_back(c);
  }
  Outputs out;
  bool guard = false;
  mv_unit_test::evaluate_cases(ld::mv_unit_kernel<C>(make_law<C>(1)), cs, 1, 1, out, guard);
  CHECK(guard);
  double worst = 0.0;
  for (std::size_t i = 0; i < cs.size(); ++i) {
    const auto law = ld::censored_distrib<ld::gaussian1_distrib>{.parent = {0.3, 1.4}, .upper = cs[i].y[1]};
    const auto g = law.logpdf_d1(cs[i].y[0]);
    const double ref[2] = {g[0], sign * 1.4 * g[1]};
    const double v = law.logpdf(cs[i].y[0]);
    worst = std::fmax(worst, mv_unit_test::normwise_ulp(&out.value[i], &v, 1));
    worst = std::fmax(worst, mv_unit_test::normwise_ulp(out.d1[i].data(), ref, 2));
  }
  return worst;
}

// Records that are not valid give NaN; a unit whose components are all missing gives exact zeros.
template <class C>
void check_records_of_unit() {
  const std::vector<std::vector<double>> records = {
      {nan_, 0.0, 1.0, 1.0, 0.0, 1.0},   // NaN lower end, finite upper one
      {2.0, 0.0, 1.0, 1.0, 0.0, 1.0},    // lower above upper
      {inf, 0.0, 1.0, inf, 0.0, 1.0},    // both ends infinite
      {0.0, 0.0, 1.0, nan_, 0.0, 1.0},   // NaN upper end
      {nan_, -inf, nan_, nan_, inf, inf}};
  std::mt19937_64 rng(20261227);
  auto cs = mv_unit_test::make_elliptical_cases(3, 1, 1, false, rng);
  cs.resize(1);
  while (cs.size() < records.size()) cs.push_back(cs[0]);
  for (std::size_t i = 0; i < cs.size(); ++i) cs[i].y = records[i];
  Outputs out;
  bool guard = false;
  mv_unit_test::evaluate_cases(ld::mv_unit_kernel<C>(make_law<C>(3)), cs, 3, 1, out, guard);
  CHECK(guard);
  for (int i = 0; i < 4; ++i) {
    CHECK(std::isnan(out.value[i]));
    CHECK(std::isnan(out.d1[i][0]));
  }
  CHECK(out.value[4] == 0.0);
  for (double t : out.d1[4]) CHECK(t == 0.0);
  for (double t : out.d2[4]) CHECK(t == 0.0);
}

template <class C>
void check_triples(const char* law, const char* form, const char* label, double b4, double b5) {
  mv_unit_triples_test::run_triples_check<C>(law, form, label, b4, b5, [](int d, int) { return make_law<C>(d); },
                                             "/mv_unit_triples_censored.csv");
}
}  // namespace

TEST_CASE("mv_unit censored: orders 0 to 4 against mpmath, on both sides of the switch of the routes") {
  check_reference<Cov>("gaussian", "cov", "censored cov", bound_cov);
  check_reference<Prec>("gaussian", "prec", "censored prec", bound_prec);
}

TEST_CASE("mv_unit censored: orders 0 to 4 against mpmath, censored components with correlations from 0.98 to 0.999") {
  check_reference<Cov>("near_singular", "cov", "near-singular cov", bound_cov_near);
  check_reference<Prec>("near_singular", "prec", "near-singular prec", bound_prec_near);
}

TEST_CASE("mv_unit censored: orders 0 to 4 against mpmath, three censored components near log Pr = -50") {
  check_reference<Cov>("far_tail", "cov", "far-tail cov", bound_cov_far);
  check_reference<Prec>("far_tail", "prec", "far-tail prec", bound_prec_far);
}

TEST_CASE("mv_unit censored: orders 4 and 5 along triples, with links, against mpmath") {
  check_triples<Cov>("gaussian", "cov", "censored cov", 4.6e6, 8.4e7);
  check_triples<Prec>("gaussian", "prec", "censored prec", 6.2e5, 7.8e6);
  check_triples<Cov>("near_singular", "cov", "near-singular cov", 8100, 1.5e7);
  check_triples<Prec>("near_singular", "prec", "near-singular prec", 2.1e6, 2.5e8);
  check_triples<Cov>("far_tail", "cov", "far-tail cov", 6.1e6, 2.6e8);
  check_triples<Prec>("far_tail", "prec", "far-tail prec", 4.9e6, 3.0e8);
}

TEST_CASE("mv_unit censored: observed components only, one component, records that are not valid") {
  check_all_observed<Cov>();
  check_all_observed<Prec>();
  const double u1 = univariate_gap<Cov>(1.0), u2 = univariate_gap<Prec>(-1.0);
  INFO(u1, " ", u2);
  CHECK(u1 <= 20);
  CHECK(u2 <= 20);
  check_records_of_unit<Cov>();
  check_records_of_unit<Prec>();
}

TEST_CASE("mv_unit censored: the records refused on the host") {
  const Cov law = make_law<Cov>(4);
  auto message = [&](const std::vector<double>& r, int size = 8) {
    try {
      law.check_records(static_cast<int>(r.size()) / size, size, r.data(), nullptr);
    } catch (const std::invalid_argument& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  const std::vector<double> ok = {0, 1, 2, 3, 0, 1, 2, 3};
  auto with = [&](std::vector<double> r) {
    std::vector<double> s = ok;
    s.insert(s.end(), r.begin(), r.end());
    return s;
  };
  CHECK(message(with({-inf, 1, nan_, 0, 0, inf, nan_, 1})) == "");
  CHECK(message(with({0, 1, nan_, 0, 0, 1, 5, 1})).find("unit 1, component 2: the lower end is NaN") != std::string::npos);
  CHECK(message(with({0, 1, 0, 0, 0, nan_, 5, 1})).find("unit 1, component 1: the upper end is NaN") != std::string::npos);
  CHECK(message(with({0, 1, 0, 3, 0, 1, 5, 1})).find("unit 1, component 3: the lower end is above") != std::string::npos);
  CHECK(message(with({inf, 1, 0, 0, inf, 1, 5, 1})).find("component 0: both ends") != std::string::npos);
  CHECK(message(with({0, 0, 0, 0, 1, 1, 1, 1})).find("unit 1 has 4 censored components") != std::string::npos);
  CHECK(message({0, 1, -inf, 0, 0, 1, inf, 1, 0, 1, nan_, 0, 0, 1, nan_, 1}).find("component 2 is missing in every unit") !=
        std::string::npos);
  CHECK(message({0, 1, 2, 3}, 4).find("needs 4 lower ends") != std::string::npos);
  CHECK_FALSE(ld::mv_unit_has_expected_info<Cov>);
}
