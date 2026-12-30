// Second, third and fourth derivatives of the log-density of a subject from given points against mpmath
// (tools/reference/engine_break_point_points_second.py).

#include "break_point_positions_cases.hpp"

#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/engine/break_point_weighted_points_second.hpp>
#include <laplace/engine/break_point_weighted_points_fourth.hpp>
#include <laplace/pdmat/diagonal.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include <Kokkos_Core.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lpd = laplace::pdmat;
namespace lpen = laplace::penalty;

namespace break_point_points_second_test {

using namespace break_point_positions_test;

constexpr double bound = 1e-14;  // relative to the largest second derivative; 6.4e-16 measured
constexpr double bound_fourth = 1e-13;  // 1.2e-14 measured, in the same design
constexpr double bound_third = 1e-13;  // 1.7e-14 measured, where terms larger than the sum cancel

struct count_rows {  // Poisson, the logarithm of the mean
  const double* y;
  double operator()(int j, const double* eta, double* d) const {
    const double mu = std::exp(eta[0]);
    if (d != nullptr) d[0] = y[j] - mu, d[1] = -mu;
    return y[j] * eta[0] - mu - std::lgamma(y[j] + 1.0);
  }
  void third(int j, const double* eta, double* d, double* d3) const {
    (void)(*this)(j, eta, d);
    d3[0] = d[1];
  }
  void fourth(int j, const double* eta, double* d, double* d3, double* d4) const {
    third(j, eta, d, d3);
    d4[0] = d[1];
  }
};
struct scale_rows {  // Gaussian, the mean and the logarithm of the standard deviation
  const double* y;
  double operator()(int j, const double* eta, double* d) const {
    const double r = y[j] - eta[0], e = std::exp(-2.0 * eta[1]);
    if (d != nullptr) d[0] = r * e, d[1] = r * r * e - 1.0, d[2] = -e, d[3] = -2.0 * r * e, d[4] = -2.0 * r * r * e;
    return -0.5 * (r * r * e + std::log(2.0 * Kokkos::numbers::pi)) - eta[1];
  }
  void third(int j, const double* eta, double* d, double* d3) const {
    (void)(*this)(j, eta, d);
    const double r = y[j] - eta[0], e = std::exp(-2.0 * eta[1]);
    const double by_log_sd[4] = {0.0, 2.0 * e, 4.0 * r * e, 4.0 * r * r * e};  // by the number of derivatives in it
    for (int a = 0; a < 8; ++a) d3[a] = by_log_sd[(a & 1) + (a >> 1 & 1) + (a >> 2)];
  }
  void fourth(int j, const double* eta, double* d, double* d3, double* d4) const {
    third(j, eta, d, d3);
    const double r = y[j] - eta[0], e = std::exp(-2.0 * eta[1]);
    const double by_log_sd[5] = {0.0, 0.0, -4.0 * e, -8.0 * r * e, -8.0 * r * r * e};
    for (int a = 0; a < 16; ++a) d4[a] = by_log_sd[(a & 1) + (a >> 1 & 1) + (a >> 2 & 1) + (a >> 3)];
  }
};

template <class Rows>
void check(const std::string& name, const fields& f) {
  const numbers &z = f.at("z"), &shift = f.at("shift"), &log_g = f.at("log_g"), &log_sd = f.at("log_sd");
  const int n = static_cast<int>(z.size()), D = static_cast<int>(shift.size()), N = static_cast<int>(log_g.size());
  const int L = static_cast<int>(log_sd.size()), R = static_cast<int>(f.at("offset").size()) / n;
  const auto fixed = std::make_unique<bool[]>(static_cast<std::size_t>(D));
  for (int i = 0; i < D; ++i) fixed[static_cast<std::size_t>(i)] = f.at("fixed")[static_cast<std::size_t>(i)] != 0.0;
  std::vector<le::break_point_set> sets;
  for (std::size_t m = 0; m < f.at("kinds").size(); ++m)
    sets.push_back({static_cast<le::break_point_kind>(static_cast<int>(f.at("kinds")[m])), static_cast<int>(f.at("counts")[m]), static_cast<int>(m) % R, z.data()});
  le::break_point_design s;
  s.n_predictors = R;
  s.n_effects = 1;
  s.n_rows = n;
  s.n_sets = static_cast<int>(sets.size());
  s.sets = sets.data();
  s.x = f.at("x").data();
  s.offset = f.at("offset").data();
  s.shift = shift.data();
  s.fixed = L < D ? fixed.get() : nullptr;
  using normal = ld::mvgaussian1_distrib<lpd::diagonal_pdmat>;
  lpen::distrib_penalty<normal> law{normal(lpd::diagonal_pdmat(L))};
  numbers state(static_cast<std::size_t>(law.state_size() + law.scratch_size()));
  const auto st = law.theta_state(log_sd.data(), state.data());
  const Rows rows{f.at("y").data()};
  const int m = static_cast<int>(f.at("along_shift").size()) / D;
  const le::break_point_points_directions along{m, f.at("along_offset").data(), f.at("along_shift").data(), f.at("along_theta").data()};
  numbers second(f.at("second").size()), d_theta(static_cast<std::size_t>(law.theta_size()));
  numbers work(le::break_point_points_second_work_size(s, law, N, m));
  const auto r = le::break_point_points_log_density_second(s, rows, law, st, N, f.at("points").data(), log_g.data(), along, d_theta.data(),
                                                           second.data(), work.data());
  double largest = 0.0, error = 0.0;
  for (const double v : f.at("second")) largest = std::max(largest, std::abs(v));
  for (std::size_t i = 0; i < second.size(); ++i) {
    const double e = std::abs(second[i] - f.at("second")[i]) / largest;
    if (!(e <= error)) error = e;
  }
  const double value = std::abs(r.log_density - f.at("value")[0]);
  MESSAGE("MEASURE " << name << " value " << value << " second " << error << " of " << largest);
  CHECK(value < 1e-12);
  CHECK(error < bound);

  const int twice = static_cast<int>(f.at("twice_shift").size()) / D;
  const le::break_point_points_directions r_k{twice, f.at("twice_offset").data(), f.at("twice_shift").data(), nullptr};
  numbers d_offset(static_cast<std::size_t>(n * R)), d_shift(static_cast<std::size_t>(D));
  work.assign(le::break_point_points_third_work_size(s, law, N, twice), 0.0);
  const auto t = le::break_point_points_log_density_third(s, rows, law, st, N, f.at("points").data(), log_g.data(), r_k, d_offset.data(),
                                                          d_shift.data(), d_theta.data(), work.data());
  CHECK(t.log_density == r.log_density);
  largest = error = 0.0;
  for (const double v : f.at("third")) largest = std::max(largest, std::abs(v));
  for (std::size_t a = 0; a < f.at("third").size(); ++a) {
    double v = -f.at("third")[a];
    for (const auto& [move, d] : {std::pair{along.offset, &d_offset}, {along.shift, &d_shift}, {along.theta, &d_theta}})
      for (std::size_t i = 0; i < d->size(); ++i) v += move[a * d->size() + i] * (*d)[i];
    if (!(std::abs(v) / largest <= error)) error = std::abs(v) / largest;
  }
  MESSAGE("MEASURE " << name << " third " << error << " of " << largest);
  CHECK(error < bound_third);

  const std::size_t M = static_cast<std::size_t>(m), K = static_cast<std::size_t>(twice), pairs = K * (K + 1) / 2;
  numbers first(M), third(M * pairs), fourth(M * (M + 1) / 2);
  work.assign(le::break_point_points_fourth_work_size(s, law, N, m, twice), 0.0);
  const auto q = le::break_point_points_log_density_fourth(s, rows, law, st, N, f.at("points").data(), log_g.data(), along, r_k,
                                                           f.at("star").data(), {first.data(), third.data(), fourth.data()}, work.data());
  CHECK(q.log_density == r.log_density);
  const auto compare = [&](const std::string& what, const numbers& got, const numbers& expected) {
    REQUIRE(got.size() == expected.size());
    largest = error = 0.0;
    for (const double v : expected) largest = std::max(largest, std::abs(v));
    for (std::size_t i = 0; i < got.size(); ++i)
      if (!(std::abs(got[i] - expected[i]) / largest <= error)) error = std::abs(got[i] - expected[i]) / largest;
    MESSAGE("MEASURE " << name << " " << what << " " << error << " of " << largest);
    CHECK(error < bound_fourth);
  };
  compare("third in pairs", third, f.at("third_pairs"));
  compare("fourth", fourth, f.at("fourth"));
  // The sum of the third derivatives twice along each, once more, now less the second ones along star.
  numbers less = f.at("third"), second_along(M);
  for (std::size_t a = 0; a < M; ++a) {
    double sum = first[a];
    for (std::size_t k = 0; k < K; ++k) sum += f.at("star")[k] * f.at("second_along")[a * K + k];
    second_along[a] = sum;
  }
  compare("first", second_along, less);
}

}  // namespace break_point_points_second_test

using namespace break_point_points_second_test;

TEST_CASE("break_point_weighted_points: derivatives of orders 2, 3 and 4 at given points against mpmath") {
  const auto cases = read_cases("engine_break_point_points_second.csv");
  REQUIRE(cases.size() == 5);
  for (const auto& [name, f] : cases) {
    if (f.at("offset").size() == f.at("z").size())
      check<count_rows>(name, f);
    else
      check<scale_rows>(name, f);
  }
}
