// The quantities of the law of a unit (engine/unit_law_operations.hpp) against tests/data/reference/engine_unit_law.csv,
// made from the definition of each law by tools/reference/engine_unit_law.py.
#pragma once

#include <doctest/doctest.h>

#include <laplace/engine/unit_law_operations.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace unit_law_test {

namespace le = laplace::engine;
namespace ld = laplace::distrib;

inline constexpr double inf = std::numeric_limits<double>::infinity();

// the rows of one law, in the order of the file
struct reference_rows {
  le::unit_law_rows units;
  std::vector<double> y, log_probability, moments;  // n, n x 4, n x 2
};

// the rows with a window (`windowed`), or those without, whose window is left empty
inline reference_rows read_reference(const std::string& law, int n_params, int n_data, bool windowed) {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_unit_law.csv");
  REQUIRE(f.good());
  reference_rows r;
  std::string line;
  std::getline(f, line);
  while (std::getline(f, line)) {
    std::vector<std::string> c;
    std::stringstream s(line);
    for (std::string x; std::getline(s, x, ',');) c.push_back(x);
    REQUIRE(c.size() == 18);
    if (c[0] != law) continue;
    const auto number = [&](int j) { return std::strtod(c[static_cast<std::size_t>(j)].c_str(), nullptr); };
    if ((number(9) > -inf || number(10) < inf) != windowed) continue;
    ++r.units.n_units;
    for (int j = 0; j < n_params; ++j) r.units.parameters.push_back(number(1 + j));
    if (n_data == 1) r.units.data.push_back(number(8));
    if (windowed) r.units.window.insert(r.units.window.end(), {number(9), number(10)});
    r.y.push_back(number(11));
    for (int j = 0; j < 4; ++j) r.log_probability.push_back(number(12 + j));
    for (int j = 0; j < 2; ++j) r.moments.push_back(number(16 + j));
  }
  return r;
}

// the same units with a window open on both sides
inline le::unit_law_rows with_open_windows(le::unit_law_rows u) {
  u.window.clear();
  for (int i = 0; i < u.n_units; ++i) u.window.insert(u.window.end(), {-inf, inf});
  return u;
}

inline bool same(double a, double b) { return a == b || (a != a && b != b); }

inline bool same(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](double x, double y) { return same(x, y); });
}

struct unit_law_bounds {
  double log_probability;  // error over max(1, |value|)
  double moment;           // relative to the scale: max(|mean|, sd) for the mean, the variance for the variance
  double quantile;         // error of F at the quantile, relative to the smaller of F and 1 - F
};

// Every quantity of the law on its reference rows, then the identities that need no reference.
template <class D>
void check_unit_law(const std::string& name, const D& law, const unit_law_bounds& bound) {
  const le::unit_law_operations& ops = le::unit_law_operations_on<D>();
  const le::row_distrib_instance instance = le::make_row_distrib_instance(law);
  double worst_log = 0.0, worst_moment = 0.0, worst_quantile = 0.0;
  int rows = 0;
  for (const bool windowed : {false, true}) {
    const reference_rows r = read_reference(name, D::n_params, ld::distrib_n_data<D>(), windowed);
    const int n = r.units.n_units;
    rows += n;
    if (n == 0) continue;

    const auto logs = ops.unit_log_probabilities(instance, r.units, r.y);
    REQUIRE(logs.size() == r.log_probability.size());
    for (std::size_t j = 0; j < logs.size(); ++j) {
      const double want = r.log_probability[j];
      INFO("name = ", name, ", r.y[j / 4] = ", r.y[j / 4], ", j % 4 = ", j % 4, ", want = ", want, ", logs[j] = ", logs[j]);
      if (std::isinf(want)) CHECK(logs[j] == want);
      else {
        REQUIRE(std::isfinite(logs[j]));
        // a logarithm near 0 is known through the probability of the other side
        worst_log = std::max(worst_log, std::fabs(logs[j] - want) / std::max(1.0, std::fabs(want)));
      }
    }

    const auto moments = ops.unit_means_and_variances(instance, r.units);
    REQUIRE(moments.size() == r.moments.size());
    for (int i = 0; i < n; ++i) {
      const std::size_t k = 2 * static_cast<std::size_t>(i);
      const double mean = r.moments[k], variance = r.moments[k + 1];
      INFO("name = ", name, ", i = ", i, ", mean = ", mean, ", variance = ", variance, ", moments[k] = ", moments[k], ", moments[k + 1] = ", moments[k + 1]);
      if (mean != mean) CHECK(moments[k] != moments[k]);
      else if (std::isinf(mean)) CHECK(moments[k] == mean);
      else {
        REQUIRE(std::isfinite(moments[k]));
        const double sd = std::isfinite(variance) ? std::sqrt(variance) : 0.0;
        worst_moment = std::max(worst_moment, std::fabs(moments[k] - mean) / std::max(std::fabs(mean), sd));
      }
      if (variance != variance) CHECK(moments[k + 1] != moments[k + 1]);
      else if (std::isinf(variance)) CHECK(moments[k + 1] == variance);
      else {
        REQUIRE(std::isfinite(moments[k + 1]));
        worst_moment = std::max(worst_moment, std::fabs(moments[k + 1] / variance - 1.0));
      }
    }

    // the quantile: of a point with mass, asked in the middle of its jump, the point itself; elsewhere F gives back p
    std::vector<double> p;
    std::vector<char> jump;
    for (int i = 0; i < n; ++i) {
      const std::size_t k = 4 * static_cast<std::size_t>(i);
      const double below = std::exp(r.log_probability[k]), at = std::exp(r.log_probability[k + 1]);
      jump.push_back(at - below > 1e-9 * at && at - below > 1e-12);
      p.push_back(jump.back() ? 0.5 * (below + at) : at);
    }
    const auto q = ops.unit_quantiles(instance, r.units, p);
    const auto back = ops.unit_log_probabilities(instance, r.units, q);
    for (int i = 0; i < n; ++i) {
      const double pi = p[static_cast<std::size_t>(i)], qi = q[static_cast<std::size_t>(i)];
      INFO("name = ", name, ", i = ", i, ", pi = ", pi, ", qi = ", qi, ", r.y[static_cast<std::size_t>(i)] = ", r.y[static_cast<std::size_t>(i)]);
      if (jump[static_cast<std::size_t>(i)]) CHECK(qi == r.y[static_cast<std::size_t>(i)]);
      else if (D::kind == ld::distrib_kind::continuous && pi > 0.0 && pi < 1.0) {
        const double fi = std::exp(back[4 * static_cast<std::size_t>(i) + 1]);
        REQUIRE(std::isfinite(qi));
        REQUIRE(std::isfinite(fi));
        worst_quantile = std::max(worst_quantile, std::fabs(fi - pi) / std::min(pi, 1.0 - pi));
      }
    }

    // a window open on both sides is no window, to the last bit
    if (!windowed && ops.abilities().window) {
      const le::unit_law_rows open = with_open_windows(r.units);
      CHECK(same(ops.unit_log_probabilities(instance, open, r.y), logs));
      CHECK(same(ops.unit_means_and_variances(instance, open), moments));
      CHECK(same(ops.unit_quantiles(instance, open, p), q));
    }

    // the draws lie where the law has them, and do not depend on how the units are divided
    const auto all = ops.unit_draws(instance, r.units, 7, 100);
    REQUIRE(all.size() == static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
      const std::size_t k = static_cast<std::size_t>(i);
      le::unit_law_rows one;
      one.n_units = 1;
      const auto part = [&](const std::vector<double>& v, int columns) {
        const auto from = v.begin() + static_cast<std::ptrdiff_t>(k) * columns;
        return v.empty() ? std::vector<double>{} : std::vector<double>(from, from + columns);
      };
      one.parameters = part(r.units.parameters, D::n_params);
      one.data = part(r.units.data, ld::distrib_n_data<D>());
      one.window = part(r.units.window, 2);
      INFO("name = ", name, ", i = ", i, ", all[k] = ", all[k]);
      CHECK(ops.unit_draws(instance, one, 7, 100 + k)[0] == all[k]);
      CHECK(std::isfinite(all[k]));
      if (windowed) CHECK((all[k] > r.units.window[2 * k] && all[k] <= r.units.window[2 * k + 1]));
    }

    // a unit with a NaN gives NaN, and the others do not change
    le::unit_law_rows broken = r.units;
    broken.parameters[0] = std::numeric_limits<double>::quiet_NaN();
    auto expected = logs;
    std::fill(expected.begin(), expected.begin() + 4, broken.parameters[0]);
    CHECK(same(ops.unit_log_probabilities(instance, broken, r.y), expected));
    CHECK(ops.unit_quantiles(instance, broken, p)[0] != ops.unit_quantiles(instance, broken, p)[0]);
    CHECK(ops.unit_draws(instance, broken, 7, 100)[0] != ops.unit_draws(instance, broken, 7, 100)[0]);
  }
  REQUIRE(rows > 0);
  MESSAGE(name << ": log probability " << worst_log << ", moments " << worst_moment << ", quantile " << worst_quantile);
  CHECK(worst_log <= bound.log_probability);
  CHECK(worst_moment <= bound.moment);
  CHECK(worst_quantile <= bound.quantile);
}

}  // namespace unit_law_test
