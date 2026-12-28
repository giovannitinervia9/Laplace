// Parameter derivatives of the unit law operations against engine_unit_law_derivatives.csv
// and fourth-order central differences of the quantities themselves.
#pragma once

#include "unit_law_common.hpp"

#include <cstring>

namespace unit_law_test {

// the reference derivative rows of one law, grouped by cell (one entry per unit, P derivatives per quantity)
struct derivative_reference_rows {
  le::unit_law_rows units;
  std::vector<double> y, probability;
  std::vector<double> d_cdf, d_quantile, d_mean, d_variance;  // n x P each
};

inline derivative_reference_rows read_derivative_reference(const std::string& law, int n_params, int n_data, bool windowed) {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_unit_law_derivatives.csv");
  REQUIRE(f.good());
  derivative_reference_rows r;
  std::string line;
  std::getline(f, line);
  int expected_j = 0;
  bool keep = false;
  while (std::getline(f, line)) {
    std::vector<std::string> c;
    std::stringstream s(line);
    for (std::string x; std::getline(s, x, ',');) c.push_back(x);
    REQUIRE(c.size() == 18);
    if (c[0] != law) continue;
    const auto number = [&](int col) { return std::strtod(c[static_cast<std::size_t>(col)].c_str(), nullptr); };
    const int j = std::atoi(c[13].c_str());
    if (j == 0) {
      keep = (number(9) > -inf || number(10) < inf) == windowed;
      expected_j = 0;
      if (keep) {
        ++r.units.n_units;
        for (int k = 0; k < n_params; ++k) r.units.parameters.push_back(number(1 + k));
        if (n_data == 1) r.units.data.push_back(number(8));
        if (windowed) r.units.window.insert(r.units.window.end(), {number(9), number(10)});
        r.y.push_back(number(11));
        r.probability.push_back(number(12));
      }
    }
    if (!keep) continue;
    REQUIRE(j == expected_j);
    ++expected_j;
    r.d_cdf.push_back(number(14));
    r.d_quantile.push_back(number(15));
    r.d_mean.push_back(number(16));
    r.d_variance.push_back(number(17));
  }
  return r;
}

// step size for fourth-order central differences; avoids crossing 1 or 2 for parameters named nu
template <class D>
inline double difference_step(int j, double p) {
  double h = p == 0.0 ? 1e-3 : 1e-3 * std::min(std::fabs(p), 1.0);
  if (std::strcmp(D::params[j].name, "nu") == 0) {
    if (p != 2.0 && h > 0.01 * std::fabs(p - 2.0)) h = 0.01 * std::fabs(p - 2.0);
    if (p != 1.0 && h > 0.01 * std::fabs(p - 1.0)) h = 0.01 * std::fabs(p - 1.0);
  }
  return h;
}

template <class D>
inline bool is_atom_point(const D& law, double y) {
  for (int a = 0; a < ld::distrib_n_atoms<D>(); ++a)
    if (y == ld::distrib_atom_point(law, a)) return true;
  return false;
}

// Parameter derivatives of F, quantiles, mean and variance against mpmath references,
// fourth-order central differences, NaN propagation, and open windows.
template <class D>
void check_unit_law_derivatives(const std::string& name, const D& law, double reference_bound, double difference_bound) {
  constexpr int P = D::n_params;
  const le::unit_law_operations& ops = le::unit_law_operations_on<D>();
  const le::row_distrib_instance instance = le::make_row_distrib_instance(law);
  double worst_ref = 0.0, worst_diff = 0.0;

  // (a) mpmath reference rows
  for (const bool windowed : {false, true}) {
    const derivative_reference_rows ref = read_derivative_reference(name, P, ld::distrib_n_data<D>(), windowed);
    const int n = ref.units.n_units;
    if (n == 0) continue;
    const auto df = ops.unit_probability_derivatives(instance, ref.units, ref.y);
    const auto dq = ops.unit_quantile_derivatives(instance, ref.units, ref.probability);
    const auto dm = ops.unit_mean_and_variance_derivatives(instance, ref.units);
    REQUIRE(df.size() == static_cast<std::size_t>(n * P));
    REQUIRE(dq.size() == static_cast<std::size_t>(n * P));
    REQUIRE(dm.size() == static_cast<std::size_t>(n * 2 * P));

    const auto check_ref_vec = [&](const char* what, int i, const double* got, const double* want) {
      double scale = 0.0;
      for (int j = 0; j < P; ++j)
        if (std::isfinite(want[j])) scale = std::max(scale, std::fabs(want[j]));
      for (int j = 0; j < P; ++j) {
        INFO("name = ", name, ", what = ", std::string(what), ", windowed = ", windowed, ", i = ", i, ", j = ", j,
             ", want = ", want[j], ", got = ", got[j]);
        if (std::isnan(want[j])) {
          CHECK(std::isnan(got[j]));
        } else {
          REQUIRE(std::isfinite(got[j]));
          const double denom = std::max(std::fabs(want[j]), 1e-3 * scale);
          const double err = denom > 0.0 ? std::fabs(got[j] - want[j]) / denom : std::fabs(got[j]);
          worst_ref = std::max(worst_ref, err);
        }
      }
    };
    for (int i = 0; i < n; ++i) {
      const auto off = static_cast<std::size_t>(i * P);
      const auto moff = static_cast<std::size_t>(i * 2 * P);
      check_ref_vec("d_cdf", i, df.data() + off, ref.d_cdf.data() + off);
      check_ref_vec("d_quantile", i, dq.data() + off, ref.d_quantile.data() + off);
      check_ref_vec("d_mean", i, dm.data() + moff, ref.d_mean.data() + off);
      check_ref_vec("d_variance", i, dm.data() + moff + P, ref.d_variance.data() + off);
    }
  }

  // (b) fourth-order central differences on all rows of read_reference, and (c) NaN and open windows
  int rows = 0;
  for (const bool windowed : {false, true}) {
    const reference_rows r = read_reference(name, P, ld::distrib_n_data<D>(), windowed);
    const int n = r.units.n_units;
    rows += n;
    if (n == 0) continue;

    const std::vector<double> p02(static_cast<std::size_t>(n), 0.2);
    const std::vector<double> p07(static_cast<std::size_t>(n), 0.7);
    const auto logs0 = ops.unit_log_probabilities(instance, r.units, r.y);
    const auto q02_0 = ops.unit_quantiles(instance, r.units, p02);
    const auto q07_0 = ops.unit_quantiles(instance, r.units, p07);
    const auto mom0 = ops.unit_means_and_variances(instance, r.units);

    const auto df = ops.unit_probability_derivatives(instance, r.units, r.y);
    const auto dq02 = ops.unit_quantile_derivatives(instance, r.units, p02);
    const auto dq07 = ops.unit_quantile_derivatives(instance, r.units, p07);
    const auto dm = ops.unit_mean_and_variance_derivatives(instance, r.units);
    REQUIRE(df.size() == static_cast<std::size_t>(n * P));
    REQUIRE(dq02.size() == static_cast<std::size_t>(n * P));
    REQUIRE(dq07.size() == static_cast<std::size_t>(n * P));
    REQUIRE(dm.size() == static_cast<std::size_t>(n * 2 * P));

    // compute fourth-order differences for all units at once, one parameter j at a time
    std::vector<double> step(static_cast<std::size_t>(n * P));
    std::vector<double> diff_cdf(static_cast<std::size_t>(n * P));
    std::vector<double> diff_q02(static_cast<std::size_t>(n * P));
    std::vector<double> diff_q07(static_cast<std::size_t>(n * P));
    std::vector<double> diff_mean(static_cast<std::size_t>(n * P));
    std::vector<double> diff_var(static_cast<std::size_t>(n * P));

    for (int j = 0; j < P; ++j) {
      le::unit_law_rows up1 = r.units, um1 = r.units, up2 = r.units, um2 = r.units;
      for (int i = 0; i < n; ++i) {
        const auto idx = static_cast<std::size_t>(i * P + j);
        const double h = difference_step<D>(j, r.units.parameters[idx]);
        step[idx] = h;
        up1.parameters[idx] += h;
        um1.parameters[idx] -= h;
        up2.parameters[idx] += 2.0 * h;
        um2.parameters[idx] -= 2.0 * h;
      }
      const auto lp1 = ops.unit_log_probabilities(instance, up1, r.y);
      const auto lm1 = ops.unit_log_probabilities(instance, um1, r.y);
      const auto lp2 = ops.unit_log_probabilities(instance, up2, r.y);
      const auto lm2 = ops.unit_log_probabilities(instance, um2, r.y);

      const auto qp1_2 = ops.unit_quantiles(instance, up1, p02);
      const auto qm1_2 = ops.unit_quantiles(instance, um1, p02);
      const auto qp2_2 = ops.unit_quantiles(instance, up2, p02);
      const auto qm2_2 = ops.unit_quantiles(instance, um2, p02);

      const auto qp1_7 = ops.unit_quantiles(instance, up1, p07);
      const auto qm1_7 = ops.unit_quantiles(instance, um1, p07);
      const auto qp2_7 = ops.unit_quantiles(instance, up2, p07);
      const auto qm2_7 = ops.unit_quantiles(instance, um2, p07);

      const auto mp1 = ops.unit_means_and_variances(instance, up1);
      const auto mm1 = ops.unit_means_and_variances(instance, um1);
      const auto mp2 = ops.unit_means_and_variances(instance, up2);
      const auto mm2 = ops.unit_means_and_variances(instance, um2);

      const auto d4 = [](double gp1, double gm1, double gp2, double gm2, double h) {
        return (8.0 * (gp1 - gm1) - (gp2 - gm2)) / (12.0 * h);
      };
      for (int i = 0; i < n; ++i) {
        const auto idx = static_cast<std::size_t>(i * P + j);
        const auto iu = static_cast<std::size_t>(i);
        const double h = step[idx];
        // through the logarithm of the smaller tail, which varies slowly and keeps the digits of a small probability
        const bool lower = logs0[4 * iu + 1] <= logs0[4 * iu + 3];
        const std::size_t k = 4 * iu + (lower ? 1 : 3);
        const double tail = std::exp(logs0[k]);
        diff_cdf[idx] = tail == 0.0 || tail == 1.0 ? 0.0 : (lower ? tail : -tail) * d4(lp1[k], lm1[k], lp2[k], lm2[k], h);
        diff_q02[idx] = d4(qp1_2[iu], qm1_2[iu], qp2_2[iu], qm2_2[iu], h);
        diff_q07[idx] = d4(qp1_7[iu], qm1_7[iu], qp2_7[iu], qm2_7[iu], h);
        diff_mean[idx] = d4(mp1[2 * iu], mm1[2 * iu], mp2[2 * iu], mm2[2 * iu], h);
        diff_var[idx] = d4(mp1[2 * iu + 1], mm1[2 * iu + 1], mp2[2 * iu + 1], mm2[2 * iu + 1], h);
      }
    }

    const auto check_diff_unit = [&](const char* what, int i, double g, bool expect_nan, const double* got,
                                     const double* diff, const double* h_row) {
      if (expect_nan) {
        for (int j = 0; j < P; ++j) {
          INFO("name = ", name, ", what = ", std::string(what), ", windowed = ", windowed, ", i = ", i, ", j = ", j,
               ", g = ", g, ", got = ", got[j]);
          CHECK(std::isnan(got[j]));
        }
        return;
      }
      double max_d = 0.0;
      for (int j = 0; j < P; ++j) max_d = std::max(max_d, std::fabs(diff[j]));
      for (int j = 0; j < P; ++j) {
        INFO("name = ", name, ", what = ", std::string(what), ", windowed = ", windowed, ", i = ", i, ", j = ", j,
             ", g = ", g, ", diff = ", diff[j], ", got = ", got[j]);
        REQUIRE(std::isfinite(got[j]));
        REQUIRE(std::isfinite(diff[j]));
        const double over = std::fabs(got[j] - diff[j]) - 1e-13 * std::fabs(g) / h_row[j];  // the rounding of the difference
        const double err = over <= 0.0 ? 0.0 : max_d > 0.0 ? over / max_d : over;
        worst_diff = std::max(worst_diff, err);
      }
    };

    for (int i = 0; i < n; ++i) {
      const auto iu = static_cast<std::size_t>(i);
      const auto off = static_cast<std::size_t>(i * P);
      const auto moff = static_cast<std::size_t>(i * 2 * P);
      const double f_val = std::exp(std::min(logs0[4 * iu + 1], logs0[4 * iu + 3]));
      const double q2_val = q02_0[iu], q7_val = q07_0[iu];
      const double m_val = mom0[2 * iu], v_val = mom0[2 * iu + 1];
      const bool discrete = D::kind == ld::distrib_kind::discrete;

      check_diff_unit("cdf", i, f_val, !std::isfinite(f_val), df.data() + off, diff_cdf.data() + off, step.data() + off);
      check_diff_unit("q0.2", i, q2_val, discrete || !std::isfinite(q2_val) || is_atom_point(law, q2_val),
                      dq02.data() + off, diff_q02.data() + off, step.data() + off);
      check_diff_unit("q0.7", i, q7_val, discrete || !std::isfinite(q7_val) || is_atom_point(law, q7_val),
                      dq07.data() + off, diff_q07.data() + off, step.data() + off);
      check_diff_unit("mean", i, m_val, !std::isfinite(m_val), dm.data() + moff, diff_mean.data() + off, step.data() + off);
      check_diff_unit("variance", i, v_val, !std::isfinite(v_val), dm.data() + moff + P, diff_var.data() + off,
                      step.data() + off);
    }

    // (c) open window (-inf, inf) matches no window bit for bit
    if (!windowed && ops.abilities().window) {
      const le::unit_law_rows open = with_open_windows(r.units);
      CHECK(same(ops.unit_probability_derivatives(instance, open, r.y), df));
      CHECK(same(ops.unit_quantile_derivatives(instance, open, p07), dq07));
      CHECK(same(ops.unit_mean_and_variance_derivatives(instance, open), dm));
    }

    // (c) a NaN parameter gives NaN for its unit and leaves the others untouched
    le::unit_law_rows broken = r.units;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    broken.parameters[0] = nan;
    auto exp_df = df, exp_dq = dq07, exp_dm = dm;
    std::fill(exp_df.begin(), exp_df.begin() + P, nan);
    std::fill(exp_dq.begin(), exp_dq.begin() + P, nan);
    std::fill(exp_dm.begin(), exp_dm.begin() + 2 * P, nan);
    CHECK(same(ops.unit_probability_derivatives(instance, broken, r.y), exp_df));
    CHECK(same(ops.unit_quantile_derivatives(instance, broken, p07), exp_dq));
    CHECK(same(ops.unit_mean_and_variance_derivatives(instance, broken), exp_dm));
  }

  REQUIRE(rows > 0);
  MESSAGE(name << " reference " << worst_ref << " difference " << worst_diff);
  CHECK(worst_ref <= reference_bound);
  CHECK(worst_diff <= difference_bound);
}

}  // namespace unit_law_test
