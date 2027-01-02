// The curve of a smooth of a value is shown without its level when a constant or multiplier coefficient stands beside it.
#include "../../src/model/lower_smooth.hpp"
#include "after_fit_common.hpp"
#include "without_formula.hpp"

#include <laplace/model/save_fit.hpp>
#include <laplace/model/simulation.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

using namespace after_fit_test;

namespace {

const lm::prediction_request links{.quantities = {lm::predicted_link_values()}};
const lm::smooth_of_term_options curve_options{.dimension = 7, .range = lm::value_range{0.0, 4.0}};

struct value_data {
  numbers y, x, z;
  lm::data_table table;
  value_data() {
    et::rng r(61);
    for (int i = 0; i < 400; ++i) {
      x.push_back(r.unif());
      z.push_back(r.unif() - 0.3);
      const double eta = 1.0 + 2.0 * x.back();
      y.push_back(eta + std::exp(-1.0 + std::sin(2.5 * eta)) * r.norm());
    }
    table.add_column("y", y);
    table.add_column("x", x);
    table.add_column("z", z);
  }
};

template <class Scale>
lm::model_description heteroscedastic(Scale&& scale) {
  lm::model_description m;
  const auto eta = m.value("eta", lm::intercept_term() + lm::linear_term("x"));
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = eta;
  m.parameter("sigma") = scale(eta);
  return m;
}

struct temp_dir {
  std::filesystem::path path;
  temp_dir() {
    static int counter = 0;
    const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
    path = std::filesystem::temp_directory_path() /
           ("laplace_value_smooth_test_" + std::to_string(ticks) + "_" + std::to_string(++counter));
    std::filesystem::create_directories(path);
  }
  ~temp_dir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
  temp_dir(const temp_dir&) = delete;
  temp_dir& operator=(const temp_dir&) = delete;
};

// The standard error of d' x from the joint covariance computed directly by Cholesky.
double explicit_error(const lm::fitted_model& f, const std::map<int, double>& d, bool with_u) {
  const lm::fitted_model_data& g = f.data();
  std::vector<int> j;
  for (std::size_t c = 0; c < g.roles.size(); ++c)
    if (g.roles[c] == lm::coordinate_role::integrated) j.push_back(static_cast<int>(c));
  const std::size_t m = j.size();
  double v = 0.0;
  if (m > 0) {
    const numbers A = curvature_of(f, j);
    numbers L(m * m, 0.0);
    for (std::size_t r = 0; r < m; ++r) {
      for (std::size_t c = 0; c <= r; ++c) {
        double s = A[r * m + c];
        for (std::size_t k = 0; k < c; ++k) s -= L[r * m + k] * L[c * m + k];
        L[r * m + c] = r == c ? std::sqrt(s) : s / L[c * m + c];
      }
    }
    numbers dj(m, 0.0), y(m, 0.0), q(m, 0.0);
    for (std::size_t r = 0; r < m; ++r)
      if (const auto at = d.find(j[r]); at != d.end()) dj[r] = at->second;
    for (std::size_t r = 0; r < m; ++r) {
      double s = dj[r];
      for (std::size_t k = 0; k < r; ++k) s -= L[r * m + k] * y[k];
      y[r] = s / L[r * m + r];
    }
    for (std::size_t r = m; r-- > 0;) {
      double s = y[r];
      for (std::size_t k = r + 1; k < m; ++k) s -= L[k * m + r] * q[k];
      q[r] = s / L[r * m + r];
    }
    for (std::size_t r = 0; r < m; ++r) v += dj[r] * q[r];
  }
  if (with_u) {
    const std::size_t nu = g.u.size();
    numbers slope(nu, 0.0);
    for (std::size_t a = 0; a < nu; ++a)
      for (const auto& [c, w] : d) slope[a] += w * g.mode_derivative[a * g.x.size() + static_cast<std::size_t>(c)];
    for (std::size_t a = 0; a < nu; ++a)
      for (std::size_t b = 0; b < nu; ++b) v += slope[a] * g.criterion_covariance[b * nu + a] * slope[b];
  }
  return std::sqrt(v);
}

std::vector<std::map<int, double>> raw_rows(const lm::fitted_model& f, const numbers& argument) {
  const lm::lowered_smooth& s = f.data().lowered.smooths.at(0);
  const le::design_entries rows = lm::detail_lowering::smooth_rows_at(s, {argument});
  const auto width = static_cast<std::size_t>(rows.width);
  std::vector<std::map<int, double>> out(argument.size());
  for (std::size_t e = 0; e < rows.value.size(); ++e)
    if (rows.coefficient[e] >= 0) out[e / width][s.first + rows.coefficient[e]] += rows.value[e];
  return out;
}

std::vector<std::map<int, double>> difference_rows(const lm::fitted_model& f, const numbers& argument) {
  std::vector<std::map<int, double>> rows = raw_rows(f, argument);
  const auto n = static_cast<double>(rows.size());
  std::map<int, double> mean;
  for (const auto& row : rows)
    for (const auto& [c, v] : row) mean[c] += v / n;
  for (auto& row : rows)
    for (const auto& [c, m] : mean) row[c] -= m;
  return rows;
}

void check_curve(const lm::fitted_model& f, const value_data& d, const std::string& equation,
                 std::optional<lm::covariance_kind> kind, bool with_u) {
  const lm::result_table p = f.predict(d.table, links);
  const numbers& arg = p.numbers("link(mu)");
  const lm::lowered_smooth& s = f.data().lowered.smooths.at(0);
  lm::data_table grid;
  grid.add_column("argument", arg);
  if (!s.by.empty()) grid.add_column(s.by, numbers(arg.size(), 1.0));
  const lm::result_table t = f.term_table(equation, s.term, grid, kind);
  const std::vector<std::map<int, double>> rows = difference_rows(f, arg);
  const numbers& est = t.numbers("estimate");
  const numbers& err = t.numbers("standard_error");
  for (std::size_t i = 0; i < arg.size(); i += 40) {
    double expected = 0.0;
    for (const auto& [c, w] : rows[i]) expected += w * f.data().x[static_cast<std::size_t>(c)];
    check_close("curve estimate", est[i], expected, 1e-10);
    CHECK(err[i] > 0.0);
    check_close("curve error", err[i], explicit_error(f, rows[i], with_u), 1e-7);
  }
  double mean = 0.0;
  for (const double v : est) mean += v / static_cast<double>(est.size());
  CHECK(std::fabs(mean) < 1e-10);
}

}  // namespace

TEST_CASE("value smooth: the curve is centred over the rows, with the error of the difference" * doctest::skip(without_formula)) {
  const value_data d;
  const auto m = heteroscedastic(
      [](const auto& eta) { return lm::intercept_term().role(lm::integrated) + lm::smooth_of_term(eta, curve_options); });
  const lm::fitted_model f = lm::fit(m, d.table);
  REQUIRE(f.certificate().state != lm::certificate_state::not_converged);
  const std::size_t ic = row_of(f.coefficient_table(), {{"equation", "sigma"}, {"label", "intercept"}});
  CHECK(f.data().roles[ic] == lm::coordinate_role::integrated);

  check_curve(f, d, "sigma", std::nullopt, true);
  check_curve(f, d, "sigma", lm::covariance_kind::conditional, false);

  const lm::result_table p = f.predict(d.table, links);
  const numbers& arg = p.numbers("link(mu)");
  const numbers& link_sigma = p.numbers("link(sigma)");
  lm::data_table grid;
  grid.add_column("argument", arg);
  const std::string& term = f.data().lowered.smooths.at(0).term;
  const lm::result_table curve = f.term_table("sigma", term, grid);
  const lm::result_table sum = f.term_sum_table("sigma", {"intercept", term}, grid);
  const double c_sigma = coefficient(f, "sigma", "intercept");
  for (std::size_t i = 0; i < arg.size(); ++i) {
    check_close("constant + curve", c_sigma + curve.numbers("estimate")[i], link_sigma[i], 1e-10);
    check_close("term_sum estimate", sum.numbers("estimate")[i], link_sigma[i], 1e-10);
  }
  std::map<int, double> raw0 = raw_rows(f, arg)[0];
  raw0[static_cast<int>(ic)] += 1.0;
  check_close("term_sum error", sum.numbers("standard_error")[0], explicit_error(f, raw0, true), 1e-7);

  const temp_dir dir;
  const std::filesystem::path file = dir.path / "value_smooth.fit";
  lm::save_fitted_model(f, file);
  const lm::fitted_model loaded = lm::load_fitted_model(file);
  const lm::result_table loaded_curve = loaded.term_table("sigma", term, grid);
  CHECK(loaded_curve.numbers("estimate") == curve.numbers("estimate"));
  CHECK(loaded_curve.numbers("standard_error") == curve.numbers("standard_error"));
}

TEST_CASE("value smooth: by maximum likelihood the constant is on the criterion" * doctest::skip(without_formula)) {
  const value_data d;
  const auto m =
      heteroscedastic([](const auto& eta) { return lm::intercept_term() + lm::smooth_of_term(eta, curve_options); });
  const lm::fitted_model f = lm::fit(m, d.table, {.method = lm::fit_method::marginal_laplace});
  REQUIRE(f.certificate().state != lm::certificate_state::not_converged);
  const std::size_t ic = row_of(f.coefficient_table(), {{"equation", "sigma"}, {"label", "intercept"}});
  CHECK(f.data().roles[ic] == lm::coordinate_role::on_criterion);

  check_curve(f, d, "sigma", std::nullopt, true);

  const lm::result_table p = f.predict(d.table, links);
  lm::data_table grid;
  grid.add_column("argument", p.numbers("link(mu)"));
  const lm::result_table cond =
      f.term_table("sigma", f.data().lowered.smooths.at(0).term, grid, lm::covariance_kind::conditional);
  for (std::size_t i = 0; i < cond.row_count(); ++i) {
    CHECK(std::isnan(cond.numbers("standard_error")[i]));
    CHECK(!cond.text("no_error_because")[i].empty());
  }
}

TEST_CASE("value smooth: the curve that multiplies a number" * doctest::skip(without_formula)) {
  const value_data d;
  lm::smooth_of_term_options by_z = curve_options;
  by_z.by = "z";
  const auto m = heteroscedastic(
      [&](const auto& eta) { return lm::intercept_term() + lm::linear_term("z") + lm::smooth_of_term(eta, by_z); });
  const lm::fitted_model f = lm::fit(m, d.table);
  REQUIRE(f.certificate().state != lm::certificate_state::not_converged);
  check_curve(f, d, "sigma", std::nullopt, true);

  const lm::result_table p = f.predict(d.table, links);
  const numbers& link_sigma = p.numbers("link(sigma)");
  lm::data_table grid;
  grid.add_column("argument", p.numbers("link(mu)"));
  grid.add_column("z", d.z);
  const std::string& z_term = f.coefficient_table().text("term")[row_of(f.coefficient_table(), {{"equation", "sigma"}, {"label", "z"}})];
  const std::string& smooth_term = f.data().lowered.smooths.at(0).term;
  const lm::result_table sum = f.term_sum_table("sigma", {"intercept", z_term, smooth_term}, grid);
  for (std::size_t i = 0; i < sum.row_count(); ++i)
    check_close("sum of three terms", sum.numbers("estimate")[i], link_sigma[i], 1e-10);
}

TEST_CASE("value smooth: a curve that two equations read" * doctest::skip(without_formula)) {
  const value_data d;
  const lm::smooth_of_term_options opts{.dimension = 7, .range = lm::value_range{0.0, 1.0}};
  lm::model_description m;
  const auto eta = m.value("eta", lm::offset_term("x"));
  const auto w = m.value("w", lm::smooth_of_term(eta, opts));
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + w;
  m.parameter("sigma") = lm::intercept_term() + w;
  const lm::fitted_model f = lm::fit(m, d.table);
  REQUIRE(f.certificate().state != lm::certificate_state::not_converged);
  REQUIRE(f.data().centred.size() == 2);
  CHECK(f.data().centred[0].means == f.data().centred[1].means);

  lm::data_table grid;
  grid.add_column("argument", d.x);
  const lm::result_table curve = f.term_table("w", f.data().lowered.smooths.at(0).term, grid);
  const lm::result_table p = f.predict(d.table, links);
  const double c_mu = coefficient(f, "mu", "intercept");
  const double c_sigma = coefficient(f, "sigma", "intercept");
  for (std::size_t i = 0; i < d.x.size(); ++i) {
    check_close("mu constant + curve", c_mu + curve.numbers("estimate")[i], p.numbers("link(mu)")[i], 1e-10);
    check_close("sigma constant + curve", c_sigma + curve.numbers("estimate")[i], p.numbers("link(sigma)")[i], 1e-10);
  }
}

TEST_CASE("value smooth: a constant that another equation reads takes no mean" * doctest::skip(without_formula)) {
  const value_data d;
  const auto m = heteroscedastic([](const auto& eta) { return eta + lm::smooth_of_term(eta, curve_options); });
  const lm::fitted_model f = lm::fit(m, d.table);
  REQUIRE(f.certificate().state != lm::certificate_state::not_converged);
  CHECK(f.data().centred.empty());
}

TEST_CASE("value smooth: the numbers shown go back into a start and a simulation" * doctest::skip(without_formula)) {
  const value_data d;
  const auto m = heteroscedastic(
      [](const auto& eta) { return lm::intercept_term().role(lm::integrated) + lm::smooth_of_term(eta, curve_options); });
  const lm::fitted_model f = lm::fit(m, d.table);
  REQUIRE(f.certificate().state != lm::certificate_state::not_converged);
  const std::vector<lm::start_value> starts = lm::start_from(f);

  const lm::result_table sim_a = lm::simulate(m, d.table, starts, 2, 7);
  const lm::result_table sim_b = f.simulate(d.table, 2, 7);
  for (const char* col : {"draw[1]", "draw[2]"}) {
    const numbers& a = sim_a.numbers(col);
    const numbers& b = sim_b.numbers(col);
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) check_close(col, a[i], b[i], 1e-10);
  }

  const lm::fitted_model stopped =
      lm::fit(m, d.table, {.starts = starts}, [](const lm::fit_progress&) { return lm::fit_request::stop; });
  const numbers& e1 = f.coefficient_table().numbers("estimate");
  const numbers& e2 = stopped.coefficient_table().numbers("estimate");
  REQUIRE(e2.size() == e1.size());
  for (std::size_t i = 0; i < e1.size(); ++i) check_close("stopped coefficient", e2[i], e1[i], 1e-10);
}
