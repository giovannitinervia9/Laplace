// A smooth shared by two terms at different columns: against the two responses stacked in one column, in the mean and
// in the scale, and its tables and saved files.
#include "shared_constant_common.hpp"

#include <laplace/model/save_fit.hpp>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

using namespace shared_constant_test;

namespace {

constexpr double bound_value = 1e-10;
constexpr double bound_estimate = 1e-6;
constexpr double bound_exact = 1e-13;

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};

struct shared_smooth_data {
  numbers x, z, a, b, y;  // the tables read these vectors where they are
  numbers both, u, second;
  lm::data_table two;      // x, z, a, b, y
  lm::data_table stacked;  // a and b in one column, u = (x, z), second = 1 for b
  shared_smooth_data(const shared_smooth_data&) = delete;
  shared_smooth_data& operator=(const shared_smooth_data&) = delete;
  explicit shared_smooth_data(int n) {
    et::rng r(57);
    for (int i = 0; i < n; ++i) {
      const double xi = 0.999 * r.unif(), zi = 0.999 * r.unif();
      x.push_back(xi), z.push_back(zi);
      const double fx = 0.6 * std::sin(5.0 * xi), fz = 0.6 * std::sin(5.0 * zi);
      a.push_back(fx + 0.4 * r.norm());
      b.push_back(1.5 + fz + 0.4 * r.norm());
      y.push_back(fx + std::exp(-1.0 + fz) * r.norm());
    }
    two.add_column("x", x), two.add_column("z", z);
    two.add_column("a", a), two.add_column("b", b), two.add_column("y", y);
    both = a, u = x, second.assign(a.size(), 0.0);
    both.insert(both.end(), b.begin(), b.end());
    u.insert(u.end(), z.begin(), z.end());
    second.resize(both.size(), 1.0);
    stacked.add_column("y", both), stacked.add_column("u", u), stacked.add_column("second", second);
  }
};

lm::plain_term shared(const std::string& column, std::optional<lm::coordinate_role> role = {}) {
  auto term = lm::smooth_term(
      column, {.dimension = functions, .penalty = lm::difference_penalty(2), .range = lm::value_range{0.0, 1.0}, .shared_curve = "f"});
  if (role) term.role(*role);
  return term;
}

lm::plain_term plain_curve(const std::string& column, std::optional<lm::coordinate_role> role = {}) {
  auto term = lm::smooth_term(
      column, {.dimension = functions, .penalty = lm::difference_penalty(2), .range = lm::value_range{0.0, 1.0}});
  if (role) term.role(*role);
  return term;
}

// a and b with correlation 0, each with a standard deviation of its own
lm::model_description two_responses() {
  lm::model_description m;
  m.response({"a", "b"}, lm::mvgaussian_distrib());
  m.parameter("correlation") = lm::intercept_term().hold(0.0);
  return m;
}

bool same_bits(const numbers& a, const numbers& b) {
  if (a.size() != b.size()) return false;
  if (a.empty()) return true;
  return std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

struct temp_dir {
  std::filesystem::path path;

  temp_dir() {
    static int counter = 0;
    const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
    path = std::filesystem::temp_directory_path() /
           ("laplace_shared_smooth_test_" + std::to_string(ticks) + "_" + std::to_string(++counter));
    std::filesystem::create_directories(path);
  }
  ~temp_dir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
  temp_dir(const temp_dir&) = delete;
  temp_dir& operator=(const temp_dir&) = delete;
};

}  // namespace

TEST_CASE("fit: one curve at two columns, against the responses in one column") {
  const shared_smooth_data d(150);
  const numbers g{0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95};
  lm::data_table grid_x, grid_u;
  grid_x.add_column("x", g);
  grid_u.add_column("u", g);

  for (const std::optional<lm::coordinate_role> role :
       {std::optional<lm::coordinate_role>{}, std::optional<lm::coordinate_role>{lm::on_criterion}}) {
    const std::string tag = role ? "on_criterion" : "default";
    const auto with_role = [&](lm::plain_term t) {
      if (role) t.role(*role);
      return t;
    };
    lm::model_description m = two_responses();
    m.parameter("a.mu") = with_role(lm::intercept_term()) + shared("x", role);
    m.parameter("b.mu") = with_role(lm::intercept_term()) + shared("z", role);

    lm::model_description one;
    one.response("y", lm::named_distrib("gaussian1"));
    one.parameter("mu") = with_role(lm::intercept_term()) + with_role(lm::linear_term("second")) + plain_curve("u", role);
    one.parameter("sigma") = lm::intercept_term() + lm::linear_term("second");

    const lm::fitted_model f = lm::fit(m, d.two, tight);
    const lm::fitted_model stacked = lm::fit(one, d.stacked, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    REQUIRE(stacked.certificate().state == lm::certificate_state::converged);

    check_close(tag + ": criterion", f.criterion().value, stacked.criterion().value, bound_value);
    check_close(tag + ": log lambda", std::log(lambda_of(f)), std::log(lambda_of(stacked)), bound_estimate);
    check_close(tag + ": difference of constants",
                coefficient(f, "b.mu", "intercept") - coefficient(f, "a.mu", "intercept"),
                coefficient(stacked, "mu", "second"), bound_estimate);

    const lm::result_table curve_f = f.term_table("a.mu", "smooth(x)", grid_x);
    const lm::result_table curve_s = stacked.term_table("mu", "smooth(u)", grid_u);
    const numbers& ef = curve_f.numbers("estimate");
    const numbers& es = curve_s.numbers("estimate");
    const numbers& sef = curve_f.numbers("standard_error");
    const numbers& ses = curve_s.numbers("standard_error");
    REQUIRE(ef.size() == g.size());
    REQUIRE(es.size() == g.size());
    for (std::size_t i = 0; i < g.size(); ++i) {
      check_close(tag + ": curve estimate", ef[i] - ef[0], es[i] - es[0], bound_estimate);
      check_close(tag + ": curve standard_error", sef[i], ses[i], bound_estimate);
    }
  }
}

TEST_CASE("fit: one curve in the mean and in the scale") {
  const shared_smooth_data d(150);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + shared("x");
  m.parameter("sigma") = shared("z");

  const lm::fitted_model f = lm::fit(m, d.two, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double c = coefficient(f, "mu", "intercept");
  numbers b(functions, 0.0);
  for (int j = 0; j < functions; ++j)
    b[static_cast<std::size_t>(j)] = coefficient(f, "mu", "basis[" + std::to_string(j + 1) + "]");
  const double lambda = lambda_of(f);

  const numbers bx = basis_at(d.x), bz = basis_at(d.z), s = penalty_matrix();
  const std::size_t n = d.y.size();
  numbers eta1(n, 0.0), eta2(n, 0.0);
  double grad_c = 0.0, scale_c = 0.0;
  numbers grad_b(functions, 0.0), scale_b(functions, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    double e1 = c, e2 = 0.0;
    for (int j = 0; j < functions; ++j) {
      const auto ju = static_cast<std::size_t>(j);
      e1 += bx[i * functions + ju] * b[ju];
      e2 += bz[i * functions + ju] * b[ju];
    }
    eta1[i] = e1, eta2[i] = e2;
    const double r = d.y[i] - e1, w = std::exp(-2.0 * e2);
    const double rw = r * w, r2w1 = r * r * w - 1.0;
    grad_c += rw;
    scale_c += std::fabs(rw);
    for (int j = 0; j < functions; ++j) {
      const auto ju = static_cast<std::size_t>(j);
      const double t1 = bx[i * functions + ju] * rw;
      const double t2 = bz[i * functions + ju] * r2w1;
      grad_b[ju] += t1 + t2;
      scale_b[ju] += std::fabs(t1) + std::fabs(t2);
    }
  }
  for (int j = 0; j < functions; ++j) {
    const auto ju = static_cast<std::size_t>(j);
    double sb = 0.0;
    for (int k = 0; k < functions; ++k) sb += s[ju * functions + static_cast<std::size_t>(k)] * b[static_cast<std::size_t>(k)];
    const double tp = -lambda * sb;
    grad_b[ju] += tp;
    scale_b[ju] += std::fabs(tp);
  }
  CHECK(std::fabs(grad_c) <= bound_estimate * scale_c);
  for (int j = 0; j < functions; ++j) {
    CAPTURE(j);
    const auto ju = static_cast<std::size_t>(j);
    CHECK(std::fabs(grad_b[ju]) <= bound_estimate * scale_b[ju]);
  }

  const lm::result_table& rows = f.row_table();
  const numbers& mu = rows.numbers("mu");
  const numbers& sigma = rows.numbers("sigma");
  REQUIRE(mu.size() == n);
  REQUIRE(sigma.size() == n);
  for (std::size_t i = 0; i < n; ++i) {
    check_close("row mu", mu[i], eta1[i], bound_exact * 100.0);
    check_close("row sigma", sigma[i], std::exp(eta2[i]), bound_exact * 100.0);
  }
}

TEST_CASE("fit tables: one curve at two columns") {
  const shared_smooth_data d(150);
  lm::model_description m = two_responses();
  m.parameter("a.mu") = lm::intercept_term() + shared("x");
  m.parameter("b.mu") = lm::intercept_term() + shared("z");

  const lm::fitted_model f = lm::fit(m, d.two, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const numbers g{0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95};
  lm::data_table gx, gz;
  gx.add_column("x", g);
  gz.add_column("z", g);

  const lm::result_table tx = f.term_table("a.mu", "smooth(x)", gx);
  const lm::result_table tz = f.term_table("b.mu", "smooth(z)", gz);
  CHECK(same_bits(tx.numbers("estimate"), tz.numbers("estimate")));
  CHECK(same_bits(tx.numbers("standard_error"), tz.numbers("standard_error")));

  const numbers ex = f.term_table("a.mu", "smooth(x)", d.two).numbers("estimate");
  const numbers ez = f.term_table("b.mu", "smooth(z)", d.two).numbers("estimate");
  double sum = 0.0;
  for (const double v : ex) sum += v;
  for (const double v : ez) sum += v;
  check_close("mean of the curve over x and z", sum / static_cast<double>(ex.size() + ez.size()), 0.0, bound_exact);

  const double ca = coefficient(f, "a.mu", "intercept");
  const numbers& a_mu = f.row_table().numbers("a.mu");
  for (std::size_t i = 0; i < d.x.size(); i += 15)
    check_close("a.mu constant plus curve", ca + ex[i], a_mu[i], bound_exact);

  const temp_dir dir;
  const std::filesystem::path file = dir.path / "shared_smooth.fit";
  lm::save_fitted_model(f, file);
  const lm::fitted_model loaded = lm::load_fitted_model(file);
  const lm::result_table tz_loaded = loaded.term_table("b.mu", "smooth(z)", gz);
  CHECK(same_bits(tz_loaded.numbers("estimate"), tz.numbers("estimate")));
  CHECK(same_bits(tz_loaded.numbers("standard_error"), tz.numbers("standard_error")));
}
