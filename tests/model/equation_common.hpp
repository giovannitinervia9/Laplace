// Shared by the tests of equations of hyperparameters: a sum of penalty terms and its derivatives of order 1 and 2 as the
// marginal criterion reads them, at free coordinates u of the outer level.
#pragma once

#include "penalty_common.hpp"

namespace equation_test {

using namespace penalty_test;
using hyper_list = std::vector<le::penalty_hyperparameter>;

struct criterion_sum {
  double value = 0.0;
  numbers x, u, xu, uu;  // the derivatives; the last two by rows
};

inline criterion_sum evaluate(const std::vector<le::penalty_term>& terms, const hyper_list& maps, const numbers& x,
                              const numbers& u) {
  REQUIRE(maps.size() == u.size());
  const std::size_t n = x.size(), m = u.size();
  criterion_sum s{0.0, numbers(n, 0.0), numbers(m, 0.0), numbers(n * m, 0.0), numbers(m * m, 0.0)};
  for (const le::penalty_term& t : terms) {
    const auto e = t.penalty->clone();
    const auto h = static_cast<int>(t.theta_source.size());
    REQUIRE(h == e->theta_size());
    numbers theta = t.theta_value, d1(theta.size(), 0.0), d2(theta.size(), 0.0);
    for (std::size_t j = 0; j < theta.size(); ++j)
      if (t.theta_source[j] >= 0) {
        const auto a = static_cast<std::size_t>(t.theta_source[j]);
        REQUIRE(a < m);
        theta[j] = maps[a].map.inverse(u[a]), d1[j] = maps[a].map.inverse_d1(u[a]), d2[j] = maps[a].map.inverse_d2(u[a]);
      }
    e->set_theta(theta.data());
    for (const std::vector<int>& r : t.replicates) {
      REQUIRE(static_cast<int>(r.size()) == e->dim());
      numbers beta, g(r.size());
      for (const int c : r) beta.push_back(x.at(static_cast<std::size_t>(c)));
      s.value += e->value(beta.data());
      e->derivative(1, 0, nullptr, beta.data(), g.data());
      for (std::size_t k = 0; k < r.size(); ++k) s.x[static_cast<std::size_t>(r[k])] += g[k];
      for (int j = 0; j < h; ++j) {
        const auto sj = static_cast<std::size_t>(j);
        if (t.theta_source[sj] < 0) continue;
        const auto a = static_cast<std::size_t>(t.theta_source[sj]);
        double v = 0.0;
        if (e->derivative(0, 1, &j, beta.data(), &v)) s.u[a] += v * d1[sj], s.uu[a * m + a] += v * d2[sj];
        if (e->derivative(1, 1, &j, beta.data(), g.data()))
          for (std::size_t k = 0; k < r.size(); ++k) s.xu[static_cast<std::size_t>(r[k]) * m + a] += g[k] * d1[sj];
        for (int i = 0; i < h; ++i) {
          const auto si = static_cast<std::size_t>(i);
          if (t.theta_source[si] < 0) continue;
          const int pair[2] = {std::min(i, j), std::max(i, j)};
          if (e->derivative(0, 2, pair, beta.data(), &v))
            s.uu[static_cast<std::size_t>(t.theta_source[si]) * m + a] += v * d1[si] * d1[sj];
        }
      }
    }
  }
  return s;
}

inline double largest_difference(const numbers& a, const numbers& b) {
  REQUIRE(a.size() == b.size());
  double worst = 0.0;
  for (std::size_t k = 0; k < a.size(); ++k) worst = std::fmax(worst, relative(a[k], b[k]));
  return worst;
}

inline numbers point_of(std::size_t size, int point) {
  numbers v(size);
  for (std::size_t k = 0; k < size; ++k) v[k] = 0.4 * std::sin(1.7 * static_cast<double>(k) + 1.1 * point + 0.3);
  return v;
}

// The value of the terms of `p`, at three points, against a function of the coefficients and of the outer coordinates.
inline void check_values(const std::string& what, const lm::lowered_penalties& p, std::size_t size,
                         const std::function<double(const numbers&, const numbers&)>& by_hand) {
  CAPTURE(what);
  const std::vector<le::penalty_term> terms = lm::make_lowered_penalty_terms(p, 0);
  double worst = 0.0;
  for (int point = 0; point < 3; ++point) {
    const numbers x = point_of(size, point), u = point_of(p.coordinates.size(), point + 3);
    const double expected = by_hand(x, u);
    REQUIRE(std::isfinite(expected));
    worst = std::fmax(worst, relative(evaluate(terms, lm::lowered_outer_hyperparameters(p), x, u).value, expected));
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) std::printf("%-60s %.3g\n", what.c_str(), worst);
  CHECK(worst <= 1e-14);
}

// minus the log-density of a Gaussian of mean zero
inline double gaussian_part(double x, double sd) {
  return 0.5 * (x / sd) * (x / sd) + std::log(sd) + 0.5 * std::log(2.0 * std::acos(-1.0));
}

// a model of y with a block `u` on `g`, one coordinate or two; the second multiplies x
inline lm::model_description with_block(const std::function<void(lm::block_handle&)>& say, int size = 1) {
  lm::model_description d;
  auto u = d.effects("u", {.by = "g", .size = size});
  say(u);
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = size == 1 ? lm::intercept_term() + u[1] : lm::intercept_term() + u[1] + u[2] * lm::column("x");
  return d;
}

}  // namespace equation_test
