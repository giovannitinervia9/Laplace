// Shared sample generator, model builder, and scale-invariance check for the
// engine vector-response start-value scale tests.
#pragma once

#include "vector_fit_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace start_scales_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace lb = laplace::bijector;

inline bool print_errors() {
  const char* e = std::getenv("LAPLACE_PRINT_ERRORS");
  return e && e[0] == '1';
}

struct sample {
  std::vector<double> y;
  std::vector<double> x;
};

// Draws that are the same with every standard library: std::normal_distribution and std::chi_squared_distribution are not.
struct portable_draws {
  std::mt19937_64 gen;
  double uniform() { return (static_cast<double>(gen() >> 11) + 0.5) * 0x1p-53; }
  double normal() {
    const double r = std::sqrt(-2.0 * std::log(uniform()));
    return r * std::cos(6.283185307179586 * uniform());
  }
  double chi2_6() { return -2.0 * (std::log(uniform()) + std::log(uniform()) + std::log(uniform())); }
};

inline sample make_sample(int d, double ratio, bool small_first, bool heavy, int n = 200) {
  portable_draws draws{std::mt19937_64(20261226)};
  sample out;
  out.x.reserve(static_cast<std::size_t>(n));
  out.y.reserve(static_cast<std::size_t>(n) * static_cast<std::size_t>(d));
  for (int i = 0; i < n; ++i) {
    out.x.push_back(draws.normal());
    const double w = heavy ? std::sqrt(6.0 / draws.chi2_6()) : 1.0;
    const double common = draws.normal();
    for (int a = 0; a < d; ++a) {
      const double e = (0.7 * common + 0.7 * draws.normal()) * w;
      const double unit = std::pow(ratio, static_cast<double>(small_first ? a : d - 1 - a) / (d - 1));
      out.y.push_back(unit * (0.4 + (0.5 - 0.3 * a) * out.x.back() + e));
    }
  }
  return out;
}

// Every parameter has its intercept; the means read x too.
template <class Law, bool Heavy>
inline le::row_model make_model(const Law& law, const std::vector<double>& y, const std::vector<double>& x) {
  const std::vector<double> one(x.size(), 1.0);
  const int d = law.dim();
  const int P = d + law.structure.n_params() + (Heavy ? 1 : 0);
  le::row_model_spec s;
  s.n_predictors = P;
  s.distrib = 0;
  s.response_dimension = d;
  s.y = y;
  s.n_global = P + d;
  for (int k = 0; k < P; ++k) {
    s.design.push_back(le::design_column(k, one, k));
    if (k < d) s.design.push_back(le::design_column(k, x, P + k));
    s.param_value.push_back(k);
  }
  if constexpr (Heavy) {
    s.nodes = {vector_fit_test::make_link_node(P - 1, lb::scalar_bijector_map::log)};
    s.param_value.back() = P;
  }
  s.distrib_instance = le::make_row_distrib_instance(law);
  return le::build_row_model(s, P, 8);
}

template <class Law, bool Heavy, class Make>
void check_scales(const char* name, Make make, int most_iterations, const std::vector<int>& dims = {2, 3}, double bound_value = 1e-12) {
  using list = le::distrib_list<Law>;
  constexpr int n = 200;
  int max_it = 0;
  double worst = 0.0;  // largest relative distance of the shifted objective from the one at ratio 1
  for (const int d : dims) {
    const Law law = make(d);
    double base_value = 0.0;
    for (const double ratio : {1.0, 1e3, 3e3, 1e4, 1e6}) {
      for (const bool small_first : {true, false}) {
        if (ratio == 1.0 && !small_first) continue;
        INFO(std::string(name), " d=", d, " ratio=", ratio, " ",
             std::string(small_first ? "small first" : "large first"));
        const sample data = make_sample(d, ratio, small_first, Heavy, n);
        const le::row_model m = make_model<Law, Heavy>(law, data.y, data.x);
        const std::vector<double> start = le::row_model_start_value<list>(m);
        const lo::optimizer_vector x0 = vector_fit_test::vec(start);
        le::row_model_objective<list> o(m, {});
        const auto r = lo::newton_optimizer<>{}.run(o, x0);
        CHECK(lo::optimizer_succeeded(r.status));
        CHECK(r.iterations <= most_iterations);
        max_it = std::max(max_it, r.iterations);
        if (print_errors()) std::printf("%s d %d ratio %g %s: iterations %d, value %.17g\n", name, d, ratio, small_first ? "small first" : "large first", r.iterations, r.value);
        double log_scale = 0.0;
        for (int a = 0; a < d; ++a) {
          const double unit = std::pow(ratio, static_cast<double>(small_first ? a : d - 1 - a) / (d - 1));
          log_scale += std::log(unit);
        }
        const double shifted = r.value - n * log_scale;
        if (ratio == 1.0) base_value = shifted;
        else {
          const double e = std::fabs(shifted - base_value) / std::fabs(base_value);
          CHECK(e <= bound_value);
          worst = std::fmax(worst, e);
        }
      }
    }
  }
  if (print_errors()) std::printf("vector start scales %-32s max iterations %d, objective %.2e\n", name, max_it, worst);
}

}  // namespace start_scales_test
