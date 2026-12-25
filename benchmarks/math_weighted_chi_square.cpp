// Accuracy and speed of the distribution function of a weighted sum of chi-square variables
// (include/laplace/math/weighted_chi_square.hpp). Candidates, all on one host thread:
//   contour      the chosen algorithm: the inversion integral on a hyperbola through the saddle point;
//   ruben        Ruben's series (1962) of chi-square distribution functions, with beta = min w, at most 1e6 terms;
//   imhof        Imhof's integral (1961) of the characteristic function on the real axis, truncated at 1e-8;
//   saddlepoint  Lugannani and Rice's formula (1980);
//   moments      g chi-square_d with the mean and the variance of Q (Satterthwaite).
// Errors over the reference cases, for the smaller tail: ulp of its logarithm; ulpL of the probability (relative
// error in ulps over max(1, |log|)), where it is above 1e-300; the largest absolute error of the probability.
//
// Usage: math_weighted_chi_square <reference dir> [acc|scan|time]
//   scan: the contour for several angles and tolerances.
#include "weighted_chi_square_cases.hpp"

#include <laplace/math/quadrature.hpp>
#include <laplace/math/weighted_chi_square.hpp>

#include <chrono>
#include <map>
#include <random>

namespace {

namespace lm = laplace::math;
using Case = bench::weighted_chi_square_case;
struct Tails {
  double log_cdf, log_ccdf;
  double work;  // points or terms
};

Tails contour(const Case& c) {
  const auto r = lm::weighted_chi_square_cdf(c.q, c.weight.data(), c.df.data(), c.m());
  return {r.log_cdf, r.log_ccdf, 0.0};
}

Tails ruben(const Case& c) {
  const double beta = *std::min_element(c.weight.begin(), c.weight.end()), x = 0.5 * c.q / beta;
  double half_n = 0, log_a = 0;
  for (int j = 0; j < c.m(); ++j) half_n += 0.5 * c.df[j], log_a += 0.5 * c.df[j] * std::log(beta / c.weight[j]);
  std::vector<double> s(c.m(), 0.0);
  // the coefficients are carried divided by exp(scale), which grows with them
  double a = 1.0, mass = std::exp(log_a), scale = log_a, lower = 0, upper = 0;
  long k = 0;
  for (;; ++k) {
    const auto g = lm::own::gamma_inc(half_n + k, x);
    const double weight = a * std::exp(scale);
    lower += std::exp(scale + std::log(a) + g.log_p);
    upper += std::exp(scale + std::log(a) + g.log_q);
    if (k > 0) mass += weight;
    if (k >= 1000000) break;
    if (mass > 0.5 && k > x && weight < 1e-17 * std::min(lower, upper)) break;
    double sum = 0;
    for (int j = 0; j < c.m(); ++j) {
      s[j] = (1.0 - beta / c.weight[j]) * (s[j] + a);
      sum += c.df[j] * s[j];
    }
    a = sum / (2.0 * (k + 1));
    if (a > 1e100) {
      for (auto& v : s) v *= 1e-100;
      a *= 1e-100;
      scale += std::log(1e100);
    }
    if (a == 0.0) break;
  }
  return {std::log(lower), std::log(upper), double(k)};
}

Tails imhof(const Case& c) {
  double half_n = 0, log_front = 0;
  for (int j = 0; j < c.m(); ++j) half_n += 0.5 * c.df[j], log_front += 0.5 * c.df[j] * std::log(c.weight[j]);
  // what lies above U is at most exp(-log_front) / (pi half_n U^half_n)
  const double pi = 3.14159265358979323846;
  const double u_max = std::exp((-std::log(1e-8 * pi * half_n) - log_front) / half_n);
  const auto f = [&](double u) {
    if (u == 0.0) {
      double t = -0.5 * c.q;
      for (int j = 0; j < c.m(); ++j) t += 0.5 * c.df[j] * c.weight[j];
      return t;
    }
    double theta = -0.5 * c.q * u, log_rho = 0;
    for (int j = 0; j < c.m(); ++j) {
      theta += 0.5 * c.df[j] * std::atan(c.weight[j] * u);
      log_rho += 0.25 * c.df[j] * std::log1p(c.weight[j] * u * c.weight[j] * u);
    }
    return std::sin(theta) / u * std::exp(-log_rho);
  };
  // panels of one oscillation up to 1000, then 64 geometric ones (the integrand is small there)
  double sum = 0, evals = 0, a = 0;
  const double step = 4.0 * pi / c.q, u_osc = std::min(u_max, 1000.0 * step), grow = std::pow(u_max / u_osc, 1.0 / 64);
  while (a < u_max) {
    const double b = std::min(u_max, a < u_osc ? a + step : a * std::max(grow, 1.0 + 1e-12));
    const auto r = lm::quad::gauss_kronrod_quad(f, a, b, 1e-12, 16);
    sum += r.value, evals += r.evals, a = b;
  }
  const double p = 0.5 + sum / pi;
  return {std::log1p(-p), std::log(p), evals};
}

Tails saddlepoint(const Case& c) {
  const double top = *std::max_element(c.weight.begin(), c.weight.end());
  double lo = -1e300, hi = 0.5 / top, s = 0;
  double n = 0;
  for (double v : c.df) n += v;
  lo = -0.5 * n / c.q - 1.0 / c.q;
  double k = 0, k2 = 0, k3 = 0;
  for (int it = 0; it < 200; ++it) {
    s = 0.5 * (lo + hi);
    double k1 = 0;
    k = k2 = k3 = 0;
    for (int j = 0; j < c.m(); ++j) {
      const double r = 1.0 - 2.0 * c.weight[j] * s;
      k -= 0.5 * c.df[j] * std::log(r);
      k1 += c.df[j] * c.weight[j] / r;
      k2 += 2.0 * c.df[j] * c.weight[j] * c.weight[j] / (r * r);
      k3 += 8.0 * c.df[j] * std::pow(c.weight[j] / r, 3);
    }
    (k1 > c.q ? hi : lo) = s;
  }
  const double w = std::copysign(std::sqrt(2.0 * std::max(0.0, s * c.q - k)), s), v = s * std::sqrt(k2);
  // near the mean of Q the difference tends to minus a sixth of the skewness
  const double diff = std::fabs(w) < 1e-3 ? -k3 / (6.0 * std::pow(k2, 1.5)) : 1.0 / v - 1.0 / w;
  const double d = std::exp(-0.5 * w * w) * 0.3989422804014327 * diff;
  return {std::log(lm::Phi(w) - d), std::log(lm::Phi(-w) + d), 200.0};
}

Tails moments(const Case& c) {
  double m1 = 0, m2 = 0;
  for (int j = 0; j < c.m(); ++j) m1 += c.weight[j] * c.df[j], m2 += c.weight[j] * c.weight[j] * c.df[j];
  const auto g = lm::own::gamma_inc(0.5 * m1 * m1 / m2, 0.5 * c.q * m1 / m2);
  return {g.log_p, g.log_q, 1.0};
}

struct Worst {
  double ulp = 0, ulp_l = 0, absolute = 0;
  std::vector<double> relative;  // error of the probability relative to itself
  int bad = 0, n = 0;
  std::string where, where_bad;
};

void add(Worst& w, const Case& c, const Tails& t) {
  const bool lower = c.log_cdf[0] < c.log_ccdf[0];
  const double hi = lower ? c.log_cdf[0] : c.log_ccdf[0], lo = lower ? c.log_cdf[1] : c.log_ccdf[1];
  const double y = lower ? t.log_cdf : t.log_ccdf;
  ++w.n;
  w.absolute = std::max(w.absolute, std::isfinite(y) ? std::fabs(std::exp(y) - std::exp(hi)) : std::exp(hi));
  if (!std::isfinite(y)) {
    if (w.bad++ == 0) w.where_bad = c.show();
    return;
  }
  const double e = std::fabs(bench::error_in(y, hi, lo, hi));
  if (e > w.ulp) w.ulp = e, w.where = c.show();
  w.relative.push_back(std::fabs(std::expm1((y - hi) - lo)));
  if (hi > -690.0) {
    const double p = std::exp(hi), rel = std::fabs(std::expm1((y - hi) - lo));
    w.ulp_l = std::max(w.ulp_l, rel * p / bench::ulp_of(p) / std::max(1.0, -hi));
  }
}

void report_accuracy(const std::vector<Case>& cases, const char* name, Tails (*f)(const Case&)) {
  std::map<std::string, Worst> sets;
  double most = 0;
  for (const auto& c : cases) {
    const Tails t = f(c);
    most = std::max(most, t.work);
    add(sets[c.set], c, t);
    add(sets["all"], c, t);
  }
  for (auto& [set, w] : sets) {
    std::sort(w.relative.begin(), w.relative.end());
    const double median = w.relative.empty() ? 0.0 : w.relative[w.relative.size() / 2];
    std::printf("%-11s %-10s n %3d | log: max %9.3g ulp | p: max %9.3g ulpL, %9.3g absolute, median %8.2g relative | not finite %d%s%s | worst %s\n", name,
                set.c_str(), w.n, w.ulp, w.ulp_l, w.absolute, median, w.bad, w.bad ? " first " : "", w.where_bad.c_str(),
                w.where.c_str());
  }
  if (most > 0) std::printf("%-11s largest number of points or terms %.0f\n", name, most);
  std::fflush(stdout);
}

void scan(const std::vector<Case>& cases) {
  for (const double phi : {0.4, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2})
    for (const double tol : {1e-7, 1e-9, 1e-12}) {
      Worst w;
      std::vector<int> points;
      int open = 0;
      for (const auto& c : cases) {
        const double top = *std::max_element(c.weight.begin(), c.weight.end());
        const lm::detail_weighted_chi_square::contour_options o{phi, tol, 12};
        const bool lower = c.log_cdf[0] < c.log_ccdf[0];
        const auto r = lower ? lm::detail_weighted_chi_square::contour_tail<false>(c.q / top, c.weight.data(), c.df.data(), c.m(), top, o)
                             : lm::detail_weighted_chi_square::contour_tail<true>(c.q / top, c.weight.data(), c.df.data(), c.m(), top, o);
        points.push_back(r.points);
        open += !r.converged;
        add(w, c, {r.value, r.value, 0.0});
      }
      std::sort(points.begin(), points.end());
      std::printf("phi %.1f tolerance %.0e | log max %9.3g ulp | p max %9.3g ulpL | points: median %d, max %d | not converged %d | worst %s\n",
                  phi, tol, w.ulp, w.ulp_l, points[points.size() / 2], points.back(), open, w.where.c_str());
    }
}

void report_time(const std::vector<Case>& cases) {
  const std::pair<const char*, Tails (*)(const Case&)> all[] = {
      {"contour", contour}, {"ruben", ruben}, {"imhof", imhof}, {"saddlepoint", saddlepoint}, {"moments", moments}};
  std::map<std::string, std::vector<Case>> sets;
  for (const auto& c : cases)
    if (c.log_cdf[0] < -1e-12) sets[c.set].push_back(c);  // q up to an upper tail of 1e-12
  for (const auto& [name, f] : all)
    for (auto& [set, v] : sets) {
      // each call by itself, the minimum of three; a mixed order, so that a set cut at one second is still a sample of it
      std::shuffle(v.begin(), v.end(), std::mt19937(1));
      std::vector<double> ns;
      double sum = 0, spent = 0;
      for (const auto& c : v) {
        if (spent > 1.0) break;
        double best = 1e300;
        int inner = 1;  // calls in one reading, so that a reading is well above the resolution of the clock
        for (int r = 0; r < 3; ++r) {
          const auto t0 = std::chrono::steady_clock::now();
          for (int k = 0; k < inner; ++k) sum += f(c).log_cdf;
          const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          spent += t;
          if (t < 2e-5 && inner == 1) {
            inner = 100, r = -1;
            continue;
          }
          best = std::min(best, t / inner);
          if (t > 0.01) break;
        }
        ns.push_back(best * 1e9);
      }
      std::sort(ns.begin(), ns.end());
      if (sum == 12345.678) std::printf(" ");
      std::printf("%-11s %-10s %3zu of %3zu cases, ns per call: median %11.0f, largest %11.0f\n", name, set.c_str(), ns.size(),
                  v.size(), ns[ns.size() / 2], ns.back());
      std::fflush(stdout);
    }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return std::fprintf(stderr, "usage: math_weighted_chi_square <reference dir> [acc|scan|time]\n"), 1;
  const Kokkos::ScopeGuard guard;
  const auto cases = bench::read_weighted_chi_square_cases(argv[1]);
  const std::string what = argc > 2 ? argv[2] : "acc";
  if (what == "scan") return scan(cases), 0;
  if (what == "time") return report_time(cases), 0;
  report_accuracy(cases, "contour", contour);
  report_accuracy(cases, "ruben", ruben);
  report_accuracy(cases, "imhof", imhof);
  report_accuracy(cases, "saddlepoint", saddlepoint);
  report_accuracy(cases, "moments", moments);
}
