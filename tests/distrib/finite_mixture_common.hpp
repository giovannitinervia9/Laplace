// Shared helpers of the finite_mixture_distrib tests (test_finite_mixture_<law>.cpp, one unit per law):
// the reference rows of tools/reference/distrib_finite_mixture.py and the comparison of every value
// against them. Each law's unit instantiates the comparison for its own mixture only.
#pragma once

#include <laplace/distrib/finite_mixture.hpp>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "check_common.hpp"
#include <doctest/doctest.h>

namespace finite_mixture_test {

namespace ld = laplace::distrib;
using laplace_distrib_check::as_vec;

struct reference_row {
  int target = 0;  // 0 log f, 1 log F, 2 log(1 - F)
  double y = 0.0;
  std::vector<double> theta;
  int order = 0;
  std::vector<int> idx;
  double hi = 0.0, lo = 0.0;
};

inline std::vector<reference_row> read_reference(const std::string& name, int P) {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/distrib_finite_mixture_" + name + ".csv");
  REQUIRE(in.good());
  std::string line;
  std::getline(in, line);
  std::vector<reference_row> rows;
  while (std::getline(in, line)) {
    std::stringstream ss(line);
    std::string f;
    std::vector<std::string> c;
    while (std::getline(ss, f, ',')) c.push_back(f);
    REQUIRE((int)c.size() == 2 + P + 1 + 6 + 2 + 1 - 1);
    reference_row r;
    r.target = std::stoi(c[0]);
    r.y = std::strtod(c[1].c_str(), nullptr);
    for (int j = 0; j < P; ++j) r.theta.push_back(std::strtod(c[2 + j].c_str(), nullptr));
    r.order = std::stoi(c[2 + P]);
    for (int j = 0; j < r.order; ++j) r.idx.push_back(std::stoi(c[3 + P + j]));
    r.hi = std::strtod(c[9 + P].c_str(), nullptr);
    r.lo = std::strtod(c[10 + P].c_str(), nullptr);
    rows.push_back(r);
  }
  return rows;
}

template <class M>
M law_at(const std::vector<double>& theta) {
  return ld::distrib_at_unit(M{}, theta.data(), nullptr);
}

// every component of order K of the target, packed
template <class M, int K>
std::vector<double> target_dk(const M& d, int target, double y) {
  constexpr int P = M::n_params;
  if (target == 0) {
    if constexpr (M::kind == ld::distrib_kind::continuous) return as_vec<P, K>(d.template logpdf_dk<K>(y));
    else return as_vec<P, K>(d.template logpmf_dk<K>(y));
  }
  if constexpr (requires { d.log_cdf(0.0); }) {
    if (target == 1) return as_vec<P, K>(d.template log_cdf_dk<K>(y));
    return as_vec<P, K>(d.template log_ccdf_dk<K>(y));
  }
  return {};
}

template <class M>
double target_value(const M& d, int target, double y) {
  if (target == 0) {
    if constexpr (M::kind == ld::distrib_kind::continuous) return d.logpdf(y);
    else return d.logpmf(y);
  }
  if constexpr (requires { d.log_cdf(0.0); }) return target == 1 ? d.log_cdf(y) : d.log_ccdf(y);
  return 0.0;
}

template <class M>
std::vector<double> target_tensor(const M& d, int target, double y, int K) {
  switch (K) {
    case 1: return target_dk<M, 1>(d, target, y);
    case 2: return target_dk<M, 2>(d, target, y);
    case 3: return target_dk<M, 3>(d, target, y);
    case 4: return target_dk<M, 4>(d, target, y);
    case 5: return target_dk<M, 5>(d, target, y);
    default: return target_dk<M, 6>(d, target, y);
  }
}

// Every reference value of the law against the wrapper. The error of a component is relative to the
// largest reference component of its order at its point (the tensor's scale), so that a component that
// vanishes in the limit of separated components is read on the scale of its neighbours. bound[k] is the
// bound of order k (0 the value), err[k] returns the worst measured.
template <class M>
void check_reference(const std::string& name, const double (&bound)[7], double (&err)[7]) {
  constexpr int P = M::n_params;
  const auto rows = read_reference(name, P);
  for (double& e : err) e = 0.0;
  // the scale of each (target, point, order): the largest reference component
  auto key = [](const reference_row& r) {
    std::ostringstream s;
    s << r.target << ' ' << r.y << ' ' << r.order;
    for (double t : r.theta) s << ' ' << t;
    return s.str();
  };
  std::vector<std::pair<std::string, double>> scale;
  auto find_scale = [&](const std::string& k) -> double& {
    for (auto& p : scale)
      if (p.first == k) return p.second;
    scale.push_back({k, 0.0});
    return scale.back().second;
  };
  for (const auto& r : rows) {
    double& s = find_scale(key(r));
    s = std::fmax(s, std::fabs(r.hi));
  }
  std::string last, where[7];
  std::vector<double> tensor;
  for (const auto& r : rows) {
    const M d = law_at<M>(r.theta);
    double v;
    if (r.order == 0) {
      v = target_value(d, r.target, r.y);
    } else {
      const std::string k = key(r);
      if (k != last) tensor = target_tensor(d, r.target, r.y, r.order), last = k;
      v = tensor[laplace_distrib_check::position_of(P, r.idx)];
    }
    const double ref = r.hi + r.lo, s = std::fmax(find_scale(key(r)), 1e-300);
    const double e = std::fabs(v - ref) / (r.order == 0 ? std::fmax(std::fabs(ref), 1e-300) : s);
    if (e > err[r.order]) {
      err[r.order] = e;
      std::ostringstream w;
      w << "target " << r.target << " y " << r.y << " idx";
      for (int i : r.idx) w << ' ' << i;
      w << " value " << v << " reference " << ref;
      where[r.order] = w.str();
    }
    INFO(name << " target " << r.target << " y " << r.y << " order " << r.order << " value " << v << " reference " << ref);
    CHECK(e <= bound[r.order]);
  }
  for (int k = 0; k <= 6; ++k) MESSAGE(name << " order " << k << " worst " << err[k] << " at " << where[k]);
}

}  // namespace finite_mixture_test
