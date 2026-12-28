#pragma once

// The cases of tools/reference/engine_break_point_positions.py: one subject with nodes of its positions.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace break_point_positions_test {

using numbers = std::vector<double>;

struct node_set {
  numbers x, log_weight;
  std::vector<int> interval;
};

struct subject {
  std::string name;
  int kind = 0, K = 0, per_panel = 6;
  double z0 = 0.0;
  numbers z, y, variance, mean, covariance;
  std::vector<node_set> nodes;
};

using fields = std::map<std::string, numbers>;

// The fields of every case of a reference file, in its order.
inline std::vector<std::pair<std::string, fields>> read_cases(const std::string& file) {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/" + file);
  REQUIRE(in.good());
  std::vector<std::pair<std::string, fields>> out;
  for (std::string line; std::getline(in, line);) {
    std::stringstream ss(line);
    std::string name, field, cell;
    std::getline(ss, name, ',');
    std::getline(ss, field, ',');
    if (out.empty() || out.back().first != name) out.push_back({name, {}});
    numbers& v = out.back().second[field];
    while (std::getline(ss, cell, ',')) v.push_back(std::strtod(cell.c_str(), nullptr));
  }
  return out;
}

inline subject subject_of(const std::string& name, const fields& f) {
  subject s;
  const auto& head = f.at("head");
  s.name = name;
  s.kind = static_cast<int>(head[0]);
  s.K = static_cast<int>(head[1]);
  s.per_panel = static_cast<int>(head[3]);
  s.z0 = f.at("z0")[0];
  s.z = f.at("z");
  s.y = f.at("y");
  s.variance = f.at("variance");
  s.mean = f.at("mean");
  s.covariance = f.at("covariance");
  for (int k = 0; k < s.K; ++k) {
    const std::string i = std::to_string(k);
    const auto& at = f.at("interval" + i);
    s.nodes.push_back({f.at("x" + i), f.at("log_weight" + i), std::vector<int>(at.begin(), at.end())});
  }
  return s;
}

// Largest difference, relative to the largest entry.
inline double worst(const numbers& a, const numbers& reference) {
  REQUIRE(a.size() == reference.size());
  double d = 0.0, top = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    d = std::max(d, std::isnan(a[i]) ? INFINITY : std::abs(a[i] - reference[i]));
    top = std::max(top, std::abs(reference[i]));
  }
  return top > 0.0 ? d / top : d;
}

}  // namespace break_point_positions_test
