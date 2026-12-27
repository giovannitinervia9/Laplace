// Rows integrated in closed form given the positions of the break-points: the sum over given nodes and its gradient
// against mpmath (tools/reference/engine_break_point_positions.py), the integral against
// tools/reference/engine_break_point_histories.py and against a normal probability, and the refusals.

#include <laplace/engine/break_point_positions.hpp>
#include <laplace/math/normal.hpp>

#include <Kokkos_Core.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace le = laplace::engine;

namespace break_point_positions_test {

using numbers = std::vector<double>;

// The largest errors measured on gcc are written beside each bound.
constexpr double bound_value = 2e-10;     // 5.1e-11, with variances of 1e-6; 6.8e-14 elsewhere
constexpr double bound_gradient = 2e-10;  // 5.9e-11 in the same case; 8.9e-13 elsewhere
constexpr double bound_integral = 1e-11;  // 1.8e-12
constexpr double bound_order = 2e-9;      // 6.6e-10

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

struct answer {
  double value = 0.0, value_with_gradient = 0.0, order = 0.0, order_with_gradient = 0.0;
  numbers mean, covariance, y, variance, order_mean, order_covariance;
};

// The four functions in a kernel, for one subject.
answer evaluate(const subject& s) {
  const int n = static_cast<int>(s.z.size()), K = s.K, p0 = static_cast<int>(s.mean.size()), packed = p0 * (p0 + 1) / 2;
  numbers in;
  std::vector<int> at{0};
  const auto add = [&](const numbers& v) {
    in.insert(in.end(), v.begin(), v.end());
    at.push_back(static_cast<int>(in.size()));
  };
  for (const auto* v : {&s.z, &s.y, &s.variance, &s.mean, &s.covariance}) add(*v);
  std::vector<int> interval, count(2, 0);
  for (const auto& set : s.nodes) {
    add(set.x);
    add(set.log_weight);
    count[&set - s.nodes.data()] = static_cast<int>(set.x.size());
    interval.insert(interval.end(), set.interval.begin(), set.interval.end());
  }
  while (at.size() < 9) at.push_back(static_cast<int>(in.size()));
  in.push_back(0.0);
  interval.push_back(0);
  Kokkos::View<double*, Kokkos::LayoutRight> data("data", in.size());
  Kokkos::View<int*, Kokkos::LayoutRight> below("below", interval.size());
  const auto data_h = Kokkos::create_mirror_view(data);
  const auto below_h = Kokkos::create_mirror_view(below);
  for (std::size_t i = 0; i < in.size(); ++i) data_h(i) = in[i];
  for (std::size_t i = 0; i < interval.size(); ++i) below_h(i) = interval[i];
  Kokkos::deep_copy(data, data_h);
  Kokkos::deep_copy(below, below_h);
  const int per_outputs = 4 + 2 * (p0 + packed) + 2 * n;
  Kokkos::View<double*, Kokkos::LayoutRight> out("out", static_cast<std::size_t>(per_outputs));
  Kokkos::View<double*, Kokkos::LayoutRight> work("work", le::break_point_positions_work_size(n));
  const int kind = s.kind, m = s.per_panel, n0 = count[0], n1 = count[1];
  const double z0 = s.z0;
  Kokkos::Array<int, 9> o{};
  for (int i = 0; i < 9; ++i) o[static_cast<std::size_t>(i)] = at[static_cast<std::size_t>(i)];
  Kokkos::parallel_for(
      "break_point_positions", 1, KOKKOS_LAMBDA(const int) {
        const double* d = data.data();
        le::break_point_subject u;
        u.kind = static_cast<le::break_point_kind>(kind);
        u.n_break_points = K;
        u.n_rows = n;
        u.z0 = z0;
        u.z = d + o[0];
        u.y = d + o[1];
        u.variance = d + o[2];
        u.mean = d + o[3];
        u.covariance = d + o[4];
        const le::break_point_nodes nodes[2] = {{n0, d + o[5], d + o[6], below.data()}, {n1, d + o[7], d + o[8], below.data() + n0}};
        double* r = out.data();
        const le::break_point_gradient g{r + 4, r + 4 + p0, r + 4 + p0 + packed, r + 4 + p0 + packed + n};
        const le::break_point_gradient h{r + 4 + p0 + packed + 2 * n, r + 4 + 2 * p0 + packed + 2 * n, nullptr, nullptr};
        r[0] = le::break_point_positions_log_density(u, nodes, m, work.data());
        r[1] = le::break_point_positions_log_density_gradient(u, nodes, m, work.data(), g);
        r[2] = le::break_point_positions_log_order_probability(u, nodes, m);
        r[3] = le::break_point_positions_log_order_probability_gradient(u, nodes, m, h);
      });
  const auto r = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  answer a;
  a.value = r(0);
  a.value_with_gradient = r(1);
  a.order = r(2);
  a.order_with_gradient = r(3);
  int i = 4;
  const auto take = [&](numbers& v, int length) {
    for (int j = 0; j < length; ++j) v.push_back(r(i++));
  };
  take(a.mean, p0);
  take(a.covariance, packed);
  take(a.y, n);
  take(a.variance, n);
  take(a.order_mean, p0);
  take(a.order_covariance, packed);
  return a;
}

node_set make_nodes(const numbers& z, double lo, double hi, double width, int per_panel) {
  node_set s;
  const int n = static_cast<int>(z.size()), q = le::break_point_node_count(z.data(), n, lo, hi, width, per_panel);
  s.x.resize(static_cast<std::size_t>(q));
  s.log_weight.resize(s.x.size());
  s.interval.resize(s.x.size());
  le::break_point_make_nodes(z.data(), n, lo, hi, width, per_panel, s.x.data(), s.log_weight.data(), s.interval.data());
  return s;
}

using fields = std::map<std::string, numbers>;

std::vector<std::pair<std::string, fields>> read_sums() {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/engine_break_point_positions.csv");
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

subject subject_of(const std::string& name, const fields& f) {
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
double worst(const numbers& a, const numbers& reference) {
  REQUIRE(a.size() == reference.size());
  double d = 0.0, top = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    d = std::max(d, std::isnan(a[i]) ? INFINITY : std::abs(a[i] - reference[i]));
    top = std::max(top, std::abs(reference[i]));
  }
  return top > 0.0 ? d / top : d;
}

// Two independent positions and nothing else that matters: means m, standard deviations s.
subject two_positions(double m0, double s0, double m1, double s1, double width) {
  subject s;
  s.K = 2;
  s.z0 = 5.0;
  for (int j = 0; j < 18; ++j) s.z.push_back(0.3 + 0.55 * j + 0.1 * std::sin(3.0 * j));
  s.y.assign(18, 0.0);
  s.variance.assign(18, 1.0);
  s.mean = {0.0, 0.0, 0.5, m0, 0.5, m1};
  s.covariance.assign(21, 0.0);
  const double variance[6] = {1.0, 1.0, 1.0, s0 * s0, 1.0, s1 * s1};
  for (int i = 0; i < 6; ++i) s.covariance[static_cast<std::size_t>(i * (i + 1) / 2 + i)] = variance[i];
  s.nodes = {make_nodes(s.z, m0 - 10.0 * s0, m0 + 10.0 * s0, width * s0, 6), make_nodes(s.z, m1 - 10.0 * s1, m1 + 10.0 * s1, width * s1, 6)};
  return s;
}

bool all_nan(const numbers& v) {
  return std::all_of(v.begin(), v.end(), [](double x) { return std::isnan(x); });
}

}  // namespace break_point_positions_test

using namespace break_point_positions_test;

TEST_CASE("break_point_positions: the sum over given nodes and its gradient against mpmath") {
  for (const auto& [name, f] : read_sums()) {
    CAPTURE(name);
    const answer a = evaluate(subject_of(name, f));
    const double value = std::abs(a.value - f.at("value")[0]);
    const double mean = worst(a.mean, f.at("d_mean")), covariance = worst(a.covariance, f.at("d_covariance"));
    const double y = worst(a.y, f.at("d_y")), variance = worst(a.variance, f.at("d_variance"));
    MESSAGE("MEASURE " << name << " value " << value << " of " << f.at("value")[0] << " mean " << mean << " covariance " << covariance << " y " << y
                       << " variance " << variance);
    CHECK(value < bound_value);
    CHECK(std::max({mean, covariance, y, variance}) < bound_gradient);
    CHECK(std::abs(a.value_with_gradient - a.value) <= 1e-15 * std::max(1.0, std::abs(a.value)));
    if (!f.contains("order")) continue;
    const double order = std::abs(a.order - f.at("order")[0]);
    const double order_mean = worst(a.order_mean, f.at("order_d_mean")), order_covariance = worst(a.order_covariance, f.at("order_d_covariance"));
    MESSAGE("MEASURE " << name << " order " << order << " mean " << order_mean << " covariance " << order_covariance);
    CHECK(order < bound_value);
    CHECK(std::max(order_mean, order_covariance) < bound_gradient);
    CHECK(a.order_with_gradient == a.order);
  }
}

TEST_CASE("break_point_positions: the integral over the positions, each with nodes of its own") {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/engine_break_point_histories.csv");
  REQUIRE(in.good());
  std::string line;
  std::getline(in, line);
  while (std::getline(in, line)) {
    std::stringstream ss(line);
    std::string cell;
    std::vector<std::string> cells;
    while (std::getline(ss, cell, ',')) cells.push_back(cell);
    subject s;
    s.name = cells[0];
    s.kind = std::stoi(cells[1]);
    s.K = std::stoi(cells[2]);
    const int n = std::stoi(cells[3]), nd = s.kind == 2 ? 2 : 1, p0 = 2 + (nd + 1) * s.K;
    std::size_t at = 4;
    const auto next = [&] { return std::strtod(cells[at++].c_str(), nullptr); };
    const auto take = [&](numbers& v, int length) {
      for (int i = 0; i < length; ++i) v.push_back(next());
    };
    s.z0 = next();
    const double lo = next(), hi = next();
    for (auto* v : {&s.z, &s.y, &s.variance}) take(*v, n);
    take(s.mean, p0);
    take(s.covariance, p0 * (p0 + 1) / 2);
    const double value_hi = next(), value = value_hi + next(), order_hi = next(), order = order_hi + next();
    for (int k = 0; k < s.K; ++k) {
      const int p = 2 + k * (nd + 1) + nd;
      const double m = s.mean[static_cast<std::size_t>(p)], sd = std::sqrt(s.covariance[static_cast<std::size_t>(p * (p + 1) / 2 + p)]);
      s.nodes.push_back(make_nodes(s.z, std::max(lo, m - 10.0 * sd), std::min(hi, m + 10.0 * sd), 0.5 * sd, 6));
    }
    if (s.K > 2) continue;
    CAPTURE(s.name);
    const answer a = evaluate(s);
    MESSAGE("MEASURE " << s.name << " integral " << a.value - value << " order " << a.order - order);
    CHECK(std::abs(a.value - value) < bound_integral);
    CHECK(std::abs(a.order - order) < bound_integral);
  }
}

TEST_CASE("break_point_positions: the probability of the order against a normal probability") {
  const double sds[5][2] = {{0.7, 0.7}, {0.05, 0.7}, {0.7, 0.05}, {3.0, 0.3}, {0.05, 0.05}};
  for (const auto& s : sds) {
    const double reference = std::log(laplace::math::Phi(0.1 / std::sqrt(s[0] * s[0] + s[1] * s[1])));
    const answer a = evaluate(two_positions(5.0, s[0], 5.1, s[1], 1.0));
    MESSAGE("MEASURE standard deviations " << s[0] << " " << s[1] << " error " << a.order - reference);
    CHECK(std::abs(a.order - reference) < bound_order);
  }
}

TEST_CASE("break_point_positions: refusals, no rows and an impossible order") {
  const subject good = two_positions(4.0, 0.5, 6.0, 0.5, 1.0);
  const auto refused = [](const subject& s) {
    const answer a = evaluate(s);
    return std::isnan(a.value) && std::isnan(a.value_with_gradient) && all_nan(a.mean) && all_nan(a.covariance) && all_nan(a.y) && all_nan(a.variance);
  };
  CHECK_FALSE(refused(good));
  subject s = good;
  s.per_panel = 17;
  CHECK(refused(s));
  s.per_panel = 5;  // the sets do not come in runs of 5
  s.nodes[0].x.pop_back();
  s.nodes[0].log_weight.pop_back();
  s.nodes[0].interval.pop_back();
  CHECK(refused(s));
  s = good;
  s.variance[3] = 0.0;
  CHECK(refused(s));
  s = good;
  s.covariance[9] = 0.0;
  CHECK(refused(s));
  s = good;
  s.covariance[18] = 0.25;  // positions with correlation 1
  CHECK(refused(s));
  s = good;
  s.nodes[1] = {};
  CHECK(refused(s));

  // Without rows the density is that of the order.
  s = good;
  s.z = s.y = s.variance = {};
  for (auto& set : s.nodes) std::fill(set.interval.begin(), set.interval.end(), 0);
  const answer empty = evaluate(s);
  CHECK(std::abs(empty.value - empty.order) < 1e-14);

  // Every node of the first position is above those of the second.
  s = two_positions(8.0, 0.05, 2.0, 0.05, 1.0);
  const answer never = evaluate(s);
  CHECK(never.value == -INFINITY);
  CHECK(never.value_with_gradient == -INFINITY);
  CHECK(std::all_of(never.mean.begin(), never.mean.end(), [](double x) { return x == 0.0; }));
}
