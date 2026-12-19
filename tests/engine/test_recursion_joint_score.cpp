// Tests for the joint scaled score u = I^{-d} s of several scores (joint_scaled_score, joint_scaled_score_d3,
// joint_scaled_score_d4) on a Student t with mu, log sigma and log nu as predictors: mpmath reference
// (tools/reference/engine_joint_score.py), each order against central differences of the order below, d = 0
// against the log-density's slices, one score against scaled_score, and a singular block, inside Kokkos kernels.

#include <doctest/doctest.h>

#include <laplace/distrib/student_t1.hpp>
#include <laplace/engine/predictor_tensor.hpp>
#include <laplace/engine/recursion_score.hpp>
#include <laplace/engine/row_kernels.hpp>

#include "recursion_models.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace {

namespace le = laplace::engine;
constexpr int E = 3;
constexpr int NT = 35;  // tuples of total order 0 to 4 in 3 predictors

constexpr double reference_bound = 1e-12;   // against mpmath, relative to max(1, |ref|); worst 5.5e-13 (order 4)
constexpr double difference_bound = 2e-8;  // order r against differences of order r - 1, h = 1e-5; worst 4.1e-9
constexpr double single_bound = 1e-13;      // one score against scaled_score; worst 3.6e-14

// the tuples in the order of the loops below (and of itertools.combinations_with_replacement)
std::vector<std::vector<int>> all_tuples() {
  std::vector<std::vector<int>> t = {{}};
  for (int a = 0; a < E; ++a) t.push_back({a});
  for (int a = 0; a < E; ++a)
    for (int b = a; b < E; ++b) t.push_back({a, b});
  for (int a = 0; a < E; ++a)
    for (int b = a; b < E; ++b)
      for (int c = b; c < E; ++c) t.push_back({a, b, c});
  for (int a = 0; a < E; ++a)
    for (int b = a; b < E; ++b)
      for (int c = b; c < E; ++c)
        for (int e = c; e < E; ++e) t.push_back({a, b, c, e});
  return t;
}

struct joint_block {
  int U[4] = {0, 0, 0, 0};
  int n_u = 0;
};

template <int K>
LAPLACE_HD void exp_of(const le::predictor_value<E, K>& x, le::predictor_value<E, K>& o) {
  using namespace laplace::engine;
  const le::predictor_value<E, K>* in[1] = {&x};
  const double e = Kokkos::exp(x.v);
  o.v = e;
  chain_rule_d1<E, 1>(in, &e, o);
  chain_rule_d2<E, 1>(in, &e, &e, o);
  chain_rule_d3<E, 1>(in, &e, &e, &e, o);
  chain_rule_d4<E, 1>(in, &e, &e, &e, &e, o);
  chain_rule_d5<E, 1>(in, &e, &e, &e, &e, &e, o);
}

// mode 0: the joint routines; mode 1: scaled_score at G = U[0] (n_u = 1); mode 2: the slices of the log-density
// (the d = 0 values). res[j * NT + k] for the k-th tuple; ok[0] the joint routines' return values combined.
LAPLACE_HD void joint_score_unit(int mode, const joint_block& blk, double d, double y, double eta0, double eta1,
                                 double eta2, double* res, int* ok) {
  using namespace laplace::engine;
  namespace dr = laplace::engine::detail_recursion;
  constexpr int K = 5, P = 3, NP = E * (E + 1) / 2, ET = E * (E + 1) * (E + 2) / 6;
  constexpr int EQ = E * (E + 1) * (E + 2) * (E + 3) / 24;
  using pv = predictor_value<E, K>;
  const pv v0 = linear_predictor_value<E, K>(0, eta0);
  const pv v1 = linear_predictor_value<E, K>(1, eta1);
  const pv v2 = linear_predictor_value<E, K>(2, eta2);
  pv t1, t2;
  exp_of<K>(v1, t1);
  exp_of<K>(v2, t2);
  const pv* pin[P] = {&v0, &t1, &t2};
  const laplace::distrib::student_t1_distrib dist{v0.v, t1.v, t2.v};
  pv out;
  out.v = detail_rows::log_density(dist, y);
  const auto l1 = detail_rows::log_density_d1(dist, y);
  const auto l2 = detail_rows::log_density_d2(dist, y);
  const auto l3 = detail_rows::log_density_d3(dist, y);
  const auto l4 = detail_rows::log_density_d4(dist, y);
  const auto l5 = detail_rows::log_density_d5(dist, y);
  chain_rule_d1<E, P>(pin, l1.v, out);
  chain_rule_d2<E, P>(pin, l1.v, l2.v, out);
  chain_rule_d3<E, P>(pin, l1.v, l2.v, l3.v, out);
  chain_rule_d4<E, P>(pin, l1.v, l2.v, l3.v, l4.v, out);
  chain_rule_d5<E, P>(pin, l1.v, l2.v, l3.v, l4.v, l5.v, out);

  const int n_u = blk.n_u;
  double u[4], du[4 * E], hu[4 * NP], u3[4 * ET], u4[4 * EQ];
  if (mode == 0) {
    bool b = dr::joint_scaled_score<E, P, 2>(d, blk.U, n_u, dist, pin, out, u, du, hu);
    b = dr::joint_scaled_score_d3<E, P>(d, blk.U, n_u, dist, pin, out, u3) && b;
    b = dr::joint_scaled_score_d4<E, P>(d, blk.U, n_u, dist, pin, out, u4) && b;
    ok[0] = b ? 1 : 0;
  } else if (mode == 1) {
    double work[dr::scaled_score_d34_ws_doubles(E, P)];
    bool b = dr::scaled_score<E, P, 2>(d, blk.U[0], dist, pin, out, u[0], du, hu, work);
    b = dr::scaled_score_d3<E, P>(d, blk.U[0], dist, pin, out, u3, work) && b;
    b = dr::scaled_score_d4<E, P>(d, blk.U[0], dist, pin, out, u4, work) && b;
    ok[0] = b ? 1 : 0;
  }
  for (int j = 0; j < n_u; ++j) {
    int k = 0;
    auto put = [&](const int* t, int m, double joint_value) {
      if (mode == 2) {
        int idx[5] = {blk.U[j], 0, 0, 0, 0};
        for (int q = 0; q < m; ++q) idx[1 + q] = t[q];
        res[j * NT + k] = detail_outer::derivative_at<E, K>(out, idx, m + 1);
      } else {
        res[j * NT + k] = joint_value;
      }
      ++k;
    };
    put(nullptr, 0, u[j]);
    for (int a = 0; a < E; ++a) {
      const int t[1] = {a};
      put(t, 1, du[j * E + a]);
    }
    for (int a = 0; a < E; ++a)
      for (int b = a; b < E; ++b) {
        const int t[2] = {a, b};
        put(t, 2, hu[j * NP + packed_pair(a, b, E)]);
      }
    for (int a = 0; a < E; ++a)
      for (int b = a; b < E; ++b)
        for (int c = b; c < E; ++c) {
          const int t[3] = {a, b, c};
          put(t, 3, u3[j * ET + packed_triple<E>(a, b, c)]);
        }
    for (int a = 0; a < E; ++a)
      for (int b = a; b < E; ++b)
        for (int c = b; c < E; ++c)
          for (int e = c; e < E; ++e) {
            const int t[4] = {a, b, c, e};
            put(t, 4, u4[j * EQ + packed_quad<E>(a, b, c, e)]);
          }
  }
}

std::vector<double> run_joint_score(int mode, const joint_block& blk, double d, double y, const double* eta, int& ok) {
  Kokkos::View<double*> res("joint_score_res", 4 * NT);
  Kokkos::View<int*> okv("joint_score_ok", 1);
  const double e0 = eta[0], e1 = eta[1], e2 = eta[2];
  Kokkos::parallel_for(
      "test_joint_score", Kokkos::RangePolicy<>(0, 1), KOKKOS_LAMBDA(const int) {
        joint_score_unit(mode, blk, d, y, e0, e1, e2, res.data(), okv.data());
      });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), res);
  auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), okv);
  ok = ho(0);
  return std::vector<double>(h.data(), h.data() + blk.n_u * NT);
}

double parse_hex(const std::string& s) { return engine_test::detail::parse_hex(s); }

struct score_reference {
  std::vector<std::array<double, 4>> points;                           // y, eta0, eta1, eta2
  std::map<std::tuple<std::string, std::string, int, int, std::string>, double> values;  // block, d, point, j, tuple
};

score_reference read_reference() {
  score_reference r;
  const std::string dir = LAPLACE_REFERENCE_DIR;
  std::ifstream fp(dir + "/engine_joint_score_points.csv");
  REQUIRE(fp.good());
  std::string line;
  std::getline(fp, line);
  while (std::getline(fp, line)) {
    if (line.empty()) continue;
    const auto c = engine_test::detail::split_csv(line);
    r.points.push_back({parse_hex(c[1]), parse_hex(c[2]), parse_hex(c[3]), parse_hex(c[4])});
  }
  std::ifstream fv(dir + "/engine_joint_score.csv");
  REQUIRE(fv.good());
  std::getline(fv, line);
  while (std::getline(fv, line)) {
    if (line.empty()) continue;
    const auto c = engine_test::detail::split_csv(line);
    r.values[{c[0], c[1], std::stoi(c[2]), std::stoi(c[3]), c[4]}] = parse_hex(c[5]) + parse_hex(c[6]);
  }
  return r;
}

std::string tuple_key(const std::vector<int>& t) {
  std::string s;
  for (std::size_t q = 0; q < t.size(); ++q) s += (q ? ";" : "") + std::to_string(t[q]);
  return s;
}

joint_block block_of(const std::string& name) {
  joint_block b;
  if (name == "b2") {
    b.U[0] = 1, b.U[1] = 2, b.n_u = 2;
  } else {
    b.U[0] = 0, b.U[1] = 1, b.U[2] = 2, b.n_u = 3;
  }
  return b;
}

const std::vector<std::string> d_strings = {"1", "0.5", "0.37", "-0.5"};

}  // namespace

TEST_CASE("engine: joint scaled score against mpmath") {
  const auto ref = read_reference();
  const auto tuples = all_tuples();
  REQUIRE(tuples.size() == NT);
  REQUIRE(ref.points.size() == 2);
  for (const std::string bname : {"b2", "b3"}) {
    const joint_block blk = block_of(bname);
    for (const auto& dstr : d_strings) {
      double worst[5] = {0, 0, 0, 0, 0};
      for (int pi = 0; pi < 2; ++pi) {
        const auto& pt = ref.points[static_cast<std::size_t>(pi)];
        int ok = 0;
        const auto res = run_joint_score(0, blk, std::stod(dstr), pt[0], pt.data() + 1, ok);
        CHECK(ok == 1);
        for (int j = 0; j < blk.n_u; ++j)
          for (int k = 0; k < NT; ++k) {
            const auto& t = tuples[static_cast<std::size_t>(k)];
            const auto it = ref.values.find({bname, dstr, pi, j, tuple_key(t)});
            REQUIRE(it != ref.values.end());
            const double err = std::abs(res[static_cast<std::size_t>(j * NT + k)] - it->second) /
                               std::max(1.0, std::abs(it->second));
            worst[t.size()] = std::max(worst[t.size()], err);
            CHECK(err <= reference_bound);
          }
      }
      MESSAGE(bname << " d=" << dstr << ": orders 0-4 " << worst[0] << " " << worst[1] << " " << worst[2] << " "
                    << worst[3] << " " << worst[4]);
    }
  }
}

TEST_CASE("engine: joint scaled score against differences") {
  const auto tuples = all_tuples();
  const double h = 1e-5;
  const double y = 0.9, eta[3] = {0.1, -0.2, 1.0};
  for (const std::string bname : {"b2", "b3"}) {
    const joint_block blk = block_of(bname);
    for (const double d : {1.0, 0.37}) {
      int ok = 0;
      const auto base = run_joint_score(0, blk, d, y, eta, ok);
      REQUIRE(ok == 1);
      std::vector<std::vector<double>> plus(3), minus(3);
      for (int c = 0; c < 3; ++c) {
        double ep[3] = {eta[0], eta[1], eta[2]}, em[3] = {eta[0], eta[1], eta[2]};
        ep[c] += h, em[c] -= h;
        plus[c] = run_joint_score(0, blk, d, y, ep, ok);
        minus[c] = run_joint_score(0, blk, d, y, em, ok);
      }
      double worst = 0.0;
      // the tuple t (order >= 1) against the difference along t's last index of the tuple without it
      for (int k = 1; k < NT; ++k) {
        auto lower = tuples[static_cast<std::size_t>(k)];
        const int c = lower.back();
        lower.pop_back();
        const int kl = static_cast<int>(std::find(tuples.begin(), tuples.end(), lower) - tuples.begin());
        for (int j = 0; j < blk.n_u; ++j) {
          const double fd = (plus[c][static_cast<std::size_t>(j * NT + kl)] -
                             minus[c][static_cast<std::size_t>(j * NT + kl)]) / (2 * h);
          const double v = base[static_cast<std::size_t>(j * NT + k)];
          const double err = std::abs(v - fd) / std::max(1.0, std::abs(v));
          worst = std::max(worst, err);
          CHECK(err <= difference_bound);
        }
      }
      MESSAGE(bname << " d=" << d << ": worst against differences " << worst);
    }
  }
}

TEST_CASE("engine: joint scaled score at d = 0, one score, and a singular block") {
  const double y = -0.6, eta[3] = {0.3, 0.1, 0.8};
  // d = 0: the joint routines against the slices of the log-density, exactly
  for (const std::string bname : {"b2", "b3"}) {
    const joint_block blk = block_of(bname);
    int ok = 0, ok2 = 0;
    const auto j0 = run_joint_score(0, blk, 0.0, y, eta, ok);
    const auto sl = run_joint_score(2, blk, 0.0, y, eta, ok2);
    CHECK(ok == 1);
    for (std::size_t q = 0; q < j0.size(); ++q) CHECK(j0[q] == sl[q]);
  }
  // one score: the joint routines against scaled_score
  for (const int G : {0, 1, 2}) {
    joint_block blk;
    blk.U[0] = G, blk.n_u = 1;
    for (const double d : {1.0, 0.5, -0.5}) {
      int ok = 0, ok1 = 0;
      const auto j = run_joint_score(0, blk, d, y, eta, ok);
      const auto s = run_joint_score(1, blk, d, y, eta, ok1);
      CHECK(ok == 1);
      CHECK(ok1 == 1);
      double worst = 0.0;
      for (std::size_t q = 0; q < j.size(); ++q) {
        const double err = std::abs(j[q] - s[q]) / std::max(1.0, std::abs(s[q]));
        worst = std::max(worst, err);
        CHECK(err <= single_bound);
      }
      MESSAGE("G=" << G << " d=" << d << ": joint against scaled_score " << worst);
    }
  }
  // a singular block (the same predictor twice): false and NaN
  {
    joint_block blk;
    blk.U[0] = 1, blk.U[1] = 1, blk.n_u = 2;
    int ok = 1;
    const auto r = run_joint_score(0, blk, 0.5, y, eta, ok);
    CHECK(ok == 0);
    for (const double v : r) CHECK(std::isnan(v));
  }
}
