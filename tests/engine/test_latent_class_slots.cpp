// Latent-class passes above 32 local slots and 64 design entries per unit, against the mpmath references of g3
// through copies of its coefficients.
#include "latent_class_wide.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace latent_class_test;

constexpr int g3_n_global = 11;
constexpr double copies_inner_bound = 1e-14;
constexpr double copies_outer_bound = 5e-14;

double copy_weight(int j) { return 1.0 + 0.25 * j; }

double copy_weight_sq_sum(int m) {
  double s = 0.0;
  for (int j = 0; j < m; ++j) {
    const double w = copy_weight(j);
    s += w * w;
  }
  return s;
}

le::row_model_spec copied_spec(const latent_data& d, int m) {
  le::row_model_spec s = wide_spec("g3", d);
  const int n = static_cast<int>(d.y.size());
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  s.n_global = g3_n_global * m;
  s.design.clear();
  struct fixed_col {
    int predictor;
    const std::vector<double>* values;
    int coordinate;
  };
  const fixed_col cols[g3_n_global] = {
      {0, &one, 0}, {0, &d.x, 1}, {1, &one, 6}, {2, &one, 2}, {2, &d.x, 3}, {3, &one, 7},
      {4, &one, 4}, {4, &d.x, 5}, {5, &one, 8}, {6, &one, 9}, {7, &one, 10},
  };
  for (const auto& col : cols) {
    for (int j = 0; j < m; ++j) {
      const double wj = copy_weight(j);
      std::vector<double> scaled(static_cast<std::size_t>(n));
      for (int i = 0; i < n; ++i) scaled[static_cast<std::size_t>(i)] = (*col.values)[static_cast<std::size_t>(i)] * wj;
      s.design.push_back(le::design_column(col.predictor, scaled, col.coordinate * m + j));
    }
  }
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.design.push_back(le::design_group_effect(s, 2, one, 0));
  s.design.push_back(le::design_group_effect(s, 4, one, 0));
  return s;
}

// J+ v
std::vector<double> to_copies(const std::vector<double>& v, int m) {
  const int N = static_cast<int>(v.size());
  const int G = N - g3_n_global;
  const int Np = g3_n_global * m + G;
  const double S = copy_weight_sq_sum(m);
  std::vector<double> out(static_cast<std::size_t>(Np), 0.0);
  for (int c = 0; c < g3_n_global; ++c)
    for (int j = 0; j < m; ++j)
      out[static_cast<std::size_t>(c * m + j)] = (copy_weight(j) / S) * v[static_cast<std::size_t>(c)];
  for (int g = 0; g < G; ++g)
    out[static_cast<std::size_t>(g3_n_global * m + g)] = v[static_cast<std::size_t>(g3_n_global + g)];
  return out;
}

// J' v
std::vector<double> pull(const std::vector<double>& v, int m) {
  const int N = static_cast<int>(v.size());
  const int G = N - g3_n_global;
  const int Np = g3_n_global * m + G;
  std::vector<double> out(static_cast<std::size_t>(Np), 0.0);
  for (int c = 0; c < g3_n_global; ++c)
    for (int j = 0; j < m; ++j)
      out[static_cast<std::size_t>(c * m + j)] = copy_weight(j) * v[static_cast<std::size_t>(c)];
  for (int g = 0; g < G; ++g)
    out[static_cast<std::size_t>(g3_n_global * m + g)] = v[static_cast<std::size_t>(g3_n_global + g)];
  return out;
}

// J' A J (A is N by N row-major)
std::vector<double> pull_matrix(const std::vector<double>& A, int m) {
  const int N = static_cast<int>(std::llround(std::sqrt(static_cast<double>(A.size()))));
  const int G = N - g3_n_global;
  const int Np = g3_n_global * m + G;
  std::vector<int> orig(static_cast<std::size_t>(Np));
  std::vector<double> wt(static_cast<std::size_t>(Np));
  for (int c = 0; c < g3_n_global; ++c)
    for (int j = 0; j < m; ++j) {
      const std::size_t p = static_cast<std::size_t>(c * m + j);
      orig[p] = c;
      wt[p] = copy_weight(j);
    }
  for (int g = 0; g < G; ++g) {
    const std::size_t p = static_cast<std::size_t>(g3_n_global * m + g);
    orig[p] = g3_n_global + g;
    wt[p] = 1.0;
  }
  std::vector<double> out(static_cast<std::size_t>(Np) * Np, 0.0);
  for (int r = 0; r < Np; ++r)
    for (int c = 0; c < Np; ++c)
      out[static_cast<std::size_t>(r) * Np + c] =
          wt[static_cast<std::size_t>(r)] * wt[static_cast<std::size_t>(c)] *
          A[static_cast<std::size_t>(orig[static_cast<std::size_t>(r)]) * N + orig[static_cast<std::size_t>(c)]];
  return out;
}

// J+ A J+' (A is N by N row-major)
std::vector<double> push_matrix(const std::vector<double>& A, int m) {
  const int N = static_cast<int>(std::llround(std::sqrt(static_cast<double>(A.size()))));
  const int G = N - g3_n_global;
  const int Np = g3_n_global * m + G;
  const double S = copy_weight_sq_sum(m);
  std::vector<int> orig(static_cast<std::size_t>(Np));
  std::vector<double> wt(static_cast<std::size_t>(Np));
  for (int c = 0; c < g3_n_global; ++c)
    for (int j = 0; j < m; ++j) {
      const std::size_t p = static_cast<std::size_t>(c * m + j);
      orig[p] = c;
      wt[p] = copy_weight(j) / S;
    }
  for (int g = 0; g < G; ++g) {
    const std::size_t p = static_cast<std::size_t>(g3_n_global * m + g);
    orig[p] = g3_n_global + g;
    wt[p] = 1.0;
  }
  std::vector<double> out(static_cast<std::size_t>(Np) * Np, 0.0);
  for (int r = 0; r < Np; ++r)
    for (int c = 0; c < Np; ++c)
      out[static_cast<std::size_t>(r) * Np + c] =
          wt[static_cast<std::size_t>(r)] * wt[static_cast<std::size_t>(c)] *
          A[static_cast<std::size_t>(orig[static_cast<std::size_t>(r)]) * N + orig[static_cast<std::size_t>(c)]];
  return out;
}

struct force_scratch_guard {
  force_scratch_guard() { le::detail_scratch::force_scratch_route = true; }
  ~force_scratch_guard() { le::detail_scratch::force_scratch_route = false; }
};

void check_copies(int m, bool require_wide_design = false) {
  const latent_data data = read_data("g3");
  const auto model = le::build_row_model(copied_spec(data, m), g3_mixture::n_params);
  REQUIRE(model.view.n_local() == g3_n_global * m + 1);
  if (require_wide_design) REQUIRE(model.view.width > 64);

  const int Np = model.n_coordinates();
  const std::vector<std::string> points = {"ordinary", "close", "rare"};
  for (const std::string& point : points) {
    const outer_reference r = read_outer_reference("g3", point);
    const int N = static_cast<int>(r.x.size());
    const std::vector<double> xp = to_copies(r.x, m);
    REQUIRE(static_cast<int>(xp.size()) == Np);

    const auto v = run<g3_mixture>(model, xp, le::row_quantity::value);
    const auto g = run<g3_mixture>(model, xp, le::row_quantity::gradient);
    const auto h = run<g3_mixture>(model, xp, le::row_quantity::observed_information);
    const auto c = run<g3_mixture>(model, xp, le::row_quantity::complete_data_information);
    const double eF = std::abs(v.value - r.F) / std::max(1.0, std::abs(r.F));
    const double eg = object_error(g.gradient, pull(r.g, m));
    const double eH = object_error(dense_information(model, h), pull_matrix(r.H, m));
    const double eC = object_error(dense_information(model, c), pull_matrix(r.C, m));

    std::vector<double> Hi(static_cast<std::size_t>(N) * N, 0.0);
    for (int row = 0; row < N; ++row)
      for (int col = 0; col < N; ++col)
        Hi[static_cast<std::size_t>(row) * N + col] = (row == col ? r.d[row] : 0.0) + r.w[row] * r.w[col];
    const std::vector<double> Hip = push_matrix(Hi, m);
    const std::vector<std::vector<double>> dirs = {to_copies(r.v0, m), to_copies(r.v1, m)};

    const std::vector<double> tau3 = outer4_test::run_outer_tau<latent_list<g3_mixture>>(model, xp, Hip);
    CHECK(model.view.outer_route_taken == le::row_accumulator_route::scratch);
    const std::vector<double> out4 = outer4_test::run_outer_order4<latent_list<g3_mixture>>(model, xp, Hip, dirs);
    CHECK(model.view.outer_route_taken == le::row_accumulator_route::scratch);
    const le::outer_pass_layout lo{Np, 2, model.view.information_size};
    REQUIRE(static_cast<int>(tau3.size()) == Np);
    REQUIRE(static_cast<int>(out4.size()) == lo.size(4));

    const std::vector<double> tau4(out4.begin(), out4.begin() + Np);
    CHECK(object_error(tau4, tau3) <= 1e-13);

    const double etau = object_error(tau3, pull(r.tau, m));
    const double eT0 = object_error(dense_layout(model, out4.data() + lo.third_direction(0)), pull_matrix(r.T0, m));
    const double eT1 = object_error(dense_layout(model, out4.data() + lo.third_direction(1)), pull_matrix(r.T1, m));
    const std::vector<double> q4 = {out4[static_cast<std::size_t>(lo.fourth_pair(0))],
                                    out4[static_cast<std::size_t>(lo.fourth_pair(1))],
                                    out4[static_cast<std::size_t>(lo.fourth_pair(2))]};
    const double eq = object_error(q4, r.q);

    MESSAGE("g3 copies (m=" << m << ") [" << point << "] F: " << eF << ", g: " << eg << ", H: " << eH << ", C: " << eC
                            << ", tau: " << etau << ", T0: " << eT0 << ", T1: " << eT1 << ", q: " << eq);
    CHECK(std::isfinite(v.value));
    CHECK(eF <= copies_inner_bound);
    CHECK(eg <= copies_inner_bound);
    CHECK(eH <= copies_inner_bound);
    CHECK(eC <= copies_inner_bound);
    CHECK(etau <= copies_outer_bound);
    CHECK(eT0 <= copies_outer_bound);
    CHECK(eT1 <= copies_outer_bound);
    CHECK(eq <= copies_outer_bound);
  }
}

}  // namespace

TEST_CASE("latent class slots: 45 local slots against mpmath") { check_copies(4); }

TEST_CASE("latent class slots: 89 local slots and 91 design entries against mpmath") { check_copies(8, true); }

TEST_CASE("latent class slots: the scratch route gives the numbers of the stack") {
  auto m = le::build_row_model(wide_spec("g3"), g3_mixture::n_params);
  m.view.device_stack_memory_share = 0.9;  // at 0.25 a card whose threads need 4.8 GB for this frame takes the scratch route
  const outer_reference r = read_outer_reference("g3", "ordinary");
  const int N = m.n_coordinates();
  std::vector<double> Hi(static_cast<std::size_t>(N) * N, 0.0);
  for (int row = 0; row < N; ++row)
    for (int col = 0; col < N; ++col)
      Hi[static_cast<std::size_t>(row) * N + col] = (row == col ? r.d[row] : 0.0) + r.w[row] * r.w[col];
  const std::vector<std::vector<double>> dirs = {r.v0, r.v1};

  const auto g_stack = run<g3_mixture>(m, r.x, le::row_quantity::gradient);
  const auto h_stack = run<g3_mixture>(m, r.x, le::row_quantity::observed_information);
  const auto o_stack = outer4_test::run_outer_order4<latent_list<g3_mixture>>(m, r.x, Hi, dirs);
#if !defined(KOKKOS_ENABLE_CUDA)
  REQUIRE(m.view.outer_route_taken == le::row_accumulator_route::stack);
#endif
  if (m.view.outer_route_taken != le::row_accumulator_route::stack) {
    MESSAGE("the frame of the outer pass does not fit in the stack of this card: nothing to compare");
    return;
  }

  le::row_assembly g_scratch, h_scratch;
  std::vector<double> o_scratch;
  {
    const force_scratch_guard guard;
    g_scratch = run<g3_mixture>(m, r.x, le::row_quantity::gradient);
    h_scratch = run<g3_mixture>(m, r.x, le::row_quantity::observed_information);
    o_scratch = outer4_test::run_outer_order4<latent_list<g3_mixture>>(m, r.x, Hi, dirs);
    CHECK(m.view.outer_route_taken == le::row_accumulator_route::scratch);
  }

  CHECK(object_error(g_scratch.gradient, g_stack.gradient) <= 1e-15);
  CHECK(object_error(dense_information(m, h_scratch), dense_information(m, h_stack)) <= 1e-15);
  CHECK(object_error(o_scratch, o_stack) <= 1e-15);
}

TEST_CASE("latent class slots: a scratch memory limit too small is refused") {
  auto s = copied_spec(read_data("g3"), 4);
  s.scratch_memory_limit = 1000;
  std::string msg;
  try {
    (void)le::build_row_model(s, g3_mixture::n_params);
  } catch (const std::invalid_argument& e) {
    msg = e.what();
  }
  REQUIRE(!msg.empty());
  CHECK(msg.find("latent classes") != std::string::npos);
  CHECK(msg.find("45 local slots") != std::string::npos);
}
