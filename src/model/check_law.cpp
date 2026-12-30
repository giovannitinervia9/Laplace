// The check of a law by its own functions (laplace::model): the laws of one number.
#include <laplace/model/check_law.hpp>
#include <laplace/model/model_error.hpp>

#include <laplace/math/elementary.hpp>
#include <laplace/math/quadrature.hpp>

#include "check_law_parts.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace laplace::model {

namespace {

using detail_check_law::central_difference;
using detail_check_law::difference_of;
using detail_check_law::largest_of;
using detail_check_law::number_text;
using detail_check_law::sorted_indices;
using detail_check_law::value_inside;
using detail_names::quoted;

struct seen_law_base {
  const checkable_univariate_law* law = nullptr;
  const double* parameters = nullptr;
  const double* data = nullptr;
  double lower = 0.0;
  double upper = 0.0;
  double middle = 0.0;
  double width = 1.0;
  distrib::distrib_kinks kinks{};
  int atoms = 0;
  double atom[8] = {};
  double atom_mass[8] = {};

  LAPLACE_HD double support_lower() const { return lower; }
  LAPLACE_HD double support_upper() const { return upper; }
  LAPLACE_HD double center() const { return middle; }
  LAPLACE_HD double scale() const { return width; }
  LAPLACE_HD distrib::distrib_kinks y_kinks() const { return kinks; }
  LAPLACE_HD double logpdf(double y) const {
    KOKKOS_IF_ON_HOST((return law->log_density({parameters, data, y});))
    KOKKOS_IF_ON_DEVICE((return (void)y, 0.0;))
  }
  LAPLACE_HD double logpmf(double y) const { return logpdf(y); }
};

struct seen_continuous_law : seen_law_base {
  static constexpr distrib::distrib_kind kind = distrib::distrib_kind::continuous;
  static constexpr int n_atoms = 8;
  LAPLACE_HD double atom_point(int i) const {
    return i < atoms ? atom[i] : Kokkos::Experimental::quiet_NaN_v<double>;
  }
  LAPLACE_HD double atom_log_mass(int i) const {
    return i < atoms ? atom_mass[i] : -distrib::distrib_infinity;
  }
};

struct seen_discrete_law : seen_law_base {
  static constexpr distrib::distrib_kind kind = distrib::distrib_kind::discrete;
};

// The products of the first derivatives, whose expectation is the expected information even where the density has a kink.
struct score_product_integrand {
  const checkable_univariate_law* law = nullptr;
  const double* parameters = nullptr;
  const double* data = nullptr;
  LAPLACE_HD void operator()(double y, double* out) const {
    KOKKOS_IF_ON_HOST((
        const std::vector<double> g = law->density_derivative(0, 1, {parameters, data, y});
        for (int m = 0; m < 36; ++m) out[m] = 0.0;
        int m = 0;
        for (std::size_t i = 0; i < g.size(); ++i)
          for (std::size_t j = i; j < g.size() && m < 36; ++j) out[m++] = g[i] * g[j];))
    KOKKOS_IF_ON_DEVICE(((void)y; for (int m = 0; m < 36; ++m) out[m] = 0.0;))
  }
};

struct continuous_density_integrand {
  const seen_continuous_law* seen = nullptr;
  LAPLACE_HD double operator()(double y) const {
    return distrib::detail_generic::at_an_atom(*seen, y) ? 0.0 : math::exp(seen->logpdf(y));
  }
};

// 1 for after < y <= up_to.
struct interval_indicator_integrand {
  double after = 0.0, up_to = 0.0;
  LAPLACE_HD double operator()(double y) const { return y > after && y <= up_to ? 1.0 : 0.0; }
};

struct moment_integrand {
  double mean = 0.0;
  LAPLACE_HD void operator()(double y, double* out) const {
    out[0] = y;
    const double d = y - mean;
    out[1] = d * d;
  }
};

struct test_point {
  std::vector<double> parameters;
  std::vector<double> data;
  checked_law_range range;
  std::vector<double> responses;
};

class law_checker : detail_check_law::law_check_report {
 public:
  law_checker(std::string name, const checkable_univariate_law& law, law_check_step step)
      : law_check_report(std::move(name), std::move(step)), law_(law), shape_(law.shape()),
        P_(static_cast<int>(shape_.parameters.size())) {
    build_points();
  }

  std::vector<law_check_row> run() {
    check_density();
    check_density_derivatives();
    check_response_derivatives();
    check_information();
    check_cumulative();
    check_quantiles();
    check_moments();
    check_engine_derivatives();
    check_draws();
    return rows_;
  }

 private:
  const checkable_univariate_law& law_;
  checked_law_shape shape_;
  int P_ = 0;
  std::vector<test_point> points_;
  bool unintegrable_atoms_ = false;

  std::string place_text(const std::vector<double>& params, const std::vector<double>& data,
                         std::optional<double> response = std::nullopt) const {
    std::string s;
    for (int j = 0; j < P_; ++j) {
      if (!s.empty()) s += ", ";
      s += shape_.parameters[static_cast<std::size_t>(j)].name + " = " +
           number_text(params[static_cast<std::size_t>(j)]);
    }
    for (std::size_t q = 0; q < shape_.data_fields.size(); ++q) {
      if (!s.empty()) s += ", ";
      s += shape_.data_fields[q] + " = " + number_text(data[q]);
    }
    if (response.has_value()) s += (s.empty() ? "the response " : " and the response ") + number_text(*response);
    return s;
  }

  std::string index_names(const std::vector<int>& idx, int in_response = 0) const {
    std::string s;
    for (int j : idx) {
      if (!s.empty()) s += ", ";
      s += quoted(shape_.parameters[static_cast<std::size_t>(j)].name);
    }
    for (int r = 0; r < in_response; ++r) {
      if (!s.empty()) s += ", ";
      s += "the response";
    }
    return s;
  }

  static const double* data_ptr(const std::vector<double>& v) { return v.empty() ? nullptr : v.data(); }

  seen_law_base make_seen_base(const test_point& pt) const {
    seen_law_base b;
    b.law = &law_;
    b.parameters = data_ptr(pt.parameters);
    b.data = data_ptr(pt.data);
    b.lower = pt.range.lower;
    b.upper = pt.range.upper;
    b.middle = pt.range.center;
    b.width = pt.range.scale;
    b.kinks = pt.range.response_kinks;
    b.atoms = static_cast<int>(std::min<std::size_t>(pt.range.atom_points.size(), 8));
    for (int i = 0; i < b.atoms; ++i) {
      b.atom[i] = pt.range.atom_points[static_cast<std::size_t>(i)];
      b.atom_mass[i] = pt.range.atom_log_masses[static_cast<std::size_t>(i)];
    }
    return b;
  }

  seen_continuous_law make_seen_continuous(const test_point& pt) const {
    seen_continuous_law s;
    static_cast<seen_law_base&>(s) = make_seen_base(pt);
    return s;
  }

  seen_discrete_law make_seen_discrete(const test_point& pt) const {
    seen_discrete_law s;
    static_cast<seen_law_base&>(s) = make_seen_base(pt);
    return s;
  }

  void build_points() {
    std::vector<std::vector<double>> lines;
    lines.emplace_back(static_cast<std::size_t>(P_), 0.0);
    for (int j = 0; j < P_; ++j) {
      for (double v : {1.0, -1.0}) {
        std::vector<double> t(static_cast<std::size_t>(P_), 0.0);
        t[static_cast<std::size_t>(j)] = v;
        lines.push_back(std::move(t));
      }
    }
    {
      std::vector<double> t1(static_cast<std::size_t>(P_)), t2(static_cast<std::size_t>(P_));
      for (int j = 0; j < P_; ++j) {
        t1[static_cast<std::size_t>(j)] = (j % 2 == 0) ? 0.5 : -0.5;
        t2[static_cast<std::size_t>(j)] = (j % 2 == 0) ? -0.7 : 0.7;
      }
      lines.push_back(std::move(t1));
      lines.push_back(std::move(t2));
    }
    const std::vector<double> data_levels = shape_.data_fields.empty() ? std::vector<double>{0.0}
                                                                       : std::vector<double>{1.0, 10.0};
    for (const auto& t : lines) {
      std::vector<double> theta(static_cast<std::size_t>(P_));
      for (int j = 0; j < P_; ++j) {
        const auto& p = shape_.parameters[static_cast<std::size_t>(j)];
        double v = value_inside(p.lower, p.upper, t[static_cast<std::size_t>(j)]);
        bool near_kink = false;
        for (int k = 0; k < p.axis_kinks.count; ++k)
          if (std::abs(v - p.axis_kinks.point[k]) <= 1e-2) near_kink = true;
        if (near_kink) v = value_inside(p.lower, p.upper, t[static_cast<std::size_t>(j)] + 0.25);
        theta[static_cast<std::size_t>(j)] = v;
      }
      for (double dl : data_levels) {
        test_point pt;
        pt.parameters = theta;
        if (!shape_.data_fields.empty()) pt.data.assign(shape_.data_fields.size(), dl);
        pt.range = law_.range({data_ptr(pt.parameters), data_ptr(pt.data), 0.0});
        if (shape_.discrete ? !pt.range.atom_points.empty() : pt.range.atom_points.size() > 8)
          unintegrable_atoms_ = true;
        pt.responses = build_responses(pt.range);
        points_.push_back(std::move(pt));
      }
    }
  }

  std::vector<double> build_responses(const checked_law_range& r) const {
    constexpr double offsets[6] = {-2.0, -1.0, -0.5, 0.3, 1.0, 2.0};
    std::vector<double> ys;
    for (double m : offsets) {
      double y = r.center + m * r.scale;
      if (!std::isfinite(y)) continue;
      if (shape_.discrete) {
        y = std::round(y);
        if (y >= r.lower && y <= r.upper) ys.push_back(y);
      } else {
        if (!(y > r.lower + 1e-3 * r.scale && y < r.upper - 1e-3 * r.scale)) continue;
        bool bad = false;
        for (int k = 0; k < r.response_kinks.count; ++k)
          if (std::abs(y - r.response_kinks.point[k]) <= 1e-2 * r.scale) bad = true;
        for (double a : r.atom_points)
          if (std::abs(y - a) <= 1e-2 * r.scale) bad = true;
        if (!bad) ys.push_back(y);
      }
    }
    if (ys.empty() && !shape_.discrete && std::isfinite(r.lower) && std::isfinite(r.upper) && r.upper > r.lower) {
      for (double f : {0.25, 0.5, 0.75}) ys.push_back(r.lower + f * (r.upper - r.lower));
    }
    std::sort(ys.begin(), ys.end());
    if (shape_.discrete) ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
    return ys;
  }

  double reach_in_parameter(int j, const test_point& pt, std::optional<double> response) const {
    const auto& p = shape_.parameters[static_cast<std::size_t>(j)];
    const double th = pt.parameters[static_cast<std::size_t>(j)];
    const double scale = std::max(1.0, std::abs(th));
    double reach = scale;
    if (std::isfinite(p.lower)) reach = std::min(reach, th - p.lower);
    if (std::isfinite(p.upper)) reach = std::min(reach, p.upper - th);
    const double kink_min = 1e-6 * scale;
    for (int k = 0; k < p.axis_kinks.count; ++k) {
      const double dist = std::abs(th - p.axis_kinks.point[k]);
      if (dist < kink_min) return 0.0;
      reach = std::min(reach, dist);
    }
    if (response.has_value()) {
      const auto pk = law_.parameter_kinks(j, {data_ptr(pt.parameters), data_ptr(pt.data), *response});
      for (int k = 0; k < pk.count; ++k) {
        const double dist = std::abs(th - pk.point[k]);
        if (dist < kink_min) return 0.0;
        reach = std::min(reach, dist);
      }
    }
    return reach;
  }

  double reach_in_response(double y, const checked_law_range& r) const {
    double reach = r.scale;
    if (std::isfinite(r.lower)) reach = std::min(reach, y - r.lower);
    if (std::isfinite(r.upper)) reach = std::min(reach, r.upper - y);
    for (int k = 0; k < r.response_kinks.count; ++k) reach = std::min(reach, std::abs(y - r.response_kinks.point[k]));
    for (double a : r.atom_points) reach = std::min(reach, std::abs(y - a));
    return reach;
  }

  bool response_inside_moved(const std::vector<double>& moved, const std::vector<double>& data, double y) const {
    const checked_law_range mr = law_.range({data_ptr(moved), data_ptr(data), 0.0});
    return shape_.discrete ? (y >= mr.lower && y <= mr.upper) : (y > mr.lower && y < mr.upper);
  }

  // Compares order-K parameter derivatives against central differences of order K - 1.
  // When n_groups > 1 (expected information), each group occupies a contiguous block of components.
  void compare_parameter_order(
      int K, int n_groups, bool use_responses, std::vector<bool>& decided, std::vector<std::string>& names,
      const std::function<std::vector<double>(const test_point&, double)>& new_fn,
      const std::function<std::vector<double>(const std::vector<double>&, const std::vector<double>&, double)>& old_fn,
      const std::function<std::string(int, const std::vector<int>&)>& label_fn,
      const std::function<std::string(int, const std::vector<int>&)>& undecided_label_fn,
      const std::function<bool(const test_point&, double)>& skip_fn = {}) {
    const auto new_idx = sorted_indices(P_, K);
    const auto old_idx = sorted_indices(P_, K - 1);
    const std::size_t n_k = new_idx.size();
    const std::size_t n_prev = old_idx.size();
    std::vector<std::size_t> old_pos(n_k, 0);
    for (std::size_t c = 0; c < n_k; ++c) {
      std::vector<int> prefix(new_idx[c].begin(), new_idx[c].end() - 1);
      const auto it = std::lower_bound(old_idx.begin(), old_idx.end(), prefix);
      old_pos[c] = static_cast<std::size_t>(it - old_idx.begin());
    }
    const std::size_t total = static_cast<std::size_t>(n_groups) * n_k;
    decided.resize(total, false);
    names.resize(total);
    for (int g = 0; g < n_groups; ++g)
      for (std::size_t c = 0; c < n_k; ++c)
        names[static_cast<std::size_t>(g) * n_k + c] = undecided_label_fn(g, new_idx[c]);

    auto run_at = [&](const test_point& pt, std::optional<double> resp) {
      const double y = resp.value_or(0.0);
      if (skip_fn && skip_fn(pt, y)) return;
      const std::vector<double> nv = new_fn(pt, y);
      if (nv.size() != total) return;
      const double size = largest_of(nv);
      const std::string place = place_text(pt.parameters, pt.data, resp);
      for (int g = 0; g < n_groups; ++g) {
        for (std::size_t c = 0; c < n_k; ++c) {
          const double v = nv[static_cast<std::size_t>(g) * n_k + c];
          if (!std::isfinite(v)) fail(place, label_fn(g, new_idx[c]) + " is " + number_text(v));
        }
      }
      for (int j = 0; j < P_; ++j) {
        const double reach = reach_in_parameter(j, pt, resp);
        if (!(reach > 0.0)) continue;
        const central_difference diff = difference_of(
            [&](double t) -> std::vector<double> {
              std::vector<double> moved = pt.parameters;
              moved[static_cast<std::size_t>(j)] += t;
              const auto& p = shape_.parameters[static_cast<std::size_t>(j)];
              if (!(moved[static_cast<std::size_t>(j)] > p.lower && moved[static_cast<std::size_t>(j)] < p.upper))
                return {};
              if (resp.has_value() && !response_inside_moved(moved, pt.data, y)) return {};
              return old_fn(moved, pt.data, y);
            },
            reach);
        if (!diff.usable || diff.value.size() != static_cast<std::size_t>(n_groups) * n_prev) continue;
        for (int g = 0; g < n_groups; ++g) {
          for (std::size_t c = 0; c < n_k; ++c) {
            if (new_idx[c].back() != j) continue;
            const std::size_t fi = static_cast<std::size_t>(g) * n_k + c;
            const std::size_t oi = static_cast<std::size_t>(g) * n_prev + old_pos[c];
            if (agrees(place, label_fn(g, new_idx[c]), nv[fi], diff, oi, size)) decided[fi] = true;
          }
        }
      }
    };

    for (const auto& pt : points_) {
      if (use_responses) {
        for (double y : pt.responses) run_at(pt, y);
      } else {
        run_at(pt, std::nullopt);
      }
    }
  }

  // The probability of after < y <= up_to by the density; the ends may be infinite.
  math::quad::quad_result probability_between(const test_point& pt, double after, double up_to) const {
    if (shape_.discrete)
      return distrib::expectation_by_integral(make_seen_discrete(pt), interval_indicator_integrand{after, up_to});
    const seen_continuous_law seen = make_seen_continuous(pt);
    math::quad::quad_result r = math::quad::panels_quad(
        continuous_density_integrand{&seen}, std::max(after, pt.range.lower), std::min(up_to, pt.range.upper),
        pt.range.center, pt.range.scale, pt.range.response_kinks.point, pt.range.response_kinks.count);
    for (std::size_t k = 0; k < pt.range.atom_points.size(); ++k)
      if (pt.range.atom_points[k] > after && pt.range.atom_points[k] <= up_to) r.value += std::exp(pt.range.atom_log_masses[k]);
    return r;
  }

  // the error of a panel without probability is not a number
  static double probability_tolerance(const math::quad::quad_result& r) {
    return 1e-7 + (std::isfinite(r.error) ? 10.0 * r.error : 0.0);
  }

  // 1. Density / probabilities
  void check_density() {
    begin(shape_.discrete ? "the probabilities" : "the density");
    for (const auto& pt : points_) {
      for (double y : pt.responses) {
        const double ld = law_.log_density({data_ptr(pt.parameters), data_ptr(pt.data), y});
        if (!std::isfinite(ld))
          fail(place_text(pt.parameters, pt.data, y), "its logarithm is " + number_text(ld));
      }
    }
    if (unintegrable_atoms_) {
      not_checked("the law has points of mass that the sum may not reach");
      return;
    }
    bool any = false, all = true;
    for (const auto& pt : points_) {
      const math::quad::quad_result r = probability_between(pt, -distrib::distrib_infinity, distrib::distrib_infinity);
      all = all && r.converged;
      if (!r.converged) continue;
      any = true;
      if (!(std::abs(r.value - 1.0) <= probability_tolerance(r))) {
        const std::string what = shape_.discrete ? "the sum is " : "the integral is ";
        fail(place_text(pt.parameters, pt.data), what + number_text(r.value) + " and must be 1");
      }
    }
    if (!any) not_checked("the integral did not converge");
    else passed(all ? "" : "the integral did not converge at some of the values");
  }

  // 2. Parameter derivatives of the log-density
  void check_density_derivatives() {
    for (int K = 1; K <= shape_.density_orders; ++K) {
      begin("the derivatives of order " + std::to_string(K) + " of the log-density in the parameters");
      std::vector<bool> decided;
      std::vector<std::string> names;
      compare_parameter_order(
          K, 1, true, decided, names,
          [&](const test_point& pt, double y) {
            return law_.density_derivative(0, K, {data_ptr(pt.parameters), data_ptr(pt.data), y});
          },
          [&](const std::vector<double>& moved, const std::vector<double>& data, double y) -> std::vector<double> {
            const checked_point cp{data_ptr(moved), data_ptr(data), y};
            return K == 1 ? std::vector<double>{law_.log_density(cp)} : law_.density_derivative(0, K - 1, cp);
          },
          [&](int, const std::vector<int>& idx) { return "the derivative in " + index_names(idx); },
          [&](int, const std::vector<int>& idx) { return index_names(idx); });
      finish_decided(decided, names);
    }
  }

  // 3. Response derivatives of the log-density
  void check_response_derivatives() {
    if (!shape_.response_derivatives) {
      if (!shape_.discrete) {
        begin("the derivatives of the log-density in the response");
        not_checked("the law does not declare them");
      }
      return;
    }
    for (int T = 1; T <= 6; ++T) {
      begin("the derivatives of total order " + std::to_string(T) + " of the log-density, in the response too");
      std::vector<bool> decided;
      std::vector<std::string> names;
      std::vector<std::size_t> offsets(static_cast<std::size_t>(T + 1), 0);
      for (int J = 1; J <= T; ++J) {
        offsets[static_cast<std::size_t>(J)] = names.size();
        const auto idx = sorted_indices(P_, T - J);
        for (const auto& c : idx) names.push_back(index_names(c, J));
      }
      decided.assign(names.size(), false);

      for (const auto& pt : points_) {
        for (double y : pt.responses) {
          const std::string place = place_text(pt.parameters, pt.data, y);
          const double reach = reach_in_response(y, pt.range);
          for (int J = 1; J <= T; ++J) {
            const int K = T - J;
            const auto idx = sorted_indices(P_, K);
            const std::vector<double> nv =
                law_.density_derivative(J, K, {data_ptr(pt.parameters), data_ptr(pt.data), y});
            if (nv.size() != idx.size()) continue;
            for (std::size_t c = 0; c < idx.size(); ++c) {
              if (!std::isfinite(nv[c]))
                fail(place, "the derivative in " + index_names(idx[c], J) + " is " + number_text(nv[c]));
            }
            if (!(reach > 0.0)) continue;
            const central_difference diff = difference_of(
                [&](double t) -> std::vector<double> {
                  const checked_point cp{data_ptr(pt.parameters), data_ptr(pt.data), y + t};
                  return (J == 1 && K == 0) ? std::vector<double>{law_.log_density(cp)}
                                            : law_.density_derivative(J - 1, K, cp);
                },
                reach);
            if (!diff.usable || diff.value.size() != idx.size()) continue;
            for (std::size_t c = 0; c < idx.size(); ++c) {
              if (agrees(place, "the derivative in " + index_names(idx[c], J), nv[c], diff, c, largest_of(nv)))
                decided[offsets[static_cast<std::size_t>(J)] + c] = true;
            }
          }
        }
      }
      finish_decided(decided, names);
    }
  }

  // 4. Expected information and its derivatives
  void check_information() {
    const auto pairs = sorted_indices(P_, 2);
    const int n_pairs = static_cast<int>(pairs.size());
    begin("the expected information");
    if (!shape_.information) {
      not_checked("the law does not declare it");
    } else if (P_ > 8) {
      not_checked("the law has more than eight parameters");
    } else if (unintegrable_atoms_) {
      not_checked("the law has points of mass that the sum may not reach");
    } else {
      bool any_decided = false;
      for (const auto& pt : points_) {
        const std::string place = place_text(pt.parameters, pt.data);
        const std::vector<double> info = law_.information(0, {data_ptr(pt.parameters), data_ptr(pt.data), 0.0});
        double max_info = 0.0;
        for (int m = 0; m < n_pairs; ++m) {
          const double v = std::abs(info[static_cast<std::size_t>(m)]);
          if (std::isfinite(v)) max_info = std::max(max_info, v);  // it may be infinite, and then the integral too
        }
        const score_product_integrand h{&law_, data_ptr(pt.parameters), data_ptr(pt.data)};
        const auto r = shape_.discrete
                           ? distrib::detail_generic::expectation_vec_by_integral<36>(make_seen_discrete(pt), h)
                           : distrib::detail_generic::expectation_vec_by_integral<36>(make_seen_continuous(pt), h);
        for (int m = 0; m < n_pairs; ++m) {
          if (!r.converged[m]) continue;
          any_decided = true;
          const double expected = r.value[m];
          if (!(std::abs(info[static_cast<std::size_t>(m)] - expected) <= 1e-7 * max_info)) {
            const std::string how = shape_.discrete ? "the sum" : "the integral";
            fail(place, "the entry " + index_names(pairs[static_cast<std::size_t>(m)]) + " is " +
                            number_text(info[static_cast<std::size_t>(m)]) + ", and " + how +
                            " of the products of the first derivatives gives " + number_text(expected));
          }
        }
      }
      if (!any_decided) not_checked("the integral did not converge");
      else passed();
    }

    if (!shape_.information_derivatives) {
      begin("the derivatives of the expected information");
      not_checked("the law does not declare them");
      return;
    }
    for (int K = 1; K <= 4; ++K) {
      begin("the derivatives of order " + std::to_string(K) + " of the expected information");
      std::vector<bool> decided;
      std::vector<std::string> names;
      compare_parameter_order(
          K, n_pairs, false, decided, names,
          [&](const test_point& pt, double) {
            return law_.information(K, {data_ptr(pt.parameters), data_ptr(pt.data), 0.0});
          },
          [&](const std::vector<double>& moved, const std::vector<double>& data, double) {
            return law_.information(K - 1, {data_ptr(moved), data_ptr(data), 0.0});
          },
          [&](int g, const std::vector<int>& idx) {
            return "the entry " + index_names(pairs[static_cast<std::size_t>(g)]) + ", derived in " + index_names(idx) +
                   ",";
          },
          [&](int g, const std::vector<int>& idx) {
            return index_names(pairs[static_cast<std::size_t>(g)]) + " in " + index_names(idx);
          },
          [&](const test_point& pt, double) {  // an information that is infinite has no derivatives
            return !std::isfinite(largest_of(law_.information(0, {data_ptr(pt.parameters), data_ptr(pt.data), 0.0})));
          });
      finish_decided(decided, names);
    }
  }

  // 5. Cumulative function and its derivatives
  void check_cumulative() {
    begin("the cumulative function");
    if (!shape_.cumulative) {
      not_checked("the law does not declare it: Laplace computes it from the density");
    } else if (unintegrable_atoms_) {
      not_checked("the law has points of mass that the sum may not reach");
    } else {
      bool any_converged = false;
      const std::string tail_msg = shape_.discrete ? "the probabilities have the sum " : "the density has the integral ";
      for (const auto& pt : points_) {
        const std::size_t m = pt.responses.size();
        if (m == 0) continue;
        std::vector<double> F(m), S(m);
        for (std::size_t i = 0; i < m; ++i) {
          const double y = pt.responses[i];
          const checked_point cp{data_ptr(pt.parameters), data_ptr(pt.data), y};
          F[i] = std::exp(law_.log_cumulative(false, cp));
          S[i] = std::exp(law_.log_cumulative(true, cp));
          if (!std::isfinite(F[i]) || !std::isfinite(S[i]))
            fail(place_text(pt.parameters, pt.data, y),
                 "the cumulative function is " + number_text(F[i]) + " and its complement is " + number_text(S[i]));
          if (std::abs(F[i] + S[i] - 1.0) > 1e-10)
            fail(place_text(pt.parameters, pt.data, y),
                 "the cumulative function is " + number_text(F[i]) + " and its complement is " + number_text(S[i]) +
                     " (their sum must be 1)");
        }
        const std::string place = place_text(pt.parameters, pt.data);
        const auto check_piece = [&](double after, double up_to, double claimed, const std::string& head) {
          const math::quad::quad_result r = probability_between(pt, after, up_to);
          if (!r.converged) return;
          any_converged = true;
          if (!(std::abs(claimed - r.value) <= probability_tolerance(r)))
            fail(place, head + number_text(claimed) + ", and " + tail_msg + number_text(r.value) + " there");
        };
        const std::vector<double>& y = pt.responses;
        check_piece(-distrib::distrib_infinity, y.front(), F.front(), "up to " + number_text(y.front()) + " it is ");
        for (std::size_t i = 0; i + 1 < m; ++i)
          check_piece(y[i], y[i + 1], F[i + 1] - F[i],
                      "between " + number_text(y[i]) + " and " + number_text(y[i + 1]) + " it grows by ");
        check_piece(y.back(), distrib::distrib_infinity, S.back(), "beyond " + number_text(y.back()) + " it leaves ");
      }
      if (!any_converged) not_checked("the integral did not converge");
      else passed();
    }

    if (!shape_.cumulative_derivatives) {
      begin("the derivatives of the cumulative function");
      not_checked("the law does not declare them");
      return;
    }
    for (int K = 1; K <= 6; ++K) {
      begin("the derivatives of order " + std::to_string(K) +
            " of the logarithms of the cumulative function and of its complement");
      std::vector<bool> decided;
      std::vector<std::string> names;
      for (bool upper : {false, true})
        compare_parameter_order(
            K, 1, true, decided, names,
            [&](const test_point& pt, double y) {
              return law_.cumulative_derivative(K, upper, {data_ptr(pt.parameters), data_ptr(pt.data), y});
            },
            [&](const std::vector<double>& moved, const std::vector<double>& data, double y) -> std::vector<double> {
              const checked_point cp{data_ptr(moved), data_ptr(data), y};
              return K == 1 ? std::vector<double>{law_.log_cumulative(upper, cp)}
                            : law_.cumulative_derivative(K - 1, upper, cp);
            },
            [&](int, const std::vector<int>& idx) { return "the derivative in " + index_names(idx); },
            [&](int, const std::vector<int>& idx) { return index_names(idx); },
            [&](const test_point& pt, double y) {  // the logarithm is 0 or infinite there
              const double l = law_.log_cumulative(upper, {data_ptr(pt.parameters), data_ptr(pt.data), y});
              return l == 0.0 || !std::isfinite(l);
            });
      finish_decided(decided, names);
    }
  }

  // 6. Quantiles
  void check_quantiles() {
    begin("the quantiles");
    if (!shape_.quantile) {
      not_checked("the law does not declare them: Laplace computes them from the cumulative function");
      return;
    }
    constexpr double probs[7] = {0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99};
    engine::unit_law_rows rows;
    std::vector<double> pv;
    std::vector<std::size_t> point_of;
    for (std::size_t pi = 0; pi < points_.size(); ++pi) {
      for (double p : probs) {
        rows.parameters.insert(rows.parameters.end(), points_[pi].parameters.begin(), points_[pi].parameters.end());
        rows.data.insert(rows.data.end(), points_[pi].data.begin(), points_[pi].data.end());
        pv.push_back(p);
        point_of.push_back(pi);
        ++rows.n_units;
      }
    }
    const auto& ops = law_.operations();
    const auto inst = law_.instance();
    const std::vector<double> q = ops.unit_quantiles(inst, rows, pv);
    for (std::size_t i = 0; i < q.size(); ++i) {
      if (!std::isfinite(q[i]))
        fail(place_text(points_[point_of[i]].parameters, points_[point_of[i]].data),
             "the quantile of probability " + number_text(pv[i]) + " is " + number_text(q[i]));
    }
    const std::vector<double> l = ops.unit_log_probabilities(inst, rows, q);
    for (std::size_t i = 0; i < q.size(); ++i) {
      const double f0 = std::exp(l[4 * i]);
      const double f1 = std::exp(l[4 * i + 1]);
      if (!(f1 >= pv[i] - 1e-8 && f0 <= pv[i] + 1e-8))
        fail(place_text(points_[point_of[i]].parameters, points_[point_of[i]].data),
             "the quantile of probability " + number_text(pv[i]) + " is " + number_text(q[i]) +
                 ", and the cumulative function is " + number_text(f1) + " there");
    }
    passed();
  }

  // 7. Mean and variance
  void check_moments() {
    begin("the mean and the variance");
    const auto& ops = law_.operations();
    if (!shape_.moments || !ops.abilities().means_and_variances) {
      not_checked("the law does not declare them: Laplace computes them from the density");
      return;
    }
    if (unintegrable_atoms_) {
      not_checked("the law has points of mass that the sum may not reach");
      return;
    }
    engine::unit_law_rows rows;
    for (const auto& pt : points_) {
      rows.parameters.insert(rows.parameters.end(), pt.parameters.begin(), pt.parameters.end());
      rows.data.insert(rows.data.end(), pt.data.begin(), pt.data.end());
      ++rows.n_units;
    }
    const std::vector<double> mv = ops.unit_means_and_variances(law_.instance(), rows);
    bool any_decided = false;
    for (std::size_t i = 0; i < points_.size(); ++i) {
      const double mean = mv[2 * i], var = mv[2 * i + 1];
      if (!std::isfinite(mean) || !std::isfinite(var)) continue;
      const moment_integrand h{mean};
      const auto r = shape_.discrete
                         ? distrib::detail_generic::expectation_vec_by_integral<2>(make_seen_discrete(points_[i]), h)
                         : distrib::detail_generic::expectation_vec_by_integral<2>(make_seen_continuous(points_[i]), h);
      if (!r.converged[0] || !r.converged[1] || !std::isfinite(r.value[0]) || !std::isfinite(r.value[1])) continue;
      any_decided = true;
      const double sd = var >= 0.0 ? std::sqrt(var) : 0.0;
      const std::string place = place_text(points_[i].parameters, points_[i].data);
      if (std::abs(mean - r.value[0]) > 1e-7 * (std::abs(mean) + sd))
        fail(place, "the mean is " + number_text(mean) + ", and the expectation is " + number_text(r.value[0]));
      if (std::abs(var - r.value[1]) > 1e-7 * var)
        fail(place, "the variance is " + number_text(var) + ", and the second central moment is " +
                        number_text(r.value[1]));
    }
    if (!any_decided) not_checked("they are not finite, or the integral did not converge");
    else passed();
  }

  // 8. First derivatives computed by the engine operations
  void check_engine_derivatives() {
    const auto& ops = law_.operations();
    const auto inst = law_.instance();
    const auto one_row = [](const std::vector<double>& p, const std::vector<double>& d) {
      return engine::unit_law_rows{1, p, d, {}};
    };
    std::vector<std::string> pnames(static_cast<std::size_t>(P_));
    for (int j = 0; j < P_; ++j) pnames[static_cast<std::size_t>(j)] = quoted(shape_.parameters[j].name);

    auto check_first = [&](const std::vector<std::string>& comp_labels, std::vector<bool>& decided,
                           std::size_t decided_offset, const test_point& pt, std::optional<double> resp,
                           const std::string& place, const double* nv, bool own,
                           const std::function<double(const std::vector<double>&)>& fn) {
      for (int j = 0; j < P_; ++j) {
        const double reach = reach_in_parameter(j, pt, resp);
        if (!(reach > 0.0)) continue;
        const central_difference diff = difference_of(
            [&](double t) -> std::vector<double> {
              std::vector<double> moved = pt.parameters;
              moved[static_cast<std::size_t>(j)] += t;
              const auto& p = shape_.parameters[static_cast<std::size_t>(j)];
              if (!(moved[static_cast<std::size_t>(j)] > p.lower && moved[static_cast<std::size_t>(j)] < p.upper))
                return {};
              if (resp.has_value() && !response_inside_moved(moved, pt.data, *resp)) return {};
              const double v = fn(moved);
              return std::isfinite(v) ? std::vector<double>{v} : std::vector<double>{};
            },
            reach);
        const std::size_t idx = decided_offset + static_cast<std::size_t>(j);
        const double val = nv[j];
        if (std::isnan(val) && (!own || !diff.usable)) continue;  // an integral of Laplace that did not converge
        if (!std::isfinite(val)) fail(place, comp_labels[idx] + " is " + number_text(val));
        if (!diff.usable) continue;
        if (agrees(place, comp_labels[idx], val, diff, 0, std::abs(val))) decided[idx] = true;
      }
    };

    std::vector<std::string> deriv_labels(static_cast<std::size_t>(P_));
    for (int j = 0; j < P_; ++j) deriv_labels[static_cast<std::size_t>(j)] = "the derivative in " + pnames[j];

    begin("the first derivatives of the cumulative function");
    if (!shape_.cumulative) {
      not_checked("Laplace computes the function from the density");
    } else {
      std::vector<bool> decided(static_cast<std::size_t>(P_), false);
      for (const auto& pt : points_) {
        for (double y : pt.responses) {
          const double f0 = std::exp(ops.unit_log_probabilities(inst, one_row(pt.parameters, pt.data), {y})[1]);
          if (!std::isfinite(f0)) continue;
          const std::vector<double> nv = ops.unit_probability_derivatives(inst, one_row(pt.parameters, pt.data), {y});
          check_first(deriv_labels, decided, 0, pt, y, place_text(pt.parameters, pt.data, y), nv.data(), false,
                      [&](const std::vector<double>& moved) {
                        return std::exp(ops.unit_log_probabilities(inst, one_row(moved, pt.data), {y})[1]);
                      });
        }
      }
      finish_decided(decided, pnames);
    }

    begin("the first derivatives of the quantiles");
    if (shape_.discrete) {
      not_checked("the law is discrete");
    } else if (!shape_.cumulative || !shape_.quantile) {
      not_checked("Laplace computes the function from the density");
    } else {
      std::vector<bool> decided(static_cast<std::size_t>(P_), false);
      for (const auto& pt : points_) {
        for (double p : {0.1, 0.5, 0.9}) {
          const double q0 = ops.unit_quantiles(inst, one_row(pt.parameters, pt.data), {p})[0];
          const std::vector<double>& atoms = pt.range.atom_points;  // the quantile does not move there
          if (!std::isfinite(q0) || std::find(atoms.begin(), atoms.end(), q0) != atoms.end()) continue;
          const std::vector<double> nv = ops.unit_quantile_derivatives(inst, one_row(pt.parameters, pt.data), {p});
          check_first(deriv_labels, decided, 0, pt, std::nullopt, place_text(pt.parameters, pt.data), nv.data(), false,
                      [&](const std::vector<double>& moved) {
                        return ops.unit_quantiles(inst, one_row(moved, pt.data), {p})[0];
                      });
        }
      }
      finish_decided(decided, pnames);
    }

    begin("the first derivatives of the mean and the variance");
    if (!shape_.moments || !ops.abilities().moment_derivatives) {
      not_checked("Laplace computes the function from the density");
    } else {
      std::vector<std::string> mv_names, mv_labels;
      mv_names.reserve(static_cast<std::size_t>(2 * P_));
      mv_labels.reserve(static_cast<std::size_t>(2 * P_));
      for (int j = 0; j < P_; ++j) {
        mv_names.push_back("the mean in " + pnames[static_cast<std::size_t>(j)]);
        mv_labels.push_back("the derivative of the mean in " + pnames[static_cast<std::size_t>(j)]);
      }
      for (int j = 0; j < P_; ++j) {
        mv_names.push_back("the variance in " + pnames[static_cast<std::size_t>(j)]);
        mv_labels.push_back("the derivative of the variance in " + pnames[static_cast<std::size_t>(j)]);
      }
      std::vector<bool> decided(static_cast<std::size_t>(2 * P_), false);
      for (const auto& pt : points_) {
        const std::vector<double> mv0 = ops.unit_means_and_variances(inst, one_row(pt.parameters, pt.data));
        const std::vector<double> nv = ops.unit_mean_and_variance_derivatives(inst, one_row(pt.parameters, pt.data));
        const std::string place = place_text(pt.parameters, pt.data);
        for (int o = 0; o < 2; ++o) {
          if (!std::isfinite(mv0[static_cast<std::size_t>(o)])) continue;
          check_first(mv_labels, decided, static_cast<std::size_t>(o * P_), pt, std::nullopt, place, nv.data() + o * P_,
                      shape_.moment_derivatives,
                      [&](const std::vector<double>& moved) {
                        return ops.unit_means_and_variances(inst, one_row(moved, pt.data))[static_cast<std::size_t>(o)];
                      });
        }
      }
      finish_decided(decided, mv_names);
    }
  }

  // 9. Draws
  void check_draws() {
    begin("the draws");
    if (!shape_.generator) {
      not_checked("the law has no generator: Laplace draws by the quantiles");
      return;
    }
    constexpr int n_draws = 20000;
    constexpr std::uint64_t seed = 20261228ULL;
    const auto& ops = law_.operations();
    const auto inst = law_.instance();
    for (std::size_t pi = 0; pi < points_.size(); ++pi) {
      const auto& pt = points_[pi];
      engine::unit_law_rows rows;
      rows.n_units = n_draws;
      rows.parameters.reserve(static_cast<std::size_t>(n_draws * P_));
      rows.data.reserve(static_cast<std::size_t>(n_draws) * pt.data.size());
      for (int i = 0; i < n_draws; ++i) {
        rows.parameters.insert(rows.parameters.end(), pt.parameters.begin(), pt.parameters.end());
        rows.data.insert(rows.data.end(), pt.data.begin(), pt.data.end());
      }
      std::vector<double> draws = ops.unit_draws(inst, rows, seed, static_cast<std::uint64_t>(n_draws) * pi);
      const std::string place = place_text(pt.parameters, pt.data);
      for (double x : draws)
        if (std::isnan(x)) fail(place, "a draw is NaN");
      std::sort(draws.begin(), draws.end());

      constexpr int n_eval = n_draws / 100;
      engine::unit_law_rows erows;
      erows.n_units = n_eval;
      erows.parameters.reserve(static_cast<std::size_t>(n_eval * P_));
      erows.data.reserve(static_cast<std::size_t>(n_eval) * pt.data.size());
      std::vector<double> vals;
      vals.reserve(n_eval);
      for (int k = 0; k < n_eval; ++k) {
        erows.parameters.insert(erows.parameters.end(), pt.parameters.begin(), pt.parameters.end());
        erows.data.insert(erows.data.end(), pt.data.begin(), pt.data.end());
        vals.push_back(draws[static_cast<std::size_t>((k + 1) * 100 - 1)]);
      }
      const std::vector<double> l = ops.unit_log_probabilities(inst, erows, vals);
      double worst_d = -1.0, worst_v = 0.0, worst_b = 0.0, worst_f = 0.0;
      for (int k = 0; k < n_eval; ++k) {
        const double v = vals[static_cast<std::size_t>(k)];
        const double a = static_cast<double>(std::lower_bound(draws.begin(), draws.end(), v) - draws.begin()) / n_draws;
        const double b = static_cast<double>(std::upper_bound(draws.begin(), draws.end(), v) - draws.begin()) / n_draws;
        const double f0 = std::exp(l[static_cast<std::size_t>(4 * k)]);
        const double f1 = std::exp(l[static_cast<std::size_t>(4 * k + 1)]);
        if (!std::isfinite(f0) || !std::isfinite(f1))
          fail(place, "at " + number_text(v) + " the share of 20000 draws is " + number_text(b) +
                          ", and the cumulative function is " + number_text(f1));
        const double d = std::max(std::abs(a - f0), std::abs(b - f1));
        if (d > worst_d) {
          worst_d = d;
          worst_v = v;
          worst_b = b;
          worst_f = f1;
        }
      }
      if (worst_d > 0.0190)
        fail(place, "at " + number_text(worst_v) + " the share of 20000 draws is " + number_text(worst_b) +
                        ", and the cumulative function is " + number_text(worst_f));
    }
    passed();
  }
};

}  // namespace

std::vector<law_check_row> check_law(const std::string& name, const checkable_law& law, const law_check_step& step) {
  if (const checkable_vector_law* v = law.vector()) return detail_check_law::check_vector_law(name, *v, step);
  return law_checker(name, *law.univariate(), step).run();
}

}  // namespace laplace::model
