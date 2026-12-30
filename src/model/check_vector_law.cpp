// The checks of a law of several numbers: its density on the plane, and the derivatives that a fit reads.
#include "check_law_parts.hpp"

#include <laplace/math/elementary.hpp>
#include <laplace/math/quadrature.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace laplace::model::detail_check_law {

namespace {

constexpr double infinity = distrib::distrib_infinity;

struct plane_density {
  const checkable_vector_law* law = nullptr;
  const double* parameters = nullptr;
  double mean[2] = {}, sd[2] = {};
};

struct second_coordinate_integrand {
  const plane_density* density = nullptr;
  double first = 0.0;
  LAPLACE_HD double operator()(double second) const {
    KOKKOS_IF_ON_HOST((const double y[2] = {first, second};
                       return math::exp(density->law->log_density(density->parameters, y));))
    KOKKOS_IF_ON_DEVICE((return (void)second, 0.0;))
  }
};

struct first_coordinate_integrand {
  const plane_density* density = nullptr;
  bool* converged = nullptr;
  LAPLACE_HD double operator()(double first) const {
    // with heavy tails the second number is as far out as the first
    KOKKOS_IF_ON_HOST((const double width = density->sd[1] * std::max(1.0, std::abs(first - density->mean[0]) / density->sd[0]);
                       const auto r = math::quad::panels_quad(second_coordinate_integrand{density, first}, -infinity,
                                                              infinity, density->mean[1], width, nullptr, 0);
                       if (!r.converged) *converged = false;
                       return r.value;))
    KOKKOS_IF_ON_DEVICE((return (void)first, 0.0;))
  }
};

using numbers = std::vector<double>;

class vector_law_checker : law_check_report {
 public:
  vector_law_checker(const std::string& name, const checkable_vector_law& law, const law_check_step& step)
      : law_check_report(name, step), law_(law), shape_(law.shape()), P_(shape_.parameters.size()) {
    build_points();
  }

  std::vector<law_check_row> run() {
    check_density();
    check_derivatives();
    begin("the draws");
    not_checked("only the draws of a law of one number are checked");
    return rows_;
  }

 private:
  static constexpr int draws_per_point = 3;
  const checkable_vector_law& law_;
  checked_vector_shape shape_;
  std::size_t P_;
  std::vector<numbers> points_;
  std::vector<std::vector<numbers>> responses_;  // of each point; none when the law has no draws

  void build_points() {
    std::vector<numbers> lines{numbers(P_, 0.0)};
    for (std::size_t j = 0; j < P_; ++j)
      for (double t : {1.0, -1.0}) {
        lines.emplace_back(P_, 0.0);
        lines.back()[j] = t;
      }
    for (double t : {0.5, -0.7}) {
      lines.emplace_back(P_);
      for (std::size_t j = 0; j < P_; ++j) lines.back()[j] = j % 2 == 0 ? t : -t;
    }
    for (numbers& t : lines)
      for (std::size_t j = 0; j < P_; ++j) t[j] = value_inside(shape_.parameters[j].lower, shape_.parameters[j].upper, t[j]);
    points_ = std::move(lines);

    if (!law_.operations().abilities().draws) return;
    engine::unit_law_rows rows;
    for (const numbers& theta : points_)
      for (int r = 0; r < draws_per_point; ++r, ++rows.n_units) {
        rows.parameters.insert(rows.parameters.end(), theta.begin(), theta.end());
        if (shape_.counts_trials) rows.data.push_back(10.0);
      }
    const numbers y = law_.operations().unit_draws(law_.instance(), rows, 20261228ULL, 0);
    const std::size_t d = y.size() / static_cast<std::size_t>(rows.n_units);
    responses_.resize(points_.size());
    for (std::size_t i = 0; i < static_cast<std::size_t>(rows.n_units); ++i)
      responses_[i / draws_per_point].emplace_back(y.begin() + static_cast<std::ptrdiff_t>(i * d),
                                                   y.begin() + static_cast<std::ptrdiff_t>((i + 1) * d));
  }

  std::string named(std::size_t j) const { return detail_names::quoted(shape_.parameters[j].name); }

  std::string place(const numbers& theta, const numbers& y = {}) const {
    std::string s;
    for (std::size_t j = 0; j < P_; ++j)
      s += (j ? ", " : "") + shape_.parameters[j].name + " = " + number_text(theta[j]);
    for (std::size_t k = 0; k < y.size(); ++k) s += (k ? ", " : " and the response (") + number_text(y[k]);
    return y.empty() ? s : s + ")";
  }

  double reach(const numbers& theta, std::size_t j) const {
    const checked_parameter& p = shape_.parameters[j];
    return std::min({std::max(1.0, std::abs(theta[j])), theta[j] - p.lower, p.upper - theta[j]});
  }

  void check_density() {
    begin("the density");
    if (!shape_.on_the_plane) return not_checked("only the density of two numbers on the whole plane is integrated");
    if (!law_.operations().abilities().means_and_variances)
      return not_checked("the law gives no mean and no variance, and the integral needs them");
    int done = 0;
    for (std::size_t i = 0; i < points_.size() && done < 3; ++i) {  // each takes a double integral
      const numbers m = law_.operations().unit_means_and_variances(law_.instance(), {1, points_[i], {}, {}});
      if (!std::all_of(m.begin(), m.end(), [](double x) { return std::isfinite(x); })) continue;
      const plane_density f{&law_, points_[i].data(), {m[0], m[1]}, {std::sqrt(m[2]), std::sqrt(m[3])}};
      bool converged = true;
      const auto r = math::quad::panels_quad(first_coordinate_integrand{&f, &converged}, -infinity, infinity, f.mean[0],
                                             f.sd[0], nullptr, 0);
      if (!converged || !r.converged) continue;
      ++done;
      if (!(std::abs(r.value - 1.0) <= 1e-7))
        fail(place(points_[i]), "the integral is " + number_text(r.value) + " and must be 1");
    }
    if (done > 0) passed();
    else not_checked("the integral did not converge");
  }

  // One order of derivatives: number e of `exact` is the derivative of number e / n of `below` along direction e % n of
  // the n directions.
  struct derivative_check {
    std::string title;
    std::vector<std::string> names;
    std::function<numbers(const double*, const double*)> exact, below;
    std::vector<numbers> directions;
  };

  void run_check(const derivative_check& c) {
    begin(c.title);
    if (responses_.empty()) return not_checked("the law gives no draws, and the check takes its responses from them");
    std::vector<bool> decided(c.names.size(), false);
    for (std::size_t i = 0; i < points_.size(); ++i)
      for (const numbers& y : responses_[i]) {
        const numbers& theta = points_[i];
        const std::string at = place(theta, y);
        const numbers value = c.exact(theta.data(), y.data());
        const double size = largest_of(value);
        for (std::size_t e = 0; e < value.size(); ++e)
          if (!std::isfinite(value[e])) fail(at, c.names[e] + " is " + number_text(value[e]));
        const std::size_t n = c.directions.size();
        for (std::size_t k = 0; k < n; ++k) {
          double room = infinity;
          for (std::size_t j = 0; j < P_; ++j)
            if (c.directions[k][j] != 0.0) room = std::min(room, reach(theta, j) / std::abs(c.directions[k][j]));
          const central_difference d = difference_of(
              [&](double t) {
                numbers moved = theta;
                for (std::size_t j = 0; j < P_; ++j) moved[j] += t * c.directions[k][j];
                return c.below(moved.data(), y.data());
              },
              room);
          if (!d.usable) continue;
          for (std::size_t e = k; e < value.size(); e += n)
            if (agrees(at, c.names[e], value[e], d, e / n, size)) decided[e] = true;
        }
      }
    finish_decided(decided, c.names);
  }

  void check_derivatives() {
    std::vector<numbers> axes(P_, numbers(P_, 0.0));
    numbers u(P_), v(P_);
    std::vector<std::string> one(P_), two(P_ * P_), entry(P_ * P_);
    for (std::size_t j = 0; j < P_; ++j) {
      axes[j][j] = 1.0;
      u[j] = (j % 2 == 0 ? 1.0 : -1.0) / std::sqrt(static_cast<double>(P_));
      v[j] = std::cos(static_cast<double>(j + 1));
      one[j] = "the derivative in " + named(j);
      for (std::size_t i = 0; i < P_; ++i) {
        two[i * P_ + j] = "the derivative in " + named(i) + ", " + named(j);
        entry[i * P_ + j] = "the entry " + named(i) + ", " + named(j);
      }
    }
    const auto value = [this](const double* p, const double* y) { return numbers{law_.log_density(p, y)}; };
    const auto first = [this](const double* p, const double* y) { return law_.first(p, y); };
    const auto second = [this](const double* p, const double* y) { return law_.second(p, y); };
    const auto third = [this, u](const double* p, const double* y) { return law_.third(p, y, u.data()); };
    const auto third_along_v = [this, third, v](const double* p, const double* y) {
      const numbers c = third(p, y);
      double s = 0.0;
      for (std::size_t i = 0; i < P_; ++i)
        for (std::size_t j = 0; j < P_; ++j) s += v[i] * c[i * P_ + j] * v[j];
      return numbers{s};
    };
    const auto fourth = [this, u, v](const double* p, const double* y) {
      return numbers{law_.fourth(p, y, u.data(), v.data())};
    };
    run_check({"the first derivatives of the log-density in the parameters", one, first, value, axes});
    run_check({"the second derivatives of the log-density in the parameters", two, second, first, axes});
    run_check({"the third derivatives of the log-density, along a direction", entry, third, second, {u}});
    run_check({"the fourth derivatives of the log-density, along two directions", {"the derivative"}, fourth, third_along_v, {u}});
  }
};

}  // namespace

std::vector<law_check_row> check_vector_law(const std::string& name, const checkable_vector_law& law,
                                            const law_check_step& step) {
  return vector_law_checker(name, law, step).run();
}

}  // namespace laplace::model::detail_check_law
