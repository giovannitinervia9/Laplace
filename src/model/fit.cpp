// fit(): the two routes through the engine, and what is read from it at the end.
#include "fit_setup.hpp"

#include "break_point_values.hpp"
#include "infinite_estimates.hpp"
#include "name_list.hpp"
#include "selection.hpp"
#include "ordinal_response.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace laplace::model {

namespace detail_fit {

namespace {

using code = model_error_code;
using optimizers::optimizer_point;
using optimizers::optimizer_vector;

// Calls the user's function after each step of a search, and keeps the exception that it throws apart from the engine's.
// Once it has asked to stop it is not called again, and every search answers its first step with the same request.
class progress_caller {
 public:
  // `fits`: how many the choice among candidate values takes, as far as the plan knows; 0: there is no choice
  progress_caller(const fit_progress_callback& f, std::int64_t fits)
      : call_(f), began_(std::chrono::steady_clock::now()), fits_(fits) {}
  void next_fit() { fits_ = std::max(fits_, ++fit_); }

  optimizers::optimizer_trace trace(fit_phase phase) {
    if (!call_) return {};
    return [this, phase](const optimizers::optimizer_trace_point& p) {
      if (stopped_) return optimizers::optimizer_request::stop;
      if (phase == fit_phase::coefficient_search && p.iteration == 1) ++searches_;
      try {
        stopped_ = call_({.phase = phase, .iteration = p.iteration, .coefficient_searches = searches_, .value = p.value,
                          .decrement = p.decrement, .elapsed_seconds = seconds(),
                          .selection_fit = fit_, .selection_fits = fits_}) == fit_request::stop;
      } catch (...) {
        thrown_ = std::current_exception();
        throw;
      }
      return stopped_ ? optimizers::optimizer_request::stop : optimizers::optimizer_request::proceed;
    };
  }
  common_place_trace trace_of_places() {
    if (!call_) return {};
    return [this](const engine::common_break_point_progress& p) {
      if (stopped_) return optimizers::optimizer_request::stop;
      try {
        stopped_ = call_({.phase = fit_phase::break_point_places, .iteration = p.round, .value = p.value,
                          .elapsed_seconds = seconds()}) == fit_request::stop;
      } catch (...) {
        thrown_ = std::current_exception();
        throw;
      }
      return stopped_ ? optimizers::optimizer_request::stop : optimizers::optimizer_request::proceed;
    };
  }
  double seconds() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - began_).count(); }
  const std::exception_ptr& thrown() const { return thrown_; }
  bool stopped() const { return stopped_; }

 private:
  const fit_progress_callback& call_;
  std::chrono::steady_clock::time_point began_;
  std::exception_ptr thrown_;
  bool stopped_ = false;
  long searches_ = 0;
  std::int64_t fits_ = 0, fit_ = 0;
};

optimizer_vector host_copy(const numbers& v) {
  optimizer_vector o("laplace::model::fit", v.size());
  std::ranges::copy(v, o.data());
  return o;
}
numbers to_numbers(const optimizer_point& v) { return {v.data(), v.data() + v.extent(0)}; }

engine::row_assembly assemble_at(const engine::row_model& m, const numbers& x, engine::row_quantity what) {
  Kokkos::View<double*, engine::row_model_view::mem> at("laplace::model::fit_end", x.size());
  auto host = Kokkos::create_mirror_view(at);
  std::ranges::copy(x, host.data());
  Kokkos::deep_copy(at, host);
  engine::row_assembly a;
  engine::assemble_row_model<engine::law_table>(m, at, what, a);
  return a;
}
double log_likelihood_at(const engine::row_model& m, const numbers& x) {
  return -assemble_at(m, x, engine::row_quantity::value).value;
}

search_summary summary_of(const optimizers::optimizer_report& r, double tolerance) {
  return {.status = status_text(r.status), .value = r.value, .decrement = r.decrement, .tolerance = tolerance,
          .iterations = r.iterations, .value_evaluations = r.value_evaluations,
          .gradient_evaluations = r.gradient_evaluations, .curvature_evaluations = r.curvature_evaluations};
}

// The variances, the coordinates that nothing determines and the centred constants. `entry(j)` is the diagonal of the
// inverse P of the curvature, `times(w)` is P w, `slope(w)` the derivative of w' x in u; `held(j)` says that the inverse
// has a zero row there.
template <class Entry, class Times, class Slope>
void read_inverse(const fit_setup& s, fit_outcome& o, Entry&& entry, Times&& times, Slope&& slope) {
  const std::size_t n = o.x.size();
  numbers diagonal(n, 0.0);
  for (const engine::symmetric_entries* e : {&o.information, &o.penalty_curvature})
    for (std::size_t q = 0; q < e->value.size(); ++q)
      if (e->row[q] == e->column[q]) diagonal[static_cast<std::size_t>(e->row[q])] += e->value[q];
  const auto is_ratio_parameter = [&](int p) {
    const std::string& name = s.lowered.parameters[static_cast<std::size_t>(p)].name;
    return name == "component_weight" || name == "transition" || name == "initial_state";
  };
  const double largest = 1.0 / engine::determined_curvature_limit(s.model.n_data_units());
  o.variance.assign(n, nan);
  for (std::size_t j = 0; j < n; ++j) {
    if (s.roles[j] != integrated || o.at_kink[j]) continue;
    o.variance[j] = entry(static_cast<int>(j));
    if (std::isinf(o.variance[j]) || o.variance[j] * diagonal[j] > largest) o.undetermined.push_back(static_cast<int>(j));
    if (std::ranges::any_of(s.lowered.coordinates[j].parameters, is_ratio_parameter)) {
      numbers e(n, 0.0);
      e[j] = 1.0;
      o.ratio_columns[static_cast<int>(j)] = times(e);
    }
  }
  for (const centred_intercept& c : o.centred) {
    numbers w(n, 0.0);
    w[static_cast<std::size_t>(c.coordinate)] = 1.0;
    for (const auto& [j, mean] : c.means) w[static_cast<std::size_t>(j)] = mean;
    const numbers p = times(w);
    double v = 0.0;
    for (std::size_t j = 0; j < n; ++j) v += w[j] * p[j];
    o.centred_variance.push_back(v);
    // without a coordinate on the criterion the standard error is the one given u, as for the other coefficients
    const bool with_u = std::ranges::any_of(s.on_criterion, [&](int j) { return w[static_cast<std::size_t>(j)] != 0.0; });
    o.centred_slope.push_back(with_u ? slope(w) : numbers{});
  }
}

// Below this many tolerances the second derivative of the criterion is that of a flat direction.
constexpr double flat_curvature_multiple = 200.0;

// A coefficient that goes to infinity is small beside its standard error: below this, the curvature times its square.
constexpr double small_beside_error = 0.01;

// An estimate on its way to infinity is small beside its standard error, in any units.
constexpr double small_beside_own_error = 0.1;

// Keeps in `o` the coordinates of `list`, in order and with the sign that the tables show. The data do determine them.
void keep_infinite(const fit_setup& s, fit_outcome& o, std::vector<infinite_estimate> list) {
  std::ranges::sort(list, {}, &infinite_estimate::coordinate);
  list.erase(std::ranges::unique(list, {}, &infinite_estimate::coordinate).begin(), list.end());
  std::erase_if(list, [&](const infinite_estimate& e) {
    for (const closed_component& c : o.closed)
      if (std::ranges::find(c.coordinates, e.coordinate) != c.coordinates.end()) return true;
    if (s.common_places)
      for (const common_place_search::place& p : s.common_places->places)
        if (p.coordinate == e.coordinate) return true;
    return false;
  });
  for (infinite_estimate& e : list) {
    if (s.lowered.coordinates[static_cast<std::size_t>(e.coordinate)].negated) e.direction = -e.direction;
    std::erase(o.undetermined, e.coordinate);
  }
  o.infinite = std::move(list);
}

// Far out on a flat part a value of the criterion can be wrong by more than its rounding as criterion_rounding() measures it:
// two values are different when this many times that rounding is between them.
constexpr double different_values_multiple = 200.0;

// Below this lowest eigenvalue of S^-1 H a mode is about to disappear (struct vanishing_mode). Where searches ran into such
// a point it was 3e-5 or less, at the maxima of the same models 0.33 or more (docs/numerics.md).
constexpr double vanishing_curvature = 1e-3;

// The rounding of the criterion at u: its largest change under moves of the coordinates too small to change it,
// infinite when it has no value there. `unit`: the length of one unit of each coordinate moved; empty: 1.
double criterion_rounding(engine::law_criterion& c, const numbers& u, double value, const std::vector<std::size_t>& moved,
                          const numbers& unit = {}) {
  double rounding = 0.0;
  for (const double h : {1e-8, -1e-8, 3e-8, -3e-8}) {
    numbers near = u;
    for (std::size_t k = 0; k < moved.size(); ++k) near[moved[k]] += unit.empty() ? h : unit[k] * h;
    const double change = std::abs(c.value(host_copy(near)) - value);
    rounding = std::isnan(change) ? std::numeric_limits<double>::infinity() : std::max(rounding, change);
  }
  return rounding;
}

// The side on which the criterion flattens along the coordinates `moved`, 1 or -1. Neither the slope at u, which can be
// rounding, nor the way of the search, which can have begun beyond the point where it ended, tells it. Away from the boundary
// V changes more than towards it, up or down, so its changes on the two sides are compared, further and further away until
// one is well above the rounding. If none is, the boundary is on the side where the rounding is larger.
// `unit` is the length of one unit of each coordinate moved.
int flat_side(engine::law_criterion& c, const numbers& u, double value, const std::vector<std::size_t>& moved,
              const numbers& unit) {
  const double here = criterion_rounding(c, u, value, moved, unit);
  numbers other = u;
  const auto away = [&](double h) {
    for (std::size_t k = 0; k < moved.size(); ++k) other[moved[k]] = u[moved[k]] + unit[k] * h;
    return c.value(host_copy(other));
  };
  for (const double h : {4.0, 8.0, 16.0}) {
    double change[2] = {};
    for (const int k : {0, 1}) {
      const double v = away(k == 0 ? -h : h);
      const double size = std::abs(v - value);
      if (size > different_values_multiple * here && size > different_values_multiple * criterion_rounding(c, other, v, moved, unit))
        change[k] = size;
    }
    if (change[0] != change[1]) return change[0] > change[1] ? 1 : -1;
  }
  const auto rounding = [&](double h) { const double v = away(h); return criterion_rounding(c, other, v, moved, unit); };
  return rounding(16.0) > rounding(-16.0) ? 1 : -1;
}

// Whether the criterion rises by more than 0.25 on both sides of u at one standard error along coordinate `a`: the coefficient
// then has a finite estimate, and two values say it in place of the many of flat_side(). A quadratic rises by 0.5; towards an
// end at infinity one side falls. `curvature`: the second derivative of the criterion at u along `a`, above zero.
bool rises_on_both_sides(engine::law_criterion& c, const numbers& u, double value, std::size_t a, double curvature) {
  for (const double step : {1.0, -1.0}) {
    numbers other = u;
    other[a] += step / std::sqrt(curvature);
    const double rise = c.value(host_copy(other)) - value;
    if (!(std::isfinite(rise) && rise > 0.25)) return false;
  }
  return true;
}

// Where the criterion flattens towards a boundary its slope falls and its rounding grows, and a search that lands far out
// stalls: the derivatives there are rounding, and even the value may be. The flat coordinates go back towards the start, the
// farthest one first, until the rounding is small, and the search goes on from there with steps that do not jump over the
// points where it can end. With several flat coordinates one can go too far while another is on its way, so this is done up
// to five times. Where the derivatives are rounding already before the tolerance is reached every one of these searches
// stalls, and a sixth one has ten times the tolerance. The search ends by its own rule or the stall stays. Returns the
// tolerance with which it ended; empty: `r` is a stall, the first one, or where the rounding of its value is above the
// tolerance, the lowest of the others whose value is exact within it.
template <class Criterion>
std::optional<double> move_back_from_plateau(Criterion& c, optimizers::chosen_optimizer outer, const numbers& start,
                                             const numbers& hyper_unit, engine::marginal_fit_report& r) {
  using enum optimizers::optimizer_status;
  c.limit_component_steps(1.0);
  const std::size_t hypers = static_cast<std::size_t>(c.n_hyperparameters());
  const double tolerance = outer.limits.tolerance;
  const double stalled_value = r.optimizer.value;
  double rounding = 0.0;  // where the first search stalled
  engine::marginal_fit_report last = r;
  const auto stays_stalled = [&](const engine::marginal_fit_report& other, double its_rounding) {
    if (rounding > tolerance && its_rounding <= tolerance && (r.optimizer.value == stalled_value || other.optimizer.value < r.optimizer.value)) {
      r = other;
      r.criterion_at_optimum = false;
    }
  };
  for (int round = 0;; ++round) {
    if ((last.optimizer.status != stalled && last.optimizer.status != line_search_failed) || !last.outer_hessian_available) return {};
    // along V = a + b exp(-u) a decrement d leaves V 2 d above its limit
    const double left = round == 5 ? 2.0 * (outer.limits.tolerance = 10.0 * tolerance) : 0.0;
    numbers u = to_numbers(last.optimizer.point);
    std::vector<std::size_t> away, flat;
    for (std::size_t a = 0; a < u.size(); ++a)
      if (start[a] != u[a]) away.push_back(a);
    r.criterion_at_optimum = false;  // the evaluations below move the criterion
    // a coefficient is in the units of the data: ten of its units take it back to its start
    numbers unit(u.size(), 1.0);
    for (std::size_t a = 0; a < hypers; ++a) unit[a] = hyper_unit[a];
    for (std::size_t a = hypers; a < u.size(); ++a) unit[a] = std::abs(u[a] - start[a]) / 10.0;
    const auto units_of = [&](const std::vector<std::size_t>& which) {
      numbers v;
      for (const std::size_t a : which) v.push_back(unit[a]);
      return v;
    };
    const double here = criterion_rounding(c, u, last.optimizer.value, away, units_of(away));
    if (round == 0) rounding = here;
    else stays_stalled(last, here);
    if (round == 6) return {};  // the end of the sixth search is read, and no other starts
    const double flat_curvature = std::max(flat_curvature_multiple * tolerance, 10.0 * here);  // the curvature has the rounding of V
    const auto is_flat = [&](std::size_t a) {
      const double curvature = last.outer_hessian[a * (u.size() + 1)];
      if (a < hypers) return !(curvature * unit[a] * unit[a] >= flat_curvature);
      const double size = std::max(std::abs(u[a]), std::abs(u[a] - start[a]));
      return !(curvature * size * size >= std::max(small_beside_error, 1000.0 * here));
    };
    std::ranges::copy_if(away, std::back_inserter(flat), is_flat);
    if (flat.empty()) return {};
    const auto distance = [&](std::size_t a) { return unit[a] > 0.0 ? std::abs(u[a] - start[a]) / unit[a] : 0.0; };
    // Where even the second derivative of V is below the rounding of V, a step along the coordinate is of any size, and the
    // limit on the steps then leaves nothing of the moves of the others: back to ten units from the start at once.
    const double no_curvature = std::numeric_limits<double>::epsilon() * (1.0 + std::abs(last.optimizer.value));
    for (const std::size_t a : flat)
      if (a < hypers && std::abs(last.outer_hessian[a * (u.size() + 1)]) * unit[a] * unit[a] < no_curvature)
        u[a] = std::clamp(u[a], start[a] - 10.0 * unit[a], start[a] + 10.0 * unit[a]);
    for (;;) {
      const std::size_t a = *std::ranges::max_element(flat, {}, distance);
      if (distance(a) == 0.0) break;
      u[a] += std::clamp(start[a] - u[a], -2.0 * unit[a], 2.0 * unit[a]);
      if (criterion_rounding(c, u, c.value(host_copy(u)), flat, units_of(flat)) <= 0.01 * tolerance) break;
    }
    engine::marginal_fit_report again = engine::fit_marginal(c, host_copy(u), outer);
    again.optimizer.iterations += last.optimizer.iterations;
    again.optimizer.value_evaluations += last.optimizer.value_evaluations;
    again.optimizer.gradient_evaluations += last.optimizer.gradient_evaluations;
    again.optimizer.curvature_evaluations += last.optimizer.curvature_evaluations;
    last = std::move(again);
    if (last.optimizer.status == stopped_by_request ||
        (optimizers::optimizer_succeeded(last.optimizer.status) &&
         last.optimizer.value <= stalled_value + left + 10.0 * std::max(tolerance, rounding))) {
      r = std::move(last);
      return outer.limits.tolerance;
    }
  }
}

// The lowest eigenvalue of S^-1 H and its eigenvector at the coefficients x, H the curvature and S that of the penalties, by
// power iteration on (H + S)^-1 S. H itself may have no factor there: at a point where a mode is about to disappear a rounding
// decides it, while H + S, the curvature with every penalty counted twice, has the same eigenvectors and the eigenvalues
// plus 1. Nothing when it has no factor, when the penalties give no length to a direction, or when the eigenvalue is not
// below `vanishing_curvature`.
std::optional<vanishing_mode> find_vanishing_mode(const fit_setup& setup, std::vector<engine::penalty_term> terms,
                                                  const numbers& hyperparameters, const numbers& at) {
  const std::vector<engine::penalty_term> once = terms;
  terms.insert(terms.end(), once.begin(), once.end());
  std::vector<int> held = setup.fixed;
  held.insert(held.end(), setup.on_criterion.begin(), setup.on_criterion.end());
  engine::law_composite_objective<optimizers::sparse_curvature_matrix> objective(setup.model, terms, hyperparameters,
                                                                                 engine::row_curvature::observed, held);
  std::optional<engine::factorized_inner_curvature<engine::law_table>> factor;
  try {
    factor.emplace(objective, optimizer_point(host_copy(at)), held);
  } catch (const std::invalid_argument&) {
    return {};
  }
  const engine::symmetric_entries s = factor->penalty_curvature();  // 2 S
  const auto n = at.size();
  const auto times_s = [&](const numbers& x) {
    numbers z(n, 0.0);
    for (std::size_t q = 0; q < s.value.size(); ++q) {
      const auto r = static_cast<std::size_t>(s.row[q]);
      const auto c = static_cast<std::size_t>(s.column[q]);
      const double v = 0.5 * s.value[q];
      z[r] += v * x[c];
      if (r != c) z[c] += v * x[r];
    }
    return z;
  };
  numbers x(n), z;
  for (std::size_t j = 0; j < n; ++j) x[j] = 1.0 + 0.5 * std::sin(static_cast<double>(1 + j));
  // x of length one in S, and z = S x; false when the penalties give no length to x
  const auto scale = [&] {
    z = times_s(x);
    const double length = std::inner_product(x.begin(), x.end(), z.begin(), 0.0);
    if (!(length > 0.0) || !std::isfinite(length)) return false;
    for (numbers* v : {&x, &z})
      for (double& e : *v) e /= std::sqrt(length);
    return true;
  };
  if (!scale()) return {};
  double eigenvalue = nan;
  for (int step = 0; step < 200; ++step) {
    x = factor->inverse_curvature_times(z);
    const double inverse = std::inner_product(x.begin(), x.end(), z.begin(), 0.0);
    if (!(inverse > 0.0) || !std::isfinite(inverse) || !scale()) return {};
    const double before = std::exchange(eigenvalue, 1.0 / inverse - 1.0);
    if (std::abs(eigenvalue - before) <= 1e-6) break;
  }
  if (!(eigenvalue < vanishing_curvature)) return {};
  vanishing_mode v{.eigenvalue = eigenvalue, .part = std::move(x)};
  for (std::size_t j = 0; j < n; ++j) v.part[j] *= z[j];
  return v;
}

// The criterion with some of its coordinates held: they have no slope, and a search leaves them where they are.
//
// While `on_centred` is true a coefficient c beside positive effects with estimated means exp(m) stands for C = c + exp(m) + ...,
// the predictor at the mean effect. The data determine C well and its parts badly when the effects are small, and the search
// then follows a straight line and not a curved one.
struct held_criterion : engine::law_criterion {
  using engine::law_criterion::law_criterion;
  std::vector<int> held;
  std::vector<std::pair<int, int>> beside;  // c and m, both in u
  bool on_centred = false;

  bool is_held(int a) const { return std::ranges::find(held, a) != held.end(); }
  numbers centred(numbers u) const {
    for (const auto& [c, m] : beside) u[static_cast<std::size_t>(c)] += std::exp(u[static_cast<std::size_t>(m)]);
    return u;
  }
  // the point of the engine
  numbers plain(const optimizer_point& u) const {
    numbers out = to_numbers(u);
    if (on_centred)
      for (const auto& [c, m] : beside) out[static_cast<std::size_t>(c)] -= std::exp(u(m));
    return out;
  }
  double value(const optimizer_point& u) { return engine::law_criterion::value(on_centred ? optimizer_point(host_copy(plain(u))) : u); }

  double value_gradient(const optimizer_point& u, const optimizer_vector& g) {
    const double v = engine::law_criterion::value_gradient(on_centred ? optimizer_point(host_copy(plain(u))) : u, g);
    if (on_centred)
      for (const auto& [c, m] : beside) g(m) -= std::exp(u(m)) * g(c);
    for (const int a : held) g(a) = 0.0;
    return v;
  }
  template <class Matrix>
  double value_gradient_curvature(const optimizer_point& u, const optimizer_vector& g, Matrix& H) {
    const double v = engine::law_criterion::value_gradient_curvature(on_centred ? optimizer_point(host_copy(plain(u))) : u, g, H);
    if (on_centred) {
      const int n = static_cast<int>(u.extent(0));
      for (const auto& [c, m] : beside)
        for (int a = 0; a < n; ++a) H(a, m) -= std::exp(u(m)) * H(a, c);
      for (const auto& [c, m] : beside)
        for (int a = 0; a < n; ++a) H(m, a) -= std::exp(u(m)) * H(c, a);
      for (const auto& [c, m] : beside) H(m, m) -= std::exp(u(m)) * g(c), g(m) -= std::exp(u(m)) * g(c);
    }
    for (const int a : held) {
      g(a) = 0.0;
      for (int b = 0; b < static_cast<int>(u.extent(0)); ++b) H(a, b) = H(b, a) = a == b ? 1.0 : 0.0;
    }
    return v;
  }
};

// The search from u0, over the predictor at the mean of positive effects where there are any. The report is in the coordinates of
// the engine, those of u0.
engine::marginal_fit_report search_at_means(held_criterion& c, numbers u0, const optimizers::chosen_optimizer& outer) {
  if (c.beside.empty()) return engine::fit_marginal(c, host_copy(u0), outer);
  u0 = c.centred(std::move(u0));
  const long hessians = engine::detail_marginal_fit::hessian_evaluations(c);
  c.on_centred = true;
  engine::marginal_fit_report r;
  try {
    r = engine::fit_marginal(c, host_copy(u0), outer);
  } catch (...) {
    c.on_centred = false;
    throw;
  }
  numbers u = c.plain(r.optimizer.point);
  c.on_centred = false;
  numbers g = to_numbers(r.optimizer.gradient);
  const std::size_t n = u.size();
  for (const auto& [at, m] : c.beside) {
    const auto a = static_cast<std::size_t>(at), b = static_cast<std::size_t>(m);
    const double mean = std::exp(u[b]);
    if (g.size() == n) g[b] += mean * g[a];
  }
  r.optimizer.point = host_copy(u), r.optimizer.gradient = host_copy(g);
  // the criterion keeps its last second derivatives in the coordinates of the engine
  engine::detail_marginal_fit::take_hessian_record(r, c, hessians);
  r.criterion_at_optimum = engine::detail_marginal_fit::criterion_is_at(c, r.optimizer);
  return r;
}

// The place in u of a coefficient that is on the criterion; -1 for the others.
int number_on_criterion(const fit_setup& s, int coordinate) {
  const auto at = std::ranges::find(s.on_criterion, coordinate);
  return at == s.on_criterion.end() ? -1 : static_cast<int>(s.penalties.coordinates.size()) + static_cast<int>(at - s.on_criterion.begin());
}

// Those that a search over the predictor at the mean moves: held_criterion::beside.
std::vector<std::pair<int, int>> constants_beside_means(const fit_setup& s) {
  std::vector<std::pair<int, int>> out;
  for (const positive_mean& m : s.positive_means)
    if (m.beside >= 0 && number_on_criterion(s, m.beside) >= 0) out.emplace_back(number_on_criterion(s, m.beside), m.mean);
  return out;
}

// The point where the mean of `m` is exp(step) times that at u and its law has gone on towards one of location and scale,
// with the predictor at the mean fixed.
numbers along_mean(const fit_setup& s, const positive_mean& m, numbers u, double step) {
  const double mean = std::exp(u[static_cast<std::size_t>(m.mean)]);
  u[static_cast<std::size_t>(m.mean)] += step, u[static_cast<std::size_t>(m.scale)] += step * m.scale_step;
  for (const positive_mean& same : s.positive_means)  // the columns of one law have one mean
    if (const int at = same.mean == m.mean ? number_on_criterion(s, same.beside) : -1; at >= 0)
      u[static_cast<std::size_t>(at)] -= mean * std::expm1(step);
  return u;
}

// The criterion at along_mean(s, m, u, step), from `mode`, the coefficients at u. Far out the coefficients move so much that the
// search over them can fail from there; then it starts where each effect and the coefficient beside it leave their sum unchanged.
double value_along_mean(engine::law_criterion& c, const fit_setup& s, const positive_mean& m, const numbers& u, const numbers& mode,
                        double step) {
  const optimizer_vector further = host_copy(along_mean(s, m, u, step));
  const double v = c.value(further);
  if (std::isfinite(v)) return v;
  const double added = std::exp(u[static_cast<std::size_t>(m.mean)]) * std::expm1(step);
  numbers start = mode;
  for (const positive_mean& same : s.positive_means) {
    if (same.mean != m.mean) continue;
    for (const int j : same.effects) start[static_cast<std::size_t>(j)] = std::log(std::exp(start[static_cast<std::size_t>(j)]) + added);
    if (same.beside >= 0) start[static_cast<std::size_t>(same.beside)] -= added;
  }
  const bool starts = c.recursion_starts();
  (void)c.value_at_mode(further, start);
  c.set_recursion_starts(starts);  // forgets the value at `start`, which is not the mode
  return c.value(further);
}

// The change of the criterion from u, where it is `value` and was evaluated last, when the mean grows by a factor exp(2).
double rise_along_mean(engine::law_criterion& c, const fit_setup& s, const positive_mean& m, const numbers& u, double value) {
  return value_along_mean(c, s, m, u, numbers(c.inner_point()), 2.0) - value;
}

// Where the mean of a positive effect goes to infinity the criterion can fall so slowly, like one over the mean, that its
// derivatives are rounding before the tolerance is reached, and whether a search ends or stalls is chance. The values are
// good there: the mean is doubled while the criterion falls by more than the tolerance, and then held in a search over the
// other numbers. Its end replaces the stall when it is not above it and the criterion does not rise further on, which is
// the rule of the certificate for a mean without a finite estimate.
void search_with_mean_far_out(const fit_setup& s, held_criterion& c, const optimizers::chosen_optimizer& outer,
                              engine::marginal_fit_report& r, const progress_caller& progress) {
  using enum optimizers::optimizer_status;
  const auto status = r.optimizer.status;
  if (status != stalled && status != line_search_failed && (status != iteration_budget || outer.limits.max_iterations)) return;
  const double tolerance = outer.limits.tolerance;
  if (s.positive_means.empty()) return;
  if (r.inner_point_at_optimum.empty()) {
    if (!r.criterion_at_optimum) (void)c.value(r.optimizer.point);
    r.inner_point_at_optimum = c.inner_point();
  }
  r.criterion_at_optimum = false;  // the evaluations move the criterion
  numbers u = to_numbers(r.optimizer.point), mode = r.inner_point_at_optimum;
  double value = r.optimizer.value;
  const auto goes_on = [&](const positive_mean& m) {
    return m.beside >= 0 && m.scale >= 0 && value_along_mean(c, s, m, u, mode, 2.0) - value <= 10.0 * tolerance;
  };
  std::vector<const positive_mean*> far;
  for (const positive_mean& m : s.positive_means) {
    if (progress.stopped()) return;
    if (std::ranges::find(far, m.mean, &positive_mean::mean) != far.end() || !goes_on(m)) continue;
    far.push_back(&m);
    for (;;) {
      const double v = value_along_mean(c, s, m, u, mode, std::numbers::ln2);
      if (progress.stopped() || !(v < value - tolerance)) break;  // also where it has no value
      u = along_mean(s, m, u, std::numbers::ln2), value = v, mode = c.inner_point();
    }
  }
  if (far.empty() || progress.stopped()) return;
  const std::vector<int> before = c.held;
  for (const positive_mean* m : far) c.held.push_back(m->mean);
  (void)c.value_at_mode(host_copy(u), mode);
  c.set_recursion_starts(true);
  engine::marginal_fit_report again = search_at_means(c, u, outer);
  c.held = before;
  const bool stopped = again.optimizer.status == stopped_by_request;
  if (!stopped && !optimizers::optimizer_succeeded(again.optimizer.status)) return;
  if (!(again.optimizer.value <= r.optimizer.value)) return;
  if (!stopped) {
    if (again.inner_point_at_optimum.empty()) {
      if (!again.criterion_at_optimum) return;
      again.inner_point_at_optimum = c.inner_point();
    }
    again.criterion_at_optimum = false;
    u = to_numbers(again.optimizer.point), value = again.optimizer.value, mode = again.inner_point_at_optimum;
    if (!std::ranges::all_of(far, [&](const positive_mean* m) { return goes_on(*m); })) return;
  }
  again.optimizer.iterations += r.optimizer.iterations;
  again.optimizer.value_evaluations += r.optimizer.value_evaluations;
  again.optimizer.gradient_evaluations += r.optimizer.gradient_evaluations;
  again.optimizer.curvature_evaluations += r.optimizer.curvature_evaluations;
  r = std::move(again);
}

// Where the scale of a joined effect goes to 0 its correlations have nothing to determine them, but on the scale of the
// effects the approximation has an error that changes with them, and the search follows it. They are held at 0, and the
// search goes on as that of a separate law; it is kept when the scale goes to 0 again. A small scale where the criterion
// has a minimum is an estimate like another, before and after.
void search_without_vanished(const fit_setup& s, held_criterion& c, const optimizers::chosen_optimizer& outer, numbers& start,
                             fit_outcome& o, engine::marginal_fit_report& r, const progress_caller& progress) {
  const auto determined = [&](const engine::marginal_fit_report& f, const vanished_scale& v) {
    const std::size_t n = f.optimizer.point.extent(0);
    return optimizers::optimizer_succeeded(f.optimizer.status) && f.outer_hessian_available &&
           std::ranges::any_of(v.coordinates, [&](int a) {
             return f.outer_hessian[static_cast<std::size_t>(a) * (n + 1)] >= flat_curvature_multiple * outer.limits.tolerance;
           });
  };
  // a correlation of 0; the degrees of freedom of a Student t copula of two effects stay at their start
  const auto resting = [&](int a) {
    const penalty_coordinate& h = s.penalties.coordinates[static_cast<std::size_t>(a)];
    const block_law_table& t = s.penalties.blocks[static_cast<std::size_t>(h.block)].table;
    return t.hyperparameters[static_cast<std::size_t>(h.hyperparameter)].name == "nu" ? s.hyper_start[static_cast<std::size_t>(a)] : 0.0;
  };
  while (!progress.stopped()) {
    numbers u = to_numbers(r.optimizer.point);
    std::vector<int> held = c.held;
    for (const vanished_scale& v : vanished_scales(s, u)) {
      if (v.correlations.empty() || determined(r, v)) continue;
      if (std::ranges::find(held, v.correlations.front()) != held.end()) continue;
      held.insert(held.end(), v.correlations.begin(), v.correlations.end());
      for (std::size_t a = 0; a < s.penalties.coordinates.size(); ++a) {  // the parameters of its law, again from their start
        const penalty_coordinate& h = s.penalties.coordinates[a];
        if (h.block == v.block &&
            s.penalties.blocks[static_cast<std::size_t>(h.block)].table.hyperparameters[static_cast<std::size_t>(h.hyperparameter)].law == v.law)
          u[a] = s.hyper_start[a];
      }
    }
    std::ranges::sort(held);
    held.erase(std::ranges::unique(held).begin(), held.end());
    if (held.size() == c.held.size()) return;
    for (const int a : held) u[static_cast<std::size_t>(a)] = resting(a);
    const std::vector<int> before = std::exchange(c.held, held);
    engine::marginal_fit_report again = engine::fit_marginal(c, host_copy(u), outer);
    std::vector<int> still;
    for (const vanished_scale& v : vanished_scales(s, to_numbers(again.optimizer.point)))
      if (!determined(again, v)) still.insert(still.end(), v.correlations.begin(), v.correlations.end());
    if (std::ranges::any_of(held, [&](int a) { return std::ranges::find(still, a) == still.end(); })) {
      c.held = before;
      r.criterion_at_optimum = false;
      return;
    }
    again.optimizer.iterations += r.optimizer.iterations;
    again.optimizer.value_evaluations += r.optimizer.value_evaluations;
    again.optimizer.gradient_evaluations += r.optimizer.gradient_evaluations;
    again.optimizer.curvature_evaluations += r.optimizer.curvature_evaluations;
    r = std::move(again);
    for (const int a : held) start[static_cast<std::size_t>(a)] = resting(a);  // of the others the start stays: later checks read it
    o.without_effect = held;
  }
}

// The directions that neither the data nor a held penalty determine, whatever the numbers on the criterion are: such as the
// constant beside effects whose standard deviation is held at a very large value. `moved` has the coordinates that they move,
// `left_out` one for each direction. A direction under a penalty with an estimated number is not one of them: that of a smooth
// with a large weight is determined, and only lost to rounding.
struct free_directions {
  std::vector<int> left_out, moved;
};

free_directions free_at_every_point(const fit_setup& s, const std::vector<engine::penalty_term>& terms, const numbers& x) {
  const std::vector<engine::penalty_hyperparameter> hyper = lowered_outer_hyperparameters(s.penalties);
  numbers start(hyper.size());
  for (std::size_t a = 0; a < hyper.size(); ++a) start[a] = hyper[a].map.inverse(s.hyper_start[a]);
  const auto free_at = [&](const numbers& at) {
    free_directions f;
    std::vector<int> held = s.fixed;
    held.insert(held.end(), s.on_criterion.begin(), s.on_criterion.end());
    // ponytail: one factorization for each direction; the class could hand out the coordinates that it holds
    for (;;) {
      engine::law_composite_objective<optimizers::sparse_curvature_matrix> objective(s.model, terms, start,
                                                                                     engine::row_curvature::observed, held);
      const engine::factorized_inner_curvature<engine::law_table> k(objective, optimizer_point(host_copy(at)), held,
                                                                    engine::free_direction_rule::hold);
      if (k.undetermined().empty()) break;
      f.moved.insert(f.moved.end(), k.undetermined().begin(), k.undetermined().end());
      f.left_out.push_back(k.undetermined().front());
      held.push_back(f.left_out.back());
    }
    std::ranges::sort(f.moved);
    f.moved.erase(std::ranges::unique(f.moved).begin(), f.moved.end());
    return f;
  };
  try {
    const free_directions f = free_at(x);
    for (const penalized_block& b : s.penalties.blocks)
      if (std::ranges::any_of(b.sources, [](const hyperparameter_source& h) { return !h.value; }))
        for (const std::vector<int>& copy : b.replicates)
          for (const int j : copy)
            if (std::ranges::binary_search(f.moved, j)) return {};
    // a coefficient of a formula can be free at one point only, as b in a exp(b z) where a is zero
    numbers other = x;
    for (std::size_t j = 0; j < x.size(); ++j)
      if (s.roles[j] == integrated) other[j] += 1e-3 * (1.0 + std::abs(x[j])) * std::sin(static_cast<double>(1 + j));
    return f.moved.empty() || free_at(other).moved == f.moved ? f : free_directions{};
  } catch (const std::invalid_argument&) {  // an indefinite curvature: nothing is known
    return {};
  }
}

// Where a fit by points begins: the estimates by the Laplace approximation, and their mode. By points a group keeps the mode
// that its inner fit follows also when it is no longer the highest, and the criterion then has minima that the integral has
// not. They are not a start when that search did not converge, or ended where the criterion is flat along a hyperparameter or
// where the mean of positive effects has no finite estimate; then they are only compared with the end of the search by points.
struct laplace_end {
  numbers u, mode;
  bool determined = true;
};
laplace_end laplace_estimates(const fit_setup& s, const std::vector<int>& fixed, const model_plan& plan, const fit_options& options,
                              const optimizers::newton_optimizer<>& inner, const optimizers::chosen_optimizer& outer, const numbers& u0,
                              const numbers& x0) {
  held_criterion c(s.model, make_lowered_penalty_terms(s.penalties, 0), lowered_outer_hyperparameters(s.penalties), s.on_criterion,
                   fixed, x0, inner);
  set_inner_search(c, plan.options, options, inner.stop_rule.tolerance);
  set_criterion_options(c, plan.options);
  if (!s.counted.empty()) c.count_held_coordinates(s.counted);
  c.beside = constants_beside_means(s);
  const engine::marginal_fit_report r = search_at_means(c, u0, outer);
  laplace_end end{.u = to_numbers(r.optimizer.point), .mode = r.inner_point_at_optimum.empty() ? c.inner_point() : r.inner_point_at_optimum};
  end.determined = optimizers::optimizer_succeeded(r.optimizer.status) && r.outer_hessian_available;
  for (std::size_t a = 0; end.determined && a < s.penalties.coordinates.size(); ++a)
    end.determined = r.outer_hessian[a * (u0.size() + 1)] > flat_curvature_multiple * outer.limits.tolerance;
  for (const positive_mean& m : s.positive_means)
    if (end.determined && m.beside >= 0 && m.scale >= 0)
      end.determined = rise_along_mean(c, s, m, end.u, r.optimizer.value) > 10.0 * outer.limits.tolerance;
  return end;
}

engine::marginal_kink_integral engine_integral(kink_integral_kind k) {
  return k == kink_integral_kind::orthant_sum ? engine::marginal_kink_integral::orthant_sum
                                              : engine::marginal_kink_integral::expectation_propagation;
}

fit_outcome search_marginal(const fit_setup& s, const std::vector<int>& fixed, const model_plan& plan, const fit_options& options,
                            planned_options& used, progress_caller& progress) {
  fit_outcome o;
  optimizers::chosen_optimizer outer = outer_optimizer_of(options, o.outer_tolerance);
  o.inner_tolerance = inner_tolerance_of(options, o.inner_tolerance);
  o.outer_tolerance = outer.limits.tolerance;
  const int points = plan.options.integral_points;
  std::optional<lowered_point_integral> by_points;
  if (points > 0) by_points = lower_point_integral(s.penalties);
  const std::vector<engine::penalty_hyperparameter> hyper =
      by_points ? by_points->hyperparameters : lowered_outer_hyperparameters(s.penalties);
  optimizers::newton_optimizer<> inner;
  inner.stop_rule.tolerance = o.inner_tolerance;
  // the decrements of Newton tell a search that ended around a minimum; the measure of the others does not
  const bool by_newton = std::holds_alternative<optimizers::newton_settings>(outer.choice);
  decrement_watch watch;
  inner.trace = progress.trace(fit_phase::coefficient_search);
  outer.trace = watch.around(progress.trace(fit_phase::criterion_search));
  const std::vector<engine::penalty_term> terms = by_points ? by_points->terms : make_lowered_penalty_terms(s.penalties, 0);
  std::optional<held_criterion> criterion;
  const auto build = [&](const numbers& start) {
    criterion.emplace(s.model, terms, hyper, s.on_criterion, fixed, start, inner);
    set_inner_search(*criterion, plan.options, options, o.inner_tolerance);
    set_criterion_options(*criterion, plan.options);
    if (!plan.options.kink_integral && s.kink_integral) criterion->set_kink_integral(engine_integral(*s.kink_integral));
    if (!s.counted.empty()) criterion->count_held_coordinates(s.counted);
    if (by_points) criterion->integrate_by_points(by_points->effects, points);
    criterion->beside = constants_beside_means(s);
  };
  build(s.starts.front());
  held_criterion& c = *criterion;
  const auto on_u = [&](int coordinate) { return number_on_criterion(s, coordinate); };
  const bool kinked = std::ranges::any_of(terms, [](const engine::penalty_term& t) {
    return t.penalty->kinks() != penalty::penalty_kink_geometry::none;
  });

  // the start: of several, the one where the criterion is lowest
  const auto outer_start = [&](const numbers& hyper_start, const numbers& x) {
    numbers u = hyper_start;
    for (const int j : s.on_criterion) u.push_back(x[static_cast<std::size_t>(j)]);
    return u;
  };
  numbers u0 = outer_start(s.hyper_start, s.starts.front());
  numbers x0 = s.starts.front();
  double lowest = std::numeric_limits<double>::infinity();
  if (s.starts.size() > 1) {
    o.starts_tried = 0;
    for (const numbers& x : s.starts) {
      const numbers u = outer_start(s.hyper_start, x);
      const double v = c.value(host_copy(u));
      ++o.starts_tried;
      if (v < lowest) lowest = v, u0 = u, x0 = c.inner_point();
      if (progress.stopped()) break;
    }
  }
  engine::marginal_fit_report r;
  std::optional<laplace_end> laplace;  // when the search by points did not start there
  if (progress.stopped()) {  // while the starts were compared: the best of them so far, and no search from it
    r.optimizer.status = optimizers::optimizer_status::stopped_by_request;
    r.optimizer.point = host_copy(u0);
    r.optimizer.value = lowest;
    r.inner_point_at_optimum = x0;
  } else if (u0.empty()) {  // candidate values alone are on the criterion: it has a value and nothing to search
    r.optimizer.point = r.optimizer.gradient = host_copy(u0);
    r.optimizer.value = c.value(r.optimizer.point);
    r.optimizer.decrement = 0.0;
    r.optimizer.status = optimizers::optimizer_status::converged;
    r.criterion_at_optimum = true;
  } else {
    if (by_points) {
      laplace = laplace_estimates(s, fixed, plan, options, inner, outer, u0, x0);
      if (laplace->determined && options.starts.empty()) {  // starts given by the user are where the search begins
        const double at_start = c.value(host_copy(u0));
        build(laplace->mode);
        if (c.value(host_copy(laplace->u)) < at_start) u0 = laplace->u, x0 = laplace->mode, laplace.reset();
        else build(x0);
      }
    }
    r = search_at_means(c, u0, outer);
  }
  if (r.optimizer.status == optimizers::optimizer_status::start_not_admissible && !s.second_hyper_start.empty()) {
    u0 = outer_start(s.second_hyper_start, s.starts.front());
    r = search_at_means(c, u0, outer);
    ++o.starts_tried;
    o.second_start = true;
  }
  if (by_points && !u0.empty() && !progress.stopped()) {
    // A group whose points stand around a lower mode misses most of its integral: the search goes on with the higher one.
    const auto from_higher_modes = [&] {
      for (int round = 0;; ++round) {
        if (!r.criterion_at_optimum && !r.inner_point_at_optimum.empty()) {
          (void)c.value_at_mode(r.optimizer.point, r.inner_point_at_optimum);
          (void)c.value(r.optimizer.point);
        }
        numbers higher;
        o.lower_modes = c.groups_at_a_lower_mode(&higher);
        if (o.lower_modes == 0 || round == 3 || progress.stopped()) return;
        build(higher);
        engine::marginal_fit_report again = search_at_means(c, to_numbers(r.optimizer.point), outer);
        ++o.starts_tried;
        if (!optimizers::optimizer_succeeded(again.optimizer.status) && !(again.optimizer.value < r.optimizer.value)) {
          r.criterion_at_optimum = false;
          return;
        }
        r = std::move(again);
      }
    };
    from_higher_modes();
    if (laplace && !progress.stopped()) {
      build(laplace->mode);
      if (c.value(host_copy(laplace->u)) < r.optimizer.value - outer.limits.tolerance) {
        engine::marginal_fit_report again = search_at_means(c, laplace->u, outer);
        ++o.starts_tried;
        // a lower value where the search then stops without converging can be an error of the sum: it does not replace a minimum
        if (again.optimizer.value < r.optimizer.value &&
            (optimizers::optimizer_succeeded(again.optimizer.status) || !optimizers::optimizer_succeeded(r.optimizer.status)))
          r = std::move(again);
        else
          r.criterion_at_optimum = false;
        from_higher_modes();
      } else {
        r.criterion_at_optimum = false;
      }
    }
  }
  search_without_vanished(s, c, outer, u0, o, r, progress);
  const numbers hyper_unit = units_of_hyperparameters(s.penalties);
  o.moved_search_tolerance = move_back_from_plateau(c, outer, u0, hyper_unit, r);
  if (!progress.stopped()) search_with_mean_far_out(s, c, outer, r, progress);
  if (!progress.stopped()) (void)engine::search_stalled_recursion(r, c, outer);
  // The numbers reported are those of one point and one mode. A search can end with a trial that it refuses, whose mode can be
  // another one, and an inner fit from there at the best point can end in another minimum than that of the search.
  if (!r.criterion_at_optimum && !progress.stopped()) {
    if (r.inner_point_at_optimum.empty()) (void)c.value(r.optimizer.point);
    else {
      (void)c.value_at_mode(r.optimizer.point, r.inner_point_at_optimum);
      (void)c.value(r.optimizer.point);  // by points the criterion has a last point of its own, and integrates at the mode held
    }
  }
  o.u = to_numbers(r.optimizer.point);
  const bool at_best = c.has_point() && c.last_outer_point() == o.u;
  if (kinked) {
    used.kink_integral = c.kink_integral_in_use() == engine::marginal_kink_integral::orthant_sum
                             ? kink_integral_kind::orthant_sum
                             : kink_integral_kind::expectation_propagation;
    used.kink_correction =
        c.kink_correction_in_use() == engine::marginal_kink_correction::none ? kink_correction_kind::none : kink_correction_kind::cubic;
  }
  if (at_best) r.optimizer.value = c.value(r.optimizer.point);
  // The effects and the standard errors given u are those of their own mode, not of the mode of their normal scores.
  std::optional<engine::law_criterion> of_effects;
  if (by_points && at_best && !progress.stopped()) {
    const optimizers::optimizer_vector u = host_copy(to_numbers(r.optimizer.point));
    of_effects.emplace(s.model, make_lowered_penalty_terms(s.penalties, 0), lowered_outer_hyperparameters(s.penalties),
                       s.on_criterion, fixed, c.inner_point(), inner);
    (void)of_effects->value(u);
    engine::law_criterion check(s.model, terms, hyper, s.on_criterion, fixed, c.inner_point(), inner);
    check.integrate_by_points(by_points->effects, 2 * points + 1);
    const double finer = check.value(u);
    o.integral = {.points = points, .check_points = 2 * points + 1,
                  .change = std::isfinite(finer) ? r.optimizer.value - finer : std::numeric_limits<double>::infinity()};
  }
  engine::law_criterion& mode = of_effects ? *of_effects : c;
  const bool at_mode = of_effects ? of_effects->has_point() : at_best;
  o.criterion_search = r.optimizer;
  o.value = r.optimizer.value;
  o.x = at_mode || r.inner_point_at_optimum.empty() ? mode.inner_point() : r.inner_point_at_optimum;
  for (std::size_t k = 0; k < s.on_criterion.size(); ++k)
    o.x[static_cast<std::size_t>(s.on_criterion[k])] = o.u[s.penalties.coordinates.size() + k];
  o.conditional = log_likelihood_at(s.model, o.x);
  o.centred = centred_at(s, o.x);
  o.at_kink.assign(o.x.size(), 0);
  o.variance.assign(o.x.size(), nan);
  o.coefficient_search.tolerance = o.inner_tolerance;
  if (at_mode) {
    o.coefficient_search.value = mode.inner_value();
    o.coefficient_search.decrement = mode.inner_decrement();
    const double resolution = std::numeric_limits<double>::epsilon() * std::abs(o.coefficient_search.value);
    o.coefficient_search_ended_well = o.coefficient_search.decrement <= 10.0 * std::max(o.inner_tolerance, resolution);
    o.coefficient_search.status = o.coefficient_search_ended_well ? "converged" : "not_converged";
    o.coefficient_pivots = mode.inner_curvature_pivots();
    if (!by_points) o.determinant_pivots = mode.determinant_pivots();
    o.information = mode.log_likelihood_information();
    o.penalty_curvature = mode.penalty_curvature();
    o.kinks = mode.coordinates_at_kinks();
    for (const std::vector<int>& k : o.kinks)
      if (k.size() == 1) o.at_kink[static_cast<std::size_t>(k.front())] = 1;
    constexpr auto off = engine::inner_curvature_directions::off_kinks;
    read_inverse(
        s, o, [&](int j) { return mode.inverse_curvature_entry(j, j, off); },
        [&](const numbers& w) { return mode.inverse_curvature_times(w, off); },
        [&](const numbers& w) { return mode.mode_derivative_transpose_times(w); });
    o.mode_derivative = mode.mode_derivative_matrix();
  } else {
    o.coefficient_search_ended_well = false;
    o.coefficient_search.status = status_text(progress.stopped() ? optimizers::optimizer_status::stopped_by_request
                                                                 : mode.counts().last_inner_failure);
    if (progress.stopped()) o.coefficient_search.value = r.inner_value_at_optimum;
  }
  o.closed = closed_components(s, o.x);
  o.criterion_gradient = to_numbers(r.optimizer.gradient);
  if (r.outer_hessian_available) o.criterion_hessian = r.outer_hessian;
  // at the mode of the best point: another inner search there, from the coefficients of a later trial, can end elsewhere.
  // Not with kinks: it takes every penalty twice, and the objective refuses two penalties with kinks on one coefficient
  if (!kinked && !by_points && !progress.stopped() && plan.options.determinant_information == information_kind::observed &&
      !o.x.empty() &&
      (!optimizers::optimizer_succeeded(r.optimizer.status) ||
       (!o.criterion_hessian.empty() && !invert_criterion_hessian(o).curvature.positive_definite)))
    o.vanishing = find_vanishing_mode(s, terms, c.natural_hyperparameters(r.optimizer.point),
                                      r.inner_point_at_optimum.empty() ? o.x : r.inner_point_at_optimum);

  o.counts = c.counts();
  o.coefficient_search.iterations = o.counts.inner_iterations;
  o.coefficient_search.value_evaluations = o.counts.inner_kernels.calls[0];
  o.coefficient_search.gradient_evaluations = o.counts.inner_kernels.calls[1];
  o.coefficient_search.curvature_evaluations =
      o.counts.inner_kernels.calls[2] + o.counts.inner_kernels.calls[3] + o.counts.inner_kernels.calls[4];

  if (o.counts.first_searches > 0)
    o.first_coefficient_search = {.status = o.counts.first_searches_not_converged == 0 ? "converged" : "not_converged",
                                  .tolerance = inner_optimizer_of(options, o.inner_tolerance)->limits.tolerance,
                                  .iterations = o.counts.first_search_iterations};

  // The boundaries last, because they move the criterion. Where V flattens its slope and curvature vanish together, and
  // V two units further on is no larger; a point that is only badly determined has a minimum, and V rises.
  if (optimizers::optimizer_succeeded(r.optimizer.status) && !o.criterion_hessian.empty()) {
    const double tolerance = o.outer_tolerance;
    // `known`: the side, when it is known without flat_side()
    const auto end_along = [&](const std::vector<std::size_t>& moved, const numbers& unit, int known = 0) -> int {
      const int direction = known != 0 ? known : flat_side(c, o.u, o.value, moved, unit);
      numbers further = o.u;
      for (std::size_t k = 0; k < moved.size(); ++k) further[moved[k]] += 2.0 * unit[k] * direction;
      const double v = c.value(host_copy(further));
      const auto no_larger = [&](double error) { return v <= o.value + error; };
      if (!no_larger(10.0 * tolerance) &&
          !no_larger(different_values_multiple * criterion_rounding(c, further, v, moved, unit)) &&
          !no_larger(different_values_multiple * criterion_rounding(c, o.u, o.value, moved, unit)))
        return 0;
      return direction;
    };
    // The side to which the search went along `unit`, `way` units of it, when they are more than ten and V fell on the way; else
    // 0. So far out V and its derivatives are constant to rounding, and only the way tells an end from a direction without effect.
    const auto side_of_way = [&](const std::vector<std::size_t>& moved, const numbers& unit, double way) -> int {
      if (!(std::abs(way) > 10.0)) return 0;
      numbers back = o.u;
      for (std::size_t k = 0; k < moved.size(); ++k) back[moved[k]] -= way * unit[k];
      return c.value(host_copy(back)) > o.value + 10.0 * tolerance ? (way > 0.0 ? 1 : -1) : 0;
    };
    // A positive effect whose law goes to one of location and scale: its mean goes to infinity and its coefficient of variation
    // to 0, with their product and the predictor at the mean fixed. The three numbers have no finite estimate.
    const auto no_finite_mean = [&](const positive_mean& m) {
      for (const auto& [index, direction] : {std::pair(m.mean, 1), std::pair(m.scale, m.scale_step < 0.0 ? -1 : 1), std::pair(on_u(m.beside), -1)})
        if (index >= 0 && std::ranges::find(o.boundary_index, index) == o.boundary_index.end()) {
          o.boundary.push_back({.direction = direction});
          o.boundary_index.push_back(index);
        }
      o.no_finite_mean.push_back(m);
    };
    for (const positive_mean& m : s.positive_means) {
      if (m.beside < 0 || m.scale < 0) continue;
      double rise = rise_along_mean(c, s, m, o.u, o.value);
      if (by_points && !std::isfinite(rise)) {
        // Where the law is Gaussian to rounding the points have no value; the Laplace approximation has one, and there it changes
        // as the integral does.
        held_criterion laplace_there(s.model, make_lowered_penalty_terms(s.penalties, 0), lowered_outer_hyperparameters(s.penalties),
                                     s.on_criterion, fixed, o.x, inner);
        set_criterion_options(laplace_there, plan.options);
        const double here = laplace_there.value(host_copy(o.u));
        rise = rise_along_mean(laplace_there, s, m, o.u, here);
      }
      if (rise <= 10.0 * tolerance) no_finite_mean(m);
    }
    for (std::size_t a = 0; a < o.u.size(); ++a) {
      if (a < s.penalties.coordinates.size() && s.penalties.coordinates[a].coefficient) continue;
      if (std::ranges::find(o.boundary_index, static_cast<int>(a)) != o.boundary_index.end()) continue;
      const double g = o.criterion_gradient[a], curvature = o.criterion_hessian[a * (o.u.size() + 1)];
      // A coefficient is in the units of the data, so that the size of the second derivative does not say whether V is flat
      // along it. One that goes to infinity is small beside its standard error, in any unit: this too makes it a candidate, and
      // V is read so far away that its rise around a minimum with this second derivative is seen: 5 times what is allowed below.
      const bool coefficient = a >= s.penalties.coordinates.size();
      const bool candidate = curvature < flat_curvature_multiple * tolerance || (coefficient && curvature * o.u[a] * o.u[a] < small_beside_error);
      if (!candidate) continue;
      const int way = g == 0.0 && !coefficient ? side_of_way({a}, {1.0}, o.u[a] - u0[a]) : 0;
      if (g == 0.0 && way == 0) continue;
      double unit = 1.0;
      if (coefficient && curvature > 0.0) {
        if (rises_on_both_sides(c, o.u, o.value, a, curvature)) continue;
        const double allowed = std::max(10.0 * tolerance, different_values_multiple * criterion_rounding(c, o.u, o.value, {a}, {1.0 / std::sqrt(curvature)}));
        if (std::isfinite(allowed)) unit = 0.5 * std::sqrt(10.0 * allowed / curvature);
      }
      const int direction = end_along({a}, {unit}, way);
      if (direction == 0) continue;
      o.boundary.push_back({.direction = direction});
      o.boundary_index.push_back(static_cast<int>(a));
    }
    for (const positive_mean& m : s.positive_means)  // the effect itself goes to its mean
      if (m.beside >= 0 && m.scale >= 0 && std::ranges::find(o.boundary_index, m.mean) == o.boundary_index.end() &&
          std::ranges::find(o.boundary_index, m.scale) != o.boundary_index.end() && o.u[static_cast<std::size_t>(m.scale)] * m.scale_step > 0.0)
        no_finite_mean(m);
    const auto find_equation_ends = [&] {
      const std::size_t n = o.u.size();
      std::vector<std::pair<int, numbers>> reduced;
      for (std::size_t b = 0; b < s.penalties.blocks.size(); ++b) {
        const penalized_block& block = s.penalties.blocks[b];
        for (std::size_t k = 0; k < block.sources.size(); ++k) {
          const std::vector<equation_column>& eq = block.sources[k].equation;
          if (eq.empty() || eq.front().weights.empty()) continue;
          const std::size_t levels = eq.front().weights.size();
          std::vector<std::size_t> at;
          for (const equation_column& col : eq)
            if (col.coordinate >= 0 && std::ranges::find(at, static_cast<std::size_t>(col.coordinate)) == at.end())
              at.push_back(static_cast<std::size_t>(col.coordinate));
          const std::size_t p = at.size();
          // of a correlation that is held at 0 because an effect has gone
          if (std::ranges::all_of(at, [&](std::size_t a) { return std::ranges::find(o.without_effect, static_cast<int>(a)) != o.without_effect.end(); }))
            continue;
          numbers rows(levels * p, 0.0);
          for (const equation_column& col : eq) {
            if (col.coordinate < 0) continue;
            const auto pos = static_cast<std::size_t>(std::ranges::find(at, static_cast<std::size_t>(col.coordinate)) - at.begin());
            for (std::size_t g = 0; g < levels; ++g) rows[g * p + pos] += col.weights[g];
          }
          numbers h(p * p, 0.0);
          for (std::size_t i = 0; i < p; ++i)
            for (std::size_t j = 0; j < p; ++j) h[i * p + j] = o.criterion_hessian[at[j] * n + at[i]];
          std::vector<numbers> D = flat_directions_of_equation(rows, p, h, flat_curvature_multiple * tolerance);
          const auto way_of_search = [&](const numbers& d) -> int {
            double both = 0.0, own = 0.0;
            for (std::size_t g = 0; g < levels; ++g) {
              double wd = 0.0, moved = 0.0;
              for (std::size_t i = 0; i < p; ++i) wd += rows[g * p + i] * d[i], moved += rows[g * p + i] * (o.u[at[i]] - u0[at[i]]);
              both += wd * moved, own += wd * wd;
            }
            return side_of_way(at, d, both / own);
          };
          std::erase_if(D, [&](const numbers& d) {
            double slope = 0.0;
            for (std::size_t i = 0; i < p; ++i) slope += d[i] * o.criterion_gradient[at[i]];
            return slope == 0.0 && way_of_search(d) == 0;
          });
          if (D.empty()) continue;

          numbers max_weight(p, 0.0);
          for (std::size_t g = 0; g < levels; ++g)
            for (std::size_t i = 0; i < p; ++i) max_weight[i] = std::max(max_weight[i], std::abs(rows[g * p + i]));

          const auto add_end = [&](const numbers& d, int sign) {
            numbers direction(n, 0.0);
            for (std::size_t i = 0; i < p; ++i) direction[at[i]] = d[i];
            numbers e = direction;
            for (const auto& [q, r_dir] : reduced) {
              const double factor = e[static_cast<std::size_t>(q)] / r_dir[static_cast<std::size_t>(q)];
              if (factor != 0.0)
                for (std::size_t a = 0; a < n; ++a) e[a] -= r_dir[a] * factor;
            }
            int left_out = -1;
            double best = 0.0;
            for (std::size_t i = 0; i < p; ++i) {
              const int coord = static_cast<int>(at[i]);
              if (std::ranges::find(o.boundary_index, coord) != o.boundary_index.end()) continue;
              const double score = std::abs(e[at[i]]) * max_weight[i];
              if (score > best) best = score, left_out = coord;
            }
            if (left_out < 0 || best < 1e-6) return;
            reduced.emplace_back(left_out, std::move(e));
            o.equation_ends.push_back({.block = static_cast<int>(b), .hyperparameter = static_cast<int>(k),
                                       .left_out = left_out, .sign = sign, .direction = std::move(direction)});
            o.boundary.push_back({.direction = sign});
            o.boundary_index.push_back(left_out);
          };

          bool all_together = false;
          int common_sign = 0;
          if (D.size() >= 2) {
            if (const auto common = common_direction(rows, p, D)) {
              if (const int side = end_along(at, *common, way_of_search(*common)); side != 0) {
                all_together = true;
                common_sign = -side;
              }
            }
          }
          if (all_together) {
            for (const numbers& d : D) add_end(d, common_sign);
          } else {
            for (const numbers& d : D) {
              const int side = end_along(at, d, way_of_search(d));
              if (side == 0) continue;
              bool nonneg = true, nonpos = true;
              for (std::size_t g = 0; g < levels; ++g) {
                double wd = 0.0;
                for (std::size_t i = 0; i < p; ++i) wd += rows[g * p + i] * d[i];
                if (wd < -1e-6) nonneg = false;
                if (wd > 1e-6) nonpos = false;
              }
              add_end(d, side * (nonneg ? 1 : nonpos ? -1 : 0));
            }
          }
        }
      }
    };
    find_equation_ends();
    for (const int a : o.without_effect) o.boundary.push_back({.direction = 0}), o.boundary_index.push_back(a);
  }
  std::vector<infinite_estimate> found;
  const std::size_t hypers = s.penalties.coordinates.size();
  if (!kinked && optimizers::optimizer_succeeded(r.optimizer.status) && !progress.stopped()) {
    if (!s.on_criterion.empty() && (!by_newton || watch.may_go_on())) {
      c.on_centred = !c.beside.empty();  // a constant beside a mean that goes to 0 moves with it, and has a finite value
      const tail_of_search tail = tail_after_search<optimizers::dense_curvature_matrix>(
          optimizer_point(host_copy(c.centred(o.u))),
          [&](const optimizer_point& u, const optimizer_vector& g, optimizers::dense_curvature_matrix& H) {
            const double value = c.value_gradient_curvature(u, g, H);
            for (const engine::exponential_end& e : r.exponential_ends) {  // known, and held: their second derivative is rounding
              for (int b = 0; b < static_cast<int>(u.extent(0)); ++b) H(e.index, b) = H(b, e.index) = 0.0;
              H(e.index, e.index) = 1.0, g(e.index) = 0.0;
            }
            return value;
          });
      c.on_centred = false;
      for (const infinite_estimate& e : tail.infinite)
        if (static_cast<std::size_t>(e.coordinate) >= hypers)
          found.push_back({.coordinate = s.on_criterion[static_cast<std::size_t>(e.coordinate) - hypers],
                           .direction = e.direction});
    }
    numbers pen_diag(o.x.size(), 0.0);
    for (std::size_t q = 0; q < o.penalty_curvature.value.size(); ++q)
      if (o.penalty_curvature.row[q] == o.penalty_curvature.column[q])
        pen_diag[static_cast<std::size_t>(o.penalty_curvature.row[q])] += o.penalty_curvature.value[q];
    std::vector<char> candidate(o.x.size(), 0);
    bool any_candidate = false;
    for (std::size_t j = 0; j < o.x.size(); ++j)
      if (s.roles[j] == integrated && !o.at_kink[j] && pen_diag[j] == 0.0 &&
          std::abs(o.x[j]) < small_beside_own_error * std::sqrt(o.variance[j]))
        candidate[j] = 1, any_candidate = true;
    if (any_candidate) {
      numbers nat(hyper.size());
      for (std::size_t a = 0; a < hyper.size(); ++a) nat[a] = hyper[a].map.inverse(o.u[a]);
      std::vector<int> held = fixed;
      held.insert(held.end(), s.on_criterion.begin(), s.on_criterion.end());
      using matrix = optimizers::sparse_curvature_matrix;
      engine::law_objective<matrix> inner_obj(s.model, terms, nat, engine::row_curvature::observed_else_expected, held);
      const tail_of_search tail = tail_after_search<matrix>(
          optimizer_point(host_copy(o.x)), [&](const optimizer_point& x, const optimizer_vector& g, matrix& H) {
            return inner_obj.observed_value_gradient_curvature(x, g, H);
          });
      for (const infinite_estimate& e : tail.infinite)
        if (candidate[static_cast<std::size_t>(e.coordinate)]) found.push_back(e);
    }
  }
  for (std::size_t k = 0; k < o.boundary_index.size(); ++k) {  // the criterion is flat along these
    const auto a = static_cast<std::size_t>(o.boundary_index[k]);
    if (a >= hypers) found.push_back({.coordinate = s.on_criterion[a - hypers], .direction = o.boundary[k].direction});
  }
  for (const positive_mean& m : o.no_finite_mean)
    if (on_u(m.beside) < 0) found.push_back({.coordinate = m.beside, .direction = -1});
  keep_infinite(s, o, std::move(found));
  // a start of the user from which the search has nothing to follow
  for (const int a : s.user_hyper_start) {
    if (progress.stopped()) break;
    if (std::ranges::find(o.without_effect, a) != o.without_effect.end()) continue;
    const auto k = static_cast<std::size_t>(a);
    const double unit = hyper_unit[k];
    const double v = c.value(host_copy(u0));
    const double same = std::max(o.outer_tolerance, different_values_multiple * criterion_rounding(c, u0, v, {k}, {unit}));
    const auto change = [&](double h) { numbers near = u0; near[k] += h * unit; return std::abs(c.value(host_copy(near)) - v); };
    if (std::isfinite(v) && change(1.0) <= same && change(-1.0) <= same) o.flat_start.push_back(a);
  }
  // whether the criterion can have the expected information: the engine refuses it for some laws and terms, a vector always
  if (o.vanishing && plan.law.expected_information && !plan.law.needed.vector_response) {
    try {
      c.set_determinant_information(engine::marginal_determinant_information::expected);
      o.vanishing->expected_information = true;
    } catch (const std::invalid_argument&) {
    }
  }
  return o;
}

// Where a direction is free at every point, whether the criterion has a value is decided by a rounding, and so by the number of
// threads. A search that such a direction may have spoilt is done again without it.
fit_outcome maximize_marginal(const fit_setup& s, const model_plan& plan, const fit_options& options, planned_options& used,
                              progress_caller& progress) {
  fit_outcome o = search_marginal(s, s.fixed, plan, options, used, progress);
  // a coefficient that moves along a free direction can look as if it went to infinity
  if (progress.stopped() || o.x.empty() ||
      (optimizers::optimizer_succeeded(o.criterion_search->status) && o.undetermined.empty() && o.infinite.empty()))
    return o;
  const free_directions f = free_at_every_point(s, make_lowered_penalty_terms(s.penalties, 0), o.x);
  if (f.left_out.empty()) return o;
  std::vector<int> fixed = s.fixed;
  fixed.insert(fixed.end(), f.left_out.begin(), f.left_out.end());
  std::ranges::sort(fixed);
  o = search_marginal(s, fixed, plan, options, used, progress);
  o.left_out = static_cast<int>(f.left_out.size());
  o.undetermined.insert(o.undetermined.end(), f.moved.begin(), f.moved.end());
  std::ranges::sort(o.undetermined);
  o.undetermined.erase(std::ranges::unique(o.undetermined).begin(), o.undetermined.end());
  std::erase_if(o.infinite, [&](const infinite_estimate& e) { return std::ranges::binary_search(f.moved, e.coordinate); });
  return o;
}

fit_outcome maximize_likelihood(const fit_setup& s, const model_plan& plan, const fit_options& options,
                                progress_caller& progress) {
  fit_outcome o;
  const std::optional<engine::inner_optimizer_options> first = inner_optimizer_of(options, o.inner_tolerance);
  o.inner_tolerance = inner_tolerance_of(options, o.inner_tolerance);
  const engine::row_curvature curvature = engine_curvature(plan.options.inner_curvature);
  const std::vector<engine::penalty_term> terms = make_lowered_penalty_terms(s.penalties, 0);
  using matrix = optimizers::sparse_curvature_matrix;

  const auto run = [&]<class Settings>(auto& objective, const Settings& otherwise) {
    const Settings* const own = first ? std::get_if<Settings>(&first->choice) : nullptr;
    auto newton = optimizers::make_optimizer(own ? *own : otherwise, {o.inner_tolerance, own ? first->limits.max_iterations : options.iteration_budget});
    std::optional<engine::inner_fit_report> best;
    decrement_watch best_watch;
    o.starts_tried = 0;
    for (const numbers& x : s.starts) {
      ++o.starts_tried;
      decrement_watch watch;
      newton.trace = watch.around(progress.trace(fit_phase::coefficient_search));
      engine::inner_fit_report r = engine::fit_inner_with(objective, optimizer_point(host_copy(x)), newton, first ? &*first : nullptr);
      const auto rank = [](const engine::inner_fit_report& f) {
        return std::pair(!optimizers::optimizer_succeeded(f.optimizer.status),
                         std::isfinite(f.optimizer.value) ? f.optimizer.value : std::numeric_limits<double>::infinity());
      };
      if (!best || rank(r) < rank(*best)) best = std::move(r), best_watch = watch;
      if (progress.stopped()) break;
    }
    o.x = to_numbers(best->optimizer.point);
    o.value = best->optimizer.value;
    o.conditional = log_likelihood_at(s.model, o.x);
    o.centred = centred_at(s, o.x);
    o.coefficient_search = summary_of(best->optimizer, o.inner_tolerance);
    o.coefficient_search_ended_well = optimizers::optimizer_succeeded(best->optimizer.status);
    o.counts.inner_kernels = best->kernels;
    if (best->first_search) {
      o.first_coefficient_search = summary_of(*best->first_search, first->limits.tolerance);
      o.counts.first_searches = 1;
      o.counts.first_searches_not_converged = !optimizers::optimizer_succeeded(best->first_search->status);
    }
    o.at_kink.assign(o.x.size(), 0);
    o.variance.assign(o.x.size(), nan);
    o.closed = closed_components(s, o.x);
    // the curvature of the other coefficients: along those of a closed component the likelihood is flat, or has no end
    std::vector<int> held = s.fixed;
    for (const closed_component& c : o.closed) held.insert(held.end(), c.coordinates.begin(), c.coordinates.end());
    std::ranges::sort(held);
    held.erase(std::ranges::unique(held).begin(), held.end());
    try {
      engine::factorized_inner_curvature<engine::law_table> k(objective, best->optimizer.point, held,
                                                              engine::free_direction_rule::hold);
      o.coefficient_pivots = k.pivots();
      o.information = k.log_likelihood_information();
      o.penalty_curvature = k.penalty_curvature();
      for (std::size_t j = 0; j < o.x.size(); ++j)
        if (!std::ranges::binary_search(held, static_cast<int>(j)) && k.is_held(static_cast<int>(j)))
          o.at_kink[j] = 1, o.kinks.push_back({static_cast<int>(j)});
      read_inverse(
          s, o, [&](int j) { return k.inverse_curvature_entry(j, j); },
          [&](const numbers& w) { return k.inverse_curvature_times(w); }, [](const numbers&) { return numbers{}; });
    } catch (const std::invalid_argument&) {
      // no factor, or kinks without a second derivative: the certificate says it, and there are no standard errors
    }
    if constexpr (std::is_same_v<std::decay_t<decltype(objective)>, engine::law_objective<matrix>>) {
      if (o.coefficient_search_ended_well && !progress.stopped() && best_watch.may_go_on()) {
        const tail_of_search tail = tail_after_search<matrix>(
            best->optimizer.point, [&](const optimizer_point& x, const optimizer_vector& g, matrix& H) {
              return objective.observed_value_gradient_curvature(x, g, H);
            });
        keep_infinite(s, o, tail.infinite);
      }
    }
  };
  bool kinked = false;
  for (const engine::penalty_term& t : terms) {
    if (t.penalty->kinks() == penalty::penalty_kink_geometry::none) continue;
    kinked = true;
    // a radial kink is that of a power exponential law, whose shape comes last: from 1/2 on its slope is finite
    if (t.penalty->kinks() == penalty::penalty_kink_geometry::radial
            ? t.theta_value.back() < 0.5
            : t.penalty->kink_slope_kind() != penalty::penalty_kink_slope_kind::finite)
      o.curvature_has_factor_by_design = false;
  }
  if (kinked) {
    engine::law_composite_objective<matrix> objective(s.model, terms, {}, curvature, s.fixed);
    run(objective, optimizers::proximal_newton_settings{});
  } else {
    engine::law_objective<matrix> objective(s.model, terms, {}, curvature, s.fixed);
    run(objective, optimizers::newton_settings{});
  }
  return o;
}

template <class Search>
fit_outcome search_components(fit_setup& s, const fit_options& options, const progress_caller& progress, Search&& search) {
  const auto ended_well = [](const fit_outcome& o) {
    return (!o.criterion_search || optimizers::optimizer_succeeded(o.criterion_search->status)) &&
           o.coefficient_search_ended_well;
  };
  // An end where a component has closed comes after the others, whatever its value: the criterion falls without end as a
  // component closes. The likelihood does so only on one value; a move at zero is often its true maximum.
  const auto rank = [&](const fit_outcome& o) {
    const bool closed = o.criterion_search ? !o.closed.empty() : std::ranges::any_of(o.closed, &closed_component::unbounded);
    return std::pair(!ended_well(o) ? 2 : closed ? 1 : 0,
                     std::isfinite(o.value) ? o.value : std::numeric_limits<double>::infinity());
  };
  std::optional<fit_outcome> best;
  int tried = 0;
  for (const numbers& x : std::exchange(s.starts, {})) {
    s.starts = {x};
    fit_outcome r = search(s);
    tried += r.starts_tried;
    if (!best || rank(r) < rank(*best)) best = std::move(r);
    if (progress.stopped()) break;
  }
  fit_outcome o = std::move(*best);
  o.starts_tried = tried;

  const bool user_ordered = std::ranges::any_of(options.starts, [](const start_value& v) {
    return v.parameter.find('[') != std::string::npos;
  });
  if (!user_ordered && !o.x.empty() && !progress.stopped()) {  // another order takes one more search
    const engine::unit_law_values v = engine::row_model_unit_law_values<engine::law_table>(s.model, o.x);
    const std::vector<int> order =
        components_by_location(s.lowered, v.parameters, static_cast<std::size_t>(v.n_params));
    bool sorted = true;
    for (std::size_t k = 0; k < order.size(); ++k)
      if (order[k] != static_cast<int>(k + 1)) sorted = false;
    if (!sorted) {
      if (const std::optional<numbers> y = reorder_components(s.lowered, s.penalties, o.x, order)) {
        const double lx = log_likelihood_at(s.model, o.x);
        const double ly = log_likelihood_at(s.model, *y);
        // Equal log-likelihoods tell that the components are exchangeable under this permutation.
        if (std::isfinite(lx) && std::isfinite(ly) && std::abs(ly - lx) <= 1e-8 * (1.0 + std::abs(lx))) {
          s.starts = {*y};
          if (!s.hyper_start.empty() && o.u.size() >= s.hyper_start.size())
            s.hyper_start.assign(o.u.begin(), o.u.begin() + static_cast<std::ptrdiff_t>(s.hyper_start.size()));
          fit_outcome ordered = search(s);
          if (ended_well(ordered) && std::isfinite(ordered.value) &&
              ordered.value <= o.value + 1e-6 * (1.0 + std::abs(o.value))) {
            ordered.starts_tried = o.starts_tried;
            ordered.second_start = o.second_start;
            o = std::move(ordered);
          }
        }
      }
    }
  }
  return o;
}

}  // namespace

numbers log_likelihood_gradient(const engine::row_model& m, const numbers& x) {
  numbers g = assemble_at(m, x, engine::row_quantity::gradient).gradient;
  for (double& v : g) v = -v;
  return g;
}

std::string status_text(optimizers::optimizer_status status) {
  using enum optimizers::optimizer_status;
  switch (status) {
    case converged: return "converged";
    case converged_at_resolution: return "converged_at_resolution";
    case stopped_on_change: return "stopped_on_change";
    case stalled: return "stalled";
    case iteration_budget: return "iteration_budget";
    case evaluation_budget: return "evaluation_budget";
    case line_search_failed: return "line_search_failed";
    case start_not_admissible: return "start_not_admissible";
    case stopped_by_request: return "stopped_by_request";
  }
  return "unknown";
}

engine::row_curvature engine_curvature(curvature_kind k) {
  switch (k) {
    case curvature_kind::observed: return engine::row_curvature::observed;
    case curvature_kind::expected: return engine::row_curvature::expected;
    default: return engine::row_curvature::observed_else_expected;
  }
}

// The tolerance and the iterations that the settings of an optimizer have, moved into the limits of its search.
template <class Choice>
optimizers::optimizer_limits limits_taken_from(Choice& choice, double tolerance, std::optional<int> iterations) {
  return std::visit([&]<class Settings>(Settings& own) {
    using namespace optimizers;
    constexpr bool by_length = std::is_same_v<Settings, nelder_mead_settings> || std::is_same_v<Settings, compass_settings> ||
                               std::is_same_v<Settings, brent_settings>;
    optimizer_limits limits{tolerance, own.max_iterations ? own.max_iterations : iterations};
    own.max_iterations.reset();
    if (!by_length && own.tolerance) limits.tolerance = *std::exchange(own.tolerance, std::nullopt);
    return limits;
  }, choice);
}

optimizers::chosen_optimizer outer_optimizer_of(const fit_options& options, double otherwise) {
  optimizers::chosen_optimizer out;
  if (options.outer_optimizer) out.choice = *options.outer_optimizer;
  out.limits = limits_taken_from(out.choice, options.outer_tolerance.value_or(otherwise), options.iteration_budget);
  return out;
}

std::optional<engine::inner_optimizer_options> inner_optimizer_of(const fit_options& options, double otherwise) {
  if (!options.inner_optimizer) return {};
  engine::inner_optimizer_options out{*options.inner_optimizer, {}};
  out.limits = limits_taken_from(out.choice, options.inner_tolerance.value_or(otherwise), options.iteration_budget);
  return out;
}

double inner_tolerance_of(const fit_options& options, double otherwise) {
  if (const auto own = inner_optimizer_of(options, otherwise);
      own && (std::holds_alternative<optimizers::newton_settings>(own->choice) ||
              std::holds_alternative<optimizers::proximal_newton_settings>(own->choice)))
    return own->limits.tolerance;
  return options.inner_tolerance.value_or(otherwise);
}

void set_inner_search(engine::laplace_marginal_criterion<engine::law_table>& c, const planned_options& planned,
                      const fit_options& options, double inner_tolerance) {
  if (options.iteration_budget) c.set_inner_iteration_budget(*options.iteration_budget);
  if (const auto own = inner_optimizer_of(options, inner_tolerance)) c.set_inner_optimizer(*own);
  if (planned.inner_curvature != curvature_kind::observed_else_expected)
    c.set_inner_curvature(engine_curvature(planned.inner_curvature));
}

void set_criterion_options(engine::laplace_marginal_criterion<engine::law_table>& c, const planned_options& options) {
  if (options.determinant_information == information_kind::expected)
    c.set_determinant_information(engine::marginal_determinant_information::expected);
  c.set_kink_orthant_limit(options.kink_orthant_limit);
  if (options.kink_integral) c.set_kink_integral(engine_integral(*options.kink_integral));
  if (options.kink_correction)
    c.set_kink_correction(*options.kink_correction == kink_correction_kind::none ? engine::marginal_kink_correction::none
                                                                                 : engine::marginal_kink_correction::cubic);
}

double conditional_log_likelihood(const engine::row_model& model, const numbers& x) { return log_likelihood_at(model, x); }

// A number made from the bytes of the values, by the 64-bit hash FNV-1a: two fits compare it, since they keep no response.
std::int64_t mark_of(std::initializer_list<const numbers*> values) {
  std::uint64_t h = 14695981039346656037u;
  for (const numbers* v : values) {
    for (const double one : *v)
      for (const auto byte : std::bit_cast<std::array<unsigned char, sizeof(double)>>(one)) h = (h ^ byte) * 1099511628211u;
    h = (h ^ 1u) * 1099511628211u;  // between one list and the next
  }
  return std::bit_cast<std::int64_t>(h);
}

void keep_estimates(fitted_model_data& d, const fit_setup& s, fit_outcome& o, const criterion_covariance& w,
                    std::size_t rows) {
  d.closed.assign(o.x.size(), 0);
  for (const closed_component& c : o.closed)
    for (const int j : c.coordinates) d.closed[static_cast<std::size_t>(j)] = 1;
  d.x = std::move(o.x), d.u = std::move(o.u);
  d.at_kink = std::move(o.at_kink);
  d.criterion_hessian = std::move(o.criterion_hessian);
  // ponytail: dense, left out above 10^7 numbers; the cross derivatives of the criterion, which are sparse, would do instead
  if (o.mode_derivative.size() <= 10'000'000) d.mode_derivative = std::move(o.mode_derivative);
  d.information = std::move(o.information), d.penalty_curvature = std::move(o.penalty_curvature);
  d.criterion_covariance = w.entries;
  d.equation_ends.clear();
  for (const equation_end& e : o.equation_ends) d.equation_ends.push_back(e.direction);
  d.roles = s.roles;
  const numbers& weight = s.lowered.spec.weight;
  const std::vector<int>& no_response = s.lowered.spec.reduction.recursion.no_response;
  d.observation_count = weight.empty()
                            ? static_cast<double>(rows) - std::accumulate(no_response.begin(), no_response.end(), 0.0)
                            : std::accumulate(weight.begin(), weight.end(), 0.0);
}

void keep_for_later(fitted_model_data& d, fit_setup& s, fit_outcome& o, const criterion_covariance& w,
                    std::int64_t data_rows) {
  keep_estimates(d, s, o, w, d.plan.rows.size());
  d.response_dimension = s.lowered.spec.response_dimension;
  d.data_rows = data_rows;
  d.response_mark = mark_of({&s.lowered.spec.y, &s.lowered.spec.weight});
  d.form_request = s.form_request;
  d.on_criterion = std::move(s.on_criterion), d.centred = std::move(o.centred);
  d.smooth_products = std::move(s.smooth_products);
  d.lowered = std::move(s.lowered);
  // of the rows, what lower_new_rows() reads: a response
  engine::row_model_spec first;
  first.response_dimension = d.response_dimension;
  first.y.assign(d.lowered.spec.y.begin(), d.lowered.spec.y.begin() + d.response_dimension);
  for (std::size_t k = 0; k < first.y.size(); ++k)  // the engine takes no component that is missing in every row
    for (std::size_t i = k; std::isnan(first.y[k]) && i < d.lowered.spec.y.size(); i += first.y.size())
      first.y[k] = d.lowered.spec.y[i];
  d.lowered.spec = std::move(first);
  d.lowered.value_bases.clear();  // only the specification points at them
  for (lowered_break_point& b : d.lowered.break_points) b.z.clear(), b.changes.clear();
  d.penalties = std::move(s.penalties);
}

}  // namespace detail_fit

fitted_model fit(const model_description& model, const data_table& data, const fit_options& options,
                 const fit_progress_callback& callback) {
  using namespace detail_fit;
  auto d = std::make_shared<fitted_model_data>();
  d->description = model;
  d->plan = check(model, data, options);
  progress_caller progress(callback, d->plan.options.selection ? d->plan.fit_count : 0);
  if (!Kokkos::is_initialized())
    throw model_error(code::missing_statement, {}, "the library is not started", "Start it before the first fit");
  if (const int running = Kokkos::DefaultHostExecutionSpace().concurrency(); options.threads && *options.threads != running)
    throw model_error(code::not_applicable, {},
                      "option `threads`: the program runs on " + std::to_string(running) +
                          " threads, and a fit does not change their number",
                      "Leave the option out, or start the library again with the number that you want before the fit");
  if (d->plan.route == fit_route::break_points) {
    fit_with_break_points(*d, data, options, callback);
    d->certificate.elapsed_seconds = progress.seconds();
    return fitted_model(std::move(d));
  }
  std::optional<fit_setup> s;
  try {
    s = prepare_fit(model, data, d->plan, options, progress.trace(fit_phase::coefficient_search));
    if (has_common_break_points(s->lowered)) place_common_break_points(*s, d->plan, options, progress.trace_of_places());
    d->criterion.options = d->plan.options;
    const bool marginal = d->plan.route == fit_route::marginal_criterion;
    const search_runner one = [&](const fit_setup& at, planned_options& used) {
      return marginal ? maximize_marginal(at, d->plan, options, used, progress)
                      : maximize_likelihood(at, d->plan, options, progress);
    };
    const auto all_starts = [&](fit_setup& at, planned_options& used) {
      return at.lowered.law.components
                 ? search_components(at, options, progress, [&](const fit_setup& from) { return one(from, used); })
                 : one(at, used);
    };
    fit_outcome o;
    if (d->plan.options.selection) {
      const search_runner search = [&](const fit_setup& at, planned_options& used) {
        progress.next_fit();
        fit_outcome r;
        if (at.lowered.law.components) {
          fit_setup own = at;  // ponytail: a copy of the lowered model at every fit; keep the starts apart from it if it costs
          r = all_starts(own, used);
        } else {
          r = one(at, used);
        }
        r.stopped = progress.stopped();
        return r;
      };
      selection_outcome chosen = choose_candidate(*s, data, d->plan, options, search);
      o = std::move(chosen.fit);
      d->criterion.options = chosen.used;
      d->selection = std::move(chosen.summary);
      d->candidates = std::move(chosen.candidates), d->candidate_coefficients = std::move(chosen.coefficients);
    } else {
      o = all_starts(*s, d->criterion.options);
    }
    o.stopped = progress.stopped();
    if (o.stopped) {  // also when the point kept is of a search that had ended before
      if (o.criterion_search) o.criterion_search->status = optimizers::optimizer_status::stopped_by_request;
      else o.coefficient_search.status = status_text(optimizers::optimizer_status::stopped_by_request);
    }
    d->criterion.kind = marginal ? criterion_kind::laplace_marginal : criterion_kind::penalized_likelihood;
    d->criterion.value = o.value, d->criterion.free_part_constant = s->free_part_constant;
    d->conditional_log_likelihood = o.conditional;
    const criterion_covariance w = invert_criterion_hessian(o);
    d->certificate = make_certificate(*s, o, w);
    if (detail_ordinal::is_ordinal(s->lowered.law) && d->certificate.state == certificate_state::not_converged)
      if (const auto text = detail_ordinal::meeting_thresholds_text(
              s->lowered.law, s->lowered.response_coordinates, d->plan.rows,
              engine::row_model_unit_law_values<engine::law_table>(s->model, o.x).parameters))
        d->certificate.events.push_back({certificate_event_kind::failed_evaluation, "thresholds_meet", 1, *text});
    write_tables(*s, o, w, *d);
    if (s->common_places) write_common_break_points(*s, *d);
    keep_for_later(*d, *s, o, w, data.rows());
  } catch (const std::logic_error& e) {  // the engine refuses with invalid_argument, logic_error and out_of_range
    if (progress.thrown()) std::rethrow_exception(progress.thrown());
    throw_engine_refusal(e.what(), s ? &s->lowered : nullptr, d->plan.rows);
  }
  d->certificate.elapsed_seconds = progress.seconds();
  return fitted_model(std::move(d));
}

}  // namespace laplace::model
