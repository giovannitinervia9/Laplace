// The forms of a response in the engine's terms. A censored row is a closed interval [y, upper], a window is (entry, exit],
// and a Box-Cox transform is a pair of nodes that read the exponent and a column with the response.
#include "lower_response.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

namespace laplace::model {
namespace {

using numbers = std::vector<double>;
constexpr double infinity = std::numeric_limits<double>::infinity();

// the numbers after `after` and up to `up_to`
struct open_closed_interval {
  double after = -infinity, up_to = infinity;
};

open_closed_interval bounds_of(const truncation_bounds& b) {
  open_closed_interval w;
  if (b.above) w.after = *b.above;
  if (b.from) w.after = std::nextafter(*b.from, -infinity);
  if (b.to) w.up_to = *b.to;
  if (b.below) w.up_to = std::nextafter(*b.below, -infinity);
  return w;
}

void add_window(numbers entry, numbers exit, numbers upper, lowered_model& out) {
  // The mass of a point is added to a truncated law, so the bounds of such a law are not those of the response.
  if (out.law.truncation && out.law.atoms.empty() && !out.law.components) {
    const open_closed_interval w = bounds_of(*out.law.truncation);
    for (double& e : entry) e = std::max(e, w.after);
    for (double& e : exit) e = std::min(e, w.up_to);
    out.law.truncation.reset();
    out.decisions.push_back({{}, {}, "The constant bounds of the law are part of the window of each row."});
  }
  engine::row_model_spec& s = out.spec;
  for (numbers* v : {&entry, &exit, &upper}) {
    s.distrib_data.push_back(static_cast<int>(s.data_column.size()));
    s.data_column.push_back(std::move(*v));
  }
  out.windowed = true;
}

}  // namespace

void window_exact_response(lowered_model& model) {
  const engine::row_model_spec& s = model.spec;
  if (model.windowed || s.response_dimension != 1 || s.response_value >= 0)
    throw std::invalid_argument("window_exact_response: the response must be one number, neither censored, limited to a "
                                "window nor transformed");
  const std::size_t n = s.y.size();
  add_window(numbers(n, -infinity), numbers(n, infinity), s.y, model);
}

namespace detail_lowering {

void check_box_cox(const response_description& r, const distrib_description& law) {
  const auto refuse = [](const std::string& what) {
    throw model_error(model_error_code::unsupported_combination, {},
                      "a Box-Cox response with " + what + ": the law is that of the transform, whose scale moves with "
                      "`exponent`",
                      "Transform the column before the model, or leave the transform out");
  };
  if (!r.entry_column.empty() || !r.exit_column.empty()) refuse("a limit of the observed values by row");
  if (law.truncation) refuse("a truncated law");
  if (!law.atoms.empty()) refuse("a point of mass");
}

described_parameter box_cox_exponent() {
  described_parameter p;
  p.name = "exponent";
  p.lower = -infinity, p.upper = infinity;
  p.default_link = identity_map();
  p.meaning = "exponent of the Box-Cox transform";
  return p;
}

void add_box_cox_nodes(engine::row_model_spec& s) {
  engine::pointwise_node node;
  node.input[0] = s.param_value.back();
  s.param_value.pop_back();
  node.data_column = static_cast<int>(s.data_column.size());
  s.data_column.push_back(s.y);
  const auto add = [&](engine::pointwise_node_kind kind) {
    node.kind = kind;
    s.nodes.push_back(node);
    return s.n_predictors + static_cast<int>(s.nodes.size()) - 1;
  };
  s.response_value = add(engine::pointwise_node_kind::box_cox_of_data);
  s.contribution_value = add(engine::pointwise_node_kind::box_cox_log_jacobian);
}

void lower_observed_intervals(const response_description& r, const column_reader& column, lowered_model& out) {
  numbers& y = out.spec.y;
  const std::size_t n = y.size();
  numbers upper = r.kind == response_kind::interval ? column(r.columns[1]) : y;
  if (r.kind == response_kind::right_censored || r.kind == response_kind::left_censored) {
    const bool right = r.kind == response_kind::right_censored;
    const bool integers = distrib_catalogue().entry(out.law.name).kind == distrib_value_kind::discrete;
    const numbers& event = column(r.columns[1]);
    for (std::size_t i = 0; i < n; ++i) {
      if (event[i] == 1.0) continue;
      // the first value beyond the time: a point of mass at the time itself is not beyond it
      double c = y[i];
      if (integers)
        c = right ? std::floor(c) + 1.0 : std::ceil(c) - 1.0;
      else if (std::ranges::find(out.law.atoms, c, &atom_description::point) != out.law.atoms.end())
        c = std::nextafter(c, right ? infinity : -infinity);
      y[i] = right ? c : -infinity;
      upper[i] = right ? infinity : c;
    }
    if (integers)
      out.decisions.push_back({{}, {}, std::string("A row whose event is 0 has a whole number ") +
                                           (right ? "larger" : "smaller") + " than its time, the time excluded."});
  }
  add_window(r.entry_column.empty() ? numbers(n, -infinity) : column(r.entry_column),
             r.exit_column.empty() ? numbers(n, infinity) : column(r.exit_column), std::move(upper), out);
}

}  // namespace detail_lowering
}  // namespace laplace::model
