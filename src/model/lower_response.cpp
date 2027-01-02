// The forms of a response in the engine's terms. A censored row is a closed interval [y, upper], a window is (entry, exit],
// and a Box-Cox or Yeo-Johnson transform is a pair of nodes that read the exponent and a column with the response.
#include "lower_response.hpp"
#include "shared_rules.hpp"

#include <laplace/model/compiled_forms.hpp>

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

void add_window(numbers entry, numbers exit, numbers upper, lowered_model& out) {
  for (double& u : upper)
    if (std::isnan(u)) u = infinity;  // no response there: nothing reads the interval
  // The mass of a point is added to a truncated law, so the bounds of such a law are not those of the response.
  if (out.law.truncation && out.law.atoms.empty() && !out.law.components) {
    const constant_window w = truncation_window(*out.law.truncation);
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

// the data of the law of a censored vector: the upper end of each of its numbers, `upper` by rows
void add_upper_ends(const numbers& upper, lowered_model& out) {
  engine::row_model_spec& s = out.spec;
  const auto d = static_cast<std::size_t>(s.response_dimension);
  for (std::size_t k = 0; k < d; ++k) {
    s.distrib_data.push_back(static_cast<int>(s.data_column.size()));
    numbers& column = s.data_column.emplace_back();
    for (std::size_t j = k; j < upper.size(); j += d) column.push_back(upper[j]);
  }
  out.windowed = true;
}

// From the first column of a response in `y` to the interval of each row: `y` becomes its lower end, and the upper one is
// returned. `name` is that of the response, empty when there is one.
numbers ends_of_rows(const response_description& r, const distrib_description& law, const std::string& name,
                     const detail_lowering::column_reader& column, numbers& y, std::vector<lowering_decision>& decisions) {
  const std::size_t n = y.size();
  numbers upper = r.kind == response_kind::interval ? column(r.columns[1]) : y;
  if (r.kind == response_kind::right_censored || r.kind == response_kind::left_censored) {
    const bool right = r.kind == response_kind::right_censored;
    const bool integers = distrib_catalogue().entry(law.name).kind == distrib_value_kind::discrete;
    const numbers& event = column(r.columns[1]);
    for (std::size_t i = 0; i < n; ++i) {
      if (std::isnan(y[i])) continue;  // no response
      if (event[i] == 1.0) continue;
      // the first value beyond the time: a point of mass at the time itself is not beyond it
      double c = y[i];
      if (integers)
        c = right ? std::floor(c) + 1.0 : std::ceil(c) - 1.0;
      else if (std::ranges::find(law.atoms, c, &atom_description::point) != law.atoms.end())
        c = std::nextafter(c, right ? infinity : -infinity);
      y[i] = right ? c : -infinity;
      upper[i] = right ? infinity : c;
    }
    if (integers)
      decisions.push_back({{}, {}, (name.empty() ? "A row" : "A row of `" + name + "`") + " whose event is 0 has a whole number " +
                                           (right ? "larger" : "smaller") + " than its time, the time excluded."});
  }
  return upper;
}

}  // namespace

void window_exact_response(lowered_model& model) {
  const engine::row_model_spec& s = model.spec;
  if (model.windowed || s.response_value >= 0)
    throw std::invalid_argument("window_exact_response: the response must be neither censored, limited to a window nor "
                                "transformed");
  if (s.response_dimension != 1) return add_upper_ends(s.y, model);
  const std::size_t n = s.y.size();
  add_window(numbers(n, -infinity), numbers(n, infinity), s.y, model);
}

namespace detail_lowering {

described_parameter transform_exponent(response_kind kind) {
  described_parameter p;
  p.name = "exponent";
  p.lower = -infinity, p.upper = infinity;
  p.default_link = identity_map();
  p.meaning = std::string("exponent of the ") + detail_shared::transform_name(kind) + " transform";
  return p;
}

void add_transform_nodes(engine::row_model_spec& s, response_kind kind) {
  engine::pointwise_node node;
  node.input[0] = s.param_value.back();
  s.param_value.pop_back();
  node.data_column = static_cast<int>(s.data_column.size());
  s.data_column.push_back(s.y);
  const auto add = [&](engine::pointwise_node_kind node_kind) {
    node.kind = node_kind;
    s.nodes.push_back(node);
    return s.n_predictors + static_cast<int>(s.nodes.size()) - 1;
  };
  const bool box_cox = kind == response_kind::box_cox;
  s.response_value = add(box_cox ? engine::pointwise_node_kind::box_cox_of_data
                                 : engine::pointwise_node_kind::yeo_johnson_of_data);
  s.contribution_value = add(box_cox ? engine::pointwise_node_kind::box_cox_log_jacobian
                                     : engine::pointwise_node_kind::yeo_johnson_log_jacobian);
}

void lower_observed_intervals(const response_description& r, const column_reader& column, lowered_model& out) {
  const std::size_t n = out.spec.y.size();
  numbers upper = ends_of_rows(r, out.law, "", column, out.spec.y, out.decisions);
  add_window(r.entry_column.empty() ? numbers(n, -infinity) : column(r.entry_column),
             r.exit_column.empty() ? numbers(n, infinity) : column(r.exit_column), std::move(upper), out);
}

void lower_joint_intervals(const response_description& r, const column_reader& column, lowered_model& out) {
  const std::size_t d = r.responses.size();
  numbers& y = out.spec.y;
  numbers upper(y.size());
  for (std::size_t k = 0; k < d; ++k) {
    numbers lower = column(r.columns[k]);
    const numbers last = ends_of_rows(r.responses[k], out.law.margins[k], r.columns[k], column, lower, out.decisions);
    for (std::size_t i = 0; i < lower.size(); ++i) y[i * d + k] = lower[i], upper[i * d + k] = last[i];
  }
  add_upper_ends(upper, out);
}

void lower_unobserved_rows(std::size_t rows, lowered_model& out) {
  if (out.spec.response_dimension != 1) {
    out.spec.y.assign(rows * static_cast<std::size_t>(out.spec.response_dimension), -infinity);
    return add_upper_ends(numbers(out.spec.y.size(), infinity), out);
  }
  out.spec.y.assign(rows, -infinity);
  add_window(numbers(rows, -infinity), numbers(rows, infinity), numbers(rows, infinity), out);
}

}  // namespace detail_lowering
}  // namespace laplace::model
