// simulate() without a fit. The lowering of a model reads a response, but its values change nothing except the starts of a
// search, so a response is made up that the law can have in every row. From there on the numbers given take the place of the
// estimates of a fit.
#include "simulate_model.hpp"

#include "fit_setup.hpp"
#include "name_list.hpp"
#include "shared_rules.hpp"
#include "validate_checks.hpp"

#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/model_plan.hpp>
#include <laplace/model/simulation.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model {

namespace {

using namespace detail_fit;
using code = model_error_code;
using detail_names::quoted;
using detail_validate::value_interval;
constexpr double infinity = std::numeric_limits<double>::infinity();

// The values that the law of the response can have: one interval, or one for each margin; none for a law that validate() refuses.
struct law_values : detail_validate::model_check {
  explicit law_values(const model_content& m) : model_check(m, nullptr, missing_rule::refuse) { check_law(); }
  const std::vector<value_interval>& intervals() const { return values_; }
};

// The series of a model, which run() finds in the description.
struct model_series : detail_validate::model_check {
  explicit model_series(const model_content& m) : model_check(m, nullptr, missing_rule::refuse) { (void)run(); }
  bool any() const { return !orders_.empty(); }
  bool passes_without_response() const { return goes_on_without_response(); }
  void check(const data_table& data, const std::vector<std::int64_t>& rows, missing_rule missing) {
    data_ = &data, missing_ = missing, kept_ = rows;
    with_recursion_ = with_recursion_ && std::ranges::all_of(m_.response->columns, [&](const auto& name) { return data.has_column(name); });
    for (const auto& [order, series] : orders_)
      attempt({}, [&, &order = order, &series = series] { check_order_values(order, series, {}); });
    check_gaps();
    if (!found_.empty()) throw found_.front();
  }
};

// A value of `s` in (entry, exit]. Where there is none, one of `s`: validate() then refuses the row.
double value_inside(const value_interval& s, double entry, double exit) {
  if (s.integers) {
    double low = std::ceil(s.lower);
    if (!s.with_lower && low == s.lower) low += 1.0;
    if (std::isfinite(entry)) low = std::max(low, std::floor(entry) + 1.0);
    return std::isfinite(low) ? low : std::isfinite(std::min(s.upper, exit)) ? std::floor(std::min(s.upper, exit)) - 1.0 : 0.0;
  }
  const double low = std::max(s.lower, entry), high = std::min(s.upper, exit);
  if (std::isfinite(low) && std::isfinite(high)) return low + 0.5 * (high - low);
  if (std::isfinite(low)) return low + std::max(1.0, std::fabs(low));
  if (std::isfinite(high)) return high - std::max(1.0, std::fabs(high));
  return 0.0;
}

// A category for each row, counted from zero, one after the other: every category has a row, also when the rows with a
// missing value, which have a turn of their own, are left out.
std::vector<std::size_t> categories_in_turn(const data_table& data, const std::vector<std::string>& response, std::size_t count) {
  std::vector<std::string> others = data.column_names();
  std::erase_if(others, [&](const std::string& name) { return std::ranges::find(response, name) != response.end(); });
  std::vector<char> complete(static_cast<std::size_t>(data.rows()), 0);
  for (const std::int64_t i : data.complete_rows(others)) complete[static_cast<std::size_t>(i)] = 1;
  std::size_t next[2] = {0, 0};
  std::vector<std::size_t> out;
  for (const char c : complete) out.push_back(next[static_cast<std::size_t>(c)]++ % count);
  return out;
}

}  // namespace

data_table detail_fit::with_made_up_response(const model_content& m, const data_table& data) {
  const response_description& r = *m.response;
  const distrib_catalogue_entry& entry = distrib_catalogue().entry(m.distrib->name);
  const auto n = static_cast<std::size_t>(data.rows());
  const auto numbers_of = [&](const std::string& name) {
    numbers v(n, nan);
    if (data.has_column(name) && data.kind(name) == column_kind::numeric) data.read_column(name, v);
    return v;
  };
  const bool counts = entry.vector && entry.kind == distrib_value_kind::discrete;
  std::vector<numbers> made(r.columns.size(), numbers(n, 0.0));
  std::vector<std::string> labels;
  if (counts && r.columns.size() == 1) {
    const std::string& name = r.columns.front();
    if (!data.has_column(name) || data.kind(name) != column_kind::factor)
      throw model_error(code::missing_statement, {.column = name},
                        "the categories of the response are the labels of the factor " + quoted(name) + ", which the data do not have",
                        "Add the factor with any of its levels in the rows: only its labels are read");
    labels = data.labels(name);
    if (labels.empty()) return data;  // refused by validate()
    const std::vector<std::size_t> turn = categories_in_turn(data, r.columns, labels.size());
    for (std::size_t i = 0; i < n; ++i) made[0][i] = static_cast<double>(turn[i]);
  } else if (counts) {  // the first trials of a row go one to each category in turn, the others to the last one reached
    const auto field = r.fields.find("size");
    const numbers size = field == r.fields.end() ? numbers(n, 0.0) : numbers_of(field->second);
    const std::size_t K = made.size();
    std::size_t k = 0;
    for (std::size_t i = 0; i < n; ++i) {
      if (!(size[i] > 0.0)) continue;
      const double alone = std::min(size[i], static_cast<double>(K));
      for (double j = 0.0; j < alone; ++j) made[k++ % K][i] += 1.0;
      made[(k - 1) % K][i] += size[i] - alone;
    }
  } else if (entry.name == "dirichlet") {
    for (numbers& v : made) std::ranges::fill(v, 1.0 / static_cast<double>(made.size()));
  } else {
    const law_values law(m);
    const numbers from = r.entry_column.empty() ? numbers(n, -infinity) : numbers_of(r.entry_column);
    const numbers to = r.exit_column.empty() ? numbers(n, infinity) : numbers_of(r.exit_column);
    for (std::size_t k = 0; k < made.size() && k < law.intervals().size(); ++k) {
      value_interval inside = law.intervals()[k];
      if (r.kind == response_kind::box_cox) inside.lower = std::max(inside.lower, 0.0);  // the transform takes numbers above 0
      for (std::size_t i = 0; i < n; ++i)
        made[k][i] = value_inside(inside, std::isnan(from[i]) ? -infinity : from[i],
                                  std::isnan(to[i]) ? infinity : to[i]);
    }
    if (made.size() == 1 && data.has_column(r.columns.front()) && data.kind(r.columns.front()) == column_kind::numeric) {
      const numbers given = numbers_of(r.columns.front());
      if (std::ranges::any_of(given, [](double v) { return std::isnan(v); }) && model_series(m).passes_without_response())
        for (std::size_t i = 0; i < n; ++i)
          if (std::isnan(given[i])) made[0][i] = nan;
    }
  }

  data_table out = data;
  for (std::size_t k = 0; k < made.size(); ++k) {
    if (std::ranges::count(r.columns, r.columns[k]) > 1) return data;  // refused by validate()
    out.remove_column(r.columns[k]);
    if (labels.empty())
      out.add_column(r.columns[k], std::move(made[k]));
    else
      out.add_factor(r.columns[k], std::vector<std::int32_t>(made[k].begin(), made[k].end()), labels);
  }
  return out;
}

bool detail_fit::has_series(const model_content& m) {
  if (m.distrib && m.distrib->components && m.distrib->components->kind == component_kind::hidden_states) return true;
  return model_series(m).any();
}

void detail_fit::refuse_unobserved_series(const model_content& m) {
  const response_description& r = *m.response;
  if (r.kind == response_kind::columns && r.entry_column.empty() && r.exit_column.empty()) return;
  if (!has_series(m)) return;
  const bool hidden = m.distrib && m.distrib->components && m.distrib->components->kind == component_kind::hidden_states;
  throw model_error(code::unsupported_combination, {},
                    std::string("a response that is censored or limited by row is not simulated in a model with ") +
                        (hidden ? "hidden states" : "a recursion") +
                        ": the state of a row depends on what was observed in the rows before it",
                    "Simulate the model without the censoring and the limits");
}

std::vector<char> detail_fit::rows_without_draw(const model_content& m, const data_table& data,
                                                const std::vector<std::int64_t>& rows, missing_rule missing) {
  model_series s(m);
  s.check(data, rows, missing);
  if (!s.passes_without_response() || !m.response || m.response->columns.empty()) return {};
  const std::string& column = m.response->columns.front();
  if (!data.has_column(column) || data.kind(column) != column_kind::numeric) return {};
  numbers y(static_cast<std::size_t>(data.rows()));
  data.read_column(column, y);
  std::vector<char> out(rows.size(), 0);
  bool any = false;
  for (std::size_t i = 0; i < rows.size(); ++i)
    if (std::isnan(y[static_cast<std::size_t>(rows[i])])) out[i] = 1, any = true;
  return any ? out : std::vector<char>{};
}

result_table simulate(const model_description& model, const data_table& data, const std::vector<start_value>& values, int draws,
                      std::uint64_t seed, const simulation_request& request) {
  if (request.missing == missing_rule::keep_observed)
    throw model_error(code::not_applicable, {}, "a simulation draws every component of the response",
                      "Drop the rows with missing values instead");
  model_description observed = model;  // before censoring, with the limits that the data have, and without weights
  model_content& m = observed.content();
  if (!m.response || !m.distrib) validate(model);  // refuses it
  response_description& r = *m.response;
  refuse_unobserved_series(m);
  if (r.kind == response_kind::joint) r.kind = response_kind::columns, r.responses.clear();
  if (!detail_shared::transform_name(r.kind) && r.kind != response_kind::columns && !r.columns.empty()) r.kind = response_kind::columns, r.columns.resize(1);
  for (std::string* limit : {&r.entry_column, &r.exit_column})
    if (!limit->empty() && !data.has_column(*limit)) limit->clear();
  m.weights.clear();

  const data_table table = with_made_up_response(m, data);
  auto d = std::make_shared<fitted_model_data>();
  d->description = observed;
  fit_options options;
  options.missing = request.missing;
  d->plan = check(observed, table, options);
  if (!Kokkos::is_initialized())
    throw model_error(code::missing_statement, {}, "the library is not started", "Start it before the first simulation");
  try {
    fit_setup s = prepare_simulation(observed, table, d->plan, values, request.effects == simulated_effects::drawn);
    d->form_request = s.form_request;
    d->response_dimension = s.lowered.spec.response_dimension;
    d->data_rows = table.rows();
    d->x = std::move(s.starts.front());
    d->u = std::move(s.hyper_start);
    d->penalties = std::move(s.penalties);
    d->lowered = std::move(s.lowered);
  } catch (const std::logic_error& e) {
    throw_engine_refusal(e.what(), nullptr, d->plan.rows);
  }
  return fitted_model(std::move(d)).simulate(table, draws, seed, request);
}

}  // namespace laplace::model
