// What fit() prepares: the model of the engine, the role of every coordinate and the starting values.
#include "fit_setup.hpp"

#include "break_point_values.hpp"
#include "center_columns.hpp"
#include "lower_plain.hpp"
#include "lower_smooth.hpp"
#include "name_list.hpp"
#include "shared_rules.hpp"
#include "selection.hpp"
#include "ordinal_response.hpp"

#include <laplace/dense/dense.hpp>
#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/start_values.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace laplace::model::detail_fit {

namespace {

using code = model_error_code;
using detail_names::listed_names;
using detail_names::quoted;
using coordinate_key = std::tuple<std::string, std::string, std::string>;  // equation, term, label
using host_vector = Kokkos::View<double*, engine::row_model_view::mem>;

// the term of the description that has each coordinate; null for a block
std::vector<const lowered_term*> terms_of(const lowered_model& low) {
  std::vector<const lowered_term*> out(low.coordinates.size(), nullptr);
  for (const lowered_term& t : low.terms) {
    if (t.grouping < 0) {
      for (int j = 0; j < t.count; ++j) out[static_cast<std::size_t>(t.first + j)] = &t;
      continue;
    }
    const lowered_grouping& g = low.groupings[static_cast<std::size_t>(t.grouping)];
    for (int level = 0; level < static_cast<int>(g.levels.size()); ++level)
      for (int j = 0; j < t.count; ++j)
        out[static_cast<std::size_t>(g.first_coordinate + level * g.width + t.first + j)] = &t;
  }
  return out;
}

bool is_intercept(const lowered_term* t) {
  return t && t->source && std::holds_alternative<intercept_content>(t->source->content);
}

// ---------------------------------------------------------------- the coefficients beside a smooth

// Whether the predictors that contain a smooth of a named value have one constant each, among `own`, and these constants are
// in no other predictor: the mean of the curve can then enter them. Returns those constants, or none.
std::set<int> constants_of_readers(const lowered_model& low, const std::vector<const lowered_term*>& term, const lowered_smooth& m,
                                   const std::set<int>& own) {
  if (m.dropped_column < 0 && m.transform.empty()) return {};  // it kept its own constant
  std::map<const lowered_term*, std::set<int>> predictors;
  for (const engine::design_entries& d : low.spec.design)
    if (const auto at = std::ranges::find_if(d.coefficient, [](int k) { return k >= 0; }); at != d.coefficient.end())
      predictors[term[static_cast<std::size_t>(*at)]].insert(d.predictor);
  const std::set<int>& read = predictors[term[static_cast<std::size_t>(m.first)]];
  std::set<int> out, with_constant;
  for (const int c : own) {
    const std::set<int>& in = predictors[term[static_cast<std::size_t>(c)]];
    if (std::ranges::none_of(in, [&](int p) { return read.contains(p); })) continue;
    for (const int p : in)
      if (!with_constant.insert(p).second) return {};
    out.insert(c);
  }
  return with_constant == read ? out : std::set<int>{};
}

numbers mean_of_functions(const lowered_smooth& m, const std::vector<numbers>& x) {
  if (x.empty() || x.front().empty()) return {};
  const auto n = static_cast<double>(x.front().size());
  const engine::design_entries rows = detail_lowering::smooth_rows_at(m, x);  // without the multiplier
  numbers mean(static_cast<std::size_t>(m.columns), 0.0);
  for (std::size_t e = 0; e < rows.value.size(); ++e)
    if (rows.coefficient[e] >= 0) mean[static_cast<std::size_t>(rows.coefficient[e])] += rows.value[e] / n;
  return mean;
}

std::vector<centred_intercept> centred_intercepts(const fit_setup& s, const data_table& data,
                                                  const std::vector<std::int64_t>& used) {
  const lowered_model& low = s.lowered;
  const std::vector<const lowered_term*> term = terms_of(low);
  std::map<std::string, numbers> columns;
  const auto column = [&](const std::string& name) -> const numbers& {
    const auto [at, added] = columns.try_emplace(name);
    if (added) {
      numbers all(static_cast<std::size_t>(data.rows()));
      data.read_column(name, all);
      for (const std::int64_t i : used) at->second.push_back(all[static_cast<std::size_t>(i)]);
    }
    return at->second;
  };
  std::set<int> own;
  for (std::size_t c = 0; c < term.size(); ++c)
    if (is_intercept(term[c]) && s.roles[c] && term[c]->source->shared_coefficients.empty()) own.insert(static_cast<int>(c));
  std::vector<std::set<int>> of_readers;  // by smooth
  for (const lowered_smooth& m : low.smooths)
    of_readers.push_back(m.free_columns >= 0 || !m.also_at.empty() ? std::set<int>{} : constants_of_readers(low, term, m, own));
  std::vector<centred_intercept> out;
  for (std::size_t c = 0; c < low.coordinates.size(); ++c) {
    if (!term[c] || !term[c]->source || !s.roles[c]) continue;
    const std::string& label = low.coordinates[c].label;
    // the coefficient of a number takes the means of the curves that multiply it
    const auto* linear = std::get_if<linear_content>(&term[c]->source->content);
    const bool number = linear && std::ranges::find(linear->columns, label) != linear->columns.end();
    if (!is_intercept(term[c]) && !number) continue;
    // a coefficient of several equations is no value of one of them
    if (term[c]->source->shared_coefficients.contains(label)) continue;
    centred_intercept one{static_cast<int>(c), {}};
    for (std::size_t k = 0; k < low.smooths.size(); ++k) {
      const lowered_smooth& m = low.smooths[k];
      if (m.free_columns >= 0 || !m.also_at.empty()) continue;  // each of its functions has mean zero already
      if (m.equation != low.coordinates[c].equation && !of_readers[k].contains(one.coordinate)) continue;
      if (m.by != (number ? label : std::string{}) || !m.levels.empty()) continue;
      if (m.margins.front().column.empty()) continue;  // a smooth of a value: centred_at()
      std::vector<numbers> x;
      for (const lowered_margin& margin : m.margins) x.push_back(column(margin.column));
      const numbers mean = mean_of_functions(m, x);
      for (int j = 0; j < m.columns; ++j) one.means.emplace_back(m.first + j, mean[static_cast<std::size_t>(j)]);
    }
    if (!one.means.empty()) out.push_back(std::move(one));
  }
  return out;
}

struct curve_of_value {
  const lowered_smooth* smooth;
  int argument;
  std::vector<int> coordinates;
};

// The smooths of a value whose mean can enter coordinates: the sums that add the curve have one constant each, and these
// constants are added nowhere without the curve.
std::vector<curve_of_value> curves_of_values(const fit_setup& s) {
  const engine::row_model_spec& spec = s.lowered.spec;
  const int R = spec.n_predictors;
  const std::vector<const lowered_term*> term = terms_of(s.lowered);
  const auto inputs_of = [&](const engine::pointwise_node& nd) -> std::vector<int> {
    if (nd.kind == engine::pointwise_node_kind::formula)
      return spec.formulas[static_cast<std::size_t>(nd.formula)].input;
    if (nd.kind == engine::pointwise_node_kind::link || nd.kind == engine::pointwise_node_kind::smooth_of_value)
      return {nd.input[0]};
    std::vector<int> out;
    for (const int v : nd.input)
      if (v >= 0) out.push_back(v);
    return out;
  };
  const auto is_sum = [&](std::size_t ni) {
    const engine::pointwise_node& nd = spec.nodes[ni];
    if (nd.kind != engine::pointwise_node_kind::formula) return false;
    const engine::formula_node_spec& f = spec.formulas[static_cast<std::size_t>(nd.formula)];
    if (!f.data_column.empty()) return false;
    std::string joined;
    for (std::size_t i = 0; i < f.param_names.size(); ++i) {
      if (i > 0) joined += " + ";
      joined += f.param_names[i];
    }
    return f.text == joined;
  };
  const auto readers = [&](int v) {
    std::vector<std::size_t> out;
    for (std::size_t i = 0; i < spec.nodes.size(); ++i) {
      const std::vector<int> in = inputs_of(spec.nodes[i]);
      if (std::ranges::find(in, v) != in.end()) out.push_back(i);
    }
    return out;
  };
  const auto direct = [&](int v) {
    return std::ranges::find(spec.param_value, v) != spec.param_value.end() || v == spec.response_value ||
           v == spec.contribution_value;
  };

  std::vector<curve_of_value> out;
  std::size_t k = 0;
  for (std::size_t idx = 0; idx < spec.nodes.size(); ++idx) {
    const engine::pointwise_node& node = spec.nodes[idx];
    if (node.kind != engine::pointwise_node_kind::smooth_of_value) continue;
    const lowered_smooth* smooth =
        &*std::ranges::find(s.lowered.smooths, spec.smooths[k++].coefficient_first, &lowered_smooth::first);
    const int argument = node.input[0];
    int value = R + static_cast<int>(idx);
    if (!smooth->by.empty()) {
      int product = -1;
      for (std::size_t ni = 0; ni < spec.nodes.size(); ++ni) {
        if (spec.nodes[ni].kind != engine::pointwise_node_kind::formula) continue;
        const engine::formula_node_spec& f = spec.formulas[static_cast<std::size_t>(spec.nodes[ni].formula)];
        if (f.text == "curve * number" && f.input.size() == 1 && f.input[0] == value) {
          product = R + static_cast<int>(ni);
          break;
        }
      }
      if (product < 0) continue;
      value = product;
    }
    const auto wanted = [&](int c) {
      if (c < 0) return false;
      const auto u = static_cast<std::size_t>(c);
      if (!term[u] || !term[u]->source || term[u]->grouping >= 0 || !s.roles[u]) return false;
      const std::string& label = s.lowered.coordinates[u].label;
      if (term[u]->source->shared_coefficients.contains(label)) return false;
      if (smooth->by.empty()) return is_intercept(term[u]) && term[u]->source->shared_coefficients.empty();
      const auto* linear = std::get_if<linear_content>(&term[u]->source->content);
      return linear && std::ranges::find(linear->columns, label) != linear->columns.end() && label == smooth->by &&
             s.lowered.coordinates[u].equation == smooth->equation;
    };
    const std::vector<std::size_t> value_readers = readers(value);
    if (direct(value) || value_readers.empty() || !std::ranges::all_of(value_readers, is_sum)) continue;
    std::set<int> beside, coords;
    bool ok = true;
    for (const std::size_t r : value_readers) {
      std::set<int> reader_coords, reader_predictors;
      for (const int p : inputs_of(spec.nodes[r])) {
        if (p < 0 || p >= R) continue;
        for (const engine::design_entries& d : spec.design) {
          if (d.predictor != p) continue;
          for (const int c : d.coefficient)
            if (wanted(c)) reader_coords.insert(c), reader_predictors.insert(p);
        }
      }
      if (reader_coords.size() != 1) {
        ok = false;
        break;
      }
      coords.insert(*reader_coords.begin());
      beside.insert(reader_predictors.begin(), reader_predictors.end());
    }
    if (!ok) continue;
    for (const int p : beside) {
      if (direct(p)) {
        ok = false;
        break;
      }
      for (const std::size_t r : readers(p)) {
        const std::vector<int> in = inputs_of(spec.nodes[r]);
        if (!is_sum(r) || std::ranges::find(in, value) == in.end()) {
          ok = false;
          break;
        }
      }
      if (!ok) break;
    }
    if (!ok) continue;
    for (const engine::design_entries& d : spec.design) {
      if (beside.contains(d.predictor)) continue;
      if (std::ranges::any_of(d.coefficient, [&](int c) { return coords.contains(c); })) {
        ok = false;
        break;
      }
    }
    if (ok) out.push_back({smooth, argument, {coords.begin(), coords.end()}});
  }
  return out;
}

// A value of the model in every row at x.
numbers values_in_rows(const fit_setup& s, int value, const numbers& x) {
  engine::row_model_spec spec = s.lowered.spec;
  spec.param_value.front() = value;  // the engine reports the parameters of the law of every row
  const compiled_form_choice found = find_compiled_form(s.lowered.law, s.form_request);
  const int parameters = found.form.write_instance(s.lowered.law, spec.response_dimension, spec);
  engine::row_model m = engine::build_row_model(spec, parameters);
  engine::attach_law(m, *found.form.operations);
  const engine::unit_law_values v = engine::row_model_unit_law_values<engine::law_table>(m, x);
  numbers out(static_cast<std::size_t>(v.n_units));
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = v.parameters[i * static_cast<std::size_t>(v.n_params)];
  return out;
}

numbers means_at(const fit_setup& s, const curve_of_value& c, const numbers& x) {
  const numbers values = values_in_rows(s, c.argument, x);
  if (values.empty() || !std::ranges::all_of(values, [](double v) { return std::isfinite(v); })) return {};
  return mean_of_functions(*c.smooth, {values});
}

// the rows of the design that have the coefficients of a smooth; the end: those of a smooth of a value
auto rows_of(const lowered_model& low, const lowered_smooth& s) {
  return std::ranges::find_if(low.spec.design, [&](const engine::design_entries& d) {
    return std::ranges::any_of(d.coefficient, [&](int c) { return c >= s.first && c < s.first + s.columns * s.curves; });
  });
}

// The rows of a smooth over all the places of a shared curve, with the numbers of its coefficients; none: a smooth of a value.
std::optional<engine::design_entries> all_rows_of(const lowered_model& low, const lowered_smooth& s, const data_table& data,
                                                  const std::vector<std::int64_t>& used) {
  if (s.also_at.empty()) {
    const auto block = rows_of(low, s);
    return block == low.spec.design.end() ? std::nullopt : std::optional(*block);
  }
  std::vector<std::string> names{s.margins.front().column};
  for (const lowered_smooth_place& p : s.also_at) names.push_back(p.column);
  std::vector<numbers> x(1);
  numbers all(static_cast<std::size_t>(data.rows()));
  for (const std::string& name : names) {
    data.read_column(name, all);
    for (const std::int64_t i : used) x.front().push_back(all[static_cast<std::size_t>(i)]);
  }
  engine::design_entries rows = detail_lowering::smooth_rows_at(s, x);
  for (int& c : rows.coefficient)
    if (c >= 0) c += s.first;
  return rows;
}

// As fitted_criterion::free_part_constant. A smooth with a coefficient held may have its free part held, and adds nothing.
double constant_of_free_parts(const fit_setup& s, const data_table& data, const std::vector<std::int64_t>& used) {
  double sum = 0.0;
  for (const lowered_smooth& m : s.lowered.smooths) {
    const auto block = m.free_columns >= 0 ? std::nullopt : all_rows_of(s.lowered, m, data, used);
    const auto first = s.roles.begin() + m.first;
    if (!block ||
        !std::all_of(first, first + m.columns * m.curves, [](const auto& role) { return role.has_value(); }))
      continue;
    engine::design_entries rows = *block;
    for (int& c : rows.coefficient) c = c >= m.first && c < m.first + m.columns * m.curves ? c - m.first : -1;  // no other term's
    numbers lost;  // what the smooth gave up for another term
    if (m.dropped_column >= 0 || !m.transform.empty()) {
      lost.assign(rows.value.size() / static_cast<std::size_t>(rows.width), 1.0);
      if (!m.by.empty() && m.levels.empty()) {
        numbers all(static_cast<std::size_t>(data.rows()));
        data.read_column(m.by, all);
        for (std::size_t i = 0; i < used.size(); ++i) lost[i] = all[static_cast<std::size_t>(used[i])];
      }
    }
    sum += detail_lowering::free_part_constant(m, rows, lost);
  }
  return sum;
}

// as fitted_model_data::smooth_products
numbers products_of_columns(const lowered_model& low, const lowered_smooth& s, const data_table& data,
                            const std::vector<std::int64_t>& used) {
  const auto k = static_cast<std::size_t>(s.columns), curves = static_cast<std::size_t>(s.curves);
  const auto place = [&](int coefficient) { return static_cast<std::size_t>(coefficient - s.first); };
  const auto block = all_rows_of(low, s, data, used);
  if (!block) return {};
  const auto width = static_cast<std::size_t>(block->width);
  numbers out(curves * k * k, 0.0), sum(curves * k, 0.0), rows(curves, 0.0);
  for (std::size_t first = 0; first < block->value.size(); first += width) {
    bool counted = false;
    for (std::size_t a = first; a < first + width; ++a) {
      if (block->coefficient[a] < 0) continue;
      const std::size_t i = place(block->coefficient[a]);
      if (!counted) rows[i / k] += 1.0, counted = true;
      sum[i] += block->value[a];
      for (std::size_t b = first; b < first + width; ++b)
        if (block->coefficient[b] >= 0) out[i * k + place(block->coefficient[b]) % k] += block->value[a] * block->value[b];
    }
  }
  if (!s.by.empty() && s.levels.empty()) return out;  // a curve that multiplies a number has no constant to leave
  for (std::size_t i = 0; i < sum.size(); ++i)
    for (std::size_t j = 0; j < k; ++j)
      if (rows[i / k] > 0.0) out[i * k + j] -= sum[i] * sum[i / k * k + j] / rows[i / k];
  return out;
}

// ---------------------------------------------------------------- starting values

// the starts found in the data; zeros when there are none and the user gives some
std::vector<numbers> starts_of_law(const fit_setup& s, const row_model_builder& build, bool user_gives) {
  const auto refuse_or_zeros = [&](const model_error* own, const std::string& why) {
    if (user_gives) return std::vector<numbers>{numbers(s.lowered.coordinates.size(), 0.0)};
    if (own) throw *own;
    throw model_error(code::missing_statement, {},
                      "the law " + quoted(s.lowered.law.name) + " finds no starting values for this model (" + why + ")",
                      "Give a start for the constant of each parameter, in the option `starts`");
  };
  try {
    return lowered_start_values(s.lowered, s.penalties, build);
  } catch (const model_error& e) {
    if (e.code() != code::missing_statement) throw;
    return refuse_or_zeros(&e, {});
  } catch (const std::invalid_argument& e) {
    return refuse_or_zeros(nullptr, e.what());
  }
}

}  // namespace

numbers information_diagonal(const engine::row_model& m, bool expected, const numbers& x) {
  host_vector at("laplace::model::fit_start", x.size());
  auto host = Kokkos::create_mirror_view(at);
  std::ranges::copy(x, host.data());
  Kokkos::deep_copy(at, host);
  engine::row_assembly a;
  engine::assemble_row_model<engine::law_table>(
      m, at, expected ? engine::row_quantity::expected_information : engine::row_quantity::observed_information, a);
  numbers d(x.size(), 0.0);
  for (std::size_t q = 0; q < a.information.size(); ++q)
    if (m.information_row[q] >= 0 && m.information_row[q] == m.information_column[q])
      d[static_cast<std::size_t>(m.information_row[q])] += a.information[q];
  return d;
}

namespace {

// The same with break-points, which the rows of the design do not have: each change is seen as if its break-point were at
// the middle of the range of z, and each position as if a subject said of it what a law with an eighth of that range would.
numbers break_point_information(const fit_setup& s, const row_model_builder& build, bool expected, std::size_t rows) {
  lowered_model copy = s.lowered;
  engine::row_model_spec& spec = copy.spec;
  for (const lowered_break_point& b : copy.break_points) {
    if (b.z.empty()) continue;
    const auto [lo, hi] = std::ranges::minmax_element(b.z);
    const double mid = 0.5 * (*lo + *hi);
    const int block = static_cast<int>(b.group_effect.size()) / b.count;
    for (int e = 0; e < static_cast<int>(b.group_effect.size()); ++e) {
      const int column = b.group_effect[static_cast<std::size_t>(e)];
      if (column < 0 || (e + 1) % block == 0) continue;
      const int place = e % block;
      const bool jump = b.kind == break_point_change::jump || (b.kind == break_point_change::slope_and_jump && place == 1);
      numbers v(b.z.size());
      for (std::size_t i = 0; i < b.z.size(); ++i) v[i] = jump ? (b.z[i] > mid ? 1.0 : 0.0) : std::max(b.z[i] - mid, 0.0);
      spec.design.push_back(engine::design_group_effect(spec, b.predictor, std::move(v), column));
    }
  }
  numbers info = information_diagonal(build(copy), expected, s.starts.front());
  for (const lowered_break_point& b : copy.break_points) {
    if (b.z.empty()) continue;
    const auto [lo, hi] = std::ranges::minmax_element(b.z);
    const double range = *hi - *lo;
    if (range == 0.0) continue;
    const int block = static_cast<int>(b.group_effect.size()) / b.count;
    const double value = 64.0 * static_cast<double>(rows) / (range * range) / static_cast<double>(spec.n_groups);
    for (int e = 0; e < static_cast<int>(b.group_effect.size()); ++e) {
      const int column = b.group_effect[static_cast<std::size_t>(e)];
      if (column < 0 || (e + 1) % block != 0) continue;
      for (int g = 0; g < spec.n_groups; ++g)
        info[static_cast<std::size_t>(spec.n_global + g * spec.group_width + column)] = value;
    }
  }
  return info;
}

// The free starts of the hyperparameters of a block, from the information of its coefficients: a standard deviation is
// that at which the law says as much as one row does, a weight is the ratio of the traces. `narrow` divides the first by
// it and multiplies the second by its square.
numbers block_starts(const penalized_block& b, const numbers& information, double rows, double narrow, bool& fell_back) {
  const auto positive = [&](double v) {
    if (v > 0.0 && std::isfinite(v)) return v;
    fell_back = true;
    return 1.0;
  };
  numbers sd(b.table.coordinates.size(), 0.0);
  double total = 0.0;
  for (const std::vector<int>& r : b.replicates)
    for (std::size_t j = 0; j < r.size(); ++j) {
      sd[j] += information[static_cast<std::size_t>(r[j])];
      total += information[static_cast<std::size_t>(r[j])];
    }
  for (double& v : sd) v = positive(std::sqrt(rows / v)) / narrow;
  numbers ratios;
  for (const block_matrix& m : b.matrices) {
    double trace = 0.0;
    for (int i = 0; i < m.size; ++i) trace += m.entries[static_cast<std::size_t>(i) * static_cast<std::size_t>(m.size + 1)];
    ratios.push_back(positive(total / static_cast<double>(b.replicates.size()) / trace) * narrow * narrow);
  }
  return block_start_values(b.table, sd, ratios);
}

// Coefficients whose law is not centred at zero start where the law puts them.
void start_effects(const std::vector<engine::penalty_term>& terms, const numbers& engine_values,
                   const std::set<int>& keep, numbers& x) {
  for (const engine::penalty_term& t : terms) {
    const auto e = t.penalty->clone();
    numbers theta = t.theta_value;
    for (std::size_t j = 0; j < theta.size(); ++j)
      if (t.theta_source[j] >= 0) theta[j] = engine_values[static_cast<std::size_t>(t.theta_source[j])];
    e->set_theta(theta.data());
    numbers start(static_cast<std::size_t>(e->dim()));
    if (!e->start_value(start.data())) continue;
    for (const std::vector<int>& r : t.replicates)
      for (std::size_t j = 0; j < r.size(); ++j)
        if (!keep.contains(r[j])) x[static_cast<std::size_t>(r[j])] = start[j];
  }
}

// Whether two values of the engine are one function of the rows at `x`: they read the same nodes, links, offsets and data,
// and coefficients that are the same or equal there. A coefficient at zero counts as absent.
struct value_comparison {
  const engine::row_model_spec& spec;
  const numbers& x;

  bool same(int v, int w) const {
    if (v == w) return true;
    const int R = spec.n_predictors;
    if (v < 0 || w < 0 || (v < R) != (w < R)) return false;
    return v < R ? same_predictor(v, w) : same_node(spec.nodes[static_cast<std::size_t>(v - R)], spec.nodes[static_cast<std::size_t>(w - R)]);
  }

 private:
  double at(int j) const { return j < 0 ? 0.0 : x[static_cast<std::size_t>(j)]; }
  bool same_coefficient(int i, int j) const { return i == j || at(i) == at(j); }
  bool same_column(int i, int j) const {
    return i == j || (i >= 0 && j >= 0 && spec.data_column[static_cast<std::size_t>(i)] == spec.data_column[static_cast<std::size_t>(j)]);
  }

  bool same_entries(const engine::design_entries& a, const engine::design_entries& b) const {
    if (a.width != b.width) return false;
    for (std::size_t i = 0; i < a.value.size(); ++i)
      if (!same_coefficient(a.coefficient[i], b.coefficient[i]) || (at(a.coefficient[i]) != 0.0 && a.value[i] != b.value[i])) return false;
    return true;
  }
  std::vector<const engine::design_entries*> entries_of(int predictor) const {
    std::vector<const engine::design_entries*> out;
    for (const engine::design_entries& d : spec.design)
      if (d.predictor == predictor && std::ranges::any_of(d.coefficient, [&](int j) { return at(j) != 0.0; })) out.push_back(&d);
    return out;
  }
  bool same_predictor(int v, int w) const {
    const auto offset = [&](int r) { return static_cast<std::size_t>(r) < spec.offset.size() ? spec.offset[static_cast<std::size_t>(r)] : numbers{}; };
    if (offset(v) != offset(w)) return false;
    const auto mine = entries_of(v);
    auto other = entries_of(w);
    if (mine.size() != other.size()) return false;
    for (const engine::design_entries* a : mine) {  // the terms can be written in another order
      const auto found = std::ranges::find_if(other, [&](const engine::design_entries* b) { return same_entries(*a, *b); });
      if (found == other.end()) return false;
      other.erase(found);
    }
    return true;
  }

  bool same_node(const engine::pointwise_node& a, const engine::pointwise_node& b) const {
    if (a.kind != b.kind || !same_column(a.data_column, b.data_column)) return false;
    const auto numbers_of = [](const bijector::scalar_bijector& g) {
      return std::tuple(g.map, g.inverted, g.location, g.scale, g.exponent, g.sharpness, g.lower, g.upper);
    };
    if (numbers_of(a.link) != numbers_of(b.link)) return false;
    if (a.kind != engine::pointwise_node_kind::formula) return same(a.input[0], b.input[0]);
    const engine::formula_node_spec& f = spec.formulas[static_cast<std::size_t>(a.formula)];
    const engine::formula_node_spec& g = spec.formulas[static_cast<std::size_t>(b.formula)];
    return f.text == g.text && std::ranges::equal(f.input, g.input, [&](int i, int j) { return same(i, j); }) &&
           std::ranges::equal(f.data_column, g.data_column, [&](int i, int j) { return same_column(i, j); });
  }
};

// the weights, the moves and the first state are not parameters of a component
bool is_of_component(const lowered_parameter& p) {
  return p.name != "component_weight" && p.name != "transition" && p.name != "initial_state";
}

// Whether each parameter is the same function of the rows in components a and b at `x`.
bool same_equations(const lowered_model& low, const numbers& x, int a, int b) {
  const value_comparison values{low.spec, x};
  for (std::size_t i = 0; i < low.parameters.size(); ++i) {
    const lowered_parameter& p = low.parameters[i];
    if (p.component != a || !is_of_component(p)) continue;
    const auto q = std::ranges::find_if(low.parameters, [&](const lowered_parameter& o) { return o.component == b && o.name == p.name; });
    const auto j = static_cast<std::size_t>(q - low.parameters.begin());
    if (q == low.parameters.end() || p.held != q->held || p.free_scale != q->free_scale || (p.free_scale && p.link != q->link) ||
        !values.same(low.spec.param_value[i], low.spec.param_value[j]))
      return false;
  }
  return true;
}

// Where two components have the same parameters the derivatives do not tell them apart, and the search keeps them equal.
std::optional<std::pair<int, int>> equal_components(const lowered_model& low, const numbers& x) {
  std::map<int, std::map<coordinate_key, double>> own;  // of each component, its own coefficients that are not zero
  for (const lowered_parameter& p : low.parameters)
    if (is_of_component(p)) own[p.component];
  for (std::size_t j = 0; j < x.size(); ++j) {
    const lowered_coordinate& c = low.coordinates[j];
    if (x[j] == 0.0 || c.equation.starts_with("component_weight") || c.equation.starts_with("initial_state")) continue;
    for (auto& [k, mine] : own) {  // `mu[2]`, or `mu[2].Asym` for a formula in it
      const std::string number = "[" + std::to_string(k) + "]";
      const std::size_t at = c.equation.find(number);
      if (at != std::string::npos) mine[{std::string(c.equation).erase(at, number.size()), c.term, c.label}] = x[j];
    }
  }
  for (auto a = own.begin(); a != own.end(); ++a)
    for (auto b = std::next(a); b != own.end(); ++b)
      if (a->second == b->second && same_equations(low, x, a->first, b->first)) return std::pair{a->first, b->first};
  return std::nullopt;
}

void refuse_equal_components(const lowered_model& low, const numbers& x) {
  if (const auto pair = equal_components(low, x))
    throw model_error(code::missing_statement, {},
                      "the components " + std::to_string(pair->first) + " and " + std::to_string(pair->second) +
                          " start with the same parameters, and the search cannot tell them apart",
                      "Give them different starts, in the option `starts`");
}

// The numbers that the user gives by the names that the tables of a fit print.
struct named_numbers {
  std::map<int, double> coefficient;     // by coordinate
  std::map<int, double> hyperparameter;  // by estimated hyperparameter, on its free scale
};

// `what` a number is, in the messages: a start or a value.
named_numbers read_named_numbers(const fit_setup& s, const std::vector<start_value>& numbers_given, const std::string& what) {
  const lowered_model& low = s.lowered;
  std::map<coordinate_key, int> coefficient;
  for (std::size_t c = 0; c < low.coordinates.size(); ++c)
    coefficient[{low.coordinates[c].equation, low.coordinates[c].term, low.coordinates[c].label}] = static_cast<int>(c);
  struct hyper_entry {
    int coordinate = -1;
    const block_hyperparameter* parameter = nullptr;
  };
  std::map<coordinate_key, hyper_entry> hyper;
  for (const penalized_block& block : s.penalties.blocks)
    for (std::size_t k = 0; k < block.table.hyperparameters.size(); ++k) {
      const hyperparameter_source& src = block.sources[k];
      if (src.equation.empty()) {
        hyper[{block.equation, block.term, hyperparameter_label(block, k)}] = {src.coordinate, &block.table.hyperparameters[k]};
      } else {
        for (const equation_column& col : src.equation)
          if (!col.label.empty())
            hyper[{block.equation, block.term, equation_label(block, k, col)}] = {col.coordinate, nullptr};
      }
    }
  named_numbers out;
  for (const start_value& v : numbers_given) {
    const coordinate_key key{v.parameter, v.term, v.label};
    const model_error_place place{.parameter = v.parameter, .term = v.term};
    const std::string where = what + " of " + owner_text(v.parameter, v.term) + ", " + quoted(v.label);
    const auto c = coefficient.find(key);
    const auto h = hyper.find(key);
    if (c != coefficient.end() && h != hyper.end())
      throw model_error(code::contradictory_statement, place,
                        where + ": the term has a coefficient and a hyperparameter of this name", "Rename the column");
    if (c != coefficient.end()) {
      if (!s.roles[static_cast<std::size_t>(c->second)])
        throw model_error(code::contradictory_statement, place, where + ": it is held at a value, and takes no " + what);
      const bool positive = s.log_of_effect[static_cast<std::size_t>(c->second)] != 0;
      if (positive && !(v.value > 0.0 && std::isfinite(v.value)))
        throw model_error(code::invalid_number, place, where + ": " + detail_names::number_text(v.value) + " is not a positive number");
      out.coefficient[c->second] = positive ? std::log(v.value)
                                   : low.coordinates[static_cast<std::size_t>(c->second)].negated ? -v.value : v.value;
    } else if (h != hyper.end()) {
      const hyper_entry& entry = h->second;
      if (entry.coordinate < 0)
        throw model_error(code::contradictory_statement, place, where + ": it is held at a value, and takes no " + what);
      if (!entry.parameter) {
        if (!std::isfinite(v.value))
          throw model_error(code::invalid_number, place, where + ": " + detail_names::number_text(v.value) + " is not a finite number");
        out.hyperparameter[entry.coordinate] = v.value;
      } else {
        const double free = hyperparameter_free_value(*entry.parameter, v.value);
        if (!std::isfinite(free))
          throw model_error(code::invalid_number, place, where + ": " + detail_names::number_text(v.value) + " is outside its domain");
        out.hyperparameter[entry.coordinate] = free;
      }
    } else {
      std::vector<std::string> names;
      for (const auto& [other, at] : coefficient)
        if (std::get<0>(other) == v.parameter && std::get<1>(other) == v.term) names.push_back(std::get<2>(other));
      for (const auto& [other, at] : hyper)
        if (std::get<0>(other) == v.parameter && std::get<1>(other) == v.term) names.push_back(std::get<2>(other));
      throw model_error(code::unknown_name, place,
                        where + ": the term has no coefficient or hyperparameter of this name; it has " + listed_names(names, v.label));
    }
  }
  return out;
}

// Writes them in `x`, after the numbers that are held.
void place_named_numbers(const fit_setup& s, const std::map<int, double>& given, numbers& x) {
  for (const std::vector<held_coordinate>* list : {&s.lowered.held, &s.penalties.held})
    for (const held_coordinate& h : *list) x[static_cast<std::size_t>(h.coordinate)] = h.value;
  for (const auto& [c, value] : given) x[static_cast<std::size_t>(c)] = value;
  for (const centred_intercept& m : s.centred)  // the constant is given as it is shown
    if (given.contains(m.coordinate))
      for (const auto& [c, mean] : m.means) x[static_cast<std::size_t>(m.coordinate)] -= mean * x[static_cast<std::size_t>(c)];
  // the argument of a curve reads only curves before it, whose constants are right by then
  for (const curve_of_value& curve : curves_of_values(s)) {
    if (std::ranges::none_of(curve.coordinates, [&](int c) { return given.contains(c); })) continue;
    bool nonzero = false;
    for (int j = 0; j < curve.smooth->columns; ++j)
      if (x[static_cast<std::size_t>(curve.smooth->first + j)] != 0.0) nonzero = true;
    if (!nonzero) continue;
    const numbers mean = means_at(s, curve, x);
    if (mean.empty()) continue;
    double shift = 0.0;
    for (int j = 0; j < curve.smooth->columns; ++j)
      shift += mean[static_cast<std::size_t>(j)] * x[static_cast<std::size_t>(curve.smooth->first + j)];
    for (const int c : curve.coordinates)
      if (given.contains(c)) x[static_cast<std::size_t>(c)] -= shift;
  }
}

// The coefficients of an equation that start from one value of the hyperparameter for all the levels: least squares.
void start_equation(const hyperparameter_source& source, double free, std::vector<char>& known, numbers& start) {
  if (source.equation.empty() || source.equation.front().weights.empty()) return;
  const std::size_t n = source.equation.front().weights.size();
  numbers target(n, free);
  std::vector<std::size_t> unknown_coords;
  std::vector<numbers> columns;
  for (const equation_column& col : source.equation) {
    if (col.coordinate < 0) {
      for (std::size_t g = 0; g < n; ++g) target[g] -= col.value * col.weights[g];
      continue;
    }
    const auto a = static_cast<std::size_t>(col.coordinate);
    if (known[a]) {
      for (std::size_t g = 0; g < n; ++g) target[g] -= start[a] * col.weights[g];
      continue;
    }
    const auto found = std::ranges::find(unknown_coords, a);
    if (found == unknown_coords.end()) {
      unknown_coords.push_back(a);
      columns.push_back(col.weights);
    } else {
      numbers& sum = columns[static_cast<std::size_t>(found - unknown_coords.begin())];
      for (std::size_t g = 0; g < n; ++g) sum[g] += col.weights[g];
    }
  }
  for (const std::size_t a : unknown_coords) {
    start[a] = 0.0;
    known[a] = 1;
  }
  std::vector<std::size_t> active;
  numbers scales;
  std::vector<numbers> Z;
  for (std::size_t c = 0; c < unknown_coords.size(); ++c) {
    double sq = 0.0;
    for (const double w : columns[c]) sq += w * w;
    const double s_c = std::sqrt(sq);
    if (!(s_c > 0.0)) continue;
    active.push_back(unknown_coords[c]);
    scales.push_back(s_c);
    numbers z(n);
    for (std::size_t g = 0; g < n; ++g) z[g] = columns[c][g] / s_c;
    Z.push_back(std::move(z));
  }
  const std::size_t m = active.size();
  if (m == 0) return;

  using matrix = Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace>;
  matrix N("laplace::model::start_equation_n", m, m), L("laplace::model::start_equation_l", m, m);
  matrix rhs("laplace::model::start_equation_rhs", m, 1);
  for (std::size_t i = 0; i < m; ++i) {
    double r = 0.0;
    for (std::size_t g = 0; g < n; ++g) r += Z[i][g] * target[g];
    rhs(i, 0) = r;
    for (std::size_t j = 0; j <= i; ++j) {
      double dot = 0.0;
      for (std::size_t g = 0; g < n; ++g) dot += Z[i][g] * Z[j][g];
      N(i, j) = N(j, i) = dot + (i == j ? 1e-12 : 0.0);
    }
  }
  if (!dense::cholesky_decomposition(N, L).success || !dense::cholesky_solve(L, rhs).success) return;
  const double sqrt_n = std::sqrt(static_cast<double>(n));
  for (std::size_t i = 0; i < m; ++i) {
    double value = rhs(i, 0) / scales[i];
    if (std::abs(value) < 1e-10 * (1.0 + std::abs(free)) / (scales[i] / sqrt_n)) value = 0.0;
    start[active[i]] = value;
  }
}

// The common value of these effects at which the log-likelihood is largest, with the other coefficients at x: by the secant,
// and only a start. Zero when the search leaves the finite numbers.
double common_value(const fit_setup& s, const std::vector<int>& effects, const numbers& information, numbers x) {
  const auto slope = [&](double value) {
    for (const int c : effects) x[static_cast<std::size_t>(c)] = value;
    const numbers g = log_likelihood_gradient(s.model, x);
    double sum = 0.0;
    for (const int c : effects) sum += g[static_cast<std::size_t>(c)];
    return sum;
  };
  double curvature = 0.0;
  for (const int c : effects) curvature += information[static_cast<std::size_t>(c)];
  double at = 0.0, here = slope(at);
  for (int k = 0; k < 30 && curvature > 0.0; ++k) {
    const double step = here / curvature, next = slope(at + step);
    if (!std::isfinite(step) || !std::isfinite(next)) return 0.0;
    at += step;
    if (std::abs(step) <= 1e-6 * (1.0 + std::abs(at))) return at;
    // the log-likelihood in one direction can be flat or convex far from its maximum: the curvature then stays as it was
    if (const double secant = (here - next) / step; secant > 0.0) curvature = secant;
    here = next;
  }
  return std::abs(here) < std::abs(slope(0.0)) ? at : 0.0;
}

// The coefficient, not held, that multiplies in the linear terms the same column as this positive effect, and enters no other
// predictor; -1: none.
int coefficient_beside(const fit_setup& s, int effect) {
  const engine::row_model_spec& spec = s.lowered.spec;
  int predictor = -1;
  for (const engine::design_entries& d : spec.design)
    if (std::ranges::find(d.coefficient, effect) != d.coefficient.end()) predictor = d.predictor;
  for (const engine::formula_node_spec& f : spec.formulas) {
    const auto at = std::ranges::find(f.input, predictor);
    if (at == f.input.begin() || at == f.input.end()) continue;
    const auto x = std::ranges::find(f.data_names, "x" + std::to_string(at - f.input.begin()));
    const numbers* column = x == f.data_names.end()
                                ? nullptr
                                : &spec.data_column[static_cast<std::size_t>(f.data_column[static_cast<std::size_t>(x - f.data_names.begin())])];
    for (const engine::design_entries& d : spec.design) {
      if (d.predictor != f.input.front() || d.width != 1 || d.coefficient.empty()) continue;
      const int c = d.coefficient.front();
      if (c < 0 || c >= spec.n_global || !s.roles[static_cast<std::size_t>(c)]) continue;
      bool same = true;
      for (std::size_t i = 0; i < d.value.size() && same; ++i) same = d.coefficient[i] == c && d.value[i] == (column ? (*column)[i] : 1.0);
      if (!same) continue;
      const bool elsewhere = std::ranges::any_of(spec.design, [&](const engine::design_entries& other) {
        return &other != &d && std::ranges::find(other.coefficient, c) != other.coefficient.end();
      });
      if (!elsewhere) return c;
    }
  }
  return -1;
}

// The starts of the law of the positive effects of a block, in `free`: with d the standard deviation that a Gaussian effect would
// start from, the law with squared coefficient of variation 1/2 and that deviation, or with the mean that is held or `given`.
void start_positive_effects(const fit_setup& s, const penalized_block& block, const numbers& information, double rows, double narrow,
                            const std::map<int, double>& given, numbers& free) {
  const std::vector<int>& first = block.replicates.front();
  for (std::size_t j = 0; j < first.size(); ++j) {
    if (!s.log_of_effect[static_cast<std::size_t>(first[j])]) continue;
    const std::size_t law = block.table.laws.size() == 1 ? 0 : j;
    std::size_t at = 0;
    while (block.table.hyperparameters[at].law != static_cast<int>(law) || !block.table.hyperparameters[at].location) ++at;
    const bool has_scale = at + 1 < free.size() && block.table.hyperparameters[at + 1].law == static_cast<int>(law);
    if (law == j || j == 0) {
      double sum = 0.0;
      for (const std::vector<int>& r : block.replicates)
        for (std::size_t k = 0; k < r.size(); ++k)
          if (block.table.laws.size() == 1 || k == law) sum += information[static_cast<std::size_t>(r[k])];
      double d = std::sqrt(rows / sum) / narrow;
      if (!(d > 0.0) || !std::isfinite(d)) d = 1.0;
      const block_hyperparameter& mean = block.table.hyperparameters[at];
      const bool lognormal = block.table.laws[law].law == "gaussian2";  // its mu is the mean of the logarithm
      double ratio = has_scale ? 0.5 : 1.0;
      const auto said = given.find(block.sources[at].coordinate);
      if (block.sources[at].value || said != given.end()) {
        const double natural = block.sources[at].value ? *block.sources[at].value : hyperparameter_natural_value(mean, said->second);
        const double held = std::exp(hyperparameter_engine_value(mean, natural));
        free[at] = hyperparameter_free_value(mean, natural);
        ratio = std::clamp((d / held) * (d / held), 0.01, 1.0);
      } else {
        free[at] = std::log(d / std::sqrt(ratio)) - (lognormal ? 0.5 * std::log1p(ratio) : 0.0);
      }
      if (has_scale && !block.sources[at + 1].value) {
        const double shape = std::pow(ratio, -0.543);  // of a Weibull law with this ratio of variance to squared mean, nearly
        free[at + 1] = hyperparameter_free_value(block.table.hyperparameters[at + 1],
                                                 lognormal ? std::log1p(ratio) : block.table.laws[law].law == "log_weibull" ? shape : ratio);
      }
    }
  }
}

void find_starts(fit_setup& s, const model_description& model, const data_table& data, const model_plan& plan,
                 const fit_options& options, const row_model_builder& build) {
  const lowered_model& low = s.lowered;
  if (low.law.components && low.nonlinear_terms.empty()) {
    try {
      fit_options planned = options;
      planned.restarts = plan.options.restarts;
      s.starts = component_start_values(data, low, find_compiled_form(low.law, s.form_request).form, planned);
    } catch (const model_error& e) {
      if (e.code() != code::missing_statement || options.starts.empty()) throw;
      s.starts = {numbers(low.coordinates.size(), 0.0)};
    }
  } else {
    s.starts = starts_of_law(s, build, !options.starts.empty());
  }

  const named_numbers user = read_named_numbers(s, options.starts, "start");
  const std::map<int, double>&given = user.coefficient, &given_hyper = user.hyperparameter;
  std::set<int> keep;
  for (const auto& [c, value] : given) keep.insert(c);
  for (const std::vector<held_coordinate>* list : {&low.held, &std::as_const(s.penalties).held})
    for (const held_coordinate& h : *list) keep.insert(h.coordinate);
  for (numbers& x : s.starts) place_named_numbers(s, given, x);
  if (!has_common_break_points(low)) {
    for (const lowered_break_point& b : low.break_points) {
      if (b.z.empty()) continue;
      const auto [lo, hi] = std::ranges::minmax_element(b.z);
      const double mid = 0.5 * (*lo + *hi);
      const int block = static_cast<int>(b.group_effect.size()) / b.count;
      for (const lowered_break_point_constant& k : b.constants) {
        if (!k.value.empty() || (k.effect + 1) % block != 0 || keep.contains(k.coordinate)) continue;
        for (numbers& x : s.starts) x[static_cast<std::size_t>(k.coordinate)] = mid;
      }
    }
  }

  if (low.law.components) {
    refuse_equal_components(low, s.starts.front());
    if (s.starts.size() > 1)
      s.starts.erase(std::remove_if(s.starts.begin() + 1, s.starts.end(),
                                    [&](const numbers& x) { return equal_components(low, x).has_value(); }),
                     s.starts.end());
  }

  if (detail_ordinal::is_ordinal(low.law))
    detail_ordinal::check_threshold_start(
        low.law, low.response_coordinates, plan.rows,
        engine::row_model_unit_law_values<engine::law_table>(s.model, s.starts.front()).parameters);

  if (s.penalties.blocks.empty()) return;
  const bool expected = plan.law.expected_information && !low.law.components && plan.step == recursion_step_choice::none;
  const numbers information = low.break_points.empty() || has_common_break_points(low)
                                  ? information_diagonal(s.model, expected, s.starts.front())
                                  : break_point_information(s, build, expected, plan.rows.size());
  const auto rows = static_cast<double>(plan.rows.size());
  bool fell_back = false;
  const std::size_t size = s.penalties.coordinates.size();
  s.hyper_start.assign(size, 0.0), s.second_hyper_start.assign(size, 0.0);
  std::vector<char> known_first(size, 0), known_second(size, 0);
  for (const auto& [a, value] : given_hyper) {
    const auto idx = static_cast<std::size_t>(a);
    s.hyper_start[idx] = s.second_hyper_start[idx] = value;
    known_first[idx] = known_second[idx] = 1;
  }
  numbers engine_values(size, 0.0);
  for (std::size_t b = 0; b < s.penalties.blocks.size(); ++b) {
    const penalized_block& block = s.penalties.blocks[b];
    const auto first_reader = [&](const hyperparameter_source& h) {
      return h.coordinate >= 0 && s.penalties.coordinates[static_cast<std::size_t>(h.coordinate)].block == static_cast<int>(b);
    };
    const auto has_equation = [](const hyperparameter_source& h) { return !h.equation.empty(); };
    if (std::ranges::none_of(block.sources, first_reader) && std::ranges::none_of(block.sources, has_equation)) continue;
    numbers first = block_starts(block, information, rows, 1.0, fell_back);
    numbers second = block_starts(block, information, rows, 4.0, fell_back);
    for (std::size_t k = 0; k < block.sources.size(); ++k) {
      const block_hyperparameter& h = block.table.hyperparameters[k];
      if (!h.location || block.sources[k].value) continue;
      if (s.log_of_effect[static_cast<std::size_t>(block.replicates.front()[static_cast<std::size_t>(h.law)])]) continue;
      std::vector<int> effects;
      for (const std::vector<int>& r : block.replicates)
        for (std::size_t j = 0; j < r.size(); ++j)
          if (block.table.laws.size() == 1 || static_cast<std::size_t>(h.law) == j) effects.push_back(r[j]);
      first[k] = second[k] = common_value(s, effects, information, s.starts.front());
    }
    start_positive_effects(s, block, information, rows, 1.0, given_hyper, first);
    start_positive_effects(s, block, information, rows, 4.0, given_hyper, second);
    for (std::size_t k = 0; k < block.sources.size(); ++k)
      if (first_reader(block.sources[k])) {
        const auto a = static_cast<std::size_t>(block.sources[k].coordinate);
        const auto said = given_hyper.find(static_cast<int>(a));
        s.hyper_start[a] = said == given_hyper.end() ? first[k] : said->second;
        s.second_hyper_start[a] = said == given_hyper.end() ? second[k] : said->second;
        const block_hyperparameter& h = block.table.hyperparameters[k];
        engine_values[a] = hyperparameter_engine_value(h, hyperparameter_natural_value(h, s.hyper_start[a]));
      }
    for (std::size_t k = 0; k < block.sources.size(); ++k)
      if (has_equation(block.sources[k])) {
        start_equation(block.sources[k], first[k], known_first, s.hyper_start);
        start_equation(block.sources[k], second[k], known_second, s.second_hyper_start);
      }
  }
  for (std::size_t a = 0; a < size; ++a)
    if (s.penalties.coordinates[a].coefficient) engine_values[a] = s.hyper_start[a];
  if (fell_back)
    s.events.push_back({certificate_event_kind::fallback, "start_without_information", 1,
                        "The response says nothing of some coefficients at the start, and a hyperparameter of their law "
                        "started from 1."});
  for (const auto& [a, value] : given_hyper) s.user_hyper_start.push_back(a);
  const std::vector<engine::penalty_term> terms = make_lowered_penalty_terms(s.penalties, 0);
  for (numbers& x : s.starts) {
    start_effects(terms, engine_values, keep, x);
    for (const penalized_block& b : s.penalties.blocks)  // the coefficient beside positive effects gives way to them
      for (const int effect : b.replicates.front())
        if (s.log_of_effect[static_cast<std::size_t>(effect)])
          if (const int c = coefficient_beside(s, effect); c >= 0 && !keep.contains(c))
            x[static_cast<std::size_t>(c)] -= std::exp(x[static_cast<std::size_t>(effect)]);
  }
}

// A curve of a value starts flat, and a flat curve says nothing of the coefficients inside its argument: their gradient and their
// information are zero and a search has nowhere to go. Where that is so, these coefficients are held, zero or the user's number
// first and then a few values each, one coefficient after the other; everything else is fitted at each of them, with the
// hyperparameters at their start, and the fit with the lowest penalized minus log-likelihood is the start. The numbers that the
// user gives stay. Coefficients of the argument that have a law stay where they are, and so do those
// of the levels of a factor, which can be many. `trace` may be empty; a stop request ends the comparison, and the start is the best one so far.
void start_arguments_of_curves(fit_setup& s, const model_plan& plan, const std::vector<start_value>& user,
                               const optimizers::optimizer_trace& trace) {
  const lowered_model& low = s.lowered;
  if (low.spec.smooths.empty() || !low.break_points.empty()) return;
  const std::size_t n = low.coordinates.size();
  std::vector<double> reach(n, 0.0);  // by coordinate: the interval of the curve over the largest size of the column; 0: in no argument
  std::vector<char> constant(n, 0);   // the column is the same number in every row: it moves the curve along its argument
  std::size_t k = 0;
  for (const engine::pointwise_node& node : low.spec.nodes) {
    if (node.kind != engine::pointwise_node_kind::smooth_of_value) continue;
    const lowered_smooth& smooth =
        *std::ranges::find(low.smooths, low.spec.smooths[k++].coefficient_first, &lowered_smooth::first);
    if (node.input[0] >= low.spec.n_predictors) continue;
    numbers size(n, 0.0);
    std::map<int, std::pair<std::size_t, std::set<double>>> column;  // the rows of a coefficient, and at most two of its values
    std::size_t rows = 0;
    for (const engine::design_entries& d : low.spec.design) {
      if (d.predictor != node.input[0]) continue;
      rows = d.coefficient.size() / static_cast<std::size_t>(d.width);
      for (std::size_t e = 0; e < d.coefficient.size(); ++e) {
        if (d.coefficient[e] < 0) continue;
        double& largest = size[static_cast<std::size_t>(d.coefficient[e])];
        largest = std::max(largest, std::abs(d.value[e]));
        auto& [count, values] = column[d.coefficient[e]];
        ++count;
        if (values.size() < 2) values.insert(d.value[e]);
      }
    }
    const double length = smooth.margins.front().upper - smooth.margins.front().lower;
    for (const auto& [c, seen] : column) {
      const auto j = static_cast<std::size_t>(c);
      if (reach[j] > 0.0 || size[j] == 0.0) continue;
      reach[j] = length / size[j];
      constant[j] = seen.first == rows && seen.second.size() == 1;
    }
  }
  if (std::ranges::none_of(reach, [](double r) { return r > 0.0; })) return;

  std::set<coordinate_key> levels;
  for (const lowered_factor& f : low.factors)
    for (const std::string& level : f.levels) levels.emplace(f.equation, f.term, f.column + "[" + level + "]");
  const auto is_level = [&](std::size_t j) {
    const lowered_coordinate& c = low.coordinates[j];
    return levels.contains({c.equation, c.term, c.label});
  };
  std::vector<char> with_law(n, 0);
  for (const penalized_block& b : s.penalties.blocks)
    for (const std::vector<int>& copy : b.replicates)
      for (const int c : copy) with_law[static_cast<std::size_t>(c)] = 1;
  std::set<int> held(s.fixed.begin(), s.fixed.end());
  const std::set<int> fixed = held;
  const named_numbers given = read_named_numbers(s, user, "start");
  for (const auto& [c, value] : given.coefficient) held.insert(c);

  const std::vector<engine::penalty_hyperparameter> hyper = lowered_outer_hyperparameters(s.penalties);
  numbers natural(hyper.size());
  for (std::size_t a = 0; a < hyper.size(); ++a) natural[a] = hyper[a].map.inverse(s.hyper_start[a]);
  const std::vector<engine::penalty_term> terms = make_lowered_penalty_terms(s.penalties, 0);
  const bool kinked = std::ranges::any_of(terms, [](const engine::penalty_term& t) {
    return t.penalty->kinks() != penalty::penalty_kink_geometry::none;
  });
  const bool expected = plan.law.expected_information && !low.law.components && plan.step == recursion_step_choice::none;

  bool stopped = false, thrown = false;  // `thrown`: by the user's function, which the errors of the engine must not hide
  optimizers::optimizer_trace watch;
  if (trace)
    watch = [&](const optimizers::optimizer_trace_point& p) {
      thrown = true;
      const optimizers::optimizer_request answer = trace(p);
      thrown = false;
      if (answer == optimizers::optimizer_request::stop) stopped = true;
      return answer;
    };
  for (numbers& x : s.starts) {
    if (stopped) return;
    const numbers information = information_diagonal(s.model, expected, x);
    std::vector<int> searched, all_held(held.begin(), held.end());
    bool silent = false;  // a coefficient without a law of which the rows say nothing
    for (std::size_t j = 0; j < n; ++j) {
      const int c = static_cast<int>(j);
      const double step = 0.125 * reach[j];
      if (!(step > 0.0) || fixed.contains(c)) continue;
      if (information[j] * step * step > 1e-6) continue;  // so much of the log-likelihood, in the rows together, for one step
      all_held.push_back(c);
      if (with_law[j]) continue;
      silent = true;
      if (!held.contains(c) && !constant[j] && !is_level(j)) searched.push_back(c);
    }
    if (!silent) continue;
    std::ranges::sort(all_held);
    all_held.erase(std::ranges::unique(all_held).begin(), all_held.end());

    const auto search = [&](auto& objective, auto newton) {
      newton.max_iterations = 50;
      newton.trace = watch;
      numbers best = x;
      double lowest = std::numeric_limits<double>::infinity();
      const auto try_from = [&](const numbers& from) {
        optimizers::optimizer_vector at("laplace::model::start_arguments_of_curves", n);
        std::ranges::copy(from, at.data());
        const engine::inner_fit_report r = engine::fit_inner(objective, optimizers::optimizer_point(at), newton);
        const double v = r.optimizer.value;
        if (!optimizers::optimizer_succeeded(r.optimizer.status) || !std::isfinite(v)) return;
        // a difference within rounding keeps the earlier one, whatever the number of threads
        if (std::isfinite(lowest) && !(v < lowest - 1e-9 * (1.0 + std::abs(lowest)))) return;
        lowest = v;
        best.assign(r.optimizer.point.data(), r.optimizer.point.data() + n);
      };
      try_from(x);
      for (const int c : searched) {
        const auto j = static_cast<std::size_t>(c);
        for (const double step : {0.125, -0.125, 0.25, -0.25}) {
          if (stopped) break;
          numbers from = best;
          from[j] = x[j] + step * reach[j];
          try_from(from);
        }
      }
      x = std::move(best);  // as it was, if no fit has ended well
    };
    try {
      if (kinked) {
        engine::law_composite_objective<optimizers::sparse_curvature_matrix> objective(
            s.model, terms, natural, engine::row_curvature::observed_else_expected, all_held);
        search(objective, optimizers::proximal_newton_optimizer<>{});
      } else {
        engine::law_objective<optimizers::sparse_curvature_matrix> objective(
            s.model, terms, natural, engine::row_curvature::observed_else_expected, all_held);
        search(objective, optimizers::newton_optimizer<>{});
      }
    } catch (const std::invalid_argument&) {
      if (thrown) throw;
      // the start stays as it was, and the search of the fit says what is wrong
    }
  }
}

}  // namespace

std::string owner_text(const std::string& equation, const std::string& term) {
  return equation.empty() ? quoted(term) : "equation of " + quoted(equation) + ", term " + quoted(term);
}

std::string coordinate_text(const lowered_coordinate& c) {
  return (c.equation.empty() ? "" : c.equation + ", ") + c.term + ", " + c.label;
}

std::string hyperparameter_label(const penalized_block& b, std::size_t k) {
  return (b.part.empty() ? "" : b.part + ", ") + b.table.hyperparameters[k].name;
}

std::string equation_label(const penalized_block& b, std::size_t k, const equation_column& c) {
  return hyperparameter_label(b, k) + ": " + c.label;
}

std::string outer_label(const lowered_penalties& p, std::size_t a) {
  const penalty_coordinate& h = p.coordinates[a];
  const penalized_block& block = p.blocks[static_cast<std::size_t>(h.block)];
  const auto k = static_cast<std::size_t>(h.hyperparameter);
  if (!h.coefficient) return hyperparameter_label(block, k);
  const auto& eq = block.sources[k].equation;
  const auto col = std::ranges::find(eq, static_cast<int>(a), &equation_column::coordinate);
  return equation_label(block, k, *col);
}

numbers units_of_hyperparameters(const lowered_penalties& p) {
  const std::size_t hypers = p.coordinates.size();
  numbers max_weight(hypers, 0.0);
  for (const penalized_block& b : p.blocks)
    for (const hyperparameter_source& src : b.sources)
      for (const equation_column& col : src.equation)
        if (col.coordinate >= 0) {
          double& w = max_weight[static_cast<std::size_t>(col.coordinate)];
          for (const double x : col.weights) w = std::max(w, std::abs(x));
        }
  numbers unit(hypers, 1.0);
  for (std::size_t a = 0; a < hypers; ++a)
    if (p.coordinates[a].coefficient && max_weight[a] > 0.0) unit[a] = 1.0 / max_weight[a];
  return unit;
}

std::vector<std::optional<coordinate_role>> coordinate_roles(const model_description& model, const lowered_model& low,
                                                             const lowered_penalties& penalties, bool likelihood) {
  const std::size_t n = low.coordinates.size();
  std::vector<char> held(n, 0), with_law(n, 0), apart(n, 0);
  for (const std::vector<held_coordinate>* list : {&low.held, &penalties.held})
    for (const held_coordinate& h : *list) held[static_cast<std::size_t>(h.coordinate)] = 1;
  for (const penalized_block& b : penalties.blocks)
    for (const std::vector<int>& r : b.replicates)
      for (const int c : r) with_law[static_cast<std::size_t>(c)] = 1;
  for (const lowered_smooth& s : low.smooths)
    for (int c = 0; c < s.curves; ++c)
      for (int j = 0; j < s.free_columns; ++j) apart[static_cast<std::size_t>(s.first + c * s.columns + j)] = 1;

  // which parameters are locations; those held and the exponent of a transform are not in the table, and are none
  const model_content& m = model.content();
  std::set<std::string> locations;
  for (const described_parameter& p : described_parameters(*m.distrib, low.response_coordinates))
    if (p.location) locations.insert(p.name);
  std::set<std::string> dynamics;  // the equations of the coefficients of a recursion
  if (low.recursion)
    for (const lowered_recursion_coefficient& c : low.recursion->coefficients) dynamics.insert(c.equation);

  const std::vector<const lowered_term*> term = terms_of(low);
  std::vector<std::optional<coordinate_role>> roles(n);
  for (std::size_t c = 0; c < n; ++c) {
    if (held[c]) continue;
    if (with_law[c] || apart[c]) {
      roles[c] = with_law[c] ? integrated : on_criterion;
      continue;
    }
    const lowered_coordinate& at = low.coordinates[c];
    if (term[c] && term[c]->source) {
      const model_term& t = *term[c]->source;
      if (const auto said = t.coefficient_roles.find(at.label); said != t.coefficient_roles.end()) {
        roles[c] = said->second;
        continue;
      }
      if (t.assigned_role) {
        roles[c] = t.assigned_role;
        continue;
      }
    } else if (term[c] && !term[c]->source) {
      if (const auto& role = m.blocks.at(at.term).assigned_role) {
        roles[c] = role;
        continue;
      }
    }
    const bool location = !dynamics.contains(at.equation) && std::ranges::any_of(at.parameters, [&](int p) {
      return locations.contains(low.parameters[static_cast<std::size_t>(p)].name);
    });
    roles[c] = likelihood || location ? integrated : on_criterion;
  }
  return roles;
}

std::vector<centred_intercept> centred_at(const fit_setup& s, const numbers& x) {
  std::vector<centred_intercept> out = s.centred;
  if (x.empty()) return out;
  for (const curve_of_value& curve : curves_of_values(s)) {
    const numbers mean = means_at(s, curve, x);
    if (mean.empty()) continue;
    for (const int coord : curve.coordinates) {
      auto at = std::ranges::find(out, coord, &centred_intercept::coordinate);
      if (at == out.end()) {
        out.push_back({coord, {}});
        at = std::prev(out.end());
      }
      for (int j = 0; j < curve.smooth->columns; ++j)
        at->means.emplace_back(curve.smooth->first + j, mean[static_cast<std::size_t>(j)]);
    }
  }
  std::ranges::sort(out, {}, &centred_intercept::coordinate);
  return out;
}

static std::vector<char> logs_of_effects(const model_description& model, const lowered_model& low) {
  std::vector<char> out;
  for (int c = 0; c < static_cast<int>(low.coordinates.size()); ++c)
    out.push_back(detail_lowering::is_log_of_effect(model.content(), low, c));
  return out;
}

fit_setup prepare_fit(const model_description& model, const data_table& data, const model_plan& plan,
                      const fit_options& options, const optimizers::optimizer_trace& trace) {
  if (options.restarts && (!model.content().distrib || !model.content().distrib->components))
    throw model_error(code::unsupported_combination, {},
                      "the option `restarts` is available only for laws with components in this version", "Leave it out");
  fit_setup s;
  std::optional<compiled_form_choice> form;  // found once: the window that `build` may add does not change it
  const row_model_builder build = [&](lowered_model& low) {
    if (!form) {
      s.form_request = {.capabilities = plan.law.needed, .windowed = low.windowed};
      form = find_compiled_form(low.law, s.form_request);
      if (form_text(form->form.form) != plan.law.form)
        throw std::logic_error("the plan has the form " + plan.law.form + " and the fit the form " + form_text(form->form.form));
    }
    if (form->form.form.windowed && !low.windowed) window_exact_response(low);
    const int parameters = form->form.write_instance(low.law, low.spec.response_dimension, low.spec);
    engine::row_model m = engine::build_row_model(low.spec, parameters);
    engine::attach_law(m, *form->form.operations);
    return m;
  };
  s.lowered = lower_model_with_ranges(model, data, plan.rows, build, detail_shared::free_parts_of(plan.terms));
  s.penalties = lower_penalties(model, data, s.lowered);
  if (plan.options.integral_points > 0) bound_coupling_for_points(s.penalties);
  place_first_candidates(s.penalties);
  fit_options coefficients = options;  // without the starts of places common to all the rows, which are no coefficients
  const bool common = has_common_break_points(s.lowered);
  if (common) start_places(s, coefficients.starts);

  s.roles = coordinate_roles(model, s.lowered, s.penalties, plan.route == fit_route::penalized_likelihood);
  const bool by_subject = plan.route == fit_route::break_points;
  if (by_subject && options.method != fit_method::marginal_laplace)
    for (int c = 0; c < s.lowered.spec.n_global; ++c)
      if (s.roles[static_cast<std::size_t>(c)]) s.roles[static_cast<std::size_t>(c)] = on_criterion;
  if (common) {
    set_roles_of_places(s.lowered, s.roles);
    if (plan.route == fit_route::marginal_criterion) s.counted = counted_places(s.lowered, s.roles);
  }
  for (std::size_t c = 0; c < s.roles.size(); ++c) {
    if (!s.roles[c]) s.fixed.push_back(static_cast<int>(c));
    const bool shared = by_subject && static_cast<int>(c) < s.lowered.spec.n_global;
    if (s.roles[c] == on_criterion || (shared && s.roles[c])) s.on_criterion.push_back(static_cast<int>(c));
  }
  const auto shift = plan.route == fit_route::marginal_criterion
                         ? detail_lowering::center_penalized_columns(s.lowered, s.roles)
                         : std::map<int, std::vector<std::pair<int, double>>>{};
  s.model = build(s.lowered);
  const bool something = !s.on_criterion.empty() || !s.penalties.coordinates.empty() ||
                         (plan.options.selection && plan.options.selection->kind == selection_kind::marginal_criterion);
  if (something != (plan.route != fit_route::penalized_likelihood))
    throw std::logic_error("the plan and the fit disagree on what is on the criterion");
  s.centred = centred_intercepts(s, data, plan.rows);
  if (!shift.empty()) {
    for (const auto& [coord, means] : shift) {
      auto at = std::ranges::find(s.centred, coord, &centred_intercept::coordinate);
      if (at == s.centred.end()) {
        s.centred.push_back({coord, means});
      } else {
        at->means.insert(at->means.end(), means.begin(), means.end());
      }
    }
    std::ranges::sort(s.centred, {}, &centred_intercept::coordinate);
  }
  s.log_of_effect = logs_of_effects(model, s.lowered);
  for (const penalized_block& b : s.penalties.blocks)
    for (std::size_t k = 0; k < b.sources.size(); ++k) {
      const block_hyperparameter& h = b.table.hyperparameters[k];
      if (!h.location || b.sources[k].coordinate < 0) continue;
      const auto own = [&](std::size_t j) { return b.table.laws.size() == 1 || static_cast<std::size_t>(h.law) == j; };
      const bool scaled = k + 1 < b.sources.size() && b.table.hyperparameters[k + 1].law == h.law;
      for (std::size_t j = 0; j < b.replicates.front().size(); ++j)
        if (const int c = b.replicates.front()[j]; own(j) && s.log_of_effect[static_cast<std::size_t>(c)]) {
          s.positive_means.push_back({b.sources[k].coordinate, scaled ? b.sources[k + 1].coordinate : -1, coefficient_beside(s, c),
                                      b.table.laws[static_cast<std::size_t>(h.law)].law == "log_weibull" ? 1.0 : -2.0, {}});
          for (const auto& replicate : b.replicates) s.positive_means.back().effects.push_back(replicate[j]);
        }
    }
  for (const lowered_smooth& m : s.lowered.smooths) s.smooth_products.push_back(products_of_columns(s.lowered, m, data, plan.rows));
  if (plan.route == fit_route::marginal_criterion) s.free_part_constant = constant_of_free_parts(s, data, plan.rows);
  find_starts(s, model, data, plan, coefficients, build);
  start_arguments_of_curves(s, plan, coefficients.starts, trace);
  return s;
}

fit_setup prepare_simulation(const model_description& model, const data_table& data, const model_plan& plan,
                             const std::vector<start_value>& values, bool drawn_effects) {
  fit_setup s;
  // the smooths whose free part is apart, as in the plan; the numbers of a fit by another method say by their labels what it had
  smooth_places apart = detail_shared::free_parts_of(plan.terms);
  for (const start_value& v : values)
    if (v.label.find("basis[") != std::string::npos) apart.erase({v.parameter, v.term});
  for (const start_value& v : values)
    if (v.label.find("free[") != std::string::npos) apart.insert({v.parameter, v.term});
  s.lowered = detail_lowering::lower_with_ranges(model, data, plan.rows, {}, nullptr, apart);
  if (!s.lowered.break_points.empty())
    throw model_error(code::not_applicable, {.parameter = s.lowered.break_points.front().equation, .term = s.lowered.break_points.front().term},
                      "a model with break-points is simulated only from a fit in this version");
  s.form_request = {.capabilities = plan.law.needed, .windowed = s.lowered.windowed};
  if (find_compiled_form(s.lowered.law, s.form_request).form.form.windowed && !s.lowered.windowed) window_exact_response(s.lowered);
  s.penalties = lower_penalties(model, data, s.lowered);
  for (const penalized_block& b : s.penalties.blocks)
    for (std::size_t k = 0; k < b.sources.size(); ++k)
      if (b.sources[k].coordinate < 0 && !b.sources[k].value && b.sources[k].equation.empty())
        throw model_error(code::missing_statement, {.parameter = b.equation, .term = b.term},
                          "the hyperparameter " + quoted(hyperparameter_label(b, k)) + " of " + quoted(b.term) +
                              " has candidate values, and a simulation needs one",
                          "Hold it at one value in the description");
  s.roles = coordinate_roles(model, s.lowered, s.penalties, false);
  s.centred = centred_intercepts(s, data, plan.rows);
  s.log_of_effect = logs_of_effects(model, s.lowered);

  const named_numbers user = read_named_numbers(s, values, "value");
  std::vector<std::string> missing;
  const auto is_effect = [&](int j) {
    return std::ranges::any_of(s.lowered.groupings, [&](const lowered_grouping& g) {
      return j >= g.first_coordinate && j < g.first_coordinate + static_cast<int>(g.levels.size()) * g.width;
    });
  };
  const int count = static_cast<int>(s.lowered.coordinates.size());
  for (int c = 0; c < count; ++c)
    if (s.roles[static_cast<std::size_t>(c)] && !user.coefficient.contains(c) && !(drawn_effects && is_effect(c)))
      missing.push_back(coordinate_text(s.lowered.coordinates[static_cast<std::size_t>(c)]));
  s.hyper_start.assign(s.penalties.coordinates.size(), 0.0);
  for (const auto& [a, value] : user.hyperparameter) s.hyper_start[static_cast<std::size_t>(a)] = value;
  std::set<int> named;
  for (const penalized_block& b : s.penalties.blocks) {
    if (!drawn_effects || b.replicates.empty() || b.replicates.front().empty() || !is_effect(b.replicates.front().front())) continue;
    for (std::size_t k = 0; k < b.sources.size(); ++k) {
      const int a = b.sources[k].coordinate;
      if (a >= 0 && !user.hyperparameter.contains(a) && named.insert(a).second)
        missing.push_back((b.equation.empty() ? "" : b.equation + ", ") + b.term + ", " + hyperparameter_label(b, k));
      for (const equation_column& col : b.sources[k].equation)
        if (col.coordinate >= 0 && !user.hyperparameter.contains(col.coordinate) && named.insert(col.coordinate).second)
          missing.push_back((b.equation.empty() ? "" : b.equation + ", ") + b.term + ", " + equation_label(b, k, col));
    }
  }
  if (!missing.empty()) {
    constexpr std::size_t shown = 10;
    std::string text;
    for (std::size_t i = 0; i < std::min(missing.size(), shown); ++i) text += (i ? "; " : "") + quoted(missing[i]);
    if (missing.size() > shown) text += "; and " + std::to_string(missing.size() - shown) + " more";
    throw model_error(code::missing_statement, {},
                      "a simulation without a fit needs a value for every number of the model, and these have none: " + text,
                      "Give each one by its equation, term and label");
  }
  s.starts.assign(1, numbers(s.lowered.coordinates.size(), 0.0));
  place_named_numbers(s, user.coefficient, s.starts.front());
  return s;
}

}  // namespace laplace::model::detail_fit
