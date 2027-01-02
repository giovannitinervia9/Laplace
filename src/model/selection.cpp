// The choice among candidate values: one lowering, a path of fits from the strongest candidate to the weakest, and the
// rule.
#include "selection.hpp"

#include "name_list.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <random>
#include <set>

namespace laplace::model::detail_fit {

namespace {

using code = model_error_code;
using detail_names::number_text;
using detail_names::quoted;

// whether a larger value of a hyperparameter is a stronger penalty (1), a weaker one (-1) or neither
int direction_of(std::string name) {
  name = name.substr(name.rfind('.') + 1);  // `x1.sigma`, where each coordinate has a law
  name = name.substr(0, name.find('['));
  static const std::set<std::string> rates = {"lambda", "tau", "root_precision", "unique_root_precision"},
                                     scales = {"sigma", "sd", "v", "unique_sd"};
  return rates.contains(name) ? 1 : scales.contains(name) ? -1 : 0;
}

numbers values_of(const hyper_setting& h) {
  if (!h.grid) return h.values;
  numbers v;
  for (int k = 0; k < h.grid->count; ++k)
    v.push_back(h.grid->from * std::pow(h.grid->to / h.grid->from, static_cast<double>(k) / (h.grid->count - 1)));
  v.back() = h.grid->to;
  return v;
}

void place(lowered_penalties& p, const candidate_axis& a, double value) {
  for (const auto& [b, k] : a.readers) p.blocks[b].sources[k].value = value;
}

// the numbers of the blocks that read a hyperparameter with candidates
std::set<std::size_t> blocks_of(const std::vector<candidate_axis>& axes, bool only_grids_from_data) {
  std::set<std::size_t> out;
  for (const candidate_axis& a : axes)
    if (!only_grids_from_data || a.values.empty())
      for (const auto& [b, k] : a.readers) out.insert(b);
  return out;
}

// The setup of the fit in which the coefficients of these blocks are zero and everything else is estimated.
fit_setup without_blocks(const fit_setup& s, const std::set<std::size_t>& blocks) {
  fit_setup o = s;
  for (const std::size_t b : blocks)
    for (const std::vector<int>& r : s.penalties.blocks[b].replicates)
      for (const int j : r) {
        o.roles[static_cast<std::size_t>(j)].reset();
        o.fixed.push_back(j);
        for (numbers& x : o.starts) x[static_cast<std::size_t>(j)] = 0.0;
      }
  std::ranges::sort(o.fixed);
  o.fixed.erase(std::ranges::unique(o.fixed).begin(), o.fixed.end());
  // a block whose strength has a grid from the data has a kink, so none of its hyperparameters is estimated
  for (auto b = blocks.rbegin(); b != blocks.rend(); ++b) {
    o.penalties.blocks.erase(o.penalties.blocks.begin() + static_cast<std::ptrdiff_t>(*b));
    for (penalty_coordinate& c : o.penalties.coordinates)
      if (c.block > static_cast<int>(*b)) --c.block;
  }
  return o;
}

// one row of the table of the candidates
struct candidate_fit {
  numbers values;  // by axis
  numbers x, u;
  certificate_state state = certificate_state::unknown;
  std::string reason;
  double log_likelihood = nan, value = nan;  // the value of what was minimized
  planned_options used;
  int left_out = 0;  // as in fit_outcome
  bool usable = false;
  bool smaller_model = false;  // left out because its criterion is that of a smaller model
  double score = nan, error = nan;  // of the rule
};

bool ended_well(const fit_certificate& c, const fit_outcome& o) {
  return c.state != certificate_state::not_converged && std::isfinite(o.value);
}

void start_from_point(fit_setup& s, const numbers& x, const numbers& u) {
  s.starts = {x};
  s.hyper_start.assign(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(s.penalties.coordinates.size()));
}

std::string integral_name(const planned_options& o) {
  if (!o.kink_integral) return "";
  return *o.kink_integral == kink_integral_kind::orthant_sum ? "orthant_sum" : "expectation_propagation";
}
std::string correction_name(const planned_options& o) {
  return !o.kink_correction ? "" : *o.kink_correction == kink_correction_kind::cubic ? "cubic" : "none";
}
std::string state_name(certificate_state s) {
  switch (s) {
    case certificate_state::converged: return "converged";
    case certificate_state::boundary: return "boundary";
    case certificate_state::not_converged: return "not_converged";
    default: return "unknown";
  }
}

class candidate_search {
 public:
  candidate_search(fit_setup& s, const model_plan& plan, const fit_options& options, const search_runner& search)
      : s_(s), plan_(plan), rule_(*plan.options.selection), search_(search), axes_(candidate_axes(s.penalties)),
        starts_(s.starts), hyper_start_(s.hyper_start) {
    out_.summary.rule = rule_;
    out_.summary.seed = options.seed.value_or(1);
  }

  selection_outcome run(const data_table& data) {
    const bool folds = rule_.kind == selection_kind::cross_validation;
    if (rule_.one_standard_error && axes_.back().stronger == 0)
      throw model_error(code::not_applicable, {},
                        "option `selection`: `one_standard_error` takes the strongest of the values close to the best, and " +
                            quoted(axes_.back().name) + " is not the strength of a penalty",
                        "Leave it out");
    weight_ = s_.lowered.spec.weight;
    if (weight_.empty()) weight_.assign(plan_.rows.size(), 1.0);
    std::vector<int> part;
    if (folds) {
      part = data_parts(rule_, data, plan_.rows, out_.summary.seed);
      check_parts(s_.lowered, s_.roles, s_.penalties, part, weight_);
    }
    if (!blocks_of(axes_, true).empty()) find_gradients();
    walk_paths();
    if (folds) cross_validate(part);
    else if (rule_.kind == selection_kind::marginal_criterion) score_by_criterion();
    choose();
    write_tables();
    return std::move(out_);
  }

 private:
  std::size_t path_length() const { return axes_.back().count; }

  // Before the last fit a request to stop leaves nothing chosen: the candidates that were not fitted could be better.
  fit_outcome search(planned_options& used, const fit_setup& at, bool last = false) {
    used = plan_.options;
    fit_outcome o = search_(at, used);
    if (o.stopped && !last)
      throw model_error(code::not_applicable, {},
                        "the fit was stopped after " + std::to_string(out_.summary.fits) +
                            (out_.summary.fits == 1 ? " fit" : " fits") + " and before the choice among the candidate values",
                        "Let it end, or give fewer candidates");
    if (used.kink_integral && !s_.kink_integral) s_.kink_integral = used.kink_integral;
    ++out_.summary.fits;
    return o;
  }

  // The derivatives of the log-likelihood in the coefficients whose strongest penalty is asked of the data, where they are
  // zero: the largest of them gives it. From here the paths start.
  void find_gradients() {
    const fit_setup null = without_blocks(s_, blocks_of(axes_, true));
    planned_options used;
    fit_outcome o = search(used, null);
    if (const fit_certificate c = make_certificate(null, o, invert_criterion_hessian(o)); !ended_well(c, o))
      throw model_error(code::not_applicable, {},
                        "the candidate values asked of the data cannot be computed: the fit without the coefficients that they "
                        "penalize did not converge. " + c.reason,
                        "Give the candidates as numbers");
    starts_ = {o.x};
    hyper_start_.assign(o.u.begin(), o.u.begin() + static_cast<std::ptrdiff_t>(s_.penalties.coordinates.size()));
    gradient_ = log_likelihood_gradient(s_.model, o.x);
  }

  // Writes in the penalties the values of candidate r, and returns them. `doublings`: of the strength along the path, when
  // its grid is from the data.
  numbers place_candidate(std::size_t r, int doublings) {
    numbers out(axes_.size());
    const auto put = [&](std::size_t a, double v) { place(s_.penalties, axes_[a], out[a] = v); };
    std::vector<std::size_t> index(axes_.size());
    for (std::size_t a = axes_.size(); a-- > 0; r /= axes_[a].count) index[a] = r % axes_[a].count;
    for (std::size_t a = 0; a < axes_.size(); ++a)
      if (!axes_[a].values.empty()) put(a, axes_[a].values[index[a]]);
    for (std::size_t a = 0; a < axes_.size(); ++a) {  // after the shapes, which the strongest value reads
      if (!axes_[a].values.empty()) continue;
      const auto& [b, k] = axes_[a].readers.front();
      const penalized_block& block = s_.penalties.blocks[b];
      std::vector<numbers> g;
      for (const std::vector<int>& copy : block.replicates) {
        g.emplace_back();
        for (const int j : copy) g.back().push_back(gradient_[static_cast<std::size_t>(j)]);
      }
      numbers natural;
      for (const hyperparameter_source& h : block.sources) natural.push_back(h.value.value_or(nan));
      const double v = block_data_grid(block.table, g, natural)[index[a]];
      put(a, a + 1 == axes_.size() ? std::ldexp(v, axes_[a].stronger * doublings) : v);
    }
    return out;
  }

  bool path_starts_at_zero(const fit_outcome& o) const {
    return std::ranges::all_of(axes_.back().readers, [&](const auto& reader) {
      return std::ranges::all_of(s_.penalties.blocks[reader.first].replicates, [&](const std::vector<int>& copy) {
        return std::ranges::all_of(copy, [&](int j) { return o.x[static_cast<std::size_t>(j)] == 0.0; });
      });
    });
  }

  void walk_paths() {
    const std::size_t total = std::accumulate(axes_.begin(), axes_.end(), std::size_t{1},
                                              [](std::size_t n, const candidate_axis& a) { return n * a.count; });
    int doublings = 0;
    for (std::size_t r = 0; r < total; ++r) {
      const bool first = r % path_length() == 0;
      if (first) s_.starts = starts_, s_.hyper_start = hyper_start_, doublings = 0;
      candidate_fit row;
      row.values = place_candidate(r, doublings);
      fit_outcome o = search(row.used, s_);
      // The derivatives were taken where the other numbers on the criterion have their estimates without the block; with it
      // the criterion integrates over the block and moves them, and the first value may be too weak.
      while (first && axes_.back().values.empty() && plan_.route == fit_route::marginal_criterion && !path_starts_at_zero(o)) {
        if (++doublings > 5)
          throw model_error(code::not_applicable, {},
                            "the candidate values of " + quoted(axes_.back().name) +
                                " cannot be asked of the data: at 32 times the strongest value a coefficient is not zero",
                            "Give the candidates as numbers");
        row.values = place_candidate(r, doublings);
        o = search(row.used, s_);
      }
      const criterion_covariance w = invert_criterion_hessian(o);
      const fit_certificate c = make_certificate(s_, o, w);
      row.state = c.state, row.reason = c.reason, row.usable = ended_well(c, o);
      row.log_likelihood = o.conditional, row.value = o.value, row.left_out = o.left_out;
      row.x = o.x, row.u = o.u;
      if (row.usable) start_from_point(s_, row.x, row.u);
      if (row.usable && rule_.kind == selection_kind::information_criterion) score_by_information(row, o, c, w);
      rows_.push_back(std::move(row));
    }
  }

  std::string name_of(const candidate_fit& row) const {
    std::string text;
    for (std::size_t a = 0; a < axes_.size(); ++a)
      text += (a ? ", " : "") + axes_[a].name + " = " + number_text(row.values[a]);
    return text;
  }

  // The row of the table of the information criteria that the rule names. Without degrees of freedom a candidate is not
  // chosen. Where a law is on differences of coefficients, one of them at its kink is the reason, the strongest candidates
  // have it, and the choice among the others would lean towards weak penalties: it is refused.
  void score_by_information(candidate_fit& row, fit_outcome& o, const fit_certificate& c, const criterion_covariance& w) {
    fitted_model_data d;
    d.certificate = c;
    d.criterion.kind = criterion_kind::penalized_likelihood;  // the rows given the coefficients alone
    d.conditional_log_likelihood = o.conditional;
    keep_estimates(d, s_, o, w, plan_.rows.size());
    const result_table t = information_criteria(d, rule_.observations);
    const auto& names = t.text("criterion");
    row.score = t.numbers("value")[static_cast<std::size_t>(std::ranges::find(names, rule_.criterion) - names.begin())];
    if (std::isfinite(row.score)) return;
    if (std::ranges::any_of(s_.penalties.blocks, [](const penalized_block& b) { return b.table.difference_order > 0; }))
      throw model_error(code::unsupported_combination, {},
                        "option `selection`: the degrees of freedom at the candidate " + name_of(row) +
                            " are not computed in this version: a penalty on differences of coefficients has one at its kink",
                        "Choose by cross-validation");
    row.usable = false;
    row.reason = "Its degrees of freedom are not computed. " + c.reason;
  }

  void score_by_criterion() {
    std::vector<std::pair<std::string, planned_options>> used;
    int least = std::numeric_limits<int>::max();
    for (const candidate_fit& row : rows_)
      if (row.usable) least = std::min(least, row.left_out);
    for (candidate_fit& row : rows_) {
      if (!row.usable) continue;
      if (row.left_out != least) {  // its criterion is that of a smaller model
        row.usable = false;
        row.smaller_model = true;
        row.reason = "Its criterion is that of a smaller model: the fit leaves more directions of the coefficients out of the integral than another candidate.";
        continue;
      }
      used.emplace_back(name_of(row), row.used);
      row.score = row.value;
    }
    check_same_integral(used);
  }

  // Minus twice the log-density of the rows of each part at the fit without them, summed. The rows left out have weight
  // zero, so the coordinates, the knots and the levels are the same in every fit.
  void cross_validate(const std::vector<int>& part) {
    const engine::row_model whole = s_.model;
    std::vector<numbers> scores(rows_.size());
    for (int k = 0; k < rule_.folds; ++k) {
      numbers kept = weight_;
      for (std::size_t i = 0; i < kept.size(); ++i)
        if (part[i] == k) kept[i] = 0.0;
      s_.model = with_weights(whole, kept);
      bool fresh = true;
      for (std::size_t r = 0; r < rows_.size(); ++r) {
        candidate_fit& row = rows_[r];
        fresh = fresh || r % path_length() == 0;
        if (!row.usable) continue;
        for (std::size_t a = 0; a < axes_.size(); ++a) place(s_.penalties, axes_[a], row.values[a]);
        if (fresh) start_from_point(s_, row.x, row.u);
        planned_options used;
        // ponytail: each of these fits also computes its standard errors; leave them out if they cost a visible part
        fit_outcome o = search(used, s_);
        const fit_certificate c = make_certificate(s_, o, invert_criterion_hessian(o));
        if (!ended_well(c, o)) {
          row.usable = false;
          row.reason = "Without part " + std::to_string(k + 1) + " of the data: " + c.reason;
          continue;
        }
        start_from_point(s_, o.x, o.u);
        fresh = false;
        const numbers density = engine::row_model_unit_law_values<engine::law_table>(s_.model, o.x).log_density;
        double score = 0.0;
        for (std::size_t i = 0; i < density.size(); ++i)
          if (part[i] == k && weight_[i] != 0.0) score -= 2.0 * weight_[i] * density[i];
        scores[r].push_back(score);
      }
    }
    s_.model = whole;
    const auto count = static_cast<double>(rule_.folds);
    for (std::size_t r = 0; r < rows_.size(); ++r) {
      if (!rows_[r].usable) continue;
      const double sum = std::accumulate(scores[r].begin(), scores[r].end(), 0.0);
      double squares = 0.0;
      for (const double c : scores[r]) squares += (c - sum / count) * (c - sum / count);
      rows_[r].score = sum;
      rows_[r].error = std::sqrt(count * squares / (count - 1.0));
    }
  }

  // The smallest score, the stronger of two equal ones; then the fit there, from its own estimates.
  void choose() {
    int best = -1;
    for (std::size_t r = 0; r < rows_.size(); ++r)
      if (rows_[r].usable && std::isfinite(rows_[r].score) &&
          (best < 0 || rows_[r].score < rows_[static_cast<std::size_t>(best)].score))
        best = static_cast<int>(r);
    if (best < 0)
      throw model_error(code::not_applicable, {},
                        "option `selection`: no candidate has a fit that can be compared; the first one, " +
                            name_of(rows_.front()) + ": " + rows_.front().reason);
    long left_out = 0;
    for (const candidate_fit& row : rows_)
      if ((!row.usable || !std::isfinite(row.score)) && !row.smaller_model) ++left_out;
    if (left_out > 0)
      s_.events.push_back({certificate_event_kind::points_left_out, "points_left_out", left_out,
                           std::to_string(left_out) + " of the " + std::to_string(rows_.size()) + " candidates " +
                               (left_out == 1 ? "is left out of the choice: its fit" : "are left out of the choice: their fits") +
                               " did not converge or cannot be compared with the others."});
    if (rule_.one_standard_error) {
      const candidate_fit& smallest = rows_[static_cast<std::size_t>(best)];
      const double bound = smallest.score + smallest.error;
      best = static_cast<int>(std::ranges::find_if(rows_, [&](const candidate_fit& row) {
               return row.usable && row.score <= bound;
             }) -
                              rows_.begin());
    }
    const candidate_fit& row = rows_[static_cast<std::size_t>(best)];
    out_.summary.chosen_row = best;
    for (std::size_t a = 0; a < axes_.size(); ++a) {
      place(s_.penalties, axes_[a], row.values[a]);
      if (axes_[a].stronger == 0 || axes_[a].count < 2) continue;
      std::size_t later = 1;  // how many candidates one step along this axis is
      for (std::size_t b = a + 1; b < axes_.size(); ++b) later *= axes_[b].count;
      const std::size_t at = static_cast<std::size_t>(best) / later % axes_[a].count;
      if (at != 0 && at + 1 != axes_[a].count) continue;
      out_.summary.at_end_of_grid = true;
      s_.events.push_back({certificate_event_kind::end_of_candidates, at == 0 ? "strongest_candidate" : "weakest_candidate", 1,
                           "The value chosen for " + quoted(axes_[a].name) + " is the " + (at == 0 ? "strongest" : "weakest") +
                               " candidate, and a value beyond it may be better."});
    }
    start_from_point(s_, row.x, row.u);
    out_.fit = search(out_.used, s_, true);
  }

  // why the rule cannot use a candidate; empty where it can
  static std::string reason_of(const candidate_fit& row) {
    if (row.usable && std::isfinite(row.score)) return "";
    return row.usable ? "The value of the rule is not finite." : row.reason;
  }

  void write_tables() {
    std::vector<result_column> columns;
    for (std::size_t a = 0; a < axes_.size(); ++a) {
      numbers v;
      for (const candidate_fit& row : rows_) v.push_back(row.values[a]);
      columns.push_back({axes_[a].name, std::move(v)});
    }
    std::vector<int> penalized;
    for (const std::size_t b : blocks_of(axes_, false))
      for (const std::vector<int>& copy : s_.penalties.blocks[b].replicates)
        penalized.insert(penalized.end(), copy.begin(), copy.end());
    std::ranges::sort(penalized);
    penalized.erase(std::ranges::unique(penalized).begin(), penalized.end());

    const bool marginal = plan_.route == fit_route::marginal_criterion;
    numbers chosen, log_likelihood, nonzero, criterion, score, error, candidate, estimate;
    std::vector<std::string> state, reason, integral, correction, equation, term, label;
    for (std::size_t r = 0; r < rows_.size(); ++r) {
      const candidate_fit& row = rows_[r];
      chosen.push_back(static_cast<int>(r) == out_.summary.chosen_row ? 1.0 : 0.0);
      state.push_back(state_name(row.state));
      reason.push_back(reason_of(row));
      log_likelihood.push_back(row.log_likelihood);
      criterion.push_back(marginal ? row.value : nan);
      integral.push_back(marginal ? integral_name(row.used) : "");
      correction.push_back(marginal ? correction_name(row.used) : "");
      score.push_back(row.score), error.push_back(row.error);
      double count = 0.0;
      for (const int j : penalized) {
        const auto at = static_cast<std::size_t>(j);
        const lowered_coordinate& c = s_.lowered.coordinates[at];
        count += row.x[at] != 0.0;
        candidate.push_back(static_cast<double>(r + 1));
        equation.push_back(c.equation), term.push_back(c.term), label.push_back(c.label);
        estimate.push_back(s_.log_of_effect[at] ? std::exp(row.x[at]) : c.negated ? 0.0 - row.x[at] : row.x[at]);
      }
      nonzero.push_back(count);
    }
    for (result_column& c : std::vector<result_column>{{"chosen", chosen}, {"state", state}, {"log_likelihood", log_likelihood},
                                                       {"nonzero", nonzero}, {"marginal_criterion", criterion},
                                                       {"kink_integral", integral}, {"kink_correction", correction},
                                                       {"rule_value", score}, {"rule_standard_error", error},
                                                       {"reason", reason}})
      columns.push_back(std::move(c));
    out_.candidates = result_table(std::move(columns));
    out_.coefficients = result_table(
        {{"candidate", candidate}, {"equation", equation}, {"term", term}, {"label", label}, {"estimate", estimate}});
  }

  fit_setup& s_;
  const model_plan& plan_;
  const selection_rule& rule_;
  const search_runner& search_;
  std::vector<candidate_axis> axes_;
  std::vector<numbers> starts_;  // where a path starts
  numbers hyper_start_;
  numbers weight_, gradient_;
  std::vector<candidate_fit> rows_;
  selection_outcome out_;
};

}  // namespace

std::vector<candidate_axis> candidate_axes(const lowered_penalties& p) {
  std::vector<candidate_axis> axes;
  std::map<std::string, std::size_t> shared;
  for (std::size_t b = 0; b < p.blocks.size(); ++b)
    for (std::size_t k = 0; k < p.blocks[b].table.hyperparameters.size(); ++k) {
      const block_hyperparameter& h = p.blocks[b].table.hyperparameters[k];
      if (h.setting.state != hyper_state::candidates) continue;
      if (!h.setting.shared_name.empty()) {
        const auto [at, added] = shared.try_emplace(h.setting.shared_name, axes.size());
        if (!added) {
          axes[at->second].readers.emplace_back(b, k);
          continue;
        }
      }
      candidate_axis a{.readers = {{b, k}}, .name = h.setting.shared_name, .stronger = direction_of(h.name)};
      if (a.name.empty())
        a.name = (p.blocks[b].equation.empty() ? "" : p.blocks[b].equation + ", ") + p.blocks[b].term + ", " +
                 hyperparameter_label(p.blocks[b], k);
      if (h.setting.data_grid) {
        a.count = static_cast<std::size_t>(h.setting.data_grid->count);
      } else {
        a.values = values_of(h.setting);
        std::ranges::sort(a.values);
        if (a.stronger > 0) std::ranges::reverse(a.values);
        a.count = a.values.size();
      }
      axes.push_back(std::move(a));
    }
  // a path runs along a strength, that of a grid from the data if there is one
  const auto path = std::ranges::max_element(axes, {}, [](const candidate_axis& a) {
    return a.values.empty() ? 2 : a.stronger != 0;
  });
  if (path != axes.end()) std::rotate(path, path + 1, axes.end());
  return axes;
}

void place_first_candidates(lowered_penalties& p) {
  for (const candidate_axis& a : candidate_axes(p)) place(p, a, a.values.empty() ? 1.0 : a.values.front());
}

std::vector<int> data_parts(const selection_rule& rule, const data_table& data, const std::vector<std::int64_t>& rows,
                            std::uint64_t seed) {
  std::vector<std::size_t> unit(rows.size());  // the row, or its level
  std::size_t units = rows.size();
  if (rule.by.empty()) {
    std::iota(unit.begin(), unit.end(), std::size_t{0});
  } else {
    std::vector<std::int32_t> codes(static_cast<std::size_t>(data.rows()));
    data.read_codes(rule.by, codes);
    std::map<std::int32_t, std::size_t> met;
    for (std::size_t i = 0; i < rows.size(); ++i)
      unit[i] = met.try_emplace(codes[static_cast<std::size_t>(rows[i])], met.size()).first->second;
    units = met.size();
  }
  std::vector<std::size_t> order(units);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::mt19937_64 random(seed);  // by hand: std::shuffle may differ between standard libraries
  for (std::size_t i = units; i-- > 1;) std::swap(order[i], order[random() % (i + 1)]);
  std::vector<int> part_of_unit(units);
  for (std::size_t i = 0; i < units; ++i) part_of_unit[order[i]] = static_cast<int>(i % static_cast<std::size_t>(rule.folds));
  std::vector<int> part;
  for (const std::size_t u : unit) part.push_back(part_of_unit[u]);
  return part;
}

void check_parts(const lowered_model& low, const std::vector<std::optional<coordinate_role>>& roles,
                 const lowered_penalties& penalties, const std::vector<int>& part, const numbers& weight) {
  std::vector<char> free(roles.size());
  for (std::size_t j = 0; j < roles.size(); ++j) free[j] = roles[j].has_value();
  for (const penalized_block& b : penalties.blocks)
    for (const std::vector<int>& copy : b.replicates)
      for (const int j : copy) free[static_cast<std::size_t>(j)] = 0;
  std::vector<int> only(roles.size(), -1);  // the one part whose rows read it; -1: none yet, -2: several
  for (const engine::design_entries& d : low.spec.design) {
    const auto width = static_cast<std::size_t>(d.width);
    for (std::size_t e = 0; e < d.value.size(); ++e) {
      if (d.coefficient[e] < 0 || d.value[e] == 0.0 || weight[e / width] == 0.0) continue;
      int& at = only[static_cast<std::size_t>(d.coefficient[e])];
      at = at == -1 || at == part[e / width] ? part[e / width] : -2;
    }
  }
  for (std::size_t j = 0; j < only.size(); ++j)
    if (free[j] && only[j] >= 0) {
      const lowered_coordinate& c = low.coordinates[j];
      throw model_error(code::not_identified, {.parameter = c.equation, .term = c.term},
                        "option `selection`: every row that the coefficient " + quoted(coordinate_text(c)) +
                            " reads is in part " +
                            std::to_string(only[j] + 1) + " of the cross-validation, and without that part "
                            "nothing estimates it",
                        "Take fewer parts or another `seed`, or give the coefficient a law");
    }
}

engine::row_model with_weights(const engine::row_model& model, const numbers& weight) {
  engine::row_model m = model;
  m.view.weight = engine::row_model_view::dview("laplace::model::weights", weight.size());
  const auto host = Kokkos::create_mirror_view(m.view.weight);
  for (std::size_t p = 0; p < m.order.size(); ++p) host(p) = weight[static_cast<std::size_t>(m.order[p])];
  Kokkos::deep_copy(m.view.weight, host);
  m.view.has_weight = true;
  return m;
}

void check_same_integral(const std::vector<std::pair<std::string, planned_options>>& used) {
  const auto text = [](const planned_options& o) {
    return !o.kink_integral ? std::string("no integral of a kink")
                            : "the integral " + quoted(integral_name(o)) + " with the correction " + quoted(correction_name(o));
  };
  for (const auto& [name, options] : used)
    if (text(options) != text(used.front().second))
      throw model_error(code::unsupported_combination, {},
                        "option `selection`: the values of the marginal criterion cannot be compared: the candidate " +
                            used.front().first + " used " + text(used.front().second) + " and the candidate " +
                            name + " used " +
                            text(options),
                        "Set `kink_integral` and `kink_correction`, or choose by cross-validation");
}

selection_outcome choose_candidate(fit_setup& s, const data_table& data, const model_plan& plan, const fit_options& options,
                                   const search_runner& search) {
  return candidate_search(s, plan, options, search).run(data);
}

}  // namespace laplace::model::detail_fit
