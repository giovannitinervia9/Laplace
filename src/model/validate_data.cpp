// validate(), third part: the columns that the model reads, their missing values, and the values of the response.
#include "name_list.hpp"
#include "validate_checks.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace laplace::model::detail_validate {

using detail_names::number_text;
using detail_names::quoted;

namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();

const char* kind_text(column_kind kind) {
  switch (kind) {
    case column_kind::numeric: return "a numeric column";
    case column_kind::factor: return "a factor";
    case column_kind::dense_matrix: return "a dense matrix";
    case column_kind::sparse_matrix: break;
  }
  return "a sparse matrix";
}

// The rows with one fault: the first, from zero, and how many.
struct faulty_rows {
  std::int64_t first = -1, count = 0;
  void add(std::int64_t row) {
    if (count++ == 0) first = row;
  }
  std::string text() const {
    return " at row " + std::to_string(first + 1) + (count > 1 ? " (" + std::to_string(count) + " such rows)" : "");
  }
};

bool whole(double v) { return std::isfinite(v) && v == std::floor(v); }

// The first and the last integer of an interval.
double first_integer(const value_interval& s) { return s.with_lower ? std::ceil(s.lower) : std::floor(s.lower) + 1.0; }
double last_integer(const value_interval& s) { return s.with_upper ? std::floor(s.upper) : std::ceil(s.upper) - 1.0; }

}  // namespace

// ---------------------------------------------------------------- columns

bool model_check::use_column(const std::string& name, std::initializer_list<column_kind> kinds, const check_place& at) {
  if (name.empty()) {
    refuse(model_error_code::empty_name, at, "a column is given the empty name");
    return false;
  }
  if (data_) {
    column_kind kind{};
    if (!attempt(at, [&] { kind = data_->kind(name); })) return false;
    if (std::ranges::find(kinds, kind) == kinds.end()) {
      std::string wanted;
      for (const column_kind* k = kinds.begin(); k != kinds.end(); ++k)
        wanted += std::string(k == kinds.begin() ? "" : k + 1 == kinds.end() ? " or " : ", ") + kind_text(*k);
      refuse(model_error_code::wrong_kind, at, "column " + quoted(name) + " is " + kind_text(kind) + ", not " + wanted, {},
             {.column = name});
      return false;
    }
  }
  if (std::ranges::find(columns_, name) == columns_.end()) columns_.push_back(name);
  return true;
}

bool model_check::use_numeric(const std::string& name, const check_place& at) {
  return use_column(name, {column_kind::numeric}, at);
}

bool model_check::use_factor(const std::string& name, const check_place& at) {
  return use_column(name, {column_kind::factor}, at);
}

std::optional<std::int64_t> model_check::width_of(const std::vector<std::string>& columns) const {
  if (!data_) return {};
  std::int64_t width = 0;
  for (const std::string& name : columns) {
    if (!data_->has_column(name)) return {};
    width += data_->width(name);
  }
  return width;
}

const std::vector<double>& model_check::numbers(const std::string& column) {
  const auto at = numbers_.find(column);
  if (at != numbers_.end()) return at->second;
  const auto rows = static_cast<std::size_t>(data_->rows()), width = static_cast<std::size_t>(data_->width(column));
  std::vector<double> v(rows * width, 0.0);
  switch (data_->kind(column)) {
    case column_kind::numeric: data_->read_column(column, v); break;
    case column_kind::factor: {
      std::vector<std::int32_t> codes(rows);
      data_->read_codes(column, codes);
      std::ranges::transform(codes, v.begin(), [](std::int32_t c) {
        return c < 0 ? std::numeric_limits<double>::quiet_NaN() : static_cast<double>(c);
      });
      break;
    }
    case column_kind::dense_matrix: data_->read_matrix(column, v, matrix_order::row_major); break;
    case column_kind::sparse_matrix: {
      // ponytail: a dense copy, read only where a matrix must be constant within a level; compare stored entries if a
      // wide one ever comes here
      const sparse_rows s = data_->read_sparse_rows(column);
      for (std::size_t i = 0; i < rows; ++i)
        for (std::int64_t e = s.offsets[i]; e < s.offsets[i + 1]; ++e)
          v[i * width + static_cast<std::size_t>(s.indices[static_cast<std::size_t>(e)])] +=
              s.values[static_cast<std::size_t>(e)];
      break;
    }
  }
  return numbers_.emplace(column, std::move(v)).first->second;
}

// ---------------------------------------------------------------- missing values

bool model_check::lacks_response(std::int64_t row) {
  return std::ranges::all_of(m_.response->columns, [&](const std::string& name) {
    return std::isnan(numbers(name)[static_cast<std::size_t>(row)]);
  });
}

void model_check::find_kept_rows() {
  if (data_->rows() == 0) return refuse(model_error_code::missing_value, {}, "the data have no rows");
  kept_ = data_->complete_rows(columns_);
  // rows are not to be removed from the middle of a series
  const auto remedy = [&](const std::string& name) -> std::string {
    const bool of_response = m_.response && std::ranges::find(m_.response->columns, name) != m_.response->columns.end();
    if (of_response && with_recursion_)
      return "Write `zero_score_if_missing` in the recursion, which keeps these rows with a score of 0: a convention, not "
             "the exact likelihood";
    return "Remove the rows with missing values, or fit with `missing = drop_rows`";
  };
  if (missing_ != missing_rule::drop_rows)
    for (const std::string& name : columns_)
      if (const std::vector<std::string> one = {name}; data_->complete_rows(one).size() < static_cast<std::size_t>(data_->rows())) {
        try {
          data_->require_complete(one);
        } catch (const model_error& e) {
          refuse(e.code(), {}, e.sentence(), remedy(name), e.place());
        }
      }

  // a row of these laws is used when one of its values is there
  if (rows_may_have_gaps() && m_.response) {
    std::vector<const std::vector<double>*> values;
    for (const std::string& name : m_.response->columns) {
      if (!data_->has_column(name) || data_->kind(name) != column_kind::numeric) return;
      if (!attempt({"response"}, [&] { values.push_back(&numbers(name)); })) return;
    }
    for (const response_description& one : m_.response->responses) {
      if (one.columns.size() != 2) continue;
      faulty_rows half;
      if (!attempt({"response"}, [&] {
            const std::vector<double>&a = numbers(one.columns[0]), &b = numbers(one.columns[1]);
            for (const std::int64_t row : kept_)
              if (const auto i = static_cast<std::size_t>(row); std::isnan(a[i]) != std::isnan(b[i])) half.add(row);
          }))
        return;
      if (half.count > 0)
        refuse(model_error_code::missing_value, {"response"},
               "one of the two columns of " + quoted(one.columns[0]) + " is missing" + half.text(),
               "Give both, or neither where it was not observed", {.column = one.columns[0], .row = half.first + 1});
    }
    faulty_rows empty;
    std::erase_if(kept_, [&](std::int64_t row) {
      const bool none = std::ranges::all_of(values, [&](const auto* v) { return std::isnan((*v)[static_cast<std::size_t>(row)]); });
      if (none) empty.add(row);
      return none;
    });
    if (missing_ == missing_rule::refuse && empty.count > 0)
      refuse(model_error_code::missing_value, {"response"}, "every value is missing" + empty.text(),
             "Remove the rows without a response, or fit with `missing = drop_rows`", {.row = empty.first + 1});
  }
  // half a response, one of the two ends of an interval, is a missing value like the others; no response at all is not
  if (goes_on_without_response() && m_.response) {
    const std::vector<std::string>& names = m_.response->columns;
    if (!std::ranges::all_of(names, [&](const std::string& name) {
          return data_->has_column(name) && data_->kind(name) == column_kind::numeric &&
                 attempt({"response"}, [&] { (void)numbers(name); });
        }))
      return;
    faulty_rows half;
    std::erase_if(kept_, [&](std::int64_t row) {
      const bool some = std::ranges::any_of(
          names, [&](const std::string& name) { return std::isnan(numbers(name)[static_cast<std::size_t>(row)]); });
      if (!some || lacks_response(row)) return false;
      half.add(row);
      return true;
    });
    if (missing_ != missing_rule::drop_rows && half.count > 0)
      refuse(model_error_code::missing_value, {"response"},
             "one of the two columns of the response is missing" + half.text(),
             "Give both, or neither for a row without a response", {.row = half.first + 1});
    if (!kept_.empty() && std::ranges::all_of(kept_, [&](std::int64_t row) { return lacks_response(row); })) {
      refuse(model_error_code::missing_value, {"response"}, "no row has a response");
      kept_.clear();
      return;
    }
  }
  if (kept_.empty() && missing_ != missing_rule::refuse)
    refuse(model_error_code::missing_value, {}, "no row is left after those with missing values are dropped");
}

// A recursion or a chain moves from a row to the next one of its series: a row dropped between two others would join two
// rows that do not follow each other.
void model_check::check_gaps() {
  if (missing_ == missing_rule::refuse || kept_.size() == static_cast<std::size_t>(data_->rows())) return;
  std::vector<char> kept(static_cast<std::size_t>(data_->rows()), 0);
  for (const std::int64_t i : kept_) kept[static_cast<std::size_t>(i)] = 1;
  for (const auto& [order, series] : orders_) {
    attempt({}, [&, &order = order, &series = series] {
      const std::vector<double>& position = numbers(order);
      const std::vector<double>* code = series.empty() ? nullptr : &numbers(series);
      std::map<double, std::pair<double, double>> range;  // by series: the first and the last position kept
      const auto of = [&](std::size_t i) { return code ? (*code)[i] : 0.0; };
      for (const std::int64_t row : kept_) {
        const auto i = static_cast<std::size_t>(row);
        const auto [at, added] = range.try_emplace(of(i), position[i], position[i]);
        if (!added) at->second = {std::min(at->second.first, position[i]), std::max(at->second.second, position[i])};
      }
      faulty_rows inside;
      bool responses = false;  // one of them lacks its response
      for (std::size_t i = 0; i < kept.size(); ++i) {
        if (kept[i]) continue;
        const bool placed = !std::isnan(position[i]) && !std::isnan(of(i));
        const auto at = placed ? range.find(of(i)) : range.end();
        // a row without a position could be anywhere
        if (!placed || (at != range.end() && at->second.first < position[i] && position[i] < at->second.second)) {
          inside.add(static_cast<std::int64_t>(i));
          responses = responses || (with_recursion_ && m_.response && lacks_response(static_cast<std::int64_t>(i)));
        }
      }
      if (inside.count > 0)
        refuse(model_error_code::missing_value, {},
               "a value is missing" + inside.text() + ", which lies inside a series ordered by " + quoted(order) +
                   ": dropping it would join two rows that do not follow each other",
               std::string("Give the missing values, or cut the series there") +
                   (responses && !goes_on_without_response()
                        ? "; a missing response can also be kept, with `zero_score_if_missing` in the recursion"
                        : ""),
               {.column = order, .row = inside.first + 1});
    });
  }
}

void model_check::check_finite() {
  std::set<std::string> apart;  // the columns of the response, which have checks of their own
  if (m_.response) {
    apart.insert(m_.response->columns.begin(), m_.response->columns.end());
    for (const response_description& one : m_.response->responses) apart.insert(one.columns.begin(), one.columns.end());
    apart.insert(m_.response->entry_column);
    apart.insert(m_.response->exit_column);
    for (const auto& [name, column] : m_.response->fields) apart.insert(column);
  }
  for (const std::string& name : columns_) {
    const column_kind kind = data_->kind(name);
    if (kind == column_kind::factor || apart.contains(name)) continue;
    attempt({}, [&] {
      faulty_rows infinite;
      if (kind == column_kind::sparse_matrix) {
        const sparse_rows s = data_->read_sparse_rows(name);
        for (const std::int64_t row : kept_) {
          const auto i = static_cast<std::size_t>(row);
          for (std::int64_t e = s.offsets[i]; e < s.offsets[i + 1]; ++e)
            if (!std::isfinite(s.values[static_cast<std::size_t>(e)])) {
              infinite.add(row);
              break;
            }
        }
      } else {
        const std::vector<double>& v = numbers(name);
        const auto width = static_cast<std::ptrdiff_t>(data_->width(name));
        for (const std::int64_t row : kept_) {
          const auto begin = v.begin() + row * width;
          if (!std::all_of(begin, begin + width, [](double x) { return std::isfinite(x); })) infinite.add(row);
        }
      }
      if (infinite.count > 0)
        refuse(model_error_code::invalid_number, {}, "column " + quoted(name) + " is infinite" + infinite.text(), {},
               {.column = name, .row = infinite.first + 1});
    });
  }
}

// ---------------------------------------------------------------- the response

void model_check::check_response_values() {
  const response_description& r = *m_.response;
  for (const auto& [field, column] : r.fields) {
    if (field != "size") continue;
    const std::vector<double>& size = numbers(column);
    faulty_rows bad;
    for (const std::int64_t i : kept_)
      if (const double n = size[static_cast<std::size_t>(i)]; !whole(n) || n < 0.0) bad.add(i);
    if (bad.count == 0) continue;
    refuse(model_error_code::invalid_number, {"response"},
           "`size` must be an integer from 0 on, and column " + quoted(column) + " is " +
               number_text(size[static_cast<std::size_t>(bad.first)]) + bad.text(),
           {}, {.column = column, .row = bad.first + 1});
    return;
  }
  if (entry_->vector) check_vector_response();
  else check_observed_values(r, entry_->name, values_[0], m_.distrib->atoms, {"response"});
}

void model_check::check_observed_values(const response_description& r, const std::string& law, const value_interval& values,
                                        const std::vector<atom_description>& atoms, const check_place& at) {
  const std::vector<double>& y = numbers(r.columns[0]);
  const std::vector<double>* second = r.columns.size() > 1 ? &numbers(r.columns[1]) : nullptr;
  const std::vector<double>* entry = r.entry_column.empty() ? nullptr : &numbers(r.entry_column);
  const std::vector<double>* exit = r.exit_column.empty() ? nullptr : &numbers(r.exit_column);
  const auto size_column = r.fields.find(distrib_catalogue().entry(law).support_upper_field);
  const std::vector<double>* size = size_column == r.fields.end() ? nullptr : &numbers(size_column->second);
  const bool censored = r.kind == response_kind::right_censored || r.kind == response_kind::left_censored;

  faulty_rows event, order, both, window, outside, unseen, at_time, none;
  for (const std::int64_t row : kept_) {
    const auto i = static_cast<std::size_t>(row);
    if (std::isnan(y[i]) || (second && std::isnan((*second)[i]))) continue;  // a row without this response
    double low = y[i], high = y[i];
    bool exact = true;
    if (censored) {
      if ((*second)[i] != 0.0 && (*second)[i] != 1.0) {
        event.add(row);
        continue;
      }
      exact = (*second)[i] == 1.0;
      if (!exact) (r.kind == response_kind::right_censored ? high : low) = r.kind == response_kind::right_censored ? infinity : -infinity;
    } else if (r.kind == response_kind::interval) {
      high = (*second)[i];
      exact = low == high;
    }
    if (low > high) {
      order.add(row);
      continue;
    }
    if (low == high && !exact) {  // censored at an infinite time
      both.add(row);
      continue;
    }
    const double from = entry ? (*entry)[i] : -infinity, to = exit ? (*exit)[i] : infinity;
    if (!(from < to)) {
      window.add(row);
      continue;
    }
    value_interval s = values;
    if (r.kind == response_kind::box_cox) s = {0.0, infinity};  // the law holds on the scale of the transform
    else if (r.kind == response_kind::yeo_johnson) s = {-infinity, infinity};
    if (size) s.upper = std::min(s.upper, (*size)[i]), s.with_upper = s.with_upper || s.upper == (*size)[i];
    if (exact) {
      if (!s.contains(low) && std::ranges::find(atoms, low, &atom_description::point) == atoms.end())
        outside.add(row);
      else if (!(from < low && low <= to))
        unseen.add(row);
      continue;
    }
    // a value that the interval, the window and the law have in common; one beyond a time is not the time itself
    const bool above = r.kind == response_kind::right_censored, below = r.kind == response_kind::left_censored;
    bool common = false;
    if (s.integers) {
      const double first = std::max({first_integer(s), above ? std::floor(low) + 1.0 : std::ceil(low), std::floor(from) + 1.0});
      const double last = std::min({last_integer(s), below ? std::ceil(high) - 1.0 : std::floor(high), std::floor(to)});
      common = first <= last;
    } else {
      common = std::max({low, s.lower, from}) < std::min({high, s.upper, to});
    }
    bool mass_at_time = false;
    for (const atom_description& a : atoms) {
      if (!(low <= a.point && a.point <= high && from < a.point && a.point <= to)) continue;
      ((above && a.point == low) || (below && a.point == high) ? mass_at_time : common) = true;
    }
    if (!common) (mass_at_time ? at_time : none).add(row);
  }

  const std::string column = "column " + quoted(r.columns[0]);
  const auto value = [&](const std::vector<double>& v, const faulty_rows& f) {
    return number_text(v[static_cast<std::size_t>(f.first)]);
  };
  const auto place = [&](const std::string& name, const faulty_rows& f) {
    return model_error_place{.column = name, .row = f.first + 1};
  };
  if (event.count > 0)
    refuse(model_error_code::invalid_number, at,
           "the event must be 0 or 1, and column " + quoted(r.columns[1]) + " is " + value(*second, event) + event.text(),
           {}, place(r.columns[1], event));
  if (order.count > 0)
    refuse(model_error_code::bounds_out_of_order, at,
           "the lower end of an interval is above the upper one, " + value(y, order) + " and " + value(*second, order) + "," +
               order.text(),
           {}, place(r.columns[0], order));
  if (both.count > 0)
    refuse(model_error_code::outside_support, at, column + " is " + value(y, both) + both.text() + ", which leaves no value",
           {}, place(r.columns[0], both));
  if (window.count > 0)
    refuse(model_error_code::bounds_out_of_order, at,
           "the entry is not below the exit, " + value(*entry, window) + " and " + value(*exit, window) + "," + window.text(),
           {}, place(r.entry_column, window));
  if (outside.count > 0) {
    const std::string number = value(y, outside);
    std::string why;
    if (r.kind == response_kind::box_cox) {
      why = "a Box-Cox transform takes numbers above 0";
    } else {
      why = "the values of " + quoted(law) + " are " + values.text();
      if (size) why += ", up to `size`, here " + value(*size, outside);
    }
    refuse(model_error_code::outside_support, at, column + " is " + number + outside.text() + ", and " + why, {},
           place(r.columns[0], outside));
  }
  if (unseen.count > 0) {
    const std::string from = entry ? "above " + value(*entry, unseen) : "";
    const std::string to = exit ? "up to " + value(*exit, unseen) : "";
    refuse(model_error_code::outside_support, at,
           column + " is " + value(y, unseen) + unseen.text() + ", and only values " + from +
               (entry && exit ? " and " : "") + to + " are observed there",
           {}, place(r.columns[0], unseen));
  }
  if (at_time.count > 0)
    refuse(model_error_code::outside_support, at,
           column + " is " + value(y, at_time) + at_time.text() + ", where the event is 0, and no value of " +
               quoted(law) + " is " + (r.kind == response_kind::right_censored ? "larger" : "smaller") +
               ": the point of mass is at the time itself",
           "Set the event to 1 where the value is the time itself", place(r.columns[0], at_time));
  if (none.count > 0)
    refuse(model_error_code::outside_support, at,
           "no value of " + quoted(law) + " agrees with what is observed" + none.text() + "; its values are " +
               values.text(),
           {}, place(r.columns[0], none));
}

bool model_check::margin_has_point(std::size_t k, double y) const {
  return entry_->takes_margins && k < m_.distrib->margins.size() &&
         std::ranges::find(m_.distrib->margins[k].atoms, y, &atom_description::point) != m_.distrib->margins[k].atoms.end();
}

// At most interval_response_limit responses of a copula in a row that are discrete, censored or at a point of mass. A
// response counts as the engine reads
// it: not where what is observed leaves out no value of its law.
void model_check::check_event_count() {
  const response_description& r = *m_.response;
  enum class state { unknown, exact, count, point, censored };
  struct column_ends {
    const std::vector<double>*first, *second;
    response_kind kind;
  };
  std::vector<column_ends> ends;
  for (std::size_t k = 0; k < r.columns.size(); ++k) {
    const response_kind kind = r.responses.empty() ? response_kind::columns : r.responses[k].kind;
    ends.push_back({&numbers(r.columns[k]), r.responses.empty() ? nullptr : &numbers(r.responses[k].columns.back()), kind});
  }
  const auto state_of = [&](std::size_t k, std::int64_t row) {
    const auto i = static_cast<std::size_t>(row);
    const value_interval& s = values_[k];
    double low = (*ends[k].first)[i], high = low;
    if (std::isnan(low) || (ends[k].second && std::isnan((*ends[k].second)[i]))) return state::unknown;
    const bool above = ends[k].kind == response_kind::right_censored, below = ends[k].kind == response_kind::left_censored;
    bool exact = !above && !below;
    if (ends[k].kind == response_kind::interval) high = (*ends[k].second)[i], exact = low == high;
    if ((above || below) && !(exact = (*ends[k].second)[i] == 1.0)) (above ? high : low) = above ? infinity : -infinity;
    if (exact) return s.integers ? state::count : margin_has_point(k, low) ? state::point : state::exact;
    const double first = !s.integers ? low : above ? std::floor(low) + 1.0 : std::ceil(low);
    const double last = !s.integers ? high : below ? std::ceil(high) - 1.0 : std::floor(high);
    bool whole_line = first <= (s.integers ? first_integer(s) : s.lower) && last >= (s.integers ? last_integer(s) : s.upper);
    for (const atom_description& a : m_.distrib->margins[k].atoms)  // a value beyond a time at a point leaves the point out
      whole_line = whole_line && low <= a.point && a.point <= high && !(above && low == a.point) &&
                   !(below && high == a.point);
    return whole_line ? state::unknown : state::censored;
  };
  faulty_rows many;
  std::vector<char> seen(r.columns.size(), 0);
  for (const std::int64_t row : kept_) {
    int events = 0;
    for (std::size_t k = 0; k < r.columns.size(); ++k) {
      const state now = state_of(k, row);
      if (now != state::unknown) seen[k] = 1;
      events += now != state::unknown && now != state::exact;
    }
    if (events > interval_response_limit) many.add(row);
  }
  for (std::size_t k = 0; k < r.columns.size(); ++k)
    if (!seen[k])
      refuse(model_error_code::not_identified, {"response"}, "no row has a value of the column " + quoted(r.columns[k]),
             "Leave the column out", {.column = r.columns[k]});
  if (many.count == 0) return;
  std::vector<std::string> names;
  bool censored = false, point = false;
  for (std::size_t k = 0; k < r.columns.size(); ++k) {
    const state now = state_of(k, many.first);
    if (now != state::unknown && now != state::exact) names.push_back(r.columns[k]);
    censored = censored || now == state::censored, point = point || now == state::point;
  }
  std::string listed;
  for (std::size_t j = 0; j < names.size(); ++j)
    listed += std::string(j == 0 ? "" : j + 1 == names.size() ? " and " : ", ") + quoted(names[j]);
  const int c = static_cast<int>(names.size());
  refuse(model_error_code::capacity_exceeded, {"response"},
         std::to_string(c) + (point      ? " responses are discrete, censored or at a point of mass, "
                              : censored ? " responses are discrete or censored, "
                                         : " discrete responses have a value, ") + listed +
             "," + many.text() + ", and " + quoted(entry_->name) + " takes at most " +
             std::to_string(interval_response_limit) + " in a row",
         censored || point ? "Leave out one of these columns"
                  : "Leave out one of these columns, or take a continuous law for one of them",
         {.row = many.first + 1, .capacity = exceeded_capacity("interval_responses", c, interval_response_limit)});
}

void model_check::check_vector_response() {
  const response_description& r = *m_.response;
  const check_place at{"response"};
  const auto check_categories = [&](const auto& chosen) {  // chosen(row, k): the row has choices of the category k
    for (std::size_t k = 0; k < coordinates_.size(); ++k)
      if (std::ranges::none_of(kept_, [&](std::int64_t i) { return chosen(static_cast<std::size_t>(i), k); }))
        return refuse(model_error_code::not_identified, at, "no row has the category " + quoted(coordinates_[k]),
                      "Leave it out: its probability would be estimated at zero",
                      {.column = r.columns[choices_ ? 0 : k], .level = choices_ ? coordinates_[k] : ""});
  };
  if (choices_) {
    const std::vector<double>& code = numbers(r.columns[0]);
    return check_categories([&](std::size_t i, std::size_t k) { return code[i] == static_cast<double>(k); });
  }
  if (!r.responses.empty()) {
    const std::size_t found = found_.size();
    for (std::size_t k = 0; k < r.responses.size(); ++k)
      check_observed_values(r.responses[k], m_.distrib->margins[k].name, values_[k], m_.distrib->margins[k].atoms,
                            {"response " + quoted(r.columns[k])});
    if (found_.size() == found) check_event_count();
    return;
  }
  bool inside = true;
  std::vector<const std::vector<double>*> y;
  for (std::size_t k = 0; k < r.columns.size(); ++k) {
    const std::string& column = r.columns[k];
    const std::vector<double>& v = *y.emplace_back(&numbers(column));
    if (missing_ == missing_rule::keep_observed &&
        std::ranges::all_of(kept_, [&](std::int64_t i) { return std::isnan(v[static_cast<std::size_t>(i)]); })) {
      refuse(model_error_code::not_identified, at, "no row has a value of the column " + quoted(column),
             "Leave the column out", {.column = column});
      inside = false;
      continue;
    }
    faulty_rows outside;
    for (const std::int64_t i : kept_) {
      const double x = v[static_cast<std::size_t>(i)];
      if (!std::isnan(x) && !values_[k].contains(x) && !margin_has_point(k, x))
        outside.add(i);  // missing only where the law allows it
    }
    if (outside.count == 0) continue;
    inside = false;
    const std::string law = entry_->takes_margins && k < m_.distrib->margins.size() ? m_.distrib->margins[k].name : entry_->name;
    refuse(model_error_code::outside_support, at,
           "column " + quoted(column) + " is " + number_text(v[static_cast<std::size_t>(outside.first)]) +
               outside.text() + ", and the values of " + quoted(law) + " are " + values_[k].text(),
           {}, {.column = column, .row = outside.first + 1});
  }
  if (entry_->takes_margins && inside) check_event_count();
  const bool counts = entry_->name == "multinomial";
  if (!inside || (!counts && entry_->name != "dirichlet")) return;
  const std::vector<double>* size = counts ? &numbers(r.fields.at("size")) : nullptr;
  const auto sum = [&](std::int64_t i) {
    double s = 0.0;
    for (const auto* v : y) s += (*v)[static_cast<std::size_t>(i)];
    return s;
  };
  // the multinomial law reads the number of trials of a row from its counts, so only this check can see a wrong total
  faulty_rows wrong;
  for (const std::int64_t i : kept_)
    if (counts ? sum(i) != (*size)[static_cast<std::size_t>(i)] : std::fabs(sum(i) - 1.0) > 1e-8) wrong.add(i);
  if (wrong.count > 0)
    refuse(model_error_code::outside_support, at,
           "the " + std::string(counts ? "counts" : "shares") + " sum to " + number_text(sum(wrong.first)) + wrong.text() +
               ", not to " + (counts ? "`size`, " + number_text((*size)[static_cast<std::size_t>(wrong.first)]) : "1"),
           {}, {.row = wrong.first + 1});
  else if (counts)
    check_categories([&](std::size_t i, std::size_t k) { return (*y[k])[i] > 0.0; });
}

void model_check::check_weights_column() {
  const std::vector<double>& w = numbers(m_.weights);
  faulty_rows negative;
  bool some = false;
  for (const std::int64_t i : kept_) {
    const double v = w[static_cast<std::size_t>(i)];
    if (v < 0.0) negative.add(i);
    some = some || v != 0.0;
  }
  if (negative.count > 0)
    refuse(model_error_code::invalid_number, {"weights"},
           "column " + quoted(m_.weights) + " is " + number_text(w[static_cast<std::size_t>(negative.first)]) +
               negative.text() + ", and a weight is not negative",
           {}, {.column = m_.weights, .row = negative.first + 1});
  if (!some)
    refuse(model_error_code::invalid_number, {"weights"}, "column " + quoted(m_.weights) + " is zero in every row", {},
           {.column = m_.weights});
}

// ---------------------------------------------------------------- columns of terms

void model_check::check_order_values(const std::string& order, const std::string& series, const check_place& at) {
  const std::vector<double>& position = numbers(order);
  const std::vector<double>* code = series.empty() ? nullptr : &numbers(series);
  std::map<std::pair<double, double>, std::int64_t> seen;
  for (const std::int64_t row : kept_) {
    const auto i = static_cast<std::size_t>(row);
    const auto [other, added] = seen.try_emplace({code ? (*code)[i] : 0.0, position[i]}, row);
    if (added) continue;
    std::string where, remedy;
    if (code)
      where = " in the series " + quoted(data_->labels(series)[static_cast<std::size_t>((*code)[i])]);
    else
      remedy = "Give `series` if the data have several series";
    return refuse(model_error_code::repeated_position, at,
                  "the rows " + std::to_string(other->second + 1) + " and " + std::to_string(row + 1) +
                      " have the same value of " + quoted(order) + ", " + number_text(position[i]) + where,
                  remedy, {.column = order, .row = row + 1});
  }
}

void model_check::check_constant_within(const std::string& column, const std::string& grouping, const check_place& at) {
  if (data_->kind(grouping) != column_kind::factor) return;  // refused where it is read as a grouping
  const std::vector<double>&v = numbers(column), &level = numbers(grouping);
  const auto width = static_cast<std::size_t>(data_->width(column));
  std::map<double, std::size_t> first;
  for (const std::int64_t row : kept_) {
    const auto i = static_cast<std::size_t>(row);
    const std::size_t other = first.try_emplace(level[i], i).first->second;
    for (std::size_t j = 0; j < width; ++j) {
      const double a = v[other * width + j], b = v[i * width + j];
      if (a == b) continue;
      const auto text = [&](double x) {
        return data_->kind(column) == column_kind::factor ? quoted(data_->labels(column)[static_cast<std::size_t>(x)])
                                                          : number_text(x);
      };
      const std::string& label = data_->labels(grouping)[static_cast<std::size_t>(level[i])];
      return refuse(model_error_code::not_constant_in_level, at,
                    "column " + quoted(column) + " must have one value in each level of " + quoted(grouping) +
                        ", and in the level " + quoted(label) + " it is " + text(a) + " at row " + std::to_string(other + 1) +
                        " and " + text(b) + " at row " + std::to_string(row + 1),
                    {}, {.column = column, .level = label, .row = row + 1});
    }
  }
}

void model_check::check_varies(const std::string& column, const check_place& at, const std::string& why) {
  const std::vector<double>& v = numbers(column);
  const double first = v[static_cast<std::size_t>(kept_.front())];
  if (std::ranges::all_of(kept_, [&](std::int64_t i) { return v[static_cast<std::size_t>(i)] == first; }))
    refuse(model_error_code::not_identified, at,
           "column " + quoted(column) + " is " + number_text(first) + " in every row: " + why, {}, {.column = column});
}

void model_check::check_in_range(const std::string& column, const value_range& range, const check_place& at) {
  const std::vector<double>& v = numbers(column);
  faulty_rows outside;
  for (const std::int64_t i : kept_) {
    const double x = v[static_cast<std::size_t>(i)];
    if ((range.from && x < *range.from) || (range.to && x > *range.to)) outside.add(i);
  }
  if (outside.count > 0)
    refuse(model_error_code::invalid_number, at,
           "column " + quoted(column) + " is " + number_text(v[static_cast<std::size_t>(outside.first)]) + outside.text() +
               ", outside the `range` of the basis, " +
               (!range.to     ? "which starts at " + number_text(*range.from)
                : !range.from ? "which ends at " + number_text(*range.to)
                              : "from " + number_text(*range.from) + " to " + number_text(*range.to)),
           "Give a `range` that holds the data", {.column = column, .row = outside.first + 1});
}

}  // namespace laplace::model::detail_validate
