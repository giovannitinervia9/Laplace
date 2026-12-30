// The catalogue of laws, maps and formula functions as tables, and the libraries that add laws to it.
#include "call_guard.hpp"
#include "tables.hpp"
#include "../model/map_values.hpp"

#include <laplace/model/break_point_laws.hpp>
#include <laplace/model/compiled_forms.hpp>
#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/law_plugin.hpp>
#ifdef LAPLACE_C_HAS_FORMULA
#include <laplace/formula/compile_formula.hpp>
#endif

#include <algorithm>
#include <charconv>
#include <initializer_list>
#include <limits>
#include <optional>
#include <utility>

namespace {

namespace lm = laplace::model;
using laplace::c_interface::named_table;
using laplace::c_interface::table_column;

// A table that is written row by row.
struct writer {
  named_table table;
  std::size_t at = 0;
  writer(std::string name, std::initializer_list<const char*> columns) : table{std::move(name), {}} {
    for (const char* c : columns) table.columns.push_back({.name = c});
  }
  table_column& next() {
    table_column& c = table.columns[at];
    at = (at + 1) % table.columns.size();
    return c;
  }
  writer& operator<<(const std::string& v) {
    table_column& c = next();
    c.is_text = true;
    c.texts.push_back(v);
    return *this;
  }
  writer& operator<<(double v) {
    next().numbers.push_back(v);
    return *this;
  }
};

double number(const std::optional<int>& v) { return v ? double(*v) : std::numeric_limits<double>::quiet_NaN(); }

// `log`, or `lower_bounded(2)`
std::string map_text(const lm::map_description& map) {
  std::string s = map.name;
  for (std::size_t i = 0; i < map.numbers.size(); ++i) {
    char digits[32];
    const auto end = std::to_chars(digits, digits + sizeof digits, map.numbers[i]).ptr;
    s += (i ? ", " : "(") + std::string(digits, end);
  }
  return map.numbers.empty() ? s : s + ")";
}

std::string extent_text(lm::parameter_extent extent) {
  switch (extent) {
    case lm::parameter_extent::one: return "one";
    case lm::parameter_extent::per_coordinate: return "per_coordinate";
    case lm::parameter_extent::per_label: return "per_label";
  }
  return {};
}

std::vector<named_table> catalogue_tables() {
  writer laws("laws", {"name", "values", "support_lower", "support_upper", "support_upper_field", "vector",
                       "takes_structure", "takes_margins", "has_start_value", "has_expected_info",
                       "value_continuous_order"});
  writer parameters("parameters", {"law", "name", "lower", "upper", "circular", "default_link", "location", "extent",
                                   "continuous_order", "meaning", "other_links"});
  writer fields("data_fields", {"law", "name", "meaning"});
  writer forms("forms", {"law", "form", "serves", "unit", "cpu", "gpu"});
  writer maps("maps", {"name", "numbers", "lower", "upper"});
  writer functions("formula_functions", {"name"});
  for (const std::string& name : lm::distrib_catalogue().names()) {
    const lm::distrib_catalogue_entry& e = lm::distrib_catalogue().entry(name);
    laws << name << std::string(e.kind == lm::distrib_value_kind::continuous ? "continuous" : "discrete") << e.support_lower
         << e.support_upper << e.support_upper_field << e.vector << e.takes_structure << e.takes_margins
         << e.has_start_value << e.has_expected_info << number(e.value_continuous_order);
    for (const lm::distrib_parameter& p : e.parameters) {
      // as own_scale in src/model/plan_counts.cpp
      const bool own_scale =
          p.default_link.name == "alr" || name == "ordinal" || (e.vector && !p.location && p.extent != lm::parameter_extent::one);
      parameters << name << p.name << p.lower << p.upper << p.circular << map_text(p.default_link) << p.location
                 << extent_text(p.extent) << number(p.continuous_order) << p.meaning << !own_scale;
    }
    for (const lm::distrib_data_field& d : e.data_fields) fields << name << d.name << d.meaning;
    for (const lm::distrib_compiled_form& form : e.forms) {
      const auto runs_on = [&](lm::compute_device device) {
        return std::find(form.devices.begin(), form.devices.end(), device) != form.devices.end();
      };
      forms << name << lm::form_text(form.form) << laplace::engine::law_capabilities_text(form.capabilities)
            << lm::law_unit_name(name, form.form, form.capabilities) << runs_on(lm::compute_device::cpu)
            << runs_on(lm::compute_device::gpu);
    }
  }
  const bool gpu = laplace_device() == LAPLACE_GPU;
  for (const std::string& name : lm::break_point_laws())
    forms << name << name << std::string("break_points") << name + "-breakpoint" << !gpu << gpu;
  for (const auto& [name, count] : lm::detail_maps::map_table()) {
    const std::vector<double> missing(static_cast<std::size_t>(count), std::numeric_limits<double>::quiet_NaN());
    const auto [lower, upper] = lm::detail_maps::map_domain({name, missing});
    maps << name << double(count) << lower << upper;
  }
#ifdef LAPLACE_C_HAS_FORMULA
  for (const std::string& name : laplace::formula::formula_function_names()) functions << name;
#endif
  // a column without rows has not been told that it holds texts
  for (named_table* t : {&fields.table, &forms.table, &functions.table})
    for (table_column& c : t->columns)
      if (t->rows() == 0) c.is_text = c.name != "cpu" && c.name != "gpu";
  return {std::move(laws.table), std::move(parameters.table), std::move(fields.table),
          std::move(forms.table), std::move(maps.table), std::move(functions.table)};
}

}  // namespace

int laplace_catalogue(laplace_tables** out) {
  if (out) *out = nullptr;
  return laplace::c_interface::guarded([&] {
    laplace::c_interface::required(out, "laplace_catalogue", "out") =
        laplace::c_interface::finish_tables(catalogue_tables());
  });
}

int laplace_load_laws(const char* file, laplace_tables** out) {
  if (out) *out = nullptr;
  return laplace::c_interface::guarded([&] {
    const char& path = laplace::c_interface::required(file, "laplace_load_laws", "file");
    const laplace::c_interface::computing hold("laplace_load_laws");
    const lm::loaded_law_plugin loaded = lm::load_law_plugin(reinterpret_cast<const char8_t*>(&path));
    if (!out) return;
    writer forms("forms", {"text"});
    for (const std::string& form : loaded.entered) forms << form;
    *out = laplace::c_interface::finish_tables({std::move(forms.table)});
  });
}

int laplace_read_law_library(const char* file, laplace_tables** out) {
  if (out) *out = nullptr;
  return laplace::c_interface::guarded([&] {
    const char& path = laplace::c_interface::required(file, "laplace_read_law_library", "file");
    laplace_tables*& result = laplace::c_interface::required(out, "laplace_read_law_library", "out");
    const lm::law_library_description laws = lm::read_law_library(reinterpret_cast<const char8_t*>(&path));
    writer library("library", {"file", "matches"}), build("build", {"name", "in_library", "in_program"});
    writer forms("forms", {"form"});
    const std::u8string absolute = laws.file.u8string();
    library << std::string(absolute.begin(), absolute.end()) << laws.matches_this_program;
    for (const lm::law_library_property& p : laws.build) build << p.name << p.in_library << p.in_program;
    forms.table.columns[0].is_text = true;  // a library may have none
    for (const std::string& form : laws.forms) forms << form;
    result = laplace::c_interface::finish_tables({std::move(library.table), std::move(build.table), std::move(forms.table)});
  });
}

int laplace_check_law_library(const char* file, laplace_law_check_function step, void* user, laplace_tables** out) {
  if (out) *out = nullptr;
  return laplace::c_interface::guarded([&] {
    const char& path = laplace::c_interface::required(file, "laplace_check_law_library", "file");
    const laplace::c_interface::computing hold("laplace_check_law_library");
    writer checks("checks", {"law", "check", "passed", "reason"});
    for (const lm::law_check_row& row : lm::check_law_library(reinterpret_cast<const char8_t*>(&path), [&](const std::string& check) {
           if (step) step(check.c_str(), user);
         }))
      checks << row.law << row.check << row.passed << row.reason;
    if (out) *out = laplace::c_interface::finish_tables({std::move(checks.table)});
  });
}

int laplace_law_unit_source(const char* unit, laplace_tables** out) {
  if (out) *out = nullptr;
  return laplace::c_interface::guarded([&] {
    const std::string name = &laplace::c_interface::required(unit, "laplace_law_unit_source", "unit");
    laplace_tables*& result = laplace::c_interface::required(out, "laplace_law_unit_source", "out");
    writer source("source", {"unit", "text"});
    source << name << lm::law_unit_source(name);
    result = laplace::c_interface::finish_tables({std::move(source.table)});
  });
}
