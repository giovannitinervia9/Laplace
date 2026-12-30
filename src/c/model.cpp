// A model of the C interface: checked and fitted.
#include "call_guard.hpp"
#include "handles.hpp"
#include "tables.hpp"
#include "../model/coefficient_names.hpp"
#include "../model/plan_tables.hpp"

#include <laplace/model/description.hpp>
#include <laplace/model/fit.hpp>
#include <laplace/model/model_plan.hpp>
#include <laplace/model/save_fit.hpp>
#include <laplace/model/validate.hpp>

#include <cstddef>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

namespace lm = laplace::model;
using namespace laplace::c_interface;

std::filesystem::path path_of(const char* utf8) { return reinterpret_cast<const char8_t*>(utf8); }

lm::fit_options options_of(const char* text) { return lm::fit_options_from_text(text ? text : ""); }

}  // namespace

int laplace_check(const char* description, const laplace_data* data, const char* options, laplace_tables** out) {
  static constexpr const char* f = "laplace_check";
  if (out) *out = nullptr;
  return guarded([&] {
    laplace_tables*& answer = required(out, f, "out");
    const lm::model_description model = lm::description_from_text(&required(description, f, "description"));
    const lm::fit_options chosen = options_of(options);
    std::vector<named_table> tables;
    if (!data) {
      lm::validate(model);
    } else {
      const computing hold(f);
      const lm::model_plan plan = lm::check(model, data->table, chosen);
      for (const auto& [name, table] : lm::detail_tables::plan_tables(plan)) tables.push_back(table_of(name, table));
      tables.push_back(table_of("coefficients", lm::detail_tables::coefficient_names(model, data->table, plan)));
    }
    answer = finish_tables(std::move(tables));
  });
}

int laplace_units_to_compile(const char* description, laplace_tables** out) {
  static constexpr const char* f = "laplace_units_to_compile";
  if (out) *out = nullptr;
  return guarded([&] {
    laplace_tables*& answer = required(out, f, "out");
    const lm::model_description model = lm::description_from_text(&required(description, f, "description"));
    std::vector<lm::result_column> columns{{"unit", lm::units_to_compile(model)}};
    answer = finish_tables({table_of("units", lm::result_table(std::move(columns)))});
  });
}

int laplace_fit(const char* description, const laplace_data* data, const char* options,
                laplace_progress_function progress, void* user, laplace_fitted** out) {
  static constexpr const char* f = "laplace_fit";
  if (out) *out = nullptr;
  return guarded([&] {
    laplace_fitted*& answer = required(out, f, "out");
    const lm::model_description model = lm::description_from_text(&required(description, f, "description"));
    const lm::data_table& table = required(data, f, "data").table;
    const lm::fit_options chosen = options_of(options);
    bool stopped = false;
    lm::fit_progress_callback tell;
    if (progress)
      tell = [&](const lm::fit_progress& p) {
        const bool one = p.selection_fits == 0;  // no candidate values
        const laplace_progress now = progress_of(p, one ? 1 : int(p.selection_fit), one ? 1 : int(p.selection_fits));
        stopped = progress(&now, user) != 0;
        return stopped ? lm::fit_request::stop : lm::fit_request::proceed;
      };
    const computing hold(f);
    try {
      answer = new laplace_fitted{lm::fit(model, table, chosen, tell)};
    } catch (const lm::model_error&) {  // stopped before a candidate was chosen: there is no fit to give
      if (!stopped) throw;
      throw call_error(LAPLACE_STOPPED, "laplace_fit: stopped by the progress function before the choice among the candidate values");
    }
  });
}

int laplace_fitted_to_bytes(const laplace_fitted* fit, void* bytes, int64_t capacity, int64_t* size) {
  static constexpr const char* f = "laplace_fitted_to_bytes";
  if (size) *size = 0;
  return guarded([&] {
    int64_t& count = required(size, f, "size");
    const std::vector<std::byte> found = lm::fitted_model_to_bytes(required(fit, f, "fit").fit);
    count = static_cast<int64_t>(found.size());
    if (!bytes) return;
    if (capacity < count)
      refuse_argument(f, "`capacity` is " + std::to_string(capacity) + ", and the fitted model takes " + std::to_string(count) +
                             " bytes");
    std::memcpy(bytes, found.data(), found.size());
  });
}

int laplace_fitted_from_bytes(const void* bytes, int64_t size, laplace_fitted** out) {
  static constexpr const char* f = "laplace_fitted_from_bytes";
  if (out) *out = nullptr;
  return guarded([&] {
    laplace_fitted*& answer = required(out, f, "out");
    const auto* from = static_cast<const std::byte*>(bytes);
    required(from, f, "bytes");
    if (size < 0) refuse_argument(f, "`size` is " + std::to_string(size) + ", and must not be negative");
    answer = new laplace_fitted{lm::fitted_model_from_bytes({from, static_cast<std::size_t>(size)})};
  });
}

int laplace_fitted_save(const laplace_fitted* fit, const char* file) {
  static constexpr const char* f = "laplace_fitted_save";
  return guarded([&] { lm::save_fitted_model(required(fit, f, "fit").fit, path_of(&required(file, f, "file"))); });
}

int laplace_fitted_load(const char* file, laplace_fitted** out) {
  static constexpr const char* f = "laplace_fitted_load";
  if (out) *out = nullptr;
  return guarded([&] {
    laplace_fitted*& answer = required(out, f, "out");
    answer = new laplace_fitted{lm::load_fitted_model(path_of(&required(file, f, "file")))};
  });
}

void laplace_fitted_free(laplace_fitted* fit) { delete fit; }
