// Loading a library of compiled laws: see include/laplace/model/law_plugin.hpp.
#include <laplace/model/law_plugin.hpp>

#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/model_error.hpp>

#include "law_plugin_entry.hpp"
#include "name_list.hpp"
#include "open_library.hpp"

#include <Kokkos_Core.hpp>

#include <sstream>
#include <utility>

namespace laplace::model {
namespace {

using detail_names::quoted;

struct open_plugin {
  void* library;
  loaded_law_plugin answer;
};

std::vector<open_plugin>& open_plugins() {
  static std::vector<open_plugin> list;
  return list;
}

// gives the library back unless it is kept
struct library_holder {
  void* library;
  ~library_holder() {
    if (library != nullptr) detail_plugin::close_library(library);
  }
  template <class F>
  F function(const char* name) const {
    return reinterpret_cast<F>(detail_plugin::library_function(library, name));
  }
};

std::string path_text(const std::filesystem::path& file) {
  const std::u8string text = file.u8string();
  return quoted(std::string(text.begin(), text.end()));
}

[[noreturn]] void not_loaded(const std::string& sentence, std::string remedy = {}) {
  throw model_error(model_error_code::library_not_loaded, {}, sentence, std::move(remedy));
}

const char* const how_to_make = "Make the library with the CMake target laplace_law_plugin";

void check_build(const std::string& file, const std::string& theirs, const std::string& ours) {
  if (theirs == ours) return;
  std::istringstream a(theirs), b(ours);
  std::string in_library, in_program;
  while (in_library == in_program) {  // the texts differ, so one of the lines does
    if (!std::getline(a, in_library)) in_library = "an end of its description";
    if (!std::getline(b, in_program)) in_program = "nothing more";
  }
  throw model_error(model_error_code::incompatible_library, {},
                    file + " was built for another program: it has " + quoted(in_library) + ", and this program has " +
                        quoted(in_program),
                    "Build it again with the headers, the compiler and the Kokkos of this program, by the CMake target "
                    "laplace_law_plugin");
}

}  // namespace

loaded_law_plugin load_law_plugin(const std::filesystem::path& file) {
  if (!Kokkos::is_initialized() || Kokkos::is_finalized())
    not_loaded("a library of compiled laws is loaded while Kokkos runs, and it is not running",
               "Call Kokkos::initialize() first");
  std::error_code failure;
  const std::filesystem::path full = std::filesystem::absolute(file, failure).lexically_normal();
  const std::string name = path_text(full);
  if (failure || !std::filesystem::is_regular_file(full, failure)) not_loaded("there is no file " + name);

  std::string error;
  library_holder holder{detail_plugin::open_library(full, error)};
  if (holder.library == nullptr) not_loaded(name + " cannot be loaded: " + error);
  for (const open_plugin& p : open_plugins())
    if (p.library == holder.library) return p.answer;

  const auto build = holder.function<detail_plugin::build_function>("laplace_law_plugin_build");
  if (build == nullptr) not_loaded(name + " is not a library of compiled laws", how_to_make);
  check_build(name, build(), detail_plugin::build_text());
  const auto laws = holder.function<detail_plugin::laws_function>("laplace_law_plugin_laws");
  const auto start = holder.function<detail_plugin::start_function>("laplace_law_plugin_start");
  const auto stop = holder.function<detail_plugin::stop_function>("laplace_law_plugin_stop");
  if (laws == nullptr || start == nullptr || stop == nullptr)
    not_loaded(name + " is not a library of compiled laws", how_to_make);

  const auto& own = *static_cast<const distrib_registry*>(laws());
  distrib_registry& catalogue = distrib_catalogue();
  loaded_law_plugin answer{.file = full, .laws = own.names(), .entered = {}};
  {
    distrib_registry trial = catalogue;  // a refusal leaves the catalogue as it was; freed before the library is
    answer.entered = trial.add_all(own);
  }
  if (answer.entered.empty()) not_loaded(name + " has no compiled law", how_to_make);

  void* const library = std::exchange(holder.library, nullptr);  // its Kokkos starts: from here it stays
  if (!start(&catalogue, Kokkos::num_threads(), Kokkos::device_id(), &error))
    not_loaded("the Kokkos of " + name + " did not start: " + error);
  Kokkos::push_finalize_hook(stop);
  catalogue.add_all(own);
  open_plugins().push_back({library, answer});
  return answer;
}

}  // namespace laplace::model
