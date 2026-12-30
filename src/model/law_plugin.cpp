// Loading a library of compiled laws: see include/laplace/model/law_plugin.hpp.
#include <laplace/model/law_plugin.hpp>

#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/model_error.hpp>

#include "law_plugin_entry.hpp"
#include "law_plugin_messages.hpp"
#include "law_plugin_threads.hpp"
#include "name_list.hpp"
#include "open_library.hpp"

#include <Kokkos_Core.hpp>

#include <set>
#include <utility>

namespace laplace::model {
namespace {

using detail_names::quoted;
using detail_plugin::how_to_make;
using detail_plugin::not_loaded;
using detail_plugin::path_text;

struct open_plugin {
  void* library;
  loaded_law_plugin answer;
  detail_plugin::threads_function threads;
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

const char* const rebuild_remedy =
    "Build it again with the headers, the compiler and the Kokkos of this program, by the CMake target "
    "laplace_law_plugin";

void check_build(const std::string& file, const std::vector<law_library_property>& properties) {
  const auto side = [](const std::string& name, const std::string& value) {
    return value.empty() ? "nothing named " + name : quoted(name + ": " + value);
  };
  for (const law_library_property& p : properties)
    if (p.in_library != p.in_program)
      throw model_error(model_error_code::incompatible_library, {},
                        file + " was built for another program: it has " + side(p.name, p.in_library) +
                            ", and this program has " + side(p.name, p.in_program),
                        rebuild_remedy);
  throw model_error(model_error_code::incompatible_library, {},
                    file + " was built for another program: its build lines are in another order", rebuild_remedy);
}

}  // namespace

void detail_plugin::change_law_library_threads(int now, int threads) {
  std::string error, unused;
  const std::vector<open_plugin>& all = open_plugins();
  for (std::size_t i = 0; i < all.size(); ++i) {
    if (all[i].threads(threads, &error)) continue;
    while (i-- > 0) all[i].threads(now, &unused);
    throw model_error(model_error_code::not_applicable, {},
                      "a library of compiled laws did not change its number of threads: " + error);
  }
}

loaded_law_plugin load_law_plugin(const std::filesystem::path& file) {
  if (!Kokkos::is_initialized() || Kokkos::is_finalized())
    not_loaded("a library of compiled laws is loaded while Kokkos runs, and it is not running",
               "Start Kokkos first");
  const law_library_description read = read_law_library(file);
  const std::filesystem::path& full = read.file;
  const std::string name = path_text(full);
  if (!read.matches_this_program) check_build(name, read.build);

  std::string error;
  library_holder holder{detail_plugin::open_library(full, error)};
  if (holder.library == nullptr) not_loaded(name + " cannot be loaded: " + error);
  for (const open_plugin& p : open_plugins())
    if (p.library == holder.library) return p.answer;

  const auto build = holder.function<detail_plugin::build_function>("laplace_law_plugin_build");
  if (build == nullptr) not_loaded(name + " is not a library of compiled laws", how_to_make);
  if (build() != detail_plugin::build_text())
    throw model_error(model_error_code::incompatible_library, {},
                      name + " says of itself another build than the text in its file", rebuild_remedy);
  const auto laws = holder.function<detail_plugin::laws_function>("laplace_law_plugin_laws");
  const auto start = holder.function<detail_plugin::start_function>("laplace_law_plugin_start");
  const auto stop = holder.function<detail_plugin::stop_function>("laplace_law_plugin_stop");
  if (laws == nullptr || start == nullptr || stop == nullptr)
    not_loaded(name + " is not a library of compiled laws", how_to_make);
  const auto threads = holder.function<detail_plugin::threads_function>("laplace_law_plugin_threads");
  if (threads == nullptr)  // with a number of its own its kernels would write beyond the memory of the program
    throw model_error(model_error_code::incompatible_library, {},
                      name + " was built by an earlier version, whose number of threads cannot change", rebuild_remedy);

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
  open_plugins().push_back({library, answer, threads});
  return answer;
}

std::vector<law_check_row> check_law_library(const std::filesystem::path& file, const law_check_step& step) {
  std::set<const checkable_law*> known;  // those of other libraries
  const auto each_check = [](const auto& use) {
    for (const std::string& name : distrib_catalogue().names())
      for (const distrib_compiled_form& form : distrib_catalogue().entry(name).forms)
        if (form.check && use(name, *form.check)) break;  // one check for each name
  };
  each_check([&](const std::string&, const checkable_law& law) { return known.insert(&law), false; });
  const loaded_law_plugin loaded = load_law_plugin(file);
  std::vector<law_check_row> rows;
  each_check([&](const std::string& name, const checkable_law& law) {
    if (known.contains(&law)) return false;
    const std::vector<law_check_row> of_law = check_law(name, law, step);
    rows.insert(rows.end(), of_law.begin(), of_law.end());
    return true;
  });
  if (rows.empty())
    throw model_error(model_error_code::not_applicable, {},
                      path_text(loaded.file) + " has no law to check: it was compiled without the checks, or it was loaded before",
                      "Compile it with the macro LAPLACE_CHECK_LAWS and check it in a new process");
  return rows;
}

}  // namespace laplace::model
