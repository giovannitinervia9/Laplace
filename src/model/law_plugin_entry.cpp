// The functions that a library of compiled laws exports (law_plugin_entry.hpp); compiled in each such library.
#include "law_plugin_entry.hpp"
#include "../process_end.hpp"

#include <laplace/model/distrib_catalogue.hpp>

#include <exception>

LAPLACE_LAW_LIBRARY_RECORD(laplace::model::detail_plugin::build_text())

LAPLACE_LAW_PLUGIN_EXPORT const char* laplace_law_plugin_build() {
  static const std::string text = laplace::model::detail_plugin::build_text();
  return text.c_str();
}

LAPLACE_LAW_PLUGIN_EXPORT const void* laplace_law_plugin_laws() {
  static const laplace::model::distrib_registry* const own = &laplace::model::distrib_catalogue();
  return own;
}

LAPLACE_LAW_PLUGIN_EXPORT bool laplace_law_plugin_start(void* catalogue, int threads, int device, std::string* error) try {
  if (!Kokkos::is_initialized()) {
    Kokkos::InitializationSettings settings;
    settings.set_num_threads(threads).set_disable_warnings(true);  // the program's Kokkos has given them
    if (device >= 0) settings.set_device_id(device);
    Kokkos::initialize(settings);
    // a program that never finalizes its Kokkos never calls laplace_law_plugin_stop()
    laplace::detail_process_end::keep_kokkos_instances();
  }
  laplace::model::detail_catalogue::use(*static_cast<laplace::model::distrib_registry*>(catalogue));
  return true;
} catch (const std::exception& e) {
  *error = e.what();
  return false;
}

LAPLACE_LAW_PLUGIN_EXPORT bool laplace_law_plugin_threads(int threads, std::string* error) try {
  if (Kokkos::num_threads() != threads) laplace::detail_process_end::change_host_threads(threads);
  return true;
} catch (const std::exception& e) {
  *error = e.what();
  return false;
}

LAPLACE_LAW_PLUGIN_EXPORT void laplace_law_plugin_stop() {
  if (!Kokkos::is_initialized()) return;
  laplace::detail_process_end::release_kokkos_instances();
  Kokkos::finalize();
}
