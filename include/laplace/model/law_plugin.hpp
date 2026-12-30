// Compiled forms of laws from a second shared library, loaded while the program runs. Loading makes the library's code
// run: only the file that the caller names is opened. In the CMake target Laplace::law_plugins.
#pragma once

#include <laplace/model/check_law.hpp>

#include <filesystem>
#include <string>
#include <vector>

namespace laplace::model {

/// \ingroup model_law_plugins
/// \brief What a library added to the catalogue of the program.
struct loaded_law_plugin {
  std::filesystem::path file;        ///< the file, as an absolute path
  std::vector<std::string> laws;     ///< the laws that the catalogue did not have
  std::vector<std::string> entered;  ///< the compiled forms, one sentence each
};

/// \ingroup model_law_plugins
/// \brief One build property of a library of compiled laws, beside that of this program.
struct law_library_property {
  std::string name;        ///< for example `compiler`
  std::string in_library;  ///< its value in the library; empty: the library does not say it
  std::string in_program;  ///< its value in this program; empty: this program does not have it
};

/// \ingroup model_law_plugins
/// \brief What a library of compiled laws holds, read from its file without loading it.
struct law_library_description {
  std::filesystem::path file;               ///< the file, as an absolute path
  std::vector<law_library_property> build;  ///< how it was built, in the order in which the library says it
  /// Its compiled forms in alphabetical order: the name of a unit, or what a macro of register_law.hpp was given.
  std::vector<std::string> forms;
  bool matches_this_program = false;        ///< all of `build` is equal, so load_law_plugin() does not refuse it for its build
};

/// \ingroup model_law_plugins
/// \brief Reads the build description and compiled forms of a library of compiled laws from its file.
///
/// Reads the bytes of the file and runs nothing of it. Kokkos need not be running. A library built for another program
/// is an answer and not an error. A form entered by a call of `enter_law()`, `enter_law_form()` or `enter_copula_form()`
/// is not listed.
/// \param file The path of the library. A relative one starts from the current directory; no other directory is searched.
/// \return What the file says of its build and forms.
/// \throw laplace::model::model_error With code `library_not_loaded` when there is no such file, when it cannot be read
/// or is larger than 1 GiB, and when it holds no description of a library of compiled laws.
law_library_description read_law_library(const std::filesystem::path& file);

/// \ingroup model_law_plugins
/// \brief Loads a library of compiled laws and enters its forms in distrib_catalogue().
///
/// The library is one that the CMake function `laplace_add_law_plugin()` or the target `laplace_law_plugin` made, with the
/// headers, the compiler and the Kokkos of this program. Either all its forms are entered or none. A library that was
/// entered stays loaded until the program ends; loading its file again changes nothing and gives the first answer.
///
/// Kokkos must be initialized. The library has a Kokkos of its own, which is started here with as many threads and ends
/// with that of the program. Loading while another thread reads the catalogue is not safe.
/// \param file The path of the library. A relative one starts from the current directory; no other directory is searched.
/// \return What was entered.
/// \throw laplace::model::model_error With code `library_not_loaded` when Kokkos is not running, when there is no such file,
/// and when the file is not a library of compiled laws or enters nothing; with `incompatible_library` when it was built
/// otherwise than this program (such a library is refused before it is loaded, so that none of its code runs); as
/// distrib_registry::add_form() when the program has already one of its forms.
loaded_law_plugin load_law_plugin(const std::filesystem::path& file);

/// \ingroup model_law_plugins
/// \brief Loads a library of compiled laws and checks each of its laws by check_law().
///
/// The library must have been compiled with `LAPLACE_CHECK_LAWS` defined. A wrong law can stop the process or never return,
/// and a library that was loaded stays in memory: call it in a process of its own.
/// \param file The path of the library, as for load_law_plugin().
/// \param step Called with the name of each check before it is made.
/// \return One row for each check of each law.
/// \throw laplace::model::model_error As load_law_plugin() and check_law(); with code `not_applicable` when the library was
/// compiled without its checks, or was loaded before.
std::vector<law_check_row> check_law_library(const std::filesystem::path& file, const law_check_step& step = {});

/// \ingroup model_law_plugins
/// \brief The C++ source file of a unit, to be compiled in a library that load_law_plugin() loads.
///
/// It writes the units that `LAPLACE_LAW_UNITS` accepts, but for the kind `breakpoint`, which no library adds. The unit of a
/// hidden chain is one file here, and several in a build of Laplace.
/// \param unit The name, as law_unit_name() gives it.
/// \return The text of the file.
/// \throw laplace::model::model_error With code `unknown_name` when there is no such unit, `not_applicable` for the kind
/// `breakpoint`.
std::string law_unit_source(const std::string& unit);

}  // namespace laplace::model
