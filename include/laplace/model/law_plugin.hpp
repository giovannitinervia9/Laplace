// Compiled forms of laws from a second shared library, loaded while the program runs. Loading makes the library's code
// run: only the file that the caller names is opened. In the CMake target Laplace::law_plugins.
#pragma once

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
/// otherwise than this program; as distrib_registry::add_form() when the program has already one of its forms.
loaded_law_plugin load_law_plugin(const std::filesystem::path& file);

}  // namespace laplace::model
