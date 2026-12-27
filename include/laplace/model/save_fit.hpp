// A fitted model as bytes and as a file.
#pragma once

#include <cstddef>
#include <filesystem>
#include <span>
#include <vector>

#include <laplace/model/fitted_model.hpp>

namespace laplace::model {

/// \ingroup model_fits
/// \brief The bytes of a fitted model: everything that it holds, and no row of the data other than what its tables show.
///
/// Every number keeps its bits. The same fitted model gives the same bytes.
/// \param fit The fitted model.
/// \return The bytes, for fitted_model_from_bytes().
std::vector<std::byte> fitted_model_to_bytes(const fitted_model& fit);

/// \ingroup model_fits
/// \brief The fitted model of the bytes that fitted_model_to_bytes() gave.
///
/// The tables, the certificate, the covariances and the description need nothing else. `predict()` and the other functions that
/// compute with the law need its compiled form in the program, as after a fit.
/// \param bytes The bytes. They are not trusted: lengths, places and indices are checked.
/// \throw laplace::model::model_error With the code `invalid_file` for bytes that are not a fitted model, are incomplete or
///   contradict each other, and for a format other than the library's.
fitted_model fitted_model_from_bytes(std::span<const std::byte> bytes);

/// \ingroup model_fits
/// \brief Writes a fitted model to a file.
///
/// The bytes go to a second file beside it, `<file>.part`, which then takes the name: a file that was there is replaced by a
/// whole one or stays as it was.
/// \param fit The fitted model.
/// \param file The path. Its folder must exist.
/// \throw laplace::model::model_error With the code `invalid_file` if the file cannot be written.
void save_fitted_model(const fitted_model& fit, const std::filesystem::path& file);

/// \ingroup model_fits
/// \brief Reads the file that save_fitted_model() wrote.
/// \param file The path.
/// \throw laplace::model::model_error With the code `invalid_file` if the file cannot be read, and as
///   fitted_model_from_bytes().
fitted_model load_fitted_model(const std::filesystem::path& file);

}  // namespace laplace::model
