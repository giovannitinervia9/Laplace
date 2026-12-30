#' Compile missing distribs for a model
#'
#' Compiles and loads the distribs, or forms of a distrib, that `model` needs and that the compiled library of the package
#' does not yet have.
#' After compilation, \code{\link{laplace}} can fit the model.
#'
#' The compiled library of the package holds the distribs and forms that \code{\link{available_distribs}} lists.
#' When \code{\link{laplace}} or \code{\link{check_model}} reports that a distrib cannot be fitted, or cannot be used in the
#' way that the model asks, call `compile_distrib()` with the same `model` and `data`.
#' It generates the source code for each missing part, compiles it with the compiler `g++`, and loads each compiled
#' file into the current R session.
#' When no part is missing, nothing is compiled.
#' When the model has any other error, `compile_distrib()` stops with that error, as \code{\link{check_model}} does.
#' Some combinations of uses cannot be compiled together (for example \code{\link{truncated_distrib}} with `gas()`), and
#' break-points whose positions vary with a grouping are refused for a distrib that does not have them; both fail with an
#' error.
#'
#' Compilation takes one to four minutes and up to 2.1 GB of memory for each missing part, and a message reports this
#' before the compiler starts.
#' Compilation requires `g++` of the same major version that built the package library (on Windows, that of Rtools45).
#'
#' When `file` is `NULL`, each compiled file is written in `tools::R_user_dir("laplace", which = "data")`, or in the
#' folder from `options(laplace.distrib_folder = )`.
#' The package loads the compatible files in that folder automatically in every later R session, when the compiled library
#' starts at the first call to \code{\link{laplace}} or \code{\link{check_model}}.
#' After an update of the package, a file that was compiled for an earlier build may no longer match the library; it is
#' skipped without loading, and `compile_distrib()` compiles it again.
#' When `file` is given, the compiled file is written at that path so that it can be moved to another computer with the
#' same version of the package; load it in later sessions with \code{\link{load_distribs}}.
#'
#' @param model A model built by \code{\link{laplace_model}}.
#' @param data A data frame, or a named list of columns with the same number of rows, where a column may be a matrix.
#' @param file File path where the compiled file is written, or `NULL`. If `NULL` (the default), each file is written in
#'   the package data folder and loaded automatically in later sessions. Passing a path is refused when the model needs
#'   more than one compiled file.
#' @param compiler Path to the `g++` executable, or `NULL`. If `NULL` (the default), `compile_distrib()` searches
#'   `RTOOLS45_HOME`, `C:/rtools45`, and `PATH` for `g++` of the major version that built the library, and then `g++`. A
#'   compiler whose major version differs from the one that built the library is refused.
#'
#' @return A character vector of the normalized paths of the compiled files, invisibly; `character(0)` when no part was
#'   missing.
#' @seealso \code{\link{available_distribs}}, \code{\link{load_distribs}}, \code{\link{laplace}},
#'   \code{\link{check_model}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = waiting,
#'   distrib = gumbel_distrib(),
#'   formula = list(mu ~ 1 + eruptions)
#' )
#' compile_distrib(model = m, data = faithful)
#' laplace(model = m, data = faithful)
#' }
#' @export
compile_distrib <- function(model, data, file = NULL, compiler = NULL) {
  exact_arguments("compile_distrib")
  where <- "`compile_distrib()`"
  check_required(missing(model), "model", where)
  check_required(missing(data), "data", where)
  check_object(model, model_class, "model", where, "laplace_model()")
  one_text <- function(x) is.character(x) && length(x) == 1L && !is.na(x) && nzchar(x)
  if (!is.null(file) && !one_text(file)) {
    stop_laplace("invalid_value", "`file` must be the path of a file, one text.", where = where, argument = "file")
  }
  if (!is.null(compiler) && (!one_text(compiler) || !file.exists(compiler))) {
    stop_laplace("invalid_value", "`compiler` must be the path of `g++`.", where = where, argument = "compiler")
  }
  request <- fit_request(model = model, data = data, where = where)
  need_library()
  start_library(request$threads)
  refused <- tryCatch({
    check_request(request, where)
    NULL
  }, laplace_error_not_compiled = identity)
  missing_ones <- Filter(function(e) e$code == "not_compiled", refused$errors)
  units <- unique(vapply(missing_ones, function(e) toString(e$unit), ""))
  if (any(units == "" | endsWith(units, "-breakpoint"))) stop(refused)
  if (length(units) > 1L && !is.null(file)) {
    stop_laplace(
      "invalid_value", paste0("the model needs ", length(units), " files, and `file` is the name of one."), "Leave `file` out.", where, "file"
    )
  }
  made <- vapply(units, function(unit) {
    to <- if (is.null(file)) file.path(distrib_folder(), paste0(unit, .Platform$dynlib.ext)) else file
    compile_unit(unit, to, compiler, where)
    to <- normalizePath(to)
    from_library(.Call(C_load_laws, to), where)
    to
  }, "", USE.NAMES = FALSE)
  invisible(made)
}

# Where compile_distrib() writes, and start_library() reads.
distrib_folder <- function() getOption("laplace.distrib_folder", tools::R_user_dir("laplace", which = "data"))

# Compiles one unit of the library, in a folder beside the file to write, and gives the file its name only when it can be loaded.
compile_unit <- function(unit, to, compiler, where) {
  kit <- law_kit()
  if (!has_law_kit()) {
    stop_laplace(
      "library_not_found", "the files that are needed to compile a distrib are not in this copy of the package.",
      paste0("They must be in `", kit, "`."), where
    )
  }
  compiler <- checked_compiler(compiler, trimws(readLines(file.path(kit, "compiler_version"), n = 1L, warn = FALSE)), where)
  source <- from_library(.Call(C_law_unit_source, unit), where)$source$text
  dir.create(dirname(to), recursive = TRUE, showWarnings = FALSE)
  work <- tempfile("compile_", tmpdir = dirname(to))
  if (!dir.create(work, showWarnings = FALSE)) {
    stop_laplace("invalid_value", paste0("the folder `", dirname(to), "` cannot be written."), where = where)
  }
  on.exit(unlink(work, recursive = TRUE))
  writeBin(charToRaw(source), file.path(work, "law.cpp"))
  arguments <- readLines(file.path(kit, "compile_arguments"), warn = FALSE)
  arguments <- arguments[nzchar(arguments)]
  # g++ cannot open a path with letters outside the code page, which the short names of Windows do not have
  kit <- if (.Platform$OS.type == "windows") gsub("\\", "/", utils::shortPathName(normalizePath(kit)), fixed = TRUE) else normalizePath(kit)
  name <- paste0("law", .Platform$dynlib.ext)
  for (part in list(c("{kit}", kit), c("{source}", "law.cpp"), c("{output}", paste0("./", name)))) {
    arguments <- gsub(part[1L], part[2L], arguments, fixed = TRUE)
  }
  message("Compiling the distrib of this model: it takes one to four minutes and up to 2.1 GB of memory.")
  said <- run_compiler(compiler, arguments, work)
  made <- file.path(work, name)
  if (!file.exists(made)) {
    stop_laplace(
      "not_compiled", paste0("the compiler failed: ", paste(utils::tail(said, 5L), collapse = "\n  ")),
      "If it ran out of memory, close other programs and try again.", where
    )
  }
  if (!matching_build(made)) {
    stop_laplace("not_compiled", "the distrib was compiled, but it does not fit the library of this package.", "Install the package again.", where)
  }
  # another session may have made the same file in the meantime, and may be using it
  if (!suppressWarnings(file.rename(made, to)) && !(file.exists(to) && matching_build(to))) {
    stop_laplace("invalid_value", paste0("the file `", to, "` cannot be written."), where = where)
  }
}

# What the compiler needs, in a folder beside the library.
law_kit <- function() file.path(dirname(library_state$path), "law_kit")
has_law_kit <- function() !is.null(library_state$path) && file.exists(file.path(law_kit(), "compile_arguments"))

run_compiler <- function(compiler, arguments, folder) {
  old <- setwd(folder)
  path <- Sys.getenv("PATH")
  on.exit({
    setwd(old)
    Sys.setenv(PATH = path)
  })
  Sys.setenv(PATH = paste(dirname(compiler), path, sep = .Platform$path.sep))
  suppressWarnings(system2(compiler, shQuote(arguments, type = if (.Platform$OS.type == "windows") "cmd" else "sh"), stdout = TRUE, stderr = TRUE))
}

# The compiler that the user gives, that of Rtools45, or `g++`: its major version must be that of the library.
checked_compiler <- function(compiler, version, where) {
  remedy <- if (.Platform$OS.type == "windows") {
    "Install Rtools45, or give the path of its `g++.exe` in `compiler`."
  } else {
    paste0("Install `g++-", version, "`, and give its path in `compiler`.")
  }
  if (is.null(compiler)) {
    rtools <- c(Sys.getenv("RTOOLS45_HOME"), "C:/rtools45")
    found <- c(
      if (.Platform$OS.type == "windows") file.path(rtools[nzchar(rtools)], "x86_64-w64-mingw32.static.posix/bin/g++.exe"),
      Sys.which(c(paste0("g++-", version), "g++"))
    )
    compiler <- found[nzchar(found) & file.exists(found)][1L]
    if (is.na(compiler)) stop_laplace("library_not_found", "no `g++` was found on this computer.", remedy, where, "compiler")
  }
  compiler <- normalizePath(compiler, winslash = "/")
  major <- sub("[.].*$", "", compiler_version(compiler))
  if (!identical(major, version)) {
    stop_laplace(
      "invalid_value", paste0("the library of the package was built with g++ ", version, ", and `", compiler, "` is g++ ", major, "."), remedy, where, "compiler"
    )
  }
  compiler
}

compiler_version <- function(compiler) toString(suppressWarnings(system2(compiler, "-dumpversion", stdout = TRUE, stderr = FALSE))[1L])

# Whether a file holds distribs made for this library. None of its code runs.
matching_build <- function(file) {
  answer <- .Call(C_read_law_library, file)
  !inherits(answer, "library_errors") && isTRUE(as.logical(answer$library$matches[1L]))
}

# The distribs in files of their own that the package has beside the library, and those that compile_distrib() wrote, at the
# start of the library. Those made for another version of it are left alone.
load_compiled_laws <- function() {
  folders <- c(file.path(dirname(library_state$path), "distribs"), distrib_folder())
  files <- list.files(folders, pattern = paste0("\\", .Platform$dynlib.ext, "$"), full.names = TRUE)
  for (file in files) if (matching_build(file)) .Call(C_load_laws, normalizePath(file))
}
