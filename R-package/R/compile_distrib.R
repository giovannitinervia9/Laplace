#' Compile missing distribs for a model
#'
#' Compiles and loads the distribs, or forms of a distrib, that `model` needs and that the compiled library of the package
#' does not yet have.
#' After compilation, \code{\link{laplace}} can fit the model.
#'
#' The compiled library of the package holds the distribs and forms that \code{\link{available_distribs}} lists.
#' When \code{\link{laplace}} or \code{\link{check_model}} reports that a distrib cannot be fitted, or cannot be used in the
#' way that the model asks, call `compile_distrib()` with the same `model`.
#' \code{\link{laplace}} compiles what is missing by itself unless `compile = FALSE`. Call `compile_distrib()` to do it
#' beforehand or to write the file elsewhere.
#' It generates the source code for each missing part, compiles it with the compiler `g++`, and loads each compiled
#' file into the current R session.
#' When no part is missing, nothing is compiled.
#' When the model has any other error, `compile_distrib()` stops with that error, as \code{\link{check_model}} does.
#' Some combinations of uses cannot be compiled together, for example \code{\link{truncated_distrib}} with `gas()`.
#' Break-points whose positions vary with a grouping are refused for a distrib that does not have them. Both fail with
#' an error.
#'
#' Compilation takes one to four minutes and up to 2.1 GB of memory for each missing part, and a message reports this
#' before the compiler starts. A second message at the end reports the time that it took.
#' Compilation requires `g++` of the same major version that built the package library (on Windows, that of Rtools45).
#'
#' When `file` is `NULL`, each compiled file is written in `tools::R_user_dir("laplace", which = "data")`, or in the
#' folder from `options(laplace.distrib_folder = )`.
#' The package loads the compatible files in that folder automatically in every later R session, when the compiled library
#' starts at the first call to \code{\link{laplace}} or \code{\link{check_model}}.
#' After an update of the package, a file that was compiled for an earlier build may no longer match the library. It is
#' skipped without loading, and `compile_distrib()` compiles it again.
#' When `file` is given, the compiled file is written at that path so that it can be moved to another computer with the
#' same version of the package. Load it in later sessions with \code{\link{load_distribs}}.
#'
#' With `source`, the function compiles a distrib that you wrote in C++, without `model` and `data`.
#' The file includes the headers of Laplace that it needs and registers the distrib with its name. The pages
#' "Compiled forms of a law" and "Compiled laws from a library" of <https://giovannitinervia9.github.io/Laplace/> show how.
#' After the compilation, the functions of the distrib are compared with one another at a few values of its parameters.
#' The density must integrate to 1, each derivative must agree with differences of the function one order below, and the
#' cumulative function, the quantiles, the moments and the random draws must agree with the density.
#' The checks run in a separate R process, which is stopped after 10 minutes.
#' When a check fails, the error names it and no file is kept.
#' The checks use values away from the ends of each parameter's range, so an error that appears only there is not found.
#'
#' @param model A model built by \code{\link{laplace_model}}. It is refused when `source` is given.
#' @param data A data frame, or a named list of columns with the same number of rows, where a column may be a matrix, or
#'   `NULL` (the default). The compilation does not need the data. With `data`, the model is also checked as
#'   \code{\link{check_model}} does before anything is compiled. It is refused when `source` is given.
#' @param source Path of a C++ file with a distrib that you wrote, or `NULL` (the default) to compile what `model` needs.
#'   The compiled file takes the name of the C++ file unless `file` is given.
#' @param file File path where the compiled file is written, or `NULL`. If `NULL` (the default), each file is written in
#'   the package data folder and loaded automatically in later sessions. Passing a path is refused when the model needs
#'   more than one compiled file.
#' @param compiler Path to the `g++` executable, or `NULL`. If `NULL` (the default), `compile_distrib()` searches
#'   `RTOOLS45_HOME`, `C:/rtools45`, and `PATH` for `g++` of the major version that built the library, and then `g++`. A
#'   compiler whose major version differs from the one that built the library is refused.
#'
#' @return A character vector of the normalized paths of the compiled files, invisibly; `character(0)` when no part was
#'   missing. With `source`, a list with `file`, the path of the compiled file, and `checks`, a data frame with one row for
#'   each check and the columns `distrib`, `check`, `passed` (`NA` for a check that could not be made) and
#'   `not_checked_because`.
#' @seealso \code{\link{available_distribs}}, \code{\link{load_distribs}}, \code{\link{laplace}},
#'   \code{\link{check_model}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = waiting,
#'   distrib = gumbel_distrib(),
#'   formula = list(mu ~ 1 + eruptions)
#' )
#' compile_distrib(model = m)
#' laplace(model = m, data = faithful)
#' }
#' @export
compile_distrib <- function(model, data = NULL, source = NULL, file = NULL, compiler = NULL) {
  exact_arguments("compile_distrib")
  where <- "`compile_distrib()`"
  if (is.null(source)) {
    check_required(missing(model), "model", where)
    check_object(model, model_class, "model", where, "laplace_model()")
  } else if (!missing(model) || !is.null(data)) {
    stop_laplace("conflict", "`source` is given without `model` and `data`.", where = where, argument = "source")
  }
  one_text <- function(x) is.character(x) && length(x) == 1L && !is.na(x) && nzchar(x)
  if (!is.null(file) && !one_text(file)) {
    stop_laplace("invalid_value", "`file` must be the path of a file, one text.", where = where, argument = "file")
  }
  if (!is.null(compiler) && (!one_text(compiler) || !file.exists(compiler))) {
    stop_laplace("invalid_value", "`compiler` must be the path of `g++`.", where = where, argument = "compiler")
  }
  if (!is.null(source)) return(compile_source(source, file, compiler, where))
  if (is.null(data)) {
    need_library()
    units <- as.character(from_library(.Call(C_units_to_compile, description_text(model)), where)$units$unit)
    start_library(1L)
    return(invisible(compile_units(units, file, compiler, where)))
  }
  request <- fit_request(model = model, data = data, where = where)
  need_library()
  start_library(request$threads)
  refused <- tryCatch({
    check_request(request, where)
    NULL
  }, laplace_error_not_compiled = identity)
  invisible(if (is.null(refused)) character(0) else compile_missing(refused, file, compiler, where))
}

# Compiles and loads what the error `refused` says that the library lacks, and gives the paths of the files. The error itself
# is thrown when a compilation cannot make the model fitted.
compile_missing <- function(refused, file, compiler, where) {
  units <- unique(vapply(refused$errors, function(e) if (e$code == "not_compiled") toString(e$unit) else "", ""))
  if (any(!can_be_compiled(units))) stop(refused)
  compile_units(units, file, compiler, where)
}

can_be_compiled <- function(units) !(units == "" | endsWith(units, "-breakpoint") | vapply(units, never_fitted, TRUE))

compile_units <- function(units, file, compiler, where) {
  # what no compilation gives is the error of a fit
  never <- units[!can_be_compiled(units)]
  if (length(never) > 0L) stop_library(lapply(never, function(unit) list(code = "not_compiled", sentence = "", unit = unit)), where)
  if (length(units) > 1L && !is.null(file)) {
    stop_laplace(
      "invalid_value", paste0("the model needs ", length(units), " files, and `file` is the name of one."), "Leave `file` out.", where, "file"
    )
  }
  vapply(units, function(unit) {
    to <- if (is.null(file)) file.path(distrib_folder(), paste0(unit, .Platform$dynlib.ext)) else file
    lacking <- sub(" cannot be (fitted|used)", "", sub(" in this version of the package$", "", not_available(list(sentence = "", unit = unit))$sentence))
    message(toupper(substring(lacking, 1L, 1L)), substring(lacking, 2L), " is not compiled yet.")
    compile_unit(unit, to, compiler, where)
    to <- normalizePath(to)
    from_library(.Call(C_load_laws, to), where)
    to
  }, "", USE.NAMES = FALSE)
}

# The value of `fit()`, after the compilation of the distrib that it lacks when `compile` is TRUE. The library refuses such a
# model before the fit begins.
fit_or_compile <- function(fit, compile, where) {
  tryCatch(fit(), laplace_error_not_compiled = function(refused) {
    if (!compile) stop(refused)
    compile_missing(refused, NULL, NULL, where)
    fit()
  })
}

# The transform of a response can be negative, and some distribs have no negative values.
never_fitted <- function(unit) {
  endsWith(unit, "-response") && identical(univariate_laws[[sub("-response$", "", unit)]]$support[1L], 0)
}

# Where compile_distrib() writes, and start_library() reads.
distrib_folder <- function() getOption("laplace.distrib_folder", tools::R_user_dir("laplace", which = "data"))

# Compiles one unit of the library.
compile_unit <- function(unit, to, compiler, where) {
  compile_file(
    to, compiler, where,
    write = function(work) writeBin(charToRaw(from_library(.Call(C_law_unit_source, unit), where)$source$text), file.path(work, "law.cpp")),
    announce = "Compiling it: this takes one to four minutes and up to 2.1 GB of memory."
  )
}

# Compiles a distrib that the user wrote in C++, and loads it when its functions agree with one another.
compile_source <- function(source, file, compiler, where) {
  if (!is.character(source) || length(source) != 1L || is.na(source) || !file.exists(source) || dir.exists(source)) {
    stop_laplace("invalid_value", "`source` must be the path of a file of C++ code.", where = where, argument = "source")
  }
  to <- if (is.null(file)) {
    file.path(distrib_folder(), paste0(tools::file_path_sans_ext(basename(source)), .Platform$dynlib.ext))
  } else {
    file
  }
  need_library()
  if (isTRUE(library_state$started) && file.exists(to)) {
    stop_laplace(
      "conflict", paste0("this session of R may be using the file `", to, "`, which would be written again."),
      "Start a new session of R, and compile the distrib before any fit.", where
    )
  }
  answer <- NULL
  compile_file(
    to, compiler, where,
    write = function(work) file.copy(source, file.path(work, "law.cpp")),
    announce = paste0("Compiling `", basename(source), "` and checking it: it takes some minutes and up to 2.1 GB of memory."),
    options = c("-DLAPLACE_CHECK_LAWS", paste0("-I", short_path(dirname(source)))),
    check = function(made, work) answer <<- check_in_a_process(made, work, where),
    name_of_code = basename(source)
  )
  to <- normalizePath(to)
  if (!isTRUE(library_state$started)) start_library(1L)
  from_library(.Call(C_load_laws, to), where)
  made <- answer$checks$passed == 1
  checks <- data.frame(
    distrib = answer$checks$law, check = answer$checks$check, passed = ifelse(made, TRUE, NA),
    not_checked_because = ifelse(made, NA_character_, vapply(answer$checks$reason, plain_words, ""))
  )
  list(file = to, checks = checks)
}

# Calls laplace_check_law_library() in a process of its own: a wrong law can end the process or never return, and Windows
# does not delete a file that a process has open.
check_in_a_process <- function(made, work, where, minutes = 10) {
  given <- list(package = getLoadedDLLs()[["laplace"]][["path"]], library = library_state$path, laws = normalizePath(made))
  saveRDS(given, file.path(work, "given.rds"))
  writeLines(c(
    "given <- readRDS('given.rds')",
    "functions <- getDLLRegisteredRoutines(dyn.load(given$package))$.Call",
    "invisible(.Call(functions$open_library, given$library))",
    "invisible(.Call(functions$start_library, 1L))",
    "saveRDS(.Call(functions$check_law_library, given$laws, 'steps.txt'), 'answer.rds')"
  ), file.path(work, "check.R"))
  old <- setwd(work)
  on.exit(setwd(old))
  r <- file.path(R.home("bin"), if (.Platform$OS.type == "windows") "Rterm.exe" else "R")
  status <- suppressWarnings(
    system2(r, c("--vanilla", "--no-echo", "-f", "check.R"), stdout = "said.txt", stderr = "said.txt", timeout = 60 * minutes)
  )
  if (file.exists("answer.rds")) return(from_library(readRDS("answer.rds"), where))
  step <- if (file.exists("steps.txt")) utils::tail(readLines("steps.txt", encoding = "UTF-8", warn = FALSE), 1L)
  stop_laplace(
    "law_check_failed",
    paste0(
      "the distrib ", if (identical(as.integer(status), 124L)) paste("did not end in", minutes, "minutes") else "stopped the process",
      if (length(step) > 0L) paste0(" at this check: ", step), "."
    ),
    where = where
  )
}

# g++ cannot open a path with letters outside the code page, which the short names of Windows do not have.
short_path <- function(path) {
  path <- normalizePath(path)
  if (.Platform$OS.type == "windows") gsub("\\", "/", utils::shortPathName(path), fixed = TRUE) else path
}

# Compiles in a folder beside the file to write, and gives the file its name only when it can be loaded. `write` puts the
# code in `law.cpp` of that folder; `check` stops when the compiled file must not be kept.
compile_file <- function(to, compiler, where, write, announce, options = character(0), check = NULL, name_of_code = "law.cpp") {
  kit <- law_kit()
  if (!has_law_kit()) {
    stop_laplace(
      "library_not_found", "the files that are needed to compile a distrib are not in this copy of the package.",
      paste0("They must be in `", kit, "`."), where
    )
  }
  compiler <- checked_compiler(compiler, trimws(readLines(file.path(kit, "compiler_version"), n = 1L, warn = FALSE)), where)
  dir.create(dirname(to), recursive = TRUE, showWarnings = FALSE)
  work <- tempfile("compile_", tmpdir = dirname(to))
  if (!dir.create(work, showWarnings = FALSE)) {
    stop_laplace("invalid_value", paste0("the folder `", dirname(to), "` cannot be written."), where = where)
  }
  on.exit(unlink(work, recursive = TRUE))
  write(work)
  arguments <- readLines(file.path(kit, "compile_arguments"), warn = FALSE)
  arguments <- arguments[nzchar(arguments)]
  kit <- short_path(kit)
  name <- paste0("law", .Platform$dynlib.ext)
  for (part in list(c("{kit}", kit), c("{source}", "law.cpp"), c("{output}", paste0("./", name)))) {
    arguments <- gsub(part[1L], part[2L], arguments, fixed = TRUE)
  }
  message(announce)
  began <- Sys.time()
  said <- run_compiler(compiler, c(options, arguments), work)
  made <- file.path(work, name)
  if (!file.exists(made)) {
    stop_laplace(
      "not_compiled", paste0("the compiler failed: ", paste(gsub("law.cpp", name_of_code, told_by_compiler(said), fixed = TRUE), collapse = "\n  ")),
      if (!any(grepl("error:", said, fixed = TRUE))) "If it ran out of memory, close other programs and try again.", where
    )
  }
  if (!matching_build(made)) {
    stop_laplace("not_compiled", "the distrib was compiled, but it does not fit the library of this package.", "Install the package again.", where)
  }
  if (!is.null(check)) check(made, work)
  # another session may have made the same file in the meantime, and may be using it
  if (!suppressWarnings(file.rename(made, to)) && !(is.null(check) && file.exists(to) && matching_build(to))) {
    stop_laplace("invalid_value", paste0("the file `", to, "` cannot be written."), where = where)
  }
  message("Compiled in ", format(round(as.numeric(Sys.time() - began, units = "secs"))), " s.",
          if (dirname(to) == distrib_folder()) " Later sessions of R find it ready.")
}

# The first error of the compiler with the lines after it, or its last lines.
told_by_compiler <- function(said) {
  first <- grep("error:", said, fixed = TRUE)[1L]
  if (is.na(first)) utils::tail(said, 5L) else utils::head(said[first:length(said)], 5L)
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
    "Install Rtools45, or give the path of its `g++.exe` in `compiler` of `compile_distrib()`."
  } else {
    paste0("Install `g++-", version, "`, and give its path in `compiler` of `compile_distrib()`.")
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
