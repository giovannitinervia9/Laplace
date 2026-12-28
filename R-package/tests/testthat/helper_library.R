# The tests that need the compiled library read its path from the option `laplace.library`.
skip_without_library <- function() {
  skip_if(is.null(getOption("laplace.library")), "the compiled library is not given")
}

error_of <- function(expr) tryCatch(expr, laplace_error = identity)

# Runs `code` with the false library of false_library.c in place of the compiled one, which comes back at the end. The
# library is compiled once in a session.
false_library <- new.env()
with_false_library <- function(code) {
  if (is.null(false_library$path)) {
    folder <- tempfile("false")
    dir.create(folder)
    header <- c(test_path("../../src/laplace.h"), test_path("../../00_pkg_src/laplace/src/laplace.h"))
    skip_if(!any(file.exists(header)), "the header of the library is not here")
    file.copy(c(test_path("false_library.c"), header[file.exists(header)][1L]), folder)
    file <- file.path(folder, paste0("false_library", .Platform$dynlib.ext))
    old <- setwd(folder)
    on.exit(setwd(old))
    suppressWarnings(system2(
      file.path(R.home("bin"), "R"), c("CMD", "SHLIB", "false_library.c"), stdout = FALSE, stderr = FALSE
    ))
    setwd(old)
    on.exit()
    skip_if(!file.exists(file), "no compiler")
    dyn.load(file)
    false_library$path <- file
  }
  old <- options(laplace.library = false_library$path)
  library_state$version <- NULL
  on.exit({
    gc()  # the fitted models of the false library are freed by it, not by the next one
    options(old)
    library_state$version <- NULL
  })
  code
}
false_counts <- function() {
  gc()  # those of the tests before
  stats::setNames(.C("false_counts", out = integer(3L), PACKAGE = "false_library")$out, c("fits", "data", "steps"))
}
