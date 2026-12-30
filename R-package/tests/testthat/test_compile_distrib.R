# The compiler is false: it hands over a library of distribs that was made before. A true one takes minutes.
with_kit <- function(code, run) {
  skip_without_library()
  laws <- file.path(dirname(getOption("laplace.library")), paste0("laplace_laws", .Platform$dynlib.ext))
  skip_if(!file.exists(laws), "no library of distribs")
  laplace:::need_library()
  folder <- tempfile("kit")
  dir.create(file.path(folder, "law_kit"), recursive = TRUE)
  writeLines("14", file.path(folder, "law_kit", "compiler_version"))
  writeLines(c("-I{kit}/include", "{source}", "-o", "{output}"), file.path(folder, "law_kit", "compile_arguments"))
  state <- laplace:::library_state
  old <- state$path
  state$path <- file.path(folder, "library")
  on.exit({
    state$path <- old
    unlink(folder, recursive = TRUE)
  })
  local_mocked_bindings(compiler_version = function(compiler) "14.2.0", run_compiler = function(...) run(laws, ...), .package = "laplace")
  code(folder)
}
any_file <- function() file.path(R.home("doc"), "COPYING")

test_that("a unit is compiled from its source, in a folder that goes away, and gets its name when it fits the library", {
  seen <- NULL
  with_kit(run = function(laws, compiler, arguments, folder) {
    seen <<- list(arguments = arguments, source = readLines(file.path(folder, "law.cpp")))
    file.copy(laws, file.path(folder, paste0("law", .Platform$dynlib.ext)))
    character(0)
  }, code = function(folder) {
    to <- file.path(folder, "new", paste0("gumbel-plain", .Platform$dynlib.ext))
    expect_message(laplace:::compile_unit("gumbel-plain", to, any_file(), "x"), "one to four minutes")
    expect_identical(list.files(dirname(to)), basename(to))
    expect_true(laplace:::matching_build(to))
  })
  expect_match(seen$source, "LAPLACE_REGISTER_LAW", all = FALSE)
  expect_match(seen$arguments[1L], "^-I.*law_kit/include$", ignore.case = TRUE)
  expect_identical(seen$arguments[-1L], c("law.cpp", "-o", paste0("./law", .Platform$dynlib.ext)))
})

test_that("a failed compiler leaves no file and shows what it said", {
  with_kit(run = function(laws, compiler, arguments, folder) c("law.cpp:1", "out of memory"), code = function(folder) {
    to <- file.path(folder, "new", "x.dll")
    e <- error_of(suppressMessages(laplace:::compile_unit("gumbel-plain", to, any_file(), "x")))
    expect_match(conditionMessage(e), "the compiler failed: law.cpp:1\n  out of memory", fixed = TRUE)
    expect_length(list.files(dirname(to)), 0L)
    expect_error(laplace:::checked_compiler(any_file(), "15", "x"), "built with g++ 15, and", fixed = TRUE)
  })
})

test_that("compile_distrib() writes nothing for a model that can be fitted, and gives the error of one that cannot be compiled", {
  skip_without_library()
  d <- data.frame(y = c(1.2, 0.7, 2.1, 1.4, 0.9, 1.8), t = 1:6)
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1))
  expect_identical(compile_distrib(model = m, data = d), character(0))
  expect_identical(compile_distrib(model = m), character(0))
  m <- laplace_model(response = y, distrib = truncated_distrib(distrib = gamma1_distrib(), lower = 0.01), formula = list(mu ~ 1 + gas(time = t)))
  expect_error(compile_distrib(model = m, data = d), "`gamma1_distrib()` cannot be used in `truncated_distrib()` and with `gas()`", fixed = TRUE)
  expect_error(compile_distrib(model = m, data = d, compiler = "no such file"), "`compiler` must be the path", fixed = TRUE)
  expect_error(compile_distrib(model = m, data = d, file = 3), "`file` must be the path", fixed = TRUE)
})

test_that("a distrib that was compiled for another version of the package is told to be compiled again", {
  with_kit(run = NULL, code = function(folder) {
    old_options <- options(laplace.distrib_folder = folder)
    on.exit(options(old_options))
    m <- laplace_model(response = y, distrib = gumbel_distrib(), formula = list(mu ~ 1))
    d <- data.frame(y = c(1.2, 0.7, 2.1, 1.4, 0.9, 1.8))
    expect_error(check_model(model = m, data = d), "`compile_distrib()` can make what is missing on this computer", fixed = TRUE)
    old <- file.path(folder, paste0("gumbel-plain", .Platform$dynlib.ext))
    file.copy(any_file(), old)
    expect_false(laplace:::matching_build(old))
    laplace:::load_compiled_laws()
    expect_error(check_model(model = m, data = d), "for another version of the package: `compile_distrib()` compiles it again", fixed = TRUE)
  })
})

test_that("a distrib of the user is checked in a process of its own, which can stop or never end", {
  skip_without_library()
  folder <- file.path(dirname(getOption("laplace.library")), "law_plugins")
  skip_if(!dir.exists(folder), "no compiled distribs to check")
  laplace:::need_library()
  checked <- function(kind, minutes = 2) {
    work <- tempfile("check")
    dir.create(work)
    made <- file.path(work, "law.dll")
    file.copy(file.path(folder, paste0("test_written_", kind, ".dll")), made)
    out <- laplace:::check_in_a_process(made, work, "`compile_distrib()`", minutes = minutes)
    expect_true(file.remove(made))
    out
  }
  right <- checked("right")$checks
  expect_gt(nrow(right), 25)
  expect_match(right$reason[right$passed == 0], "has no generator", fixed = TRUE)
  expect_error(checked("wrong"), "`waiting_time` fails the check of the derivatives of order 3 .* at mu = 1, phi = 1", class = "laplace_error_law_check_failed")
  expect_error(checked("ends"), "the distrib stopped the process at this check: the derivatives of order 3", class = "laplace_error_law_check_failed")
  expect_error(checked("endless", minutes = 0.05), "the distrib did not end in 0.05 minutes at this check: the derivatives of order 3", fixed = TRUE)
})

test_that("compile_distrib(source = ) keeps a file only when the distrib passes its checks", {
  expect_error(compile_distrib(source = "no such file.cpp"), "`source` must be the path of a file of C++ code", fixed = TRUE)
  expect_error(compile_distrib(model = 1, source = any_file()), "`source` is given without `model` and `data`", fixed = TRUE)
  code <- file.path(tempfile("code"), "waiting_time.cpp")
  dir.create(dirname(code))
  writeLines("mine", code)
  with_kit(run = function(laws, compiler, arguments, folder) {
    c("law.cpp: In function", "law.cpp:3:9: error: `x` was not declared")
  }, code = function(folder) {
    e <- error_of(suppressMessages(laplace:::compile_source(code, file.path(folder, "new", "a.dll"), any_file(), "x")))
    expect_identical(conditionMessage(e), "x: the compiler failed: waiting_time.cpp:3:9: error: `x` was not declared")
  })
  seen <- NULL
  with_kit(run = function(laws, compiler, arguments, folder) {
    seen <<- list(arguments = arguments, code = readLines(file.path(folder, "law.cpp")))
    file.copy(laws, file.path(folder, paste0("law", .Platform$dynlib.ext)))
    character(0)
  }, code = function(folder) {
    local_mocked_bindings(check_in_a_process = function(...) stop("a check failed"), .package = "laplace")
    expect_error(suppressMessages(laplace:::compile_source(code, file.path(folder, "new", "a.dll"), any_file(), "x")), "a check failed")
    expect_length(list.files(file.path(folder, "new")), 0L)
  })
  expect_identical(seen$code, "mine")
  expect_identical(seen$arguments[1L], "-DLAPLACE_CHECK_LAWS")
})

test_that("laplace() compiles what is missing unless it is told not to", {
  refused <- function(...) laplace:::stop_library(list(...))
  gumbel <- list(code = "not_compiled", sentence = "x", unit = "gumbel-truncated")
  times <- 0
  fit <- function() {
    times <<- times + 1
    if (times == 1) refused(gumbel) else "fitted"
  }
  local_mocked_bindings(compile_missing = function(...) "a file", .package = "laplace")
  expect_error(laplace:::fit_or_compile(fit, FALSE, "x"), "`gumbel_distrib()` cannot be used in `truncated_distrib()`", fixed = TRUE)
  times <- 0
  expect_identical(laplace:::fit_or_compile(fit, TRUE, "x"), "fitted")
  expect_identical(times, 2)
  expect_error(laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1)), data = data.frame(y = 1:3), compile = 1), "`compile`")
})

test_that("only what makes the model fitted is compiled, and it is told by name", {
  missing_unit <- function(unit) list(code = "not_compiled", sentence = "x", unit = unit)
  local_mocked_bindings(compile_unit = function(unit, ...) stop("compiling ", unit), .package = "laplace")
  compiling <- function(...) laplace:::compile_missing(error_of(laplace:::stop_library(list(...))), NULL, NULL, "x")
  expect_message(
    expect_error(compiling(missing_unit("gumbel-truncated")), "compiling gumbel-truncated"),
    "`gumbel_distrib()` in `truncated_distrib()` is not compiled yet.", fixed = TRUE
  )
  expect_message(
    expect_error(compiling(missing_unit("gaussian_copula-unstructured-invgauss-gamma1-lognormal1")), "compiling"),
    "A copula of `invgauss_distrib()`, `gamma1_distrib()` and `lognormal1_distrib()` is not compiled yet.", fixed = TRUE
  )
  for (error in list(missing_unit("gamma1-breakpoint"), missing_unit("gamma1-response"))) {
    expect_error(compiling(error), "cannot be used", class = "laplace_error_not_compiled")
  }
  expect_error(compiling(missing_unit("gumbel-truncated"), list(code = "unknown_name", sentence = "no column `z`")), "no column `z`", fixed = TRUE)
})
