with_library <- function(path, code) {
  old <- options(laplace.library = path)
  on.exit(options(old))
  code
}

one_error <- function(code, sentence, remedy = "", parameter = "", term = "", column = "", level = "", unit = "", row = 0) {
  list(code = code, sentence = sentence, remedy = remedy, parameter = parameter, term = term, column = column,
       level = level, unit = unit, row = row)
}

test_that("one error of the library is an R error with its class and its fields", {
  e <- error_of(laplace:::stop_library(
    list(one_error("unknown_name", "no column `agee`", "Did you mean `age`?", parameter = "mu", term = "s(agee)", column = "agee")),
    where = "`laplace()`"
  ))
  expect_s3_class(e, c("laplace_error_unknown_name", "laplace_error", "error", "condition"), exact = TRUE)
  expect_identical(
    conditionMessage(e),
    "`laplace()`: equation of `mu`, term `s(agee)`: no column `agee`.\n  Did you mean `age`?"
  )
  expect_identical(e$code, "unknown_name")
  expect_identical(e$column, "agee")
  expect_identical(e$term, "s(agee)")
  expect_null(e$level)
  expect_null(e$row)
  expect_length(e$errors, 1L)
})

test_that("the row is told once, and a large one with all its digits", {
  e <- error_of(laplace:::stop_library(list(one_error("invalid_number", "a value is negative", row = 100000))))
  expect_identical(conditionMessage(e), "row 100000: a value is negative.")
  expect_identical(e$row, 1e5)
  e <- error_of(laplace:::stop_library(list(one_error("invalid_number", "row 7 is negative", row = 7))))
  expect_identical(conditionMessage(e), "row 7 is negative.")
})

test_that("several errors are one R error, caught by the class of each", {
  errors <- c(
    list(one_error("unknown_name", "no column `z`", column = "z"), one_error("not_compiled", "`pig` is not compiled", "Use another law")),
    rep(list(one_error("unknown_name", "no column `w`", column = "w")), 10L)
  )
  e <- tryCatch(laplace:::stop_library(errors), laplace_error_not_compiled = identity)
  expect_s3_class(e, "laplace_error_unknown_name")
  lines <- strsplit(conditionMessage(e), "\n", fixed = TRUE)[[1L]]
  expect_identical(lines[1:4], c("12 errors.", "  1. no column `z`.", "  2. the distrib of this model, with all that the model asks of it, cannot be fitted in this version of the package.",
                               "     `available_distribs()` lists what each distrib can be used for, and `load_distribs()` adds the distribs of a file."))
  expect_identical(tail(lines, 2L), c("  10. no column `w`.", "  and 2 more."))
  expect_length(e$errors, 12L)
  expect_identical(e$errors[[2L]]$code, "not_compiled")
  expect_identical(e$column, "z")
})

test_that("a code that this package does not know is still an error", {
  e <- error_of(laplace:::stop_library(list(one_error("number_999", "something new"))))
  expect_s3_class(e, "laplace_error_number_999")
})

test_that("a file that cannot be used is refused with the reason", {
  absent <- file.path(tempdir(), "absent.dll")
  with_library(absent, {
    e <- error_of(laplace:::library_path())
    expect_s3_class(e, "laplace_error_library_not_found")
    expect_match(conditionMessage(e), absent, fixed = TRUE)
  })
  with_library(3, {
    expect_error(laplace:::library_path(), class = "laplace_error_invalid_value")
  })
  with_library(NULL, {
    skip_if(nzchar(system.file("library", package = "laplace")), "the package holds its library")
    expect_error(laplace:::library_path(), "installed without the compiled library", class = "laplace_error_library_not_found")
  })

  open <- function(path) laplace:::opened_version(.Call(laplace:::C_open_library, path), path)
  text <- tempfile(fileext = ".dll")
  writeLines("not a library", text)
  expect_error(open(text), "cannot be opened as a library", class = "laplace_error_library_not_usable")
  other <- getLoadedDLLs()[["stats"]][["path"]]
  expect_error(open(other), "no `laplace_interface_version()`", fixed = TRUE, class = "laplace_error_library_not_usable")
  expect_error(laplace:::opened_version(c("interface", "2", "1"), "a.dll"), "version 2 .* needs version 1")
  expect_error(laplace:::opened_version("device", "a.dll"), "graphics card")
})

test_that("the library opens, also from a folder with an accent in its name", {
  skip_without_library()
  folder <- file.path(tempdir(), "cartella \u00e8")
  dir.create(folder)
  path <- file.path(folder, "laplace_cpu.dll")
  file.copy(getOption("laplace.library"), path)
  answer <- .Call(laplace:::C_open_library, normalizePath(path))
  expect_identical(answer[1L], "opened")
  expect_match(answer[2L], "^[0-9]+\\.[0-9]+\\.[0-9]+$")
  expect_identical(.Call(laplace:::C_open_library, normalizePath(getOption("laplace.library"))), answer)
  expect_identical(laplace:::need_library(), answer[2L])
})

test_that("an error of the library itself is caught by its class", {
  skip_without_library()
  e <- error_of(laplace:::start_library(threads = -1L))
  expect_s3_class(e, "laplace_error_invalid_argument")
  expect_match(conditionMessage(e), "`threads` is -1", fixed = TRUE)
  expect_identical(laplace:::start_library(threads = 2L), 2L)
  expect_identical(laplace:::start_library(), 2L)
  expect_identical(laplace:::start_library(threads = 3L), 3L)
  expect_identical(laplace:::start_library(), 3L)
  expect_identical(laplace:::start_library(threads = 2L), 2L)
})

test_that("the laws of the package are those of the library", {
  skip_without_library()
  tables <- laplace:::library_catalogue()
  expect_true(all(vapply(tables, is.data.frame, TRUE)))
  ours <- laplace:::univariate_laws
  laws <- tables$laws[tables$laws$vector == 0, ]
  expect_setequal(names(ours), laws$name)
  for (nm in laws$name) {
    law <- laws[laws$name == nm, ]
    parameters <- tables$parameters[tables$parameters$law == nm, ]
    expect_identical(ours[[nm]]$discrete, law$values == "discrete", info = nm)
    expect_equal(ours[[nm]]$support, c(law$support_lower, law$support_upper), info = nm)
    expect_identical(ours[[nm]]$size, nm %in% tables$data_fields$law, info = nm)
    expect_identical(ours[[nm]]$location, parameters$name[parameters$location == 1], info = nm)
    expect_identical(names(ours[[nm]]$parameters), parameters$name, info = nm)
    d <- get(paste0(nm, "_distrib"))
    d <- if (nm == "betabinom") d(size = 1) else d()
    for (i in seq_len(nrow(parameters))) {
      p <- parameters$name[i]
      q <- ours[[nm]]$parameters[[p]]
      if (parameters$circular[i] == 0) {
        expect_equal(c(q$lower, q$upper), c(parameters$lower[i], parameters$upper[i]), info = paste(nm, p))
      }
      expect_identical(q$meaning, parameters$meaning[i], info = paste(nm, p))
      expect_identical(
        laplace:::link_text(d@links[[p]]),
        laplace:::link_text(catalogue_link(parameters$default_link[i])),
        info = paste(nm, p)
      )
    }
  }
})

test_that("available_distribs() has a row for each distrib and says what is compiled", {
  state <- laplace:::library_state
  version <- state$version
  state$version <- NULL
  on.exit(state$version <- version)
  with_library(file.path(tempdir(), "absent.dll"), {
    expect_message(d <- available_distribs(), "The column `compiled` is left out", fixed = TRUE)
  })
  expect_identical(names(d), c("distrib", "response", "parameters"))
  built <- c("adjusted", "compile", "fixed", "hidden_markov", "inflated", "mixture", "transformed", "truncated")
  exported <- sub("_distrib$", "", grep("_distrib$", getNamespaceExports("laplace"), value = TRUE))
  expect_identical(d$distrib, sort(setdiff(exported, built), method = "radix"))
  expect_identical(d$parameters[d$distrib == "gamma1"], "mu, phi")
  expect_identical(d$response[d$distrib == "poisson"], "discrete")

  skip_without_library()
  full <- available_distribs()
  expect_identical(full[names(d)], d)
  forms <- laplace:::library_catalogue()$forms
  # several laws of the library are one function of the package, and what the user compiled is there too
  of_one <- function(names) sort(unique(grep("^mv|copula", names, value = TRUE, invert = TRUE)))
  expect_identical(of_one(full$distrib[nzchar(full$compiled)]), of_one(forms$law))
  expect_match(full$compiled[full$distrib == "gamma1"], "plain", fixed = TRUE)
})

test_that("forms are told in the words of the package", {
  said <- function(unit) laplace:::name_of_form(sub("-.*$", "", unit), "the form", unit)
  expect_identical(said("poisson-plain"), "plain")
  expect_identical(said("poisson-mixture2"), "mixture of 2")
  expect_identical(c(said("poisson-inflated"), said("poisson-inflated2")), c("inflated", "inflated at 2 points"))
  expect_identical(said("poisson-latent3"), "mixture of 3 by group")
  expect_identical(said("poisson-regime2"), "hidden Markov chain of 2")
  expect_identical(said("student_t1-windowed"), "censored")
  expect_identical(said("mvgaussian-scaled"), "correlation")
  expect_identical(said("mvgaussian-scaledar1"), "ar1 correlation")
  expect_identical(said("mvgaussian-factor"), "factor covariance")
  expect_identical(laplace:::name_of_form("beta", "truncated, 2 components", ""), "truncated, 2 components")
})

test_that("the functions of the library are told in the words of R", {
  said <- function(...) conditionMessage(error_of(laplace:::stop_library(list(one_error(...)))))
  expect_identical(
    said("invalid_text", "unknown member `ordinal`", "The members are `name`"),
    "`ordinal_distrib()` is not in this version of the library."
  )
  expect_identical(said("missing_statement", "no terms", "Hold it and use `method = penalized_likelihood`"), "no terms.\n  Hold it and use `outer_criterion = NULL`.")
  expect_identical(said("invalid_text", "unknown member `other`"), "unknown member `other`.")
})
