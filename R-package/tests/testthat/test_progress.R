# The steps of a fit seen from R, and how a fit is stopped, with a false library whose fit only counts steps
# (false_library.c).

false_fit <- function(steps, ms = 0, press = 0, fail = 0, verbose = 0, progress = NULL, criterion = TRUE) {
  run_fit(
    list(
      description = paste(steps, ms, press, fail), options = "", data = list(columns = list(y = c(1, 2)), matrices = list()),
      criterion = criterion, control = laplace_control(progress = progress)
    ),
    verbose = verbose, where = "`laplace()`"
  )
}
output <- function(expr) paste(utils::capture.output(invisible(expr)), collapse = "\n")

test_that("a fit goes to its end, and what it made is freed", {
  with_false_library({
    f <- false_fit(steps = 30)
    expect_false(f$stopped)
    expect_identical(false_counts(), c(fits = 1L, data = 0L, steps = 30L))
    rm(f)
    expect_identical(false_counts()[["fits"]], 0L)
  })
})

test_that("the function of the user sees every step", {
  with_false_library({
    seen <- list()
    false_fit(steps = 7, ms = 1, progress = function(state) seen[[length(seen) + 1L]] <<- state)
    expect_length(seen, 7L)
    expect_identical(names(seen[[1L]]), c("phase", "iteration", "coefficient_searches", "value", "decrement", "elapsed_seconds"))
    column <- function(nm) vapply(seen, function(s) s[[nm]], seen[[1L]][[nm]])
    expect_identical(column("phase"), rep(c("coefficients", "coefficients", "criterion"), length.out = 7L))
    expect_identical(column("iteration"), c(1L, 2L, 1L, 1L, 2L, 2L, 1L))
    expect_identical(column("coefficient_searches"), c(1, 1, 1, 2, 2, 2, 3))
    expect_identical(column("value"), 100 + 1 / (1:7))
    expect_identical(column("decrement"), c(NA, 1 / (2:7)))
    expect_equal(column("elapsed_seconds"), (1:7) / 1000)
  })
})

test_that("FALSE from the function of the user stops the fit and keeps it", {
  with_false_library({
    f <- false_fit(steps = 30, progress = function(state) state$iteration < 5L)
    expect_true(f$stopped)
    expect_identical(false_counts(), c(fits = 1L, data = 0L, steps = 15L))
    # only FALSE stops
    for (answer in list(NULL, NA, 0, TRUE, "no")) {
      expect_false(false_fit(steps = 3, progress = function(state) answer)$stopped)
    }
  })
})

test_that("an error of the function of the user is that error, and nothing is left", {
  with_false_library({
    gone <- tryCatch(
      false_fit(steps = 30, progress = function(state) stop(errorCondition("mine", class = "my_error"))), my_error = identity
    )
    expect_identical(conditionMessage(gone), "mine")
    expect_identical(false_counts(), c(fits = 0L, data = 0L, steps = 1L))
  })
})

test_that("the Esc key stops a fit, leaves nothing, and is an interrupt for R", {
  with_false_library({
    pressed <- function(...) tryCatch(false_fit(...), interrupt = function(c) "interrupt")
    # without a function R is asked ten times a second: the key pressed at 0.05 s is seen at 0.1 s
    expect_identical(pressed(steps = 100, ms = 5, press = 10), "interrupt")
    expect_identical(false_counts(), c(fits = 0L, data = 0L, steps = 20L))
    for (verbose in 1:3) output(expect_identical(pressed(steps = 100, ms = 5, press = 10, verbose = verbose), "interrupt"))
    # with one R is asked at every step
    expect_identical(pressed(steps = 100, press = 10, progress = function(state) NULL), "interrupt")
    expect_identical(false_counts(), c(fits = 0L, data = 0L, steps = 10L))
    # while the function of the user runs
    signal <- function(state) signalCondition(structure(class = c("interrupt", "condition"), list(message = "", call = NULL)))
    expect_identical(pressed(steps = 100, progress = signal), "interrupt")
    # what the caller has to put back in place is put back
    done <- FALSE
    caller <- function() {
      on.exit(done <<- TRUE)
      false_fit(steps = 100, press = 10, progress = function(state) NULL)
    }
    tryCatch(caller(), interrupt = function(c) NULL)
    expect_true(done)
    # and a second fit works
    expect_false(false_fit(steps = 3)$stopped)
  })
})

test_that("an error of the library is an error of R", {
  with_false_library({
    e <- error_of(false_fit(steps = 3, fail = 1))
    expect_s3_class(e, "laplace_error_internal_error")
    expect_match(conditionMessage(e), "fault of the package, and not of the model: .*: the false fit was told to fail\\.$")
    expect_identical(false_counts()[c("fits", "data")], c(fits = 0L, data = 0L))
  })
})

test_that("verbose prints nothing, a line at the end, the steps of the main search, or every step", {
  with_false_library({
    expect_identical(output(false_fit(steps = 10, ms = 0, verbose = 0)), "")
    at_half_a_second <- function(verbose) output(false_fit(steps = 10, ms = 50, verbose = verbose))
    end <- "fit ended: 3 steps of the marginal likelihood, 4 searches over the coefficients, 0.50 s"
    expect_identical(at_half_a_second(1), end)
    expect_identical(at_half_a_second(2), paste(c(
      "criterion, step 1: 100.33333, 0.15 s", "criterion, step 2: 100.16667, 0.30 s",
      "criterion, step 3: 100.11111, 0.45 s", end
    ), collapse = "\n"))
    # without a criterion the main search is the one over the coefficients
    expect_identical(output(false_fit(steps = 2, ms = 50, verbose = 2, criterion = FALSE)), paste(c(
      "coefficients, search 1, step 1: 101.00000, 0.05 s", "coefficients, search 1, step 2: 100.50000, 0.10 s",
      "fit ended: 1 search over the coefficients, 0.10 s"
    ), collapse = "\n"))
    lines <- strsplit(at_half_a_second(3), "\n", fixed = TRUE)[[1L]]
    expect_length(lines, 11L)
    expect_identical(lines[3L], "criterion, step 1: 100.33333, 0.15 s")
    expect_identical(lines[11L], end)
  })
})

test_that("the real library comes back after the false one", {
  skip_without_library()
  expect_gt(nrow(library_catalogue()$laws), 0L)
})
