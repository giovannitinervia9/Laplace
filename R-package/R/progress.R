# What R does while the library fits: the lines of `verbose`, the function of the user, and the Esc key.

# `report` is called by the library with a state, a list, and answers 0 to go on, 1 to stop and keep the fitted model as it
# is, 2 to leave without it. No condition goes out of it: the one that made it leave is in `kept()`.
# `criterion`: whether the fit searches over the numbers of a criterion. That search is then the main one, whose steps
# `verbose = 2` prints; otherwise it is the one over the coefficients.
fit_watcher <- function(verbose, progress, criterion) {
  kept <- NULL
  main <- if (criterion) "criterion" else "coefficients"
  leave <- function(condition) {
    kept <<- condition
    2L
  }
  show <- function(state) {
    if (verbose == 3 || (verbose == 2 && state$phase == main)) {
      cat(state_line(state), "\n", sep = "")
      utils::flush.console()
    }
  }
  list(
    report = function(state) {
      tryCatch(
        {
          show(state)
          if (!is.null(progress) && identical(progress(state), FALSE)) 1L else 0L
        },
        interrupt = leave,
        error = leave
      )
    },
    every = verbose >= 2 || !is.null(progress),
    kept = function() kept,
    end = function(answer) if (verbose > 0) cat(end_line(answer), "\n", sep = "")
  )
}

state_line <- function(state) {
  search <- if (state$phase == "coefficients") paste("coefficients, search", state$coefficient_searches) else state$phase
  paste0(
    search, ", step ", state$iteration, ": ", formatC(state$value, digits = 8, format = "g", flag = "#"), ", ",
    seconds_text(state$elapsed_seconds)
  )
}

end_line <- function(answer) {
  how <- c("fit ended", "fit stopped by `progress`", "fit interrupted")[answer$answer + 1L]
  paste0(
    how, ": ", if (answer$criterion_steps > 0L) paste0(counted(answer$criterion_steps, "step"), " of the marginal likelihood, "),
    counted(answer$coefficient_searches, "search", "searches"), " over the coefficients, ", seconds_text(answer$elapsed_seconds)
  )
}

seconds_text <- function(x) paste(formatC(x, digits = if (x < 10) 2 else 0, format = "f"), "s")

# Fits what fit_request() made. It gives the fitted model of the library, and whether the function of the user stopped it.
run_fit <- function(request, verbose = 0, where = NULL) {
  need_library()
  watcher <- fit_watcher(verbose, request$control@values$progress, request$criterion)
  answer <- .Call(
    C_fit_model, request$description, lapply(request$data$columns, stored_as_double),
    lapply(request$data$matrices, stored_as_double), request$options, watcher$report, watcher$every
  )
  watcher$end(answer)
  if (answer$answer == 2L) {
    condition <- watcher$kept()
    if (inherits(condition, "error")) stop(condition)
    interrupt()
  }
  list(fit = from_library(answer$fit, where), stopped = answer$answer == 1L)
}

# Raises what the Esc key raises in R: tryCatch(interrupt = ) sees it, and otherwise R goes back to its prompt.
interrupt <- function() {
  signalCondition(structure(class = c("interrupt", "condition"), list(message = "", call = NULL)))
  invokeRestart("abort")
}
