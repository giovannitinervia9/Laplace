test_that("censored responses inside `c()` are read, described and printed", {
  m <- laplace_model(
    response = c(cost, right_censored_response(time = time, event = died), interval_censored_response(lower = low, upper = high)),
    distrib = gaussian_copula(margins = list(gaussian1_distrib(), gamma1_distrib(), gaussian1_distrib())),
    formula = list(mu ~ 1)
  )
  expect_identical(response_columns(m@response), c("cost", "time", "low"))
  expect_identical(response_text(m@response), "(`cost`, `time` right censored, event = `died`, `low` to `high` interval censored)")
  expect_identical(
    as.character(jsonlite::toJSON(describe_columns(m@response), auto_unbox = TRUE)),
    paste0(
      '{"kind":"joint","responses":[{"columns":["cost"]},{"kind":"right_censored","time":"time","event":"died"},',
      '{"kind":"interval","lower":"low","upper":"high"}]}'
    )
  )
  d <- data.frame(cost = -1, time = 2, died = 1, low = -Inf, high = 0)
  expect_identical(names(model_data(m, d, "`laplace()`")$columns), names(d))
  expect_error(
    laplace_model(
      response = c(cost, left_censored_response(time = time, event = seen)), distrib = mvgaussian1_distrib(), formula = list(mu ~ 1)
    ),
    "cannot have a censored response inside `c()`", fixed = TRUE
  )
  expect_error(
    laplace_model(
      response = c(cost, right_censored_response(time = time, event = died, entry = start)),
      distrib = gaussian_copula(margins = list(gaussian1_distrib(), gaussian1_distrib())), formula = list(mu ~ 1)
    ),
    "cannot have `entry` or `exit`", fixed = TRUE
  )
  expect_error(
    laplace_model(response = c(cost, exact_response(y = time)), distrib = mvgaussian1_distrib(), formula = list(mu ~ 1)),
    "`exact_response()` cannot be used inside `c()`", fixed = TRUE
  )
})
