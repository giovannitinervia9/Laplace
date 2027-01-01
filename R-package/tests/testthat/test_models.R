model_files <- sort(list.files(test_path("models"), pattern = "\\.txt$", full.names = TRUE))

for (path in model_files) {
  local({
    p <- path
    nm <- basename(p)
    test_that(nm, {
      lines <- readLines(p, warn = FALSE)
      sep <- which(lines == "#----")[1L]
      code <- lines[seq_len(sep - 1L)]
      expected <- lines[(sep + 1L):length(lines)]
      env <- new.env(parent = environment())
      m <- eval(parse(text = code), envir = env)
      expect_identical(capture.output(print(m)), expected)
    })
  })
}

test_that("a model saved with saveRDS prints the same after readRDS", {
  m <- laplace_model(
    response = y,
    distrib = fixed_distrib(distrib = student_t1_distrib(), values = c(nu = 5)),
    formula = list(
      mu ~ 1 + x + s(age) + random(1 + time | patient),
      sigma ~ 1 + x
    ),
    contrasts = list(sex = contr.sum)
  )
  tf <- tempfile(fileext = ".rds")
  on.exit(unlink(tf), add = TRUE)
  saveRDS(m, tf)
  m2 <- readRDS(tf)
  expect_identical(capture.output(print(m2)), capture.output(print(m)))
})

test_that("a path of `lambda` or `sigma` needs two values, and the other parameters of a penalty one", {
  with_term <- function(term) laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(as.formula(paste("mu ~ 1 +", term))))
  expect_error(with_term("lasso(X, n_lambda = 1)"), "`n_lambda` must be at least 2, not 1", fixed = TRUE)
  expect_error(with_term("group_lasso(X, groups = 1:2, n_sigma = 1)"), "`n_sigma` must be at least 2, not 1", fixed = TRUE)
  expect_no_error(with_term("enet(X, n_lambda = 2, n_alpha = 1)"))
})
