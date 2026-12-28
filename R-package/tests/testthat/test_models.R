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
