test_that("links, smoothers, structures and distribs print cleanly", {
  expect_identical(capture.output(print(log_link())), "<log link>")
  expect_identical(capture.output(print(power_link(0.5))), "<power link (0.5)>")
  expect_identical(capture.output(print(softplus_link(1))), "<softplus link (sharpness = 1)>")
  expect_identical(capture.output(print(bounded_link(lower = 2))), "<bounded link (2, Inf)>")

  expect_identical(
    capture.output(print(bspline_smooth(k = 20, degree = 3, order = 2))),
    "<bspline_smooth(k = 20, degree = 3, order = 2)>"
  )
  expect_identical(
    capture.output(print(common_scale_matrix(correlation = compound_symmetry_matrix()))),
    "<common_scale_matrix(correlation = compound_symmetry_matrix())>"
  )

  d <- fixed_distrib(distrib = student_t1_distrib(), values = c(nu = 5))
  out <- capture.output(print(d))
  expect_identical(out[1L], "student_t1 distrib")
  expect_true(any(grepl("nu     = 5 ", out, fixed = TRUE)))
  expect_true(any(grepl("degrees of freedom", out, fixed = TRUE)))

  v <- mvgaussian1_distrib(correlation = ar1_matrix())
  vout <- capture.output(print(v))
  expect_identical(vout[1L], "mvgaussian1 distrib")
  expect_true(any(grepl("correlation = ar1_matrix()", vout, fixed = TRUE)))
})

test_that("did_you_mean finds near matches and returns NULL otherwise", {
  expect_identical(laplace:::did_you_mean("sigm", c("mu", "sigma")), "sigma")
  expect_null(laplace:::did_you_mean("mean", c("mu", "sigma")))
  expect_null(laplace:::did_you_mean("a", c("mu", "sigma")))
})

test_that("laplace errors carry all structured fields", {
  err <- tryCatch(gamma1_distrib(link_mu = "log"), error = identity)
  expect_s3_class(err, "laplace_error_invalid_value")
  expect_s3_class(err, "laplace_error")
  expect_identical(err$code, "invalid_value")
  expect_identical(err$where, "`gamma1_distrib()`")
  expect_identical(err$argument, "link_mu")
  expect_true(is.character(err$sentence) && nzchar(err$sentence))
  expect_null(err$remedy)
})

test_that("formula term helpers are not exported", {
  exports <- getNamespaceExports("laplace")
  expect_false(any(c("s", "te", "random", "offset") %in% exports))
})

test_that("the variable of a term may be given with its name", {
  labels <- function(f) vapply(read_equation(f, "mu", "identity link", "here")@terms, function(tm) tm@label, "")
  expect_identical(labels(mu ~ s(x = age) + offset(x = e)), labels(mu ~ s(age) + offset(e)))
})

test_that("blocks, copulas and starts of a recursion print as they are written", {
  expect_identical(
    capture.output(print(joint_random(block = "u", distrib = mvstudent_t1_distrib(), hyper = c(nu = 4)))),
    paste0("<joint_random(block = \"u\", distrib = mvstudent_t1_distrib(correlation = unstructured_matrix()), ",
           "hyper = c(nu = 4))>")
  )
  expect_identical(capture.output(print(student_t_copula(correlation = ar1_matrix()))), "<student_t_copula(correlation = ar1_matrix())>")
  expect_identical(capture.output(print(given_init(value = h0))), "<given_init(value = `h0`)>")
})
