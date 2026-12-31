# The tests of the terms of one model.
skip_if(is.null(getOption("laplace.library")), "the compiled library is not given")

set.seed(4)
d <- data.frame(x = runif(120), h = gl(4, 30, labels = c("a", "b", "c", "d")))
d$y <- 1 + d$x + rnorm(120)
of <- function(...) laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), ...), data = d)

test_that("the test of a term without a penalty is Wald's, with all the other terms in the model", {
  f <- of(formula = list(mu ~ 1 + x + h, sigma ~ 1 + x))
  t <- anova(f)
  expect_identical(rownames(t), c("mu:x", "mu:h", "sigma:x"))
  expect_identical(names(t), c("statistic", "df", "p"))
  expect_equal(t$df, c(1, 3, 1))
  s <- summary(stats::lm(y ~ x + h, data = d))
  g <- of(formula = list(mu ~ 1 + x + h))
  l <- stats::anova(stats::lm(y ~ x, data = d), stats::lm(y ~ x + h, data = d))
  # maximum likelihood divides by the number of rows, and F by the degrees of freedom of the residuals and of the term
  expect_equal(anova(g)["mu:h", "statistic"], l$F[2L] * 3 * 120 / l$Res.Df[2L], tolerance = 1e-5)
  expect_equal(anova(g)["mu:x", "statistic"], s$coefficients["x", "t value"]^2 * 120 / s$df[2L], tolerance = 1e-5)
  expect_equal(anova(g)$p, stats::pchisq(anova(g)$statistic, c(1, 3), lower.tail = FALSE))
  # a coefficient that is held is not tested
  held <- of(formula = list(mu ~ 1 + x + h), fixed = c("mu:x" = 1))
  expect_identical(rownames(anova(held)), "mu:h")
  shown <- utils::capture.output(print(anova(g)))
  expect_identical(shown[1:2], c("Tests of the terms, each with all the others in the model", ""))
  expect_match(shown[3L], "^ +statistic +df +p$")
  expect_match(shown[4L], "^  mu:x +[0-9.]+ +1 +[<0-9.e-]+$")
  # a part of the table is a data frame like any other
  expect_identical(utils::capture.output(print(anova(g)["p"])), utils::capture.output(print(data.frame(p = anova(g)$p, row.names = rownames(anova(g))))))
  expect_equal(nrow(anova(of(formula = list(mu ~ 1)))), 0L)
})
