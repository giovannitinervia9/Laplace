#' Maximum likelihood criterion
#'
#' Builds the maximum likelihood criterion for `outer_criterion` of \code{\link{laplace}} and
#' \code{\link{check_model}}.
#'
#' Writing
#' \deqn{F(x; u) = -\sum_{i=1}^{n} w_i \ell_i(x) + \sum_t \mathrm{pen}_t\bigl(x; \theta_t(u)\bigr)}
#' for minus the log-likelihood plus the penalties, where \eqn{w_i} is the weight of row \eqn{i}, \eqn{\ell_i} is its
#' log-likelihood, and \eqn{\mathrm{pen}_t} is the penalty of term \eqn{t}, which is minus the log-density of its
#' coefficients, `ml()` minimizes the Laplace approximation to minus the log
#' marginal likelihood (Tierney and Kadane, 1986; Skaug and Fournier, 2006; Kristensen et al., 2016),
#' \deqn{V(u) = F(\hat x; u) + \frac{1}{2}\log|H| - \frac{q}{2}\log(2\pi),}
#' over the vector \eqn{u}, which holds the hyperparameters, the unpenalized coefficients, and the unpenalized part of
#' each smooth: the straight line, for a smooth whose penalty acts on the second derivatives. Here \eqn{\hat x}
#' minimizes \eqn{F} over the other \eqn{q} coefficients, and \eqn{H} is the matrix of second derivatives of
#' \eqn{F} in those coefficients at \eqn{\hat x} (replaced
#' by the expected information \eqn{I_E} when `information = expected_info()`). In a linear regression with \eqn{n} rows,
#' \eqn{p} unpenalized coefficients, and residual sum of squares \eqn{\mathrm{RSS}}, `ml()` gives the variance
#' estimate \eqn{\mathrm{RSS} / n}.
#'
#' The unpenalized part of a smooth is estimated apart from the rest of the curve, which is orthogonal to it over the rows
#' of the data. The log-likelihood is therefore the same for a smooth of `x` and for a smooth of `1 - x`. Other packages
#' can separate the two parts in another way, and then give a slightly different log-likelihood.
#'
#' @param information Either \code{\link{observed_info}} or \code{\link{expected_info}}, which chooses the matrix in
#'   the term \eqn{\frac{1}{2}\log|H|}: the observed second derivatives or the expected information \eqn{I_E}. It does
#'   not change the search over the coefficients, which has its own option, `inner_information` of
#'   \code{\link{laplace_control}}. \code{\link{auto_info}} is refused.
#' @param integral How the random effects are integrated out: \code{\link{laplace_approximation}} (the default), which is
#'   the formula above, or \code{\link{adaptive_quadrature}}, which is slower and more accurate with few rows for each
#'   level. With `adaptive_quadrature()`, `information` must be `observed_info()`.
#'
#' @return A `laplace_outer_criterion` object.
#' @references
#' Tierney, L. and Kadane, J. B. (1986). Accurate approximations for posterior moments and marginal densities. *Journal of
#' the American Statistical Association*, 81(393), 82--86. \doi{10.1080/01621459.1986.10478240}
#'
#' Skaug, H. J. and Fournier, D. A. (2006). Automatic approximation of the marginal likelihood in non-Gaussian
#' hierarchical models. *Computational Statistics & Data Analysis*, 51(2), 699--709.
#' \doi{10.1016/j.csda.2006.03.005}
#'
#' Kristensen, K., Nielsen, A., Berg, C. W., Skaug, H. and Bell, B. M. (2016). TMB: automatic differentiation and
#' Laplace approximation. *Journal of Statistical Software*, 70(5), 1--21. \doi{10.18637/jss.v070.i05}
#' @seealso \code{\link{reml}}, \code{\link{observed_info}}, \code{\link{expected_info}},
#'   \code{\link{adaptive_quadrature}}, \code{\link{laplace}}, \code{\link{check_model}}
#' @examples
#' ml(information = observed_info())
#' ml(information = expected_info())
#' ml(integral = adaptive_quadrature(points = 15))
#' @export
ml <- function(information = observed_info(), integral = laplace_approximation()) {
  exact_arguments("ml")
  criterion <- outer_criterion("ml", information)
  check_object(integral, integral_class, "integral", "`ml()`", "laplace_approximation()` or `adaptive_quadrature()")
  if (integral@name == "adaptive_quadrature" && information@name == "expected_info") {
    stop_laplace(
      "conflict", "`adaptive_quadrature()` does not use `information`, and `expected_info()` is given.",
      "Leave one of the two out.", "`ml()`", "integral"
    )
  }
  criterion@values$integral <- integral
  criterion
}

#' Laplace approximation of the integral over the random effects
#'
#' The default of `integral` in \code{\link{ml}}.
#' The log-likelihood given the effects, plus the log-density of the effects, is replaced by a parabola around its
#' maximum, and the integral of the exponential of a parabola is known.
#'
#' The approximation is exact when the response is Gaussian, the effects are normal and they enter the mean with
#' \code{\link{identity_link}}.
#' Otherwise its error is larger when there are few rows for each level.
#' \code{\link{adaptive_quadrature}} computes the integral more accurately.
#'
#' @return A `laplace_integral` object.
#' @seealso \code{\link{adaptive_quadrature}}, \code{\link{ml}}
#' @examples
#' ml(integral = laplace_approximation())
#' @export
laplace_approximation <- function() {
  exact_arguments("laplace_approximation")
  integral_class(name = "laplace_approximation", values = list())
}

#' Adaptive Gauss-Hermite quadrature over the random effects
#'
#' For `integral` in \code{\link{ml}}: the likelihood of each level is computed as a weighted sum over some values of its
#' random effects, called points, in place of the Laplace approximation.
#' It is useful when each level has few rows, for example to compare two distribs of the effects with
#' \code{\link{AIC.laplace_fit}}.
#'
#' With one effect for each level, let \eqn{b} be the effect of level \eqn{g}, \eqn{F} the cumulative distribution function of its distrib, and
#' \eqn{z = \Phi^{-1}\{F(b)\}} its normal score, where \eqn{\Phi} is the standard normal cumulative distribution function.
#' With \eqn{\ell_g(b)} the log-likelihood of the rows of the level given \eqn{b}, the likelihood of the level is
#' \deqn{L_g = \int \exp\{\ell_g(b)\}\, \phi(z)\, dz
#'   \approx \sum_{k = 1}^{K} \omega_k\, w\, \exp\{\ell_g(b_k)\}\, \phi(z_k)\, e^{x_k^2 / 2},
#'   \qquad z_k = m + w x_k, \quad b_k = F^{-1}\{\Phi(z_k)\},}
#' where \eqn{\phi} is the standard normal density, \eqn{K} is `points`, \eqn{x_k} and \eqn{\omega_k} are the points and
#' the weights of the Gauss-Hermite rule for \eqn{e^{-x^2 / 2}}, \eqn{m} is the value of \eqn{z} with the largest
#' density given the data, and \eqn{w = P^{-1/2}}, with \eqn{P} minus the second derivative at \eqn{m} of
#' the logarithm of the function under the integral (Pinheiro and Bates, 1995).
#'
#' With two effects for each level, the sum is over the \eqn{K^2} pairs of their points.
#'
#' At the estimates the log-likelihood is computed again with \eqn{2K + 1} points for each effect.
#' \code{\link{convergence}} shows how much it changes, and says when it changes by more than 0.1: more points are needed
#' then.
#'
#' The search starts from the estimates by the Laplace approximation, unless \code{\link{laplace}} is given starting values.
#' When the effects or the response have few degrees of freedom, 15 points can be too few: compare the fit with one with
#' more points.
#' With a Student t response or with \code{\link{nl}} in an equation, the likelihood of a level can have more than one
#' maximum in its effect. The search looks for the highest one, and \code{\link{convergence}} says when some levels were
#' left at a lower one: do not use the fit then.
#'
#' \code{\link{AIC.laplace_fit}}, \code{\link{BIC.laplace_fit}} and \code{\link{anova.laplace_fit}} compare fits with
#' `adaptive_quadrature()` with each other, also when `points` is not the same, but not with fits that use
#' \code{\link{laplace_approximation}}.
#'
#' The model must have one grouping variable with one or two effects for each level, and a response of one variable.
#' Two effects can be in one term, such as `random(1 + x | g)`, in two terms, or in the equations of two parameters. They can
#' be independent, have \code{\link{mvgaussian1_distrib}}, or be joined by \code{\link{gaussian_copula}} or
#' \code{\link{student_t_copula}}, and \code{\link{mvstudent_t1_distrib}} is refused. The degrees of freedom `nu` of
#' `student_t_copula()` are estimated at 2 or more.
#' Smooths, penalized terms, a second grouping variable, equations of the hyperparameters, `gas()`,
#' break-points, mixtures, hidden Markov chains, and \code{\link{laplace1_distrib}} or
#' \code{\link{exponential_distrib}} for the effects are refused.
#' \code{\link{reml}} has only the Laplace approximation.
#'
#' @param points Number of points for each effect of a level, a whole number from 3 to 100, or `NULL`. If `NULL` (the
#'   default), it is 15 with one effect for each level and 9 with two. The time of the fit grows with the number of points
#'   with one effect, and with its square with two.
#'
#' @return A `laplace_integral` object.
#' @references
#' Pinheiro, J. C. and Bates, D. M. (1995). Approximations to the log-likelihood function in the nonlinear mixed-effects
#' model. *Journal of Computational and Graphical Statistics*, 4(1), 12--35. \doi{10.1080/10618600.1995.10474663}
#' @seealso \code{\link{laplace_approximation}}, \code{\link{ml}}, \code{\link{convergence}}
#' @examples
#' adaptive_quadrature(points = 25)
#'
#' \dontrun{
#' # 100 groups of 3 rows with a response 0 or 1
#' set.seed(1)
#' d <- data.frame(g = gl(n = 100, k = 3), x = rnorm(n = 300))
#' d$y <- rbinom(n = 300, size = 1, prob = plogis(d$x + rnorm(n = 100)[d$g]))
#' m <- laplace_model(
#'   response = y,
#'   distrib = bernoulli_distrib(),
#'   formula = list(mu ~ 1 + x + random(1 | g))
#' )
#' f <- laplace(
#'   model = m,
#'   data = d,
#'   outer_criterion = ml(integral = adaptive_quadrature(points = 15))
#' )
#' summary(object = f)
#' convergence(object = f)
#' }
#' @export
adaptive_quadrature <- function(points = NULL) {
  exact_arguments("adaptive_quadrature")
  if (!is.null(points)) points <- check_number(points, "points", "`adaptive_quadrature()`", lower = 3, upper = 100, whole = TRUE)
  integral_class(name = "adaptive_quadrature", values = list(points = points))
}

#' Restricted maximum likelihood criterion
#'
#' Builds the restricted maximum likelihood criterion for `outer_criterion` of \code{\link{laplace}} and
#' \code{\link{check_model}}.
#'
#' Writing
#' \deqn{F(x; u) = -\sum_{i=1}^{n} w_i \ell_i(x) + \sum_t \mathrm{pen}_t\bigl(x; \theta_t(u)\bigr)}
#' for minus the log-likelihood plus the penalties, where \eqn{w_i} is the weight of row \eqn{i}, \eqn{\ell_i} is its
#' log-likelihood, and \eqn{\mathrm{pen}_t} is the penalty of term \eqn{t}, which is minus the log-density of its
#' coefficients, `reml()` minimizes the Laplace approximation to minus the
#' restricted log marginal likelihood (Patterson and Thompson, 1971; Harville, 1974; Wood, 2011),
#' \deqn{V(u) = F(\hat x; u) + \frac{1}{2}\log|H| - \frac{q}{2}\log(2\pi),}
#' over the vector \eqn{u}, which holds the hyperparameters and, for the parameters other than the mean, the unpenalized
#' coefficients and the unpenalized part of each smooth. The \eqn{q} coefficients that are integrated out are the
#' penalized ones and, unlike in \code{\link{ml}}, also the unpenalized coefficients of the mean and the unpenalized part
#' of its smooths. In small samples this reduces the downward bias of
#' the estimated standard deviations. Here \eqn{\hat x} minimizes \eqn{F} over those \eqn{q} coefficients, and \eqn{H}
#' is the matrix of second derivatives of \eqn{F} in them at \eqn{\hat x} (replaced by the expected information
#' \eqn{I_E} when `information = expected_info()`).
#' Two fits made with `reml()` can be compared only when they have the same unpenalized coefficients and, for any smooth
#' with `by` or whose penalty leaves more than a constant unpenalized, the same smooth terms, basis, and number of
#' basis functions `k`.
#' In a linear regression with \eqn{n} rows, \eqn{p} unpenalized coefficients, and residual sum of squares \eqn{\mathrm{RSS}},
#' `reml()` gives the variance estimate \eqn{\mathrm{RSS} / (n - p)}.
#'
#' When the position of a break-point has random effects, the average position and the change of slope are coefficients of
#' the mean, and are integrated out too. \code{\link{convergence}} reports when the approximation is not accurate there.
#'
#' @param information Either \code{\link{observed_info}} or \code{\link{expected_info}}, which chooses the matrix in
#'   the term \eqn{\frac{1}{2}\log|H|}: the observed second derivatives or the expected information \eqn{I_E}. It does
#'   not change the search over the coefficients, which has its own option, `inner_information` of
#'   \code{\link{laplace_control}}. \code{\link{auto_info}} is refused.
#'
#' @return A `laplace_outer_criterion` object.
#' @references
#' Patterson, H. D. and Thompson, R. (1971). Recovery of inter-block information when block sizes are unequal.
#' *Biometrika*, 58(3), 545--554. \doi{10.1093/biomet/58.3.545}
#'
#' Harville, D. A. (1974). Bayesian inference for variance components using only error contrasts. *Biometrika*, 61(2),
#' 383--385. \doi{10.1093/biomet/61.2.383}
#'
#' Wood, S. N. (2011). Fast stable restricted maximum likelihood and marginal likelihood estimation of semiparametric
#' generalized linear models. *Journal of the Royal Statistical Society Series B: Statistical Methodology*, 73(1), 3--36.
#' \doi{10.1111/j.1467-9868.2010.00749.x}
#' @seealso \code{\link{ml}}, \code{\link{observed_info}}, \code{\link{expected_info}}, \code{\link{laplace}},
#'   \code{\link{check_model}}
#' @examples
#' reml(information = observed_info())
#' reml(information = expected_info())
#' @export
reml <- function(information = observed_info()) {
  exact_arguments("reml")
  outer_criterion("reml", information)
}

outer_criterion <- function(name, information) {
  where <- paste0("`", name, "()`")
  check_object(information, information_class, "information", where, "observed_info()")
  if (information@name == "auto_info") {
    stop_laplace(
      "invalid_value", paste0(where, " takes `observed_info()` or `expected_info()`, not `auto_info()`."),
      argument = "information"
    )
  }
  outer_criterion_class(name = name, values = list(information = information))
}

#' Bayesian information criterion for sparse penalties
#'
#' Builds the conditional Bayesian information criterion for `sparse_criterion` of \code{\link{laplace}} and
#' \code{\link{check_model}}.
#'
#' The criterion minimizes
#' \deqn{\mathrm{BIC} = -2\ell(\hat x) + \tau \log m}
#' over the candidate values of the rate of a sparse penalty, such as `lasso()` (Schwarz, 1978; Wang, Li and Tsai,
#' 2007). Here \eqn{\ell(\hat x)} is the conditional log-likelihood at the estimates
#' \eqn{\hat x}, \eqn{m} is `observations`, and \eqn{\tau = \sum_j (P \mathcal{I})_{jj}} is the effective degrees of
#' freedom with hyperparameters treated as known (Zou, Hastie and Tibshirani, 2007), where \eqn{\mathcal{I}} is the
#' observed information of the log-likelihood, \eqn{P = (\mathcal{I} + H_S)^{-1}} is zero for held coefficients and
#' coefficients that the penalty sets to 0, and \eqn{H_S} is the matrix of second derivatives of the penalties. When
#' rows are grouped, `observations` can be set to an
#' effective sample size such as the number of groups (Delattre, Lavielle and Poursat, 2014).
#'
#' @param observations A positive finite number for \eqn{m} in \eqn{\log m}, or `NULL`. If `NULL`, \eqn{m} is the
#'   number of rows used, or the sum of their row weights when weights are supplied.
#'
#' @return A `laplace_sparse_criterion` object.
#' @references
#' Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics*, 6(2), 461--464.
#' \doi{10.1214/aos/1176344136}
#'
#' Delattre, M., Lavielle, M. and Poursat, M.-A. (2014). A note on BIC in mixed-effects models. *Electronic Journal of
#' Statistics*, 8(1), 456--475. \doi{10.1214/14-ejs890}
#'
#' Wang, H., Li, R. and Tsai, C. L. (2007). Tuning parameter selectors for the smoothly clipped absolute deviation method.
#' *Biometrika*, 94(3), 553--568. \doi{10.1093/biomet/asm053}
#'
#' Zou, H., Hastie, T. and Tibshirani, R. (2007). On the “degrees of freedom” of the lasso. *The Annals of Statistics*,
#' 35(5), 2173--2192. \doi{10.1214/009053607000000127}
#' @seealso \code{\link{aic}}, \code{\link{cv}}, \code{\link{penalty_path}}, \code{\link{laplace}},
#'   \code{\link{check_model}}
#' @examples
#' bic()
#' @export
bic <- function(observations = NULL) {
  exact_arguments("bic")
  if (!is.null(observations)) {
    observations <- check_number(observations, "observations", "`bic()`", lower = 0, closed = FALSE)
  }
  sparse_criterion_class(name = "bic", values = list(observations = observations))
}

#' Akaike information criterion for sparse penalties
#'
#' Builds the conditional Akaike information criterion for `sparse_criterion` of \code{\link{laplace}} and
#' \code{\link{check_model}}.
#'
#' The criterion minimizes
#' \deqn{\mathrm{AIC} = -2\ell(\hat x) + k\tau}
#' over the candidate values of the rate of a sparse penalty, such as `lasso()` (Akaike, 1974). Here \eqn{\ell(\hat
#' x)} is the conditional log-likelihood at the estimates \eqn{\hat x}, and
#' \eqn{\tau = \sum_j (P \mathcal{I})_{jj}} is the effective degrees of freedom with hyperparameters treated as known,
#' where \eqn{\mathcal{I}} is the observed information of the log-likelihood, \eqn{P = (\mathcal{I} + H_S)^{-1}} is zero
#' for held coefficients and coefficients that the penalty sets to 0, and \eqn{H_S} is the matrix of second
#' derivatives of the penalties.
#'
#' @param k Penalty weight per degree of freedom (a positive finite number). \code{\link{laplace}} and
#'   \code{\link{check_model}} accept only `2`.
#'
#' @return A `laplace_sparse_criterion` object.
#' @references
#' Akaike, H. (1974). A new look at the statistical model identification. *IEEE Transactions on Automatic Control*, 19(6),
#' 716--723. \doi{10.1109/tac.1974.1100705}
#' @seealso \code{\link{bic}}, \code{\link{cv}}, \code{\link{penalty_path}}, \code{\link{laplace}},
#'   \code{\link{check_model}}
#' @examples
#' aic(k = 2)
#' @export
aic <- function(k = 2) {
  exact_arguments("aic")
  sparse_criterion_class(name = "aic", values = list(k = check_number(k, "k", "`aic()`", lower = 0, closed = FALSE)))
}

#' Cross-validation criterion for sparse penalties
#'
#' Builds a \eqn{K}-fold cross-validation criterion for `sparse_criterion` of \code{\link{laplace}} and
#' \code{\link{check_model}}.
#'
#' For each candidate rate of a sparse penalty, such as `lasso()`,
#' the fit without fold \eqn{k} sets the weight of rows in fold \eqn{k} to zero (keeping smooth knots and factor levels
#' from all rows and placing random effects of held-out levels of `by` at zero; Stone, 1974). When `by` is given, all
#' rows with the same level of `by` stay in the same fold (Roberts et al., 2017). The criterion chooses the candidate
#' that minimizes
#' \deqn{\sum_{k=1}^{K} s_k,}
#' where \eqn{s_k} is minus twice the sum of the weighted log-densities of rows in fold \eqn{k}. Ties favor the stronger
#' penalty, and candidates that fail to converge on all rows or in any fold are not chosen.
#'
#' @param nfolds Number of folds into which the data are divided (an integer of at least `2`).
#' @param by An unquoted name of a column in the data whose levels are never split across folds (for grouped or
#'   repeated-measures data), or `NULL`. If `NULL`, individual rows are split across folds.
#'
#' @return A `laplace_sparse_criterion` object.
#' @references
#' Stone, M. (1974). Cross-validatory choice and assessment of statistical predictions. *Journal of the Royal Statistical
#' Society Series B: Statistical Methodology*, 36(2), 111--133. \doi{10.1111/j.2517-6161.1974.tb00994.x}
#'
#' Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., Hauenstein, S., Lahoz-Monfort,
#' J. J., Schröder, B., Thuiller, W., Warton, D. I., Wintle, B. A., Hartig, F. and Dormann, C. F. (2017).
#' Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*,
#' 40(8), 913--929. \doi{10.1111/ecog.02881}
#' @seealso \code{\link{bic}}, \code{\link{aic}}, \code{\link{penalty_path}}, \code{\link{laplace}},
#'   \code{\link{check_model}}
#' @examples
#' cv(nfolds = 10)
#' cv(nfolds = 5, by = clinic)
#' @export
cv <- function(nfolds = 10, by = NULL) {
  exact_arguments("cv")
  nfolds <- check_number(nfolds, "nfolds", "`cv()`", lower = 2, whole = TRUE)
  by <- capture_column(substitute(by), parent.frame(), "by", "`cv()`")
  sparse_criterion_class(name = "cv", values = list(nfolds = nfolds, by = by))
}

#' Observed Fisher information
#'
#' Selects the observed Hessian \eqn{H = -\nabla^2 \ell(x) + \nabla^2 \mathrm{pen}} of the penalized negative
#' log-likelihood (Efron and Hinkley, 1978), where \eqn{\ell} is the weighted log-likelihood and \eqn{\mathrm{pen}} is
#' the sum of penalties.
#'
#' In \code{\link{ml}} and \code{\link{reml}}, \eqn{H} enters the determinant \eqn{\frac{1}{2}\log|H|}; in
#' `inner_information` of \code{\link{laplace_control}}, \eqn{H} forms the Newton steps over the coefficients.
#'
#' @return A `laplace_information` object.
#' @references
#' Efron, B. and Hinkley, D. V. (1978). Assessing the accuracy of the maximum likelihood estimator: Observed versus
#' expected Fisher information. *Biometrika*, 65(3), 457--483. \doi{10.1093/biomet/65.3.457}
#' @seealso \code{\link{expected_info}}, \code{\link{auto_info}}, \code{\link{ml}}, \code{\link{reml}},
#'   \code{\link{laplace_control}}
#' @examples
#' observed_info()
#' ml(information = observed_info())
#' @export
observed_info <- function() {
  exact_arguments("observed_info")
  information_class(name = "observed_info", values = list())
}

#' Expected Fisher information
#'
#' Selects the expected Fisher information matrix (Efron and Hinkley, 1978; Green, 1984), though not every model
#' provides it.
#'
#' The expected Fisher information matrix is
#' \deqn{I_E = \sum_{i=1}^{n} w_i X_i^\top J_i^\top I(\theta_i) J_i X_i + \nabla^2 \mathrm{pen},}
#' where \eqn{w_i} is row weight \eqn{i}, \eqn{X_i} maps the coefficients to the linear predictors \eqn{\eta},
#' \eqn{J_i = \partial\theta_i / \partial\eta}, \eqn{I(\theta_i)} is the expected Fisher information in the natural
#' parameters \eqn{\theta_i}, and \eqn{\nabla^2 \mathrm{pen}} is the penalty Hessian. In \code{\link{ml}} and
#' \code{\link{reml}}, \eqn{I_E} replaces \eqn{H} only inside \eqn{\frac{1}{2}\log|I_E|}; in `inner_information` of
#' \code{\link{laplace_control}}, \eqn{I_E} forms the Newton steps over the coefficients.
#'
#' @return A `laplace_information` object.
#' @references
#' Efron, B. and Hinkley, D. V. (1978). Assessing the accuracy of the maximum likelihood estimator: Observed versus
#' expected Fisher information. *Biometrika*, 65(3), 457--483. \doi{10.1093/biomet/65.3.457}
#'
#' Green, P. J. (1984). Iteratively reweighted least squares for maximum likelihood estimation, and some robust and
#' resistant alternatives. *Journal of the Royal Statistical Society Series B: Statistical Methodology*, 46(2), 149--170.
#' \doi{10.1111/j.2517-6161.1984.tb01288.x}
#' @seealso \code{\link{observed_info}}, \code{\link{auto_info}}, \code{\link{ml}}, \code{\link{reml}},
#'   \code{\link{laplace_control}}
#' @examples
#' expected_info()
#' ml(information = expected_info())
#' @export
expected_info <- function() {
  exact_arguments("expected_info")
  information_class(name = "expected_info", values = list())
}

#' Automatic Fisher information
#'
#' Uses the observed Hessian \eqn{H} of the penalized negative log-likelihood for the Newton steps over the coefficients
#' and switches to the expected Fisher information \eqn{I_E} when \eqn{H} is not positive definite (Efron and Hinkley,
#' 1978; Green, 1984).
#'
#' It is passed only to `inner_information` of \code{\link{laplace_control}}, and is refused by \code{\link{ml}} and
#' \code{\link{reml}}. If the model has no expected Fisher information, \eqn{H} is kept.
#'
#' @return A `laplace_information` object.
#' @references
#' Efron, B. and Hinkley, D. V. (1978). Assessing the accuracy of the maximum likelihood estimator: Observed versus
#' expected Fisher information. *Biometrika*, 65(3), 457--483. \doi{10.1093/biomet/65.3.457}
#'
#' Green, P. J. (1984). Iteratively reweighted least squares for maximum likelihood estimation, and some robust and
#' resistant alternatives. *Journal of the Royal Statistical Society Series B: Statistical Methodology*, 46(2), 149--170.
#' \doi{10.1111/j.2517-6161.1984.tb01288.x}
#' @seealso \code{\link{observed_info}}, \code{\link{expected_info}}, \code{\link{laplace_control}}, \code{\link{ml}},
#'   \code{\link{reml}}
#' @examples
#' auto_info()
#' laplace_control(inner_information = auto_info())
#' @export
auto_info <- function() {
  exact_arguments("auto_info")
  information_class(name = "auto_info", values = list())
}

#' CPU execution device
#'
#' Builds a CPU device specification that is passed to `device` of \code{\link{laplace}} and \code{\link{check_model}}.
#' Each fit may ask for its own number of threads. The estimates do not depend on it.
#'
#' @param threads An integer between `1` and `512` for the number of CPU threads, or `NULL`. If `NULL`,
#'   `getOption("laplace.threads")` is used when set, and otherwise one thread.
#'
#' @return A `laplace_device` object.
#' @seealso \code{\link{gpu_device}}, \code{\link{laplace}}, \code{\link{check_model}}, \code{\link{laplace_control}}
#' @examples
#' cpu_device(threads = 4)
#' @export
cpu_device <- function(threads = NULL) {
  exact_arguments("cpu_device")
  device_class(name = "cpu_device", values = list(threads = check_threads(threads, "`cpu_device()`")))
}

#' GPU execution device
#'
#' Builds a GPU device specification for the `device` argument of \code{\link{laplace}} and \code{\link{check_model}}.
#' GPU support is not included in the package, so \code{\link{laplace}} and \code{\link{check_model}} refuse it.
#'
#' @param threads An integer of at least `1` for the number of threads, or `NULL`.
#'
#' @return A `laplace_device` object.
#' @seealso \code{\link{cpu_device}}, \code{\link{laplace}}, \code{\link{check_model}}
#' @examples
#' gpu_device(threads = 4)
#' @export
gpu_device <- function(threads = NULL) {
  exact_arguments("gpu_device")
  device_class(name = "gpu_device", values = list(threads = check_threads(threads, "`gpu_device()`")))
}

check_threads <- function(threads, where, argument = "threads") {
  if (!is.null(threads)) check_number(threads, argument, where, lower = 1, upper = 512, whole = TRUE)
}

#' Control options for fitting
#'
#' Builds a control object with computation options that are passed to `control` of \code{\link{laplace}} and
#' \code{\link{check_model}}.
#'
#' An option equal to `NULL` takes its default.
#'
#' A fit has one or two searches. The inner search is over the coefficients. The outer search is over the hyperparameters, such
#' as the standard deviation of a random effect, and runs the inner search at each of its steps. A model without hyperparameters
#' to estimate has no outer search.
#'
#' Both searches use \code{\link{newton_optimizer}}, or \code{\link{proximal_newton_optimizer}} for the coefficients of a model
#' with sparse penalties. Another optimizer leads to the same estimates when it converges. In the inner search, Newton's method
#' starts again from the point where the other optimizer stopped and ends the search, so the tolerance of that optimizer
#' only says when Newton's method takes over. In the outer search, \code{\link{convergence}} reads the exact second
#' derivatives at the end, and the fit is not converged when the gain expected from another step is above `outer_tolerance`.
#'
#' When the data say little about a hyperparameter, \code{\link{bfgs_optimizer}} and
#' \code{\link{conjugate_gradient_optimizer}} can end before the maximum. The fit is then not converged, and its marginal
#' log-likelihood cannot be compared with that of another fit. Newton's method usually reaches the maximum in such a model.
#'
#' In a model whose break-points have random effects, only the outer search exists. Its default is
#' \code{\link{bfgs_optimizer}}, and \code{\link{newton_optimizer}} and \code{\link{trust_region_optimizer}} are refused.
#'
#' For `inner_information`, \code{\link{observed_info}} uses the observed second derivatives (Efron and Hinkley, 1978)
#' and \code{\link{expected_info}} uses the expected Fisher information (Green, 1984).
#'
#' A penalty such as \code{\link{lasso}} has a corner at 0, and Laplace's approximation is not accurate for a coefficient
#' close to the corner. When such a model also has hyperparameters estimated by marginal likelihood, those coefficients
#' are integrated with the corner kept in the integral. `orthant_limit` chooses between an exact sum and an approximation
#' of this integral by expectation propagation (Minka, 2001; Seeger, 2008). `cubic_correction` adds a correction to this
#' integral.
#'
#' @param inner_optimizer The optimizer of the search over the coefficients, such as `lbfgs_optimizer()`, or `NULL` for the default.
#'   A model with sparse penalties takes only \code{\link{proximal_newton_optimizer}} and
#'   \code{\link{proximal_gradient_optimizer}}, and every other model takes the others.
#' @param outer_optimizer The optimizer of the search over the hyperparameters, such as `bfgs_optimizer()`, or `NULL` for the
#'   default. The two proximal optimizers are refused.
#' @param inner_information Either \code{\link{observed_info}}, \code{\link{expected_info}}, \code{\link{auto_info}}, or
#'   `NULL`, the matrix used by the Newton steps of the search over the coefficients. If `NULL`,
#'   \code{\link{auto_info}} is used, except in models with sparse penalties and in mixtures of continuous distribs
#'   fitted without a marginal likelihood, which use \code{\link{observed_info}}.
#' @param cubic_correction If `TRUE`, adds to minus the log marginal likelihood a correction computed from the third
#'   derivatives of the log-likelihood. If `FALSE`, the correction is left out. If `NULL`, it is added when the
#'   integral is an exact sum and left out when it is approximated by expectation propagation. The option has effect
#'   only in the models described in the details.
#' @param orthant_limit An integer from `0` to `4`, or `NULL` (default `3`). When the model has at most this number of
#'   coefficients (or differences of coefficients) with such a penalty, the integral is an exact sum over the
#'   combinations of their signs. With more, it is approximated by expectation propagation.
#' @param inner_tolerance A positive finite number, or `NULL`. The search over the coefficients stops when the gain
#'   expected from another step falls below it. The expected gain is \eqn{\frac{1}{2} g^\top H^{-1} g}, where \eqn{g}
#'   is the gradient and \eqn{H} is the matrix of second derivatives. In a model with sparse penalties, the expected gain
#'   is \eqn{\frac{1}{2} d^\top H d}, where \eqn{d} is the next step.
#' @param outer_tolerance A positive finite number, or `NULL`. The search over the hyperparameters stops when the gain
#'   expected from another step, \eqn{\frac{1}{2} \nabla V^\top (\nabla^2 V)^{-1} \nabla V}, falls below it, where
#'   \eqn{V} is minus the log marginal likelihood.
#' @param max_iterations An integer of at least `1` for the maximum number of iterations per optimization run, or `NULL`.
#' @param restarts An integer of at least `1` for the number of starting points tried for a mixture or hidden Markov
#'   model, or `NULL`. The first starting point is deterministic, and subsequent starts are randomly perturbed. If `NULL`,
#'   the default is `5` for likelihood fits of mixtures or 2-state hidden Markov models, `10` for likelihood fits of 3-
#'   or 4-state hidden Markov models, and `1` otherwise.
#' @param memory_limit An integer of at least `1` for the largest amount of working memory, in bytes, that all the
#'   threads together may use, or `NULL`. If `NULL`, the default is 4 GiB.
#' @param break_point_intervals If `TRUE`, the fit also computes the likelihood ratio interval, at level 0.95, of the
#'   average position of each break-point, which takes several more fits. If `FALSE`, the fit leaves these intervals out
#'   and ends sooner, and \code{\link{confint.laplace_fit}} computes them when it is called. This option matters only for
#'   a model whose break-points have random effects (\code{\link{seg}}).
#' @param break_point_min_values An integer of at least `1`, or `NULL` for `3`. A break-point that is the same for all the rows
#'   must leave at least this number of different values of its variable on each side, and between two break-points. Take a
#'   larger number when a fit ends with a break-point near the end of the data and a standard deviation close to `0`.
#' @param keep_data If `TRUE`, the fitted model keeps the columns that it read. If `FALSE`, it keeps only their ranges
#'   and factor levels, so methods that need the rows again ask for `newdata`.
#' @param progress A function of one argument called after each iteration with a list containing `phase`, `iteration`,
#'   `coefficient_searches`, `value`, `decrement`, `elapsed_seconds`, `selection_fit`, and `selection_fits`, or `NULL`.
#'   Returning `FALSE` stops the fit at the last accepted point.
#'
#' @return A `laplace_control` object.
#' @references
#' Minka, T. P. (2001). Expectation propagation for approximate Bayesian inference. *Proceedings of the 17th Conference on
#' Uncertainty in Artificial Intelligence*, 362--369.
#'
#' Seeger, M. W. (2008). Bayesian inference and optimal design for the sparse linear model. *Journal of Machine Learning
#' Research*, 9, 759--813.
#'
#' Efron, B. and Hinkley, D. V. (1978). Assessing the accuracy of the maximum likelihood estimator: Observed versus
#' expected Fisher information. *Biometrika*, 65(3), 457--483. \doi{10.1093/biomet/65.3.457}
#'
#' Green, P. J. (1984). Iteratively reweighted least squares for maximum likelihood estimation, and some robust and
#' resistant alternatives. *Journal of the Royal Statistical Society Series B: Statistical Methodology*, 46(2), 149--170.
#' \doi{10.1111/j.2517-6161.1984.tb01288.x}
#' @seealso \code{\link{laplace}}, \code{\link{check_model}}, \code{\link{observed_info}}, \code{\link{expected_info}},
#'   \code{\link{auto_info}}, \code{\link{newton_optimizer}}, \code{\link{trust_region_optimizer}},
#'   \code{\link{bfgs_optimizer}}, \code{\link{lbfgs_optimizer}}, \code{\link{conjugate_gradient_optimizer}},
#'   \code{\link{barzilai_borwein_optimizer}}, \code{\link{gradient_descent_optimizer}}, \code{\link{adam_optimizer}},
#'   \code{\link{bundle_optimizer}}, \code{\link{nelder_mead_optimizer}}, \code{\link{compass_optimizer}},
#'   \code{\link{brent_optimizer}}, \code{\link{proximal_newton_optimizer}}, \code{\link{proximal_gradient_optimizer}}
#' @examples
#' laplace_control(outer_optimizer = bfgs_optimizer(max_iterations = 500))
#' laplace_control(max_iterations = 200, outer_tolerance = 1e-8)
#' @export
laplace_control <- function(inner_optimizer = NULL, outer_optimizer = NULL, inner_information = NULL, cubic_correction = NULL,
                            orthant_limit = NULL, inner_tolerance = NULL, outer_tolerance = NULL, max_iterations = NULL,
                            restarts = NULL, memory_limit = NULL, break_point_intervals = TRUE, break_point_min_values = NULL,
                            keep_data = TRUE, progress = NULL) {
  exact_arguments("laplace_control")
  where <- "`laplace_control()`"
  if (!is.null(inner_optimizer)) check_object(inner_optimizer, optimizer_class, "inner_optimizer", where, "newton_optimizer()")
  if (!is.null(outer_optimizer)) check_object(outer_optimizer, optimizer_class, "outer_optimizer", where, "bfgs_optimizer()")
  if (!is.null(inner_information)) {
    check_object(inner_information, information_class, "inner_information", where, "auto_info()")
  }
  if (!is.null(cubic_correction)) {
    check_flag(cubic_correction, "cubic_correction", where)
  }
  number <- function(x, argument, ...) if (!is.null(x)) check_number(x, argument, where, ...)
  if (!is.null(progress) && !is.function(progress)) {
    stop_laplace(
      "invalid_value", "`progress` must be a function of one argument.", where = where, argument = "progress"
    )
  }
  control_class(
    name = "laplace_control",
    values = list(
      inner_optimizer = inner_optimizer,
      outer_optimizer = outer_optimizer,
      inner_information = inner_information,
      cubic_correction = cubic_correction,
      orthant_limit = number(orthant_limit, "orthant_limit", lower = 0, upper = 4, whole = TRUE),
      inner_tolerance = number(inner_tolerance, "inner_tolerance", lower = 0, closed = FALSE),
      outer_tolerance = number(outer_tolerance, "outer_tolerance", lower = 0, closed = FALSE),
      max_iterations = number(max_iterations, "max_iterations", lower = 1, whole = TRUE),
      restarts = number(restarts, "restarts", lower = 1, whole = TRUE),
      memory_limit = number(memory_limit, "memory_limit", lower = 1, whole = TRUE),
      break_point_intervals = check_flag(break_point_intervals, "break_point_intervals", where),
      break_point_min_values = number(break_point_min_values, "break_point_min_values", lower = 1, whole = TRUE),
      keep_data = check_flag(keep_data, "keep_data", where),
      progress = progress
    )
  )
}
