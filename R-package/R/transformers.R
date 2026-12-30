#' Log transformation
#'
#' Builds the logarithmic transformer for \code{\link{transformed_distrib}}.
#' The response is the natural logarithm of a variable that follows the inner distrib.
#'
#' For a value \eqn{v \in (0, \infty)} from the inner distrib, the map is
#' \deqn{T(v) = \log(v),}
#' mapping onto \eqn{y \in (-\infty, \infty)} with inverse \eqn{h(y) = \exp(y)} and log-Jacobian \eqn{\log|h'(y)| = y}.
#' When the inner distrib can take values outside the domain of \eqn{T}, the density of the response does not
#' integrate to 1. In that case, restrict `distrib` to the domain with \code{\link{truncated_distrib}} first.
#'
#' @return A `laplace_transformer` transformer.
#' @seealso \code{\link{transformed_distrib}}, \code{\link{exp_transform}}, \code{\link{box_cox_transform}},
#'   \code{\link{log_link}}
#' @examples
#' log_transform()
#' transformed_distrib(distrib = gamma1_distrib(), transformer = log_transform())
#' @export
log_transform <- function() {
  exact_arguments("log_transform")
  transformer_class(name = "log_transform", values = list())
}

#' Exponential transformation
#'
#' Builds the exponential transformer for \code{\link{transformed_distrib}}.
#' The response is the exponential of a variable that follows the inner distrib.
#'
#' For a value \eqn{v \in (-\infty, \infty)} from the inner distrib, the map is
#' \deqn{T(v) = \exp(v),}
#' mapping onto \eqn{y \in (0, \infty)} with inverse \eqn{h(y) = \log(y)} and log-Jacobian
#' \eqn{\log|h'(y)| = -\log(y)}.
#'
#' @return A `laplace_transformer` transformer.
#' @seealso \code{\link{transformed_distrib}}, \code{\link{log_transform}}, \code{\link{softplus_transform}},
#'   \code{\link{gaussian1_distrib}}
#' @examples
#' exp_transform()
#' transformed_distrib(distrib = gaussian1_distrib(), transformer = exp_transform())
#' @export
exp_transform <- function() {
  exact_arguments("exp_transform")
  transformer_class(name = "exp_transform", values = list())
}

#' Logit transformation
#'
#' Builds the logit transformer for \code{\link{transformed_distrib}}.
#' The response is the log-odds of a variable in \eqn{(0, 1)} that follows the inner distrib.
#'
#' For a value \eqn{v \in (0, 1)} from the inner distrib, the map is (Berkson, 1944; McCullagh and Nelder, 1989)
#' \deqn{T(v) = \log\biggl(\frac{v}{1 - v}\biggr),}
#' mapping onto \eqn{y \in (-\infty, \infty)} with inverse \eqn{h(y) = 1 / \bigl(1 + \exp(-y)\bigr)} and log-Jacobian
#' \eqn{\log|h'(y)| = -y - 2\log\bigl(1 + \exp(-y)\bigr)}.
#' When the inner distrib can take values outside the domain of \eqn{T}, the density of the response does not
#' integrate to 1. In that case, restrict `distrib` to the domain with \code{\link{truncated_distrib}} first.
#'
#' @return A `laplace_transformer` transformer.
#' @references
#' Berkson, J. (1944). Application of the logistic function to bio-assay. *Journal of the American Statistical
#' Association*, 39(227), 357--365. \doi{10.1080/01621459.1944.10500699}
#'
#' McCullagh, P. and Nelder, J. A. (1989). Generalized Linear Models, 2nd edition. Chapman and Hall.
#' \doi{10.1007/978-1-4899-3242-6}
#' @seealso \code{\link{transformed_distrib}}, \code{\link{probit_transform}}, \code{\link{cauchit_transform}},
#'   \code{\link{cloglog_transform}}, \code{\link{logit_link}}
#' @examples
#' logit_transform()
#' transformed_distrib(distrib = beta_distrib(), transformer = logit_transform())
#' @export
logit_transform <- function() {
  exact_arguments("logit_transform")
  transformer_class(name = "logit_transform", values = list())
}

#' Probit transformation
#'
#' Builds the probit transformer for \code{\link{transformed_distrib}}.
#' The response is the standard Gaussian quantile of a variable in \eqn{(0, 1)} that follows the inner distrib.
#'
#' For a value \eqn{v \in (0, 1)} from the inner distrib, the map is (Bliss, 1934; Bliss, 1935)
#' \deqn{T(v) = \Phi^{-1}(v),}
#' where \eqn{\Phi} is the cumulative distribution function of the standard Gaussian law and \eqn{\Phi^{-1}} is its
#' quantile function. It maps onto \eqn{y \in (-\infty, \infty)} with inverse \eqn{h(y) = \Phi(y)} and log-Jacobian
#' \eqn{\log|h'(y)| = -\frac{1}{2}\log(2\pi) - \frac{y^2}{2}}.
#' When the inner distrib can take values outside the domain of \eqn{T}, the density of the response does not
#' integrate to 1. In that case, restrict `distrib` to the domain with \code{\link{truncated_distrib}} first.
#'
#' @return A `laplace_transformer` transformer.
#' @references
#' Bliss, C. I. (1934). The method of probits. *Science*, 79(2037), 38--39. \doi{10.1126/science.79.2037.38}
#'
#' Bliss, C. I. (1935). The calculation of the dosage-mortality curve. *Annals of Applied Biology*, 22(1), 134--167.
#' \doi{10.1111/j.1744-7348.1935.tb07713.x}
#' @seealso \code{\link{transformed_distrib}}, \code{\link{logit_transform}}, \code{\link{cauchit_transform}},
#'   \code{\link{cloglog_transform}}, \code{\link{probit_link}}
#' @examples
#' probit_transform()
#' transformed_distrib(distrib = beta_distrib(), transformer = probit_transform())
#' @export
probit_transform <- function() {
  exact_arguments("probit_transform")
  transformer_class(name = "probit_transform", values = list())
}

#' Cauchit transformation
#'
#' Builds the cauchit transformer for \code{\link{transformed_distrib}}.
#' The response is the standard Cauchy quantile of a variable in \eqn{(0, 1)} that follows the inner distrib.
#'
#' For a value \eqn{v \in (0, 1)} from the inner distrib, the map is (Koenker and Yoon, 2009)
#' \deqn{T(v) = \tan\biggl(\pi \biggl(v - \frac{1}{2}\biggr)\biggr),}
#' mapping onto \eqn{y \in (-\infty, \infty)} with inverse \eqn{h(y) = \frac{1}{2} + \frac{\arctan(y)}{\pi}} and
#' log-Jacobian \eqn{\log|h'(y)| = -\log(\pi) - \log(1 + y^2)}.
#' When the inner distrib can take values outside the domain of \eqn{T}, the density of the response does not
#' integrate to 1. In that case, restrict `distrib` to the domain with \code{\link{truncated_distrib}} first.
#'
#' @return A `laplace_transformer` transformer.
#' @references
#' Koenker, R. and Yoon, J. (2009). Parametric links for binary choice models: A Fisherian--Bayesian colloquy. *Journal of
#' Econometrics*, 152(2), 120--130. \doi{10.1016/j.jeconom.2009.01.009}
#' @seealso \code{\link{transformed_distrib}}, \code{\link{logit_transform}}, \code{\link{probit_transform}},
#'   \code{\link{cloglog_transform}}, \code{\link{cauchit_link}}
#' @examples
#' cauchit_transform()
#' transformed_distrib(distrib = beta_distrib(), transformer = cauchit_transform())
#' @export
cauchit_transform <- function() {
  exact_arguments("cauchit_transform")
  transformer_class(name = "cauchit_transform", values = list())
}

#' Complementary log-log transformation
#'
#' Builds the complementary log-log transformer for \code{\link{transformed_distrib}}.
#' The response is the complementary log-log of a variable in \eqn{(0, 1)} that follows the inner distrib.
#'
#' For a value \eqn{v \in (0, 1)} from the inner distrib, the map is (Fisher, 1922; McCullagh and Nelder, 1989)
#' \deqn{T(v) = \log(-\log(1 - v)),}
#' mapping onto \eqn{y \in (-\infty, \infty)} with inverse \eqn{h(y) = 1 - \exp(-\exp(y))} and log-Jacobian
#' \eqn{\log|h'(y)| = y - \exp(y)}.
#' When the inner distrib can take values outside the domain of \eqn{T}, the density of the response does not
#' integrate to 1. In that case, restrict `distrib` to the domain with \code{\link{truncated_distrib}} first.
#'
#' @return A `laplace_transformer` transformer.
#' @references
#' Fisher, R. A. (1922). On the mathematical foundations of theoretical statistics. *Philosophical Transactions of the
#' Royal Society of London. Series A, Containing Papers of a Mathematical or Physical Character*, 222(594-604), 309--368.
#' \doi{10.1098/rsta.1922.0009}
#'
#' McCullagh, P. and Nelder, J. A. (1989). Generalized Linear Models, 2nd edition. Chapman and Hall.
#' \doi{10.1007/978-1-4899-3242-6}
#' @seealso \code{\link{transformed_distrib}}, \code{\link{loglog_transform}}, \code{\link{logit_transform}},
#'   \code{\link{probit_transform}}, \code{\link{cloglog_link}}
#' @examples
#' cloglog_transform()
#' transformed_distrib(distrib = beta_distrib(), transformer = cloglog_transform())
#' @export
cloglog_transform <- function() {
  exact_arguments("cloglog_transform")
  transformer_class(name = "cloglog_transform", values = list())
}

#' Log-log transformation
#'
#' Builds the log-log transformer for \code{\link{transformed_distrib}}.
#' The response is the negative double logarithm of a variable in \eqn{(0, 1)} that follows the inner distrib.
#'
#' For a value \eqn{v \in (0, 1)} from the inner distrib, the map is (Prentice, 1976; McCullagh and Nelder, 1989)
#' \deqn{T(v) = -\log(-\log(v)),}
#' mapping onto \eqn{y \in (-\infty, \infty)} with inverse \eqn{h(y) = \exp(-\exp(-y))} and log-Jacobian
#' \eqn{\log|h'(y)| = -y - \exp(-y)}.
#' When the inner distrib can take values outside the domain of \eqn{T}, the density of the response does not
#' integrate to 1. In that case, restrict `distrib` to the domain with \code{\link{truncated_distrib}} first.
#'
#' @return A `laplace_transformer` transformer.
#' @references
#' Prentice, R. L. (1976). A generalization of the probit and logit methods for dose response curves. *Biometrics*, 32(4),
#' 761--768. \doi{10.2307/2529262}
#'
#' McCullagh, P. and Nelder, J. A. (1989). Generalized Linear Models, 2nd edition. Chapman and Hall.
#' \doi{10.1007/978-1-4899-3242-6}
#' @seealso \code{\link{transformed_distrib}}, \code{\link{cloglog_transform}}, \code{\link{logit_transform}},
#'   \code{\link{probit_transform}}, \code{\link{loglog_link}}
#' @examples
#' loglog_transform()
#' transformed_distrib(distrib = beta_distrib(), transformer = loglog_transform())
#' @export
loglog_transform <- function() {
  exact_arguments("loglog_transform")
  transformer_class(name = "loglog_transform", values = list())
}

#' Inverse transformation
#'
#' Builds the reciprocal transformer for \code{\link{transformed_distrib}}.
#' The response is the reciprocal of a variable that follows the inner distrib.
#'
#' For a value \eqn{v \in (0, \infty)} from the inner distrib, the map is
#' \deqn{T(v) = \frac{1}{v},}
#' mapping onto \eqn{y \in (0, \infty)} with inverse \eqn{h(y) = 1 / y} and log-Jacobian
#' \eqn{\log|h'(y)| = -2\log(y)}.
#' When the inner distrib can take values outside the domain of \eqn{T}, the density of the response does not
#' integrate to 1. In that case, restrict `distrib` to the domain with \code{\link{truncated_distrib}} first.
#'
#' @return A `laplace_transformer` transformer.
#' @seealso \code{\link{transformed_distrib}}, \code{\link{inverse_sq_transform}}, \code{\link{power_transform}},
#'   \code{\link{log_transform}}, \code{\link{inverse_link}}
#' @examples
#' inverse_transform()
#' transformed_distrib(distrib = gamma1_distrib(), transformer = inverse_transform())
#' @export
inverse_transform <- function() {
  exact_arguments("inverse_transform")
  transformer_class(name = "inverse_transform", values = list())
}

#' Inverse square transformation
#'
#' Builds the inverse-square transformer for \code{\link{transformed_distrib}}.
#' The response is the reciprocal square of a variable that follows the inner distrib.
#'
#' For a value \eqn{v \in (0, \infty)} from the inner distrib, the map is
#' \deqn{T(v) = \frac{1}{v^2},}
#' mapping onto \eqn{y \in (0, \infty)} with inverse \eqn{h(y) = y^{-1/2}} and log-Jacobian
#' \eqn{\log|h'(y)| = -\log(2) - \frac{3}{2}\log(y)}.
#' When the inner distrib can take values outside the domain of \eqn{T}, the density of the response does not
#' integrate to 1. In that case, restrict `distrib` to the domain with \code{\link{truncated_distrib}} first.
#'
#' @return A `laplace_transformer` transformer.
#' @seealso \code{\link{transformed_distrib}}, \code{\link{inverse_transform}}, \code{\link{power_transform}},
#'   \code{\link{sqrt_transform}}, \code{\link{inverse_sq_link}}
#' @examples
#' inverse_sq_transform()
#' transformed_distrib(distrib = gamma1_distrib(), transformer = inverse_sq_transform())
#' @export
inverse_sq_transform <- function() {
  exact_arguments("inverse_sq_transform")
  transformer_class(name = "inverse_sq_transform", values = list())
}

#' Square root transformation
#'
#' Builds the square root transformer for \code{\link{transformed_distrib}}.
#' The response is the square root of a variable that follows the inner distrib.
#'
#' For a value \eqn{v \in (0, \infty)} from the inner distrib, the map is
#' \deqn{T(v) = \sqrt{v},}
#' mapping onto \eqn{y \in (0, \infty)} with inverse \eqn{h(y) = y^2} and log-Jacobian \eqn{\log|h'(y)| = \log(2y)}.
#' When the inner distrib can take values outside the domain of \eqn{T}, the density of the response does not
#' integrate to 1. In that case, restrict `distrib` to the domain with \code{\link{truncated_distrib}} first.
#'
#' @return A `laplace_transformer` transformer.
#' @seealso \code{\link{transformed_distrib}}, \code{\link{power_transform}}, \code{\link{inverse_sq_transform}},
#'   \code{\link{log_transform}}, \code{\link{sqrt_link}}
#' @examples
#' sqrt_transform()
#' transformed_distrib(distrib = gamma1_distrib(), transformer = sqrt_transform())
#' @export
sqrt_transform <- function() {
  exact_arguments("sqrt_transform")
  transformer_class(name = "sqrt_transform", values = list())
}

#' Inverse hyperbolic tangent transformation
#'
#' Builds the inverse hyperbolic tangent transformer for \code{\link{transformed_distrib}}.
#' The response is the inverse hyperbolic tangent of a variable in \eqn{(-1, 1)} that follows the inner distrib.
#'
#' For a value \eqn{v \in (-1, 1)} from the inner distrib, the map is (Fisher, 1915)
#' \deqn{T(v) = \operatorname{atanh}(v),}
#' mapping onto \eqn{y \in (-\infty, \infty)} with inverse \eqn{h(y) = \tanh(y)} and log-Jacobian
#' \eqn{\log|h'(y)| = -2\log\cosh(y)}.
#' When the inner distrib can take values outside the domain of \eqn{T}, the density of the response does not
#' integrate to 1. In that case, restrict `distrib` to the domain with \code{\link{truncated_distrib}} first.
#'
#' @return A `laplace_transformer` transformer.
#' @references
#' Fisher, R. A. (1915). Frequency distribution of the values of the correlation coefficient in samples from an
#' indefinitely large population. *Biometrika*, 10(4), 507--521. \doi{10.1093/biomet/10.4.507}
#' @seealso \code{\link{transformed_distrib}}, \code{\link{asinh_transform}}, \code{\link{logit_transform}},
#'   \code{\link{bounded_transform}}, \code{\link{rhobit_link}}
#' @examples
#' atanh_transform()
#' transformed_distrib(distrib = beta_distrib(), transformer = atanh_transform())
#' @export
atanh_transform <- function() {
  exact_arguments("atanh_transform")
  transformer_class(name = "atanh_transform", values = list())
}

#' Inverse hyperbolic sine transformation
#'
#' Builds the inverse hyperbolic sine transformer for \code{\link{transformed_distrib}}.
#' The response is the inverse hyperbolic sine of a variable that follows the inner distrib.
#'
#' For a value \eqn{v \in (-\infty, \infty)} from the inner distrib, the map is (Johnson, 1949; Burbidge, Magee and Robb,
#' 1988)
#' \deqn{T(v) = \operatorname{asinh}(v),}
#' mapping onto \eqn{y \in (-\infty, \infty)} with inverse \eqn{h(y) = \sinh(y)} and log-Jacobian
#' \eqn{\log|h'(y)| = \log\cosh(y)}.
#'
#' @return A `laplace_transformer` transformer.
#' @references
#' Johnson, N. L. (1949). Systems of frequency curves generated by methods of translation. *Biometrika*, 36(1-2),
#' 149--176. \doi{10.1093/biomet/36.1-2.149}
#'
#' Burbidge, J. B., Magee, L. and Robb, A. L. (1988). Alternative transformations to handle extreme values of the
#' dependent variable. *Journal of the American Statistical Association*, 83(401), 123--127.
#' \doi{10.1080/01621459.1988.10478575}
#' @seealso \code{\link{transformed_distrib}}, \code{\link{atanh_transform}}, \code{\link{yeo_johnson_transform}},
#'   \code{\link{affine_transform}}
#' @examples
#' asinh_transform()
#' transformed_distrib(distrib = gaussian1_distrib(), transformer = asinh_transform())
#' @export
asinh_transform <- function() {
  exact_arguments("asinh_transform")
  transformer_class(name = "asinh_transform", values = list())
}

#' Affine transformation
#'
#' Builds a shift-and-scale transformer for \code{\link{transformed_distrib}}.
#' The response is a shifted and rescaled copy of a variable that follows the inner distrib.
#'
#' For a value \eqn{v \in (-\infty, \infty)} from the inner distrib, the map is
#' \deqn{T(v) = \frac{v - \mu_0}{\sigma_0},}
#' where \eqn{\mu_0} is `location` and \eqn{\sigma_0 \ne 0} is `scale`, mapping onto \eqn{y \in (-\infty, \infty)} with
#' inverse \eqn{h(y) = \mu_0 + \sigma_0 y} and log-Jacobian \eqn{\log|h'(y)| = \log|\sigma_0|}.
#'
#' @param location Finite location \eqn{\mu_0} subtracted from the inner variable. It has no default.
#' @param scale Finite scale \eqn{\sigma_0 \ne 0} dividing the shifted variable. It has no default.
#'
#' @return A `laplace_transformer` transformer.
#' @seealso \code{\link{transformed_distrib}}, \code{\link{power_transform}}, \code{\link{box_cox_transform}},
#'   \code{\link{asinh_transform}}
#' @examples
#' affine_transform(location = 1, scale = 2)
#' @export
affine_transform <- function(location, scale) {
  exact_arguments("affine_transform")
  where <- "`affine_transform()`"
  check_required(missing(location), "location", where)
  check_required(missing(scale), "scale", where)
  values <- list(location = check_number(location, "location", where), scale = check_nonzero(scale, "scale", where))
  transformer_class(name = "affine_transform", values = values)
}

#' Power transformation
#'
#' Builds a power transformer for \code{\link{transformed_distrib}}.
#' The response is a variable that follows the inner distrib raised to `exponent`.
#'
#' For a value \eqn{v \in (0, \infty)} from the inner distrib and `exponent` \eqn{p \ne 0}, the map is (Tukey, 1957; Box and
#' Cox, 1964)
#' \deqn{T(v) = v^p,}
#' mapping onto \eqn{y \in (0, \infty)} with inverse \eqn{h(y) = y^{1/p}} and log-Jacobian
#' \eqn{\log|h'(y)| = -\log|p| + \bigl(\frac{1}{p} - 1\bigr)\log(y)}.
#' When the inner distrib can take values outside the domain of \eqn{T}, the density of the response does not
#' integrate to 1. In that case, restrict `distrib` to the domain with \code{\link{truncated_distrib}} first.
#'
#' @param exponent Finite exponent \eqn{p \ne 0} of the power. It has no default.
#'
#' @return A `laplace_transformer` transformer.
#' @references
#' Tukey, J. W. (1957). On the comparative anatomy of transformations. *The Annals of Mathematical Statistics*, 28(3),
#' 602--632. \doi{10.1214/aoms/1177706875}
#'
#' Box, G. E. P. and Cox, D. R. (1964). An analysis of transformations. *Journal of the Royal Statistical Society Series B:
#' Statistical Methodology*, 26(2), 211--243. \doi{10.1111/j.2517-6161.1964.tb00553.x}
#' @seealso \code{\link{transformed_distrib}}, \code{\link{box_cox_transform}}, \code{\link{sqrt_transform}},
#'   \code{\link{inverse_transform}}, \code{\link{power_link}}
#' @examples
#' power_transform(exponent = 0.5)
#' @export
power_transform <- function(exponent) {
  exact_arguments("power_transform")
  where <- "`power_transform()`"
  check_required(missing(exponent), "exponent", where)
  transformer_class(name = "power_transform", values = list(exponent = check_nonzero(exponent, "exponent", where)))
}

#' Softplus transformation
#'
#' Builds the softplus transformer for \code{\link{transformed_distrib}}.
#' The response is a smooth logarithmic map of a positive variable that follows the inner distrib.
#'
#' For a value \eqn{v \in (0, \infty)} from the inner distrib, the map is
#' \deqn{T(v) = \frac{\log(\exp(s v) - 1)}{s},}
#' where \eqn{s > 0} is `sharpness`, mapping onto \eqn{y \in (-\infty, \infty)} with the softplus inverse
#' \eqn{h(y) = \log\bigl(1 + \exp(s y)\bigr) / s} (Dugas et al., 2001) and log-Jacobian
#' \eqn{\log|h'(y)| = -\log\bigl(1 + \exp(-s y)\bigr)}.
#' When the inner distrib can take values outside the domain of \eqn{T}, the density of the response does not
#' integrate to 1. In that case, restrict `distrib` to the domain with \code{\link{truncated_distrib}} first.
#'
#' @param sharpness Sharpness \eqn{s > 0}. As \eqn{s} increases, \eqn{T(v)} approaches \eqn{v} for \eqn{v > 0} and
#'   \eqn{T^{-1}(y)} approaches \eqn{\max(0, y)} more closely. The default is `1`.
#'
#' @return A `laplace_transformer` transformer.
#' @references
#' Dugas, C., Bengio, Y., Bélisle, F., Nadeau, C. and Garcia, R. (2001). Incorporating second-order functional knowledge
#' for better option pricing. *Advances in Neural Information Processing Systems*, 13, 472--478.
#' @seealso \code{\link{transformed_distrib}}, \code{\link{log_transform}}, \code{\link{exp_transform}},
#'   \code{\link{bounded_transform}}, \code{\link{softplus_link}}
#' @examples
#' softplus_transform()
#' softplus_transform(sharpness = 2)
#' @export
softplus_transform <- function(sharpness = 1) {
  exact_arguments("softplus_transform")
  sharpness <- check_number(sharpness, "sharpness", "`softplus_transform()`", lower = 0, closed = FALSE)
  transformer_class(name = "softplus_transform", values = list(sharpness = sharpness))
}

#' Bounded transformation
#'
#' Builds a bounded transformer for \code{\link{transformed_distrib}}.
#' The response is a log-ratio transformation when both ends are finite, or a shifted logarithm when only one end is
#' finite.
#'
#' When both `lower` (\eqn{a}) and `upper` (\eqn{b}) are given, for \eqn{v \in (a, b)}, the map is Johnson's \eqn{S_B}
#' transformation (Johnson, 1949)
#' \deqn{T(v) = \log(v - a) - \log(b - v),}
#' mapping onto \eqn{y \in (-\infty, \infty)} with inverse \eqn{h(y) = a + (b - a) / \bigl(1 + \exp(-y)\bigr)} and
#' log-Jacobian \eqn{\log|h'(y)| = \log(b - a) - y - 2\log\bigl(1 + \exp(-y)\bigr)}.
#' When only `lower` is given (`upper = NULL`), the map for \eqn{v \in (a, \infty)} is \eqn{T(v) = \log(v - a)},
#' mapping onto \eqn{y \in (-\infty, \infty)} with inverse \eqn{h(y) = a + \exp(y)} and log-Jacobian
#' \eqn{\log|h'(y)| = y}.
#' When only `upper` is given (`lower = NULL`), the map for \eqn{v \in (-\infty, b)} is \eqn{T(v) = -\log(b - v)},
#' mapping onto \eqn{y \in (-\infty, \infty)} with inverse \eqn{h(y) = b - \exp(-y)} and log-Jacobian
#' \eqn{\log|h'(y)| = -y}.
#' When the inner distrib can take values outside the domain of \eqn{T}, the density of the response does not
#' integrate to 1. In that case, restrict `distrib` to the domain with \code{\link{truncated_distrib}} first.
#'
#' @param lower Finite lower bound \eqn{a} of the inner variable, or `NULL` for no lower bound. The default is `NULL`.
#'   At least one of `lower` and `upper` must be given, and `lower` must be less than `upper`.
#' @param upper Finite upper bound \eqn{b} of the inner variable, or `NULL` for no upper bound. The default is `NULL`.
#'   At least one of `lower` and `upper` must be given, and `lower` must be less than `upper`.
#'
#' @return A `laplace_transformer` transformer.
#' @references
#' Johnson, N. L. (1949). Systems of frequency curves generated by methods of translation. *Biometrika*, 36(1-2),
#' 149--176. \doi{10.1093/biomet/36.1-2.149}
#' @seealso \code{\link{transformed_distrib}}, \code{\link{logit_transform}}, \code{\link{log_transform}},
#'   \code{\link{truncated_distrib}}, \code{\link{bounded_link}}
#' @examples
#' bounded_transform(lower = 0, upper = 1)
#' bounded_transform(lower = 0)
#' @export
bounded_transform <- function(lower = NULL, upper = NULL) {
  exact_arguments("bounded_transform")
  transformer_class(name = "bounded_transform", values = check_ends(lower, upper, "`bounded_transform()`"))
}

#' Box-Cox transformation
#'
#' Builds a Box-Cox transformer with a fixed exponent for \code{\link{transformed_distrib}}.
#' A transformed response whose exponent is estimated by the model is \code{\link{box_cox_response}}.
#'
#' For a value \eqn{v \in (0, \infty)} from the inner distrib and `exponent` \eqn{p}, the map is (Box and Cox, 1964)
#' \deqn{T(v) = \frac{v^p - 1}{p}}
#' when \eqn{p \ne 0}, and \deqn{T(v) = \log(v)} when \eqn{p = 0}. The range of \eqn{Y} is \eqn{(-1/p, \infty)} when
#' \eqn{p > 0}, \eqn{(-\infty, -1/p)} when \eqn{p < 0}, and \eqn{(-\infty, \infty)} when \eqn{p = 0}. The inverse is
#' \eqn{h(y) = (1 + p y)^{1/p}} for \eqn{p \ne 0} and \eqn{\exp(y)} for \eqn{p = 0}, with log-Jacobian
#' \eqn{\log|h'(y)| = (1/p - 1)\log(1 + p y)} for \eqn{p \ne 0} and \eqn{y} for \eqn{p = 0}.
#' When the inner distrib can take values outside the domain of \eqn{T}, the density of the response does not
#' integrate to 1. In that case, restrict `distrib` to the domain with \code{\link{truncated_distrib}} first.
#'
#' @param exponent Finite Box-Cox exponent \eqn{p}. It has no default.
#'
#' @return A `laplace_transformer` transformer.
#' @references
#' Box, G. E. P. and Cox, D. R. (1964). An analysis of transformations. *Journal of the Royal Statistical Society Series B:
#' Statistical Methodology*, 26(2), 211--243. \doi{10.1111/j.2517-6161.1964.tb00553.x}
#' @seealso \code{\link{transformed_distrib}}, \code{\link{box_cox_response}}, \code{\link{yeo_johnson_transform}},
#'   \code{\link{power_transform}}, \code{\link{log_transform}}
#' @examples
#' box_cox_transform(exponent = 0.5)
#' box_cox_transform(exponent = 0)
#' @export
box_cox_transform <- function(exponent) {
  exact_arguments("box_cox_transform")
  where <- "`box_cox_transform()`"
  check_required(missing(exponent), "exponent", where)
  transformer_class(name = "box_cox_transform", values = list(exponent = check_number(exponent, "exponent", where)))
}

#' Yeo-Johnson transformation
#'
#' Builds a Yeo-Johnson transformer with a fixed exponent for \code{\link{transformed_distrib}}.
#' The response is the Yeo-Johnson map of a variable that follows the inner distrib.
#'
#' For a value \eqn{v \in (-\infty, \infty)} from the inner distrib and `exponent` \eqn{p}, the map for \eqn{v \ge 0} is
#' (Yeo and Johnson, 2000)
#' \deqn{T(v) = \frac{(v + 1)^p - 1}{p}}
#' when \eqn{p \ne 0}, and \eqn{\log(v + 1)} when \eqn{p = 0}. For \eqn{v < 0} it is
#' \deqn{T(v) = -\frac{(1 - v)^{2 - p} - 1}{2 - p}}
#' when \eqn{p \ne 2}, and \eqn{-\log(1 - v)} when \eqn{p = 2}.
#' The range of \eqn{Y} is \eqn{(-\infty, \infty)} for \eqn{0 \le p \le 2}, \eqn{(-\infty, -1/p)} for \eqn{p < 0}, and
#' \eqn{(1/(2 - p), \infty)} for \eqn{p > 2}. For \eqn{y \ge 0}, the inverse is \eqn{h(y) = (1 + p y)^{1/p} - 1}
#' (\eqn{\exp(y) - 1} when \eqn{p = 0}) with log-Jacobian \eqn{\log|h'(y)| = (1/p - 1)\log(1 + p y)} (\eqn{y} when
#' \eqn{p = 0}). For \eqn{y < 0}, the inverse is \eqn{h(y) = 1 - \bigl(1 - (2 - p) y\bigr)^{1/(2 - p)}}
#' (\eqn{1 - \exp(-y)} when \eqn{p = 2}) with log-Jacobian
#' \eqn{\log|h'(y)| = \bigl(\frac{1}{2 - p} - 1\bigr)\log\bigl(1 - (2 - p) y\bigr)} (\eqn{-y} when \eqn{p = 2}).
#'
#' A transformed response whose exponent is estimated by the model is \code{\link{yeo_johnson_response}}.
#'
#' @param exponent Finite Yeo-Johnson exponent \eqn{p}. It has no default.
#'
#' @return A `laplace_transformer` transformer.
#' @references
#' Yeo, I.-K. and Johnson, R. A. (2000). A new family of power transformations to improve normality or symmetry.
#' *Biometrika*, 87(4), 954--959. \doi{10.1093/biomet/87.4.954}
#' @seealso \code{\link{transformed_distrib}}, \code{\link{box_cox_transform}}, \code{\link{box_cox_response}},
#'   \code{\link{power_transform}}, \code{\link{asinh_transform}}
#' @examples
#' yeo_johnson_transform(exponent = 0.5)
#' @export
yeo_johnson_transform <- function(exponent) {
  exact_arguments("yeo_johnson_transform")
  where <- "`yeo_johnson_transform()`"
  check_required(missing(exponent), "exponent", where)
  transformer_class(name = "yeo_johnson_transform", values = list(exponent = check_number(exponent, "exponent", where)))
}

check_nonzero <- function(x, argument, where) {
  x <- check_number(x, argument, where)
  if (x == 0) {
    stop_laplace("invalid_value", paste0("`", argument, "` cannot be 0."), where = where, argument = argument)
  }
  x
}
