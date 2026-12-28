#' Identity link
#'
#' Builds the identity link, which maps a parameter on the whole real line without changing its value
#' (McCullagh and Nelder, 1989).
#' It is passed to a link argument of a distrib such as \code{\link{gaussian1_distrib}} or to a model term.
#'
#' For a parameter \eqn{\theta \in (-\infty, \infty)}, the link function is
#' \deqn{g(\theta) = \theta.}
#' Its inverse at linear predictor \eqn{\eta \in (-\infty, \infty)} is
#' \deqn{g^{-1}(\eta) = \eta.}
#'
#' @return A `laplace_link` link.
#' @references
#' McCullagh, P. and Nelder, J. A. (1989). Generalized Linear Models, 2nd edition. Chapman and Hall.
#' \doi{10.1007/978-1-4899-3242-6}
#' @seealso \code{\link{log_link}}, \code{\link{softplus_link}}, \code{\link{bounded_link}},
#'   \code{\link{gaussian1_distrib}}, \code{\link{available_distribs}}
#' @examples
#' identity_link()
#' gaussian1_distrib(link_mu = identity_link())
#' @export
identity_link <- function() {
  exact_arguments("identity_link")
  link_class(name = "identity", values = list())
}

#' Log link
#'
#' Builds the logarithmic link, which maps a parameter in \eqn{(0, \infty)} to the real line
#' (McCullagh and Nelder, 1989).
#' It is passed to a link argument of a distrib such as \code{\link{gaussian1_distrib}} or to a model term.
#'
#' For a parameter \eqn{\theta \in (0, \infty)}, the link function is
#' \deqn{g(\theta) = \log(\theta),}
#' where \eqn{\log} is the natural logarithm.
#' Its inverse at linear predictor \eqn{\eta \in (-\infty, \infty)} is
#' \deqn{g^{-1}(\eta) = \exp(\eta).}
#'
#' @return A `laplace_link` link.
#' @references
#' McCullagh, P. and Nelder, J. A. (1989). Generalized Linear Models, 2nd edition. Chapman and Hall.
#' \doi{10.1007/978-1-4899-3242-6}
#' @seealso \code{\link{softplus_link}}, \code{\link{sqrt_link}}, \code{\link{inverse_link}},
#'   \code{\link{identity_link}}, \code{\link{gaussian1_distrib}}
#' @examples
#' log_link()
#' gaussian1_distrib(link_sigma = log_link())
#' @export
log_link <- function() {
  exact_arguments("log_link")
  link_class(name = "log", values = list())
}

#' Logit link
#'
#' Builds the logit link, which maps a parameter in \eqn{(0, 1)} to the real line (Berkson, 1944; McCullagh and Nelder,
#' 1989).
#' It is passed to a link argument of a distrib such as \code{\link{bernoulli_distrib}} or \code{\link{beta_distrib}}.
#'
#' For a parameter \eqn{p \in (0, 1)}, the link function is
#' \deqn{g(p) = \log\biggl(\frac{p}{1 - p}\biggr),}
#' which is the natural logarithm of the odds.
#' Its inverse at linear predictor \eqn{\eta \in (-\infty, \infty)} is
#' \deqn{g^{-1}(\eta) = \frac{1}{1 + \exp(-\eta)}.}
#'
#' @return A `laplace_link` link.
#' @references
#' Berkson, J. (1944). Application of the logistic function to bio-assay. *Journal of the American Statistical
#' Association*, 39(227), 357--365. \doi{10.1080/01621459.1944.10500699}
#'
#' McCullagh, P. and Nelder, J. A. (1989). Generalized Linear Models, 2nd edition. Chapman and Hall.
#' \doi{10.1007/978-1-4899-3242-6}
#' @seealso \code{\link{probit_link}}, \code{\link{cauchit_link}}, \code{\link{cloglog_link}},
#'   \code{\link{loglog_link}}, \code{\link{bernoulli_distrib}}
#' @examples
#' logit_link()
#' bernoulli_distrib(link_mu = logit_link())
#' @export
logit_link <- function() {
  exact_arguments("logit_link")
  link_class(name = "logit", values = list())
}

#' Probit link
#'
#' Builds the probit link, which maps a parameter in \eqn{(0, 1)} to the real line using the standard Gaussian law
#' (Bliss, 1934; Bliss, 1935).
#' It is passed to a link argument of a distrib such as \code{\link{bernoulli_distrib}} or \code{\link{beta_distrib}}.
#'
#' For a parameter \eqn{p \in (0, 1)}, the link function is
#' \deqn{g(p) = \Phi^{-1}(p),}
#' where \eqn{\Phi} is the cumulative distribution function of the standard Gaussian law and \eqn{\Phi^{-1}} is its
#' inverse.
#' Its inverse at linear predictor \eqn{\eta \in (-\infty, \infty)} is
#' \deqn{g^{-1}(\eta) = \Phi(\eta).}
#'
#' @return A `laplace_link` link.
#' @references
#' Bliss, C. I. (1934). The method of probits. *Science*, 79(2037), 38--39. \doi{10.1126/science.79.2037.38}
#'
#' Bliss, C. I. (1935). The calculation of the dosage-mortality curve. *Annals of Applied Biology*, 22(1), 134--167.
#' \doi{10.1111/j.1744-7348.1935.tb07713.x}
#' @seealso \code{\link{logit_link}}, \code{\link{cauchit_link}}, \code{\link{cloglog_link}},
#'   \code{\link{loglog_link}}, \code{\link{bernoulli_distrib}}
#' @examples
#' probit_link()
#' bernoulli_distrib(link_mu = probit_link())
#' @export
probit_link <- function() {
  exact_arguments("probit_link")
  link_class(name = "probit", values = list())
}

#' Cauchit link
#'
#' Builds the cauchit link, which maps a parameter in \eqn{(0, 1)} to the real line using the standard Cauchy law
#' (Koenker and Yoon, 2009).
#' It is passed to a link argument of a distrib such as \code{\link{bernoulli_distrib}} or \code{\link{beta_distrib}}.
#'
#' For a parameter \eqn{p \in (0, 1)}, the link function is
#' \deqn{g(p) = \tan\biggl(\pi \biggl(p - \frac{1}{2}\biggr)\biggr),}
#' which is the quantile function of the standard Cauchy law.
#' Its inverse at linear predictor \eqn{\eta \in (-\infty, \infty)} is
#' \deqn{g^{-1}(\eta) = \frac{1}{2} + \frac{\arctan(\eta)}{\pi}.}
#'
#' @return A `laplace_link` link.
#' @references
#' Koenker, R. and Yoon, J. (2009). Parametric links for binary choice models: A Fisherian--Bayesian colloquy. *Journal of
#' Econometrics*, 152(2), 120--130. \doi{10.1016/j.jeconom.2009.01.009}
#' @seealso \code{\link{logit_link}}, \code{\link{probit_link}}, \code{\link{cloglog_link}},
#'   \code{\link{loglog_link}}, \code{\link{bernoulli_distrib}}
#' @examples
#' cauchit_link()
#' bernoulli_distrib(link_mu = cauchit_link())
#' @export
cauchit_link <- function() {
  exact_arguments("cauchit_link")
  link_class(name = "cauchit", values = list())
}

#' Complementary log-log link
#'
#' Builds the complementary log-log link, which maps a parameter in \eqn{(0, 1)} to the real line (Fisher, 1922;
#' McCullagh and Nelder, 1989).
#' It is passed to a link argument of a distrib such as \code{\link{bernoulli_distrib}} or \code{\link{betabinom_distrib}}.
#'
#' For a parameter \eqn{p \in (0, 1)}, the link function is
#' \deqn{g(p) = \log(-\log(1 - p)).}
#' Its inverse at linear predictor \eqn{\eta \in (-\infty, \infty)} is
#' \deqn{g^{-1}(\eta) = 1 - \exp(-\exp(\eta)).}
#'
#' @return A `laplace_link` link.
#' @references
#' Fisher, R. A. (1922). On the mathematical foundations of theoretical statistics. *Philosophical Transactions of the
#' Royal Society of London. Series A, Containing Papers of a Mathematical or Physical Character*, 222(594-604), 309--368.
#' \doi{10.1098/rsta.1922.0009}
#'
#' McCullagh, P. and Nelder, J. A. (1989). Generalized Linear Models, 2nd edition. Chapman and Hall.
#' \doi{10.1007/978-1-4899-3242-6}
#' @seealso \code{\link{loglog_link}}, \code{\link{logit_link}}, \code{\link{probit_link}},
#'   \code{\link{cauchit_link}}, \code{\link{betabinom_distrib}}
#' @examples
#' cloglog_link()
#' betabinom_distrib(link_mu = cloglog_link(), size = 10)
#' @export
cloglog_link <- function() {
  exact_arguments("cloglog_link")
  link_class(name = "cloglog", values = list())
}

#' Log-log link
#'
#' Builds the log-log link, which maps a parameter in \eqn{(0, 1)} to the real line (Prentice, 1976; McCullagh and Nelder,
#' 1989).
#' It is passed to a link argument of a distrib such as \code{\link{bernoulli_distrib}} or \code{\link{beta_distrib}}.
#'
#' For a parameter \eqn{p \in (0, 1)}, the link function is
#' \deqn{g(p) = -\log(-\log(p)).}
#' Its inverse at linear predictor \eqn{\eta \in (-\infty, \infty)} is
#' \deqn{g^{-1}(\eta) = \exp(-\exp(-\eta)).}
#'
#' @return A `laplace_link` link.
#' @references
#' Prentice, R. L. (1976). A generalization of the probit and logit methods for dose response curves. *Biometrics*, 32(4),
#' 761--768. \doi{10.2307/2529262}
#'
#' McCullagh, P. and Nelder, J. A. (1989). Generalized Linear Models, 2nd edition. Chapman and Hall.
#' \doi{10.1007/978-1-4899-3242-6}
#' @seealso \code{\link{cloglog_link}}, \code{\link{logit_link}}, \code{\link{probit_link}},
#'   \code{\link{cauchit_link}}, \code{\link{bernoulli_distrib}}
#' @examples
#' loglog_link()
#' bernoulli_distrib(link_mu = loglog_link())
#' @export
loglog_link <- function() {
  exact_arguments("loglog_link")
  link_class(name = "loglog", values = list())
}

#' Inverse link
#'
#' Builds the reciprocal link, which maps a positive parameter in \eqn{(0, \infty)} to \eqn{(0, \infty)}
#' (McCullagh and Nelder, 1989).
#' It is passed to a link argument of a distrib such as \code{\link{exponential_distrib}} or \code{\link{gamma1_distrib}}.
#'
#' For a parameter \eqn{x \in (0, \infty)}, the link function is the reciprocal
#' \deqn{g(x) = \frac{1}{x}.}
#' For a linear predictor \eqn{\eta > 0}, its inverse is
#' \deqn{g^{-1}(\eta) = \frac{1}{\eta},}
#' and values \eqn{\eta < 0} lie outside the domain \eqn{(0, \infty)} of the link (the boundary limit at \eqn{\eta = 0} is
#' \eqn{\infty}).
#'
#' @return A `laplace_link` link.
#' @references
#' McCullagh, P. and Nelder, J. A. (1989). Generalized Linear Models, 2nd edition. Chapman and Hall.
#' \doi{10.1007/978-1-4899-3242-6}
#' @seealso \code{\link{inverse_sq_link}}, \code{\link{power_link}}, \code{\link{log_link}},
#'   \code{\link{exponential_distrib}}, \code{\link{gamma1_distrib}}
#' @examples
#' inverse_link()
#' exponential_distrib(link_mu = inverse_link())
#' @export
inverse_link <- function() {
  exact_arguments("inverse_link")
  link_class(name = "inverse", values = list())
}

#' Inverse square link
#'
#' Builds the inverse-square link, which maps a positive parameter in \eqn{(0, \infty)} to \eqn{(0, \infty)}
#' (McCullagh and Nelder, 1989).
#' It is passed to a link argument of a distrib such as \code{\link{invgauss_distrib}}.
#'
#' For a parameter \eqn{x \in (0, \infty)}, the link function is
#' \deqn{g(x) = \frac{1}{x^2}.}
#' For a linear predictor \eqn{\eta > 0}, its inverse is
#' \deqn{g^{-1}(\eta) = \frac{1}{\sqrt{\eta}},}
#' and values \eqn{\eta < 0} lie outside the domain \eqn{(0, \infty)} of the link (the boundary limit at \eqn{\eta = 0} is
#' \eqn{\infty}).
#'
#' @return A `laplace_link` link.
#' @references
#' McCullagh, P. and Nelder, J. A. (1989). Generalized Linear Models, 2nd edition. Chapman and Hall.
#' \doi{10.1007/978-1-4899-3242-6}
#' @seealso \code{\link{inverse_link}}, \code{\link{sqrt_link}}, \code{\link{power_link}},
#'   \code{\link{log_link}}, \code{\link{invgauss_distrib}}
#' @examples
#' inverse_sq_link()
#' invgauss_distrib(link_mu = inverse_sq_link())
#' @export
inverse_sq_link <- function() {
  exact_arguments("inverse_sq_link")
  link_class(name = "inverse_sq", values = list())
}

#' Square root link
#'
#' Builds the square root link, which maps a positive parameter in \eqn{(0, \infty)} to \eqn{(0, \infty)}
#' (McCullagh and Nelder, 1989).
#' It is passed to a link argument of a distrib such as \code{\link{poisson_distrib}} or \code{\link{chisq_distrib}}.
#'
#' For a parameter \eqn{x \in (0, \infty)}, the link function is
#' \deqn{g(x) = \sqrt{x}.}
#' For a linear predictor \eqn{\eta > 0}, its inverse is
#' \deqn{g^{-1}(\eta) = \eta^2,}
#' and values \eqn{\eta < 0} lie outside the domain \eqn{(0, \infty)} of the link (the boundary limit at \eqn{\eta = 0} is
#' \eqn{0}).
#'
#' @return A `laplace_link` link.
#' @references
#' McCullagh, P. and Nelder, J. A. (1989). Generalized Linear Models, 2nd edition. Chapman and Hall.
#' \doi{10.1007/978-1-4899-3242-6}
#' @seealso \code{\link{power_link}}, \code{\link{log_link}}, \code{\link{inverse_sq_link}},
#'   \code{\link{poisson_distrib}}, \code{\link{chisq_distrib}}
#' @examples
#' sqrt_link()
#' poisson_distrib(link_mu = sqrt_link())
#' @export
sqrt_link <- function() {
  exact_arguments("sqrt_link")
  link_class(name = "sqrt", values = list())
}

#' Rhobit link
#'
#' Builds the rhobit link, which maps a correlation parameter in \eqn{(-1, 1)} to the real line (Yee, 2010).
#' It uses Fisher's inverse hyperbolic tangent transformation (Fisher, 1915).
#'
#' For a parameter \eqn{x \in (-1, 1)}, the link function is
#' \deqn{g(x) = \operatorname{atanh}(x) = \frac{1}{2} \log\biggl(\frac{1 + x}{1 - x}\biggr).}
#' Its inverse at linear predictor \eqn{\eta \in (-\infty, \infty)} is the hyperbolic tangent
#' \deqn{g^{-1}(\eta) = \tanh(\eta).}
#'
#' @return A `laplace_link` link.
#' @references
#' Fisher, R. A. (1915). Frequency distribution of the values of the correlation coefficient in samples from an
#' indefinitely large population. *Biometrika*, 10(4), 507--521. \doi{10.1093/biomet/10.4.507}
#'
#' Yee, T. W. (2010). The VGAM package for categorical data analysis. *Journal of Statistical Software*, 32(10), 1--34.
#' \doi{10.18637/jss.v032.i10}
#' @seealso \code{\link{bounded_link}}, \code{\link{logit_link}}, \code{\link{ar1_matrix}},
#'   \code{\link{unstructured_matrix}}, \code{\link{toeplitz_matrix}}
#' @examples
#' rhobit_link()
#' @export
rhobit_link <- function() {
  exact_arguments("rhobit_link")
  link_class(name = "rhobit", values = list())
}

#' Power link
#'
#' Builds a power link, which raises a positive parameter in \eqn{(0, \infty)} to a fixed exponent (Tukey, 1957;
#' McCullagh and Nelder, 1989).
#' It is passed to a link argument of a distrib such as \code{\link{gamma1_distrib}} or \code{\link{poisson_distrib}}.
#'
#' For a parameter \eqn{x \in (0, \infty)} and exponent \eqn{p} given by `power`, when \eqn{p = 0} the link reduces to
#' the logarithmic link \eqn{g(x) = \log(x)} with inverse \eqn{g^{-1}(\eta) = \exp(\eta)}. When \eqn{p \ne 0}, the link
#' function is \eqn{g(x) = x^p}, and its inverse for \eqn{\eta > 0} is
#' \deqn{g^{-1}(\eta) = \eta^{1 / p};}
#' the boundary limit at \eqn{\eta = 0} is \eqn{0} for \eqn{p > 0} and \eqn{\infty} for \eqn{p < 0}, and values
#' \eqn{\eta < 0} lie outside the domain.
#'
#' @param power Finite exponent \eqn{p} of the power link. It has no default.
#'
#' @return A `laplace_link` link.
#' @references
#' McCullagh, P. and Nelder, J. A. (1989). Generalized Linear Models, 2nd edition. Chapman and Hall.
#' \doi{10.1007/978-1-4899-3242-6}
#'
#' Tukey, J. W. (1957). On the comparative anatomy of transformations. *The Annals of Mathematical Statistics*, 28(3),
#' 602--632. \doi{10.1214/aoms/1177706875}
#' @seealso \code{\link{sqrt_link}}, \code{\link{inverse_link}}, \code{\link{inverse_sq_link}},
#'   \code{\link{log_link}}, \code{\link{gamma1_distrib}}
#' @examples
#' power_link(power = 0.5)
#' gamma1_distrib(link_mu = power_link(power = 0.5))
#' @export
power_link <- function(power) {
  exact_arguments("power_link")
  where <- "`power_link()`"
  if (missing(power)) {
    stop_laplace("missing_argument", "`power` is required.", where = where, argument = "power")
  }
  power <- check_number(power, "power", where)
  link_class(name = "power", values = list(power = power))
}

#' Softplus link
#'
#' Builds the softplus link, which maps a positive parameter in \eqn{(0, \infty)} smoothly to the real line (Dugas et
#' al., 2001).
#' It is passed to a link argument of a distrib such as \code{\link{gaussian1_distrib}} or \code{\link{cauchy_distrib}}.
#'
#' For a parameter \eqn{x \in (0, \infty)} and sharpness \eqn{s > 0}, the link function is
#' \deqn{g(x) = \frac{\log(\exp(s x) - 1)}{s}.}
#' Its inverse at linear predictor \eqn{\eta \in (-\infty, \infty)} is
#' \deqn{g^{-1}(\eta) = \frac{\log(1 + \exp(s \eta))}{s}.}
#'
#' @param sharpness Sharpness \eqn{s > 0}. As \eqn{s} increases, \eqn{g^{-1}(\eta)} approaches \eqn{\max(0, \eta)} more
#'   closely. The default is `1`.
#'
#' @return A `laplace_link` link.
#' @references
#' Dugas, C., Bengio, Y., Bélisle, F., Nadeau, C. and Garcia, R. (2001). Incorporating second-order functional knowledge
#' for better option pricing. *Advances in Neural Information Processing Systems*, 13, 472--478.
#' @seealso \code{\link{log_link}}, \code{\link{identity_link}}, \code{\link{bounded_link}},
#'   \code{\link{gaussian1_distrib}}, \code{\link{cauchy_distrib}}
#' @examples
#' softplus_link()
#' softplus_link(sharpness = 2)
#' @export
softplus_link <- function(sharpness = 1) {
  exact_arguments("softplus_link")
  where <- "`softplus_link()`"
  sharpness <- check_number(sharpness, "sharpness", where, lower = 0, closed = FALSE)
  link_class(name = "softplus", values = list(sharpness = sharpness))
}

#' Bounded link
#'
#' Builds a link for a parameter that has one or two finite bounds.
#' It maps the parameter from its bounded interval to the whole real line.
#'
#' When both `lower` (\eqn{a}) and `upper` (\eqn{b}) are finite, the link for \eqn{x \in (a, b)} is
#' \deqn{g(x) = \log(x - a) - \log(b - x),}
#' and its inverse at linear predictor \eqn{\eta \in (-\infty, \infty)} is
#' \deqn{g^{-1}(\eta) = a + \frac{b - a}{1 + \exp(-\eta)}.}
#' When only `lower` (\eqn{a}) is finite (`upper` is `NULL` or `Inf`), the link for \eqn{x \in (a, \infty)} is
#' \deqn{g(x) = \log(x - a),}
#' with inverse \eqn{g^{-1}(\eta) = a + \exp(\eta)}.
#' When only `upper` (\eqn{b}) is finite (`lower` is `NULL` or `-Inf`), the link for \eqn{x \in (-\infty, b)} is
#' \deqn{g(x) = -\log(b - x),}
#' with inverse \eqn{g^{-1}(\eta) = b - \exp(-\eta)}.
#'
#' @param lower Finite lower bound \eqn{a} of the parameter, or `NULL` or `-Inf` for no lower bound. The default is
#'   `NULL`. At least one bound must be finite, and `lower` must be less than `upper`.
#' @param upper Finite upper bound \eqn{b} of the parameter, or `NULL` or `Inf` for no upper bound. The default is
#'   `NULL`. At least one bound must be finite, and `lower` must be less than `upper`.
#'
#' @return A `laplace_link` link.
#' @seealso \code{\link{logit_link}}, \code{\link{log_link}}, \code{\link{rhobit_link}},
#'   \code{\link{student_t2_distrib}}, \code{\link{scad_distrib}}
#' @examples
#' bounded_link(lower = 0, upper = 1)
#' bounded_link(lower = 2)
#' @export
bounded_link <- function(lower = NULL, upper = NULL) {
  exact_arguments("bounded_link")
  where <- "`bounded_link()`"
  if (is.null(lower) || (is.numeric(lower) && length(lower) == 1L && is.infinite(lower) && lower < 0)) {
    low <- NULL
  } else {
    low <- check_number(lower, "lower", where)
  }
  if (is.null(upper) || (is.numeric(upper) && length(upper) == 1L && is.infinite(upper) && upper > 0)) {
    high <- NULL
  } else {
    high <- check_number(upper, "upper", where)
  }
  if (is.null(low) && is.null(high)) {
    stop_laplace(
      code = "missing_argument",
      sentence = "give at least one finite end in `lower` or `upper`.",
      where = where
    )
  }
  if (!is.null(low) && !is.null(high) && low >= high) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`lower` (", format(low), ") must be less than `upper` (", format(high), ")."),
      where = where
    )
  }
  link_class(name = "bounded", values = list(lower = low, upper = high))
}

link_text <- function(link) {
  nm <- link@name
  if (nm == "power") {
    paste0("power link (", format(link@values$power, digits = 6), ")")
  } else if (nm == "softplus") {
    paste0("softplus link (sharpness = ", format(link@values$sharpness, digits = 6), ")")
  } else if (nm == "bounded") {
    lo <- if (is.null(link@values$lower)) "-Inf" else format(link@values$lower, digits = 6)
    hi <- if (is.null(link@values$upper)) "Inf" else format(link@values$upper, digits = 6)
    paste0("bounded link (", lo, ", ", hi, ")")
  } else {
    paste0(nm, " link")
  }
}
