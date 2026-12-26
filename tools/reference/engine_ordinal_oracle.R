# Reference maximum-likelihood estimates for the ordinal distribution engine tests.
# Run from the repository root:
#   Rscript --vanilla tools/reference/engine_ordinal_oracle.R
# Writes tests/data/reference/engine_ordinal_oracle.csv.

x <- c(-1.4, -1.0, -0.6, -0.2, 0.2, 0.6, 1.0, 1.4)
counts <- matrix(
  data = c(
    12, 9, 5, 2,
    10, 10, 6, 3,
    9, 9, 8, 5,
    7, 10, 9, 6,
    5, 8, 11, 9,
    4, 8, 10, 12,
    3, 5, 11, 14,
    1, 4, 9, 17
  ),
  nrow = 8L,
  ncol = 4L,
  byrow = TRUE
)

link_names <- c("logit", "probit", "cauchit", "cloglog", "loglog")

inv_link <- function(link, e) {
  if (link == 0L) {
    return(stats::plogis(q = e))
  }
  if (link == 1L) {
    return(stats::pnorm(q = e))
  }
  if (link == 2L) {
    return(stats::pcauchy(q = e))
  }
  if (link == 3L) {
    return(-expm1(-exp(e)))
  }
  if (link == 4L) {
    return(exp(-exp(-e)))
  }
  stop("unknown link")
}

probabilities <- function(comparison, link, a, b) {
  n <- length(x)
  eta <- cbind(
    a[1L] + b[1L] * x,
    a[2L] + b[2L] * x,
    a[3L] + b[3L] * x
  )
  p <- matrix(data = 0.0, nrow = n, ncol = 4L)
  if (comparison == 0L) {
    f_mat <- inv_link(link = link, e = eta)
    p[, 1L] <- f_mat[, 1L]
    p[, 2L] <- f_mat[, 2L] - f_mat[, 1L]
    p[, 3L] <- f_mat[, 3L] - f_mat[, 2L]
    p[, 4L] <- 1.0 - f_mat[, 3L]
    return(p)
  }
  if (comparison == 1L) {
    psi <- if (link == 0L) {
      eta
    } else {
      stats::qlogis(p = inv_link(link = link, e = eta))
    }
    s3 <- psi[, 3L]
    s2 <- psi[, 2L] + s3
    s1 <- psi[, 1L] + s2
    s4 <- rep(x = 0.0, times = n)
    scores <- cbind(s1, s2, s3, s4)
    m <- apply(X = scores, MARGIN = 1L, FUN = max)
    w <- exp(scores - m)
    return(w / rowSums(x = w))
  }
  if (comparison == 2L) {
    f_mat <- inv_link(link = link, e = eta)
    s_mat <- 1.0 - f_mat
    p[, 1L] <- f_mat[, 1L]
    p[, 2L] <- s_mat[, 1L] * f_mat[, 2L]
    p[, 3L] <- s_mat[, 1L] * s_mat[, 2L] * f_mat[, 3L]
    p[, 4L] <- s_mat[, 1L] * s_mat[, 2L] * s_mat[, 3L]
    return(p)
  }
  stop("unknown comparison")
}

log_likelihood <- function(comparison, link, a, b) {
  p <- probabilities(comparison = comparison, link = link, a = a, b = b)
  if (any(!(p > 0.0))) {
    return(-Inf)
  }
  sum(counts * log(p))
}

check_gradient <- function(comparison, link, separate, a, b) {
  h <- 1e-5
  if (separate == 1L) {
    theta <- c(a, b)
    grad <- numeric(length = 6L)
    for (j in seq_len(length.out = 6L)) {
      tp <- theta
      tm <- theta
      tp[j] <- tp[j] + h
      tm[j] <- tm[j] - h
      llp <- log_likelihood(comparison = comparison, link = link, a = tp[1L:3L], b = tp[4L:6L])
      llm <- log_likelihood(comparison = comparison, link = link, a = tm[1L:3L], b = tm[4L:6L])
      grad[j] <- (llp - llm) / (2.0 * h)
    }
  } else {
    theta <- c(a, b[1L])
    grad <- numeric(length = 4L)
    for (j in seq_len(length.out = 4L)) {
      tp <- theta
      tm <- theta
      tp[j] <- tp[j] + h
      tm[j] <- tm[j] - h
      llp <- log_likelihood(
        comparison = comparison,
        link = link,
        a = tp[1L:3L],
        b = rep(x = tp[4L], times = 3L)
      )
      llm <- log_likelihood(
        comparison = comparison,
        link = link,
        a = tm[1L:3L],
        b = rep(x = tm[4L], times = 3L)
      )
      grad[j] <- (llp - llm) / (2.0 * h)
    }
  }
  max_g <- max(abs(grad))
  if (!is.finite(max_g) || max_g >= 1e-7) {
    stop(sprintf(
      fmt = "gradient check failed (comparison=%d, link=%d, separate=%d): max|g|=%.3e",
      comparison,
      link,
      separate,
      max_g
    ))
  }
}

format_row <- function(comparison, link, separate, ll, a, b) {
  vals <- c(ll, a, b)
  nums <- vapply(
    X = vals,
    FUN = function(v) sprintf(fmt = "%.17g", v),
    FUN.VALUE = character(length = 1L)
  )
  paste(c(as.character(comparison), as.character(link), as.character(separate), nums), collapse = ",")
}

# The maximum of the cumulative cauchit log-likelihood from the definition: Newton's method on the explicit gradient,
# with the Jacobian of the gradient by central differences. ordinal::clm (cauchit) gives a log-likelihood that differs
# by 1.4e-3 from the one computed with pcauchy() at the same coefficients, so it serves as the start only.
newton_cauchit <- function(separate, a, b) {
  design <- if (separate == 1L) {
    diag(x = 6L)
  } else {
    rbind(cbind(diag(x = 3L), 0.0), cbind(matrix(data = 0.0, nrow = 3L, ncol = 3L), 1.0))
  }
  gradient <- function(theta) {
    ab <- as.vector(x = design %*% theta)
    ratio <- counts / probabilities(comparison = 0L, link = 2L, a = ab[1L:3L], b = ab[4L:6L])
    d_eta <- vapply(
      X = 1L:3L,
      FUN = function(k) stats::dcauchy(x = ab[k] + ab[k + 3L] * x) * (ratio[, k] - ratio[, k + 1L]),
      FUN.VALUE = numeric(length = 8L)
    )
    as.vector(x = t(x = design) %*% c(colSums(x = d_eta), colSums(x = d_eta * x)))
  }
  theta <- if (separate == 1L) c(a, b) else c(a, b[1L])
  h <- 1e-5
  for (iteration in seq_len(length.out = 20L)) {
    jacobian <- vapply(
      X = seq_along(along.with = theta),
      FUN = function(j) {
        step <- replace(x = 0.0 * theta, list = j, values = h)
        (gradient(theta = theta + step) - gradient(theta = theta - step)) / (2.0 * h)
      },
      FUN.VALUE = theta
    )
    theta <- theta - solve(a = jacobian, b = gradient(theta = theta))
  }
  if (max(abs(gradient(theta = theta))) > 1e-11) stop("newton_cauchit: no maximum")
  as.vector(x = design %*% theta)
}

# Long data frame (32 rows) for clm and Poisson glm.
long_df <- data.frame(
  row_id = factor(x = rep(x = seq_len(length.out = 8L), each = 4L)),
  cat_ord = ordered(x = rep(x = seq_len(length.out = 4L), times = 8L), levels = seq_len(length.out = 4L)),
  cat_f = factor(x = rep(x = seq_len(length.out = 4L), times = 8L), levels = c(4L, 1L, 2L, 3L)),
  cat_num = rep(x = seq_len(length.out = 4L), times = 8L),
  x = rep(x = x, each = 4L),
  wt = as.vector(x = t(x = counts))
)
long_df$z_common <- -long_df$cat_num * long_df$x
long_df$ix1 <- as.numeric(x = long_df$cat_num == 1L) * long_df$x
long_df$ix2 <- as.numeric(x = long_df$cat_num == 2L) * long_df$x
long_df$ix3 <- as.numeric(x = long_df$cat_num == 3L) * long_df$x

clm_ctrl <- ordinal::clm.control(gradTol = 1e-12, maxIter = 200L)
glm_ctrl <- stats::glm.control(epsilon = 1e-14, maxit = 200L)

# glm() stops on the deviance, which leaves an error of about 1e-7 in the gradient: ten restarts from its own estimate.
fit_glm <- function(formula, family, data) {
  environment(fun = formula) <- environment()
  start <- NULL
  for (restart in seq_len(length.out = 10L)) {
    fit <- stats::glm(formula = formula, family = family, data = data, start = start, control = glm_ctrl)
    start <- stats::coef(object = fit)
  }
  fit
}

lines <- c("comparison,link,separate,loglik,a1,a2,a3,b1,b2,b3")

# 1. Cumulative (comparison = 0), five links, common and separate slopes.
for (link_id in 0L:4L) {
  lname <- link_names[link_id + 1L]

  fit0 <- ordinal::clm(
    formula = cat_ord ~ x,
    data = long_df,
    weights = wt,
    link = lname,
    control = clm_ctrl
  )
  cf0 <- stats::coef(object = fit0)
  a0 <- unname(obj = cf0[1L:3L])
  b0 <- rep(x = -unname(obj = cf0[4L]), times = 3L)
  ll0 <- log_likelihood(comparison = 0L, link = link_id, a = a0, b = b0)
  ref0 <- as.numeric(x = stats::logLik(object = fit0))
  if (link_id == 2L) {
    ab <- newton_cauchit(separate = 0L, a = a0, b = b0)
    a0 <- ab[1L:3L]
    b0 <- ab[4L:6L]
    ll0 <- log_likelihood(comparison = 0L, link = link_id, a = a0, b = b0)
  } else if (abs(ll0 - ref0) >= 1e-8) {
    stop(sprintf(fmt = "clm common logLik mismatch (link=%d): diff=%.3e", link_id, abs(ll0 - ref0)))
  }
  check_gradient(comparison = 0L, link = link_id, separate = 0L, a = a0, b = b0)
  lines <- c(lines, format_row(comparison = 0L, link = link_id, separate = 0L, ll = ll0, a = a0, b = b0))

  fit1 <- ordinal::clm(
    formula = cat_ord ~ 1,
    nominal = ~ x,
    data = long_df,
    weights = wt,
    link = lname,
    control = clm_ctrl
  )
  cf1 <- stats::coef(object = fit1)
  idx_int <- grep(pattern = "\\(Intercept\\)$", x = names(x = cf1))
  idx_x <- grep(pattern = "\\.x$", x = names(x = cf1))
  a1 <- unname(obj = cf1[idx_int])
  b1_raw <- unname(obj = cf1[idx_x])
  ref1 <- as.numeric(x = stats::logLik(object = fit1))
  ll_pos <- log_likelihood(comparison = 0L, link = link_id, a = a1, b = b1_raw)
  ll_neg <- log_likelihood(comparison = 0L, link = link_id, a = a1, b = -b1_raw)
  if (abs(ll_pos - ref1) <= abs(ll_neg - ref1)) {
    b1 <- b1_raw
    ll1 <- ll_pos
  } else {
    b1 <- -b1_raw
    ll1 <- ll_neg
  }
  if (link_id == 2L) {
    ab <- newton_cauchit(separate = 1L, a = a1, b = b1)
    a1 <- ab[1L:3L]
    b1 <- ab[4L:6L]
    ll1 <- log_likelihood(comparison = 0L, link = link_id, a = a1, b = b1)
  } else if (abs(ll1 - ref1) >= 1e-8) {
    stop(sprintf(fmt = "clm separate logLik mismatch (link=%d): diff=%.3e", link_id, abs(ll1 - ref1)))
  }
  check_gradient(comparison = 0L, link = link_id, separate = 1L, a = a1, b = b1)
  lines <- c(lines, format_row(comparison = 0L, link = link_id, separate = 1L, ll = ll1, a = a1, b = b1))
}

# 2. Adjacent (comparison = 1), logit only (link = 0), common and separate slopes.
fit_adj0 <- fit_glm(
  formula = wt ~ row_id + cat_f + z_common,
  family = stats::poisson(),
  data = long_df
)
cf_adj0 <- stats::coef(object = fit_adj0)
m0 <- c(unname(obj = cf_adj0["cat_f1"]), unname(obj = cf_adj0["cat_f2"]), unname(obj = cf_adj0["cat_f3"]), 0.0)
a_adj0 <- m0[1L:3L] - m0[2L:4L]
b_adj0 <- rep(x = unname(obj = cf_adj0["z_common"]), times = 3L)
ll_adj0 <- log_likelihood(comparison = 1L, link = 0L, a = a_adj0, b = b_adj0)
check_gradient(comparison = 1L, link = 0L, separate = 0L, a = a_adj0, b = b_adj0)
lines <- c(lines, format_row(comparison = 1L, link = 0L, separate = 0L, ll = ll_adj0, a = a_adj0, b = b_adj0))

fit_adj1 <- fit_glm(
  formula = wt ~ row_id + cat_f + ix1 + ix2 + ix3,
  family = stats::poisson(),
  data = long_df
)
cf_adj1 <- stats::coef(object = fit_adj1)
m1 <- c(unname(obj = cf_adj1["cat_f1"]), unname(obj = cf_adj1["cat_f2"]), unname(obj = cf_adj1["cat_f3"]), 0.0)
g1 <- c(unname(obj = cf_adj1["ix1"]), unname(obj = cf_adj1["ix2"]), unname(obj = cf_adj1["ix3"]), 0.0)
a_adj1 <- m1[1L:3L] - m1[2L:4L]
b_adj1 <- g1[1L:3L] - g1[2L:4L]
ll_adj1 <- log_likelihood(comparison = 1L, link = 0L, a = a_adj1, b = b_adj1)
check_gradient(comparison = 1L, link = 0L, separate = 1L, a = a_adj1, b = b_adj1)
lines <- c(lines, format_row(comparison = 1L, link = 0L, separate = 1L, ll = ll_adj1, a = a_adj1, b = b_adj1))

# 3. Sequential (comparison = 2), five links, common and separate slopes.
seq_df <- data.frame(
  k_f = factor(x = rep(x = seq_len(length.out = 3L), each = 8L), levels = seq_len(length.out = 3L)),
  x = rep(x = x, times = 3L),
  succ = c(counts[, 1L], counts[, 2L], counts[, 3L]),
  fail = c(
    rowSums(x = counts[, 2L:4L, drop = FALSE]),
    rowSums(x = counts[, 3L:4L, drop = FALSE]),
    counts[, 4L]
  )
)

for (link_id in 0L:4L) {
  is_loglog <- (link_id == 4L)
  glm_link <- if (is_loglog) "cloglog" else link_names[link_id + 1L]
  fam <- stats::binomial(link = glm_link)
  form0 <- if (is_loglog) cbind(fail, succ) ~ 0 + k_f + x else cbind(succ, fail) ~ 0 + k_f + x
  form1 <- if (is_loglog) cbind(fail, succ) ~ 0 + k_f + k_f:x else cbind(succ, fail) ~ 0 + k_f + k_f:x

  fit_seq0 <- fit_glm(formula = form0, family = fam, data = seq_df)
  cf_seq0 <- stats::coef(object = fit_seq0)
  sgn <- if (is_loglog) -1.0 else 1.0
  a_seq0 <- sgn * unname(obj = cf_seq0[1L:3L])
  b_seq0 <- rep(x = sgn * unname(obj = cf_seq0[4L]), times = 3L)
  ll_seq0 <- log_likelihood(comparison = 2L, link = link_id, a = a_seq0, b = b_seq0)
  check_gradient(comparison = 2L, link = link_id, separate = 0L, a = a_seq0, b = b_seq0)
  lines <- c(lines, format_row(comparison = 2L, link = link_id, separate = 0L, ll = ll_seq0, a = a_seq0, b = b_seq0))

  fit_seq1 <- fit_glm(formula = form1, family = fam, data = seq_df)
  cf_seq1 <- stats::coef(object = fit_seq1)
  a_seq1 <- sgn * unname(obj = cf_seq1[1L:3L])
  b_seq1 <- sgn * unname(obj = cf_seq1[4L:6L])
  ll_seq1 <- log_likelihood(comparison = 2L, link = link_id, a = a_seq1, b = b_seq1)
  check_gradient(comparison = 2L, link = link_id, separate = 1L, a = a_seq1, b = b_seq1)
  lines <- c(lines, format_row(comparison = 2L, link = link_id, separate = 1L, ll = ll_seq1, a = a_seq1, b = b_seq1))
}

out_path <- "tests/data/reference/engine_ordinal_oracle.csv"
con <- file(description = out_path, open = "wb")
writeLines(text = lines, con = con, sep = "\n")
close(con = con)
