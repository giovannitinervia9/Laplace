# `expr` stops with an error of the class, whose message has all the words.
refused <- function(expr, class, words) {
  err <- tryCatch({ expr; NULL }, error = identity)
  expect_s3_class(err, paste0("laplace_error_", class))
  for (w in words) expect_true(grepl(w, conditionMessage(err), fixed = TRUE), info = paste0("missing '", w, "' in:\n", conditionMessage(err)))
}

# Gives the columns of the response values that its distrib can take.
response_in_support <- function(m, d, n) {
  roles <- response_roles(m@response)
  copula <- S7::S7_inherits(m@distrib, copula_class)
  shares <- lapply(roles[names(roles) == "y"], function(nm) d[[nm]])
  for (i in seq_along(roles)) {
    nm <- roles[[i]]
    law <- base_law(if (copula) m@distrib@values$margins[[i]] else m@distrib)@name
    known <- univariate_laws[[law]]
    if (names(roles)[i] == "event") {
      d[[nm]] <- rep(c(1, 0, 1), length.out = n)
    } else if (names(roles)[i] %in% c("upper", "exit")) {
      d[[nm]] <- d[[nm]] + 1e6
    } else if (names(roles)[i] == "entry") {
      d[[nm]] <- d[[nm]] / 1e6
    } else if (law == "bernoulli") {
      d[[nm]] <- rep(c(0, 1, 1), length.out = n)
    } else if (law == "multinomial" || isTRUE(known$discrete)) {
      d[[nm]] <- rep(c(1, 2, 4, 1, 3), length.out = n)
    } else if (law == "dirichlet") {
      d[[nm]] <- d[[nm]] / Reduce(`+`, shares)
    } else if (!is.null(known) && known$support[2L] == 1) {
      d[[nm]] <- d[[nm]] / (1 + d[[nm]])
    }
  }
  for (size in setdiff(sizes_of(m@distrib), character(0))) d[[size]] <- rep(9, n)
  d
}
sizes_of <- function(d) {
  if (S7::S7_inherits(d, copula_class)) return(unlist(lapply(d@values$margins, sizes_of)))
  c(if (is.list(d@size)) column_text(d@size), if (!is.null(d@values$distrib)) sizes_of(d@values$distrib))
}

# 24 rows for a model, in four groups of 6: numbers, but for the variables that the models of the tests use as factors or
# matrices. Those that stand in the equations of a law have one value for each group.
simulated_data <- function(m) {
  n <- 24L
  of <- function(k) unique(unlist(lapply(model_reads(m), function(r) if (r$kind == k) r$name)))
  reads <- list(numbers = c(of("response"), of("numbers")), variables = of("variable"), factors = of("factor"), by = of("by"))
  set.seed(1)
  d <- lapply(stats::setNames(nm = unique(c(reads$numbers, reads$variables))), function(nm) abs(stats::rnorm(n)) + 0.1)
  two <- function(nm) factor(rep(c("F", "M", "F", "M"), each = n / 4), labels = if (nm == "sex") c("F", "M") else c("a", "b"))
  for (nm in intersect(names(d), c("sex", "drug", "treatment"))) d[[nm]] <- two(nm)
  for (nm in intersect(names(d), "Machine")) d[[nm]] <- factor(rep(c("A", "B", "C"), n / 3))
  for (nm in intersect(names(d), "year")) d[[nm]] <- factor(rep(2001:2006, n / 6))
  for (nm in reads$factors) d[[nm]] <- factor(rep(1:4, each = n / 4))
  for (nm in reads$by) if (is.null(d[[nm]])) d[[nm]] <- two(nm)
  for (nm in intersect(names(d), c("teaching", "z"))) d[[nm]] <- rep(c(0.5, 1, 2, 4), each = n / 4)
  widths <- c(X = 2L, H = 2L)
  walk_model(m, function(eq, paths) eq, function(tm, paths) {
    if (tm@kind == "penalized" && tm@values$expr %in% names(widths)) {
      widths[[tm@values$expr]] <<- max(2L, length(tm@values$groups), length(tm@values$penalty_weights))
    }
    tm
  }, function(b, paths) b)
  for (nm in intersect(names(d), names(widths))) d[[nm]] <- matrix(stats::rnorm(widths[[nm]] * n), n)
  d <- response_in_support(m, d, n)
  if (m@distrib@name == "ordinal") d[[reads$numbers[1L]]] <- factor(rep(1:4, n / 4), ordered = TRUE)
  d
}
