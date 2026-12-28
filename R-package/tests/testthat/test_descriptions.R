# Files `cpp_*`: the descriptions that the C++ tests write (tests/data/model/*.json), of the same models. The other files
# are written by hand from the types of the C++ interface.

read_description <- function(text) jsonlite::fromJSON(text, simplifyVector = FALSE)

# R writes the options that the C++ interface leaves to its defaults. Here both are brought to one form: members at
# the default of the library are taken out, and the members are in alphabetical order.
default_members <- list(
  basis = "bspline", degree = 3L, penalty = list(kind = "derivative", order = 2L), scaling = 0L, score_lags = 1L,
  state_lags = 1L, start = list(kind = "stationary")
)
one_form <- function(x) {
  if (!is.list(x)) {
    return(x)
  }
  for (nm in intersect(names(x), names(default_members))) {
    if (isTRUE(all.equal(x[[nm]], default_members[[nm]]))) {
      x[[nm]] <- NULL
    }
  }
  if (is.character(x$text)) {
    x$text <- gsub(" ", "", x$text)  # of a formula
  }
  x$identifier <- NULL  # the label of R, on every term
  x <- lapply(x, one_form)
  if (is.null(names(x))) x else x[order(names(x))]
}
one_model <- function(x) {
  constant <- function(p) identical(p, list(terms = list(list(kind = "intercept"))))
  x$parameters <- Filter(Negate(constant), x$parameters)
  one_form(x)
}

for (path in list.files(test_path("descriptions"), full.names = TRUE)) {
  local({
    lines <- readLines(path, warn = FALSE)
    sep <- which(lines == "#----")[1L]
    test_that(paste("description of", basename(path)), {
      m <- eval(parse(text = lines[seq_len(sep - 1L)]), envir = new.env(parent = environment()))
      expect_equal(
        one_model(read_description(description_text(m))),
        one_model(read_description(lines[(sep + 1L):length(lines)])),
        tolerance = 0
      )
    })
  })
}

test_that("every model of the tests has a description, or an error that says what is missing", {
  refused <- character(0)
  for (path in list.files(test_path("models"), full.names = TRUE)) {
    lines <- readLines(path, warn = FALSE)
    m <- eval(parse(text = lines[seq_len(which(lines == "#----")[1L] - 1L)]), envir = new.env(parent = environment()))
    text <- tryCatch(description_text(m), laplace_error_not_available = function(e) NULL)
    if (is.null(text)) {
      refused <- c(refused, sub("\\.txt$", "", basename(path)))
    } else {
      expect_true(jsonlite::validate(text))
    }
  }
  # an equation for a diagonal precision, where the library has its square root; one
  # curve at two variables; the smoothing parameter of one level
  expect_identical(refused, c("A_levels_of_a_factor", "C_diagonal_precision", "D_levels", "D_whole_terms"))
})

test_that("numbers come back from the text with all their digits", {
  set.seed(1)
  for (v in c(0.1, 1 / 3, pi * 1e-300, 2^52 + 1, -5e-324, stats::rnorm(200) * 10^stats::runif(200, -300, 300))) {
    m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x), fixed = c("mu:x" = v))
    tree <- read_description(description_text(m))
    expect_identical(as.double(tree$parameters$mu$terms[[2L]]$coefficient_holds$x), v)
  }
})

test_that("a list of one name stays a list", {
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 0 + x))
  expect_match(gsub("[ \n]", "", description_text(m)), '"columns":["x"]', fixed = TRUE)
})
