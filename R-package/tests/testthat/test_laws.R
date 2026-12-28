parse_catalogue <- function(path) {
  lines <- readLines(path, warn = FALSE)
  vector_names <- c("copula", "dirichlet", "multinomial", "mvgaussian", "mvstudent")
  out <- list()
  cur <- NULL
  for (line in lines) {
    if (!nzchar(trimws(line))) {
      next
    }
    if (!startsWith(line, "  ")) {
      cur <- sub(":.*$", "", line)
      if (cur %in% vector_names) {
        cur <- NULL
        next
      }
      out[[cur]] <- list(
        discrete = grepl(": discrete,", line, fixed = TRUE),
        support = sub("^.*, values (\\S+) to (\\S+), start.*$", "\\1 \\2", line),
        size = FALSE,
        location = NULL,
        parameters = list()
      )
    } else if (!is.null(cur)) {
      txt <- trimws(line)
      if (startsWith(txt, "data size:")) {
        out[[cur]]$size <- TRUE
      } else if (startsWith(txt, "location:")) {
        out[[cur]]$location <- trimws(sub("^location:", "", txt))
      } else if (startsWith(txt, "vector;") || startsWith(txt, "takes ")) {
        next
      } else {
        semi <- regexpr(";", txt, fixed = TRUE)[1L]
        left <- substr(txt, 1L, semi - 1L)
        meaning <- trimws(substr(txt, semi + 1L, nchar(txt)))
        colon <- regexpr(":", left, fixed = TRUE)[1L]
        pname <- trimws(substr(left, 1L, colon - 1L))
        spec <- trimws(substr(left, colon + 1L, nchar(left)))
        comma <- regexpr(",", spec, fixed = TRUE)[1L]
        bounds_str <- trimws(substr(spec, 1L, comma - 1L))
        rest <- trimws(substr(spec, comma + 1L, nchar(spec)))
        link_str <- trimws(sub(",\\s*continuous order.*$", "", rest))
        if (bounds_str == "circular") {
          lo <- -Inf
          hi <- Inf
        } else {
          ends <- strsplit(bounds_str, " to ", fixed = TRUE)[[1L]]
          parse_end <- function(s) {
            if (s == "-inf") -Inf else if (s == "inf") Inf else as.numeric(s)
          }
          lo <- parse_end(ends[1L])
          hi <- parse_end(ends[2L])
        }
        out[[cur]]$parameters[[pname]] <- list(
          lower = lo,
          upper = hi,
          link = link_str,
          meaning = meaning
        )
      }
    }
  }
  out
}

test_that("univariate_laws and *_distrib() match distrib_catalogue.txt", {
  cat_laws <- parse_catalogue(test_path("distrib_catalogue.txt"))
  pkg_laws <- laplace:::univariate_laws
  expect_identical(sort(names(pkg_laws)), sort(names(cat_laws)))

  for (nm in names(cat_laws)) {
    expected <- cat_laws[[nm]]
    actual <- pkg_laws[[nm]]
    expect_identical(actual$discrete, expected$discrete, info = nm)
    expect_identical(actual$location, expected$location, info = nm)
    if (!expected$size) {
      expect_identical(paste(vapply(actual$support, format, "", digits = 6), collapse = " "),
                       gsub("inf", "Inf", expected$support, fixed = TRUE), info = nm)
    }
    effects <- !expected$discrete && !(nm %in% c("beta", "chisq", "vonmises"))
    expect_identical(actual$effects, effects, info = nm)
    expect_identical(actual$centred, !(nm %in% c("gumbel", "skewt")), info = nm)
    expect_identical(actual$size, expected$size, info = nm)
    expect_identical(names(actual$parameters), names(expected$parameters), info = nm)

    fn <- get(paste0(nm, "_distrib"), envir = asNamespace("laplace"))
    d <- if (nm == "betabinom") fn(size = 1) else fn()
    for (p in names(expected$parameters)) {
      ep <- expected$parameters[[p]]
      ap <- actual$parameters[[p]]
      expect_identical(format(ap$lower, digits = 6), format(ep$lower, digits = 6), info = paste(nm, p, "lower"))
      expect_identical(format(ap$upper, digits = 6), format(ep$upper, digits = 6), info = paste(nm, p, "upper"))
      expect_identical(ap$meaning, ep$meaning, info = paste(nm, p, "meaning"))
      expect_identical(
        laplace:::link_text(d@links[[p]]),
        laplace:::link_text(catalogue_link(ep$link)),
        info = paste(nm, p, "link")
      )
    }
  }
})

test_that("exported *_distrib functions match the catalogue", {
  cat_laws <- parse_catalogue(test_path("distrib_catalogue.txt"))
  exported <- setdiff(grep("_distrib$", getNamespaceExports("laplace"), value = TRUE), "compile_distrib")
  expected <- c(paste0(names(cat_laws), "_distrib"), "fixed_distrib", "transformed_distrib", "truncated_distrib",
                "inflated_distrib", "adjusted_distrib", "mixture_distrib", "hidden_markov_distrib",
                "mvgaussian1_distrib", "mvgaussian2_distrib", "mvstudent_t1_distrib", "mvstudent_t2_distrib",
                "mvpowerexp1_distrib", "mvpowerexp2_distrib", "multinomial_distrib", "dirichlet_distrib",
                "ordinal_distrib")
  expect_identical(sort(exported), sort(expected))
})

test_that("the ready curves match curves.txt", {
  lines <- unlist(lapply(names(laplace:::ready_curves), function(nm) {
    curve <- laplace:::ready_curves[[nm]]
    c(paste0(nm, ": ", paste(curve$data, collapse = ", ")),
      paste0("  ", names(curve$parameters), ifelse(names(curve$parameters) %in% curve$positive, "+", ""), ": ",
             unlist(curve$parameters)))
  }))
  expect_identical(lines, readLines(test_path("curves.txt"), warn = FALSE))
})
