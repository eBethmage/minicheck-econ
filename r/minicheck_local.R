# MiniCheck Local from R: the probability that a text supports a claim.
# Needs only base R; the model runs in MiniCheck Local's own private Python.
#
#   source("/path/to/minicheck-econ/r/minicheck_local.R")
#
#   minicheck_score("The students are preparing for an exam.",
#                   "A group of students study in the library for their final exams.")
#   #> [1] 0.98...
#
#   minicheck_score(claim, text)                 # one claim, one text
#   minicheck_score(c(c1, c2), text)             # many claims, one text
#   minicheck_score(claim, c(t1, t2))            # one claim, many texts
#   minicheck_score(c(c1, c2), c(t1, t2))        # pairs: c1 with t1, c2 with t2
#   df$prob <- minicheck_score(df$claim, df$text)
#   minicheck_score_matrix(c(c1, c2), c(t1, t2, t3))   # every claim with every text: 2 x 3 matrix
#
# Every call loads the model once (a few seconds), so pass whole vectors
# instead of calling it in a loop.

# Set by install.sh to the folder MiniCheck Local was installed in.
.minicheck_home_default <- NULL

minicheck_home <- function(home = NULL) {
  is_home <- function(p) !is.null(p) && nzchar(p) && file.exists(file.path(p, "bin", "minicheck"))
  if (!is.null(home)) {
    if (!is_home(home)) stop("no MiniCheck Local installation at home = '", home, "' (expected bin/minicheck there)")
    return(normalizePath(home))
  }
  env <- Sys.getenv("MINICHECK_HOME", "")
  if (nzchar(env)) {
    if (!is_home(env)) stop("MINICHECK_HOME = '", env, "' does not contain bin/minicheck")
    return(normalizePath(env))
  }
  if (is_home(.minicheck_home_default)) return(.minicheck_home_default)
  stop("cannot find MiniCheck Local. Pass home = '/path/to/minicheck-econ', ",
       "set Sys.setenv(MINICHECK_HOME = ...), or run its install.sh again.")
}

#' Probability (0..1) that `text` supports `claim`.
#'
#' @param claim,text Character vectors of the same length; a length-1 vector is
#'   reused for every element of the other. NA in either gives NA.
#' @param model "flan-t5-large", "deberta-v3-large", "roberta-large", "bespoke-7b" or
#'   "bespoke-7b-8bit". Default NULL: "flan-t5-large" if it is installed, otherwise
#'   the model that is installed.
#' @param device "auto" (default: "cpu" for the small models, which matches the official code
#'   exactly, and "mps", the Mac GPU, for the 7B models), "cpu" or "mps".
#' @param home The MiniCheck Local folder; found automatically after install.sh.
#' @param quiet Hide the progress messages.
#' @return A numeric vector of probabilities.
minicheck_score <- function(claim, text, model = NULL, device = "auto",
                            home = NULL, quiet = FALSE) {
  claim <- as.character(claim)
  text <- as.character(text)
  if (length(claim) == 0L || length(text) == 0L) return(numeric(0))
  n <- max(length(claim), length(text))
  if (!(length(claim) %in% c(1L, n)) || !(length(text) %in% c(1L, n))) {
    stop("claim and text must have the same length (or one of them length 1); got ",
         length(claim), " and ", length(text))
  }
  claim <- rep_len(claim, n)
  text <- rep_len(text, n)
  result <- rep(NA_real_, n)
  use <- !is.na(claim) & !is.na(text)
  if (!any(use)) return(result)

  bin <- file.path(minicheck_home(home), "bin", "minicheck")
  input <- tempfile("minicheck-", fileext = ".csv")
  output <- tempfile("minicheck-", fileext = ".txt")
  on.exit(unlink(c(input, output)), add = TRUE)
  utils::write.csv(
    data.frame(claim = enc2utf8(claim[use]), text = enc2utf8(text[use]), stringsAsFactors = FALSE),
    input, row.names = FALSE, fileEncoding = "UTF-8"
  )
  args <- c("score", "--input", input, "--output", output, "--probabilities-only",
            if (!is.null(model)) c("--model", model), "--device", device)
  status <- system2(shQuote(bin), shQuote(args), stdout = "", stderr = if (quiet) FALSE else "")
  if (!identical(as.integer(status), 0L) || !file.exists(output)) {
    stop("MiniCheck failed (exit code ", status, "); see the message above.", call. = FALSE)
  }
  probs <- as.numeric(readLines(output, warn = FALSE))
  if (length(probs) != sum(use)) stop("MiniCheck returned ", length(probs), " values for ", sum(use), " pairs")
  result[use] <- probs
  result
}

#' Every claim against every text.
#'
#' @param claims,texts Character vectors (any lengths).
#' @inheritParams minicheck_score
#' @return A matrix with one row per claim and one column per text; entry [i, j]
#'   is the probability that texts[j] supports claims[i]. Row and column names are
#'   taken from names(claims) and names(texts). apply(m, 1, max) says whether any
#'   text supports each claim.
minicheck_score_matrix <- function(claims, texts, model = NULL, device = "auto",
                                   home = NULL, quiet = FALSE) {
  row_names <- names(claims)
  col_names <- names(texts)
  claims <- as.character(claims)
  texts <- as.character(texts)
  n <- length(claims)
  m <- length(texts)
  p <- minicheck_score(rep(claims, each = m), rep(texts, times = n),
                       model = model, device = device, home = home, quiet = quiet)
  matrix(p, nrow = n, ncol = m, byrow = TRUE, dimnames = list(row_names, col_names))
}
