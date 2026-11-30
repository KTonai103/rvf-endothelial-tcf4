#!/usr/bin/env Rscript
## =============================================================================
## Supplemental Figure S1A: HUVEC TCF4 knockdown efficiency by probe-based RT-qPCR (2^-ddCq)
## (Expanded Methods S2.7c)
##
## Knockdown efficiency measured on the RNA submitted for bulk RNA-seq.
## Same quantification as the CD31+/CD31- fraction analysis (PCR/PCR_analysis_TCF4.py):
##   ΔCq  = Cq(TCF4) − Cq(reference)
##   ΔΔCq = ΔCq − mean(ΔCq of control group)
##   fold = 2^(−ΔΔCq)
## Only the chemistry differs: a probe-based duplex here, SYBR Green there.
## Statistics: one-way ANOVA on ΔCq, then Dunnett's test against siCtrl (multcomp).
##
## Input : PCR/admin_2025-08-19 11-22-13_BR010519 -  Quantification Cq Results.csv
##           Cq export of the qPCR run (not included in this release); columns used:
##           Well, Fluor, Content, Sample, Cq
##           FAM = TCF4, HEX = TBP (duplex in the same well); every sample in technical duplicate
##           K1-K12 = the samples submitted for bulk RNA-seq; L1-L12 = a second, independently
##           transfected set run on the same qPCR plate (see "Experimental design" below).
##           In the code, "Plate" is this K/L set (the first letter of the sample name).
## Output: reconstruction/results_supp_S7/qPCR_*.csv   (per-sample, replicate-QC and group summary
##           tables; written only with --recompute)
##         reconstruction/figures/Supp_S7/Supp_S7_A_KD_efficiency.pdf   (Supplemental Figure S1A)
##         reconstruction/figures/Supp_S7/_qc/Supp_S7_A_KD_efficiency_plateL.pdf   (plate L, for
##           checking; not shown in the article, its numbers are given in Expanded Methods S2.7c)
##         The folder and file names keep the number this figure had during the analysis (S7).
##
## Figure format: Arial, vector PDF with embedded fonts (cairo_pdf).
## Run: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 Rscript PCR/TCF4_KD_qPCR_ddCq.R   (default: redraw the figure from the saved numbers)
##      (under the C locale, the "↓" in the knockdown labels is printed as "...")
##      Rscript PCR/TCF4_KD_qPCR_ddCq.R --recompute  (recompute from the Cq values and rewrite the CSVs in results_supp_S7/)
## Environment: R 4.4.1 with multcomp 1.4.26 (environment/R_sessionInfo_qPCR.txt).
##
## The panel is drawn at its size in the assembled figure (2.908 x 2.549 in), so the assembly scale is
## about 1.0 and the text is at least 8 pt (the superscript of the P values: 0.7 x 10 pt = 7 pt).
## No heading is drawn on the panel (AHA: headings belong in the figure legend).
## By default the statistics are not recomputed: the Dunnett P values (multcomp::glht) come from
## numerical integration in mvtnorm, which uses random numbers, so the last digits can change between
## runs. The figure is drawn from the values saved in results_supp_S7/ by an earlier --recompute run,
## and the CSVs are not overwritten.
## =============================================================================

suppressPackageStartupMessages({
  ## multcomp loads MASS, which masks dplyr::select, so multcomp is loaded before dplyr
  library(multcomp)
  library(dplyr); library(tidyr); library(readr); library(ggplot2)
})
select <- dplyr::select

ROOT <- "/path/to/RVFailure_scRNA_TCF4"
CSV  <- file.path(ROOT, "PCR",
                  "admin_2025-08-19 11-22-13_BR010519 -  Quantification Cq Results.csv")
FIG_DIR <- file.path(ROOT, "reconstruction/figures/Supp_S7")
QC_DIR  <- file.path(FIG_DIR, "_qc")
RES_DIR <- file.path(ROOT, "reconstruction/results_supp_S7")
for (d in c(FIG_DIR, QC_DIR, RES_DIR)) dir.create(d, showWarnings = FALSE, recursive = TRUE)

## Default: redraw from the saved numbers only; steps 1-4 run only with --recompute
RECOMPUTE <- "--recompute" %in% commandArgs(trailingOnly = TRUE)
PANEL_W <- 2.908   # in; 0.06 pt smaller than the slot of panel A in Supplemental Figure S1 (0.44 x 476 pt = 209.44 pt)
PANEL_H <- 2.549   # in; 0.07 pt smaller than the row height of 2.55 in (so that the assembly scale is not below 1.0)

## ── Experimental design ─────────────────────────────────────────────────────
## K1-K4 = siCtrl, K5-K8 = s533401, K9-K12 = s533402 (the same layout for L1-L12).
##
## KD1/KD2 labels: the samples were submitted for sequencing in the order siCtrl -> s533401 -> s533402,
## and the sequencing facility labelled them siCtrl, TCF4KD1 and TCF4KD2 in that order, so
## KD1 = s533401 (K5-K8) and KD2 = s533402 (K9-K12). The differential expression
## (bulk_RNAseq/KD_PyDESeq2.py; volcano plots in Supplemental Figure S1B-C) uses the same labels.
ASSAY_TO_LABEL <- c("s533401" = "KD1", "s533402" = "KD2")

## L1-L12 (outputs under QC_DIR): cells transfected independently on another plate under the same
## conditions as K; not sequenced. Reported only as an independent replicate of the knockdown
## efficiency (Expanded Methods S2.7c).

DESIGN <- tibble::tibble(
  Num   = 1:12,
  Assay = rep(c("siCtrl", "s533401", "s533402"), each = 4)
) %>%
  mutate(Group = ifelse(Assay == "siCtrl", "siCtrl", ASSAY_TO_LABEL[Assay]))

TARGET_FLUOR <- c(FAM = "TCF4", HEX = "TBP")   # FAM = target, HEX = endogenous control
REF_GENE     <- "TBP"
CTRL_GROUP   <- "siCtrl"
GROUP_ORDER  <- c("siCtrl", "KD1", "KD2")
COL <- c(siCtrl = "#888888", KD1 = "#4292C6", KD2 = "#6BAED6")   # siCtrl grey, KD1 and KD2 blue

## Figure format: Arial, vector PDF, embedded fonts
FONT <- "Arial"
PT   <- 1 / 2.845276          # pt -> mm (ggplot geom_text sizes are given in mm)

if (RECOMPUTE) {   # steps 1-4 run only with --recompute (the block closes after step 4)
## ── 1. Read the Cq export ───────────────────────────────────────────────────
raw <- read_csv(CSV, na = c("NaN", ""), show_col_types = FALSE,
                name_repair = "unique_quiet")

wells <- raw %>%
  filter(Content == "Unkn", !is.na(Cq)) %>%
  transmute(Well, Sample,
            Target = unname(TARGET_FLUOR[Fluor]),
            Cq,
            Plate = substr(Sample, 1, 1),
            Num   = suppressWarnings(as.integer(sub("^[KL]", "", Sample)))) %>%
  filter(Plate %in% c("K", "L"), !is.na(Num)) %>%
  left_join(DESIGN, by = "Num") %>%
  mutate(Group = factor(Group, levels = GROUP_ORDER))

stopifnot(all(!is.na(wells$Target)), all(!is.na(wells$Group)))

## Count the standard and negative-control (NC) wells that have a Cq. No standard curve is used:
## quantification is relative (2^-ddCq).
n_std <- sum(raw$Content %in% c("Std", "Neg Ctrl") & !is.na(raw$Cq))
message(sprintf("Standards / NC with a detectable Cq: %d (expected 0 -> use of 2^-ddCq is appropriate)",
                n_std))

## ── 2. QC of the technical duplicates ───────────────────────────────────────
qc <- wells %>%
  group_by(Plate, Num, Sample, Group, Assay, Target) %>%
  summarise(n_wells = n(), mean_Cq = mean(Cq), rep_range = max(Cq) - min(Cq),
            wells = paste(sort(Well), collapse = "/"), .groups = "drop")

## Warnings: a sample that does not have exactly two wells, and the number of samples whose duplicate
## Cq values differ by more than 0.5 cycles.
if (any(qc$n_wells != 2))  warning("some samples do not have exactly two wells (technical duplicates)")
if (any(qc$rep_range > 0.5))
  warning(sprintf("%d samples have duplicate Cq values that differ by more than 0.5 cycles",
                  sum(qc$rep_range > 0.5)))
message(sprintf("Technical duplicates: max Cq range = %.3f cycles (%d samples x 2 targets)",
                max(qc$rep_range), nrow(qc) / 2))
write_csv(qc, file.path(RES_DIR, "qPCR_TCF4_KD_technical_replicate_QC.csv"))

## ── 3. ΔCq / ΔΔCq / fold change ─────────────────────────────────────────────
## ΔΔCq within each set (K, L), against the mean ΔCq of the siCtrl samples of that set
per_sample <- qc %>%
  select(Plate, Num, Sample, Group, Assay, Target, mean_Cq) %>%
  pivot_wider(names_from = Target, values_from = mean_Cq) %>%
  mutate(dCq = .data[["TCF4"]] - .data[[REF_GENE]]) %>%
  group_by(Plate) %>%
  mutate(ddCq = dCq - mean(dCq[Group == CTRL_GROUP]),
         fold = 2^(-ddCq)) %>%
  ungroup() %>%
  arrange(Plate, Num)

write_csv(per_sample, file.path(RES_DIR, "qPCR_TCF4_KD_ddCq_perSample.csv"))

summ <- per_sample %>%
  group_by(Plate, Group, Assay) %>%
  summarise(n = n(),
            mean_dCq  = mean(dCq),
            mean_fold = mean(fold),
            sd_fold   = sd(fold),
            sem_fold  = sd(fold) / sqrt(n()),
            knockdown_pct = (1 - mean(fold)) * 100,
            .groups = "drop") %>%
  arrange(Plate, Group)

## ── 4. Statistics: one-way ANOVA + Dunnett (vs siCtrl) on ΔCq ───────────────
## ΔCq is on the log scale, so the tests use ΔCq, not the fold change.
run_stats <- function(d) {
  d <- d %>% mutate(Group = factor(as.character(Group), levels = GROUP_ORDER))
  fit  <- aov(dCq ~ Group, data = d)
  aovp <- summary(fit)[[1]][["Pr(>F)"]][1]
  dn   <- summary(glht(fit, linfct = mcp(Group = "Dunnett")))
  tibble::tibble(
    contrast   = names(dn$test$coefficients),
    estimate   = as.numeric(dn$test$coefficients),   # ΔΔCq
    fold       = 2^(-as.numeric(dn$test$coefficients)),
    t_value    = as.numeric(dn$test$tstat),
    p_dunnett  = as.numeric(dn$test$pvalues),
    anova_p    = aovp
  )
}
stats_all <- per_sample %>%
  group_by(Plate) %>% group_modify(~ run_stats(.x)) %>% ungroup()

write_csv(left_join(summ, stats_all %>%
                      mutate(Group = sub(" -.*", "", contrast)) %>%
                      select(Plate, Group, p_dunnett, anova_p),
                    by = c("Plate", "Group")),
          file.path(RES_DIR, "qPCR_TCF4_KD_group_summary_stats.csv"))

print(as.data.frame(summ), digits = 4)
print(as.data.frame(stats_all), digits = 4)
} else {
  ## Default: read the saved numbers (written by an earlier --recompute run); no CSV is written
  message("Re-plotting from saved results in ", RES_DIR, " (no recomputation, no CSV written)")
  per_sample <- read_csv(file.path(RES_DIR, "qPCR_TCF4_KD_ddCq_perSample.csv"), show_col_types = FALSE)
  saved <- read_csv(file.path(RES_DIR, "qPCR_TCF4_KD_group_summary_stats.csv"), show_col_types = FALSE)
  summ <- saved %>%
    select(Plate, Group, Assay, n, mean_dCq, mean_fold, sd_fold, sem_fold, knockdown_pct)
  stats_all <- saved %>% filter(!is.na(p_dunnett)) %>%
    transmute(Plate, contrast = paste(Group, "-", CTRL_GROUP), p_dunnett, anova_p)
  print(as.data.frame(saved), digits = 4)
}

## ── 5. Plot ─────────────────────────────────────────────────────────────────
## P values in plotmath (italic(P) = a x 10^b). plotmath is used instead of Unicode superscripts,
## which Arial lacks.
fmt_p <- function(p) {
  ifelse(p < 1e-4,
         { e <- floor(log10(p)); m <- round(p / 10^e, 1)
           sprintf("italic(P)==%.1f%%*%%10^%d", m, e) },
         sprintf("italic(P)==%.3f", p))
}

make_panel <- function(plate, subtitle) {
  d <- per_sample %>% filter(Plate == plate) %>%
    mutate(Group = factor(as.character(Group), levels = GROUP_ORDER))
  s <- summ %>% filter(Plate == plate) %>%
    mutate(Group = factor(as.character(Group), levels = GROUP_ORDER))
  st <- stats_all %>% filter(Plate == plate) %>%
    mutate(Group = factor(sub(" -.*", "", contrast), levels = GROUP_ORDER))

  lab <- s %>% left_join(st %>% select(Group, p_dunnett), by = "Group") %>%
    mutate(y   = mean_fold + sem_fold,
           pct = ifelse(Group == CTRL_GROUP, NA_character_,
                        sprintf("%.1f%%↓", knockdown_pct)),
           ptxt = ifelse(Group == CTRL_GROUP, NA_character_, fmt_p(p_dunnett)))

  ymax <- max(d$fold, lab$y, na.rm = TRUE)

  ggplot(s, aes(Group, mean_fold, fill = Group)) +
    geom_col(width = 0.65, colour = NA) +
    geom_errorbar(aes(ymin = mean_fold - sem_fold, ymax = mean_fold + sem_fold),
                  width = 0.18, linewidth = 0.4, colour = "black") +
    geom_point(data = d, aes(Group, fold), inherit.aes = FALSE,
               size = 0.7, colour = "black") +
    geom_text(data = lab, aes(Group, y + ymax * 0.20, label = pct, colour = Group),
              inherit.aes = FALSE, size = 8 * PT, fontface = "bold",
              family = FONT, na.rm = TRUE) +
    geom_text(data = lab, aes(Group, y + ymax * 0.10, label = ptxt),
              # AHA minimum font size in figures: 8 pt. plotmath superscripts are about 0.7 x the
              # base size, so this label (which has a superscript) uses a 10-pt base, giving 7 pt.
              inherit.aes = FALSE, size = 10 * PT, colour = "grey25",
              family = FONT, parse = TRUE, na.rm = TRUE) +
    scale_fill_manual(values = COL, guide = "none") +
    scale_colour_manual(values = COL, guide = "none") +
    scale_x_discrete(labels = c(siCtrl = "siCtrl", KD1 = "siTCF4 KD1", KD2 = "siTCF4 KD2")) +
    scale_y_continuous(expand = expansion(mult = c(0, 0.30))) +
    ## No title on the panel (AHA: headings belong in the figure legend).
    labs(x = NULL, y = expression("Relative " * italic("TCF4") * " expression")) +
    ## The `subtitle` argument (2^-ΔΔCq, normalized to TBP; mean ± SEM, n = 4) is not drawn: the
    ## legend of Supplemental Figure S1 gives this information, and the AHA figure guidelines ask for
    ## no headings on the figure.
    theme_classic(base_size = 8, base_family = FONT) +
    theme(
      axis.title.y  = element_text(size = 8, family = FONT),
      axis.text     = element_text(size = 8, colour = "black", family = FONT),  # AHA minimum (8 pt)
      axis.line     = element_line(linewidth = 0.4),
      axis.ticks    = element_line(linewidth = 0.4),
      plot.margin   = margin(5, 2, 2, 2)   # 5-pt top margin so that the top tick label does not touch the panel edge
    )
}

save_panel <- function(p, path, w = PANEL_W, h = PANEL_H) {
  ## cairo_pdf: vector output with subset-embedded fonts
  cairo_pdf(path, width = w, height = h, family = FONT, onefile = FALSE)
  print(p)
  invisible(dev.off())
  message(sprintf("Saved: %s (%.2f x %.2f in / %.0f x %.0f mm, %.2f MB)",
                  path, w, h, w * 25.4, h * 25.4, file.size(path) / 1e6))
}

## Superscripts and Greek letters in plotmath, not Unicode (Arial lacks some of these glyphs).
## sub_expr() builds the subtitle passed to make_panel(), which does not draw it (see above).
sub_expr <- function(suffix = "") {
  bquote(2^{-Delta*Delta*Cq} ~ "normalized to" ~ italic(TBP) *
         .(paste0("; mean ± SEM, n = 4", suffix)))
}
save_panel(make_panel("K", sub_expr()), file.path(FIG_DIR, "Supp_S7_A_KD_efficiency.pdf"))
if (RECOMPUTE) {   # the plate L panel (for checking only) is redrawn only with --recompute
  save_panel(make_panel("L", sub_expr(" (plate L set)")),
             file.path(QC_DIR, "Supp_S7_A_KD_efficiency_plateL.pdf"))
}

## ── 6. Numbers for the figure legend (Supplemental Figure S1A) ──────────────
## (the printed header uses the number the figure had during the analysis, S7)
cat("\n--- numbers for the Supp Fig S7 legend (plate K = sequenced samples) ---\n")
legend_tbl <- summ %>% filter(Plate == "K") %>%
  left_join(stats_all %>% filter(Plate == "K") %>%
              mutate(Group = sub(" -.*", "", contrast)) %>% select(Group, p_dunnett),
            by = "Group")
for (i in seq_len(nrow(legend_tbl))) {
  r <- legend_tbl[i, ]
  cat(sprintf("  %-6s (%s): fold = %.3f +/- %.3f (SEM), knockdown = %.1f%%%s\n",
              r$Group, r$Assay, r$mean_fold, r$sem_fold, r$knockdown_pct,
              ifelse(is.na(r$p_dunnett), "", sprintf(", Dunnett P = %.3g", r$p_dunnett))))
}
cat(sprintf("  one-way ANOVA on dCq: P = %.3g\n",
            stats_all$anova_p[stats_all$Plate == "K"][1]))
cat("\nDone.\n")
