# Endothelial TCF4 in right ventricular failure: analysis code

Code for: *Single-cell transcriptomics identifies TCF4 as a candidate regulator of the endothelial response in right ventricular failure*. Circulation: Heart Failure (submitted).

> **Status: code for the submitted manuscript (2026-11-30).** The GEO series (GSE353874) are private until the article is published.

Repository: https://github.com/KTonai103/rvf-endothelial-tcf4

## Data

| Data | Where |
|---|---|
| Mouse PAB / TAC single-cell RNA-seq (raw FASTQ and processed matrices), HUVEC *TCF4* knockdown bulk RNA-seq | GEO SuperSeries GSE353874 (SubSeries GSE353872, mouse; GSE353873, HUVEC) |
| Human single-cell data (raw files and processed count matrices) | Controlled access (see the Data Availability statement of the article) |
| De-identified clinical metadata | Available on request on the same terms as the human single-cell data (see the Data Availability statement of the article) |
| Immunofluorescence images and counts; qPCR Cq values | Not included in this repository |

Scripts read and write under a project root that is written as `/path/to/RVFailure_scRNA_TCF4`
(the original absolute path was replaced in this release). Set it to a folder of your own and place the
GEO files where the scripts read them:

| GEO file | Path under the project root | Read by |
|---|---|---|
| `{PAB,TAC}_{Sham,1W,2W,4W}_cellbender_filtered.h5` (GSE353872) | `reconstruction/cellbender_filtered/` (same names; the human files, obtained under controlled access, go to the same folder as `hRVF_{P1-P4,R1-R4}_cellbender_filtered.h5`) | `01_qc_integration/Nb01_QC_DoubletDetection.ipynb` |
| `F10767_vx0229_raw_count.tsv` (GSE353873) | any folder (passed with `--raw`) | `bulk_RNAseq/KD_PyDESeq2.py` |
| `HUVEC_TCF4KD_filtered_counts_symbol.csv` (GSE353873) | `bulk_RNAseq/results_bulk_RNAseq/filtered_counts_KD_symbol.csv` | `bulk_RNAseq/KD_PyDESeq2.py --filtered` |
| `HUVEC_TCF4KD1_vs_siCtrl_PyDESeq2.csv`, `HUVEC_TCF4KD2_vs_siCtrl_PyDESeq2.csv` (GSE353873) | `bulk_RNAseq/results_bulk_RNAseq/DEG_KD1_vs_siCtrl_all.csv`, `DEG_KD2_vs_siCtrl_all.csv` (also written by `KD_PyDESeq2.py`) | `bulk_RNAseq/build_causalcore_142_canonical.py`, `03_downstream/make_Fig3B_GSEA_KD1_KD2.py` |

Later steps read the intermediate files that earlier steps write (h5ad files, pySCENIC results); each script names
its inputs near the top.

## Contents

| Folder | What it does |
|---|---|
| `01_qc_integration/` | QC and doublet removal, scVI integration, cell-type annotation, EC subclustering (Jupyter notebooks Nb01–Nb04 with outputs cleared, and helper scripts) |
| `02_pyscenic/` | pySCENIC: shared pipeline (`pyscenic_common.py`, scikit-learn GRNBoost2 without Dask, cisTarget, AUCell), the definitive human reconstruction, the five-seed Vascular-EC runs, regulon filtering |
| `03_downstream/` | pseudobulk DE and label permutation, cell-type screening (Storey's pi1), RV-specificity interaction, consensus regulon activity per patient, regulon GSEA in the knockdown, CausalCore and quiescence scores, four-axis GSEA, EndoMT, PAPI correlation, IF statistics |
| `common/` | shared helpers imported by the analysis scripts (paths, h5ad reading, plotting style, and the panel sizes in `regen_spec.json`) |
| `bulk_RNAseq/` | knockdown count filtering and PyDESeq2, CausalCore (KD1 down AND KD2 down, 142 genes), external validation in GSE242102 |
| `PCR/` | qPCR analyses (R and Python) |
| `cellbender_logs/` | CellBender 0.3.0 log for each of the 16 samples (version and full command line) |
| `environment/` | conda environments and package records |
| `docs/script_to_figure.md` | which analysis script feeds which figure panel or table (numbering of the article) |
| `MANIFEST.tsv` | every file in this release, its role and the figure or table it serves |

This release contains the analysis code. Scripts that only draw or assemble figures and tables are not included;
several analysis scripts also save a plot of their result.

Figure numbers inside script comments and output folder names follow the numbering used during the analysis;
`docs/script_to_figure.md` and `MANIFEST.tsv` give the numbering of the article.

## Environments

| Environment | Used for | File |
|---|---|---|
| `scrna-main-2026Feb` (Python 3.10) | QC, scVI, annotation, downstream analyses | `environment/scrna-main-2026Feb.yml` |
| `scenic` (Python 3.10) | pySCENIC (run on a Linux CPU server) | `environment/scenic.yml` |
| `cellbender-env` (Python 3.7) | CellBender 0.3.0 (Linux CPU server) | `environment/cellbender_pip_freeze.txt` |
| `tcf4_bulk_2025Jan` | bulk RNA-seq PyDESeq2 | `environment/tcf4_bulk_2025Jan.yml` |
| R 4.4.1 + multcomp | qPCR statistics | `environment/R_sessionInfo_qPCR.txt` |

```bash
conda env create -f environment/scrna-main-2026Feb.yml
conda env create -f environment/scenic.yml
conda env create -f environment/tcf4_bulk_2025Jan.yml
```

Three steps used package versions that are not in these files:

| Step | Packages | Note |
|---|---|---|
| `03_downstream/Nb12_CellType_Screening.py` (cell-type screening) | decoupler 2.1.1 (pseudobulk aggregation), PyDESeq2 0.5.4 | run in a copy of `scrna-main-2026Feb`; the other PyDESeq2 steps use PyDESeq2 0.5.2 from `scrna-main-2026Feb` or `tcf4_bulk_2025Jan` |
| `01_qc_integration/Nb03_CellType_Annotation.ipynb` | CellTypist 1.7.1 | loads a reference model for inspection only; the cell-type labels come from marker genes |
| `03_downstream/regulon_GOBP_ORA.py` (GO:BP over-representation of the human TCF4(+) regulon, Figure 3C) | gseapy 1.2.1 | the analysis was first run with gseapy 1.2.1; this script gives the same terms, overlaps and P values with gseapy 1.2.1 and with gseapy 1.1.12 from `scrna-main-2026Feb` (checked on 2026-12-01). It downloads the Enrichr library `GO_Biological_Process_2025`, so it needs internet access. `03_downstream/fig0_regulon_GOBP_ORA.py` then writes the GO:BP table and plot. The preranked GSEA (Figure 3B, 3D) used gseapy 1.1.12 from `scrna-main-2026Feb` |

To run these steps, make a copy of `scrna-main-2026Feb` and add the pinned packages to the copy, so that the
main environment keeps PyDESeq2 0.5.2 and gseapy 1.1.12 (these commands were not tested on a fresh install):

```bash
conda create -n scrna-extra --clone scrna-main-2026Feb
conda activate scrna-extra
pip install -r environment/pip_additional.txt
```

Read alignment
(Cell Ranger 7.1.0 `multi`, Flex probe sets v1.0.1; HISAT2 2.1.0 and Cufflinks/Cuffdiff 2.2.1 for
bulk RNA-seq) was run by the sequencing facility and is not part of this code.

## Analyses not reported in the manuscript

Some scripts also run checks or draw plots that the manuscript does not report. The docstring of each script
says which parts these are. The main ones:

| Script | Part not reported |
|---|---|
| `02_pyscenic/A6_Filter_Stages_v3.py` | the RSS stage of the candidate filter (it removed none of the 11 regulons, so the manuscript reports two stages) |
| `03_downstream/B9_RVspecificity_donor_interaction_2026-07-12.py` | the TAC equivalence test |
| `03_downstream/B9b_pi1_donor_jackknife_2026-07-12.py` | the whole script (donor jackknife of pi1) |
| `03_downstream/Nb12_CellType_Screening.py` | Part 3, knockdown module scores per cell type (excluded because the gene sets come from the knockdown itself) |
| `03_downstream/Nb12c_MultiMetric_CellType_Screening.py` | the whole script (several screening metrics in one figure) |
| `03_downstream/clinical_loader.py` | the per-patient TCF4 summary of the Capillary EC subset |
| `01_qc_integration/Nb04_EC_Subclustering.py` | the whole script (automatic EC subclustering, an alternative to the notebook) |
| `01_qc_integration/Nb04_EC_Subclustering.ipynb` | the Capillary EC subset at the end (the manuscript uses the Vascular EC pool) |
| `01_qc_integration/Nb14_Fig1D_EC_Subtype_Annotation.ipynb` | the whole notebook (interactive EC subtype inspection; Figure 1D comes from the two `Nb14_Fig1D_*.py` scripts) |

## Order of analysis

`01_qc_integration` → `02_pyscenic` → `03_downstream` (see `docs/script_to_figure.md`). `bulk_RNAseq/` (knockdown) and `PCR/` do not depend on the single-cell steps.

Several scripts import shared modules that are in another folder of this release
(`pyscenic_common*.py`, `clinical_loader.py`, and `common/`). From the top of the repository, add these folders to `PYTHONPATH` first:

```bash
export PYTHONPATH="$PWD/02_pyscenic:$PWD/03_downstream:$PWD/common:$PYTHONPATH"
```

`bulk_RNAseq/KD_PyDESeq2.py` can start from the deposited filtered count matrix
(`--filtered HUVEC_TCF4KD_filtered_counts_symbol.csv`, GSE353873) and reproduces the published
differential-expression tables exactly. Random seed 42 throughout.

## License

MIT (code). See `LICENSE`.
