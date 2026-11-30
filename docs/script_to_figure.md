# Which analysis script feeds which figure panel or table

Figure and table numbers follow the submitted manuscript. A script listed under several items feeds each of
them; upstream analyses (pySCENIC, screening, DE) are listed under the panels they feed. Scripts that only draw
or assemble figures and tables are not included in this release.

| Figure / table | Script | Role |
|---|---|---|
| Fig. 1B | `01_qc_integration/Nb02_scVI_Integration.ipynb` | scVI integration of four sample sets (PAB, TAC, PAB + TAC, human) |
| Fig. 1B-C | `01_qc_integration/Nb03_CellType_Annotation.ipynb` | cell-type annotation from marker genes; extracts the EC subsets |
| Fig. 1D | `01_qc_integration/Nb04_EC_Subclustering.ipynb` | EC subclustering and the Vascular EC pool (input of the five-seed pySCENIC runs) |
| Fig. 1D | `01_qc_integration/Nb14_Fig1D_EC_matrixplot.py` | EC subtype annotation, step 1: reclustering and marker plots |
| Fig. 1D | `01_qc_integration/Nb14_Fig1D_apply_annotation.py` | EC subtype annotation, step 2: applies the cluster-to-subtype labels |
| Fig. 1E | `03_downstream/Nb12b_PAB_vs_TAC_CellType_DE.py` | PAB-versus-TAC pseudobulk DE per cell type (DEG counts) |
| Fig. 1F | `03_downstream/A1_Pi1_Bootstrap_CI.py` | Storey's pi1 per cell type with 95% bootstrap CIs |
| Fig. 1F | `03_downstream/Nb12_CellType_Screening.py` | disease-vs-control DE per cell type and Storey's pi1 |
| Fig. 2 | `02_pyscenic/pyscenic_common.py` | shared pySCENIC functions (scikit-learn GRNBoost2 without Dask, cisTarget pruning, AUCell) |
| Fig. 2 | `02_pyscenic/pyscenic_common_multiseed.py` | seeded pySCENIC pipeline of the five-seed Vascular EC runs |
| Fig. 2A | `02_pyscenic/A6_Filter_Stages_v3.py` | candidate filter on the five-seed results (535 -> 11 -> 3 regulons; its RSS stage removes none and is not reported) |
| Fig. 2A, 2C, 2E | `02_pyscenic/multiseed_vascular/Nb05c_multiseed_human_vascular.py` | five-seed pySCENIC run, human Vascular EC pool |
| Fig. 2A-B, 2F | `02_pyscenic/multiseed_vascular/Nb05c_multiseed_PAB_vascular.py` | five-seed pySCENIC run, PAB Vascular EC pool |
| Fig. 2A-B, 2F | `02_pyscenic/multiseed_vascular/Nb05c_multiseed_TAC_vascular.py` | five-seed pySCENIC run, TAC Vascular EC pool |
| Fig. 2C, 2E | `03_downstream/make_Fig2CE_consensus_Human.py` | human consensus TCF4(+) AUCell: cell-level Cohen d, exact Mann-Whitney U on patient means, Cliff delta and Hedges g |
| Fig. 2F | `03_downstream/B9_RVspecificity_donor_interaction_2026-07-12.py` | disease x chamber interaction of the consensus regulon activity (mixed model); donor-level effect sizes |
| Fig. 3B | `03_downstream/make_Fig3B_GSEA_KD1_KD2.py` | preranked GSEA of the human TCF4(+) regulon in KD1 and KD2 (NES, P) |
| Fig. 3B, 3D-E | `bulk_RNAseq/KD_PyDESeq2.py` | knockdown count filtering and PyDESeq2 (KD1 and KD2 vs siCtrl); reproduces the deposited DE tables |
| Fig. 3B-C | `02_pyscenic/definitive_human/Nb05_pySCENIC_human.py` | definitive human pySCENIC reconstruction (315 regulons; TCF4(+) regulon, 43 genes) |
| Fig. 3B-C | `02_pyscenic/pyscenic_common.py` | shared pySCENIC functions (scikit-learn GRNBoost2 without Dask, cisTarget pruning, AUCell) |
| Fig. 3C | `03_downstream/fig0_regulon_GOBP_ORA.py` | GO:BP term table and bar plot from the over-representation results of regulon_GOBP_ORA.py |
| Fig. 3C | `03_downstream/regulon_GOBP_ORA.py` | GO:BP over-representation of the human TCF4(+) regulon (42 targets; background = genes detected in >= 3 human Vascular ECs; gseapy enrich, GO_Biological_Process_2025) |
| Fig. 3D | `03_downstream/recompute_4axis_GSEA_2026-09-23.py` | four-axis preranked GSEA of the four ORA terms and the quiescence terms |
| Fig. 3E-F | `bulk_RNAseq/build_causalcore_142_canonical.py` | CausalCore = KD1 down AND KD2 down (142 genes) and its module score |
| Fig. 3F | `03_downstream/make_Fig3D_module_142.py` | CausalCore (142 genes) module scores and cell-level Cohen d per dataset |
| Fig. 4A | `PCR/PCR_analysis_TCF4.py` | Tcf4 RT-qPCR in the CD31+ and CD31- fractions of the mouse RV |
| Fig. 4B-C | `03_downstream/Fig4BC_stats_check.py` | immunofluorescence statistics in SciPy, checked against the reported values |
| Fig. 4D | `02_pyscenic/multiseed_vascular/Nb05c_multiseed_human_vascular.py` | five-seed pySCENIC run, human Vascular EC pool |
| Fig. 4D | `03_downstream/P1d_MultiSeed_Vascular_PAPI.py` | consensus TCF4(+) AUCell versus on-LVAD PAPI; leave-one-out with Fisher-z CIs |
| Fig. 4D | `03_downstream/clinical_loader.py` | loads the de-identified clinical table (not distributed); PAPI per patient |
| Suppl. Fig. S1A | `PCR/TCF4_KD_qPCR_ddCq.R` | HUVEC TCF4 knockdown efficiency (2^-ddCq; ANOVA and Dunnett) |
| Suppl. Fig. S1B-C | `bulk_RNAseq/KD_PyDESeq2.py` | knockdown count filtering and PyDESeq2 (KD1 and KD2 vs siCtrl); reproduces the deposited DE tables |
| Suppl. Fig. S1D | `02_pyscenic/definitive_human/Nb05_pySCENIC_human.py` | definitive human pySCENIC reconstruction (315 regulons; TCF4(+) regulon, 43 genes) |
| Suppl. Fig. S1D | `bulk_RNAseq/xian_concordance_v6.py` | external concordance in GSE242102 (HUVEC TCF4 shRNA knockdown) |
| Suppl. Fig. S2A-B | `01_qc_integration/Nb01_QC_DoubletDetection.ipynb` | QC and doublet removal of the 16 samples (from the CellBender-filtered matrices) |
| Suppl. Fig. S2C-F | `01_qc_integration/Nb02_scVI_Integration.ipynb` | scVI integration of four sample sets (PAB, TAC, PAB + TAC, human) |
| Suppl. Fig. S2D-F | `01_qc_integration/Nb03_CellType_Annotation.ipynb` | cell-type annotation from marker genes; extracts the EC subsets |
| Suppl. Fig. S3 | `01_qc_integration/Nb04_EC_Subclustering.ipynb` | EC subclustering and the Vascular EC pool (input of the five-seed pySCENIC runs) |
| Suppl. Fig. S3 | `01_qc_integration/Nb14_Fig1D_EC_matrixplot.py` | EC subtype annotation, step 1: reclustering and marker plots |
| Suppl. Fig. S3 | `01_qc_integration/Nb14_Fig1D_apply_annotation.py` | EC subtype annotation, step 2: applies the cluster-to-subtype labels |
| Suppl. Fig. S4 | `01_qc_integration/Nb03_CellType_Annotation.ipynb` | cell-type annotation from marker genes; extracts the EC subsets |
| Suppl. Fig. S5 | `03_downstream/Nb12_CellType_Screening.py` | disease-vs-control DE per cell type and Storey's pi1 |
| Suppl. Fig. S6A-D | `03_downstream/make_Supp_S6_quiescence_panels.py` | scores of the two EC-quiescence GO:BP terms; caches the per-cell scores read by P1e |
| Suppl. Fig. S6E | `03_downstream/recompute_4axis_GSEA_2026-09-23.py` | four-axis preranked GSEA of the four ORA terms and the quiescence terms |
| Suppl. Fig. S7 | `common/make_Supp_S8_panels.py` | plotting functions for the EndoMT panels (plot_null_panel is imported by M8c) |
| Suppl. Fig. S7A-F | `03_downstream/M8b_EndoMT_panel_Vascular.py` | EndoMT marker panel in the Vascular EC pools |
| Suppl. Fig. S7G | `03_downstream/M8c_EndoMT_background_null.py` | expression-matched background null test for the EndoMT panel |
| Suppl. Table S1 | `01_qc_integration/Nb01_QC_DoubletDetection.ipynb` | QC and doublet removal of the 16 samples (from the CellBender-filtered matrices) |
| Suppl. Table S3 | `02_pyscenic/multiseed_vascular/Nb05c_multiseed_PAB_vascular.py` | five-seed pySCENIC run, PAB Vascular EC pool |
| Suppl. Table S3 | `02_pyscenic/multiseed_vascular/Nb05c_multiseed_TAC_vascular.py` | five-seed pySCENIC run, TAC Vascular EC pool |
| Suppl. Table S3 | `02_pyscenic/multiseed_vascular/Nb05c_multiseed_human_vascular.py` | five-seed pySCENIC run, human Vascular EC pool |
| Suppl. Table S3 | `02_pyscenic/pyscenic_common_multiseed.py` | seeded pySCENIC pipeline of the five-seed Vascular EC runs |
| Suppl. Table S3A | `02_pyscenic/A1g_consensus_vs_union_regulon.py` | consensus, union and intersection versions of the TCF4(+)/Tcf4(+) regulon across seeds |
| Suppl. Table S3B | `02_pyscenic/A3_Supp_S4_per_seed_table.py` | per-seed table of the five-seed runs |
| Suppl. Table S3C | `02_pyscenic/A6_Filter_Stages_v3.py` | candidate filter on the five-seed results (535 -> 11 -> 3 regulons; its RSS stage removes none and is not reported) |
| Suppl. Table S4 | `bulk_RNAseq/build_causalcore_142_canonical.py` | CausalCore = KD1 down AND KD2 down (142 genes) and its module score |
| Suppl. Table S5 | `02_pyscenic/multiseed_vascular/Nb05c_multiseed_human_vascular.py` | five-seed pySCENIC run, human Vascular EC pool |
| Suppl. Table S5A | `03_downstream/P1e_SuppTable_S5A_PAPI_readouts.py` | Spearman correlation of the five endothelial readouts with PAPI; reads the scores cached by 03_downstream/make_Supp_S6_quiescence_panels.py; --check compares with the printed table |
| Suppl. Table S5A | `03_downstream/make_Supp_S6_quiescence_panels.py` | scores of the two EC-quiescence GO:BP terms; caches the per-cell scores read by P1e |
| Suppl. Table S5A-B | `03_downstream/clinical_loader.py` | loads the de-identified clinical table (not distributed); PAPI per patient |
| Suppl. Table S5B | `03_downstream/P1d_MultiSeed_Vascular_PAPI.py` | consensus TCF4(+) AUCell versus on-LVAD PAPI; leave-one-out with Fisher-z CIs |
| Methods 2.7 | `02_pyscenic/A6_Filter_Stages_v3.py` | candidate filter on the five-seed results (535 -> 11 -> 3 regulons; its RSS stage removes none and is not reported) |
| Expanded Methods S2.1 | `01_qc_integration/Nb01_QC_DoubletDetection.ipynb` | QC and doublet removal of the 16 samples (from the CellBender-filtered matrices) |
| Expanded Methods S2.11 | `03_downstream/Fig4BC_stats_check.py` | immunofluorescence statistics in SciPy, checked against the reported values |
| Expanded Methods S2.11 | `03_downstream/make_Fig2CE_consensus_Human.py` | human consensus TCF4(+) AUCell: cell-level Cohen d, exact Mann-Whitney U on patient means, Cliff delta and Hedges g |
| Expanded Methods S2.2 | `01_qc_integration/Nb02_scVI_Integration.ipynb` | scVI integration of four sample sets (PAB, TAC, PAB + TAC, human) |
| Expanded Methods S2.3 | `01_qc_integration/Nb04_EC_Subclustering.ipynb` | EC subclustering and the Vascular EC pool (input of the five-seed pySCENIC runs) |
| Expanded Methods S2.3 | `01_qc_integration/Nb14_Fig1D_EC_matrixplot.py` | EC subtype annotation, step 1: reclustering and marker plots |
| Expanded Methods S2.4 | `02_pyscenic/A1g_consensus_vs_union_regulon.py` | consensus, union and intersection versions of the TCF4(+)/Tcf4(+) regulon across seeds |
| Expanded Methods S2.4 | `02_pyscenic/definitive_human/Nb05_pySCENIC_human.py` | definitive human pySCENIC reconstruction (315 regulons; TCF4(+) regulon, 43 genes) |
| Expanded Methods S2.4 | `02_pyscenic/multiseed_vascular/Nb05c_multiseed_PAB_vascular.py` | five-seed pySCENIC run, PAB Vascular EC pool |
| Expanded Methods S2.4 | `02_pyscenic/multiseed_vascular/Nb05c_multiseed_TAC_vascular.py` | five-seed pySCENIC run, TAC Vascular EC pool |
| Expanded Methods S2.4 | `02_pyscenic/multiseed_vascular/Nb05c_multiseed_human_vascular.py` | five-seed pySCENIC run, human Vascular EC pool |
| Expanded Methods S2.4 | `02_pyscenic/multiseed_vascular/submit_all.sh` | runs the three five-seed jobs one after another on a Linux server |
| Expanded Methods S2.4 | `02_pyscenic/pyscenic_common.py` | shared pySCENIC functions (scikit-learn GRNBoost2 without Dask, cisTarget pruning, AUCell) |
| Expanded Methods S2.4 | `02_pyscenic/pyscenic_common_multiseed.py` | seeded pySCENIC pipeline of the five-seed Vascular EC runs |
| Expanded Methods S2.4 | `03_downstream/B9_RVspecificity_donor_interaction_2026-07-12.py` | disease x chamber interaction of the consensus regulon activity (mixed model); donor-level effect sizes |
| Expanded Methods S2.5 | `03_downstream/A2_Pseudobulk_Permutation_FDR.py` | exact label-permutation check of the human pseudobulk DE |
| Expanded Methods S2.5 | `03_downstream/Nb08_Pseudobulk_DE.py` | human Vascular EC pseudobulk differential expression (PyDESeq2) |
| Expanded Methods S2.6 | `03_downstream/A1_Pi1_Bootstrap_CI.py` | Storey's pi1 per cell type with 95% bootstrap CIs |
| Expanded Methods S2.6 | `03_downstream/Nb12_CellType_Screening.py` | disease-vs-control DE per cell type and Storey's pi1 |
| Expanded Methods S2.6 | `03_downstream/Nb12b_PAB_vs_TAC_CellType_DE.py` | PAB-versus-TAC pseudobulk DE per cell type (DEG counts) |
| Expanded Methods S2.7 | `03_downstream/fig0_regulon_GOBP_ORA.py` | GO:BP term table and bar plot from the over-representation results of regulon_GOBP_ORA.py |
| Expanded Methods S2.7 | `03_downstream/recompute_4axis_GSEA_2026-09-23.py` | four-axis preranked GSEA of the four ORA terms and the quiescence terms |
| Expanded Methods S2.7 | `03_downstream/regulon_GOBP_ORA.py` | GO:BP over-representation of the human TCF4(+) regulon (42 targets; background = genes detected in >= 3 human Vascular ECs; gseapy enrich, GO_Biological_Process_2025) |
| Expanded Methods S2.7 | `bulk_RNAseq/KD_PyDESeq2.py` | knockdown count filtering and PyDESeq2 (KD1 and KD2 vs siCtrl); reproduces the deposited DE tables |
| Expanded Methods S2.7 | `bulk_RNAseq/xian_concordance_v6.py` | external concordance in GSE242102 (HUVEC TCF4 shRNA knockdown) |
| Expanded Methods S2.7c | `PCR/TCF4_KD_qPCR_ddCq.R` | HUVEC TCF4 knockdown efficiency (2^-ddCq; ANOVA and Dunnett) |
| Expanded Methods S2.8 | `03_downstream/P1d_MultiSeed_Vascular_PAPI.py` | consensus TCF4(+) AUCell versus on-LVAD PAPI; leave-one-out with Fisher-z CIs |
| Expanded Methods S2.8 | `03_downstream/P1e_SuppTable_S5A_PAPI_readouts.py` | Spearman correlation of the five endothelial readouts with PAPI; reads the scores cached by 03_downstream/make_Supp_S6_quiescence_panels.py; --check compares with the printed table |
| Expanded Methods S2.8 | `03_downstream/clinical_loader.py` | loads the de-identified clinical table (not distributed); PAPI per patient |
| Expanded Methods S2.9 | `PCR/PCR_analysis_TCF4.py` | Tcf4 RT-qPCR in the CD31+ and CD31- fractions of the mouse RV |

## Shared helpers

| Script | Role |
|---|---|
| `common/Nb14_utils.py` | shared helpers (file paths, h5ad reading, plotting style) imported by the analysis scripts |
| `common/figure_style.py` | plotting style imported by the analysis scripts that save plots |
| `common/regen_spec.json` | panel sizes in inches read by common/figure_style.py (panel_figsize) |
| `common/qa_figure_overlap.py` | text-overlap check run on a plot before it is saved (imported by M8b) |

## Not used in the manuscript

| Script | Role |
|---|---|
| `01_qc_integration/Nb04_EC_Subclustering.py` | automatic EC subclustering, an alternative to the notebook; not used in the manuscript |
| `01_qc_integration/Nb14_Fig1D_EC_Subtype_Annotation.ipynb` | interactive EC subtype inspection with placeholder cluster maps; not used in the manuscript |
| `03_downstream/Nb12c_MultiMetric_CellType_Screening.py` | combined plot of pi1 and PAB-versus-TAC DEG counts; not used in the manuscript |
| `03_downstream/B9b_pi1_donor_jackknife_2026-07-12.py` | leave-one-donor-out pi1; additional check, not used in the manuscript |

The CellBender logs (`cellbender_logs/`, Expanded Methods S2.1b) and the environment records (`environment/`,
Expanded Methods S2.10) are listed in `MANIFEST.tsv`.
