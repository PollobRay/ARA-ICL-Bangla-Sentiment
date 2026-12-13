#!/usr/bin/env python3
"""Bundle all revision analysis tables into Supplementary_Material_S1.xlsx."""
import os, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "outputs", "analysis")
OUT = os.path.join(R, "Supplementary_Material_S1.xlsx")
sheets = [
 ("S1_overall_metrics", "A_overall_metrics_recomputed.csv", "All 21 configurations: metrics (invalid outputs = errors), 95% bootstrap CIs, latency"),
 ("S2_orig_vs_recomputed", "A_orig_vs_recomputed.csv", "Originally reported (parsed-only) vs recomputed metrics"),
 ("S3_confusion_matrices", "A_confusion_matrices.csv", "Confusion matrices incl. invalid outputs, all 21 configurations"),
 ("S4_pairwise_McNemar", "B_pairwise_significance.csv", "All 63 within-model McNemar tests, paired bootstrap CIs, Holm-adjusted p"),
 ("S5_filtered_split_results", "C_results_on_cleaned_test.csv", "All configurations on full and near-duplicate-filtered splits (strict/primary/lenient)"),
 ("S6_filtered_split_CI", "C_clean_metrics_with_CI.csv", "Filtered split (n=1,881) metrics with 95% CIs"),
 ("S7_filtered_split_McNemar", "C_clean_pairwise_significance.csv", "Filtered split McNemar tests, Holm-adjusted"),
 ("S8_near_duplicate_pairs", "C_near_duplicate_pairs.csv", "Nearest training neighbour of every test item and near-duplicate flags"),
 ("S9_confidence_calibration", "D_confidence_vs_correctness.csv", "AUROC / point-biserial r of c(q) and alternative signals vs correctness"),
 ("S10_acc_by_conf_quintile", "D_accuracy_by_confidence_quintile.csv", "Accuracy by c(q) quintile"),
 ("S11_acc_by_assigned_k", "E_accuracy_by_assigned_k.csv", "Accuracy by ARA-ICL assigned k"),
 ("S12_latency_vs_length", "F_latency_vs_prompt_length.csv", "Prompt tokens vs latency and linear fit"),
 ("S13_polarity_overlap", "G_polarity_overlap.csv", "Polarity-term and label overlap of retrieved demonstrations"),
 ("S14_overlap_vs_correct", "G_overlap_vs_correctness.csv", "Correctness vs polarity overlap"),
 ("S15_baselines", "H_baselines.csv", "Supervised and kNN-vote baselines"),
 ("S16_tokenizer", "I_tokenizer_fertility.csv", "Tokenizer fertility for Bangla"),
 ("S17_invalid_outputs", "I_invalid_outputs.csv", "Invalid (unparseable) outputs per configuration"),
 ("S18_truncation_summary", "J_truncation_summary.csv", "Prompts exceeding the 2,048-token input limit, invalid outputs and accuracy"),
 ("S19_untruncated_results", "K_results_untruncated.csv", "All strategies on items whose prompts fit for every strategy (per model)"),
 ("S20_untruncated_McNemar", "K_untruncated_significance.csv", "McNemar (Holm) on the untruncated subset"),
 ("S21_invalid_scoring", "L_invalid_scoring_sensitivity.csv", "Macro-F1 under three ways of scoring unparseable outputs"),
 ("S22_token_budget_fallback", "M_token_budget_fallback.csv", "Full test set with token-budget fallback for over-length prompts, 95% CIs"),
 ("S23_fallback_McNemar", "M_fallback_significance.csv", "McNemar (Holm) with token-budget fallback"),
 ("S24_calibration_untruncated", "N_calibration_untruncated.csv", "AUROC of c(q) and label agreement, all vs. untruncated items"),
]
with pd.ExcelWriter(OUT) as w:
    pd.DataFrame({"Sheet": [s for s, _, _ in sheets], "Content": [d for _, _, d in sheets]}).to_excel(w, sheet_name="README", index=False)
    for s, f, _ in sheets:
        pd.read_csv(os.path.join(R, f)).round(6).to_excel(w, sheet_name=s, index=False)
print("written", OUT)
