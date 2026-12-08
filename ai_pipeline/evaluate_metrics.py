"""
Standalone Evaluation & Confusion Matrix Calculator for Ipomoea Edge-AIoT.

Evaluates the exact production pipeline (`edge_backend.ai_inference.vision_pipeline`)
on ANY held-out test set (cleaned test split, Matte-Black casing photos, or White Tissue
casing photos) without touching training data.

Usage examples:
  1. Evaluate cleaned unseen test split:
       python ai_pipeline/evaluate_metrics.py --test-dir dataset/cleaned_kangkung_dataset/test

  2. Compare Black Base vs White Base casing field captures once ready:
       python ai_pipeline/evaluate_metrics.py --compare dataset/field_test_black dataset/field_test_white --names "Alas_Hitam" "Alas_Putih"
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from edge_backend.ai_inference import CLASSES, vision_pipeline


def _collect_test_samples(test_dir: str) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    for idx, cls_name in enumerate(CLASSES):
        cdir = os.path.join(test_dir, cls_name)
        if not os.path.isdir(cdir):
            continue
        for fn in sorted(os.listdir(cdir)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")):
                samples.append(
                    {
                        "y_true": idx,
                        "true_name": cls_name,
                        "filename": fn,
                        "path": os.path.join(cdir, fn),
                    }
                )
    return samples


def evaluate_directory(test_dir: str, tag: str, out_dir: str) -> Dict[str, Any]:
    """Run production 5-stage CV + ONNX pipeline on all images inside `test_dir` and generate reports."""
    samples = _collect_test_samples(test_dir)
    if not samples:
        raise RuntimeError(
            f"Tidak ada gambar uji ditemukan di '{test_dir}'. "
            f"Pastikan terdapat subfolder kelas: {', '.join(CLASSES)}"
        )

    y_true: List[int] = []
    y_pred: List[int] = []
    y_true_bin: List[int] = []  # 0 = Healthy, 1 = Diseased
    y_pred_bin: List[int] = []
    latencies_ms: List[float] = []
    healthy_severities: List[float] = []
    diseased_severities: List[float] = []
    per_sample_rows: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    print(f"\n[EVAL:{tag}] Evaluating {len(samples)} held-out images from: {test_dir}", flush=True)

    for s in samples:
        seg = vision_pipeline.process_single_surface(
            s["path"], side="top", save_visuals=False
        )
        pred_idx = int(seg["pred_class_idx"])
        pred_bin = 0 if seg["gating_class"] == "Healthy" else 1
        true_bin = 0 if s["y_true"] == 0 else 1

        y_true.append(s["y_true"])
        y_pred.append(pred_idx)
        y_true_bin.append(true_bin)
        y_pred_bin.append(pred_bin)

        lat_ms = float(seg["timing_ms"]["total_surface_ms"])
        latencies_ms.append(lat_ms)

        sev = float(seg["severity_pct"])
        if true_bin == 0:
            healthy_severities.append(sev)
        else:
            diseased_severities.append(sev)

        row = {
            "filename": s["filename"],
            "true_class": s["true_name"],
            "pred_class": CLASSES[pred_idx],
            "true_binary": "Healthy" if true_bin == 0 else "Diseased",
            "pred_binary": seg["gating_class"],
            "gating_conf_pct": seg["gating_conf"],
            "severity_pct": sev,
            "total_leaf_px": seg["total_leaf_px"],
            "lesion_px": seg["lesion_px"],
            "removed_speckles": seg["removed_speckles"],
            "removed_shadows": seg["removed_shadows"],
            "latency_ms": lat_ms,
            "correct_4cls": pred_idx == s["y_true"],
            "correct_binary": pred_bin == true_bin,
        }
        per_sample_rows.append(row)
        if pred_idx != s["y_true"] or pred_bin != true_bin:
            errors.append(row)

    # 4-Class metrics
    present_labels = sorted(set(y_true) | set(y_pred))
    cm_4 = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    acc_4 = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=present_labels, average="weighted", zero_division=0))
    cls_rep = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )

    # Binary Healthy vs Diseased metrics
    cm_bin = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm_bin.ravel()]
    bin_acc = (tn + tp) / max(1, (tn + fp + fn + tp))
    healthy_fpr = fp / max(1, (tn + fp))
    healthy_specificity = tn / max(1, (tn + fp))
    disease_recall = tp / max(1, (tp + fn))
    disease_precision = tp / max(1, (tp + fp))
    bin_f1 = (2 * disease_precision * disease_recall) / max(1e-9, (disease_precision + disease_recall))

    report = {
        "tag": tag,
        "test_dir": os.path.abspath(test_dir),
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "num_samples": len(samples),
        "multi_class_metrics": {
            "accuracy": round(acc_4, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "confusion_matrix_4x4": cm_4.tolist(),
            "class_labels": CLASSES,
            "per_class": {
                cl: {
                    "precision": round(float(cls_rep[cl]["precision"]), 4),
                    "recall": round(float(cls_rep[cl]["recall"]), 4),
                    "f1_score": round(float(cls_rep[cl]["f1-score"]), 4),
                    "support": int(cls_rep[cl]["support"]),
                }
                for cl in CLASSES
            },
        },
        "binary_screening_metrics": {
            "confusion_matrix_2x2_Healthy_vs_Diseased": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
            "binary_accuracy": round(bin_acc, 4),
            "healthy_specificity": round(healthy_specificity, 4),
            "healthy_false_positive_rate": round(healthy_fpr, 4),
            "disease_sensitivity_recall": round(disease_recall, 4),
            "disease_precision": round(disease_precision, 4),
            "disease_f1": round(bin_f1, 4),
        },
        "operational_diagnostics": {
            "mean_latency_ms": round(float(np.mean(latencies_ms)), 2),
            "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
            "mean_severity_on_healthy_pct": round(float(np.mean(healthy_severities)), 2) if healthy_severities else None,
            "mean_severity_on_diseased_pct": round(float(np.mean(diseased_severities)), 2) if diseased_severities else None,
        },
        "error_cases": errors,
    }

    os.makedirs(out_dir, exist_ok=True)
    safe_tag = "".join(c if c.isalnum() or c in "-_" else "_" for c in tag)
    json_path = os.path.join(out_dir, f"metrics_{safe_tag}.json")
    csv_path = os.path.join(out_dir, f"predictions_{safe_tag}.csv")
    md_path = os.path.join(out_dir, f"metrics_{safe_tag}.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_sample_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_sample_rows)

    md_text = _format_markdown_report(report)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    print(md_text)
    print(f"[SAVED] JSON: {json_path}")
    print(f"[SAVED] CSV : {csv_path}")
    print(f"[SAVED] MD  : {md_path}\n")
    return report


def _format_markdown_report(r: Dict[str, Any]) -> str:
    mc = r["multi_class_metrics"]
    bs = r["binary_screening_metrics"]
    op = r["operational_diagnostics"]
    cm4 = mc["confusion_matrix_4x4"]
    b2 = bs["confusion_matrix_2x2_Healthy_vs_Diseased"]

    lines = [
        f"## Laporan Metrik Evaluasi Model (Data Uji Terpisah: {r['tag']})",
        f"- **Folder Uji:** `{r['test_dir']}`",
        f"- **Waktu Evaluasi:** `{r['evaluated_at']}` | **Total Sampel:** `{r['num_samples']}` citra",
        "",
        "### 1. Metrik Klasifikasi 4 Kelas",
        f"- **Overall Accuracy:** **{mc['accuracy']*100:.2f}%**",
        f"- **Macro-F1 Score:** **{mc['macro_f1']*100:.2f}%** | **Weighted-F1 Score:** **{mc['weighted_f1']*100:.2f}%**",
        "",
        "| Kelas Target | Precision | Recall | F1-Score | Support |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for cl in CLASSES:
        m = mc["per_class"][cl]
        lines.append(
            f"| `{cl}` | {m['precision']*100:.2f}% | {m['recall']*100:.2f}% | {m['f1_score']*100:.2f}% | {m['support']} |"
        )

    lines += [
        "",
        "### 2. Confusion Matrix 4x4 (Baris = Aktual, Kolom = Prediksi)",
        "| Aktual \\ Prediksi | 0_Healthy | 1_Chlorosis | 2_White_Blister | 3_Brown_Rust |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for idx, cl in enumerate(CLASSES):
        row = cm4[idx]
        lines.append(f"| `{cl}` | {row[0]} | {row[1]} | {row[2]} | {row[3]} |")

    lines += [
        "",
        "### 3. Metrik Deteksi Biner (Sehat vs Terindikasi Penyakit)",
        f"- **Confusion Matrix 2x2:** `TN={b2['TN']}`, `FP={b2['FP']}` (daun sehat dikira sakit), `FN={b2['FN']}`, `TP={b2['TP']}`",
        f"- **Binary Accuracy:** **{bs['binary_accuracy']*100:.2f}%** | **Disease Recall (Sensitivity):** **{bs['disease_sensitivity_recall']*100:.2f}%**",
        f"- **Healthy Specificity:** **{bs['healthy_specificity']*100:.2f}%** | **Healthy False Positive Rate (FPR):** **{bs['healthy_false_positive_rate']*100:.2f}%**",
        "",
        "### 4. Diagnostik Operasional Pipeline",
        f"- **Latensi Rata-rata:** `{op['mean_latency_ms']} ms/citra` (P95: `{op['p95_latency_ms']} ms`)",
        f"- **Rata-rata Severity pada Daun Sehat:** `{op['mean_severity_on_healthy_pct']}%`",
        f"- **Rata-rata Severity pada Daun Sakit:** `{op['mean_severity_on_diseased_pct']}%`",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained MobileNetV2 + 5-Stage CV pipeline on held-out test sets.")
    parser.add_argument("--test-dir", default=os.path.join("dataset", "cleaned_kangkung_dataset", "test"))
    parser.add_argument("--tag", default="cleaned_test_split")
    parser.add_argument("--compare", nargs="+", help="Multiple test directories to evaluate & compare (e.g. Black vs White)")
    parser.add_argument("--names", nargs="+", help="Labels for each directory passed to --compare")
    parser.add_argument("--out-dir", default="reports")
    args = parser.parse_args()

    if args.compare:
        names = args.names or [os.path.basename(os.path.normpath(d)) for d in args.compare]
        if len(names) != len(args.compare):
            raise ValueError("--names count must match --compare directories count")
        results = [evaluate_directory(d, n, args.out_dir) for d, n in zip(args.compare, names)]
        print("\n=== SIDE-BY-SIDE COMPARISON ===")
        print(f"{'Dataset / Alas':<24} | {'Samples':>7} | {'Acc (4-Cls)':>11} | {'Macro-F1':>9} | {'Healthy FPR':>11} | {'Latency':>9}")
        print("-" * 82)
        for r in results:
            mc = r["multi_class_metrics"]
            bs = r["binary_screening_metrics"]
            op = r["operational_diagnostics"]
            print(
                f"{r['tag']:<24} | {r['num_samples']:>7} | {mc['accuracy']*100:>10.2f}% | "
                f"{mc['macro_f1']*100:>8.2f}% | {bs['healthy_false_positive_rate']*100:>10.2f}% | {op['mean_latency_ms']:>6.1f} ms"
            )
    else:
        evaluate_directory(args.test_dir, args.tag, args.out_dir)


if __name__ == "__main__":
    main()
