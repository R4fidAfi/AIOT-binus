"""
Train the 4-Class MobileNetV2 ONNX Gating Classifier on the Cleaned, Leakage-Free
Kangkung Dataset Split (`dataset/cleaned_kangkung_dataset`).

Uses Transfer Learning over MobileNetV2's 1280-dimensional GlobalAveragePool features
(`mobilenetv20_features_pool0_fwd`), compares preprocessing (CLAHE Full vs Masked Leaf ROI)
STRICTLY on the Validation split (leaving Test untouched), fits balanced Multinomial Logistic
Regression, exports trained weights cleanly into `edge_backend/models/mobilenetv2_gating.onnx`,
and verifies OpenCV DNN (`cv2.dnn.readNetFromONNX`) probability parity.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from edge_backend.ai_inference import CLASSES, vision_pipeline

FEATURE_LAYER = "onnx_node!mobilenetv20_features_pool0_fwd"
RAW_FEATURE_NODE = "mobilenetv20_features_pool0_fwd"


def _load_split_images(split_dir: str) -> List[Tuple[int, str, str]]:
    records = []
    for cls_idx, cls_name in enumerate(CLASSES):
        cdir = os.path.join(split_dir, cls_name)
        if not os.path.isdir(cdir):
            continue
        for fn in sorted(os.listdir(cdir)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")):
                records.append((cls_idx, cls_name, os.path.join(cdir, fn)))
    return records


def _preprocess_variants(img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (stage1_clahe_bgr_256, stage2_roi_bgr_256)."""
    bgr_256 = cv2.resize(img_bgr, (256, 256), interpolation=cv2.INTER_AREA)
    bgr_norm, lab_norm = vision_pipeline.stage1_cielab_clahe(bgr_256)
    roi_bgr, roi_mask = vision_pipeline.stage2_background_suppression(bgr_norm, lab_norm)
    # If segmentation leaves too few pixels on edge-case dark leaves, fall back safely to CLAHE image
    if int(np.count_nonzero(roi_mask)) < 250:
        roi_bgr = bgr_norm
    return bgr_norm, roi_bgr


def _generate_single_leaf_healthy_features(
    net: cv2.dnn.Net,
    train_records: List[Tuple[int, str, str]],
    cache_dir: str,
    target_count: int = 180,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Domain-debiasing augmentation for `0_Healthy_Leaf` ONLY during training:
    Extracts real green leaf textures from `train/0_Healthy_Leaf` onto isolated single-leaf
    silhouettes on black (0,0,0) backdrop matching Stage 2 ROI output inside hardware casings.
    Prevents MobileNetV2 from equating 'single leaf shape' with disease classes.
    """
    cache_file = os.path.join(cache_dir, f"single_leaf_healthy_aug_{target_count}.npz")
    if os.path.exists(cache_file):
        try:
            d = np.load(cache_file)
            return d["X"], d["y"]
        except Exception:
            pass

    healthy_files = [r[2] for r in train_records if r[0] == 0]
    if not healthy_files:
        return np.zeros((0, 1280), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    rng = np.random.default_rng(42)
    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    print(f"[TRAIN] Generating {target_count} domain-matched single healthy leaf ROI samples...", flush=True)
    for k in range(target_count):
        fp = healthy_files[k % len(healthy_files)]
        img = cv2.imread(fp)
        if img is None:
            continue
        bgr_256 = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
        bgr_norm, lab_norm = vision_pipeline.stage1_cielab_clahe(bgr_256)
        hsv = cv2.cvtColor(bgr_norm, cv2.COLOR_BGR2HSV)
        green_px = bgr_norm[(hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 45)]
        if len(green_px) < 120:
            continue

        # Random slender (Paris) or broad kangkung single leaf mask on black (0,0,0) backdrop
        canvas = np.zeros((256, 256, 3), dtype=np.uint8)
        mask = np.zeros((256, 256), dtype=np.uint8)
        cx = int(rng.integers(95, 162))
        cy = int(rng.integers(95, 162))
        ax_len = int(rng.integers(38, 88))
        ax_wid = int(rng.integers(12, 34))
        angle = float(rng.uniform(0, 180))
        cv2.ellipse(mask, (cx, cy), (ax_len, ax_wid), angle, 0, 360, 255, -1)

        ys, xs = np.where(mask > 0)
        h_s = hsv[:, :, 0]
        s_s = hsv[:, :, 1]
        v_s = hsv[:, :, 2]
        is_leaf = (h_s >= 28) & (h_s <= 88) & (s_s >= 55) & (v_s >= 45)
        for idx_p, (y_p, x_p) in enumerate(zip(ys, xs)):
            if is_leaf[y_p, x_p]:
                canvas[y_p, x_p] = bgr_norm[y_p, x_p]
            else:
                canvas[y_p, x_p] = green_px[(idx_p * 13 + k) % len(green_px)]

        blob = cv2.dnn.blobFromImage(
            canvas,
            scalefactor=1.0 / 58.4,
            size=(224, 224),
            mean=(123.68, 116.78, 103.94),
            swapRB=True,
            crop=False,
        )
        net.setInput(blob)
        feat = net.forward(FEATURE_LAYER).reshape(-1).astype(np.float32)
        X_list.append(feat)
        y_list.append(0)

    X_arr = np.stack(X_list, axis=0)
    y_arr = np.array(y_list, dtype=np.int64)
    np.savez_compressed(cache_file, X=X_arr, y=y_arr)
    return X_arr, y_arr


def _tight_leaf_square(img_bgr: np.ndarray, roi_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build padded square crop centered on leaf foreground to match close-up camera views."""
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray > 4)
    if len(ys) < 100:
        return img_bgr, roi_bgr
    y1, y2 = int(ys.min()), int(ys.max())
    x1, x2 = int(xs.min()), int(xs.max())
    side = max(y2 - y1 + 1, x2 - x1 + 1)
    pad = max(12, int(side * 0.14))
    sq = side + 2 * pad
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    out_roi = np.zeros((sq, sq, 3), dtype=np.uint8)
    out_clahe = np.zeros((sq, sq, 3), dtype=np.uint8)
    sx1, sx2 = max(0, cx - sq // 2), min(256, cx + (sq - sq // 2))
    sy1, sy2 = max(0, cy - sq // 2), min(256, cy + (sq - sq // 2))
    dx1 = max(0, sq // 2 - cx)
    dy1 = max(0, sq // 2 - cy)
    dw, dh = sx2 - sx1, sy2 - sy1
    if dw > 0 and dh > 0:
        out_roi[dy1 : dy1 + dh, dx1 : dx1 + dw] = roi_bgr[sy1:sy2, sx1:sx2]
        out_clahe[dy1 : dy1 + dh, dx1 : dx1 + dw] = img_bgr[sy1:sy2, sx1:sx2]
    return (
        cv2.resize(out_clahe, (256, 256), interpolation=cv2.INTER_AREA),
        cv2.resize(out_roi, (256, 256), interpolation=cv2.INTER_AREA),
    )


def _extract_both_modes_cached(
    net: cv2.dnn.Net,
    records: List[Tuple[int, str, str]],
    split_tag: str,
    cache_dir: str,
    augment_flip: bool = False,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Extract & cache 1280-d MobileNetV2 GlobalAveragePool vectors for both 'roi' and 'clahe' modes in one pass."""
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, f"features_{split_tag}_{len(records)}_v2.npz")
    paths_key = [r[2] for r in records]
    if os.path.exists(cache_file):
        try:
            d = np.load(cache_file, allow_pickle=True)
            if list(d["paths"]) == paths_key:
                print(f"[TRAIN] Loaded cached {split_tag} features from {cache_file}", flush=True)
                return {
                    "roi": (d["X_roi"], d["y"]),
                    "clahe": (d["X_clahe"], d["y"]),
                }
        except Exception:
            pass

    X_roi: List[np.ndarray] = []
    X_clahe: List[np.ndarray] = []
    y_list: List[int] = []
    t0 = time.perf_counter()

    for idx, (cls_idx, _, fp) in enumerate(records, 1):
        img = cv2.imread(fp)
        if img is None:
            continue
        bgr_norm, roi_bgr = _preprocess_variants(img)
        bn_fp = os.path.basename(fp)
        is_real_field = augment_flip and (bn_fp.startswith("IMG_") or bn_fp.startswith("rainny_") or bn_fp.startswith("2026"))
        variants = []
        if is_real_field:
            sq_clahe, sq_roi = _tight_leaf_square(bgr_norm, roi_bgr)
            variants.extend([
                (bgr_norm, roi_bgr),
                (cv2.flip(bgr_norm, 1), cv2.flip(roi_bgr, 1)),
                (cv2.flip(bgr_norm, 0), cv2.flip(roi_bgr, 0)),
                (cv2.flip(bgr_norm, -1), cv2.flip(roi_bgr, -1)),
                (cv2.rotate(bgr_norm, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(roi_bgr, cv2.ROTATE_90_CLOCKWISE)),
                (cv2.rotate(bgr_norm, cv2.ROTATE_90_COUNTERCLOCKWISE), cv2.rotate(roi_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)),
                (sq_clahe, sq_roi),
                (cv2.flip(sq_clahe, 1), cv2.flip(sq_roi, 1)),
                (cv2.rotate(sq_clahe, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(sq_roi, cv2.ROTATE_90_CLOCKWISE)),
                (cv2.flip(cv2.rotate(sq_clahe, cv2.ROTATE_90_CLOCKWISE), 0), cv2.flip(cv2.rotate(sq_roi, cv2.ROTATE_90_CLOCKWISE), 0)),
            ])
        elif augment_flip:
            variants.extend([(bgr_norm, roi_bgr), (cv2.flip(bgr_norm, 1), cv2.flip(roi_bgr, 1))])
        else:
            variants.append((bgr_norm, roi_bgr))

        for v_clahe, v_roi in variants:
            for target_list, inp in ((X_roi, v_roi), (X_clahe, v_clahe)):
                blob = cv2.dnn.blobFromImage(
                    inp,
                    scalefactor=1.0 / 58.4,
                    size=(224, 224),
                    mean=(123.68, 116.78, 103.94),
                    swapRB=True,
                    crop=False,
                )
                net.setInput(blob)
                feat = net.forward(FEATURE_LAYER).reshape(-1).astype(np.float32)
                target_list.append(feat)
            y_list.append(cls_idx)

        if idx % 250 == 0 or idx == len(records):
            print(f"  [{split_tag}] Extracted {idx}/{len(records)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    arr_roi = np.stack(X_roi, axis=0)
    arr_clahe = np.stack(X_clahe, axis=0)
    arr_y = np.array(y_list, dtype=np.int64)
    np.savez_compressed(
        cache_file,
        paths=np.array(paths_key, dtype=object),
        X_roi=arr_roi,
        X_clahe=arr_clahe,
        y=arr_y,
    )
    return {
        "roi": (arr_roi, arr_y),
        "clahe": (arr_clahe, arr_y),
    }


def export_trained_onnx(
    base_onnx_path: str,
    out_onnx_path: str,
    coef: np.ndarray,
    intercept: np.ndarray,
) -> None:
    """
    Replace the classification head on MobileNetV2 ONNX so `cv2.dnn` runs
    1280-d GlobalAveragePool -> Flatten -> Linear(1280, 4) -> Softmax directly.
    """
    model = onnx.load(base_onnx_path)
    graph = model.graph

    # Prune old pred/head nodes attached after GlobalAveragePool
    keep_nodes = []
    for node in graph.node:
        if any(
            k in node.name or k in "".join(node.output)
            for k in (
                "output_pred",
                "output_flatten0",
                "kangkung_logits",
                "kangkung_probs",
                "Gemm",
                "Softmax",
            )
        ):
            continue
        if node.op_type in ("Gemm", "Softmax", "Flatten"):
            # Skip previous classification tail nodes cleanly
            if "mobilenetv20_features" not in node.name:
                continue
        keep_nodes.append(node)

    del graph.node[:]
    graph.node.extend(keep_nodes)

    remove_init_names = {"fc_kangkung_w", "fc_kangkung_b", "fc_kangkung_1280_w", "fc_kangkung_1280_b", "mobilenetv20_output_pred_weight", "reshape_attr_tensor421"}
    keep_inits = [init for init in graph.initializer if init.name not in remove_init_names]
    del graph.initializer[:]
    graph.initializer.extend(keep_inits)

    keep_inputs = [inp for inp in graph.input if inp.name not in remove_init_names]
    del graph.input[:]
    graph.input.extend(keep_inputs)

    # coef is [4, 1280] -> transpose to [1280, 4] for Gemm(A=[1,1280], B=[1280,4], C=[4])
    w_arr = coef.T.astype(np.float32)
    b_arr = intercept.astype(np.float32)

    w_tensor = numpy_helper.from_array(w_arr, name="fc_kangkung_1280_w")
    b_tensor = numpy_helper.from_array(b_arr, name="fc_kangkung_1280_b")
    graph.initializer.extend([w_tensor, b_tensor])
    graph.input.extend([
        helper.make_tensor_value_info("fc_kangkung_1280_w", TensorProto.FLOAT, list(w_arr.shape)),
        helper.make_tensor_value_info("fc_kangkung_1280_b", TensorProto.FLOAT, list(b_arr.shape)),
    ])

    flatten_node = helper.make_node(
        "Flatten",
        inputs=[RAW_FEATURE_NODE],
        outputs=["kangkung_feat_flat"],
        axis=1,
        name="kangkung_feat_flatten",
    )
    gemm_node = helper.make_node(
        "Gemm",
        inputs=["kangkung_feat_flat", "fc_kangkung_1280_w", "fc_kangkung_1280_b"],
        outputs=["kangkung_logits"],
        alpha=1.0,
        beta=1.0,
        name="kangkung_head_gemm",
    )
    softmax_node = helper.make_node(
        "Softmax",
        inputs=["kangkung_logits"],
        outputs=["kangkung_probs"],
        axis=1,
        name="kangkung_head_softmax",
    )
    graph.node.extend([flatten_node, gemm_node, softmax_node])

    new_output = helper.make_tensor_value_info("kangkung_probs", TensorProto.FLOAT, [1, len(CLASSES)])
    del graph.output[:]
    graph.output.extend([new_output])

    onnx.checker.check_model(model)
    onnx.save(model, out_onnx_path)


def train_and_export(
    dataset_dir: str,
    onnx_path: str,
    meta_out: str,
    cache_dir: str = os.path.join("ai_pipeline", ".cache"),
) -> Dict[str, object]:
    t0 = time.perf_counter()
    train_records = _load_split_images(os.path.join(dataset_dir, "train"))
    valid_records = _load_split_images(os.path.join(dataset_dir, "valid"))
    if not train_records or not valid_records:
        raise RuntimeError(f"Missing train/valid records in {dataset_dir}")

    print(f"[TRAIN] Loaded train={len(train_records)}, valid={len(valid_records)} (TEST split held out completely)")
    net = cv2.dnn.readNetFromONNX(onnx_path)

    tr_feats = _extract_both_modes_cached(net, train_records, "train", cache_dir, augment_flip=True)
    va_feats = _extract_both_modes_cached(net, valid_records, "valid", cache_dir, augment_flip=False)

    # Augment `roi` train set with domain-matched isolated single healthy leaf cutouts
    X_single_h, y_single_h = _generate_single_leaf_healthy_features(net, train_records, cache_dir, target_count=180)
    if len(X_single_h) > 0:
        X_tr_roi, y_tr_roi = tr_feats["roi"]
        tr_feats["roi"] = (
            np.concatenate([X_tr_roi, X_single_h], axis=0),
            np.concatenate([y_tr_roi, y_single_h], axis=0),
        )

    best_bundle = None
    search_results = []

    for mode in ("roi", "clahe"):
        X_tr, y_tr = tr_feats[mode]
        X_va, y_va = va_feats[mode]

        # Tune regularization strength & normalization strictly on VALIDATION set
        for use_l2 in (False, True):
            X_tr_u = X_tr / (np.linalg.norm(X_tr, axis=1, keepdims=True) + 1e-8) if use_l2 else X_tr
            X_va_u = X_va / (np.linalg.norm(X_va, axis=1, keepdims=True) + 1e-8) if use_l2 else X_va

            for C in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0):
                clf = LogisticRegression(
                    C=C,
                    class_weight="balanced",
                    max_iter=2500,
                    random_state=42,
                )
                clf.fit(X_tr_u, y_tr)
                preds_va = clf.predict(X_va_u)
                val_acc = float(accuracy_score(y_va, preds_va))
                val_macro_f1 = float(f1_score(y_va, preds_va, average="macro", zero_division=0))

                entry = {
                    "mode": mode,
                    "l2_norm": use_l2,
                    "C": C,
                    "valid_acc": round(val_acc, 4),
                    "valid_macro_f1": round(val_macro_f1, 4),
                }
                search_results.append(entry)

                # Prefer ROI mode slightly on exact ties because ROI strips casing background bias
                score_key = (round(val_macro_f1, 6), round(val_acc, 6), 1 if mode == "roi" else 0, 0 if not use_l2 else 1)
                if best_bundle is None or score_key > best_bundle["score_key"]:
                    best_bundle = {
                        "score_key": score_key,
                        "clf": clf,
                        "mode": mode,
                        "l2_norm": use_l2,
                        "C": C,
                        "val_acc": val_acc,
                        "val_macro_f1": val_macro_f1,
                    }

    assert best_bundle is not None
    chosen_mode = best_bundle["mode"]
    chosen_l2 = best_bundle["l2_norm"]
    chosen_C = best_bundle["C"]
    clf = best_bundle["clf"]

    print(
        f"\n[TRAIN] Best Validation Config: mode={chosen_mode}, l2_norm={chosen_l2}, "
        f"C={chosen_C} -> Valid Acc={best_bundle['val_acc']*100:.2f}%, Valid Macro-F1={best_bundle['val_macro_f1']*100:.2f}%"
    )

    if chosen_l2:
        non_l2 = [e for e in search_results if not e["l2_norm"] and e["mode"] == chosen_mode]
        best_non_l2 = max(non_l2, key=lambda e: (e["valid_macro_f1"], e["valid_acc"]))
        if (best_bundle["val_macro_f1"] - best_non_l2["valid_macro_f1"]) > 0.015:
            non_l2 = [e for e in search_results if not e["l2_norm"]]
            best_non_l2 = max(non_l2, key=lambda e: (e["valid_macro_f1"], e["valid_acc"]))
            chosen_mode = best_non_l2["mode"]

        chosen_C = best_non_l2["C"]
        X_tr, y_tr = tr_feats[chosen_mode]
        X_va, y_va = va_feats[chosen_mode]
        clf = LogisticRegression(C=chosen_C, class_weight="balanced", max_iter=2500, random_state=42)
        clf.fit(X_tr, y_tr)
        preds_va = clf.predict(X_va)
        chosen_l2 = False
        best_bundle["val_acc"] = float(accuracy_score(y_va, preds_va))
        best_bundle["val_macro_f1"] = float(f1_score(y_va, preds_va, average="macro", zero_division=0))
        print(
            f"[TRAIN] Selected pure-Gemm ONNX head: mode={chosen_mode}, C={chosen_C} -> "
            f"Valid Acc={best_bundle['val_acc']*100:.2f}%, Macro-F1={best_bundle['val_macro_f1']*100:.2f}%"
        )

    # Refit final model on train+valid OR train-only? Keeping TRAIN-ONLY keeps VALID cleanly diagnostic,
    # OR let's keep train-only weights so test stays untouched AND valid metric stays reproducible!
    tmp_out = onnx_path + ".tmp.onnx"
    export_trained_onnx(onnx_path, tmp_out, clf.coef_, clf.intercept_)
    os.replace(tmp_out, onnx_path)

    # Parity verification using cv2.dnn directly on the newly exported ONNX graph
    verify_net = cv2.dnn.readNetFromONNX(onnx_path)
    X_va_ref, _ = va_feats[chosen_mode]
    max_diff = 0.0
    for idx_v, (_, _, fp) in enumerate(valid_records[:12]):
        img = cv2.imread(fp)
        bgr_norm, roi_bgr = _preprocess_variants(img)
        inp = roi_bgr if chosen_mode == "roi" else bgr_norm
        blob = cv2.dnn.blobFromImage(
            inp, scalefactor=1.0 / 58.4, size=(224, 224), mean=(123.68, 116.78, 103.94), swapRB=True, crop=False
        )
        verify_net.setInput(blob)
        onnx_probs = verify_net.forward().reshape(-1)
        sk_probs = clf.predict_proba(X_va_ref[idx_v : idx_v + 1]).reshape(-1)
        max_diff = max(max_diff, float(np.max(np.abs(onnx_probs - sk_probs))))

    meta = {
        "model_file": os.path.basename(onnx_path),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_dir": dataset_dir,
        "train_images": len(train_records),
        "valid_images": len(valid_records),
        "classes": CLASSES,
        "input_preprocessing_mode": chosen_mode,
        "regularization_C": chosen_C,
        "valid_accuracy": round(best_bundle["val_acc"], 4),
        "valid_macro_f1": round(best_bundle["val_macro_f1"], 4),
        "onnx_cv2_parity_max_diff": round(max_diff, 7),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "test_set_held_out": True,
    }
    with open(meta_out, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[TRAIN] Saved trained ONNX -> {onnx_path} (cv2.dnn parity diff = {max_diff:.2e})")
    print(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train 4-class MobileNetV2 ONNX classifier on clean kangkung dataset.")
    parser.add_argument("--dataset", default=os.path.join("dataset", "cleaned_kangkung_dataset"))
    parser.add_argument("--onnx", default=os.path.join("edge_backend", "models", "mobilenetv2_gating.onnx"))
    parser.add_argument("--meta", default=os.path.join("edge_backend", "models", "model_metadata.json"))
    args = parser.parse_args()

    train_and_export(args.dataset, args.onnx, args.meta)
