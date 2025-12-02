#!/usr/bin/env python3
# train_on_seeds_and_score_ambiguous_v2.py
# Train a logistic regression model on human/scripted seeds and score ambiguous sessions.
# Requires minimal features: duration_reported, gap_mean, uniq_ratio.
# Outputs trained model, standardization parameters, and scored ambiguous sessions.
# Usage example:
# python3 ~/python-envs/sec499/train_on_seeds_and_score_ambiguous_v2.py \
#   --human_seeds ~/sec499/analysis_out/human_seeds.csv \
#   --scripted_seeds ~/sec499/analysis_out/scripted_seeds.csv \
#   --ambiguous ~/sec499/analysis_out/ambiguous_sessions.csv \
#   --time_col start \
#   --target_precision 0.9 \       #set the ephemeral target precision value
#   --out_scored ~/sec499/analysis_out/ambiguous_scored.csv \
#   --out_model ~/sec499/analysis_out/seed_logreg_model.pkl \
#   --out_standardizer ~/sec499/analysis_out/seed_standardizer.json \
#   --report_txt ~/sec499/analysis_out/seed_training_report.txt

import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve, confusion_matrix, classification_report
import joblib

MINIMAL_CORE = ["duration_reported","gap_mean","uniq_ratio"]

def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ["duration_reported","gap_mean","uniq_cmds","cmd_count"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "uniq_ratio" not in df.columns and {"uniq_cmds","cmd_count"}.issubset(df.columns):
        df["uniq_ratio"] = (df["uniq_cmds"] / df["cmd_count"].replace(0, np.nan)).clip(0,1)
    for c in MINIMAL_CORE:
        if c in df.columns:
            col = df[c].to_numpy(dtype=np.float64, copy=False)
            col[np.isinf(col)] = np.nan
            df[c] = col
    return df

def pick_threshold_by_precision(y_true, scores, target_precision: float):
    P, R, T = precision_recall_curve(y_true, scores)
    for p, r, t in zip(P, R, list(T) + [1.0]):
        if p >= target_precision:
            return float(t), float(p), float(r)
    i = int(np.argmax(P))
    t = float(T[i]) if i < len(T) else 0.5
    return t, float(P[i]), float(R[i])

def sanitize_with_train_medians(Xtr, *others):
    arrs = [Xtr] + list(others)
    for M in arrs:
        if M is not None:
            M[np.isinf(M)] = np.nan
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    def fill(M):
        if M is None: return None
        where = np.isnan(M)
        if where.any():
            cols = np.where(where)[1]
            M[where] = med[cols]
        return M
    out = [fill(M) for M in arrs]
    assert np.isfinite(out[0]).all(), "NaNs remain in Xtr after imputation"
    if len(out) > 1 and out[1] is not None:
        assert np.isfinite(out[1]).all(), "NaNs remain in Xva after imputation"
    return (*out, med)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--human_seeds", required=True)
    ap.add_argument("--scripted_seeds", required=True)
    ap.add_argument("--ambiguous", required=True)
    ap.add_argument("--time_col", default="start")
    ap.add_argument("--max_iter", type=int, default=2000)
    ap.add_argument("--target_precision", type=float, default=0.99)
    ap.add_argument("--train_frac", type=float, default=0.8)
    ap.add_argument("--out_scored", default="ambiguous_scored.csv")
    ap.add_argument("--out_model", default="seed_logreg_model.pkl")
    ap.add_argument("--out_standardizer", default="seed_standardizer.json")
    ap.add_argument("--report_txt", default="seed_training_report.txt")
    args = ap.parse_args()

    H = prepare(pd.read_csv(args.human_seeds)); H["y"]=0
    S = prepare(pd.read_csv(args.scripted_seeds)); S["y"]=1
    df = pd.concat([H, S], ignore_index=True)

    missing = [c for c in MINIMAL_CORE if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing required features in seeds: {missing}")

    if args.time_col in df.columns:
        t = pd.to_datetime(df[args.time_col], errors="coerce")
    elif "end" in df.columns:
        t = pd.to_datetime(df["end"], errors="coerce")
    else:
        t = pd.Series(np.arange(len(df)))
    order = np.argsort(t.values.astype("datetime64[ns]") if str(t.dtype).startswith("datetime64") else t.values)
    df = df.iloc[order].reset_index(drop=True)

    used_frac = None
    for frac in (args.train_frac, 0.85, 0.90, 0.95, 0.975, 0.99):
        cut = max(2, min(len(df)-1, int(len(df)*frac)))
        tr, va = df.iloc[:cut], df.iloc[cut:]
        if tr["y"].nunique() >= 2 and len(va) >= 1:
            used_frac = frac
            break
    if used_frac is None:
        raise SystemExit("Seeds split still has one class only; need both human and scripted seeds.")

    Xtr = tr[MINIMAL_CORE].to_numpy(dtype=np.float32); ytr = tr["y"].to_numpy(dtype=np.int32)
    Xva = va[MINIMAL_CORE].to_numpy(dtype=np.float32); yva = va["y"].to_numpy(dtype=np.int32)

    A = prepare(pd.read_csv(args.ambiguous))
    for c in MINIMAL_CORE:
        if c not in A.columns:
            raise SystemExit(f"Ambiguous set missing required feature: {c}")
    XA = A[MINIMAL_CORE].to_numpy(dtype=np.float32)

    Xtr, Xva, XA, train_meds = sanitize_with_train_medians(Xtr, Xva, XA)

    sc = StandardScaler().fit(Xtr)
    Xtr_s = sc.transform(Xtr); Xva_s = sc.transform(Xva)

    clf = LogisticRegression(max_iter=args.max_iter, solver="saga", class_weight="balanced")
    clf.fit(Xtr_s, ytr)

    pva = clf.predict_proba(Xva_s)[:,1]
    tstar, Pstar, Rstar = pick_threshold_by_precision(yva, pva, args.target_precision)
    yhat = (pva >= tstar).astype(int)
    tn, fp, fn, tp = confusion_matrix(yva, yhat).ravel()

    joblib.dump(clf, args.out_model)
    Path(args.out_standardizer).write_text(json.dumps({
        "impute_medians": [float(x) for x in train_meds],
        "means": [float(x) for x in sc.mean_],
        "stds": [float(x) for x in (sc.scale_ if hasattr(sc,'scale_') else np.sqrt(sc.var_))],
        "numeric_dim": len(MINIMAL_CORE),
        "feature_names": MINIMAL_CORE
    }, indent=2))

    with open(args.report_txt, "w") as f:
        f.write(f"Seeds: N={len(df)}  train_frac used={used_frac:.3f}\n")
        f.write(f"Train counts: {tr['y'].value_counts().to_dict()}\n")
        f.write(f"Val counts: {va['y'].value_counts().to_dict()}\n")
        f.write(f"Target precision: {args.target_precision}\n")
        f.write(f"Chosen threshold: {tstar:.6f}  Precision: {Pstar:.3f}  Recall: {Rstar:.3f}\n")
        f.write(f"Confusion (val): TP={tp} FP={fp} FN={fn} TN={tn}\n")
        f.write("\nClassification report (val):\n")
        f.write(classification_report(yva, yhat, digits=3))

    XA_s = sc.transform(XA)
    pA = clf.predict_proba(XA_s)[:,1]
    A_out = A.copy()
    A_out["p_scripted"] = pA
    A_out["pred_scripted"] = (pA >= tstar).astype(int)
    A_out.to_csv(args.out_scored, index=False)

    print(f"[OK] Trained on seeds. Threshold @ precision≥{args.target_precision:.3f}: {tstar:.6f}")
    print(f"Val: Precision={Pstar:.3f} Recall={Rstar:.3f}  Confusion TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"Wrote model: {args.out_model}, standardizer: {args.out_standardizer}, report: {args.report_txt}")
    print(f"Scored ambiguous -> {args.out_scored}")

if __name__ == "__main__":
    main()
