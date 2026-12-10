import argparse
import itertools
import textwrap
from collections import Counter
from pathlib import Path
from typing import Dict, FrozenSet, List, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report

import config

VISUAL_SPLITS_CSV = config.BASE_DIR / "visual_dataset_splits.csv"
MINED_RULES_CSV = config.BASE_DIR / "mined_association_rules.csv"
HEATMAP_PNG = config.OUTPUTS_DIR / "symptom_disease_heatmap.png"
REPORT_MD = config.OUTPUTS_DIR / "rule_mining_report.md"

DISEASE_NAME_VI = {
    "D_healthy": "Khỏe mạnh",
    "D_rust": "Bệnh gỉ sắt",
    "D_phoma": "Bệnh khô cành / Thán thư (Phoma/Colletotrichum)",
    "D_cercospora": "Bệnh đốm mắt cua",
    "D_miner": "Sâu vẽ bùa",
}


def normalize_diseases(raw_label: str) -> Set[str]:
    """Normalize RoCoLe + BRACOL raw labels into unified disease IDs (merging rust_level_1..4 -> D_rust)."""
    diseases: Set[str] = set()
    for token in str(raw_label).lower().split(";"):
        t = token.strip()
        if not t:
            continue
        if t.startswith("rust"):
            diseases.add("D_rust")
        elif t == "healthy":
            diseases.add("D_healthy")
        elif t == "phoma":
            diseases.add("D_phoma")
        elif t == "cercospora":
            diseases.add("D_cercospora")
        elif t == "miner":
            diseases.add("D_miner")
    return diseases


def parse_symptoms(label_str: str) -> Set[str]:
    return {s.strip() for s in str(label_str).split(";") if s.strip()}


def mine_association_rules(
    transactions: List[Tuple[Set[str], Set[str]]],
    min_support: float = 0.01,
    min_confidence: float = 0.40,
    min_lift: float = 1.05,
    max_antecedent_len: int = 3,
) -> pd.DataFrame:
    """
    Apriori-based Association Rule Mining: {Visual Symptoms} => {Disease}.
    Computes support_count, support, confidence, lift, and conviction on training transactions.
    """
    n_total = len(transactions)
    if n_total == 0:
        return pd.DataFrame()

    # Count individual symptoms and diseases
    symptom_counts: Counter = Counter()
    disease_counts: Counter = Counter()
    for syms, dis in transactions:
        for s in syms:
            symptom_counts[s] += 1
        for d in dis:
            disease_counts[d] += 1

    min_count = max(2, int(np.ceil(min_support * n_total)))
    frequent_symptoms = sorted([s for s, c in symptom_counts.items() if c >= min_count])
    all_diseases = sorted(disease_counts.keys())

    # Generate frequent antecedent itemsets (size 1..max_antecedent_len) via Apriori pruning
    freq_antecedents: Dict[FrozenSet[str], int] = {}
    current_level: List[FrozenSet[str]] = [frozenset([s]) for s in frequent_symptoms]

    for k in range(1, max_antecedent_len + 1):
        next_valid: List[FrozenSet[str]] = []
        for itemset in current_level:
            cnt = sum(1 for syms, _ in transactions if itemset.issubset(syms))
            if cnt >= min_count:
                freq_antecedents[itemset] = cnt
                next_valid.append(itemset)

        if k == max_antecedent_len or len(next_valid) < 2:
            break

        # Apriori candidate join + downward closure check
        valid_set = set(next_valid)
        candidates: Set[FrozenSet[str]] = set()
        for a, b in itertools.combinations(next_valid, 2):
            union = a | b
            if len(union) == k + 1:
                if all(frozenset(sub) in valid_set for sub in itertools.combinations(union, k)):
                    candidates.add(union)
        current_level = sorted(candidates, key=lambda fs: sorted(fs))

    # Build rules: antecedent (symptoms) => consequent (single disease)
    rules = []
    for ant, ant_count in freq_antecedents.items():
        ant_support = ant_count / n_total
        for dis in all_diseases:
            both_count = sum(1 for syms, dset in transactions if ant.issubset(syms) and dis in dset)
            if both_count < min_count:
                continue

            support = both_count / n_total
            confidence = both_count / ant_count
            dis_support = disease_counts[dis] / n_total
            lift = confidence / dis_support if dis_support > 0 else 0.0
            conviction = (1.0 - dis_support) / (1.0 - confidence) if confidence < 1.0 else 999.0

            if support >= min_support and confidence >= min_confidence and lift >= min_lift:
                rules.append(
                    {
                        "rule_id": "",
                        "antecedents": ";".join(sorted(ant)),
                        "antecedent_len": len(ant),
                        "consequent": dis,
                        "consequent_vi": DISEASE_NAME_VI.get(dis, dis),
                        "support_count": both_count,
                        "support": round(support, 4),
                        "confidence": round(confidence, 4),
                        "lift": round(lift, 4),
                        "conviction": round(min(conviction, 999.0), 4),
                    }
                )

    rules_df = pd.DataFrame(rules)
    if rules_df.empty:
        return rules_df

    rules_df = rules_df.sort_values(
        by=["confidence", "lift", "support_count"], ascending=[False, False, False]
    ).reset_index(drop=True)
    rules_df["rule_id"] = [f"M{i+1:02d}" for i in range(len(rules_df))]
    return rules_df


def plot_symptom_disease_heatmap(
    transactions: List[Tuple[Set[str], Set[str]]],
    symptom_names_vi: Dict[str, str],
    out_path: Path,
) -> pd.DataFrame:
    """Plot conditional probability P(Disease | Symptom) heatmap for data mining report."""
    sym_counts = Counter(s for syms, _ in transactions for s in syms)
    symptoms = [s for s, c in sym_counts.most_common() if c >= 10]
    diseases = sorted({d for _, dset in transactions for d in dset})

    matrix = np.zeros((len(symptoms), len(diseases)), dtype=np.float64)
    for i, s in enumerate(symptoms):
        matching = [dset for syms, dset in transactions if s in syms]
        denom = max(len(matching), 1)
        for j, d in enumerate(diseases):
            matrix[i, j] = sum(1 for dset in matching if d in dset) / denom

    row_labels = [f"{s}\n({symptom_names_vi.get(s, '')})" for s in symptoms]
    col_labels = [
        f"{d}\n({textwrap.fill(DISEASE_NAME_VI.get(d, ''), width=22, break_long_words=False)})"
        for d in diseases
    ]

    df_heat = pd.DataFrame(matrix, index=symptoms, columns=diseases)

    fig, ax = plt.subplots(figsize=(13.5, max(8.0, len(symptoms) * 0.9)))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.6,
        linecolor="white",
        annot_kws={"size": 10.5, "weight": "bold"},
        cbar_kws={"shrink": 0.9},
        xticklabels=col_labels,
        yticklabels=row_labels,
        ax=ax,
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, ha="center", fontsize=9.5)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, va="center", fontsize=9.5)
    ax.set_title("Xác suất có điều kiện P(Bệnh lý | Triệu chứng thị giác) — Tập Train", fontsize=13, fontweight="bold", pad=16)
    ax.set_xlabel("Bệnh lý (Consequent)", fontsize=11, fontweight="bold", labelpad=12)
    ax.set_ylabel("Triệu chứng thị giác (Antecedent)", fontsize=11, fontweight="bold", labelpad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return df_heat


def infer_diseases_from_rules(
    symptoms: Set[str],
    rules_df: pd.DataFrame,
    conf_threshold: float = 0.50,
) -> Tuple[Set[str], List[dict]]:
    """Apply mined association rules to a set of observed visual symptoms."""
    matched_rules = []
    best_score_per_disease: Dict[str, Tuple[float, dict]] = {}

    for _, row in rules_df.iterrows():
        ant = set(str(row["antecedents"]).split(";"))
        if ant.issubset(symptoms):
            rule_dict = row.to_dict()
            matched_rules.append(rule_dict)
            dis = rule_dict["consequent"]
            # Prefer higher confidence, then more specific (longer) antecedent, then higher lift
            score = (rule_dict["confidence"], rule_dict["antecedent_len"], rule_dict["lift"])
            if dis not in best_score_per_disease or score > best_score_per_disease[dis][0]:
                best_score_per_disease[dis] = (score, rule_dict)

    predicted = {
        dis for dis, (_, r) in best_score_per_disease.items() if r["confidence"] >= conf_threshold
    }

    # Prevent predicting D_healthy together with a disease
    if len(predicted) > 1 and "D_healthy" in predicted:
        predicted.remove("D_healthy")

    # Fallback: if nothing exceeded conf_threshold, pick the single highest-confidence matched rule
    if not predicted and best_score_per_disease:
        top_dis = max(best_score_per_disease.items(), key=lambda kv: kv[1][0])[0]
        predicted.add(top_dis)

    top_rules = [kv[1][1] for kv in sorted(best_score_per_disease.items(), key=lambda kv: kv[1][0], reverse=True)]
    return predicted, top_rules


def evaluate_rules_on_test(
    test_transactions: List[Tuple[Set[str], Set[str]]],
    rules_df: pd.DataFrame,
    conf_threshold: float = 0.50,
) -> str:
    all_diseases = sorted(DISEASE_NAME_VI.keys())
    y_true = []
    y_pred = []

    for syms, true_dis in test_transactions:
        pred_dis, _ = infer_diseases_from_rules(syms, rules_df, conf_threshold=conf_threshold)
        y_true.append([1 if d in true_dis else 0 for d in all_diseases])
        y_pred.append([1 if d in pred_dis else 0 for d in all_diseases])

    report = classification_report(
        np.array(y_true),
        np.array(y_pred),
        target_names=[f"{d} ({DISEASE_NAME_VI[d]})" for d in all_diseases],
        digits=4,
        zero_division=0,
    )
    return report


def write_markdown_report(
    rules_df: pd.DataFrame,
    test_report: str,
    n_train: int,
    n_test: int,
    out_md: Path,
) -> None:
    top_df = rules_df.head(25)
    lines = [
        "# Báo Cáo Khai Phá Luật Kết Hợp (Association Rule Mining): Triệu Chứng Thị Giác → Bệnh Lý Lá Cà Phê",
        "",
        f"- **Tập khai phá luật (Train):** {n_train} ảnh (giao dịch)",
        f"- **Tập kiểm chứng luật (Test):** {n_test} ảnh",
        f"- **Tổng số luật thỏa ngưỡng khai phá được:** {len(rules_df)} luật",
        f"- **Biểu đồ tương quan:** `outputs/symptom_disease_heatmap.png`",
        f"- **File luật đầy đủ:** `mined_association_rules.csv`",
        "",
        "## 1. Top 25 Luật Kết Hợp Mạnh Nhất (Sắp theo Confidence & Lift)",
        "",
        "| Mã luật | Vế trái — Tổ hợp Triệu chứng (`Antecedent`) | Vế phải — Bệnh lý (`Consequent`) | Support Count | Support | Confidence | Lift |",
        "| :--- | :--- | :--- | :-: | :-: | :-: | :-: |",
    ]
    for _, r in top_df.iterrows():
        ant_str = " + ".join(str(r["antecedents"]).split(";"))
        lines.append(
            f"| **{r['rule_id']}** | `{ant_str}` | **{r['consequent_vi']}** (`{r['consequent']}`) | "
            f"{int(r['support_count'])} | {r['support']:.4f} | **{r['confidence']:.4f}** | {r['lift']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Đánh Giá Độ Chính Xác Suy Diễn Bệnh Bằng Bộ Luật Trên Tập Test",
            "",
            "```text",
            test_report.strip(),
            "```",
        ]
    )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine Apriori association rules from visual symptoms to diseases.")
    parser.add_argument("--splits-csv", type=Path, default=VISUAL_SPLITS_CSV)
    parser.add_argument("--min-support", type=float, default=0.01)
    parser.add_argument("--min-confidence", type=float, default=0.40)
    parser.add_argument("--min-lift", type=float, default=1.05)
    parser.add_argument("--eval-conf", type=float, default=0.50, help="Confidence threshold when evaluating on Test.")
    args = parser.parse_args()

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.splits_csv, encoding="utf-8-sig")

    sym_meta_path = config.BASE_DIR / "visual_symptoms.csv"
    sym_names_vi = {}
    if sym_meta_path.is_file():
        sm = pd.read_csv(sym_meta_path, encoding="utf-8-sig")
        sym_names_vi = dict(zip(sm["label_id"], sm["name_vi"]))

    train_df = df[df["split"] == "train"]
    test_df = df[df["split"] == "test"]

    train_tx = [
        (parse_symptoms(r["label_id"]), normalize_diseases(r["raw_label"]))
        for _, r in train_df.iterrows()
        if parse_symptoms(r["label_id"]) and normalize_diseases(r["raw_label"])
    ]
    test_tx = [
        (parse_symptoms(r["label_id"]), normalize_diseases(r["raw_label"]))
        for _, r in test_df.iterrows()
        if parse_symptoms(r["label_id"]) and normalize_diseases(r["raw_label"])
    ]

    print(f"[INFO] Mining Apriori rules on {len(train_tx)} train transactions...")
    rules_df = mine_association_rules(
        train_tx,
        min_support=args.min_support,
        min_confidence=args.min_confidence,
        min_lift=args.min_lift,
    )

    rules_df.to_csv(MINED_RULES_CSV, index=False, encoding="utf-8-sig")
    print(f"[INFO] Mined {len(rules_df)} rules -> {MINED_RULES_CSV}")

    print("\n=== TOP 15 MINED ASSOCIATION RULES ===")
    if not rules_df.empty:
        cols = ["rule_id", "antecedents", "consequent_vi", "support_count", "support", "confidence", "lift"]
        print(rules_df[cols].head(15).to_string(index=False))

    plot_symptom_disease_heatmap(train_tx, sym_names_vi, HEATMAP_PNG)
    print(f"\n[INFO] Saved heatmap -> {HEATMAP_PNG}")

    test_report = evaluate_rules_on_test(test_tx, rules_df, conf_threshold=args.eval_conf)
    print("\n=== RULE-BASED DIAGNOSIS EVALUATION ON TEST SET ===")
    print(test_report)

    write_markdown_report(rules_df, test_report, len(train_tx), len(test_tx), REPORT_MD)
    print(f"[INFO] Saved report  -> {REPORT_MD}")


if __name__ == "__main__":
    main()
