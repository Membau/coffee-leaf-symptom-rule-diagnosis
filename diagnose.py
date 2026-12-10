import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import config
from mine_rules import DISEASE_NAME_VI, MINED_RULES_CSV

# Expert rules aligned with benh&dinhduong.docx (AR01-AR16 & Conflict Resolution CR01-CR05)
EXPERT_FALLBACK_RULES = [
    {
        "rule_id": "E01",
        "required": {"V_yellow_chlorosis"},
        "diagnosis_id": "yellow_leaf_cr01",
        "diagnosis_vi": "[CR01] Phân biệt Thiếu Đạm (N) / Lưu huỳnh (S) / Sắt (Fe) / Vàng lá thối rễ",
        "disambiguation_question": "Lá vàng xuất hiện trên lá già vàng đều (Đạm), lá già vàng từ mép vào gân kèm rễ thối đen/u sưng (Vàng lá thối rễ), lá non vàng chanh (Lưu huỳnh) hay lá non trắng bệch còn gân chính xanh (Sắt)?",
    },
    {
        "rule_id": "E02",
        "required": {"V_yellow_interveinal"},
        "diagnosis_id": "interveinal_cr03",
        "diagnosis_vi": "[CR03] Phân biệt Thiếu Magie (Mg) / Thiếu Kẽm (Zn) / Gỉ sắt sớm",
        "disambiguation_question": "Vàng giữa gân xanh nằm trên lá già không có bột vàng cam mặt dưới (Thiếu Magie) hay trên lá non nhỏ hẹp hình mũi mác mọc chụm hoa thị (Thiếu Kẽm)?",
    },
    {
        "rule_id": "E03",
        "required": {"V_margin_yellow_scorch"},
        "diagnosis_id": "margin_scorch_cr04",
        "diagnosis_vi": "[CR04] Phân biệt Thiếu Kali (K) / Thiếu Lân (P) / Thiếu Canxi (Ca)",
        "disambiguation_question": "Trên lá già bị cháy khô mép nâu sẫm như táp lửa (Kali), mép chóp lá ngả tím đỏ/nâu đồng (Lân) hay trên lá non quăn biến dạng cháy chóp (Canxi)?",
    },
    {
        "rule_id": "E04",
        "required": {"V_curled_deformed"},
        "diagnosis_id": "deformed_cr04",
        "diagnosis_vi": "[CR04] Phân biệt Thiếu Canxi (Ca) / Thiếu Bo (B) / Thiếu Kẽm (Zn)",
        "disambiguation_question": "Lá non quăn mép cháy nâu chóp (Canxi), dày giòn xoăn chóp kèm rụng hoa/nứt vỏ quả non (Bo) hay nhỏ hẹp mũi mác mọc chụm bó chổi (Kẽm)?",
    },
    {
        "rule_id": "E05",
        "required": {"V_large_necrotic_blight"},
        "diagnosis_id": "blight_check",
        "diagnosis_vi": "[AR02] Xác minh Bệnh khô cành, khô quả / Thán thư vs Cháy nắng",
        "disambiguation_question": "Mảng cháy nâu đen lan rộng có kèm cành khô từ ngọn / vết lõm nâu đen trên cành quả (Thán thư) hay chỉ cháy trắng bạc ở mặt lá hướng nắng gắt (Cháy nắng)?",
    },
    {
        "rule_id": "E06",
        "required": {"V_surface_coating"},
        "diagnosis_id": "coating_cr05",
        "diagnosis_vi": "[CR05] Phân biệt Bệnh nấm hồng / Bệnh tảo đỏ / Nấm bồ hóng / Rệp sáp",
        "disambiguation_question": "Lớp phủ có màu phấn hồng bao quanh vỏ cành (Nấm hồng), đốm nhung mịn đỏ gạch mặt trên lá (Tảo đỏ), muội đen như nhọ nồi (Nấm bồ hóng) hay bông trắng sáp ở chùm quả (Rệp sáp)?",
    },
    {
        "rule_id": "E07",
        "required": {"V_brown_black_spots", "V_rust_powder"},
        "exclude": {"V_eyespot_halo"},
        "diagnosis_id": "rust_vs_cercospora_cr02",
        "diagnosis_vi": "[CR02] Phân biệt Bệnh gỉ sắt với Bệnh đốm mắt cua (Cercospora)",
        "disambiguation_question": "Lật mặt dưới lá có lớp bột mịn màu vàng cam (Bệnh gỉ sắt) hay mặt trên lá có các đốm tròn nâu tâm xám trắng viền quầng vàng (Bệnh đốm mắt cua)?",
    },
    {
        "rule_id": "E08",
        "required": {"V_margin_yellow_scorch", "V_brown_black_spots"},
        "exclude": {"V_eyespot_halo"},
        "diagnosis_id": "anthracnose_ar02",
        "diagnosis_vi": "[AR02] Nghi ngờ Bệnh khô cành, khô quả / Thán thư (Colletotrichum gloeosporioides)",
        "disambiguation_question": "Mảng cháy nâu đen lan rộng từ mép/chóp lá (mùa mưa T7–10) có kèm vết nâu đen hơi lõm trên cành/quả, quả đen rụng sớm hoặc cành khô từ ngọn không?",
    },
]


SPECIFIC_DISEASE_SYMPTOMS: Dict[str, tuple] = {
    "V_rust_powder": ("D_rust", "Bệnh gỉ sắt"),
    "V_eyespot_halo": ("D_cercospora", "Bệnh đốm mắt cua"),
    "V_white_tunnels": ("D_miner", "Sâu vẽ bùa"),
    "V_large_necrotic_blight": ("D_phoma", "Bệnh khô cành / Thán thư (Phoma/Colletotrichum)"),
}


def _load_mined_rules_csv(csv_path: Path) -> List[Dict[str, Any]]:
    """Load association rules CSV using stdlib csv (no pandas dependency)."""
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ants = (row.get("antecedents") or "").strip()
            ant_len_raw = (row.get("antecedent_len") or "").strip()
            ant_len = int(float(ant_len_raw)) if ant_len_raw else len([a for a in ants.split(";") if a.strip()])
            rows.append(
                {
                    "rule_id": (row.get("rule_id") or "").strip(),
                    "antecedents": ants,
                    "consequent": (row.get("consequent") or "").strip(),
                    "antecedent_len": ant_len,
                    "support": float(row.get("support") or 0.0),
                    "confidence": float(row.get("confidence") or 0.0),
                    "lift": float(row.get("lift") or 0.0),
                }
            )
    return rows


def diagnose_from_symptoms(
    symptoms: List[str],
    mined_rules_csv: Path = MINED_RULES_CSV,
    conf_threshold: float = 0.50,
    symptom_scores: Optional[Dict[str, float]] = None,
    secondary_threshold: float = 0.30,
) -> Dict[str, Any]:
    """Diagnose single or co-occurring diseases using Lift-prioritized Fuzzy Apriori + Dominance Check + Expert rules."""
    sym_set: Set[str] = {s.strip() for s in symptoms if s.strip()}
    if not mined_rules_csv.is_file():
        raise FileNotFoundError(f"Mined rules file not found: {mined_rules_csv}. Run `python mine_rules.py` first.")

    rule_rows = _load_mined_rules_csv(mined_rules_csv)

    # Determine candidate predicted diseases (same semantics as infer_diseases_from_rules, zero pandas)
    best_rule_per_dis: Dict[str, tuple] = {}
    for r in rule_rows:
        ant = {s.strip() for s in r["antecedents"].split(";") if s.strip()}
        if ant and ant.issubset(sym_set):
            dis = r["consequent"]
            sc = (r["confidence"], r["antecedent_len"], r["lift"])
            if dis not in best_rule_per_dis or sc > best_rule_per_dis[dis][0]:
                best_rule_per_dis[dis] = (sc, r)

    pred_diseases: Set[str] = {dis for dis, (_, r) in best_rule_per_dis.items() if r["confidence"] >= conf_threshold}
    if len(pred_diseases) > 1 and "D_healthy" in pred_diseases:
        pred_diseases.remove("D_healthy")
    if not pred_diseases and best_rule_per_dis:
        top_dis = max(best_rule_per_dis.items(), key=lambda kv: kv[1][0])[0]
        pred_diseases.add(top_dis)

    p_brown = float(symptom_scores.get("V_brown_black_spots", 0.0)) if symptom_scores else 0.0
    p_rust = float(symptom_scores.get("V_rust_powder", 0.0)) if symptom_scores else 0.0
    p_eyespot = float(symptom_scores.get("V_eyespot_halo", 0.0)) if symptom_scores else 0.0
    p_blight = float(symptom_scores.get("V_large_necrotic_blight", 0.0)) if symptom_scores else 0.0
    brown_dominates_rust = bool(symptom_scores and p_brown > p_rust and p_rust < 0.75 and p_eyespot < 0.50 and p_blight < 0.50)

    # Evaluate all matched rules per disease using effective_confidence so a weaker co-symptom never drags down a strong primary disease
    best_diag_per_disease: Dict[str, Dict[str, Any]] = {}
    for row in rule_rows:
        dis = row["consequent"]
        if dis not in pred_diseases:
            continue
        matched_syms = [s for s in row["antecedents"].split(";") if s]
        if not set(matched_syms).issubset(sym_set):
            continue

        rule_conf = row["confidence"]
        lift = row["lift"]

        if symptom_scores:
            min_sym_prob = min(float(symptom_scores.get(s, 1.0)) for s in matched_syms)
            eff_conf = round(rule_conf * min_sym_prob, 4)
        else:
            min_sym_prob = 1.0
            eff_conf = rule_conf

        if dis == "D_rust" and (brown_dominates_rust or (symptom_scores and p_rust < 0.30)):
            continue

        if symptom_scores and eff_conf < conf_threshold:
            continue

        rank_score = round(eff_conf * math.log2(1.0 + max(lift, 0.0)), 4)
        cand = {
            "diagnosis_id": dis,
            "diagnosis_vi": DISEASE_NAME_VI.get(dis, dis),
            "rule_id": row["rule_id"],
            "matched_symptoms": matched_syms,
            "confidence": rule_conf,
            "effective_confidence": eff_conf,
            "min_symptom_prob": round(min_sym_prob, 4),
            "lift": lift,
            "support": row["support"],
            "rank_score": rank_score,
        }
        prev = best_diag_per_disease.get(dis)
        if prev is None or (eff_conf, rank_score, lift) > (prev["effective_confidence"], prev["rank_score"], prev["lift"]):
            best_diag_per_disease[dis] = cand

    data_mined_diagnoses = list(best_diag_per_disease.values())

    # Prioritize specific high-Lift diseases over common high-prior diseases
    data_mined_diagnoses.sort(key=lambda x: x["rank_score"], reverse=True)

    # Dominance fallback if brown spots outweigh weak rust powder and no specific blight/eyespot fired
    if brown_dominates_rust and not any(d["diagnosis_id"] in {"D_cercospora", "D_phoma"} for d in data_mined_diagnoses):
        data_mined_diagnoses.insert(
            0,
            {
                "diagnosis_id": "D_cercospora_candidate",
                "diagnosis_vi": "Nghi ngờ Bệnh đốm mắt cua / Đốm nâu hoại tử (ưu tiên kiểm tra trước Gỉ sắt)",
                "rule_id": "DOM_BROWN",
                "matched_symptoms": ["V_brown_black_spots"],
                "confidence": round(p_brown, 4),
                "effective_confidence": round(p_brown, 4),
                "min_symptom_prob": round(p_brown, 4),
                "lift": 1.0,
                "support": 0.0,
                "note": f"Đốm nâu/đen ({p_brown*100:.1f}%) chiếm ưu thế hơn bột gỉ cam ({p_rust*100:.1f}%) — đã hạ chẩn đoán Gỉ sắt để tránh nhầm sang Đốm mắt cua.",
            },
        )

    # Detect borderline secondary co-infection candidates (specific symptom between secondary_threshold and conf_threshold)
    detected_diag_ids = {d["diagnosis_id"] for d in data_mined_diagnoses}
    secondary_candidates: List[Dict[str, Any]] = []
    if symptom_scores:
        for sym_id, (diag_id, diag_vi) in SPECIFIC_DISEASE_SYMPTOMS.items():
            if diag_id in detected_diag_ids:
                continue
            if diag_id == "D_rust" and brown_dominates_rust:
                continue
            sc = float(symptom_scores.get(sym_id, 0.0))
            if secondary_threshold <= sc < conf_threshold:
                secondary_candidates.append(
                    {
                        "diagnosis_id": diag_id,
                        "diagnosis_vi": diag_vi,
                        "symptom_id": sym_id,
                        "confidence": round(sc, 4),
                    }
                )
        secondary_candidates.sort(key=lambda x: x["confidence"], reverse=True)

    non_healthy_count = sum(1 for d in data_mined_diagnoses if d["diagnosis_id"] != "D_healthy")

    expert_advisories = []
    for er in EXPERT_FALLBACK_RULES:
        excluded = er.get("exclude", set())
        if er["required"].issubset(sym_set) and not (excluded & sym_set):
            expert_advisories.append(
                {
                    "rule_id": er["rule_id"],
                    "diagnosis_id": er["diagnosis_id"],
                    "diagnosis_vi": er["diagnosis_vi"],
                    "triggered_by": sorted(er["required"]),
                    "disambiguation_question": er["disambiguation_question"],
                }
            )

    return {
        "input_symptoms": sorted(sym_set),
        "data_mined_diagnoses": data_mined_diagnoses,
        "co_infection_detected": non_healthy_count >= 2,
        "secondary_candidates": secondary_candidates,
        "expert_advisories_and_questions": expert_advisories,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose coffee leaf disease from visual symptoms or an image.")
    parser.add_argument("--symptoms", type=str, default=None, help="Semicolon-separated visual symptoms.")
    parser.add_argument("--image", type=str, default=None, help="Optional image path: runs predict.py first, then applies mined rules.")
    parser.add_argument("--threshold", type=float, default=0.50, help="Vision symptom detection threshold.")
    parser.add_argument("--rule-conf", type=float, default=0.50, help="Rule confidence threshold.")
    args = parser.parse_args()

    vision_output: Optional[Dict[str, Any]] = None
    if args.image:
        from predict import predict_symptoms

        vision_output = predict_symptoms(
            image_path=args.image,
            threshold=args.threshold,
            labels_csv=config.BASE_DIR / "visual_symptoms.csv",
        )
        symptoms = [d["label_id"] for d in vision_output["detected_symptoms"]]
    elif args.symptoms:
        symptoms = [s.strip() for s in args.symptoms.split(";") if s.strip()]
    else:
        raise ValueError("Provide either --symptoms or --image.")

    diagnosis = diagnose_from_symptoms(
        symptoms,
        conf_threshold=args.rule_conf,
        symptom_scores=vision_output["all_scores"] if vision_output else None,
    )
    if vision_output is not None:
        diagnosis["vision_stage"] = vision_output

    print(json.dumps(diagnosis, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
