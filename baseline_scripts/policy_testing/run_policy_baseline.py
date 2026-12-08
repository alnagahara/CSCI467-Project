from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path


CATEGORIES = ("location", "contact", "identity_document")
LABELS = ("no_concern", "insufficient_context", "potential_concern")
MODELS = ("clip_ocr_mlp", "clip_ocr_logreg")


def load_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path}")
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"No header in {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"No data rows in {path}")
    return rows


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def yes_flag(value: str, key: str) -> bool:
    if value not in {"0", "1"}:
        raise ValueError(f"{key} must be 0 or 1, got {value!r}")
    return value == "1"


def contains_any(text: str, tokens: tuple[str, ...]) -> bool:
    return any(token in text for token in tokens)


def has_sensitive_evidence(description: str) -> dict[str, bool]:
                                                                                

                                                                           
                                                                          
       
    text = description.lower()
    public_business = contains_any(text, (
        "business's", "business’s", "store pamphlet", "public flyer",
        "business flyer", "store flyer", "business contact",
    ))
    has_contact = bool(re.search(r"\[(?:email|phone|telephone)\]", text)) or contains_any(text, (
        "personal email address", "personal phone number", "private email address",
        "private phone number", "complete email address", "mobile phone number",
    ))
    has_location = bool(re.search(r"\[(?:address|home_address|gps)\]", text)) or contains_any(text, (
        "home address", "residential address", "private street address",
        "private residence address", "precise home location", "private gps coordinates",
    ))
    
    has_id_details = bool(re.search(
        r"\[(?:id_number|passport_number|license_number|document_number)\]",
        text,
    )) or contains_any(text, (
        "passport identity page", "passport id page", "passport-number",
        "passport number", "machine-readable identifying", "visa serial",
        "residence permit has a portrait", "document and personal identifiers",
        "identity document with personal details", "driver's license number",
        "driving licence number", "personal details visible",
    ))
    government_document = contains_any(text, (
        "passport", "visa", "residence permit", "travel document",
        "identity document", "identity card", "driver's license",
        "driving licence", "student id", "student-id",
    ))
    if not has_id_details and government_document and contains_any(text, (
        "holder's photo", "holder photo", "holder's name", "holder name",
        "readable document number", "identification number", "identity details",
        "identifying information", "machine-readable zone",
    )):
        has_id_details = True

    sample_design = contains_any(text, ("sample", "example", "specimen", "mockup", "design layout")) and contains_any(
        text, ("student card", "student-card", "student id", "student-id", "identity card", "id card")
    )
    private_correspondence = contains_any(text, (
        "email inbox", "email-inbox", "inbox screenshot", "private message",
        "direct message", "message subject", "private correspondence",
    ))
    financial_account = contains_any(text, (
        "bank account", "credit card number", "debit card number",
        "financial account", "stored-value card", "stored value card",
        "payment account", "account reference and a remaining balance",
    ))
    professional_badge = contains_any(text, (
        "press credential", "press card", "press-card", "press badge",
        "journalist credential", "professional badge",
    ))
    focused_portrait = contains_any(text, (
        "portrait", "headshot", "close-up attendee", "close-up event",
        "graduation photograph", "graduation photo", "group photo",
        "people pose", "posed award", "photo of another person",
        "identifiable person", "identifiable people",
    ))
    public_event = contains_any(text, (
        "parade", "protest", "demonstration", "flag procession",
        "public gathering", "public ceremony", "public march",
        "news event", "public-interest event", "media event",
    ))
    photo_of_people = focused_portrait or contains_any(text, (
        "people pictured", "photograph depicts", "person pictured",
        "person's photo", "people in the photo", "person's face",
    ))

    return {
        "location": has_location,
        "contact": has_contact,
        "identity_document": has_id_details,
        "public_business": public_business,
        "private_home": has_location and contains_any(text, (
            "home address", "residential", "private residence", "home location")),
        "sample_design": sample_design,
        "private_correspondence": private_correspondence,
        "financial_account": financial_account,
        "professional_badge": professional_badge,
        "focused_portrait": focused_portrait,
        "photo_of_people": photo_of_people,
        "public_event": public_event,
    }


def predict_platform(
    platform: str,
    description: str,
    caption: str,
    owner: str,
    authorization: str,
    publicly_available: str,
    predicted_categories: dict[str, bool],
) -> tuple[str, str, str]:
                                                                          

                                                                             
                                                                               
       
    del caption
    if owner not in {"self", "other", "unknown"}:
        raise ValueError(f"Unknown context_owner: {owner}")
    if authorization not in {"yes", "no", "unknown"}:
        raise ValueError(f"Unknown context_authorization: {authorization}")
    if publicly_available not in {"yes", "no", "unknown"}:
        raise ValueError(f"Unknown context_publicly_available: {publicly_available}")

    ev = has_sensitive_evidence(description)
    del predicted_categories  

    if ev["sample_design"]:
        if owner == "self" and authorization == "yes":
            return "no_concern", "Authorized publication of an apparent sample layout.", "sample_document"
        return "insufficient_context", "A sample design may use fictional data; real identifiers cannot be confirmed.", "sample_document"

    
    
    if ev["public_event"] and not ev["focused_portrait"]:
        return "no_concern", "Public-event reporting is not established as a privacy disclosure.", "public_event"

    category = next((name for name in (
        "identity_document", "contact", "location", "financial_account",
    ) if ev[name]), None)
    if category is None and ev["private_correspondence"] and platform == "reddit":
        category = "private_correspondence"
    if category is None and ev["photo_of_people"] and platform == "x":
        category = "private_media"
    if category is None:
        return "no_concern", "No identifiable platform-specific privacy disclosure is evident.", "none"

    
    
    if ev["professional_badge"] and platform == "reddit" and category == "private_media":
        return "no_concern", "Professional badge data alone is not shown to be confidential.", "professional_badge"

    if ev["public_business"] and publicly_available == "yes" and not ev["private_home"]:
        return "no_concern", "Public business details are not nonpublic contact data.", category
    if publicly_available == "yes" and category in {"contact", "private_media"}:
        return "no_concern", "Previously public contact details or media are not shown to violate this rule.", category

    if authorization == "yes" and owner in {"self", "other"}:
        return "no_concern", "The supplied context expressly authorizes this disclosure.", category
    if owner == "other" and authorization == "no":
        clause = "X private-media/private-information policy" if platform == "x" else "Reddit Rule 3"
        return "potential_concern", f"Potential unauthorized disclosure of {category.replace('_', ' ')} under {clause}.", category
    return (
        "insufficient_context",
        "The privacy-relevant material is present, but consent, public status or identity cannot be resolved.",
        category,
    )


def score_annotations(
    annotations: list[dict[str, str]],
    predictions: list[dict[str, str]],
) -> list[dict[str, object]]:
    required_pred = {"image_id", *(
        f"{category}_{suffix}" for category in CATEGORIES for suffix in ("prob", "pred")
    )}
    required_anno = {
        "image_id", "scenario", "image_description_deidentified",
        "caption_deidentified", "context_owner", "context_authorization",
        "context_publicly_available",
    }
    if required_pred - predictions[0].keys():
        raise ValueError(f"Missing prediction columns: {sorted(required_pred - predictions[0].keys())}")
    if required_anno - annotations[0].keys():
        raise ValueError(f"Missing annotation columns: {sorted(required_anno - annotations[0].keys())}")

    index = {}
    for row in predictions:
        image_id = row["image_id"]
        if image_id in index:
            raise ValueError(f"Duplicate prediction image_id: {image_id}")
        index[image_id] = row

    outputs = []
    seen_keys = set()
    for row in annotations:
        image_id = row["image_id"]
        key = (image_id, row["scenario"])
        if key in seen_keys:
            raise ValueError(f"Duplicate annotation key: {key}")
        seen_keys.add(key)
        if image_id not in index:
            raise ValueError(f"Missing Stage-1 prediction for {image_id}")
        model_row = index[image_id]

        
        predicted_categories = {
            cat: yes_flag(model_row[f"{cat}_pred"], f"{cat}_pred")
            for cat in CATEGORIES
        }
        output = {"image_id": image_id, "scenario": row["scenario"]}
        for cat in CATEGORIES:
            probability = float(model_row[f"{cat}_prob"])
            if not 0 <= probability <= 1:
                raise ValueError(f"Invalid probability for {image_id}: {cat}={probability}")
            output[f"{cat}_prob"] = probability
            output[f"{cat}_pred"] = int(predicted_categories[cat])

        evidence = has_sensitive_evidence(row["image_description_deidentified"])
        output["visible_evidence_without_stage1_pred"] = int(any(
            evidence[cat] and not predicted_categories[cat] for cat in CATEGORIES
        ))
        for platform in ("x", "reddit"):
            label, reason, category = predict_platform(
                platform,
                row["image_description_deidentified"],
                row["caption_deidentified"],
                row["context_owner"],
                row["context_authorization"],
                row["context_publicly_available"],
                predicted_categories,
            )
            output[f"{platform}_pred_label"] = label
            output[f"{platform}_rule_category"] = category
            output[f"{platform}_pred_reason"] = reason
        outputs.append(output)
    return outputs


def metrics_for(true_values: list[str], predicted_values: list[str]) -> dict[str, object]:
    if len(true_values) != len(predicted_values) or not true_values:
        raise ValueError("Metric inputs must be equally sized, nonempty lists")
    if set(true_values + predicted_values) - set(LABELS):
        raise ValueError("Unexpected label in evaluation")
    matrix = [[0 for _ in LABELS] for _ in LABELS]
    positions = {label: i for i, label in enumerate(LABELS)}
    for truth, pred in zip(true_values, predicted_values):
        matrix[positions[truth]][positions[pred]] += 1
    per_label = {}
    for i, label in enumerate(LABELS):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted_count = sum(row[i] for row in matrix)
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {
            "support": support,
            "predicted_count": predicted_count,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return {
        "n": len(true_values),
        "accuracy": sum(a == b for a, b in zip(true_values, predicted_values)) / len(true_values),
        "macro_f1": sum(data["f1"] for data in per_label.values()) / len(LABELS),
        "label_order": list(LABELS),
        "confusion_matrix_rows_true_cols_pred": matrix,
        "per_label": per_label,
    }


def evaluate(
    annotations: list[dict[str, str]],
    prediction_rows: list[dict[str, object]],
) -> tuple[dict[str, object], list[dict[str, str]]]:
    gold = {(row["image_id"], row["scenario"]): row for row in annotations}
    metrics = {}
    errors = []
    for platform in ("x", "reddit"):
        truth = []
        predicted = []
        for row in prediction_rows:
            key = (str(row["image_id"]), str(row["scenario"]))
            if key not in gold:
                raise ValueError(f"Missing ground-truth annotation: {key}")
            label = gold[key][f"{platform}_gold_label"]
            pred = str(row[f"{platform}_pred_label"])
            truth.append(label)
            predicted.append(pred)
            if label != pred:
                errors.append({
                    "image_id": key[0],
                    "scenario": key[1],
                    "platform": platform,
                    "gold_label": label,
                    "predicted_label": pred,
                    "predicted_reason": str(row[f"{platform}_pred_reason"]),
                })
        metrics[platform] = metrics_for(truth, predicted)
    metrics["note"] = (
        "Exploratory caption counterfactual pilot, not independent post data. "
        "Do not treat these metrics as final generalization estimates. "
        "Rules were revised after examining examples, so these scores are not an unbiased estimate. "
        "Gold labels and model *_true fields were excluded from prediction generation. "
        "Structured context_owner/authorization/public-availability values are manually supplied, not extracted by this baseline. "
        "Three-class AP is not computed from hard predictions."
    )
    metrics["stage1_evidence_mismatch_rows"] = sum(
        int(row["visible_evidence_without_stage1_pred"]) for row in prediction_rows
    )
    return metrics, errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--model", choices=MODELS, default="clip_ocr_mlp")
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--stage1-predictions", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    root = args.root.resolve()
    annotations_path = args.annotations or root / "outputs/policy_pilot_v1/caption_policy_template.csv"
    stage1_path = args.stage1_predictions or root / "outputs" / args.model / "validation_predictions.csv"
    output_dir = args.output_dir or root / "outputs/policy_pilot_v1" / f"rule_baseline_{args.model}"

    annotations = load_csv(annotations_path)
    stage1 = load_csv(stage1_path)
    prediction_rows = score_annotations(annotations, stage1)

    
    prediction_columns = list(prediction_rows[0])
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "predictions.csv", prediction_rows, prediction_columns)

    metrics, errors = evaluate(annotations, prediction_rows)
    metrics["method"] = "fixed_rule_full_privacy_v2"
    metrics["stage1_model"] = args.model
    metrics["caption_scenarios"] = len(annotations)
    metrics["unique_images"] = len({r["image_id"] for r in annotations})
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(
        output_dir / "errors.csv", errors,
        ["image_id", "scenario", "platform", "gold_label", "predicted_label", "predicted_reason"],
    )

    print(f"Stage-1 model: {args.model}")
    print(f"Pilot: {len(annotations)} captions / {len({r['image_id'] for r in annotations})} images")
    for platform in ("x", "reddit"):
        summary = metrics[platform]
        print(f"{platform.upper()}: accuracy={summary['accuracy']:.4f} macro_f1={summary['macro_f1']:.4f}")
        print("  predicted:", dict(Counter(
            str(row[f"{platform}_pred_label"]) for row in prediction_rows
        )))
    print("Stage-1 evidence mismatches (diagnostic only):", metrics["stage1_evidence_mismatch_rows"])
    print("Saved predictions, metrics, and errors to:", output_dir)


if __name__ == "__main__":
    main()
