"""Field accuracy, field F1 and GAnTED of a section JSON against its ground truth."""

from __future__ import annotations

import json
from typing import Any


def extract_json_payload(text: str) -> dict[str, Any]:
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise json.JSONDecodeError("Top-level JSON value is not an object", text, 0)
    return parsed


def normalize_field_value(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() in {"null", "none", "n/a"}:
            return None
        return stripped.casefold()
    return str(value).strip().casefold()


def structured_field_accuracy(
    *, predicted_payload: dict[str, Any], reference_payload: dict[str, Any]
) -> tuple[float, str, int, int]:
    expected_fields = {
        field["label"]: normalize_field_value(field.get("value"))
        for field in reference_payload.get("fields", [])
        if isinstance(field, dict) and field.get("label")
    }
    predicted_fields = {
        field.get("label"): normalize_field_value(field.get("value"))
        for field in predicted_payload.get("fields", [])
        if isinstance(field, dict) and field.get("label")
    }
    if not expected_fields:
        return 0.0, "No ground-truth fields to compare", 0, 0

    matches = sum(
        1
        for label, expected_value in expected_fields.items()
        if predicted_fields.get(label) == expected_value
    )
    total = len(expected_fields)
    accuracy = matches / total
    return (
        accuracy,
        f"Compared {total} ground-truth fields to model output: {matches} matched",
        matches,
        total,
    )


def compare_to_ground_truth(
    *, model_output: str, ground_truth: Any
) -> dict[str, float | str | int]:
    """Compare model output against annotated ground truth and return accuracy."""
    try:
        predicted_payload = extract_json_payload(model_output)
    except json.JSONDecodeError:
        return {
            "accuracy": 0.0,
            "matched": 0,
            "total": 0,
            "metric": "field_accuracy",
            "comment": "Model output is not valid JSON; cannot compare to ground truth",
        }

    value, comment, matched, total = structured_field_accuracy(
        predicted_payload=predicted_payload,
        reference_payload=ground_truth,
    )
    return {
        "accuracy": value,
        "matched": matched,
        "total": total,
        "metric": "field_accuracy",
        "comment": comment,
    }


def structured_field_f1(
    *, predicted_payload: dict[str, Any], reference_payload: dict[str, Any]
) -> tuple[float, float, float, int, int, int, str]:
    expected_fields = {
        field["label"]: normalize_field_value(field.get("value"))
        for field in reference_payload.get("fields", [])
        if isinstance(field, dict) and field.get("label")
    }
    predicted_fields = {
        field.get("label"): normalize_field_value(field.get("value"))
        for field in predicted_payload.get("fields", [])
        if isinstance(field, dict) and field.get("label")
    }
    expected_pairs = set(expected_fields.items())
    predicted_pairs = set(predicted_fields.items())
    if not expected_pairs and not predicted_pairs:
        return (
            1.0,
            1.0,
            1.0,
            0,
            0,
            0,
            "No fields to compare; both payloads empty",
        )

    true_positives = expected_pairs & predicted_pairs
    false_positives = predicted_pairs - expected_pairs
    false_negatives = expected_pairs - predicted_pairs
    tp = len(true_positives)
    fp = len(false_positives)
    fn = len(false_negatives)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return (
        f1,
        precision,
        recall,
        tp,
        fp,
        fn,
        (
            "Field F1 over (label, value) pairs: "
            f"tp={tp} fp={fp} fn={fn} "
            f"precision={precision:.3f} recall={recall:.3f}"
        ),
    )


def compare_field_f1(
    *, model_output: str, ground_truth: Any
) -> dict[str, float | str | int]:
    """Compare model output against annotated ground truth and return field F1."""
    try:
        predicted_payload = extract_json_payload(model_output)
    except json.JSONDecodeError:
        return {
            "value": 0.0,
            "metric": "field_f1",
            "comment": "Model output is not valid JSON; cannot compare to ground truth",
            "precision": 0.0,
            "recall": 0.0,
            "true_positives": 0,
            "false_positives": 0,
            "false_negatives": 0,
        }

    f1, precision, recall, tp, fp, fn, comment = structured_field_f1(
        predicted_payload=predicted_payload,
        reference_payload=ground_truth if isinstance(ground_truth, dict) else {},
    )
    return {
        "value": f1,
        "metric": "field_f1",
        "comment": comment,
        "precision": precision,
        "recall": recall,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
    }


def levenshtein_distance(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            substitution = previous[j - 1] + (left_char != right_char)
            current.append(min(insertion, deletion, substitution))
        previous = current
    return previous[-1]


def json_to_tree_nodes(
    data: Any,
    path: str = "root",
) -> list[tuple[str, str, int]]:
    """Flatten a JSON object into (parent_path, value_or_key, depth) nodes."""
    nodes: list[tuple[str, str, int]] = []

    def _traverse(obj: Any, current_path: str, depth: int) -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                node_path = f"{current_path}/{key}"
                nodes.append((current_path, str(key), depth))
                _traverse(value, node_path, depth + 1)
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                item_path = f"{current_path}[{idx}]"
                nodes.append((current_path, f"item_{idx}", depth))
                _traverse(item, item_path, depth + 1)
        else:
            val_str = str(obj).strip().lower() if obj is not None else ""
            nodes.append((current_path, val_str, depth))

    _traverse(data, path, 0)
    return nodes


def _ganted_tree_nodes(payload: dict[str, Any]) -> list[tuple[str, str, int]]:
    return json_to_tree_nodes(payload)


def _ganted_distance(
    predicted_payload: dict[str, Any], reference_payload: dict[str, Any]
) -> float:
    pred_nodes = _ganted_tree_nodes(predicted_payload)
    gt_nodes = _ganted_tree_nodes(reference_payload)
    if not pred_nodes and not gt_nodes:
        return 0.0
    max_tree_size = max(len(pred_nodes), len(gt_nodes))
    if max_tree_size == 0:
        return 0.0

    matched_gt: set[int] = set()
    total_edit_cost = 0.0

    for p_path, p_val, p_depth in pred_nodes:
        best_match_idx = -1
        best_cost = float("inf")
        for idx, (g_path, g_val, g_depth) in enumerate(gt_nodes):
            if idx in matched_gt:
                continue
            depth_cost = abs(p_depth - g_depth)
            path_dist = levenshtein_distance(p_path, g_path) / max(
                len(p_path), len(g_path), 1
            )
            val_dist = levenshtein_distance(p_val, g_val) / max(
                len(p_val), len(g_val), 1
            )
            cost = (0.5 * path_dist) + (0.3 * val_dist) + (0.2 * depth_cost)
            if cost < best_cost:
                best_cost = cost
                best_match_idx = idx
        if best_match_idx != -1 and best_cost < 1.0:
            matched_gt.add(best_match_idx)
            total_edit_cost += best_cost
        else:
            total_edit_cost += 1.0

    unmatched_gt_count = len(gt_nodes) - len(matched_gt)
    total_edit_cost += unmatched_gt_count
    return min(1.0, total_edit_cost / max_tree_size)


def ganted_similarity(
    *, predicted_payload: dict[str, Any], reference_payload: dict[str, Any]
) -> float:
    """Return 1 minus greedy-aligned normalized tree-edit distance (higher is better)."""
    return round(1.0 - _ganted_distance(predicted_payload, reference_payload), 4)


def compare_ganted(
    *, model_output: str, ground_truth: Any
) -> dict[str, float | str]:
    """Compare model output against annotated ground truth and return GAnTED similarity."""
    try:
        predicted_payload = extract_json_payload(model_output)
    except json.JSONDecodeError:
        return {
            "value": 0.0,
            "metric": "ganted",
            "comment": "Model output is not valid JSON; cannot compare to ground truth",
        }

    reference_payload = ground_truth if isinstance(ground_truth, dict) else {}
    value = ganted_similarity(
        predicted_payload=predicted_payload,
        reference_payload=reference_payload,
    )
    pred_nodes = len(_ganted_tree_nodes(predicted_payload))
    gt_nodes = len(_ganted_tree_nodes(reference_payload))
    return {
        "value": value,
        "metric": "ganted",
        "comment": (
            "GAnTED similarity over JSON trees: "
            f"pred_nodes={pred_nodes} gt_nodes={gt_nodes}"
        ),
    }
