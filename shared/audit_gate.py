def evaluate_g1(summary):
    reasons = []
    train_counts = {
        path.rsplit("/", 1)[-1]: count
        for path, count in summary["image_files_by_folder"].items()
        if path.startswith("dataset_new/train/")
    }
    expected = {"Closed", "Open", "no_yawn", "yawn"}
    decoded = {label: record["files"] for label, record in summary["train_by_label"].items()}
    if set(train_counts) != expected or train_counts != decoded or summary["unreadable_train"]:
        reasons.append("Train audit does not account for every expected class and image")
    if summary.get("decoded_holdout_images") != 0 or summary.get("training_runs") != 0:
        reasons.append("Holdout must remain unread and training must not run during G1")
    if summary["visual_review"].get("status") != "class mapping supported by sampled grids":
        reasons.append("Visual label mapping has not been checked")
    if set(summary["metadata_only_cv"]) != {"eye", "mouth"}:
        reasons.append("Metadata confounding diagnostic is missing")
    if summary["near_duplicate_train"].get("candidate_groups", 0) < 2:
        reasons.append("Exploratory pseudo-groups are missing")
    coverage = summary["facemesh_train"]
    by_class = coverage.get("by_class", {})
    if coverage["status"] != "measured" or any(
        by_class.get(label, {}).get("images") != decoded.get(label)
        or by_class.get(label, {}).get("roi_ok", 0) <= 0
        for label in ("yawn", "no_yawn")
    ):
        reasons.append("FaceMesh coverage is missing or incomplete for mouth classes")
    return {
        "id": "G1",
        "status": "passed_with_notes" if not reasons else "pending",
        "reasons": reasons,
        "notes": [
            "User approved exploratory pseudo-groups; subject independence is not established",
            "Eye landmark baseline is not applicable; mouth landmark baseline remains required",
            "License unverified and not a gate requirement for this local session",
            "No cross-dataset external evaluation",
        ],
    }
