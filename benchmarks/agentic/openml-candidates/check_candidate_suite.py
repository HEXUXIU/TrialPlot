"""Verify a checked-in inventory against separately cached official OpenML metadata."""
import argparse
import json
from pathlib import Path


def check(spec, cache):
    def load(filename, key):
        return json.loads((cache / filename).read_text())[key]

    if (spec.get("status") != "screened-candidates-not-eligible-or-frozen"
            or type(spec.get("suite_id")) is not int or not spec.get("tasks")
            or spec.get("proposed_outer_folds") != [0, 1, 2]):
        raise ValueError("expected a nonempty candidate inventory and the declared pilot folds")
    suite = load(f"suite{spec['suite_id']}.json", "study")
    if int(suite["id"]) != spec["suite_id"]:
        raise ValueError("incorrect suite")
    ids = {int(t) for t in suite["tasks"]["task_id"]}
    tasks, datasets, roles = set(), set(), {}
    for row in spec["tasks"]:
        task, ds, family, role = (row[k] for k in ("task_id", "dataset_id", "family", "role"))
        if (type(task) is not int or type(ds) is not int or not isinstance(family, str) or not family.strip()
                or task not in ids or task in tasks or ds in datasets
                or role not in {"dev", "candidate"} or roles.get(family, role) != role):
            raise ValueError(f"invalid task, dataset or family assignment: {task}")
        tasks.add(task)
        datasets.add(ds)
        roles[family] = role
        official = load(f"task-{task}.json", "task")
        data = load(f"data-{ds}.json", "data_set_description")
        inputs = {i["name"]: i for i in official["input"]}
        source = inputs["source_data"]["data_set"]
        cv = inputs["estimation_procedure"]["estimation_procedure"]
        cv_params = {r["name"]: r.get("value") for r in cv["parameter"]}
        actual = (int(official["task_type_id"]), int(official["task_id"]), int(source["data_set_id"]),
                  int(data["id"]), int(data["version"]), data["name"], source["target_feature"],
                  cv["type"], int(cv_params["number_folds"]), data.get("licence"),
                  data["url"], data["md5_checksum"], cv["data_splits_url"])
        expected = (1, task, ds, ds, row["version"], row["name"], row["target"],
                    "crossvalidation", 10, row["declared_license"], row["data_url"],
                    row["data_md5"], row["splits_url"])
        if actual != expected:
            raise ValueError(f"official metadata differs for task {task}")
    if set(roles.values()) != {"dev", "candidate"}:
        raise ValueError("need separate development and candidate roles")
    return len(tasks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inventory", type=Path)
    ap.add_argument("metadata_cache", type=Path)
    ns = ap.parse_args()
    try:
        n = check(json.loads(ns.inventory.read_text()), ns.metadata_cache)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        ap.exit(1, f"check failed: {exc}\n")
    print(f"{n} task metadata records verified; datasets and split payloads not validated")
