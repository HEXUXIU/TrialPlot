from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .csv_header import read_csv_header
from .options import CATALOG_DESCRIPTIONS, ESTIMATORS, STRATEGIES


def _read_plan(path):
    with path.open("rb") as handle:
        raw = handle.read(4097)
    if len(raw) > 4096:
        raise ValueError("plan exceeds 4096 bytes")

    def unique_fields(pairs):
        fields = {}
        for key, value in pairs:
            if key in fields:
                raise ValueError("plan repeats a field; keep one dataset and one strategy")
            fields[key] = value
        return fields

    try:
        plan = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise ValueError("plan must be a UTF-8 JSON object with dataset and strategy") from None
    if not isinstance(plan, dict) or set(plan) != {"dataset", "strategy"}:
        raise ValueError("plan must contain exactly dataset and strategy")
    if (not isinstance(plan["dataset"], str) or plan["dataset"] not in CATALOG_DESCRIPTIONS
            or plan["strategy"] not in STRATEGIES):
        raise ValueError("invalid catalog dataset or strategy in plan")
    return plan


def main():
    p = argparse.ArgumentParser(prog="agentic-automl")
    sub = p.add_subparsers(dest="command", required=True)
    doctor=sub.add_parser("doctor",help="check local setup without training, installing or using the network")
    doctor.add_argument("--language",choices=("en","zh"),default="en")
    doctor.add_argument("--require-images",action="store_true")
    doctor.add_argument("--discussion-backend",type=Path)
    doctor.add_argument("--discussion-model",type=Path)
    web=sub.add_parser("desk",help="open the local browser research desk")
    web.add_argument("--state-file",type=Path,required=True)
    web.add_argument("--port",type=int,default=0,help="fixed loopback only, default available port")
    web.add_argument("--discussion-backend",type=Path,help="optional trusted local llama-completion")
    web.add_argument("--discussion-model",type=Path,help="optional local Qwen3 GGUF")
    web.add_argument("--trust-local-discussion",action="store_true",help="explicitly trust these local discussion files")
    web.add_argument("--discussion-threads",type=int,default=2)
    sub.add_parser("catalog", help="list registered benchmark datasets")
    sub.add_parser("public-data-candidates",help="list reviewed public data sources and answer choices without downloading")
    uci_catalog=sub.add_parser("fetch-uci-catalog",help="retrieve only the fixed public UCI dataset-name directory")
    uci_catalog.add_argument("--allow-public-metadata",action="store_true",required=True)
    uci_catalog.add_argument("--output",type=Path,required=True)
    uci_search=sub.add_parser("search-uci-catalog",help="search downloaded public dataset names locally, not a verified data-source choice")
    uci_search.add_argument("--catalog",type=Path,required=True)
    uci_search.add_argument("--query",required=True)
    uci_search.add_argument("--limit",type=int,default=10)
    uci_suggest=sub.add_parser("suggest-uci-search",help="local model proposes search words and searches saved public dataset names")
    uci_suggest.add_argument("--catalog",type=Path,required=True)
    uci_suggest.add_argument("--goal",required=True)
    uci_suggest.add_argument("--backend",type=Path,required=True)
    uci_suggest.add_argument("--model",type=Path,required=True)
    uci_suggest.add_argument("--trust-local-backend",action="store_true",required=True)
    uci_suggest.add_argument("--limit",type=int,default=10)
    uci_suggest.add_argument("--include-partial",action="store_true",help="separately show possible title-word overlaps; may be unrelated")
    uci_build=sub.add_parser("build-uci-title-index",help="explicitly build an offline semantic index of already saved public dataset titles")
    uci_build.add_argument("--catalog",type=Path,required=True)
    uci_build.add_argument("--expected-catalog-sha256",required=True)
    uci_build.add_argument("--output",type=Path,required=True)
    uci_build.add_argument("--backend",type=Path,required=True)
    uci_build.add_argument("--model",type=Path,required=True)
    uci_build.add_argument("--trust-local-backend",action="store_true",required=True)
    uci_build.add_argument("--threads",type=int,choices=(1,2,4,8),default=2)
    uci_check_index=sub.add_parser("check-uci-title-index",help="verify reviewed title index and catalog without loading the model")
    uci_check_index.add_argument("--catalog",type=Path,required=True)
    uci_check_index.add_argument("--index",type=Path,required=True)
    uci_check_index.add_argument("--expected-index-manifest-sha256",required=True)
    uci_semantic=sub.add_parser("search-uci-title-index",help="find possible public dataset titles from an original idea using a trusted local model")
    uci_semantic.add_argument("--catalog",type=Path,required=True)
    uci_semantic.add_argument("--index",type=Path,required=True)
    uci_semantic.add_argument("--expected-index-manifest-sha256",required=True)
    uci_semantic.add_argument("--backend",type=Path,required=True)
    uci_semantic.add_argument("--model",type=Path,required=True)
    uci_semantic.add_argument("--goal",required=True)
    uci_semantic.add_argument("--trust-local-backend",action="store_true",required=True)
    uci_semantic.add_argument("--limit",type=int,default=5)
    uci_detail=sub.add_parser("inspect-uci-metadata",help="retrieve metadata only for one selected public dataset ID")
    uci_detail.add_argument("--catalog",type=Path,required=True)
    uci_detail.add_argument("--id",type=int,required=True)
    uci_detail.add_argument("--expected-catalog-sha256",required=True)
    uci_detail.add_argument("--allow-public-metadata",action="store_true",required=True)
    public_suggest=sub.add_parser("suggest-public-source",help="local model proposes one reviewed source or defers; no download or training")
    public_suggest.add_argument("--goal",required=True)
    public_suggest.add_argument("--backend",type=Path,required=True)
    public_suggest.add_argument("--model",type=Path,required=True)
    public_suggest.add_argument("--trust-local-backend",action="store_true",required=True)
    review_source=sub.add_parser("draft-source-review",help="discuss source suitability one question at a time without acquiring data")
    review_source.add_argument("--goal",required=True)
    review_source.add_argument("--source",required=True)
    review_source.add_argument("--target",required=True)
    from .source_review import CHOICES
    for axis in ("inputs","answer","evaluation"):
        review_source.add_argument("--"+axis,choices=CHOICES,default="unknown")
    review_source.add_argument("--language",choices=("en","zh"),default="en")
    prep_review=sub.add_parser("prepare-reviewed-public-data",help="prepare the candidate in an explicitly confirmed source review")
    prep_review.add_argument("--review",type=Path,required=True)
    prep_review.add_argument("--confirmed-review-sha256",required=True)
    prep_review.add_argument("--output",type=Path,required=True)
    review_access=prep_review.add_mutually_exclusive_group(required=True)
    review_access.add_argument("--allow-public-data",action="store_true")
    review_access.add_argument("--source-file",type=Path)
    desk_prepare=sub.add_parser("prepare-desk-public-data",help="prepare only the explicitly confirmed current local desk's source")
    desk_prepare.add_argument("--state-file",type=Path,required=True)
    desk_prepare.add_argument("--confirmed-revision",required=True)
    desk_prepare.add_argument("--confirmed-source-revision",required=True)
    desk_prepare.add_argument("--output",type=Path,required=True)
    desk_access=desk_prepare.add_mutually_exclusive_group(required=True)
    desk_access.add_argument("--allow-public-data",action="store_true")
    desk_access.add_argument("--source-file",type=Path)
    public=sub.add_parser("prepare-public-data",help="prepare one explicitly reviewed public dataset as a local CSV")
    public.add_argument("--source",required=True)
    public.add_argument("--target",required=True)
    public.add_argument("--confirmed-candidate-sha256",required=True)
    public.add_argument("--output",type=Path,required=True)
    access=public.add_mutually_exclusive_group(required=True)
    access.add_argument("--allow-public-data",action="store_true")
    access.add_argument("--source-file",type=Path)
    pub_check=sub.add_parser("check-public-bundle",help="verify fixed source candidate and exact prepared public CSV without fitting")
    pub_check.add_argument("--bundle",type=Path,required=True)
    desk_trial=sub.add_parser("draft-desk-trial",help="unified read-only trial proposal for the current reviewed public source")
    desk_trial.add_argument("--state-file",type=Path,required=True)
    desk_trial.add_argument("--expected-revision",required=True)
    desk_trial.add_argument("--expected-source-revision",required=True)
    desk_trial.add_argument("--bundle",type=Path,required=True)
    desk_trial.add_argument("--output",type=Path,required=True)
    desk_trial.add_argument("--budget",type=int)
    desk_trial.add_argument("--seed",type=int)
    desk_trial.add_argument("--validation-start")
    desk_trial.add_argument("--review-start")
    desk_lags=desk_trial.add_mutually_exclusive_group()
    desk_lags.add_argument("--lag-step",type=int,action="append")
    desk_lags.add_argument("--calendar-only",action="store_true")
    desk_trial.add_argument("--use-all-eligible-history",action="store_true")
    desk_trial_check=sub.add_parser("check-desk-trial",help="verify exact saved proposal and both current revisions without fitting")
    desk_trial_check.add_argument("--state-file",type=Path,required=True)
    desk_trial_check.add_argument("--draft",type=Path,required=True)
    desk_run=sub.add_parser("run-desk-trial",help="run the exact separately confirmed current desk proposal once")
    desk_run.add_argument("--state-file",type=Path,required=True)
    desk_run.add_argument("--draft",type=Path,required=True)
    desk_run.add_argument("--confirmed-draft-sha256",required=True)
    pub_forecast=sub.add_parser("draft-public-forecast",help="draft a reviewed rolling forecast from a verified public series")
    pub_forecast.add_argument("--bundle",type=Path,required=True)
    pub_forecast.add_argument("--goal",required=True)
    pub_forecast.add_argument("--output",type=Path,required=True)
    pub_forecast.add_argument("--validation-start",required=True)
    pub_forecast.add_argument("--review-start",required=True)
    pub_forecast_lags=pub_forecast.add_mutually_exclusive_group(required=True)
    pub_forecast_lags.add_argument("--lag-step",type=int,action="append",help="exact earlier time-step count; repeat")
    pub_forecast_lags.add_argument("--calendar-only",action="store_true",help="explicitly choose no earlier observed answers")
    pub_forecast.add_argument("--use-all-eligible-history",action="store_true",required=True)
    pub_forecast_run=sub.add_parser("run-public-forecast",help="run a separately confirmed reviewed public forecast")
    pub_forecast_run.add_argument("--bundle",type=Path,required=True)
    pub_forecast_run.add_argument("--draft",type=Path,required=True)
    pub_forecast_run.add_argument("--confirmed-draft-sha256",required=True)
    pub_draft=sub.add_parser("draft-public-trial",help="draft a separate reviewed training plan for a verified public source")
    pub_draft.add_argument("--bundle",type=Path,required=True)
    pub_draft.add_argument("--goal",required=True)
    pub_draft.add_argument("--budget",type=int,required=True)
    pub_draft.add_argument("--output",type=Path,required=True)
    pub_draft.add_argument("--seed",type=int,default=17)
    pub_run=sub.add_parser("run-public-trial",help="train from a separately confirmed exact public trial draft")
    pub_run.add_argument("--bundle",type=Path,required=True)
    pub_run.add_argument("--draft",type=Path,required=True)
    pub_run.add_argument("--confirmed-draft-sha256",required=True)
    from .intent import ANSWER_KINDS,INPUT_KINDS,HORIZONS,PAST,AUDIO_SCOPES,NUMERIC_ANSWERS
    intent=sub.add_parser("draft-intent",help="review proposed goal dimensions before using any data or training")
    intent.add_argument("--goal",required=True,help="person's original idea, may contain private text")
    intent.add_argument("--answer-kind",choices=ANSWER_KINDS,default="unknown")
    intent.add_argument("--input-kind",choices=INPUT_KINDS,default="unknown")
    intent.add_argument("--forecast-horizon",choices=HORIZONS,default="unknown")
    intent.add_argument("--past-observations",choices=PAST,default="unknown")
    intent.add_argument("--audio-scope",choices=AUDIO_SCOPES,default="unknown")
    intent.add_argument("--numeric-answers",choices=NUMERIC_ANSWERS,default="unknown")
    intent.add_argument("--language",choices=("en","zh"),default="en")
    intent.add_argument("--pause",action="store_true",help="record a paused idea without asking another question")
    discussion=sub.add_parser("discuss-local",help="optional local Qwen3 discussion suggestion; never chooses or starts a task")
    discussion.add_argument("--intent-draft",type=Path,required=True)
    discussion.add_argument("--backend",type=Path,required=True,help="trusted local llama-completion executable")
    discussion.add_argument("--model",type=Path,required=True,help="local Qwen3 GGUF checkpoint")
    discussion.add_argument("--trust-local-backend",action="store_true",required=True)
    discussion.add_argument("--language",choices=("en","zh"),default="en")
    catalog_plan=sub.add_parser("propose-local-catalog",help="experimental local strategy proposal for an explicitly selected offline dataset")
    from .options import OFFLINE_DATASETS
    catalog_plan.add_argument("--goal",required=True)
    catalog_plan.add_argument("--dataset",choices=OFFLINE_DATASETS,required=True)
    catalog_plan.add_argument("--backend",type=Path,required=True)
    catalog_plan.add_argument("--model",type=Path,required=True)
    catalog_plan.add_argument("--trust-local-backend",action="store_true",required=True)
    handoff=sub.add_parser("prepare-handoff",help="review an idea snapshot and check its intended local environment only after confirmation")
    handoff.add_argument("--intent-draft",type=Path,required=True)
    handoff.add_argument("--confirmed-intent-sha256",help="exact draft byte fingerprint after the person reviews it; not training permission")
    handoff.add_argument("--language",choices=("en","zh"),default="en")
    revision=sub.add_parser("record-intent-revision",help="record the current reviewed-draft candidate in a local idea state")
    revision.add_argument("--state-file",type=Path,required=True)
    revision.add_argument("--intent-draft",type=Path,required=True)
    change=revision.add_mutually_exclusive_group(required=True)
    change.add_argument("--create",action="store_true",help="create a new local idea state; never overwrite")
    change.add_argument("--expected-revision",help="current revision before replacing the draft")
    desk_save=sub.add_parser("save-desk",help="explicitly save the full current idea locally so it can be reopened later")
    desk_save.add_argument("--state-file",type=Path,required=True)
    desk_save.add_argument("--intent-draft",type=Path,required=True)
    desk_change=desk_save.add_mutually_exclusive_group(required=True)
    desk_change.add_argument("--create",action="store_true")
    desk_change.add_argument("--expected-revision")
    desk_open=sub.add_parser("open-desk",help="resume the saved local idea without its original draft file or starting any work")
    desk_open.add_argument("--state-file",type=Path,required=True)
    desk_open.add_argument("--confirmed-revision",help="exact reviewed revision; only run a read-only environment check")
    desk_open.add_argument("--language",choices=("en","zh"),default="en")
    desk_source=sub.add_parser("save-desk-source",help="save one explicitly chosen public-source discussion on the current local desk")
    desk_source.add_argument("--state-file",type=Path,required=True)
    desk_source.add_argument("--expected-revision",required=True)
    desk_source.add_argument("--expected-source-revision")
    desk_source.add_argument("--expected-private-revision",help="explicitly supersede the current local CSV discussion")
    desk_source.add_argument("--source",required=True)
    desk_source.add_argument("--target",required=True)
    for axis in ("inputs","answer","evaluation"):
        desk_source.add_argument("--"+axis,choices=("yes","no","unknown"))
    desk_source.add_argument("--language",choices=("en","zh"),default="en")
    current=sub.add_parser("prepare-current-handoff",help="check only the current idea revision after actual owner review")
    current.add_argument("--state-file",type=Path,required=True)
    current.add_argument("--intent-draft",type=Path,required=True)
    current.add_argument("--confirmed-revision",help="current revision token after the person reviews it; not training permission")
    current.add_argument("--language",choices=("en","zh"),default="en")
    c = sub.add_parser("check-csv", help="validate a local training CSV without fitting",
                       description="Check data and split sizes before training. Pass an explicit --budget "
                                   "to run; the default of 400 may exceed this file's training pool.")
    c.add_argument("--csv", type=Path, required=True)
    modes = c.add_mutually_exclusive_group()
    modes.add_argument("--header-only", action="store_true", help="show only the ordered local CSV header")
    modes.add_argument("--group-summary", action="store_true",
                       help="count groups and answer coverage without attempting a split")
    modes.add_argument("--answer-summary", action="store_true",
                       help="explicitly show local answer names and distinct-input counts without splitting")
    modes.add_argument("--blank-column", metavar="COLUMN",
                       help="count empty or whitespace-only cells in one named column")
    c.add_argument("--also-count-marker", metavar="TEXT",
                   help="also count cells equal to a named text marker; requires --blank-column")
    c.add_argument("--target", help="label column for full checks (default: target)")
    c.add_argument("--seed", type=int, help="split seed for full checks (default: 17)")
    c.add_argument("--group-column", help="keep matching CSV group IDs together; exclude this column from features")
    time_check = sub.add_parser("check-table-time", help="check an explicitly ordered chronological classification table without fitting")
    time_draft = sub.add_parser("draft-table-time", help="prepare a chronological classification proposal from a reviewed audit")
    for parser in (time_check, time_draft):
        parser.add_argument("--csv", type=Path, required=True)
        parser.add_argument("--target", required=True)
        parser.add_argument("--feature-column", action="append", required=True)
        parser.add_argument("--batch-column", required=True)
        parser.add_argument("--batch", action="append", required=True, help="batch value; repeat in confirmed earliest-to-latest order")
        parser.add_argument("--group-column", help="optional same-specimen column, excluded from measurements")
    time_draft.add_argument("--audit", type=Path, required=True)
    time_draft.add_argument("--fit-history", choices=("all","latest"), required=True)
    time_draft.add_argument("--fit-per-category", type=int, required=True)
    time_draft.add_argument("--validation-per-category", type=int, required=True)
    time_draft.add_argument("--seed", type=int, default=17)
    time_run = sub.add_parser("run-table-time", help="train from an explicitly confirmed chronological classification draft")
    time_run.add_argument("--csv", type=Path, required=True)
    time_run.add_argument("--draft", type=Path, required=True)
    time_run.add_argument("--output", type=Path, required=True)
    time_run.add_argument("--confirm-draft", action="store_true", required=True)
    time_predict = sub.add_parser("predict-table-time", help="predict new measurements with a trusted local chronological classifier")
    time_predict.add_argument("--csv", type=Path, required=True)
    time_predict.add_argument("--bundle", type=Path, required=True)
    time_predict.add_argument("--trust-local-model", action="store_true", required=True)
    later = sub.add_parser("check-table-time-model", help="score a trusted fixed classifier on one explicitly later batch")
    later.add_argument("--bundle", type=Path, required=True)
    later.add_argument("--original", type=Path, required=True)
    later.add_argument("--csv", type=Path, required=True)
    later.add_argument("--later-batch", required=True, help="distinct batch value confirmed by owner to occur after all original batches")
    later.add_argument("--trust-local-model", action="store_true", required=True)
    numeric = sub.add_parser("check-numeric-target", help="draft a separate numerical prediction split without training")
    numeric.add_argument("--csv", type=Path, required=True)
    numeric.add_argument("--target", required=True, help="one finite numeric answer column to predict")
    numeric.add_argument("--feature-column", action="append", required=True, help="explicit measurement column; repeat")
    numeric.add_argument("--group-column", help="keep same sample or configuration together")
    numeric.add_argument("--seed", type=int, default=17)
    numeric.add_argument("--acquisition",choices=("uniform","representative"),default="uniform",
                         help="explicit choice of training records; representative clusters measurements, not answers")
    numeric.add_argument("--keep-repeated-measurements", action="store_true",
                         help="explicitly preserve every measurement and keep linked records together")
    numeric.add_argument("--max-mean-absolute-error", type=float,
                         help="optional agreed maximum average absolute review error, in the answer's units")
    numeric.add_argument("--max-absolute-error", type=float,
                         help="optional agreed maximum individual absolute review error, in the answer's units")
    measurements = sub.add_parser("plan-numeric-measurements", help="reserve fitting, selection and review answers before measurements are recorded")
    measurements.add_argument("--csv",type=Path,required=True)
    measurements.add_argument("--target",required=True,help="blank numerical answer column")
    measurements.add_argument("--feature-column",action="append",required=True)
    measurements.add_argument("--group-column")
    measurements.add_argument("--seed",type=int,default=17)
    measurements.add_argument("--fit-answers",type=int,required=True)
    measurements.add_argument("--validation-answers",type=int,required=True)
    measurements.add_argument("--review-answers",type=int,required=True)
    measurements.add_argument("--acquisition",choices=("uniform","representative"),required=True)
    measurements.add_argument("--max-mean-absolute-error",type=float,help="optional agreed mean absolute review error limit")
    measurements.add_argument("--max-absolute-error",type=float,help="optional agreed maximum individual absolute review error limit")
    supplement = sub.add_parser("plan-numeric-supplement",help="reserve new numerical measurements when existing answers are for fitting only; no training")
    supplement.add_argument("--csv",type=Path,required=True)
    supplement.add_argument("--target",required=True)
    supplement.add_argument("--feature-column",action="append",required=True)
    supplement.add_argument("--group-column")
    supplement.add_argument("--seed",type=int,default=17)
    supplement.add_argument("--fit-new-answers",type=int,required=True)
    supplement.add_argument("--validation-new-answers",type=int,required=True)
    supplement.add_argument("--review-new-answers",type=int,required=True)
    supplement.add_argument("--use-existing-for-fit",action="store_true",required=True)
    supplement_check = sub.add_parser("check-numeric-supplement-answers",help="check new answers without changing existing answers or training")
    supplement_check.add_argument("--original",type=Path,required=True,help="original mixed answer CSV")
    supplement_check.add_argument("--answered",type=Path,required=True,help="separate copy with requested new answers")
    supplement_check.add_argument("--plan",type=Path,required=True)
    supplement_run = sub.add_parser("run-numeric-supplement",help="fit using the reviewed old and new answers with separate new selection and review")
    supplement_run.add_argument("--original",type=Path,required=True)
    supplement_run.add_argument("--answered",type=Path,required=True)
    supplement_run.add_argument("--plan",type=Path,required=True)
    supplement_run.add_argument("--confirmed-plan-sha256",required=True)
    supplement_run.add_argument("--confirmed-answered-sha256",required=True)
    supplement_run.add_argument("--output",type=Path,required=True)
    supplement_sheet = sub.add_parser("export-numeric-supplement-sheet",help="export only new requested measurements")
    supplement_sheet.add_argument("--original",type=Path,required=True)
    supplement_sheet.add_argument("--plan",type=Path,required=True)
    supplement_sheet.add_argument("--confirmed-plan-sha256",required=True)
    supplement_sheet.add_argument("--output",type=Path,required=True)
    supplemental_import = sub.add_parser("import-numeric-supplement-sheet",help="merge compatible new worksheet answers without training")
    supplemental_import.add_argument("--original",type=Path,required=True)
    supplemental_import.add_argument("--plan",type=Path,required=True)
    supplemental_import.add_argument("--sheet",type=Path,action="append",required=True)
    supplemental_import.add_argument("--confirmed-plan-sha256",required=True)
    supplemental_import.add_argument("--output",type=Path,required=True)
    sheet = sub.add_parser("export-numeric-measurement-sheet",help="export only the planned measurements to a new local worksheet")
    sheet.add_argument("--candidate",type=Path,required=True)
    sheet.add_argument("--plan",type=Path,required=True)
    sheet.add_argument("--confirmed-plan-sha256",required=True)
    sheet.add_argument("--output",type=Path,required=True,help="new local worksheet folder")
    filled_sheet = sub.add_parser("import-numeric-measurement-sheet",help="check a filled worksheet and restore answers into a new local copy")
    filled_sheet.add_argument("--candidate",type=Path,required=True)
    filled_sheet.add_argument("--plan",type=Path,required=True)
    filled_sheet.add_argument("--sheet",type=Path,action="append",required=True,help="filled worksheet (repeat up to eight times to combine compatible copies)")
    filled_sheet.add_argument("--confirmed-plan-sha256",required=True)
    filled_sheet.add_argument("--output",type=Path,required=True,help="new local answer-copy folder")
    measured = sub.add_parser("check-numeric-measurement-answers", help="check a completed or partial copy against the original numerical measurement plan")
    measured.add_argument("--candidate",type=Path,required=True,help="original wholly unanswered candidate CSV")
    measured.add_argument("--answered",type=Path,required=True,help="separate copy containing only requested numerical answers")
    measured.add_argument("--plan",type=Path,required=True)
    measured_run = sub.add_parser("run-numeric-measurements", help="train from all explicitly confirmed planned numerical answers")
    measured_run.add_argument("--candidate",type=Path,required=True)
    measured_run.add_argument("--answered",type=Path,required=True)
    measured_run.add_argument("--plan",type=Path,required=True)
    measured_run.add_argument("--confirmed-plan-sha256",required=True,help="fingerprint from the reviewed answer check")
    measured_run.add_argument("--confirmed-answered-sha256",required=True,help="fingerprint from the reviewed answer check")
    measured_run.add_argument("--output",type=Path,required=True,help="new local output folder")
    coverage = sub.add_parser("check-numeric-answer-coverage", help="count known and blank numerical answers without splitting or fitting")
    coverage.add_argument("--csv",type=Path,required=True)
    coverage.add_argument("--target",required=True)
    coverage.add_argument("--feature-column",action="append",required=True)
    coverage.add_argument("--group-column")
    coverage.add_argument("--locate",action="store_true",help="show at most twenty record locations per category")
    repeats = sub.add_parser("check-numeric-repeats", help="inspect repeated inputs and observed error lower bounds without training")
    repeats.add_argument("--csv", type=Path, required=True)
    repeats.add_argument("--target", required=True, help="one numerical answer column")
    repeats.add_argument("--feature-column", action="append", required=True, help="measurement column; repeat")
    repeats.add_argument("--max-mean-absolute-error", type=float, help="optional proposed average absolute error")
    repeats.add_argument("--max-absolute-error", type=float, help="optional proposed largest absolute error")
    repeats.add_argument("--locate", action="store_true", help="explicitly include anonymous repeated-record positions, not values")
    audio_check = sub.add_parser("check-audio-data", help="check local recording paths and known categories without training")
    audio_check.add_argument("--csv", type=Path, required=True)
    audio_check.add_argument("--root", type=Path, required=True)
    audio_check.add_argument("--audio-column", required=True)
    audio_check.add_argument("--target", required=True)
    audio_check.add_argument("--source-column")
    audio_check.add_argument("--validation-source")
    audio_check.add_argument("--review-source")
    audio_draft = sub.add_parser("draft-audio", help="prepare a recording classification proposal from a reviewed audit")
    audio_draft.add_argument("--csv", type=Path, required=True)
    audio_draft.add_argument("--root", type=Path, required=True)
    audio_draft.add_argument("--audit", type=Path, required=True)
    audio_draft.add_argument("--fit-per-category", type=int, required=True)
    audio_draft.add_argument("--validation-per-category", type=int, required=True)
    audio_draft.add_argument("--fit-balance", choices=("category","category-and-source"), required=True)
    audio_draft.add_argument("--recipe-menu", choices=("compact","compare"), required=True)
    audio_draft.add_argument("--seed", type=int, default=17)
    audio_run = sub.add_parser("run-audio", help="train from an explicitly confirmed recording classification draft")
    audio_run.add_argument("--csv", type=Path, required=True)
    audio_run.add_argument("--root", type=Path, required=True)
    audio_run.add_argument("--draft", type=Path, required=True)
    audio_run.add_argument("--output", type=Path, required=True)
    audio_run.add_argument("--confirm-draft", action="store_true", required=True)
    audio_predict = sub.add_parser("predict-audio", help="predict categories of local recordings with a trusted saved model")
    audio_predict.add_argument("--csv", type=Path, required=True)
    audio_predict.add_argument("--root", type=Path, required=True)
    audio_predict.add_argument("--bundle", type=Path, required=True)
    audio_predict.add_argument("--trust-local-model", action="store_true", required=True)
    audio_review = sub.add_parser("check-audio-model", help="review a trusted recording model on distinct named recording sources")
    audio_review.add_argument("--bundle", type=Path, required=True)
    audio_review.add_argument("--original", type=Path, required=True)
    audio_review.add_argument("--original-root", type=Path, required=True)
    audio_review.add_argument("--csv", type=Path, required=True)
    audio_review.add_argument("--root", type=Path, required=True)
    audio_review.add_argument("--trust-local-model", action="store_true", required=True)
    image_check = sub.add_parser("check-image-data", help="check local image paths, answers and repeated pixels without training")
    image_check.add_argument("--csv", type=Path, required=True)
    image_check.add_argument("--root", type=Path, required=True, help="chosen local image folder")
    image_check.add_argument("--image-column", required=True)
    image_check.add_argument("--target", required=True)
    image_check.add_argument("--source-column")
    image_check.add_argument("--review-source")
    image_draft = sub.add_parser("draft-image", help="prepare a fixed-grid image trial from a reviewed audit")
    image_draft.add_argument("--csv", type=Path, required=True)
    image_draft.add_argument("--root", type=Path, required=True)
    image_draft.add_argument("--audit", type=Path, required=True)
    image_draft.add_argument("--image-view", choices=("original-gray","original-rgb"), required=True)
    image_draft.add_argument("--fit-square", type=int, choices=(28,32,64), help="explicitly fit the whole image within a square; shrink only, neutral gray padding, no crop")
    image_draft.add_argument("--feature-view", choices=("shape","pixels-and-shape","color-distribution","color-and-texture"), help="optional: shape discards color; color distributions discard spatial detail; default keeps existing pixel recipes")
    image_draft.add_argument("--validation-per-category", type=int, required=True)
    image_draft.add_argument("--review-per-category", type=int)
    image_draft.add_argument("--seed", type=int, default=17)
    image_draft.add_argument("--one-per-pixel-group", action="store_true")
    image_draft.add_argument("--exclude-cross-source-repeats", action="store_true")
    image_run = sub.add_parser("run-image", help="train a local image classifier from a reviewed draft")
    image_run.add_argument("--csv", type=Path, required=True)
    image_run.add_argument("--root", type=Path, required=True)
    image_run.add_argument("--draft", type=Path, required=True)
    image_run.add_argument("--output", type=Path, required=True)
    image_run.add_argument("--training-per-category", type=int, required=True)
    image_predict = sub.add_parser("predict-image", help="predict new images with a trusted local model")
    image_predict.add_argument("--csv", type=Path, required=True)
    image_predict.add_argument("--root", type=Path, required=True)
    image_predict.add_argument("--bundle", type=Path, required=True)
    image_predict.add_argument("--trust-local-model", action="store_true", required=True)
    image_review = sub.add_parser("check-image-model", help="check a trusted image model on new recorded answers")
    image_review.add_argument("--bundle", type=Path, required=True)
    image_review.add_argument("--original", type=Path, required=True)
    image_review.add_argument("--original-root", type=Path, required=True)
    image_review.add_argument("--csv", type=Path, required=True)
    image_review.add_argument("--root", type=Path, required=True)
    image_review.add_argument("--trust-local-model", action="store_true", required=True)
    text_check = sub.add_parser("check-text-data", help="audit text, answers and possible source overlap without training")
    text_check.add_argument("--csv", type=Path, required=True)
    text_check.add_argument("--text-column", required=True)
    text_check.add_argument("--target", required=True)
    text_check.add_argument("--text-policy", choices=("verbatim","normalized"), required=True)
    text_check.add_argument("--source-column")
    text_check.add_argument("--review-source", help="explicit source value to reserve for later review")
    text_draft = sub.add_parser("draft-text", help="prepare a text trial from a reviewed audit without training")
    text_draft.add_argument("--csv", type=Path, required=True)
    text_draft.add_argument("--audit", type=Path, required=True)
    text_draft.add_argument("--validation-per-category",type=int,required=True)
    text_draft.add_argument("--review-per-category",type=int,help="explicit same-table review size if no source is reserved")
    text_draft.add_argument("--seed",type=int,default=17)
    text_draft.add_argument("--one-per-normalized-group",action="store_true")
    text_draft.add_argument("--exclude-cross-source-repeats",action="store_true")
    text_run = sub.add_parser("run-text", help="train a local text classifier from a reviewed draft")
    text_run.add_argument("--csv", type=Path, required=True)
    text_run.add_argument("--draft", type=Path, required=True)
    text_run.add_argument("--output", type=Path, required=True)
    text_run.add_argument("--training-per-category", type=int, required=True)
    text_predict = sub.add_parser("predict-text", help="predict new texts using a trusted local bundle")
    text_predict.add_argument("--csv", type=Path, required=True)
    text_predict.add_argument("--bundle", type=Path, required=True)
    text_predict.add_argument("--trust-local-model", action="store_true", required=True)
    text_review = sub.add_parser("check-text-model", help="check a trusted text model on new recorded answers")
    text_review.add_argument("--bundle", type=Path, required=True)
    text_review.add_argument("--original", type=Path, required=True, help="original complete audited CSV")
    text_review.add_argument("--csv", type=Path, required=True, help="new labelled text records")
    text_review.add_argument("--trust-local-model", action="store_true", required=True)
    forecast = sub.add_parser("check-forecast-data", help="audit a timestamp grid and exact past answers without training")
    forecast.add_argument("--csv", type=Path, required=True)
    forecast.add_argument("--time-column", required=True)
    forecast.add_argument("--target", required=True)
    forecast.add_argument("--time-basis", choices=("utc", "local-label"), required=True)
    forecast.add_argument("--step-minutes", type=int, required=True)
    forecast.add_argument("--validation-start", required=True)
    forecast.add_argument("--review-start", required=True)
    forecast.add_argument("--lag-step", type=int, action="append", default=[], help="exact previous time-step count; repeat")
    forecast_run = sub.add_parser("run-forecast", help="train a rolling one-step forecast from a reviewed audit")
    forecast_run.add_argument("--csv", type=Path, required=True)
    forecast_run.add_argument("--audit", type=Path, required=True)
    forecast_run.add_argument("--output", type=Path, required=True)
    forecast_run.add_argument("--use-all-eligible-history", action="store_true", required=True)
    forecast_predict = sub.add_parser("predict-forecast", help="predict a single later time using trusted model and actual past answers")
    forecast_predict.add_argument("--bundle", type=Path, required=True)
    forecast_predict.add_argument("--at", required=True)
    forecast_predict.add_argument("--history", type=Path)
    forecast_predict.add_argument("--trust-local-model", action="store_true", required=True)
    forecast_check = sub.add_parser("check-forecast-model", help="check a trusted rolling model on later recorded answers")
    forecast_check.add_argument("--bundle", type=Path, required=True)
    forecast_check.add_argument("--original", type=Path, required=True, help="original complete audited CSV")
    forecast_check.add_argument("--csv", type=Path, required=True, help="only later recorded answers on the saved grid")
    forecast_check.add_argument("--trust-local-model", action="store_true", required=True)
    numeric_run = sub.add_parser("run-numeric", help="explicitly train a single numerical target from a reviewed draft")
    numeric_run.add_argument("--csv", type=Path, required=True)
    numeric_run.add_argument("--draft", type=Path, required=True, help="saved check-numeric-target JSON")
    numeric_run.add_argument("--budget", type=int, required=True, help="acquired training records")
    numeric_run.add_argument("--output", type=Path, required=True, help="new numeric model directory")
    numeric_predict = sub.add_parser("predict-numeric", help="predict with your trusted local numeric model")
    numeric_predict.add_argument("--bundle", type=Path, required=True)
    numeric_predict.add_argument("--csv", type=Path, required=True)
    numeric_predict.add_argument("--trust-local-model", action="store_true", required=True)
    numeric_range = sub.add_parser("check-numeric-input-range", help="before prediction, count inputs outside the full original table's individual measurement ranges")
    numeric_range.add_argument("--bundle",type=Path,required=True,help="original numerical export with its report")
    numeric_range.add_argument("--pool",type=Path,required=True,help="full original numerical or unanswered candidate table")
    numeric_range.add_argument("--csv",type=Path,required=True,help="new input-only CSV")
    numeric_range.add_argument("--locate",action="store_true",help="include the first 20 outside-range data-record numbers")
    numeric_check = sub.add_parser("check-numeric-model", help="check a trusted numeric model on new recorded answers")
    numeric_check.add_argument("--bundle", type=Path, required=True, help="original export with its report")
    numeric_check.add_argument("--pool", type=Path, required=True, help="original full numerical CSV or full unanswered measurement candidate table")
    numeric_check.add_argument("--csv", type=Path, required=True, help="new measurements and recorded numerical answers")
    numeric_check.add_argument("--expected-csv-sha256", help="require the exact previously checked review CSV bytes")
    numeric_check.add_argument("--trust-local-model", action="store_true", required=True)
    numeric_check.add_argument("--keep-repeated-measurements", action="store_true",
                               help="explicitly count all repeated answers within this new review")
    numeric_compare=sub.add_parser("compare-numeric-models",help="compare two trusted numerical predictors on the same separate new recorded answers")
    numeric_compare.add_argument("--first",type=Path,required=True)
    numeric_compare.add_argument("--second",type=Path,required=True)
    numeric_compare.add_argument("--first-pool",type=Path,required=True,help="first predictor's original full CSV")
    numeric_compare.add_argument("--second-pool",type=Path,required=True,help="second predictor's original full CSV")
    numeric_compare.add_argument("--csv",type=Path,required=True,help="same new measurements and recorded numerical answers for both")
    numeric_compare.add_argument("--expected-csv-sha256")
    numeric_compare.add_argument("--trust-local-models",action="store_true",required=True)
    numeric_compare.add_argument("--keep-repeated-measurements",action="store_true")
    numeric_compare.add_argument("--locate-differences",action="store_true",
                                 help="list up to 20 record numbers per error comparison, without values")
    labels = sub.add_parser("plan-labels", help="suggest answers for a numeric CSV without training; opt in to continuing earlier work")
    labels.add_argument("--csv", type=Path, required=True)
    labels.add_argument("--answer-column", required=True, help="existing answer column; empty unless --continue-existing")
    labels.add_argument("--feature-column", action="append", required=True, help="numeric measurement column; repeat for each")
    labels.add_argument("--budget", type=int, required=True)
    labels.add_argument("--method", choices=("uniform", "representative", "marginal-coverage"), required=True)
    labels.add_argument("--seed", type=int, default=17)
    labels.add_argument("--continue-existing", action="store_true",
                        help="keep existing answers and suggest only additional unanswered records")
    next_labels = sub.add_parser("plan-next-labels", help="verify the previous answered copy, then suggest more unanswered records without training")
    next_labels.add_argument("--original", type=Path, required=True, help="unchanged CSV for the previous plan")
    next_labels.add_argument("--csv", type=Path, required=True, help="full manually answered copy of that CSV")
    next_labels.add_argument("--plan", type=Path, required=True, help="previous local answer plan")
    next_labels.add_argument("--budget", type=int, required=True, help="additional answer requests")
    next_labels.add_argument("--method", choices=("uniform", "representative", "marginal-coverage"), required=True)
    next_labels.add_argument("--seed", type=int, default=17)
    answers = sub.add_parser("check-label-answers", help="check a manually answered copy against a local answer suggestion")
    answers.add_argument("--original", type=Path, required=True, help="unchanged CSV from before choosing the next answers")
    answers.add_argument("--csv", type=Path, required=True, help="manually answered copy")
    answers.add_argument("--plan", type=Path, required=True, help="JSON from your own plan-labels command")
    export = sub.add_parser("export-label-answers", help="create a new CSV containing checked, filled records; no training")
    export.add_argument("--original", type=Path, required=True, help="unchanged CSV from before choosing the next answers")
    export.add_argument("--csv", type=Path, required=True, help="manually answered copy")
    export.add_argument("--plan", type=Path, required=True, help="JSON from your own plan-labels command")
    export.add_argument("--output", type=Path, required=True, help="new .csv file; existing files are never replaced")
    separation = sub.add_parser("check-review-separation", help="look for exact shared measurements or sample groups before training")
    separation.add_argument("--pool", type=Path, required=True, help="entire candidate pool, including unanswered records")
    separation.add_argument("--review", type=Path, required=True, help="separate local table intended for checking the model")
    separation.add_argument("--feature-column", action="append", required=True, help="same numeric measurement column in both tables; repeat")
    separation.add_argument("--group-column", help="same sample group column in both tables, if known")
    separation.add_argument("--locate-overlaps", action="store_true", help="list affected record numbers and starting lines, without values")
    draft = sub.add_parser("draft-csv", help="prepare a local CSV trial proposal without starting it")
    draft.add_argument("--csv", type=Path, required=True)
    draft.add_argument("--goal", required=True)
    draft.add_argument("--target", default="target")
    draft.add_argument("--output", type=Path, required=True, help="new directory if you decide to run")
    draft.add_argument("--budget", type=int, help="training labels; omit for a small first pass")
    draft.add_argument("--seed", type=int, default=17)
    draft.add_argument("--group-column", help="keep matching CSV group IDs together")
    r = sub.add_parser("run", help="run a bounded experiment")
    source = r.add_mutually_exclusive_group()
    source.add_argument("--dataset", choices=CATALOG_DESCRIPTIONS)
    source.add_argument("--csv", type=Path)
    r.add_argument("--target", default="target")
    r.add_argument("--group-column", help="keep matching CSV group IDs together; requires --csv")
    for parser in (c, draft, r):
        parser.add_argument("--categorical-column", action="append", default=[],
                            help="explicit local CSV category feature (repeat for multiple columns)")
        parser.add_argument("--ignore-column", action="append", default=[],
                            help="leave this local CSV column out of the model (repeat if needed)")
    r.add_argument("--expected-csv-sha256", help="refuse changed CSV bytes when running a reviewed draft")
    r.add_argument("--expected-split-sha256", help="refuse changed partitions when running a reviewed CSV draft")
    r.add_argument("--expected-schema-sha256", help="refuse changed column roles when running a reviewed CSV draft")
    r.add_argument("--goal", required=True)
    r.add_argument("--output", required=True, type=Path)
    for parser in (draft, r):
        parser.add_argument("--min-balanced-accuracy", type=float, metavar="0..1",
                            help="check this minimum on held-back examples; still export if unmet")
        parser.add_argument("--positive-class", help="exact target label for an optional binary decision rule")
        parser.add_argument("--false-negative-cost", type=float, metavar="RATIO",
                       help="cost of missing a positive relative to a false alarm (default predictor if omitted)")
        parser.add_argument("--max-misses", type=int, metavar="COUNT",
                       help="check this maximum missed positives on the held-out batch")
        parser.add_argument("--max-false-alarms", type=int, metavar="COUNT",
                       help="check this maximum false alarms on the held-out batch")
        parser.add_argument("--validation-max-misses", type=int, metavar="COUNT",
                            help="require at most this many misses when choosing the cutoff on validation")
        parser.add_argument("--validation-max-false-alarms", type=int, metavar="COUNT",
                            help="require at most this many false alarms on that same validation batch")
        parser.add_argument("--validation-max-flagged", type=int, metavar="COUNT",
                            help="cap all flagged cases when choosing the cutoff on validation only")
    r.add_argument("--budget", type=int, default=None)
    r.add_argument("--batch-size", type=int, default=None)
    r.add_argument("--seed", type=int, default=17)
    r.add_argument("--strategy", choices=STRATEGIES)
    r.add_argument("--learners", default=",".join(ESTIMATORS))
    r.add_argument("--plan", type=Path, help="validated JSON recommendation from an external planner")
    r.add_argument("--allow-public-data", action="store_true", help="allow the selected pinned catalog snapshot to be downloaded")
    r.add_argument("--search-every-round", action="store_true")
    pr = sub.add_parser("predict", help="predict from a model you generated and trust")
    pr.add_argument("--locate-unseen-categories", action="store_true",
                    help="report record numbers with categories absent from the fitted model")
    review = sub.add_parser("check-model", help="check a model you own against your own labeled examples")
    review.add_argument("--target", required=True, help="column containing the expected labels")
    review.add_argument("--baseline-label", help="compare to always giving this pre-chosen saved answer")
    review.add_argument("--locate-conflicts", action="store_true",
                        help="show up to 20 pairs of record numbers with equal inputs and different answers")
    for parser in (pr, review):
        parser.add_argument("--model", type=Path, required=True)
        parser.add_argument("--csv", type=Path, required=True)
        parser.add_argument("--trust-local-model", action="store_true", required=True)
    compare = sub.add_parser("compare-models", help="compare two trusted local models on the same labeled CSV")
    compare.add_argument("--first", type=Path, required=True)
    compare.add_argument("--second", type=Path, required=True)
    compare.add_argument("--csv", type=Path, required=True)
    compare.add_argument("--target", required=True, help="column containing the expected labels")
    compare.add_argument("--locate-differences", action="store_true",
                         help="locate different answers, which version alone matched, and shared mistakes by record number only")
    compare.add_argument("--locate-conflicts", action="store_true",
                         help="flag equal inputs with different expected answers in the supplied records")
    compare.add_argument("--trust-local-models", action="store_true", required=True,
                         help="both model files were created by you and are trusted")
    for parser in (review, compare):
        parser.add_argument("--expected-csv-sha256", help="check the exact reviewed CSV bytes; stop if the file changed")
    bundle_check = sub.add_parser("check-bundle", help="check a local model folder without loading the model")
    bundle_check.add_argument("--bundle", type=Path, required=True, help="directory containing the exported model")
    bundle_check.add_argument("--csv", type=Path, help="also check a prediction table against the recorded input schema")
    a = p.parse_args()
    if a.command=="doctor":
        from .readiness import report
        checked=report(language=a.language,require_images=a.require_images,backend=a.discussion_backend,model=a.discussion_model)
        print(json.dumps(checked,indent=2,ensure_ascii=a.language!="zh"))
        raise SystemExit(0 if checked["state"]=="ready_for_local_checks" else 2)
    if a.command=="desk":
        from .web_desk import launch
        if not 0<=a.port<=65535:
            p.error("port must be in 0..65535")
        try:
            launch(a.state_file,a.port,discussion_backend=a.discussion_backend,discussion_model=a.discussion_model,
                   trust_local_discussion=a.trust_local_discussion,discussion_threads=a.discussion_threads)
        except ValueError as exc:p.error(str(exc))
        return
    try:
        if a.command == "catalog":
            result = CATALOG_DESCRIPTIONS
        elif a.command == "public-data-candidates":
            from .public_data import public_candidates
            result=public_candidates()
        elif a.command == "fetch-uci-catalog":
            from .uci_discovery import fetch_catalog
            result=fetch_catalog(a.output,allow_public_metadata=a.allow_public_metadata)
        elif a.command == "search-uci-catalog":
            from .uci_discovery import search_catalog
            result=search_catalog(a.catalog,a.query,limit=a.limit)
        elif a.command == "suggest-uci-search":
            from .uci_discovery import suggest_catalog
            result=suggest_catalog(a.catalog,a.goal,a.backend,a.model,limit=a.limit,include_partial=a.include_partial)
        elif a.command == "build-uci-title-index":
            from .uci_semantic import build_index
            result=build_index(a.catalog,a.output,a.backend,a.model,
                  expected_catalog_sha256=a.expected_catalog_sha256,trust_local_backend=a.trust_local_backend,threads=a.threads)
        elif a.command == "check-uci-title-index":
            from .uci_semantic import check_index
            result=check_index(a.catalog,a.index,expected_index_manifest_sha256=a.expected_index_manifest_sha256)
        elif a.command == "search-uci-title-index":
            from .uci_semantic import search_index
            result=search_index(a.catalog,a.index,a.backend,a.model,a.goal,
                   expected_index_manifest_sha256=a.expected_index_manifest_sha256,trust_local_backend=a.trust_local_backend,limit=a.limit)
        elif a.command == "inspect-uci-metadata":
            from .uci_discovery import inspect_metadata
            result=inspect_metadata(a.catalog,a.id,expected_catalog_sha256=a.expected_catalog_sha256,
                                    allow_public_metadata=a.allow_public_metadata)
        elif a.command == "suggest-public-source":
            from .local_public_source import suggest_public_source
            result=suggest_public_source(a.goal,a.backend,a.model)
        elif a.command == "draft-source-review":
            from .source_review import draft_source_review
            result=draft_source_review(a.goal,a.source,a.target,inputs=a.inputs,answer=a.answer,
                                       evaluation=a.evaluation,language=a.language)
        elif a.command == "prepare-reviewed-public-data":
            from .source_review import prepare_reviewed_public_data
            result=prepare_reviewed_public_data(a.review,a.output,confirmed_review_sha256=a.confirmed_review_sha256,
                                               allow_public_data=a.allow_public_data,source_file=a.source_file)
        elif a.command == "prepare-desk-public-data":
            from .desk_prepare import prepare_desk_public_data
            result=prepare_desk_public_data(a.state_file,a.output,
                confirmed_revision=a.confirmed_revision,confirmed_source_revision=a.confirmed_source_revision,
                allow_public_data=a.allow_public_data,source_file=a.source_file)
        elif a.command == "prepare-public-data":
            from .public_data import prepare_public_data
            result=prepare_public_data(a.source,a.target,a.output,
                    confirmed_candidate_sha256=a.confirmed_candidate_sha256,
                    allow_public_data=a.allow_public_data,source_file=a.source_file)
        elif a.command == "check-public-bundle":
            from .public_trial import check_public_bundle
            result=check_public_bundle(a.bundle)
        elif a.command == "draft-desk-trial":
            from .desk_trial import draft_desk_trial
            result=draft_desk_trial(a.state_file,a.bundle,a.output,expected_revision=a.expected_revision,
                expected_source_revision=a.expected_source_revision,budget=a.budget,seed=a.seed,
                validation_start=a.validation_start,review_start=a.review_start,
                lag_steps=[] if a.calendar_only else a.lag_step,use_all_eligible_history=a.use_all_eligible_history)
        elif a.command == "check-desk-trial":
            from .desk_trial import check_desk_trial
            result=check_desk_trial(a.state_file,a.draft)
        elif a.command == "run-desk-trial":
            from .desk_run import run_desk_trial
            result=run_desk_trial(a.state_file,a.draft,confirmed_draft_sha256=a.confirmed_draft_sha256)
        elif a.command == "draft-public-forecast":
            from .public_forecast import draft_public_forecast
            result=draft_public_forecast(a.bundle,a.goal,a.output,validation_start=a.validation_start,
                                         review_start=a.review_start,lag_steps=a.lag_step or [],
                                         use_all_eligible_history=a.use_all_eligible_history)
        elif a.command == "run-public-forecast":
            from .public_forecast import run_public_forecast
            result=run_public_forecast(a.bundle,a.draft,confirmed_draft_sha256=a.confirmed_draft_sha256)
        elif a.command == "draft-public-trial":
            from .public_trial import draft_public_trial
            result=draft_public_trial(a.bundle,a.goal,a.budget,a.output,seed=a.seed)
        elif a.command == "run-public-trial":
            from .public_trial import run_public_trial
            result=run_public_trial(a.bundle,a.draft,confirmed_draft_sha256=a.confirmed_draft_sha256)
        elif a.command == "draft-intent":
            from .intent import draft_intent
            result=draft_intent(a.goal,a.answer_kind,a.input_kind,a.forecast_horizon,a.past_observations,a.language,pause=a.pause,audio_scope=a.audio_scope,numeric_answers=a.numeric_answers)
        elif a.command == "discuss-local":
            from .discussion import discuss_local_from_file
            result=discuss_local_from_file(a.intent_draft,a.backend,a.model,language=a.language)
        elif a.command == "propose-local-catalog":
            from .local_catalog_plan import propose_local_catalog
            result=propose_local_catalog(a.goal,a.dataset,a.backend,a.model)
        elif a.command == "prepare-handoff":
            from .handoff import handoff_from_file
            result=handoff_from_file(a.intent_draft,a.confirmed_intent_sha256,language=a.language)
        elif a.command == "record-intent-revision":
            from .idea_revision import record_revision_from_file
            result=record_revision_from_file(a.state_file,a.intent_draft,create=a.create,
                                             expected_revision=a.expected_revision)
        elif a.command == "save-desk":
            from .idea_revision import save_desk_from_file
            result=save_desk_from_file(a.state_file,a.intent_draft,create=a.create,expected_revision=a.expected_revision)
        elif a.command == "save-desk-source":
            from .desk_source import save_desk_source
            result=save_desk_source(a.state_file,expected_revision=a.expected_revision,
                expected_source_revision=a.expected_source_revision,expected_private_revision=a.expected_private_revision,source=a.source,target=a.target,
                inputs=a.inputs,answer=a.answer,evaluation=a.evaluation,language=a.language)
        elif a.command == "open-desk":
            from .idea_revision import open_desk
            result=open_desk(a.state_file,a.confirmed_revision,language=a.language)
        elif a.command == "prepare-current-handoff":
            from .idea_revision import current_handoff_from_file
            result=current_handoff_from_file(a.state_file,a.intent_draft,a.confirmed_revision,language=a.language)
        elif a.command == "check-table-time":
            from .table_time import check_table_time
            result = check_table_time(a.csv, a.target, a.feature_column, a.batch_column, a.batch, a.group_column)
        elif a.command == "draft-table-time":
            from .table_time_trial import draft_table_time
            result = draft_table_time(a.csv, a.audit, target=a.target, features=a.feature_column,
                batch_column=a.batch_column, batches=a.batch, group_column=a.group_column,
                fit_history=a.fit_history, fit_per_category=a.fit_per_category,
                validation_per_category=a.validation_per_category, seed=a.seed)
        elif a.command == "run-table-time":
            from .table_time_run import run_table_time
            result = run_table_time(a.csv, a.draft, a.output)
        elif a.command == "predict-table-time":
            from .table_time_run import predict_table_time
            result = predict_table_time(a.bundle, a.csv)
        elif a.command == "check-table-time-model":
            from .table_time_review import check_table_time_model
            result = check_table_time_model(a.bundle, a.original, a.csv, a.later_batch)
        elif a.command == "check-numeric-target":
            from .numeric_trial import check_numeric_target
            result = check_numeric_target(a.csv, a.target, a.feature_column, a.group_column, a.seed,
                                          max_mean_absolute_error=a.max_mean_absolute_error,
                                          max_absolute_error=a.max_absolute_error,
                                          keep_repeated_measurements=a.keep_repeated_measurements,
                                          acquisition=a.acquisition)
        elif a.command == "plan-numeric-measurements":
            from .numeric_measurement_plan import plan_numeric_measurements
            result=plan_numeric_measurements(a.csv,a.target,a.feature_column,a.group_column,a.seed,
                                             a.fit_answers,a.validation_answers,a.review_answers,
                                             acquisition=a.acquisition,
                                             max_mean_absolute_error=a.max_mean_absolute_error,
                                             max_absolute_error=a.max_absolute_error)
        elif a.command == "plan-numeric-supplement":
            from .numeric_supplement import plan_numeric_supplement
            result=plan_numeric_supplement(a.csv,a.target,a.feature_column,a.group_column,a.seed,
                                           a.fit_new_answers,a.validation_new_answers,a.review_new_answers,
                                           use_existing_for_fit=a.use_existing_for_fit)
        elif a.command == "check-numeric-supplement-answers":
            from .numeric_supplement import check_supplement_answers
            result=check_supplement_answers(a.original,a.answered,a.plan)
        elif a.command == "run-numeric-supplement":
            from .numeric_supplement import run_supplement_model
            result=run_supplement_model(a.original,a.answered,a.plan,a.output,
                                        confirmed_plan_sha256=a.confirmed_plan_sha256,
                                        confirmed_answered_sha256=a.confirmed_answered_sha256)
        elif a.command == "export-numeric-supplement-sheet":
            from .numeric_supplement import export_supplement_sheet
            result=export_supplement_sheet(a.original,a.plan,a.output,confirmed_plan_sha256=a.confirmed_plan_sha256)
        elif a.command == "import-numeric-supplement-sheet":
            from .numeric_supplement import import_supplement_sheet
            result=import_supplement_sheet(a.original,a.plan,a.sheet[0],a.output,confirmed_plan_sha256=a.confirmed_plan_sha256,additional_sheets=a.sheet[1:])
        elif a.command == "export-numeric-measurement-sheet":
            from .numeric_measurement_plan import export_measurement_sheet
            result=export_measurement_sheet(a.candidate,a.plan,a.output,confirmed_plan_sha256=a.confirmed_plan_sha256)
        elif a.command == "import-numeric-measurement-sheet":
            from .numeric_measurement_plan import import_measurement_sheet
            result=import_measurement_sheet(a.candidate,a.plan,a.sheet[0],a.output,confirmed_plan_sha256=a.confirmed_plan_sha256,additional_sheets=a.sheet[1:])
        elif a.command == "check-numeric-measurement-answers":
            from .numeric_measurement_plan import check_measurement_answers
            result=check_measurement_answers(a.candidate,a.answered,a.plan)
        elif a.command == "run-numeric-measurements":
            from .numeric_measurement_plan import run_measurement_model
            result=run_measurement_model(a.candidate,a.answered,a.plan,a.output,
                                         confirmed_plan_sha256=a.confirmed_plan_sha256,
                                         confirmed_answered_sha256=a.confirmed_answered_sha256)
        elif a.command == "check-numeric-answer-coverage":
            from .numeric_trial import check_numeric_answer_coverage
            result=check_numeric_answer_coverage(a.csv,a.target,a.feature_column,a.group_column,locate=a.locate)
        elif a.command == "check-numeric-repeats":
            from .numeric_trial import check_numeric_repeats
            result = check_numeric_repeats(a.csv, a.target, a.feature_column,
                                           max_mean_absolute_error=a.max_mean_absolute_error,
                                           max_absolute_error=a.max_absolute_error, locate=a.locate)
        elif a.command == "check-audio-data":
            from .audio_check import check_audio_data
            result = check_audio_data(a.csv,a.root,a.audio_column,a.target,source_column=a.source_column,
                                      validation_source=a.validation_source,review_source=a.review_source)
        elif a.command == "draft-audio":
            from .audio_trial import draft_audio
            result = draft_audio(a.csv,a.root,a.audit,fit_per_category=a.fit_per_category,
                                 validation_per_category=a.validation_per_category,fit_balance=a.fit_balance,
                                 recipe_menu=a.recipe_menu,seed=a.seed)
        elif a.command == "run-audio":
            from .audio_run import run_audio
            result = run_audio(a.csv,a.root,a.draft,a.output)
        elif a.command == "predict-audio":
            from .audio_predict import predict_audio
            result = predict_audio(a.bundle,a.csv,a.root)
        elif a.command == "check-audio-model":
            from .audio_review import check_audio_model
            result = check_audio_model(a.bundle,a.original,a.original_root,a.csv,a.root)
        elif a.command == "check-image-data":
            from .image_check import check_image_data
            result = check_image_data(a.csv,a.root,a.image_column,a.target,source_column=a.source_column,
                                      review_source=a.review_source)
        elif a.command == "draft-image":
            from .image_trial import draft_image
            result = draft_image(a.csv,a.root,a.audit,image_view=a.image_view,
                    validation_per_category=a.validation_per_category,review_per_category=a.review_per_category,
                    seed=a.seed,one_per_pixel_group=a.one_per_pixel_group,
                    exclude_cross_source_repeats=a.exclude_cross_source_repeats,feature_view=a.feature_view,fit_square=a.fit_square)
        elif a.command == "run-image":
            from .image_run import run_image
            result = run_image(a.csv,a.root,a.draft,a.output,a.training_per_category)
        elif a.command == "predict-image":
            from .image_run import predict_image
            result = predict_image(a.bundle,a.csv,a.root)
        elif a.command == "check-image-model":
            from .image_run import check_image_model
            result = check_image_model(a.bundle,a.original,a.original_root,a.csv,a.root)
        elif a.command == "check-text-data":
            from .text_check import check_text_data
            result = check_text_data(a.csv,a.text_column,a.target,source_column=a.source_column,
                                     review_source=a.review_source,text_policy=a.text_policy)
        elif a.command == "draft-text":
            from .text_trial import draft_text
            result = draft_text(a.csv,a.audit,validation_per_category=a.validation_per_category,
                                review_per_category=a.review_per_category,seed=a.seed,
                                one_per_normalized_group=a.one_per_normalized_group,
                                exclude_cross_source_repeats=a.exclude_cross_source_repeats)
        elif a.command == "run-text":
            from .text_run import run_text
            result = run_text(a.csv,a.draft,a.output,a.training_per_category)
        elif a.command == "predict-text":
            from .text_run import predict_text
            result = predict_text(a.bundle,a.csv)
        elif a.command == "check-text-model":
            from .text_run import check_text_model
            result = check_text_model(a.bundle,a.original,a.csv)
        elif a.command == "check-forecast-data":
            from .forecast_check import check_forecast_data
            result = check_forecast_data(a.csv, a.time_column, a.target, time_basis=a.time_basis,
                                         step_minutes=a.step_minutes, validation_start=a.validation_start,
                                         review_start=a.review_start, lag_steps=a.lag_step)
        elif a.command == "run-forecast":
            from .forecast_run import run_forecast
            result = run_forecast(a.csv, a.audit, a.output)
        elif a.command == "predict-forecast":
            from .forecast_run import predict_forecast
            result = predict_forecast(a.bundle, a.at, a.history)
        elif a.command == "check-forecast-model":
            from .forecast_run import check_forecast_model
            result = check_forecast_model(a.bundle, a.original, a.csv)
        elif a.command == "run-numeric":
            from .numeric_run import run_numeric
            result = run_numeric(a.csv, a.draft, a.budget, a.output)
        elif a.command == "predict-numeric":
            from .numeric_run import predict_numeric
            result = predict_numeric(a.bundle, a.csv)
        elif a.command == "check-numeric-input-range":
            from .numeric_run import check_numeric_input_range
            result=check_numeric_input_range(a.bundle,a.pool,a.csv,locate=a.locate)
        elif a.command == "check-numeric-model":
            from .numeric_run import check_numeric_model
            result = check_numeric_model(a.bundle, a.pool, a.csv, expected_csv_sha256=a.expected_csv_sha256,
                                         keep_repeated_measurements=a.keep_repeated_measurements)
        elif a.command == "compare-numeric-models":
            from .numeric_run import compare_numeric_models
            result=compare_numeric_models(a.first,a.second,a.first_pool,a.second_pool,a.csv,
                                          expected_csv_sha256=a.expected_csv_sha256,
                                          keep_repeated_measurements=a.keep_repeated_measurements,
                                          locate_differences=a.locate_differences)
        elif a.command == "plan-labels":
            from .label_plan import plan_labels
            result = plan_labels(a.csv, a.answer_column, a.feature_column, a.budget, a.method, a.seed,
                                 continue_existing=a.continue_existing)
        elif a.command == "plan-next-labels":
            from .label_plan import plan_next_labels
            result = plan_next_labels(a.original, a.csv, a.plan, a.budget, a.method, a.seed)
        elif a.command == "check-label-answers":
            from .label_plan import check_label_answers
            result = check_label_answers(a.original, a.csv, a.plan)
        elif a.command == "export-label-answers":
            from .label_plan import export_label_answers
            result = export_label_answers(a.original, a.csv, a.plan, a.output)
        elif a.command == "check-review-separation":
            from .review_separation import check_review_separation
            result = check_review_separation(a.pool, a.review, a.feature_column, a.group_column, locate=a.locate_overlaps)
        elif a.command == "check-csv":
            if a.also_count_marker is not None and a.blank_column is None:
                raise ValueError("--also-count-marker requires --blank-column")
            if a.header_only:
                if a.categorical_column or a.ignore_column or any(value is not None for value in (a.target, a.seed, a.group_column)):
                    raise ValueError("--header-only cannot be combined with --target, --seed, --group-column, --categorical-column, or --ignore-column")
                result = {"columns": read_csv_header(a.csv)}
            elif a.blank_column is not None:
                if a.categorical_column or a.ignore_column or any(value is not None for value in (a.target, a.seed, a.group_column)):
                    raise ValueError("--blank-column cannot use training or split settings")
                from .csv_header import count_csv_blanks

                result = count_csv_blanks(a.csv, a.blank_column, marker=a.also_count_marker)
            elif a.answer_summary:
                if a.seed is not None:
                    raise ValueError("--answer-summary cannot be combined with --seed; it does not split data")
                from .core import summarize_csv_answers

                result = summarize_csv_answers(a.csv, "target" if a.target is None else a.target,
                                               group_column=a.group_column,
                                               categorical_columns=a.categorical_column,
                                               ignored_columns=a.ignore_column)
            elif a.group_summary:
                if a.seed is not None:
                    raise ValueError("--group-summary cannot be combined with --seed; it does not split data")
                from .core import summarize_csv_groups

                result = summarize_csv_groups(a.csv, "target" if a.target is None else a.target,
                                              group_column=a.group_column,
                                              categorical_columns=a.categorical_column,
                                              ignored_columns=a.ignore_column)
            else:
                from .core import check_csv

                result = check_csv(a.csv, "target" if a.target is None else a.target,
                                   group_column=a.group_column, seed=17 if a.seed is None else a.seed,
                                   categorical_columns=a.categorical_column, ignored_columns=a.ignore_column)
        elif a.command == "draft-csv":
            from .proposal import draft_csv_plan

            result = draft_csv_plan(a.csv, a.goal, a.target, a.output, budget=a.budget,
                                    seed=a.seed, group_column=a.group_column,
                                    categorical_columns=a.categorical_column, positive_class=a.positive_class,
                                    false_negative_cost=a.false_negative_cost, max_misses=a.max_misses,
                                    max_false_alarms=a.max_false_alarms,
                                    validation_max_misses=a.validation_max_misses,
                                    validation_max_false_alarms=a.validation_max_false_alarms,
                                    validation_max_flagged=a.validation_max_flagged,
                                    min_balanced_accuracy=a.min_balanced_accuracy, ignored_columns=a.ignore_column)
        elif a.command == "check-model":
            import joblib
            from .core import check_model_examples, reviewed_csv_snapshot

            snapshot = (reviewed_csv_snapshot(a.csv, a.expected_csv_sha256)
                        if a.expected_csv_sha256 is not None else None)
            result = check_model_examples(a.csv, a.target, joblib.load(a.model),
                                          locate_conflicts=a.locate_conflicts, baseline_label=a.baseline_label,
                                          snapshot=snapshot)
            if snapshot is not None:
                result["review_csv_sha256"] = a.expected_csv_sha256
        elif a.command == "check-bundle":
            from .bundle_check import check_bundle

            result = check_bundle(a.bundle, csv_path=a.csv)
        elif a.command == "compare-models":
            import joblib
            from .core import compare_model_examples, reviewed_csv_snapshot

            snapshot = (reviewed_csv_snapshot(a.csv, a.expected_csv_sha256)
                        if a.expected_csv_sha256 is not None else None)
            result = compare_model_examples(a.csv, a.target, joblib.load(a.first), joblib.load(a.second),
                                            locate_differences=a.locate_differences,
                                            locate_conflicts=a.locate_conflicts, snapshot=snapshot)
            if snapshot is not None:
                result["review_csv_sha256"] = a.expected_csv_sha256
        elif a.command == "predict":
            import joblib
            from .core import read_prediction_csv
            from .decision import predict_bundle

            b = joblib.load(a.model)
            X = read_prediction_csv(a.csv, b)
            result = {"predictions": predict_bundle(b, X).tolist()}
            if a.locate_unseen_categories:
                from .categorical import unseen_category_report

                result["category_check"] = unseen_category_report(b, X)
        else:
            if not a.goal.strip() or len(a.goal) > 4096:
                raise ValueError("goal must be 1–4096 characters")
            if a.plan:
                plan = _read_plan(a.plan)
                if a.csv is not None:
                    raise ValueError("catalog plan cannot be combined with a different CSV source; review a CSV draft instead")
                if a.dataset is not None and a.dataset != plan["dataset"]:
                    raise ValueError("dataset differs from the reviewed catalog plan; review a new plan")
                if a.strategy is not None and a.strategy != plan["strategy"]:
                    raise ValueError("strategy differs from the reviewed catalog plan; review a new plan")
            elif not (a.dataset or a.csv):
                from .core import from_goal

                plan = from_goal(a.goal)
            else:
                plan = {}
            dataset = a.dataset or plan.get("dataset")
            budget = a.budget if a.budget is not None else {"wine": 90, "uci_seeds": 100, "breast_cancer": 200}.get(dataset, 400)
            batch = a.batch_size if a.batch_size is not None else min(50, budget)
            from .core import run

            result = run(a.goal, dataset, a.csv, a.target, a.output, budget, batch, a.seed,
                         a.strategy or plan.get("strategy", "critic"), tuple(a.learners.split(",")),
                         planner="external validated plan" if a.plan else "offline catalog", always_fit=a.search_every_round,
                         allow_public_data=a.allow_public_data, min_balanced_accuracy=a.min_balanced_accuracy,
                         group_column=a.group_column, positive_class=a.positive_class,
                         false_negative_cost=a.false_negative_cost, categorical_columns=a.categorical_column,
                         expected_csv_sha256=a.expected_csv_sha256, expected_split_sha256=a.expected_split_sha256,
                         expected_schema_sha256=a.expected_schema_sha256,
                         max_misses=a.max_misses, max_false_alarms=a.max_false_alarms,
                         validation_max_misses=a.validation_max_misses,
                         validation_max_false_alarms=a.validation_max_false_alarms,
                         validation_max_flagged=a.validation_max_flagged,
                         ignored_columns=a.ignore_column)
    except KeyboardInterrupt:
        if a.command in ("draft-public-forecast","run-public-forecast"):
            p.exit(130, "Public forecast interrupted. Check the output folder before retrying. No retry was started.\n")
        if a.command in ("build-uci-title-index", "check-uci-title-index", "search-uci-title-index"):
            p.exit(130, "Local title discovery interrupted. No dataset was selected and no training started.\n")
        if a.command in ("export-numeric-measurement-sheet", "import-numeric-measurement-sheet", "export-numeric-supplement-sheet", "import-numeric-supplement-sheet"):
            p.exit(130, "Worksheet operation interrupted. Check the output folder before retrying. No training started.\n")
        if a.command not in ("run", "run-numeric", "run-numeric-measurements", "run-numeric-supplement", "run-forecast", "run-text", "run-image", "run-table-time", "run-audio"):
            raise
        p.exit(130, "Trial interrupted. Check the output folder before starting another run. "
                    "No retry was started.\n")
    except MemoryError:
        if a.command=="run-desk-trial":
            p.exit(2, "error: Not enough memory to finish the desk trial. Check the chosen output; no retry was started.\n")
        if a.command in ("draft-public-forecast","run-public-forecast"):
            p.exit(2, "error: Not enough memory to finish the public forecast operation. No retry was started.\n")
        if a.command in ("build-uci-title-index", "check-uci-title-index", "search-uci-title-index"):
            p.exit(2, "error: Not enough memory for local title discovery. No source was selected or trained.\n")
        if a.command in ("export-numeric-measurement-sheet", "import-numeric-measurement-sheet", "export-numeric-supplement-sheet", "import-numeric-supplement-sheet"):
            p.exit(2, "error: Not enough memory to finish the worksheet operation. Check the output folder. No training started.\n")
        if a.command in ("check-review-separation", "check-table-time-model", "check-numeric-input-range", "check-numeric-model", "compare-numeric-models", "check-forecast-model", "check-text-model", "check-image-model", "check-audio-model"):
            p.exit(2, "error: Not enough memory to check both tables. No training was started.\n")
        if a.command in ("check-csv", "check-table-time", "draft-table-time", "check-numeric-target", "plan-numeric-measurements", "plan-numeric-supplement", "check-numeric-supplement-answers", "check-numeric-measurement-answers", "check-numeric-answer-coverage", "check-numeric-repeats", "check-forecast-data", "check-text-data", "draft-text", "check-image-data", "draft-image", "check-audio-data", "draft-audio"):
            p.exit(2, "error: Not enough memory to finish checking this file. No training was started. "
                      "Try again with more available memory, or check a smaller copy as a separate trial.\n")
        if a.command == "draft-csv":
            p.exit(2, "error: Not enough memory to prepare the draft. No training was started. "
                      "Try again with more available memory.\n")
        if a.command in ("run", "run-numeric", "run-numeric-measurements", "run-numeric-supplement", "run-forecast", "run-text", "run-image", "run-table-time", "run-audio"):
            p.exit(2, "error: Not enough memory to finish the trial. Check the output folder before "
                      "starting another run. No retry was started.\n")
        raise
    except (OSError, ValueError, csv.Error) as exc:
        p.exit(2, f"error: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if a.command in ("prepare-handoff","prepare-current-handoff","open-desk") and result["state"] in ("idea_changed","environment_needs_attention"):
        raise SystemExit(2)
    if a.command == "check-review-separation" and result["status"] != "no_exact_matches_found":
        raise SystemExit(2)
    if a.command in ("check-table-time", "check-audio-data") and result["status"] == "needs_review":
        raise SystemExit(2)
    if a.command == "check-bundle" and (
            result["integrity"] != "matches_manifest" or result["installed_version_differences"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
