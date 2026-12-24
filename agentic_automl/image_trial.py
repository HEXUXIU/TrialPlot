"""Draft a fixed-grid image classification trial from a reviewed image audit."""
from collections import Counter, defaultdict

from .image_check import MAX_IMAGE_ROWS, MAX_GRID_PIXELS, FIT_SQUARE_SIDES, prepare_image_audit
from .labelled_split import partition_labelled
from .numeric_run import _read_json, _same_json
from .numeric_trial import _digest

AUDIT_FIELDS=("image_column","target_column","source_column","review_source")
FEATURE_VIEWS=("shape","pixels-and-shape","color-distribution","color-and-texture")


def valid_feature_view(view,width,height,image_view):
    if view in ("shape","pixels-and-shape"):
        return (width,height,image_view) in ((28,28,"original-gray"),(32,32,"original-rgb"))
    if view in ("color-distribution","color-and-texture"):
        return width==height and width in (28,32,64) and image_view=="original-rgb"
    return False


def checked_image_audit(path,root,audit,capture_view=None,fit_square=None):
    if (not isinstance(audit,dict) or audit.get("state")!="image_data_checked_not_started"
            or any(k not in audit for k in AUDIT_FIELDS)):
        raise ValueError("use a saved check-image-data audit")
    report,rows=prepare_image_audit(path,root,audit["image_column"],audit["target_column"],
                    source_column=audit["source_column"],review_source=audit["review_source"],capture_view=capture_view,fit_square=fit_square)
    if not _same_json(audit,report):
        raise ValueError("image table, image contents or audited choices changed; review a fresh audit")
    return report,rows


def prepare_image_trial(path,root,audit,*,image_view,validation_per_category,
                        review_per_category=None,seed=17,one_per_pixel_group=False,
                        exclude_cross_source_repeats=False,capture_pixels=False,feature_view=None,fit_square=None):
    if image_view not in ("original-gray","original-rgb"):
        raise ValueError("explicitly choose original grayscale or original RGB image inputs")
    if fit_square is not None and (type(fit_square) is not int or fit_square not in FIT_SQUARE_SIDES):
        raise ValueError("choose a square side of 28, 32 or 64 pixels")
    capture=image_view if capture_pixels or feature_view is not None or fit_square is not None else None
    report,rows=checked_image_audit(path,root,audit,capture,fit_square)
    if fit_square is None:
        if report["distinct_dimensions"]!=1:
            raise ValueError("this draft needs one shared image grid; discuss an explicit resize or crop plan first")
        width,height=report["width_range"][0],report["height_range"][0]
        if width*height>MAX_GRID_PIXELS:
            raise ValueError("this fixed-grid draft supports at most 4096 pixels per image; discuss a smaller input view first")
    else:
        width=height=fit_square
    if image_view=="original-gray" and set(report["image_modes"])!={"L"}:
        raise ValueError("original grayscale requires grayscale files; discuss whether color matters before converting")
    if feature_view is not None:
        if feature_view not in FEATURE_VIEWS:
            raise ValueError("unknown image feature view")
        if not valid_feature_view(feature_view,width,height,image_view):
            if feature_view in ("shape","pixels-and-shape"):
                raise ValueError("shape features currently require 28x28 grayscale or 32x32 RGB")
            raise ValueError("color distribution features currently require 28x28, 32x32 or 64x64 RGB")
    if report["images_with_color_profile"]:
        raise ValueError("images have color profiles; agree on a shared color representation before drafting")
    if type(seed) is not int or not 0<=seed<2**32:
        raise ValueError("choose an integer seed from 0 to 4294967295")
    if type(validation_per_category) is not int or not 2<=validation_per_category<=MAX_IMAGE_ROWS:
        raise ValueError("choose at least two validation images per category")
    source=report["review_source"]
    if source is None:
        if type(review_per_category) is not int or not 2<=review_per_category<=MAX_IMAGE_ROWS:
            raise ValueError("explicitly choose at least two review images per category or audit a reserved source")
    elif review_per_category is not None:
        raise ValueError("reserved-source review uses all eligible images; do not set a random review count")
    if type(one_per_pixel_group) is not bool or type(exclude_cross_source_repeats) is not bool:
        raise ValueError("repeat decisions must be explicit boolean choices")
    if report["blank_answers"]:
        raise ValueError("complete the blank answers before drafting a labelled image trial")
    groups=defaultdict(list)
    for i,row in enumerate(rows):
        groups[row[1]].append(i)
    kept={}
    cross,repeated=[],[]
    for indices in groups.values():
        if len({rows[i][2] for i in indices})>1:
            raise ValueError("identical decoded pixels have conflicting answers; clarify before drafting")
        if len({rows[i][3] for i in indices})>1:
            if not exclude_cross_source_repeats:
                raise ValueError("identical pixels occur in multiple sources; explicitly exclude whole crossing groups or revise the table")
            cross.extend(indices)
            continue
        if len(indices)>1:
            if not one_per_pixel_group:
                raise ValueError("repeated pixels need clarification; explicitly keep one representative per consistent group or revise the table")
            repeated.extend(indices[1:])
        kept[indices[0]]=rows[indices[0]]
    if {r[2] for r in kept.values()}!={r[2] for r in rows}:
        raise ValueError("repeat decisions would remove an entire answer category")
    if fit_square is not None:
        transformed=defaultdict(list)
        for row in kept.values():
            transformed[row[4]].append(row[2])
        repeats=[answers for answers in transformed.values() if len(answers)>1]
        if repeats:
            n=sum(map(len,repeats))
            conflicts=sum(len(set(answers))>1 for answers in repeats)
            raise ValueError(f"fitting into a square makes {n} retained pictures identical to the model "
                             f"({len(repeats)} groups, {conflicts} with different recorded answers); "
                             "choose a different input view or clarify examples. No training or deletion.")
    if feature_view is not None:
        from .image_features import picture_feature_keys
        keys=picture_feature_keys([r[4] for r in kept.values()],width,height,
                                  1 if image_view=="original-gray" else 3,feature_view)
        by_feature=defaultdict(list)
        for key,row in zip(keys,kept.values()):
            by_feature[key].append(row[2])
        repeated_features=[answers for answers in by_feature.values() if len(answers)>1]
        if repeated_features:
            conflicts=sum(len(set(answers))>1 for answers in repeated_features)
            n=sum(map(len,repeated_features))
            raise ValueError(f"selected feature view makes {n} retained pictures identical to the model "
                             f"({len(repeated_features)} groups, {conflicts} with different recorded answers); "
                             "choose a different view, or clarify your examples before drafting. No training or deletion.")
    parts=partition_labelled(kept,source,validation_per_category,review_per_category,seed,unit="image")
    exclusions={"cross_source":sorted(cross),"repeated":sorted(repeated)}
    def counts(indices):
        return {"records":len(indices),"answer_categories":len({rows[i][2] for i in indices}),
                "smallest_category_records":min(Counter(rows[i][2] for i in indices).values())}
    draft={"state":"image_draft_not_started","audit":report,"image_view":image_view,
           "width":width,"height":height,"channels":1 if image_view=="original-gray" else 3,
           "validation_per_category":validation_per_category,"review_per_category":review_per_category,
           "seed":seed,"one_per_pixel_group":one_per_pixel_group,
           "exclude_cross_source_repeats":exclude_cross_source_repeats,
           "excluded_cross_source_records":len(cross),"excluded_repeat_records":len(repeated),
           "retained_records":len(kept),"partitions":{k:counts(v) for k,v in parts.items()},
           "partition_sha256":_digest(parts),"excluded_indices_sha256":_digest(exclusions),
           "training_started":False,
           "note":"No model fitted or image changed. One fixed pixel grid; original grayscale or RGB, "
                  "with grayscale replicated into three channels only for explicitly selected RGB. "
                  "No resize, crop, color-profile conversion or near-duplicate checks. "
                  "With explicit repeat decisions, whole pixel groups crossing sources are excluded, "
                  "and earliest original record of a consistent within-source group is retained. "
                  "Exact decoded RGB keys do not cross partitions. No source independence or accuracy proof. "
                  "Recorded answers stratify partitions, not a label-acquisition method."}
    if fit_square is not None:
        draft["fit_square"]=fit_square
        draft["resize_note"]=("Explicit square fit: preserve the whole picture, downscale with Lanczos when larger, "
                              "round dimensions to nearest pixel, center on neutral gray (128). "
                              "No upscaling, stretching or cropping. Detail can be lost; padding can influence answers.")
        draft["resized_pixel_distinctness"]={"distinct_retained":len(transformed),"method":"exact input bytes"}
        draft["note"]=draft["note"].replace("No resize, crop, color-profile conversion or near-duplicate checks.",
                  "Explicit square fit affects model inputs only; no crop, color-profile conversion or near-duplicate checks.")
    if feature_view is not None:
        draft["feature_view"]=feature_view
        draft["selected_feature_distinctness"]={"distinct_retained":len(by_feature),"method":"exact feature bytes"}
        draft["feature_note"]={
            "shape":"Shape uses brightness gradients and discards color and some detail. ",
            "pixels-and-shape":"Pixels and shape uses separately normalized pixels and brightness gradients. ",
            "color-distribution":"Color distribution counts colors and color differences in the whole picture and four regions, losing spatial detail. ",
            "color-and-texture":"Color and texture adds local brightness changes and patterns to the color counts, losing spatial detail. "
        }[feature_view]
        draft["feature_note"]+="One fixed RBF classifier, not a guarantee of improvement. Different pictures can share feature values; exact repeated retained representations stop this draft. Original files unchanged."
    return draft,rows,parts,exclusions


def draft_image(path,root,audit_path,**kwargs):
    return prepare_image_trial(path,root,_read_json(audit_path),**kwargs)[0]
