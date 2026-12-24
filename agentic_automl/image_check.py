"""Read-only image audit with explicit local root and bounded decoding."""
from collections import Counter, defaultdict
import hashlib
import io
import os
import stat
import struct
import warnings
from pathlib import PurePosixPath

from .csv_header import MAX_CSV_BYTES, _csv_records, _validated_columns

MAX_IMAGE_ROWS = 4000
MAX_IMAGE_BYTES = 5_000_000
MAX_TOTAL_BYTES = 500_000_000
MAX_IMAGE_PIXELS = 4_000_000
MAX_TOTAL_PIXELS = 100_000_000
MAX_GRID_PIXELS = 4096
FIT_SQUARE_SIDES = (28,32,64)


def _safe_parts(value):
    # Only portable relative names, never URLs, drive names or traversal.
    parts = value.split("/")
    if (len(value)>1024 or len(parts)>32 or any(not p or p in (".","..")
            or "\\" in p or ":" in p or "\x00" in p for p in parts)
            or PurePosixPath(value).suffix.lower() not in (".png",".jpg",".jpeg")):
        raise ValueError("use a relative PNG or JPEG path inside the chosen image folder")
    return parts


def _read_file(root_fd, parts):
    # Descriptor-relative walking prevents symlink traversal even if a path
    # changes between opening its parent and opening the next component.
    fd = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            next_fd=os.open(part,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=fd)
            os.close(fd)
            fd=next_fd
        image_fd=os.open(parts[-1],os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=fd)
        with os.fdopen(image_fd,"rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                raise ValueError("image path is not a regular file")
            raw=f.read(MAX_IMAGE_BYTES+1)
        if len(raw)>MAX_IMAGE_BYTES:
            raise ValueError("an image exceeds the 5 MB local file limit")
        return raw
    except OSError:
        raise ValueError("image is missing, unreadable or a symbolic link inside the chosen folder") from None
    finally:
        os.close(fd)


def fit_square_pixels(image,side,mode):
    """Fit entire picture, only downscale; center on neutral gray padding."""
    from PIL import Image
    if type(side) is not int or side not in FIT_SQUARE_SIDES or mode not in ("L","RGB"):
        raise ValueError("invalid square image representation")
    w,h=image.size
    src=image if image.mode==mode else image.convert(mode)
    largest=max(w,h)
    if largest>side:
        # Nearest integer dimension; exact integer round-half-up, at least 1.
        w,h=max(1,(2*w*side+largest)//(2*largest)),max(1,(2*h*side+largest)//(2*largest))
        src=src.resize((w,h),Image.Resampling.LANCZOS)
    if (w,h)==(side,side):
        return src.tobytes()
    canvas=Image.new(mode,(side,side),128 if mode=="L" else (128,128,128))
    canvas.paste(src,((side-w)//2,(side-h)//2))
    return canvas.tobytes()


def _image_key(raw, suffix, remaining_pixels, capture_view=None,fit_square=None):
    from PIL import Image, ImageFile
    expected="PNG" if suffix==".png" else "JPEG"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error",Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw),formats=["PNG","JPEG"]) as image:
                w,h=image.size
                if image.format!=expected:
                    raise ValueError("image contents do not match the named PNG/JPEG format")
                if w*h>MAX_IMAGE_PIXELS or w*h>remaining_pixels or min(w,h)<1:
                    raise ValueError("image dimensions exceed the local pixel limit")
                if capture_view is not None and fit_square is None and w*h>MAX_GRID_PIXELS:
                    raise ValueError("fixed-grid image input exceeds 4096 pixels")
                if getattr(image,"n_frames",1)!=1:
                    raise ValueError("use single-frame still images")
                image.verify()
            with Image.open(io.BytesIO(raw),formats=[expected]) as image:
                if ImageFile.LOAD_TRUNCATED_IMAGES:
                    raise ValueError("disable truncated-image decoding before checking files")
                image.load()
                if image.mode not in ("L","RGB") or "transparency" in image.info:
                    raise ValueError("use opaque 8-bit grayscale or RGB images; choose a conversion explicitly")
                if image.getexif().get(274,1)!=1:
                    raise ValueError("image has a rotation or reflection instruction; save its intended orientation first")
                mode=image.mode
                pixels=image.convert("RGB").tobytes()
                key=hashlib.sha256(struct.pack(">II",w,h)+pixels).hexdigest()
                feature = None
                if capture_view=="original-rgb":
                    feature=pixels if fit_square is None else fit_square_pixels(image,fit_square,"RGB")
                elif capture_view=="original-gray" and mode=="L":
                    feature=image.tobytes() if fit_square is None else fit_square_pixels(image,fit_square,"L")
                return key,w,h,mode,bool(image.info.get("icc_profile")),feature
    except (OSError,SyntaxError,Image.DecompressionBombError,Image.DecompressionBombWarning):
        raise ValueError("cannot decode a complete supported image within local limits") from None


def _group_counts(records,index,review_source):
    groups=defaultdict(list)
    for row in records:
        groups[row[index]].append(row)
    repeated=[g for g in groups.values() if len(g)>1]
    crossing=[g for g in repeated if len({r[3] for r in g})>1]
    selected=[g for g in crossing if review_source in {r[3] for r in g}]
    return {"distinct":len(groups),"repeated_groups":len(repeated),
            "records_in_repeated_groups":sum(map(len,repeated)),
            "groups_with_conflicting_known_answers":sum(len({r[2] for r in g if r[2]})>1 for g in repeated),
            "groups_in_multiple_sources":len(crossing),
            "groups_overlapping_reserved_source":len(selected) if review_source is not None else None,
            "records_in_overlapping_groups":sum(map(len,selected)) if review_source is not None else None}


def _counts(records):
    answers=Counter(row[2] for row in records if row[2])
    return {"records":len(records),"known_answers":sum(answers.values()),
            "blank_answers":len(records)-sum(answers.values()),"answer_categories":len(answers),
            "smallest_category_records":min(answers.values(),default=0)}


def read_image_table(path,root,image_column,target=None,*,source_column=None,capture_view=None,fit_square=None):
    """One bounded local file snapshot, with optional answers and pixel buffers."""
    try:
        from PIL import Image
    except ImportError:
        raise ValueError("install the optional local image support: pip install 'agentic-automl[images]'") from None
    if capture_view not in (None,"original-gray","original-rgb"):
        raise ValueError("invalid fixed-grid image view")
    if fit_square is not None and (type(fit_square) is not int or fit_square not in FIT_SQUARE_SIDES or capture_view is None):
        raise ValueError("explicitly choose square side 28, 32 or 64 and a color view")
    roles=[image_column]+([target] if target is not None else [])+([source_column] if source_column is not None else [])
    if any(not isinstance(c,str) or not c.strip() for c in roles) or len(set(roles))!=len(roles):
        raise ValueError("name distinct image path, answer and optional source columns")
    if not hasattr(os,"O_NOFOLLOW") or not hasattr(os,"O_DIRECTORY") or os.open not in os.supports_dir_fd:
        raise ValueError("safe local image-folder checking currently requires a POSIX system with descriptor-relative file access")
    with path.open("rb") as f:
        table=f.read(MAX_CSV_BYTES+1)
    if len(table)>MAX_CSV_BYTES:
        raise ValueError("image table exceeds the local CSV size limit")
    try:
        root_fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    except OSError:
        raise ValueError("choose an existing local image folder, not a symbolic link") from None
    records=[]
    total_bytes=total_pixels=profiles=0
    dimensions=Counter()
    modes=Counter()
    digest=hashlib.sha256()
    try:
        with io.TextIOWrapper(io.BytesIO(table),newline="",encoding="utf-8-sig") as stream:
            rows=_csv_records(stream)
            _,header=next(rows,(1,None))
            cols=_validated_columns(header)
            if not set(roles)<=set(cols):
                raise ValueError("CSV is missing a named image, answer or source column")
            indices=[cols.index(c) for c in roles]
            for line,row in rows:
                if len(records)>=MAX_IMAGE_ROWS or len(row)!=len(cols):
                    raise ValueError(f"CSV record starting at line {line}: too many records or wrong field count")
                label=row[indices[1]].strip() if target is not None else ""
                source=row[indices[-1]].strip() if source_column is not None else None
                if source=="":
                    raise ValueError(f"CSV record starting at line {line}: record source is blank")
                try:
                    parts=_safe_parts(row[indices[0]])
                    raw=_read_file(root_fd,parts)
                    total_bytes+=len(raw)
                    if total_bytes>MAX_TOTAL_BYTES:
                        raise ValueError("image files exceed the combined 500 MB limit")
                    raw_sha=hashlib.sha256(raw).hexdigest()
                    pixel,w,h,mode,profile,feature=_image_key(raw,PurePosixPath(parts[-1]).suffix.lower(),MAX_TOTAL_PIXELS-total_pixels,capture_view,fit_square)
                except ValueError as exc:
                    raise ValueError(f"CSV record starting at line {line}: {exc}") from None
                total_pixels+=w*h
                profiles+=profile
                modes[mode]+=1
                dimensions[w,h]+=1
                digest.update(bytes.fromhex(raw_sha))
                record=(raw_sha,pixel,label,source)
                records.append(record if capture_view is None else (*record,feature))
    finally:
        os.close(root_fd)
    if not records:
        raise ValueError("CSV has no image records")
    stats={"csv_sha256":hashlib.sha256(table).hexdigest(),
           "ordered_image_bytes_sha256":digest.hexdigest(),"unused_column_count":len(cols)-len(roles),
           "total_file_bytes":total_bytes,"total_decoded_pixels":total_pixels,
           "distinct_dimensions":len(dimensions),"width_range":[min(w for w,h in dimensions),max(w for w,h in dimensions)],
           "height_range":[min(h for w,h in dimensions),max(h for w,h in dimensions)],
           "image_modes":dict(modes),"images_with_color_profile":profiles}
    return stats,records


def prepare_image_audit(path,root,image_column,target,*,source_column=None,review_source=None,capture_view=None,fit_square=None):
    if not isinstance(target,str) or not target.strip():
        raise ValueError("name an answer column")
    if review_source is not None and (source_column is None or not isinstance(review_source,str) or not review_source.strip()):
        raise ValueError("reserve a named review source only with a named source column")
    stats,records=read_image_table(path,root,image_column,target,source_column=source_column,capture_view=capture_view,fit_square=fit_square)
    sources={r[3] for r in records}
    review_source=review_source.strip() if review_source is not None else None
    if review_source is not None and (review_source not in sources or len(sources)<2):
        raise ValueError("reserve an existing source with at least one different source for preparation")
    partitions=None if review_source is None else {
        "other_sources":_counts([r for r in records if r[3]!=review_source]),
        "reserved_source":_counts([r for r in records if r[3]==review_source])}
    report={"state":"image_data_checked_not_started","csv_sha256":stats["csv_sha256"],
            "ordered_image_bytes_sha256":stats["ordered_image_bytes_sha256"],"image_column":image_column,"target_column":target,
            "source_column":source_column,"review_source":review_source,"unused_column_count":stats["unused_column_count"],
            "source_count":len(sources) if source_column is not None else None,
            **_counts(records),**{k:v for k,v in stats.items() if k not in
                ("csv_sha256","ordered_image_bytes_sha256","unused_column_count")},
            "exact_file":_group_counts(records,0,review_source),"exact_decoded_rgb":_group_counts(records,1,review_source),
            "source_partitions":partitions,"training_started":False,
            "note":"Only named regular single-frame PNG/JPEG images under the selected folder were read. "
                   "RGB comparison includes dimensions and decoded pixels (grayscale expanded to RGB); color profiles are counted but not applied. "
                   "Different encodings may have identical pixels. No resizing, rotations, perceptual near-duplicate checks or source independence proof. "
                   "Counts are not a training split. No paths, image bytes, labels or unselected source names are returned. "
                   "The selected column names and reserved source may be private. No model was fitted."}
    return report,records


def check_image_data(path,root,image_column,target,**kwargs):
    return prepare_image_audit(path,root,image_column,target,**kwargs)[0]
