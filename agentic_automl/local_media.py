"""Shared bounded descriptor-relative local media reads."""
import os
import stat
from pathlib import PurePosixPath

from .bounded_io import read_bounded


def supports_safe_media_open(os_module=os):
    """Capabilities needed by the bounded reader; not a filesystem probe."""
    return (all(hasattr(os_module, name) for name in ("O_NOFOLLOW", "O_DIRECTORY", "O_NONBLOCK"))
            and getattr(os_module, "open", None) in getattr(os_module, "supports_dir_fd", ()))


def local_parts(value, suffixes, error):
    parts=value.split("/")
    if (len(value)>1024 or len(parts)>32 or any(not p or p in (".","..")
            or "\\" in p or ":" in p or "\x00" in p for p in parts)
            or PurePosixPath(value).suffix.lower() not in suffixes):
        raise ValueError(error)
    return parts


def read_regular_file(root_fd, parts, limit, kind, limit_error):
    fd=os.dup(root_fd)
    try:
        for part in parts[:-1]:
            next_fd=os.open(part,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=fd)
            os.close(fd)
            fd=next_fd
        media_fd=os.open(parts[-1],os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=fd)
        with os.fdopen(media_fd,"rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                raise ValueError(f"{kind} path is not a regular file")
            raw = read_bounded(f, limit, limit_error)
        return raw
    except OSError:
        raise ValueError(f"{kind} is missing, unreadable or a symbolic link inside the chosen folder") from None
    finally:
        os.close(fd)
