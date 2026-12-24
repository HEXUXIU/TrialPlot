"""Bounded byte reads without allocating the configured cap for small files."""
import os
import stat

CHUNK=64*1024


def read_bounded(handle,limit,error):
    """Read up to EOF or fail if more than limit bytes are present.

    A regular file's current remaining size is a sizing hint, not an
    assertion of immutability. The actual bytes and overflow probe remain
    authoritative. Do not reopen a checked path or return a truncated result.
    """
    if type(limit) is not int or limit<0:
        raise ValueError("byte limit must be a nonnegative integer")
    hint=None
    try:
        st=os.fstat(handle.fileno())
        if stat.S_ISREG(st.st_mode):
            hint=max(0,st.st_size-handle.tell())
    except (AttributeError,OSError,ValueError):
        pass
    if hint is not None and hint>limit:
        raise ValueError(error)
    first=handle.read(min(limit+1,CHUNK if hint is None else hint+1))
    total=len(first)
    if total>limit:
        raise ValueError(error)
    # No large second read just to discover EOF on a small/stable file.
    extra=handle.read(1)
    if not extra:
        return first
    total+=len(extra)
    if total>limit:
        raise ValueError(error)
    chunks=[first,extra]
    while True:
        block=handle.read(min(CHUNK,limit+1-total))
        if not block:
            return b"".join(chunks)
        total+=len(block)
        if total>limit:
            raise ValueError(error)
        chunks.append(block)
