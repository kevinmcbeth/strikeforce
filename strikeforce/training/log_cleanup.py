"""Log and checkpoint cleanup to prevent disk bloat during long training runs."""

from __future__ import annotations

import os
from pathlib import Path


def get_dir_size_bytes(path: str) -> int:
    """Recursively compute total size of a directory in bytes."""
    total = 0
    for dirpath, _dirnames, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            try:
                total += os.path.getsize(fp)
            except OSError:
                pass
    return total


def cleanup_logs_and_checkpoints(
    log_dir: str,
    checkpoint_dir: str,
    max_size_gb: float = 20.0,
    protected: set[str] | None = None,
) -> int:
    """Delete old files to stay under max_size_gb.

    Deletion priority:
    1. Old TensorBoard event files (oldest first, keep newest)
    2. Old non-protected checkpoints (oldest first)
    3. Old plot images

    Protected paths (relative or absolute) are never deleted.

    Returns number of files deleted.
    """
    if protected is None:
        protected = set()

    max_bytes = max_size_gb * 1024**3
    total_size = get_dir_size_bytes(log_dir) + get_dir_size_bytes(checkpoint_dir)
    if total_size <= max_bytes:
        return 0

    deleted = 0

    def _is_protected(filepath: str) -> bool:
        p = Path(filepath)
        for prot in protected:
            if p.name == prot or str(p).endswith(prot) or prot in str(p):
                return True
        return False

    def _collect_files(directory: str, pattern_fn) -> list[tuple[str, float, int]]:
        """Collect files matching pattern, sorted oldest first."""
        files = []
        for dirpath, _dirnames, filenames in os.walk(directory):
            for f in filenames:
                fp = os.path.join(dirpath, f)
                if _is_protected(fp):
                    continue
                if pattern_fn(f):
                    try:
                        stat = os.stat(fp)
                        files.append((fp, stat.st_mtime, stat.st_size))
                    except OSError:
                        pass
        files.sort(key=lambda x: x[1])  # oldest first
        return files

    # 1. TensorBoard event files (keep at least the newest one)
    tb_files = _collect_files(
        log_dir, lambda f: f.startswith("events.out.tfevents")
    )
    if len(tb_files) > 1:
        for fp, _mtime, size in tb_files[:-1]:
            if total_size <= max_bytes:
                break
            try:
                os.remove(fp)
                total_size -= size
                deleted += 1
            except OSError:
                pass

    if total_size <= max_bytes:
        return deleted

    # 2. Old non-protected checkpoints
    ckpt_files = _collect_files(
        checkpoint_dir, lambda f: f.endswith(".zip")
    )
    for fp, _mtime, size in ckpt_files:
        if total_size <= max_bytes:
            break
        try:
            os.remove(fp)
            total_size -= size
            deleted += 1
        except OSError:
            pass

    if total_size <= max_bytes:
        return deleted

    # 3. Old plot images
    plot_files = _collect_files(
        log_dir, lambda f: f.endswith((".png", ".jpg"))
    )
    for fp, _mtime, size in plot_files:
        if total_size <= max_bytes:
            break
        try:
            os.remove(fp)
            total_size -= size
            deleted += 1
        except OSError:
            pass

    return deleted
