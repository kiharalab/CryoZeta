# Copyright (C) 2026 KiharaLab, Purdue University
# SPDX-License-Identifier: GPL-3.0-or-later

import ctypes
import gc


def release_host_memory() -> None:
    """Collect garbage and return freed glibc heap pages to the OS.

    Freed host tensors and many small objects (CCD tables) stay in the glibc
    heap and count toward RSS. This is a no-op for the trim step when glibc's
    malloc_trim is unavailable (non-glibc libc, non-Linux).
    """
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass
