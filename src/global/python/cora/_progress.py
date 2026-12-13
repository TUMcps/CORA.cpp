"""_progress - cora.progress, the loop that shows its progress

The counting, the display and the nesting are the library's (cora/global/progress.h, bound as
cora.Progress); this module is only the loop. After the first second a long loop shows the line
"CORA progress (<name>):" with a bar, the count, the time and an estimate, redrawn in place on a
terminal and as a plain line every 10 s elsewhere; a loop inside another one's loop is a level
under it. cora.set_verbose("progress", False) switches it off.

    for k in cora.progress(1000, "steps"):
        ...
    for region in cora.progress(regions, "regions", keep=True):
        ...
    for i in cora.progress(None, "iterations"):      # no known length: the count and the time
        if done():
            break
"""

# Authors:       Claude Sonnet 5.5
# Written:       13-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: MATLAB CORA has no progress bar.

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import itertools
import os
import sys

from . import _cora


def progress(iterable, unit="", *, keep=False, verbose=None, name=None):
    """The elements of an iterable (or the numbers below an int), with the progress of the loop.

    Syntax:
        for x in cora.progress(iterable, unit)
        for k in cora.progress(n, unit)
        for k in cora.progress(None, unit)
        for x in cora.progress(iterable, unit, keep=True, verbose=False, name="run")

    Inputs:
        iterable - what to loop over: an int n (the numbers 0, ..., n-1), any iterable (its
          length is used if it has one), or None for a loop without a known length (the line shows
          the count and the time, no bar and no estimate; a break ends the line at the count
          reached)
        unit - what is counted, the label of the line ("steps")
        keep - whether the final line of an inner level stays after its loop ends; optional,
          default: False
        verbose - this loop's own setting of the "progress" switch; optional, default: the
          switches of cora.set_verbose
        name - the name in the header; optional, default: the function the user called, else the
          function or script that holds the loop

    Outputs:
        x - the elements of the iterable, or the numbers 0, 1, ...

    See also: cora.Progress, cora.set_verbose
    """
    # 1. what to loop over, and its length
    if iterable is None:
        items, total = itertools.count(), None
    elif isinstance(iterable, int):
        items, total = range(iterable), iterable
    else:
        items = iterable
        total = len(iterable) if hasattr(iterable, "__len__") else None
    # 2. the counter, named after the code that holds the loop unless a library call is running
    fallback = _holder_name(sys._getframe(1))
    counter = _cora.Progress(total, unit, keep, verbose, name or "", fallback)
    # 3. the loop: a step after each element, the line ended by a break or an exception as well
    try:
        for item in items:
            yield item
            counter.step()
    finally:
        counter.finish()


# ----------------------------------------  AUXILIARY  ----------------------------------------- #

def _holder_name(frame):
    """The function that holds the loop, or the script if it is the module itself."""
    name = frame.f_code.co_name
    if name != "<module>":
        return name
    script = frame.f_globals.get("__file__") or (sys.argv[0] if sys.argv else "")
    return os.path.splitext(os.path.basename(script))[0] or "python"


# ----------------------------------------  END OF CODE  ----------------------------------------- #
