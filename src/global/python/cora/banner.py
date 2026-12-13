"""banner - the two "CORA info (example):" blocks that every Python example prints

`import cora` calls `install()`; when the script being run is an example (a file named
`example_*.py`), the opening block is printed at once and the closing one when the interpreter
exits. The examples contain no code for it. A script that ends on an exception prints no closing
block, as the C++ examples (cora/global/banner.h) do not either. Both are infos of the library
(verbose output of the kind "banner"), switched off like any other: CORA_VERBOSE=banner=0.

    CORA info (example):
    ╰ <example> · CORA++ <version> · backend <name> · <n> threads
    CORA info (example):
    ╰ <example> done in <duration>
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       01-October-2026
# Last update:   13-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import atexit
import os
import sys
import time

from . import _cora


def install(backend_name, version):
    """Prints the opening block now and registers the closing one, if an example is running."""
    main = getattr(sys.modules.get("__main__"), "__file__", None)
    program = os.path.basename(main) if main else ""
    if not program.startswith("example_"):
        return
    start = time.perf_counter()
    failed = []
    _cora._print_info("example", f"{program} \u00b7 CORA++ {version()} \u00b7 backend "
                      f"{backend_name()} \u00b7 {_cora.num_threads()} threads", "banner")

    hook = sys.excepthook

    def note_failure(*exception):
        failed.append(True)
        hook(*exception)

    sys.excepthook = note_failure

    def footer():
        if not failed:
            seconds = time.perf_counter() - start
            _cora._print_info("example", f"{program} done in {_cora.format_duration(seconds)}",
                              "banner", seconds)

    atexit.register(footer)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
