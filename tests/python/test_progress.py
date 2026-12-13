"""test_progress - cora.progress, the loop of the progress line, in Python

The counter is the C++ one (cora.Progress); the loop counts a step after each element, takes an int,
any iterable or None, ends its line at the count reached by a break, and names its header after the
function that holds it. The clock and the terminal are replaced, so that a run of minutes takes no
time.
"""

# Authors:       Claude Sonnet 5.5
# Written:       13-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: MATLAB CORA has no progress bar.

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import contextlib
import io
import unittest

import cora


class _Terminal(io.StringIO):
    """A stream of UTF-8 that is no terminal: the plain style."""

    @property
    def encoding(self):
        return "utf-8"


class _Run:
    """A fake clock, and what a loop prints on a stream that is no terminal."""

    def __enter__(self):
        self.moment = [0.0]
        self.out = _Terminal()
        cora._cora._set_progress_clock(lambda: self.moment[0], 1.0, 0.1, 10.0)
        self.redirect = contextlib.redirect_stderr(self.out)
        self.redirect.__enter__()
        return self

    def __exit__(self, *exception):
        self.redirect.__exit__(*exception)
        cora._cora._set_progress_clock(None)
        cora.reset_verbose()

    def advance(self, seconds):
        self.moment[0] += seconds

    def text(self):
        return self.out.getvalue()


def _holder():
    """A function that holds a loop, to be named in its header."""
    with _Run() as run:
        for _ in cora.progress(4, "steps"):
            run.advance(1.0)
    return run.text()


class Progress(unittest.TestCase):
    # an int, an iterable and a count without a length
    def test_an_int_an_iterable_and_none(self):
        with _Run() as run:
            counted = [k for k in cora.progress(5, "steps", name="demo")]
            self.assertEqual(counted, [0, 1, 2, 3, 4])
            # an iterable with a length, and one without
            regions = [3, 1, 4]
            self.assertEqual([r for r in cora.progress(regions, "regions", name="demo")], regions)
            self.assertEqual(sum(1 for _ in cora.progress(iter(regions), "regions", name="demo")), 3)
        # no clock moved during the loops, so nothing is printed
        self.assertEqual(run.text(), "")

    # the final line has the count and the time, no estimate
    def test_the_final_line(self):
        with _Run() as run:
            for _ in cora.progress(10, "steps", name="demo"):
                run.advance(0.5)
        self.assertEqual(run.text(), "CORA progress (demo): steps 10/10 · 5.0 s\n")

    # half a second is below the first second
    def test_a_short_run_prints_nothing(self):
        with _Run() as run:
            for _ in cora.progress(10, "steps", name="demo"):
                run.advance(0.05)
        self.assertEqual(run.text(), "")

    # a break ends the line at the count reached
    def test_an_unknown_length_and_an_early_break(self):
        with _Run() as run:
            for k in cora.progress(None, "iterations", name="demo"):
                run.advance(0.5)
                if k == 6:
                    break
        self.assertEqual(run.text(), "CORA progress (demo): iterations 6 · 3.5 s\n")

    # outside a call of the library, the header is the function with the loop
    def test_the_header_names_the_function_that_holds_the_loop(self):
        self.assertTrue(_holder().startswith("CORA progress (_holder): steps 4/4"))

    # the kind off, and the call's own setting
    def test_the_switches(self):
        with _Run() as run:
            cora.set_verbose("progress", False)
            for _ in cora.progress(10, "steps", name="demo"):
                run.advance(1.0)
            cora.reset_verbose()
            for _ in cora.progress(10, "steps", name="demo", verbose=False):
                run.advance(1.0)
        self.assertEqual(run.text(), "")

    # an inner level's final line stays only with keep
    def test_nested_loops_and_keep(self):
        with _Run() as run:
            for _ in cora.progress(2, "instances", name="demo"):
                for _ in cora.progress(8, "regions", keep=True):
                    run.advance(0.125)
                run.advance(0.0)
            for _ in cora.progress(3, "steps", name="again"):
                run.advance(1.0)
        self.assertEqual(run.text().count("instances > regions 8/8"), 2)

    # the counter without a loop, as a threaded loop uses it
    def test_the_counter_by_hand(self):
        with _Run() as run:
            with cora.Progress(100, "steps", name="demo") as p:
                p.step(30)
                run.advance(4.0)
                p.step(20)
                self.assertEqual((p.count, p.total, p.unit), (50, 100, "steps"))
        self.assertEqual(run.text(), "CORA progress (demo): steps 50/100 · 4.0 s\n")


# ----------------------------------------  END OF CODE  ----------------------------------------- #
