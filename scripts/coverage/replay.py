"""replay - puts each deliberate error back into the library and asks whether a certificate test fails

The verdicts in docs/coverage/mutations/*.jsonl (certified_lines.py) are claims; this script tests them. For
each error it changes a copy of src/ and include/, compiles the objects that read the changed file, links them
with the other objects of the build into a library of its own and runs the tests named in "tests" with it.
First every test runs on the unchanged library: it must pass, with an oracle that serves its operations. A timeout
without a failed check says nothing: the error is neither caught nor missed.

Syntax:
          python scripts/coverage/replay.py --build-dir <dir> [--jobs N] [--only ID]... [--verdict K]...
                                            [--timeout S]

Inputs:
          a finished build with the tests (the preset dev: CORACPP_SHARED=ON, Ninja), of the sources of this tree

Outputs:
          one line per error: its id, its verdict in the file, and "caught", "missed", "timeout" or "does not compile"

Exit code:
          0 if every error with verdict K is caught and none with verdict B is, else 1
"""

# Authors:       Claude Opus 5.6
# Written:       24-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import contextlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))

import certified_lines  # noqa: E402


REPO = HERE.parents[1]
LIBRARY = "libcora.so"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--build-dir", default="build/dev")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--only", action="append", default=[], help="an id; may be given several times")
    parser.add_argument("--verdict", action="append", default=[], help="default: K and B")
    parser.add_argument("--timeout", type=int, default=600, help="seconds per test (default 600)")
    args = parser.parse_args()
    problems = certified_lines.check(REPO)
    if problems:
        print("\n".join(problems))
        return 1
    wanted = args.verdict or ["K", "B"]
    entries = [e for e in certified_lines.mutations(REPO)
               if (e["id"] in args.only if args.only else e["verdict"] in wanted)]
    build = Build(REPO, Path(args.build_dir).resolve(), args.timeout, args.jobs)
    # an error can only be caught by a test that passes without it
    tests = sorted({t for e in entries for t in e["tests"]})
    with ThreadPoolExecutor(args.jobs) as pool:
        broken = [t for t, outcome in zip(tests, pool.map(lambda t: build.run_test(t, None), tests), strict=True)
                  if outcome != "passed"]
        if broken:
            print("fail on the unchanged library:\n  " + "\n  ".join(broken))
            return 1
        outcomes = list(pool.map(build.replay, entries))
    wrong = 0
    for e, outcome in zip(entries, outcomes, strict=True):
        holds = outcome.startswith("caught") if e["verdict"] == "K" else outcome == "missed"
        wrong += not holds
        print(f"{e['id']}  {e['verdict']}  {outcome}{'' if holds else '   <- the file says otherwise'}")
    caught = sum(o.startswith("caught") for o in outcomes)
    print(f"replay: {caught} of {len(entries)} errors caught, {wrong} verdicts do not hold")
    return 1 if wrong else 0


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

class Build:
    """A finished Ninja build whose library can be linked again with some objects replaced."""

    def __init__(self, root, build, timeout, jobs):
        self.root, self.build, self.timeout = Path(root).resolve(), build, timeout
        # one pool for all errors: a public header alone has a thousand objects
        self.compilers = ThreadPoolExecutor(jobs)
        # the command and the read files of every object of the library
        self.objects, self.libraries = link_inputs(self.build)
        members = set(self.objects)
        self.commands = {}
        for entry in json.loads(self.ninja("-t", "compdb")):
            if entry["output"] in members:
                self.commands[entry["output"]] = entry["command"]
        self.readers = readers(self.ninja("-t", "deps"), self.build, members)
        self.link = self.ninja("-t", "commands", LIBRARY).strip().splitlines()[-1]
        self.link = self.link.removeprefix(": && ").removesuffix(" && :")

    def ninja(self, *arguments):
        return subprocess.run(["ninja", *arguments], cwd=self.build, check=True, text=True,
                              stdout=subprocess.PIPE).stdout

    def replay(self, entry):
        """What the tests of one deliberate error say about the library that holds it."""
        with tempfile.TemporaryDirectory(prefix="replay-") as folder:
            copy = Path(folder)
            for part in ("src", "include"):
                shutil.copytree(self.root / part, copy / part)
            changed = copy / entry["file"]
            changed.write_text(changed.read_text(encoding="utf-8").replace(entry["old"], entry["new"]),
                               encoding="utf-8")
            if not self.make_library(entry["file"], copy):
                return "does not compile"
            late = False
            for test in entry["tests"]:
                outcome = self.run_test(test, copy)
                if outcome == "failed":
                    return f"caught by {test}"
                late = late or outcome == "timeout"
            return "timeout" if late else "missed"

    def make_library(self, name, copy):
        """Compiles the objects that read the file `name` from the copy and links the library there."""
        items = self.readers.get(str(self.root / name), [])
        if not items:
            raise ValueError(f"no object of the library reads {name}")
        replaced = {item: str(copy / f"{number}.o") for number, item in enumerate(items)}
        if not all(self.compilers.map(lambda item: self.compile(item, replaced[item], copy), items)):
            return False
        response = copy / "link.rsp"
        response.write_text("\n".join([replaced.get(item, item) for item in self.objects] + self.libraries) + "\n",
                            encoding="utf-8")
        command = re.sub(r"@\S+", f"@{response}", self.link).replace(f"-o {LIBRARY}", f"-o {copy / LIBRARY}")
        subprocess.run(shlex.split(command), cwd=self.build, check=True, stdout=subprocess.DEVNULL)
        return True

    def compile(self, item, target, copy):
        """Whether an object compiles from the copy, by its command in the build with the paths changed."""
        command = self.commands[item].replace(f"-o {item}", f"-o {target}")
        for part in ("src", "include"):
            command = re.sub(re.escape(f"{self.root}/{part}") + r"(?=[/\s]|$)", f"{copy}/{part}", command)
        # the build's own dependency file stays as it is
        command = re.sub(r"-MF \S+", f"-MF {target}.d", command)
        return subprocess.run(command, shell=True, cwd=self.build, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL).returncode == 0

    def run_test(self, test, library):
        """"passed", "failed" or "timeout" of one ctest entry, with the library in the folder `library`."""
        environment = {**os.environ, "CORACPP_REQUIRE_ORACLE": "1"}
        if library:
            environment["LD_LIBRARY_PATH"] = f"{library}:{environment.get('LD_LIBRARY_PATH', '')}"
        # in a session of its own: a test over its time leaves its oracle running
        process = subprocess.Popen(["ctest", "--test-dir", str(self.build), "-V", "-R", f"^{re.escape(test)}$",
                                    "--timeout", str(self.timeout)], text=True, errors="replace",
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=environment,
                                   start_new_session=True)
        output, _ = process.communicate()
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        return outcome_of(output, process.returncode, test)


def outcome_of(output, code, test):
    """"passed", "failed" or "timeout" from the output of ctest -V for one test."""
    if not re.search(r"tests (?:passed|failed) out of 1$", output, re.M) or "***Skipped" in output:
        raise ValueError(f"{test}: not run by ctest")
    # a check that failed before the time was up has noticed the error
    if "***Timeout" in output and not re.search(r"^\d+: FAIL: ", output, re.M):
        return "timeout"
    return "failed" if code else "passed"


def readers(text, build, members):
    """`{path: [objects]}`: which objects of the library read a file, from `ninja -t deps`."""
    out, item = {}, None
    for line in text.splitlines():
        if line and not line[0].isspace():
            item = line.split(": #deps")[0]
        elif line.strip() and item in members:
            path = os.path.normpath(os.path.join(build, line.strip()))
            out.setdefault(path, []).append(item)
    return out


def link_inputs(build):
    """`(objects, libraries)` of the rule of build.ninja that links the library, in its order."""
    text = (Path(build) / "build.ninja").read_text(encoding="utf-8").replace("$\n", "")
    head, *settings = re.search(rf"^build {re.escape(LIBRARY)}: .*\n(?:[ \t]+.*\n)*", text, re.M).group(0).splitlines()
    # after the rule's name the objects, then `|` and what the link only waits for
    objects = head.split(": ", 1)[1].split(" | ")[0].split(" || ")[0].split()[1:]
    libraries = [line.split("=", 1)[1] for line in settings if line.strip().startswith("LINK_LIBRARIES =")]
    return objects, shlex.split(" ".join(libraries))


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
