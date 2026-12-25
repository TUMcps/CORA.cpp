"""replay - puts each deliberate error back into the library and asks whether a certificate test fails

The verdicts in docs/coverage/mutations/*.jsonl (certified_lines.py) are claims; this script tests them. For
each error it changes a copy of src/ and include/, compiles the objects that read the changed file, links them
with the other objects of the build into a library of its own and runs the tests named in "tests" with it; a
test that reads the file is compiled again too, as it holds the header's inline functions.
First every test runs on the unchanged library, the build's own and one that this script linked: it must pass
on both, with an oracle that serves its operations. An error is caught by a failed check ("FAIL: ") or a crash
of the test. A test over its time or memory, or whose oracle did not start, died or refused, says nothing
without a failed check: the error is neither caught nor missed.

Syntax:
          python scripts/coverage/replay.py --build-dir <dir> [--jobs N] [--only ID]... [--verdict K]...
                                            [--timeout S]

Inputs:
          a finished build with the tests (the preset dev: CORACPP_SHARED=ON, Ninja), of the sources of this tree

Outputs:
          one line per error (its id, its verdict in the file, the outcome), then how many of each outcome

Exit code:
          0 if every error with verdict K is caught and none with verdict B is, else 1
"""

# Authors:       Claude Opus 5.6
# Written:       24-December-2026
# Last update:   25-December-2026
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
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path


HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))

import certified_lines  # noqa: E402


REPO = HERE.parents[1]
LIBRARY = "libcora.so"
# the most memory of a replayed test, in bytes: far more than any test needs
MEMORY = 12 * 2**30
# what a test prints whose oracle did not start, died or refused the request (oracle_testing.h, oracle.cpp)
NO_ORACLE = (r"CORACPP_REQUIRE_ORACLE is set, but|cannot start the oracle process|cannot create the pipes to the "
             r"oracle|the oracle process ended without answering|the oracle failed: ")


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
    tests = sorted({t for e in entries for t in e["tests"] if t in build.tests})
    with ThreadPoolExecutor(args.jobs) as pool:
        # the control: the build's own library, then one linked as that of an error is
        with tempfile.TemporaryDirectory(prefix="replay-") as folder:
            build.link_library({}, Path(folder))
            for library, name in ((None, "the build's"), (folder, "linked again")):
                broken = [f"{t}: {outcome}" for t, outcome in
                          zip(tests, pool.map(partial(build.run_test, library=library), tests), strict=True)
                          if outcome != "passed"]
                if broken:
                    print(f"do not pass on the unchanged library ({name}):\n  " + "\n  ".join(broken))
                    return 1
        print(f"control: {len(tests)} tests pass on the unchanged library, the build's and linked again")
        # every error, and whether the file's verdict holds
        # printed as they come, in the order of the entries, so that a long run shows its state
        outcomes, wrong = [], 0
        for e, outcome in zip(entries, pool.map(build.replay, entries), strict=True):
            holds = outcome.startswith("caught") if e["verdict"] == "K" else outcome == "missed"
            wrong += not holds
            outcomes.append(outcome)
            print(f"{e['id']}  {e['verdict']}  {outcome}{'' if holds else '   <- the file says otherwise'}", flush=True)
    crashed = sum(o.startswith("caught (crash)") for o in outcomes)
    caught, missed = sum(o.startswith("caught") for o in outcomes), outcomes.count("missed")
    print(f"replay: {caught} of {len(entries)} errors caught ({crashed} of them by a crash without a failed "
          f"check), {missed} missed, {len(entries) - caught - missed} neither; {wrong} verdicts do not hold")
    return 1 if wrong else 0


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

class Build:
    """A finished Ninja build whose library can be linked again with some objects replaced."""

    def __init__(self, root, build, timeout, jobs):
        self.root, self.build, self.timeout = Path(root).resolve(), build, timeout
        # one pool for all errors: a public header alone has a thousand objects
        self.compilers = ThreadPoolExecutor(jobs)
        # the command and the read files of every object, the link of the library
        self.objects, self.libraries = link_inputs(build)
        self.commands = {e["output"]: e["command"] for e in json.loads(self.ninja("-t", "compdb"))}
        self.readers = readers(self.ninja("-t", "deps"), build)
        self.link = self.link_command(LIBRARY)
        # the program, the environment and the folder of every ctest entry
        shown = subprocess.run(["ctest", "--test-dir", str(build), "--show-only=json-v1"], check=True, text=True,
                               stdout=subprocess.PIPE).stdout
        self.tests = {t["name"]: (t["command"], {p["name"]: p["value"] for p in t["properties"]})
                      for t in json.loads(shown)["tests"] if "command" in t}

    def ninja(self, *arguments):
        return subprocess.run(["ninja", *arguments], cwd=self.build, check=True, text=True,
                              stdout=subprocess.PIPE).stdout

    def link_command(self, target):
        """The command that links a target, without the empty steps around it."""
        command = self.ninja("-t", "commands", target).strip().splitlines()[-1]
        return command.removeprefix(": && ").removesuffix(" && :")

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
            crash, unclear = None, None
            # the pass of a backend that this build lacks (torch) is replayed on another machine
            tests = [test for test in entry["tests"] if test in self.tests]
            if entry["tests"] and not tests:
                return "no test in this build"
            for test in tests:
                program = self.make_test(test, entry["file"], copy)
                outcome = self.run_test(test, copy, program) if program else "does not compile"
                # a failed check of a later test says more than a crash
                if outcome == "failed":
                    return f"caught by {test}"
                if outcome == "crashed":
                    crash = crash or f"caught (crash) by {test}"
                elif outcome != "passed":
                    unclear = unclear or f"{outcome} ({test})"
            return crash or unclear or "missed"

    def make_library(self, name, copy):
        """Compiles the objects that read the file `name` from the copy and links the library there."""
        members = set(self.objects)
        items = [item for item in self.readers.get(str(self.root / name), []) if item in members]
        if not items:
            raise ValueError(f"no object of the library reads {name}")
        replaced = {item: str(copy / f"{number}.o") for number, item in enumerate(items)}
        if not all(self.compilers.map(lambda item: self.compile(item, replaced[item], copy), items)):
            return False
        self.link_library(replaced, copy)
        return True

    def link_library(self, replaced, copy):
        """Links the library into the folder `copy`, with the objects `{of the build: the new one}`."""
        response = copy / "link.rsp"
        response.write_text("\n".join([replaced.get(item, item) for item in self.objects] + self.libraries) + "\n",
                            encoding="utf-8")
        command = re.sub(r"@\S+", f"@{response}", self.link).replace(f"-o {LIBRARY}", f"-o {copy / LIBRARY}")
        subprocess.run(shlex.split(command), cwd=self.build, check=True, stdout=subprocess.DEVNULL)

    def make_test(self, test, name, copy):
        """The program of a test; compiled again if it reads the file `name` (the functions of a header are in
        the program too). None if that fails."""
        program = Path(self.tests[test][0][0])
        target = os.path.relpath(program, self.build)
        item = f"CMakeFiles/{program.name}.dir/tests/{test.split(':')[0]}.cpp.o"
        if item not in self.readers.get(str(self.root / name), []):
            return program
        changed = copy / program.name
        if not self.compile(item, f"{changed}.o", copy):
            return None
        command = self.link_command(target).replace(item, f"{changed}.o").replace(f"-o {target}", f"-o {changed}")
        subprocess.run(shlex.split(command), cwd=self.build, check=True, stdout=subprocess.DEVNULL)
        return changed

    def compile(self, item, target, copy):
        """Whether an object compiles from the copy, by its command in the build with the paths changed."""
        command = self.commands[item].replace(f"-o {item}", f"-o {target}")
        for part in ("src", "include"):
            command = re.sub(re.escape(f"{self.root}/{part}") + r"(?=[/\s]|$)", f"{copy}/{part}", command)
        # the build's own dependency file stays; an unused variable is no reason to refuse an error
        command = re.sub(r"-MF \S+", f"-MF {target}.d", command) + " -Wno-error"
        return subprocess.run(command, shell=True, cwd=self.build, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL).returncode == 0

    def run_test(self, test, library=None, program=None):
        """The outcome (outcome_of) of a ctest entry, with the library in the folder `library`."""
        command, properties = self.tests[test]
        environment = {**os.environ, **dict(v.split("=", 1) for v in properties.get("ENVIRONMENT", [])),
                       "CORACPP_REQUIRE_ORACLE": "1"}
        if library:
            environment["LD_LIBRARY_PATH"] = f"{library}:{environment.get('LD_LIBRARY_PATH', '')}"
        # a session of its own (a late test leaves its oracle running), memory bounded by `prlimit`
        limited = ["prlimit", f"--data={MEMORY}", str(program or command[0]), *command[1:]]
        process = subprocess.Popen(limited, text=True, errors="replace", stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, env=environment,
                                   cwd=properties.get("WORKING_DIRECTORY", self.build), start_new_session=True)
        late = threading.Event()
        timer = threading.Timer(self.timeout, lambda: (late.set(), end_session(process.pid)))
        timer.start()
        output, _ = process.communicate()
        timer.cancel()
        end_session(process.pid)
        if process.returncode == properties.get("SKIP_RETURN_CODE"):
            raise ValueError(f"{test}: skipped")
        return outcome_of(output, process.returncode, late.is_set())


def end_session(leader):
    """Ends the processes of a session that are left, if any."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(leader, signal.SIGKILL)


def outcome_of(output, code, late):
    """The outcome of a test program: "passed"; "failed", with a failed check; "crashed", ended by a signal (an
    exception that nobody takes is one); "timeout", also out of memory or ended from outside; "no oracle", its
    oracle did not start, died or refused; "no failed check", any other end with an error."""
    # the oracle's own words, as some checks are about a program out of memory
    memory = r"bad_alloc|INTERNAL PANIC: out of memory"
    stopped = late or code in (-signal.SIGKILL, -signal.SIGTERM) or re.search(memory, output)
    if not (code or stopped):
        return "passed"
    # a check that failed before the end has noticed the error
    if re.search(rf"^FAIL: (?!.*(?:{memory}|{NO_ORACLE}))", output, re.M):
        return "failed"
    if stopped:
        return "timeout"
    if re.search(NO_ORACLE, output):
        return "no oracle"
    return "crashed" if code < 0 else "no failed check"


def readers(text, build):
    """`{path: [objects]}`: which objects read a file, from `ninja -t deps`."""
    out, item = {}, None
    for line in text.splitlines():
        if line and not line[0].isspace():
            item = line.split(": #deps")[0]
        elif line.strip():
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
