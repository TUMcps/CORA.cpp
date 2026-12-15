"""test_mcp - the MCP server over pipes: the protocol, the tools, live objects, C++ and Python alike

The program cora-mcp of C++ (<build>/bin) and the command cora-mcp of the package (cora.mcp.main)
answer one session of messages on their stdin; their replies are the same, byte for byte but the
seconds of run. A Python script that calls cora.mcp.serve() and the C++ program
tests/global/test_mcp --serve serve the same zonotope as `Z`; objects and inspect give the same
data. The tool run stops at its time limit and gives its output with LF; eval runs only when allowed.
The tool guide gives the list of the docs, a table of contents and a section, the same in both; the
tool source the code of a name and a whole file from the package's copies, and refuses a path out.
"""

# Authors:       Claude Opus 5.5
# Written:       15-December-2026
# Last update:   15-December-2026
# Reviewed:      ---

# CORA.cpp only: MATLAB CORA has no server for AI assistants.

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import json
import os
import subprocess
import sys
import unittest

import cora


PACKAGE = os.path.dirname(os.path.abspath(cora.__file__))
BUILD = os.path.dirname(PACKAGE)
PROGRAM = os.path.join(BUILD, "bin", "cora-mcp")
SERVING = os.path.join(BUILD, "tests", "global", "test_mcp")

# the zonotope of tests/global/test_mcp.cpp
ZONOTOPE = ("from cora import Tensor\nfrom cora.sets import Zonotope\n"
            "Z = Zonotope(Tensor([1.0, 0.0]), Tensor([[1.0, 0.0], [0.5, 1.0], [0.0, 0.2]]))\n")


def _request(number, method, params=None):
    """A JSON-RPC request."""
    return {"jsonrpc": "2.0", "id": number, "method": method, "params": params or {}}


def _call(number, tool, arguments=None):
    """A request of tools/call."""
    return _request(number, "tools/call", {"name": tool, "arguments": arguments or {}})


def _session(command, messages, environment=None):
    """The replies of a server to the messages, one per line on its stdin."""
    lines = "".join((m if isinstance(m, str) else json.dumps(m)) + "\n" for m in messages)
    done = subprocess.run(command, input=lines, capture_output=True, text=True, encoding="utf-8",
                          timeout=300, env=environment, check=False)
    if done.returncode != 0:
        raise AssertionError(f"{command} ended with {done.returncode}: {done.stderr}")
    return [json.loads(line) for line in done.stdout.splitlines()]


def _python_server(*args):
    """The command cora-mcp of the package."""
    return [sys.executable, "-c", "import sys, cora.mcp; sys.exit(cora.mcp.main())", *args]


def _serving(script):
    """A Python process that runs the script, which ends in cora.mcp.serve(...)."""
    return [sys.executable, "-c", script]


MESSAGES = [
    _request(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                               "clientInfo": {"name": "test", "version": "1"}}),
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
    _request(2, "tools/list"),
    _call(3, "search", {"query": "zonotope reduce", "limit": 5}),
    _call(4, "help", {"name": "LinearSys.reach", "argument": "alg"}),
    _call(5, "help", {"name": "Zonotop.reduse"}),
    _call(6, "guide"),
    _call(7, "examples", {"query": "reach", "language": "cpp"}),
    _call(8, "examples", {"name": "example_zonotope_01"}),
    _call(9, "run", {"code": "print(sum(range(10)))"}),
    _request(10, "resources/list"),
    _request(11, "no/such"),
    "{not json",
    # the docs of guide by level: a table of contents, a section, two errors, a resource
    _call(12, "guide", {"name": "contributing"}),
    _call(13, "guide", {"name": "contributing", "section": "build and"}),
    _call(14, "guide", {"name": "nothing"}),
    _call(15, "guide", {"name": "contributing", "section": "nowhere"}),
    _request(16, "resources/read", {"uri": "cora://docs/readme"}),
    # source: a name, a header by its path, a path that climbs out, an unknown name
    _call(17, "source", {"name": "Zonotope.reduce"}),
    _call(18, "source", {"path": "include/cora/sets/zonotope/zonotope.h"}),
    _call(19, "source", {"path": "src/../CMakeLists.txt"}),
    _call(20, "source", {"name": "Zonotop.reduse"}),
]


# The protocol ------------------------------------------------------------------------------------

class Protocol(unittest.TestCase):
    def test_a_session_of_the_package(self):
        replies = _session(_python_server(), MESSAGES)
        self.assertEqual(len(replies), len(MESSAGES) - 1, "no reply to the notification")
        self.assertEqual(replies[0]["result"]["protocolVersion"], "2025-06-18")
        names = [t["name"] for t in replies[1]["result"]["tools"]]
        self.assertEqual(names, ["search", "help", "guide", "examples", "source", "run"])
        found = replies[2]["result"]["structuredContent"]["results"]
        self.assertIn("Zonotope.reduce", [r["name"] for r in found])
        self.assertIn("standard", json.dumps(replies[3]["result"]["structuredContent"]))
        # an error of a tool, the guide, the examples, run, the resources, two protocol errors
        self.assertTrue(replies[4]["result"]["isError"])
        self.assertIn("# CORA++ for AI assistants", replies[5]["result"]["content"][0]["text"])
        listed = replies[6]["result"]["structuredContent"]
        self.assertTrue(listed["count"] > 0 and all(e["language"] == "cpp" for e in listed["examples"]))
        self.assertTrue(replies[7]["result"]["content"][0]["text"].startswith('"""example_zonotope_01'),
                        "a name without folder: the example in the language of the server")
        self.assertEqual(replies[8]["result"]["structuredContent"]["stdout"].strip(), "45")
        self.assertEqual(replies[9]["result"]["resources"][0]["uri"], "cora://guide")
        self.assertEqual(replies[10]["error"]["code"], -32601)
        self.assertEqual(replies[11]["error"]["code"], -32700)

    def test_the_docs_by_level(self):
        # the list after AGENTS.md, a table of contents, a section, two errors, a resource
        replies = _session(_python_server(), MESSAGES)
        self.assertIn("- `contributing` (contributor, ", replies[5]["result"]["content"][0]["text"])
        contents = replies[12]["result"]["structuredContent"]
        self.assertEqual(contents["path"], "docs/CONTRIBUTING.md")
        self.assertIn({"level": 2, "heading": "Build and test"},
                      [{k: s[k] for k in ("level", "heading")} for s in contents["sections"]])
        self.assertTrue(replies[13]["result"]["content"][0]["text"].startswith("## Build and test\n"))
        self.assertTrue(replies[14]["result"]["isError"])
        self.assertIn("contributing", replies[14]["result"]["content"][0]["text"])
        self.assertTrue(replies[15]["result"]["isError"])
        self.assertIn('"Build and test"', replies[15]["result"]["content"][0]["text"])
        self.assertTrue(replies[16]["result"]["contents"][0]["text"].startswith("# CORA++"))
        uris = [r["uri"] for r in replies[9]["result"]["resources"]]
        self.assertIn("cora://docs/contributing", uris)
        # the package ships the docs at their paths in the repository
        self.assertTrue(os.path.isfile(os.path.join(PACKAGE, "docs", "CONTRIBUTING.md")))

    def test_the_code_of_a_name_and_a_file(self):
        # the declaration and the file of a name, a header whole, two errors; the package's own copies
        replies = _session(_python_server(), MESSAGES)
        code = replies[17]["result"]["structuredContent"]
        self.assertEqual(code["declarations"][0]["header"], "cora/sets/zonotope/zonotope.h")
        self.assertIn("reduce(", code["declarations"][0]["text"])
        self.assertEqual([f["path"] for f in code["implementations"]], ["src/sets/zonotope/reduce.cpp"])
        with open(os.path.join(PACKAGE, "src", "sets", "zonotope", "reduce.cpp"), encoding="utf-8") as f:
            self.assertEqual(code["implementations"][0]["text"], f.read())
        self.assertRegex(code["implementations"][0]["url"],
                         r"^https://github\.com/TUMcps/CORA\.cpp/blob/(v[0-9.]+|[0-9a-f]{40}|main)/"
                         r"src/sets/zonotope/reduce\.cpp$")
        self.assertIn("class Zonotope", replies[18]["result"]["structuredContent"]["text"])
        header = os.path.join(PACKAGE, "include", "cora", "sets", "zonotope", "zonotope.h")
        self.assertTrue(os.path.isfile(header), "the package ships the headers")
        self.assertTrue(replies[19]["result"]["isError"])
        self.assertTrue(replies[20]["result"]["isError"])
        self.assertIn("Zonotope.reduce", replies[20]["result"]["content"][0]["text"])

    def test_help_and_version_print_and_end(self):
        # on stdout, as the program of C++ prints them
        done = subprocess.run(_python_server("--version"), capture_output=True, text=True, check=True)
        self.assertEqual(done.stdout.strip(), cora.version())
        done = subprocess.run(_python_server("--help"), capture_output=True, text=True, check=True)
        self.assertIn("--python PATH", done.stdout)

    @unittest.skipUnless(os.path.exists(PROGRAM), "no C++ build with bin/cora-mcp")
    def test_cpp_and_python_give_the_same_replies(self):
        # the same session; the replies equal but the seconds of run
        args = ["--language", "python", "--python", sys.executable]
        cpp = _session([PROGRAM, *args], MESSAGES)
        python = _session(_python_server(*args), MESSAGES)
        for reply in cpp + python:
            if reply.get("id") == 9:  # the seconds of run differ
                del reply["result"]["structuredContent"]["seconds"]
                del reply["result"]["content"]
        self.assertEqual(len(cpp), len(python))
        for a, b in zip(cpp, python, strict=True):
            self.assertEqual(a, b, f"the reply to {a.get('id')}")


# The tools ---------------------------------------------------------------------------------------

class Tools(unittest.TestCase):
    def test_run_stops_at_its_time_limit(self):
        server = cora.mcp.Server(python=sys.executable)
        result = server.call("run", {"code": "import time\ntime.sleep(30)", "timeout": 1})
        self.assertTrue(result["structuredContent"]["timed_out"])
        self.assertLess(result["structuredContent"]["seconds"], 10)

    def test_run_gives_its_output_with_lf(self):
        # Windows' text mode writes CRLF; the output of run is LF on every system, a CR alone stays
        server = cora.mcp.Server(python=sys.executable)
        code = "import sys\nsys.stdout.write('a\\r\\nb\\rc\\n')\nprint(42)"
        result = server.call("run", {"code": code})["structuredContent"]
        self.assertEqual(result["stdout"], "a\nb\rc\n42\n", result)

    def test_run_gives_cora_errors_as_records(self):
        server = cora.mcp.Server(python=sys.executable)
        code = ZONOTOPE + "Z + Zonotope(Tensor([0.0]), Tensor([[1.0]]))"
        result = server.call("run", {"code": code})["structuredContent"]
        self.assertNotEqual(result["exit_code"], 0)
        self.assertEqual(result["errors"][0]["id"], "dimensionMismatch", result["stderr"])

    def test_a_tool_of_python(self):
        server = cora.mcp.Server()
        server.add_tool("echo", "the arguments", {"type": "object"}, lambda arguments: arguments)
        server.add_tool("text", "a text", {"type": "object"}, lambda arguments: "plain")
        self.assertEqual(server.call("echo", {"x": [1, 2]})["structuredContent"], {"x": [1, 2]})
        self.assertEqual(server.call("text")["content"][0]["text"], "plain")
        self.assertEqual(server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}), None)


# Live objects ------------------------------------------------------------------------------------

LIVE = [_request(1, "initialize"), _request(2, "tools/list"), _call(3, "objects"),
        _call(4, "inspect", {"name": "Z"}), _call(5, "inspect", {"name": "Y"})]


class LiveObjects(unittest.TestCase):
    def test_a_session_serves_its_objects(self):
        replies = _session(_serving(ZONOTOPE + "import cora.mcp\ncora.mcp.serve()\n"), LIVE)
        # the two tools of the objects, Z listed and inspected, an unknown name
        tools = [t["name"] for t in replies[1]["result"]["tools"]]
        self.assertEqual(tools[-2:], ["objects", "inspect"])
        header = "Zonotope (dimension 2, 3 generators)"
        self.assertEqual(replies[2]["result"]["structuredContent"]["objects"],
                         [{"name": "Z", "type": "Zonotope", "header": header}])
        inspected = replies[3]["result"]["structuredContent"]
        self.assertEqual(inspected["json"]["type"], "Zonotope")
        self.assertNotIn("\x1b", inspected["display"])
        self.assertTrue(replies[4]["result"]["isError"])

    def test_eval_only_when_allowed(self):
        script = ZONOTOPE + "import cora.mcp\ncora.mcp.serve(allow_eval=True)\n"
        session = [_call(1, "eval", {"code": "W = Z\nprint('hi')\n2 * 21"}), _call(2, "objects")]
        replies = _session(_serving(script), session)
        # the value of the last expression, the output, the variable it assigned
        self.assertEqual(replies[0]["result"]["structuredContent"]["value"], "42")
        self.assertEqual(replies[0]["result"]["structuredContent"]["stdout"], "hi\n")
        listed = replies[1]["result"]["structuredContent"]["objects"]
        self.assertEqual([o["name"] for o in listed], ["Z", "W"], "a name that eval assigned")
        # without allow_eval, eval is no tool
        plain = ZONOTOPE + "import cora.mcp\ncora.mcp.serve()\n"
        replies = _session(_serving(plain), [_call(1, "eval", {"code": "1"})])
        self.assertEqual(replies[0]["error"]["code"], -32602, "no eval unless allowed")

    @unittest.skipUnless(os.path.exists(SERVING), "no C++ build with tests/global/test_mcp")
    def test_cpp_and_python_serve_the_same_objects(self):
        cpp = _session([SERVING, "--serve", PACKAGE], LIVE)
        python = _session(_serving(ZONOTOPE + "import cora.mcp\ncora.mcp.serve()\n"), LIVE)
        for a, b in zip(cpp, python, strict=True):
            self.assertEqual(a, b, f"the reply to {a.get('id')}")


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
