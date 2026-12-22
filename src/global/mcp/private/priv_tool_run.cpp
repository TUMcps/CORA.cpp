// priv_tool_run - the tool run of the MCP server: a Python snippet in a subprocess
//
// The code runs as `python -c <code>` in a process of its own, with the server's environment and
// CORA_OUTPUT=json, so that the library's errors and warnings are one JSON record per line (BLAS on
// at most 8 threads unless OPENBLAS_NUM_THREADS is set: its buffers count against the limit); it is
// killed at the time limit (default 60 s, at most 600 s) and its address space is limited (default
// 4096 MB, 0 for none). The result has the exit code, whether the time was up, the seconds, stdout
// and stderr (each cut to its last 50000 characters) and the records of the errors and warnings
// found in them, and a hint when the Python has no cora package. There is no C++ interpreter.
//
// Syntax:
//           tool = priv_tool_run(python);
//
// Inputs:
//           python - any string: the Python to run; "" for python3 (python on Windows) on PATH
//
// Outputs:
//           tool - the tool run: {code, timeout, memory} -> {exit_code, timed_out, seconds,
//             stdout, stderr, errors, warnings, hint}
//
// See also: priv.h, priv_run_process

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       15-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/mcp.h"
#include "global/mcp/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace cora::mcp {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The most characters of stdout and of stderr that a result keeps.
constexpr std::size_t kept = 50000;

/// The number argument `key` within [low, high], `fallback` if absent.
double aux_number(const Json &arguments, const std::string &key, double fallback, double low,
                  double high) {
    const Json value = priv_argument(arguments, key);
    return value.kind == Json::Kind::number ? std::clamp(value.number(), low, high) : fallback;
}

/// The last `kept` characters of a text, with a line that says what was cut.
std::string aux_tail(const std::string &text) {
    return text.size() <= kept ? text
                               : "[" + std::to_string(text.size() - kept) + " characters cut]\n" +
                                     text.substr(text.size() - kept);
}

/// The records of the library's messages of a kind ("error", "warning") among the lines of a text.
Json aux_records(const std::string &text, const std::string &kind) {
    Json records = Json::array();
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);) {
        if (line.rfind("{\"kind\":", 0) != 0) {
            continue;
        }
        try {
            const Json record = Json::parse(line);
            if (record["kind"].text == kind) {
                records.push(record);
            }
        } catch (const Error &) {
            continue; // a line that only looks like a record
        }
    }
    return records;
}

/// The variables of the process: messages as JSON, no colour, UTF-8, output unbuffered (a killed
/// process keeps what it printed), BLAS on at most 8 threads unless set (OpenBLAS's buffers per
/// thread alone fill the limit of the address space on many cores).
std::vector<std::string> aux_environment() {
    std::vector<std::string> variables = {"CORA_OUTPUT=json", "NO_COLOR=1",
                                          "PYTHONIOENCODING=utf-8", "PYTHONUNBUFFERED=1"};
    if (std::getenv("OPENBLAS_NUM_THREADS") == nullptr) {
        variables.emplace_back("OPENBLAS_NUM_THREADS=8");
    }
    return variables;
}

/// The result of a process as data.
Json aux_result(const ProcessResult &run) {
    const std::string both = run.out + "\n" + run.err;
    Json result = Json::object()
                      .set("exit_code", run.exit_code)
                      .set("timed_out", run.timed_out)
                      .set("seconds", std::round(run.seconds * 1000.0) / 1000.0)
                      .set("stdout", aux_tail(run.out))
                      .set("stderr", aux_tail(run.err))
                      .set("errors", aux_records(both, "error"))
                      .set("warnings", aux_records(both, "warning"));
    if (run.err.find("No module named 'cora'") != std::string::npos) {
        result.set("hint", "this Python has no cora package: pip install corapp, or start the "
                           "server with --python <the Python that has it>");
    }
    return result;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tool priv_tool_run(const std::string &python) {
    // 1. the Python: the given one, else the one on PATH
#ifdef _WIN32
    const std::string program = python.empty() ? "python" : python;
#else
    const std::string program = python.empty() ? "python3" : python;
#endif
    // 2. the code in a process with the limits, its output as data
    const auto run = [program](const Json &arguments) {
        const Json code = priv_argument(arguments, "code");
        if (code.kind != Json::Kind::string) {
            CORA_FAIL(Error::wrong_value, "run needs the argument code, the Python to run");
        }
        return aux_result(priv_run_process(
            {program, "-c", code.text}, aux_environment(),
            aux_number(arguments, "timeout", 60.0, 0.1, 600.0),
            static_cast<int64_t>(aux_number(arguments, "memory", 4096.0, 0.0, 1048576.0))));
    };
    // 3. result: the tool with its arguments
    return {"run",
            "Run a Python snippet in a fresh process (import cora; from cora.sets import Zonotope; "
            "...) and get its exit code, stdout, stderr and CORA's errors and warnings as records "
            "(id, call, text, help). Each call starts anew: nothing is kept between calls. Limits: "
            "timeout seconds (default 60, at most 600) and memory megabytes (default 4096, 0 for "
            "none; macOS enforces no memory limit).",
            priv_schema({{"code", "string", "the Python code to run"},
                         {"timeout", "number", "the seconds it may run (default 60, at most 600)"},
                         {"memory", "integer",
                          "the megabytes of memory it may take (default 4096; 0: no limit; "
                          "not on macOS)"}},
                        {"code"}),
            run};
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
