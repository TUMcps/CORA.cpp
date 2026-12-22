// priv - the tools of the MCP server and the helpers they share
//
// Not for callers of the server: its constructor builds the tools from these functions, and the
// tools read the data folders and start processes through the helpers.
//
// Syntax:
//           tool = priv_tool_search();
//           tool = priv_tool_help(language);
//           tool = priv_tool_guide(folders);
//           tool = priv_tool_examples(folders, language);
//           tool = priv_tool_source(folders);
//           tool = priv_tool_run(python);
//           tool = priv_tool_objects(source);
//           tool = priv_tool_inspect(source);
//           folders = priv_data_folders(given);
//           path = priv_find_file(folders, relative);
//           text = priv_read_file(path);
//           examples = priv_example_index(folders);
//           docs = priv_doc_index(folders);
//           result = priv_run_process(command, environment, timeout, memory);
//           line = priv_command_line(command);
//           out = priv_newlines(text);
//           schema = priv_schema(properties, required);
//           value = priv_argument(arguments, key);
//           ref = priv_source_ref(version, commit);
//
// Inputs:
//           language - the language of help's calls when a call names none
//           folders - the data folders, searched in order
//           python - the Python of the tool run; "" for python3 (python on Windows) on PATH
//           source - what gives the objects by name
//           given - the data folders of the options; empty for the default ones
//           relative - a path inside a data folder, "AGENTS.md"
//           path - a file
//           command - the program and its arguments
//           environment - variables set for the process, "NAME=value"
//           timeout - the seconds the process may run
//           memory - the megabytes of memory it may take; 0 for no limit
//           text - the output of a process
//           properties - the arguments of a tool: name, JSON type, description
//           required - the names of the arguments it needs
//           arguments - the arguments of a call
//           key - the name of one
//           version - the version of the library, "v2027.0.0.dev1"
//           commit - the commit of the build, "" if none
//
// Outputs:
//           tool - a tool of the server
//           folders - the data folders that exist
//           path - the file, "" if no folder has it
//           text - its content
//           examples - the entries of examples/index.md: path, language, summary
//           docs - the entries of docs/index.md: name, path, audience, summary
//           result - the output, errors, exit code and time of the process
//           line - the command line of Windows, each argument quoted
//           out - the text with the CRs before each LF dropped
//           schema - the JSON schema of the arguments
//           value - the argument, null if absent
//           ref - the ref of the GitHub links and its kind: {tag, "release"}, {commit, "commit"}
//             or {"main", "branch"}
//
// See also: cora/global/mcp.h

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       15-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/mcp.h"
#include "cora/global/message.h"

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cora::mcp {
// Tools -------------------------------------------------------------------------------------------

/// The tool search: the names of help whose name or summary holds every word of a query.
Tool priv_tool_search();

/// The tool help: the page of help_json.
Tool priv_tool_help(Language language);

/// The tool guide: AGENTS.md with the list of the project docs, a doc's table of contents, or one
/// section of it.
Tool priv_tool_guide(const std::vector<std::string> &folders);

/// The tool examples: the index of the examples, or the source of one.
Tool priv_tool_examples(const std::vector<std::string> &folders, Language language);

/// The tool source: the declarations and the source files of a name, or a file of src/ or
/// include/cora/, with their GitHub links.
Tool priv_tool_source(const std::vector<std::string> &folders);

/// The tool run: a Python snippet in a subprocess, with a time and a memory limit.
Tool priv_tool_run(const std::string &python);

/// The tool objects: the objects of the source by name, with their headers.
Tool priv_tool_objects(std::function<Objects()> source);

/// The tool inspect: the block and the JSON of one object of the source.
Tool priv_tool_inspect(std::function<Objects()> source);


// Helpers -----------------------------------------------------------------------------------------

/// The data folders that exist: the given ones, or share/cora beside the program and in the
/// installation.
std::vector<std::string> priv_data_folders(const std::vector<std::string> &given);

/// The file `relative` of the first folder that has it; "" if none has it.
std::string priv_find_file(const std::vector<std::string> &folders, const std::string &relative);

/// The content of a file; Error::file_not_found if it cannot be read.
std::string priv_read_file(const std::string &path);

/// The entries of examples/index.md of the first folder that has it: path, language, summary.
Json priv_example_index(const std::vector<std::string> &folders);

/// The entries of docs/index.md of the first folder that has it: name, path, audience, summary.
Json priv_doc_index(const std::vector<std::string> &folders);

/// What a process did: its output, how it ended and how long it took.
struct ProcessResult {
    /// What it wrote on stdout.
    std::string out;
    /// What it wrote on stderr.
    std::string err;
    /// Its exit code; minus the signal if a signal ended it.
    int exit_code = 0;
    /// Whether it was stopped at the time limit.
    bool timed_out = false;
    /// The seconds it ran.
    double seconds = 0.0;
};

/// Runs a program with stdin empty until it ends or `timeout` seconds pass (then it is killed
/// with its children); `memory` megabytes limit its address space (0: none).
ProcessResult priv_run_process(const std::vector<std::string> &command,
                               const std::vector<std::string> &environment, double timeout,
                               int64_t memory);

/// The command line of a program and its arguments as Windows' C runtime splits it again.
std::string priv_command_line(const std::vector<std::string> &command);

/// The text with the CRs before each LF dropped.
std::string priv_newlines(const std::string &text);

/// The JSON schema of an object with the properties {name, JSON type, description}.
Json priv_schema(const std::vector<std::array<std::string, 3>> &properties,
                 const std::vector<std::string> &required = {});

/// The argument `key` of a call; null if absent.
Json priv_argument(const Json &arguments, const std::string &key);

/// The ref of the GitHub links of a version: the tag of a release, else the commit, else main;
/// with its kind ("release", "commit", "branch").
std::array<std::string, 2> priv_source_ref(const std::string &version, const std::string &commit);

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
