// priv_tool_help - the tool help of the MCP server: a page of help as data
//
// The page of help_json: the overview without a name; a class, function, method, module or topic;
// the choices of an argument; one entry of them. Its calls are written in the language of the call,
// else in the server's. An unknown name is an error of the tool that names the closest one.
//
// Syntax:
//           tool = priv_tool_help(language);
//
// Inputs:
//           language - the language of the calls when a call names none
//
// Outputs:
//           tool - the tool help: {name, argument, entry, language} -> the page of help_json
//
// See also: priv.h, cora/global/help.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/help.h"
#include "cora/global/json.h"
#include "cora/global/mcp.h"
#include "cora/global/message.h"
#include "global/mcp/private/priv.h"

#include <string>

namespace cora::mcp {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The string argument `key`, "" if absent.
std::string aux_text(const Json &arguments, const std::string &key) {
    const Json value = priv_argument(arguments, key);
    return value.kind == Json::Kind::string ? value.text : "";
}

/// The language of a call: "cpp" or "python", else the server's; another raises
/// Error::wrong_value.
Language aux_language(const Json &arguments, Language fallback) {
    const std::string asked = aux_text(arguments, "language");
    if (!asked.empty() && asked != "cpp" && asked != "python") {
        CORA_FAIL(Error::wrong_value, "language is \"cpp\" or \"python\", not \"" + asked + "\"");
    }
    return asked.empty() ? fallback : asked == "cpp" ? Language::cpp : Language::python;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tool priv_tool_help(Language language) {
    // 1. the page of help_json in the language of the call
    const auto help = [language](const Json &arguments) {
        return help_json(aux_text(arguments, "name"), aux_text(arguments, "argument"),
                         aux_text(arguments, "entry"), aux_language(arguments, language));
    };
    // 2. result: the tool with its arguments
    return {
        "help",
        "The help page of a name of CORA++ as data: summary, syntax (the calls), inputs, "
        "outputs, guarantee, differentiability, the choices of its arguments (e.g. the "
        "algorithms of alg), examples and see also. Without a name: the overview of the "
        "modules. With an argument: its choices; with an entry: one of them.",
        priv_schema({{"name", "string", "a class, function or method, e.g. \"Zonotope.reduce\""},
                     {"argument", "string", "an argument with choices, e.g. \"alg\", or a group"},
                     {"entry", "string", "one entry of that table, e.g. \"standard\""},
                     {"language", "string", "the language of the calls: \"cpp\" or \"python\""}}),
        help};
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
