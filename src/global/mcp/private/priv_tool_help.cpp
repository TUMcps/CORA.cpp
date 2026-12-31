// priv_tool_help - the tool help of the MCP server: a page of help as data
//
// The page of help_json: the overview without a name; a class, function, method, module or topic;
// the choices of an argument; one entry of them. Its calls are written in the language of the call,
// else in the server's. An unknown name is an error of the tool that names the closest one. The
// page of a function is short: of its proof the status, the reason and the limits, of each choice
// the name, the description, the call and the status; detail "full" gives all of it.
//
// Syntax:
//           tool = priv_tool_help(language);
//
// Inputs:
//           language - the language of the calls when a call names none
//
// Outputs:
//           tool - the tool help: from a name (and argument, entry) to the page of help_json
//
// See also: priv.h, cora/global/help.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   30-December-2026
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
#include <utility>
#include <vector>

namespace cora::mcp {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The string argument `key`, "" if absent.
std::string aux_text(const Json &arguments, const std::string &key) {
    const Json value = priv_argument(arguments, key);
    return value.kind == Json::Kind::string ? value.text : "";
}

/// The members of `from` that are named, in their order.
Json aux_members(const Json &from, const std::vector<std::string> &names) {
    Json out = Json::object();
    for (const std::string &name : names) {
        if (const Json *value = from.find(name)) {
            out.set(name, *value);
        }
    }
    return out;
}

/// A page without the parts that a first reading does not need, and where they are.
Json aux_short(Json page) {
    // the proof: its verdict, not the theorems and operations behind it
    if (const Json *proof = page.find("proof"); proof && !proof->is_null()) {
        page.set("proof", aux_members(*proof, {"status", "reason", "limits", "variants"}));
    }
    // the choices: their names and calls, not the options of each
    if (const Json *choices = page.find("choices"); choices && !choices->is_null()) {
        Json brief = Json::object();
        for (const auto &[argument, entries] : choices->members) {
            Json list = Json::array();
            for (const Json &entry : entries.items) {
                Json one = aux_members(entry, {"name", "description", "default", "call"});
                const Json *proof = entry.find("proof");
                if (proof && proof->find("status")) {
                    one.set("proof", (*proof)["status"]);
                }
                list.push(std::move(one));
            }
            brief.set(argument, std::move(list));
        }
        page.set("choices", std::move(brief));
    }
    return page.set("more", "the options of a choice: argument and entry; theorems and all "
                            "options at once: detail \"full\"");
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
        const std::string detail = aux_text(arguments, "detail");
        if (!detail.empty() && detail != "short" && detail != "full") {
            CORA_FAIL(Error::wrong_value,
                      "detail is \"short\" or \"full\", not \"" + detail + "\"");
        }
        const std::string argument = aux_text(arguments, "argument");
        Json page = help_json(aux_text(arguments, "name"), argument, aux_text(arguments, "entry"),
                              aux_language(arguments, language));
        const bool whole = detail == "full" || !argument.empty();
        return whole || !page.find("proof") ? page : aux_short(std::move(page));
    };
    // 2. result: the tool with its arguments
    return {
        "help",
        "The help page of a name of CORA++ as data: summary, syntax (the calls), inputs, "
        "outputs, guarantee, differentiability, the choices of its arguments (e.g. the "
        "algorithms of alg), examples and see also. Without a name: the overview of the "
        "modules. With an argument: its choices; with an entry: one of them, with its options. "
        "The page is short: detail \"full\" adds the theorems and the options of every choice.",
        priv_schema({{"name", "string", "a class, function or method, e.g. \"Zonotope.reduce\""},
                     {"argument", "string", "an argument with choices, e.g. \"alg\", or a group"},
                     {"entry", "string", "one entry of that table, e.g. \"standard\""},
                     {"language", "string", "the language of the calls: \"cpp\" or \"python\""},
                     {"detail", "string", "\"short\" (default) or \"full\""}}),
        help};
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
