// test_help_json - the pages of help as data: their parts, choices, guarantees and names
//
// With --print it prints the pages of tests/python/test_help_json.py's names in both languages,
// one line `<language> <name>\t<JSON>` each, which the Python test compares with cora.help_json.

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB's help prints the comments of the files as text.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/help.h"
#include "cora/global/json.h"
#include "cora/global/message.h"
#include "testing.h"

#include <cstddef>
#include <iostream>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The names whose pages the Python test compares: a page of every kind.
const std::vector<std::vector<std::string>> kParityNames = {{""},
                                                            {"register"},
                                                            {"sets"},
                                                            {"Zonotope"},
                                                            {"Zonotope.reduce"},
                                                            {"LinearSys.reach"},
                                                            {"LinearSys.reach", "alg"},
                                                            {"LinearSys.reach", "alg", "standard"},
                                                            {"Zonotope", "methods"},
                                                            {"Tensor.add"},
                                                            {"reduce"}};

/// The names of the members of an array of objects.
std::vector<std::string> aux_names(const Json &items, const std::string &key = "name") {
    std::vector<std::string> out;
    out.reserve(items.items.size());
    for (const Json &item : items.items) {
        out.push_back(item.at(key).text);
    }
    return out;
}

/// A function: the parts of its block, its guarantee and its CORA counterpart.
void a_function() {
    const Json j = help_json("Zonotope.reduce");
    check(j["kind"].text == "function" && j["name"].text == "Zonotope.reduce", "the kind and name");
    check(j["summary"].text ==
              "fewer generators for a zonotope, by Girard's method or a method by name",
          "summary");
    check(j["syntax"][0].text == "Zred = Z.reduce();", "the calls of Syntax in C++");
    check(aux_names(j["inputs"]) == std::vector<std::string>{"Z", "order", "method",
                                                             "filter_length1", "filter_length2",
                                                             "option"} &&
              j["inputs"][1]["optional"].boolean && j["inputs"][2]["optional"].boolean,
          "the inputs, the optional one marked");
    check(j["outputs"][0]["name"].text == "Zred", "the outputs");
    check(j["guarantee"].text == "outer", "the guarantee of the block");
    check(j["differentiable"].is_null(), "no gradient where nothing measured it");
    check(j["cora"][0].text == "contSet/@zonotope/reduce.m", "the CORA counterpart");
    check(j["see_also"].size() > 0 && j["references"].size() > 0, "see also and the references");
    check(j["help"].text == "cora::help(\"Zonotope.reduce\")" && j["language"].text == "cpp",
          "the call of help that shows the page");
    // Python's calls
    const Json py = help_json("Zonotope.reduce", "", "", Language::python);
    check(py["syntax"][0].text == "Zred = Z.reduce()", "the calls of Syntax in Python");
    check(py["help"].text == "cora.help(\"Zonotope.reduce\")", "Python's call of help");
    // a name spelled as in MATLAB says so
    check(help_json("zonotope/reduce")["spelled"].text == "zonotope/reduce", "another spelling");
}

/// The input of a page by its name (the order of Inputs is the docstring's).
const Json &aux_input(const Json &page, const std::string &name) {
    for (const Json &input : page["inputs"].items) {
        if (input["name"].text == name) {
            return input;
        }
    }
    throw std::runtime_error("no input " + name);
}

/// An operation with an argument with choices: the registry's entries with their options.
void choices_and_entries() {
    const Json j = help_json("LinearSys.reach");
    const Json &alg = j["choices"]["alg"];
    check(alg.size() >= 5 && alg[0].find("options") != nullptr, "the algorithms of reach");
    check(aux_input(j, "problem")["fields"][0]["name"].text == "initial_set",
          "the fields of an input");
    check(aux_input(j, "alg")["values"][0]["value"].text == "alg::Standard",
          "the values of an input");
    const Json py = help_json("LinearSys.reach", "", "", Language::python);
    check(aux_input(py, "alg")["values"][0]["value"].text == "alg.Standard", "a value in Python");
    // one table, one entry
    const Json table = help_json("LinearSys.reach", "alg");
    check(table["kind"].text == "choices" && table["entries"].size() == alg.size(), "a table");
    const Json entry = help_json("LinearSys.reach", "alg", "standard");
    check(entry["kind"].text == "choice" &&
              entry["call"].text.find("alg::Standard") != std::string::npos,
          "an entry and the call that chooses it");
    check(test::raises([] { help_json("LinearSys.reach", "alg", "nonsense"); }, Error::wrong_value),
          "an unknown entry");
}

/// The other kinds: the overview, a topic, a module, a class, a group, a bare method name.
void the_other_kinds() {
    check(help_json()["kind"].text == "overview" && help_json()["sections"].size() == 9,
          "the overview");
    check(help_json("register")["kind"].text == "topic", "a topic");
    check(help_json("sets")["groups"]["classes"].size() > 5, "a module and its classes");
    const Json z = help_json("Zonotope");
    check(z["kind"].text == "class" && z["groups"]["methods"].size() > 20 && z["syntax"].size() > 0,
          "a class: its groups and the Syntax of its constructor file");
    check(help_json("Zonotope", "methods")["kind"].text == "group", "a group");
    check(help_json("reduce")["kind"].text == "several", "a bare method name of several classes");
    check(help_json("Tensor.add")["differentiable"].text == "differentiable", "ops.def's gradient");
    check(test::raises([] { help_json("Zonotop"); }, Error::wrong_value, "Zonotope"),
          "an unknown name names the closest");
}

/// Every name of help has a page whose text reads back; the names of See also that are names lead
/// to a page.
void every_name_has_a_page() {
    static const std::regex identifier(R"(^[A-Za-z_]\w*(?:(?:\.|::)[A-Za-z_]\w*)*$)");
    static const std::regex file(R"(\.(?:h|cpp|py|md|m|def)$)");
    std::size_t pages = 0, targets = 0;
    std::vector<std::string> lost;
    for (const std::string &name : help_names()) {
        const Json page = help_json(name);
        pages += Json::parse(page.dump()) == page ? 1 : 0;
        // the targets of See also that are names: the method's class first, then the name alone
        const Json *see = page.find("see_also");
        const std::string cls = page.find("member_of") != nullptr ? page["member_of"].text : "";
        for (const Json &target : see == nullptr ? std::vector<Json>{} : see->items) {
            if (!std::regex_match(target.text, identifier) ||
                std::regex_search(target.text, file)) {
                continue;
            }
            ++targets;
            bool found = false;
            for (const std::string &candidate : {cls + "." + target.text, target.text}) {
                found = found || (!test::throws([&] { help_json(candidate); }));
            }
            if (!found) {
                lost.push_back(name + " -> " + target.text);
            }
        }
    }
    check(pages == help_names().size(), "every page reads back from its text");
    for (const std::string &l : lost) {
        std::cerr << "  See also without a page: " << l << "\n";
    }
    check(targets > 100 && lost.size() * 20 < targets, "the names of See also lead to pages (" +
                                                           std::to_string(lost.size()) + " of " +
                                                           std::to_string(targets) + " do not)");
}

/// The pages of the parity names, for the Python test.
int aux_print() {
    for (const Language language : {Language::python, Language::cpp}) {
        for (const auto &args : kParityNames) {
            const std::string &name = args[0];
            const std::string argument = args.size() > 1 ? args[1] : "";
            const std::string entry = args.size() > 2 ? args[2] : "";
            std::cout << (language == Language::python ? "python" : "cpp") << " " << name << "|"
                      << argument << "|" << entry << "\t"
                      << help_json(name, argument, entry, language).dump() << "\n";
        }
    }
    return 0;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) {
    if (argc > 1 && std::string(argv[1]) == "--print") {
        return aux_print();
    }
    a_function();
    choices_and_entries();
    the_other_kinds();
    every_name_has_a_page();
    return test::finish("help_json");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
