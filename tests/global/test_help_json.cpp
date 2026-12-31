// test_help_json - the pages of help as data: their parts, choices, guarantees and names
//
// With --print it prints the pages of tests/python/test_help_json.py's names in both languages,
// one line `<language> <name>\t<JSON>` each, which the Python test compares with cora.help_json.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       14-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB's help prints the comments of the files as text.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/help.h"
#include "cora/global/json.h"
#include "cora/global/message.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <regex>
#include <stdexcept>
#include <string>
#include <utility>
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
                                                            {"reduce"},
                                                            {"NeuralNetwork.compute_fgsm_attack"},
                                                            {"NeuralNetwork.evaluate"},
                                                            {"LinearSys.reach", "alg", "krylov"}};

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
    check(help_json("onnx")["text"].text.find("verify_instance") != std::string::npos,
          "a topic that is text");
    // names as in MATLAB's CORA: by the rule, by the table, a field of params
    const std::vector<std::pair<std::string, std::string>> cora = {
        {"zonotope.minkDiff", "Zonotope.mink_diff"},
        {"linearSys.simulateRandom", "LinearSys.simulate_random"},
        {"linearSys/simulateRandom", "LinearSys.simulate_random"},
        {"polytope.supportFunc", "ContSet.support_function"},
        {"interval.rad", "Interval.half_width"},
        {"params.R0", "ReachProblem.initial_set"},
        {"params.U", "ReachProblem.input_set"},
        {"params.W", "ReachProblem.disturbance_set"},
        {"params.V", "ReachProblem.noise_set"},
        {"params.uTransVec", "ReachProblem.input"},
        {"params.tFinal", "ReachProblem.t_final"},
        {"params.paramInt", "ReachProblem.parameter_set"},
        {"params.x0", "SimulationProblem.initial_state"},
        {"params.u", "SimulationProblem.input"},
        {"params.startLoc", "HybridReachProblem.start_location"},
        {"params.finalLoc", "HybridReachProblem.final_locations"},
        // the options, a field of several algorithms at the standard one
        {"options.timeStep", "Standard.time_step"},
        {"options.taylorTerms", "Standard.taylor_terms"},
        {"options.zonotopeOrder", "Standard.zonotope_order"},
        {"options.linAlg", "LinearSys.reach"},
        {"options.error", "Adaptive.error"},
        {"options.verifyAlg", "LinearSys.verify"},
        {"options.alg", "NonlinearSys.reach"},
        {"options.tensorOrder", "Linearization.tensor_order"},
        {"options.errorOrder", "Linearization.error_order"},
        {"options.intermediateOrder", "Linearization.intermediate_order"},
        {"options.guardIntersect", "HybridAutomaton.reach"}};
    // each leads to the page of its name and says how it was asked for
    for (const auto &[matlab, name] : cora) {
        const Json page = help_json(matlab);
        check(page["name"].text == name && page["spelled"].text == matlab, matlab + " is " + name);
    }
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

/// Whether some entry of a JSON array has this text at the key.
bool aux_any(const Json &entries, const std::string &key, const std::string &value) {
    for (const Json &entry : entries.items) {
        if (entry[key].text == value) {
            return true;
        }
    }
    return false;
}

/// The proof of a page: a proven operation with its theorems and rows, one that is proven for exact
/// arithmetic, one that is proven in part, the algorithms one by one.
void proof_fields() {
    // proven: theorems, the CORALean commit, per row the oracle operations
    const Json plus = help_json("Zonotope.plus")["proof"];
    check(plus["status"].text == "proven" && plus["theorems"].size() > 0 &&
              plus["coralean_commit"].text.size() == 40,
          "a proven operation: " + plus.dump());
    // one proven method does not make reduce proven: each method on its own
    const Json reduce = help_json("Zonotope.reduce")["proof"];
    const auto status_of = [](const Json &proof, const std::string &name) {
        for (const Json &v : proof["variants"].items) {
            if (v["name"].text == name) {
                return v["status"].text;
            }
        }
        return std::string("missing");
    };
    check(reduce["status"].text != "proven" && status_of(reduce, "girard") == "proven" &&
              status_of(reduce, "scott") == "none" && status_of(reduce, "combastel") == "proven",
          "a partly proven operation by method: " + reduce.dump());
    bool listed = false;
    for (const Json &row : reduce["rows"].items) {
        listed = listed || (row["row"].text == "contSet/zonotope/reduce" &&
                            aux_any(row["operations"], "operation", "zonotope.reduce"));
    }
    check(listed, "its rows and their operations");
    // a private helper without a test of its own is listed and does not weaken the status
    bool helper = false;
    for (const std::string &name : help_names()) {
        const Json page = help_json(name);
        const Json *proof = page.find("proof");
        helper = helper ||
                 (proof != nullptr && (*proof)["status"].text == "proven" &&
                  proof->find("rows") != nullptr && aux_any((*proof)["rows"], "status", "none"));
    }
    check(helper, "a proven operation lists its helper without a test");
    // contains of the zonotope: the exact method is proven, the others are not
    const Json contains = help_json("Zonotope.contains")["proof"];
    check(contains["status"].text != "proven" && status_of(contains, "exact") == "proven" &&
              status_of(contains, "exact:venum") == "none",
          "contains of the zonotope: " + contains.dump());
    // proven for exact arithmetic: the line and the limits say so
    const Json cosine = help_json("Interval.cos")["proof"];
    check(cosine["status"].text == "proven" && !cosine["theorems"].items.empty() &&
              cosine["limits"][0].text == "except for rounding errors" &&
              help_text("Interval.cos").find("Proof: proven, except for rounding errors") !=
                  std::string::npos,
          "proven except for rounding errors: " + cosine.dump());
    // proven in part: a layer kind without a theorem keeps the whole from being proven
    const Json evaluate = help_json("NeuralNetwork.evaluate")["proof"];
    bool partly = false; // a row with a proven operation and one that is not
    for (const Json &row : evaluate["rows"].items) {
        const Json &operations = row["operations"];
        partly = partly || (aux_any(operations, "status", "proven") &&
                            (aux_any(operations, "status", "conditional") ||
                             aux_any(operations, "status", "unproven")));
    }
    check(evaluate["status"].text != "proven" && partly,
          "a partly proven operation: " + evaluate.dump());
    // the algorithms one by one, in the page and in the table
    const Json reach = help_json("LinearSys.reach");
    check(reach["proof"]["status"].text != "proven" &&
              aux_any(reach["proof"]["variants"], "name", "standard"),
          "reach is not proven as a whole: " + reach["proof"].dump());
    const Json entry = help_json("LinearSys.reach", "alg", "wrapping_free");
    check(entry["proof"]["status"].text == "unproven" && !entry["proof"]["rows"].items.empty(),
          "an unproven algorithm: " + entry["proof"].dump());
    const Json krylov = help_json("LinearSys.reach", "alg", "krylov")["proof"];
    check(krylov["status"].text == "proven" &&
              krylov.dump().find("reachKrylovSoundFloat_outer") != std::string::npos,
          "a proven algorithm: " + krylov.dump());
    // the overview says what the statuses mean; the text of help has one line
    check(help_json()["proof"]["definition"].text.find("bit for bit") != std::string::npos,
          "the definition of proven");
    check(help_text("Zonotope.plus").find("\nProof: proven") != std::string::npos,
          "the line of the text of a function");
    check(help_text("LinearSys.reach", "alg").find("Proof: ") != std::string::npos &&
              help_text("LinearSys.reach", "alg", "wrapping_free").find("Proof: unproven") !=
                  std::string::npos &&
              help_text("LinearSys.reach", "alg", "krylov").find("Proof: proven") !=
                  std::string::npos,
          "the lines of the algorithms");
    check(help_text().find("Proofs (CORALean ") != std::string::npos, "the overview's paragraph");
}

/// Whether one of the limits of a proof or of a variant names the operations left out.
bool aux_restricted(const Json &proof) {
    for (const Json &limit : proof["limits"].items) {
        if (limit.text.find("no other real powers") != std::string::npos) {
            return true;
        }
    }
    return false;
}

/// What a proven result is restricted to, and which values of an argument no test is known to run.
void proof_limits() {
    // the nonlinear reach: the page, its adaptive algorithm, the line, the query
    const Json reach = help_json("NonlinearSys.reach")["proof"];
    check(aux_restricted(reach), "the limits of the operation: " + reach.dump());
    for (const Json &v : reach["variants"].items) {
        check(v["name"].text != "linearization_adaptive" || aux_restricted(v),
              "the limits of an algorithm: " + v.dump());
    }
    check(aux_restricted(help_json("NonlinearSys.reach", "alg", "linearization_adaptive")["proof"]),
          "the limits of one entry");
    check(help_text("NonlinearSys.reach").find("limits:") != std::string::npos,
          "the line shows the limits");
    const Json nonlinear = proofs("proven", "NonlinearSys");
    for (const Json &r : nonlinear["results"].items) {
        check(r["name"].text != "NonlinearSys.reach" || aux_restricted(r["proof"]),
              "the query shows the limits: " + r.dump());
    }
    check(help_json("Zonotope.plus")["proof"]["limits"].items.empty(), "no limits where none hold");
    // the limit of a certified row stands beside proven
    const Json cubic = help_json("Zonotope.cubic_map")["proof"];
    check(cubic["status"].text == "proven" && !cubic["limits"].items.empty() &&
              help_text("Zonotope.cubic_map").find("limits:") != std::string::npos,
          "the limits of a row: " + cubic.dump());
    // a method that no decision, row or operation name ties to a certificate is not proven
    const Json reduce = help_json("Zonotope.reduce")["proof"];
    for (const Json &v : reduce["variants"].items) {
        check(v["name"].text != "scott" ||
                  v["reason"].text == "not established which method the test covers",
              "the reason of an untied method: " + v.dump());
    }
    // the certificate of center runs "avg", not the default
    const Json center = help_json("Polytope.center")["proof"];
    for (const Json &v : center["variants"].items) {
        check(v["status"].text == (v["name"].text == "avg" ? "proven" : "none"),
              "the value that the tests run: " + v.dump());
    }
}

/// The query proofs: by status, class and guarantee, its counts and its errors.
void the_query() {
    const Json proven = proofs("proven", "Zonotope", "outer");
    check(aux_any(proven["results"], "name", "Zonotope.quad_map") &&
              aux_any(proven["results"], "name", "Zonotope.reduce"),
          "proven outer approximations of Zonotope, reduce by its method girard");
    for (const Json &r : proven["results"].items) {
        check(r["class"].text == "Zonotope" && r["guarantee"].text == "outer" &&
                  (r["proof"]["status"].text == "proven" ||
                   aux_any(r["proof"]["variants"], "status", "proven")),
              "each passes the filters: " + r.dump());
    }
    // every operation has one status of its own, a wrong filter is refused
    const Json all = proofs();
    int64_t counted = 0;
    for (const char *s : {"proven", "conditional", "unproven", "none"}) {
        counted += all["counts"][s].integer();
    }
    check(counted == all["count"].integer() && all["counts"]["proven"].integer() > 0,
          "the counts by status");
    check(aux_any(proofs("proven")["results"], "name", "Interval.cos") &&
              proofs("conditional")["kind"].text == all["kind"].text,
          "the filter by status");
    check(test::raises([] { proofs("maybe"); }, Error::wrong_value, "status"), "a wrong status");
    check(test::raises([] { proofs("", "", "upper"); }, Error::wrong_value, "guarantee"),
          "a wrong guarantee");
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
    proof_fields();
    the_query();
    proof_limits();
    return test::finish("help_json");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
