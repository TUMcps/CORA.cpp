// test_registry - the rules of every registry, every registry of the library, choices and help
//
// The rules are checked once, on a registry of the test: a built-in name is the default and cannot
// be replaced, a taken name needs replace, a name is checked, an unknown name gives the closest one
// and the list, a subclass finds the methods of its base, threads register and look up at once,
// and a method that looks up the registry while it runs does not deadlock. Then every registry of
// the library has a default per owner and lists through choices; the tables and pages of help for
// a built-in and an own algorithm, a class, a group, a bare method name, a namespace, the topic
// "register" and the overview.

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/algorithms/register_algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/help.h"
#include "cora/global/message.h"
#include "cora/global/options.h"
#include "cora/global/registry.h"
#include "cora/global/tensor/backend_registry.h"
#include "cora/global/version.h"
#include "testing.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <functional>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The class whose operation the test registry serves, and a subclass of it.
struct Thing {};
struct SubThing : Thing {};

/// The registry of the test: methods are functions of an int.
Registry<std::function<int(int)>> &aux_registry() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, as the library's
    static auto &r = *new Registry<std::function<int(int)>>("which", "method");
    return r;
}

/// The owner Thing.pick, and the same operation of the subclass.
Owner aux_owner() { return Owner{typeid(Thing), "Thing", "pick"}; }
Owner aux_sub_owner() { return Owner{typeid(SubThing), "SubThing", "pick"}; }

/// The message of the error that a call raises, empty if it raises none.
template <class F>
std::string aux_message(F f) {
    try {
        f();
    } catch (const Error &e) {
        return e.what();
    }
    return "";
}

/// Whether the text contains the part.
bool aux_has(const std::string &text, const std::string &part) {
    return text.find(part) != std::string::npos;
}

/// An own algorithm of LinearSys.reach, registered by the test.
struct MyEuler {
    double time_step = 0.1;
    static constexpr const char *name = "my_euler";
    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &MyEuler::time_step, alg::options::time_step));
    }
    ReachSet<> run(const LinearSys &, const ReachProblem<> &) const { return {}; }
};

void the_rules_of_every_registry() {
    auto &r = aux_registry();
    const Owner owner = aux_owner();
    // the built-in method is the default, and cannot be replaced
    r.add_built_in(owner, "first", [](int x) { return x + 1; },
                   {"adds one", {}, "", "C++", "", ""});
    check(r.find(owner, "first")(1) == 2, "a built-in method is found");
    check(raises([&] { r.add(owner, "first", [](int x) { return x; }, {}, true); },
                 Error::wrong_value),
          "a built-in method is never replaced");
    check(aux_has(aux_message([&] { r.add(owner, "first", [](int x) { return x; }, {}, true); }),
                  "built in"),
          "and the error says why");
    // an own method; its name is then taken, unless replaced
    check(!r.add(owner, "mine", [](int x) { return 2 * x; }).has_value(), "a new name");
    check(raises([&] { r.add(owner, "mine", [](int x) { return x; }); }, Error::wrong_value),
          "a taken name is refused");
    check(r.add(
               owner, "mine", [](int x) { return 3 * x; }, {}, true)
              .has_value(),
          "replace returns the method it replaces");
    check(r.find(owner, "mine")(2) == 6, "the replacement is found");
    // names are checked: letters, digits, '_', '-' and '.', not starting with a digit
    for (const std::string bad : {"", "1st", "a b", "a:b"}) {
        check(raises([&] { r.add(owner, bad, [](int x) { return x; }); }, Error::wrong_value),
              "'" + bad + "' is no name");
    }
    // an unknown name gives the closest one and the list
    const std::string unknown = aux_message([&] { (void)r.find(owner, "mins"); });
    check(aux_has(unknown, "unknown method 'mins' of Thing.pick"), "the unknown name is named");
    check(aux_has(unknown, "did you mean 'mine'"), "with the closest name");
    check(aux_has(unknown, "'first', 'mine'"), "and the names there are");
    check(!r.try_find(owner, "mins").has_value(), "try_find does not raise");
    // the list: the default first, built-in ones marked
    const std::vector<Choice> list = r.list(owner);
    check(list.size() == 2 && list[0].is_default && list[0].built_in && !list[1].is_default,
          "the list marks the default and the built-in methods");
}

void a_subclass_finds_the_methods_of_its_base() {
    auto &r = aux_registry();
    declare_base(typeid(SubThing), typeid(Thing));
    check(r.find(aux_sub_owner(), "first")(1) == 2, "the subclass finds the base's method");
    r.add(aux_sub_owner(), "own", [](int x) { return -x; });
    check(r.find(aux_sub_owner(), "own")(1) == -1, "and its own");
    check(!r.try_find(aux_owner(), "own").has_value(), "the base does not find the subclass's");
}

void threads_register_and_look_up() {
    auto &r = aux_registry();
    const Owner owner = aux_owner();
    constexpr int kThreads = 8;
    std::atomic<int> won{0}, refused{0}, found{0};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    // each thread registers a name of its own and the contested one, and looks up a third
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            r.add(owner, "thread_" + std::to_string(t), [t](int) { return t; });
            try {
                r.add(owner, "contested", [](int x) { return x; });
                ++won;
            } catch (const Error &) {
                ++refused;
            }
            found += r.find(owner, "first")(0) == 1 ? 1 : 0;
        });
    }
    for (std::thread &t : threads) {
        t.join();
    }
    check(won == 1 && refused == kThreads - 1, "a contested name is registered once");
    check(found == kThreads, "every thread finds the built-in method meanwhile");
    check(r.find(owner, "thread_5")(0) == 5, "every thread's method is there");
    // a method that registers and looks up while it runs: the lock is not held then
    r.add(owner, "reentrant", [](int x) {
        aux_registry().add(aux_owner(), "late", [](int y) { return y; }, {}, true);
        return aux_registry().find(aux_owner(), "late")(x);
    });
    check(r.find(owner, "reentrant")(7) == 7, "a running method may use the registry");
}

void every_registry_of_the_library() {
    // the algorithms and the backends, made by their first use
    (void)algorithm_registry();
    (void)backends();
    bool algorithms = false, specs = false;
    // each owner of each registry has one default and lists through choices
    for (const RegistryBase *registry : registries()) {
        // the algorithms and the backends are among them
        algorithms = algorithms || registry->argument() == "alg";
        specs = specs || registry->argument() == "spec";
        for (const Owner &owner : registry->owners()) {
            const std::vector<Choice> list = registry->list(owner);
            // one default per owner (the test registry's own owner is checked above)
            std::size_t defaults = 0;
            for (const Choice &c : list) {
                defaults += c.is_default ? 1 : 0;
            }
            // the subclass lookup ("which") has no default
            if (registry->argument() != "which") {
                check(!list.empty() && defaults == 1, owner.name() + " has one default");
                check(choices(owner.name(), registry->argument()).size() == list.size(),
                      owner.name() + " lists through choices");
            }
        }
    }
    // the list of registries, and choices without the argument
    check(algorithms && specs, "the algorithms and the backends are registries");
    check(choices("backend").at("eigen").is_default, "choices(\"backend\") without its argument");
}

void the_table_of_an_argument() {
    // the entries: the default and the built-in ones
    const Choices table = choices("LinearSys.reach", "alg");
    check(table.function() == "LinearSys.reach" && table.argument() == "alg", "its names");
    check(table.at("standard").is_default && table.at("standard").built_in,
          "standard is the default");
    check(table.at("krylov").source == "built-in", "krylov is built in");
    // the text: header line, column headers, the default marked, the last line per language
    const std::string text = table.text(Language::cpp, 100);
    check(text.rfind("CORA table (LinearSys.reach: alg):\n", 0) == 0, "the header line");
    check(aux_has(text, "Name") && aux_has(text, "Description") && aux_has(text, "Options") &&
              aux_has(text, "Registered in"),
          "the column headers");
    check(aux_has(text, "standard (default)"), "the default is marked");
    check(aux_has(text, "cora::help(\"LinearSys.reach\", \"alg\", \"<name>\") for one of them."),
          "the last line, in C++");
    check(aux_has(table.text(Language::python, 100),
                  "cora.help(\"LinearSys.reach\", \"alg\", \"<name>\")"),
          "and in Python");
    // printed and as HTML
    std::ostringstream printed;
    printed << table;
    check(printed.str() == table.text(), "the table prints");
    check(aux_has(table.html(Language::python), "<th"), "an HTML table for notebooks");
    // one entry in detail
    const std::string entry = choice_text(table.at("standard"), Language::cpp, 100);
    check(aux_has(entry, "Option") && aux_has(entry, "Allowed") && aux_has(entry, "time_step"),
          "its options");
    check(aux_has(entry, "alg::Standard{"), "its C++ call");
    check(aux_has(choice_text(table.at("standard"), Language::python, 100), "alg=\"standard\""),
          "its Python call");
    check(raises([&] { (void)table.at("krylv"); }, Error::wrong_value), "an unknown entry");
}

void an_own_algorithm_is_listed() {
    // registered with one line; listed with its options and the file it was registered in
    register_algorithm<MyEuler>(&LinearSys::reach, "my_euler", "Euler steps of the test");
    const Choice c = choices("LinearSys.reach", "alg").at("my_euler");
    check(!c.built_in && !c.is_default, "an own algorithm is neither built in nor the default");
    check(c.description == "Euler steps of the test", "its description");
    check(aux_has(c.source, "test_registry.cpp:"), "the file and line it was registered in");
    check(c.options.size() == 1 && c.options[0].name == "time_step", "its options");
    // chosen by its name, with options by name
    const auto made = algorithm_by_name<op::LinearSysReach>("my_euler", {{"time_step", 0.5}});
    (void)made;
    check(raises([] { register_algorithm<MyEuler>(&LinearSys::reach, "my_euler"); },
                 Error::wrong_value),
          "its name is then taken");
    check(raises([] { register_algorithm<MyEuler>(&LinearSys::reach, "standard", "", true); },
                 Error::wrong_value),
          "a built-in one is never replaced");
    check(aux_has(help_text("LinearSys.reach", "alg", "my_euler", Language::cpp, 100), "MyEuler{"),
          "help shows its C++ call");
}

void the_pages_of_help() {
    // a class: its description and its groups
    const std::string zonotope = help_text("Zonotope", "", "", Language::cpp, 100);
    check(aux_has(zonotope, "Zonotope - "), "a class page");
    const std::string methods =
        help_text("cora::sets::Zonotope", "methods", "", Language::cpp, 100);
    check(methods.rfind("CORA table (Zonotope: methods (", 0) == 0 &&
              aux_has(methods, "inherited from ContSet)"),
          "the header of a group counts own and inherited methods");
    check(aux_has(methods, "(ContSet)"), "an inherited method is marked");
    check(aux_has(methods, "cora::help(\"Zonotope.<name>\") for one of them."), "its last line");
    // a function: the block of its file as written, then the choices of its arguments
    const std::string reduce = help_text("Zonotope.reduce", "", "", Language::cpp, 100);
    check(aux_has(reduce, "Syntax:") && aux_has(reduce, "Zred = Z.reduce();"), "the block, C++");
    check(
        aux_has(help_text("Zonotope.reduce", "", "", Language::python, 100), "Zred = Z.reduce()\n"),
        "Python drops the ; of Syntax");
    const std::string reach = help_text("LinearSys.reach", "", "", Language::cpp, 100);
    check(aux_has(reach, "LinearSys.reach: alg"), "a function shows the choices of its arguments");
    // a bare method name of several classes
    const std::string several = help_text("reduce", "", "", Language::cpp, 100);
    check(several.rfind("\"reduce\" is a method of several classes:", 0) == 0 &&
              aux_has(several, "Zonotope.reduce") && aux_has(several, "Use one of them, e.g."),
          "a bare method name lists the classes");
    // an unknown group or name: the closest one
    const std::string group = aux_message([] { (void)help_text("Zonotope", "method"); });
    check(aux_has(group, "\"method\" is no group of Zonotope; did you mean \"methods\"?"),
          "an unknown group");
    check(aux_has(aux_message([] { (void)help_text("Zonotpe"); }), "did you mean \"Zonotope\"?"),
          "an unknown name");
    // a namespace, the topic register and the overview
    check(help_text("cora.sets") == help_text("sets"), "a namespace with or without cora");
    check(aux_has(help_text("sets", "", "", Language::cpp, 100), "Zonotope - "),
          "the classes of sets");
    const std::string topic = help_text("register", "", "", Language::cpp, 100);
    check(aux_has(topic, "register_algorithm<") && aux_has(topic, "register_backend"),
          "the topic register names every registry");
    const std::string overview = help_text("", "", "", Language::cpp, 100);
    check(overview.rfind("CORA++ " + version(), 0) == 0, "the overview starts with the version");
    check(aux_has(overview, "Sets (cora::sets)") && aux_has(overview, "Can be registered") &&
              aux_has(overview, "Next:"),
          "the overview groups the namespaces and says how to go on");
}

/// The spellings help takes: MATLAB's, C++'s, a class in another case, namespaces or none.
void the_spellings_help_takes() {
    const std::string canonical = help_text("Zonotope.reduce", "", "", Language::cpp, 100);
    const std::string line = "(MATLAB: zonotope/reduce; CORA++: Zonotope.reduce)\n";
    // the other spellings: the same page under one line that names both
    for (const char *spelled : {"zonotope/reduce", "Zonotope::reduce", "ZONOTOPE.reduce",
                                "cora::sets::Zonotope::reduce"}) {
        check(help_text(spelled, "", "", Language::cpp, 100) == line + canonical, spelled);
    }
    // the namespaces with dots are the canonical name: no line
    check(help_text("sets.Zonotope.reduce", "", "", Language::cpp, 100) == canonical,
          "a namespace with dots");
    check(help_text("zonotope", "", "", Language::cpp, 100) ==
              "(MATLAB: zonotope; CORA++: Zonotope)\n" +
                  help_text("Zonotope", "", "", Language::cpp, 100),
          "a class in another case");
    // an unknown one: the closest canonical name
    check(aux_has(aux_message([] { (void)help_text("zonotpe/reduce"); }), "did you mean"),
          "an unknown spelling");
}

/// The tables of a module and a class, every table of the library, and what is refused.
void tables_and_their_refusals() {
    // every argument of every function, one table each; an entry printed is its text
    const std::vector<Choices> every = all_choices();
    bool found = false;
    for (const Choices &t : every) {
        found = found || (t.function() == "LinearSys.reach" && t.argument() == "alg" &&
                          t.size() == choices("LinearSys.reach", "alg").size());
    }
    check(every.size() >= 10 && found, "all_choices has the table of LinearSys.reach");
    const Choice standard = choices("LinearSys.reach", "alg").at("standard");
    std::ostringstream printed;
    printed << standard;
    check(printed.str() == choice_text(standard, Language::cpp), "an entry prints");
    // a module has classes and functions, a class its members, as groups
    const Choices classes = choices("sets", "classes");
    check(classes.group() && classes.size() > 5 && classes.at("Zonotope").name == "Zonotope",
          "the classes of a module");
    check(choices("sets", "functions").group(), "the functions of a module");
    check(choices("Zonotope", "methods").at("reduce").name == "reduce", "the methods of a class");
    // what has no choices, what is spelled another way, an unknown argument
    check(aux_has(aux_message([] { (void)choices("Zonotope.compact"); }),
                  "Zonotope.compact has no argument with choices"),
          "a function without choices");
    check(aux_has(aux_message([] { (void)choices("zonotope/reduce", "alg"); }),
                  "is spelled Zonotope.reduce here; cora.help takes the other spellings"),
          "another spelling is refused outside help");
    check(aux_has(aux_message([] { (void)choices("LinearSys.reach", "algo"); }),
                  "did you mean \"alg\"?"),
          "an unknown argument");
    check(aux_has(aux_message([] { (void)choices("Zonotope", "method"); }),
                  "\"method\" is no group of Zonotope; did you mean \"methods\"?"),
          "an unknown group");
    // a Python default is written True or False
    const Choice lin = choices("LinParamSys.reach", "alg").at("standard");
    check(aux_has(choice_text(lin, Language::python, 100), "True") &&
              aux_has(choice_text(lin, Language::cpp, 100), "true"),
          "a flag in each language");
}

/// The pages of help: the width, what prints, the sentences and the names.
void the_text_of_help() {
    // a width of 0 is the terminal's: COLUMNS, else 100
    test::set_env("COLUMNS", "60");
    const std::string narrow = help_text("sets", "classes");
    test::set_env("COLUMNS", "200");
    const std::string wide = help_text("sets", "classes");
    test::unset_env("COLUMNS");
    check(narrow != wide && wide == help_text("sets", "classes", "", Language::cpp, 200),
          "the width comes from COLUMNS");
    check(help_text("sets", "classes") == help_text("sets", "classes", "", Language::cpp, 100),
          "else 100 columns");
    // help prints the page to the output
    std::ostringstream out;
    std::streambuf *const old = std::cout.rdbuf(out.rdbuf());
    help("Zonotope.reduce");
    std::cout.rdbuf(old);
    check(out.str() == help_text("Zonotope.reduce", "", "", Language::cpp), "help prints its text");
    // the sentences and the names
    check(!first_sentence_of("Zonotope.reduce").empty() &&
              first_sentence_of("Nonsense.none").empty(),
          "the first sentence of a declaration, none of an unknown one");
    const std::vector<std::string> names = help_names();
    check(std::find(names.begin(), names.end(), "Zonotope.reduce") != names.end() &&
              std::find(names.begin(), names.end(), "LinearSys.reach") != names.end(),
          "the names help takes");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    the_rules_of_every_registry();
    a_subclass_finds_the_methods_of_its_base();
    threads_register_and_look_up();
    every_registry_of_the_library();
    the_table_of_an_argument();
    an_own_algorithm_is_listed();
    the_pages_of_help();
    the_spellings_help_takes();
    tables_and_their_refusals();
    the_text_of_help();
    return test::finish("registry");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
