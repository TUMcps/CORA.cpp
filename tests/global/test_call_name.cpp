// test_call_name - errors and warnings name the function the user called, from the code's place

// Authors:       Claude Opus 5.5
// Written:       13-December-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA's CORAerror reads the names from dbstack (#497)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/message.h"
#include "cora/global/settings.h"
#include "global/call_name.h"
#include "testing.h"

#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace probe {

/// Public functions of a class, as the library writes them: a guard, then their work.
struct Probe {
    /// Raises `text` itself.
    static void inner(const std::string &text);

    /// Raises in a helper of its own.
    static void inner_helper();

    /// Calls inner, after handing over if `hand_over`.
    static void outer(bool hand_over);

    /// Raises in a check helper after inner has returned.
    static void outer_check();

    /// Warns inside inner.
    static void outer_warns();

    /// Warns itself.
    static void warns();

    /// A check that the user may call: raises in its helper.
    static void validate_value();

    /// Calls validate_value.
    static void outer_validates();
};

} // namespace probe

namespace {

/// A helper of a public function raises.
void aux_helper() { CORA_FAIL(Error::wrong_value, "from a helper"); }

/// The message of the error that f raises, "" if none.
template <class F>
std::string aux_message(F f) {
    try {
        f();
    } catch (const Error &e) {
        return e.message();
    }
    return "";
}

} // namespace

namespace probe {

void Probe::inner(const std::string &text) {
    InputChecks checks;
    CORA_FAIL(Error::wrong_value, text);
}

void Probe::inner_helper() {
    InputChecks checks;
    aux_helper();
}

void Probe::outer(bool hand_over) {
    InputChecks checks;
    if (hand_over) {
        checks.hand_over();
    }
    inner("text");
}

/// A check helper: named by the public function it checks for.
void check_value() { CORA_FAIL(Error::wrong_value, "checked"); }

void Probe::outer_check() {
    InputChecks checks;
    aux_message([] { inner("ignored"); });
    check_value();
}

void Probe::warns() {
    InputChecks checks;
    warn(Warning::deprecated, "a warning");
}

void Probe::outer_warns() {
    InputChecks checks;
    warns();
}

void Probe::validate_value() {
    Validation checks;
    aux_helper();
}

void Probe::outer_validates() {
    InputChecks checks;
    validate_value();
}

} // namespace probe

namespace {

using probe::Probe;

/// The names of GCC's functions: members, constructors, operators, lambdas, templates, helpers.
void gcc_names() {
    const std::string zono = "/home/u/x/src/sets/zonotope/";
    const auto name = [](const char *f, const std::string &file) {
        return cora::detail::call_name(f, file).name;
    };
    // members and constructors
    check(name("bool cora::sets::Zonotope::contains(const cora::sets::ContSet&, double) const",
               zono + "contains.cpp") == "Zonotope.contains",
          "a member function");
    check(name("cora::sets::Zonotope::Zonotope(cora::Tensor, cora::Tensor)",
               zono + "zonotope.cpp") == "Zonotope",
          "a constructor is its class");
    check(name("static cora::sets::Zonotope cora::sets::Zonotope::matrix(int)",
               zono + "zonotope.cpp") == "Zonotope.matrix",
          "a named constructor keeps its name");
    check(name("cora::nn::NeuralNetwork::Layer cora::nn::NeuralNetwork::Layer::conv2d(const "
               "cora::Tensor&)",
               "/b/src/nn/neural_network/conv2d.cpp") == "NeuralNetwork.Layer.conv2d",
          "a nested class");
    // free functions and operators
    check(name("std::vector<cora::Specification> cora::inverse(const "
               "std::vector<cora::Specification>&)",
               "/b/src/specification/inverse.cpp") == "Specification.inverse",
          "a free function is named after its folder");
    check(name("cora::sets::Zonotope cora::sets::operator+(const Zonotope&, const Zonotope&)",
               zono + "plus.cpp") == "Zonotope.plus",
          "an operator is named by its file");
    check(name("bool cora::sets::operator==(const Interval&, const Interval&)",
               "/b/src/sets/interval/operators.cpp") == "Interval.eq",
          "an operator of a file of several is named by a word");
    check(name("bool cora::sets::operator<(const Interval&, const Interval&)",
               "/b/src/sets/interval/operators.cpp") == "Interval.lt",
          "an operator with an angle bracket");
    check(name("cora::sets::Interval cora::sets::operator%(const Interval&, const Interval&)",
               "/b/src/sets/interval/operators.cpp") == "Interval.operator%",
          "an operator without a word keeps its symbol");
    check(name("cora::dynamics::LinearSys::reach(const ReachProblem<>&) const::<lambda(int)>",
               "/b/src/dynamics/linear_sys/reach.cpp") == "LinearSys.reach",
          "a lambda is the function around it");
    // templates, folders and _impl
    check(name("std::vector<T> cora::sets::Zonotope::tmpl(T) const [with T = double]",
               zono + "tmpl.cpp") == "Zonotope.tmpl",
          "a template");
    check(
        name("cora::mat_exp::ExpmResult cora::dynamics::mat_exp::expm(const IntervalMatrix&, int)",
             "/b/src/dynamics/linear_sys/mat_exp/expm.cpp") == "mat_exp.expm",
        "a folder without a class gives its module");
    check(name("cora::Tensor cora::matmul(const cora::Tensor&, const cora::Tensor&)",
               "/b/src/global/tensor/ops.cpp") == "Tensor.matmul",
          "a free function of the tensors");
    check(
        name(
            "cora::sets::Set cora::sets::Polygon::project_impl(const std::vector<long int>&) const",
            "/b/src/sets/polygon/project.cpp") == "Polygon.project",
        "an _impl is the operation it implements");
    // a folder without a class
    check(name("void cora::plot(const ContSet&)", "/b/src/global/plot/plot.cpp") == "plot",
          "a folder without a name");
    // helpers
    check(cora::detail::call_name("void cora::sets::{anonymous}::aux_check_inputs(const Zonotope&)",
                                  zono + "contains.cpp")
              .helper,
          "a helper of an anonymous namespace");
    check(cora::detail::call_name("void cora::sets::priv_reduce(Zonotope&)",
                                  zono + "private/priv_reduce.cpp")
              .helper,
          "a helper of a private file");
    check(cora::detail::call_name("cora::Tensor cora::nn::NeuralNetwork::Layer::aux_product(const "
                                  "cora::Tensor&) const",
                                  "/b/src/nn/neural_network/conv2d.cpp")
              .helper,
          "a member helper");
    // the namespaces of options and of raising, and the bindings
    check(
        cora::detail::call_name("void cora::option::refuse(int)", "/b/src/global/options_check.cpp")
            .helper,
        "the checks of options are helpers");
    check(
        cora::detail::call_name("void cora::detail::raise(int)", "/b/src/global/error.cpp").helper,
        "detail is a helper");
    check(cora::detail::call_name("void bind_hybrid(pybind11::module_&)",
                                  "/b/src/global/python/bindings/bind_hybrid.cpp")
              .helper,
          "a binding is a helper");
    check(!cora::detail::call_name("bool cora::sets::Zonotope::contains(double) const",
                                   zono + "contains.cpp")
               .helper,
          "a public function is no helper");
    check(cora::detail::call_name("", "").name.empty(), "no name at all");
}

/// The names of Clang's and MSVC's functions, and of Windows paths.
void clang_and_msvc_names() {
    const auto name = [](const char *f, const char *file) {
        return cora::detail::call_name(f, file).name;
    };
    check(name("auto cora::sets::Zonotope::contains(const ContSet &)::(anonymous "
               "class)::operator()(int) "
               "const",
               "/b/src/sets/zonotope/contains.cpp") == "Zonotope.contains",
          "a lambda of Clang");
    check(cora::detail::call_name("void cora::(anonymous namespace)::aux_x(int)",
                                  "/b/src/global/x.cpp")
              .helper,
          "an anonymous namespace of Clang");
    // MSVC
    check(
        name(
            "bool __cdecl cora::sets::Zonotope::contains(const class cora::sets::ContSet &,double) "
            "const",
            "C:\\b\\src\\sets\\zonotope\\contains.cpp") == "Zonotope.contains",
        "a member of MSVC");
    check(name("class cora::sets::Zonotope __cdecl cora::sets::operator +(const class "
               "cora::sets::Zonotope &,const class cora::sets::Zonotope &)",
               "C:\\b\\src\\sets\\zonotope\\plus.cpp") == "Zonotope.plus",
          "an operator of MSVC");
    check(name("auto __cdecl cora::sets::Zonotope::contains::<lambda_1>::operator ()(int) const",
               "C:\\b\\src\\sets\\zonotope\\contains.cpp") == "Zonotope.contains",
          "a lambda of MSVC");
    check(
        cora::detail::call_name("void __cdecl cora::`anonymous namespace'::aux_x(int)", "C:\\x.cpp")
            .helper,
        "an anonymous namespace of MSVC");
    check(name("bool __cdecl ::f(int)", "C:\\x.cpp") == "f", "a global qualifier");
}

/// The class of a folder: private/ and algorithms/ are the folder above, a header of a class is
/// its folder, a file outside the library has none, and no path is in a name.
void folder_classes() {
    check(cora::detail::folder_class("/b/src/dynamics/linear_sys/algorithms/standard.cpp") ==
              "LinearSys",
          "algorithms/ is the folder above");
    check(cora::detail::folder_class("/b/src/sets/polytope/private/priv_x.cpp") == "Polytope",
          "private/ is the folder above");
    check(cora::detail::folder_class("/usr/include/cora/sets/cont_set/cont_set.h") == "ContSet",
          "a header of a class");
    check(cora::detail::folder_class("/usr/include/cora/sets/zonotope/zonotope.h") == "Zonotope",
          "a header in a folder");
    // outside the library, an unlisted folder, and no path
    check(cora::detail::folder_class("/b/tests/sets/test_x.cpp").empty(),
          "a file outside the library");
    check(cora::detail::folder_class("/b/src/sets/unknown_folder/x.cpp").empty(),
          "a folder not listed goes up to sets, which has no class");
    const std::string named =
        cora::detail::call_name("void cora::f()", "/home/u/src/sets/zonotope/f.cpp").name;
    check(named == "Zonotope.f" && named.find('/') == std::string::npos, "no path in a name");
}

/// The function the user called comes first; another public function that raised follows as a
/// hint, a helper or a check is named by the public function it works for.
void messages_name_the_call() {
    check(aux_message([] { Probe::inner("text"); }) == "Probe.inner: text",
          "the function the user called");
    check(aux_message([] { Probe::outer(false); }) == "Probe.outer (in Probe.inner): text",
          "an inner public function as a hint");
    check(aux_message([] { Probe::outer(true); }) == "Probe.outer (in Probe.inner): text",
          "hand_over() keeps the name");
    check(aux_message([] { Probe::inner_helper(); }) == "Probe.inner_helper: from a helper",
          "a helper is named by its public function");
    check(aux_message([] { Probe::outer_check(); }) == "Probe.outer_check: checked",
          "a check helper, after an inner call has returned");
    check(aux_message([] { aux_helper(); }) == "from a helper", "a helper outside any call");
    // a check, called by the user or inside a public function
    check(aux_message([] { Probe::validate_value(); }) == "Probe.validate_value: from a helper",
          "a check the user called");
    check(aux_message([] { Probe::outer_validates(); }) == "Probe.outer_validates: from a helper",
          "a check of a public function is named by that function");
    {
        const cora::detail::NamedCall call("LinearSys.reach");
        check(aux_message([] { Probe::inner("text"); }) == "LinearSys.reach (in Probe.inner): text",
              "a name given by a binding");
    }
    const ChecksScope off(false);
    check(aux_message([] { Probe::outer(false); }) == "Probe.outer (in Probe.inner): text",
          "the names with the checks off");
}

/// A worker thread does not see the calls of the thread that started it.
void a_worker_thread_names_its_own_calls() {
    std::string message;
    InputChecks checks;
    std::thread worker([&message] { message = aux_message([] { Probe::inner("text"); }); });
    worker.join();
    check(message == "Probe.inner: text", "a worker thread");
}

/// Warnings are named the same way; the handler gets the record, the default one prints the
/// block "CORA warning (<id>):".
void warnings_name_the_call() {
    std::vector<std::pair<std::string, std::string>> got;
    WarningHandler previous = set_warning_handler(
        [&got](const Message &warning) { got.emplace_back(warning.id, warning.line()); });
    Probe::warns();
    Probe::outer_warns();
    set_warning_handler(std::move(previous));
    check(got.size() == 2 && got[0].first == "deprecated" &&
              got[0].second == "Probe.warns: a warning",
          "a warning raised directly");
    check(got.size() == 2 && got[1].second == "Probe.outer_warns (in Probe.warns): a warning",
          "a warning raised inside another public function");
    // the default handler: the block on stderr, plain where stderr is no terminal
    std::ostringstream err;
    std::streambuf *old = std::cerr.rdbuf(err.rdbuf());
    Probe::warns();
    std::cerr.rdbuf(old);
    check(err.str().starts_with("CORA warning (deprecated):\n") &&
              err.str().ends_with(" Probe.warns: a warning\n"),
          "the default handler's block");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    gcc_names();
    clang_and_msvc_names();
    folder_classes();
    messages_name_the_call();
    a_worker_thread_names_its_own_calls();
    warnings_name_the_call();
    return test::finish("call names");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
