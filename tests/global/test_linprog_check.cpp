// test_linprog_check - whether linprog's answers are checked exactly: the setting and its scopes
//
// Property: "auto" checks on the lean backend and on no other; "on" and "off" hold on every one
// Property: scopes nest and are restored, after an exception too; a new thread sees the process
//           default, not the scopes of the thread that starts it
// Regression: the support of {3x <= 1, -x <= 0, 0 <= y <= 1} along (1, 0) is the solver's
//           1/3 - 2^-54/3 unchecked, and the proved bound above 1/3 checked

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA trusts the solver's optimum

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <cmath>
#include <string>
#include <thread>
#include <vector>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// "auto" follows the backend of the thread; "on" and "off" do not.
void backends() {
    const std::vector<std::string> names = {"eigen", "lean"};
    for (const std::string &name : names) {
        const BackendScope backend(name);
        check(current_linprog_check() == "auto", name + ": auto is the default");
        check(linprog_checked() == (name == "lean"), name + ": auto checks on lean only");
        const LinProgCheckScope on("on");
        check(linprog_checked() && current_linprog_check() == "on", name + ": on");
        const LinProgCheckScope off("off");
        check(!linprog_checked() && current_linprog_check() == "off", name + ": off");
    }
}

/// Scopes nest, an exception restores them, and an unknown name is refused.
void scopes() {
    const LinProgCheckScope off("off");
    bool thrown = false;
    try {
        const LinProgCheckScope on("on");
        {
            const LinProgCheckScope inner("auto");
            check(current_linprog_check() == "auto", "an inner auto");
        }
        check(current_linprog_check() == "on", "the outer scope again");
        CORA_FAIL(Error::wrong_value, "out of the scope");
    } catch (const Error &) {
        thrown = true;
    }
    check(thrown && current_linprog_check() == "off", "restored after an exception");
    bool refused = false;
    try {
        const LinProgCheckScope bad("maybe");
    } catch (const Error &) {
        refused = true;
    }
    check(refused && current_linprog_check() == "off", "an unknown name changes nothing");
}

/// The setting a new thread sees.
std::string aux_in_thread() {
    std::string seen;
    std::thread([&] { seen = current_linprog_check(); }).join();
    return seen;
}

/// The process default reaches new threads, a scope does not.
void threads() {
    set_default_linprog_check("on");
    {
        const LinProgCheckScope off("off");
        check(aux_in_thread() == "on", "a new thread sees the process default");
        check(current_linprog_check() == "off", "the scope wins on its thread");
    }
    set_default_linprog_check("auto");
    check(aux_in_thread() == "auto", "the default restored");
}

/// The largest x of {3x <= 1, -x <= 0, 0 <= y <= 1}, along the direction (1, 0).
double aux_largest_x() {
    const sets::Polytope P(Tensor({{3.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}),
                           Tensor::from_data({1.0, 0.0, 1.0, 0.0}, {4}));
    return P.interval().sup().data()[0];
}

/// Checked and unchecked differ: the solver's optimum lies below 1/3, the proved bound above it.
void on_and_off() {
    const double third = 1.0 / 3.0; // below 1/3
    for (const std::string name : {"eigen", "lean"}) {
        const BackendScope backend(name);
        {
            const LinProgCheckScope on("on");
            check(aux_largest_x() == std::nextafter(third, 1.0), name + ": the proved bound");
        }
        {
            const LinProgCheckScope off("off");
            check(aux_largest_x() == third, name + ": the solver's optimum");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    backends();
    scopes();
    threads();
    on_and_off();
    return test::finish("linprog_check");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
