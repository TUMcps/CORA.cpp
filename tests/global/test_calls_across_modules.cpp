// test_calls_across_modules - the library sees the guards entered in another module
//
// The Python module is built with hidden symbols: with a shared libcora (CORACPP_SHARED) an inline
// variable exists once in each of the two. This program is built the same way and enters the guards
// itself: the library must not check inputs again inside them, and its messages must name the call.
// With a static library there is one module, and the test holds without the record being shared.

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the record of the active calls (#497)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "global/call_name.h"
#include "testing.h"

#include <string>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// What the library says to an interval whose lower bound is above its upper one; empty if nothing.
std::string refused() {
    try {
        const sets::Interval I(Tensor({2.0}), Tensor({1.0}));
    } catch (const Error &e) {
        return e.what();
    }
    return "";
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!cora::detail::checks_compiled) {
        return 0;
    }
    check(!refused().empty(), "an outermost call of the library checks its inputs");
    {
        InputChecks checks;
        check(checks.on(), "the guard of this module is the outermost one");
        check(refused().empty(), "the library sees the entry depth and does not check again");
        checks.hand_over();
        check(!refused().empty(), "handed over, the library checks");
    }
    {
        const cora::detail::NamedCall call("Probe.call");
        check(cora::detail::active_call_names().call == "Probe.call", "the library knows the call");
        check(refused().find("Probe.call") != std::string::npos, "its messages name the call");
    }
    check(cora::detail::active_call_names().call.empty(), "a call that ended leaves no name");
    check(refused().find("Probe.call") == std::string::npos, "nor do the messages keep it");
    return test::finish("the calls across modules");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
