// linprog_check - whether the answers of linprog are checked exactly: the setting and its scopes
//
// linprog checks the solver's answers in exact rational arithmetic, or takes them as they
// are, within the solver's tolerance. "auto" (the default) checks while this thread's backend is
// lean, or a solver of one's own is in force (LinProgSolverScope): only on lean does a certificate
// hold, up to rounding (docs/backend.md). "on" and "off" say so on every backend. This is the one
// exception to "a backend changes only the arithmetic": nothing else asks for the backend's name,
// and with the check off the same steps run without it. A scope (LinProgCheckScope) overrides the
// process default on one thread (set_default_linprog_check, or CORACPP_LINPROG_CHECK in the
// environment).
//
// Syntax:
//           LinProgCheckScope on("on");
//           set_default_linprog_check("off");
//           std::string setting = current_linprog_check();
//           bool checked = linprog_checked();
//
// Inputs:
//           check - "auto", "on" or "off"
//
// Outputs:
//           setting - the setting in force on this thread
//           checked - whether the answers are checked now
//
// See also: linprog, BackendScope, ChecksScope

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   30-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA trusts the solver's optimum

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "global/priv_linprog.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <initializer_list>
#include <string>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The settings; none is a thread without a scope.
enum class Check : signed char { none, automatic, on, off };

/// The setting named check, none for any other name.
Check aux_read(const std::string &check) {
    if (check == "auto") {
        return Check::automatic;
    }
    if (check == "on") {
        return Check::on;
    }
    return check == "off" ? Check::off : Check::none;
}

/// The setting named check, and the refusal of any other name.
Check aux_parse(const std::string &check) {
    const Check parsed = aux_read(check);
    if (parsed == Check::none) {
        CORA_FAIL(Error::wrong_value,
                  "linprog check must be 'auto', 'on' or 'off', got '" + check + "'");
    }
    return parsed;
}

/// The process default: CORACPP_LINPROG_CHECK if it names a setting, else automatic.
std::atomic<Check> &aux_default() {
    static std::atomic<Check> check([] {
        const char *value = std::getenv("CORACPP_LINPROG_CHECK");
        const Check parsed = value ? aux_read(value) : Check::none;
        return parsed == Check::none ? Check::automatic : parsed;
    }());
    return check;
}

/// This thread's override.
thread_local Check aux_override = Check::none;

/// The setting in force: the innermost scope's, else the process default.
Check aux_current() {
    return aux_override != Check::none ? aux_override
                                       : aux_default().load(std::memory_order_relaxed);
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string current_linprog_check() {
    // 1. the setting in force
    const Check check = aux_current();
    // 2. its name
    return check == Check::on ? "on" : (check == Check::off ? "off" : "auto");
}

bool linprog_checked() {
    // 1. "on" and "off" say it; "auto" checks a solver of one's own
    const Check check = aux_current();
    const bool own = detail::priv_linprog_solver() != nullptr;
    // 2. "auto": also on lean, NOLINTNEXTLINE(backend): certificates come from lean
    return check == Check::automatic ? own || backend().name() == "lean" : check == Check::on;
}

bool linprog_badly_scaled(std::initializer_list<Tensor> data) {
    // 1. the largest entry of a tensor beyond the range of the solver's tolerances
    return std::any_of(data.begin(), data.end(), [](const Tensor &t) {
        const double largest = t.numel() > 0 ? t.detach().abs().max().item() : 0.0;
        return largest > 0x1p40 || (largest > 0 && largest < 0x1p-40);
    });
}

bool linprog_checked_if(bool badly_scaled) {
    // 1. as the setting says, or under "auto" for badly scaled data
    return linprog_checked() || (aux_current() == Check::automatic && badly_scaled);
}

bool linprog_checked_for(std::initializer_list<Tensor> data) {
    // 1. by the scale of the data
    return linprog_checked_if(linprog_badly_scaled(data));
}

void set_default_linprog_check(const std::string &check) {
    // 1. the default setting
    aux_default().store(aux_parse(check), std::memory_order_relaxed);
}

LinProgCheckScope::LinProgCheckScope(const std::string &check)
    : previous_(static_cast<signed char>(aux_override)) {
    // 1. the setting of the scope, restored when it ends
    aux_override = aux_parse(check);
}

LinProgCheckScope::~LinProgCheckScope() { aux_override = static_cast<Check>(previous_); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
