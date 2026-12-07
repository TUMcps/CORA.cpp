// tolerance - the machine epsilon, the dtype's default and the scopes that override it
//
// Syntax:
//           resolve_tol(tol, dtype);
//           ToleranceScope loose(1e-10);
//           set_default_tolerance(t);
//
// See also: cora/global/tensor/tolerance.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's tolerance is eps and withinTol; here a dtype default.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tolerance.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <atomic>
#include <cmath>
#include <limits>
#include <optional>
#include <string>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The process default; NaN means unset (an atomic optional is not lock-free).
std::atomic<double> &aux_default() {
    static std::atomic<double> value(std::numeric_limits<double>::quiet_NaN());
    return value;
}

/// This thread's innermost scope.
thread_local Tol aux_scope;

} // namespace


// ===========================================  MAIN  =========================================== //

// The scope of this thread first, then the process default.
Tol current_tolerance() noexcept {
    // 1. the tolerance of the scope, if any
    if (aux_scope) {
        return aux_scope;
    }
    // 2. else the default
    const double value = aux_default().load(std::memory_order_relaxed);
    // 3. none if it is unset
    if (std::isnan(value)) {
        return std::nullopt;
    }
    // 4. result
    return value;
}

void set_default_tolerance(Tol tol) noexcept {
    // 1. a missing tolerance is stored as NaN
    aux_default().store(tol ? *tol : std::numeric_limits<double>::quiet_NaN(),
                        std::memory_order_relaxed);
}

// The argument, the settings, then the default of the dtype.
double resolve_tol(Tol tol, DType dtype) noexcept {
    // 1. a given tolerance wins
    if (tol) {
        return *tol;
    }
    // 2. then the tolerance of the scope or the default
    if (const Tol current = current_tolerance()) {
        return *current;
    }
    // 3. else the one of the data type
    return default_tol(dtype);
}

void check_tol(Tol tol, DType dtype, const char *operation) {
    // 1. the tolerance that applies
    const double resolved = resolve_tol(tol, dtype);
    // 2. NaN fails the comparison too
    if (!(resolved >= 0)) {
        CORA_FAIL(Error::wrong_value, std::string(operation) + ": tol must be nonnegative, got " +
                                          std::to_string(resolved));
    }
}

void check_tol(Tol tol, const char *operation) { check_tol(tol, DType::float64, operation); }

ToleranceScope::ToleranceScope(double tol) noexcept : previous_(aux_scope) { aux_scope = tol; }

ToleranceScope::~ToleranceScope() { aux_scope = previous_; }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
