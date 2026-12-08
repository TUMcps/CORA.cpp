// checks - the checks that the options of several algorithms share
//
// The step size, an order, a partition of the state, the tensor order and the enclosure methods of
// an algorithm are refused with the name of the algorithm in the message; check_* raise, validate_*
// do the same unless the checks are off (Validation).
//
// See also: standard.h
//
// References: none (the checks of the options, not an algorithm)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's validateOptions checks all algorithms by one table

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/enclose.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics::alg {
/// Raises if the step size is not positive and finite (the name of the algorithm in the message).
inline void check_time_step(double time_step, const char *name) {
    if (!(time_step > 0 && time_step < 1e300)) {
        CORA_FAIL(Error::wrong_value,
                  std::string(name) + ": time_step must be positive and finite, got " +
                      std::to_string(time_step) + "; e.g. alg::" + name + "{.time_step = 0.01}");
    }
}

/// A positive step size, checked with the name of the algorithm in the message.
inline void validate_time_step(double time_step, const char *name) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_time_step(time_step, name);
    }
}

/// Raises if the order is below `least` (its name in the message).
inline void check_order(int value, int least, const char *what, const char *name) {
    if (!(value >= least)) {
        CORA_FAIL(Error::wrong_value, std::string(name) + ": " + what + " must be at least " +
                                          std::to_string(least) + ", got " + std::to_string(value));
    }
}

/// An order of at least `least`, checked with its name in the message.
inline void validate_order(int value, int least, const char *what, const char *name) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_order(value, least, what, name);
    }
}

/// Raises if the partition is empty, or its blocks leave a gap or run backwards.
inline void check_partition(const std::vector<std::array<int64_t, 2>> &partition,
                            const char *name) {
    if (!(!partition.empty())) {
        CORA_FAIL(Error::wrong_value,
                  std::string(name) +
                      ": partition must list the blocks of the state, e.g. {{0, 1}, {2, 2}}");
    }
    int64_t next = 0;
    for (const std::array<int64_t, 2> &block : partition) {
        if (!(block[0] == next && block[1] >= block[0])) {
            CORA_FAIL(Error::wrong_value,
                      std::string(name) + ": the blocks of partition must follow each other from 0 "
                                          "without a gap, each [first, last] with first <= last");
        }
        next = block[1] + 1;
    }
}

/// A partition of the state into blocks [first, last] (0-based), non-empty.
inline void validate_partition(const std::vector<std::array<int64_t, 2>> &partition,
                               const char *name) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_partition(partition, name);
    }
}

/// Raises if the tensor order is neither 2 nor 3.
inline void check_tensor_order(int tensor_order, const char *name) {
    if (!(tensor_order == 2 || tensor_order == 3)) {
        CORA_FAIL(Error::wrong_value, std::string(name) + ": tensor_order must be 2 or 3, got " +
                                          std::to_string(tensor_order));
    }
}

/// The orders of the algorithm "lin" that NonlinearSys reach and a nonlinear location share: the
/// Taylor order of the linearization error, and the orders the sets of that error are reduced to.
inline void validate_tensor_orders(int tensor_order, int error_order, int intermediate_order,
                                   const char *name) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_tensor_order(tensor_order, name);
    }

    // error_order and intermediate_order matter only at tensor_order 3
    if (tensor_order == 3) {
        validate_order(error_order, 1, "error_order (needed at tensor_order 3)", name);
        validate_order(intermediate_order, 1, "intermediate_order (needed at tensor_order 3)",
                       name);
    }
}

/// Raises if no enclosure method is named.
inline void check_enclose(const std::vector<Enclose> &enclose, const char *name) {
    if (!(!enclose.empty())) {
        CORA_FAIL(Error::wrong_value,
                  std::string(name) + ": enclose must name a method, e.g. {Enclose::box}");
    }
}

/// The enclosure methods of a guard intersection, one at least.
inline void validate_enclose(const std::vector<Enclose> &enclose, const char *name) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_enclose(enclose, name);
    }
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
