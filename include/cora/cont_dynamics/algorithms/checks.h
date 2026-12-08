// checks - the rules across options that several algorithms share
//
// The rules across options that several algorithms share: the orders that tensor_order 3 needs. The
// check of one option is part of its field (common_options.h).
//
// See also: common_options.h
//
// References: none (the checks of the options, not an algorithm)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's validateOptions checks all algorithms by one table

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/options.h"

namespace cora::dynamics::alg {
/// Raises if error_order or intermediate_order, which tensor_order 3 needs, is below 1.
inline void check_tensor_orders(const char *type, int tensor_order, int error_order,
                                int intermediate_order) {
    if (tensor_order == 3) {
        cora::options::check_value(type, "error_order (needed at tensor_order 3)",
                                   cora::options::at_least(1), error_order);
        cora::options::check_value(type, "intermediate_order (needed at tensor_order 3)",
                                   cora::options::at_least(1), intermediate_order);
    }
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
