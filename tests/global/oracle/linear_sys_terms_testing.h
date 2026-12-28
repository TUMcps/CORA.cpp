// linear_sys_terms_testing - random linear systems with every term for the oracle tests
//
// A system with B, c, C, D, k, E and F, and its terms as the operands of a request.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"

#include <optional>
#include <vector>

namespace test::oracle {

/// A system with every term: 3 states, 2 inputs, 2 outputs, 2 disturbances, 3 noises.
inline cora::dynamics::LinearSys random_linear_system(Random &rnd) {
    return cora::dynamics::LinearSys(rnd.matrix(3, 3), rnd.matrix(3, 2), rnd.point(3),
                                     rnd.matrix(2, 3), rnd.matrix(2, 2), rnd.point(2),
                                     rnd.matrix(3, 2), rnd.matrix(2, 3));
}

/// The operands of the system, those it has.
inline std::vector<cora::lean::Operand> operands_of(const cora::dynamics::LinearSys &sys) {
    std::vector<cora::lean::Operand> out{{"A", cora::lean::Tensor::from(sys.A())}};
    const auto add = [&](const char *name, const std::optional<cora::Tensor> &M) {
        if (M) {
            out.push_back({name, cora::lean::Tensor::from(*M)});
        }
    };
    add("B", sys.B());
    add("c", sys.c());
    add("C", sys.C());
    add("D", sys.D());
    add("k", sys.k());
    add("E", sys.E());
    add("F", sys.F());
    return out;
}

} // namespace test::oracle

// ---------------------------------------  END OF CODE  ---------------------------------------- //
