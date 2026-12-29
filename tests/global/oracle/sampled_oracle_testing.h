// sampled_oracle_testing - how far computed matrices of a step lie from the exact ones
//
// CORALean's LinearSys.sampledDistanceFloat (linearSys.sampledDistance) encloses the exponential of
// [A M; 0 0] dt, proven, and bounds every entry of the difference to the computed first rows S: the
// matrices that CORA.cpp takes from its matrix exponential or logarithm are within that distance of
// the exact ones. The tests check that it is of rounding size. The oracle computes it with directed
// rounding (binary64), at which its theorem holds, also when CORA.cpp rounds to nearest.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_sampled_distance.h"
#include "testing.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>

namespace test::oracle {

/// Checks that S is within rounding errors of the first rows of e^{[A M; 0 0] dt} (M (n, 0) if it
/// is not given): the distance, proven by the oracle, is at most 1e-12 (1 + max |S|). Prints the
/// distance if `what` asks for the report (it is printed for every failure).
inline double check_sampled_distance(const cora::Tensor &A, const std::optional<cora::Tensor> &M,
                                     double dt, const cora::Tensor &S, const std::string &what) {
    const cora::Tensor terms = M ? *M : A.zeros_like(cora::Shape{A.size(0), 0});
    // CORA.cpp's own distance, which linear_sys_dt, simulate and reach_inner check on lean
    const std::optional<double> mine = cora::dynamics::priv_sampled_distance(A, terms, dt, S);
    // the distance is proven at directed rounding only
    const cora::lean::DTypeScope directed("binary64");
    const cora::lean::Reply reply =
        cora::lean::ask("linearSys.sampledDistance", {{"A", cora::lean::Tensor(A)},
                                                      {"M", cora::lean::Tensor(terms)},
                                                      {"timeStep", dt},
                                                      {"S", cora::lean::Tensor(S)}});
    const auto d = reply.get<std::optional<double>>("d");
    const double size = S.abs().max().item();
    const bool near = d && *d <= 1e-12 * (1 + size);
    test::check(mine && d && *mine == *d, what + ": the distance of CORA.cpp is the oracle's");
    test::check(near, what + ": within rounding errors of the exact matrices, distance " +
                          std::to_string(d ? *d : -1.0));
    if (d) {
        std::printf("    %s: distance %.3g\n", what.c_str(), *d);
    }
    return d ? *d : -1.0;
}

} // namespace test::oracle

// ---------------------------------------  END OF CODE  ---------------------------------------- //
