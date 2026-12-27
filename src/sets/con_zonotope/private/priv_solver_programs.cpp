// priv_solver_programs - the point of a support of a constrained zonotope
//
// The factors of the maximizer are the certificate's that hold exactly, else the solver's, and the
// point c + G x is summed in doubles: no theorem covers the point, the bound beside it is proved
// (priv_linear_programs.cpp).
//
// Syntax:
//           PrivSupport s = priv_with_maximizer(H, value, std::move(best));
//
// Inputs:
//           H - a single constrained zonotope on the host
//           value - the proved bound
//           best - the certificate of the program of a support
//
// Outputs:
//           s - the value, the point c + G x (n values) and the factors x
//
// See also: priv_linear_programs, priv_maximizer

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB hands its matrices to CORAlinprog as they are
// CORA.cpp: coracpp/polytope/solver_programs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/polytope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

PrivSupport priv_with_maximizer(const HostConZonotope &H, double value, LinProgResult best) {
    // 1. the factors of the maximizer
    std::vector<double> x = priv_maximizer(std::move(best), std::size_t(H.m));
    // 2. the point c + G x
    std::vector<double> point = H.c;
    // 3. every generator times its factor, added in order
    for (int64_t i = 0; i < H.n; ++i) {
        for (int64_t j = 0; j < H.m; ++j) {
            point[i] += H.G[i * H.m + j] * x[j];
        }
    }
    // 4. with the value
    return {value, std::move(point), std::move(x)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
