// priv_quad_map_problem - what is wrong with the matrices of a quadratic map
//
// Syntax:
//           std::string problem = priv_quad_map_problem(Q, n);
//
// Inputs:
//           Q - the matrices of the outputs, each (n, n)
//           n - dimension of the sets
//
// Outputs:
//           problem - empty if Q is one or more (n, n) matrices, else what is wrong
//
// See also: Zonotope::quad_map, Interval::quad_map
//
// References:
//    [1] M. Althoff, B. H. Krogh. "Avoiding geometric intersection operations in reachability
//        analysis of hybrid systems", HSCC 2012.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contSet/@zonotope/quadMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::string priv_quad_map_problem(const std::vector<Tensor> &Q, int64_t n) {
    // 1. Q has at least one matrix
    if (Q.empty()) {
        return "Q needs at least one matrix";
    }
    // 2. every matrix is (n, n)
    for (const Tensor &M : Q) {
        if (M.shape() != Shape{n, n}) {
            return "every matrix of Q must be (" + std::to_string(n) + ", " + std::to_string(n) +
                   "), got the shape " + shape_text(M.shape());
        }
    }
    // 3. nothing is wrong
    return "";
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
