// test_zonotope_mat_polytope - a matrix zonotope as the matrix polytope of its corners
//
// By hand and the refused inputs.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@matZonotope/matPolytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The corner matrices.
void aux_corners() {
    const Zonotope G =
        Zonotope::matrix(Tensor({{1.0, 0.0}}), Tensor::from_data({0.5, 1.0}, Shape{1, 1, 2}));
    check(close(G.mat_polytope().vertex_matrices(),
                Tensor::from_data({0.5, -1.0, 1.5, 1.0}, Shape{2, 1, 2})),
          "corners of a matrix zonotope");
    check(raises([] { Zonotope(Tensor({1.0}), Tensor({{1.0}})).mat_polytope(); },
                 Error::not_supported),
          "a vector zonotope");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_corners(); });
    ChecksScope off(false);
    check(Zonotope::matrix(Tensor({{0.0}}), Tensor::from_data({1.0}, Shape{1, 1, 1}))
                  .mat_polytope()
                  .V()
                  .size(0) == 2,
          "the same with the checks off");
    return test::finish("zonotope mat_polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
