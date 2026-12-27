// test_polytope_vertex_matrices - the vertex matrices of a matrix polytope
//
// The matrices as given, their number, and the refused input.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@matPolytope/vertices.m
// CORA: matrixSet/@matPolytope/numverts.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The two matrices [1 2; 0 1] and [1 3; -1 2] of CORA's example.
Polytope aux_example() {
    return Polytope::matrix(Tensor::from_data({1, 2, 0, 1, 1, 3, -1, 2}, Shape{2, 2, 2}));
}

/// The matrices given come back, in their order.
void aux_matrices() {
    const Polytope A = aux_example();
    check(close(A.vertex_matrices(), Tensor::from_data({1, 2, 0, 1, 1, 3, -1, 2}, Shape{2, 2, 2})),
          "the vertex matrices are those given");
    check(A.vertex_matrices().size(0) == 2, "the number of vertices");
    check(raises([] { Polytope(Tensor({{1.0, 2.0}})).vertex_matrices(); }, Error::not_supported),
          "a polytope of vectors");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_matrices(); });
    ChecksScope off(false);
    check(aux_example().vertex_matrices().size(0) == 2, "the same with the checks off");
    return test::finish("polytope vertex_matrices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
