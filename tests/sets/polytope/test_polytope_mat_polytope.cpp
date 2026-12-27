// test_polytope_mat_polytope - the vertices of a polytope as matrices of one column
//
// By hand from vertices and from halfspaces, and the refused input.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: contSet/@polytope/matPolytope.m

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

/// Every vertex is a column.
void aux_columns() {
    const Polytope v(Tensor({{1.0, 2.0}, {3.0, 4.0}}));
    check(
        close(v.mat_polytope().vertex_matrices(), Tensor::from_data({1, 2, 3, 4}, Shape{2, 2, 1})),
        "mat_polytope of vectors");
    // a halfspace polytope computes its vertices
    const Polytope box(Tensor({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}),
                       Tensor({1.0, 1.0, 1.0, 1.0}));
    check(box.mat_polytope().vertex_matrices().shape() == Shape{4, 2, 1}, "from halfspaces");
    check(raises([&] { v.mat_polytope().mat_polytope(); }, Error::not_supported),
          "a matrix polytope");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_columns(); });
    ChecksScope off(false);
    check(Polytope(Tensor({{1.0, 2.0}})).mat_polytope().dim(1) == 2,
          "the same with the checks off");
    return test::finish("polytope mat_polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
