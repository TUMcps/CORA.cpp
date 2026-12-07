// test_polygon_is_full_dim - Polygon::is_full_dim: some piece has an area

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "polygon_testing.h"
#include "testing.h"

#include <cmath>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void interior() {
    check(test::l_shape().is_full_dim(), "is_full_dim: the L");
    check(!Polygon({Polytope(Tensor({{0.0, 0.0}, {1.0, 1.0}, {2.0, 2.0}}))}).is_full_dim(),
          "is_full_dim: a segment has none");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    interior();
    {
        ChecksScope off(false);
        check(test::l_shape().is_full_dim(), "is_full_dim: the same with the checks off");
    }
    return test::finish("polygon is_full_dim");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
