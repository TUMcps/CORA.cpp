// test_zonotope_accessors - Zonotope: the dimension and the generators

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contSet/@zonotope/dim.m
// CORA: contSet/@zonotope/generators.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const Zonotope Z(vec({1.0, 2.0, 3.0}), Tensor({{1.0, 0.0, 2.0}, {0.0, 1.0, 2.0}}));
        check(Z.dim() == 3 && Set(Z)->dim() == 3, b + ": the dimension is the rows of the center");
        check(close(Z.generators(), {1, 0, 2, 0, 1, 2}, 0) && Z.generators().shape() == Shape{2, 3},
              b + ": the generators");
    });
    return test::finish("zonotope accessors");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
