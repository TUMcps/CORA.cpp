// test_con_zonotope_accessors - ConZonotope: the dimension and the generators

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@conZonotope/dim.m
// CORA: contSet/@conZonotope/generators.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_zonotope_testing.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const ConZonotope cz = test::hexagon();
        check(cz.dim() == 2 && Set(cz)->dim() == 2,
              b + ": the dimension is the rows of the center");
        check(close(cz.generators().matrix_transpose(), {1, 0, 1, 0, 1, 1}, 0) &&
                  cz.generators().matrix_transpose().shape() == Shape{2, 3},
              b + ": the generators");
    });
    return test::finish("con_zonotope accessors");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
