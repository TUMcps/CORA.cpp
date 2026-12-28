// example_zoo_01 - a function bounded by several enclosures at once
//
// The function sin(x) (x + 1) over [-1, 1]: interval arithmetic, Taylor models and affine
// arithmetic give different ranges, and the zoo of all three intersects them.
//
// Syntax:
//           build/examples/cpp/example_zoo_01
//
// Outputs:
//           the range by each method and by the zoo
//
// See also: example_usage_01_intervals, the Python example of the same name

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: examples/contSet/example_zoo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zoo/zoo.h"

#include <iostream>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::tensor;


// ===========================================  MAIN  =========================================== //

int main() {
    // Parameters ------------------------------------------------------------------------------

    // the interval and the methods
    const Interval I(Tensor({-1.0}), Tensor({1.0}));
    const std::vector<std::string> methods = {"interval", "taylm(int)", "affine(int)"};
    const int max_order = 3;


    // Function --------------------------------------------------------------------------------

    const Expr x = Expr::var(0), f = sin(x) * (x + 1.0);


    // Range Bounding --------------------------------------------------------------------------

    // the range by each method alone
    for (const std::string &method : methods) {
        const Zoo one = Zoo::evaluate(f, Zoo::from_interval(I, {method}, max_order));
        std::cout << method << ": " << one.interval() << "\n";
    }

    // the range by all of them at once
    const Zoo all = Zoo::evaluate(f, Zoo::from_interval(I, methods, max_order));
    std::cout << "zoo: " << all.interval() << "\n";

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
