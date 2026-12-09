// test_poly_zonotope_interval - PolyZonotope interval: the interval of the enclosing zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// pZ = {(1, 0) + a (1, 1) + a b (0, 2) + (0, 1) t}: generators on a and a b, one independent.
PolyZonotope known() {
    return {vec({1.0, 0.0}),
            Tensor::from_data({1, 1, 0, 2}, {2, 2}),
            Tensor::from_data({0, 1}, {1, 2}),
            {{1, 0}, {1, 1}},
            {1, 2}};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const PolyZonotope P = known();
        const Interval I = P.interval();
        // c +- (|1| + 0) and (|1| + |2| + 1): the zonotope has the generators (1,1), (0,2), (0,1)
        check(close(I.inf(), {0.0, -4.0}, 0) && close(I.sup(), {2.0, 4.0}, 0),
              b + ": the interval enclosure of the zonotope");
    });

    ChecksScope off(false);
    check(known().interval().inf().shape()[0] == 2, "interval: valid with the checks off");
    return test::finish("poly_zonotope interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
