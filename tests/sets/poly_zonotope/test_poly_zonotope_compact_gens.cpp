// test_poly_zonotope_compact_gens - PolyZonotope compact_gens: equal exponents added

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       12-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/compact_.m
// CORA.cpp: coracpp/polyZonotope/compact_gens

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "testing.h"

#include <string>
#include <vector>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        // generators 0, 2, 3 have the exponent (1, 0), 1 has (0, 1), 4 has (0, 0), 5 is zero (2, 1)
        const PolyZonotope P(vec({1.0, 2.0}),
                             Tensor::from_data({1.0, -1.0, 0.5, 3.0, 0.25, 0.125, //
                                                4.0, 8.0, 1.0, 2.0, 0.0, 0.0},
                                               {6, 2}),
                             Tensor::from_data({0.5, 0.0}, {1, 2}),
                             {{1, 0}, {0, 1}, {1, 0}, {1, 0}, {0, 0}, {2, 1}}, {1, 2},
                             cora::sets::detail::Verbatim{});
        const PolyZonotope C = P.compact_gens();
        check(C.num_dependent() == 4, b + ": one column per exponent column");
        const std::vector<double> g = C.generators().matrix_transpose().data();
        // the least index keeps the sum, the others of its class are added by the last first
        check(g[0] == 1.0 + (0.25 + 4.0) && g[1] == 0.5 && g[2] == 1.0 && g[3] == 0.0,
              b + ": the first entries of the merged generators");
        check(g[4] == -1.0 + (0.125 + 8.0) && g[5] == 3.0 && g[6] == 2.0 && g[7] == 0.0,
              b + ": the second entries of the merged generators");
        check(C.exponents()[2] == std::vector<int>({0, 0}) &&
                  C.exponents()[3] == std::vector<int>({2, 1}),
              b + ": the constant column and the zero column stay, in their order");
        check(C.num_factors() == 2 && close(C.center(), {1.0, 2.0}, 0) &&
                  C.independent_generators().shape()[0] == 1,
              b + ": the factors, the center and the independent generators stay");
        check(P.compact().num_dependent() < C.num_dependent(),
              b + ": compact drops what this keeps");
        // distinct exponents: the set is returned as it is
        const PolyZonotope D(vec({0.0}), Tensor::from_data({1.0, 0.0}, {2, 1}),
                             Tensor::zeros({0, 1}), {{1}, {2}}, {1},
                             cora::sets::detail::Verbatim{});
        check(D.compact_gens().num_dependent() == 2,
              b + ": distinct exponents (and a zero column) stay");
    });
    ChecksScope off(false);
    return test::finish("poly_zonotope compact_gens");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
