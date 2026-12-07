// test_poly_zonotope_split_longest_gen - PolyZonotope split_longest_gen: the factor of the longest
//
// The longest dependent generator is the one of the largest sum of squares; the set is halved along
// the factor of its largest exponent, which split_dep_factor of that identifier gives as well.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/splitLongestGen.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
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
        // the second generator is the longer one: the factor 9 is halved
        const PolyZonotope P(vec({0.0, 0.0}), Tensor::from_data({1, 0, 0, 2}, {2, 2}),
                             Tensor::zeros({0, 2}), {{1, 0}, {0, 1}}, {7, 9});
        const auto [L1, L2] = P.split_longest_gen();
        const auto [E1, E2] = P.split_dep_factor(9);
        check(close(L1.generators(), E1.generators()) && close(L2.center(), E2.center()),
              b + ": the factor of the longest generator");
    });
    check(test::raises(
              [] {
                  PolyZonotope(vec({0.0}), Tensor::zeros({0, 1}), Tensor::zeros({0, 1}), {}, {})
                      .split_longest_gen();
              },
              Error::wrong_value),
          "split_longest_gen: no dependent generator");
    // with the checks off, a valid call still works
    ChecksScope off(false);
    const PolyZonotope P(vec({0.0}), Tensor::from_data({1}, {1, 1}), Tensor::zeros({0, 1}), {{1}},
                         {1});
    check(P.split_longest_gen().first.dim() == 1, "split_longest_gen: valid, checks off");
    return test::finish("poly_zonotope split_longest_gen");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
