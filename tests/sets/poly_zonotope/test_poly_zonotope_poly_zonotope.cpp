// test_poly_zonotope_poly_zonotope - PolyZonotope constructor: merging and refusals

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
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

/// Equal exponents add, zero generators and zero independent generators go.
void merge_known(const std::string &b) {
    const PolyZonotope P(vec({0.0, 0.0}), Tensor::from_data({1, 3, 2, 5, 0, 0}, {3, 2}),
                         Tensor::from_data({0, 0, 0, 0}, {2, 2}), {{1}, {1}, {2}}, {1});
    check(P.num_dependent() == 1 && P.independent_generators().shape()[0] == 0,
          b + ": the first two generators merge, the zero one and the zero independent ones go");
    check(close(P.generators(), {3.0, 8.0}, 0),
          b + ": the merged generator is the sum (1, 3) + (2, 5)");
    const PolyZonotope Z(Zonotope(vec({1.0, 2.0}), Tensor::from_data({1, 0, 0, 1}, {2, 2})));
    check(Z.num_dependent() == 2 && Z.num_factors() == 2, b + ": a zonotope has E = I");
}

/// The operations refuse wrong arguments; each message names the operation the user called.
void operations_refuse() {
    // a polynomial zonotope from a zonotope, and a batch of zonotopes
    const PolyZonotope P(Zonotope(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}})));
    const Zonotope B(Tensor::zeros({3, 2}), Tensor::ones({3, 1, 2}));
    const Interval wide = Interval::matrix(Tensor::zeros({2, 3}), Tensor::ones({2, 3}));
    test::refuses_all({
        {"get_subset at the empty interval",
         [&] { P.get_subset({P.ids()[0]}, Interval::empty(1)); }, Error::wrong_value,
         "PolyZonotope.get_subset"},
        {"an interval matrix of 3 columns", [&] { P.linear_map(wide); }, Error::dimension_mismatch,
         "PolyZonotope.linear_map"},
        {"plus of a batch of zonotopes", [&] { P.plus(B); }, Error::dimension_mismatch,
         "PolyZonotope.plus"},
        {"a batch of centers",
         [] {
             PolyZonotope(Tensor::zeros({3, 2}), Tensor::ones({3, 1, 2}), Tensor::zeros({3, 0, 2}),
                          {{1}}, {1});
         },
         Error::wrong_input_in_constructor, "PolyZonotope"},
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { merge_known(b); });
    check(test::raises(
              [] {
                  PolyZonotope(vec({0.0}), Tensor::zeros({1, 2}), Tensor::zeros({0, 1}), {{1}},
                               {1});
              },
              Error::wrong_input_in_constructor),
          "constructor: generators of another dimension");
    // an exponent per identifier, and nonnegative exponents
    check(test::raises(
              [] {
                  PolyZonotope(vec({0.0}), Tensor::zeros({1, 1}), Tensor::zeros({0, 1}), {{1, 1}},
                               {1});
              },
              Error::wrong_input_in_constructor),
          "constructor: an exponent per identifier");
    // negative exponents are refused
    check(test::raises(
              [] {
                  PolyZonotope(vec({0.0}), Tensor::zeros({1, 1}), Tensor::zeros({0, 1}), {{-1}},
                               {1});
              },
              Error::wrong_input_in_constructor),
          "constructor: negative exponents");
    operations_refuse();
    ChecksScope off(false);
    check(
        known().dim() == 2 &&
            PolyZonotope(vec({0.0}), Tensor::zeros({0, 1}), Tensor::zeros({0, 1}), {}, {}).dim() ==
                1,
        "constructor: valid with the checks off");
    return test::finish("poly_zonotope poly_zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
