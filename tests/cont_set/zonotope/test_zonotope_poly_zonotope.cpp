// test_zonotope_poly_zonotope - Zonotope::poly_zonotope: the polynomial zonotope of a zonotope

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@zonotope/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Every generator is dependent with a factor of its own, numbered from 1; none is independent.
void identity_exponents(const std::string &b) {
    const Zonotope Z(vec({1.0, -1.0}), Tensor({{1.0, 0.0}, {0.5, 2.0}, {0.0, 3.0}}));
    const PolyZonotope poly = Z.poly_zonotope();
    check(close(poly.center(), {1, -1}, 0) && close(poly.generators(), {1, 0, 0.5, 2, 0, 3}, 0),
          b + ": the center and the generators of the zonotope");
    check(poly.independent_generators().shape() == std::vector<int64_t>({0, 2}),
          b + ": no independent generators");
    check(poly.exponents() == Exponents({{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}) &&
              poly.ids().size() == 3 && poly.ids()[1] == poly.ids()[0] + 1 &&
              poly.ids()[2] == poly.ids()[0] + 2,
          b + ": the identity exponents on new factors");
    check(PolyZonotope(Z).exponents() == poly.exponents(),
          b + ": the constructor gives the same set");
}

/// A batch is refused; with the checks off a valid call is the same.
void checks_and_their_switch() {
    const Zonotope batch(Tensor::zeros({2, 2}), Tensor::zeros({2, 1, 2}));
    check(test::raises([&] { batch.poly_zonotope(); }, Error::wrong_input_in_constructor),
          "poly_zonotope: a batch");
    const Zonotope Z(vec({0.0, 1.0}), Tensor({{1.0, 0.5}, {0.0, 2.0}}));
    const Tensor on = Z.poly_zonotope().generators();
    ChecksScope off(false);
    check(close(Z.poly_zonotope().generators(), on, 0),
          "poly_zonotope: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { identity_exponents(b); });
    checks_and_their_switch();
    return test::finish("zonotope poly_zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
