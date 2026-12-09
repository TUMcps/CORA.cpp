// test_con_zonotope_con_poly_zono - ConZonotope::con_poly_zono: the set as a ConPolyZono

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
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

/// The generators are dependent on the identity exponents, and the rows A x = b stand on the
/// monomials of degree 1.
void rows_on_the_identity_monomials(const std::string &b) {
    const ConZonotope cz(vec({1.0, 0.0}), Tensor({{1.0, 0.5}, {0.0, 1.0}, {2.0, 0.0}}),
                         Tensor({{1.0, -1.0, 0.0}}), vec({0.5}));
    const ConPolyZono S = cz.con_poly_zono();
    check(close(S.c(), {1, 0}, 0) && close(S.generators(), {1, 0.5, 0, 1, 2, 0}, 0),
          b + ": the center and the generators");
    check(S.exponents() == Exponents({{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}) && S.ids().size() == 3 &&
              S.ids()[1] == S.ids()[0] + 1 && S.ids()[2] == S.ids()[0] + 2,
          b + ": the identity exponents on new factors");
    check(close(S.A(), {1, -1, 0}, 0) && close(S.b(), {0.5}, 0) &&
              S.constraint_exponents() == Exponents({{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}),
          b + ": the row A x = b on the monomials of degree 1");
    check(S.independent_generators().shape() == std::vector<int64_t>({0, 2}),
          b + ": no independent generators");
    check(ConPolyZono(cz).isequal(S), b + ": the constructor gives the same set");
}

/// A batch is refused; with the checks off a valid call is the same.
void checks_and_their_switch() {
    const ConZonotope cz(vec({0.0, 1.0}), Tensor({{1.0, 0.5}, {0.0, 2.0}}));
    check(test::raises(
              [] { ConZonotope(Tensor::zeros({2, 2}), Tensor::zeros({2, 1, 2})).con_poly_zono(); },
              Error::dimension_mismatch),
          "con_poly_zono: a batch");
    const ConPolyZono on = cz.con_poly_zono();
    ChecksScope off(false);
    check(cz.con_poly_zono().isequal(on), "con_poly_zono: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { rows_on_the_identity_monomials(b); });
    checks_and_their_switch();
    return test::finish("con_zonotope con_poly_zono");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
