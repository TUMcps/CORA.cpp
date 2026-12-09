// test_ellipsoid_enclose - Ellipsoid::enclose: the checks of the outer union, which needs a solver

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The call is checked as CORA does and then refused: the outer union is an SDP, which CORA.cpp
/// does not have.
void enclose_known(const std::string &b) {
    const Ellipsoid E(Tensor({{4.0, 0.0}, {0.0, 1.0}})),
        E2(vec({1.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    check(test::raises([&] { E.enclose(E2); }, Error::not_supported), b + ": two ellipsoids");
    const Tensor M({{2.0, 1.0}, {1.0, 1.0}});
    check(test::raises([&] { E.enclose(M, E2); }, Error::not_supported), b + ": E and M Eplus");
    const Tensor wide({{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}});
    check(test::raises([&] { E.enclose(wide, Ellipsoid(Tensor::eye(3))); }, Error::not_supported),
          b + ": Eplus of another dimension, M (n, m)");
    // through the interface of every set: the class is checked
    const Set S = E;
    check(test::raises([&] { S->enclose(Set(E2)); }, Error::not_supported),
          b + ": ContSet::enclose");
    check(test::raises([&] { S->enclose(Set(Interval(vec({0.0, 0.0}), vec({1.0, 1.0})))); },
                       Error::noops),
          b + ": an ellipsoid and an interval have no enclose");
}

/// The dimensions, the empty ellipsoid, a batch and the shape of M are refused; with the checks
/// off the same call is refused in the same way.
void checks_and_their_switch() {
    const Ellipsoid E(Tensor({{4.0, 0.0}, {0.0, 1.0}}));
    check(test::raises([&] { E.enclose(Ellipsoid(Tensor({{1.0}}))); }, Error::dimension_mismatch),
          "enclose: the dimensions agree");
    check(test::raises([&] { E.enclose(Ellipsoid::empty(2)); }, Error::empty_set),
          "enclose: the empty ellipsoid");
    check(test::raises([&] { E.enclose(Tensor({{1.0, 0.0}}), E); }, Error::wrong_value),
          "enclose: M is (n, m)");
    check(test::raises([&] { E.enclose(Tensor::eye(2), Ellipsoid::empty(2)); }, Error::empty_set),
          "enclose: Eplus is empty");
    check(
        test::raises([&] { Ellipsoid(Tensor::zeros({2, 2, 2})).enclose(E); }, Error::not_supported),
        "enclose: a batch is not supported");
    ChecksScope off(false);
    check(test::raises([&] { E.enclose(E); }, Error::not_supported),
          "enclose: not supported with the checks off as well");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { enclose_known(b); });
    checks_and_their_switch();
    return test::finish("ellipsoid enclose");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
