// test_algorithms_validate - the constants of an algorithm are refused outside their range
//
// Each struct of algorithms.h checks its own fields in validate(); the cases here are the ones that
// no reach, verify or identify test passes by accident.

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's validateOptions checks all algorithms by one set of rules.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <limits>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The step size and the error bound of the Krylov algorithm are nonnegative and finite.
void reach_avoid_krylov() {
    check(raises([] { alg::ReachAvoidKrylov{.time_step = -1.0}.validate(); }, Error::wrong_value),
          "ReachAvoidKrylov: a negative time_step");
    check(
        raises([] { alg::ReachAvoidKrylov{.krylov_error = -1.0}.validate(); }, Error::wrong_value),
        "ReachAvoidKrylov: a negative krylov_error");
    check(raises(
              [] {
                  alg::ReachAvoidKrylov{.krylov_error = std::numeric_limits<double>::infinity()}
                      .validate();
              },
              Error::wrong_value),
          "ReachAvoidKrylov: an infinite krylov_error");
}

/// The tensor order of a linearization is 2 or 3.
void tensor_order() {
    check(raises([] { alg::Linearization{.tensor_order = 4}.validate(); }, Error::wrong_value),
          "Linearization: tensor_order 4");
}

/// The adaptive algorithms need three gains and a fuel of at least one.
void adaptive_algorithms() {
    check(raises([] { alg::LinearizationAdaptive{.zeta_phi = {0.5, 0.5}}.validate(); },
                 Error::wrong_value),
          "LinearizationAdaptive: two gains");
    check(raises([] { alg::LinearizationAdaptive{.fuel = 0}.validate(); }, Error::wrong_value),
          "LinearizationAdaptive: no fuel");
    check(raises([] { alg::PolynomializationAdaptive{.zeta_phi = {0.5}}.validate(); },
                 Error::wrong_value),
          "PolynomializationAdaptive: one gain");
    check(raises([] { alg::PolynomializationAdaptive{.fuel = 0}.validate(); }, Error::wrong_value),
          "PolynomializationAdaptive: no fuel");
}

/// A hybrid automaton needs a step size, one or one per location.
void hybrid_standard() {
    check(raises([] { alg::HybridStandard{.time_step = {}}.validate(); }, Error::wrong_value),
          "HybridStandard: no time_step");
}

/// The weights, the forgetting factors and the clusters of the white-box conformance.
void conform_white() {
    check(raises([] { alg::ConformWhite{.weights = {1.0, -1.0}}.validate(); }, Error::wrong_value),
          "ConformWhite: a negative weight");
    check(raises([] { alg::ConformWhite{.forgetting = 0.0}.validate(); }, Error::wrong_value),
          "ConformWhite: forgetting 0");
    check(raises([] { alg::ConformWhite{.num_clusters = 0}.validate(); }, Error::wrong_value),
          "ConformWhite: no clusters");
}

/// The threshold and the jump factor of the identification of a hybrid automaton.
void hybrid_identify() {
    check(raises([] { alg::HybridIdentify{.threshold = 2.0}.validate(); }, Error::wrong_value),
          "HybridIdentify: threshold 2");
    check(raises([] { alg::HybridIdentify{.jump_factor = 1.0}.validate(); }, Error::wrong_value),
          "HybridIdentify: jump_factor 1");
}

/// With the checks off a wrong value is not refused: the caller owns the numbers.
void checks_are_switchable() {
    const ChecksScope off(false);
    check(!test::throws([] { alg::Linearization{.tensor_order = 4}.validate(); }),
          "Linearization: tensor_order 4 passes with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    reach_avoid_krylov();
    tensor_order();
    adaptive_algorithms();
    hybrid_standard();
    conform_white();
    hybrid_identify();
    checks_are_switchable();
    return test::finish("algorithms validate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
