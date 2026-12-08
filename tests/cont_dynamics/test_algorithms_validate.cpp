// test_algorithms_validate - the constants of an algorithm are refused outside their range
//
// The options of each algorithm check their own values (validate_options): the common ones in
// common_options.h, the own ones in the field, the rules across options in validate_across(). The
// cases here are the ones that no reach, verify or identify test passes by accident.

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's validateOptions checks all algorithms by one set of rules.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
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
    check(raises([] { validate_options(alg::ReachAvoidKrylov{.time_step = -1.0}); },
                 Error::wrong_value),
          "ReachAvoidKrylov: a negative time_step");
    check(raises([] { validate_options(alg::ReachAvoidKrylov{.krylov_error = -1.0}); },
                 Error::wrong_value),
          "ReachAvoidKrylov: a negative krylov_error");
    check(raises(
              [] {
                  validate_options(alg::ReachAvoidKrylov{
                      .krylov_error = std::numeric_limits<double>::infinity()});
              },
              Error::wrong_value),
          "ReachAvoidKrylov: an infinite krylov_error");
}

/// The tensor order of a linearization is 2 or 3.
void tensor_order() {
    check(
        raises([] { validate_options(alg::Linearization{.tensor_order = 4}); }, Error::wrong_value),
        "Linearization: tensor_order 4");
}

/// The adaptive algorithms need three gains and a fuel of at least one.
void adaptive_algorithms() {
    check(raises([] { validate_options(alg::LinearizationAdaptive{.zeta_phi = {0.5, 0.5}}); },
                 Error::wrong_value),
          "LinearizationAdaptive: two gains");
    check(
        raises([] { validate_options(alg::LinearizationAdaptive{.fuel = 0}); }, Error::wrong_value),
        "LinearizationAdaptive: no fuel");
    check(raises([] { validate_options(alg::PolynomializationAdaptive{.zeta_phi = {0.5}}); },
                 Error::wrong_value),
          "PolynomializationAdaptive: one gain");
    check(raises([] { validate_options(alg::PolynomializationAdaptive{.fuel = 0}); },
                 Error::wrong_value),
          "PolynomializationAdaptive: no fuel");
    check(!raises(
              [] {
                  validate_options(alg::PolynomializationAdaptive{
                      .max_poly_zono_ratio = std::numeric_limits<double>::infinity()});
              },
              Error::wrong_value),
          "PolynomializationAdaptive: an infinite max_poly_zono_ratio stays allowed");
}

/// A hybrid automaton needs a step size, one or one per location.
void hybrid_standard() {
    check(
        raises([] { validate_options(alg::HybridStandard{.time_step = {}}); }, Error::wrong_value),
        "HybridStandard: no time_step");
}

/// The guard method of a hybrid automaton is checked through the algorithm that holds it.
void nested_in_an_option() {
    // 1. a wrong option of each guard method is refused through HybridStandard
    const alg::HybridStandard ok{.time_step = {0.1}};
    check(!raises([&] { validate_options(ok); }, Error::wrong_value), "HybridStandard: valid");
    alg::HybridStandard girard = ok;
    girard.guard_intersect = alg::ZonoGirard{.enclose = {}};
    check(raises([&] { validate_options(girard); }, Error::wrong_value),
          "HybridStandard: a ZonoGirard without a basis");
    alg::HybridStandard con_zonotope = ok;
    con_zonotope.guard_intersect = alg::ConZonotopeGuard{.guard_order = 0};
    check(raises([&] { validate_options(con_zonotope); }, Error::wrong_value),
          "HybridStandard: a ConZonotopeGuard of order 0");
    // 2. the basis of identify refuses an unknown kind
    check(raises([] { IdentifyBasis{.kind = "bogus"}.validate(); }, Error::wrong_value),
          "IdentifyBasis: an unknown kind");
    check(!raises([] { IdentifyBasis{.kind = "quad"}.validate(); }, Error::wrong_value),
          "IdentifyBasis: a known kind");
}

/// The weights, the forgetting factors and the clusters of the white-box conformance.
void conform_white() {
    check(raises([] { validate_options(alg::ConformWhite{.weights = {1.0, -1.0}}); },
                 Error::wrong_value),
          "ConformWhite: a negative weight");
    check(
        raises([] { validate_options(alg::ConformWhite{.forgetting = 0.0}); }, Error::wrong_value),
        "ConformWhite: forgetting 0");
    check(
        raises([] { validate_options(alg::ConformWhite{.num_clusters = 0}); }, Error::wrong_value),
        "ConformWhite: no clusters");
}

/// The threshold and the jump factor of the identification of a hybrid automaton.
void hybrid_identify() {
    check(
        raises([] { validate_options(alg::HybridIdentify{.threshold = 2.0}); }, Error::wrong_value),
        "HybridIdentify: threshold 2");
    check(raises([] { validate_options(alg::HybridIdentify{.jump_factor = 1.0}); },
                 Error::wrong_value),
          "HybridIdentify: jump_factor 1");
}

/// With the checks off a wrong value is not refused: the caller owns the numbers.
void checks_are_switchable() {
    const ChecksScope off(false);
    check(!test::throws([] { validate_options(alg::Linearization{.tensor_order = 4}); }),
          "Linearization: tensor_order 4 passes with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    reach_avoid_krylov();
    tensor_order();
    adaptive_algorithms();
    hybrid_standard();
    nested_in_an_option();
    conform_white();
    hybrid_identify();
    checks_are_switchable();
    return test::finish("algorithms validate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
