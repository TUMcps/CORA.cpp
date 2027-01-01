// linear_sys_dt_observe - the observers of LinearSysDT.observe, by name
//
// One line per observer, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library. The overload of LinearSysDT.observe
// that takes the name of an observer and its options makes it through the registry, so a name
// registered later (one's own) works as well.
//
// Syntax:
//           register_linear_sys_dt_observe();
//           R = sys.observe(problem, "name", {{"option", value}});
//
// See also: cora/dynamics/dynamics/algorithms/register_algorithm.h, linear_observe.h

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its observers by the fixed strings of options.alg.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/register_algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/algorithms/czn_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/czn_b.h"
#include "cora/dynamics/linear_sys_dt/algorithms/eso_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/eso_b.h"
#include "cora/dynamics/linear_sys_dt/algorithms/eso_c.h"
#include "cora/dynamics/linear_sys_dt/algorithms/eso_d.h"
#include "cora/dynamics/linear_sys_dt/algorithms/f_rad_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/f_rad_b.h"
#include "cora/dynamics/linear_sys_dt/algorithms/f_rad_c.h"
#include "cora/dynamics/linear_sys_dt/algorithms/hinf_g.h"
#include "cora/dynamics/linear_sys_dt/algorithms/nom_g.h"
#include "cora/dynamics/linear_sys_dt/algorithms/observe_problem.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_b.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_c.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_d.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_e.h"
#include "cora/dynamics/linear_sys_dt/algorithms/rauch_tung_striebel.h"
#include "cora/dynamics/linear_sys_dt/algorithms/ropo.h"
#include "cora/dynamics/linear_sys_dt/algorithms/vol_min_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/vol_min_b.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/options_by_name.h"
#include "cora/sets/set.h"
#include "dynamics/dynamics/algorithms/built_in.h"

#include <string_view>

namespace cora::dynamics::detail {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Registers the strip-based observers, FRad-A first (the default).
void aux_register_strip() {
    register_algorithm<alg::FRadA>(&LinearSysDT::observe, alg::FRadA::name);
    register_algorithm<alg::FRadB>(&LinearSysDT::observe, alg::FRadB::name);
    register_algorithm<alg::FRadC>(&LinearSysDT::observe, alg::FRadC::name);
    register_algorithm<alg::VolMinA>(&LinearSysDT::observe, alg::VolMinA::name);
    register_algorithm<alg::VolMinB>(&LinearSysDT::observe, alg::VolMinB::name);
    register_algorithm<alg::PRadA>(&LinearSysDT::observe, alg::PRadA::name);
    register_algorithm<alg::PRadB>(&LinearSysDT::observe, alg::PRadB::name);
    register_algorithm<alg::PRadC>(&LinearSysDT::observe, alg::PRadC::name);
    register_algorithm<alg::PRadD>(&LinearSysDT::observe, alg::PRadD::name);
    register_algorithm<alg::PRadE>(&LinearSysDT::observe, alg::PRadE::name);
}

/// Registers the observers by intersection-free propagation, by constrained zonotopes and by
/// ellipsoids.
void aux_register_others() {
    register_algorithm<alg::NomG>(&LinearSysDT::observe, alg::NomG::name);
    register_algorithm<alg::HinfG>(&LinearSysDT::observe, alg::HinfG::name);
    register_algorithm<alg::CznA>(&LinearSysDT::observe, alg::CznA::name);
    register_algorithm<alg::CznB>(&LinearSysDT::observe, alg::CznB::name);
    register_algorithm<alg::EsoA>(&LinearSysDT::observe, alg::EsoA::name);
    register_algorithm<alg::EsoB>(&LinearSysDT::observe, alg::EsoB::name);
    register_algorithm<alg::EsoC>(&LinearSysDT::observe, alg::EsoC::name);
    register_algorithm<alg::EsoD>(&LinearSysDT::observe, alg::EsoD::name);
    register_algorithm<alg::Ropo>(&LinearSysDT::observe, alg::Ropo::name);
    register_algorithm<alg::RauchTungStriebel>(&LinearSysDT::observe, alg::RauchTungStriebel::name);
}

} // namespace


// ===========================================  MAIN  =========================================== //

void register_linear_sys_dt_observe() {
    // 1. the strip-based observers; the first, FRad-A, is the default
    aux_register_strip();
    // 2. the other observers
    aux_register_others();
}

} // namespace cora::dynamics::detail

namespace cora::dynamics {

ReachSet<sets::Set> LinearSysDT::observe(const ObserveProblem &problem, std::string_view name,
                                         const Options &options) const {
    // 1. result: the operation with the observer of the name, built in or one's own
    return call_by_name<op::LinearSysDTObserve>(name, options,
                                                [&](const auto &a) { return observe(problem, a); });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
