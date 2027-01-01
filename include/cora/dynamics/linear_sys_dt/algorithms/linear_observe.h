// linear_observe - the set-based observers of LinearSysDT::observe and their problem
//
// A set-based observer encloses the state x(k) of x(k+1) = A x(k) + B u(k) + c + E w(k),
// y(k) = C x(k) + D u(k) + k + F v(k) from the measured outputs y(0), ..., y(K-1), given x(0) in
// X0, w(k) in W and v(k) in V [1]. Each struct is one observer of [1] with its options; they differ
// in the set they propagate and in how a measurement cuts it:
// - strip based (zonotopes): FRadA, FRadB, VolMinA, VolMinB [2-4] and PRadA-PRadD with a gain;
// - without intersection (zonotopes): FRadC (adaptive gain), PRadE and NomG with a gain;
// - interval: HinfG with a gain;
// - constrained zonotopes: CznA (exact intersection) and CznB [5];
// - ellipsoids: EsoA [6] and EsoB [7], and EsoC and EsoD with a gain (boxes of an ellipsoid).
// A gain that is not given is computed by semidefinite programs. The intersection with a strip and
// the error recursion are sound for any gain; EsoC and EsoD check their certificate for theirs.
//
// Syntax:
//           ObserveProblem problem{.initial_set = X0, .disturbance_set = W, .noise_set = V,
//                                  .measurements = y};
//           ReachSet<sets::Set> R = sys.observe(problem, alg::FRadA{});
//           ReachSet<sets::Set> R = sys.observe(problem, alg::NomG{.gain = L});
//
// Options:
//           zonotope_order - the sets are reduced to zonotope_order * n generators (Girard);
//             >= 1; default: 20
//           gain - the gain of PRadA (n, p), one column per output strip, of PRadB-PRadD (n, p) for
//             all strips, and the observer gain L (n, p) of PRadE, NomG, HinfG, EsoC and EsoD;
//             optional, default: computed
//
// See also: linear_sys_dt.h, zonotope.h (intersect_strip), con_zonotope.h, ellipsoid.h
//
// References:
//    [1] M. Althoff, J. J. Rath. "Comparison of set-based techniques for guaranteed state
//        estimation of linear disturbed systems", Automatica 130, 2021, 109662.
//    [2] T. Alamo, J. M. Bravo, E. F. Camacho. "Guaranteed state estimation by zonotopes",
//        Automatica 41(6), 2005, pp. 1035-1043.
//    [3] J. M. Bravo, T. Alamo, E. F. Camacho. "Bounded error identification of systems with
//        time-varying parameters", IEEE TAC 51(7), 2006, pp. 1144-1150.
//    [4] Y. Wang, V. Puig, G. Cembrano. "Set-membership approach and Kalman observer based on
//        zonotopes for discrete-time descriptor systems", Automatica 93, 2018, pp. 435-443.
//    [5] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: A new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.
//    [6] S. Gollamudi, S. Nagaraj, S. Kapoor, Y.-F. Huang. "Set-membership state estimation with
//        optimal bounding ellipsoids", ISITA 1996, pp. 262-265.
//    [7] Y. Liu, Y. Zhao, F. Wu. "Ellipsoidal state-bounding-based set-membership estimation for
//        linear system with unknown-but-bounded disturbances", IET CTA 10(4), 2016, pp. 431-442.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/executeObserver.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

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

#include <variant>

namespace cora::dynamics::alg {

/// The set-based observers of a linear discrete-time system; the first is the default.
using LinearObserve = std::variant<FRadA, FRadB, FRadC, VolMinA, VolMinB, PRadA, PRadB, PRadC,
                                   PRadD, PRadE, NomG, HinfG, CznA, CznB, EsoA, EsoB, EsoC, EsoD,
                                   Ropo, RauchTungStriebel>;

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
