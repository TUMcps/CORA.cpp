// priv_reach_standard - the steps of "standard" with an input, for the locations of hybrid automata
//
// These are the steps of alg::Standard with method = cora, without the rounding errors. The proven
// ones of a location are in priv_sound_flow.cpp.
//
// Every step propagates the time-point set X_k and encloses it again:
//    X_{k+1} = e^{A dt} X_k;   H = linear_combination(X_k, X_{k+1});   C = F X_k;   R_k = H + C
//
// With inputs, the affine solution Hti of the first step is propagated and
// the time-varying input solution PU accumulates as a zonotope, both reduced to zonotope_order:
//    Htp <- e^{A dt} Htp + Pu;  Hti <- e^{A dt} Hti + Pu;  PU <- PU + e^{A dt k} PU_1
//    R_k = Hti + PU + C_input;  timePoint_k = Htp + PU
//
// Syntax:
//           StandardSteps steps(X0, e_adt, F, in, zonotope_order);
//           Zonotope R = steps.next();
//
// Inputs:
//           X0 - initial set
//           e_adt - e^{A dt}
//           F - correction matrix
//           in - the input solution of one step
//           zonotope_order - order that bounds the sets
//
// Outputs:
//           R - the set over the step; steps.time_point() is the set at its end
//
// See also: alg::Standard::Steps, priv_reach_wrappingfree
//
// References:
//    [1] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_standard.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"

using namespace cora::sets;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

StandardSteps::StandardSteps(const Zonotope &X0, const Tensor &e_adt, const Interval &F,
                             const InputSolution &in, int zonotope_order)
    : e_adt_(e_adt), F_(F), in_(in), zonotope_order_(zonotope_order),
      Htp_(X0.linear_map(e_adt.eye_like())), Hti_(Htp_), PUnext_(in.PU), PU_(in.PU),
      time_point_(Htp_) {} // the identity map broadcasts a batch of sets

Zonotope StandardSteps::next() {
    // 1. the affine solutions of the time point and of the interval, advanced by one step
    if (k_++ == 0) {
        // First step: the affine solution of the time point and of the interval, the latter with
        // the curvature of the constant input, which the later steps map with it.
        const Zonotope &X = time_point_;
        Htp_ = X.linear_map(e_adt_) + in_.Pu;
        Hti_ = X.linear_combination(Htp_).plus(X.linear_map(F_)).plus(in_.Cinput);
    } else {
        // later steps map both affine solutions and add the time-varying input of one more step
        Htp_ = (Htp_.linear_map(e_adt_) + in_.Pu).reduce(zonotope_order_);
        Hti_ = (Hti_.linear_map(e_adt_) + in_.Pu).reduce(zonotope_order_);
        PUnext_ = PUnext_.linear_map(e_adt_);
        PU_ = PU_.plus(PUnext_).reduce(zonotope_order_);
    }
    // 2. the set at the end of the step: the time point plus the time-varying input
    time_point_ = Htp_.plus(PU_);
    // 3. the set over the step: the interval solution and the input
    return Hti_.plus(PU_);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
