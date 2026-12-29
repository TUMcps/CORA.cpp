// priv_steps - the mappings and the steps of a linear parametric system
//
// The steps of varying parameters and of more than one generator, and those of a location of a
// hybrid automaton; one constant parameter takes priv_one_param. The steps of
// constant parameters are proven to enclose every run; those of varying parameters are not.
//
// The first step maps R by M1 = eZ + mid(eI) and M2 = eI - mid(eI), encloses R and its image
// shifted by Rtrans, adds F R, inputCorr and -Rtrans and the input solution, and reduces. A later
// step maps the set over the previous step by M1 and M2 and adds the input solution; the set at
// the end of a step is mapped the same way, if it is computed.
//
// Syntax:
//           LinParamMappings m = priv_mappings(sys, U, u_trans, alg);
//           LinParamStep R = priv_first_step(R0, curvature, m, alg);
//           LinParamStep R = priv_next_step(R, alg);
//
// Inputs:
//           sys - the system
//           U - the centered input set
//           u_trans - the constant input
//           R0 - the initial set
//           curvature - F R0, the curvature term
//           m - the mappings of the step size
//           alg - the algorithm
//
// Outputs:
//           m - the mappings of the step size
//           R - the step
//
// See also: init_reach, post, priv_mapping_matrix, priv_input_solution

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/linParamSys/mapping_steps

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/algorithms/lin_param_standard.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/lin_param_sys/private/priv.h"
#include "sets/cont_set/private/priv_check_finite.h"

#include <optional>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The homogeneous map M1 X + M2 X of one step.
Zonotope aux_map(const LinParamMappings &m, const Zonotope &X) {
    return m.mapping * X + m.mapping_rest * X;
}

/// Raises Error::reach_set_explosion if a set of the step is not finite: it encloses nothing.
void aux_check_finite(const LinParamStep &step) {
    priv_check_finite(step.time_interval);
    if (step.time_point) {
        priv_check_finite(*step.time_point);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinParamMappings priv_mappings(const LinParamSys &sys, const Zonotope &U, const Tensor &u_trans,
                               const alg::LinParamStandard &alg) {
    // 1. the step size
    const double r = alg.time_step;
    // 2. the series of e^{A r}
    const LinParamSeries series =
        priv_mapping_matrix(sys, r, alg.taylor_terms, alg.intermediate_terms);
    // 3. its correction matrix
    const Interval F = priv_tie(series, alg.taylor_terms);
    // 4. the input of the step size
    LinParamInput in =
        priv_input_solution(sys, series, U, u_trans, r, alg.taylor_terms, alg.zonotope_order);
    // 5. M1 holds the center of the interval part, M2 the rest around it
    const Tensor mid = series.rest.center();
    // 6. the mappings
    return {series.zono + mid,   series.rest + mid * (-1.0), F,
            std::move(in.input), std::move(in.translation),  std::move(in.correction)};
}

LinParamStep priv_first_step(const Zonotope &R_init, const Zonotope &curvature,
                             LinParamMappings mappings, const alg::LinParamStandard &alg) {
    // 1. the mappings
    const LinParamMappings &m = mappings;
    // 2. the homogeneous solution at the end of the step
    const Zonotope hom_tp = aux_map(m, R_init);
    // 3. the homogeneous solution over the step
    const Zonotope hom = R_init.enclose(hom_tp + m.translation) + curvature + m.input_correction +
                         (-1.0) * m.translation;
    // 4. the set over the step, with the input
    Zonotope ti = (hom + m.input).reduce(alg.zonotope_order);
    // 5. the set at the end of the step: none
    std::optional<Zonotope> tp;
    // 6. unless it is computed
    if (alg.comp_time_point) {
        tp = (hom_tp + m.input).reduce(alg.zonotope_order);
    }
    // 7. the step, whose sets must be finite
    LinParamStep step{std::move(ti), std::move(tp), std::move(mappings)};
    aux_check_finite(step);
    return step;
}

LinParamStep priv_next_step(const LinParamStep &R, const alg::LinParamStandard &alg) {
    // 1. the mappings
    const LinParamMappings &m = R.mappings;
    // 2. the set over the step is mapped one step and gets the input of the step
    LinParamStep out{(aux_map(m, R.time_interval) + m.input).reduce(alg.zonotope_order),
                     std::nullopt, m};
    // 3. so does the set at the end of the step, if it is computed
    if (alg.comp_time_point && R.time_point) {
        out.time_point = (aux_map(m, *R.time_point) + m.input).reduce(alg.zonotope_order);
    }
    // 4. the step, whose sets must be finite
    aux_check_finite(out);
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
