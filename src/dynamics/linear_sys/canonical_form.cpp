// canonical_form - the system with B = I and F = I, with its input set and its noise set
//
//           x' = A x + u,   y = C x + v
//           u in B U + c + E W,   v in D U + k + F V
//
// The centers of the sets, c and k move into the constant parts u and v, the matrices into the
// sets. A and C are kept; v exists only for a system with D, k or F. Without W or V the disturbance
// or the noise is zero. The algorithms of reach run on the same system with the inputs kept apart
// (B' = [B E c]). The system needs B. Raises Error::wrong_value if the system has no B, or a set is
// given without its matrix; Error::dimension_mismatch if a set or a constant part has another size.
//
// Syntax:
//           CanonicalForm cf = sys.canonical_form(U);
//           CanonicalForm cf = sys.canonical_form(U, u_vec);
//           CanonicalForm cf = sys.canonical_form(U, u_vec, W);
//           CanonicalForm cf = sys.canonical_form(U, u_vec, W, V);
//           CanonicalForm cf = sys.canonical_form(U, u_vec, W, V, v_vec);
//
// Inputs:
//           sys - a linear system with an input matrix B (n, m)
//           U - the input set, a zonotope of dimension m
//           u_vec - the constant input per step (m, K), K >= 1; optional, default: one step of
//             zeros
//           W - the disturbance set, a zonotope of dimension r (needs E); optional, default: zero
//           V - the noise set, a zonotope of dimension s (needs F); optional, default: zero
//           v_vec - the constant noise (s, 1), or per time point (s, K + 1) (needs F); optional,
//             default: zeros
//
// Outputs:
//           cf.sys - the system with B = I (n, n), F = I (p, p) if it has D, k or F, and the same
//             A and C
//           cf.U - the set B (U - c_U) + E (W - c_W), centered at the origin, of dimension n
//           cf.u - the constant input B (c_U + u_vec) + c + E c_W (n, K)
//           cf.V - the set D U + F (V - c_V) of dimension p; none without D, k and F
//           cf.v - the constant noise D u_vec + k + F (c_V + v_vec): (p, 1) for K = 1, else
//             (p, K + 1) with u_vec zero at the last time point; none without D, k and F
//
// See also: is_canonical_form, one_step, reach

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/canonicalForm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_canonical_problem.h"
#include "global/format.h"

#include <cstdint>
#include <optional>
#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The parts ---------------------------------------------------------------------------------------

/// The set around the origin.
Zonotope aux_centered(const Zonotope &Z) { return {Z.center().zeros_like(), Z.generators()}; }

/// The center as a column.
Tensor aux_center(const Zonotope &Z) { return Z.center().expand_dims(-1); }

/// The input set B (U - c_U) + E (W - c_W) of the state.
Zonotope aux_input_set(const LinearSys &sys, const Zonotope &U, const std::optional<Zonotope> &W) {
    const Zonotope BU = aux_centered(U).linear_map(*sys.B());
    return W ? BU.plus(aux_centered(*W).linear_map(*sys.E())) : BU;
}

/// The constant input B u_vec + B c_U + c + E c_W of the state, a column per step.
Tensor aux_constant_input(const LinearSys &sys, const Zonotope &U, const Tensor &u_vec,
                          const std::optional<Zonotope> &W) {
    Tensor u = sys.B()->matmul(u_vec) + sys.B()->matmul(aux_center(U));
    if (sys.c()) {
        u = u + sys.c()->expand_dims(-1);
    }
    return W ? u + sys.E()->matmul(aux_center(*W)) : u;
}

/// The noise set D U + F (V - c_V) of the output.
Zonotope aux_noise_set(const LinearSys &sys, const Zonotope &U, const std::optional<Zonotope> &V) {
    const int64_t p = sys.output_dim();
    const Zonotope origin(sys.A().zeros_like(Shape{p}), sys.A().zeros_like(Shape{0, p}));
    const Zonotope DU = sys.D() ? U.linear_map(*sys.D()) : origin;
    return V ? DU.plus(aux_centered(*V).linear_map(*sys.F())) : DU;
}

/// The constant noise D u_vec + k + F (c_V + v_vec) of the output, a column per time point: one
/// for one step, else one more than steps, the input zero at the last.
Tensor aux_constant_noise(const LinearSys &sys, const Tensor &u_vec,
                          const std::optional<Zonotope> &V, const std::optional<Tensor> &v_vec) {
    const int64_t K = u_vec.shape()[1], points = K == 1 ? 1 : K + 1;
    Tensor v = sys.A().zeros_like(Shape{sys.output_dim(), points});
    if (sys.D()) {
        v = sys.D()->matmul(K == 1 ? u_vec
                                   : Tensor::concat({u_vec, u_vec.slice(1, 0, 1).zeros_like()}, 1));
    }
    if (sys.k()) {
        v = v + sys.k()->expand_dims(-1);
    }
    if (!V && !v_vec) {
        return v;
    }
    const Tensor center = V ? aux_center(*V) : v_vec->zeros_like();
    return v + sys.F()->matmul(v_vec ? center + *v_vec : center);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the constant noise does not fit F and the steps of the input.
void aux_check_noise(const LinearSys &sys, const std::optional<Tensor> &u_vec,
                     const std::optional<Tensor> &v_vec) {
    const int64_t K = u_vec ? u_vec->shape()[1] : 1, s = sys.noise_dim();
    if (v_vec && !(s > 0 && v_vec->ndim() == 2 && v_vec->shape()[0] == s &&
                   (v_vec->shape()[1] == 1 || (K > 1 && v_vec->shape()[1] == K + 1)))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "v_vec must be (s, 1), or (s, steps + 1) for several steps, with the s = " +
                      std::to_string(s) + " columns of F, got " + shape_text(v_vec->shape()));
    }
}

/// Raises if the inputs of LinearSys::canonical_form are wrong.
void aux_check_inputs(const std::optional<Tensor> &B, const Zonotope &U,
                      const std::optional<Tensor> &u_vec) {
    if (!(B.has_value())) {
        CORA_FAIL(Error::wrong_value, std::string("needs B; use LinearSys(A, B)"));
    }
    if (!(U.dim() == B->shape().back())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "U must have the dimension " + std::to_string(B->shape().back()) +
                      " of the columns of B, got " + std::to_string(U.dim()));
    }
    if (!(!u_vec ||
          (u_vec->ndim() == 2 && u_vec->shape()[0] == U.dim() && u_vec->shape()[1] >= 1))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "u_vec must be a matrix (m, steps) with m = " + std::to_string(U.dim()) +
                      " rows, got " + shape_text(u_vec->shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CanonicalForm LinearSys::canonical_form(const Zonotope &U, const std::optional<Tensor> &u_vec,
                                        const std::optional<Zonotope> &W,
                                        const std::optional<Zonotope> &V,
                                        const std::optional<Tensor> &v_vec) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(B_, U, u_vec);
        priv_check_uncertain_sets(*this, W, V);
        aux_check_noise(*this, u_vec, v_vec);
    }

    // 1. the input signal, zero by default
    const Tensor u_input = u_vec ? *u_vec : aux_center(U).zeros_like();
    // 2. the set of the input around the origin, and its constant part
    const Zonotope U_state = aux_input_set(*this, U, W);
    const Tensor u = aux_constant_input(*this, U, u_input, W);
    // 3. a system without a term of the output has no noise
    if (!D_ && !k_ && !F_) {
        return {LinearSys(A(), A().eye_like(), C_), U_state, u};
    }
    // 4. the set of the noise and its constant part
    const Zonotope V_output = aux_noise_set(*this, U, V);
    const Tensor v = aux_constant_noise(*this, u_input, V, v_vec);
    // 5. the canonical system
    return {LinearSys(A(), A().eye_like(), std::nullopt, C_, std::nullopt, std::nullopt,
                      std::nullopt, A().eye_like(output_dim())),
            U_state, u, V_output, v};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
