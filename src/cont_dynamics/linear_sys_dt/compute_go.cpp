// compute_go - the matrices that map the initial state and the inputs of the system to its outputs
//
//           y(k) = C A^k x(0) + sum_{j<k} C A^(k-1-j) B u(j) + D u(k)   (+ offsets)
//
// The outputs of a run are linear in its initial state and inputs with the matrices C_k and D_kj;
// conformance builds the reachable output sets from them. The powers of A are formed once. Given
// nominal initial states and inputs, the nominal run is simulated too; its states and outputs
// include c and k (docs/cora-differences.md). Raises Error::wrong_value if steps < 1;
// Error::dimension_mismatch if x0 is not (M, n), or u is not (M, K_u, m) with K_u >= K.
//
// Syntax:
//           GOModel G = sys.compute_go(steps);
//           GOModel G = sys.compute_go(steps, x0);
//           GOModel G = sys.compute_go(steps, x0, u);
//
// Inputs:
//           sys - a linear discrete-time system
//           steps - the number K of time points, at least 1
//           x0 - the nominal initial states of M runs (M, n); optional, default: none, no nominal
//             run
//           u - the nominal inputs (M, K_u, m), K_u >= K, with x0; optional, default: none
//
// Outputs:
//           G.A - A^(k+1) for each time point (K, n, n)
//           G.B - A^(k-j) B for j <= k, else zero (K, K, n, m)
//           G.C - C A^k (K, p, n)
//           G.D - C A^(k-1-j) B for j < k, D for j = k, zero for j > k (K, K, p, m)
//           G.x - with x0, the nominal states (M, K + 1, n)
//           G.y - with x0, the nominal outputs (M, K, p)
//
// See also: simulate, conform
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5),
//        2026.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Laura Luetzow
// CORA: contDynamics/@linearSysDT/computeGO.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The steps ---------------------------------------------------------------------------------------

/// The powers A^0 .. A^K.
std::vector<Tensor> aux_powers(const Tensor &A, int64_t K) {
    std::vector<Tensor> power{A.eye_like(A.shape()[0])};
    for (int64_t i = 0; i < K; ++i) {
        power.push_back(A.matmul(power.back()));
    }
    return power;
}

/// The model of the states and outputs: A^(k+1) and C A^k at every time point k.
GOModel aux_state_model(const std::vector<Tensor> &power, const Tensor &C, int64_t K) {
    GOModel G;
    std::vector<Tensor> As, Cs;
    for (int64_t k = 0; k < K; ++k) {
        As.push_back(power[std::size_t(k + 1)]);
        Cs.push_back(C.matmul(power[std::size_t(k)]));
    }
    G.A = Tensor::stack(As, 0);
    G.C = Tensor::stack(Cs, 0);
    return G;
}

/// The blocks of the inputs, if the system has any: A^i B and C A^i B for i = 0..K-1, then the
/// blocks by k - j.
void aux_input_blocks(GOModel &G, const Tensor &A, const std::vector<Tensor> &power,
                      const Tensor &C, const std::optional<Tensor> &B_,
                      const std::optional<Tensor> &D_, int64_t K, int64_t m) {
    if (m <= 0) {
        return;
    }
    const int64_t n = A.shape()[0], p = C.shape()[0];
    const Tensor B = B_ ? *B_ : A.zeros_like(Shape{n, m});
    const Tensor D = D_ ? *D_ : A.zeros_like(Shape{p, m});
    std::vector<Tensor> AB, CAB;
    for (int64_t i = 0; i < K; ++i) {
        AB.push_back(power[std::size_t(i)].matmul(B));
        CAB.push_back(C.matmul(AB.back()));
    }
    // the block (k, j): A^(k-j) B below the diagonal, D on it, C A^(k-1-j) B above
    const Tensor zero_n = A.zeros_like(Shape{n, m}), zero_p = A.zeros_like(Shape{p, m});
    std::vector<Tensor> Bs, Ds;
    for (int64_t k = 0; k < K; ++k) {
        for (int64_t j = 0; j < K; ++j) {
            Bs.push_back(j <= k ? AB[std::size_t(k - j)] : zero_n);
            Ds.push_back(j == k ? D : (j < k ? CAB[std::size_t(k - 1 - j)] : zero_p));
        }
    }
    G.B = Tensor::stack(Bs, 0).reshape(Shape{K, K, n, m});
    G.D = Tensor::stack(Ds, 0).reshape(Shape{K, K, p, m});
}

/// The input of the last state, which no output reads, repeats the one before.
std::optional<Tensor> aux_last_input(const std::optional<Tensor> &u, int64_t K) {
    if (!u) {
        return std::nullopt;
    }
    return Tensor::concat({u->slice(1, 0, K), u->slice(1, K - 1, K)}, 1);
}

/// The nominal run: the states at K + 1 time points, the outputs at K.
void aux_set_nominal(GOModel &G, const Trajectory &run, int64_t K) {
    G.x = run.x()->squeeze(1);
    G.y = run.y()->squeeze(1).slice(1, 0, K);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSysDT::compute_go are wrong.
void aux_check_inputs(const LinearSysDT &self, int64_t steps, const std::optional<Tensor> &x0,
                      const std::optional<Tensor> &u) {
    if (!(steps >= 1)) {
        CORA_FAIL(Error::wrong_value, std::string("compute_go: needs at least one time point"));
    }
    if (!(!x0 || (x0->ndim() == 2 && x0->shape()[1] == self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch, std::string("compute_go: x0 must be rows (M, n)"));
    }
    // the input of the nominal run: M runs of at least K steps, with the inputs of the system
    if (x0 && u) {
        if (!(u->ndim() == 3 && u->shape()[0] == x0->shape()[0] && u->shape()[1] >= steps &&
              u->shape()[2] == self.input_dim())) {
            CORA_FAIL(Error::dimension_mismatch,
                      std::string("compute_go: u must be (M, K_u, m) with K_u >= K"));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

GOModel LinearSysDT::compute_go(int64_t steps, const std::optional<Tensor> &x0,
                                const std::optional<Tensor> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, steps, x0, u);
    }
    // 1. the powers A^0 .. A^K, and the model of the states and outputs
    const Tensor C = C_ ? *C_ : A_.eye_like(dim());
    // 2. the powers of A
    const std::vector<Tensor> power = aux_powers(A_, steps);
    // 3. the model of the states
    GOModel G = aux_state_model(power, C, steps);

    // 4. the blocks of the inputs, if the system has any
    aux_input_blocks(G, A_, power, C, B_, D_, steps, input_dim());

    // 5. the nominal run of the initial states, if given
    if (!x0) {
        return G;
    }
    // 6. the nominal run, if an initial state is given
    aux_set_nominal(G, simulate(*x0, double(steps) * time_step_, aux_last_input(u, steps)), steps);
    // 7. the GO model
    return G;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
