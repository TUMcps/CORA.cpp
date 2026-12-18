// exponential - a zonotope propagated over a time step in Krylov subspaces of a fixed order
//
// The center c and every generator g of Z are mapped by e^{A dt}: each vector v in its subspace of
// order k (the Arnoldi basis V and Hessenberg matrix H of A and v) to |v| V e^{H dt} e_1. The
// error of each is bounded by the bound of Jawecki et al. [1] at t = time_step; the box of the
// sum of the errors of the center and of the generators (a generator factor is at most 1 in
// magnitude) is added as generators to the set. A vector of norm zero stays zero. The order is at
// most n. Raises Error::dimension_mismatch if Z does not fit the system, Error::wrong_value if
// time_step is not positive and finite or order < 1.
//
// Syntax:
//           KrylovExponential E = krylov_subspace::exponential(sys, Z, time_step, order);
//
// Inputs:
//           sys - the system, whose A is only multiplied
//           Z - the zonotope (n)
//           time_step - the step dt
//           order - the order k of every subspace
//
// Outputs:
//           E - the set (with the error box added) and the box of the error alone
//
// See also: saad, wang, alg::Krylov
//
// References:
//    [1] T. Jawecki, W. Auzinger, O. Koch. "Computable upper error bounds for Krylov
//        approximations to matrix exponentials and associated phi-functions", BIT Numerical
//        Mathematics, 2020.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_exponential_Krylov.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/krylov_subspace.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/krylov_subspace/private/priv_search.h"
#include "dynamics/linear_sys/private/priv_krylov.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics::krylov_subspace {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The map -----------------------------------------------------------------------------------------

/// A vector mapped by e^{A dt} in its subspace, and the error bound of the map.
struct Mapped {
    std::vector<double> value;
    double error = 0;
};

/// Raises if the arguments are not valid.
void aux_check_inputs(double time_step, int64_t order) {
    if (!(time_step > 0 && std::isfinite(time_step))) {
        CORA_FAIL(Error::wrong_value, "time_step must be positive and finite");
    }
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value, "the order must be at least 1");
    }
}

/// |v| V e^{H dt} e_1 for the subspace of order k of v, and the bound of its error.
CORA_FROM_NUMBERS Mapped aux_map(const HostMatVec &A, const std::vector<double> &v, int64_t order,
                                 double dt) {
    // 1. the subspace
    ArnoldiFloat state = priv_arnoldi_start(v);
    const int64_t k = std::min<int64_t>(order, A.n);
    priv_arnoldi_extend(state, A, k, machine_eps());
    const auto [V, H] = priv_krylov_basis(state, A.n, k);
    // 2. e^{H dt}, its first column
    const std::vector<double> E = priv_krylov_expm(Tensor::from_data(H, Shape{k, k}) * dt).data();
    // 3. |v| V e^{H dt} e_1
    Mapped out{std::vector<double>(size_t(A.n), 0.0), 0.0};
    for (int64_t r = 0; r < A.n; ++r) {
        for (int64_t j = 0; j < k; ++j) {
            out.value[size_t(r)] += state.nu * V[size_t(r * k + j)] * E[size_t(j * k)];
        }
    }
    // 4. the error bound: none for an invariant subspace
    const bool breakdown = state.H[size_t(k - 1)][size_t(k)] <= machine_eps();
    out.error =
        breakdown ? 0.0 : priv_krylov_error_bound(state, A.quad_bound(), k, dt, kKrylovSquarings);
    return out;
}


/// The map of each vector (the center first) and the sum of the error bounds.
struct Propagated {
    std::vector<double> center, generators;
    double error = 0;
};

/// Every vector mapped in its subspace.
Propagated aux_propagate(const HostMatVec &A,
                         const std::vector<std::optional<std::vector<double>>> &vectors, double dt,
                         int64_t order) {
    Propagated out;
    out.center.assign(size_t(A.n), 0.0);
    for (size_t j = 0; j < vectors.size(); ++j) {
        const Mapped m = vectors[j] ? aux_map(A, *vectors[j], order, dt)
                                    : Mapped{std::vector<double>(size_t(A.n), 0.0), 0.0};
        out.error += m.error;
        if (j == 0) {
            out.center = m.value;
        } else {
            out.generators.insert(out.generators.end(), m.value.begin(), m.value.end());
        }
    }
    return out;
}

/// The set with the error box as n more generators, and the box alone.
KrylovExponential aux_assemble(const Propagated &p, const Tensor &like, int64_t n) {
    const auto count = int64_t(p.generators.size()) / std::max<int64_t>(n, 1);
    std::vector<double> box(size_t(n * n), 0.0), all = p.generators;
    for (int64_t r = 0; r < n; ++r) {
        box[size_t(r * n + r)] = p.error;
    }
    all.insert(all.end(), box.begin(), box.end());
    return {Zonotope(Tensor::like(like, p.center, Shape{n}),
                     Tensor::like(like, all, Shape{count + n, n})),
            Zonotope(Tensor::like(like, std::vector<double>(size_t(n), 0.0), Shape{n}),
                     Tensor::like(like, box, Shape{n, n}))};
}

} // namespace


// ===========================================  MAIN  =========================================== //

KrylovExponential exponential(const LinearSys &sys, const Zonotope &Z, double time_step,
                              int64_t order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(time_step, order);
    }

    // 1. the vectors of the set
    const auto vectors = priv_vectors(Z, sys.dim());
    // 2. each vector in its subspace, the errors summed
    const Propagated mapped = aux_propagate(priv_state_matvec(sys), vectors, time_step, order);
    // 3. the set with the error box, and the box
    return aux_assemble(mapped, Z.center(), sys.dim());
}

} // namespace cora::dynamics::krylov_subspace

// ---------------------------------------  END OF CODE  ---------------------------------------- //
