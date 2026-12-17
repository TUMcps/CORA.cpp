// merge_flows - the flow of the joint state of a parallel hybrid automaton in a location tuple
//
// Linear flows merge into one linear system: A block-diagonal with the A of each component, an
// input bound to output l of component k adds B_j C_k(l, :) to A (the column j of B of the
// component that reads it), one bound to global input g adds B_j to column g of the joint B, and
// the offsets c stack. If a flow is nonlinear, every flow becomes an expression of the joint state
// and the global inputs (a linear one A x + B u + c), with its states and inputs substituted, and
// the merged flow is a nonlinear system.
//
// Raises Error::not_supported for a linear parametric flow; Error::wrong_value for a location tuple
// that names no location of each component.
//
// Syntax:
//           merged = PHA.merge_flows(locations);
//
// Inputs:
//           PHA - a parallel hybrid automaton with N joint states and G global inputs
//           locations - a location tuple
//
// Outputs:
//           merged - merged.flow the LinearSys (with merged.c) or NonlinearSys of the joint state
//
// See also: ParallelHybridAutomaton::location_product, merge_invariants, merge_transition_sets

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Johann Schoepfer, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@parallelHybridAutomaton/mergeFlows.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/parallel_hybrid_automaton/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

using cora::tensor::Expr;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Linear flows ------------------------------------------------------------------------------------

/// The joint matrices of linear flows, on the host.
struct Joint {
    int64_t N, G;
    std::vector<double> A, B, c;
};

/// Adds the flow of component i to the joint matrices: A and c in its block, the columns of B to
/// their global inputs or, through the output they read, to A.
void aux_add_linear(Joint &J, const Location &loc, const std::vector<int64_t> &sb,
                    const std::vector<InputBind> &binds, const std::vector<Tensor> &outputs) {
    const auto &sys = std::get<LinearSys>(loc.flow());
    const auto n = int64_t(sb.size());
    const int64_t m = loc.input_dim();
    const std::vector<double> a = sys.A().data(), c = loc.c().data();
    const std::vector<double> b = m > 0 ? sys.B()->data() : std::vector<double>{};
    for (int64_t r = 0; r < n; ++r) {
        const int64_t R = sb[std::size_t(r)];
        for (int64_t j = 0; j < n; ++j) {
            J.A[std::size_t(R * J.N + sb[std::size_t(j)])] += a[std::size_t(r * n + j)];
        }
        J.c[std::size_t(R)] += c[std::size_t(r)];
        // each input: a global one into B, an output of a component into A
        for (int64_t j = 0; j < m; ++j) {
            const double w = b[std::size_t(r * m + j)];
            const InputBind &bind = binds[std::size_t(j)];
            if (bind.is_global()) {
                J.B[std::size_t(R * J.G + bind.index)] += w;
                continue;
            }
            const std::vector<double> C = outputs[std::size_t(bind.component)].data();
            for (int64_t s = 0; s < J.N; ++s) {
                J.A[std::size_t(R * J.N + s)] += w * C[std::size_t(bind.index * J.N + s)];
            }
        }
    }
}

/// The merged linear flow and its offset: every flow in its block, the outputs it reads in A.
MergedFlow aux_linear(const ParallelHybridAutomaton &PHA, const std::vector<int64_t> &locations,
                      const std::vector<Tensor> &outputs) {
    const int64_t N = PHA.dim(), G = PHA.input_dim();
    Joint J{N, G, std::vector<double>(std::size_t(N * N), 0.0),
            std::vector<double>(std::size_t(N * G), 0.0), std::vector<double>(std::size_t(N), 0.0)};
    // the linear flows into the joint matrices
    for (std::size_t i = 0; i < PHA.components().size(); ++i) {
        aux_add_linear(J, PHA.components()[i].locations()[std::size_t(locations[i])],
                       PHA.state_binds()[i], PHA.input_binds()[i], outputs);
    }
    // the merged system and its offset
    const Tensor &like = outputs.front();
    const Tensor A = Tensor::like(like, J.A, {N, N}), c = Tensor::like(like, J.c, {N});
    if (G == 0) {
        return {LinearSys(A), c};
    }
    return {LinearSys(A, Tensor::like(like, J.B, {N, G})), c};
}


// Nonlinear flows ---------------------------------------------------------------------------------

/// The right-hand side of a location on its own variables (x, then u): a linear flow as
/// A x + B u + c.
std::vector<Expr> aux_local(const Location &loc) {
    if (const auto *nl = std::get_if<NonlinearSys>(&loc.flow())) {
        return nl->expressions();
    }
    const auto &sys = std::get<LinearSys>(loc.flow());
    LinearReset as_map(sys.A(), sys.B(), loc.c());
    return as_map.nonlinear_reset().expressions();
}

/// The merged nonlinear flow: every flow on the joint state and the global inputs.
NonlinearSys aux_nonlinear(const ParallelHybridAutomaton &PHA,
                           const std::vector<int64_t> &locations,
                           const std::vector<Tensor> &outputs) {
    const int64_t N = PHA.dim(), G = PHA.input_dim();
    const std::vector<std::vector<Expr>> y = priv_output_exprs(outputs);
    std::vector<Expr> f(std::size_t(N), Expr(0.0));
    for (std::size_t i = 0; i < PHA.components().size(); ++i) {
        const Location &loc = PHA.components()[i].locations()[std::size_t(locations[i])];
        const std::vector<int64_t> &sb = PHA.state_binds()[i];
        // the states of the component, then its inputs: global inputs or bound outputs
        std::vector<Expr> values;
        values.reserve(sb.size());
        for (const int64_t s : sb) {
            values.push_back(Expr::var(int(s)));
        }
        for (int64_t j = 0; j < loc.input_dim(); ++j) {
            const InputBind &b = PHA.input_binds()[i][std::size_t(j)];
            values.push_back(b.is_global() ? Expr::var(int(N + b.index))
                                           : y[std::size_t(b.component)][std::size_t(b.index)]);
        }
        const std::vector<Expr> fi = tensor::substitute(aux_local(loc), values);
        for (std::size_t r = 0; r < sb.size(); ++r) {
            f[std::size_t(sb[r])] = fi[r];
        }
    }
    // the system of the expressions (on the symbolic states and inputs it is called with)
    const auto field = [f](const std::vector<Expr> &x, const std::vector<Expr> &u) {
        std::vector<Expr> all = x;
        all.insert(all.end(), u.begin(), u.end());
        return tensor::substitute(f, all);
    };
    if (G == 0) {
        return NonlinearSys([field](const std::vector<Expr> &x) { return field(x, {}); }, N);
    }
    return NonlinearSys(field, N, G);
}


// Checks ------------------------------------------------------------------------------------------

/// Whether every flow of the tuple is linear.
bool aux_all_linear(const ParallelHybridAutomaton &PHA, const std::vector<int64_t> &locations) {
    for (std::size_t i = 0; i < PHA.components().size(); ++i) {
        const Location &loc = PHA.components()[i].locations()[std::size_t(locations[i])];
        if (!std::holds_alternative<LinearSys>(loc.flow())) {
            return false;
        }
    }
    return true;
}

/// Raises if a flow of the tuple is neither linear nor nonlinear.
void aux_check_flows(const ParallelHybridAutomaton &PHA, const std::vector<int64_t> &locations) {
    for (std::size_t i = 0; i < PHA.components().size(); ++i) {
        const Location &loc = PHA.components()[i].locations()[std::size_t(locations[i])];
        if (std::holds_alternative<LinParamSys>(loc.flow())) {
            CORA_FAIL(Error::not_supported, "a parallel hybrid automaton merges linear and "
                                            "nonlinear flows only; location " +
                                                std::to_string(locations[i]) + " of component " +
                                                std::to_string(i) + " is a LinParamSys");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

MergedFlow ParallelHybridAutomaton::merge_flows(const std::vector<int64_t> &locations) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_tuple(*this, locations);
        aux_check_flows(*this, locations);
    }

    // 1. the outputs of the components on the joint state
    const std::vector<Tensor> outputs = priv_outputs(*this, locations);
    // 2. a nonlinear flow makes the merged flow nonlinear
    if (!aux_all_linear(*this, locations)) {
        return {aux_nonlinear(*this, locations, outputs), std::nullopt};
    }
    // 3. else the linear flows in the joint matrices
    return aux_linear(*this, locations, outputs);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
