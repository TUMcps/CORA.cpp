// merge_flows - the flow of the joint state of a parallel hybrid automaton in a location tuple
//
// Linear flows merge into one linear system: A block-diagonal with the A of each component, an
// input bound to output l of component k adds B_j C_k(l, :) to A (the column j of B of the
// component that reads it), one bound to global input g adds B_j to column g of the joint B, and
// the offsets c stack. If a flow is nonlinear, every flow becomes an expression of the joint state
// and the global inputs (a linear one A x + B u + c), with its states and inputs substituted, and
// the merged flow is a nonlinear system. A location with an output g(x, u) of its own takes the
// same way; linear flows whose outputs are affine then give a linear system again.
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
//           merged - the LinearSys (with its offset c) or the NonlinearSys of the joint state
//
// See also: ParallelHybridAutomaton::location_product, merge_invariants, merge_transition_sets

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Johann Schoepfer, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@parallelHybridAutomaton/mergeFlows.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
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

/// The merged linear flow with its offset: every flow in its block, the outputs it reads in A.
LinearSys aux_linear(const ParallelHybridAutomaton &PHA, const std::vector<int64_t> &locations,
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
        return LinearSys(A, std::nullopt, c, std::nullopt);
    }
    return LinearSys(A, Tensor::like(like, J.B, {N, G}), c, std::nullopt);
}


// Nonlinear flows ---------------------------------------------------------------------------------

/// The right-hand side of a location on its own variables (x, then u): a linear flow as
/// A x + B u + c.
std::vector<Expr> aux_local(const Location &loc) {
    if (const auto *nl = std::get_if<NonlinearSys>(&loc.flow())) {
        return nl->expressions();
    }
    if (loc.dim() == 0) {
        return {}; // a component without states only switches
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
    const std::vector<std::vector<Expr>> y = priv_output_exprs(PHA, locations, outputs);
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

/// An affine merged flow as the linear system it is.
LinearSys aux_linearized(const NonlinearSys &f, const Tensor &like) {
    const int64_t N = f.dim(), G = f.input_dim();
    const Tensor x = like.zeros_like({N});
    const std::optional<Tensor> u =
        G > 0 ? std::optional<Tensor>(like.zeros_like({G})) : std::nullopt;
    const Jacobians J = f.jacobian(x, u);
    const Tensor c = NonlinearReset(f.expressions(), N, G).evaluate(x, u);
    return LinearSys(J.x, G > 0 ? std::optional(J.u) : std::nullopt, c, std::nullopt);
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

/// Whether a location of the tuple has an output g(x, u) of its own.
bool aux_any_output(const ParallelHybridAutomaton &PHA, const std::vector<int64_t> &locations) {
    bool any = false;
    for (std::size_t k = 0; k < locations.size(); ++k) {
        any = any || priv_has_output(PHA, locations, k);
    }
    return any;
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

/// The merged flow by expressions; linear flows with affine outputs merge into a linear one.
Flow aux_by_expressions(const ParallelHybridAutomaton &PHA, const std::vector<int64_t> &locations,
                        const std::vector<Tensor> &outputs) {
    const NonlinearSys f = aux_nonlinear(PHA, locations, outputs);
    if (aux_all_linear(PHA, locations) && f.is_affine()) {
        return aux_linearized(f, outputs.front());
    }
    return f;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Flow ParallelHybridAutomaton::merge_flows(const std::vector<int64_t> &locations) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_tuple(*this, locations);
        aux_check_flows(*this, locations);
    }

    // 1. the outputs of the components on the joint state
    const std::vector<Tensor> outputs = priv_outputs(*this, locations);
    // 2. a nonlinear flow or an output g(x, u) needs the flows as expressions
    if (!aux_all_linear(*this, locations) || aux_any_output(*this, locations)) {
        return aux_by_expressions(*this, locations, outputs);
    }
    // 3. else the linear flows in the joint matrices
    return aux_linear(*this, locations, outputs);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
