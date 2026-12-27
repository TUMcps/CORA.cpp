// priv_outputs - the outputs of the components of a parallel hybrid automaton on the joint state
//
// The output of a component in a location is y = C x for a linear flow with an output matrix C,
// else its states (CORA.cpp's linear systems have no feedthrough D or output offset, and a
// continuous-time nonlinear system has no output equation). On the joint state it is the matrix
// (p_k, N) with C in the columns of the component; as expressions, one per output.
//
// Syntax:
//           C = priv_outputs(PHA, locations);
//           y = priv_output_exprs(C);
//
// Inputs:
//           PHA - a parallel hybrid automaton with N joint states
//           locations - a location tuple
//           C - the output matrices on the joint state
//
// Outputs:
//           C - per component, its output matrix (p_k, N)
//           y - per component, its outputs as expressions of the joint state
//
// See also: priv.h, LinearReset::resolve, ParallelHybridAutomaton::merge_flows

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA evaluates the output equation of the flow of each component (out_mFile)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/hybrid_automaton/private/priv_binds.h"
#include "dynamics/parallel_hybrid_automaton/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

using cora::tensor::Expr;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Linear outputs ----------------------------------------------------------------------------------

/// The output matrix of component k in its location: C of a linear flow, else its states. A
/// nonlinear flow has no tensor to make the identity like.
CORA_FROM_NUMBERS Tensor aux_output(const ParallelHybridAutomaton &PHA,
                                    const std::vector<int64_t> &locations, std::size_t k) {
    const Location &loc = PHA.components()[k].locations()[std::size_t(locations[k])];
    const auto *linear = std::get_if<LinearSys>(&loc.flow());
    const auto nk = int64_t(PHA.state_binds()[k].size());
    if (!loc.output().empty()) {
        return Tensor::zeros({int64_t(loc.output().size()), nk});
    }
    return linear && linear->C() ? *linear->C() : Tensor::eye(nk);
}

/// The matrix C (p, nk) of a component in the columns sb of the joint state (p, N).
Tensor aux_place(const Tensor &C, const std::vector<int64_t> &sb, int64_t N) {
    const int64_t p = C.shape()[0], nk = C.shape()[1];
    const std::vector<double> c = C.data();
    std::vector<double> joint(std::size_t(p * N), 0.0);
    for (int64_t r = 0; r < p; ++r) {
        for (int64_t j = 0; j < nk; ++j) {
            joint[std::size_t(r * N + sb[std::size_t(j)])] = c[std::size_t(r * nk + j)];
        }
    }
    return Tensor::like(C, joint, {p, N});
}

/// The linear expressions C x, one per row of C.
std::vector<Expr> aux_rows(const Tensor &C) {
    const int64_t p = C.shape()[0], N = C.shape()[1];
    const std::vector<double> c = C.data();
    std::vector<Expr> rows;
    for (int64_t r = 0; r < p; ++r) {
        Expr e(0.0);
        // the nonzero weights of the row
        for (int64_t j = 0; j < N; ++j) {
            const double w = c[std::size_t(r * N + j)];
            e = w == 0.0 ? e : e + Expr(w) * Expr::var(int(j));
        }
        rows.push_back(e);
    }
    return rows;
}


// Outputs of states and inputs --------------------------------------------------------------------

/// The outputs g(x, u) of the locations on the joint state and the global inputs.
class Resolver {
  public:
    Resolver(const ParallelHybridAutomaton &PHA, const std::vector<int64_t> &locations,
             std::vector<std::vector<Expr>> &out)
        : PHA_(PHA), locations_(locations), out_(out), state_(out.size(), 0) {}

    /// Replaces the outputs of component k, after those of the components it reads.
    void resolve(std::size_t k) {
        const Location &loc = PHA_.components()[k].locations()[std::size_t(locations_[k])];
        if (loc.output().empty() || state_[k] == 2) {
            return;
        }
        if (state_[k] == 1) {
            CORA_FAIL(Error::not_supported, "the outputs of component " + std::to_string(k) +
                                                " depend on themselves through its inputs");
        }
        state_[k] = 1;
        // the states of the component, then its inputs where g uses them
        std::vector<Expr> values;
        for (const int64_t s : PHA_.state_binds()[k]) {
            values.push_back(Expr::var(int(s)));
        }
        const auto n = int(values.size());
        int used = 0;
        for (const Expr &g : loc.output()) {
            used = std::max(used, priv_max_var(g) + 1 - n);
        }
        for (int j = 0; j < used; ++j) {
            values.push_back(input(PHA_.input_binds()[k][std::size_t(j)]));
        }
        out_[k] = tensor::substitute(loc.output(), values);
        state_[k] = 2;
    }

  private:
    /// The value of an input: a global input, or the output of a component.
    Expr input(const InputBind &b) {
        if (b.is_global()) {
            return Expr::var(int(PHA_.dim() + b.index));
        }
        resolve(std::size_t(b.component));
        return out_[std::size_t(b.component)][std::size_t(b.index)];
    }

    const ParallelHybridAutomaton &PHA_;
    const std::vector<int64_t> &locations_;
    std::vector<std::vector<Expr>> &out_;
    std::vector<int> state_; // 0: open, 1: in work, 2: done
};

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Tensor> priv_outputs(const ParallelHybridAutomaton &PHA,
                                 const std::vector<int64_t> &locations) {
    // 1. the outputs
    std::vector<Tensor> out;
    out.reserve(PHA.components().size());
    // 2. per component: its output matrix in its columns of the joint state
    for (std::size_t k = 0; k < PHA.components().size(); ++k) {
        out.push_back(aux_place(aux_output(PHA, locations, k), PHA.state_binds()[k], PHA.dim()));
    }
    // 3. the output matrices
    return out;
}

std::vector<std::vector<Expr>> priv_output_exprs(const ParallelHybridAutomaton &PHA,
                                                 const std::vector<int64_t> &locations,
                                                 const std::vector<Tensor> &outputs) {
    // 1. the expressions
    std::vector<std::vector<Expr>> out;
    out.reserve(outputs.size());
    // 2. one linear expression per row of each C
    for (const Tensor &C : outputs) {
        out.push_back(aux_rows(C));
    }
    // 3. the outputs g(x, u) of the locations that have some
    Resolver resolver(PHA, locations, out);
    // 4. each after those that it reads
    for (std::size_t k = 0; k < outputs.size(); ++k) {
        resolver.resolve(k);
    }
    // 5. the outputs of all components
    return out;
}

bool priv_has_output(const ParallelHybridAutomaton &PHA, const std::vector<int64_t> &locations,
                     std::size_t k) {
    // 1. the outputs of the location
    return !PHA.components()[k].locations()[std::size_t(locations[k])].output().empty();
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
