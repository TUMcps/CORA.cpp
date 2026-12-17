// priv_binds - the checks and the bookkeeping of the binds of lifted and synchronized resets
//
// The checks raise Error::not_supported for a lift of a reset that changes the number of states
// (the lift keeps every state where its bind puts it), Error::wrong_value for binds outside the
// spaces, resets of different shapes and binds to missing components or outputs, and
// Error::dimension_mismatch for a reset whose inputs are not the slots of the binds.
//
// Syntax:
//           priv_check_lift(n, q, m, N, M, state_bind, input_bind);
//           priv_check_synchronize(shapes, id_states);
//           offsets = priv_slot_offsets(input_binds);
//           G = priv_global_inputs(input_binds);
//           priv_check_resolve(M, outputs, input_binds);
//
// See also: priv_binds.h

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the checks that CORA repeats in lift, synchronize and resolve

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/hybrid_automaton/private/priv_binds.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Binds -------------------------------------------------------------------------------------------

/// Whether every index is in [0, size).
bool aux_inside(const std::vector<int64_t> &idx, int64_t size) {
    return std::all_of(idx.begin(), idx.end(), [size](int64_t i) { return i >= 0 && i < size; });
}

/// Whether two resets map the same spaces.
bool aux_same_shape(const ResetShape &s, const ResetShape &t) {
    return t.pre == s.pre && t.post == s.post && t.inputs == s.inputs;
}

/// Whether a bind names an existing global input or output of a component.
bool aux_bind_exists(const InputBind &b, const std::vector<int64_t> &outputs) {
    if (b.is_global()) {
        return b.index >= 0;
    }
    return std::size_t(b.component) < outputs.size() && b.index >= 0 &&
           b.index < outputs[std::size_t(b.component)];
}

/// Raises if a bind names a missing output.
void aux_check_binds(const std::vector<InputBind> &binds, const std::vector<int64_t> &outputs) {
    for (const InputBind &b : binds) {
        if (!aux_bind_exists(b, outputs)) {
            CORA_FAIL(Error::wrong_value, "a bind names the missing output " +
                                              std::to_string(b.index) + " of component " +
                                              std::to_string(b.component));
        }
    }
}


// Expressions -------------------------------------------------------------------------------------

/// Whether an operation has two operands (the second of a power is its exponent).
bool aux_binary(tensor::ExprOp op) {
    return op == tensor::ExprOp::add || op == tensor::ExprOp::sub || op == tensor::ExprOp::mul ||
           op == tensor::ExprOp::div;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_check_lift(int64_t n, int64_t q, int64_t m, int64_t N, int64_t M,
                     const std::vector<int64_t> &state_bind,
                     const std::vector<int64_t> &input_bind) {
    // 1. only a reset that keeps the number of states is lifted
    if (!(n == q)) {
        CORA_FAIL(Error::not_supported,
                  "only a reset from n to n states can be lifted, this maps " + std::to_string(n) +
                      " to " + std::to_string(q));
    }
    // 2. one bind per state, inside the large space
    if (!(int64_t(state_bind.size()) == n && aux_inside(state_bind, N))) {
        CORA_FAIL(Error::wrong_value, "state_bind needs " + std::to_string(n) +
                                          " states among the " + std::to_string(N));
    }
    // 3. one bind per input, inside the large space
    if (!(int64_t(input_bind.size()) == m && aux_inside(input_bind, M))) {
        CORA_FAIL(Error::wrong_value, "input_bind needs " + std::to_string(m) +
                                          " inputs among the " + std::to_string(M));
    }
}

void priv_check_synchronize(const std::vector<ResetShape> &shapes,
                            const std::vector<int64_t> &id_states) {
    // 1. at least one reset
    if (shapes.empty()) {
        CORA_FAIL(Error::wrong_value, std::string("synchronize needs at least one reset"));
    }
    // 2. all of one shape
    if (!std::all_of(shapes.begin(), shapes.end(),
                     [&](const ResetShape &t) { return aux_same_shape(shapes.front(), t); })) {
        CORA_FAIL(Error::wrong_value,
                  std::string("all resets must map the same spaces (states and inputs)"));
    }
    // 3. the identity states among the states after the jump
    if (!aux_inside(id_states, shapes.front().post)) {
        CORA_FAIL(Error::wrong_value, "the identity states must be among the " +
                                          std::to_string(shapes.front().post) + " states");
    }
}

std::vector<int64_t> priv_slot_offsets(const std::vector<std::vector<InputBind>> &input_binds) {
    // 1. the first slot
    std::vector<int64_t> offsets{0};
    // 2. the slots of the components one after the other
    for (const auto &binds : input_binds) {
        offsets.push_back(offsets.back() + int64_t(binds.size()));
    }
    // 3. the offsets of the components and their end
    return offsets;
}

int64_t priv_global_inputs(const std::vector<std::vector<InputBind>> &input_binds) {
    // 1. none without global binds
    int64_t G = 0;
    // 2. the largest global index plus one
    for (const auto &binds : input_binds) {
        for (const InputBind &b : binds) {
            G = b.is_global() ? std::max(G, b.index + 1) : G;
        }
    }
    // 3. the number of global inputs
    return G;
}

void priv_check_resolve(int64_t M, const std::vector<int64_t> &outputs,
                        const std::vector<std::vector<InputBind>> &input_binds) {
    // 1. the slots of the binds
    const int64_t slots = priv_slot_offsets(input_binds).back();
    // 2. they are the inputs of the reset
    if (!(slots == M)) {
        CORA_FAIL(Error::dimension_mismatch, "the reset has " + std::to_string(M) +
                                                 " inputs, the binds " + std::to_string(slots));
    }
    // 3. every bound output exists
    for (const auto &binds : input_binds) {
        aux_check_binds(binds, outputs);
    }
}

int priv_max_var(const tensor::Expr &e) {
    // 1. the node
    const tensor::ExprView v = e.view();
    // 2. a constant uses none
    if (v.op == tensor::ExprOp::constant) {
        return -1;
    }
    // 3. a variable itself
    if (v.op == tensor::ExprOp::var) {
        return v.index;
    }
    // 4. an operation the largest of its operands
    const int a = priv_max_var(v.a);
    return aux_binary(v.op) ? std::max(a, priv_max_var(v.b)) : a;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
