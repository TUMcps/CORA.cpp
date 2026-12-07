// nonlinear_sys_dt - a network as a discrete-time system, as CORA's neuralNetwork/nonlinearSysDT
//
// CORA builds a nonlinearSysDT whose state x stays (x+ = x, step size 1, Jacobians I and 0) and
// whose output is the network's: every linear layer adds an input offset u_k to its bias, so
// y = f(x, u) with u the offsets stacked from the first layer, and f(x, 0) is the network. The
// Jacobians are C = calcSensitivity(net, x) and D = [dy / du_1, ..., dy / du_L], the sensitivity of
// the output to the pre-activation of each layer. This port returns the same data in a
// NetworkSystemDT (CORA.cpp has no nonlinearSysDT class). Differences to CORA, in
// docs/cora-differences.md: only dense layers with the activations identity, ReLU, sigmoid and tanh
// (CORA leaves a softmax out of f and drops the scale of an elementwise affine layer), and D is
// exact for a last layer with an activation (CORA appends an identity).
//
// Syntax:
//           NetworkSystemDT sys = nn.nonlinear_sys_dt();
//           Tensor y = sys.output(x, u);
//
// Inputs:
//           the network; x (in) and u (inputs) for the output
//
// Outputs:
//           the system with output, output_jacobian_x (C) and output_jacobian_u (D)
//
// See also: neural_network.h, sensitivity.cpp
//
// References: none (CORA's conversion, no paper's algorithm)

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: nn/@neuralNetwork/nonlinearSysDT.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/nn/neural_network/neural_network.h"
#include "nn/neural_network/private/priv_layers.h"

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The output of the network with the offsets u added to the biases; derivative[k] is the
/// derivative of layer k's activation at its pre-activation (a column).
Tensor aux_forward(const NeuralNetwork &net, const Tensor &x, const Tensor &u,
                   std::vector<Tensor> &derivative) {
    Tensor h = x.expand_dims(-1);
    int64_t first = 0;
    derivative.clear();
    for (std::size_t k = 0; k < net.layers().size(); ++k) {
        // the layer with its slice of u added to the bias
        const NeuralNetwork::Layer &L = net.layers()[k];
        const int64_t count = L.b.shape()[0];
        const Tensor z =
            L.W.matmul(h) + L.b.expand_dims(-1) + u.slice(0, first, first + count).expand_dims(-1);
        const PrivDerivative d = priv_activation_derivative(net.activations()[k], z);
        h = d.value;
        derivative.push_back(d.derivative);
        first += count;
    }
    return h;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NetworkSystemDT::NetworkSystemDT are wrong.
void aux_check_inputs(const NeuralNetwork &net_) {
    if (!(net_.is_dense() && net_.is_chain())) {
        CORA_FAIL(Error::not_supported,
                  std::string("nonlinear_sys_dt: the layers must be a chain of matrices"));
    }
    // the activations CORA converts
    for (const Activation a : net_.activations()) {
        if (!(a == Activation::identity || a == Activation::relu || a == Activation::sigmoid ||
              a == Activation::tanh)) {
            CORA_FAIL(Error::not_supported,
                      std::string("nonlinear_sys_dt: the activations are identity, ReLU, "
                                  "sigmoid and tanh (CORA's notSupported)"));
        }
    }
}

/// Raises if the inputs of NetworkSystemDT::next_state are wrong.
void aux_check_inputs(const NetworkSystemDT &self, const Tensor &x, const Tensor &u) {
    if (!(x.shape() == std::vector<int64_t>{self.num_states()} &&
          u.shape() == std::vector<int64_t>{self.num_inputs()})) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("next_state: x must be (states) and u (inputs)"));
    }
}

/// Raises if the inputs of NetworkSystemDT::output are wrong.
void aux_check_output(const NetworkSystemDT &self, const Tensor &x, const Tensor &u) {
    if (!(x.shape() == std::vector<int64_t>{self.num_states()} &&
          u.shape() == std::vector<int64_t>{self.num_inputs()})) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("output: x must be (states) and u (inputs)"));
    }
}

/// Raises if the inputs of NetworkSystemDT::output_jacobian_u are wrong.
void aux_check_output_jacobian_u(const NetworkSystemDT &self, const Tensor &x, const Tensor &u) {
    if (!(x.shape() == std::vector<int64_t>{self.num_states()} &&
          u.shape() == std::vector<int64_t>{self.num_inputs()})) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("output_jacobian_u: x must be (states) and u (inputs)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The system --------------------------------------------------------------------------------------

NetworkSystemDT NeuralNetwork::nonlinear_sys_dt() const { return NetworkSystemDT(*this); }

NetworkSystemDT::NetworkSystemDT(NeuralNetwork net) : net_(std::move(net)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(net_);
    }

    // 1. the inputs counted over the layers
    for (const NeuralNetwork::Layer &L : net_.layers()) {
        num_inputs_ += L.b.shape()[0];
    }
}

Tensor NetworkSystemDT::next_state(const Tensor &x, const Tensor &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, x, u);
    }

    // 1. the network adds no dynamics: the state is the input
    return x;
}


// The output and its Jacobians --------------------------------------------------------------------

Tensor NetworkSystemDT::output(const Tensor &x, const Tensor &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_output(*this, x, u);
    }

    // 1. the derivatives of the layers
    std::vector<Tensor> derivative;
    // 2. the output
    return aux_forward(net_, x, u, derivative).squeeze(-1);
}

Tensor NetworkSystemDT::output_jacobian_x(const Tensor &x) const {
    // check inputs
    InputChecks checks;

    // 1. the Jacobian of the network
    return net_.sensitivity(x);
}

Tensor NetworkSystemDT::output_jacobian_u(const Tensor &x, const Tensor &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_output_jacobian_u(*this, x, u);
    }

    // 1. the forward pass gives the derivative of each layer's activation
    std::vector<Tensor> derivative;
    // 2. the forward pass
    aux_forward(net_, x, u, derivative);
    // 3. backward: B = dy / dh_k from the identity, the block of layer k is B diag(a'_k)
    std::vector<Tensor> blocks(derivative.size());
    // 4. the identity at the output
    Tensor B = x.eye_like(num_outputs());
    // 5. the layers in reverse
    for (std::size_t k = derivative.size(); k-- > 0;) {
        blocks[k] = B.multiply(derivative[k].matrix_transpose());
        B = blocks[k].matmul(net_.layers()[k].W);
    }
    // 6. the blocks side by side
    return Tensor::concat(blocks, 1);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
