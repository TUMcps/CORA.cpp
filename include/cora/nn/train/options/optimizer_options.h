// optimizer_options - SGD and Adam, mapped onto torch's optimizers, with their hyperparameters
//
// The optimizer of the training, SGD or Adam, mapped onto torch's. The weight decay lambda is
// torch's coupled L2 weight_decay, also for Adam (not AdamW's decoupled one). print() describes the
// optimizer, validate() refuses an invalid value.
//
// Syntax:
//           OptimizerOptions o = OptimizerOptions::sgd(lr, momentum, lambda);
//           OptimizerOptions o = OptimizerOptions::adam(lr, beta1, beta2, epsilon, lambda,
//           amsgrad);
//
// Options:
//           kind - sgd or adam; default: adam
//           lr - the learning rate; default: 1e-3
//           momentum - the momentum of SGD; default: 0.9
//           beta1, beta2 - the moment decays of Adam; defaults: 0.9, 0.999
//           epsilon - the denominator offset of Adam; default: 1e-8
//           amsgrad - Adam keeps the maximum of its second moments; default: false
//           lambda - the L2 weight decay; default: 0
//
// See also: train_options.h, optimizer.h
//
// References: none (the options of a call, not a method)

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/optim/nnOptimizer.m:nnOptimizer
// CORA: nn/optim/nnSGDOptimizer.m:nnSGDOptimizer
// CORA: nn/optim/nnAdamOptimizer.m:nnAdamOptimizer
// CORA: nn/optim/nnOptimizer.m:print
// CORA: nn/optim/nnSGDOptimizer.m:print
// CORA: nn/optim/nnAdamOptimizer.m:print

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <string>

namespace cora::nn {
/// SGD or Adam, mapped onto torch's SGD and Adam (optimizer.h). The
/// weight decay lambda is torch's coupled L2 weight_decay (also Adam's, not AdamW's decoupled one).
struct OptimizerOptions {
    /// The kind of the optimizer.
    enum class Kind {
        /// Stochastic gradient descent.
        sgd,
        /// Adam.
        adam,
    };
    /// The kind of the optimizer.
    Kind kind = Kind::adam;
    /// The learning rate.
    double lr = 1e-3;
    double momentum = 0.9;             ///< sgd
    double beta1 = 0.9, beta2 = 0.999; ///< adam
    double epsilon = 1e-8; ///< adam NOLINT(tolerance): the hyperparameter of Adam, not a tolerance
    bool amsgrad = false;  ///< adam
    double lambda = 0.0;   ///< weight decay (L2)

    /// The options of SGD.
    static OptimizerOptions sgd(double lr = 1e-3, double momentum = 0.9, double lambda = 0.0);
    /// The options of Adam.
    static OptimizerOptions adam(double lr = 1e-3, double beta1 = 0.9, double beta2 = 0.999,
                                 double epsilon = 1e-8, // NOLINT(tolerance): Adam's hyperparameter
                                 double lambda = 0.0, bool amsgrad = false);
    /// The text that describes the optimizer.
    std::string print() const;

    /// Refuses invalid values of the options.
    void validate() const;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
