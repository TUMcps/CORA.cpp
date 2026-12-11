// bind_train - the Python binding of train
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   08-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/options/activation.h"
#include "cora/nn/train/options/gowal_options.h"
#include "cora/nn/train/options/madry_options.h"
#include "cora/nn/train/options/method_options.h"
#include "cora/nn/train/options/objective.h"
#include "cora/nn/train/options/optimizer_options.h"
#include "cora/nn/train/options/point_options.h"
#include "cora/nn/train/options/sabr_options.h"
#include "cora/nn/train/options/set_options.h"
#include "cora/nn/train/options/trades_options.h"
#include "cora/nn/train/options/train_options.h"
#include "global/python/bindings/bindings.h"

#include <cstddef>
#include <ios>
#include <optional>
#include <ostream>
#include <streambuf>
#include <type_traits>
#include <vector>

#ifdef CORACPP_TORCH // NOLINT(backend): the losses exist only with libtorch
#include "cora/nn/neural_network/options/zonotope_batch_options.h"

#include <memory>
#endif

using namespace cora;
using namespace cora::python;
using namespace cora::nn;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// std::ostream into Python's sys.stdout (the table of train's losses while it runs).
class PyStdout : public std::streambuf {
  protected:
    int_type overflow(int_type c) override {
        const py::gil_scoped_acquire acquire;
        if (c != traits_type::eof()) {
            py::module_::import("sys").attr("stdout").attr("write")(std::string(1, char(c)));
        }
        return c;
    }
    std::streamsize xsputn(const char *s, std::streamsize n) override {
        const py::gil_scoped_acquire acquire;
        py::module_::import("sys").attr("stdout").attr("write")(std::string(s, size_t(n)));
        return n;
    }
};

/// The objective of the keyword `loss`: 'mse', 'softmax+log' or a function of (t, c, G).
Objective objective_from(const py::object &loss) {
    if (py::isinstance<py::str>(loss)) {
        return objective_of(loss.cast<std::string>());
    }
    py::function f = py::reinterpret_borrow<py::function>(loss);
    return Objective::function([f](const Tensor &t, const Tensor &c, const Tensor &G) {
        const py::gil_scoped_acquire acquire; // training runs without the GIL (autograd's engine)
        const py::object out = f(values(t), values(c), G.defined() ? values(G) : py::none());
        return tensor_of(out, "the loss function's result");
    });
}

/// The options of the keywords: those of the method of that name, and the trainer's. Every keyword
/// is read by one of them or refused.
struct TrainKeywords {
    MethodOptions method;
    TrainOptions train;
};

TrainKeywords train_keywords(const std::string &method_name_, const py::kwargs &kwargs,
                             bool trainer) {
    TrainKeywords out{method_of(method_name_), {}};
    std::set<std::string> used;
    const auto take = [&](const char *name) -> std::optional<py::object> {
        for (const auto &item : kwargs) {
            if (item.first.cast<std::string>() == name) {
                used.insert(name);
                return py::reinterpret_borrow<py::object>(item.second);
            }
        }
        return std::nullopt;
    };
    const auto number = [&](const char *name, auto &field) {
        if (auto v = take(name)) {
            field = v->cast<std::remove_reference_t<decltype(field)>>();
        }
    };
    // the method's
    std::visit(
        [&](auto &o) {
            using T = std::decay_t<decltype(o)>;
            if (auto v = take("loss")) {
                o.objective = objective_from(*v);
            }
            if constexpr (!std::is_same_v<T, PointOptions>) {
                number("noise", o.perturbation.noise);
                if (auto v = take("input_space_inf")) {
                    o.perturbation.input_inf = tensor_of(*v, "input_space_inf");
                }
                if (auto v = take("input_space_sup")) {
                    o.perturbation.input_sup = tensor_of(*v, "input_space_sup");
                }
            }
            // the set-based options
            if constexpr (std::is_same_v<T, SetOptions>) {
                number("tau", o.tau);
                if (auto v = take("volume_heuristic")) {
                    o.volume_heuristic = volume_heuristic_of(v->cast<std::string>());
                }
                if (auto v = take("init_gens")) {
                    o.init_gens = init_gens_of(v->cast<std::string>());
                }
                number("num_init_gens", o.num_init_gens);
                number("num_approx_err", o.num_approx_err);
                number("poly_method", o.poly_method);
                number("approx_error_order", o.approx_error_order);
                number("interval_center", o.interval_center);
                // the switches of the backward passes
                number("custom_backward", o.custom_backward);
                number("exact_backprop", o.exact_backprop);
            }
            if constexpr (std::is_same_v<T, GowalOptions>) {
                number("kappa", o.kappa);
                number("custom_backward", o.custom_backward);
            }
            // the options of the attack
            if constexpr (std::is_same_v<T, MadryOptions> || std::is_same_v<T, TradesOptions> ||
                          std::is_same_v<T, SabrOptions>) {
                number("pgd_iterations", o.pgd.iterations);
                number("pgd_stepsize", o.pgd.stepsize);
                number("pgd_stepsize_decay", o.pgd.decay);
                number("pgd_stepsize_decay_iter", o.pgd.decay_at);
            }
            // the weight of the clean loss
            if constexpr (std::is_same_v<T, TradesOptions> || std::is_same_v<T, SabrOptions>) {
                number("lambda_", o.lambda);
                number("lambda", o.lambda);
            }
            if constexpr (std::is_same_v<T, SabrOptions>) {
                number("custom_backward", o.custom_backward);
            }
            if constexpr (!std::is_same_v<T, PointOptions> && !std::is_same_v<T, GowalOptions>) {
                number("seed", o.seed);
            }
        },
        out.method);
    // the trainer's
    if (trainer) {
        TrainOptions &t = out.train;
        if (auto v = take("optim")) {
            if (py::isinstance<py::str>(*v)) {
                const std::string name = v->cast<std::string>();
                t.optim = choice_of("optim", name, {"adam", "sgd"}) == 1 ? OptimizerOptions::sgd()
                                                                         : OptimizerOptions::adam();
            } else {
                t.optim = v->cast<OptimizerOptions>();
            }
        }
        // the options of the training loop
        number("max_epoch", t.max_epoch);
        number("mini_batch_size", t.mini_batch_size);
        number("shuffle", t.shuffle);
        number("lr_decay", t.lr_decay);
        number("lr_decay_epoch", t.lr_decay_epoch);
        number("grad_threshold", t.grad_threshold);
        number("warm_up", t.warm_up);
        number("ramp_up", t.ramp_up);
        number("val_freq", t.val_freq);
        number("print_freq", t.print_freq);
        number("early_stop", t.early_stop);
        number("seed", t.seed);
        number("device", t.device);
        // one seed for the batches and the random starts
        std::visit(
            [&](auto &o) {
                using T = std::decay_t<decltype(o)>;
                if constexpr (!std::is_same_v<T, PointOptions> &&
                              !std::is_same_v<T, GowalOptions>) {
                    o.seed = t.seed;
                }
            },
            out.method);
    }
    for (const auto &item : kwargs) {
        // every other keyword is an error, not ignored
        const std::string name = item.first.cast<std::string>();
        if (!used.count(name)) {
            CORA_FAIL(Error::wrong_field_value,
                      "train: the method '" + method_name_ + "' has no option '" + name + "'");
        }
    }
    return out;
}

py::dict history_dict(const TrainHistory &h) {
    py::dict d;
    // the history as lists of numbers
    d["center"] = h.center;
    d["vol"] = h.vol;
    d["train"] = h.train;
    d["iter_scale"] = h.iter_scale;
    d["val_center"] = h.val_center;
    d["val_vol"] = h.val_vol;
    d["val_total"] = h.val_total;
    d["val_iter"] = h.val_iter;
    d["train_time"] = h.train_time;
    d["stopped_early"] = h.stopped_early;
    return d;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_train(py::module_ &m) {
    py::class_<OptimizerOptions>(m, "OptimizerOptions", docs::OptimizerOptions)
        .def_static("adam", &OptimizerOptions::adam, py::arg("lr") = 1e-3, py::arg("beta1") = 0.9,
                    py::arg("beta2") = 0.999,
                    py::arg("epsilon") = 1e-8, // NOLINT(tolerance): Adam's hyperparameter
                    py::arg("lambda_") = 0.0, py::arg("amsgrad") = false,
                    docs::OptimizerOptions_adam)
        .def_static("sgd", &OptimizerOptions::sgd, py::arg("lr") = 1e-3, py::arg("momentum") = 0.9,
                    py::arg("lambda_") = 0.0, docs::OptimizerOptions_sgd)
        .def_readwrite("lr", &OptimizerOptions::lr, docs::OptimizerOptions_lr)
        .def("__repr__", &OptimizerOptions::print);
    // the network's method, next to evaluate
    py::object cls = m.attr("NeuralNetwork");
    // the weights of a dense network, to read what training made of them
    const py::object property = py::module_::import("builtins").attr("property");
    cls.attr("layers") = property(py::cpp_function(
        [](const NeuralNetwork &nn) {
            py::list out;
            for (const NeuralNetwork::Layer &layer : nn.layers()) {
                out.append(py::make_tuple(values(layer.W), values(layer.b)));
            }
            return out;
        },
        py::is_method(cls)));
    // the activations of the layers, as names
    cls.attr("activations") = property(py::cpp_function(
        [](const NeuralNetwork &nn) {
            static const char *names[] = {
                "identity", "relu",       "sigmoid",  "tanh",  "square",        "sign",
                "exp",      "reciprocal", "product",  "floor", "cube",          "inverse",
                "sin",      "cos",        "softplus", "root",  "inv_sqrt_root", "group_sort"};
            std::vector<std::string> out;
            for (const Activation a : nn.activations()) {
                out.emplace_back(names[int(a)]);
            }
            return out;
        },
        py::is_method(cls)));
    cls.attr("train") = py::cpp_function(
        [](const NeuralNetwork &nn, const py::object &x, const py::object &t,
           const py::object &val_x, const py::object &val_t, const std::string &method,
           bool verbose, const py::kwargs &kwargs) {
            const TrainKeywords k = train_keywords(method, kwargs, true);
            PyStdout buffer;
            std::ostream stream(&buffer);
            // the arrays; autograd's engine then runs without the GIL (callbacks take it back)
            const Tensor tx = point_of(x, "x"), tt = point_of(t, "t");
            const Tensor tvx = val_x.is_none() ? Tensor() : point_of(val_x, "val_x");
            const Tensor tvt = val_t.is_none() ? Tensor() : point_of(val_t, "val_t");
            std::optional<TrainResult> result;
            {
                const py::gil_scoped_release release;
                result =
                    train(nn, tx, tt, tvx, tvt, k.method, k.train, verbose ? &stream : nullptr);
            }
            // the trained network and the losses, back in Python
            const TrainResult &r = *result;
            return py::make_tuple(r.network, history_dict(r.loss));
        },
        py::name("train"), py::is_method(cls), py::arg("x"), py::arg("t"),
        py::arg("val_x") = py::none(), py::arg("val_t") = py::none(), py::arg("method") = "point",
        py::arg("verbose") = false,
        "Trains the network (CORA's train, on torch's autograd; the network is not changed): x (N, "
        "in), "
        "t (N, out) rows on the torch backend; returns (trained network, losses). method: 'point', "
        "'set', 'madry', 'gowal', 'trades' or 'sabr'; the keywords are the options of that method "
        "(loss='mse'|'softmax+log'|a function of (t, c, G), noise, input_space_inf/sup, tau, "
        "volume_heuristic, init_gens, num_init_gens, num_approx_err, poly_method, "
        "approx_error_order, "
        "interval_center, custom_backward, exact_backprop, pgd_iterations, pgd_stepsize, "
        "pgd_stepsize_decay, pgd_stepsize_decay_iter, kappa, lambda_) and of the trainer (optim, "
        "max_epoch, mini_batch_size, shuffle, lr_decay, lr_decay_epoch, grad_threshold, warm_up, "
        "ramp_up, val_freq, print_freq, early_stop, seed, device)");
#ifdef CORACPP_TORCH // NOLINT(backend): the losses exist only with libtorch
    // the losses, for the user's own loop
    py::class_<Loss, std::shared_ptr<Loss>>(m, "Loss", docs::Loss)
        .def(
            "__call__",
            [](Loss &loss, const NeuralNetwork &net, const py::object &x, const py::object &t) {
                const LossValue v = loss(net, point_of(x, "x"), point_of(t, "t"));
                return py::make_tuple(values(v.total), values(v.center), values(v.vol));
            },
            py::arg("network"), py::arg("x"), py::arg("t"),
            "The scalars (total, center, vol) of the batch, differentiable in the network's "
            "weights")
        .def(
            "at_points",
            [](const Loss &loss, const NeuralNetwork &net, const py::object &x,
               const py::object &t) {
                // the loss at points, without the sets
                return values(loss.at_points(net, point_of(x, "x"), point_of(t, "t")));
            },
            py::arg("network"), py::arg("x"), py::arg("t"), docs::Loss_at_points)
        .def("set_progress", &Loss::set_progress, py::arg("scale"), docs::Loss_set_progress);
    m.def(
        "make_loss",
        [](const std::string &method, const py::kwargs &kwargs) {
            const TrainKeywords k = train_keywords(method, kwargs, false);
            return std::shared_ptr<Loss>(make_loss(k.method));
        },
        py::arg("method") = "point", docs::make_loss);
    // CORA's backward passes as custom autograd functions
    m.def(
        "evaluate_zonotope_batch_custom",
        [](const NeuralNetwork &nn, const py::object &c, const py::object &G, double num_approx_err,
           const std::string &poly_method, const std::string &approx_error_order, bool exact) {
            ZonotopeBatchOptions o;
            o.num_approx_err = num_approx_err;
            o.poly_method = poly_method;
            o.approx_error_order = approx_error_order;
            const ZonotopeBatch Y =
                evaluate_zonotope_batch_custom(nn, point_of(c, "c"), tensor_of(G, "G"), o, exact);
            // the output zonotope: center, generators and the radius of the errors
            return py::make_tuple(values(Y.c), values(Y.G),
                                  Y.dr.defined() ? values(Y.dr) : py::none());
        },
        py::arg("network"), py::arg("c"), py::arg("G"),
        py::arg("num_approx_err") = std::numeric_limits<double>::infinity(),
        py::arg("poly_method") = "bounds", py::arg("approx_error_order") = "sequential",
        py::arg("exact") = true, docs::evaluate_zonotope_batch_custom);
    m.def(
        "evaluate_interval_batch_custom",
        [](const NeuralNetwork &nn, const py::object &l, const py::object &u) {
            // the output interval, as arrays
            const auto [lo, hi] =
                evaluate_interval_batch_custom(nn, point_of(l, "l"), point_of(u, "u"));
            return py::make_tuple(values(lo), values(hi));
        },
        py::arg("network"), py::arg("l"), py::arg("u"), docs::evaluate_interval_batch_custom);
#endif
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
