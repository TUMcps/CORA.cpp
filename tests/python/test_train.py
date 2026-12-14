"""test_train - training a network in Python: the six methods, the losses in a loop, CORA's backward passes.
"""

# Authors:       Claude Sonnet 5.5
# Written:       30-November-2026
# Last update:   09-December-2026
# Reviewed:      ---

# CORA authors: Lukas Koller
# CORA: nn/@neuralNetwork/train.m
# PROPERTY: nn/@neuralNetwork/train.m
# CORA: nn/@neuralNetwork/backpropZonotopeBatch.m
# CORA: nn/@neuralNetwork/backpropIntervalBatch.m
# CORA: nn/optim/nnOptimizer.m:step
# CORA: nn/optim/nnOptimizer.m:nnOptimizer
# CORA: nn/optim/nnOptimizer.m:deleteGrad
# CORA: nn/optim/nnSGDOptimizer.m:nnSGDOptimizer
# CORA: nn/optim/nnAdamOptimizer.m:nnAdamOptimizer
# CORA: nn/optim/nnOptimizer.m:print
# CORA: nn/optim/nnSGDOptimizer.m:print
# CORA: nn/optim/nnAdamOptimizer.m:print

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest


try:
    import torch
except ImportError:  # numpy-only build
    raise unittest.SkipTest("needs torch") from None

import cora
from cora.nn import Linear, NeuralNetwork, ReLU, Sigmoid, Tanh


if not cora.has_torch:  # torch is installed, but this build has no torch backend
    raise unittest.SkipTest("needs a build with torch")


# the devices of the tests: CUDA too where there is one
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
DTYPE = torch.float64


class Methods(unittest.TestCase):
    def test_every_method_lowers_its_loss_on_every_device(self):
        for device in DEVICES:
            # the network and the data on the device, then every method
            net, x, t = problem(device)
            for method, options in METHODS.items():
                with self.subTest(method=method, device=device):
                    adam = cora.nn.OptimizerOptions.adam(0.01)
                    trained, loss = net.train(x, t, method=method, max_epoch=30, mini_batch_size=32,
                                              optim=adam, device=device, **options)
                    # the loss falls, one value per iteration
                    train = loss["train"]
                    self.assertEqual(len(train), 90)
                    self.assertLess(sum(train[-6:]), 0.95 * sum(train[:6]))

    def test_a_seed_fixes_the_run_and_the_network_given_is_not_changed(self):
        net, x, t = problem("cpu")
        w0 = [p.clone() for layer in weights(net) for p in layer]
        a, la = net.train(x, t, method="madry", noise=0.03, pgd_iterations=2, max_epoch=3, loss="softmax+log")
        b, lb = net.train(x, t, method="madry", noise=0.03, pgd_iterations=2, max_epoch=3, loss="softmax+log")
        # another seed gives other weights
        c, _ = net.train(x, t, method="madry", noise=0.03,
            pgd_iterations=2, max_epoch=3, loss="softmax+log", seed=5)
        self.assertEqual(la["train"], lb["train"])
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(flat(a), flat(b), strict=True)))
        self.assertFalse(all(torch.equal(p, q) for p, q in zip(flat(a), flat(c), strict=True)))
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(w0, flat(net), strict=True)))

    def test_validation_and_the_noise_ramp_are_recorded(self):
        net, x, t = problem("cpu")
        _, loss = net.train(x, t, x[:32], t[:32], method="set", noise=0.03, tau=0.1, max_epoch=4,
                            mini_batch_size=32, warm_up=1, ramp_up=3, val_freq=4, loss="softmax+log")
        self.assertEqual(loss["val_iter"][0], 1)
        self.assertEqual(loss["val_iter"][-1], 12)
        self.assertEqual(loss["iter_scale"][:3], [0.0, 0.0, 0.0])
        self.assertEqual(loss["iter_scale"][-1], 1.0)

    def test_a_wrong_option_is_refused(self):
        net, x, t = problem("cpu")
        with self.assertRaises(cora.errors.WrongFieldValue):
            net.train(x, t, method="mardy")
        with self.assertRaisesRegex(cora.errors.WrongValue, "optim.*adam"):
            net.train(x, t, method="point", optim="adma")  # a misspelled name, not Adam
        with self.assertRaises(cora.errors.WrongFieldValue):
            net.train(x, t, method="point", noise=0.1)  # the point method has no noise
        with self.assertRaises(cora.errors.WrongFieldValue):
            net.train(x, t, method="set", noise=-1.0)
        with self.assertRaises(cora.errors.WrongFieldValue):
            net.train(x, t, max_epoch=0)

    def test_the_data_needs_autograd(self):
        net, x, t = problem("cpu")
        with cora.backend("eigen"):
            with self.assertRaises(cora.errors.NotSupported):
                net.train(x.numpy(), t.numpy())


class Losses(unittest.TestCase):
    def test_a_loss_in_the_users_own_loop(self):
        # torch's parameters, optimizer and DataLoader around the loss of a method
        net, x, t = problem("cpu")
        params = [p.clone().requires_grad_() for p in flat(net)]
        optimizer = torch.optim.Adam(params, lr=0.01)
        loss = cora.nn.make_loss("set", loss="softmax+log", noise=0.03, tau=0.1)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(x, t), batch_size=32, shuffle=True
        )
        # fifteen epochs of torch's loop
        first = last = None
        for _ in range(15):
            for xb, tb in loader:
                optimizer.zero_grad()
                total, center, size = loss(net_of(params), xb, tb)
                # the step of torch's optimizer on the loss' gradient
                total.backward()
                optimizer.step()
                first = total.item() if first is None else first
                last = total.item()
        self.assertLess(last, first)


class CustomBackward(unittest.TestCase):
    def test_the_custom_passes_have_autograds_and_finite_differences_gradients(self):
        for device in DEVICES:
            # the passes against autograd and finite differences
            torch.manual_seed(2)
            net, _, _ = problem(device)
            x = torch.rand(5, 2, dtype=DTYPE, device=device)
            G = 0.05 * torch.eye(2, dtype=DTYPE, device=device).expand(5, 2, 2).contiguous()
            wc = torch.randn(5, 2, dtype=DTYPE, device=device)

            def zonotope_loss(params, custom, x=x, G=G, wc=wc):
                n = net_of(params)
                if custom:
                    c, Gy, _ = cora.nn.evaluate_zonotope_batch_custom(n, x, G)
                else:
                    c, Gy, _ = n.evaluate_zonotope_batch(x, G)
                return (c * wc).sum() + Gy.abs().sum()

            # the interval pass, by autograd or the custom function
            def interval_loss(params, custom, x=x, wc=wc):
                n = net_of(params)
                lo, hi = (cora.nn.evaluate_interval_batch_custom(n, x - 0.05, x + 0.05) if custom
                          else (None, None))
                if not custom:
                    lo, hi = interval_by_autograd(n, x - 0.05, x + 0.05)
                return (lo * wc).sum() + (hi * wc.flip(0)).sum()

            for name, loss in (("zonotope", zonotope_loss), ("interval", interval_loss)):
                with self.subTest(pass_=name, device=device):
                    grads = []
                    for custom in (False, True):
                        params = [p.clone().requires_grad_() for p in flat(net)]
                        loss(params, custom).backward()
                        grads.append([p.grad for p in params])
                    for a, b in zip(*grads, strict=True):
                        self.assertTrue(torch.allclose(a, b, atol=1e-8))
                    # finite differences of the loss, entry by entry
                    base = [p.clone() for p in flat(net)]
                    for k, p in enumerate(base):
                        i = (0,) * p.dim()
                        up = [q.clone() for q in base]
                        down = [q.clone() for q in base]
                        up[k][i] += 1e-6
                        down[k][i] -= 1e-6
                        fd = (loss(up, True) - loss(down, True)) / 2e-6
                        self.assertAlmostEqual(fd.item(), grads[1][k][i].item(), places=5)

    def test_the_passes_are_finite_at_an_almost_point_set_in_float32(self):
        # a ReLU crossing 0 on a width of 2e-26 (2e-39: subnormal): both passes are finite
        for device, (c0, r0) in [(d, w) for d in DEVICES for w in ((5e-27, 1e-26), (5e-40, 1e-39))]:
            grads = []
            for custom in (False, True):
                o = dict(dtype=torch.float32, device=device)
                params = [torch.tensor([[1.0], [2.0]], **o), torch.zeros(2, **o),
                          torch.tensor([[1.0, -1.0]], **o), torch.zeros(1, **o)]
                params = [p.requires_grad_() for p in params]
                # the network, then the gradients of both passes at the point set
                n = cora.nn.NeuralNetwork([(params[0], params[1]), cora.nn.ReLU(), (params[2], params[3])])
                c = torch.full((1, 1), c0, **o, requires_grad=True)
                G = torch.full((1, 1, 1), r0, **o, requires_grad=True)
                y, Gy, _ = (cora.nn.evaluate_zonotope_batch_custom(n, c, G, exact=True) if custom
                            else n.evaluate_zonotope_batch(c, G))
                (y.sum() + Gy.sum()).backward()
                grads.append([t.grad for t in [*params, c, G]])
            with self.subTest(device=device, width=2 * r0):
                for a, b in zip(*grads, strict=True):
                    self.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all())
                    if r0 > 1e-38:
                        self.assertTrue(torch.allclose(a, b, atol=1e-6))

    def test_autograd_with_held_lines_is_the_custom_held_pass(self):
        # exact_backprop false: autograd through detached lines gives the custom pass's gradient
        torch.manual_seed(5)
        x = torch.rand(4, 3, dtype=DTYPE) - 0.5
        G = 0.3 * torch.randn(4, 3, 3, dtype=DTYPE)
        wc, wg = torch.randn(4, 2, dtype=DTYPE), torch.randn(4, 6 + 5 + 3, 2, dtype=DTYPE)
        for act in (ReLU, Tanh, Sigmoid):
            layers = [(torch.randn(6, 3, dtype=DTYPE), 0.1 * torch.randn(6, dtype=DTYPE)),
                      (torch.randn(5, 6, dtype=DTYPE), 0.1 * torch.randn(5, dtype=DTYPE)),
                      (torch.randn(2, 5, dtype=DTYPE), 0.1 * torch.randn(2, dtype=DTYPE))]
            for exact in (False, True):
                grads, outs = [], []
                for custom in (False, True):
                    params = [p.clone().requires_grad_() for layer in layers for p in layer]
                    n = net_of(params, act)
                    c, Gy, _ = (cora.nn.evaluate_zonotope_batch_custom(n, x, G, exact=exact) if custom
                                else n.evaluate_zonotope_batch(x, G, hold_lines=not exact))
                    ((c * wc).sum() + (Gy * wg).sum()).backward()
                    grads.append([p.grad for p in params])
                    outs.append((c.detach(), Gy.detach()))
                # the values with the other setting of the lines are the same
                plain = net_of([p for layer in layers for p in layer], act)
                c2, G2, _ = plain.evaluate_zonotope_batch(x, G, hold_lines=exact)
                with self.subTest(activation=act.__name__, exact=exact):
                    scale = max(g.abs().max().item() for g in grads[1])
                    for a, b in zip(*grads, strict=True):
                        self.assertLessEqual((a - b).abs().max().item(), 1e-10 * scale)
                    self.assertTrue(torch.equal(c2, outs[0][0]) and torch.equal(G2, outs[0][1]))
        # the set loss with exact_backprop false: autograd's weights' gradients are the custom pass's
        net, xs, ts = problem("cpu")
        grads = []
        for custom in (False, True):
            params = [p.clone().requires_grad_() for p in flat(net)]
            loss = cora.nn.make_loss("set", loss="softmax+log", noise=0.03, tau=0.3,
                                  exact_backprop=False, custom_backward=custom)
            loss(net_of(params), xs[:8], ts[:8])[0].backward()
            grads.append([p.grad for p in params])
        scale = max(g.abs().max().item() for g in grads[1])
        for a, b in zip(*grads, strict=True):
            self.assertLessEqual((a - b).abs().max().item(), 1e-10 * scale)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

METHODS = {
    "point": dict(loss="softmax+log"),
    "set": dict(loss="softmax+log", noise=0.03, tau=0.1),
    "madry": dict(loss="softmax+log", noise=0.03, pgd_iterations=3),
    "gowal": dict(loss="softmax+log", noise=0.03),
    "trades": dict(loss="softmax+log", noise=0.03, pgd_iterations=3, lambda_=1.0),
    "sabr": dict(loss="softmax+log", noise=0.03, pgd_iterations=3, lambda_=0.5),
}


def problem(device):
    """A seeded network 2-12-12-2 with ReLUs, and 96 points of [0, 1]^2 labeled by a circle."""
    torch.manual_seed(2)
    sizes = [2, 12, 12, 2]
    layers = [(torch.randn(o, i, dtype=DTYPE, device=device) / i**0.5,
               0.1 * torch.randn(o, dtype=DTYPE, device=device))
              for i, o in zip(sizes, sizes[1:], strict=False)]
    net = net_of([p for layer in layers for p in layer])
    torch.manual_seed(3)
    x = torch.rand(96, 2, dtype=DTYPE, device=device)
    label = ((x - 0.5) ** 2).sum(1) < 0.1
    return net, x, torch.nn.functional.one_hot(label.long(), 2).to(DTYPE)


def net_of(params, activation=ReLU):
    """The network of the parameters (W, b in turn): each linear layer but the last followed by the
    activation (a layer class)."""
    out = []
    for k in range(len(params) // 2):
        out += [Linear(params[2 * k], params[2 * k + 1])] + ([activation()] if 2 * k + 2 < len(params)
                                                             else [])
    return NeuralNetwork(out)


def interval_by_autograd(net, lo, hi):
    """The output interval by interval arithmetic of the layers (CORA's evaluate on an interval batch)."""
    params = weights(net)
    for k, (W, b) in enumerate(params):
        mid, rad = (lo + hi) / 2, (hi - lo) / 2
        c, r = mid @ W.T + b, rad @ W.abs().T
        lo, hi = c - r, c + r
        if k < len(params) - 1:
            lo, hi = lo.clamp(min=0), hi.clamp(min=0)
    return lo, hi


def weights(net):
    return [(layer.W, layer.b) for layer in net.layers if isinstance(layer, cora.nn.Layer)]


def flat(net):
    return [p for layer in weights(net) for p in layer]


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
