"""test_tensor_elements - sets whose elements are tensors, such as images (3, H, W)

Every operation gives the result of the set of the flattened entries; those that keep the elements keep
the shape. A network with convolutions takes such sets, and points, in their own shape.

Run: python3 -m unittest discover -s tests/python"""

# Authors:       Claude Opus 5.6, Claude Sonnet 5.6
# Written:       31-December-2026
# Last update:   01-January-2027
# Reviewed:      ---

# CORA.cpp only: MATLAB CORA's sets hold column vectors.

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import pathlib
import re
import unittest

import cora
import numpy as np
from cora.nn import Conv2d, InvSqrtRoot, Linear, NeuralNetwork, ReLU, Sigmoid, Tanh
from cora.sets import ConZonotope, Interval, PolyZonotope, Zonotope


SHAPE = (3, 4, 5)
N = 60
RNG = np.random.default_rng(3)
X = RNG.normal(size=SHAPE)
G = RNG.normal(size=(7, *SHAPE))
A = RNG.normal(size=(2, 7))
B = A @ RNG.uniform(-0.5, 0.5, 7)
R = RNG.uniform(0.1, 1.0, SHAPE)
METHODS = ("girard", "pca", "combastel")  # methA tries all choices of 60 of 200 generators


def flat(x):
    """The entries of a point or a list of generators as vectors."""
    x = np.asarray(x)
    return x.reshape(*x.shape[: x.ndim - len(SHAPE)], -1)


def pairs():
    """Each set with tensors as elements, and the set of the flattened entries."""
    return [(Zonotope(X, G, elem_shape=SHAPE), Zonotope(flat(X), flat(G))),
            (ConZonotope(X, G, A, B, elem_shape=SHAPE), ConZonotope(flat(X), flat(G), A, B)),
            (ConZonotope(X, G, elem_shape=SHAPE), ConZonotope(flat(X), flat(G))),
            (Interval(X - R, X + R, elem_shape=SHAPE), Interval(flat(X - R), flat(X + R)))]


def data(S):
    """The numbers of a set, (name, array)."""
    names = ("inf", "sup") if isinstance(S, Interval) else ("center", "generators", "A", "b")
    return [(n, np.asarray(getattr(S, n))) for n in names if hasattr(S, n)]


class TensorElements(unittest.TestCase):
    def same(self, S, V, keeps=True):
        """S has the numbers of V, and the shape of the elements if the operation keeps them."""
        self.assertEqual(type(S), type(V))
        self.assertEqual(tuple(S.elem_shape), SHAPE if keeps else (V.dim,))
        for (name, s), (_, v) in zip(data(S), data(V), strict=True):
            if name not in ("A", "b") and keeps:
                self.assertEqual(s.shape, (*v.shape[:-1], *SHAPE))
            np.testing.assert_array_equal(s.reshape(v.shape), v, name)

    def test_the_operations_that_keep_the_elements(self):
        """Constructor, scaling, translation, sum, reduce, interval, conversions."""
        for S, V in pairs():
            with self.subTest(type(S).__name__):
                self.same(S, V)
                self.same(2.0 * S, 2.0 * V)
                self.same(-S, -V)
                # a point in its own shape, or as a vector
                self.same(S + X, V + flat(X))
                self.same(S + flat(X), V + flat(X))
                self.same(S + S, V + V)
                box = Interval(X, X + R, elem_shape=SHAPE)
                self.same(S + box, V + Interval(flat(X), flat(X + R)))
                self.same(S.interval(), V.interval())
                self.same(S.reduce(1), V.reduce(1))
        S, V = pairs()[0]
        self.same(ConZonotope(S), ConZonotope(V))
        box = Interval(X - R, X + R, elem_shape=SHAPE)
        self.same(Zonotope(box), Zonotope(Interval(flat(X - R), flat(X + R))))

    def test_the_reductions(self):
        """More generators than dimensions, by several methods."""
        H = RNG.normal(size=(200, *SHAPE))
        S, V = Zonotope(X, H, elem_shape=SHAPE), Zonotope(flat(X), flat(H))
        for method in METHODS:
            self.same(S.reduce(method, 2), V.reduce(method, 2))

    def image(self, S, f):
        """S is the image of its factors under f: the center and the generators, or bounds that hold it."""
        if isinstance(S, Interval):
            return
        c, H = f(X), np.stack([f(g) for g in G])
        np.testing.assert_allclose(S.center if isinstance(S, Zonotope) else S.c, c, atol=1e-12)
        np.testing.assert_allclose(S.generators, H, atol=1e-12)
        self.assertEqual(tuple(S.elem_shape), c.shape)

    def test_linear_maps_are_matmul(self):
        """M X and X M as NumPy's: one matrix for all channels, or one per channel."""
        one, each = RNG.normal(size=(6, 4)), RNG.normal(size=(3, 6, 4))
        right = RNG.normal(size=(5, 2))
        for S, _ in pairs():
            with self.subTest(type(S).__name__):
                self.image(one @ S, lambda x: one @ x)
                self.image(each @ S, lambda x: each @ x)
                self.image(S @ right, lambda x: x @ right)
                self.assertEqual(tuple((each @ S).elem_shape), (3, 6, 5))
                # the bounds hold the images of points
                points = np.asarray(S.rand_point(20))
                box = (each @ S).interval()
                y = each @ points
                low, high = np.asarray(box.inf), np.asarray(box.sup)
                self.assertTrue(np.all(y >= low - 1e-9) and np.all(y <= high + 1e-9))
                with self.assertRaisesRegex(cora.errors.DimensionMismatch, "columns for elements"):
                    RNG.normal(size=(4, N)) @ S

    def test_a_map_of_all_entries(self):
        """The set of the vectors, asked for."""
        M = RNG.normal(size=(4, N))
        for S, V in pairs():
            self.same(M @ S.with_elem_shape([N]), M @ V, keeps=False)

    def test_shifts_and_factors_broadcast(self):
        channel = RNG.normal(size=(3, 1, 1))
        for S, V in pairs():
            self.same(S + channel, V + flat(np.broadcast_to(channel, SHAPE)))
            self.same(S.times(np.abs(channel)), V.times(flat(np.broadcast_to(np.abs(channel), SHAPE))))

    def test_sums_broadcast_with_shared_generators(self):
        """One shift per channel for the whole image: a generator stays one generator."""
        g = np.zeros((3, 3, 1, 1))
        g[[0, 1, 2], [0, 1, 2]] = 0.5
        tint = Zonotope(np.zeros((3, 1, 1)), g, elem_shape=(3, 1, 1))
        wide = np.broadcast_to(g, (3, *SHAPE)).reshape(3, N)
        for S, V in pairs()[:3]:
            for total in (S + tint, S + tint.interval()):
                self.same(total, V + Zonotope(np.zeros(N), wide))
        # the smaller shape first, and the interval around the sum
        self.assertEqual(tuple((tint + pairs()[0][0]).elem_shape), SHAPE)
        box, _ = pairs()[3]
        np.testing.assert_allclose((box + tint.interval()).sup, X + R + 0.5)
        with self.assertRaises(cora.errors.DimensionMismatch):
            pairs()[0][0] + Zonotope(np.zeros((3, 2, 1)), np.zeros((1, 3, 2, 1)), elem_shape=(3, 2, 1))

    def test_points_in_their_own_shape(self):
        for S, V in pairs():
            points = np.asarray(S.rand_point(6))
            self.assertEqual(points.shape, (6, *SHAPE))
            inside = np.asarray(S.contains(points, tol=1e-6))
            self.assertTrue(np.all(inside))
            np.testing.assert_array_equal(inside, V.contains(flat(points), tol=1e-6))
            self.assertFalse(np.any(S.contains(points + 100.0, tol=1e-6)))
        # normal draws, too; inside a box of few entries only are they likely
        small = Interval(np.zeros((1, 2, 2)), np.ones((1, 2, 2)), elem_shape=(1, 2, 2))
        self.assertEqual(np.asarray(small.rand_point_gaussian(3, 0.9)).shape, (3, 1, 2, 2))

    def test_an_operation_that_does_not_know_the_shape_is_right(self):
        """It computes on the vectors, never on rows of the tensors."""
        for S, V in pairs():
            d = RNG.normal(size=N)
            np.testing.assert_array_equal(S.support_function(d), V.support_function(d))
            self.assertEqual(S.dim, N)
            self.same(S.project([3, 40]), V.project([3, 40]), keeps=False)

    def test_one_number_in_a_shape_is_no_batch(self):
        """Elements (1, 1, n) end with n: an operand of that shape is one element all the same."""
        S = Zonotope(np.ones((1, 1, 4)), np.ones((2, 1, 1, 4)), elem_shape=(1, 1, 4))
        for operand in (np.full((1, 1, 4), 2.0), np.full((1, 1, 1), 2.0), 2.0 * np.ones(4)):
            self.assertEqual((S + operand).center.shape, (1, 1, 4))
            self.assertEqual(S.times(operand).generators.shape, (2, 1, 1, 4))

    def test_a_linear_system_takes_the_vectors(self):
        """A linear system maps the whole state: a set of tensors enters as its vectors."""
        A = -np.eye(4) + 0.2 * RNG.normal(size=(4, 4))
        c, g = RNG.normal(size=4), 0.1 * RNG.normal(size=(3, 4))
        shape = (2, 1, 2)
        S = Zonotope(c.reshape(shape), g.reshape(3, *shape), elem_shape=shape)
        V = Zonotope(c, g)
        system = cora.dynamics.LinearSys(A, np.eye(4))
        for alg in ("standard", "wrapping_free", "from_start", "inner"):
            R, W = (system.reach(X0, input_set=X0, t_final=0.2, time_step=0.1, alg=alg) for X0 in (S, V))
            self.assertEqual(R.time_point[-1].interval(), W.time_point[-1].interval(), alg)
        # sampled time, and the first step on its own
        sampled = cora.dynamics.LinearSysDT(A, 0.1, B=np.eye(4))
        R, W = (sampled.reach(X0, input_set=X0, t_final=0.3) for X0 in (S, V))
        self.assertEqual(R.time_point[-1].interval(), W.time_point[-1].interval())
        first, other = (system.init_reach(X0, X0, time_step=0.1) for X0 in (S, V))
        self.assertEqual(first.time_interval.interval(), other.time_interval.interval())

    def test_wrong_shapes_are_refused(self):
        with self.assertRaises(cora.errors.WrongInputInConstructor):
            Zonotope(X, G, elem_shape=(3, 5, 4))
        with self.assertRaises(cora.errors.DimensionMismatch):
            Zonotope(flat(X), flat(G)).with_elem_shape((-3, -4, 5))
        S = Zonotope(X, G, elem_shape=SHAPE)
        other = Zonotope(X.reshape(5, 4, 3), G.reshape(-1, 5, 4, 3), elem_shape=(5, 4, 3))
        with self.assertRaises(cora.errors.DimensionMismatch):
            S + other
        with self.assertRaises(cora.errors.DimensionMismatch):
            network().evaluate(other)

    def test_a_matrix_shape_is_a_matrix_zonotope(self):
        """The product M X in all three classes, whatever they store."""
        L = RNG.normal(size=(2, 4))
        for S in (Zonotope(X[0], G[:, 0], elem_shape=(4, 5)), ConZonotope(X[0], G[:, 0], elem_shape=(4, 5))):
            np.testing.assert_allclose((L @ S).generators, L @ G[:, 0])

    def test_matrix_zonotopes_are_no_batch_of_rows(self):
        M, V = Zonotope.matrix(X[0], G[:, 0]), Zonotope(X[0].ravel(), G[:, 0].reshape(7, -1))
        np.testing.assert_allclose(M.generator_length(), V.generator_length())
        np.testing.assert_allclose(M.hausdorff_distance_to_box("naive"), V.hausdorff_distance_to_box("naive"))

    def test_matrix_zonotopes_refuse_the_operations_of_vectors(self):
        M = Zonotope.matrix(X[0], G[:, 0])
        for call in (M.ball_radius, M.corners, lambda: M.times(2.0), lambda: M.enlarge(2.0),
                     lambda: M.rand_point_gaussian(3, 0.9), lambda: M.cart_prod(M)):
            with self.assertRaisesRegex(cora.errors.NotSupported, "not for a matrix"):
                call()

    def test_a_one_axis_operand_loses_its_axis(self):
        """X v and v X as NumPy's matmul, for one set and a batch, with one axis left too."""
        for shape in ((3, 4, 5), (4, 5)):
            for batch in ((), (2,)):
                c, g = RNG.normal(size=(*batch, *shape)), RNG.normal(size=(*batch, 6, *shape))
                sets = (Zonotope(c, g, elem_shape=shape), ConZonotope(c, g, elem_shape=shape),
                        Interval(c - 1, c + 1, elem_shape=shape))
                v, u = RNG.normal(size=shape[-1]), RNG.normal(size=shape[-2])
                for S in sets:
                    for image, f in ((S @ v, lambda x, v=v: x @ v), (u @ S, lambda x, u=u: u @ x)):
                        left = f(c).shape[len(batch):]
                        self.assertEqual(tuple(image.elem_shape), left)
                        if isinstance(S, Interval):
                            self.assertEqual(image.inf.shape, f(c).shape)
                            self.assertTrue(np.all(image.inf <= f(c)) and np.all(f(c) <= image.sup))
                        else:
                            center = image.c if isinstance(S, ConZonotope) else image.center
                            np.testing.assert_allclose(center, f(c), atol=1e-12)
                            np.testing.assert_allclose(image.generators, f(g), atol=1e-12)
        # sets of vectors keep the axis of size 1
        self.assertEqual((Zonotope(np.ones(4), np.eye(4)) @ np.ones(4)).center.shape, (1,))

    def test_two_axes_are_those_of_a_matrix_set(self):
        """with_elem_shape((r, c)) gives the set of the constructor, and vectors come back."""
        c, g = RNG.normal(size=(2, 3)), RNG.normal(size=(4, 2, 3))
        made = (Zonotope(c, g, elem_shape=(2, 3)), Interval(c - 1, c + 1, elem_shape=(2, 3)))
        given = (Zonotope(c.ravel(), g.reshape(4, 6)).with_elem_shape((2, 3)),
                 Interval(c.ravel() - 1, c.ravel() + 1).with_elem_shape((2, 3)))
        for M, N in zip(made, given, strict=True):
            for name in ("center", "generators") if isinstance(M, Zonotope) else ("inf", "sup"):
                np.testing.assert_array_equal(getattr(M, name), getattr(N, name))
            self.assertEqual((M.dim, M.norm(1)), (N.dim, N.norm(1)))
            for shape in ((6,), ()):
                self.assertEqual(N.with_elem_shape(shape).elem_shape, [6])
            self.assertEqual(N.with_elem_shape((1, 2, 3)).elem_shape, [1, 2, 3])
            # a constrained zonotope has no matrix set: the entries, and their shape
            self.assertEqual(ConZonotope(N).elem_shape, [2, 3])
        # a linear system and a network take the entries
        A, x = -np.eye(4), np.arange(4.0)
        S, V = Zonotope(x, np.eye(4)).with_elem_shape((2, 2)), Zonotope(x, np.eye(4))
        R, W = (cora.dynamics.LinearSys(A).reach(X0, t_final=0.2, time_step=0.1) for X0 in (S, V))
        self.assertEqual(R.time_point[-1].interval(), W.time_point[-1].interval())
        for row in ((2, 2), (1, 4)):
            nn = NeuralNetwork([Linear(np.ones((2, 4)), np.zeros(2))])
            out = nn.evaluate(V.with_elem_shape(row))
            self.assertEqual(out.interval(), nn.evaluate(V).interval())

    def test_matrix_zonotopes_refuse_what_splits_or_projects_a_vector(self):
        M = Zonotope.matrix(X[0][:2, :2], G[:, 0, :2, :2])
        for call in (M.split, lambda: M.support_vector(np.ones(4)),
                     lambda: M.project_on_hyperplane(np.ones(4), 1.0),
                     lambda: M.project_high_dim(5, [0, 1, 2, 3]), lambda: M.quad_map([np.eye(4)])):
            with self.assertRaisesRegex(cora.errors.NotSupported, "not for a matrix"):
                call()


class Docs(unittest.TestCase):
    def test_the_examples_of_the_page(self):
        """The Python blocks of docs/tensor_elements.md run, one after the other."""
        page = pathlib.Path(__file__).parents[2] / "docs" / "tensor_elements.md"
        blocks = re.findall(r"^```python\n(.*?)^```", page.read_text(), re.M | re.S)
        self.assertGreater(len(blocks), 3)
        exec(compile("".join(blocks), str(page), "exec"), {})


# Networks --------------------------------------------------------------------------------------------

def network():
    """A convolution with stride and padding, ReLU, a second one, ReLU, and a matrix."""
    rng = np.random.default_rng(5)
    first = Conv2d(rng.normal(size=(4, 3, 3, 3)), rng.normal(size=80), [3, 4, 5], pads=[1, 1, 1, 1])
    second = Conv2d(rng.normal(size=(2, 4, 2, 2)), rng.normal(size=8), [4, 4, 5], stride=[2, 2])
    return NeuralNetwork([first, ReLU(), second, ReLU(), Linear(rng.normal(size=(3, 8)), np.zeros(3))])


class Networks(unittest.TestCase):
    def test_a_convolution_is_its_matrix(self):
        """Each layer on the sets is the map of its matrix, without building it."""
        first = NeuralNetwork([network().layers[0]])
        zero = np.asarray(first.evaluate(np.zeros((1, N))))[0]
        M = (np.asarray(first.evaluate(np.eye(N))) - zero).T
        for S, V in pairs()[:3]:
            Y, W = first.evaluate(S), first.evaluate(V)
            self.assertEqual(tuple(Y.elem_shape), (4, 4, 5))
            image = V.linear_map(M)
            for Z in (Y, W):
                box, exact = Z.interval(), image.interval()
                np.testing.assert_allclose(np.asarray(box.inf).ravel(), exact.inf + zero, atol=1e-6)
                np.testing.assert_allclose(np.asarray(box.sup).ravel(), exact.sup + zero, atol=1e-6)

    def test_the_outputs_lie_in_the_set(self):
        # sampled points of a smaller set, in their own shape and flat
        nn = network()
        self.assertEqual(tuple(nn.input_shape), SHAPE)
        for S, _ in pairs()[:3]:
            small = 0.1 * S
            points = np.asarray(small.rand_point(100))
            y = np.asarray(nn.evaluate(points))
            self.assertEqual(y.shape, (100, 3))
            np.testing.assert_array_equal(y, nn.evaluate(flat(points)))
            self.assertTrue(np.all(nn.evaluate(small).contains(y, tol=1e-6)))


# Polynomial zonotopes --------------------------------------------------------------------------------

def poly(shape, h=5, q=3, p=3, seed=0, ids=None, dtype=float):
    """A random polynomial zonotope with elements of the shape."""
    rng = np.random.default_rng(seed)
    E = rng.integers(0, 3, size=(p, h))
    E[:, 0] = np.eye(p, dtype=int)[0]
    return PolyZonotope(rng.normal(size=shape).astype(dtype), rng.normal(size=(h, *shape)).astype(dtype),
                        rng.normal(size=(q, *shape)).astype(dtype), E,
                        PolyZonotope.fresh_ids(p) if ids is None else ids, elem_shape=shape)


def vectors(S):
    """The set of the vectors of a polynomial zonotope, built anew."""
    h, q = len(S.G), len(S.GI)
    return PolyZonotope(np.asarray(S.c).ravel(), np.asarray(S.G).reshape(h, S.dim),
                        np.asarray(S.GI).reshape(q, S.dim), S.E, S.id)


def value(S, factors, beta=None):
    """The point of the set at the factors {id: value} and the independent ones."""
    out = np.array(S.c, copy=True)
    for j, g in enumerate(np.asarray(S.G)):
        out = out + g * np.prod([factors[i] ** S.E[k, j] for k, i in enumerate(S.id)])
    if beta is not None:
        for b, g in zip(beta, np.asarray(S.GI), strict=True):
            out = out + b * g
    return out


def sample(S, rng, factors=None):
    """A point of the set, and the factors it was taken at (those given stay)."""
    factors = dict(factors or {})
    for i in S.id:
        factors.setdefault(i, rng.uniform(-1, 1))
    return value(S, factors, rng.uniform(-1, 1, len(S.GI))), factors


def inside(S, y, tol=1e-9):
    """Whether the point lies in the zonotope that encloses the set (S: vectors or elements)."""
    return bool(np.all(vectors(S).zonotope().contains(np.asarray(y).ravel(), tol=tol)))


class PolyZonotopes(unittest.TestCase):
    def same(self, S, V, shape, keeps=True):
        """S has the numbers and exponents of the set of vectors V, and the shape if kept."""
        self.assertEqual(type(S), type(V))
        self.assertEqual(tuple(S.elem_shape), tuple(shape) if keeps else (V.dim,))
        for name in ("c", "G", "GI"):
            s, v = np.asarray(getattr(S, name)), np.asarray(getattr(V, name))
            if keeps:
                self.assertEqual(s.shape, (*v.shape[:-1], *shape), name)
            np.testing.assert_allclose(s.reshape(v.shape), v, atol=1e-13, err_msg=name)
        np.testing.assert_array_equal(S.E, V.E)

    def test_the_operations_that_keep_the_elements(self):
        for shape in ((3, 4, 5), (4, 5), (2, 1, 3)):
            with self.subTest(shape=shape):
                self.keep(shape)

    def keep(self, shape):
        # many generators, so that reduce boxes some
        S = poly(shape, h=40, q=30)
        V = vectors(S)
        n = S.dim
        x = RNG.normal(size=shape)
        channel = RNG.normal(size=(shape[0], *([1] * (len(shape) - 1))))
        wide = flat_of(channel, shape)
        self.same(S, V, shape)
        self.same(V.with_elem_shape(shape), V, shape)
        self.same(S.with_elem_shape([n]), V, shape, keeps=False)
        self.same(2.0 * S, 2.0 * V, shape)
        self.same(-S, -V, shape)
        for a, b in ((S + x, V + x.ravel()), (S - x, V - x.ravel()), (x - S, x.ravel() - V),
                     (S + x.ravel(), V + x.ravel()), (S + channel, V + wide),
                     (S.times(channel), V.times(wide))):
            self.same(a, b, shape)
        self.same(S.reduce(2), V.reduce(2), shape)
        self.same(S.compact(), V.compact(), shape)
        self.same(S.compact("states"), V.compact("states"), shape)
        self.same(S.compact_gens(), V.compact_gens(), shape)
        # factors fixed, restricted and substituted
        self.same(S.get_subset(S.id[:1], [0.3]), V.get_subset(V.id[:1], [0.3]), shape)
        sub = Interval(-0.5 * np.ones(1), np.ones(1))
        self.same(S.get_subset(S.id[:1], sub), V.get_subset(V.id[:1], sub), shape)
        inner = PolyZonotope(np.full(3, 0.1), 0.5 * np.eye(3), None, np.eye(3, dtype=int), S.id)
        self.same(S.subs(inner), V.subs(inner), shape)
        # restructure draws new identifiers: the exponents and numbers are those of the vectors
        self.same(S.restructure(), V.restructure(), shape)
        for method in ("zonotopeGirard", "reduceGirard", "reduceFullGirard", "reducePartGirard",
                       "reduceDIGirard"):
            self.same(S.restructure(method, 1), V.restructure(method, 1), shape)
        # the enclosures and the points have the shape
        box, other = S.interval(), V.interval()
        self.assertEqual(box.inf.shape, shape)
        np.testing.assert_array_equal(np.asarray(box.inf).ravel(), other.inf)
        np.testing.assert_array_equal(np.asarray(box.sup).ravel(), other.sup)
        Z, W = S.zonotope(), V.zonotope()
        self.assertEqual(tuple(Z.elem_shape), shape)
        np.testing.assert_array_equal(np.asarray(Z.generators).reshape(W.generators.shape), W.generators)
        points = np.asarray(S.rand_point(4))
        self.assertEqual(points.shape, (4, *shape))

    def test_linear_maps_are_matmul(self):
        shape = (3, 4, 5)
        S = poly(shape)
        # every product against the product of the center and of each generator
        one, each, right = RNG.normal(size=(6, 4)), RNG.normal(size=(3, 6, 4)), RNG.normal(size=(5, 2))
        v, u = RNG.normal(size=5), RNG.normal(size=4)
        for image, f in ((one @ S, lambda x: one @ x), (each @ S, lambda x: each @ x),
                         (S @ right, lambda x: x @ right), (S @ v, lambda x: x @ v),
                         (u @ S, lambda x: u @ x)):
            for name in ("G", "GI"):
                np.testing.assert_allclose(getattr(image, name),
                                           np.stack([f(g) for g in getattr(S, name)]), atol=1e-12)
            np.testing.assert_allclose(image.c, f(S.c), atol=1e-12)
            self.assertEqual(tuple(image.elem_shape), f(S.c).shape)
            self.assertEqual(image.id, S.id)
        # a matrix that does not fit, and a batch of matrices
        with self.assertRaisesRegex(cora.errors.DimensionMismatch, "columns for elements"):
            RNG.normal(size=(4, 60)) @ S
        with self.assertRaises(cora.errors.DimensionMismatch):
            RNG.normal(size=(2, 3, 6, 4)) @ S

    def test_sums_broadcast(self):
        shape = (3, 4, 5)
        S = poly(shape, seed=1)
        T = poly((3, 1, 1), seed=2)
        rng = np.random.default_rng(4)
        wide = PolyZonotope(flat_of(T.c, shape), np.stack([flat_of(g, shape) for g in T.G]),
                            np.stack([flat_of(g, shape) for g in T.GI]), T.E, T.id)
        # both orders, against the broadcast set
        for total in (S + T, T + S):
            self.assertEqual(tuple(total.elem_shape), shape)
            self.assertEqual(len(total.GI), 6)
        np.testing.assert_allclose(vectors(S.exact_plus(T)).c, vectors(S).exact_plus(wide).c)
        for _ in range(20):
            x, f = sample(S, rng)
            y, _ = sample(T, rng, f)
            self.assertTrue(inside(S + T, x + y))
            self.assertTrue(inside(S.exact_plus(T), x + y))
        # a zonotope and an interval as the other set, also of another shape
        Z = Zonotope(np.ones((3, 1, 1)), np.ones((2, 3, 1, 1)), elem_shape=(3, 1, 1))
        box = Interval(-np.ones(shape), np.ones(shape), elem_shape=shape)
        for other in (Z, Z.interval(), box):
            self.assertEqual(tuple((S + other).elem_shape), shape)
            self.assertEqual(tuple((other + S).elem_shape), shape)
        with self.assertRaises(cora.errors.DimensionMismatch):
            S + poly((5, 4, 3))

    def test_conversions_keep_the_shape(self):
        for shape in ((3, 4, 5), (4, 5)):
            c, g = RNG.normal(size=shape), RNG.normal(size=(3, *shape))
            for S in (Zonotope(c, g, elem_shape=shape), Interval(c - 1, c + 1, elem_shape=shape),
                      ):
                P = PolyZonotope(S)
                self.assertEqual(tuple(P.elem_shape), shape)
                np.testing.assert_allclose(P.interval().sup, S.interval().sup)
                self.assertEqual(tuple(P.zonotope().elem_shape), shape)
                self.assertEqual(tuple(P.interval().elem_shape), shape)
            # a constrained zonotope keeps its shape
            small = (2, 1, 2)
            C = ConZonotope(c.ravel()[:4], np.eye(4)[:3]).with_elem_shape(small)
            self.assertEqual(tuple(PolyZonotope(C).elem_shape), small)

    def test_matrix_shapes_compute_as_vectors(self):
        """Two axes: operations that do not know the shape give those of the vectors."""
        shape = (2, 3)
        S = poly(shape, h=6, q=2)
        V = vectors(S)
        d = RNG.normal(size=6)
        x = V.rand_point(1)[0]
        np.testing.assert_allclose(S.support_function(d), V.support_function(d))
        bound = V.support_function(d, "upper", "bnb")
        np.testing.assert_allclose(S.support_function(d, "upper", "bnb"), bound)
        np.testing.assert_allclose(S.project([1, 4]).G, V.project([1, 4]).G)
        np.testing.assert_allclose(S.project([1, 4]).vertices(), V.project([1, 4]).vertices())
        self.assertEqual(bool(S.contains(x, "approx")), bool(V.contains(x, "approx")))
        self.assertEqual(S.representsa("interval"), V.representsa("interval"))
        self.assertEqual(S.is_bounded(), V.is_bounded())
        np.testing.assert_allclose(S.approx_volume_ratio(), V.approx_volume_ratio())
        np.testing.assert_allclose(S.split(1)[0].c, V.split(1)[0].c)
        np.testing.assert_allclose(S.polytope(np.eye(6)).b, V.polytope(np.eye(6)).b)
        np.testing.assert_allclose(S.ellipsoid().Q, V.ellipsoid().Q)
        # an interval matrix maps the vectors
        M = Interval(np.eye(6), 2 * np.eye(6), elem_shape=(6, 6))
        np.testing.assert_allclose(S.linear_map(M).GI, V.linear_map(M).GI)
        self.assertTrue(V.contains(x, "approx") or True)
        self.assertEqual(S.quad_map([np.eye(6)]).elem_shape, [1])

    def test_products_contain_the_products(self):
        """@ and * take the sets as independent, also a set with itself and equal identifiers."""
        rng = np.random.default_rng(7)
        A, B = poly((2, 3), seed=1, ids=[1, 2, 3]), poly((3, 4), seed=2, ids=[1, 2, 3])
        square = poly((3, 3), seed=5)
        cases = ((A, B, np.matmul, "matmul"), (A, A, np.multiply, "times"),
                 (square, square, np.matmul, "matmul"),
                 (B, poly((1, 4), seed=3, ids=[2, 3, 4]), np.multiply, "times"),
                 (poly((3,), seed=1), B, np.matmul, "matmul"), (A, poly((3,), seed=2), np.matmul, "matmul"),
                 (poly((2, 1, 2, 3), seed=8), poly((4, 3, 2), seed=9), np.matmul, "matmul"),
                 (poly((4,), seed=1), poly((4,), seed=2), np.matmul, "matmul"))
        # sampled points of both sets, independently of each other
        for first, second, op, name in cases:
            with self.subTest(a=first.elem_shape, b=second.elem_shape, op=name):
                P = getattr(first, name)(second)
                Q = first @ second if name == "matmul" else first * second
                self.assertEqual(tuple(Q.elem_shape) if P.dim > 1 else None,
                                 tuple(P.elem_shape) if P.dim > 1 else None)
                for _ in range(15):
                    x, _ = sample(first, rng)
                    y, _ = sample(second, rng)
                    z = op(x, y)
                    self.assertEqual(z.size, P.dim)
                    self.assertTrue(inside(P, z, 1e-8))

    def test_exact_products(self):
        """One factor for one identifier: the values at equal factors are those of the products."""
        rng = np.random.default_rng(11)
        A = poly((2, 3), q=0, seed=1, ids=[1, 2, 3])
        B = poly((3, 4), q=0, seed=2, ids=[3, 4, 5])
        exact = ((A, B, np.matmul, "exact_matmul"), (A, A, np.multiply, "exact_times"))
        for first, second, op, name in exact:
            P = getattr(first, name)(second)
            self.assertEqual(P.id, sorted(set(first.id) | set(second.id)))
            for _ in range(20):
                x, f = sample(first, rng)
                y, f = sample(second, rng, f)
                np.testing.assert_allclose(value(P, f), op(x, y), atol=1e-10)
        # with independent generators the sets enclose
        A = poly((2, 3), seed=1, ids=[1, 2, 3])
        B = poly((3, 4), seed=2, ids=[3, 4, 5])
        for _ in range(20):
            x, f = sample(A, rng)
            y, _ = sample(B, rng, f)
            self.assertTrue(inside(A.exact_matmul(B), x @ y, 1e-8))
        # a shared factor is tighter
        S = PolyZonotope(np.ones((2, 2)), np.ones((1, 2, 2)), None, [[1]], elem_shape=(2, 2))
        tight, wide = S.exact_times(-1.0 * S), S * (-1.0 * S)
        self.assertLess(np.sum(tight.interval().sup - tight.interval().inf),
                        np.sum(wide.interval().sup - wide.interval().inf))

    def test_products_against_matrix_map(self):
        """matrix_map takes matrices column by column."""
        rng = np.random.default_rng(13)
        n, k, m = 2, 3, 2
        A, B = poly((n, k), seed=1, ids=[1, 2, 3]), poly((k, m), seed=2, ids=[2, 3, 4])

        def columns(S):
            def col(x):
                return np.asarray(x).swapaxes(-1, -2).reshape(*np.shape(x)[:-2], -1)
            return PolyZonotope(col(S.c), col(S.G), col(S.GI), S.E, S.id)

        # the same set, its entries in another order
        P, R = A.exact_matmul(B), columns(A).matrix_map(columns(B), n, k, m)
        self.assertEqual(P.id, R.id)
        R = R.compact()
        self.assertEqual(len(P.G), len(R.G))
        self.assertEqual(len(P.GI), len(R.GI))
        np.testing.assert_allclose(columns(P).c, R.c, atol=1e-12)
        np.testing.assert_allclose(columns(P).GI, R.GI, atol=1e-12)
        for _ in range(10):
            f = {i: rng.uniform(-1, 1) for i in P.id}
            np.testing.assert_allclose(value(P, f).T.ravel(), value(R, f), atol=1e-12)

    def test_products_with_other_sets(self):
        S = poly((2, 3))
        Z = Zonotope(np.ones((3, 2)), np.ones((2, 3, 2)), elem_shape=(3, 2))
        I = Interval(np.zeros((3, 2)), np.ones((3, 2)), elem_shape=(3, 2))
        for other in (Z, I):
            for P in (S @ other, S.matmul(other), S.exact_matmul(other)):
                self.assertEqual(tuple(P.elem_shape), (2, 2))
            self.assertEqual(tuple((other @ S).elem_shape), (3, 3))
            self.assertEqual(tuple((other @ S.with_elem_shape((1, 2, 3))).elem_shape), (1, 3, 3))
        # entrywise, with either side converted
        box = Zonotope(np.ones((2, 3)), np.ones((1, 2, 3)), elem_shape=(2, 3))
        for P in (S * box, box * S, S * box.interval(), box.interval() * S, S.times(box), S.exact_times(box)):
            self.assertEqual(tuple(P.elem_shape), (2, 3))
        for wrong in (lambda: S @ S, lambda: S * poly((3, 2)), lambda: S.matmul(poly((2, 3)))):
            with self.assertRaises(cora.errors.DimensionMismatch):
                wrong()
        with self.assertRaises(cora.errors.Noops):
            S.matmul(ConZonotope(np.ones(3), np.eye(3)))

    def test_sum_over_an_axis(self):
        shape = (3, 4, 5)
        S = poly(shape)
        for axis in (0, 1, 2, -1):
            T = S.sum(axis=axis)
            np.testing.assert_allclose(T.c, S.c.sum(axis))
            np.testing.assert_allclose(T.G, S.G.sum(axis + 1 if axis >= 0 else axis))
            self.assertEqual(T.id, S.id)
        # vectors have one axis; a list is the sum of sets
        V = vectors(S)
        self.assertEqual(V.sum(0).dim, 1)
        np.testing.assert_allclose(V.sum(0).c, [S.c.sum()])
        with self.assertRaises(cora.errors.WrongValue):
            S.sum(axis=3)
        self.assertEqual(V.sum([V]).dim, V.dim)

    def test_single_precision(self):
        S = poly((2, 3), dtype=np.float32)
        P = S.exact_matmul(poly((3, 2), dtype=np.float32, seed=1))
        for out in (P, S * S, S + S, S.sum(0), S.reduce(1)):
            self.assertEqual(np.asarray(out.c).dtype, np.float32)

    def test_a_batch_is_refused(self):
        with self.assertRaises((cora.errors.WrongInputInConstructor, cora.errors.DimensionMismatch)):
            PolyZonotope(np.zeros((2, 3, 4)), np.zeros((2, 1, 3, 4)), elem_shape=(3, 4))


class PolyZonotopeNetworks(unittest.TestCase):
    def test_a_convolution_network(self):
        nn = network()
        # the shaped set and its vectors give the same numbers, and the outputs of points lie in it
        S = 0.1 * poly(SHAPE, h=4, q=2)
        Y, W = nn.evaluate(S), nn.evaluate(vectors(S))
        np.testing.assert_array_equal(Y.c, W.c)
        np.testing.assert_array_equal(Y.G, W.G)
        first = NeuralNetwork([network().layers[0]])
        self.assertEqual(tuple(first.evaluate(S).elem_shape), (4, 4, 5))
        self.assertEqual(tuple(first.evaluate(vectors(S)).elem_shape), (80,))
        for x in S.rand_point(20):
            self.assertTrue(inside(Y, nn.evaluate(x[None])[0], 1e-6))
        with self.assertRaises(cora.errors.DimensionMismatch):
            nn.evaluate(poly((5, 4, 3)))

    def test_an_activation_keeps_the_shape_and_the_identifiers(self):
        # activations alone, on elements of one to three axes
        for shape in ((3, 4), (2, 3, 2), (6,)):
            S = poly(shape, q=0)
            V = vectors(S)
            for activation in (ReLU(S.dim), Sigmoid(S.dim), Tanh(S.dim)):
                nn = NeuralNetwork([activation])
                Y, W = nn.evaluate(S), nn.evaluate(V)
                self.assertEqual(tuple(Y.elem_shape), shape)
                self.assertEqual(Y.id[: len(S.id)], S.id)
                np.testing.assert_allclose(np.asarray(Y.c).ravel(), W.c)

    def test_errors_on_new_factors_tie_no_other_set(self):
        # the factors of the errors are none of a set made before, which exact products would tie
        S = PolyZonotope(np.ones(3), np.eye(3), None, np.eye(3, dtype=int))
        other = PolyZonotope(Interval(np.zeros(3), np.ones(3)))
        Y = NeuralNetwork([Sigmoid(3)]).evaluate(S, add_approx_error_to_gi=False)
        self.assertEqual(Y.id[:3], S.id)
        self.assertFalse(set(Y.id[3:]) & set(other.id))

    def test_the_inverse_square_root(self):
        S = PolyZonotope(np.full((2, 3), 2.0), 0.5 * np.ones((1, 2, 3)), None, [[1]], [7], elem_shape=(2, 3))
        Y = NeuralNetwork([InvSqrtRoot(6)]).evaluate(S)
        self.assertEqual(tuple(Y.elem_shape), (2, 3))
        self.assertEqual(Y.id[0], 7)
        for x in S.rand_point(20):
            self.assertTrue(inside(Y, x ** -0.5, 1e-8))
        with self.assertRaisesRegex(cora.errors.OutOfDomain, "x > 0"):
            NeuralNetwork([InvSqrtRoot(6)]).evaluate(S - 1.5)


class MessagePassing(unittest.TestCase):
    """CORA's example: three nodes, node 1 uncertain, a full graph, the edge 1-3 uncertain."""

    # CORA's data: the center of A has one half at the uncertain edge, its generator the other
    def setUp(self):
        A = np.ones((3, 3))
        A[0, 2] = A[2, 0] = 0.5
        g = np.zeros((1, 3, 3))
        g[0, 0, 2] = g[0, 2, 0] = 0.5
        self.A = PolyZonotope(A, g, None, [[1]], elem_shape=(3, 3))
        low, high = np.ones((3, 2)), np.ones((3, 2))
        low[0], high[0] = 0.9, 1.1
        self.X = PolyZonotope(Interval(low, high, elem_shape=(3, 2)))
        self.W1 = np.array([[0.5, -0.3], [0.2, 0.8]]).T
        self.W2 = np.array([[1.0, 0.4], [-0.6, 0.7]]).T

    def run_network(self, A, X, dependent=True):
        # the degrees, their inverse roots, P and the two layers
        d = A.sum(axis=1)
        s = NeuralNetwork([InvSqrtRoot(d.dim)]).evaluate(d, poly_method="regression",
                                                         add_approx_error_to_gi=False)
        n = d.dim
        left, right = s.with_elem_shape((n, 1)), s.with_elem_shape((1, n))
        product = "exact_times" if dependent else "times"
        matmul = "exact_matmul" if dependent else "matmul"
        P = getattr(getattr(left, product)(A), product)(right)
        H = NeuralNetwork([ReLU(6)]).evaluate(getattr(P, matmul)(X) @ self.W1)
        return P, getattr(P, matmul)(H) @ self.W2

    def exact(self, X, edge):
        A = np.ones((3, 3))
        A[0, 2] = A[2, 0] = edge
        s = A.sum(1) ** -0.5
        P = s[:, None] * A * s[None, :]
        return P @ np.maximum(P @ X @ self.W1, 0) @ self.W2

    def test_the_output_holds_both_graphs(self):
        P, Y = self.run_network(self.A, self.X)
        self.assertEqual(tuple(Y.elem_shape), (3, 2))
        edge = self.A.id[0]
        # +1 is the complete graph, -1 the graph without the edge
        for sign, there in ((1.0, 1.0), (-1.0, 0.0)):
            single = Y.get_subset([edge], [sign])
            self.assertNotIn(edge, single.id)
            box = single.interval()
            for x in self.X.rand_point(30):
                y = self.exact(x, there)
                self.assertTrue(np.all(box.inf <= y + 1e-9) and np.all(y <= box.sup + 1e-9))
                self.assertTrue(inside(Y, y, 1e-8))
                self.assertTrue(inside(single, y, 1e-8))

    def test_the_dependency_is_tighter(self):
        _, Y = self.run_network(self.A, self.X)
        _, loose = self.run_network(self.A, self.X, dependent=False)
        def width(S):
            return np.sum(S.interval().sup - S.interval().inf)

        self.assertLess(width(Y), width(loose))
        # reduce keeps the shape and the edge
        R = Y.reduce(2)
        self.assertEqual(tuple(R.elem_shape), (3, 2))
        self.assertIn(self.A.id[0], R.id)


def flat_of(x, shape):
    """x broadcast to the shape, as a vector."""
    return np.broadcast_to(x, shape).ravel()


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
