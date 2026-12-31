"""test_tensor_elements - sets whose elements are tensors, such as images (3, H, W)

Every operation gives the result of the set of the flattened entries; those that keep the elements keep
the shape. A network with convolutions takes such sets, and points, in their own shape.

Run: python3 -m unittest discover -s tests/python"""

# Authors:       Claude Opus 5.6, Claude Sonnet 5.6
# Written:       31-December-2026
# Last update:   31-December-2026
# Reviewed:      ---

# CORA.cpp only: MATLAB CORA's sets hold column vectors.

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import pathlib
import re
import unittest

import cora
import numpy as np
from cora.nn import Conv2d, Linear, NeuralNetwork, ReLU
from cora.sets import ConZonotope, Interval, Zonotope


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
    return [
        (Zonotope(X, G, elem_shape=SHAPE), Zonotope(flat(X), flat(G))),
        (ConZonotope(X, G, A, B, elem_shape=SHAPE), ConZonotope(flat(X), flat(G), A, B)),
        (ConZonotope(X, G, elem_shape=SHAPE), ConZonotope(flat(X), flat(G))),
        (Interval(X - R, X + R, elem_shape=SHAPE), Interval(flat(X - R), flat(X + R))),
    ]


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
        for call in (
            M.ball_radius,
            M.corners,
            lambda: M.times(2.0),
            lambda: M.enlarge(2.0),
            lambda: M.rand_point_gaussian(3, 0.9),
            lambda: M.cart_prod(M),
        ):
            with self.assertRaisesRegex(cora.errors.NotSupported, "not for a matrix"):
                call()

    def test_a_one_axis_operand_loses_its_axis(self):
        """X v and v X as NumPy's matmul, for one set and a batch, with one axis left too."""
        for shape in ((3, 4, 5), (4, 5)):
            for batch in ((), (2,)):
                c, g = RNG.normal(size=(*batch, *shape)), RNG.normal(size=(*batch, 6, *shape))
                sets = (
                    Zonotope(c, g, elem_shape=shape),
                    ConZonotope(c, g, elem_shape=shape),
                    Interval(c - 1, c + 1, elem_shape=shape),
                )
                v, u = RNG.normal(size=shape[-1]), RNG.normal(size=shape[-2])
                for S in sets:
                    for image, f in ((S @ v, lambda x, v=v: x @ v), (u @ S, lambda x, u=u: u @ x)):
                        left = f(c).shape[len(batch) :]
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
        given = (
            Zonotope(c.ravel(), g.reshape(4, 6)).with_elem_shape((2, 3)),
            Interval(c.ravel() - 1, c.ravel() + 1).with_elem_shape((2, 3)),
        )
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
        for call in (
            M.split,
            lambda: M.support_vector(np.ones(4)),
            lambda: M.project_on_hyperplane(np.ones(4), 1.0),
            lambda: M.project_high_dim(5, [0, 1, 2, 3]),
            lambda: M.quad_map([np.eye(4)]),
        ):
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


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
