import unittest
import numpy as np
import torch
from convolution import forward, backward


class Gradients(unittest.TestCase):
    def test_reference(self):
        rng = np.random.default_rng(42)
        for stride, padding in [(1, 0), (1, 1), (2, 1), (3, 0)]:
            with self.subTest(stride=stride, padding=padding):
                args = [rng.normal(size=s) for s in [(2, 3, 8, 9), (4, 3, 3, 2), (4,)]]
                tensors = [torch.tensor(a, requires_grad=True) for a in args]
                y = torch.nn.functional.conv2d(*tensors, stride=stride, padding=padding)
                dy = rng.normal(size=tuple(y.shape))
                y.backward(torch.tensor(dy))
                actual = forward(*args, stride, padding)
                np.testing.assert_allclose(actual, y.detach().numpy(), atol=1e-10, rtol=1e-10)
                for grad, tensor in zip(backward(*args[:2], dy, stride, padding), tensors):
                    np.testing.assert_allclose(grad, tensor.grad.numpy(), atol=1e-10, rtol=1e-10)

    def test_invalid_inputs(self):
        x = np.zeros((1, 1, 3, 3))
        with self.assertRaises(ValueError):
            forward(x, x, [0], stride=0)
        with self.assertRaises(ValueError):
            backward(x, x, x)
