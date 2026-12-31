"""Rebuild the tiny native test model with coremltools 8.3 and NumPy 1.26."""
from pathlib import Path

import numpy as np
from coremltools.models import datatypes
from coremltools.models.neural_network import NeuralNetworkBuilder

# Two scores are the mean red and blue intensities. A normalized center box
# exercises geometry and confidence filtering independently of trained weights.
builder = NeuralNetworkBuilder(
    input_features=[("image", datatypes.Array(3, 32, 32))],
    output_features=[("confidence", datatypes.Array(1, 2)), ("coordinates", datatypes.Array(1, 4))],
    disable_rank5_shape_mapping=True,
    use_float_arraytype=True,
)
builder.set_pre_processing_parameters(image_input_names=["image"], image_scale=1 / 255)
builder.add_reduce_mean("average", "image", "mean", axes=[-1, -2], keepdims=False)
builder.add_reshape_static("pixels", "mean", "rgb", [1, 3])
builder.add_inner_product(
    "pick", np.array([[1, 0, 0], [0, 0, 1]], dtype=np.float32), None, 3, 2, False, "rgb", "confidence"
)
builder.add_load_constant_nd(
    "center", "coordinates", np.array([[0.5, 0.5, 0.5, 0.25]], dtype=np.float32), [1, 4]
)
Path(__file__).with_name("colors.mlmodel").write_bytes(builder.spec.SerializeToString())
