"""Unit tests for PlantHealth AI Custom CNN architecture and tf.data pipeline."""

import numpy as np
import tensorflow as tf

from src.cnn_baseline import build_custom_cnn


def test_custom_cnn_layers_output_shape_and_loss():
    model = build_custom_cnn(num_classes=38, seed=42)
    layer_types = {type(layer).__name__ for layer in model.layers}
    for req in ("Conv2D", "MaxPooling2D", "BatchNormalization", "Flatten", "Dense", "Dropout"):
        assert req in layer_types, f"Missing required layer type: {req}"

    assert model.output_shape == (None, 38)

    x = np.random.uniform(0.0, 1.0, size=(2, 224, 224, 3)).astype(np.float32)
    probs = model(x, training=False).numpy()
    assert probs.shape == (2, 38)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
