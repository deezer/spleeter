#!/usr/bin/env python
# coding: utf8

""" Unit testing for EstimatorSpecBuilder loss functions. """

import numpy as np
import tensorflow as tf  # type: ignore

from spleeter.model import EstimatorSpecBuilder


def _make_params(loss_type: str):
    return {
        "mix_name": "mix",
        "instrument_list": ["vocals", "other"],
        "sample_rate": 44100,
        "frame_length": 4096,
        "frame_step": 1024,
        "T": 64,
        "F": 64,
        "n_channels": 2,
        "learning_rate": 1e-4,
        "loss_type": loss_type,
        "model": {"type": "unet.unet", "params": {}},
    }


def test_weighted_l1_mask_loss_value():
    """Test weighted_L1_mask loss computes without TF 2.x keep_dims TypeError."""
    params = _make_params(EstimatorSpecBuilder.WEIGHTED_L1_MASK)
    with tf.Graph().as_default():
        features = {
            "mix_spectrogram": tf.compat.v1.placeholder(
                tf.float32, shape=(None, 64, 64, 2)
            )
        }
        builder = EstimatorSpecBuilder(features, params)
        builder._model_outputs = {
            "vocals_spectrogram": tf.constant(
                np.full((2, 64, 64, 2), 1.0, dtype=np.float32)
            ),
            "other_spectrogram": tf.constant(
                np.full((2, 64, 64, 2), 2.0, dtype=np.float32)
            ),
        }
        labels = {
            "vocals_spectrogram": tf.constant(
                np.full((2, 64, 64, 2), 3.0, dtype=np.float32)
            ),
            "other_spectrogram": tf.constant(
                np.full((2, 64, 64, 2), 5.0, dtype=np.float32)
            ),
        }
        loss, metrics = builder._build_loss(labels)
        assert "vocals_spectrogram" in metrics
        assert "other_spectrogram" in metrics
        assert "absolute_difference" in metrics
        with tf.compat.v1.Session() as sess:
            # vocals: mean(3) * |1 - 3| = 6.0; other: mean(5) * |2 - 5| = 15.0
            np.testing.assert_allclose(sess.run(loss), 21.0)


def test_weighted_l1_mask_build_eval_and_train_models():
    """Test EstimatorSpecBuilder builds eval and train specs with weighted_L1_mask."""
    params = _make_params(EstimatorSpecBuilder.WEIGHTED_L1_MASK)
    with tf.Graph().as_default():
        features = {
            "mix_spectrogram": tf.compat.v1.placeholder(
                tf.float32, shape=(None, 64, 64, 2)
            )
        }
        labels = {
            "vocals_spectrogram": tf.compat.v1.placeholder(
                tf.float32, shape=(None, 64, 64, 2)
            ),
            "other_spectrogram": tf.compat.v1.placeholder(
                tf.float32, shape=(None, 64, 64, 2)
            ),
        }
        builder = EstimatorSpecBuilder(features, params)
        eval_spec = builder.build_evaluation_model(labels)
        assert eval_spec.mode == tf.estimator.ModeKeys.EVAL
        train_spec = builder.build_train_model(labels)
        assert train_spec.mode == tf.estimator.ModeKeys.TRAIN
