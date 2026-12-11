#!/usr/bin/env python
# coding: utf8

""" Unit testing for spectrogram augmentation functions. """

import numpy as np
import pytest
import tensorflow as tf  # type: ignore

from spleeter.audio.spectrogram import (
    pitch_shift,
    random_pitch_shift,
    random_time_stretch,
    time_stretch,
)


@pytest.mark.parametrize(
    "factor,as_tensor", [(0.8, False), (1.0, False), (1.2, False), (1.1, True)]
)
def test_time_stretch_preserves_shape(factor, as_tensor):
    """Test time_stretch with scalar and 1-element tensor factors."""
    spectrogram = tf.ones((32, 64, 2), dtype=tf.float32)
    stretch_factor = tf.constant([factor], dtype=tf.float32) if as_tensor else factor
    stretched = time_stretch(spectrogram, factor=stretch_factor)
    assert stretched.shape == spectrogram.shape
    assert stretched.dtype == tf.float32


def test_random_time_stretch_eager_and_dataset():
    """Test random_time_stretch in eager mode and inside tf.data.Dataset.map."""
    spectrogram = tf.ones((32, 64, 2), dtype=tf.float32)
    stretched = random_time_stretch(spectrogram, factor_min=0.9, factor_max=1.1)
    assert stretched.shape == spectrogram.shape

    dataset = tf.data.Dataset.from_tensors(spectrogram).map(
        lambda x: random_time_stretch(x, factor_min=0.9, factor_max=1.1)
    )
    output = next(iter(dataset))
    assert output.shape == spectrogram.shape


@pytest.mark.parametrize(
    "semitone_shift,as_tensor", [(-2.0, False), (0.0, False), (2.0, False), (1.0, True)]
)
def test_pitch_shift_preserves_shape(semitone_shift, as_tensor):
    """Test pitch_shift with scalar and 1-element tensor shifts."""
    spectrogram = tf.ones((32, 64, 2), dtype=tf.float32)
    shift = (
        tf.constant([semitone_shift], dtype=tf.float32) if as_tensor else semitone_shift
    )
    shifted = pitch_shift(spectrogram, semitone_shift=shift)
    assert shifted.shape == spectrogram.shape
    assert shifted.dtype == tf.float32


def test_pitch_shift_down_pads_high_frequencies():
    """Shifting pitch down compresses frequency bins and zero-pads the top."""
    spectrogram = tf.ones((16, 64, 2), dtype=tf.float32)
    shifted = pitch_shift(spectrogram, semitone_shift=-12.0).numpy()
    assert shifted.shape == (16, 64, 2)
    np.testing.assert_allclose(shifted[:, :32, :], 1.0)
    np.testing.assert_allclose(shifted[:, 32:, :], 0.0)


def test_random_pitch_shift_eager_and_dataset():
    """Test random_pitch_shift in eager mode and inside tf.data.Dataset.map."""
    spectrogram = tf.ones((32, 64, 2), dtype=tf.float32)
    shifted = random_pitch_shift(spectrogram, shift_min=-1.0, shift_max=1.0)
    assert shifted.shape == spectrogram.shape

    dataset = tf.data.Dataset.from_tensors(spectrogram).map(
        lambda x: random_pitch_shift(x, shift_min=-1.0, shift_max=1.0)
    )
    output = next(iter(dataset))
    assert output.shape == spectrogram.shape
