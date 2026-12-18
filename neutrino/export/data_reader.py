###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

import os
import numpy as np
import onnxruntime
from onnxruntime.quantization import CalibrationDataReader
from PIL import Image

# Standard ImageNet params
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def _process_single_image(image_filepath, width, height, data_source, mean, std):
    """Process a single image for calibration."""
    try:
        img = Image.open(image_filepath).convert("RGB")
        img = img.resize((int(width), int(height)), Image.BILINEAR)

        # Convert to numpy array (H, W, C)
        input_data = np.array(img, dtype=np.float32)

        # Normalize to [0, 1]
        input_data = input_data / 255.0

        if data_source == "coco":
            # COCO: just [0, 1] normalization
            pass
        else:
            # ImageNet or default: subtract mean, divide by std
            if mean is None:
                mean = MEAN
            if std is None:
                std = STD
            # Ensure mean/std are the right shape for broadcasting (C,)
            if isinstance(mean, np.ndarray) and mean.ndim > 1:
                mean = mean.flatten()[:3]
            if isinstance(std, np.ndarray) and std.ndim > 1:
                std = std.flatten()[:3]
            input_data = (input_data - mean) / std

        # Convert HWC to CHW
        nchw_data = input_data.transpose(2, 0, 1)

        # Add batch dimension: (C, H, W) -> (1, C, H, W)
        nchw_data = np.expand_dims(nchw_data, axis=0).astype(np.float32)

        return nchw_data

    except Exception as e:
        print(f"ERROR processing image {image_filepath}: {e}")
        raise


def sample_indices(total: int, max_samples=None, seed: int = 0):
    """
    Sorted indices of ``max_samples`` items out of ``total``, picked at random with ``seed``.

    Returns ``None`` when every item is kept (``max_samples`` is ``None`` or not below ``total``).
    """
    if max_samples is None or total <= int(max_samples):
        return None
    return np.sort(np.random.RandomState(seed).choice(total, int(max_samples), replace=False))


def _preprocess_images(images_folder: str, height: int, width: int,
                       size_limit=0, data_source="coco", mean=None, std=None,
                       max_samples=None, seed=0):
    """Preprocess all images in a folder for calibration (``max_samples`` of them, picked with ``seed``)."""

    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.JPEG', '.JPG', '.PNG', '.BMP')
    image_names = [f for f in os.listdir(images_folder)
                   if f.endswith(valid_extensions) and not f.startswith('.')]

    if len(image_names) == 0:
        raise ValueError(f"No valid images found in {images_folder}")

    print(f"Found {len(image_names)} images for calibration")

    if 0 < size_limit < len(image_names):
        image_names = image_names[:size_limit]
        print(f"Limiting to {size_limit} images")

    keep = sample_indices(len(image_names), max_samples, seed)
    if keep is not None:
        image_names = [image_names[i] for i in keep]
        print(f"Using {len(image_names)} randomly picked images (seed {seed})")

    nchw_images = []
    for image_name in image_names:
        image_path = os.path.join(images_folder, image_name)
        try:
            img_data = _process_single_image(
                image_path, width, height, data_source, mean, std
            )
            nchw_images.append(img_data)
        except Exception as e:
            print(f"WARNING: Skipping {image_name}: {e}")
            continue

    if len(nchw_images) == 0:
        raise ValueError("No images were successfully processed!")

    print(f"Successfully processed {len(nchw_images)} images")
    return nchw_images


def load_numpy_samples(calib_dir: str, max_samples=None, seed: int = 0):
    """
    Load time-series (or any numpy) calibration samples from ``calib_dir``.

    Two layouts are supported (the same ones ``NumpyDataReader`` has always accepted):
      * one file ``calib_data.npy`` of shape (N, c_in, seq_len) -> N samples of shape (1, c_in, seq_len);
      * many ``*.npy`` files, one sample each, sorted by file name.
    Every sample gets a leading batch dimension of 1 so it can be fed to a model as-is.
    With ``max_samples``, only that many samples (picked with ``seed``) are read.
    """
    single_path = os.path.join(calib_dir, "calib_data.npy")
    if os.path.exists(single_path):
        data = np.load(single_path, mmap_mode="r")
        if data.ndim == 2:
            # A single (c_in, seq_len) sample stored without the N dimension.
            data = data[np.newaxis, ...]
        keep = sample_indices(data.shape[0], max_samples, seed)
        indices = range(data.shape[0]) if keep is None else keep
        return [np.array(data[i:i + 1], dtype=np.float32) for i in indices]

    npy_files = sorted(f for f in os.listdir(calib_dir) if f.endswith('.npy'))
    if not npy_files:
        raise FileNotFoundError(f"No .npy calibration files found in {calib_dir}")
    keep = sample_indices(len(npy_files), max_samples, seed)
    if keep is not None:
        npy_files = [npy_files[i] for i in keep]
    samples = []
    for name in npy_files:
        sample = np.load(os.path.join(calib_dir, name)).astype(np.float32)
        # Add the missing batch (and channel) dimensions so every sample is (1, c_in, seq_len).
        if sample.ndim == 2:
            sample = sample[np.newaxis, ...]
        if sample.ndim == 1:
            sample = sample[np.newaxis, np.newaxis, ...]
        samples.append(sample)
    return samples


def load_calibration_samples(calib_dir: str, height: int, width: int,
                             data_source="coco", mean=None, std=None,
                             max_samples=None, seed: int = 0):
    """
    Load the calibration samples of ``calib_dir`` as a list of float32 numpy arrays.

    This is the model-independent part of the ONNX calibration readers (``DataReader`` and
    ``NumpyDataReader``). It lets PyTorch code (e.g. the QMN activation pass, which runs before
    any ONNX file exists) see exactly the same, identically preprocessed data as ONNX calibration.

    Args:
        calib_dir: folder with ``.npy`` files (time series) or images (jpg/png/bmp).
        height, width: image size; must match the ONNX model input (the export image size).
            Ignored for ``.npy`` data, which is used with its stored shape.
        data_source: ``coco`` = scale to [0, 1] only; anything else = also subtract mean / divide std.
        mean, std: optional normalization values (default: ImageNet statistics).
        max_samples: read only this many samples, picked at random with ``seed``
            (``None``: all of them). The files that are not picked are never read.
        seed: seed of the random pick.

    Returns:
        list of arrays, each with a leading batch dimension of 1.
    """
    if not os.path.isdir(calib_dir):
        raise FileNotFoundError(f"Calibration folder not found: {calib_dir}")
    # Same auto-detection rule as export_quantized_onnx: any .npy file means numpy data.
    if any(f.endswith('.npy') for f in os.listdir(calib_dir)):
        return load_numpy_samples(calib_dir, max_samples=max_samples, seed=seed)
    if mean is not None and isinstance(mean, (list, tuple)):
        mean = np.asarray(mean, dtype=np.float32)
    if std is not None and isinstance(std, (list, tuple)):
        std = np.asarray(std, dtype=np.float32)
    return _preprocess_images(calib_dir, height, width, size_limit=0,
                              data_source=data_source, mean=mean, std=std,
                              max_samples=max_samples, seed=seed)


def _get_model_input_shape(model_path, default_size=320):
    """Extract input shape from ONNX model."""
    try:
        session = onnxruntime.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        input_info = session.get_inputs()[0]
        shape = input_info.shape
        input_name = input_info.name

        print(f"Model input: name='{input_name}', shape={shape}")

        if len(shape) != 4:
            print(f"WARNING: Expected 4D input, using default {default_size}x{default_size}")
            return input_name, default_size, default_size

        _, _, height, width = shape

        def resolve_dim(dim, default):
            if dim is None or isinstance(dim, str):
                return default
            try:
                return int(dim)
            except (TypeError, ValueError):
                return default

        height = resolve_dim(height, default_size)
        width = resolve_dim(width, default_size)

        return input_name, height, width

    except Exception as e:
        print(f"ERROR loading model: {e}")
        raise


class DataReader(CalibrationDataReader):
    """Calibration data reader for ONNX quantization."""

    def __init__(self,
                 calibration_image_folder: str,
                 model_path: str,
                 data_source="coco",
                 mean=None,
                 std=None):

        self.enum_data = None
        self.current_idx = 0

        if not os.path.exists(calibration_image_folder):
            raise FileNotFoundError(f"Calibration folder not found: {calibration_image_folder}")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")

        print(f"DataReader: folder={calibration_image_folder}, data_source={data_source}")

        self.input_name, height, width = _get_model_input_shape(model_path)
        print(f"DataReader: input_name={self.input_name}, size={height}x{width}")

        # Convert mean/std
        if mean is not None and isinstance(mean, (list, tuple)):
            mean = np.asarray(mean, dtype=np.float32)
        if std is not None and isinstance(std, (list, tuple)):
            std = np.asarray(std, dtype=np.float32)

        self.data_list = _preprocess_images(
            calibration_image_folder, height, width,
            size_limit=0, data_source=data_source,
            mean=mean, std=std
        )

        self.datasize = len(self.data_list)
        print(f"DataReader: loaded {self.datasize} samples")

        # Validate
        for i, data in enumerate(self.data_list):
            if np.any(np.isnan(data)):
                raise ValueError(f"Sample {i} contains NaN!")
            if np.any(np.isinf(data)):
                raise ValueError(f"Sample {i} contains Inf!")

    def get_next(self):
        if self.current_idx >= self.datasize:
            return None

        data = self.data_list[self.current_idx]
        self.current_idx += 1
        return {self.input_name: data}

    def rewind(self):
        self.current_idx = 0
