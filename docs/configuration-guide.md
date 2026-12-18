---
myst:
  html_meta:
    description: "Neutrino configuration keys explained: the meaning of every key, a YAML example, and its impact on accuracy, model size, integer deployment, and export, for layer selection, QAT quantizers, mixed precision, QMN, ONNX export, and calibration."
---

# Neutrino configuration keys explained

This page explains every key of the Neutrino 2.0.0 configuration: what the key means, an example,
and the impact of the key on accuracy, model size, integer deployment, and export. Use it to
understand **why** you would change a key.

- For the type, default value, and validation rules of each key, see the
  [Configuration reference](configuration.md).
- For a configuration that already lists every layer of your model, run
  `adapter.generate_config("qat.yaml")`. See
  [Generate a starting configuration](configuration.md#generate-a-starting-configuration).

## Real-world models used on this page

Most keys below have a **Real-world example** taken from the configurations of the Neutrino
examples repository, with the module names of these models:

| Model | Task and data | Configuration files in the examples repository |
|-------|---------------|-----------------------------------------------|
| YOLOv8n (Ultralytics) | Object detection, COCO, 320x320 input | `neutrino_quantization_ultralytics/configs/sample_yolov8n.yaml`, `regression/configs/yolov8n/qat_W4A8.yaml` |
| ResNet-18 and MobileNetV2 (timm) | Image classification, ImageNet preprocessing, 224x224 input | `neutrino_quantization_timm/configs/qat.yaml`, `configs/sample_mobilenet_v2_config.yaml` |
| FCN, ResNet, and LSTM (tsai) | Time-series classification, ECG5000, sequence length 140 | `neutrino_quantization_tsai/configs/qat.yaml`, `configs/sample_FCN_config.yaml` |

The step-by-step workflows are in the
[Tutorials](https://github.com/STMicroelectronics/neutrino-examples/blob/main/docs/tutorials/tutorials-index.md).

## How Neutrino reads the configuration

One configuration (Python dictionary, YAML file, or JSON file) drives the whole workflow. Each key
acts at one stage:

```mermaid
flowchart LR
    S["Layer selection<br/>pattern, bn_fuse,<br/>skip_modules"] --> Q["QAT quantizers<br/>wbits, abits,<br/>layer_quant_config"]
    Q --> M["ONNX mappings<br/>onnx_mapping_dir"]
    M --> E["Export<br/>export_img_size,<br/>w_quant_bits, per_channel"]
    E --> C["Calibration<br/>calib_path, data_source,<br/>calibrate_method"]
```

The diagram shows the order in which the keys act: `quantize()` reads the layer selection and QAT
quantizer keys, writes the ONNX mapping files, and `export()` or `ptq_export()` reads the export
and calibration keys.

Values are merged in this order, a later source wins:

1. Library defaults.
2. `config_dict` (dictionary, YAML, or JSON file).
3. Keyword arguments: `ModelAdapter(model, config_dict="qat.yaml", wbits=4)`.
4. `adapter.update_config(...)`.
5. With `qat_checkpoint`: the `qat_config` stored in the checkpoint, when `quantize()` runs.

## Two families of bit widths

Neutrino has two sets of bit-width keys. Mixing them up is the most common configuration mistake.

| Keys | Used by | What they set |
|------|---------|---------------|
| `wbits`, `abits` (global or per layer) | `quantize()` | The fake quantizers trained during QAT |
| `w_quant_bits`, `a_quant_bits` | `export()`, `ptq_export()` | The default bits of ONNX tensors that have no per-layer setting (for example `Add`, `Concat`, and model outputs), and the output file name |

- In a QAT export, every quantized layer keeps the bits it was trained with; `w_quant_bits` and
  `a_quant_bits` apply to the rest of the graph.
- In a PTQ export, `w_quant_bits` and `a_quant_bits` apply to the whole graph, unless you generate
  a bit-width map first with `adapter.generate_onnx_bitwidth_mapping()`.
- Keep both families consistent. For W4A8, set `wbits: 4`, `abits: 8`, `w_quant_bits: 4`, and
  `a_quant_bits: 8`.

## Every key at a glance

| Key | Stage | One-line meaning |
|-----|-------|------------------|
| [pattern](#pattern) | Selection | Layer types to quantize |
| [bn_fuse](#bn_fuse) | Selection | Fold BatchNorm into the preceding convolution |
| [skip_modules](#skip_modules) | Selection | Module paths always kept in floating point |
| [include_rnn, include_attention](#include_rnn-and-include_attention) | Selection | Override the selection of recurrent and attention layers |
| [img_size](#img_size) | QAT | Size of the dummy input used to trace the model |
| [method](#method) | QAT | Quantization method; only `qat` |
| [qat_checkpoint](#qat_checkpoint) | QAT | Checkpoint to resume training or export from |
| [wbits](#wbits) | QAT | Weight bits of the QAT quantizers |
| [abits](#abits) | QAT | Activation bits of the QAT quantizers |
| [weight_polarity](#weight_polarity) | QAT | Signed or unsigned weight range |
| [act_polarity](#act_polarity) | QAT | Signed or unsigned activation range |
| [weight_channel_quant](#weight_channel_quant) | QAT | One weight scale per output channel or per tensor |
| [act_symmetric](#act_symmetric) | QAT | Activation zero point fixed at 0 or learned |
| [rnn_unroll](#rnn_unroll) | QAT | Native or cell-by-cell LSTM, GRU, and RNN |
| [quantization_type](#quantization_type) | QAT, export | Free scales or power-of-two (QMN) scales |
| [share_activation_scales](#share_activation_scales) | QAT | One input scale for layers that read the same tensor |
| [qmn_aware_training](#qmn_aware_training) | QAT | Train directly with power-of-two scales |
| [qmn_reconstruction](#qmn_reconstruction) | Export | AdaRound or AdaQuant after power-of-two rounding |
| [layer_quant_config](#layer_quant_config) | QAT | Per-layer overrides |
| [Input and output layer bit widths](#input-and-output-layer-bit-widths) | QAT | Bits of the first and last layers |
| [ONNX mapping file paths](#onnx-mapping-file-paths) | Mappings | Where the PyTorch-to-ONNX mapping files live |
| [export_img_size](#export_img_size) | Export | Input size of the exported ONNX graph |
| [w_quant_bits, a_quant_bits](#w_quant_bits-and-a_quant_bits) | Export | Default export bits and file name |
| [calib_path](#calib_path) | Export | Calibration data folder |
| [data_source](#data_source) | Export | Calibration preprocessing |
| [per_channel](#per_channel) | Export | Default per-channel weight scales in ONNX |
| [ActivationSymmetric](#activationsymmetric) | Export | Symmetric activations for calibrated tensors |
| [WeightSymmetric](#weightsymmetric) | Export | Symmetric weights in ONNX |
| [opset_version](#opset_version) | Export | ONNX opset of the QAT export |
| [nodes_to_exclude](#nodes_to_exclude) | Export | ONNX nodes kept in floating point |
| [op_types_to_quantize](#op_types_to_quantize) | Export | ONNX operator types to quantize |
| [calibrate_method](#calibrate_method) | Calibration | How calibration chooses each tensor range |
| [calib_moving_average](#calib_moving_average-and-calib_moving_average_constant) | Calibration | Smooth min/max across batches |
| [smooth_quant](#smooth_quant-smooth_quant_alpha-and-smooth_quant_folding) | Calibration | Move activation outliers into the weights |
| [reduce_range](#reduce_range) | Calibration | 7-bit weights for CPUs without VNNI |
| [fakequant_calibration](#fakequant_calibration) | Calibration | Calibrate on the already fake-quantized graph |
| [mean, std](#mean-and-std) | Other | Input normalization in `ModelAdapter.forward()` |
| [Keys that Neutrino does not read](#keys-that-neutrino-does-not-read) | Other | `default_bits`, `act_channel_quant`, and legacy keys |

## Layer selection keys

### pattern

**Meaning**: keywords separated by `|` that select the layer types to quantize. The match is a
substring test, not a regular expression. Default: `""`. Used by `quantize()`.

| Keyword | Selects |
|---------|---------|
| `conv` | Regular Conv1d and Conv2d (always selected, even without the keyword) |
| `groups` | Also grouped and depthwise convolutions |
| `linear`, `fc` | `nn.Linear` |
| `lstm`, `gru`, `rnn` | All recurrent layers (any of the three keywords) |
| `attention`, `transformer`, `mha` | `nn.MultiheadAttention` |
| `input` | Keeps the first layer when the first layer is a convolution |
| `output` | Keeps the last layer when the last layer is a Linear |

```yaml
pattern: "conv|groups|linear|input|output"   # all convs incl. depthwise, linears, first and last layer
```

**Impact**:

- More selected layers means more of the network runs in integer arithmetic on the target and
  smaller weights, with more risk of accuracy loss.
- Without `input` and `output`, the first convolution and the last Linear stay in floating point.
  These layers are often the most sensitive: leaving them out protects accuracy, but part of the
  model is not integer. To quantize them at higher precision instead, add `input` and `output` and
  set the [input and output layer bit widths](#input-and-output-layer-bit-widths).
- Without `groups`, depthwise convolutions (MobileNet, EfficientNet) stay in floating point.

**Real-world example**: each example family uses a different `pattern`:

| Model | `pattern` | Why |
|-------|-----------|-----|
| timm MobileNetV2 | `"conv\|linear\|input\|output\|groups"` | `groups` also quantizes the depthwise `blocks.*.conv_dw` layers; `output` keeps the classifier Linear quantized |
| YOLOv8n | `"conv\|linear\|input"` | `output` is left out because the last layers are convolutions, not a Linear; `input` keeps the stem convolution `model.0.conv` quantized |
| tsai models | `"conv\|linear\|lstm\|gru\|rnn\|attention\|input\|output"` | One pattern for FCN, ResNet, LSTM, GRU, and attention models |

Deep dive: [Layer selection and mixed precision](layer-selection.md#pattern-keywords)

### bn_fuse

**Meaning**: folds each BatchNorm into the convolution before it during QAT. The pair becomes one
`QATConv2DBN` or `QATConv1DBN` layer. Default: `false`. Requires `conv` or `groups` in `pattern`.

```yaml
bn_fuse: true   # train on the BatchNorm-folded weight, the weight that is deployed
```

**Impact**:

- The weight quantizer sees the folded weight, which is the weight deployed after export, so the
  trained model matches the exported model more closely. The output of the fused layer is
  quantized too.
- Usually recommended for CNNs with BatchNorm. If accuracy drops sharply, first try
  `bn_fuse: false`, then enable it again once the rest of the configuration works.
- Applies only when the BatchNorm directly follows the convolution in the module tree.

**Real-world example**: every Ultralytics `Conv` block of YOLOv8n is a `Conv2d`, a `BatchNorm2d`,
and a SiLU. With `bn_fuse: true`, `model.0.conv` and `model.0.bn` become one `QATConv2DBN`, and so
on for each block of the backbone, neck, and head. All the example configurations (YOLOv8n, timm,
tsai) set `bn_fuse: true`.

```yaml
bn_fuse: true   # YOLOv8n: model.0.conv + model.0.bn -> one QATConv2DBN layer
```

Deep dive: [Fused convolution and BatchNorm](supported-layers.md#fused-convolution-and-batchnorm)

### skip_modules

**Meaning**: exact PyTorch module paths (from `model.named_modules()`) that are never quantized
during QAT. The same names are added to `nodes_to_exclude` at export. Wins over `pattern` and
`layer_quant_config`. Default: `[]`.

```yaml
skip_modules: ["conv1", "fc"]   # keep the stem convolution and the classifier in floating point
```

**Impact**:

- The listed layers stay in floating point in PyTorch and in the ONNX model: accuracy is
  protected, but the deployment tool must run these layers in floating point.
- Use it for layers that `analyze()` reports as sensitive, or for detection-head layers.

**Real-world example**: the YOLOv8n configurations skip the DFL (Distribution Focal Loss)
convolution of the detection head. Its weights are fixed (`0, 1, ..., 15`) and never trained, so
QAT cannot adapt them, and quantizing fixed parameters in a head hurts accuracy.

```yaml
skip_modules: ['model.22.dfl.conv']   # YOLOv8n: fixed, non-trainable DFL convolution stays in float
```

Deep dive: [Keep sensitive layers in floating point](layer-selection.md#keep-sensitive-layers-in-floating-point)

### include_rnn and include_attention

**Meaning**: `true` or `false` overrides whether `pattern` selects the LSTM, GRU, and RNN layers
(`include_rnn`) or the MultiheadAttention layers (`include_attention`). Default: decided by
`pattern`.

```yaml
pattern: "conv|linear|lstm|attention|input"
include_attention: false   # test the model with attention kept in floating point
```

**Impact**: a quick switch to check whether recurrent or attention layers cause an accuracy drop,
without editing `pattern`.

**Real-world example**: the tsai configuration uses one `pattern` for every model, including
`lstm`. To check whether the LSTM of an `LSTM_FCN` model causes an accuracy drop, keep the shared
`pattern` and turn the recurrent layers off for one run:

```yaml
pattern: "conv|linear|lstm|gru|rnn|attention|input|output"   # shared tsai pattern
include_rnn: false                                           # this run: LSTM stays in float
```

## QAT quantizer keys

### img_size

**Meaning**: size of the dummy input that `quantize()` uses to trace the model: the side length of
a square image, or the sequence length of a time-series model. Default: `320`.

```yaml
img_size: 224   # dummy input 1x3x224x224 for tracing; time series: the sequence length
```

**Impact**:

- `img_size` does not change your training resolution: your `DataLoader` decides that.
- A value that the model cannot accept makes tracing fail, and input and output layers are then
  not detected correctly.
- For images, keep `img_size` greater than or equal to `export_img_size` (a warning is logged
  otherwise). For time series, `img_size` must equal the sequence length.

**Real-world example**:

| Model | `img_size` | Why |
|-------|------------|-----|
| YOLOv8n | `320` | Trained and exported at 320x320 |
| timm ResNet-18, MobileNetV2 | `224` | 224x224 ImageNet resolution |
| tsai models on ECG5000 | `140` | Each sample has 140 time steps |

### method

**Meaning**: quantization method. Only `qat` is supported. Default: `qat`.

```yaml
method: qat   # PTQ is selected by calling ptq_export(), not by this key
```

**Impact**: none in practice. PTQ is not a value of `method`: call `adapter.ptq_export()` instead
of `quantize()` and `export()`.

### qat_checkpoint

**Meaning**: path of a QAT checkpoint (`.pth`). `quantize()` reloads its weights, learned scales,
configuration (`qat_config`), and ONNX mappings. Default: `null`.

```yaml
qat_checkpoint: checkpoints/qat_best.pth   # resume training, or export in a separate process
```

**Impact**:

- The `qat_config` stored in the checkpoint overrides the same keys of your configuration, so the
  QAT layers are rebuilt exactly as trained.
- Export-only keys are not stored in checkpoints: provide them in the configuration used for export.

**Real-world example**: the timm example trains on several GPUs and saves
`output/train/<experiment>/best_model_state_dict.pth`. The export runs later in a separate
process from that checkpoint:

```yaml
qat_checkpoint: output/train/<experiment>/best_model_state_dict.pth   # timm: best QAT epoch
```

Deep dive: [Checkpoints and ONNX mappings](checkpoints-and-mappings.md#resume-training-or-export-from-a-checkpoint)

### wbits

**Meaning**: weight bit width of the QAT quantizers, for every quantized layer without its own
value. Default: `8`.

```yaml
wbits: 4   # 4-bit weights: 2x smaller than 8-bit, needs QAT to keep accuracy
```

**Impact**:

| `wbits` | Typical impact |
|---------|----------------|
| 16 | Close to float accuracy, largest model. Fine-tune in FP32: disable automatic mixed precision (AMP) |
| 8 | Close to float accuracy for most models; PTQ often enough |
| 4 | Weights 2x smaller than 8-bit; usually needs QAT, more epochs, and a lower learning rate |
| 2 | Very aggressive; keep it for selected layers |

Export supports 2, 4, 8, and 16 bits.

**Real-world example**: the examples repository provides W8A8 and W4A8 configurations for
YOLOv8n, the timm classifiers, and the tsai models. The W4A8 configurations train 4-bit weights
with QAT and keep the export keys consistent with the QAT keys:

```yaml
wbits: 4          # YOLOv8n W4A8 regression configuration: 4-bit weights, trained with QAT
abits: 8          # 8-bit activations
w_quant_bits: 4   # export defaults match the QAT bits
a_quant_bits: 8
```

**Measured results**: COCO mAP50-95 (%) of the exported ONNX QDQ models, 320x320 input. QAT: 25
epochs, BatchNorm fusion, per-channel weights, symmetric activations, scale-offset scales; in W4A8,
the first and last layers stay at W8A8.

| Model | FP32 | W8A8 PTQ | W8A8 QAT | W4A8 PTQ | W4A8 QAT |
|-------|------|----------|----------|----------|----------|
| YOLOv8n | 28.5 | 25.5 | 25.4 | 2.7 | 23.7 |
| YOLO11n | 29.2 | 26.4 | 26.1 | 4.0 | 24.1 |

- At 8 bits, PTQ and QAT give similar accuracy: start with a PTQ baseline.
- At 4 bits, PTQ collapses and QAT recovers most of the accuracy: 4-bit weights need QAT.

Start with W8A8 and a PTQ baseline, then move to W4A8 with QAT when you need smaller weights.

Deep dive: [16-bit QAT and AMP](troubleshooting.md#16-bit-qat-and-automatic-mixed-precision-amp)

### abits

**Meaning**: activation bit width of the QAT quantizers, for every quantized layer without its own
value. Default: `8`.

```yaml
abits: 8   # 8-bit activations, the common choice with 4-bit or 8-bit weights
```

**Impact**:

- Activations are usually more sensitive than weights: W4A8 is a common trade-off, while A4 needs
  care.
- 16-bit activations for selected layers recover accuracy at the cost of memory and compute.

**Real-world example**: the sample YOLOv8n configuration uses 16-bit activations globally and
8-bit activations for the first 32 layers (the backbone and the start of the neck). These early
layers have the largest feature maps, so 8-bit activations there save the most activation memory:

```yaml
abits: 16                 # YOLOv8n sample: global W8A16
layer_quant_config:
  model.0.conv:
    abits: 8              # stem convolution: largest feature map, 8-bit activations
```

Fine-tune 16-bit models in FP32: pass `amp=False` to Ultralytics.

### weight_polarity

**Meaning**: `bipolar` (signed integer range, for example `[-128, 127]` at 8 bits) or `unipolar`
(unsigned range, for example `[0, 255]`) for the weights. Default: `bipolar`.

```yaml
weight_polarity: bipolar   # signed weights; keep the default
```

**Impact**: weights are almost always positive and negative, so `unipolar` would clip every
negative weight. Keep `bipolar`.

**Real-world example**: every convolution of YOLOv8n, ResNet-18, and the tsai models has positive
and negative weights, and all the example configurations keep `weight_polarity: bipolar`.

### act_polarity

**Meaning**: `bipolar` (signed range) or `unipolar` (unsigned range) for the activations.
Default: `bipolar`.

```yaml
act_polarity: bipolar   # signed activations; works for any activation function
```

**Impact**:

- `bipolar` works for any activation.
- `unipolar` spends the whole integer range on non-negative values, which gives a finer step for
  activations that are never negative (for example after ReLU), but clips any negative value to 0.

**Real-world example**: YOLOv8n uses the SiLU activation, whose output goes down to about -0.28,
so `unipolar` would clip those negative values. All the example configurations keep `bipolar`.

```yaml
act_polarity: bipolar   # YOLOv8n: SiLU outputs negative values
```

### weight_channel_quant

**Meaning**: `true` gives one weight scale per output channel (per-channel); `false` gives one
scale per weight tensor (per-tensor). Default: `false`.

```yaml
weight_channel_quant: true   # one scale per output channel: better for very different filter ranges
```

**Impact**:

- Per-channel scales usually improve accuracy, especially for depthwise convolutions and at 4 bits,
  where filter ranges differ a lot.
- Per-channel needs more scales in the model and support from the target.
- At export, the per-layer value of `weight_channel_quant` wins over the export key
  [per_channel](#per_channel).

**Real-world example**: MobileNetV2 has depthwise convolutions (`blocks.1.0.conv_dw`, ...) whose
3x3 filters have very different ranges from one channel to the next. The sample MobileNetV2 and
FCN configurations use per-channel weights for training and export:

```yaml
weight_channel_quant: true   # MobileNetV2 sample: one scale per channel of each conv_dw filter
per_channel: true            # same choice for the weights quantized at export
```

### act_symmetric

**Meaning**: `true` uses a symmetric activation quantizer (zero point 0); `false` uses an
asymmetric quantizer with a learned zero point. Default: `true`.

```yaml
act_symmetric: true   # zero point 0: simpler integer arithmetic; required by QMN activations
```

**Impact**:

- Symmetric is simpler for integer hardware and required for QMN activations.
- Asymmetric fits activations that are not centered on zero, at the cost of one more learned
  parameter per quantizer.

**Real-world example**: all the example configurations use `act_symmetric: true`. The QMN samples
(YOLOv8n, MobileNetV2, FCN) require it, because power-of-two scales have no zero point.

```yaml
act_symmetric: true   # YOLOv8n, timm, tsai examples; required by their QMN samples
```

### rnn_unroll

**Meaning**: LSTM, GRU, and RNN only. `false` keeps the native PyTorch kernel with quantized
weights (wrapped mode); `true` replaces the layer with a Python cell-by-cell loop. Default: `false`.

```yaml
rnn_unroll: false   # native cuDNN kernel; required for a reliable ONNX export
```

**Impact**:

- `false` is faster (cuDNN) and exports to ONNX; the output of every layer is quantized.
- `true` is slower, has no per-layer output quantizer, and its ONNX export is limited.

**Real-world example**: the tsai configuration keeps `rnn_unroll: false` for the LSTM, GRU, and
LSTM_FCN models, so they train with the cuDNN kernel and export to ONNX.

```yaml
rnn_unroll: false   # tsai LSTM, GRU, LSTM_FCN: cuDNN kernel and a working ONNX export
```

Deep dive: [LSTM, GRU, and RNN layers](supported-layers.md#lstm-gru-and-rnn-layers)

### quantization_type

**Meaning**: scale format of weights and activations. `scale_offset` allows any float scale;
`qmn` forces power-of-two scales (`2^-n`) with zero point 0 (Qm.n fixed point).
`qmn_rounding` chooses how a learned scale is rounded to a power of two. Default: `scale_offset`
for both, `qmn_rounding: mse`.

```yaml
quantization_type:
  weights: qmn          # power-of-two weight scales
  activations: qmn      # power-of-two activation scales; needs act_symmetric: true and calib_path
  qmn_rounding: mse     # mse (lowest error), nearest, ceil (less clipping), or floor (finer step)
```

**Impact**:

- `qmn` turns every requantization into a bit shift, which suits integer hardware without
  multipliers for rescaling.
- Rounding scales to powers of two usually costs some accuracy. Recover it with
  [qmn_aware_training](#qmn_aware_training) or [qmn_reconstruction](#qmn_reconstruction).
- QMN requires QAT: `ptq_export()` rejects it.

**Real-world example**: the sample YOLOv8n, MobileNetV2, and FCN configurations all target
shift-only integer hardware with QMN weights and activations:

```yaml
quantization_type:     # YOLOv8n, MobileNetV2, and FCN samples
  weights: qmn
  activations: qmn
  qmn_rounding: mse    # applies to tensors without a learned scale (calibrated in ONNX)
```

Deep dive: [QMN quantization](qmn-quantization.md)

### share_activation_scales

**Meaning**: `true` gives one input quantizer to layers that read the very same tensor (same bit
width, sign, and activation quantization type). Default: `false`.

```yaml
share_activation_scales: true   # e.g. box and class branches of a detection head share one scale
```

**Impact**: the ONNX graph quantizes a tensor only once. Without sharing, each reader learns its
own scale and the export must keep one of them; with sharing, training and export agree. Set it for
training and for export.

**Real-world example**: in YOLOv8n, the Detect head (`model.22`) reads three neck feature maps
(the outputs of `model.15`, `model.18`, and `model.21`). Each feature map feeds both the box
branch (`cv2`) and the class branch (`cv3`) of the head. The P3 feature map also feeds the
downsampling convolution of the neck:

| Feature map | Layers that read the same tensor |
|-------------|----------------------------------|
| P3, output of `model.15` | `model.16.conv`, `model.22.cv2.0.0.conv` (box), `model.22.cv3.0.0.conv` (class) |
| P4, output of `model.18` | `model.19.conv`, `model.22.cv2.1.0.conv` (box), `model.22.cv3.1.0.conv` (class) |
| P5, output of `model.21` | `model.22.cv2.2.0.conv` (box), `model.22.cv3.2.0.conv` (class) |

Without sharing, `model.22.cv2.0.0.conv` and `model.22.cv3.0.0.conv` each learn a different input
scale for the same P3 tensor, and the export warns that one reader "will see differently rounded
inputs". With sharing, each group trains one scale (when the bit width, sign, and activation
quantization type of the readers agree):

```yaml
share_activation_scales: true   # YOLOv8n sample: box and class branches of model.22 share one scale per feature map
```

Deep dive: [Share one scale between layers that read the same tensor](qmn-quantization.md#share-one-scale-between-layers-that-read-the-same-tensor)

### qmn_aware_training

**Meaning**: `true` makes QAT use power-of-two scales in the forward pass for every QMN quantizer.
Default: `false`.

```yaml
qmn_aware_training: true   # train with the power-of-two constraint instead of rounding afterwards
```

**Impact**: the weights and the other scales adapt to the power-of-two constraint during training,
so validation during training already shows the QMN accuracy and the export does not change the
model output. Set it for training and for export. Leave `qmn_reconstruction` out with this option.

**Real-world example**: the sample MobileNetV2 and FCN configurations train with power-of-two
scales from the start. The sample YOLOv8n configuration instead trains with free scales and
recovers accuracy after rounding with [qmn_reconstruction](#qmn_reconstruction).

```yaml
qmn_aware_training: true    # MobileNetV2 and FCN samples; the YOLOv8n sample sets false and uses qmn_reconstruction
```

For measured results of `qmn_aware_training` against `qmn_reconstruction`, see
[qmn_reconstruction](#qmn_reconstruction).

Deep dive: [Train with power-of-two scales](qmn-quantization.md#train-with-power-of-two-scales-qmn-aware-training)

### qmn_reconstruction

**Meaning**: after QMN rounding, `apply_qmn()` (called by `export()`) optimizes the weights layer
by layer on the calibration data so that each rounded layer reproduces the unrounded QAT layer.
Default: not set.

```yaml
qmn_reconstruction:
  method: adaquant      # adaround: choose up/down rounding per weight; adaquant: continuous corrections
  iters: 1000           # optimization steps per layer
  batch_size: 32        # calibration samples per step
```

| Field | Meaning | Default |
|-------|---------|---------|
| `method` | `adaround` or `adaquant` | `adaround` |
| `iters` | Optimization steps per layer | `2000` |
| `batch_size` | Calibration samples per step | `32` |
| `lr` | Learning rate (AdaRound: rounding variables; AdaQuant: weight steps) | `0.01` |
| `search_scales` | Try one power of two up or down per QMN scale | `true` for `adaquant`, `false` for `adaround` |
| `skip_layers` | Regular expressions of layer names to leave untouched | `[]` |
| `device` | `auto` uses CUDA when available | `auto` |
| `revert_if_worse` | Restore a layer whose error did not decrease | `true` |
| `cache_on_cpu` | Keep captured layer inputs and outputs on the CPU (less GPU memory) | `false` |

**Impact**: recovers accuracy lost by power-of-two rounding without retraining, at the cost of
export time. Use 256 to 1024 calibration images to reduce overfitting. Conv, Conv+BatchNorm, and
Linear layers are reconstructed.

**Real-world example**: the sample YOLOv8n configuration trains W8A16 QMN with free scales
(`qmn_aware_training: false`), then runs AdaQuant during export to adapt the weights to the
power-of-two grid:

```yaml
qmn_reconstruction:     # YOLOv8n sample
  method: adaquant      # continuous weight and bias corrections
  iters: 1000           # optimization steps per layer
  batch_size: 32        # calibration images per step
  search_scales: true   # each QMN scale may move by one power of two
  device: auto          # CUDA when available
```

**Measured results: rounding after QAT, `qmn_aware_training`, and AdaQuant**. Mixed-precision QMN
(half of the layers W8A8, half W8A16, all with power-of-two scales), 5 epochs of QAT for YOLOv8n
and the classifiers, accuracy of the exported ONNX QDQ model:

| Model and metric | FP32 | Weights | QMN rounding after QAT only | `qmn_aware_training: true` | `qmn_reconstruction` (AdaQuant) |
|------------------|------|---------|-----------------------------|----------------------------|---------------------------------|
| YOLOv8n, COCO mAP50-95 | 28.5 | Per-tensor | 21.6 | 27.0 | 25.1 |
| YOLOv8n, COCO mAP50-95 | 28.5 | Per-channel | 22.9 | 27.2 | 27.2 |
| MobileNetV2, Food-101 top-1 (%) | 84.5 | Per-tensor | | 81.5 | 81.2 |
| MobileNetV2, Food-101 top-1 (%) | 84.5 | Per-channel | | 81.9 | 77.0 |
| EfficientNetV2-B0, Food-101 top-1 (%) | 87.3 | Per-tensor | | 85.3 | 85.2 |
| EfficientNetV2-B0, Food-101 top-1 (%) | 87.3 | Per-channel | | 84.9 | 85.0 |
| FCN, ECG5000 accuracy (%) | 93.2 | Per-tensor | | 93.7 | 94.4 |
| FCN, ECG5000 accuracy (%) | 93.2 | Per-channel | | 93.7 | 93.7 |
| InceptionTime, ECG5000 accuracy (%) | 94.3 | Per-tensor | | 93.6 | 93.1 |
| InceptionTime, ECG5000 accuracy (%) | 94.3 | Per-channel | | 94.5 | 58.4 |

- Rounding learned scales to powers of two after QAT, without recovery, costs YOLOv8n about 5 to 7
  mAP50-95 points. Both `qmn_aware_training` and AdaQuant recover most of it.
- `qmn_aware_training` gives the most consistent results across models. AdaQuant is close in most
  cases, but can lose accuracy on some per-channel models (MobileNetV2, InceptionTime): always
  check the accuracy of the exported model.

Deep dive: [Recover accuracy with AdaRound or AdaQuant](qmn-quantization.md#recover-accuracy-with-adaround-or-adaquant)

### layer_quant_config

**Meaning**: per-layer overrides keyed by PyTorch module path. Each entry sets any of `wbits`,
`abits`, `weight_polarity`, `weight_channel_quant`, `act_polarity`, `act_symmetric`, `rnn_unroll`,
and `quantization_type`. Default: `{}`.

```yaml
layer_quant_config:
  layer2.0.conv1:
    wbits: 4              # this layer only: 4-bit weights
  fc:
    wbits: 8              # keep the classifier at 8 bits
    weight_channel_quant: true
```

**Impact**:

- Mixed precision: spend bits where `analyze()` shows the accuracy loss, save bits elsewhere.
- Every listed layer is quantized, even when `pattern` excludes it. Remove the entry, or add the
  module to `skip_modules`, to keep the layer in floating point.
- `generate_config()` writes one entry for every quantizable layer, ready to edit.

**Real-world example**: two mixed-precision configurations from the examples repository:

```yaml
# YOLOv8n sample: global W8A16; the first 32 layers in execution order are W8A8
wbits: 8
abits: 16
layer_quant_config:
  model.0.conv:            # stem convolution
    wbits: 8
    abits: 8
  model.2.m.0.cv1.conv:    # first bottleneck of the first C2f block
    wbits: 8
    abits: 8
  # ... 30 more entries, up to model.15.cv1.conv
```

```yaml
# tsai FCN sample: global W8A16; the first two convolution blocks are W8A8
wbits: 8
abits: 16
layer_quant_config:
  convblock1.0:            # first Conv1d block
    wbits: 8
    abits: 8
  convblock2.0:            # second Conv1d block
    wbits: 8
    abits: 8
  # convblock3.0 and fc keep the global W8A16
```

Deep dive: [Configure mixed precision](layer-selection.md#configure-mixed-precision)

### Input and output layer bit widths

**Meaning**: `input_layer_wbits`, `input_layer_abits`, `output_layer_wbits`, and
`output_layer_abits` set the bits of the layers at the model inputs and of the layers that produce
the model outputs (for example every final convolution of a YOLO Detect head). Default: `null`
(use the global `wbits` and `abits`).

```yaml
wbits: 4
abits: 8
input_layer_wbits: 8     # first layers keep 8-bit weights
output_layer_wbits: 8    # layers producing the outputs keep 8-bit weights
```

**Impact**: input and output layers are often the most sensitive. 8 bits on these layers with 4
bits elsewhere is a common way to keep accuracy at a small size cost. A `layer_quant_config` entry
of the layer wins over these keys: remove `wbits` and `abits` from a generated entry to let these
keys apply.

**Real-world example**: for a YOLOv8n W4A8 model, the output layers are the six final 1x1
convolutions of the Detect head, which produce the box distributions (`model.22.cv2.0.2`,
`model.22.cv2.1.2`, `model.22.cv2.2.2`) and the class scores (`model.22.cv3.0.2`,
`model.22.cv3.1.2`, `model.22.cv3.2.2`). The input layer is the stem convolution `model.0.conv`.
For timm ResNet-18, the input layer is `conv1` and the output layer is the classifier `fc`.

```yaml
wbits: 4
abits: 8
input_layer_wbits: 8     # YOLOv8n: model.0.conv
output_layer_wbits: 8    # YOLOv8n: the six model.22.cv2.*.2 and model.22.cv3.*.2 convolutions
```

## ONNX mapping file keys

### ONNX mapping file paths

**Meaning**: `onnx_mapping_dir` is the folder of the two mapping files that connect PyTorch modules
to ONNX nodes. `mapping_json_path` and `bitwidth_json_path` set the two files explicitly; they
replace `onnx_mapping_dir` only when both are set. Default: `onnx_mappings`.

```yaml
onnx_mapping_dir: onnx_mappings/resnet18   # one folder per model
```

**Impact**: the PyTorch-to-ONNX names are cached. When you quantize another model in the same
working directory, a shared folder reuses the names of the previous model and gives wrong per-layer
bit widths. Use one folder per model.

**Real-world example**: the Ultralytics regression tests quantize YOLOv8n and YOLOv8s. Both models
have a `model.0.conv`, but the ONNX graphs differ. Separate folders keep each model's mapping:

```yaml
onnx_mapping_dir: onnx_mappings/yolov8n   # YOLOv8s run: onnx_mappings/yolov8s
```

Deep dive: [Checkpoints and ONNX mappings](checkpoints-and-mappings.md)

## Export keys

### export_img_size

**Meaning**: input size of the exported ONNX graph: the side length of a square image, or the
sequence length of a time-series model. Calibration images are resized to this size.
Default: `320`.

```yaml
export_img_size: 224   # the deployed model takes 1x3x224x224
```

**Impact**: sets the input resolution of the deployed model. A smaller size reduces compute on the
target; it can differ from the training size, but accuracy depends on how the model was trained.
For time series, it must equal the sequence length.

**Real-world example**: the YOLOv8n examples train and export at 320x320 instead of the 640x640
default of Ultralytics, which reduces compute on the target. The exported model takes a
`1x3x320x320` input and predicts 2100 boxes (40x40 + 20x20 + 10x10 grid cells).

```yaml
export_img_size: 320   # YOLOv8n: 1x3x320x320 input on the target
```

### w_quant_bits and a_quant_bits

**Meaning**: default weight and activation bits at export, for ONNX tensors without per-layer
settings. Also used in output file names (`model_qat_8W_8A.onnx`). Values: `2`, `4`, `8`, or `16`.
Default: `8`.

```yaml
w_quant_bits: 4   # default export weight bits; match wbits
a_quant_bits: 8   # default export activation bits (Add, Concat, outputs, ...); match abits
```

**Impact**: decides the precision of the tensors that QAT did not train (for example `Add`,
`Concat`, and graph outputs) and of the whole graph in PTQ. See
[Two families of bit widths](#two-families-of-bit-widths).

**Real-world example**: the YOLOv8n W4A8 regression configuration matches the export keys to the
QAT keys. The `Split`, `Add`, and `Concat` operators of the C2f blocks, which QAT does not train,
get 8-bit activations, and the file is named `model_qat_4W_8A.onnx`.

```yaml
wbits: 4            # QAT layers
abits: 8
w_quant_bits: 4     # everything else at export, and the file name
a_quant_bits: 8
```

### calib_path

**Meaning**: folder of calibration data: images (`.jpg`, `.jpeg`, `.png`, `.bmp`) or `.npy` files.
If the folder holds any `.npy` file, NumPy calibration is used. Default: `calib_data/`.

```yaml
calib_path: calib_images/   # 100 to 500 representative samples from the training set
```

**Impact**: calibration sets the range of every tensor without a learned scale. Samples that do not
represent the real inputs give wrong ranges and lower accuracy. More samples give more stable
ranges but a slower export.

**Real-world example**:

| Example | Calibration data in `calib_path` |
|---------|----------------------------------|
| YOLOv8n | 128 COCO training images in `calib_images/` |
| timm classifiers | 128 resized training images in `calib_images/` |
| tsai on ECG5000 | One `calib_data/calib_data.npy` file with 200 samples, shape `(200, 1, 140)` |

Deep dive: [Calibration data](onnx-export.md#calibration-data)

### data_source

**Meaning**: preprocessing of calibration images. `coco` scales pixels to `[0, 1]` only; any other
value (for example `imagenet`) also normalizes with mean and standard deviation. Ignored for `.npy`
data. **No default: always set it.**

```yaml
data_source: imagenet   # [0, 1] then (x - mean) / std; use coco for YOLO models
```

**Impact**: calibration must see the inputs that the model sees in training. A mismatch (for
example `coco` for an ImageNet-normalized classifier) gives wrong ranges and a large accuracy drop.
`export()` and `ptq_export()` fail when the key is missing.

**Real-world example**: Ultralytics trains YOLOv8 on pixels scaled to `[0, 1]` without mean and
standard deviation, while timm classifiers are trained with ImageNet normalization:

| Example | `data_source` | Calibration preprocessing |
|---------|---------------|---------------------------|
| YOLOv8n | `coco` | Pixels scaled to `[0, 1]` |
| timm ResNet-18, MobileNetV2 | `imagenet` | `[0, 1]`, then `(x - mean) / std` |
| tsai on ECG5000 | `ECG5000` | None: `.npy` data is used as is; the name is only a label |

### per_channel

**Meaning**: per-channel weight scales in the ONNX model, for weights without a per-layer
`weight_channel_quant` setting. Default: `true`.

```yaml
per_channel: false   # one scale per weight tensor for weights quantized at export
```

**Impact**: per-channel usually gives better accuracy. Set `false` when the target supports only
per-tensor weights. Layers trained with QAT keep their own `weight_channel_quant`.

**Real-world example**: the W8A8 and W4A8 regression configurations (YOLOv8n, timm) use per-tensor
weights (`per_channel: false`, `weight_channel_quant: false`). The W8A16 QMN samples (YOLOv8n,
MobileNetV2, FCN) use per-channel weights (`per_channel: true`, `weight_channel_quant: true`).

```yaml
per_channel: true   # YOLOv8n, MobileNetV2, and FCN QMN samples
```

### ActivationSymmetric

**Meaning**: symmetric quantization (zero point 0) for activations calibrated at export.
Default: `false`.

```yaml
ActivationSymmetric: true   # zero point 0 for calibrated activations
```

**Impact**: `true` simplifies integer arithmetic on the target; `false` fits activations that are
not centered on zero. With 4-bit activations, `true` can place a `Clip` or `Relu` in front of a
quantizer: load such models with `ort_session_kwargs()`.

**Real-world example**: all the example configurations (YOLOv8n, timm, tsai) set
`ActivationSymmetric: true`, so every activation of the exported model, learned or calibrated, has
a zero point of 0.

```yaml
ActivationSymmetric: true   # YOLOv8n, timm, and tsai examples
```

Deep dive: [Load 4-bit models in ONNX Runtime](onnx-export.md#load-4-bit-models-in-onnx-runtime)

### WeightSymmetric

**Meaning**: symmetric quantization (zero point 0) for weights in the ONNX model. Default: `true`.

```yaml
WeightSymmetric: true   # zero point 0 for weights; required for QMN weights
```

**Impact**: symmetric weights are the norm for integer kernels. Must be `true` with QMN weights.

**Real-world example**: all the example configurations set `WeightSymmetric: true`, as required by
their QMN samples.

### opset_version

**Meaning**: ONNX opset of the QAT export. Default: `17`.

```yaml
opset_version: 17   # use an opset that your deployment tool supports
```

**Impact**: the deployment tool must support the opset. ONNX Runtime 1.20 needs a supported opset
and IR version 10 or lower.

**Real-world example**: the YOLOv8n configurations export with `opset_version: 15`; the timm
regression and tsai configurations use `17`.

### nodes_to_exclude

**Meaning**: ONNX node names kept in floating point at export. `skip_modules` entries are added to
this list. Default: `[]`.

```yaml
nodes_to_exclude:
  - /model.22/dfl/conv/Conv   # DFL convolution of a YOLOv8 head
  - /model.22/dfl/Softmax     # find node names with a viewer such as Netron
```

**Impact**: protects operators without a PyTorch module (for example detection-head operators)
from quantization, at the cost of floating-point operators in the deployed model.

**Real-world example**: at W4A8, the YOLOv8n regression configuration keeps the DFL and
box-decoding part of the head in floating point: 17 ONNX nodes of `model.22` after the output
convolutions. These operators have no learnable weights, so QAT cannot adapt them, and they mix
values in `[0, 1]` with pixel coordinates. An excerpt (node names for the Ultralytics 8.4 graph;
check the names of your graph in Netron):

```yaml
nodes_to_exclude:              # YOLOv8n W4A8 regression configuration (excerpt of 17 nodes)
  - /model.22/Concat
  - /model.22/dfl/Softmax      # DFL: distribution over 16 bins
  - /model.22/dfl/conv/Conv    # DFL: expectation with the fixed weights 0..15
  - /model.22/Sub
  - /model.22/Add_1
  - /model.22/Sigmoid          # class scores
  - /model.22/Concat_2
```

See [Lessons from the field with the YOLOv8 detection head](neutrino-in-action.md#lessons-from-the-field-with-the-yolov8-detection-head)
for why the head is kept in floating point at W4A8.

**Measured results**: YOLOv8n, COCO mAP50-95 (%) of the exported ONNX QDQ model, 320x320 input,
FP32 reference 28.5. The head is the post-processing part of `model.22` that QAT does not train:

| Configuration | Head in FP32 | Head in INT16 | Head in INT8 |
|---------------|-----------------------------------|---------------|--------------|
| W4A8 | 23.7 | 23.4 | 19.3 |
| W8A8 | 27.1 | | 24.6 |

Keeping the head in floating point saves about 4 mAP50-95 points at W4A8 and about 2.5 points at
W8A8.

Deep dive: [Exclude nodes from quantization](onnx-export.md#exclude-nodes-from-quantization)

### op_types_to_quantize

**Meaning**: list of ONNX operator types to quantize; `null` quantizes every operator type found in
the graph. Default: `null`.

```yaml
op_types_to_quantize: ["Conv", "Gemm", "MatMul"]   # quantize only these operator types
```

**Impact**: restricting the list keeps the other operators (for example `Add`, `Concat`,
`Sigmoid`) in floating point: easier on accuracy, less integer coverage on the target.

**Real-world example**: the example configurations keep `op_types_to_quantize: null` and exclude
nodes by name instead. To quickly test whether the non-convolution operators of a YOLOv8n graph
cause an accuracy drop, quantize only the convolutions for one export:

```yaml
op_types_to_quantize: ["Conv"]   # test run: Add, Concat, Sigmoid, Softmax, ... stay in float
```

## Calibration tuning keys

These keys are forwarded to ONNX Runtime `quantize_static`.

### calibrate_method

**Meaning**: how calibration chooses the range of each tensor. Default: `MinMax`.

```yaml
calibrate_method: Entropy   # MinMax, Entropy, Percentile, or Distribution (experimental)
```

| Value | Range | Impact |
|-------|-------|--------|
| `MinMax` | Observed minimum and maximum | Fast; a few outliers widen the range and coarsen the step |
| `Entropy` | KL-divergence-based range | Clips rare outliers; often better for activations with long tails |
| `Percentile` | Clips the extreme percentiles | Similar goal to `Entropy` |
| `Distribution` | Experimental | Use for experiments only |

**Real-world example**: all the example configurations use `MinMax`. Try `Entropy` or `Percentile`
when a few very large activations stretch the range of a calibrated tensor, for example the
`Concat` outputs of a detection head. `analyze()` reports the minimum and maximum of every layer in
`range` and flags unusually large ranges with `range_outlier`.

```yaml
calibrate_method: MinMax   # YOLOv8n, timm, and tsai examples
```

### calib_moving_average and calib_moving_average_constant

**Meaning**: `calib_moving_average: true` averages the min and max across calibration batches
instead of keeping the extremes (`MinMax` only). `calib_moving_average_constant` (0 to 1, default
`0.01`) is the smoothing constant. Default: `false`.

```yaml
calib_moving_average: true             # average min/max across batches instead of the extremes
calib_moving_average_constant: 0.01    # smoothing constant
```

**Impact**: reduces the effect of a few extreme samples on the range.

**Real-world example**: the example configurations keep `calib_moving_average: false`. Consider it
when a few calibration images are unusual (for example very bright or very dark COCO images) and
the calibrated ranges change a lot between runs with different calibration subsets.

### smooth_quant, smooth_quant_alpha, and smooth_quant_folding

**Meaning**: `smooth_quant: true` enables SmoothQuant, which moves activation outliers into the
weights. `smooth_quant_alpha` (0 to 1, default `0.5`) is the migration strength.
`smooth_quant_folding` (default `true`) folds the scales into the preceding operators.

```yaml
smooth_quant: true          # move activation outliers into the weights
smooth_quant_alpha: 0.5     # migration strength: higher moves more into the weights
smooth_quant_folding: true  # fold the SmoothQuant scales into preceding operators
```

**Impact**: helps models with large activation outliers (for example attention). Not compatible
with QMN, 2-bit, or 16-bit export.

**Real-world example**: the example configurations keep `smooth_quant: false`. The QMN samples
(YOLOv8n, MobileNetV2, FCN) cannot use it at all. Consider it for transformer blocks built on
`nn.MultiheadAttention` when `analyze()` shows low SQNR at the inputs of the projection layers.

### reduce_range

**Meaning**: 7-bit weights for CPUs without VNNI instructions. PTQ only. Default: `false`.

```yaml
reduce_range: false   # keep false for QAT and QMN
```

**Impact**: avoids integer saturation on x86 CPUs without VNNI, at the cost of weight precision.
Only relevant for that kind of CPU inference.

**Real-world example**: the examples target edge devices such as STM32N6, not x86 CPUs, so every
example configuration keeps `reduce_range: false`.

### fakequant_calibration

**Meaning**: QAT export only. `true` calibrates the tensors without a learned scale on a graph where
the learned layers already apply their QAT scales. Default: `false` (forced on for QMN activations).

```yaml
fakequant_calibration: true   # calibrate Add, Concat, and outputs on the quantized graph
```

**Impact**: the calibrated ranges match what the quantized model really produces. Try it when the
ONNX model is less accurate than the QAT model in PyTorch.

**Real-world example**: in YOLOv8n, the `Split`, `Add`, and `Concat` operators of the C2f blocks
have no learned scale and are calibrated at export. When the exported model is clearly less
accurate than the QAT model in PyTorch, `fakequant_calibration: true` is worth a try: these tensors
are then calibrated on the outputs of the quantized layers. The QMN samples (YOLOv8n, MobileNetV2,
FCN) always use it, because it is forced on for QMN activations.

```yaml
fakequant_calibration: true   # YOLOv8n: calibrate C2f Add/Concat on the quantized backbone outputs
```

## Other keys

### mean and std

**Meaning**: when both are set, `ModelAdapter.forward()` normalizes 4D image inputs before calling
the model. They are different from the `mean` and `std` arguments of `export()`, which set the
calibration normalization.

```yaml
mean: [0.485, 0.456, 0.406]   # used by adapter(x) only
std: [0.229, 0.224, 0.225]
```

**Impact**: only affects calls through the adapter. Pass `mean` and `std` to `export()` and
`apply_qmn()` for calibration.

**Real-world example**: the timm examples pass the ImageNet values to `export()`, because timm
classifiers are trained with ImageNet normalization. The YOLOv8n examples pass none, because
Ultralytics models take pixels in `[0, 1]` (`data_source: coco`).

```python
adapter.export(model=qat_model, output_path="exports/resnet18.onnx",
               mean=[0.485, 0.456, 0.406],   # timm ResNet-18: ImageNet mean
               std=[0.229, 0.224, 0.225])    # timm ResNet-18: ImageNet standard deviation
```

### Keys that Neutrino does not read

| Key | Status |
|-----|--------|
| `default_bits` | Read only by some example scripts |
| `act_channel_quant` | Ignored: activation quantization is always per-tensor |
| `weight_quantizer`, `act_quantizer` | Appear in older example files; not read by Neutrino 2.0.0 |

## Which keys to change for your goal

| Goal | Keys to change first | Real-world example |
|------|----------------------|--------------------|
| Higher accuracy | `bn_fuse`, `weight_channel_quant`, input and output layer bit widths, `skip_modules`, `fakequant_calibration`, `calibrate_method` | YOLOv8n: `skip_modules: ['model.22.dfl.conv']` keeps the fixed DFL convolution in float |
| Smaller model | `wbits: 4`, `layer_quant_config` with 2 or 4 bits on robust layers, `w_quant_bits` | YOLOv8n and timm W4A8 configurations: 4-bit weights trained with QAT, half the weight size of W8A8 |
| More of the model in integer | `pattern` with `groups`, `input`, and `output`; fewer `skip_modules` and `nodes_to_exclude` | MobileNetV2: `groups` quantizes the depthwise `blocks.*.conv_dw` layers |
| Shift-only integer hardware | `quantization_type: qmn`, `act_symmetric: true`, `qmn_aware_training` or `qmn_reconstruction` | YOLOv8n sample: W8A16 QMN with AdaQuant reconstruction |
| Detection heads | `nodes_to_exclude`, `output_layer_wbits`, `share_activation_scales`, `data_source: coco` | YOLOv8n: `cv2` and `cv3` branches of `model.22` share one input scale per feature map |
| Time-series models | `pattern` with `lstm` or `attention`, `rnn_unroll: false`, `.npy` in `calib_path`, `img_size` = sequence length | tsai on ECG5000: one shared `pattern`, `rnn_unroll: false`, and `calib_data.npy` with 140-step samples |

## Related pages

- [Configuration reference](configuration.md): types, defaults, and validation rules.
- [Layer selection and mixed precision](layer-selection.md)
- [ONNX export and calibration](onnx-export.md)
- [QMN quantization](qmn-quantization.md)
- [Neutrino in action](neutrino-in-action.md)
