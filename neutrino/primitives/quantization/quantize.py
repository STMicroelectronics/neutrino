###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################


import torch

from neutrino.core.transformation import ModelTransformer
from neutrino.core.optimus import Optimus
from neutrino.graph.lgetter import LayersGetter

from neutrino.utils import update_dict_matching_keys, ExecutionStatus, get_logger

from neutrino.primitives.quantization.qmn import resolve_quantization_type
from neutrino.primitives.quantization.base.quantizer import (
    ABQuantizer,
    LayerwiseQuantizationGenerator,
    QuantizationOperation,
)

logger = get_logger(__name__)


class ModelQuantize:

    default_layergetter_params=dict(
        pattern='',
        skip_modules=None,
    )
    default_quant_config = dict(
        method='qat',
        wbits=8,
        weight_polarity='bipolar',
        # weight_quantizer='sym',
        weight_channel_quant=False,
        abits=8,
        act_symmetric=True,
        act_polarity='bipolar',
        # act_quantizer='sym',
        # act_channel_quant=False,
        rnn_unroll=False,
        quantization_type={
            'weights': 'scale_offset',
            'activations': 'scale_offset',
            'qmn_rounding': 'mse',
        },
    )
    layer_override_keys = frozenset(default_quant_config)
    quantizable_types = (
        torch.nn.Conv1d,
        torch.nn.Conv2d,
        torch.nn.Linear,
        torch.nn.LSTM,
        torch.nn.GRU,
        torch.nn.RNN,
        torch.nn.MultiheadAttention,
    )
    layer_value_validators = {
        'wbits': lambda value: isinstance(value, int) and not isinstance(value, bool) and value > 0,
        'abits': lambda value: isinstance(value, int) and not isinstance(value, bool) and value > 0,
        'weight_polarity': lambda value: value in ('bipolar', 'unipolar'),
        'weight_channel_quant': lambda value: isinstance(value, bool),
        'act_polarity': lambda value: value in ('bipolar', 'unipolar'),
        'act_symmetric': lambda value: isinstance(value, bool),
        'rnn_unroll': lambda value: isinstance(value, bool),
    }

    def __init__(self, model, model_args, target_metric, target_fn, config, model_transformer=None):
        self.model = model
        self.model_args = model_args
        self.target_metric = target_metric
        self.target_fn = target_fn
        self.config = config

        # setup config
        self.layergetter_config = self.default_layergetter_params.copy()
        self.quant_config = self.default_quant_config.copy()
        self.quant_config['quantization_type'] = self.validate_quantization_type(
            config.get('quantization_type', {})
        )

        update_dict_matching_keys(self.quant_config, config)
        update_dict_matching_keys(self.layergetter_config, config)

        self.layer_quant_config = self.validate_layer_quant_config(
            self.model,
            config.get('layer_quant_config', {}),
            self.quant_config['method'],
        )
        self.validate_qmn_compatibility(self.quant_config, self.layer_quant_config)


        if model_transformer is None:
            model_transformer = ModelTransformer(self.model, self.model_args, inplace=True)
        self.model_transformer = model_transformer
        self.optimus = Optimus(self.model_transformer, config=config)

    @classmethod
    def validate_quantization_type(cls, value, defaults=None, context='quantization_type'):
        if not isinstance(value, dict):
            raise TypeError(f"{context} must be a dictionary")
        allowed = {'weights': ('qmn', 'scale_offset'), 'activations': ('qmn', 'scale_offset')}
        unknown = set(value) - allowed.keys()
        unknown.discard('qmn_rounding')
        if unknown:
            raise ValueError(f"Unsupported {context} keys: {sorted(unknown)}")
        for key, kind in value.items():
            if key == 'qmn_rounding':
                cls.validate_qmn_rounding(kind, context=f"{context}.qmn_rounding")
            elif kind not in allowed[key]:
                raise ValueError(
                    f"Invalid {context}.{key}: {kind!r}; expected one of {allowed[key]}"
                )
        return {
            **(cls.default_quant_config['quantization_type'] if defaults is None else defaults),
            **value,
        }

    @staticmethod
    def validate_qmn_rounding(value, context='qmn_rounding'):
        allowed = ('mse', 'nearest', 'ceil', 'floor')
        if value not in allowed:
            raise ValueError(f"Invalid {context}: {value!r}; expected one of {allowed}")
        return value

    @classmethod
    def validate_qmn_compatibility(cls, config, layer_quant_config=None):
        """QMN activations have a zero point of 0, so they cannot use the asymmetric quantizer."""
        global_type = cls.validate_quantization_type(config.get('quantization_type') or {})
        global_symmetric = config.get('act_symmetric', cls.default_quant_config['act_symmetric'])
        layers = [(None, {})] + list((layer_quant_config or {}).items())
        for name, entry in layers:
            entry = entry or {}
            qtype = resolve_quantization_type(global_type, layer_quant_config, name) if name else global_type
            symmetric = entry.get('act_symmetric', global_symmetric)
            if qtype.get('activations') == 'qmn' and not symmetric:
                where = f"layer_quant_config.{name}" if name else 'global config'
                raise ValueError(f"{where}: quantization_type.activations = qmn requires act_symmetric = true "
                                 f"(QMN has no zero point)")

    @classmethod
    def validate_layer_quant_config(cls, model, layer_quant_config, quant_method='qat'):
        if layer_quant_config is None:
            layer_quant_config = {}
        if not isinstance(layer_quant_config, dict):
            raise TypeError("layer_quant_config must be a dictionary of module names to dictionaries")

        modules = dict(model.named_modules())
        for layer_name, override in layer_quant_config.items():
            if layer_name not in modules:
                raise ValueError(f"Unknown layer_quant_config module: '{layer_name}'")
            if not isinstance(override, dict):
                raise TypeError(f"Configuration for '{layer_name}' must be a dictionary")
            if not isinstance(modules[layer_name], cls.quantizable_types):
                raise ValueError(f"Layer '{layer_name}' is not quantizable by Neutrino")
            unknown = set(override) - cls.layer_override_keys
            if unknown:
                raise ValueError(
                    f"Unsupported layer_quant_config keys for '{layer_name}': {sorted(unknown)}"
                )
            if 'method' in override and override['method'] != quant_method:
                raise ValueError("Per-layer method overrides are not supported")
            for key, value in override.items():
                if key == 'quantization_type':
                    cls.validate_quantization_type(
                        value, context=f"layer_quant_config.{layer_name}.quantization_type"
                    )
                validator = cls.layer_value_validators.get(key)
                if validator is not None and not validator(value):
                    raise ValueError(
                        f"Invalid layer_quant_config value for '{layer_name}.{key}': {value!r}"
                    )
        return layer_quant_config

    def get_layer_getter(self):
        layergetter_config = self.layergetter_config.copy()

        pattern = layergetter_config.pop('pattern', '')
        skip_modules = layergetter_config.pop('skip_modules', [])

        # Use only pattern and skip_modules; pass config and args to preserve bn_fuse and other model args
        layer_getter = LayersGetter.factory(
            pattern=pattern,
            skip_modules=skip_modules,
            quant_config=self.config,
            model_args=self.model_args
        )
        return layer_getter


    def quantize_model(self, fine_tuner=None, dryrun=False):
        layer_getter = self.get_layer_getter()
        # Quantization types are config metadata, not parameters of the current QAT backend.
        quant_config = {
            key: value for key, value in self.quant_config.items()
            if key != 'quantization_type'
        }
        layer_quant_config = {
            name: {
                key: value for key, value in params.items()
                if key != 'quantization_type'
            }
            for name, params in self.layer_quant_config.items()
        }
        if self.layer_quant_config:
            generator = LayerwiseQuantizationGenerator(
                layer_getter,
                QuantizationOperation(**quant_config),
                quant_config,
                layer_quant_config,
            )
            quantizer = ABQuantizer(self.optimus, optimus_generator=generator)
        else:
            quantizer = ABQuantizer(self.optimus, layer_getter=layer_getter, **quant_config)
        quantizer.quantize(self.model, fine_tuner=fine_tuner, dryrun=dryrun)
        return self.model, ExecutionStatus.SUCCESS

    def export_changelog(self, changelog_path):
        self.model_transformer.export_changelog(changelog_path)

    def load_changelog(self, changelog_path):
        return self.model_transformer.load_changelog(changelog_path)
