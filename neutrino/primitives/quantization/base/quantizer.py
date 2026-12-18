###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################


from neutrino.core.optimus import (
    Optimus, OptimusExecutor, OptimusApplicator, ABOptimusApplicator,
    OptimusOperation, NoneOperation, LayerOperator, OptimusSimpleGenerator
)
from neutrino.utils import get_logger


logger = get_logger(__name__)


class LayerwiseQuantizationGenerator(OptimusSimpleGenerator):
    """Generate quantization operators with exact-name configuration overrides."""

    def __init__(self, layer_getter, operation, global_params, layer_params):
        super().__init__(layer_getter, operation)
        self.global_params = global_params
        self.layer_params = layer_params

    def generate(self, model):
        named_layers = self.layer_getter.get_named_from_model(model)
        # Layers listed in layer_quant_config are quantized even if 'pattern' excludes them.
        skip_modules = set(getattr(self.layer_getter, 'skip_modules', None) or ())
        selected = {name for name, _ in named_layers}
        forced = set(self.layer_params) - selected - skip_modules
        if forced:
            logger.info(f"Quantizing layers listed in layer_quant_config but excluded by pattern: {sorted(forced)}")
            named_layers = [(name, layer) for name, layer in model.named_modules()
                            if name in selected or name in forced]
        operators = []
        for layer_name, layer in named_layers:
            params = self.global_params.copy()
            params.update(self.layer_params.get(layer_name, {}))
            operation = QuantizationOperation(**params)
            operators.append(operation.make_layer_operator(layer))
        return operators


class QuantizationOperation(OptimusOperation):
    """
    Operation which replaces a Conv2D layer with a quantized layer

    Only applies to Conv2D layers
    """
    # note olivier-dl: to not break custom config quant plan I preserved the key 'method' instead of 'name'
    DEFAULT_PARAMS_MAP = {
        'qat_2': {
            'method': 'qat',
            'wbits': 2, 'weight_polarity': 'bipolar', 'weight_quantizer': 'sym',
            'weight_channel_quant': False,
            'abits': 2, 'act_polarity': 'unipolar', 'act_quantizer': 'sym',
            'act_channel_quant': False},
        'qat_2_1': {
            'method': 'qat',
            'wbits': 2, 'weight_polarity': 'bipolar', 'weight_quantizer': 'sym',
            'weight_channel_quant': False,
            'abits': 1, 'act_polarity': 'unipolar', 'act_quantizer': 'sym',
            'act_channel_quant': False},
        'qat_4': {
            'method': 'qat',
            'wbits': 4, 'weight_polarity': 'bipolar', 'weight_quantizer': 'sym',
            'weight_channel_quant': False,
            'abits': 4, 'act_polarity': 'unipolar', 'act_quantizer': 'sym',
            'act_channel_quant': False},
        'qat_8': {
            'method': 'qat',
            'wbits': 8, 'weight_polarity': 'bipolar', 'weight_quantizer': 'sym',
            'weight_channel_quant': False,
            'abits': 8, 'act_polarity': 'bipolar', 'act_quantizer': 'sym',
            'act_channel_quant': False},

        'qat_2_8': {
            'method': 'qat',
            'wbits': 2, 'weight_polarity': 'bipolar', 'weight_quantizer': 'sym',
            'weight_channel_quant': False,
            'abits': 8, 'act_polarity': 'unipolar', 'act_quantizer': 'sym',
            'act_channel_quant': False},

        'qat_4_8': {
            'method': 'qat',
            'wbits': 4, 'weight_polarity': 'bipolar', 'weight_quantizer': 'sym',
            'weight_channel_quant': False,
            'abits': 8, 'act_polarity': 'bipolar', 'act_quantizer': 'sym',
            'act_channel_quant': False},  # changed the act_polarity to bipolar, channel_quant = True

        'qat_8_2': {
            'method': 'qat',
            'wbits': 8, 'weight_polarity': 'bipolar', 'weight_quantizer': 'sym',
            'weight_channel_quant': False,
            'abits': 2, 'act_polarity': 'unipolar', 'act_quantizer': 'sym',
            'act_channel_quant': False},

        'qat_8_4': {
            'method': 'qat',
            'wbits': 8, 'weight_polarity': 'bipolar', 'weight_quantizer': 'sym',
            'weight_channel_quant': False,
            'abits': 4, 'act_polarity': 'unipolar', 'act_quantizer': 'sym',
            'act_channel_quant': False},

        'qat_4_2': {
            'method': 'qat',
            'wbits': 4, 'weight_polarity': 'bipolar', 'weight_quantizer': 'sym',
            'weight_channel_quant': False,
            'abits': 2, 'act_polarity': 'unipolar', 'act_quantizer': 'sym',
            'act_channel_quant': False},

        'qat_2_4': {
            'method': 'qat',
            'wbits': 2, 'weight_polarity': 'bipolar', 'weight_quantizer': 'sym',
            'weight_channel_quant': False,
            'abits': 4, 'act_polarity': 'unipolar', 'act_quantizer': 'sym',
            'act_channel_quant': False},

    }

    def __init__(self, method, wbits, abits=None, **kwargs):
        super().__init__(method)
        self.wbits = wbits
        self.abits = wbits if abits is None else abits
        self.extra_q_params = kwargs

    @property
    def q_params(self):
        rval = self.extra_q_params.copy()
        rval['wbits'] = self.wbits
        rval['abits'] = self.abits
        return rval

    def make_layer_operator(self, layer):
        if self.name not in Optimus.primitives():
            raise RuntimeError('{} primitive not registered in Optimus'.format(self.name))
        #if self.name == 'qat' and not isinstance(layer, _ConvNd):
        #    raise RuntimeError("qat only defined on Conv2d layers")
        return LayerOperator(layer, self.name, self.q_params)

    def to_dict(self):
        rval = self.q_params
        rval['method'] = self.name
        return rval


class BaseQuantizer(OptimusApplicator):
    """
    Applicator expecting its operations to be of type :class:`QuantizationOperation`.
    """
    def quantize(self, *args, **kwargs):
        return self.apply(*args, **kwargs)

    def _log_operations(self, operations):
        return log_op(operations)

    def lazy_quantize(self, model, methods=None, q_params=None, lgetter=None, fine_tuner=None, verbose=False):
        layers = lgetter.get_from_model(model) if lgetter is not None else self.get_layers(model)
        operators = self.optimus_generator.generate_layer_operators(layers)

        methods = self.get_operator_names(operators) if methods is None else methods
        q_params = self.get_op_params(operators, 'params') if q_params is None else q_params
        return quantize(self.optimus_executor.optimus, model, methods, q_params, layers,
                        fine_tuner=fine_tuner, verbose=verbose)

class Quantizer(BaseQuantizer):
    """
    This class quantizes conv2D layers of a model with uniform quantization parameters.

    :param q_params (dict): keyword arguments to quantization primitive

    Quantizes all layers returned by the ``layer_getter`` with params ``q_params``.
    The bins concept has been removed for simplicity.

    .. note:: Quantizer only supports Conv2D layers
    """
    def __init__(self, optimus, layer_getter=None):
        optimus_generator = self.build_generator(layer_getter)
        super().__init__(optimus, optimus_generator)

    @staticmethod
    def build_generator(layer_getter, q_params=None):
        # Apply quantization operation to all Conv2D layers
        if q_params is None:
            operation = NoneOperation()
        else:
            # Make sure to actually create the QuantizationOperation with the parameters
            operation = QuantizationOperation(**q_params)

        # Create a simple generator that applies the operation to all layers
        return OptimusSimpleGenerator(layer_getter, operation)


class ABQuantizer(BaseQuantizer, ABOptimusApplicator):
    """
    Simplified quantizer that applies uniform quantization to all layers.
    The bins and pivot-based positioning has been removed.
    """
    def __init__(self, optimus, layer_getter=None, optimus_generator=None, **q_params):
        # Create operation from quantization parameters

        if optimus_generator is not None:
            generator = optimus_generator
        elif q_params is None:
            operation = NoneOperation()
            generator = self.make_generator(operation=operation, layer_getter=layer_getter)
        else:
            # Make sure to actually create the QuantizationOperation with the parameters
            operation = QuantizationOperation(**q_params)
            generator = self.make_generator(operation=operation, layer_getter=layer_getter)
        super().__init__(optimus, generator)

def quantize(optimus, model, methods, q_params, layers, fine_tuner=None, verbose=False, op_cls=QuantizationOperation):
    """
    Quantize a model with all methods defined already, bypassing the `quantizer` object.
    This is used as an internal tool to quickly modify models with more fine grained control.
    ``methods``, ``q_params``, ``layers`` are all lists of same length
    """
    def _make_operator(l, m, qp):
        if m is None:
            return NoneOperation().make_layer_operator(l)
        return op_cls.make_from_args(l, m, **qp)

    executor = OptimusExecutor(optimus)
    if not (len(layers) == len(q_params) and len(layers) == len(methods)):
        raise RuntimeError('Lists of layers, q_params should be of equal length')

    operators = []
    for l, m, qp in zip(layers, methods, q_params):
        operators.append(_make_operator(l, m, qp))
    if verbose:
        log_op(operators)

    quantized_model = executor.execute(model, operators, fine_tuner)
    return quantized_model


def log_op(operations):
    logger.debug('Methods {}'.format(BaseQuantizer.get_op_params(operations, 'name')))
    logger.debug('Params {}'.format(BaseQuantizer.get_op_params(operations, 'params')))
