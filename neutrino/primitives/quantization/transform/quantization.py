###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

from abc import ABC, abstractmethod
from collections.abc import Iterable
from copy import deepcopy

import numpy as np
import torch

from neutrino.core.optimus import Optimus
from neutrino.primitives.quantization.algorithms import (
    # Conv2D
    QATConv2DBN,
    QATConv2D,
    # Conv1D
    QATConv1DBN,
    QATConv1D,
    # Linear
    QATLinear,
    # RNN
    QATLSTM,
    QATGRU,
    QATRNN,
    # Attention
    QATMultiheadAttention,
)

from neutrino.utils import get_logger

logger = get_logger(__name__)


def register(cls):
    """
    Class decorator that registers the primitive as an optimus operator.
    """
    if cls.NAME is NotImplemented:
        raise TypeError
    Optimus.register_primitive(cls)
    return cls


def get_layer_size(layer):
    if isinstance(layer, Iterable):
        sizes = [get_layer_size(l) for l in layer]
        if sizes:
            return sum(sizes)
    bias_size = np.prod(layer.bias.shape) if layer.bias is not None else 0
    return np.prod(layer.weight.shape) + bias_size


class Primitive(ABC):
    """
    A primitive is an operation changing a layer or a set of layers
    The transform can be quite arbitrary, from simply modifying the weights
    to returning a complete new set of layers.
    """

    NAME = NotImplemented

    def __init__(self, dryrun=False):
        self.dryrun = dryrun

    def estimate_size(self, layer):
        """
        Returns the size of the new layer(s) by performing the primitive.
        A deepcopy is necessary to
        protect against unwillingly transforming the layer when fetching for size.

        If possible, a Primitive should estimate the size using less heavy computation instead.
        """
        logger.info("No 'estimate_size' implementation found,"
              f" performing {type(self).__name__} just to fetch size")
        layer = deepcopy(layer)
        return get_layer_size(self.transform_layer(layer)[0])

    def transform_layer(self, layer, bn_layer=None):
        """
        Returns the newly constructed layer or :class:`LayerGroup` after applying the primitive.
        Always return a 2-tuple (layer, :class:`PrimitiveModelSideEffect` or None).
        """

        rval = self._transform_layer(layer, bn_layer)
        if isinstance(rval, tuple) and len(rval) == 2 and isinstance(rval[1], PrimitiveModelSideEffect):
            return rval[0], rval[1]
        return rval, None

    @abstractmethod
    def _transform_layer(self, layer, bn_layer=None):
        """
        Returns the newly constructed layer or LayerGroup after applying the primitive.
        Optionally can return a second element if a model side-effect results from this primitive
        """

    @classmethod
    def _operator_factory(cls, *args, **kwargs):
        _ = args
        return kwargs.copy()

    @classmethod
    def operator_factory(cls, *args, **kwargs):
        """
        Returns the 2-tup (name, params) in order to create a :class:`LayerOperator` corresponding to this primitive.
        The goal is NOT to copy paste everything in the primitive.__init__ constructor. It is perfectly fine to have
        a lazy implementation here and by default kwargs are simply taken as op_params. The convention should be to
        expose only what is really mandatory for the primitive (like bits for quantization).
        """
        op_params = cls._operator_factory(*args, **kwargs)
        return cls.NAME, op_params


class PrimitiveModelSideEffect(ABC):
    """
    Indicates a model wide change that needs to be resolved after the application of some primitive. Since a
    :class:`Primitive` is only defined on a layer, it has to delegate this modification at the time of a
    :class:`Optimus` execution (where it has access to the model's instance).
    """
    def __init__(self, primitive):
        self.primitive = primitive

    @abstractmethod
    def resolve(self, model_transformer):
        """
        Resolve the primitive's side-effect on the model. Typically this will mean propagating the changes
        induced by this primitive to other layers (ex.: :class:`ChannelPruning`).
        """


class Quantization(Primitive):
    """
    Base class expressing quantization operators. Almost only useful for general `isinstance` checks.
    """
    def __init__(self, wbits, abits, **kwargs):
        super().__init__(**kwargs)
        self.wbits = wbits
        self.abits = abits

    # pylint: disable=W0221
    @classmethod
    def _operator_factory(cls, wbits, abits, **kwargs):
        params = super()._operator_factory(**kwargs)
        params['wbits'] = wbits
        params['abits'] = abits
        return params


@register
class QAT(Quantization):
    """
    Performs QAT type of quantization. Implementation is in concrete framework

    :param wbits (int): bits for weights
    :param abits (int): bits for activations
    :param polarity (str): whether weights are quantized to pos and neg values (bipolar) or all pos (unipolar)
    :param channel_quant (bool): if True, learn an independent scaling factor for each weight channel
    :param act_polarity (str): whether activations (input to conv) are quantized to pos and neg values \
      (bipolar) or all pos (unipolar)
    """
    NAME = 'qat'

    def __init__(self, *args, weight_polarity, weight_channel_quant=False, act_symmetric=True, act_polarity='bipolar', rnn_unroll=False, **kwargs):
        assert act_polarity in ('bipolar', 'unipolar')
        super().__init__(*args, **kwargs)
        self.weight_polarity = weight_polarity
        self.weight_channel_quant = weight_channel_quant
        self.act_polarity = act_polarity
        self.act_symmetric = act_symmetric
        self.rnn_unroll = rnn_unroll

    def _transform_layer(self, layer, bn_layer=None):

        act_bipolar = self.act_polarity == 'bipolar'
        # pylint: disable=line-too-long
        logger.debug('Quantizing {} with: wbits={}, abits={}, weight_polarity={}, weight_channelwise={}, act_bipolar={}'.format(
            layer, self.wbits, self.abits, self.weight_polarity, self.weight_channel_quant, act_bipolar))

        # ----------------------------------------------------------------
        # Conv + BN fused path
        # ----------------------------------------------------------------
        if bn_layer is not None:
            if isinstance(layer, torch.nn.Conv1d):
                new_layer = QATConv1DBN(layer,
                                        bn_layer,
                                        self.wbits,
                                        self.abits,
                                        self.act_symmetric,
                                        self.weight_polarity,
                                        self.weight_channel_quant,
                                        act_bipolar)
            else:
                new_layer = QATConv2DBN(layer,
                                        bn_layer,
                                        self.wbits,
                                        self.abits,
                                        self.act_symmetric,
                                        self.weight_polarity,
                                        self.weight_channel_quant,
                                        act_bipolar)
            return new_layer

        # ----------------------------------------------------------------
        # Standalone layer path
        # ----------------------------------------------------------------

        # Linear layers
        if isinstance(layer, torch.nn.Linear):
            new_layer = QATLinear(layer,
                                  self.wbits,
                                  self.abits,
                                  self.act_symmetric,
                                  self.weight_polarity,
                                  self.weight_channel_quant,
                                  act_bipolar)

        # Conv1d layers
        elif isinstance(layer, torch.nn.Conv1d):
            new_layer = QATConv1D(layer,
                                  self.wbits,
                                  self.abits,
                                  self.act_symmetric,
                                  self.weight_polarity,
                                  self.weight_channel_quant,
                                  act_bipolar)

        # Conv2d layers
        elif isinstance(layer, torch.nn.Conv2d):
            new_layer = QATConv2D(layer,
                                  self.wbits,
                                  self.abits,
                                  self.act_symmetric,
                                  self.weight_polarity,
                                  self.weight_channel_quant,
                                  act_bipolar)

        # LSTM layers
        elif isinstance(layer, torch.nn.LSTM):
            logger.debug('Quantizing LSTM layer (unroll=%s): %s', self.rnn_unroll, layer)
            new_layer = QATLSTM(layer,
                                self.wbits,
                                self.abits,
                                self.act_symmetric,
                                self.weight_polarity,
                                self.weight_channel_quant,
                                act_bipolar,
                                unroll=self.rnn_unroll)

        # GRU layers
        elif isinstance(layer, torch.nn.GRU):
            logger.debug('Quantizing GRU layer (unroll=%s): %s', self.rnn_unroll, layer)
            new_layer = QATGRU(layer,
                               self.wbits,
                               self.abits,
                               self.act_symmetric,
                               self.weight_polarity,
                               self.weight_channel_quant,
                               act_bipolar,
                               unroll=self.rnn_unroll)

        # RNN layers
        elif isinstance(layer, torch.nn.RNN):
            logger.debug('Quantizing RNN layer (unroll=%s): %s', self.rnn_unroll, layer)
            new_layer = QATRNN(layer,
                               self.wbits,
                               self.abits,
                               self.act_symmetric,
                               self.weight_polarity,
                               self.weight_channel_quant,
                               act_bipolar,
                               unroll=self.rnn_unroll)

        # MultiheadAttention layers
        elif isinstance(layer, torch.nn.MultiheadAttention):
            logger.debug('Quantizing MultiheadAttention layer: %s', layer)
            new_layer = QATMultiheadAttention(layer,
                                              self.wbits,
                                              self.abits,
                                              self.act_symmetric,
                                              self.weight_polarity,
                                              self.weight_channel_quant,
                                              act_bipolar)

        # Unknown layer type - return unchanged with warning
        else:
            logger.warning('Unknown layer type %s, returning unchanged', type(layer).__name__)
            return layer

        return new_layer
