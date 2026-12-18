###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

from collections import namedtuple
from copy import deepcopy
import json

from torch import nn

from neutrino.utils import (
    Device, ExecutionStatus, get_module_parent_name,
    get_submodule, get_submodule_name, get_logger
)
from neutrino.graph.lgetter import LayersGetter

logger = get_logger(__name__)

InputOutputShape = namedtuple(
    'InputOutputShape',
    ['in_channels', 'in_height', 'in_width', 'out_channels']
)

def de_parallel(model):
    # De-parallelize a model: returns single-GPU model if model is of type DP or DDP
    return model.module if is_parallel(model) else model


def is_parallel(model):
    # Returns True if model is of type DP or DDP
    return isinstance(model, (nn.parallel.DataParallel, nn.parallel.DistributedDataParallel))


class ModelTransformer:
    def __init__(self, model: nn.Module, model_args: tuple, inplace=False):
        self._model = model if inplace else deepcopy(de_parallel(model))
        device_string = next(self._model.parameters()).device.type
        # self._device = Device.value2member_map(device_string)
        self._device = Device(device_string)
        self.model_args = model_args
        self._changelog = []

    def get_model(self):
        return self._model.to(self._device.value)

    def replace_submodule_by_name(self, submodule_name, new_submodule, operator) -> ExecutionStatus:
        parent_name, target_name = get_module_parent_name(submodule_name)
        parent_module = get_submodule(self._model, parent_name)
        if parent_module is None:
            parent_module = self._model

        # get fview idx of layer to be replaced
        fview = LayersGetter.flat_view(self._model)
        old_layer = get_submodule(self._model, submodule_name)
        if isinstance(old_layer, nn.Sequential):
            fview_idx = tuple(fview.index(l) for l in old_layer)
        else:
            fview_idx = fview.index(old_layer)

        # replace layer
        status = self._replace_submodule_in_module(parent_module, target_name, new_submodule)
        if status == ExecutionStatus.SUCCESS:
            self._changelog.append(
                ModelChangeLogEntry(fview_idx, submodule_name, operator.__getstate__())
            )
        return status

    def remove_bn_submodule_in_model(self, submodule, new_submodule, operator):
        _, __ = new_submodule, operator
        submodule_name = get_submodule_name(submodule, self._model)
        parent_name, target_name = get_module_parent_name(submodule_name)
        parent_module = get_submodule(self._model, parent_name)
        setattr(parent_module,target_name, nn.Identity())

    def replace_submodule_in_model(self, submodule, new_submodule, operator) -> ExecutionStatus:
        submodule_name = get_submodule_name(submodule, self._model)
        if submodule_name is None:
            raise RuntimeError("submodule does not belong to model")
        return self.replace_submodule_by_name(submodule_name, new_submodule, operator)

    def _replace_submodule_in_module(self, parent_module, target_name, new_submodule):
        status = ExecutionStatus.SUCCESS
        if isinstance(new_submodule, (list, tuple)):
            new_submodule = nn.Sequential(*new_submodule)
        setattr(parent_module, target_name, new_submodule.to(self._device.value))
        try:
            self._model(*self.model_args)
        except Exception as exc:  # pylint: disable=broad-except
            # Lazy logging to avoid W1203
            logger.info("Cannot perform a modified model dummy forward: %s", exc)
            status = ExecutionStatus.FAILED
        return status

    @property
    def changelog(self):
        return deepcopy(self._changelog)

    def clone(self):
        new_model = deepcopy(self._model).to(self._device.value)
        model_transformer = ModelTransformer(new_model, self.model_args, inplace=True)
        # Access private attribute via public property to avoid W0212
        model_transformer._changelog = self.changelog  # pylint: disable=protected-access
        return model_transformer

    def export_changelog(self, changelog_path):
        """
        Writes the current changelog to the export path (json)
        """
        logger.info("Dumping model changelog to %s", changelog_path)
        with open(changelog_path, 'w', encoding='utf-8') as file:
            json_obj = json.dumps(self._changelog)
            file.write(json_obj)

    def load_changelog(self, changelog_path):
        """
        Loads changelog from json path, saves it in ModelTransformer, and returns a copy
        """
        with open(changelog_path, 'r', encoding='utf-8') as file:
            json_obj = json.load(file)
        changelog = [ModelChangeLogEntry(*entry) for entry in json_obj]
        self._changelog = changelog
        return self.changelog


class ModelChangeLogEntry(namedtuple("ModelChangeLogEntry", ('fview_idx', 'submodule_name', 'op',), module=__name__)):
    @property
    def name(self):
        if isinstance(self.op, tuple):
            return self.op[0]
        if isinstance(self.op, dict):
            return self.op['name']
        return self.op.name
