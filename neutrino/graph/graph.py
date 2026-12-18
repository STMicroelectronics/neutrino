###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

from abc import ABC
from collections import OrderedDict
from functools import wraps
from operator import attrgetter
from ordered_set import OrderedSet
import numpy as np
try:
    from queue import SimpleQueue
except ImportError:
    # this is for python3.6 :(
    from queue import Queue as SimpleQueue

from neutrino.utils import get_logger

logger = get_logger(__name__)

def type_preserving_operation(func):
    @wraps(func)
    def type_preserving_decorator(*args, **kwargs):
        nodes = func(*args, **kwargs)
        self = args[0]
        ntype = type(self)
        if issubclass(ntype, Graph):
            new = ntype(nodes, model=self.model, parent_graph=self)
        elif ntype is NodeView:
            new = NodeView(nodes)
        else:
            raise TypeError("Does not understand type")
        return new

    return type_preserving_decorator


class NodeView(ABC):
    """
    A :class:`NodeView` can be thought of as a 'weak graph', or, as an ``OrderedSet`` with utility methods related
    to the knowledge that all the elements of the set are :class:`Node`. This is to distinguish the
    fact that in :class:`Graph`, its set of nodes also respects the :class:`Graph` design's assumptions.
    """

    def __init__(self, nodes):
        self._nodes = OrderedSet(nodes)

    @property
    def nodes(self):
        # casting it in a new object prevents modification
        return OrderedSet(self._nodes)

    def __iter__(self):
        return iter(self._nodes)

    def __len__(self):
        return len(self._nodes)

    def __contains__(self, item):
        return item in self._nodes

    def __getitem__(self, item):
        return self._nodes[item]

    def __reversed__(self):
        return reversed(self._nodes)

    def outputs(self):
        """
        Returns all leaf nodes.
        """
        return OrderedSet(n for n in self._nodes if len(tuple(n.outputs)) == 0)

    def inputs(self):
        """
        Returns all root nodes.
        """
        return OrderedSet(n for n in self._nodes if len(tuple(n.inputs)) == 0)

    def unconnected(self):
        """
        Returns all nodes without inputs and outputs.
        """
        return OrderedSet(n for n in self._nodes if len(tuple(n.inputs)) == 0 and len(tuple(n.outputs)) == 0)

    def to_layers(self):
        """
        Returns :attr:`layer` of all nodes.
        """
        return self.to_attribute('layer')

    def to_attribute(self, attr):
        """
        Returns attribute ``attr`` of all nodes.
        """
        return map(lambda n: getattr(n, attr), self._nodes)

    @type_preserving_operation
    def computational_view(self):
        """
        Returns a list such that each element are in the *computational* order while iterating over it.
        """
        return sorted(self._nodes, key=lambda n: n.native_depth)

    def filter(self, condition):
        """
        Returns new :class:`NodeView` with sub nodes filtered with ``condition``.
        `condition` callable takes single argument node

        .. note::
            As filter is destructive, it cannot guarantee to return a valid graph so is not type preserving
        """
        # pylint: disable=unnecessary-lambda
        return NodeView(filter(lambda node: condition(node), self._nodes))

    def nodes_layer_filter(self, condition):
        """
        Same as :meth:`filter` but ``condition`` is directly applied to each node's `name` and `layer`.
        `condition` argument takes two args: name, layer
        """
        return self.filter(lambda node: condition(node.name, node.layer))

    def _copy_nodes(self):
        # goes through OrderedDict to preserve the order this view originally had
        # restore connectivity through add_input (which triggers their respective add_output)
        nodes = []
        for n in self._nodes:
            new_node = Node(n.layer, None, None)
            new_node.attributes = n.attributes.copy()
            nodes.append((n, new_node))

        nodes = OrderedDict(nodes)
        for node, new_node in nodes.items():
            for i_node in node.inputs:
                new_node.add_input(nodes[i_node])
        return OrderedSet(nodes.values())

    @type_preserving_operation
    def copy(self):
        """
        Returns a new :class:`NodeView` where each :class:`Node` are new objects. This is a shallow copy,
        the :attr:`layer` assigned to each nodes are not copied.
        """
        return self._copy_nodes()

    @staticmethod
    def get_nodes_from_copy(cpy_nodes, nodes):
        """
        Returns the copy nodes ``cpy_nodes`` of ``nodes`` in a new ordered set with the same order as ``nodes``.
        This is useful when you have copies (they are new objects and node equality is undefined) and you have
        their originals and you want to return a subset of the copies based on the originals.
        """
        native_depths = NodeView(cpy_nodes).to_attribute('native_depth')
        nd_to_nodes = dict(zip(native_depths, cpy_nodes))
        return OrderedSet(nd_to_nodes[n.native_depth] for n in nodes)

    # useful in the future if we start assigning sensitivity to nodes
    # def threshold_out_assignments(self, assignments, threshold):
    #     if len(assignments) != len(self):
    #         raise ValueError
    #     condition = lambda n: assignments[self.nodes.index(n)] > threshold
    #     return self.nodes_layer_filter(condition)

    def __repr__(self):
        return "<NodeView: {}>".format(self._nodes)


class Graph(NodeView):
    """
    This class is a very specific implementation of the idea of a graph. It is built on the assumptions
    that it represents the model of a neural network and therefore all its nodes and edges are structured
    as a *DirectedAcyclicGraph* with no unconnected nodes. This makes possible the two ``TypeError`` checks
    at construction.

    .. note::
        A Graph is Immutable with respect to its nodes. All methods creating a subgraph, removing nodes
        or modifying the graph in any ways have to return a new Graph object with new Node objects.
    """

    def __init__(self, nodes, model=None, parent_graph=None):
        super().__init__(nodes)
        # from heads to tails all searches should yield the same set
        if set(self._dfs_based_sort('outputs')) != set(self._nodes) \
                != set(self._dfs_based_sort('inputs')):
            raise TypeError("Rejected Graph construction: "
                            "A DFS search on given nodes does not yield the same set of nodes")
        if len(self) > 1 and len(self.unconnected()) > 0:
            raise TypeError("Rejected Graph construction: Detected unconnected nodes")

        self.model = model
        if parent_graph is None:
            for n in self._nodes:
                n.claim(self)
        self.parent_graph = parent_graph

    def _dfs_based_sort(self, flow, toposort=False):
        """
        Returns an ordering of the graph nodes using a dfs based search.
        If toposort is True then the ordering is a topological sort, else it is a depth first search.
        """
        root_nodes, getter = self._get_traversal_flow(flow)
        visited = []

        def visit(node):
            if node in visited:
                return

            if not toposort:
                visited.append(node)

            for n in getter(node):
                visit(n)

            if toposort:
                visited.insert(0, node)

        for rn in root_nodes:
            visit(rn)
        return visited

    def _get_traversal_flow(self, flow):
        if flow == 'outputs':
            getter = attrgetter('outputs')
            root_nodes = self.inputs()
        elif flow == 'inputs':
            getter = attrgetter('inputs')
            root_nodes = self.outputs()
        else:
            raise ValueError("'flow' for traversal should be 'inputs' or 'outputs'")

        return root_nodes, getter

    @type_preserving_operation
    def dfs_view(self, flow='inputs'):
        """
        Returns a graph such that each element are in the **depth-first-search** order while iterating over it.
        ``flow`` decides in which flow to do the traversal, 'inputs' means from outputs to inputs.
        """
        return self._dfs_based_sort(flow)

    @type_preserving_operation
    def topo_view(self, flow='inputs'):
        """
        Returns a graph such that each element are in the **topological** order while iterating over it.
        ``flow`` decides in which flow to do the traversal, 'inputs' means from outputs to inputs.
        """
        return self._dfs_based_sort(flow, toposort=True)

    @type_preserving_operation
    def endpoints_trimmed_view(self, trim=1, trim_inputs=None, trim_outputs=None):
        """
        Returns a subgraph where ``trim_inputs`` amount of input and/or ``trim_outputs`` amount of output
        nodes are removed. Their values are supplied by ``trim`` if they are ``None``.
        """
        def trim_nodes(l_nodes, nodes_to_trim, trimming_input):
            for n in nodes_to_trim:
                l_nodes.remove(n)

            method = 'clip_outputs' if trimming_input else 'clip_inputs'
            for n in nodes_to_trim:
                getattr(n, method)()

            return l_nodes

        trim_inputs = trim if trim_inputs is None else trim_inputs
        trim_outputs = trim if trim_outputs is None else trim_outputs
        nodes = self._copy_nodes()

        while trim_inputs > 0:
            nodes = trim_nodes(nodes, NodeView(nodes).inputs(), True)
            trim_inputs -= 1
        while trim_outputs > 0:
            nodes = trim_nodes(nodes, NodeView(nodes).outputs(), False)
            trim_outputs -= 1

        return nodes

    @type_preserving_operation
    def subgraph(self, sub_nodes, preserve_connectivity=False):
        """
        Returns a subgraph containing ``sub_nodes`` in it. The subgraph nodes are copy of the parents.
        If ``preserve_connectivity`` is True, it will try to preserve a connected graph structure. For
        example:

        Graph is ``A->B->C`` and ``sub_nodes={A,C}``. Then, with preservation, subgraph will be ``A->C``
        rather than ``A C`` (unconnected).
        """
        nodes = self._copy_nodes()
        sub_nodes = self.get_nodes_from_copy(nodes, sub_nodes)
        for n in nodes - sub_nodes:
            n.pop(preserve_connectivity=preserve_connectivity)
        return sub_nodes

    def distance_from_outputs_view(self, layer_types=None, grouped=False, include_output_nodes=False,
                                   shortest_path=True, reverse=True):
        """
        Returns an iterable such that each element are ordered in further to closer to output nodes
        while iterating over it. The distance is by shortest path if ``shortest_path=True`` else longest path.
        The order can be reversed and all nodes of same distance will be in the same list if ``grouped=True``.
        """
        return self._distance_from_endpoints_view('inputs', layer_types, grouped, include_output_nodes,
                                                  shortest_path, reverse)

    def distance_from_inputs_view(self, layer_types=None, grouped=False, include_input_nodes=False,
                                  shortest_path=True, reverse=True):
        """
        Returns an iterable such that each element are ordered in further to closer to input nodes
        while iterating over it. The distance is by shortest path if ``shortest_path=True`` else longest path.
        The order can be reversed and all nodes of same distance will be in the same list if ``grouped=True``.
        """
        return self._distance_from_endpoints_view('outputs', layer_types, grouped, include_input_nodes,
                                                  shortest_path, reverse)
    # pylint: disable=too-many-locals
    def _distance_from_endpoints_view(self, flow, layer_types=None, grouped=False, include_endpoint_nodes=False,
                                      shortest_path=True, reverse=True):
        """
        Computes the distance between two endpoints in the graph depending on the chosen ``flow`` (inputs/outputs).
        The distance is either shortest or longest and ``layer_types`` govern the subgraph on which the distance is
        of interest (usually only considering Conv nodes for example).

        If ``grouped`` then the return is a list of NodeView else it is one single NodeView. The order of the nodes
        are sorted by bool `reverse` distance and all nodes at the same distance are again sorted by their native depth.
        This has the nice property of making this view unique for each shortest/longest path.
        """
        if layer_types is None:
            graph = self.copy()
        else:
            graph = self.subgraph(self.nodes_layer_filter(lambda n, l: isinstance(l, layer_types)),
                                  preserve_connectivity=True)

        if len(graph) < 2:
            return NodeView([])

        for n in graph._nodes: # pylint: disable=no-member
            n.attributes['dtn'] = None

        if shortest_path:
            nodes = graph._shortest_path_between_endpoints(flow) # pylint: disable=no-member
        else:
            nodes = graph._longest_path_between_endpoints(flow) # pylint: disable=no-member

        assert all(n.attributes['dtn'] is not None for n in nodes), "failed assigning distance to all nodes"

        nodes = sorted(nodes, key=lambda n: n.attributes['dtn'], reverse=reverse)
        min_dtn = 0 if include_endpoint_nodes else 1

        if reverse:
            max_dtn = nodes[0].attributes['dtn']
            range_obj = range(max_dtn, min_dtn - 1, -1)
        else:
            max_dtn = nodes[-1].attributes['dtn']
            range_obj = range(min_dtn, max_dtn + 1)

        rval = []
        for dtn in range_obj:
            # pylint: disable=cell-var-from-loop
            rval.append(NodeView(filter(lambda n: n.attributes['dtn'] == dtn, nodes)).computational_view())

        if grouped:
            return rval

        non_grouped_rval = []
        for nv in rval:
            non_grouped_rval.extend(nv)

        return non_grouped_rval

    def _shortest_path_between_endpoints(self, flow):
        """
        Compute shortest path between inputs (flow == 'outputs') and outputs node (reverse if flow == 'inputs)

        It uses a slight modification of Dijkstra's algorithm knowing we are in a DAG and all edges have a cost of 1.
        """
        ini_nodes, flow_getter = self._get_traversal_flow(flow)
        logger.debug("Computing shortest path from nodes {}".format(ini_nodes))

        unvisited_nodes = set(self._nodes)
        queue = SimpleQueue()
        for n in ini_nodes:
            queue.put(n)
            n.attributes['dtn'] = 0

        i = 0
        while not queue.empty():
            node = queue.get()
            dtn = node.attributes['dtn']

            for unvisited in (n for n in flow_getter(node) if n in unvisited_nodes):
                unvisited.attributes['dtn'] = dtn + 1
                queue.put(unvisited)
                unvisited_nodes.remove(unvisited)

            i += 1
            if i > len(self):
                raise RuntimeError("shortest path algorithm should not take more than linear steps!")

        return self._nodes

    def _longest_path_between_endpoints(self, flow):
        """
        Compute longest path between inputs (flow == 'outputs') and outputs node (reverse if flow == 'inputs)

        This is possible in linear time since we are in a DAG. It uses one toposort and X linear pass over the
        toposort where X = nb of inputs (or outputs).
        """
        ini_nodes, flow_getter = self._get_traversal_flow(flow)
        logger.debug("Computing longest path from nodes {}".format(ini_nodes))

        toposort = self._dfs_based_sort(flow, toposort=True)
        m_matrix = -np.ones((len(ini_nodes), len(toposort)))

        for i, ini_node in enumerate(ini_nodes):
            for j, topo_node in enumerate(toposort):
                if ini_node is topo_node:
                    m_matrix[i, j] = 0

                if m_matrix[i, j] > -1:
                    for node in flow_getter(topo_node):
                        nj = toposort.index(node)
                        m_matrix[i, nj] = max(m_matrix[i, nj], m_matrix[i, j] + 1)

                if i == len(ini_nodes) - 1:
                    topo_node.attributes['dtn'] = int(m_matrix[:, j].max())

        return toposort

    def __repr__(self):
        s = 'Graph of %d nodes:\n' % len(self)
        for n in self.computational_view():
            s += repr(n) + '\n'
        return s


def check_claims(func):
    @wraps(func)
    def check_claims_decorator(*args, **kwargs):
        if any(a._claimed_graph is not None for a in args):
            raise RuntimeError(
                "Cannot modify inputs/outputs. Either {} has been claimed by a graph.".format(args))
        return func(*args, **kwargs)

    return check_claims_decorator


class Node:
    """
    Technically more than a simple graph node as it contains also all the edges information and their
    relevant methods. Node is also built on the same assumptions of :class:`Graph` and so needs to be instantiated
    with a ``layer`` (the neural network layer it represents) and a ``native_depth``. ``native_depth`` is
    an integer giving us the order in the *computational* view.

    .. note::
        As a safety measure, a ``Node`` can be 'claimed' by a graph. This blocks all its edges modifications
        and prevents grabbing the ``Node`` by mistake, changing its edges, and corrupting the :class:`Graph`
        that contains it which has not been informed of such changes.
    """
    __slots__ = ('_inputs', '_outputs', 'layer', 'attributes', '_claimed_graph')

    def __init__(self, layer, native_depth, target, inputs=None, outputs=None):
        self.layer = layer
        self._inputs = OrderedSet([] if inputs is None else inputs)
        self._outputs = OrderedSet([] if outputs is None else outputs)
        self.attributes = {'native_depth': native_depth, 'target': target}
        self._claimed_graph = None

    @property
    def claimed_graph(self):
        """
        Returns claimed graph if any.
        """
        return self._claimed_graph

    def claim(self, graph):
        """
        Claims ``graph``. Will raise an error if trying to modify a node claimed by a graph.
        """
        if self._claimed_graph is not None:
            logger.debug("{} already claimed by a graph is being reclaimed".format(self))
        self._claimed_graph = graph

    @property
    def native_depth(self):
        """
        Returns attribute native_depth.
        """
        return self.attributes['native_depth']

    @property
    def name(self):
        """
        return module name if this node corresponds to nn.module
        otherwise, returns function called (i.e. torch.add)
        """
        return self.attributes['target']

    @property
    def inputs(self):
        """
        Returns iterable over input nodes.
        """
        return iter(self._inputs)

    @check_claims
    def add_input(self, node):
        """
        Adds ``node`` as input. This will add current node ``self`` as output to ``node``.
        """
        self._inputs.add(node)
        node._outputs.add(self)

    @check_claims
    def remove_input(self, node):
        """
        Removes ``node`` as input. This will remove current node ``self`` as output to ``node``.
        """
        self._inputs.remove(node) # pylint: disable=no-member
        node._outputs.remove(self)

    def clip_inputs(self):
        """
        Removes all input nodes and remove ``self`` from output of those input nodes.
        """
        for n in self._inputs.copy():
            self.remove_input(n)

    @property
    def outputs(self):
        """
        Returns iterable over output nodes.
        """
        return iter(self._outputs)

    @check_claims
    def add_output(self, node):
        """
        Adds ``node`` as output. This will add current node ``self`` as input to ``node``.
        """
        self._outputs.add(node)
        node._inputs.add(self)

    @check_claims
    def remove_output(self, node):
        """
        Removes ``node`` as output. This will remove current node ``self`` as input to ``node``.
        """
        self._outputs.remove(node) # pylint: disable=no-member
        node._inputs.remove(self)

    def clip_outputs(self):
        """
        Removes all output nodes and remove ``self`` from input of those output nodes.
        """
        for n in self._outputs.copy():
            self.remove_output(n)

    @check_claims
    def pop(self, preserve_connectivity=False):
        """
        Removes this node from all its input and output nodes. Returns this node with empty inputs and outputs.
        If ``preserve_connectivity`` is True, the input nodes will be connected to the output nodes. For example,
        A -> C ; B -> C ; C -> D, if C is popped while preserving connectivity then A -> D ; B -> D and B is empty.
        """
        inputs = self._inputs.copy()
        outputs = self._outputs.copy()
        for n in inputs:
            n.remove_output(self)
            if preserve_connectivity:
                for nn in outputs:
                    n.add_output(nn)
        for n in outputs:
            n.remove_input(self)
        return self

    def __repr__(self):
        return "<%d$ Node[%s] (%s)>" % (self.native_depth, repr(self.layer),
                                        ','.join(map(lambda n: str(n.native_depth) + '$', self.inputs)))


class GraphParsingError(Exception):
    """
    Raise if parsing the model into a graph failed
    """
