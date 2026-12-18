###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Unit tests for neutrino.graph.graph module.

Tests cover:
- Node creation and manipulation
- NodeView operations
- Graph construction and traversal
- DFS and topological sorting
- Distance calculations
- Subgraph operations
- Edge cases and error handling
"""

import pytest
import torch
import torch.nn as nn

from neutrino.graph.graph import (
    Node,
    NodeView,
    Graph,
    GraphParsingError,
)


# =============================================================================
# Test Fixtures
# =============================================================================

@pytest.fixture
def simple_layers():
    """Create simple layers for testing."""
    return [
        nn.Conv2d(3, 16, 3),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3),
        nn.ReLU(),
        nn.Linear(32, 10),
    ]


@pytest.fixture
def single_node():
    """Create a single unconnected node."""
    layer = nn.Conv2d(3, 16, 3)
    return Node(layer, native_depth=0, target='conv1')


@pytest.fixture
def linear_chain_nodes():
    """Create a linear chain of connected nodes: A -> B -> C."""
    layer_a = nn.Conv2d(3, 16, 3)
    layer_b = nn.ReLU()
    layer_c = nn.Conv2d(16, 32, 3)
    
    node_a = Node(layer_a, native_depth=0, target='conv1')
    node_b = Node(layer_b, native_depth=1, target='relu1')
    node_c = Node(layer_c, native_depth=2, target='conv2')
    
    # Connect: A -> B -> C
    node_b.add_input(node_a)
    node_c.add_input(node_b)
    
    return [node_a, node_b, node_c]


@pytest.fixture
def branching_nodes():
    """Create branching nodes: A -> B, A -> C, B -> D, C -> D."""
    layer_a = nn.Conv2d(3, 16, 3)
    layer_b = nn.ReLU()
    layer_c = nn.ReLU()
    layer_d = nn.Conv2d(16, 32, 3)
    
    node_a = Node(layer_a, native_depth=0, target='conv1')
    node_b = Node(layer_b, native_depth=1, target='relu1')
    node_c = Node(layer_c, native_depth=2, target='relu2')
    node_d = Node(layer_d, native_depth=3, target='conv2')
    
    # Connect: A -> B -> D, A -> C -> D (diamond pattern)
    node_b.add_input(node_a)
    node_c.add_input(node_a)
    node_d.add_input(node_b)
    node_d.add_input(node_c)
    
    return [node_a, node_b, node_c, node_d]


# =============================================================================
# Test Node Creation
# =============================================================================

class TestNodeCreation:
    """Tests for Node creation and basic properties."""

    @pytest.mark.unit
    def test_create_node(self):
        """Test creating a basic node."""
        layer = nn.Conv2d(3, 16, 3)
        node = Node(layer, native_depth=0, target='conv1')
        
        assert node.layer is layer
        assert node.native_depth == 0
        assert node.name == 'conv1'

    @pytest.mark.unit
    def test_node_attributes(self):
        """Test node attributes dictionary."""
        layer = nn.Linear(64, 32)
        node = Node(layer, native_depth=5, target='fc1')
        
        assert 'native_depth' in node.attributes
        assert 'target' in node.attributes
        assert node.attributes['native_depth'] == 5
        assert node.attributes['target'] == 'fc1'

    @pytest.mark.unit
    def test_node_with_custom_attributes(self):
        """Test setting custom attributes on node."""
        layer = nn.Conv2d(3, 16, 3)
        node = Node(layer, native_depth=0, target='conv1')
        
        node.attributes['custom'] = 'value'
        
        assert node.attributes['custom'] == 'value'

    @pytest.mark.unit
    def test_node_repr(self, single_node):
        """Test node string representation."""
        repr_str = repr(single_node)
        
        assert 'Node' in repr_str
        assert '0$' in repr_str  # native_depth

    @pytest.mark.unit
    def test_node_inputs_outputs_empty(self, single_node):
        """Test that new node has empty inputs and outputs."""
        inputs = list(single_node.inputs)
        outputs = list(single_node.outputs)
        
        assert len(inputs) == 0
        assert len(outputs) == 0


# =============================================================================
# Test Node Connections
# =============================================================================

class TestNodeConnections:
    """Tests for Node connection operations."""

    @pytest.mark.unit
    def test_add_input(self):
        """Test adding input to a node."""
        layer1 = nn.Conv2d(3, 16, 3)
        layer2 = nn.ReLU()
        
        node1 = Node(layer1, native_depth=0, target='conv1')
        node2 = Node(layer2, native_depth=1, target='relu1')
        
        node2.add_input(node1)
        
        assert node1 in node2.inputs
        assert node2 in node1.outputs

    @pytest.mark.unit
    def test_add_output(self):
        """Test adding output to a node."""
        layer1 = nn.Conv2d(3, 16, 3)
        layer2 = nn.ReLU()
        
        node1 = Node(layer1, native_depth=0, target='conv1')
        node2 = Node(layer2, native_depth=1, target='relu1')
        
        node1.add_output(node2)
        
        assert node2 in node1.outputs
        assert node1 in node2.inputs

    @pytest.mark.unit
    def test_remove_input(self):
        """Test removing input from a node."""
        layer1 = nn.Conv2d(3, 16, 3)
        layer2 = nn.ReLU()
        
        node1 = Node(layer1, native_depth=0, target='conv1')
        node2 = Node(layer2, native_depth=1, target='relu1')
        
        node2.add_input(node1)
        node2.remove_input(node1)
        
        assert node1 not in node2.inputs
        assert node2 not in node1.outputs

    @pytest.mark.unit
    def test_remove_output(self):
        """Test removing output from a node."""
        layer1 = nn.Conv2d(3, 16, 3)
        layer2 = nn.ReLU()
        
        node1 = Node(layer1, native_depth=0, target='conv1')
        node2 = Node(layer2, native_depth=1, target='relu1')
        
        node1.add_output(node2)
        node1.remove_output(node2)
        
        assert node2 not in node1.outputs
        assert node1 not in node2.inputs

    @pytest.mark.unit
    def test_clip_inputs(self):
        """Test clipping all inputs from a node."""
        layer1 = nn.Conv2d(3, 16, 3)
        layer2 = nn.Conv2d(16, 32, 3)
        layer3 = nn.ReLU()
        
        node1 = Node(layer1, native_depth=0, target='conv1')
        node2 = Node(layer2, native_depth=1, target='conv2')
        node3 = Node(layer3, native_depth=2, target='relu1')
        
        node3.add_input(node1)
        node3.add_input(node2)
        
        node3.clip_inputs()
        
        assert len(list(node3.inputs)) == 0
        assert node3 not in node1.outputs
        assert node3 not in node2.outputs

    @pytest.mark.unit
    def test_clip_outputs(self):
        """Test clipping all outputs from a node."""
        layer1 = nn.Conv2d(3, 16, 3)
        layer2 = nn.ReLU()
        layer3 = nn.ReLU()
        
        node1 = Node(layer1, native_depth=0, target='conv1')
        node2 = Node(layer2, native_depth=1, target='relu1')
        node3 = Node(layer3, native_depth=2, target='relu2')
        
        node1.add_output(node2)
        node1.add_output(node3)
        
        node1.clip_outputs()
        
        assert len(list(node1.outputs)) == 0
        assert node1 not in node2.inputs
        assert node1 not in node3.inputs

    @pytest.mark.unit
    def test_pop_node(self):
        """Test popping a node from the graph."""
        layer1 = nn.Conv2d(3, 16, 3)
        layer2 = nn.ReLU()
        layer3 = nn.Conv2d(16, 32, 3)
        
        node1 = Node(layer1, native_depth=0, target='conv1')
        node2 = Node(layer2, native_depth=1, target='relu1')
        node3 = Node(layer3, native_depth=2, target='conv2')
        
        node2.add_input(node1)
        node3.add_input(node2)
        
        popped = node2.pop()
        
        assert popped is node2
        assert len(list(node2.inputs)) == 0
        assert len(list(node2.outputs)) == 0

    @pytest.mark.unit
    def test_pop_node_preserve_connectivity(self):
        """Test popping a node while preserving connectivity."""
        layer1 = nn.Conv2d(3, 16, 3)
        layer2 = nn.ReLU()
        layer3 = nn.Conv2d(16, 32, 3)
        
        node1 = Node(layer1, native_depth=0, target='conv1')
        node2 = Node(layer2, native_depth=1, target='relu1')
        node3 = Node(layer3, native_depth=2, target='conv2')
        
        node2.add_input(node1)
        node3.add_input(node2)
        
        node2.pop(preserve_connectivity=True)
        
        # node1 should now connect directly to node3
        assert node3 in node1.outputs
        assert node1 in node3.inputs


# =============================================================================
# Test Node Claims
# =============================================================================

class TestNodeClaims:
    """Tests for node claiming by graphs."""

    @pytest.mark.unit
    def test_claim_node(self, single_node):
        """Test claiming a node."""
        # Create a mock graph
        class MockGraph:
            pass
        
        graph = MockGraph()
        single_node.claim(graph)
        
        assert single_node.claimed_graph is graph

    @pytest.mark.unit
    def test_claimed_node_blocks_modification(self, linear_chain_nodes):
        """Test that claimed nodes block edge modifications."""
        # Create a graph to claim the nodes
        graph = Graph(linear_chain_nodes)
        
        # Try to modify a claimed node
        new_node = Node(nn.ReLU(), native_depth=10, target='new')
        
        with pytest.raises(RuntimeError):
            linear_chain_nodes[0].add_output(new_node)


# =============================================================================
# Test NodeView
# =============================================================================

class TestNodeView:
    """Tests for NodeView class."""

    @pytest.mark.unit
    def test_create_nodeview(self, linear_chain_nodes):
        """Test creating a NodeView."""
        view = NodeView(linear_chain_nodes)
        
        assert len(view) == 3

    @pytest.mark.unit
    def test_nodeview_iter(self, linear_chain_nodes):
        """Test iterating over NodeView."""
        view = NodeView(linear_chain_nodes)
        
        nodes = list(view)
        assert len(nodes) == 3

    @pytest.mark.unit
    def test_nodeview_contains(self, linear_chain_nodes):
        """Test containment check in NodeView."""
        view = NodeView(linear_chain_nodes)
        
        assert linear_chain_nodes[0] in view
        
        other_node = Node(nn.ReLU(), native_depth=100, target='other')
        assert other_node not in view

    @pytest.mark.unit
    def test_nodeview_getitem(self, linear_chain_nodes):
        """Test indexing NodeView."""
        view = NodeView(linear_chain_nodes)
        
        assert view[0] is linear_chain_nodes[0]

    @pytest.mark.unit
    def test_nodeview_reversed(self, linear_chain_nodes):
        """Test reversing NodeView."""
        view = NodeView(linear_chain_nodes)
        
        reversed_nodes = list(reversed(view))
        assert reversed_nodes[0] is linear_chain_nodes[-1]

    @pytest.mark.unit
    def test_nodeview_inputs(self, linear_chain_nodes):
        """Test getting input nodes (roots)."""
        view = NodeView(linear_chain_nodes)
        
        inputs = view.inputs()
        
        # Only the first node has no inputs
        assert len(inputs) == 1
        assert linear_chain_nodes[0] in inputs

    @pytest.mark.unit
    def test_nodeview_outputs(self, linear_chain_nodes):
        """Test getting output nodes (leaves)."""
        view = NodeView(linear_chain_nodes)
        
        outputs = view.outputs()
        
        # Only the last node has no outputs
        assert len(outputs) == 1
        assert linear_chain_nodes[-1] in outputs

    @pytest.mark.unit
    def test_nodeview_unconnected(self):
        """Test getting unconnected nodes."""
        layer1 = nn.Conv2d(3, 16, 3)
        layer2 = nn.ReLU()
        
        node1 = Node(layer1, native_depth=0, target='conv1')
        node2 = Node(layer2, native_depth=1, target='relu1')
        
        # Both nodes are unconnected
        view = NodeView([node1, node2])
        
        unconnected = view.unconnected()
        assert len(unconnected) == 2

    @pytest.mark.unit
    def test_nodeview_to_layers(self, linear_chain_nodes):
        """Test getting layers from nodes."""
        view = NodeView(linear_chain_nodes)
        
        layers = list(view.to_layers())
        
        assert len(layers) == 3
        assert all(isinstance(l, nn.Module) for l in layers)

    @pytest.mark.unit
    def test_nodeview_to_attribute(self, linear_chain_nodes):
        """Test getting attributes from nodes."""
        view = NodeView(linear_chain_nodes)
        
        depths = list(view.to_attribute('native_depth'))
        
        assert depths == [0, 1, 2]

    @pytest.mark.unit
    def test_nodeview_computational_view(self, linear_chain_nodes):
        """Test computational view ordering."""
        # Shuffle the order
        shuffled = [linear_chain_nodes[2], linear_chain_nodes[0], linear_chain_nodes[1]]
        view = NodeView(shuffled)
        
        comp_view = view.computational_view()
        
        # Should be sorted by native_depth
        depths = list(comp_view.to_attribute('native_depth'))
        assert depths == sorted(depths)

    @pytest.mark.unit
    def test_nodeview_filter(self, linear_chain_nodes):
        """Test filtering nodes."""
        view = NodeView(linear_chain_nodes)
        
        # Filter for Conv2d layers only
        filtered = view.filter(lambda n: isinstance(n.layer, nn.Conv2d))
        
        assert len(filtered) == 2

    @pytest.mark.unit
    def test_nodeview_nodes_layer_filter(self, linear_chain_nodes):
        """Test filtering by layer name and type."""
        view = NodeView(linear_chain_nodes)
        
        # Filter for 'conv' in name
        filtered = view.nodes_layer_filter(lambda name, layer: 'conv' in name)
        
        assert len(filtered) == 2

    @pytest.mark.unit
    def test_nodeview_copy(self, linear_chain_nodes):
        """Test copying NodeView."""
        view = NodeView(linear_chain_nodes)
        
        copied = view.copy()
        
        # Same length
        assert len(copied) == len(view)
        
        # Different node objects
        for orig, copy in zip(view, copied):
            assert orig is not copy
            assert orig.layer is copy.layer  # Layer is shallow copied

    @pytest.mark.unit
    def test_nodeview_repr(self, linear_chain_nodes):
        """Test NodeView string representation."""
        view = NodeView(linear_chain_nodes)
        
        repr_str = repr(view)
        
        assert 'NodeView' in repr_str


# =============================================================================
# Test Graph Construction
# =============================================================================

class TestGraphConstruction:
    """Tests for Graph construction."""

    @pytest.mark.unit
    def test_create_graph(self, linear_chain_nodes):
        """Test creating a Graph from nodes."""
        graph = Graph(linear_chain_nodes)
        
        assert len(graph) == 3

    @pytest.mark.unit
    def test_create_graph_with_model(self, linear_chain_nodes):
        """Test creating a Graph with model reference."""
        model = nn.Sequential(nn.Conv2d(3, 16, 3))
        
        graph = Graph(linear_chain_nodes, model=model)
        
        assert graph.model is model

    @pytest.mark.unit
    def test_graph_rejects_unconnected(self):
        """Test that Graph rejects unconnected nodes (except single node)."""
        layer1 = nn.Conv2d(3, 16, 3)
        layer2 = nn.ReLU()
        
        node1 = Node(layer1, native_depth=0, target='conv1')
        node2 = Node(layer2, native_depth=1, target='relu1')
        
        # Two unconnected nodes should raise error
        with pytest.raises(TypeError):
            Graph([node1, node2])

    @pytest.mark.unit
    def test_graph_single_node(self):
        """Test Graph with single node (allowed)."""
        layer = nn.Conv2d(3, 16, 3)
        node = Node(layer, native_depth=0, target='conv1')
        
        graph = Graph([node])
        
        assert len(graph) == 1

    @pytest.mark.unit
    def test_graph_claims_nodes(self, linear_chain_nodes):
        """Test that Graph claims its nodes."""
        graph = Graph(linear_chain_nodes)
        
        for node in linear_chain_nodes:
            assert node.claimed_graph is graph


# =============================================================================
# Test Graph Traversal
# =============================================================================

class TestGraphTraversal:
    """Tests for Graph traversal methods."""

    @pytest.mark.unit
    def test_dfs_view_inputs(self, linear_chain_nodes):
        """Test DFS view from outputs to inputs."""
        graph = Graph(linear_chain_nodes)
        
        dfs = graph.dfs_view(flow='inputs')
        
        # Should traverse from outputs to inputs
        assert len(dfs) == 3

    @pytest.mark.unit
    def test_dfs_view_outputs(self, linear_chain_nodes):
        """Test DFS view from inputs to outputs."""
        graph = Graph(linear_chain_nodes)
        
        dfs = graph.dfs_view(flow='outputs')
        
        assert len(dfs) == 3

    @pytest.mark.unit
    def test_topo_view_inputs(self, linear_chain_nodes):
        """Test topological view from outputs to inputs."""
        graph = Graph(linear_chain_nodes)
        
        topo = graph.topo_view(flow='inputs')
        
        assert len(topo) == 3

    @pytest.mark.unit
    def test_topo_view_outputs(self, linear_chain_nodes):
        """Test topological view from inputs to outputs."""
        graph = Graph(linear_chain_nodes)
        
        topo = graph.topo_view(flow='outputs')
        
        assert len(topo) == 3

    @pytest.mark.unit
    def test_computational_view(self, linear_chain_nodes):
        """Test computational view ordering."""
        # Create graph with shuffled nodes
        shuffled = [linear_chain_nodes[2], linear_chain_nodes[0], linear_chain_nodes[1]]
        
        # Need to reconnect for graph construction
        layer1 = nn.Conv2d(3, 16, 3)
        layer2 = nn.ReLU()
        layer3 = nn.Conv2d(16, 32, 3)
        
        node1 = Node(layer1, native_depth=0, target='conv1')
        node2 = Node(layer2, native_depth=1, target='relu1')
        node3 = Node(layer3, native_depth=2, target='conv2')
        
        node2.add_input(node1)
        node3.add_input(node2)
        
        graph = Graph([node1, node2, node3])
        comp = graph.computational_view()
        
        depths = list(comp.to_attribute('native_depth'))
        assert depths == [0, 1, 2]


# =============================================================================
# Test Graph Distance Methods
# =============================================================================

class TestGraphDistance:
    """Tests for Graph distance calculation methods."""

    @pytest.mark.unit
    def test_distance_from_outputs(self, linear_chain_nodes):
        """Test distance calculation from outputs."""
        graph = Graph(linear_chain_nodes)
        
        view = graph.distance_from_outputs_view()
        
        # Should return nodes ordered by distance from output
        assert len(view) >= 1

    @pytest.mark.unit
    def test_distance_from_inputs(self, linear_chain_nodes):
        """Test distance calculation from inputs."""
        graph = Graph(linear_chain_nodes)
        
        view = graph.distance_from_inputs_view()
        
        assert len(view) >= 1

    @pytest.mark.unit
    def test_distance_grouped(self, linear_chain_nodes):
        """Test grouped distance view."""
        graph = Graph(linear_chain_nodes)
        
        grouped = graph.distance_from_outputs_view(grouped=True)
        
        # Should return list of NodeViews
        assert isinstance(grouped, list)

    @pytest.mark.unit
    def test_distance_with_layer_types(self, linear_chain_nodes):
        """Test distance filtered by layer types."""
        graph = Graph(linear_chain_nodes)
        
        view = graph.distance_from_outputs_view(layer_types=(nn.Conv2d,))
        
        # Should only consider Conv2d nodes
        for node in view:
            if hasattr(node, 'layer'):
                assert isinstance(node.layer, nn.Conv2d)

    @pytest.mark.unit
    def test_distance_include_output_nodes(self, linear_chain_nodes):
        """Test including output nodes in distance view."""
        graph = Graph(linear_chain_nodes)
        
        view_included = graph.distance_from_outputs_view(include_output_nodes=True)
        view_excluded = graph.distance_from_outputs_view(include_output_nodes=False)
        
        # With inclusion, should have more or equal nodes
        assert len(view_included) >= len(view_excluded)

    @pytest.mark.unit
    def test_shortest_path(self, branching_nodes):
        """Test shortest path calculation."""
        graph = Graph(branching_nodes)
        
        view = graph.distance_from_outputs_view(shortest_path=True)
        
        assert len(view) >= 1

    @pytest.mark.unit
    def test_longest_path(self, branching_nodes):
        """Test longest path calculation."""
        graph = Graph(branching_nodes)
        
        view = graph.distance_from_outputs_view(shortest_path=False)
        
        assert len(view) >= 1


# =============================================================================
# Test Graph Subgraph
# =============================================================================

class TestGraphSubgraph:
    """Tests for Graph subgraph operations."""

    @pytest.mark.unit
    def test_subgraph_basic(self, linear_chain_nodes):
        """Test creating a basic subgraph."""
        graph = Graph(linear_chain_nodes)
        
        # Get subgraph with first two nodes
        sub_nodes = [linear_chain_nodes[0], linear_chain_nodes[1]]
        subgraph = graph.subgraph(sub_nodes)
        
        assert len(subgraph) == 2

    @pytest.mark.unit
    def test_subgraph_preserve_connectivity(self, linear_chain_nodes):
        """Test subgraph with preserved connectivity."""
        graph = Graph(linear_chain_nodes)
        
        # Skip middle node but preserve connectivity
        sub_nodes = [linear_chain_nodes[0], linear_chain_nodes[2]]
        subgraph = graph.subgraph(sub_nodes, preserve_connectivity=True)
        
        assert len(subgraph) == 2

    @pytest.mark.unit
    def test_endpoints_trimmed_view(self, linear_chain_nodes):
        """Test trimming endpoints from graph."""
        graph = Graph(linear_chain_nodes)
        
        # Trim 1 from each end
        trimmed = graph.endpoints_trimmed_view(trim=1)
        
        # Should have one less node on each end
        assert len(trimmed) == 1

    @pytest.mark.unit
    def test_endpoints_trimmed_inputs_only(self, linear_chain_nodes):
        """Test trimming only input endpoints."""
        graph = Graph(linear_chain_nodes)
        
        trimmed = graph.endpoints_trimmed_view(trim_inputs=1, trim_outputs=0)
        
        assert len(trimmed) == 2

    @pytest.mark.unit
    def test_endpoints_trimmed_outputs_only(self, linear_chain_nodes):
        """Test trimming only output endpoints."""
        graph = Graph(linear_chain_nodes)
        
        trimmed = graph.endpoints_trimmed_view(trim_inputs=0, trim_outputs=1)
        
        assert len(trimmed) == 2


# =============================================================================
# Test Graph Copy
# =============================================================================

class TestGraphCopy:
    """Tests for Graph copy operations."""

    @pytest.mark.unit
    def test_graph_copy(self, linear_chain_nodes):
        """Test copying a graph."""
        graph = Graph(linear_chain_nodes)
        
        copied = graph.copy()
        
        assert len(copied) == len(graph)
        
        # Nodes should be different objects
        for orig, copy in zip(graph, copied):
            assert orig is not copy

    @pytest.mark.unit
    def test_get_nodes_from_copy(self, linear_chain_nodes):
        """Test getting copy nodes from originals."""
        view = NodeView(linear_chain_nodes)
        copied = view.copy()
        
        # Get subset
        original_subset = [linear_chain_nodes[0], linear_chain_nodes[2]]
        copy_subset = NodeView.get_nodes_from_copy(copied.nodes, original_subset)
        
        assert len(copy_subset) == 2


# =============================================================================
# Test Graph Representation
# =============================================================================

class TestGraphRepresentation:
    """Tests for Graph string representation."""

    @pytest.mark.unit
    def test_graph_repr(self, linear_chain_nodes):
        """Test Graph string representation."""
        graph = Graph(linear_chain_nodes)
        
        repr_str = repr(graph)
        
        assert 'Graph' in repr_str
        assert '3 nodes' in repr_str


# =============================================================================
# Test GraphParsingError
# =============================================================================

class TestGraphParsingError:
    """Tests for GraphParsingError exception."""

    @pytest.mark.unit
    def test_graph_parsing_error(self):
        """Test GraphParsingError can be raised."""
        with pytest.raises(GraphParsingError):
            raise GraphParsingError("Test error")

    @pytest.mark.unit
    def test_graph_parsing_error_message(self):
        """Test GraphParsingError message."""
        try:
            raise GraphParsingError("Custom message")
        except GraphParsingError as e:
            assert "Custom message" in str(e)


# =============================================================================
# Test Edge Cases
# =============================================================================

class TestGraphEdgeCases:
    """Tests for edge cases in graph operations."""

    @pytest.mark.unit
    def test_empty_distance_view(self):
        """Test distance view with single node."""
        layer = nn.Conv2d(3, 16, 3)
        node = Node(layer, native_depth=0, target='conv1')
        
        graph = Graph([node])
        
        view = graph.distance_from_outputs_view()
        
        # Single node graph should return empty view
        assert len(view) == 0

    @pytest.mark.unit
    def test_invalid_flow_raises_error(self, linear_chain_nodes):
        """Test invalid flow parameter raises error."""
        graph = Graph(linear_chain_nodes)
        
        with pytest.raises(ValueError):
            graph.dfs_view(flow='invalid')

    @pytest.mark.unit
    def test_complex_branching(self):
        """Test graph with complex branching."""
        # Create a more complex graph
        layers = [nn.Conv2d(3, 16, 3) for _ in range(5)]
        nodes = [Node(l, i, f'conv{i}') for i, l in enumerate(layers)]
        
        # Create complex connections: 0 -> 1, 0 -> 2, 1 -> 3, 2 -> 3, 3 -> 4
        nodes[1].add_input(nodes[0])
        nodes[2].add_input(nodes[0])
        nodes[3].add_input(nodes[1])
        nodes[3].add_input(nodes[2])
        nodes[4].add_input(nodes[3])
        
        graph = Graph(nodes)
        
        assert len(graph) == 5
        assert len(graph.inputs()) == 1
        assert len(graph.outputs()) == 1

    @pytest.mark.unit
    def test_nodes_property_returns_copy(self, linear_chain_nodes):
        """Test that nodes property returns a copy."""
        view = NodeView(linear_chain_nodes)
        
        nodes1 = view.nodes
        nodes2 = view.nodes
        
        # Should be different OrderedSet objects
        assert nodes1 is not nodes2


# =============================================================================
# Test Integration
# =============================================================================

class TestGraphIntegration:
    """Integration tests for graph operations."""

    @pytest.mark.unit
    def test_full_workflow(self):
        """Test a full workflow of graph creation and manipulation."""
        # Create nodes
        conv1 = Node(nn.Conv2d(3, 16, 3), 0, 'conv1')
        relu1 = Node(nn.ReLU(), 1, 'relu1')
        conv2 = Node(nn.Conv2d(16, 32, 3), 2, 'conv2')
        relu2 = Node(nn.ReLU(), 3, 'relu2')
        
        # Connect
        relu1.add_input(conv1)
        conv2.add_input(relu1)
        relu2.add_input(conv2)
        
        # Create graph
        graph = Graph([conv1, relu1, conv2, relu2])
        
        # Get computational view
        comp = graph.computational_view()
        assert len(comp) == 4
        
        # Filter for conv layers
        filtered = graph.filter(lambda n: isinstance(n.layer, nn.Conv2d))
        assert len(filtered) == 2
        
        # Get distance from outputs
        dist = graph.distance_from_outputs_view()
        assert len(dist) >= 1
        
        # Create subgraph
        sub = graph.subgraph([conv1, conv2], preserve_connectivity=True)
        assert len(sub) == 2

    @pytest.mark.unit
    def test_graph_with_attention_layer(self):
        """Test graph with attention layer."""
        conv = Node(nn.Conv2d(3, 64, 3), 0, 'conv')
        attn = Node(nn.MultiheadAttention(64, 4), 1, 'attn')
        
        attn.add_input(conv)
        
        graph = Graph([conv, attn])
        
        assert len(graph) == 2
        assert len(graph.inputs()) == 1
        assert len(graph.outputs()) == 1

    @pytest.mark.unit
    def test_graph_with_rnn_layer(self):
        """Test graph with RNN layer."""
        linear = Node(nn.Linear(32, 64), 0, 'linear')
        lstm = Node(nn.LSTM(64, 128, batch_first=True), 1, 'lstm')
        
        lstm.add_input(linear)
        
        graph = Graph([linear, lstm])
        
        assert len(graph) == 2
