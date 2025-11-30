"""
Quantum Network Topology Parser for SeQUeNCe
Parses JSON topology and creates network objects
"""

from sequence.kernel.timeline import Timeline
from sequence.topology.node import BSMNode
from sequence.components.memory import Memory
from sequence.components.optical_channel import QuantumChannel, ClassicalChannel
from enum import Enum
from typing import Dict, List, Tuple, Union, Any
import json


class NodeType(Enum):
    """Node types - use this instead of error-prone string literals"""
    PLAYER = "player"
    BSM = "bsm"


class NetworkParseError(Exception):
    """Custom exception for network parsing errors"""
    pass


def parse_network(json_path_or_dict: Union[str, Dict]) -> Dict[str, Any]:
    """
    Parse network topology from JSON file or dictionary.

    Args:
        json_path_or_dict: Path to JSON file or config dict

    Returns:
        Network dict with timeline, nodes, node_types, and links
    """
    # Load config
    if isinstance(json_path_or_dict, str):
        with open(json_path_or_dict, 'r') as f:
            config = json.load(f)
    else:
        config = json_path_or_dict

    # Validate required keys
    required = {'stop_time', 'nodes', 'links'}
    missing = required - set(config.keys())
    if missing:
        raise NetworkParseError(f"Missing required keys: {missing}")

    # Create timeline
    timeline = Timeline(config['stop_time'])

    # Parse nodes
    nodes = {}
    node_types = {}
    bsm_specs = {}

    for name, spec in config['nodes'].items():
        if 'type' not in spec:
            raise NetworkParseError(f"Node '{name}' missing 'type' field")

        try:
            node_type = NodeType(spec['type'])
        except ValueError:
            raise NetworkParseError(
                f"Invalid node type '{spec['type']}' for node '{name}'. "
                f"Must be one of: {[t.value for t in NodeType]}"
            )

        node_types[name] = node_type

        if node_type == NodeType.PLAYER:
            # Get parameters with defaults
            fidelity = spec.get('fidelity', 1.0)
            efficiency = spec.get('efficiency', 1.0)
            coherence_time = spec.get('coherence_time', -1)
            wavelength = spec.get('wavelength', 500)

            # Validate: don't accept garbage input
            if not 0 <= fidelity <= 1:
                raise NetworkParseError(f"Node '{name}': fidelity must be in [0, 1], got {fidelity}")
            if not 0 <= efficiency <= 1:
                raise NetworkParseError(f"Node '{name}': efficiency must be in [0, 1], got {efficiency}")

            memory = Memory(
                f"{name}_memory", timeline,
                fidelity=fidelity,
                frequency=0,
                efficiency=efficiency,
                coherence_time=coherence_time,
                wavelength=wavelength
            )
            # Uniform storage: all nodes use same structure
            nodes[name] = {'type': 'memory', 'component': memory}

        elif node_type == NodeType.BSM:
            efficiency = spec.get('efficiency', 1.0)
            if not 0 <= efficiency <= 1:
                raise NetworkParseError(f"BSM '{name}': efficiency must be in [0, 1], got {efficiency}")
            bsm_specs[name] = efficiency

    # Track BSM connections
    bsm_connections = {}
    links = []

    for link in config['links']:
        node1 = link['from']
        node2 = link['to']

        # Validation
        if node1 not in node_types:
            raise NetworkParseError(f"Link references unknown node: {node1}")
        if node2 not in node_types:
            raise NetworkParseError(f"Link references unknown node: {node2}")

        # Track BSM connections
        for node_name in [node1, node2]:
            if node_types[node_name] == NodeType.BSM:
                other_node = node2 if node_name == node1 else node1
                if node_types[other_node] == NodeType.PLAYER:
                    if node_name not in bsm_connections:
                        bsm_connections[node_name] = []
                    bsm_connections[node_name].append(other_node)

        # Get link parameters
        distance = link.get('distance', 1000)
        attenuation = link.get('attenuation', 0.0)

        # Physics check: validate physical constraints
        if distance <= 0:
            raise NetworkParseError(f"Link distance must be positive, got {distance}")
        if attenuation < 0:
            raise NetworkParseError(f"Link attenuation cannot be negative, got {attenuation}")

        link_type = link.get('type', 'both')

        qc = None
        cc = None

        if link_type in ['quantum', 'both']:
            qc = QuantumChannel(
                f"qc_{node1}_{node2}", timeline,
                distance=distance, attenuation=attenuation
            )

        if link_type in ['classical', 'both']:
            cc = ClassicalChannel(f"cc_{node1}_{node2}", timeline, distance=distance)

        links.append((node1, node2, qc, cc))

    # Create BSM nodes
    for bsm_name, efficiency in bsm_specs.items():
        if bsm_name not in bsm_connections:
            raise NetworkParseError(
                f"BSM '{bsm_name}' has no player connections (needs exactly 2)"
            )

        players = bsm_connections[bsm_name]
        if len(players) != 2:
            raise NetworkParseError(
                f"BSM '{bsm_name}' must connect to exactly 2 players, got {len(players)}: {players}"
            )

        bsm_node = BSMNode(bsm_name, timeline, players)
        # Uniform storage: all nodes use same structure
        nodes[bsm_name] = {'type': 'bsm', 'component': bsm_node}

    return {
        'timeline': timeline,
        'nodes': nodes,
        'node_types': node_types,
        'links': links
    }


def get_topology_pairs(network: Dict) -> List[Tuple[str, str, str]]:
    """
    Extract BSM topology connections.

    WARNING: This is NOT extracting entangled pairs. Entanglement happens
    at runtime after BSM measurements. This just shows the topology.

    Args:
        network: Network dict from parse_network()

    Returns:
        list: [(player1, player2, bsm_node), ...]
    """
    pairs = []

    for node_name, node_type in network['node_types'].items():
        if node_type == NodeType.BSM:
            # Find players connected to this BSM
            connected_players = []
            for n1, n2, qc, cc in network['links']:
                if n1 == node_name and network['node_types'][n2] == NodeType.PLAYER:
                    connected_players.append(n2)
                elif n2 == node_name and network['node_types'][n1] == NodeType.PLAYER:
                    connected_players.append(n1)

            if len(connected_players) == 2:
                pairs.append((connected_players[0], connected_players[1], node_name))

    return pairs