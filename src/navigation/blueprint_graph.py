import os
import json
import networkx as nx
from typing import Dict, List, Optional, Tuple


class BlueprintGraph:
    """
    Sub-Mode 2A: Destination-Based Navigation Engine.
    Ingests a lightweight JSON topological blueprint graph G_floor = (V, E)
    and uses Dijkstra's shortest-path algorithm to generate step-by-step
    auditory routing instructions for academic environments.
    """

    def __init__(self, blueprint_file: str = "src/navigation/data/academic_blueprint.json"):
        self.blueprint_file = blueprint_file
        self.graph = nx.Graph()
        self.nodes_data: Dict[str, dict] = {}
        self.current_node: str = "entrance"

        self.load_blueprint()

    def load_blueprint(self):
        """Loads and parses the floor blueprint JSON file."""
        if not os.path.exists(self.blueprint_file):
            print(f"[Navigation Warning] Blueprint file '{self.blueprint_file}' not found.")
            return

        try:
            with open(self.blueprint_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.nodes_data = data.get("nodes", {})
            self.graph.clear()

            # Add nodes
            for node_id, meta in self.nodes_data.items():
                self.graph.add_node(node_id, **meta)

            # Add edges with bidirectional travel support
            for edge in data.get("edges", []):
                u = edge.get("from")
                v = edge.get("to")
                dist = float(edge.get("distance_m", 5.0))
                direction = edge.get("direction", "straight")
                instruction = edge.get("instruction", f"Proceed towards {v}")

                self.graph.add_edge(
                    u, v,
                    weight=dist,
                    distance_m=dist,
                    direction=direction,
                    instruction=instruction
                )

            print(f"[Navigation] Loaded blueprint with {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} corridor edges.")
        except Exception as e:
            print(f"[Navigation Error] Failed to load blueprint: {e}")

    def resolve_destination_node(self, query: str) -> Optional[str]:
        """
        Resolves spoken destination strings (e.g. 'room 302', 'library', 'lab')
        to canonical blueprint node IDs.
        """
        q = query.lower().replace("-", " ").strip()

        # Direct ID match
        clean_key = q.replace(" ", "_")
        if clean_key in self.nodes_data:
            return clean_key

        # Substring search in node names and landmarks
        for node_id, meta in self.nodes_data.items():
            name = meta.get("name", "").lower()
            if q in name or name in q:
                return node_id
            for landmark in meta.get("landmarks", []):
                if q in landmark.lower():
                    return node_id

        # Common aliases
        alias_map = {
            "301": "room_301",
            "302": "room_302",
            "robotics": "room_301",
            "ai": "room_302",
            "computer": "computer_lab",
            "lab": "computer_lab",
            "restroom": "restroom",
            "washroom": "restroom",
            "bathroom": "restroom",
            "library": "library",
            "exit": "entrance",
            "entrance": "entrance"
        }
        for alias, node_id in alias_map.items():
            if alias in q and node_id in self.nodes_data:
                return node_id

        return None

    def plan_route(self, destination_query: str, start_node: Optional[str] = None) -> Tuple[bool, List[str], float]:
        """
        Solves shortest path using Dijkstra algorithm.
        Returns:
            (success: bool, step_instructions: List[str], total_distance_m: float)
        """
        start = start_node or self.current_node
        dest_node = self.resolve_destination_node(destination_query)

        if not dest_node:
            return False, [f"Destination '{destination_query}' was not found in the building blueprint."], 0.0

        if start == dest_node:
            dest_name = self.nodes_data.get(dest_node, {}).get("name", dest_node)
            return True, [f"You have arrived at your destination, {dest_name}."], 0.0

        try:
            path = nx.shortest_path(self.graph, source=start, target=dest_node, weight="weight")
            total_dist = nx.shortest_path_length(self.graph, source=start, target=dest_node, weight="weight")

            instructions = []
            dest_name = self.nodes_data.get(dest_node, {}).get("name", dest_node)
            instructions.append(f"Starting navigation to {dest_name}. Total distance is {int(total_dist)} meters.")

            for i in range(len(path) - 1):
                u = path[i]
                v = path[i + 1]
                edge_data = self.graph.get_edge_data(u, v)
                inst = edge_data.get("instruction", f"Walk towards {v}.")
                instructions.append(inst)

            instructions.append(f"You have arrived at {dest_name}.")
            return True, instructions, total_dist

        except (nx.NetworkXNoPath, nx.NodeNotFound) as e:
            return False, [f"No accessible route found to {destination_query}."], 0.0

