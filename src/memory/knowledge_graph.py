import time
import math
import networkx as nx
from typing import Dict, List, Optional, Tuple, Any


class SpatialRelation:
    IS_ON = "IS_ON"
    LEFT_OF = "LEFT_OF"
    RIGHT_OF = "RIGHT_OF"
    AHEAD_OF = "AHEAD_OF"
    BEHIND = "BEHIND"
    NEAR = "NEAR"
    SEATED_AT = "SEATED_AT"
    INSIDE = "INSIDE"


class SpatialKnowledgeGraph:
    """
    Directed Spatial Knowledge Graph G = (V, E) representing entities (Nodes V)
    and spatial/topological relationships (Edges E).
    Enables relational spatial queries (e.g., "Where are my keys?", "Who is at the desk?").
    """

    def __init__(self):
        self.graph = nx.DiGraph()
        self.last_updated = time.time()

    def add_or_update_entity(
        self,
        entity_id: str,
        class_name: str,
        label: Optional[str] = None,
        coords_3d: Optional[Tuple[float, float, float]] = None,
        bbox: Optional[List[int]] = None,
        snapshot_path: str = "",
        timestamp: Optional[float] = None
    ):
        """
        Adds or updates an entity node in the Knowledge Graph.
        """
        now = timestamp if timestamp is not None else time.time()
        coords = coords_3d or (0.0, 0.0, 2.0)
        display_label = label or class_name

        self.graph.add_node(
            entity_id,
            class_name=class_name.lower(),
            label=display_label.strip(),
            name_clean=display_label.lower().strip(),
            x_m=coords[0],
            y_m=coords[1],
            z_m=coords[2],
            bbox=bbox or [],
            snapshot_path=snapshot_path,
            last_seen=now
        )
        self.last_updated = now

    def add_relation(self, source_id: str, relation: str, target_id: str, confidence: float = 1.0):
        """
        Adds a directed spatial relation edge: (source) --[relation]--> (target).
        """
        if self.graph.has_node(source_id) and self.graph.has_node(target_id):
            self.graph.add_edge(source_id, target_id, relation=relation, confidence=confidence)

    def build_from_tracks(self, tracks: List[Any], current_timestamp: Optional[float] = None):
        """
        Constructs and updates nodes and dynamic topological relationships
        between all active confirmed tracks in the scene.
        """
        now = current_timestamp if current_timestamp is not None else time.time()

        # 1. Update/Add all active tracks as Nodes
        active_ids = []
        for obj in tracks:
            entity_id = f"track_{obj.track_id}"
            active_ids.append(entity_id)

            disp = getattr(obj, "person_name", None) or getattr(obj, "display_name", None) or obj.class_name
            self.add_or_update_entity(
                entity_id=entity_id,
                class_name=obj.class_name,
                label=disp,
                coords_3d=(obj.x_m, obj.y_m, obj.z_m),
                bbox=obj.bbox,
                timestamp=now
            )

        # 2. Compute dynamic spatial edges between co-located objects
        for i in range(len(tracks)):
            for j in range(i + 1, len(tracks)):
                o1 = tracks[i]
                o2 = tracks[j]
                id1 = f"track_{o1.track_id}"
                id2 = f"track_{o2.track_id}"

                # Calculate 3D Euclidean distance
                dist_3d = math.sqrt(
                    (o1.x_m - o2.x_m) ** 2 +
                    (o1.y_m - o2.y_m) ** 2 +
                    (o1.z_m - o2.z_m) ** 2
                )

                # Proximity Edge: NEAR (< 1.2 meters)
                if dist_3d <= 1.2:
                    self.add_relation(id1, SpatialRelation.NEAR, id2)
                    self.add_relation(id2, SpatialRelation.NEAR, id1)

                # Vertical Stacking / Support: IS_ON
                # e.g., small item (bottle/laptop/keys) on top of furniture (table/desk)
                surface_classes = {"table", "desk", "bench"}
                item_classes = {"bottle", "cup", "laptop", "book", "backpack", "mouse", "keyboard", "phone", "keys"}

                if o2.class_name.lower() in surface_classes and o1.class_name.lower() in item_classes:
                    # Check 2D bounding box intersection and vertical placement
                    x1_a, y1_a, x2_a, y2_a = o1.bbox
                    x1_b, y1_b, x2_b, y2_b = o2.bbox
                    # Bottom of item near or above surface
                    if (x1_a >= x1_b - 50 and x2_a <= x2_b + 50) and (y2_a >= y1_b - 30 and y2_a <= y2_b):
                        self.add_relation(id1, SpatialRelation.IS_ON, id2)

                elif o1.class_name.lower() in surface_classes and o2.class_name.lower() in item_classes:
                    x1_a, y1_a, x2_a, y2_a = o2.bbox
                    x1_b, y1_b, x2_b, y2_b = o1.bbox
                    if (x1_a >= x1_b - 50 and x2_a <= x2_b + 50) and (y2_a >= y1_b - 30 and y2_a <= y2_b):
                        self.add_relation(id2, SpatialRelation.IS_ON, id1)

                # Seating Relation: Person SEATED_AT Chair / Desk
                if o1.class_name.lower() == "person" and o2.class_name.lower() in {"chair", "desk"}:
                    if dist_3d <= 1.0:
                        self.add_relation(id1, SpatialRelation.SEATED_AT, id2)
                elif o2.class_name.lower() == "person" and o1.class_name.lower() in {"chair", "desk"}:
                    if dist_3d <= 1.0:
                        self.add_relation(id2, SpatialRelation.SEATED_AT, id1)

                # Horizontal Ordering: LEFT_OF / RIGHT_OF
                if o1.x_m < o2.x_m - 0.40:
                    self.add_relation(id1, SpatialRelation.LEFT_OF, id2)
                    self.add_relation(id2, SpatialRelation.RIGHT_OF, id1)
                elif o1.x_m > o2.x_m + 0.40:
                    self.add_relation(id1, SpatialRelation.RIGHT_OF, id2)
                    self.add_relation(id2, SpatialRelation.LEFT_OF, id1)

    def query_entity_location(self, query: str) -> Optional[dict]:
        """
        Locates an entity by name or class and resolves its relational spatial context.
        Returns dictionary with entity info and connected relational sentences.
        """
        q = query.lower().strip()
        matched_node = None
        matched_id = None

        # Search nodes by label or class
        for node_id, data in self.graph.nodes(data=True):
            name_clean = data.get("name_clean", "")
            cls_name = data.get("class_name", "")
            if q == name_clean or q in name_clean or q in cls_name:
                matched_id = node_id
                matched_node = data
                break

        if not matched_node:
            return None

        # Find outward relationships (e.g., keys IS_ON desk)
        relations_text = []
        for _, target_id, edge_data in self.graph.out_edges(matched_id, data=True):
            rel = edge_data.get("relation")
            target_data = self.graph.nodes[target_id]
            target_label = target_data.get("label", target_data.get("class_name", "object"))

            if rel == SpatialRelation.IS_ON:
                relations_text.append(f"on the {target_label}")
            elif rel == SpatialRelation.SEATED_AT:
                relations_text.append(f"seated at the {target_label}")
            elif rel == SpatialRelation.NEAR:
                relations_text.append(f"near the {target_label}")

        return {
            "entity_id": matched_id,
            "label": matched_node.get("label", query),
            "class_name": matched_node.get("class_name", ""),
            "x_m": matched_node.get("x_m", 0.0),
            "y_m": matched_node.get("y_m", 0.0),
            "z_m": matched_node.get("z_m", 2.0),
            "last_seen": matched_node.get("last_seen", time.time()),
            "relations": relations_text
        }

    def get_scene_summary(self) -> str:
        """
        Generates a structured educational room layout summary.
        Used by CLASSROOM_EXPLORATION Mode.
        """
        if self.graph.number_of_nodes() == 0:
            return "The scene is currently open and clear of detected objects."

        desks = []
        chairs = []
        people = []
        items_on_surfaces = []
        others = []

        for node_id, data in self.graph.nodes(data=True):
            cls = data.get("class_name", "")
            label = data.get("label", cls)
            z = data.get("z_m", 2.0)
            x = data.get("x_m", 0.0)
            pos_str = "ahead" if abs(x) < 0.5 else ("on your left" if x < 0 else "on your right")

            if cls in {"table", "desk"}:
                desks.append(f"desk {pos_str} at {z:.1f} meters")
            elif cls == "chair":
                chairs.append(f"chair {pos_str} at {z:.1f} meters")
            elif cls == "person":
                people.append(f"{label} {pos_str} at {z:.1f} meters")
            else:
                others.append(label)

        # Check surface placements
        for u, v, d in self.graph.edges(data=True):
            if d.get("relation") == SpatialRelation.IS_ON:
                u_lbl = self.graph.nodes[u].get("label", "item")
                v_lbl = self.graph.nodes[v].get("label", "surface")
                items_on_surfaces.append(f"{u_lbl} on {v_lbl}")

        parts = []
        if people:
            parts.append(f"People in view: {', '.join(people)}.")
        if desks:
            parts.append(f"Workstations: {', '.join(desks)}.")
        if chairs:
            parts.append(f"Seating: {len(chairs)} chair{'s' if len(chairs)>1 else ''} detected.")
        if items_on_surfaces:
            parts.append(f"Items placed: {', '.join(items_on_surfaces)}.")
        if not parts and others:
            parts.append(f"Objects detected: {', '.join(others[:4])}.")

        return " ".join(parts)

