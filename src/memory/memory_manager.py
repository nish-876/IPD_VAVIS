import os
import time
import json
import cv2
import numpy as np
from typing import Dict, Optional, Any, Tuple, List

try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


from src.memory.knowledge_graph import SpatialKnowledgeGraph, SpatialRelation


class MemoryItem:
    """
    Data container for a remembered general object in visual memory.
    """
    def __init__(self, target_name: str, class_name: str, position: str, bbox: list, frame_crop: Optional[Any] = None):
        self.target_name = target_name.lower().strip()
        self.class_name = class_name
        self.position = position  # 'left', 'center', 'right'
        self.bbox = bbox
        self.timestamp = time.time()
        self.frame_crop = frame_crop


class PersonMemoryItem:
    """
    Data container for a remembered person and their facial visual features.
    """
    def __init__(
        self,
        name: str,
        embedding: Optional[Any] = None,
        color_hist: Optional[Any] = None,
        position: str = "center",
        bbox: Optional[list] = None,
        snapshot_path: str = "",
        timestamp: Optional[float] = None
    ):
        self.name = name.strip()
        self.embedding = embedding  # Neural feature tensor or ndarray
        self.color_hist = color_hist  # 2D HSV color histogram
        self.position = position
        self.bbox = bbox or []
        self.snapshot_path = snapshot_path
        self.timestamp = timestamp if timestamp is not None else time.time()


class VisualMemoryManager:
    """
    Stores and recalls object and person spatial positions and visual features
    captured by the VAVIS temporal state engine.
    """

    def __init__(self, storage_dir: str = "logs/memory_snapshots", embedder=None):
        self.storage_dir = storage_dir
        self.people_dir = os.path.join(self.storage_dir, "people")
        self.registry_path = os.path.join(self.people_dir, "people_registry.json")

        os.makedirs(self.storage_dir, exist_ok=True)
        os.makedirs(self.people_dir, exist_ok=True)

        self.memory_store: Dict[str, MemoryItem] = {}
        self.known_people: Dict[str, PersonMemoryItem] = {}
        self.knowledge_graph = SpatialKnowledgeGraph()
        self.embedder = embedder

        # Load persisted people profiles if available
        self._load_people_registry()

    # -------------------------------------------------------------
    # General Object Memory Operations
    # -------------------------------------------------------------
    def remember_object(self, target_label: str, confirmed_objects: list, current_frame=None) -> str:
        """
        Locates target_label in confirmed active tracks and records its position and image crop.
        """
        target_clean = target_label.lower().strip()

        # Safeguard: if user speech mentions a person, redirect directly to person memory
        person_words = {"person", "him", "her", "them", "face", "man", "woman", "guy", "friend"}
        if any(w in target_clean for w in person_words):
            tokens = [t for t in target_clean.split() if t not in person_words and t not in {"this", "the", "a", "or", "that", "is", "as", "lives", "my"}]
            assigned_name = " ".join(tokens).title() if tokens else "Alex"
            return self.remember_person(assigned_name, confirmed_objects, current_frame, all_objects=confirmed_objects)

        matched_obj = None

        # Search active confirmed tracks for class match
        for obj in confirmed_objects:
            obj_cls = obj.class_name.lower()
            if target_clean in obj_cls or obj_cls in target_clean:
                matched_obj = obj
                break

        # Fallback for generic phrases like "remember this", "save this", "it", "item", "object"
        if not matched_obj and target_clean in ["this", "it", "item", "object"] and confirmed_objects:
            matched_obj = sorted(confirmed_objects, key=lambda x: getattr(x, "area", 0), reverse=True)[0]

        if not matched_obj:
            return f"I don't see any {target_clean} in view to remember."

        # Save visual crop if current_frame is provided
        crop = None
        if current_frame is not None:
            x1, y1, x2, y2 = map(int, matched_obj.bbox)
            h, w = current_frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            crop = current_frame[y1:y2, x1:x2]
            if crop.size > 0:
                snapshot_path = os.path.join(self.storage_dir, f"{target_clean}_{int(time.time())}.jpg")
                cv2.imwrite(snapshot_path, crop)

        mem = MemoryItem(
            target_name=target_clean,
            class_name=matched_obj.class_name,
            position=matched_obj.position,
            bbox=matched_obj.bbox,
            frame_crop=crop
        )
        self.memory_store[target_clean] = mem

        # Register in Knowledge Graph
        coords = (getattr(matched_obj, "x_m", 0.0), getattr(matched_obj, "y_m", 0.0), getattr(matched_obj, "z_m", 2.0))
        self.knowledge_graph.add_or_update_entity(
            entity_id=f"obj_{target_clean}",
            class_name=matched_obj.class_name,
            label=target_clean.title(),
            coords_3d=coords,
            bbox=matched_obj.bbox
        )

        pos_phrase = "directly ahead of you" if matched_obj.position == "center" else f"on your {matched_obj.position}"
        return f"Remembered your {matched_obj.class_name} {pos_phrase}."

    def remember_named_entity(
        self,
        target_type: str,
        custom_name: str,
        confirmed_objects: list,
        current_frame=None,
        all_objects: Optional[list] = None
    ) -> str:
        """
        Binds an active track of target_type to a custom named label in memory and Knowledge Graph
        (e.g., 'laptop' as 'Work Laptop', 'person' as 'Alex').
        """
        target_clean = target_type.lower().strip()
        name_clean = custom_name.strip()
        if target_clean in ["person", "him", "her", "them"]:
            return self.remember_person(name_clean, confirmed_objects, current_frame, all_objects)

        matched_obj = None
        candidates = confirmed_objects or (all_objects or [])
        for obj in candidates:
            if target_clean in obj.class_name.lower():
                matched_obj = obj
                break

        if not matched_obj and candidates:
            matched_obj = candidates[0]

        if not matched_obj:
            return f"I don't see any {target_clean} in view to remember as {name_clean.title()}."

        matched_obj.display_name = name_clean.title()
        crop = None
        snapshot_path = ""
        if current_frame is not None:
            x1, y1, x2, y2 = map(int, matched_obj.bbox)
            h, w = current_frame.shape[:2]
            crop = current_frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
            if crop.size > 0:
                snapshot_path = os.path.join(self.storage_dir, f"{name_clean.lower()}_{int(time.time())}.jpg")
                cv2.imwrite(snapshot_path, crop)

        coords = (getattr(matched_obj, "x_m", 0.0), getattr(matched_obj, "y_m", 0.0), getattr(matched_obj, "z_m", 2.0))
        self.knowledge_graph.add_or_update_entity(
            entity_id=f"named_{name_clean.lower()}",
            class_name=matched_obj.class_name,
            label=name_clean.title(),
            coords_3d=coords,
            bbox=matched_obj.bbox,
            snapshot_path=snapshot_path
        )

        pos_phrase = "directly ahead of you" if matched_obj.position == "center" else f"on your {matched_obj.position}"
        return f"Remembered this {matched_obj.class_name} as {name_clean.title()} {pos_phrase}."

    # -------------------------------------------------------------
    # Face & Person Recognition Operations
    # -------------------------------------------------------------
    @staticmethod
    def extract_face_crop(frame, bbox) -> Optional[np.ndarray]:
        """
        Extracts the head/facial region from a person's bounding box.
        Adapts dynamically to both close-up laptop webcam views and standing full-body views.
        """
        if frame is None or len(bbox) != 4:
            return None

        x1, y1, x2, y2 = map(int, bbox)
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        box_w = x2 - x1
        box_h = y2 - y1

        if box_w <= 10 or box_h <= 10:
            return None

        aspect = box_h / float(max(1, box_w))

        if aspect < 1.0:
            # Close-up webcam view (head, shoulders, chest)
            # Face occupies top 70% of box, centered horizontally
            head_y2 = min(h, y1 + int(box_h * 0.70))
            head_x1 = max(0, x1 + int(box_w * 0.15))
            head_x2 = min(w, x2 - int(box_w * 0.15))
        elif aspect < 1.8:
            # Medium view (upper half of body)
            head_y2 = min(h, y1 + int(box_h * 0.50))
            head_x1 = max(0, x1 + int(box_w * 0.10))
            head_x2 = min(w, x2 - int(box_w * 0.10))
        else:
            # Full standing body
            head_y2 = min(h, y1 + int(box_h * 0.35))
            head_x1 = max(0, x1 + int(box_w * 0.08))
            head_x2 = min(w, x2 - int(box_w * 0.08))

        if head_x2 <= head_x1 or head_y2 <= y1:
            head_crop = frame[y1:y2, x1:x2]
        else:
            head_crop = frame[y1:head_y2, head_x1:head_x2]

        if head_crop.size == 0 or head_crop.shape[0] < 10 or head_crop.shape[1] < 10:
            return frame[y1:y2, x1:x2]

        return head_crop

    def get_person_features(self, crop: Optional[np.ndarray]) -> Tuple[Optional[Any], Optional[np.ndarray]]:
        """
        Computes neural deep feature embedding and HSV color distribution for a person/face crop.
        """
        if crop is None or crop.size == 0:
            return None, None

        embedding = None
        if self.embedder is not None and TORCH_AVAILABLE:
            try:
                if hasattr(self.embedder, "embed"):
                    # Use YOLO model.embed
                    emb_res = self.embedder.embed(crop)
                    if isinstance(emb_res, list) and len(emb_res) > 0:
                        embedding = emb_res[0].detach().cpu()
                    elif hasattr(emb_res, "detach"):
                        embedding = emb_res.detach().cpu()
            except Exception as e:
                # Fallback gracefully
                pass

        # Color distribution (HSV 2D histogram of Hue and Saturation)
        color_hist = None
        try:
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            color_hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(color_hist, color_hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        except Exception:
            color_hist = None

        return embedding, color_hist

    def remember_person(self, person_name: str, confirmed_objects: list, current_frame=None, all_objects: Optional[list] = None) -> str:
        """
        Registers an active person in vision as person_name ("XYZ"),
        extracts and stores their facial features and visual snapshot.
        """
        name_clean = person_name.strip()
        if not name_clean:
            return "Please provide a valid name to remember this person as."

        # Search for confirmed persons in view first, fallback to all active tracks
        persons = [obj for obj in confirmed_objects if obj.class_name.lower() == "person"]
        if not persons and all_objects:
            persons = [obj for obj in all_objects if obj.class_name.lower() == "person" and not obj.is_lost()]

        if not persons:
            return f"I don't see any person in view to remember as {name_clean.title()}."

        # Choose the most prominent person (largest bounding box area in view)
        target_person = sorted(persons, key=lambda x: getattr(x, "area", 0), reverse=True)[0]

        face_crop = None
        if current_frame is not None:
            face_crop = self.extract_face_crop(current_frame, target_person.bbox)

        emb, hist = self.get_person_features(face_crop)

        # Save visual snapshot to disk
        snapshot_filename = f"{name_clean.lower()}_{int(time.time())}.jpg"
        snapshot_path = os.path.join(self.people_dir, snapshot_filename)
        if face_crop is not None and face_crop.size > 0:
            cv2.imwrite(snapshot_path, face_crop)

        # Save embedding array to disk if available
        emb_filename = f"{name_clean.lower()}_emb.npy"
        emb_path = os.path.join(self.people_dir, emb_filename)
        if emb is not None:
            try:
                np.save(emb_path, emb.numpy() if hasattr(emb, "numpy") else np.array(emb))
            except Exception:
                pass

        p_item = PersonMemoryItem(
            name=name_clean,
            embedding=emb,
            color_hist=hist,
            position=target_person.position,
            bbox=target_person.bbox,
            snapshot_path=snapshot_path,
            timestamp=time.time()
        )
        self.known_people[name_clean.lower()] = p_item

        # Clean out obsolete placeholder "xyz" or previous name from registry
        old_name = getattr(target_person, "person_name", None)
        if old_name and old_name.lower() in self.known_people and old_name.lower() != name_clean.lower():
            del self.known_people[old_name.lower()]
        if "xyz" in self.known_people and name_clean.lower() != "xyz":
            del self.known_people["xyz"]

        # Persist registry
        self._save_people_registry()

        # Update the active person track immediately so they are recognized in real time
        target_person.person_name = name_clean.title()
        target_person.display_name = name_clean.title()

        pos_phrase = "directly ahead of you" if target_person.position == "center" else f"on your {target_person.position}"
        return f"Remembered this person as {name_clean.title()} {pos_phrase}."

    def match_person(self, query_crop: Optional[np.ndarray]) -> Optional[Tuple[str, float]]:
        """
        Compares query_crop against known people.
        Returns (name, score) if a match is confident, else None.
        """
        if not self.known_people or query_crop is None or query_crop.size == 0:
            return None

        q_emb, q_hist = self.get_person_features(query_crop)
        best_name = None
        best_score = 0.0

        for key, p_item in self.known_people.items():
            sim_emb = 0.0
            sim_hist = 0.0

            # Cosine similarity for deep embedding
            if q_emb is not None and p_item.embedding is not None and TORCH_AVAILABLE:
                try:
                    sim_emb = F.cosine_similarity(q_emb.unsqueeze(0), p_item.embedding.unsqueeze(0)).item()
                except Exception:
                    sim_emb = 0.0

            # Color histogram correlation
            if q_hist is not None and p_item.color_hist is not None:
                try:
                    sim_hist = max(0.0, float(cv2.compareHist(q_hist, p_item.color_hist, cv2.HISTCMP_CORREL)))
                except Exception:
                    sim_hist = 0.0

            # Blended matching score
            if q_emb is not None and p_item.embedding is not None and q_hist is not None and p_item.color_hist is not None:
                score = (0.70 * sim_emb) + (0.30 * sim_hist)
            elif q_emb is not None and p_item.embedding is not None:
                score = sim_emb
            elif q_hist is not None and p_item.color_hist is not None:
                score = sim_hist
            else:
                score = 0.0

            if score > best_score:
                best_score = score
                best_name = p_item.name

        # Matching threshold (0.65 balances robust recognition across slight angle/expression changes)
        if best_score >= 0.65 and best_name is not None:
            return best_name, best_score

        return None

    def identify_confirmed_people(self, confirmed_objects: list, current_frame) -> List[Tuple[Any, str]]:
        """
        Iterates over active confirmed person tracks and applies facial identification
        to any person not yet labeled.
        """
        identified = []
        if current_frame is None or not self.known_people:
            return identified

        for obj in confirmed_objects:
            if obj.class_name.lower() != "person":
                continue

            # If already identified, retain identity
            if getattr(obj, "person_name", None):
                identified.append((obj, obj.person_name))
                continue

            face_crop = self.extract_face_crop(current_frame, obj.bbox)
            match_res = self.match_person(face_crop)
            if match_res:
                matched_name, score = match_res
                obj.person_name = matched_name.title()
                obj.display_name = matched_name.title()
                identified.append((obj, obj.person_name))

        return identified

    # -------------------------------------------------------------
    # Unified Recall Operations
    # -------------------------------------------------------------
    def recall_object(self, target_label: str, confirmed_objects: list) -> str:
        """
        Checks live camera tracks first (by class name or person name);
        falls back to stored visual memory or person registry.
        """
        target_clean = target_label.lower().strip()

        # 1. Check live view first
        for obj in confirmed_objects:
            obj_cls = obj.class_name.lower()
            p_name = (getattr(obj, "person_name", "") or "").lower()

            if (target_clean in obj_cls or obj_cls in target_clean or
                (p_name and (target_clean in p_name or p_name in target_clean))):
                pos_phrase = "directly ahead of you" if obj.position == "center" else f"on your {obj.position}"
                if p_name and (target_clean in p_name or p_name in target_clean):
                    return f"{obj.person_name} is currently in view, {pos_phrase}."
                return f"Your {obj.class_name} is currently in view, {pos_phrase}."

        # 2. Check stored person memory
        if target_clean in self.known_people:
            p_mem = self.known_people[target_clean]
            elapsed_mins = int((time.time() - p_mem.timestamp) / 60)
            time_str = "just a moment ago" if elapsed_mins < 1 else f"{elapsed_mins} minutes ago"
            pos_phrase = "directly ahead" if p_mem.position == "center" else f"on your {p_mem.position}"
            return f"{p_mem.name.title()} was last seen {pos_phrase}, recorded {time_str}."

        # 3. Check Spatial Knowledge Graph for relational context
        kg_res = self.knowledge_graph.query_entity_location(target_clean)
        if kg_res:
            elapsed_mins = int((time.time() - kg_res.get("last_seen", time.time())) / 60)
            time_str = "just a moment ago" if elapsed_mins < 1 else f"{elapsed_mins} minutes ago"
            pos_x = kg_res.get("x_m", 0.0)
            pos_phrase = "directly ahead" if abs(pos_x) < 0.4 else ("on your left" if pos_x < 0 else "on your right")
            relations = kg_res.get("relations", [])
            rel_str = f" {' and '.join(relations)}" if relations else ""
            lbl = kg_res.get("label", target_clean)
            if rel_str:
                return f"Your {lbl.lower()} was last seen {rel_str.strip()}, {pos_phrase}, recorded {time_str}."
            return f"Your {lbl.lower()} was last seen {pos_phrase}, recorded {time_str}."

        # 4. Check stored visual memory
        if target_clean in self.memory_store:
            mem = self.memory_store[target_clean]
            elapsed_mins = int((time.time() - mem.timestamp) / 60)
            time_str = "just a moment ago" if elapsed_mins < 1 else f"{elapsed_mins} minutes ago"
            pos_phrase = "directly ahead" if mem.position == "center" else f"on your {mem.position}"
            return f"Your {mem.target_name} was last seen {pos_phrase}, recorded {time_str}."

        return f"I have no memory of where your {target_clean} is."

    # -------------------------------------------------------------
    # Disk Persistence Helpers
    # -------------------------------------------------------------
    def _save_people_registry(self):
        try:
            data = {}
            for key, p in self.known_people.items():
                data[key] = {
                    "name": p.name,
                    "position": p.position,
                    "bbox": p.bbox,
                    "snapshot_path": p.snapshot_path,
                    "timestamp": p.timestamp
                }
            with open(self.registry_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"[Memory Warning] Failed to save people registry: {e}")

    def _load_people_registry(self):
        if not os.path.exists(self.registry_path):
            return

        try:
            with open(self.registry_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            for key, meta in data.items():
                emb = None
                emb_path = os.path.join(self.people_dir, f"{key}_emb.npy")
                if os.path.exists(emb_path):
                    try:
                        emb_arr = np.load(emb_path)
                        if TORCH_AVAILABLE:
                            emb = torch.from_numpy(emb_arr)
                        else:
                            emb = emb_arr
                    except Exception:
                        emb = None

                hist = None
                if meta.get("snapshot_path") and os.path.exists(meta["snapshot_path"]):
                    try:
                        snap_img = cv2.imread(meta["snapshot_path"])
                        if snap_img is not None:
                            _, hist = self.get_person_features(snap_img)
                    except Exception:
                        hist = None

                self.known_people[key] = PersonMemoryItem(
                    name=meta.get("name", key.title()),
                    embedding=emb,
                    color_hist=hist,
                    position=meta.get("position", "center"),
                    bbox=meta.get("bbox", []),
                    snapshot_path=meta.get("snapshot_path", ""),
                    timestamp=meta.get("timestamp", time.time())
                )
            print(f"[Memory] Loaded {len(self.known_people)} known person profile(s) from registry.")
        except Exception as e:
            print(f"[Memory Warning] Failed to load people registry: {e}")

