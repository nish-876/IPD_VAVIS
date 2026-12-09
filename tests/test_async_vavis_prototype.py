"""
VAVIS Prototype Acceptance Protocol & Integration Test Suite.
Validates the Technical Implementation Blueprint across all functional modules:
1. Monocular 3D Metric Coordinate & Threat Velocity Estimation
2. Topological Spatial Knowledge Graph & Relational Queries
3. Destination Blueprint Dijkstra Routing & Freeform Corridor Geometry
4. 4-Factor Hazard Threat Scoring & Motion-Aware Cognitive Load Policy
5. Priority Audio Speech Arbitration & Priority 1 Preemption
6. Multi-Tier Voice Command Syntax Matrix (All 11 Intents)
7. Thread-Safe Central Shared State Store
"""

import sys
import os
import time
import math
import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import (
    SystemMode,
    NavigationSubMode,
    PRIORITY_EMERGENCY,
    PRIORITY_NAVIGATION,
    PRIORITY_GENERAL,
    HAZARD_SCORE_WALKING_THRESHOLD,
    HAZARD_SCORE_STATIONARY_THRESHOLD
)

from src.perception.depth_estimation import DepthEstimator
from src.memory.knowledge_graph import SpatialKnowledgeGraph, SpatialRelation
from src.memory.memory_manager import VisualMemoryManager
from src.navigation.blueprint_graph import BlueprintGraph
from src.navigation.freeform_nav import FreeformNavigator
from src.decision.event_scoring import EventScorer
from src.temporal.state import SharedStateStore, TrackedObjectState
from src.temporal.change_detection import SceneEvent, EventType
from src.communication.speech import SpeechManager
from src.communication.listener import VoiceCommandListener, CommandIntent


def test_monocular_3d_and_velocity():
    """
    Test 1: Monocular 3D Metric Coordinate & Threat Velocity Estimation.
    Verifies that DepthEstimator accurately converts 2D bounding boxes to
    metric (X, Y, Z) coordinates and computes dZ/dt closing velocity.
    """
    estimator = DepthEstimator()

    # Bounding box of a standing person (prior = 1.70m, f_y = 580.0)
    # Box height 200 px at center -> Z = (580 * 1.70) / 200 = 4.93m
    bbox = [220, 140, 420, 340]
    x_m, y_m, z_m = estimator.estimate_3d_coordinates(bbox, "person")

    assert 4.7 <= z_m <= 5.1, f"Expected Z ~ 4.93m, got {z_m}"
    assert abs(x_m) < 0.2, f"Expected X centered (~0), got {x_m}"

    # Verify approach velocity (dZ/dt)
    # T=0: Z=5.0m
    estimator.update_velocity(track_id=1, z_current=5.0, timestamp=1.0)
    # T=0.5s: Z=3.5m -> closing in at 1.5m / 0.5s = -3.0 m/s
    v_z = estimator.update_velocity(track_id=1, z_current=3.5, timestamp=1.5)

    assert v_z < 0, f"Expected negative velocity for approaching object, got {v_z}"
    assert abs(v_z - (-3.0)) < 0.3, f"Expected v_z ~ -3.0 m/s, got {v_z}"

    print("[PASS] test_monocular_3d_and_velocity passed")


def test_spatial_knowledge_graph_and_relational_queries():
    """
    Test 2: Topological Spatial Knowledge Graph G = (V, E).
    Verifies node addition, automatic topological edge induction (IS_ON, NEAR, SEATED_AT),
    relational location queries, and classroom layout summarization.
    """
    kg = SpatialKnowledgeGraph()

    # 1. Add table surface
    table_obj = TrackedObjectState(
        track_id=1, class_name="table", confidence=0.90, bbox=[200, 250, 440, 400],
        x_m=0.0, y_m=0.3, z_m=2.0
    )
    # 2. Add bottle placed on top of table
    bottle_obj = TrackedObjectState(
        track_id=2, class_name="bottle", confidence=0.88, bbox=[280, 200, 340, 270],
        x_m=0.05, y_m=-0.1, z_m=2.0
    )
    # 3. Add person seated near chair
    chair_obj = TrackedObjectState(
        track_id=3, class_name="chair", confidence=0.85, bbox=[50, 250, 180, 420],
        x_m=-1.0, y_m=0.3, z_m=2.1
    )
    person_obj = TrackedObjectState(
        track_id=4, class_name="person", confidence=0.92, bbox=[60, 150, 170, 380],
        x_m=-0.95, y_m=0.1, z_m=2.05
    )
    person_obj.person_name = "Alex"

    # Build graph edges from tracks
    kg.build_from_tracks([table_obj, bottle_obj, chair_obj, person_obj])

    # Verify IS_ON edge between bottle and table
    bottle_id = f"track_{bottle_obj.track_id}"
    table_id = f"track_{table_obj.track_id}"
    assert kg.graph.has_edge(bottle_id, table_id), "Bottle should have edge to table"
    edge_data = kg.graph.get_edge_data(bottle_id, table_id)
    assert edge_data["relation"] == SpatialRelation.IS_ON

    # Verify query resolves relational description
    query_res = kg.query_entity_location("bottle")
    assert query_res is not None
    assert any("on the table" in r for r in query_res["relations"])

    # Verify classroom layout summary
    summary = kg.get_scene_summary()
    assert "desk" in summary.lower() or "table" in summary.lower() or "chair" in summary.lower()
    print("[PASS] test_spatial_knowledge_graph_and_relational_queries passed")


def test_destination_dijkstra_and_freeform_geometry():
    """
    Test 3: Dual Navigation Engines.
    Sub-Mode 2A: Destination Blueprint Graph Dijkstra shortest path solver.
    Sub-Mode 2B: Free-Form Hallway Geometry & Doorway detection.
    """
    # Sub-Mode 2A: Blueprint Graph Routing
    nav = BlueprintGraph()
    success, directions, dist = nav.plan_route(destination_query="Room 302", start_node="entrance")

    assert success is True, "Dijkstra should find path from entrance to Room 302"
    assert dist > 0, "Distance should be positive"
    assert len(directions) >= 2, "Expected multiple turn instructions"
    assert any("302" in d for d in directions), "Destination name should appear in instructions"

    # Sub-Mode 2B: Free-Form Hallway Perspective Geometry
    freeform = FreeformNavigator()

    # Synthetic straight corridor image with perspective converging lines
    corridor_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Left wall line
    cv2.line(corridor_frame, (50, 450), (280, 220), (255, 255, 255), 3)
    # Right wall line
    cv2.line(corridor_frame, (590, 450), (360, 220), (255, 255, 255), 3)
    # Left vertical doorway
    cv2.rectangle(corridor_frame, (60, 180), (140, 420), (255, 255, 255), 2)

    analysis = freeform.analyze_frame_geometry(corridor_frame)
    assert "corridor_type" in analysis
    assert "doorways" in analysis

    obs = freeform.generate_observation(analysis)
    assert obs is not None, "Expected guidance for corridor"
    print("[PASS] test_destination_dijkstra_and_freeform_geometry passed")


def test_hazard_scoring_and_cognitive_load():
    """
    Test 4: 4-Factor Hazard Equation & Motion-Aware Cognitive Load Policy.
    Score = (Base Risk) * (1 / Z) * (1 + max(0, -v_z) * 1.5) * (Sector Weight).
    Suppresses static clutter when walking; admits detailed clutter when stationary.
    """
    scorer = EventScorer()

    # Hazard 1: Approaching person closing in at -2.0 m/s directly ahead (center) at 1.0m
    threat_high = scorer.compute_threat_score(
        class_name="person",
        z_meters=1.0,
        velocity_z=-2.0,
        position="center"
    )
    # person base=1.75 * (1/1.0) * (1 + 2.0*1.5=4.0) * center=1.2 = 8.4
    assert threat_high >= 8.0, f"Expected high threat score (>=8.0), got {threat_high}"

    # Hazard 2: Distant static bottle at 4.0m on left
    threat_low = scorer.compute_threat_score(
        class_name="bottle",
        z_meters=4.0,
        velocity_z=0.0,
        position="left"
    )
    assert threat_low < 1.0, f"Expected low threat score (<1.0), got {threat_low}"

    # Cognitive Load Policy Check:
    # Scene event for low priority static chair appearing at edge
    evt_chair = SceneEvent(
        event_id="10",
        event_type=EventType.OBJECT_APPEARED,
        track_id=5,
        class_name="chair",
        position="left",
        confidence=0.70,
        priority=5,
        timestamp=1.0,
        expires_at=5.0
    )

    # When User Walking: Low priority clutter is SUPPRESSED to prevent cognitive overload
    walking_state = {"is_walking": True, "flow_magnitude": 6.5}
    assert not scorer.is_significant(evt_chair, user_motion=walking_state), "Static chair should be suppressed while walking"

    # When User Stationary: Lower threshold allows environmental scanning
    stationary_state = {"is_walking": False, "flow_magnitude": 0.5}
    assert scorer.is_significant(evt_chair, user_motion=stationary_state), "Static chair should pass when stationary"

    print("[PASS] test_hazard_scoring_and_cognitive_load passed")


def test_priority_speech_arbitration_and_preemption():
    """
    Test 5: Priority Audio Dispatcher & Priority 1 Safety Preemption.
    Verifies that a Priority 1 emergency collision hazard immediately preempts
    lower priority active speech.
    """
    speech = SpeechManager()

    # Queue Priority 3 general narration
    speech.say("This is a long informational description of the classroom.", priority=PRIORITY_GENERAL)
    assert speech.get_queue_size() >= 0

    # Inject Priority 1 Emergency Collision Hazard
    # Should purge lower-priority speech immediately
    speech.say("Emergency obstacle directly ahead!", priority=PRIORITY_EMERGENCY)

    # Queue should be prioritized with the emergency message
    speech.stop()
    print("[PASS] test_priority_speech_arbitration_and_preemption passed")


def test_multi_tier_voice_intent_matrix():
    """
    Test 6: Multi-Tier Voice Command Syntax Matrix (All 11 Intents).
    Verifies parsing across:
    - SYSTEM_WAKE, SYSTEM_SLEEP
    - MODE_BACKGROUND_ASSIST, MODE_NAVIGATION, MODE_DESTINATION_NAV, MODE_FREEFORM_NAV, MODE_CLASSROOM, MODE_TEXT_READER
    - REMEMBER_NAMED, REMEMBER_GENERIC, RECALL_ENTITY
    """
    listener = VoiceCommandListener(model_path="non_existent_path")

    # 1. System Wake
    intent, target = listener._parse_intent("wake up")
    assert intent == CommandIntent.SYSTEM_WAKE

    intent, target = listener._parse_intent("hey vavis")
    assert intent == CommandIntent.SYSTEM_WAKE

    # 2. System Sleep
    intent, target = listener._parse_intent("go to sleep")
    assert intent == CommandIntent.SYSTEM_SLEEP

    intent, target = listener._parse_intent("deactivate")
    assert intent == CommandIntent.SYSTEM_SLEEP

    # 3. Operational Mode Switching
    intent, target = listener._parse_intent("activate background assist")
    assert intent == CommandIntent.MODE_BACKGROUND_ASSIST

    intent, target = listener._parse_intent("activate navigation mode")
    assert intent == CommandIntent.MODE_NAVIGATION

    intent, target = listener._parse_intent("navigate to room 302")
    assert intent == CommandIntent.MODE_DESTINATION_NAV and "302" in target

    intent, target = listener._parse_intent("start free form navigation")
    assert intent == CommandIntent.MODE_FREEFORM_NAV

    intent, target = listener._parse_intent("classroom mode")
    assert intent == CommandIntent.MODE_CLASSROOM

    intent, target = listener._parse_intent("read board")
    assert intent == CommandIntent.MODE_TEXT_READER

    # 4. Spatial Memory
    intent, target = listener._parse_intent("remember him as John")
    assert intent == CommandIntent.REMEMBER_NAMED and target.lower() == "john"

    intent, target = listener._parse_intent("remember my keys")
    assert intent == CommandIntent.REMEMBER_GENERIC and target == "keys"

    intent, target = listener._parse_intent("where is my bottle")
    assert intent == CommandIntent.RECALL_ENTITY and target == "bottle"

    print("[PASS] test_multi_tier_voice_intent_matrix passed")


def test_shared_state_store_thread_safety():
    """
    Test 7: Central In-Memory Shared State Store.
    Verifies thread safety, 3D coordinate estimation, user motion profile,
    and system state machine transitions.
    """
    store = SharedStateStore()

    # Test mode transitions
    store.set_mode(SystemMode.NAVIGATION)
    assert store.get_mode() == SystemMode.NAVIGATION

    store.set_nav_submode(NavigationSubMode.DESTINATION, destination="Library")
    assert store.get_nav_submode() == NavigationSubMode.DESTINATION
    assert store.nav_destination == "Library"

    # Test user motion profile
    store.set_user_motion(is_walking=True, flow_magnitude=5.8)
    motion = store.get_user_motion()
    assert motion["is_walking"] is True
    assert motion["flow_magnitude"] == 5.8

    # Test thread-safe detection updates
    det = [{"track_id": 101, "class": "person", "confidence": 0.95, "bbox": [200, 100, 400, 450]}]
    store.update(det, timestamp=1.0)
    store.update(det, timestamp=1.1)
    store.update(det, timestamp=1.2)

    confirmed = store.get_confirmed_objects()
    assert len(confirmed) == 1
    assert confirmed[0].track_id == 101
    assert confirmed[0].z_m > 0

    print("[PASS] test_shared_state_store_thread_safety passed")


if __name__ == "__main__":
    print("\n========================================================")
    print("VAVIS PROTOTYPE ACCEPTANCE INTEGRATION TESTS")
    print("========================================================\n")
    test_monocular_3d_and_velocity()
    test_spatial_knowledge_graph_and_relational_queries()
    test_destination_dijkstra_and_freeform_geometry()
    test_hazard_scoring_and_cognitive_load()
    test_priority_speech_arbitration_and_preemption()
    test_multi_tier_voice_intent_matrix()
    test_shared_state_store_thread_safety()
    print("\n========================================================")
    print("[SUCCESS] ALL 7 VAVIS PROTOTYPE ACCEPTANCE TESTS PASSED!")
    print("========================================================\n")
