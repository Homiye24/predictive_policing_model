from pathlib import Path

import numpy as np
import pandas as pd

from predictive_policing.prediction.adapter import (
    FieldReportStore,
    PredictionRequest,
    Zone17BaselinePredictor,
    extract_entities_from_narrative,
)
from predictive_policing.spatial_temporal.aggregation import (
    SpatiotemporalCube,
    compute_interval_temporal_features,
)
from predictive_policing.spatial_temporal.graph import (
    SpatialGraph,
    build_gaussian_adjacency,
    compute_pairwise_distances,
    dense_to_edge_list,
    normalize_adjacency_symmetric,
)


def _make_sample_graph_and_cube() -> tuple[SpatialGraph, SpatiotemporalCube]:
    divisions = ["Okuta Elerinla", "Akure North", "Owo"]
    categories = ["Theft", "Burglary", "Assault", "Armed Robbery"]
    coords = np.array([[7.25, 5.19], [7.32, 5.25], [7.19, 5.58]], dtype=np.float32)

    dist = compute_pairwise_distances(coords)
    adj = build_gaussian_adjacency(dist, bandwidth_sigma=25.0, distance_cutoff=50.0)
    norm_adj = normalize_adjacency_symmetric(adj)
    edge_index, edge_weights = dense_to_edge_list(adj)

    graph = SpatialGraph(
        node_names=divisions,
        centroids=coords,
        distance_matrix=dist,
        adjacency_matrix=adj,
        normalized_adjacency=norm_adj,
        edge_index=edge_index,
        edge_weights=edge_weights,
        bandwidth_sigma=25.0,
        distance_cutoff=50.0,
    )

    intervals = pd.date_range("2024-01-01", periods=10, freq="D", tz="Africa/Lagos").tolist()
    count_tensor = np.ones((10, 3, 4), dtype=np.float32)
    cube = SpatiotemporalCube(
        intervals=intervals,
        divisions=divisions,
        categories=categories,
        count_tensor=count_tensor,
        temporal_features=compute_interval_temporal_features(intervals),
        window="24h",
        timezone="Africa/Lagos",
    )
    return graph, cube


def test_baseline_predictor_outputs_where_what_when():
    graph, cube = _make_sample_graph_and_cube()
    predictor = Zone17BaselinePredictor(graph=graph, cube=cube)

    req = PredictionRequest(
        division="Okuta Elerinla",
        target_date="2026-12-21",
        time_window="16:00 - 20:00 (Evening Rush)",
        risk_factors=["Highway Corridor", "Poor Street Lighting"],
        offender_gender="Male",
        victim_gender="Female",
        severity="High",
        weapon_used="Firearm",
    )
    res = predictor.predict(req)

    assert res.where_division == "Okuta Elerinla"
    assert res.what_crime in cube.categories
    assert res.when_window == "16:00 - 20:00 (Evening Rush)"
    assert res.risk_level in ("HIGH", "MEDIUM", "LOW")
    assert 0.0 <= res.risk_score <= 100.0
    assert 0.0 <= res.confidence_pct <= 100.0
    assert len(res.top_risk_drivers) >= 1
    assert abs(sum(res.category_probabilities.values()) - 100.0) < 1.0


def test_field_report_store_roundtrip(tmp_path: Path):
    csv_path = tmp_path / "field_reports.csv"
    store = FieldReportStore(csv_path=csv_path)

    assert store.load_all().empty

    saved = store.append_report(
        division="Akure North",
        latitude=7.32,
        longitude=5.25,
        occurrence_date="2026-12-20",
        time_window="20:00 - 00:00 (Night)",
        crime_category="Armed Robbery",
        severity="High",
        weapon_used="Firearm",
        risk_factors=["Highway Corridor", "Late Night Hours"],
        offender_gender="Male",
        victim_gender="Male",
        incident_summary="Suspects intercepted vehicle near junction.",
        submitted_by_role="Frontline Officer",
    )

    assert saved["case_id"].startswith("Z17-")
    assert saved["division"] == "Akure North"

    df = store.load_all()
    assert len(df) == 1
    assert df.loc[0, "offender_gender"] == "Male"
    assert df.loc[0, "victim_gender"] == "Male"
    assert "Highway Corridor" in df.loc[0, "risk_factors"]
    assert len(str(df.loc[0, "evidence_hash"])) == 12


def test_narrative_entity_extraction_and_zone_ranking():
    graph, cube = _make_sample_graph_and_cube()
    extracted = extract_entities_from_narrative(
        "Armed robbery near Akure North highway junction at night, two men with gun, dark unlit road.",
        divisions=graph.node_names,
        categories=cube.categories,
    )
    assert extracted["division"] == "Akure North"
    assert extracted["crime_category"] == "Armed Robbery"
    assert extracted["weapon_used"] == "Firearm"
    assert extracted["offender_gender"] == "Male"
    assert "Highway Corridor" in extracted["risk_factors"]
    assert "Poor Street Lighting" in extracted["risk_factors"]

    predictor = Zone17BaselinePredictor(graph=graph, cube=cube)
    ranking = predictor.predict_zone_ranking(
        target_date="2026-12-21",
        time_window="20:00 - 00:00 (Night)",
        risk_factors=["Highway Corridor"],
    )
    assert len(ranking) == 3
    assert ranking[0].risk_score >= ranking[1].risk_score >= ranking[2].risk_score
    assert ranking[0].patrol_recommendation
