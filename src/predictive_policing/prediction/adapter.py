"""Model Adapter & Field Report Persistence for the Zone 17 Web Portal.

Provides:
1. A clean plug-and-play `BasePredictor` interface and `Zone17BaselinePredictor`
   so the Web App works end-to-end today and can swap in any trained `.pkl`, `.pt`,
   `.h5`, or Python inference script with minimal changes.
2. `FieldReportStore` for saving and loading frontline officer crime submissions
   (including Risk Factors, Offender Gender, and Victim Gender) to disk.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from predictive_policing.spatial_temporal.aggregation import SpatiotemporalCube
from predictive_policing.spatial_temporal.graph import SpatialGraph

LAGOS_TZ = ZoneInfo("Africa/Lagos")

RISK_FACTOR_OPTIONS: tuple[str, ...] = (
    "Poor Street Lighting",
    "Highway Corridor",
    "Market Day / High Crowd",
    "Late Night Hours",
    "Isolated Area",
    "Border / Transit Route",
    "Known Hotspot Proximity",
    "Commercial / Bank Zone",
)

GENDER_OPTIONS: tuple[str, ...] = (
    "Unknown",
    "Male",
    "Female",
    "Multiple / Mixed",
)

SEVERITY_OPTIONS: tuple[str, ...] = (
    "Low",
    "Medium",
    "High",
    "Critical",
)

WEAPON_OPTIONS: tuple[str, ...] = (
    "None / Unarmed",
    "Firearm",
    "Cutlass / Knife",
    "Blunt Object",
    "Other / Unknown",
)

TIME_WINDOW_OPTIONS: tuple[str, ...] = (
    "00:00 - 04:00 (Late Night)",
    "04:00 - 08:00 (Early Morning)",
    "08:00 - 12:00 (Morning)",
    "12:00 - 16:00 (Afternoon)",
    "16:00 - 20:00 (Evening Rush)",
    "20:00 - 00:00 (Night)",
)


@dataclass(frozen=True)
class PredictionRequest:
    """Structured input passed from the Web App UI to the prediction backend."""

    division: str
    target_date: str
    time_window: str
    risk_factors: list[str] = field(default_factory=list)
    offender_gender: str = "Unknown"
    victim_gender: str = "Unknown"
    severity: str = "Medium"
    weapon_used: str = "Other / Unknown"
    incident_summary: str = ""


@dataclass(frozen=True)
class PredictionResult:
    """Standardized layman-friendly output returned by any prediction backend."""

    where_division: str
    where_lat: float
    where_lon: float
    nearby_divisions: list[str]
    what_crime: str
    when_window: str
    target_date: str
    risk_level: str  # "HIGH", "MEDIUM", "LOW"
    risk_score: float  # 0.0 to 100.0
    confidence_pct: float  # 0.0 to 100.0
    category_probabilities: dict[str, float]
    top_risk_drivers: list[tuple[str, float]]
    explanation: str
    patrol_recommendation: str
    model_source: str


class PredictorBackend(Protocol):
    """Protocol that any trained model adapter must satisfy."""

    def predict(self, request: PredictionRequest) -> PredictionResult:
        """Run crime prediction for the given scenario."""


class Zone17BaselinePredictor:
    """Plug-and-play spatial-temporal baseline predictor.

    Uses the real Zone 17 SpatialGraph (coordinates & highway connectivity) and
    SpatiotemporalCube (historical category frequencies) combined with risk-factor,
    time-window, and severity signals. Replace or subclass `predict()` to plug in
    a trained `.pkl`, `.pt`, or `.h5` model.
    """

    def __init__(self, graph: SpatialGraph, cube: SpatiotemporalCube) -> None:
        self.graph = graph
        self.cube = cube
        self._node_lookup = {name: idx for idx, name in enumerate(graph.node_names)}

    def _get_coordinates(self, division: str) -> tuple[float, float]:
        idx = self._node_lookup.get(division, 0)
        lat = float(self.graph.centroids[idx, 0])
        lon = float(self.graph.centroids[idx, 1])
        return lat, lon

    def _get_nearby_divisions(self, division: str, limit: int = 3) -> list[str]:
        if division not in self._node_lookup:
            return []
        idx = self._node_lookup[division]
        weights = self.graph.adjacency_matrix[idx]
        neighbors = [
            (self.graph.node_names[j], float(weights[j]))
            for j in range(self.graph.num_nodes)
            if j != idx and weights[j] > 0
        ]
        neighbors.sort(key=lambda item: item[1], reverse=True)
        return [name for name, _ in neighbors[:limit]]

    def predict(self, request: PredictionRequest) -> PredictionResult:
        lat, lon = self._get_coordinates(request.division)
        nearby = self._get_nearby_divisions(request.division)

        categories = list(self.cube.categories) or [
            "Theft",
            "Burglary",
            "Assault",
            "Armed Robbery",
            "Homicide",
        ]
        scores = {cat: 1.0 for cat in categories}

        # 1. Historical cube frequency signal for this division
        if request.division in self.cube.divisions:
            div_idx = self.cube.divisions.index(request.division)
            div_counts = np.sum(self.cube.count_tensor[:, div_idx, :], axis=0)
            total = float(np.sum(div_counts))
            if total > 0:
                for c_idx, cat in enumerate(categories):
                    scores[cat] += float(div_counts[c_idx] / total) * 4.0

        # 2. Risk-factor domain weighting
        drivers: list[tuple[str, float]] = []
        risk_boost = 0.0

        rf_weights = {
            "Highway Corridor": ("Armed Robbery", 2.2, 24.0),
            "Late Night Hours": ("Burglary", 2.0, 22.0),
            "Poor Street Lighting": ("Armed Robbery", 1.8, 19.0),
            "Market Day / High Crowd": ("Theft", 2.4, 21.0),
            "Commercial / Bank Zone": ("Armed Robbery", 2.1, 23.0),
            "Isolated Area": ("Assault", 1.7, 18.0),
            "Border / Transit Route": ("Armed Robbery", 1.9, 20.0),
            "Known Hotspot Proximity": ("Theft", 1.6, 25.0),
        }

        for factor in request.risk_factors:
            if factor in rf_weights:
                target_cat, cat_boost, driver_pct = rf_weights[factor]
                if target_cat in scores:
                    scores[target_cat] += cat_boost
                drivers.append((factor, driver_pct))
                risk_boost += 8.5

        # 3. Time-window and weapon signals
        if "Night" in request.time_window or "Evening" in request.time_window:
            risk_boost += 12.0
            drivers.append((f"Time Window ({request.time_window.split(' ')[0]})", 18.0))
            for cat in ("Armed Robbery", "Burglary"):
                if cat in scores:
                    scores[cat] += 1.2
        else:
            drivers.append((f"Time Window ({request.time_window.split(' ')[0]})", 10.0))

        if request.weapon_used == "Firearm":
            risk_boost += 18.0
            drivers.append(("Weapon Indicator: Firearm", 26.0))
            if "Armed Robbery" in scores:
                scores["Armed Robbery"] += 3.0
        elif request.weapon_used == "Cutlass / Knife":
            risk_boost += 12.0
            drivers.append(("Weapon Indicator: Cutlass / Knife", 17.0))
            if "Assault" in scores:
                scores["Assault"] += 1.8

        if request.severity in ("High", "Critical"):
            risk_boost += 10.0
            drivers.append((f"Severity Level: {request.severity}", 16.0))

        if nearby:
            drivers.append((f"Spatial Spillover ({', '.join(nearby[:2])})", 14.0))

        # Normalize probabilities
        total_score = sum(scores.values())
        probs = {cat: round((val / total_score) * 100.0, 1) for cat, val in scores.items()}
        top_crime = max(probs, key=lambda k: probs[k])
        confidence = min(94.5, max(42.0, probs[top_crime] * 1.45))

        base_risk = 34.0 + risk_boost
        risk_score = round(min(96.0, max(18.0, base_risk)), 1)
        if risk_score >= 70.0:
            risk_level = "HIGH"
        elif risk_score >= 45.0:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        # Normalize top drivers for clean visualization
        drivers.sort(key=lambda item: item[1], reverse=True)
        top_drivers = drivers[:5]
        driver_sum = sum(w for _, w in top_drivers) or 1.0
        normalized_drivers = [(name, round((w / driver_sum) * 100.0, 1)) for name, w in top_drivers]

        nearby_str = ", ".join(nearby) if nearby else "isolated corridor"
        rf_str = (
            ", ".join(request.risk_factors[:3])
            if request.risk_factors
            else "historical division baseline"
        )
        explanation = (
            f"{request.division} Division shows a {risk_level} ({risk_score:.0f}/100) risk "
            f"for {top_crime} during {request.time_window} on {request.target_date}. "
            f"Primary drivers: {rf_str}, with spatial spillover links to {nearby_str}."
        )

        if risk_level == "HIGH":
            patrol_recommendation = (
                f"Deploy 2 rapid-response patrol units to {request.division} during "
                f"{request.time_window} and place {nearby_str} checkpoints on standby."
            )
        elif risk_level == "MEDIUM":
            patrol_recommendation = (
                f"Schedule targeted visibility patrols in {request.division} during "
                f"{request.time_window} focusing on {rf_str}."
            )
        else:
            patrol_recommendation = (
                f"Maintain standard community patrol coverage in {request.division}; "
                "no emergency reallocation required."
            )

        return PredictionResult(
            where_division=request.division,
            where_lat=lat,
            where_lon=lon,
            nearby_divisions=nearby,
            what_crime=top_crime,
            when_window=request.time_window,
            target_date=request.target_date,
            risk_level=risk_level,
            risk_score=risk_score,
            confidence_pct=round(confidence, 1),
            category_probabilities=probs,
            top_risk_drivers=normalized_drivers,
            explanation=explanation,
            patrol_recommendation=patrol_recommendation,
            model_source="Zone 17 Spatial-Temporal Baseline Adapter (Plug-and-Play Ready)",
        )

    def predict_zone_ranking(
        self,
        *,
        target_date: str,
        time_window: str,
        risk_factors: list[str] | None = None,
    ) -> list[PredictionResult]:
        """Rank all Zone 17 divisions from highest to lowest predicted risk."""
        results = [
            self.predict(
                PredictionRequest(
                    division=div,
                    target_date=target_date,
                    time_window=time_window,
                    risk_factors=list(risk_factors or []),
                )
            )
            for div in self.graph.node_names
        ]
        results.sort(key=lambda r: r.risk_score, reverse=True)
        return results


def extract_entities_from_narrative(
    text: str,
    divisions: list[str],
    categories: list[str],
) -> dict[str, object]:
    """Extract structured policing attributes from a free-text or voice-dictated narrative."""
    lowered = text.lower()
    extracted: dict[str, object] = {}

    for div in divisions:
        if div.lower() in lowered:
            extracted["division"] = div
            break

    category_keywords = {
        "Armed Robbery": ("robbery", "robbed", "robbers", "snatch", "hijack", "gunmen"),
        "Burglary": ("burglary", "broke into", "break-in", "shop broken", "house broken"),
        "Theft": ("theft", "stole", "stolen", "pickpocket", "shoplift", "phone stolen"),
        "Assault": ("assault", "attack", "fight", "beaten", "stabbed", "injured"),
        "Homicide": ("homicide", "murder", "killed", "dead body", "corpse"),
    }
    for cat in categories:
        if cat.lower() in lowered:
            extracted["crime_category"] = cat
            break
    if "crime_category" not in extracted:
        for cat, kws in category_keywords.items():
            if cat in categories and any(kw in lowered for kw in kws):
                extracted["crime_category"] = cat
                break

    if any(w in lowered for w in ("gun", "pistol", "rifle", "ak-47", "firearm", "shot")):
        extracted["weapon_used"] = "Firearm"
        extracted["severity"] = "Critical"
    elif any(w in lowered for w in ("cutlass", "knife", "machete", "dagger")):
        extracted["weapon_used"] = "Cutlass / Knife"
        extracted["severity"] = "High"
    elif any(w in lowered for w in ("stick", "iron", "rod", "bottle", "club")):
        extracted["weapon_used"] = "Blunt Object"
        extracted["severity"] = "Medium"

    detected_risks: list[str] = []
    risk_keywords = {
        "Poor Street Lighting": ("dark", "no light", "poor lighting", "unlit", "blackout"),
        "Highway Corridor": ("highway", "expressway", "junction", "road", "transit"),
        "Market Day / High Crowd": ("market", "crowd", "busy", "festival", "garage"),
        "Late Night Hours": ("night", "midnight", "11pm", "12am", "1am", "2am", "late"),
        "Isolated Area": ("isolated", "bush", "lonely", "farm", "quiet"),
        "Border / Transit Route": ("border", "checkpoint", "boundary", "interstate"),
        "Commercial / Bank Zone": ("bank", "atm", "pos", "commercial", "shop"),
    }
    for rf_label, kws in risk_keywords.items():
        if any(kw in lowered for kw in kws):
            detected_risks.append(rf_label)
    if detected_risks:
        extracted["risk_factors"] = detected_risks

    if any(w in lowered for w in ("two men", "male suspect", "men ", "boy", "guy", "he ")):
        extracted["offender_gender"] = "Male"
    elif any(w in lowered for w in ("female suspect", "woman ", "lady", "she ")):
        extracted["offender_gender"] = "Female"

    return extracted


class FieldReportStore:
    """Persistent CSV store for frontline officer crime data submissions."""

    COLUMNS: tuple[str, ...] = (
        "case_id",
        "submitted_at",
        "submitted_by_role",
        "division",
        "latitude",
        "longitude",
        "occurrence_date",
        "time_window",
        "crime_category",
        "severity",
        "weapon_used",
        "risk_factors",
        "offender_gender",
        "victim_gender",
        "incident_summary",
        "evidence_hash",
    )

    def __init__(self, csv_path: Path | str = "data/processed/field_reports.csv") -> None:
        self.csv_path = Path(csv_path)

    def load_all(self) -> pd.DataFrame:
        if not self.csv_path.exists():
            return pd.DataFrame(columns=self.COLUMNS)
        df = pd.read_csv(self.csv_path)
        for col in self.COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df[list(self.COLUMNS)]

    def append_report(
        self,
        *,
        division: str,
        latitude: float,
        longitude: float,
        occurrence_date: str,
        time_window: str,
        crime_category: str,
        severity: str,
        weapon_used: str,
        risk_factors: list[str],
        offender_gender: str,
        victim_gender: str,
        incident_summary: str,
        submitted_by_role: str = "Officer",
    ) -> dict[str, str | float]:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        existing = self.load_all()
        now = datetime.now(tz=LAGOS_TZ)
        seq = len(existing) + 1
        case_id = f"Z17-{now.strftime('%Y%m%d')}-{seq:04d}"

        submitted_at = now.strftime("%Y-%m-%d %H:%M WAT")
        summary_clean = incident_summary.strip() or "No narrative provided."
        hash_payload = (
            f"{case_id}|{submitted_at}|{division}|{latitude:.5f}|{longitude:.5f}|{summary_clean}"
        )
        evidence_hash = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()[:12].upper()

        record: dict[str, str | float] = {
            "case_id": case_id,
            "submitted_at": submitted_at,
            "submitted_by_role": submitted_by_role,
            "division": division,
            "latitude": round(float(latitude), 5),
            "longitude": round(float(longitude), 5),
            "occurrence_date": occurrence_date,
            "time_window": time_window,
            "crime_category": crime_category,
            "severity": severity,
            "weapon_used": weapon_used,
            "risk_factors": "; ".join(risk_factors) if risk_factors else "None specified",
            "offender_gender": offender_gender,
            "victim_gender": victim_gender,
            "incident_summary": summary_clean,
            "evidence_hash": evidence_hash,
        }

        updated = pd.concat([existing, pd.DataFrame([record])], ignore_index=True)
        updated.to_csv(self.csv_path, index=False)
        return record
