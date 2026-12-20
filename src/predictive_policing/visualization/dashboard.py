"""Interactive Two-Role Web Application for Zone 17 Predictive Policing.

Built with NiceGUI and Plotly featuring:
- Role-Based Access Control (Frontline Officer vs. Command Administrator)
- Module A: Officer Crime Data Collection Portal (with Risk Factors, Gender & GPS)
- Module B: Layman-Friendly Predictive Output Dashboard (WHERE / WHAT / WHEN + XAI)
- Module C: Spatial-Temporal Analytics (Network Map, Space-Time Cube, Trends, Lookback)
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from nicegui import ui

from predictive_policing.prediction.adapter import (
    GENDER_OPTIONS,
    RISK_FACTOR_OPTIONS,
    SEVERITY_OPTIONS,
    TIME_WINDOW_OPTIONS,
    WEAPON_OPTIONS,
    FieldReportStore,
    PredictionRequest,
    PredictionResult,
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
from predictive_policing.spatial_temporal.io import (
    load_spatial_graph,
    load_spatiotemporal_cube,
)

LAGOS_TZ = ZoneInfo("Africa/Lagos")

DEMO_USERS: dict[str, dict[str, str]] = {
    "officer": {
        "password": "zone17officer",
        "role": "officer",
        "label": "Frontline Officer",
        "badge_color": "blue",
    },
    "admin": {
        "password": "zone17admin",
        "role": "admin",
        "label": "Command Administrator",
        "badge_color": "indigo",
    },
}


def _create_fallback_demo_data() -> tuple[SpatialGraph, SpatiotemporalCube]:
    """Create a realistic Zone 17 demo graph and cube if processed files are not on disk."""
    divisions = [
        "Okuta Elerinla",
        "Akure North",
        "Owo",
        "Ado Central",
        "Ikole",
        "Idanre",
        "Ondo Town",
        "Ikere",
    ]
    categories = ["Theft", "Burglary", "Assault", "Armed Robbery", "Homicide"]

    coords = np.array(
        [
            [7.25, 5.19],  # Okuta Elerinla
            [7.32, 5.25],  # Akure North
            [7.19, 5.58],  # Owo
            [7.62, 5.22],  # Ado Central
            [7.79, 5.51],  # Ikole
            [7.11, 5.11],  # Idanre
            [7.09, 4.84],  # Ondo Town
            [7.50, 5.23],  # Ikere
        ],
        dtype=np.float32,
    )

    n = len(divisions)
    dist = compute_pairwise_distances(coords)
    raw_adj = build_gaussian_adjacency(dist, bandwidth_sigma=25.0, distance_cutoff=50.0)
    norm_adj = normalize_adjacency_symmetric(raw_adj)
    edge_index, edge_weights = dense_to_edge_list(raw_adj)

    graph = SpatialGraph(
        node_names=divisions,
        centroids=coords,
        distance_matrix=dist,
        adjacency_matrix=raw_adj,
        normalized_adjacency=norm_adj,
        edge_index=edge_index,
        edge_weights=edge_weights,
        bandwidth_sigma=25.0,
        distance_cutoff=50.0,
    )

    t = 90
    intervals = pd.date_range("2024-01-01", periods=t, freq="D", tz="Africa/Lagos").tolist()
    c = len(categories)

    rng = np.random.default_rng(42)
    count_tensor = np.zeros((t, n, c), dtype=np.float32)
    for _ in range(350):
        t_i = int(rng.integers(0, t))
        n_i = int(rng.integers(0, n))
        c_i = int(rng.integers(0, c))
        count_tensor[t_i, n_i, c_i] += 1.0

    temp_features = compute_interval_temporal_features(intervals)

    cube = SpatiotemporalCube(
        intervals=intervals,
        divisions=divisions,
        categories=categories,
        count_tensor=count_tensor,
        temporal_features=temp_features,
        window="24h",
        timezone="Africa/Lagos",
    )

    return graph, cube


def build_plotly_spatial_map(
    graph: SpatialGraph,
    map_style: str = "osm",
) -> go.Figure:
    """Build an interactive geographic network map of Police Zone 17 stations."""
    lats = graph.centroids[:, 0]
    lons = graph.centroids[:, 1]
    names = graph.node_names

    edge_index = graph.edge_index
    edge_weights = graph.edge_weights

    hover_texts = [
        f"<b>{name} Division</b><br>Lat: {lats[i]:.4f}°N<br>Lon: {lons[i]:.4f}°E"
        for i, name in enumerate(names)
    ]

    fig = go.Figure()

    if map_style == "osm" and hasattr(go, "Scattermap"):
        if edge_index.shape[1] > 0 and edge_weights.size > 0:
            edge_lats: list[float | None] = []
            edge_lons: list[float | None] = []
            for idx in range(edge_index.shape[1]):
                src = int(edge_index[0, idx])
                dst = int(edge_index[1, idx])
                if src < dst:
                    edge_lats.extend([float(lats[src]), float(lats[dst]), None])
                    edge_lons.extend([float(lons[src]), float(lons[dst]), None])

            fig.add_trace(
                go.Scattermap(
                    lat=edge_lats,
                    lon=edge_lons,
                    mode="lines",
                    line={"width": 3, "color": "rgba(37, 99, 235, 0.65)"},
                    hoverinfo="none",
                    name="Spatial Highway Links",
                )
            )

        fig.add_trace(
            go.Scattermap(
                lat=lats,
                lon=lons,
                mode="markers+text",
                text=names,
                textposition="top right",
                hovertext=hover_texts,
                hoverinfo="text",
                marker={"size": 15, "color": "#dc2626"},
                name="Police Stations",
            )
        )

        center_lat = float(np.mean(lats)) if len(lats) > 0 else 7.3
        center_lon = float(np.mean(lons)) if len(lons) > 0 else 5.3

        fig.update_layout(
            title="<b>Zone 17 Police Division Spatial Network (OpenStreetMap)</b>",
            map_style="open-street-map",
            map_zoom=8.0,
            map_center={"lat": center_lat, "lon": center_lon},
            margin={"l": 10, "r": 10, "t": 45, "b": 10},
            height=520,
        )
        return fig

    if edge_index.shape[1] > 0 and edge_weights.size > 0:
        edge_x: list[float | None] = []
        edge_y: list[float | None] = []
        for idx in range(edge_index.shape[1]):
            src = int(edge_index[0, idx])
            dst = int(edge_index[1, idx])
            if src < dst:
                edge_x.extend([float(lons[src]), float(lons[dst]), None])
                edge_y.extend([float(lats[src]), float(lats[dst]), None])

        fig.add_trace(
            go.Scatter(
                x=edge_x,
                y=edge_y,
                mode="lines",
                line={"width": 2.5, "color": "rgba(37, 99, 235, 0.6)"},
                hoverinfo="none",
                name="Spatial Connectivity (Gaussian)",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=lons,
            y=lats,
            mode="markers+text",
            text=names,
            textposition="top center",
            hovertext=hover_texts,
            hoverinfo="text",
            marker={
                "size": 16,
                "color": "#dc2626",
                "line": {"width": 2, "color": "#ffffff"},
            },
            name="Police Divisions",
        )
    )

    fig.update_layout(
        title="<b>Zone 17 Police Division Spatial Network (Schematic Grid)</b>",
        xaxis_title="Longitude (°E)",
        yaxis_title="Latitude (°N)",
        margin={"l": 40, "r": 40, "t": 45, "b": 40},
        hovermode="closest",
        plot_bgcolor="#f8fafc",
        height=520,
    )
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor="#e2e8f0")
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor="#e2e8f0")
    return fig


def build_plotly_prediction_map(
    graph: SpatialGraph,
    result: PredictionResult,
) -> go.Figure:
    """Build an OpenStreetMap centered on the predicted hotspot division."""
    lats = graph.centroids[:, 0]
    lons = graph.centroids[:, 1]
    names = graph.node_names

    risk_color = (
        "#dc2626"
        if result.risk_level == "HIGH"
        else ("#d97706" if result.risk_level == "MEDIUM" else "#059669")
    )

    fig = go.Figure()

    if hasattr(go, "Scattermap"):
        # Neighboring stations
        other_lats, other_lons, other_names = [], [], []
        for i, name in enumerate(names):
            if name != result.where_division:
                other_lats.append(float(lats[i]))
                other_lons.append(float(lons[i]))
                other_names.append(name)

        if other_names:
            fig.add_trace(
                go.Scattermap(
                    lat=other_lats,
                    lon=other_lons,
                    mode="markers+text",
                    text=other_names,
                    textposition="top right",
                    marker={"size": 11, "color": "#475569"},
                    name="Other Divisions",
                )
            )

        # Outer pulse ring + target hotspot pin
        fig.add_trace(
            go.Scattermap(
                lat=[result.where_lat],
                lon=[result.where_lon],
                mode="markers",
                marker={"size": 36, "color": risk_color, "opacity": 0.28},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scattermap(
                lat=[result.where_lat],
                lon=[result.where_lon],
                mode="markers+text",
                text=[f"HOTSPOT: {result.where_division}"],
                textposition="top center",
                hovertext=[
                    (
                        f"<b>{result.where_division}</b><br>"
                        f"Predicted Crime: {result.what_crime}<br>"
                        f"Risk: {result.risk_level} ({result.risk_score}/100)"
                    )
                ],
                hoverinfo="text",
                marker={"size": 18, "color": risk_color},
                name=f"Predicted Hotspot ({result.risk_level})",
            )
        )

        fig.update_layout(
            map_style="open-street-map",
            map_zoom=9.2,
            map_center={"lat": result.where_lat, "lon": result.where_lon},
            margin={"l": 0, "r": 0, "t": 10, "b": 0},
            height=380,
            legend={"orientation": "h", "y": -0.05},
        )
        return fig

    fig.add_trace(
        go.Scatter(
            x=lons,
            y=lats,
            mode="markers+text",
            text=names,
            textposition="top center",
            marker={"size": 12, "color": "#64748b"},
            name="Divisions",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[result.where_lon],
            y=[result.where_lat],
            mode="markers",
            marker={"size": 24, "color": risk_color},
            name="Predicted Hotspot",
        )
    )
    fig.update_layout(height=380, margin={"l": 20, "r": 20, "t": 20, "b": 20})
    return fig


def build_plotly_driver_chart(result: PredictionResult) -> go.Figure:
    """Build a horizontal bar chart of category probabilities for layman clarity."""
    items = sorted(result.category_probabilities.items(), key=lambda x: x[1])
    cats = [k for k, _ in items]
    vals = [v for _, v in items]
    colors = ["#2563eb" if c == result.what_crime else "#cbd5e1" for c in cats]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=cats,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in vals],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="<b>Predicted Crime Type Probability Breakdown</b>",
        xaxis_title="Likelihood (%)",
        xaxis={"range": [0, max(vals or [50]) * 1.22]},
        margin={"l": 20, "r": 30, "t": 40, "b": 30},
        plot_bgcolor="#ffffff",
        height=280,
    )
    return fig


def build_plotly_cube_heatmap(
    cube: SpatiotemporalCube, category: str = "All Categories", colorscale: str = "YlOrRd"
) -> go.Figure:
    """Build an interactive heatmap for the Space-Time Cube."""
    if category == "All Categories":
        matrix = cube.total_counts_by_node.T
    else:
        c_idx = cube.categories.index(category) if category in cube.categories else 0
        matrix = cube.count_tensor[:, :, c_idx].T

    date_strs = [ts.strftime("%Y-%m-%d") for ts in cube.intervals]

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=date_strs,
            y=cube.divisions,
            colorscale=colorscale,
            colorbar={"title": "Incidents"},
            hovertemplate="<b>%{y}</b><br>Date: %{x}<br>Count: %{z}<extra></extra>",
        )
    )

    fig.update_layout(
        title=(
            f"<b>Spatiotemporal Crime Cube (Space × Time Density)</b><br>"
            f"Category: {category} | Sparsity: {cube.sparsity:.1%}"
        ),
        xaxis_title="Date",
        yaxis_title="Police Division",
        margin={"l": 40, "r": 40, "t": 60, "b": 40},
        height=460,
    )
    return fig


def build_plotly_crime_trends(cube: SpatiotemporalCube) -> go.Figure:
    """Build multi-category time-series line chart."""
    cat_counts = np.sum(cube.count_tensor, axis=1)
    date_strs = [ts.strftime("%Y-%m-%d") for ts in cube.intervals]

    fig = go.Figure()
    for c_idx, cat_name in enumerate(cube.categories):
        fig.add_trace(
            go.Scatter(
                x=date_strs,
                y=cat_counts[:, c_idx],
                mode="lines",
                name=cat_name,
                line={"width": 2},
            )
        )

    fig.update_layout(
        title="<b>Zone 17 Crime Category Timeline (Total Counts Across Divisions)</b>",
        xaxis_title="Date",
        yaxis_title="Incident Count",
        margin={"l": 40, "r": 40, "t": 50, "b": 40},
        hovermode="x unified",
        plot_bgcolor="#f8fafc",
        height=430,
    )
    return fig


def _inject_clean_styles() -> None:
    """Inject modern SaaS typography and subtle clean card styling."""
    ui.add_head_html(
        """
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
        <style>
            * { box-sizing: border-box; }
            body {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
                background-color: #f1f5f9;
                color: #0f172a;
                overflow-x: hidden;
            }
            body.body--dark {
                background-color: #0f172a;
                color: #f8fafc;
            }
            .clean-card {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 14px;
                box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
                min-width: 0;
            }
            body.body--dark .clean-card {
                background: #1e293b;
                border-color: #334155;
                color: #f1f5f9;
            }
            body.body--dark .text-slate-900,
            body.body--dark .text-slate-800,
            body.body--dark .text-slate-700 {
                color: #f1f5f9 !important;
            }
            body.body--dark .text-slate-600,
            body.body--dark .text-slate-500 {
                color: #94a3b8 !important;
            }
            body.body--dark .bg-slate-50 {
                background-color: #0f172a !important;
                border-color: #334155 !important;
            }
        </style>
        """
    )


def create_dashboard(
    graph: SpatialGraph | None = None,
    cube: SpatiotemporalCube | None = None,
    data_dir: Path | str = "data/processed",
) -> None:
    """Render the full Two-Role NiceGUI Web Application."""
    _inject_clean_styles()
    proc_dir = Path(data_dir)

    if graph is None:
        try:
            graph = load_spatial_graph(proc_dir)
        except (FileNotFoundError, KeyError, ValueError):
            graph = None

    if cube is None:
        try:
            cube = load_spatiotemporal_cube(proc_dir, prefix="spatiotemporal_cube_24h")
        except (FileNotFoundError, KeyError, ValueError):
            cube = None

    if graph is None or cube is None:
        demo_graph, demo_cube = _create_fallback_demo_data()
        graph = graph or demo_graph
        cube = cube or demo_cube
        using_demo = True
    else:
        using_demo = False

    predictor = Zone17BaselinePredictor(graph=graph, cube=cube)
    report_store = FieldReportStore(csv_path=proc_dir / "field_reports.csv")

    ui.colors(
        primary="#1e3a8a",
        secondary="#2563eb",
        accent="#f59e0b",
        positive="#10b981",
        negative="#ef4444",
        info="#3b82f6",
    )

    state: dict[str, str | None] = {"role": None, "username": None}
    root_container = ui.column().classes("w-full min-h-screen bg-slate-100")

    def render_app() -> None:
        root_container.clear()
        with root_container:
            if state["role"] is None:
                _render_login_view(state=state, on_login=render_app, using_demo=using_demo)
            else:
                _render_authenticated_workspace(
                    state=state,
                    on_logout=render_app,
                    graph=graph,
                    cube=cube,
                    predictor=predictor,
                    report_store=report_store,
                    using_demo=using_demo,
                )

    render_app()


def _render_login_view(
    *,
    state: dict[str, str | None],
    on_login,
    using_demo: bool,
) -> None:
    """Render a sleek, centered Role-Based Login screen."""
    with (
        ui.column().classes("w-full min-h-screen items-center justify-center p-6"),
        ui.card().classes("clean-card w-full max-w-md p-8 gap-5"),
    ):
        with ui.row().classes("items-center gap-3"):
            with ui.element("div").classes(
                "w-12 h-12 rounded-xl bg-blue-900 flex items-center justify-center text-white"
            ):
                ui.icon("shield", size="28px").classes("text-amber-400")
            with ui.column().classes("gap-0"):
                ui.label("Zone 17 Command Portal").classes("text-xl font-bold text-slate-900")
                ui.label("Ondo & Ekiti Predictive Policing System").classes(
                    "text-xs text-slate-500"
                )

        ui.separator()

        ui.label("Sign in to your operational role").classes("text-sm font-semibold text-slate-700")
        username_input = (
            ui.input("Username", placeholder="officer or admin")
            .classes("w-full")
            .props("outlined dense")
        )
        password_input = (
            ui.input("Password", password=True, password_toggle_button=True)
            .classes("w-full")
            .props("outlined dense")
        )
        error_label = ui.label("").classes("text-xs text-red-600 font-medium")
        error_label.visible = False

        def attempt_login() -> None:
            uname = (username_input.value or "").strip().lower()
            pwd = password_input.value or ""
            user = DEMO_USERS.get(uname)
            if user and user["password"] == pwd:
                state["role"] = user["role"]
                state["username"] = uname
                on_login()
            else:
                error_label.text = "Invalid username or password. Use quick-access below."
                error_label.visible = True

        ui.button("Sign In", on_click=attempt_login, icon="login").classes(
            "w-full bg-blue-900 text-white font-semibold py-2 rounded-lg"
        )

        ui.separator()
        ui.label("Quick Demo Access (For Evaluation)").classes(
            "text-xs uppercase tracking-wider text-slate-400 font-semibold"
        )

        def quick_enter(role_key: str) -> None:
            state["role"] = DEMO_USERS[role_key]["role"]
            state["username"] = role_key
            on_login()

        with ui.element("div").classes("w-full grid grid-cols-1 sm:grid-cols-2 gap-3"):
            ui.button(
                "Officer (Input Only)",
                on_click=lambda: quick_enter("officer"),
                icon="badge",
            ).props("outline").classes("w-full text-blue-900 text-xs font-semibold py-2")
            ui.button(
                "Admin (Full AI)",
                on_click=lambda: quick_enter("admin"),
                icon="admin_panel_settings",
            ).props("outline").classes("w-full text-indigo-900 text-xs font-semibold py-2")

        with ui.element("div").classes(
            "w-full bg-slate-50 border border-slate-200 rounded-lg p-3 text-xs text-slate-600"
        ):
            ui.label("Demo Credentials:").classes("font-bold text-slate-700 mb-1")
            ui.label("• Officer: officer / zone17officer")
            ui.label("• Admin: admin / zone17admin")

        mode_text = "Demo Mode (Baseline)" if using_demo else "Real Processed Data Active"
        ui.label(f"System Status: {mode_text}").classes(
            "text-center text-xs text-slate-400 w-full mt-1"
        )


def _render_authenticated_workspace(
    *,
    state: dict[str, str | None],
    on_logout,
    graph: SpatialGraph,
    cube: SpatiotemporalCube,
    predictor: Zone17BaselinePredictor,
    report_store: FieldReportStore,
    using_demo: bool,
) -> None:
    """Render the clean top bar and role-scoped functional modules."""
    is_admin = state["role"] == "admin"
    role_meta = DEMO_USERS.get(state["username"] or "officer", DEMO_USERS["officer"])

    # Clean Header Bar
    with ui.row().classes(
        "w-full bg-slate-900 text-white px-4 sm:px-6 py-3 items-center justify-between flex-wrap gap-3 shadow-sm"
    ):
        with ui.row().classes("items-center gap-3"):
            ui.icon("shield", size="28px").classes("text-amber-400")
            with ui.column().classes("gap-0"):
                ui.label("Police Zone 17 Predictive Policing").classes(
                    "text-base sm:text-lg font-bold leading-tight"
                )
                ui.label("Ondo & Ekiti State Commands | Decision Support").classes(
                    "text-xs text-slate-300"
                )

        with ui.row().classes("items-center gap-2 flex-wrap"):
            if using_demo:
                ui.badge("DEMO PREVIEW", color="amber").classes("text-slate-900 font-bold")
            else:
                ui.badge("REAL PROCESSED DATA", color="green").classes("font-bold")

            ui.badge(role_meta["label"], color=role_meta["badge_color"]).classes(
                "font-semibold px-3 py-1"
            )

            dark_mode = ui.dark_mode()
            ui.button(
                "Night Mode",
                on_click=dark_mode.toggle,
                icon="dark_mode",
            ).props("flat dense text-color=white").classes("text-xs font-medium")

            def do_logout() -> None:
                state["role"] = None
                state["username"] = None
                on_logout()

            ui.button("Switch Role", on_click=do_logout, icon="logout").props(
                "flat dense text-color=white"
            ).classes("text-xs font-medium")

    # Main Content Container
    with ui.column().classes("w-full max-w-7xl mx-auto px-3 sm:px-6 py-4 sm:py-6 gap-5"):
        if is_admin:
            with (
                ui.tabs()
                .classes(
                    "w-full bg-white rounded-xl border border-slate-200 px-2 text-slate-700 font-semibold"
                )
                .props("mobile-arrows outside-arrows dense") as main_tabs
            ):
                tab_predict = ui.tab("Crime Prediction (Admin)", icon="psychology")
                tab_intake = ui.tab("Officer Data Collection", icon="edit_note")
                tab_analytics = ui.tab("Spatial-Temporal Analytics", icon="insights")

            with ui.tab_panels(main_tabs, value=tab_predict).classes("w-full bg-transparent"):
                with ui.tab_panel(tab_predict).classes("p-0 pt-2"):
                    _render_prediction_module(
                        graph=graph,
                        predictor=predictor,
                        report_store=report_store,
                    )
                with ui.tab_panel(tab_intake).classes("p-0 pt-2"):
                    _render_officer_intake_module(
                        graph=graph,
                        cube=cube,
                        report_store=report_store,
                        role_label=role_meta["label"],
                    )
                with ui.tab_panel(tab_analytics).classes("p-0 pt-2"):
                    _render_analytics_module(graph=graph, cube=cube)
        else:
            # Frontline Officer View: Data Collection Only
            with ui.row().classes(
                "w-full bg-blue-50 border border-blue-200 rounded-xl px-4 py-3 items-center gap-3"
            ):
                ui.icon("info", color="primary")
                ui.label(
                    "Frontline Officer Access: You can log field crime incidents below. "
                    "Predictive hotspot outputs are restricted to Command Administrators."
                ).classes("text-sm text-blue-900 font-medium")

            _render_officer_intake_module(
                graph=graph,
                cube=cube,
                report_store=report_store,
                role_label=role_meta["label"],
            )


def _render_officer_intake_module(
    *,
    graph: SpatialGraph,
    cube: SpatiotemporalCube,
    report_store: FieldReportStore,
    role_label: str,
) -> None:
    """Module A: Frontline Officer Crime Data Collection Portal."""
    coord_lookup = {
        name: (float(graph.centroids[i, 0]), float(graph.centroids[i, 1]))
        for i, name in enumerate(graph.node_names)
    }
    divisions = list(graph.node_names)
    categories = list(cube.categories) or [
        "Theft",
        "Burglary",
        "Assault",
        "Armed Robbery",
        "Homicide",
    ]
    today_str = datetime.now(tz=LAGOS_TZ).strftime("%Y-%m-%d")

    with ui.element("div").classes("w-full grid grid-cols-1 lg:grid-cols-2 gap-5 items-start"):
        # Left Card: Incident Entry Form
        with ui.card().classes("clean-card w-full p-4 sm:p-6 gap-4"):
            with ui.row().classes("items-center justify-between w-full flex-wrap gap-2"):
                with ui.column().classes("gap-0"):
                    ui.label("Field Crime Incident Intake").classes(
                        "text-lg font-bold text-slate-900"
                    )
                    ui.label(
                        "Digital Pocket Notebook entry — auto-tags GPS & enriches predictive pipeline"
                    ).classes("text-xs text-slate-500")
                ui.badge("LIVE CAPTURE", color="green").classes("font-semibold")

            ui.separator()

            with ui.element("div").classes("w-full grid grid-cols-1 sm:grid-cols-2 gap-3"):
                div_select = (
                    ui.select(divisions, value=divisions[0], label="Division / Outpost")
                    .classes("w-full")
                    .props("outlined dense")
                )
                date_input = (
                    ui.input("Occurrence Date", value=today_str)
                    .classes("w-full")
                    .props("outlined dense type=date")
                )

            init_lat, init_lon = coord_lookup[divisions[0]]
            with ui.element("div").classes("w-full grid grid-cols-1 sm:grid-cols-3 gap-3"):
                lat_input = (
                    ui.number("Latitude (°N)", value=round(init_lat, 4), format="%.4f")
                    .classes("w-full")
                    .props("outlined dense")
                )
                lon_input = (
                    ui.number("Longitude (°E)", value=round(init_lon, 4), format="%.4f")
                    .classes("w-full")
                    .props("outlined dense")
                )
                time_select = (
                    ui.select(
                        list(TIME_WINDOW_OPTIONS),
                        value=TIME_WINDOW_OPTIONS[4],
                        label="Time Window",
                    )
                    .classes("w-full")
                    .props("outlined dense")
                )

            def sync_coords() -> None:
                lat, lon = coord_lookup.get(div_select.value, (7.25, 5.19))
                lat_input.value = round(lat, 4)
                lon_input.value = round(lon, 4)

            div_select.on("update:model-value", lambda _: sync_coords())

            with ui.element("div").classes("w-full grid grid-cols-1 sm:grid-cols-3 gap-3"):
                cat_select = (
                    ui.select(categories, value=categories[0], label="Crime Category")
                    .classes("w-full")
                    .props("outlined dense")
                )
                sev_select = (
                    ui.select(list(SEVERITY_OPTIONS), value="Medium", label="Severity")
                    .classes("w-full")
                    .props("outlined dense")
                )
                weapon_select = (
                    ui.select(
                        list(WEAPON_OPTIONS),
                        value=WEAPON_OPTIONS[0],
                        label="Weapon Used",
                    )
                    .classes("w-full")
                    .props("outlined dense")
                )

            # New Enrichment Fields requested by Mr Omiyeniyi
            risk_select = (
                ui.select(
                    list(RISK_FACTOR_OPTIONS),
                    multiple=True,
                    value=["Poor Street Lighting"],
                    label="Observed Risk Factors (Select all that apply)",
                )
                .classes("w-full")
                .props("outlined dense use-chips")
            )

            with ui.element("div").classes("w-full grid grid-cols-1 sm:grid-cols-2 gap-3"):
                offender_gender = (
                    ui.select(
                        list(GENDER_OPTIONS),
                        value="Unknown",
                        label="Offender Gender",
                    )
                    .classes("w-full")
                    .props("outlined dense")
                )
                victim_gender = (
                    ui.select(
                        list(GENDER_OPTIONS),
                        value="Unknown",
                        label="Victim Gender",
                    )
                    .classes("w-full")
                    .props("outlined dense")
                )

            summary_input = (
                ui.textarea(
                    "Incident Summary / Field Narrative (Type or Dictate)",
                    placeholder="e.g., Armed robbery near Akure North highway junction at night, two male suspects with firearm, poor street lighting...",
                )
                .classes("w-full")
                .props("outlined rows=3")
            )

            # Frontline Pocket Notebook Quick-Action Bar (Voice, AI Auto-Fill, Live GPS, SOS)
            async def dictate_voice() -> None:
                ui.notify("Listening... speak your incident report clearly.", type="info")
                transcript = await ui.run_javascript(
                    """
                    new Promise((resolve) => {
                        const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
                        if (!SpeechRecognition) { resolve("__UNSUPPORTED__"); return; }
                        const rec = new SpeechRecognition();
                        rec.lang = 'en-NG';
                        rec.interimResults = false;
                        rec.maxAlternatives = 1;
                        rec.onresult = (e) => resolve(e.results[0][0].transcript);
                        rec.onerror = () => resolve("__ERROR__");
                        rec.start();
                    })
                    """,
                    timeout=15.0,
                )
                if transcript == "__UNSUPPORTED__":
                    ui.notify(
                        "Browser voice dictation not supported here (use Chrome/Edge).",
                        type="warning",
                    )
                elif transcript and transcript != "__ERROR__":
                    existing_text = (summary_input.value or "").strip()
                    summary_input.value = (
                        f"{existing_text} {transcript}".strip()
                        if existing_text
                        else str(transcript)
                    )
                    ui.notify(
                        "Voice note transcribed! Click 'AI Auto-Fill' to extract fields.",
                        type="positive",
                    )

            def ai_autofill_from_narrative() -> None:
                text = str(summary_input.value or "").strip()
                if not text:
                    ui.notify("Type or dictate an incident narrative first.", type="warning")
                    return
                extracted = extract_entities_from_narrative(
                    text, divisions=divisions, categories=categories
                )
                if not extracted:
                    ui.notify("No specific entities detected; please fill manually.", type="info")
                    return
                if "division" in extracted:
                    div_select.value = extracted["division"]
                    sync_coords()
                if "crime_category" in extracted:
                    cat_select.value = extracted["crime_category"]
                if "weapon_used" in extracted:
                    weapon_select.value = extracted["weapon_used"]
                if "severity" in extracted:
                    sev_select.value = extracted["severity"]
                if "risk_factors" in extracted:
                    risk_select.value = extracted["risk_factors"]
                if "offender_gender" in extracted:
                    offender_gender.value = extracted["offender_gender"]
                ui.notify(
                    f"AI extracted {len(extracted)} structured fields from narrative!",
                    type="positive",
                )

            async def snap_live_gps() -> None:
                coords = await ui.run_javascript(
                    """
                    new Promise((resolve) => {
                        if (!navigator.geolocation) { resolve(null); return; }
                        navigator.geolocation.getCurrentPosition(
                            (pos) => resolve({lat: pos.coords.latitude, lon: pos.coords.longitude}),
                            () => resolve(null),
                            {timeout: 6000}
                        );
                    })
                    """,
                    timeout=8.0,
                )
                if not coords:
                    ui.notify(
                        "GPS permission denied or unavailable; using division centroid.",
                        type="warning",
                    )
                    return
                lat_val = float(coords["lat"])
                lon_val = float(coords["lon"])
                lat_input.value = round(lat_val, 4)
                lon_input.value = round(lon_val, 4)
                # Snap to nearest division centroid
                nearest_div = min(
                    coord_lookup,
                    key=lambda d: (
                        (coord_lookup[d][0] - lat_val) ** 2 + (coord_lookup[d][1] - lon_val) ** 2
                    ),
                )
                div_select.value = nearest_div
                ui.notify(
                    f"Live GPS locked ({lat_val:.4f}°N, {lon_val:.4f}°E) — nearest: {nearest_div}",
                    type="positive",
                )

            with ui.element("div").classes("w-full grid grid-cols-2 sm:grid-cols-4 gap-2"):
                ui.button("Voice Dictate", on_click=dictate_voice, icon="mic").props(
                    "outline dense"
                ).classes("w-full text-blue-900 text-xs font-semibold")
                ui.button(
                    "AI Auto-Fill", on_click=ai_autofill_from_narrative, icon="auto_awesome"
                ).props("outline dense").classes("w-full text-indigo-900 text-xs font-semibold")
                ui.button("Live GPS", on_click=snap_live_gps, icon="my_location").props(
                    "outline dense"
                ).classes("w-full text-emerald-800 text-xs font-semibold")
                sos_btn = (
                    ui.button("SOS Pin", icon="emergency")
                    .props("outline dense color=negative")
                    .classes("w-full text-xs font-semibold")
                )

            submit_btn = ui.button(
                "Submit Crime Report to Command DB",
                icon="cloud_upload",
            ).classes("w-full bg-blue-900 text-white font-semibold py-2.5 rounded-lg")

        # Right Card: Recent Field Reports Table
        with ui.card().classes("clean-card w-full p-4 sm:p-6 gap-4"):
            with ui.row().classes("items-center justify-between w-full flex-wrap gap-2"):
                with ui.column().classes("gap-0"):
                    ui.label("Recent Field Submissions").classes("text-lg font-bold text-slate-900")
                    ui.label(
                        "Tamper-proof SHA-256 audit log (data/processed/field_reports.csv)"
                    ).classes("text-xs text-slate-500")
                with ui.row().classes("items-center gap-2"):
                    count_badge = ui.badge("0 Records", color="slate").classes("font-semibold")
                    ui.button(
                        "Export CSV",
                        icon="download",
                        on_click=lambda: (
                            ui.download(report_store.csv_path)
                            if report_store.csv_path.exists()
                            else ui.notify("No reports to export yet.", type="warning")
                        ),
                    ).props("flat dense").classes("text-xs text-blue-900 font-semibold")

            table_container = ui.column().classes("w-full")

            def refresh_table() -> None:
                df = report_store.load_all()
                count_badge.text = f"{len(df)} Records"
                table_container.clear()
                with table_container:
                    if df.empty:
                        with ui.column().classes(
                            "w-full items-center justify-center py-12 text-slate-400"
                        ):
                            ui.icon("inbox", size="40px")
                            ui.label(
                                "No field reports submitted yet. Submit one on the left."
                            ).classes("text-sm")
                    else:
                        recent = df.iloc[::-1].head(12)
                        cols = [
                            {
                                "name": "case_id",
                                "label": "Case ID",
                                "field": "case_id",
                                "align": "left",
                            },
                            {
                                "name": "division",
                                "label": "Division",
                                "field": "division",
                                "align": "left",
                            },
                            {
                                "name": "crime_category",
                                "label": "Crime",
                                "field": "crime_category",
                                "align": "left",
                            },
                            {
                                "name": "evidence_hash",
                                "label": "SHA-256 Seal",
                                "field": "evidence_hash",
                                "align": "left",
                            },
                            {
                                "name": "submitted_at",
                                "label": "Logged",
                                "field": "submitted_at",
                                "align": "left",
                            },
                        ]
                        with ui.element("div").classes("w-full overflow-x-auto"):
                            ui.table(
                                columns=cols,
                                rows=recent.to_dict("records"),
                                row_key="case_id",
                            ).classes("w-full").props("flat dense bordered")

            def handle_submit() -> None:
                record = report_store.append_report(
                    division=div_select.value,
                    latitude=float(lat_input.value or 7.25),
                    longitude=float(lon_input.value or 5.19),
                    occurrence_date=str(date_input.value or today_str),
                    time_window=str(time_select.value),
                    crime_category=str(cat_select.value),
                    severity=str(sev_select.value),
                    weapon_used=str(weapon_select.value),
                    risk_factors=list(risk_select.value or []),
                    offender_gender=str(offender_gender.value),
                    victim_gender=str(victim_gender.value),
                    incident_summary=str(summary_input.value or ""),
                    submitted_by_role=role_label,
                )
                summary_input.value = ""
                ui.notify(
                    f"Saved {record['case_id']} ({record['division']} — {record['crime_category']})",
                    type="positive",
                )
                refresh_table()

            def handle_sos() -> None:
                record = report_store.append_report(
                    division=div_select.value,
                    latitude=float(lat_input.value or 7.25),
                    longitude=float(lon_input.value or 5.19),
                    occurrence_date=str(date_input.value or today_str),
                    time_window=str(time_select.value),
                    crime_category="Armed Robbery",
                    severity="Critical",
                    weapon_used="Firearm",
                    risk_factors=["Known Hotspot Proximity", "Highway Corridor"],
                    offender_gender="Unknown",
                    victim_gender="Unknown",
                    incident_summary="[URGENT SOS EMERGENCY PIN] Immediate backup requested at GPS coordinates.",
                    submitted_by_role=f"{role_label} (SOS)",
                )
                ui.notify(
                    f"SOS ALERT LOGGED: {record['case_id']} at {record['division']}!",
                    type="negative",
                )
                refresh_table()

            sos_btn.on("click", handle_sos)
            submit_btn.on("click", handle_submit)
            refresh_table()


def _render_prediction_module(
    *,
    graph: SpatialGraph,
    predictor: Zone17BaselinePredictor,
    report_store: FieldReportStore,
) -> None:
    """Module B: Layman-Friendly Predictive Output Dashboard (Admin Only)."""
    divisions = list(graph.node_names)
    today_str = datetime.now(tz=LAGOS_TZ).strftime("%Y-%m-%d")

    # Scenario Builder Bar
    with ui.card().classes("clean-card w-full p-4 sm:p-6 gap-4"):
        with ui.row().classes("items-center justify-between w-full flex-wrap gap-2"):
            with ui.column().classes("gap-0"):
                ui.label("Crime Risk Prediction Console").classes(
                    "text-lg font-bold text-slate-900"
                )
                ui.label(
                    "Enter patrol conditions or load the latest field report to forecast WHERE, WHAT, and WHEN."
                ).classes("text-xs text-slate-500")
            load_latest_btn = (
                ui.button(
                    "Load Latest Field Report",
                    icon="history",
                )
                .props("outline dense")
                .classes("text-blue-900 text-xs font-semibold px-3")
            )

        with ui.element("div").classes(
            "w-full grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3"
        ):
            p_div = (
                ui.select(divisions, value=divisions[0], label="Target Division")
                .classes("w-full")
                .props("outlined dense")
            )
            p_date = (
                ui.input("Forecast Date", value=today_str)
                .classes("w-full")
                .props("outlined dense type=date")
            )
            p_time = (
                ui.select(
                    list(TIME_WINDOW_OPTIONS),
                    value=TIME_WINDOW_OPTIONS[4],
                    label="Target Time Window",
                )
                .classes("w-full")
                .props("outlined dense")
            )
            p_weapon = (
                ui.select(
                    list(WEAPON_OPTIONS),
                    value="Firearm",
                    label="Suspected Weapon",
                )
                .classes("w-full")
                .props("outlined dense")
            )
            p_sev = (
                ui.select(list(SEVERITY_OPTIONS), value="High", label="Threat Severity")
                .classes("w-full")
                .props("outlined dense")
            )

        with ui.element("div").classes(
            "w-full grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 items-center"
        ):
            p_risks = (
                ui.select(
                    list(RISK_FACTOR_OPTIONS),
                    multiple=True,
                    value=["Highway Corridor", "Poor Street Lighting"],
                    label="Risk Factors",
                )
                .classes("w-full sm:col-span-2 lg:col-span-1")
                .props("outlined dense use-chips")
            )
            p_off_gender = (
                ui.select(list(GENDER_OPTIONS), value="Male", label="Offender Gender")
                .classes("w-full")
                .props("outlined dense")
            )
            p_vic_gender = (
                ui.select(list(GENDER_OPTIONS), value="Female", label="Victim Gender")
                .classes("w-full")
                .props("outlined dense")
            )
            predict_btn = ui.button(
                "Run Crime Prediction",
                icon="bolt",
            ).classes("w-full bg-blue-900 text-white font-semibold px-4 py-2.5 rounded-lg")

    output_container = ui.column().classes("w-full gap-6 mt-2")

    def run_and_render_prediction() -> None:
        req = PredictionRequest(
            division=str(p_div.value),
            target_date=str(p_date.value or today_str),
            time_window=str(p_time.value),
            risk_factors=list(p_risks.value or []),
            offender_gender=str(p_off_gender.value),
            victim_gender=str(p_vic_gender.value),
            severity=str(p_sev.value),
            weapon_used=str(p_weapon.value),
        )
        res = predictor.predict(req)

        badge_color = (
            "red"
            if res.risk_level == "HIGH"
            else ("amber" if res.risk_level == "MEDIUM" else "green")
        )
        border_cls = (
            "border-l-4 border-red-600"
            if res.risk_level == "HIGH"
            else (
                "border-l-4 border-amber-500"
                if res.risk_level == "MEDIUM"
                else "border-l-4 border-emerald-600"
            )
        )

        output_container.clear()
        with output_container:
            # 3 Hero Cards: WHERE / WHAT / WHEN
            with ui.element("div").classes("w-full grid grid-cols-1 md:grid-cols-3 gap-4"):
                with ui.card().classes(f"clean-card w-full p-5 {border_cls}"):
                    with ui.row().classes("items-center justify-between w-full"):
                        ui.label("WHERE (Predicted Location)").classes(
                            "text-xs uppercase tracking-wider text-slate-500 font-bold"
                        )
                        ui.icon("place", color="negative", size="22px")
                    ui.label(res.where_division).classes("text-2xl font-bold text-slate-900 mt-1")
                    ui.label(f"GPS: {res.where_lat:.4f}°N, {res.where_lon:.4f}°E").classes(
                        "text-xs text-slate-500"
                    )
                    if res.nearby_divisions:
                        ui.label(
                            f"Spillover Corridor: {', '.join(res.nearby_divisions[:2])}"
                        ).classes("text-xs text-blue-700 font-medium mt-1")

                with ui.card().classes(f"clean-card w-full p-5 {border_cls}"):
                    with ui.row().classes("items-center justify-between w-full"):
                        ui.label("WHAT (Predicted Crime)").classes(
                            "text-xs uppercase tracking-wider text-slate-500 font-bold"
                        )
                        ui.badge(f"{res.risk_level} RISK", color=badge_color).classes("font-bold")
                    ui.label(res.what_crime).classes("text-2xl font-bold text-slate-900 mt-1")
                    ui.label(
                        f"Risk Score: {res.risk_score:.0f}/100  |  Confidence: {res.confidence_pct:.1f}%"
                    ).classes("text-xs text-slate-600 font-medium mt-1")

                with ui.card().classes(f"clean-card w-full p-5 {border_cls}"):
                    with ui.row().classes("items-center justify-between w-full"):
                        ui.label("WHEN (Peak Window)").classes(
                            "text-xs uppercase tracking-wider text-slate-500 font-bold"
                        )
                        ui.icon("schedule", color="primary", size="22px")
                    ui.label(res.when_window).classes("text-xl font-bold text-slate-900 mt-1")
                    ui.label(f"Target Date: {res.target_date}").classes(
                        "text-xs text-slate-600 font-medium mt-1"
                    )

            # Visuals & Plain-English XAI Row
            with ui.element("div").classes(
                "w-full grid grid-cols-1 lg:grid-cols-2 gap-5 items-start"
            ):
                with ui.card().classes("clean-card w-full p-4 sm:p-5 gap-2"):
                    ui.label("Tactical Hotspot Map (Zone 17)").classes(
                        "text-sm font-bold text-slate-800"
                    )
                    ui.plotly(build_plotly_prediction_map(graph, res)).classes("w-full")

                with ui.card().classes("clean-card w-full p-4 sm:p-5 gap-4"):
                    ui.label("Why Did the AI Flag This? (Plain-English XAI)").classes(
                        "text-sm font-bold text-slate-800"
                    )
                    with ui.element("div").classes(
                        "w-full bg-slate-50 border border-slate-200 rounded-lg p-3"
                    ):
                        ui.label(res.explanation).classes("text-sm text-slate-700 leading-relaxed")

                    with ui.row().classes(
                        "w-full bg-blue-50 border border-blue-200 rounded-lg p-3 items-start gap-2"
                    ):
                        ui.icon("local_police", color="primary", size="20px")
                        with ui.column().classes("gap-0 flex-1"):
                            ui.label("Recommended Tactical Patrol Action").classes(
                                "text-xs font-bold uppercase text-blue-900"
                            )
                            ui.label(res.patrol_recommendation).classes(
                                "text-xs text-blue-900 leading-relaxed"
                            )

                    ui.label("Top Contributing Risk Drivers").classes(
                        "text-xs uppercase tracking-wider text-slate-500 font-bold"
                    )
                    for driver_name, weight_pct in res.top_risk_drivers:
                        with ui.column().classes("w-full gap-1"):
                            with ui.row().classes("w-full justify-between text-xs"):
                                ui.label(driver_name).classes("font-medium text-slate-700")
                                ui.label(f"{weight_pct:.0f}%").classes("font-bold text-blue-900")
                            ui.linear_progress(
                                value=min(1.0, weight_pct / 100.0),
                                show_value=False,
                            ).classes("w-full rounded")

                    ui.plotly(build_plotly_driver_chart(res)).classes("w-full")

            # Zone 17 All-Division Live Risk Leaderboard
            zone_ranking = predictor.predict_zone_ranking(
                target_date=req.target_date,
                time_window=req.time_window,
                risk_factors=req.risk_factors,
            )
            with ui.card().classes("clean-card w-full p-5 gap-3"):
                with ui.row().classes("items-center justify-between w-full flex-wrap gap-2"):
                    ui.label("Zone 17 Live Threat Ranking (All Divisions)").classes(
                        "text-sm font-bold text-slate-800"
                    )
                    ui.label(f"{req.target_date} | {req.time_window}").classes(
                        "text-xs text-slate-500"
                    )
                rank_cols = [
                    {"name": "rank", "label": "#", "field": "rank", "align": "left"},
                    {"name": "division", "label": "Division", "field": "division", "align": "left"},
                    {"name": "crime", "label": "Top Crime", "field": "crime", "align": "left"},
                    {
                        "name": "risk_level",
                        "label": "Risk Level",
                        "field": "risk_level",
                        "align": "left",
                    },
                    {
                        "name": "risk_score",
                        "label": "Score",
                        "field": "risk_score",
                        "align": "left",
                    },
                    {
                        "name": "action",
                        "label": "Patrol Dispatch",
                        "field": "action",
                        "align": "left",
                    },
                ]
                rank_rows = [
                    {
                        "rank": f"#{idx}",
                        "division": item.where_division,
                        "crime": item.what_crime,
                        "risk_level": item.risk_level,
                        "risk_score": f"{item.risk_score:.0f}/100",
                        "action": item.patrol_recommendation,
                    }
                    for idx, item in enumerate(zone_ranking, start=1)
                ]
                with ui.element("div").classes("w-full overflow-x-auto"):
                    ui.table(columns=rank_cols, rows=rank_rows, row_key="division").classes(
                        "w-full"
                    ).props("flat dense bordered")

            ui.label(f"Inference Engine: {res.model_source}").classes(
                "text-xs text-slate-400 text-right w-full"
            )

    def load_latest_report() -> None:
        df = report_store.load_all()
        if df.empty:
            ui.notify(
                "No field reports saved yet. Submit one in Officer Data Collection first.",
                type="warning",
            )
            return
        latest = df.iloc[-1]
        if latest["division"] in divisions:
            p_div.value = latest["division"]
        p_date.value = str(latest["occurrence_date"] or today_str)
        if latest["time_window"] in TIME_WINDOW_OPTIONS:
            p_time.value = latest["time_window"]
        if latest["weapon_used"] in WEAPON_OPTIONS:
            p_weapon.value = latest["weapon_used"]
        if latest["severity"] in SEVERITY_OPTIONS:
            p_sev.value = latest["severity"]
        raw_rf = str(latest["risk_factors"] or "")
        parsed_rf = [
            item.strip() for item in raw_rf.split(";") if item.strip() in RISK_FACTOR_OPTIONS
        ]
        p_risks.value = parsed_rf
        ui.notify(f"Loaded field report {latest['case_id']}", type="info")
        run_and_render_prediction()

    load_latest_btn.on("click", load_latest_report)
    predict_btn.on("click", run_and_render_prediction)
    run_and_render_prediction()


def _render_analytics_module(
    *,
    graph: SpatialGraph,
    cube: SpatiotemporalCube,
) -> None:
    """Module C: Spatial-Temporal Analytics & Lookback Simulator (Admin Only)."""
    # Metrics Summary Row
    with ui.element("div").classes("w-full grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4"):
        with ui.card().classes("clean-card w-full border-l-4 border-blue-600 p-4"):
            ui.label("Total Incidents").classes("text-xs uppercase text-slate-500 font-semibold")
            ui.label(f"{cube.total_incidents:,}").classes("text-2xl font-bold text-slate-800")
        with ui.card().classes("clean-card w-full border-l-4 border-indigo-600 p-4"):
            ui.label("Active Divisions (Nodes)").classes(
                "text-xs uppercase text-slate-500 font-semibold"
            )
            ui.label(f"{graph.num_nodes}").classes("text-2xl font-bold text-slate-800")
        with ui.card().classes("clean-card w-full border-l-4 border-emerald-600 p-4"):
            ui.label("Aggregation Window").classes("text-xs uppercase text-slate-500 font-semibold")
            ui.label(f"{cube.window.upper()} (Daily)").classes("text-2xl font-bold text-slate-800")
        with ui.card().classes("clean-card w-full border-l-4 border-amber-500 p-4"):
            ui.label("Natural Sparsity").classes("text-xs uppercase text-slate-500 font-semibold")
            ui.label(f"{cube.sparsity:.1%}").classes("text-2xl font-bold text-slate-800")

    with ui.card().classes("clean-card w-full p-3 sm:p-4"):
        with (
            ui.tabs()
            .classes("w-full text-blue-900 font-semibold")
            .props("mobile-arrows outside-arrows dense") as sub_tabs
        ):
            tab_map = ui.tab("1. Spatial Graph & Map")
            tab_cube = ui.tab("2. Space-Time Cube Heatmap")
            tab_trends = ui.tab("3. Category Trends")
            tab_lookback = ui.tab("4. Lookback Simulator")

        with ui.tab_panels(sub_tabs, value=tab_map).classes("w-full"):
            with ui.tab_panel(tab_map):
                ui.label("Gaussian Distance Decay Network (σ = 25 km, cutoff = 50 km).").classes(
                    "text-sm text-slate-600 mb-2"
                )
                map_toggle = ui.toggle(
                    {"osm": "OpenStreetMap Real Tiles", "schematic": "Cartesian Grid"},
                    value="osm",
                ).classes("text-xs mb-3")
                map_container = ui.column().classes("w-full")

                def refresh_map() -> None:
                    map_container.clear()
                    with map_container:
                        ui.plotly(
                            build_plotly_spatial_map(graph, map_style=map_toggle.value)
                        ).classes("w-full")

                map_toggle.on("update:model-value", lambda _: refresh_map())
                refresh_map()

            with ui.tab_panel(tab_cube):
                with ui.element("div").classes("w-full grid grid-cols-1 sm:grid-cols-2 gap-3 mb-3"):
                    cat_options = ["All Categories"] + list(cube.categories)
                    cat_select = (
                        ui.select(cat_options, value="All Categories", label="Crime Category")
                        .classes("w-full")
                        .props("outlined dense")
                    )
                    color_select = (
                        ui.select(
                            ["YlOrRd", "Viridis", "Hot", "Blues"],
                            value="YlOrRd",
                            label="Color Scale",
                        )
                        .classes("w-full")
                        .props("outlined dense")
                    )

                heatmap_container = ui.column().classes("w-full")

                def refresh_heatmap() -> None:
                    heatmap_container.clear()
                    with heatmap_container:
                        ui.plotly(
                            build_plotly_cube_heatmap(
                                cube,
                                category=cat_select.value,
                                colorscale=color_select.value,
                            )
                        ).classes("w-full")

                cat_select.on("update:model-value", lambda _: refresh_heatmap())
                color_select.on("update:model-value", lambda _: refresh_heatmap())
                refresh_heatmap()

            with ui.tab_panel(tab_trends):
                ui.plotly(build_plotly_crime_trends(cube)).classes("w-full")

            with ui.tab_panel(tab_lookback):
                ui.label(
                    "12-Interval Lookback Conditioning Simulator (Zero Future Leakage)"
                ).classes("text-base font-bold text-slate-800")
                t_total = len(cube.intervals)
                slider_label = ui.label("Target Day Index: 12").classes(
                    "font-semibold text-blue-900 mt-2"
                )

                def on_slider_change(e) -> None:
                    val = int(e.value)
                    slider_label.text = (
                        f"Selected Target Interval (t): Day {val} "
                        f"({cube.intervals[val].strftime('%Y-%m-%d')}) | "
                        f"Conditioned on Past 12 Days (Day {val - 12} to Day {val - 1})"
                    )

                ui.slider(
                    min=12, max=t_total - 1, value=12, step=1, on_change=on_slider_change
                ).classes("w-full max-w-xl")


def run_dashboard(
    host: str = "0.0.0.0",
    port: int = 8080,
    title: str = "Zone 17 Predictive Policing Portal",
    data_dir: Path | str = "data/processed",
) -> None:
    """Run the NiceGUI event loop with create_dashboard bound as the root page."""

    def root_page() -> None:
        create_dashboard(data_dir=data_dir)

    ui.run(root=root_page, host=host, port=port, title=title, reload=False, show=False)


if __name__ in {"__main__", "__mp_main__"}:
    run_dashboard()
