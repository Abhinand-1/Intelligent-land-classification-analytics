"""
Utility module for Palakkad Land-Cover Web App.
Handles interactive map rendering, chart generation, table formatting, and CSV report export.
"""

import folium
import geemap.foliumap as geemap
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, List
import config


def create_interactive_map(
    classified_img: Any,
    post_monsoon_img: Any,
    summer_img: Any,
    label_img: Any,
    sample_pts: Any,
    aoi: Any,
    center: List[float] = config.DEFAULT_MAP_CENTER,
    zoom: int = config.DEFAULT_MAP_ZOOM,
    layers_config: Dict[str, bool] = None,
) -> geemap.Map:
    """
    Constructs an interactive geemap/folium map with customizable layers:
    - Land Cover Classification
    - Sentinel-2 True Color (Post-Monsoon & Summer)
    - Sentinel-2 False Color (NIR-Red-Green)
    - Seasonal NDVI Maps
    - Baseline Reference Labels
    - Training/Validation Points
    - AOI Boundary
    """
    if layers_config is None:
        layers_config = {
            "classified": True,
            "s2_post_monsoon": True,
            "s2_summer": False,
            "s2_false_color": False,
            "ndvi_diff": False,
            "baseline": False,
            "sample_points": False,
        }

    m = geemap.Map(center=center, zoom=zoom, height=650)
    m.add_basemap("SATELLITE")

    # Sentinel-2 True Color (Post-Monsoon)
    if layers_config.get("s2_post_monsoon", True):
        rgb_pm_vis = {"bands": ["B4", "B3", "B2"], "min": 0.0, "max": 0.3}
        m.addLayer(post_monsoon_img, rgb_pm_vis, "Sentinel-2 Post-Monsoon RGB (Oct-Dec)")

    # Sentinel-2 True Color (Summer)
    if layers_config.get("s2_summer", False):
        rgb_sm_vis = {"bands": ["B4", "B3", "B2"], "min": 0.0, "max": 0.3}
        m.addLayer(summer_img, rgb_sm_vis, "Sentinel-2 Summer RGB (Feb-Apr)")

    # Sentinel-2 False Color (Post-Monsoon NIR-Red-Green)
    if layers_config.get("s2_false_color", False):
        fc_vis = {"bands": ["B8", "B4", "B3"], "min": 0.0, "max": 0.4}
        m.addLayer(post_monsoon_img, fc_vis, "Sentinel-2 False Color (NIR-Red-Green)")

    # Seasonal NDVI Maps
    if layers_config.get("ndvi_diff", False):
        ndvi_vis = {"min": 0.0, "max": 0.8, "palette": ["blue", "white", "green"]}
        m.addLayer(post_monsoon_img.select("NDVI_pm"), ndvi_vis, "Post-Monsoon NDVI")
        m.addLayer(summer_img.select("NDVI_sm"), ndvi_vis, "Summer NDVI")

    # Baseline ESA WorldCover Reference Labels
    if layers_config.get("baseline", False):
        label_vis = {"min": 1, "max": 5, "palette": config.CLASS_PALETTE}
        m.addLayer(label_img, label_vis, "Baseline Labels (WorldCover + Hansen)")

    # Classified Land Cover Map (Top Layer)
    if layers_config.get("classified", True):
        class_vis = {"min": 1, "max": 5, "palette": config.CLASS_PALETTE}
        m.addLayer(classified_img, class_vis, "Random Forest Classified Land Cover")

    # Training & Validation Points
    if layers_config.get("sample_points", False) and sample_pts is not None:
        m.addLayer(sample_pts, {"color": "cyan"}, "Sample Points")

    # AOI Outline
    m.addLayer(aoi, {"color": "yellow", "fillColor": "00000000"}, "Study Area AOI")

    return m


def create_area_bar_chart(area_dict: Dict[str, float]) -> go.Figure:
    """Generates an interactive Plotly bar chart for land cover class area breakdown."""
    classes = list(area_dict.keys())
    areas = list(area_dict.values())
    colors = [config.CLASS_DETAILS[i + 1]["color"] for i in range(len(classes))]

    total_area = sum(areas)
    percentages = [(a / total_area * 100.0) if total_area > 0 else 0.0 for a in areas]

    fig = go.Figure(
        data=[
            go.Bar(
                x=classes,
                y=areas,
                text=[f"{a:.1f} km²<br>({p:.1f}%)" for a, p in zip(areas, percentages)],
                textposition="auto",
                marker_color=colors,
                marker_line_color="#333333",
                marker_line_width=1.5,
            )
        ]
    )

    fig.update_layout(
        title="Land Cover Class Area Distribution (sq. km)",
        xaxis_title="Land Cover Class",
        yaxis_title="Area (sq. km)",
        template="plotly_white",
        height=400,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


def create_area_pie_chart(area_dict: Dict[str, float]) -> go.Figure:
    """Generates an interactive Plotly donut/pie chart for class proportions."""
    classes = list(area_dict.keys())
    areas = list(area_dict.values())
    colors = [config.CLASS_DETAILS[i + 1]["color"] for i in range(len(classes))]

    fig = px.pie(
        names=classes,
        values=areas,
        color=classes,
        color_discrete_map={name: color for name, color in zip(classes, colors)},
        hole=0.4,
        title="Class Proportion (%)",
    )
    fig.update_traces(textinfo="percent+label", pull=[0.02] * len(classes))
    fig.update_layout(
        template="plotly_white",
        height=400,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def format_confusion_matrix_table(
    cm_list: List[List[int]],
    prod_acc: List[List[float]],
    cons_acc: List[List[float]]
) -> pd.DataFrame:
    """Formats the raw confusion matrix list into a readable pandas DataFrame."""
    class_names = config.CLASS_NAMES
    df = pd.DataFrame(cm_list, index=[f"Ref: {c}" for c in class_names], columns=[f"Pred: {c}" for c in class_names])

    # Flatten producer's and consumer's accuracy lists
    pa_flat = [p[0] if isinstance(p, list) else p for p in prod_acc] if prod_acc else []
    ca_flat = cons_acc[0] if cons_acc and isinstance(cons_acc[0], list) else (cons_acc or [])

    # Add Producer's Accuracy column (Recall)
    df["Producer's Acc (Recall)"] = [f"{pa * 100:.1f}%" if idx < len(pa_flat) else "N/A" for idx, pa in enumerate(pa_flat)]

    # Add Consumer's Accuracy row (Precision)
    ca_row = [f"{ca * 100:.1f}%" if idx < len(ca_flat) else "N/A" for idx, ca in enumerate(ca_flat)]
    ca_row.append("-")  # Bottom-right corner placeholder

    df.loc["User's Acc (Precision)"] = ca_row
    return df


def generate_summary_csv(area_dict: Dict[str, float], metrics: Dict[str, Any]) -> str:
    """Generates a CSV text string containing area statistics and overall accuracy metrics."""
    lines = ["Category,Class Name,Value,Unit"]
    lines.append(f"Metric,Overall Accuracy,{metrics.get('overall_accuracy', 0):.4f},Ratio")
    lines.append(f"Metric,Kappa Coefficient,{metrics.get('kappa', 0):.4f},Coeff")
    lines.append(f"Metric,Training Resubstitution Accuracy,{metrics.get('train_resubstitution_accuracy', 0):.4f},Ratio")

    for name, area in area_dict.items():
        lines.append(f"Area Stat,{name},{area:.2f},sq_km")

    return "\n".join(lines)
