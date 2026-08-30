"""
Palakkad (Kerala) Land-Cover Classification Web App
===================================================
A Streamlit web application powered by Google Earth Engine (Python API)
and geemap for multi-seasonal Sentinel-2 Random Forest land cover mapping.

Classes:
  1 = Dense Forest
  2 = Agroforestry / Tree-outside-Forest (TOF)
  3 = Cropland (Paddy belt)
  4 = Built-up (Palakkad city)
  5 = Water (Malampuzha reservoir)
"""

import json
import ee
import geemap.foliumap as geemap
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import config
import ee_pipeline
import utils

# ---------------------------------------------------------------------------
# 0. STREAMLIT PAGE CONFIG & STYLING
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Palakkad Land-Cover Classification Web App",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 20px;
    }
    .metric-card {
        background-color: #F3F4F6;
        border-radius: 8px;
        padding: 12px;
        border-left: 5px solid #1E3A8A;
    }
    .legend-box {
        display: flex;
        align-items: center;
        margin-bottom: 8px;
    }
    .legend-color {
        width: 18px;
        height: 18px;
        border-radius: 3px;
        margin-right: 10px;
        border: 1px solid #666;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 1. SIDEBAR - GEE PROJECT SETUP & HYPERPARAMETERS
# ---------------------------------------------------------------------------
st.sidebar.title("🛠️ Control Panel")

# Earth Engine GCP Project ID Input
st.sidebar.subheader("1. GCP Earth Engine Setup")
project_id_input = st.sidebar.text_input(
    "GCP Project ID",
    value=st.session_state.get("ee_project", config.DEFAULT_EE_PROJECT),
    help="Enter your GCP / Earth Engine Project ID. Leave default if using pre-authenticated credentials.",
)

ee_initialized, ee_message = ee_pipeline.init_earth_engine(project_id_input)

if ee_initialized:
    st.sidebar.success(ee_message)
else:
    st.sidebar.error(ee_message)
    st.warning("⚠️ Please provide a valid GCP Project ID in the sidebar to run Earth Engine calculations.")

st.sidebar.markdown("---")

# AOI Selection Mode
st.sidebar.subheader("2. Study Area (AOI)")
aoi_option = st.sidebar.selectbox(
    "Select AOI Boundary",
    options=["Default Palakkad Sub-region (~1,270 km²)", "Custom Bounding Box", "Upload GeoJSON"],
)

aoi_geometry = None

if aoi_option == "Default Palakkad Sub-region (~1,270 km²)":
    b = config.DEFAULT_AOI_BOUNDS
    aoi_geometry = ee.Geometry.Rectangle([b[0], b[1], b[2], b[3]], None, False)
    st.sidebar.caption("Includes Malampuzha Reservoir, Palakkad City, Paddy Gap Belt & Foothill Forest.")

elif aoi_option == "Custom Bounding Box":
    col_lon, col_lat = st.sidebar.columns(2)
    min_lon = col_lon.number_input("Min Longitude", value=76.55, step=0.01)
    max_lon = col_lon.number_input("Max Longitude", value=76.90, step=0.01)
    min_lat = col_lat.number_input("Min Latitude", value=10.65, step=0.01)
    max_lat = col_lat.number_input("Max Latitude", value=10.95, step=0.01)
    aoi_geometry = ee.Geometry.Rectangle([min_lon, min_lat, max_lon, max_lat], None, False)

elif aoi_option == "Upload GeoJSON":
    uploaded_file = st.sidebar.file_uploader("Upload GeoJSON AOI", type=["geojson", "json"])
    if uploaded_file is not None:
        try:
            geojson_data = json.load(uploaded_file)
            aoi_geometry = ee.FeatureCollection(geojson_data).geometry()
            st.sidebar.success("Custom GeoJSON loaded!")
        except Exception as e:
            st.sidebar.error(f"Error parsing GeoJSON: {e}")
            aoi_geometry = ee.Geometry.Rectangle(config.DEFAULT_AOI_BOUNDS, None, False)
    else:
        st.sidebar.info("Upload a GeoJSON file. Falling back to default AOI.")
        aoi_geometry = ee.Geometry.Rectangle(config.DEFAULT_AOI_BOUNDS, None, False)

st.sidebar.markdown("---")

# Seasonal Composites Configuration
st.sidebar.subheader("3. Seasonal Dates & Filtering")
c1, c2 = st.sidebar.columns(2)
post_monsoon_start = c1.date_input("Post-Monsoon Start", value=pd.to_datetime(config.DEFAULT_POST_MONSOON_START))
post_monsoon_end = c2.date_input("Post-Monsoon End", value=pd.to_datetime(config.DEFAULT_POST_MONSOON_END))

c3, c4 = st.sidebar.columns(2)
summer_start = c3.date_input("Summer Start", value=pd.to_datetime(config.DEFAULT_SUMMER_START))
summer_end = c4.date_input("Summer End", value=pd.to_datetime(config.DEFAULT_SUMMER_END))

max_cloud = st.sidebar.slider("Max Cloud Pixel %", min_value=10, max_value=80, value=40, step=5)

st.sidebar.markdown("---")

# Feature Stack Toggles
st.sidebar.subheader("4. Feature Engineering")
inc_texture = st.sidebar.checkbox("Include GLCM Texture (NIR Contrast)", value=True)
inc_seasonal_diff = st.sidebar.checkbox("Include Seasonal NDVI Difference", value=True)

st.sidebar.markdown("---")

# Random Forest Classifier Settings
st.sidebar.subheader("5. Random Forest Model")
rf_trees = st.sidebar.slider("Number of Trees", min_value=10, max_value=500, value=200, step=10)
rf_min_leaf = st.sidebar.slider("Min Leaf Population", min_value=1, max_value=10, value=3, step=1)
train_ratio = st.sidebar.slider("Train / Validation Split", min_value=0.5, max_value=0.9, value=0.7, step=0.05)

st.sidebar.markdown("---")

# Sample Points per Class
st.sidebar.subheader("6. Stratified Sample Points per Class")
points_per_class = {}
points_per_class[1] = st.sidebar.number_input("1. Dense Forest", value=150, min_value=20, max_value=500, step=10)
points_per_class[2] = st.sidebar.number_input("2. Agroforestry / TOF", value=150, min_value=20, max_value=500, step=10)
points_per_class[3] = st.sidebar.number_input("3. Cropland", value=150, min_value=20, max_value=500, step=10)
points_per_class[4] = st.sidebar.number_input("4. Built-up", value=100, min_value=20, max_value=500, step=10)
points_per_class[5] = st.sidebar.number_input("5. Water", value=60, min_value=10, max_value=500, step=10)

st.sidebar.markdown("---")

# Map Layers Visibility
st.sidebar.subheader("7. Map Layer Toggles")
show_classified = st.sidebar.checkbox("Show RF Classified Map", value=True)
show_s2_pm = st.sidebar.checkbox("Show Sentinel-2 Post-Monsoon RGB", value=True)
show_s2_sm = st.sidebar.checkbox("Show Sentinel-2 Summer RGB", value=False)
show_s2_fc = st.sidebar.checkbox("Show Sentinel-2 False Color", value=False)
show_ndvi = st.sidebar.checkbox("Show NDVI Layers", value=False)
show_baseline = st.sidebar.checkbox("Show Baseline Reference Labels", value=False)
show_sample_pts = st.sidebar.checkbox("Show Stratified Sample Points", value=False)

# ---------------------------------------------------------------------------
# 2. MAIN APPLICATION HEADER
# ---------------------------------------------------------------------------
st.markdown("<div class='main-header'>🌿 Palakkad Land-Cover Classification Explorer</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='sub-header'>Interactive Random Forest mapping using two-season Sentinel-2 Harmonized imagery, spectral indices, GLCM texture, and Earth Engine.</div>",
    unsafe_allow_html=True,
)

if not ee_initialized:
    st.info(
        "👈 Please check Earth Engine initialization in the sidebar. "
        "Enter your GCP Project ID to start calculating classification maps."
    )
    st.stop()

# ---------------------------------------------------------------------------
# 3. PIPELINE EXECUTION (CACHED)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_classification_results(
    _aoi,
    pm_dates,
    sm_dates,
    pts_dict,
    trees,
    min_leaf,
    tr_ratio,
    cloud_p,
    inc_tex,
    inc_diff,
):
    return ee_pipeline.run_rf_classification(
        aoi=_aoi,
        post_monsoon_dates=pm_dates,
        summer_dates=sm_dates,
        class_points_dict=pts_dict,
        rf_trees=trees,
        rf_min_leaf=min_leaf,
        train_ratio=tr_ratio,
        cloud_pct=cloud_p,
        include_texture=inc_tex,
        include_seasonal_diff=inc_diff,
    )


@st.cache_data(show_spinner=False)
def get_area_stats(_classified_img, _aoi):
    return ee_pipeline.compute_class_areas(_classified_img, _aoi)


pm_tuple = (str(post_monsoon_start), str(post_monsoon_end))
sm_tuple = (str(summer_start), str(summer_end))

with st.spinner("⏳ Running Earth Engine classification pipeline (Filtering Sentinel-2, building features & training Random Forest)..."):
    try:
        results = get_classification_results(
            aoi_geometry,
            pm_tuple,
            sm_tuple,
            points_per_class,
            rf_trees,
            rf_min_leaf,
            train_ratio,
            max_cloud,
            inc_texture,
            inc_seasonal_diff,
        )
        area_stats = get_area_stats(results["classified_image"], aoi_geometry)
    except Exception as e:
        st.error(f"❌ Error during Earth Engine execution: {e}")
        st.stop()

# ---------------------------------------------------------------------------
# 4. DASHBOARD TABS
# ---------------------------------------------------------------------------
tab_map, tab_analytics, tab_accuracy, tab_composites, tab_export = st.tabs(
    [
        "🗺️ Classification Map",
        "📊 Class Analytics",
        "🎯 Accuracy Assessment",
        "🛰️ Sentinel-2 & Features",
        "📥 Export Data",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: INTERACTIVE CLASSIFICATION MAP & LEGEND
# ---------------------------------------------------------------------------
with tab_map:
    map_col, side_col = st.columns([3, 1])

    with map_col:
        layer_toggles = {
            "classified": show_classified,
            "s2_post_monsoon": show_s2_pm,
            "s2_summer": show_s2_sm,
            "s2_false_color": show_s2_fc,
            "ndvi_diff": show_ndvi,
            "baseline": show_baseline,
            "sample_points": show_sample_pts,
        }

        map_obj = utils.create_interactive_map(
            classified_img=results["classified_image"],
            post_monsoon_img=results["post_monsoon"],
            summer_img=results["summer"],
            label_img=results["label_image"],
            sample_pts=results["sample_pts"],
            aoi=aoi_geometry,
            center=config.DEFAULT_MAP_CENTER,
            zoom=config.DEFAULT_MAP_ZOOM,
            layers_config=layer_toggles,
        )
        st_folium(map_obj, width="100%", height=650)

    with side_col:
        st.subheader("📍 Land Cover Legend")
        for cls_id, detail in config.CLASS_DETAILS.items():
            st.markdown(
                f"""
                <div class='legend-box'>
                    <div class='legend-color' style='background-color: {detail["color"]};'></div>
                    <div>
                        <strong>{detail["name"]}</strong><br>
                        <small style='color:#666;'>{detail["desc"]}</small>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.subheader("⚡ Quick Metrics")
        st.metric("Overall Accuracy", f"{results['overall_accuracy'] * 100:.2f}%")
        st.metric("Kappa Coefficient", f"{results['kappa']:.3f}")

        total_area = sum(area_stats.values())
        st.metric("Total Classified Area", f"{total_area:.1f} km²")

# ---------------------------------------------------------------------------
# TAB 2: CLASS ANALYTICS & AREA PROPORTIONS
# ---------------------------------------------------------------------------
with tab_analytics:
    st.subheader("📊 Land Cover Area Breakdown (sq. km)")

    c1, c2 = st.columns(2)
    with c1:
        bar_chart = utils.create_area_bar_chart(area_stats)
        st.plotly_chart(bar_chart, use_container_width=True)

    with c2:
        pie_chart = utils.create_area_pie_chart(area_stats)
        st.plotly_chart(pie_chart, use_container_width=True)

    st.subheader("📋 Class Area Summary Table")
    total_a = sum(area_stats.values())
    summary_data = []
    for cls_id, detail in config.CLASS_DETAILS.items():
        name = detail["name"]
        a_km2 = area_stats.get(name, 0.0)
        pct = (a_km2 / total_a * 100.0) if total_a > 0 else 0.0
        summary_data.append(
            {
                "Class Code": cls_id,
                "Land Cover Class": name,
                "Area (sq. km)": f"{a_km2:.2f}",
                "Proportion (%)": f"{pct:.2f}%",
                "Description": detail["desc"],
            }
        )

    st.dataframe(pd.DataFrame(summary_data), use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 3: ACCURACY ASSESSMENT & CONFUSION MATRIX
# ---------------------------------------------------------------------------
with tab_accuracy:
    st.subheader("🎯 Model Accuracy & Validation Metrics")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Overall Accuracy (Validation)", f"{results['overall_accuracy'] * 100:.2f}%")
    m2.metric("Kappa Coefficient", f"{results['kappa']:.4f}")
    m3.metric("Resubstitution Accuracy (Training)", f"{results['train_resubstitution_accuracy'] * 100:.2f}%")
    m4.metric("Validation Points", f"{results['valid_size']}")

    st.markdown("---")
    st.subheader("📐 Validation Confusion Matrix")
    st.caption("Rows represent ground reference labels (WorldCover + Hansen), columns represent Random Forest predictions.")

    cm_df = utils.format_confusion_matrix_table(
        results["confusion_matrix"],
        results["producers_accuracy"],
        results["consumers_accuracy"],
    )
    st.dataframe(cm_df, use_container_width=True)

    st.info(
        "💡 **Methodology Note**: Auto-generated starting samples are extracted from ESA WorldCover 2021 (10m) "
        "and Hansen Global Forest Change. For high-precision mapping, export the point samples, open them in QGIS "
        "or geemap alongside high-resolution aerial imagery, and manually verify/relabel mixed tree-crop pixels."
    )

# ---------------------------------------------------------------------------
# TAB 4: SENTINEL-2 & FEATURE STACK INSPECTION
# ---------------------------------------------------------------------------
with tab_composites:
    st.subheader("🛰️ Sentinel-2 Feature Stack & Spectral Engineering")
    st.write(
        f"The feature stack combines **{len(results['band_names'])} input bands** across two contrasting seasonal windows:"
    )

    st.markdown(
        """
        - **Post-Monsoon Composite (Oct-Dec)**: Captures peak canopy greenness and maximum vegetation vigor.
        - **Summer / Dry Composite (Feb-Apr)**: Exposes seasonal paddy cropland (fallow/harvested state) versus evergreen forest.
        - **Spectral Indices**:
          - `NDVI`: Normalized Difference Vegetation Index (B8 - B4) / (B8 + B4)
          - `EVI`: Enhanced Vegetation Index (combines NIR, Red, Blue)
          - `NDWI`: Normalized Difference Water Index (B3 - B8) / (B3 + B8)
          - `NDBI`: Normalized Difference Built-Up Index (B11 - B8) / (B11 + B8)
        - **GLCM Texture (`NIR_contrast_pm`)**: Grey-Level Co-occurrence Matrix contrast computed on post-monsoon NIR (B8) to distinguish coarse natural forest canopy from smooth cropland.
        - **Seasonal NDVI Difference (`NDVI_seasonal_diff`)**: Absolute difference |NDVI_pm - NDVI_sm| to isolate seasonal crop cycles from evergreen canopy.
        """
    )

    st.subheader("📌 Feature Bands Included in Model")
    st.code(", ".join(results["band_names"]))

# ---------------------------------------------------------------------------
# TAB 5: DATA EXPORT & GEE BATCH TASKS
# ---------------------------------------------------------------------------
with tab_export:
    st.subheader("📥 Export Results & Reports")

    col_e1, col_e2 = st.columns(2)

    with col_e1:
        st.markdown("### 1. Download CSV Analytics Summary")
        csv_data = utils.generate_summary_csv(area_stats, results)
        st.download_button(
            label="📄 Download Summary CSV Report",
            data=csv_data,
            file_name="palakkad_landcover_summary.csv",
            mime="text/csv",
        )

    with col_e2:
        st.markdown("### 2. Trigger Earth Engine Drive Export")
        st.write("Exports the 10m classified raster and training points to your Google Drive `GEE_exports` folder.")
        if st.button("🚀 Start GEE Drive Export Tasks"):
            with st.spinner("Starting GEE Export Tasks..."):
                img_task, tbl_task = ee_pipeline.export_to_drive(
                    results["classified_image"], results["sample_pts"], aoi_geometry
                )
                st.success(f"Tasks started! Image Task ID: `{img_task.id}`, Table Task ID: `{tbl_task.id}`")
                st.caption("Check status in GEE Code Editor Tasks tab or Google Drive `GEE_exports` folder.")
