# Palakkad Land-Cover Classification Web Application

A full-featured Streamlit web application powered by **Google Earth Engine (Python API)** and **geemap** for multi-seasonal Sentinel-2 Random Forest land cover mapping of the Palakkad district sub-region in Kerala, India.

---

## 🌿 Land Cover Classes

1. **Dense Forest** (`#0b6623`): Western Ghats foothill dense evergreen/semi-evergreen forest (>70% canopy).
2. **Agroforestry / TOF** (`#76b041`): Trees-outside-Forest, homestead crop-tree gardens, scattered tree canopy.
3. **Cropland** (`#e3c700`): Palakkad paddy belt & seasonal agricultural fields.
4. **Built-up** (`#d7191c`): Impervious structures, urban footprints, and residential areas in Palakkad city.
5. **Water** (`#2c7fb8`): Malampuzha reservoir, Walayar lake, rivers, and water bodies.

---

## 📁 Repository Structure

```
palakkad-landcover-webapp/
├── app.py                      # Main Streamlit Web Application & interactive dashboard
├── ee_pipeline.py              # Earth Engine processing engine (S2 composites, RF model, metrics, areas)
├── config.py                   # Global configuration, class definitions, palettes, and defaults
├── utils.py                    # Map builders (geemap/folium), Plotly charts, and CSV report export
├── data/
│   └── palakkad_aoi.geojson    # Pre-packaged AOI boundary file (~1,270 sq km)
├── requirements.txt            # Dependency specifications
└── README.md                   # Setup guide and usage instructions
```

---

## 🚀 Quick Setup & Installation

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Authenticate Google Earth Engine
If you haven't authenticated Earth Engine on your machine yet, run:
```bash
earthengine authenticate
```
This opens a web browser to log in with your Google account and grant Earth Engine permissions.

### 3. Launch the Web Application
```bash
streamlit run app.py
```

Once running, navigate to `http://localhost:8501` in your browser.
Enter your **GCP Project ID** in the sidebar control panel.

---

## ✨ Features

- **Interactive GIS Map (`geemap` & `folium`)**:
  - Land cover classification layer with custom legend
  - Sentinel-2 True Color (Post-Monsoon & Summer) RGB imagery
  - Sentinel-2 False Color (NIR-Red-Green)
  - Seasonal NDVI maps
  - Baseline reference labels (ESA WorldCover v200 + Hansen Global Forest Change)
  - Stratified sample point locations
- **Dynamic Model Tuning**:
  - Adjust Random Forest trees (`numberOfTrees`) and leaf population (`minLeafPopulation`)
  - Customize post-monsoon and summer date windows
  - Adjust sample point counts per class
  - Toggle feature engineering (GLCM Texture Contrast and Seasonal NDVI Difference)
- **Spatial Analytics Dashboard**:
  - Class area distribution bar charts and donut charts (Plotly)
  - Detailed class breakdown tables with square kilometer areas and percentages
- **Accuracy Assessment**:
  - Validation Confusion Matrix with Producer's Accuracy (Recall) and User's Accuracy (Precision)
  - Overall Accuracy, Kappa Coefficient, and Training Resubstitution Accuracy metrics
- **Data Export Tools**:
  - Export classified raster and sample points directly to Google Drive (`GEE_exports` folder)
  - Download CSV summary reports
