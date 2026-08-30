"""
Earth Engine Processing Pipeline for Palakkad Land-Cover Classification.
Handles image compositing, index calculation, GLCM texture, training data extraction,
Random Forest model training, accuracy evaluation, and area statistics.
"""

import ee
from typing import Dict, Any, Tuple, Optional, List
import config


def init_earth_engine(project_id: Optional[str] = None) -> Tuple[bool, str]:
    """
    Initialize Earth Engine with a GCP Project ID.
    Returns (success_boolean, status_message).
    """
    try:
        if project_id and project_id.strip() and project_id != "your-gcp-project-id":
            ee.Initialize(project=project_id.strip())
            return True, f"Successfully initialized Earth Engine with project: `{project_id.strip()}`"
        else:
            # Attempt default initialization (uses cached OAuth token if present)
            ee.Initialize()
            return True, "Successfully initialized Earth Engine with default credentials."
    except Exception as e:
        err_msg = str(e)
        if "project" in err_msg.lower() or "not set" in err_msg.lower() or "credential" in err_msg.lower():
            return False, (
                "Earth Engine initialization failed. Please specify a valid GCP Project ID in the sidebar "
                "or run `earthengine authenticate` in your command line."
            )
        return False, f"Earth Engine Error: {err_msg}"


def mask_s2_sr(img: ee.Image) -> ee.Image:
    """Mask clouds and shadows in Sentinel-2 Surface Reflectance using Scene Classification Layer (SCL)."""
    scl = img.select("SCL")
    # SCL values: 4 = Vegetation, 5 = Bare soils, 6 = Water, 7 = Unclassified/cloud shadow transparent
    good_mask = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7))
    return (
        img.updateMask(good_mask)
        .select(config.S2_BANDS)
        .divide(10000.0)
        .copyProperties(img, ["system:time_start"])
    )


def get_seasonal_composite(
    aoi: ee.Geometry, start_date: str, end_date: str, cloud_pct: int = 40
) -> ee.Image:
    """Filter Sentinel-2 SR collection by date, cloud percentage, apply cloud mask, and median reduce."""
    return (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_pct))
        .map(mask_s2_sr)
        .median()
        .clip(aoi)
    )


def add_indices(img: ee.Image, tag: str) -> ee.Image:
    """Calculate NDVI, EVI, NDWI, and NDBI spectral indices with tagged band names."""
    ndvi = img.normalizedDifference(["B8", "B4"]).rename(f"NDVI_{tag}")
    evi = img.expression(
        "2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1.0))",
        {"NIR": img.select("B8"), "RED": img.select("B4"), "BLUE": img.select("B2")},
    ).rename(f"EVI_{tag}")
    ndwi = img.normalizedDifference(["B3", "B8"]).rename(f"NDWI_{tag}")
    ndbi = img.normalizedDifference(["B11", "B8"]).rename(f"NDBI_{tag}")
    return img.addBands([ndvi, evi, ndwi, ndbi])


def build_feature_stack(
    aoi: ee.Geometry,
    post_monsoon_dates: Tuple[str, str],
    summer_dates: Tuple[str, str],
    cloud_pct: int = 40,
    include_texture: bool = True,
    include_seasonal_diff: bool = True,
) -> Tuple[ee.Image, ee.Image, ee.Image]:
    """
    Construct multi-seasonal feature stack (20+ bands) combining raw spectral bands,
    spectral indices, GLCM texture, and seasonal NDVI difference.
    Returns (feature_stack, post_monsoon_composite, summer_composite).
    """
    post_monsoon = add_indices(
        get_seasonal_composite(aoi, post_monsoon_dates[0], post_monsoon_dates[1], cloud_pct),
        "pm",
    )
    summer = add_indices(
        get_seasonal_composite(aoi, summer_dates[0], summer_dates[1], cloud_pct),
        "sm",
    )

    feature_stack = post_monsoon.select(config.S2_BANDS).addBands(
        post_monsoon.select(["NDVI_pm", "EVI_pm", "NDWI_pm", "NDBI_pm"])
    ).addBands(
        summer.select(["NDVI_sm", "EVI_sm", "NDWI_sm", "NDBI_sm"])
    )

    if include_texture:
        # GLCM texture (contrast) on post-monsoon NIR (B8)
        nir_int = post_monsoon.select("B8").multiply(255).toByte()
        glcm = nir_int.glcmTexture(size=3)
        texture = glcm.select("B8_contrast").rename("NIR_contrast_pm")
        feature_stack = feature_stack.addBands(texture)

    if include_seasonal_diff:
        # Seasonal NDVI variability (Post-Monsoon vs Summer)
        ndvi_seasonal_diff = (
            post_monsoon.select("NDVI_pm")
            .subtract(summer.select("NDVI_sm"))
            .abs()
            .rename("NDVI_seasonal_diff")
        )
        feature_stack = feature_stack.addBands(ndvi_seasonal_diff)

    feature_stack = feature_stack.clip(aoi)
    return feature_stack, post_monsoon, summer


def generate_reference_labels(aoi: ee.Geometry) -> ee.Image:
    """
    Auto-generates a 5-class reference label image using ESA WorldCover v200 (10m)
    combined with Hansen Global Forest Change tree cover percentage.
    
    Classes:
      1 = Dense forest (>70% canopy)
      2 = Agroforestry / TOF (Tree Outside Forest, homestead crop-tree mosaic)
      3 = Cropland (<10% tree cover)
      4 = Built-up
      5 = Water
    """
    worldcover = ee.ImageCollection("ESA/WorldCover/v200").first().clip(aoi)
    tree_cover_pct = (
        ee.Image("UMD/hansen/global_forest_change_2023_v1_11")
        .select("treecover2000")
        .clip(aoi)
    )

    wc_tree = worldcover.eq(10)
    wc_cropland = worldcover.eq(40)
    wc_builtup = worldcover.eq(50)
    wc_water = worldcover.eq(80).Or(worldcover.eq(90))

    dense_forest = wc_tree.And(tree_cover_pct.gte(70))
    agroforestry_from_tree = wc_tree.And(tree_cover_pct.lt(70))
    agroforestry_from_crop = wc_cropland.And(tree_cover_pct.gte(10)).And(tree_cover_pct.lt(40))
    pure_cropland = wc_cropland.And(tree_cover_pct.lt(10))

    label_image = (
        ee.Image(0)
        .where(dense_forest, 1)
        .where(agroforestry_from_tree.Or(agroforestry_from_crop), 2)
        .where(pure_cropland, 3)
        .where(wc_builtup, 4)
        .where(wc_water, 5)
        .rename("class")
    )

    valid_mask = (
        dense_forest.Or(agroforestry_from_tree)
        .Or(agroforestry_from_crop)
        .Or(pure_cropland)
        .Or(wc_builtup)
        .Or(wc_water)
    )

    return label_image.updateMask(valid_mask.selfMask())


def run_rf_classification(
    aoi: ee.Geometry,
    post_monsoon_dates: Tuple[str, str],
    summer_dates: Tuple[str, str],
    class_points_dict: Dict[int, int],
    rf_trees: int = 200,
    rf_min_leaf: int = 3,
    train_ratio: float = 0.7,
    seed: int = 42,
    cloud_pct: int = 40,
    include_texture: bool = True,
    include_seasonal_diff: bool = True,
) -> Dict[str, Any]:
    """
    Executes the complete Random Forest classification workflow:
    - Builds feature stack & reference labels
    - Samples training/validation points
    - Trains smileRandomForest classifier
    - Evaluates confusion matrix, accuracy, and kappa
    - Returns model results, classified map, metrics, and feature stack
    """
    feature_stack, post_monsoon, summer = build_feature_stack(
        aoi, post_monsoon_dates, summer_dates, cloud_pct, include_texture, include_seasonal_diff
    )
    label_image = generate_reference_labels(aoi)

    class_values = [1, 2, 3, 4, 5]
    class_points = [class_points_dict.get(c, 100) for c in class_values]

    sample_pts = label_image.addBands(feature_stack).stratifiedSample(
        numPoints=max(class_points),
        classBand="class",
        region=aoi,
        scale=10,
        seed=seed,
        geometries=True,
        classValues=class_values,
        classPoints=class_points,
    )

    with_random = sample_pts.randomColumn("rand", seed)
    train_set = with_random.filter(ee.Filter.lt("rand", train_ratio))
    valid_set = with_random.filter(ee.Filter.gte("rand", train_ratio))

    band_names = feature_stack.bandNames()
    rf_classifier = ee.Classifier.smileRandomForest(
        numberOfTrees=rf_trees, minLeafPopulation=rf_min_leaf, seed=seed
    ).train(
        features=train_set,
        classProperty="class",
        inputProperties=band_names,
    )

    classified = feature_stack.classify(rf_classifier).rename("classification")

    # Accuracy Assessment
    validated = valid_set.classify(rf_classifier)
    cm = validated.errorMatrix("class", "classification")

    overall_acc = cm.accuracy().getInfo()
    kappa_val = cm.kappa().getInfo()
    matrix_list = cm.getInfo()
    prod_acc = cm.producersAccuracy().getInfo()
    cons_acc = cm.consumersAccuracy().getInfo()

    train_acc = rf_classifier.confusionMatrix().accuracy().getInfo()

    return {
        "classified_image": classified,
        "feature_stack": feature_stack,
        "post_monsoon": post_monsoon,
        "summer": summer,
        "label_image": label_image,
        "sample_pts": sample_pts,
        "train_size": train_set.size().getInfo(),
        "valid_size": valid_set.size().getInfo(),
        "overall_accuracy": overall_acc,
        "kappa": kappa_val,
        "confusion_matrix": matrix_list,
        "producers_accuracy": prod_acc,
        "consumers_accuracy": cons_acc,
        "train_resubstitution_accuracy": train_acc,
        "band_names": band_names.getInfo(),
    }


def compute_class_areas(classified_img: ee.Image, aoi: ee.Geometry) -> Dict[str, float]:
    """Computes area in square kilometers for each land-cover class."""
    pixel_area_km2 = ee.Image.pixelArea().divide(1e6)
    area_results = {}
    for i, name in enumerate(config.CLASS_NAMES):
        class_val = i + 1
        area = (
            pixel_area_km2.updateMask(classified_img.eq(class_val))
            .reduceRegion(
                reducer=ee.Reducer.sum(), geometry=aoi, scale=10, maxPixels=1e10
            )
            .get("area")
        )
        val = ee.Number(area).getInfo()
        area_results[name] = float(val) if val is not None else 0.0
    return area_results


def export_to_drive(
    classified_img: ee.Image, sample_pts: ee.FeatureCollection, aoi: ee.Geometry, folder_name: str = "GEE_exports"
) -> Tuple[ee.batch.Task, ee.batch.Task]:
    """Triggers Earth Engine batch export tasks for Classified Image and Sample Points to Google Drive."""
    image_task = ee.batch.Export.image.toDrive(
        image=classified_img.toByte(),
        description="Palakkad_LandCover_RF",
        folder=folder_name,
        fileNamePrefix="palakkad_landcover_rf",
        region=aoi,
        scale=10,
        maxPixels=1e10,
    )
    image_task.start()

    table_task = ee.batch.Export.table.toDrive(
        collection=sample_pts,
        description="Palakkad_TrainingValidationPoints",
        folder=folder_name,
        fileFormat="SHP",
    )
    table_task.start()

    return image_task, table_task
