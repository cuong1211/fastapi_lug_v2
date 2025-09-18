# models/__init__.py
"""
Models package for Dual Lung Disease Detection API

This package contains the core prediction models and explanation components:
- TwoPhaseResNetPredictor: Main prediction pipeline combining YOLO segmentation and dual ResNet50 classification
- Advanced lung classification with left/right differentiation
- GradCAM visualization and combined analysis features
"""

from .yolo_predictor import TwoPhaseResNetPredictor

__version__ = "2.0.0"
__all__ = ["TwoPhaseResNetPredictor"]

# Model information for the updated dual lung system
SUPPORTED_MODELS = {
    "segmentation": {
        "description": "YOLO model for lung region segmentation with advanced left/right classification",
        "input_size": (640, 640),
        "classes": ["lungs"],
        "output": "Left and right lung crops with enhanced position classification",
    },
    "left_lung_classification": {
        "description": "ResNet50 model for left lung disease classification",
        "input_size": (224, 224),
        "architecture": "ResNet50",
        "classes": [
            "Atelectasis",
            "Cardiomegaly",
            "Consolidation",
            "Edema",
            "Enlarged Cardiomediastinum",
            "Fracture",
            "Lung Lesion",
            "Lung Opacity",
            "No Finding",
            "Pleural Effusion",
            "Pleural Other",
            "Pneumonia",
            "Pneumothorax",
            "Support Devices",
        ],
        "features": ["GradCAM visualization", "Custom loss functions support"],
    },
    "right_lung_classification": {
        "description": "ResNet50 model for right lung disease classification",
        "input_size": (224, 224),
        "architecture": "ResNet50",
        "classes": [
            "Atelectasis",
            "Cardiomegaly",
            "Consolidation",
            "Edema",
            "Enlarged Cardiomediastinum",
            "Fracture",
            "Lung Lesion",
            "Lung Opacity",
            "No Finding",
            "Pleural Effusion",
            "Pleural Other",
            "Pneumonia",
            "Pneumothorax",
            "Support Devices",
        ],
        "features": ["GradCAM visualization", "Custom loss functions support"],
    },
}

# Disease classification information
DISEASE_CLASSES = {
    "total_classes": 14,
    "classes": [
        {
            "name": "Atelectasis",
            "description": "Collapse or closure of a lung resulting in reduced or absent gas exchange",
            "severity": "moderate",
        },
        {
            "name": "Cardiomegaly",
            "description": "Enlarged heart, often indicating underlying heart disease",
            "severity": "moderate",
        },
        {
            "name": "Consolidation",
            "description": "Region of lung tissue that has filled with liquid instead of air",
            "severity": "moderate",
        },
        {
            "name": "Edema",
            "description": "Fluid accumulation in lung tissue",
            "severity": "high",
        },
        {
            "name": "Enlarged Cardiomediastinum",
            "description": "Widening of the central chest area containing the heart",
            "severity": "moderate",
        },
        {
            "name": "Fracture",
            "description": "Broken bone visible on chest X-ray",
            "severity": "high",
        },
        {
            "name": "Lung Lesion",
            "description": "Abnormal tissue or growth in the lung",
            "severity": "high",
        },
        {
            "name": "Lung Opacity",
            "description": "Areas of increased density in lung tissue",
            "severity": "moderate",
        },
        {
            "name": "No Finding",
            "description": "Normal chest X-ray with no pathological findings",
            "severity": "normal",
        },
        {
            "name": "Pleural Effusion",
            "description": "Fluid accumulation in the pleural space around the lungs",
            "severity": "moderate",
        },
        {
            "name": "Pleural Other",
            "description": "Other pleural abnormalities not classified elsewhere",
            "severity": "moderate",
        },
        {
            "name": "Pneumonia",
            "description": "Infection causing inflammation in lung air sacs",
            "severity": "high",
        },
        {
            "name": "Pneumothorax",
            "description": "Collapsed lung due to air in the pleural space",
            "severity": "high",
        },
        {
            "name": "Support Devices",
            "description": "Medical devices visible on X-ray (pacemakers, tubes, etc.)",
            "severity": "low",
        },
    ],
}

# Pipeline capabilities
PIPELINE_FEATURES = {
    "two_phase_processing": {
        "phase1": "YOLO lung segmentation with advanced left/right classification",
        "phase2": "Dual ResNet50 classification for individual lung analysis",
    },
    "visualization_capabilities": {
        "individual_gradcam": "GradCAM visualization for each lung separately",
        "combined_visualization": "Comprehensive 2x3 layout showing both lungs",
        "side_by_side_comparison": "Direct comparison view between left and right lungs",
        "overlay_analysis": "Heatmap overlays on original lung crops",
    },
    "analysis_features": {
        "bilateral_analysis": "Independent analysis of both lungs",
        "asymmetry_detection": "Detection of asymmetric pathology",
        "clinical_recommendations": "Automated clinical notes and recommendations",
        "confidence_scoring": "Multi-level confidence assessment",
    },
    "output_formats": {
        "file_based": "File paths instead of base64 encoding",
        "session_tracking": "Unique session IDs for result management",
        "multiple_visualizations": "Various visualization types per session",
        "structured_analysis": "Comprehensive analysis summaries",
    },
}

# Version compatibility
COMPATIBILITY = {
    "tensorflow": ">=2.0.0",
    "ultralytics": ">=8.0.0",
    "opencv-python": ">=4.5.0",
    "matplotlib": ">=3.7.0",
    "numpy": ">=1.21.0",
    "pillow": ">=8.0.0",
}


def get_model_info():
    """Get comprehensive model information"""
    return {
        "version": __version__,
        "supported_models": SUPPORTED_MODELS,
        "disease_classes": DISEASE_CLASSES,
        "pipeline_features": PIPELINE_FEATURES,
        "compatibility": COMPATIBILITY,
    }


def get_disease_classes():
    """Get list of supported disease classes"""
    return [cls["name"] for cls in DISEASE_CLASSES["classes"]]


def get_severity_mapping():
    """Get disease severity mapping"""
    return {cls["name"]: cls["severity"] for cls in DISEASE_CLASSES["classes"]}


# Model loading utilities
def validate_model_requirements():
    """Validate that required dependencies are available"""
    try:
        import tensorflow as tf
        import cv2
        import numpy as np
        import matplotlib.pyplot as plt
        from ultralytics import YOLO

        return {
            "tensorflow": tf.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "ultralytics": "available",
        }
    except ImportError as e:
        return {"error": f"Missing dependency: {e}"}


def get_recommended_thresholds():
    """Get recommended confidence thresholds for different use cases"""
    return {
        "segmentation": {
            "conservative": 0.7,  # High precision, may miss some lungs
            "balanced": 0.5,  # Good balance of precision and recall
            "sensitive": 0.3,  # High recall, may include false positives
        },
        "classification": {
            "clinical_screening": 0.7,  # High confidence for clinical use
            "research": 0.5,  # Balanced for research applications
            "exploratory": 0.1,  # Low threshold for exploratory analysis
        },
    }


# Export main class for backward compatibility
TwoPhasePredictor = TwoPhaseResNetPredictor  # Alias for backward compatibility
