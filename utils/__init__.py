# utils/__init__.py
"""
Utilities package for Dual Lung Disease Detection API

This package contains utility functions for image processing, response formatting,
and other common operations for the enhanced dual lung classification system:
- image_utils: Image processing, conversion, and manipulation functions
- response_utils: Enhanced API response formatting with dual lung support
"""

# Image utilities
from .image_utils import (
    # Core image operations
    read_image_from_bytes,
    read_image_from_path,
    image_to_base64,
    base64_to_image,
    
    # Image transformations
    resize_image,
    crop_image,
    normalize_image,
    denormalize_image,
    pad_image,
    rotate_image,
    flip_image,
    
    # Image utilities
    validate_image,
    get_image_info,
    save_image
)

# Enhanced response utilities for dual lung system
from .response_utils import (
    # Enhanced response formatters
    create_dual_lung_prediction_response,
    create_fast_dual_lung_response,
    create_health_response,
    create_error_response,
    create_comparison_response,
    
    # Enhanced data formatters
    format_predictions,
    format_lung_analysis_result,
    format_segmentation_info,
    format_combined_visualization,
    format_analysis_summary,
    
    # Validation and helpers
    validate_file_upload,
    validate_prediction_results,
    log_prediction_summary,
    calculate_confidence_stats,
    
    # Analysis utilities
    summarize_lung_predictions,
    generate_clinical_recommendations,
    format_processing_time
)

__version__ = "2.0.0"
__all__ = [
    # Image utilities
    "read_image_from_bytes",
    "read_image_from_path", 
    "image_to_base64",
    "base64_to_image",
    "resize_image",
    "crop_image", 
    "normalize_image",
    "denormalize_image",
    "pad_image",
    "rotate_image",
    "flip_image",
    "validate_image",
    "get_image_info",
    "save_image",
    
    # Enhanced response utilities
    "create_dual_lung_prediction_response",
    "create_fast_dual_lung_response",
    "create_health_response", 
    "create_error_response",
    "create_comparison_response",
    "format_predictions",
    "format_lung_analysis_result",
    "format_segmentation_info",
    "format_combined_visualization",
    "format_analysis_summary",
    "validate_file_upload",
    "validate_prediction_results",
    "log_prediction_summary",
    "calculate_confidence_stats",
    "summarize_lung_predictions",
    "generate_clinical_recommendations",
    "format_processing_time"
]

# Enhanced utility constants for dual lung system
IMAGE_FORMATS = {
    'JPEG': ['.jpg', '.jpeg'],
    'PNG': ['.png'],
    'WEBP': ['.webp'],
    'BMP': ['.bmp'],
    'TIFF': ['.tiff', '.tif']
}

SUPPORTED_DTYPES = [
    'uint8', 'uint16', 'uint32',
    'int8', 'int16', 'int32', 
    'float16', 'float32', 'float64'
]

DEFAULT_CONFIG = {
    "max_image_size": (2048, 2048),
    "default_quality": 95,
    "default_format": "PNG",
    "interpolation": "linear",
    "resnet_input_size": (224, 224),
    "gradcam_colormap": "jet"
}

# Response formatting constants
RESPONSE_FORMATS = {
    "dual_lung_prediction": {
        "includes_gradcam": True,
        "includes_combined_viz": True,
        "includes_analysis_summary": True,
        "file_based_outputs": True
    },
    "fast_prediction": {
        "includes_gradcam": False,
        "includes_combined_viz": False,
        "includes_analysis_summary": False,
        "file_based_outputs": False
    },
    "comparison": {
        "includes_recommendations": True,
        "includes_asymmetry_analysis": True,
        "bilateral_analysis": True
    }
}

# Clinical recommendation levels
CLINICAL_LEVELS = {
    "normal": {
        "priority": 0,
        "description": "No significant abnormalities detected",
        "action": "Continue routine monitoring"
    },
    "attention": {
        "priority": 1,
        "description": "Findings require clinical attention",
        "action": "Clinical follow-up advised"
    },
    "urgent": {
        "priority": 2,
        "description": "Urgent findings detected",
        "action": "Immediate clinical attention recommended"
    }
}

# Confidence thresholds
CONFIDENCE_THRESHOLDS = {
    "high": 0.7,
    "medium": 0.3,
    "low": 0.0
}

# Visualization types
VISUALIZATION_TYPES = {
    "individual_gradcam": {
        "description": "GradCAM for individual lung",
        "file_pattern": "{session_id}_{lung_side}_lung_gradcam_{timestamp}.png"
    },
    "dual_gradcam": {
        "description": "Combined GradCAM visualization (2x3 layout)",
        "file_pattern": "{session_id}_dual_lung_gradcam_{timestamp}.png"
    },
    "comparison": {
        "description": "Side-by-side lung comparison",
        "file_pattern": "{session_id}_lung_comparison_{timestamp}.png"
    },
    "original_crop": {
        "description": "Original lung crop",
        "file_pattern": "{session_id}_{lung_side}_lung_original_{timestamp}.png"
    }
}

def get_utility_info():
    """Get information about available utilities and configurations"""
    return {
        "version": __version__,
        "image_formats": IMAGE_FORMATS,
        "supported_dtypes": SUPPORTED_DTYPES,
        "default_config": DEFAULT_CONFIG,
        "response_formats": RESPONSE_FORMATS,
        "clinical_levels": CLINICAL_LEVELS,
        "confidence_thresholds": CONFIDENCE_THRESHOLDS,
        "visualization_types": VISUALIZATION_TYPES
    }

def validate_utility_dependencies():
    """Validate that required utility dependencies are available"""
    try:
        import cv2
        import numpy as np
        import base64
        import io
        from PIL import Image
        from datetime import datetime
        from pathlib import Path
        
        return {
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "pillow": Image.__version__ if hasattr(Image, '__version__') else "available",
            "status": "all_dependencies_available"
        }
    except ImportError as e:
        return {"error": f"Missing dependency: {e}", "status": "missing_dependencies"}

def get_file_size_limits():
    """Get current file size limits and recommendations"""
    return {
        "max_file_size_mb": 20,
        "recommended_size_mb": 10,
        "min_resolution": (512, 512),
        "recommended_resolution": (1024, 1024),
        "max_resolution": (2048, 2048),
        "supported_formats": list(IMAGE_FORMATS.keys())
    }

# Helper functions for common operations
def is_valid_image_format(filename: str) -> bool:
    """Check if filename has a valid image format"""
    from pathlib import Path
    suffix = Path(filename).suffix.lower()
    return any(suffix in formats for formats in IMAGE_FORMATS.values())

def get_recommended_settings():
    """Get recommended settings for different use cases"""
    return {
        "clinical_use": {
            "segmentation_threshold": 0.7,
            "classification_threshold": 0.7,
            "gradcam_enabled": True,
            "combined_visualization": True
        },
        "research_use": {
            "segmentation_threshold": 0.5,
            "classification_threshold": 0.5,
            "gradcam_enabled": True,
            "combined_visualization": True
        },
        "screening_use": {
            "segmentation_threshold": 0.3,
            "classification_threshold": 0.3,
            "gradcam_enabled": False,
            "combined_visualization": False
        }
    }