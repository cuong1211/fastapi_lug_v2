# config.py
import os
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings for Dual Lung Disease Detection API"""

    # API Settings
    app_name: str = "Dual Lung Disease Detection API"
    app_version: str = "2.0.0"
    debug: bool = True
    host: str = "0.0.0.0"
    port: int = 8000

    # Model Paths - Updated for dual lung architecture
    segmentation_model_path: str = "weights/lung_segmentation_yolo.pt"
    left_lung_model_path: str = "weights/left_lung_resnet50.keras"
    right_lung_model_path: str = "weights/right_lung_resnet50.keras"

    # Phase 1: Segmentation Settings
    segmentation_conf_threshold: float = 0.5
    segmentation_iou_threshold: float = 0.45
    
    # Phase 2: Classification Settings  
    classification_conf_threshold: float = 0.1
    left_lung_conf_threshold: float = 0.1
    right_lung_conf_threshold: float = 0.1
    
    # Image Processing Settings
    lung_crop_min_size: int = 50  # Minimum size for lung crops
    lung_crop_padding: int = 10   # Padding around lung crops
    resnet_input_size: int = 224  # ResNet50 input size
    
    # GradCAM Settings
    gradcam_enabled: bool = True
    gradcam_alpha: float = 0.4    # Overlay transparency
    gradcam_colormap: str = "jet" # Colormap for heatmap
    
    # Output Settings
    save_original_crops: bool = True
    save_gradcam_overlays: bool = True
    output_image_quality: int = 95
    output_image_format: str = "PNG"
    
    # Session Management
    session_cleanup_hours: int = 24  # Auto-cleanup after 24 hours
    max_sessions_per_day: int = 1000
    
    # CORS Settings
    allow_origins: list = ["*"]
    allow_credentials: bool = True
    allow_methods: list = ["*"]
    allow_headers: list = ["*"]

    # File Upload Settings
    max_file_size: int = 20 * 1024 * 1024  # 20MB (larger for high-res X-rays)
    allowed_file_types: list = [
        "image/jpeg", 
        "image/jpg", 
        "image/png", 
        "image/bmp",
        "image/tiff"
    ]
    
    # Disease Classes Configuration
    disease_classes: list = [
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
        "Support Devices"
    ]
    
    # Prediction Thresholds
    high_confidence_threshold: float = 0.7
    medium_confidence_threshold: float = 0.3
    min_prediction_threshold: float = 0.01
    
    # Performance Settings
    enable_gpu: bool = True
    gpu_memory_fraction: float = 0.8
    batch_processing: bool = False
    max_concurrent_requests: int = 10
    
    # Logging Settings
    log_predictions: bool = True
    log_processing_times: bool = True
    log_gradcam_generation: bool = True
    
    # Advanced Features
    enable_lung_comparison: bool = True
    enable_asymmetry_detection: bool = True
    enable_severity_scoring: bool = True
    
    # Development Settings
    mock_models: bool = False  # Use mock models for testing
    benchmark_mode: bool = False
    
    # OpenAI API Key
    openai_api_key: str | None = None
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global settings instance
settings = Settings()


def create_directories():
    """Create necessary directories if they don't exist"""
    dirs = [
        "weights",
        "temp", 
        "logs",
        "outputs",
        "outputs/crops",
        "outputs/visualizations",
        "outputs/comparisons",
        "outputs/sessions"
    ]

    for dir_name in dirs:
        Path(dir_name).mkdir(exist_ok=True, parents=True)
        

def validate_model_paths():
    """Validate that model files exist"""
    model_paths = {
        "segmentation": settings.segmentation_model_path,
        "left_lung": settings.left_lung_model_path, 
        "right_lung": settings.right_lung_model_path
    }
    
    missing_models = []
    for model_name, path in model_paths.items():
        if not Path(path).exists():
            missing_models.append(f"{model_name}: {path}")
    
    return missing_models


def get_model_info():
    """Get information about model configuration"""
    return {
        "segmentation_model": {
            "path": settings.segmentation_model_path,
            "type": "YOLO",
            "task": "lung_region_segmentation",
            "confidence_threshold": settings.segmentation_conf_threshold
        },
        "left_lung_model": {
            "path": settings.left_lung_model_path,
            "type": "ResNet50",
            "task": "left_lung_disease_classification",
            "confidence_threshold": settings.left_lung_conf_threshold
        },
        "right_lung_model": {
            "path": settings.right_lung_model_path,
            "type": "ResNet50", 
            "task": "right_lung_disease_classification",
            "confidence_threshold": settings.right_lung_conf_threshold
        },
        "disease_classes": settings.disease_classes,
        "total_classes": len(settings.disease_classes)
    }


def get_processing_config():
    """Get processing configuration"""
    return {
        "image_processing": {
            "max_file_size_mb": settings.max_file_size / (1024 * 1024),
            "allowed_formats": settings.allowed_file_types,
            "resnet_input_size": settings.resnet_input_size,
            "crop_min_size": settings.lung_crop_min_size,
            "crop_padding": settings.lung_crop_padding
        },
        "gradcam": {
            "enabled": settings.gradcam_enabled,
            "alpha": settings.gradcam_alpha,
            "colormap": settings.gradcam_colormap
        },
        "output": {
            "save_crops": settings.save_original_crops,
            "save_overlays": settings.save_gradcam_overlays,
            "image_quality": settings.output_image_quality,
            "image_format": settings.output_image_format
        },
        "thresholds": {
            "high_confidence": settings.high_confidence_threshold,
            "medium_confidence": settings.medium_confidence_threshold,
            "minimum_prediction": settings.min_prediction_threshold
        }
    }


def cleanup_old_sessions():
    """Clean up old session files"""
    import time
    from datetime import datetime, timedelta
    
    try:
        cutoff_time = datetime.now() - timedelta(hours=settings.session_cleanup_hours)
        cutoff_timestamp = cutoff_time.timestamp()
        
        # Clean crops directory
        crops_dir = Path("outputs/crops")
        if crops_dir.exists():
            for file_path in crops_dir.glob("*.png"):
                if file_path.stat().st_mtime < cutoff_timestamp:
                    file_path.unlink()
        
        # Clean visualizations directory
        viz_dir = Path("outputs/visualizations")
        if viz_dir.exists():
            for file_path in viz_dir.glob("*.png"):
                if file_path.stat().st_mtime < cutoff_timestamp:
                    file_path.unlink()
                    
        print(f"✅ Cleaned up session files older than {settings.session_cleanup_hours} hours")
        
    except Exception as e:
        print(f"⚠️ Error during cleanup: {e}")


def create_example_env_file():
    """Create example .env file with all settings"""
    env_content = """# Dual Lung Disease Detection API Configuration

# API Settings
APP_NAME=Dual Lung Disease Detection API
APP_VERSION=2.0.0
DEBUG=true
HOST=0.0.0.0
PORT=8000

# Model Paths
SEGMENTATION_MODEL_PATH=weights/lung_segmentation_yolo.pt
LEFT_LUNG_MODEL_PATH=weights/left_lung_resnet50.keras
RIGHT_LUNG_MODEL_PATH=weights/right_lung_resnet50.keras

# Confidence Thresholds
SEGMENTATION_CONF_THRESHOLD=0.5
LEFT_LUNG_CONF_THRESHOLD=0.1
RIGHT_LUNG_CONF_THRESHOLD=0.1

# Image Processing
LUNG_CROP_MIN_SIZE=50
LUNG_CROP_PADDING=10
RESNET_INPUT_SIZE=224

# GradCAM Settings
GRADCAM_ENABLED=true
GRADCAM_ALPHA=0.4
GRADCAM_COLORMAP=jet

# Output Settings
SAVE_ORIGINAL_CROPS=true
SAVE_GRADCAM_OVERLAYS=true
OUTPUT_IMAGE_QUALITY=95
OUTPUT_IMAGE_FORMAT=PNG

# File Upload
MAX_FILE_SIZE=20971520  # 20MB
ALLOWED_FILE_TYPES=["image/jpeg", "image/jpg", "image/png", "image/bmp", "image/tiff"]

# Performance
ENABLE_GPU=true
GPU_MEMORY_FRACTION=0.8
MAX_CONCURRENT_REQUESTS=10

# Session Management
SESSION_CLEANUP_HOURS=24
MAX_SESSIONS_PER_DAY=1000

# Logging
LOG_PREDICTIONS=true
LOG_PROCESSING_TIMES=true
LOG_GRADCAM_GENERATION=true

# Advanced Features
ENABLE_LUNG_COMPARISON=true
ENABLE_ASYMMETRY_DETECTION=true
ENABLE_SEVERITY_SCORING=true
"""
    
    env_file = Path(".env.example")
    with open(env_file, "w") as f:
        f.write(env_content)
    
    print(f"✅ Created example environment file: {env_file}")


if __name__ == "__main__":
    print("🔧 Setting up Dual Lung Disease Detection API...")
    
    # Create directories
    create_directories()
    print("✅ Directories created")
    
    # Check model paths
    missing_models = validate_model_paths()
    if missing_models:
        print("⚠️ Missing model files:")
        for model in missing_models:
            print(f"  - {model}")
    else:
        print("✅ All model files found")
    
    # Create example env file
    create_example_env_file()
    
    # Display configuration info
    print("\n📊 Current Configuration:")
    model_info = get_model_info()
    for model_name, info in model_info.items():
        if model_name != "disease_classes" and model_name != "total_classes":
            print(f"  {model_name}: {info['type']} ({info['task']})")
    
    print(f"\n🎯 Disease Classes ({len(settings.disease_classes)}):")
    for i, disease in enumerate(settings.disease_classes, 1):
        print(f"  {i:2d}. {disease}")
        
    print(f"\n🚀 API will be available at: http://{settings.host}:{settings.port}")
    print("📚 Documentation will be at: http://localhost:8000/docs")
    
    print("\n✅ Setup completed successfully!")