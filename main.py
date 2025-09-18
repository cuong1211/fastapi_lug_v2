# main.py
import uvicorn
import logging
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager

from config import settings, create_directories
from models.yolo_predictor import TwoPhaseResNetPredictor
from api.routes import router, set_models
from api.schemas import ErrorResponse
from utils.response_utils import create_error_response

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global model instance
predictor = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan - startup and shutdown events"""
    
    # Startup
    logger.info("🚀 Starting Dual Lung Disease Detection API...")
    
    # Create necessary directories
    create_directories()
    
    # Create output directories for images
    output_dirs = ["outputs", "outputs/crops", "outputs/visualizations"]
    for dir_name in output_dirs:
        Path(dir_name).mkdir(exist_ok=True)
    
    # Initialize models
    global predictor
    
    try:
        # Check if model files exist
        seg_model_path = Path(settings.segmentation_model_path)
        left_lung_model_path = Path(settings.left_lung_model_path)
        right_lung_model_path = Path(settings.right_lung_model_path)
        
        missing_models = []
        if not seg_model_path.exists():
            missing_models.append(f"Segmentation model: {seg_model_path}")
        if not left_lung_model_path.exists():
            missing_models.append(f"Left lung model: {left_lung_model_path}")
        if not right_lung_model_path.exists():
            missing_models.append(f"Right lung model: {right_lung_model_path}")
        
        if missing_models:
            logger.warning("⚠️ Missing model files:")
            for model in missing_models:
                logger.warning(f"  - {model}")
            logger.info("Please place your model files at the specified paths")
        
        if not missing_models:
            # Initialize predictor
            logger.info("Loading models...")
            predictor = TwoPhaseResNetPredictor(
                segmentation_model_path=str(seg_model_path),
                left_lung_model_path=str(left_lung_model_path),
                right_lung_model_path=str(right_lung_model_path)
            )
            
            # Set models in routes
            set_models(predictor)
            
            logger.info("✅ All models loaded successfully!")
        else:
            logger.warning("⚠️ Models not loaded - API will run in limited mode")
            
    except Exception as e:
        logger.error(f"❌ Error during startup: {e}")
        logger.warning("⚠️ API will run without models loaded")
    
    logger.info(f"🎯 API ready at http://{settings.host}:{settings.port}")
    
    yield
    
    # Shutdown
    logger.info("🔄 Shutting down API...")
    # Cleanup code here if needed
    logger.info("✅ Shutdown complete")

# Create FastAPI app
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="""
    ## 🫁 Dual Lung Disease Detection API
    
    A sophisticated two-phase deep learning system for comprehensive lung disease detection:
    
    ### 🔍 Phase 1: Lung Segmentation
    - Uses YOLO model to detect and segment left/right lung regions
    - Precise anatomical region isolation for targeted analysis
    
    ### 🎯 Phase 2: Dual Classification  
    - **Left Lung Model**: ResNet50 optimized for left lung pathology detection
    - **Right Lung Model**: ResNet50 optimized for right lung pathology detection
    - Independent analysis allowing for asymmetric disease detection
    
    ### 🔬 GradCAM Explanations
    - Visual explanations highlighting important regions for each lung
    - Original crop images and overlay visualizations
    - Downloadable analysis results
    
    ### 📊 Disease Classes (14 conditions)
    - **Normal**: No Finding
    - **Infections**: Pneumonia, Bacterial/Viral variants
    - **Structural**: Atelectasis, Cardiomegaly, Consolidation
    - **Fluid**: Edema, Pleural Effusion
    - **Other**: Enlarged Cardiomediastinum, Fracture, Lung Lesion, 
      Lung Opacity, Pleural Other, Pneumothorax, Support Devices
    
    ### 🚀 Main Endpoints
    - `/predict`: Complete analysis with GradCAM visualization
    - `/predict_fast`: Rapid prediction without visualization
    - `/compare`: Comparative analysis between lungs
    - `/download/{session_id}/{lung_side}/{image_type}`: Download result images
    
    ### 📁 Output Structure
    - **Original Crops**: `outputs/crops/` - Individual lung regions
    - **Visualizations**: `outputs/visualizations/` - GradCAM overlays
    - **Session-based**: Unique identifiers for result tracking
    """,
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allow_origins,
    allow_credentials=settings.allow_credentials,
    allow_methods=settings.allow_methods,
    allow_headers=settings.allow_headers,
)

# Mount static files for serving images
app.mount("/static", StaticFiles(directory="outputs"), name="static")

# Include routers
app.include_router(router)

# Add exception handlers
@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions"""
    logger.error(f"❌ Unhandled error: {exc}")
    from fastapi.responses import JSONResponse
    return JSONResponse(
        status_code=500,
        content=create_error_response("Internal server error", str(exc)).model_dump()
    )

# Custom info endpoint
@app.get("/info")
async def get_info():
    """Get comprehensive API information"""
    model_status = {
        "segmentation_model": False,
        "left_lung_model": False,
        "right_lung_model": False
    }
    
    if predictor:
        model_status["segmentation_model"] = hasattr(predictor, 'seg_model') and predictor.seg_model is not None
        model_status["left_lung_model"] = hasattr(predictor, 'left_lung_model') and predictor.left_lung_model is not None
        model_status["right_lung_model"] = hasattr(predictor, 'right_lung_model') and predictor.right_lung_model is not None
    
    return {
        "app_name": settings.app_name,
        "version": settings.app_version,
        "description": "Dual Lung Disease Detection with ResNet50 Classification",
        "models_loaded": predictor is not None,
        "model_status": model_status,
        "endpoints": {
            "health": "/health - Check system health",
            "predict": "/predict - Complete analysis with GradCAM",
            "predict_fast": "/predict_fast - Fast prediction without GradCAM", 
            "compare": "/compare - Compare left vs right lung findings",
            "download": "/download/{session_id}/{lung_side}/{image_type} - Download result images",
            "model_info": "/model_info - Get model information",
            "docs": "/docs - Interactive API documentation"
        },
        "features": {
            "dual_lung_analysis": True,
            "gradcam_visualization": True,
            "asymmetric_detection": True,
            "image_downloads": True,
            "session_tracking": True
        },
        "supported_formats": settings.allowed_file_types,
        "max_file_size_mb": settings.max_file_size / (1024 * 1024),
        "output_directories": {
            "crops": "outputs/crops/ - Original lung crop images",
            "visualizations": "outputs/visualizations/ - GradCAM overlay images"
        },
        "disease_classes": [
            "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
            "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion", "Lung Opacity",
            "No Finding", "Pleural Effusion", "Pleural Other", "Pneumonia",
            "Pneumothorax", "Support Devices"
        ] if predictor else [],
        "example_usage": {
            "basic_prediction": "POST /predict with chest X-ray image file",
            "fast_prediction": "POST /predict_fast for quick results",
            "download_original": "GET /download/{session_id}/left/original",
            "download_gradcam": "GET /download/{session_id}/right/gradcam"
        }
    }

if __name__ == "__main__":
    # Run the application
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level="info"
    )