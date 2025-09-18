# api/routes.py
import time
import logging
from datetime import datetime
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from fastapi.responses import JSONResponse, FileResponse
from pathlib import Path

from models.yolo_predictor import TwoPhaseResNetPredictor
from api.schemas import (
    DualLungPredictionResponse, FastDualLungResponse, HealthResponse, 
    ErrorResponse, ComparisonResponse, ModelInfoResponse, ImagePathResponse,
    LungAnalysisResult, PredictionResult, SegmentationInfo, ProcessingInfo,
    CombinedVisualization, AnalysisSummary
)
from utils.image_utils import read_image_from_bytes, validate_image
from utils.response_utils import validate_file_upload, create_error_response
from config import settings

logger = logging.getLogger(__name__)

# Global model instances
predictor: TwoPhaseResNetPredictor = None

router = APIRouter()

def set_models(pred_model):
    """Set global model instances"""
    global predictor
    predictor = pred_model

def get_predictor():
    """Dependency to get predictor instance"""
    if predictor is None:
        raise HTTPException(
            status_code=503, 
            detail="Models not loaded. Please check server logs."
        )
    return predictor

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        models_loaded = predictor is not None
        
        model_info = {
            "segmentation_model": False,
            "left_lung_model": False,
            "right_lung_model": False
        }
        
        if predictor:
            model_info["segmentation_model"] = hasattr(predictor, 'seg_model') and predictor.seg_model is not None
            model_info["left_lung_model"] = hasattr(predictor, 'left_lung_model') and predictor.left_lung_model is not None
            model_info["right_lung_model"] = hasattr(predictor, 'right_lung_model') and predictor.right_lung_model is not None
        
        return HealthResponse(
            status="healthy" if models_loaded else "degraded",
            models_loaded=models_loaded,
            timestamp=datetime.now(),
            app_name=settings.app_name,
            version=settings.app_version,
            model_info=model_info
        )
        
    except Exception as e:
        logger.error(f"❌ Health check failed: {e}")
        return HealthResponse(
            status="unhealthy",
            models_loaded=False,
            timestamp=datetime.now(),
            app_name=settings.app_name,
            version=settings.app_version,
            model_info={"error": str(e)}
        )


@router.post("/predict", response_model=DualLungPredictionResponse)
async def predict_dual_lungs(
    file: UploadFile = File(...),
    seg_threshold: float = None,
    predictor_instance: TwoPhaseResNetPredictor = Depends(get_predictor)
):
    """
    Complete dual lung prediction with GradCAM visualization
    
    Args:
        file: Chest X-ray image file
        seg_threshold: Segmentation confidence threshold (optional)
        
    Returns:
        Complete prediction results with file paths to visualizations
    """
    start_time = time.time()
    
    try:
        # Validate file upload
        file_content = await file.read()
        is_valid, error_msg = validate_file_upload(file.content_type, len(file_content))
        
        if not is_valid:
            raise HTTPException(status_code=400, detail=error_msg)
        
        logger.info(f"🔍 Processing image: {file.filename}")
        
        # Read and validate image
        image = read_image_from_bytes(file_content)
        if not validate_image(image):
            raise HTTPException(status_code=400, detail="Invalid image format")
        
        # Run prediction
        results = predictor_instance.predict(image, seg_threshold)
        
        if 'error' in results:
            raise HTTPException(status_code=500, detail=results['error'])
        
        # Format response using response_utils
        from utils.response_utils import create_dual_lung_prediction_response
        response_obj = await create_dual_lung_prediction_response(file.filename, results)
        # Nếu cần trả về JSONResponse để tránh lỗi datetime, dùng:
        # from fastapi.responses import JSONResponse
        # return JSONResponse(content=response_obj.model_dump())
        return response_obj
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@router.post("/predict_fast", response_model=FastDualLungResponse)
async def predict_dual_lungs_fast(
    file: UploadFile = File(...),
    seg_threshold: float = None,
    predictor_instance: TwoPhaseResNetPredictor = Depends(get_predictor)
):
    """
    Fast dual lung prediction without GradCAM visualization
    
    Args:
        file: Chest X-ray image file
        seg_threshold: Segmentation confidence threshold (optional)
        
    Returns:
        Prediction results without visualization files
    """
    start_time = time.time()
    
    try:
        # Validate file upload
        file_content = await file.read()
        is_valid, error_msg = validate_file_upload(file.content_type, len(file_content))
        
        if not is_valid:
            raise HTTPException(status_code=400, detail=error_msg)
        
        logger.info(f"🚀 Fast processing image: {file.filename}")
        
        # Read and validate image
        image = read_image_from_bytes(file_content)
        if not validate_image(image):
            raise HTTPException(status_code=400, detail="Invalid image format")
        
        # Run segmentation only
        left_lung_crop, right_lung_crop, detections = predictor_instance.segment_lungs(image, seg_threshold)
        
        # Run classification without GradCAM
        left_results = {}
        right_results = {}
        
        if left_lung_crop is not None:
            left_results = predictor_instance.classify_lung(left_lung_crop, predictor_instance.left_lung_model, 'left')
            # Remove paths for fast response
            left_results.pop('original_image_path', None)
            left_results.pop('gradcam_image_path', None)
        
        if right_lung_crop is not None:
            right_results = predictor_instance.classify_lung(right_lung_crop, predictor_instance.right_lung_model, 'right')
            # Remove paths for fast response
            right_results.pop('original_image_path', None)
            right_results.pop('gradcam_image_path', None)
        
        processing_time = time.time() - start_time
        
        # Format response using response_utils
        from utils.response_utils import create_fast_dual_lung_response
        response = create_fast_dual_lung_response(
            image_name=file.filename,
            session_id=f"fast_{int(time.time())}",
            left_lung=left_results,
            right_lung=right_results,
            processing_info={
                "left_lung_detected": left_lung_crop is not None,
                "right_lung_detected": right_lung_crop is not None,
                "total_detections": len(detections),
                "advanced_classification": False
            }
        )
        
        logger.info(f"⚡ Fast prediction completed in {processing_time:.2f}s")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Fast prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Fast prediction failed: {str(e)}")


@router.post("/compare", response_model=ComparisonResponse)
async def compare_lung_predictions(
    file: UploadFile = File(...),
    predictor_instance: TwoPhaseResNetPredictor = Depends(get_predictor)
):
    """
    Compare predictions between left and right lungs
    
    Args:
        file: Chest X-ray image file
        
    Returns:
        Comparison analysis between lung predictions
    """
    try:
        # Validate file upload
        file_content = await file.read()
        is_valid, error_msg = validate_file_upload(file.content_type, len(file_content))
        
        if not is_valid:
            raise HTTPException(status_code=400, detail=error_msg)
        
        # Read and validate image
        image = read_image_from_bytes(file_content)
        if not validate_image(image):
            raise HTTPException(status_code=400, detail="Invalid image format")
        
        # Run prediction
        results = predictor_instance.predict(image)
        
        left_lung = results.get('left_lung', {})
        right_lung = results.get('right_lung', {})
        
        # Use response_utils for analysis
        from utils.response_utils import (
            summarize_lung_predictions, 
            generate_clinical_recommendations
        )
        
        left_summary = summarize_lung_predictions(left_lung)
        right_summary = summarize_lung_predictions(right_lung)
        
        # Generate recommendations
        recommendations = generate_clinical_recommendations(
            left_summary, 
            right_summary, 
            bilateral_analysis=results.get('processing_info', {}).get('total_detections', 0) >= 2
        )
        
        # Simple comparison analysis
        comparison = {
            "both_lungs_detected": 'error' not in left_lung and 'error' not in right_lung,
            "asymmetric_findings": False,
            "bilateral_analysis": results.get('processing_info', {}).get('total_detections', 0) >= 2
        }
        
        if left_summary.get('top_finding') and right_summary.get('top_finding'):
            comparison["asymmetric_findings"] = left_summary['top_finding'] != right_summary['top_finding']
        
        response = ComparisonResponse(
            session_id=results.get('session_id', 'unknown'),
            image_name=file.filename,
            left_lung_summary=left_summary,
            right_lung_summary=right_summary,
            comparison=comparison,
            recommendations=recommendations
        )
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Comparison error: {e}")
        raise HTTPException(status_code=500, detail=f"Comparison failed: {str(e)}")


@router.get("/download/{session_id}/{image_type}")
async def download_combined_image(session_id: str, image_type: str):
    """
    Download combined visualization images
    
    Args:
        session_id: Session identifier
        image_type: 'dual_gradcam', 'comparison', or 'left_original', 'left_gradcam', 'right_original', 'right_gradcam'
        
    Returns:
        Image file
    """
    try:
        valid_types = ['dual_gradcam', 'comparison', 'left_original', 'left_gradcam', 'right_original', 'right_gradcam']
        if image_type not in valid_types:
            raise HTTPException(
                status_code=400, 
                detail=f"image_type must be one of: {', '.join(valid_types)}"
            )
        
        # Find the file based on type
        if image_type == 'dual_gradcam':
            pattern = f"{session_id}_dual_lung_gradcam_*.png"
            search_dir = Path("outputs/visualizations")
        elif image_type == 'comparison':
            pattern = f"{session_id}_lung_comparison_*.png"
            search_dir = Path("outputs/visualizations")
        elif 'original' in image_type:
            lung_side = image_type.split('_')[0]  # 'left' or 'right'
            pattern = f"{session_id}_{lung_side}_lung_original_*.png"
            search_dir = Path("outputs/crops")
        else:  # gradcam types
            lung_side = image_type.split('_')[0]  # 'left' or 'right'
            pattern = f"{session_id}_{lung_side}_lung_gradcam_*.png"
            search_dir = Path("outputs/visualizations")
        
        matching_files = list(search_dir.glob(pattern))
        
        if not matching_files:
            raise HTTPException(
                status_code=404, 
                detail=f"Image file not found for session {session_id} and type {image_type}"
            )
        
        # Return the most recent file if multiple matches
        file_path = max(matching_files, key=lambda x: x.stat().st_mtime)
        
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Image file not found")
        
        return FileResponse(
            path=str(file_path),
            media_type="image/png",
            filename=file_path.name
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Download error: {e}")
        raise HTTPException(status_code=500, detail=f"Download failed: {str(e)}")


@router.get("/download/{session_id}/{lung_side}/{image_type}")
async def download_image(session_id: str, lung_side: str, image_type: str):
    """
    Download generated image files (legacy endpoint for backward compatibility)
    
    Args:
        session_id: Session identifier
        lung_side: 'left' or 'right'
        image_type: 'original' or 'gradcam'
        
    Returns:
        Image file
    """
    try:
        if lung_side not in ['left', 'right']:
            raise HTTPException(status_code=400, detail="lung_side must be 'left' or 'right'")
        
        if image_type not in ['original', 'gradcam']:
            raise HTTPException(status_code=400, detail="image_type must be 'original' or 'gradcam'")
        
        # Redirect to new endpoint format
        new_image_type = f"{lung_side}_{image_type}"
        return await download_combined_image(session_id, new_image_type)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Legacy download error: {e}")
        raise HTTPException(status_code=500, detail=f"Download failed: {str(e)}")


@router.get("/model_info", response_model=ModelInfoResponse)
async def get_model_info(predictor_instance: TwoPhaseResNetPredictor = Depends(get_predictor)):
    """Get information about loaded models"""
    try:
        return ModelInfoResponse(
            segmentation_model={
                "type": "YOLO",
                "loaded": hasattr(predictor_instance, 'seg_model'),
                "task": "lung_segmentation"
            },
            left_lung_model={
                "type": "ResNet50",
                "loaded": hasattr(predictor_instance, 'left_lung_model'),
                "task": "left_lung_classification"
            },
            right_lung_model={
                "type": "ResNet50", 
                "loaded": hasattr(predictor_instance, 'right_lung_model'),
                "task": "right_lung_classification"
            },
            class_names=predictor_instance.class_names,
            total_classes=len(predictor_instance.class_names)
        )
        
    except Exception as e:
        logger.error(f"❌ Model info error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get model info: {str(e)}")