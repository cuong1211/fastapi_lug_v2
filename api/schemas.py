# api/schemas.py
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional, Dict, Any
from datetime import datetime


class PredictionResult(BaseModel):
    """Single prediction result"""
    class_name: str = Field(description="Predicted disease class")
    confidence: float = Field(description="Prediction confidence (0-1)")


# Remove LungPrediction as it's causing conflicts - use PredictionResult everywhere


class LungAnalysisResult(BaseModel):
    """Analysis result for one lung (left or right)"""
    lung_side: str = Field(description="'left' or 'right'")
    predictions: List[PredictionResult] = Field(description="List of predictions ordered by confidence")
    original_image_path: Optional[str] = Field(None, description="Path to original cropped lung image")
    gradcam_image_path: Optional[str] = Field(None, description="Path to GradCAM visualization image")
    error: Optional[str] = Field(None, description="Error message if processing failed")


class CombinedVisualization(BaseModel):
    """Combined visualization information"""
    dual_lung_gradcam_path: Optional[str] = Field(None, description="Path to comprehensive dual lung GradCAM visualization")
    side_by_side_comparison_path: Optional[str] = Field(None, description="Path to side-by-side lung comparison")
    has_both_lungs: bool = Field(description="Whether both lungs were detected")
    visualization_type: str = Field(description="Type of visualization created")
    error: Optional[str] = Field(None, description="Error message if visualization failed")


class ClinicalFindings(BaseModel):
    """Clinical findings for analysis summary"""
    primary_finding: str = Field(description="Primary pathological finding")
    confidence: float = Field(description="Confidence score")
    status: str = Field(description="'normal' or 'abnormal'")
    high_confidence: bool = Field(description="Whether confidence is above threshold")


class ComparisonFindings(BaseModel):
    """Comparison findings between lungs"""
    symmetric_findings: bool = Field(description="Whether findings are symmetric")
    both_normal: bool = Field(description="Whether both lungs are normal")
    both_abnormal: bool = Field(description="Whether both lungs show abnormalities")
    asymmetric_pathology: bool = Field(description="Whether there's asymmetric pathology")


class AnalysisSummary(BaseModel):
    """Comprehensive analysis summary"""
    total_lungs_detected: int = Field(description="Number of lungs detected")
    bilateral_analysis: bool = Field(description="Whether bilateral analysis was possible")
    findings: Dict[str, Any] = Field(description="Detailed findings for each lung and comparison")
    clinical_notes: List[str] = Field(description="Clinical notes and observations")
    recommendation_level: str = Field(description="'normal', 'attention', or 'urgent'")


class SegmentationInfo(BaseModel):
    """Enhanced segmentation information"""
    id: int = Field(description="Detection ID")
    bbox: List[int] = Field(description="Bounding box [x1, y1, x2, y2]")
    confidence: float = Field(description="Segmentation confidence")
    classification_confidence: float = Field(description="Left/right classification confidence")
    class_id: int = Field(description="Detected class ID")
    lung_side: str = Field(description="'left' or 'right'")
    center_x: float = Field(description="Center X coordinate")
    area: float = Field(description="Detected area in pixels")


class ProcessingInfo(BaseModel):
    """Enhanced processing information"""
    left_lung_detected: bool = Field(description="Whether left lung was detected")
    right_lung_detected: bool = Field(description="Whether right lung was detected")
    total_detections: int = Field(description="Total number of detections")
    advanced_classification: bool = Field(description="Whether advanced lung classification was used")


class DualLungPredictionResponse(BaseModel):
    """Enhanced main response for dual lung prediction"""
    session_id: str = Field(description="Unique session identifier")
    image_name: str = Field(description="Original image filename")
    timestamp: datetime = Field(description="Processing timestamp")
    
    # Lung analysis results
    left_lung: LungAnalysisResult = Field(description="Left lung analysis results")
    right_lung: LungAnalysisResult = Field(description="Right lung analysis results")
    
    # Combined visualization
    combined_visualization: CombinedVisualization = Field(description="Combined visualization paths and info")
    
    # Enhanced analysis
    analysis_summary: AnalysisSummary = Field(description="Comprehensive analysis summary")
    
    # Additional info
    segmentation_info: List[SegmentationInfo] = Field(description="Enhanced segmentation detection details")
    processing_info: ProcessingInfo = Field(description="Enhanced processing information")


class FastDualLungResponse(BaseModel):
    """Fast response without GradCAM visualization"""
    session_id: str = Field(description="Unique session identifier")
    image_name: str = Field(description="Original image filename")
    timestamp: datetime = Field(description="Processing timestamp")
    
    # Simplified lung results
    left_lung: Dict[str, Any] = Field(description="Left lung predictions only")
    right_lung: Dict[str, Any] = Field(description="Right lung predictions only")
    
    processing_info: ProcessingInfo = Field(description="Processing information")


class HealthResponse(BaseModel):
    """Health check response"""
    # Fix protected namespace warning
    model_config = ConfigDict(protected_namespaces=())
    
    status: str = Field(description="Health status")
    models_loaded: bool = Field(description="Whether all models are loaded")
    timestamp: datetime = Field(description="Response timestamp")
    app_name: str = Field(description="Application name")
    version: str = Field(description="Application version")
    model_info: Dict[str, Any] = Field(description="Individual model status information")


class ErrorResponse(BaseModel):
    """Error response"""
    error: str = Field(description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    timestamp: datetime = Field(description="Error timestamp")
    session_id: Optional[str] = Field(None, description="Session ID if available")


class ComparisonResponse(BaseModel):
    """Response for comparing individual lung predictions"""
    session_id: str = Field(description="Unique session identifier")
    image_name: str = Field(description="Original image filename")
    
    left_lung_summary: Dict[str, Any] = Field(description="Left lung prediction summary")
    right_lung_summary: Dict[str, Any] = Field(description="Right lung prediction summary")
    
    comparison: Dict[str, Any] = Field(description="Comparison analysis between lungs")
    recommendations: List[str] = Field(description="Clinical recommendations based on findings")


class ImagePathResponse(BaseModel):
    """Response containing image file paths"""
    original_path: str = Field(description="Path to original image")
    gradcam_path: str = Field(description="Path to GradCAM visualization")
    lung_side: str = Field(description="'left' or 'right'")


class BatchPredictionRequest(BaseModel):
    """Request for batch prediction (future feature)"""
    image_ids: List[str] = Field(description="List of image identifiers")
    include_gradcam: bool = Field(True, description="Whether to include GradCAM visualization")
    confidence_threshold: float = Field(0.5, description="Minimum confidence threshold")


class ModelInfoResponse(BaseModel):
    """Information about loaded models"""
    # Fix protected namespace warning  
    model_config = ConfigDict(protected_namespaces=())
    
    segmentation_model: Dict[str, Any] = Field(description="Segmentation model info")
    left_lung_model: Dict[str, Any] = Field(description="Left lung classification model info")
    right_lung_model: Dict[str, Any] = Field(description="Right lung classification model info")
    class_names: List[str] = Field(description="Available disease classes")
    total_classes: int = Field(description="Total number of classes")


# Legacy schemas for backward compatibility
class SegmentInfo(BaseModel):
    """Legacy segment info (use SegmentationInfo instead)"""
    segment_id: int = Field(description="Segment ID")
    bbox: List[int] = Field(description="Bounding box [x1, y1, x2, y2]")
    predictions: List[PredictionResult] = Field(description="Predictions for this segment")


class PredictionResponse(BaseModel):
    """Legacy prediction response (use DualLungPredictionResponse instead)"""
    image_name: str = Field(description="Original filename")
    predictions: List[PredictionResult] = Field(description="Final predictions")
    num_segments_detected: int = Field(description="Number of segments detected")
    segment_details: List[SegmentInfo] = Field(description="Segment details")
    processing_info: ProcessingInfo = Field(description="Processing information")
    masked_image_base64: Optional[str] = Field(None, description="Base64 encoded masked image")


class FastPredictionResponse(BaseModel):
    """Legacy fast prediction response"""
    image_name: str = Field(description="Original filename")
    predictions: List[PredictionResult] = Field(description="Final predictions")
    num_segments_detected: int = Field(description="Number of segments detected")
    segment_details: List[SegmentInfo] = Field(description="Segment details")
    processing_info: ProcessingInfo = Field(description="Processing information")


class DebugResponse(BaseModel):
    """Debug response for model inspection"""
    # Fix protected namespace warning
    model_config = ConfigDict(protected_namespaces=())
    
    image_name: str = Field(description="Original filename")
    session_id: str = Field(description="Session identifier")
    timestamp: datetime = Field(description="Processing timestamp")
    
    # Raw model outputs
    segmentation_results: Dict[str, Any] = Field(description="Raw segmentation model output")
    left_lung_results: Optional[Dict[str, Any]] = Field(None, description="Raw left lung classification output")
    right_lung_results: Optional[Dict[str, Any]] = Field(None, description="Raw right lung classification output")
    
    # Processing details
    processing_steps: List[str] = Field(description="List of processing steps taken")
    timing_info: Dict[str, float] = Field(description="Timing information for each step")
    
    # Model info
    model_versions: Dict[str, str] = Field(description="Version info for loaded models")
    confidence_thresholds: Dict[str, float] = Field(description="Applied confidence thresholds")
    
    # Debug flags
    debug_info: Dict[str, Any] = Field(description="Additional debug information")


# Additional utility schemas that might be needed
class ValidationResponse(BaseModel):
    """Response for input validation"""
    is_valid: bool = Field(description="Whether input is valid")
    errors: List[str] = Field(description="List of validation errors")
    warnings: List[str] = Field(description="List of validation warnings")


class StatusResponse(BaseModel):
    """General status response"""
    status: str = Field(description="Status message")
    details: Dict[str, Any] = Field(description="Additional status details")
    timestamp: datetime = Field(description="Status timestamp")