# utils/response_utils.py
from datetime import datetime
from typing import List, Dict, Any, Optional
import logging
from api.schemas import (
    PredictionResult,
    LungAnalysisResult,
    SegmentationInfo,
    ProcessingInfo,
    DualLungPredictionResponse,
    FastDualLungResponse,
    HealthResponse,
    ErrorResponse,
    CombinedVisualization,
    AnalysisSummary,
    ComparisonResponse,
)
from config import settings
from models.openai_explainer import get_openai_explainer
import asyncio

logger = logging.getLogger(__name__)


def format_predictions(predictions: List[Dict]) -> List[PredictionResult]:
    """
    Format raw predictions to PredictionResult objects

    Args:
        predictions: Raw prediction list

    Returns:
        List of PredictionResult objects
    """
    try:
        formatted_predictions = []
        for pred in predictions:
            formatted_predictions.append(
                PredictionResult(
                    class_name=pred["class"], confidence=round(pred["confidence"], 4)
                )
            )
        return formatted_predictions

    except Exception as e:
        logger.error(f"Error formatting predictions: {e}")
        return []


def format_lung_analysis_result(lung_result: Dict) -> LungAnalysisResult:
    """
    Format lung result to LungAnalysisResult schema

    Args:
        lung_result: Raw lung analysis result

    Returns:
        LungAnalysisResult object
    """
    try:
        if "error" in lung_result:
            return LungAnalysisResult(
                lung_side=lung_result.get("lung_side", "unknown"),
                predictions=[],
                error=lung_result["error"],
            )

        predictions = format_predictions(lung_result.get("predictions", []))

        return LungAnalysisResult(
            lung_side=lung_result.get("lung_side", "unknown"),
            predictions=predictions,
            original_image_path=lung_result.get("original_image_path"),
            gradcam_image_path=lung_result.get("gradcam_image_path"),
        )

    except Exception as e:
        logger.error(f"Error formatting lung analysis result: {e}")
        return LungAnalysisResult(
            lung_side="unknown", predictions=[], error=f"Formatting error: {str(e)}"
        )


def format_segmentation_info(detections: List[Dict]) -> List[SegmentationInfo]:
    """
    Format raw segmentation details to SegmentationInfo objects

    Args:
        detections: Raw segmentation detection list

    Returns:
        List of SegmentationInfo objects
    """
    try:
        formatted_detections = []
        for detection in detections:
            formatted_detections.append(
                SegmentationInfo(
                    id=detection.get("id", 0),
                    bbox=detection.get("bbox", [0, 0, 0, 0]),
                    confidence=detection.get("confidence", 0.0),
                    classification_confidence=detection.get(
                        "classification_confidence", 0.0
                    ),
                    class_id=detection.get("class", 0),
                    lung_side=detection.get("lung_side", "unknown"),
                    center_x=detection.get("center_x", 0.0),
                    area=detection.get("area", 0.0),
                )
            )
        return formatted_detections

    except Exception as e:
        logger.error(f"Error formatting segmentation info: {e}")
        return []


def format_combined_visualization(combined_viz: Dict) -> CombinedVisualization:
    """
    Format combined visualization info

    Args:
        combined_viz: Raw combined visualization data

    Returns:
        CombinedVisualization object
    """
    try:
        return CombinedVisualization(
            dual_lung_gradcam_path=combined_viz.get("dual_lung_gradcam_path"),
            side_by_side_comparison_path=combined_viz.get(
                "side_by_side_comparison_path"
            ),
            has_both_lungs=combined_viz.get("has_both_lungs", False),
            visualization_type=combined_viz.get("visualization_type", "unknown"),
            error=combined_viz.get("error"),
        )

    except Exception as e:
        logger.error(f"Error formatting combined visualization: {e}")
        return CombinedVisualization(
            has_both_lungs=False,
            visualization_type="error",
            error=f"Formatting error: {str(e)}",
        )


def format_analysis_summary(analysis_summary: Dict) -> AnalysisSummary:
    """
    Format analysis summary

    Args:
        analysis_summary: Raw analysis summary data

    Returns:
        AnalysisSummary object
    """
    try:
        return AnalysisSummary(
            total_lungs_detected=analysis_summary.get("total_lungs_detected", 0),
            bilateral_analysis=analysis_summary.get("bilateral_analysis", False),
            findings=analysis_summary.get("findings", {}),
            clinical_notes=analysis_summary.get("clinical_notes", []),
            recommendation_level=analysis_summary.get("recommendation_level", "normal"),
        )

    except Exception as e:
        logger.error(f"Error formatting analysis summary: {e}")
        return AnalysisSummary(
            total_lungs_detected=0,
            bilateral_analysis=False,
            findings={},
            clinical_notes=[f"Error in analysis: {str(e)}"],
            recommendation_level="unknown",
        )


async def create_dual_lung_prediction_response(
    image_name: str, results: Dict
) -> DualLungPredictionResponse:
    """
    Create complete dual lung prediction response

    Args:
        image_name: Original filename
        results: Complete prediction results from TwoPhaseResNetPredictor

    Returns:
        DualLungPredictionResponse object
    """
    try:
        left_lung_result = results.get("left_lung", {})
        right_lung_result = results.get("right_lung", {})
        analysis_summary_raw = results.get("analysis_summary", {})

        # Lấy thông tin chuẩn đoán từng phổi
        left_finding = analysis_summary_raw.get("findings", {}).get("left_lung", {})
        right_finding = analysis_summary_raw.get("findings", {}).get("right_lung", {})

        # Gọi OpenAI để sinh mô tả cho từng phổi
        explainer = get_openai_explainer()
        clinical_notes = []
        if explainer.is_available():
            left_note = None
            right_note = None
            try:
                if left_finding:
                    left_note = await explainer.get_disease_description(
                        None,  # Không truyền ảnh để tránh token nổ
                        left_finding.get("primary_finding", "Unknown"),
                        left_finding.get("confidence", 0.0),
                        []  # Có thể truyền thêm danh sách dự đoán nếu có
                    )
                if right_finding:
                    right_note = await explainer.get_disease_description(
                        None,
                        right_finding.get("primary_finding", "Unknown"),
                        right_finding.get("confidence", 0.0),
                        []
                    )
            except Exception as e:
                logger.error(f"OpenAI clinical note error: {e}")
            if left_note:
                clinical_notes.append(f"Left lung: {left_note}")
            if right_note:
                clinical_notes.append(f"Right lung: {right_note}")
        # Nếu không dùng được OpenAI, giữ lại clinical_notes cũ
        if not clinical_notes:
            clinical_notes = analysis_summary_raw.get("clinical_notes", [])

        # Tạo analysis_summary mới với clinical_notes đã cập nhật
        analysis_summary = AnalysisSummary(
            total_lungs_detected=analysis_summary_raw.get("total_lungs_detected", 0),
            bilateral_analysis=analysis_summary_raw.get("bilateral_analysis", False),
            findings=analysis_summary_raw.get("findings", {}),
            clinical_notes=clinical_notes,
            recommendation_level=analysis_summary_raw.get("recommendation_level", "normal"),
        )

        return DualLungPredictionResponse(
            session_id=results.get("session_id", "unknown"),
            image_name=image_name,
            timestamp=datetime.now(),
            left_lung=format_lung_analysis_result(left_lung_result),
            right_lung=format_lung_analysis_result(right_lung_result),
            combined_visualization=format_combined_visualization(
                results.get("combined_visualization", {})
            ),
            analysis_summary=analysis_summary,
            segmentation_info=format_segmentation_info(
                results.get("segmentation_info", [])
            ),
            processing_info=ProcessingInfo(
                **results.get(
                    "processing_info",
                    {
                        "left_lung_detected": False,
                        "right_lung_detected": False,
                        "total_detections": 0,
                        "advanced_classification": False,
                    },
                )
            ),
        )

    except Exception as e:
        logger.error(f"Error creating dual lung prediction response: {e}")
        raise e


def create_fast_dual_lung_response(
    image_name: str,
    session_id: str,
    left_lung: Dict,
    right_lung: Dict,
    processing_info: Dict,
) -> FastDualLungResponse:
    """
    Create fast dual lung prediction response (without GradCAM)

    Args:
        image_name: Original filename
        session_id: Session identifier
        left_lung: Left lung results
        right_lung: Right lung results
        processing_info: Processing information

    Returns:
        FastDualLungResponse object
    """
    try:
        return FastDualLungResponse(
            session_id=session_id,
            image_name=image_name,
            timestamp=datetime.now(),
            left_lung=left_lung,
            right_lung=right_lung,
            processing_info=ProcessingInfo(**processing_info),
        )

    except Exception as e:
        logger.error(f"Error creating fast dual lung response: {e}")
        raise e


def create_health_response(
    models_loaded: bool, model_info: Dict = None
) -> HealthResponse:
    """
    Create health check response

    Args:
        models_loaded: Whether models are loaded successfully
        model_info: Additional model information

    Returns:
        HealthResponse object
    """
    try:
        return HealthResponse(
            status="healthy" if models_loaded else "unhealthy",
            models_loaded=models_loaded,
            timestamp=datetime.now(),
            app_name=settings.app_name,
            version=settings.app_version,
            model_info=model_info or {},
        )

    except Exception as e:
        logger.error(f"Error creating health response: {e}")
        raise e

def create_error_response(
    error_message: str, detail: str = None, session_id: str = None
) -> ErrorResponse:
    """
    Create error response

    Args:
        error_message: Main error message
        detail: Detailed error information (optional)
        session_id: Session ID if available (optional)

    Returns:
        ErrorResponse object
    """
    try:
        return ErrorResponse(
            error=error_message,
            detail=detail,
            timestamp=datetime.now(),
            session_id=session_id,
        )

    except Exception as e:
        logger.error(f"Error creating error response: {e}")
        raise e


def create_comparison_response(
    image_name: str,
    session_id: str,
    left_lung: Dict,
    right_lung: Dict,
    comparison_analysis: Dict,
    recommendations: List[str],
) -> ComparisonResponse:
    """
    Create lung comparison response

    Args:
        image_name: Original filename
        session_id: Session identifier
        left_lung: Left lung analysis
        right_lung: Right lung analysis
        comparison_analysis: Comparison analysis results
        recommendations: Clinical recommendations

    Returns:
        ComparisonResponse object
    """
    try:
        return ComparisonResponse(
            session_id=session_id,
            image_name=image_name,
            left_lung_summary=summarize_lung_predictions(left_lung),
            right_lung_summary=summarize_lung_predictions(right_lung),
            comparison=comparison_analysis,
            recommendations=recommendations,
        )

    except Exception as e:
        logger.error(f"Error creating comparison response: {e}")
        raise e


def validate_file_upload(file_content_type: str, file_size: int) -> tuple:
    """
    Validate uploaded file

    Args:
        file_content_type: MIME type of uploaded file
        file_size: Size of uploaded file in bytes

    Returns:
        (is_valid, error_message)
    """
    try:
        # Check file type
        if file_content_type not in settings.allowed_file_types:
            return (
                False,
                f"File type {file_content_type} not allowed. Allowed types: {settings.allowed_file_types}",
            )

        # Check file size
        if file_size > settings.max_file_size:
            max_size_mb = settings.max_file_size / (1024 * 1024)
            current_size_mb = file_size / (1024 * 1024)
            return (
                False,
                f"File size {current_size_mb:.1f}MB exceeds maximum allowed size {max_size_mb}MB",
            )

        return True, None

    except Exception as e:
        logger.error(f"Error validating file upload: {e}")
        return False, "File validation error"


def log_prediction_summary(
    image_name: str,
    session_id: str,
    left_predictions: List[Dict],
    right_predictions: List[Dict],
    processing_time: float = None,
    has_combined_viz: bool = False,
) -> None:
    """
    Log prediction summary for monitoring

    Args:
        image_name: Image filename
        session_id: Session identifier
        left_predictions: Left lung predictions
        right_predictions: Right lung predictions
        processing_time: Total processing time in seconds
        has_combined_viz: Whether combined visualization was created
    """
    try:
        # Get top predictions
        top_left = (
            left_predictions[0]
            if left_predictions
            else {"class": "None", "confidence": 0.0}
        )
        top_right = (
            right_predictions[0]
            if right_predictions
            else {"class": "None", "confidence": 0.0}
        )

        log_message = (
            f"Dual Lung Prediction Summary - "
            f"Session: {session_id}, "
            f"Image: {image_name}, "
            f"Left: {top_left['class']} ({top_left['confidence']:.3f}), "
            f"Right: {top_right['class']} ({top_right['confidence']:.3f})"
        )

        if processing_time:
            log_message += f", Time: {processing_time:.2f}s"

        if has_combined_viz:
            log_message += ", Combined viz: ✓"

        logger.info(log_message)

    except Exception as e:
        logger.error(f"Error logging prediction summary: {e}")


def calculate_confidence_stats(predictions: List[Dict]) -> Dict[str, Any]:
    """
    Calculate confidence statistics

    Args:
        predictions: List of predictions

    Returns:
        Dictionary with confidence statistics
    """
    try:
        if not predictions:
            return {
                "min_confidence": 0.0,
                "max_confidence": 0.0,
                "avg_confidence": 0.0,
                "total_classes": 0,
                "high_confidence_count": 0,
                "medium_confidence_count": 0,
                "low_confidence_count": 0,
            }

        confidences = [pred["confidence"] for pred in predictions]

        # Count confidence levels
        high_conf_count = sum(
            1 for c in confidences if c >= settings.high_confidence_threshold
        )
        medium_conf_count = sum(
            1
            for c in confidences
            if settings.medium_confidence_threshold
            <= c
            < settings.high_confidence_threshold
        )
        low_conf_count = sum(
            1 for c in confidences if c < settings.medium_confidence_threshold
        )

        return {
            "min_confidence": round(min(confidences), 4),
            "max_confidence": round(max(confidences), 4),
            "avg_confidence": round(sum(confidences) / len(confidences), 4),
            "total_classes": len(predictions),
            "high_confidence_count": high_conf_count,
            "medium_confidence_count": medium_conf_count,
            "low_confidence_count": low_conf_count,
        }

    except Exception as e:
        logger.error(f"Error calculating confidence stats: {e}")
        return {}


def summarize_lung_predictions(lung_data: Dict) -> Dict[str, Any]:
    """
    Summarize lung predictions for comparison analysis

    Args:
        lung_data: Lung analysis data

    Returns:
        Summary dictionary
    """
    try:
        if "error" in lung_data:
            return {
                "status": "error",
                "message": lung_data["error"],
                "lung_side": lung_data.get("lung_side", "unknown"),
            }

        if "predictions" not in lung_data or not lung_data["predictions"]:
            return {
                "status": "no_predictions",
                "message": "No predictions available",
                "lung_side": lung_data.get("lung_side", "unknown"),
            }

        predictions = lung_data["predictions"]
        top_prediction = predictions[0]

        # Calculate confidence distribution
        confidence_stats = calculate_confidence_stats(predictions)

        # Determine severity level
        severity_level = "normal"
        if top_prediction["class"] != "No Finding":
            if top_prediction["confidence"] > settings.high_confidence_threshold:
                severity_level = "high"
            elif top_prediction["confidence"] > settings.medium_confidence_threshold:
                severity_level = "moderate"
            else:
                severity_level = "low"

        return {
            "status": "success",
            "lung_side": lung_data.get("lung_side", "unknown"),
            "top_finding": top_prediction["class"],
            "confidence": top_prediction["confidence"],
            "severity_level": severity_level,
            "total_findings": len(predictions),
            "high_confidence_findings": [
                pred["class"]
                for pred in predictions
                if pred["confidence"] > settings.high_confidence_threshold
            ],
            "confidence_stats": confidence_stats,
            "has_visualization": lung_data.get("gradcam_image_path") is not None,
        }

    except Exception as e:
        logger.error(f"Error summarizing lung predictions: {e}")
        return {
            "status": "error",
            "message": f"Summary error: {str(e)}",
            "lung_side": "unknown",
        }


def generate_clinical_recommendations(
    left_summary: Dict, right_summary: Dict, bilateral_analysis: bool = False
) -> List[str]:
    """
    Generate clinical recommendations based on lung analysis

    Args:
        left_summary: Left lung summary
        right_summary: Right lung summary
        bilateral_analysis: Whether bilateral analysis was possible

    Returns:
        List of clinical recommendations
    """
    try:
        recommendations = []

        # Check bilateral analysis capability
        if not bilateral_analysis:
            recommendations.append(
                "⚠️ Bilateral analysis not possible - only one lung clearly detected"
            )

        # Analyze severity levels
        left_severity = left_summary.get("severity_level", "unknown")
        right_severity = right_summary.get("severity_level", "unknown")

        # High severity findings
        if left_severity == "high" or right_severity == "high":
            recommendations.append(
                "🚨 High severity findings detected - immediate clinical attention recommended"
            )

        # Moderate severity findings
        elif left_severity == "moderate" or right_severity == "moderate":
            recommendations.append(
                "⚠️ Moderate severity findings detected - clinical follow-up advised"
            )

        # Asymmetric findings
        if bilateral_analysis and left_summary.get("top_finding") != right_summary.get(
            "top_finding"
        ):
            if (
                left_summary.get("top_finding") != "No Finding"
                or right_summary.get("top_finding") != "No Finding"
            ):
                recommendations.append(
                    "🔍 Asymmetric findings between lungs - further investigation may be needed"
                )

        # Confidence-based recommendations
        left_conf = left_summary.get("confidence", 0)
        right_conf = right_summary.get("confidence", 0)

        if bilateral_analysis and (left_conf < 0.5 or right_conf < 0.5):
            recommendations.append(
                "💡 Some findings have low confidence - consider additional imaging"
            )

        # Normal findings
        if (
            left_summary.get("top_finding") == "No Finding"
            and right_summary.get("top_finding") == "No Finding"
            and bilateral_analysis
        ):
            recommendations.append(
                "✅ No significant abnormalities detected in bilateral analysis"
            )

        # Default recommendation if no specific findings
        if not recommendations:
            recommendations.append(
                "📋 Continue routine monitoring as clinically indicated"
            )

        return recommendations

    except Exception as e:
        logger.error(f"Error generating clinical recommendations: {e}")
        return ["⚠️ Unable to generate recommendations due to analysis error"]


def format_processing_time(start_time: float, end_time: float) -> str:
    """
    Format processing time for logging

    Args:
        start_time: Start timestamp
        end_time: End timestamp

    Returns:
        Formatted time string
    """
    try:
        duration = end_time - start_time
        if duration < 1:
            return f"{duration*1000:.0f}ms"
        elif duration < 60:
            return f"{duration:.2f}s"
        else:
            minutes = int(duration // 60)
            seconds = duration % 60
            return f"{minutes}m {seconds:.1f}s"
    except:
        return "unknown"


def validate_prediction_results(results: Dict) -> tuple:
    """
    Validate prediction results structure

    Args:
        results: Raw prediction results

    Returns:
        (is_valid, error_message)
    """
    try:
        required_keys = ["session_id", "left_lung", "right_lung"]

        for key in required_keys:
            if key not in results:
                return False, f"Missing required key: {key}"

        # Validate session_id
        if not results.get("session_id"):
            return False, "Invalid session_id"

        # Check if at least one lung has results
        left_has_predictions = (
            "predictions" in results.get("left_lung", {})
            and results["left_lung"]["predictions"]
        )
        right_has_predictions = (
            "predictions" in results.get("right_lung", {})
            and results["right_lung"]["predictions"]
        )

        if not left_has_predictions and not right_has_predictions:
            return False, "No valid predictions found for either lung"

        return True, None

    except Exception as e:
        return False, f"Validation error: {str(e)}"
