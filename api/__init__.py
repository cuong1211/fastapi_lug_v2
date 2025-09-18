# api/__init__.py
"""
API package for Dual Lung Disease Detection

This package contains the FastAPI routes, schemas, and related components
for the dual lung disease detection system.
"""

from .routes import router
from .schemas import (
    # Main prediction schemas
    PredictionResult,
    LungAnalysisResult,
    DualLungPredictionResponse,
    FastDualLungResponse,
    
    # Visualization schemas
    CombinedVisualization,
    ImagePathResponse,
    
    # Analysis schemas
    AnalysisSummary,
    ClinicalFindings,
    ComparisonFindings,
    ComparisonResponse,
    
    # System schemas
    HealthResponse,
    ErrorResponse,
    ModelInfoResponse,
    
    # Processing schemas
    SegmentationInfo,
    ProcessingInfo,
    
    # Debug and utility schemas
    DebugResponse,
    ValidationResponse,
    StatusResponse,
    
    # Batch processing schemas
    BatchPredictionRequest,
    
    # Legacy schemas (backward compatibility)
    SegmentInfo,
    PredictionResponse,
    FastPredictionResponse
)

__version__ = "2.0.0"
__all__ = [
    "router",
    # Main schemas
    "PredictionResult",
    "LungAnalysisResult",
    "DualLungPredictionResponse",
    "FastDualLungResponse",
    # Visualization
    "CombinedVisualization",
    "ImagePathResponse",
    # Analysis
    "AnalysisSummary",
    "ClinicalFindings", 
    "ComparisonFindings",
    "ComparisonResponse",
    # System
    "HealthResponse",
    "ErrorResponse",
    "ModelInfoResponse",
    # Processing
    "SegmentationInfo",
    "ProcessingInfo",
    # Debug
    "DebugResponse",
    "ValidationResponse",
    "StatusResponse",
    # Batch
    "BatchPredictionRequest",
    # Legacy
    "SegmentInfo",
    "PredictionResponse",
    "FastPredictionResponse"
]