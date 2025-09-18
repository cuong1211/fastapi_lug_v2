import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
from ultralytics import YOLO
import logging
from pathlib import Path
from config import settings
import uuid
from datetime import datetime

logger = logging.getLogger(__name__)

class TwoPhaseResNetPredictor:
    """Two-phase predictor: YOLO Segmentation + Dual ResNet Classification with Advanced Lung Classification"""
    
    def __init__(self, segmentation_model_path: str, left_lung_model_path: str, right_lung_model_path: str):
        """
        Initialize predictor with segmentation and dual classification models
        
        Args:
            segmentation_model_path: Path to YOLO segmentation model
            left_lung_model_path: Path to ResNet50 model for left lung
            right_lung_model_path: Path to ResNet50 model for right lung
        """
        try:
            logger.info("Loading models...")
            
            # Load YOLO segmentation model
            self.seg_model = YOLO(segmentation_model_path)
            
            # Load ResNet50 classification models
            self.left_lung_model = self._load_resnet_model(left_lung_model_path, "left lung")
            self.right_lung_model = self._load_resnet_model(right_lung_model_path, "right lung")
            
            # Disease classes for your lung disease model
            self.class_names = [
                "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
                "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion", "Lung Opacity",
                "No Finding", "Pleural Effusion", "Pleural Other", "Pneumonia",
                "Pneumothorax", "Support Devices"
            ]
            
            # Create output directories
            self.output_dir = Path("outputs")
            self.output_dir.mkdir(exist_ok=True)
            (self.output_dir / "crops").mkdir(exist_ok=True)
            (self.output_dir / "visualizations").mkdir(exist_ok=True)
            
            logger.info("All models loaded successfully!")
            
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            raise e
    
    def _load_resnet_model(self, model_path: str, model_name: str):
        """Load ResNet50 model with custom loss functions"""
        
        def weighted_binary_crossentropy(pos_weight=2.0):
            def loss(y_true, y_pred):
                y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
                loss_pos = -pos_weight * y_true * tf.math.log(y_pred)
                loss_neg = -(1.0 - y_true) * tf.math.log(1.0 - y_pred)
                return tf.reduce_mean(loss_pos + loss_neg)
            return loss
        
        def focal_loss(y_true, y_pred, alpha=0.25, gamma=2.0):
            y_pred = tf.clip_by_value(y_pred, 1e-8, 1 - 1e-8)
            cross_entropy = -y_true * tf.math.log(y_pred) - (1 - y_true) * tf.math.log(1 - y_pred)
            alpha_weight = y_true * alpha + (1 - y_true) * (1 - alpha)
            focal_weight = y_true * tf.pow(1 - y_pred, gamma) + (1 - y_true) * tf.pow(y_pred, gamma)
            focal_loss = alpha_weight * focal_weight * cross_entropy
            return tf.reduce_mean(focal_loss)
        
        custom_objects = {
            'weighted_binary_crossentropy': weighted_binary_crossentropy(),
            'focal_loss': focal_loss,
            'loss': weighted_binary_crossentropy(),
        }
        
        try:
            model = tf.keras.models.load_model(model_path, custom_objects=custom_objects, compile=False)
            logger.info(f"{model_name} model loaded: {model_path}")
            
            # Recompile with standard loss
            model.compile(
                optimizer='adam',
                loss='binary_crossentropy',
                metrics=['binary_accuracy', 'precision', 'recall', 'auc']
            )
            
            return model
            
        except Exception as e:
            logger.error(f"Error loading {model_name} model: {e}")
            try:
                # Try without custom objects
                model = tf.keras.models.load_model(model_path, compile=False)
                model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['binary_accuracy'])
                logger.info(f"{model_name} model loaded (without custom objects)")
                return model
            except Exception as e2:
                logger.error(f"Failed to load {model_name} model: {e2}")
                raise e2

    def classify_lung_sides_advanced(self, boxes, image_width, image_height):
        """
        Phân loại phổi trái/phải nâng cao với nhiều tiêu chí
        
        Args:
            boxes: Bounding boxes tensor
            image_width: Chiều rộng ảnh
            image_height: Chiều cao ảnh
            
        Returns:
            list: [(box_index, side, confidence_score)]
        """
        if len(boxes) == 0:
            return []
        
        lung_features = []
        image_center_x = image_width / 2
        
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box.cpu().numpy()
            
            # Tính các đặc trưng
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            width = x2 - x1
            height = y2 - y1
            area = width * height
            aspect_ratio = height / width if width > 0 else 0
            
            # Khoảng cách từ trung tâm ảnh
            distance_from_center = abs(center_x - image_center_x)
            
            lung_features.append({
                'index': i,
                'center_x': center_x,
                'center_y': center_y,
                'width': width,
                'height': height,
                'area': area,
                'aspect_ratio': aspect_ratio,
                'distance_from_center': distance_from_center,
                'bbox': box
            })
        
        # Sắp xếp theo center_x để dễ phân loại
        lung_features.sort(key=lambda x: x['center_x'])
        
        classified_lungs = []
        
        if len(lung_features) == 1:
            # Chỉ có 1 phổi - phân loại dựa trên vị trí
            lung = lung_features[0]
            if lung['center_x'] < image_center_x:
                side = 'right'  # Phổi phải (bên trái ảnh)
            else:
                side = 'left'   # Phổi trái (bên phải ảnh)
            
            confidence = abs(lung['center_x'] - image_center_x) / image_center_x
            classified_lungs.append((lung['index'], side, confidence))
            
        elif len(lung_features) == 2:
            # Có 2 phổi - phân loại dựa trên vị trí tương đối
            left_lung_feature = lung_features[0]   # Bên trái ảnh
            right_lung_feature = lung_features[1]  # Bên phải ảnh
            
            # Bên trái ảnh = phổi phải của bệnh nhân
            classified_lungs.append((left_lung_feature['index'], 'right', 0.9))
            # Bên phải ảnh = phổi trái của bệnh nhân
            classified_lungs.append((right_lung_feature['index'], 'left', 0.9))
            
        else:
            # Nhiều hơn 2 phổi - chọn 2 phổi lớn nhất
            lung_features.sort(key=lambda x: x['area'], reverse=True)
            top_2_lungs = lung_features[:2]
            
            # Sắp xếp lại theo center_x
            top_2_lungs.sort(key=lambda x: x['center_x'])
            
            # Phân loại 2 phổi lớn nhất
            classified_lungs.append((top_2_lungs[0]['index'], 'right', 0.8))
            classified_lungs.append((top_2_lungs[1]['index'], 'left', 0.8))
        
        return classified_lungs

    def extract_lung_crop(self, image: np.ndarray, box: np.ndarray, margin: int = 20) -> np.ndarray:
        """
        Extract crop của một phổi cụ thể với margin
        
        Args:
            image: Original image
            box: Bounding box [x1, y1, x2, y2]
            margin: Margin xung quanh bounding box
            
        Returns:
            numpy.ndarray: Lung crop từ bounding box
        """
        h, w = image.shape[:2]
        x1, y1, x2, y2 = box.astype(int)
        
        x1_crop = max(0, x1 - margin)
        y1_crop = max(0, y1 - margin)
        x2_crop = min(w, x2 + margin)
        y2_crop = min(h, y2 + margin)
        
        cropped_lung = image[y1_crop:y2_crop, x1_crop:x2_crop]
        return cropped_lung

    def segment_lungs(self, image: np.ndarray, conf_threshold: float = None) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        """
        Phase 1: Advanced lung segmentation with improved left/right classification
        
        Args:
            image: Input chest X-ray image
            conf_threshold: Confidence threshold for detection
            
        Returns:
            (left_lung_crop, right_lung_crop, detection_info)
        """
        if conf_threshold is None:
            conf_threshold = settings.segmentation_conf_threshold
            
        logger.info(f"Phase 1: Advanced Lung Segmentation (threshold={conf_threshold})")
        results = self.seg_model(image, conf=conf_threshold)
        
        left_lung_crop = None
        right_lung_crop = None
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                h, w = image.shape[:2]
                
                # Sử dụng advanced classification
                classified_lungs = self.classify_lung_sides_advanced(boxes.xyxy, w, h)
                
                for box_idx, side, classification_conf in classified_lungs:
                    box = boxes.xyxy[box_idx].cpu().numpy()
                    detection_conf = boxes.conf[box_idx].cpu().numpy()
                    cls = int(boxes.cls[box_idx].cpu().numpy())
                    
                    x1, y1, x2, y2 = box
                    
                    # Extract lung crop với margin
                    crop = self.extract_lung_crop(image, box, margin=20)
                    
                    detection_info = {
                        'id': box_idx,
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': float(detection_conf),
                        'classification_confidence': float(classification_conf),
                        'class': cls,
                        'lung_side': side,
                        'center_x': (x1 + x2) / 2,
                        'area': (x2 - x1) * (y2 - y1)
                    }
                    
                    if side == 'left':
                        left_lung_crop = crop
                    else:
                        right_lung_crop = crop
                    
                    detections.append(detection_info)
        
        logger.info(f"Advanced segmentation completed: Left lung {'✓' if left_lung_crop is not None else '✗'}, Right lung {'✓' if right_lung_crop is not None else '✗'}")
        return left_lung_crop, right_lung_crop, detections
    
    def classify_lung(self, lung_crop: np.ndarray, model: tf.keras.Model, lung_side: str) -> Dict:
        """
        Classify single lung crop using ResNet50 model
        
        Args:
            lung_crop: Cropped lung image
            model: ResNet50 model
            lung_side: 'left' or 'right'
            
        Returns:
            Classification results
        """
        if lung_crop is None or lung_crop.size == 0:
            return {
                'lung_side': lung_side,
                'predictions': [],
                'error': 'No lung crop available'
            }
        
        try:
            # Preprocess image for ResNet50
            # Resize to 224x224 (ResNet50 input size)
            processed_crop = cv2.resize(lung_crop, (224, 224))
            
            # Convert to RGB if needed
            if len(processed_crop.shape) == 3 and processed_crop.shape[2] == 3:
                # Already RGB, just normalize
                processed_crop = processed_crop.astype(np.float32) / 255.0
            else:
                # Convert grayscale to RGB
                processed_crop = cv2.cvtColor(processed_crop, cv2.COLOR_GRAY2RGB)
                processed_crop = processed_crop.astype(np.float32) / 255.0
            
            # Add batch dimension
            input_tensor = np.expand_dims(processed_crop, axis=0)
            
            # Predict
            predictions = model.predict(input_tensor, verbose=0)[0]
            
            # Format results
            results = []
            top_indices = np.argsort(predictions)[-5:][::-1]  # Top 5 predictions
            
            for idx in top_indices:
                if predictions[idx] > 0.01:  # Only include if probability > 1%
                    results.append({
                        'class': self.class_names[idx],
                        'confidence': float(predictions[idx])
                    })
            
            return {
                'lung_side': lung_side,
                'predictions': results,
                'all_predictions': predictions.tolist()
            }
            
        except Exception as e:
            logger.error(f"Error classifying {lung_side} lung: {e}")
            return {
                'lung_side': lung_side,
                'predictions': [],
                'error': str(e)
            }
    
    def find_last_conv_layer(self, model):
        """Find the last convolutional layer for GradCAM"""
        last_conv_layer = None
        
        # Search for convolutional layers
        conv_patterns = ['conv', 'Conv', 'convolution', 'Convolution']
        for layer in reversed(model.layers):
            if any(pattern in layer.name for pattern in conv_patterns):
                last_conv_layer = layer
                break
        
        # For ResNet, try specific patterns
        if last_conv_layer is None:
            resnet_patterns = ['conv5_block', 'conv4_block', 'conv3_block']
            for pattern in resnet_patterns:
                for layer in reversed(model.layers):
                    if pattern in layer.name:
                        last_conv_layer = layer
                        break
                if last_conv_layer:
                    break
        
        return last_conv_layer
    
    def generate_gradcam(self, lung_crop: np.ndarray, model: tf.keras.Model, target_class: int = None) -> np.ndarray:
        """
        Generate GradCAM heatmap for lung crop
        
        Args:
            lung_crop: Lung crop image
            model: ResNet50 model
            target_class: Target class index (if None, use top prediction)
            
        Returns:
            GradCAM heatmap
        """
        try:
            # Preprocess image
            processed_crop = cv2.resize(lung_crop, (224, 224))
            if len(processed_crop.shape) == 2:
                processed_crop = cv2.cvtColor(processed_crop, cv2.COLOR_GRAY2RGB)
            
            processed_crop = processed_crop.astype(np.float32) / 255.0
            input_tensor = np.expand_dims(processed_crop, axis=0)
            
            # Find last conv layer
            last_conv_layer = self.find_last_conv_layer(model)
            if last_conv_layer is None:
                logger.warning("No convolutional layer found for GradCAM")
                return np.zeros((224, 224))
            
            # Get predictions to determine target class
            predictions = model.predict(input_tensor, verbose=0)
            
            # Handle different output formats
            if isinstance(predictions, list):
                predictions = predictions[0]
            if len(predictions.shape) > 1:
                predictions = predictions[0]
            
            if target_class is None:
                target_class = np.argmax(predictions)
            
            # Create gradient model
            grad_model = tf.keras.Model(
                inputs=model.input,
                outputs=[last_conv_layer.output, model.output]
            )
            
            # Compute gradients
            with tf.GradientTape() as tape:
                conv_outputs, model_predictions = grad_model(input_tensor)
                
                # Handle different output formats
                if isinstance(model_predictions, list):
                    model_predictions = model_predictions[0]
                if len(model_predictions.shape) > 1:
                    model_predictions = model_predictions[0]
                
                class_output = model_predictions[target_class]
            
            grads = tape.gradient(class_output, conv_outputs)
            
            if grads is None:
                logger.warning("Could not compute gradients for GradCAM")
                return np.zeros((224, 224))
            
            # Pool gradients and generate heatmap
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            conv_outputs = conv_outputs[0]
            heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
            heatmap = tf.squeeze(heatmap)
            
            # Normalize heatmap
            heatmap = tf.maximum(heatmap, 0)
            if tf.math.reduce_max(heatmap) > 0:
                heatmap = heatmap / tf.math.reduce_max(heatmap)
            
            return heatmap.numpy()
            
        except Exception as e:
            logger.error(f"Error generating GradCAM: {e}")
            return np.zeros((224, 224))

    def save_visualization(self, original_crop: np.ndarray, gradcam_heatmap: np.ndarray, 
                          predictions: List[Dict], lung_side: str, session_id: str) -> Tuple[str, str]:
        """
        Save original and GradCAM visualization images
        
        Args:
            original_crop: Original lung crop
            gradcam_heatmap: GradCAM heatmap
            predictions: Prediction results
            lung_side: 'left' or 'right'
            session_id: Unique session identifier
            
        Returns:
            (original_path, gradcam_path)
        """
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Resize original crop to 224x224 for consistency
            original_resized = cv2.resize(original_crop, (224, 224))
            
            # Save original crop
            original_filename = f"{session_id}_{lung_side}_lung_original_{timestamp}.png"
            original_path = self.output_dir / "crops" / original_filename
            cv2.imwrite(str(original_path), original_resized)
            
            # Create GradCAM visualization
            plt.figure(figsize=(15, 5))
            
            # Original image
            plt.subplot(1, 3, 1)
            if len(original_resized.shape) == 3:
                plt.imshow(cv2.cvtColor(original_resized, cv2.COLOR_BGR2RGB))
            else:
                plt.imshow(original_resized, cmap='gray')
            plt.title(f'{lung_side.title()} Lung - Original')
            plt.axis('off')
            
            # Heatmap
            plt.subplot(1, 3, 2)
            plt.imshow(gradcam_heatmap, cmap='jet')
            plt.title('GradCAM Heatmap')
            plt.axis('off')
            plt.colorbar()
            
            # Overlay
            plt.subplot(1, 3, 3)
            if len(original_resized.shape) == 3:
                base_img = cv2.cvtColor(original_resized, cv2.COLOR_BGR2RGB)
            else:
                base_img = cv2.cvtColor(original_resized, cv2.COLOR_GRAY2RGB)
            
            # Resize heatmap and create overlay
            heatmap_resized = cv2.resize(gradcam_heatmap, (224, 224))
            heatmap_colored = plt.cm.jet(heatmap_resized)[:, :, :3] * 255
            overlay = base_img * 0.6 + heatmap_colored * 0.4
            overlay = overlay.astype('uint8')
            
            plt.imshow(overlay)
            
            # Add prediction text
            if predictions:
                top_pred = predictions[0]
                plt.title(f'{lung_side.title()} Lung - Overlay\nTop: {top_pred["class"]}\nConf: {top_pred["confidence"]:.3f}')
            else:
                plt.title(f'{lung_side.title()} Lung - Overlay')
            plt.axis('off')
            
            plt.tight_layout()
            
            # Save visualization
            gradcam_filename = f"{session_id}_{lung_side}_lung_gradcam_{timestamp}.png"
            gradcam_path = self.output_dir / "visualizations" / gradcam_filename
            plt.savefig(str(gradcam_path), dpi=150, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Saved visualizations for {lung_side} lung")
            return str(original_path), str(gradcam_path)
            
        except Exception as e:
            logger.error(f"Error saving visualization for {lung_side} lung: {e}")
            return None, None

    def create_combined_gradcam_visualization(self, left_lung_crop: np.ndarray, right_lung_crop: np.ndarray,
                                            left_gradcam: np.ndarray, right_gradcam: np.ndarray,
                                            left_predictions: List[Dict], right_predictions: List[Dict],
                                            session_id: str) -> str:
        """
        Tạo ảnh ghép GradCAM từ cả 2 phổi
        
        Args:
            left_lung_crop: Ảnh crop phổi trái
            right_lung_crop: Ảnh crop phổi phải
            left_gradcam: GradCAM heatmap phổi trái
            right_gradcam: GradCAM heatmap phổi phải
            left_predictions: Predictions phổi trái
            right_predictions: Predictions phổi phải
            session_id: Session identifier
            
        Returns:
            str: Đường dẫn đến ảnh ghép
        """
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Resize cả 2 lung crops về cùng kích thước
            target_size = (224, 224)
            
            if left_lung_crop is not None:
                left_resized = cv2.resize(left_lung_crop, target_size)
                left_gradcam_resized = cv2.resize(left_gradcam, target_size)
            else:
                left_resized = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
                left_gradcam_resized = np.zeros(target_size)
            
            if right_lung_crop is not None:
                right_resized = cv2.resize(right_lung_crop, target_size)
                right_gradcam_resized = cv2.resize(right_gradcam, target_size)
            else:
                right_resized = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
                right_gradcam_resized = np.zeros(target_size)
            
            # Tạo visualization với layout 2x3
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle(f'Dual Lung GradCAM Analysis - Session {session_id}', fontsize=16, fontweight='bold')
            
            # === Hàng 1: Phổi trái ===
            
            # Original left lung
            axes[0, 0].imshow(cv2.cvtColor(left_resized, cv2.COLOR_BGR2RGB) if left_lung_crop is not None else left_resized)
            axes[0, 0].set_title('Left Lung - Original', fontsize=12, fontweight='bold')
            axes[0, 0].axis('off')
            
            # Left lung GradCAM heatmap
            im1 = axes[0, 1].imshow(left_gradcam_resized, cmap='jet')
            axes[0, 1].set_title('Left Lung - GradCAM Heatmap', fontsize=12, fontweight='bold')
            axes[0, 1].axis('off')
            plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)
            
            # Left lung overlay
            if left_lung_crop is not None:
                left_base = cv2.cvtColor(left_resized, cv2.COLOR_BGR2RGB)
                left_heatmap_colored = plt.cm.jet(left_gradcam_resized)[:, :, :3] * 255
                left_overlay = left_base * 0.6 + left_heatmap_colored * 0.4
                left_overlay = left_overlay.astype('uint8')
            else:
                left_overlay = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
            
            axes[0, 2].imshow(left_overlay)
            
            # Add prediction text for left lung
            if left_predictions:
                top_pred = left_predictions[0]
                axes[0, 2].set_title(f'Left Lung - Overlay\nTop: {top_pred["class"]}\nConf: {top_pred["confidence"]:.3f}', 
                                    fontsize=12, fontweight='bold')
            else:
                axes[0, 2].set_title('Left Lung - Overlay\nNo predictions', fontsize=12, fontweight='bold')
            axes[0, 2].axis('off')
            
            # === Hàng 2: Phổi phải ===
            
            # Original right lung
            axes[1, 0].imshow(cv2.cvtColor(right_resized, cv2.COLOR_BGR2RGB) if right_lung_crop is not None else right_resized)
            axes[1, 0].set_title('Right Lung - Original', fontsize=12, fontweight='bold')
            axes[1, 0].axis('off')
            
            # Right lung GradCAM heatmap
            im2 = axes[1, 1].imshow(right_gradcam_resized, cmap='jet')
            axes[1, 1].set_title('Right Lung - GradCAM Heatmap', fontsize=12, fontweight='bold')
            axes[1, 1].axis('off')
            plt.colorbar(im2, ax=axes[1, 1], fraction=0.046, pad=0.04)
            
            # Right lung overlay
            if right_lung_crop is not None:
                right_base = cv2.cvtColor(right_resized, cv2.COLOR_BGR2RGB)
                right_heatmap_colored = plt.cm.jet(right_gradcam_resized)[:, :, :3] * 255
                right_overlay = right_base * 0.6 + right_heatmap_colored * 0.4
                right_overlay = right_overlay.astype('uint8')
            else:
                right_overlay = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
            
            axes[1, 2].imshow(right_overlay)
            
            # Add prediction text for right lung
            if right_predictions:
                top_pred = right_predictions[0]
                axes[1, 2].set_title(f'Right Lung - Overlay\nTop: {top_pred["class"]}\nConf: {top_pred["confidence"]:.3f}', 
                                    fontsize=12, fontweight='bold')
            else:
                axes[1, 2].set_title('Right Lung - Overlay\nNo predictions', fontsize=12, fontweight='bold')
            axes[1, 2].axis('off')
            
            plt.tight_layout()
            
            # Save combined visualization
            combined_filename = f"{session_id}_dual_lung_gradcam_{timestamp}.png"
            combined_path = self.output_dir / "visualizations" / combined_filename
            plt.savefig(str(combined_path), dpi=150, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Created combined GradCAM visualization: {combined_filename}")
            return str(combined_path)
            
        except Exception as e:
            logger.error(f"Error creating combined GradCAM visualization: {e}")
            return None

    def create_side_by_side_comparison(self, left_lung_crop: np.ndarray, right_lung_crop: np.ndarray,
                                     left_gradcam: np.ndarray, right_gradcam: np.ndarray,
                                     left_predictions: List[Dict], right_predictions: List[Dict],
                                     session_id: str) -> str:
        """
        Tạo ảnh so sánh trực tiếp giữa 2 phổi (side-by-side)
        
        Args:
            left_lung_crop: Ảnh crop phổi trái
            right_lung_crop: Ảnh crop phổi phải
            left_gradcam: GradCAM heatmap phổi trái
            right_gradcam: GradCAM heatmap phổi phải
            left_predictions: Predictions phổi trái
            right_predictions: Predictions phổi phải
            session_id: Session identifier
            
        Returns:
            str: Đường dẫn đến ảnh so sánh
        """
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            target_size = (224, 224)
            
            # Prepare images
            if left_lung_crop is not None:
                left_resized = cv2.resize(left_lung_crop, target_size)
                left_gradcam_resized = cv2.resize(left_gradcam, target_size)
                
                left_base = cv2.cvtColor(left_resized, cv2.COLOR_BGR2RGB)
                left_heatmap_colored = plt.cm.jet(left_gradcam_resized)[:, :, :3] * 255
                left_overlay = (left_base * 0.6 + left_heatmap_colored * 0.4).astype('uint8')
            else:
                left_overlay = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
            
            if right_lung_crop is not None:
                right_resized = cv2.resize(right_lung_crop, target_size)
                right_gradcam_resized = cv2.resize(right_gradcam, target_size)
                
                right_base = cv2.cvtColor(right_resized, cv2.COLOR_BGR2RGB)
                right_heatmap_colored = plt.cm.jet(right_gradcam_resized)[:, :, :3] * 255
                right_overlay = (right_base * 0.6 + right_heatmap_colored * 0.4).astype('uint8')
            else:
                right_overlay = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
            
            # Create side-by-side comparison
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            fig.suptitle(f'Left vs Right Lung Comparison - Session {session_id}', fontsize=16, fontweight='bold')
            
            # Left lung
            axes[0].imshow(left_overlay)
            if left_predictions:
                top_pred = left_predictions[0]
                axes[0].set_title(f'LEFT LUNG\nTop: {top_pred["class"]}\nConfidence: {top_pred["confidence"]:.3f}', 
                                fontsize=12, fontweight='bold', color='blue')
            else:
                axes[0].set_title('LEFT LUNG\nNo detection', fontsize=12, fontweight='bold', color='blue')
            axes[0].axis('off')
            
            # Right lung
            axes[1].imshow(right_overlay)
            if right_predictions:
                top_pred = right_predictions[0]
                axes[1].set_title(f'RIGHT LUNG\nTop: {top_pred["class"]}\nConfidence: {top_pred["confidence"]:.3f}', 
                                fontsize=12, fontweight='bold', color='red')
            else:
                axes[1].set_title('RIGHT LUNG\nNo detection', fontsize=12, fontweight='bold', color='red')
            axes[1].axis('off')
            
            plt.tight_layout()
            
            # Save comparison
            comparison_filename = f"{session_id}_lung_comparison_{timestamp}.png"
            comparison_path = self.output_dir / "visualizations" / comparison_filename
            plt.savefig(str(comparison_path), dpi=150, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Created side-by-side comparison: {comparison_filename}")
            return str(comparison_path)
            
        except Exception as e:
            logger.error(f"Error creating side-by-side comparison: {e}")
            return None
    
    def _generate_analysis_summary(self, left_predictions: List[Dict], right_predictions: List[Dict], 
                                 detections: List[Dict]) -> Dict:
        """
        Generate comprehensive analysis summary
        
        Args:
            left_predictions: Left lung predictions
            right_predictions: Right lung predictions
            detections: Detection information
            
        Returns:
            Analysis summary dictionary
        """
        summary = {
            'total_lungs_detected': len(detections),
            'bilateral_analysis': len(detections) >= 2,
            'findings': {
                'left_lung': {},
                'right_lung': {},
                'comparison': {}
            },
            'clinical_notes': [],
            'recommendation_level': 'normal'  # normal, attention, urgent
        }
        
        # Analyze left lung
        if left_predictions:
            top_left = left_predictions[0]
            summary['findings']['left_lung'] = {
                'primary_finding': top_left['class'],
                'confidence': top_left['confidence'],
                'status': 'abnormal' if top_left['class'] != 'No Finding' else 'normal',
                'high_confidence': top_left['confidence'] > 0.7
            }
            
            if top_left['class'] != 'No Finding' and top_left['confidence'] > 0.7:
                summary['clinical_notes'].append(f"High confidence {top_left['class']} detected in left lung")
                if summary['recommendation_level'] == 'normal':
                    summary['recommendation_level'] = 'attention'
        
        # Analyze right lung
        if right_predictions:
            top_right = right_predictions[0]
            summary['findings']['right_lung'] = {
                'primary_finding': top_right['class'],
                'confidence': top_right['confidence'],
                'status': 'abnormal' if top_right['class'] != 'No Finding' else 'normal',
                'high_confidence': top_right['confidence'] > 0.7
            }
            
            if top_right['class'] != 'No Finding' and top_right['confidence'] > 0.7:
                summary['clinical_notes'].append(f"High confidence {top_right['class']} detected in right lung")
                if summary['recommendation_level'] == 'normal':
                    summary['recommendation_level'] = 'attention'
        
        # Comparison analysis
        if left_predictions and right_predictions:
            left_finding = left_predictions[0]['class']
            right_finding = right_predictions[0]['class']
            
            summary['findings']['comparison'] = {
                'symmetric_findings': left_finding == right_finding,
                'both_normal': left_finding == 'No Finding' and right_finding == 'No Finding',
                'both_abnormal': left_finding != 'No Finding' and right_finding != 'No Finding',
                'asymmetric_pathology': left_finding != right_finding and (left_finding != 'No Finding' or right_finding != 'No Finding')
            }
            
            if summary['findings']['comparison']['asymmetric_pathology']:
                summary['clinical_notes'].append("Asymmetric findings detected between lungs")
                summary['recommendation_level'] = 'attention'
            
            if summary['findings']['comparison']['both_abnormal']:
                summary['clinical_notes'].append("Bilateral abnormalities detected")
                summary['recommendation_level'] = 'urgent'
        
        # Add general recommendations
        if not summary['clinical_notes']:
            summary['clinical_notes'].append("No significant abnormalities detected")
        
        # Add detection quality notes
        detection_confidences = [d['confidence'] for d in detections]
        if detection_confidences:
            avg_detection_conf = sum(detection_confidences) / len(detection_confidences)
            if avg_detection_conf < 0.5:
                summary['clinical_notes'].append("Low detection confidence - consider image quality")
        
        return summary
    
    def predict(self, image: np.ndarray, seg_threshold: float = None) -> Dict:
        """
        Complete two-phase prediction pipeline with combined visualization
        
        Args:
            image: Input chest X-ray image
            seg_threshold: Segmentation confidence threshold
            
        Returns:
            Complete prediction results with file paths including combined visualization
        """
        session_id = str(uuid.uuid4())[:8]
        
        try:
            # Phase 1: Advanced Segmentation
            left_lung_crop, right_lung_crop, detections = self.segment_lungs(image, seg_threshold)
            
            results = {
                'session_id': session_id,
                'segmentation_info': detections,
                'left_lung': {},
                'right_lung': {},
                'combined_visualization': {},
                'processing_info': {
                    'left_lung_detected': left_lung_crop is not None,
                    'right_lung_detected': right_lung_crop is not None,
                    'total_detections': len(detections),
                    'advanced_classification': True
                }
            }
            
            # Store GradCAM heatmaps for combined visualization
            left_gradcam_heatmap = None
            right_gradcam_heatmap = None
            
            # Phase 2: Left lung processing
            if left_lung_crop is not None:
                logger.info("Processing left lung with ResNet50...")
                left_results = self.classify_lung(left_lung_crop, self.left_lung_model, 'left')
                
                if left_results['predictions']:
                    # Generate GradCAM for left lung
                    top_class_idx = None
                    for i, class_name in enumerate(self.class_names):
                        if class_name == left_results['predictions'][0]['class']:
                            top_class_idx = i
                            break
                    
                    left_gradcam_heatmap = self.generate_gradcam(left_lung_crop, self.left_lung_model, top_class_idx)
                    
                    # Save individual left lung visualizations
                    original_path, gradcam_path = self.save_visualization(
                        left_lung_crop, left_gradcam_heatmap, left_results['predictions'], 'left', session_id
                    )
                    
                    left_results['original_image_path'] = original_path
                    left_results['gradcam_image_path'] = gradcam_path
                
                results['left_lung'] = left_results
            else:
                results['left_lung'] = {'error': 'Left lung not detected'}
                left_gradcam_heatmap = np.zeros((224, 224))  # Empty heatmap for combined visualization
            
            # Phase 2: Right lung processing
            if right_lung_crop is not None:
                logger.info("Processing right lung with ResNet50...")
                right_results = self.classify_lung(right_lung_crop, self.right_lung_model, 'right')
                
                if right_results['predictions']:
                    # Generate GradCAM for right lung
                    top_class_idx = None
                    for i, class_name in enumerate(self.class_names):
                        if class_name == right_results['predictions'][0]['class']:
                            top_class_idx = i
                            break
                    
                    right_gradcam_heatmap = self.generate_gradcam(right_lung_crop, self.right_lung_model, top_class_idx)
                    
                    # Save individual right lung visualizations
                    original_path, gradcam_path = self.save_visualization(
                        right_lung_crop, right_gradcam_heatmap, right_results['predictions'], 'right', session_id
                    )
                    
                    right_results['original_image_path'] = original_path
                    right_results['gradcam_image_path'] = gradcam_path
                
                results['right_lung'] = right_results
            else:
                results['right_lung'] = {'error': 'Right lung not detected'}
                right_gradcam_heatmap = np.zeros((224, 224))  # Empty heatmap for combined visualization
            
            # Phase 3: Create combined visualizations
            logger.info("Creating combined visualizations...")
            
            left_predictions = results['left_lung'].get('predictions', [])
            right_predictions = results['right_lung'].get('predictions', [])
            
            # Create comprehensive dual lung visualization
            combined_path = self.create_combined_gradcam_visualization(
                left_lung_crop, right_lung_crop,
                left_gradcam_heatmap if left_gradcam_heatmap is not None else np.zeros((224, 224)),
                right_gradcam_heatmap if right_gradcam_heatmap is not None else np.zeros((224, 224)),
                left_predictions, right_predictions,
                session_id
            )
            
            # Create side-by-side comparison
            comparison_path = self.create_side_by_side_comparison(
                left_lung_crop, right_lung_crop,
                left_gradcam_heatmap if left_gradcam_heatmap is not None else np.zeros((224, 224)),
                right_gradcam_heatmap if right_gradcam_heatmap is not None else np.zeros((224, 224)),
                left_predictions, right_predictions,
                session_id
            )
            
            # Store combined visualization info
            results['combined_visualization'] = {
                'dual_lung_gradcam_path': combined_path,
                'side_by_side_comparison_path': comparison_path,
                'has_both_lungs': left_lung_crop is not None and right_lung_crop is not None,
                'visualization_type': 'comprehensive_dual_analysis'
            }
            
            # Generate summary analysis
            analysis_summary = self._generate_analysis_summary(left_predictions, right_predictions, detections)
            results['analysis_summary'] = analysis_summary
            
            logger.info("Two-phase prediction with combined visualization completed successfully!")
            return results
            
        except Exception as e:
            logger.error(f"Error in prediction pipeline: {e}")
            return {
                'session_id': session_id,
                'error': str(e),
                'left_lung': {'error': 'Processing failed'},
                'right_lung': {'error': 'Processing failed'},
                'combined_visualization': {'error': 'Visualization creation failed'}
            }
    
    def predict_full_image(self, image: np.ndarray) -> Dict:
        """
        Predict on full image (for comparison/debug)
        
        Args:
            image: Input image array
            
        Returns:
            Dictionary of class predictions
        """
        try:
            # Use left lung model for full image prediction
            processed_image = cv2.resize(image, (224, 224))
            
            # Convert to RGB if needed
            if len(processed_image.shape) == 3 and processed_image.shape[2] == 3:
                processed_image = processed_image.astype(np.float32) / 255.0
            else:
                processed_image = cv2.cvtColor(processed_image, cv2.COLOR_GRAY2RGB)
                processed_image = processed_image.astype(np.float32) / 255.0
            
            # Add batch dimension
            input_tensor = np.expand_dims(processed_image, axis=0)
            
            # Predict using left lung model
            results = self.left_lung_model.predict(input_tensor, verbose=0)
            predictions = {}
            
            if results is not None:
                probs = results[0]
                for class_id, prob in enumerate(probs):
                    class_name = self.class_names[class_id]
                    predictions[class_name] = round(float(prob), 4)
            
            return predictions
            
        except Exception as e:
            logger.error(f"Error in full image prediction: {e}")
            return {}
    
    def visualize_detection_with_sides(self, image: np.ndarray, conf_threshold: float = 0.3):
        """
        Visualize lung detection với phân loại trái/phải (for debugging)
        
        Args:
            image: Input chest X-ray image
            conf_threshold: Confidence threshold
        """
        try:
            # Run segmentation
            left_crop, right_crop, detections = self.segment_lungs(image, conf_threshold)
            h, w = image.shape[:2]
            
            # Create visualization
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            
            # Original image
            axes[0,0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            axes[0,0].set_title('Original X-ray')
            axes[0,0].axis('off')
            
            # Annotated image with side labels
            annotated = image.copy()
            for detection in detections:
                bbox = detection['bbox']
                side = detection['lung_side']
                conf_score = detection['classification_confidence']
                
                x1, y1, x2, y2 = bbox
                
                # Draw bounding box
                color = (0, 255, 0) if side == 'left' else (255, 0, 0)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                
                # Add label
                label = f"{side.upper()} ({conf_score:.2f})"
                cv2.putText(annotated, label, (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            axes[0,1].imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
            axes[0,1].set_title('Lung Classification (Green=Left, Red=Right)')
            axes[0,1].axis('off')
            
            # Individual lung crops
            if left_crop is not None:
                axes[1,0].imshow(cv2.cvtColor(left_crop, cv2.COLOR_BGR2RGB))
                axes[1,0].set_title('Left Lung Crop')
            else:
                axes[1,0].text(0.5, 0.5, 'No Left Lung\nDetected', 
                              ha='center', va='center', transform=axes[1,0].transAxes)
            axes[1,0].axis('off')
            
            if right_crop is not None:
                axes[1,1].imshow(cv2.cvtColor(right_crop, cv2.COLOR_BGR2RGB))
                axes[1,1].set_title('Right Lung Crop')
            else:
                axes[1,1].text(0.5, 0.5, 'No Right Lung\nDetected', 
                              ha='center', va='center', transform=axes[1,1].transAxes)
            axes[1,1].axis('off')
            
            plt.tight_layout()
            plt.show()
            
            # Print classification results
            print(f"\nLung Classification Results:")
            for detection in detections:
                side = detection['lung_side']
                detection_conf = detection['confidence']
                classification_conf = detection['classification_confidence']
                bbox = detection['bbox']
                area = detection['area']
                
                print(f"   {side.upper()} Lung:")
                print(f"      Detection confidence: {detection_conf:.3f}")
                print(f"      Classification confidence: {classification_conf:.3f}")
                print(f"      Bounding box: ({bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]})")
                print(f"      Area: {area:.0f} pixels")
            
        except Exception as e:
            logger.error(f"Error in visualization: {e}")