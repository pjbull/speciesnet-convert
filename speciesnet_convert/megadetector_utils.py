"""Utility functions for MegaDetector integration."""

import logging
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
from PIL import Image

try:
    from megadetector.detection import run_detector
    MEGADETECTOR_AVAILABLE = True
except ImportError:
    MEGADETECTOR_AVAILABLE = False


def load_megadetector(
    model_name: str = "MDV5A", verbose: bool = True
) -> Optional[object]:
    """Load a MegaDetector model.

    Args:
        model_name: Name of the MegaDetector model to load (default: "MDV5A")
        verbose: If True, log loading progress

    Returns:
        Loaded MegaDetector detector object, or None if loading failed
    """
    if not MEGADETECTOR_AVAILABLE:
        logging.error("MegaDetector is not available. Install it with: pip install megadetector")
        return None

    if verbose:
        logging.info(f"Loading MegaDetector model: {model_name}")
    try:
        detector = run_detector.load_detector(model_name)
        return detector
    except Exception as e:
        logging.error(f"Failed to load MegaDetector: {e}", exc_info=True)
        return None


def get_detection_crops(
    image: Image.Image,
    detector: object,
    threshold: float = 0.2,
    verbose: bool = True,
) -> List[Tuple[Image.Image, Dict[str, Any]]]:
    """Get cropped images from MegaDetector bounding box detections.

    Args:
        image: PIL Image to process
        detector: Loaded MegaDetector detector object
        threshold: Confidence threshold for detections (default: 0.2)
        verbose: If True, log detection information

    Returns:
        List of tuples: (cropped_image, detection_info_dict)
        detection_info_dict contains:
            - 'md_confidence': MegaDetector confidence score
            - 'md_category': MegaDetector category ID (1=animal, 2=person, 3=vehicle)
            - 'md_category_name': MegaDetector category name
            - 'bbox_x_min': Bounding box x_min in pixels
            - 'bbox_y_min': Bounding box y_min in pixels
            - 'bbox_x_max': Bounding box x_max in pixels
            - 'bbox_y_max': Bounding box y_max in pixels
            - 'bbox_x_norm': Bounding box x in normalized coordinates (0-1)
            - 'bbox_y_norm': Bounding box y in normalized coordinates (0-1)
            - 'bbox_width_norm': Bounding box width in normalized coordinates (0-1)
            - 'bbox_height_norm': Bounding box height in normalized coordinates (0-1)
            - 'detection_index': Index of detection
        Returns empty list if no detections above threshold are found
    """
    # Convert PIL image to numpy array for MegaDetector
    img_array = np.array(image)
    detection_result = detector.generate_detections_one_image(img_array)

    # Filter detections above threshold
    detections = [
        d for d in detection_result['detections']
        if d['conf'] >= threshold
    ]

    if verbose:
        logging.info(f"    Found {len(detections)} detections above threshold {threshold}")

    if len(detections) == 0:
        return []

    # Category mapping for MegaDetector
    CATEGORY_NAMES = {
        1: 'animal',
        2: 'person',
        3: 'vehicle',
    }

    # Extract crops for each detection
    crops = []
    img_width, img_height = image.size

    for det_idx, detection in enumerate(detections):
        # Extract bounding box coordinates
        # bbox format: [x, y, width, height] in normalized coordinates (0-1)
        bbox = detection['bbox']
        x_norm = bbox[0]
        y_norm = bbox[1]
        width_norm = bbox[2]
        height_norm = bbox[3]
        
        # Convert to pixel coordinates
        x1 = int(x_norm * img_width)
        y1 = int(y_norm * img_height)
        x2 = int((x_norm + width_norm) * img_width)
        y2 = int((y_norm + height_norm) * img_height)

        # Crop image to bounding box
        crop = image.crop((x1, y1, x2, y2))
        
        # Get category (default to 'unknown' if not present)
        category_id = detection.get('category', 1)
        category_name = CATEGORY_NAMES.get(category_id, 'unknown')
        
        # Build detection info dictionary
        detection_info = {
            'md_confidence': detection['conf'],
            'md_category': category_id,
            'md_category_name': category_name,
            'bbox_x_min': x1,
            'bbox_y_min': y1,
            'bbox_x_max': x2,
            'bbox_y_max': y2,
            'bbox_x_norm': x_norm,
            'bbox_y_norm': y_norm,
            'bbox_width_norm': width_norm,
            'bbox_height_norm': height_norm,
            'detection_index': det_idx,
        }
        
        crops.append((crop, detection_info))

    return crops

