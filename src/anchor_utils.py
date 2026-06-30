"""
Utility functions for handling image anchors in text.

This module provides functions to process text with IMG_N anchors and
map them to ordered images for multimodal summarization.
"""

import re
import json
from typing import List, Tuple, Dict, Any
from src.constants import DEFAULT_IMAGE_TOKEN, IMG_ANCHOR_PATTERN


def parse_anchored_text(anchored_text: str, ordered_images: List[str], max_images: int = None) -> Tuple[str, List[str], List[int]]:
    """
    Parse anchored text and extract image information.
    
    Args:
        anchored_text: Text containing IMG_N anchor tags (e.g., "Text with <IMG1> and <IMG2>")
        ordered_images: List of image paths in order corresponding to anchors
        max_images: Maximum number of images to process (for training consistency)
        
    Returns:
        Tuple of:
        - processed_text: Text with IMG_N tags replaced with <image> tokens
        - used_images: List of image paths that are actually referenced in the text (up to max_images)
        - anchor_positions: List of anchor numbers (1-indexed) found in the text (up to max_images)
        
    Example:
        anchored_text = "This is <IMG1> and <IMG3> content"
        ordered_images = ["img1.jpg", "img2.jpg", "img3.jpg", "img4.jpg"]
        max_images = 2
        
        Returns:
        - "This is <image> and <image> content"
        - ["img1.jpg", "img3.jpg"]  
        - [1, 3]
    """
    if not anchored_text:
        return anchored_text, [], []
    
    # Find all IMG_N anchors in the text
    matches = IMG_ANCHOR_PATTERN.findall(anchored_text)
    anchor_numbers = [int(match) for match in matches]
    
    # Get unique anchor numbers and sort them to maintain order of appearance
    unique_anchors = []
    seen = set()
    for anchor in anchor_numbers:
        if anchor not in seen:
            unique_anchors.append(anchor)
            seen.add(anchor)
    
    # Apply max_images limit if specified
    if max_images is not None and len(unique_anchors) > max_images:
        # print(f"Warning: Found {len(unique_anchors)} unique image anchors but max_images is {max_images}. "
        #       f"Only processing first {max_images} anchors: {unique_anchors[:max_images]}")
        unique_anchors = unique_anchors[:max_images]
    
    # Build list of used images based on anchor numbers (1-indexed)
    used_images = []
    valid_anchors = []
    for anchor_num in unique_anchors:
        if 1 <= anchor_num <= len(ordered_images):
            used_images.append(ordered_images[anchor_num - 1])  # Convert to 0-indexed
            valid_anchors.append(anchor_num)
        else:
            print(f"Warning: Anchor <IMG{anchor_num}> references image index {anchor_num} "
                  f"but only {len(ordered_images)} images available")
    
    # Replace IMG_N tags with <image> tokens, but only for the valid anchors we're using
    processed_text = anchored_text
    if max_images is not None and len(unique_anchors) > max_images:
        # If we limited the anchors, we need to be more careful about replacement
        # Replace only the anchors we're actually using, and remove the excess ones
        for i, anchor_num in enumerate(anchor_numbers):
            if anchor_num in valid_anchors:
                # Replace this anchor with <image> token
                processed_text = processed_text.replace(f"<IMG{anchor_num}>", DEFAULT_IMAGE_TOKEN, 1)
            else:
                # Remove this anchor since we exceeded max_images
                processed_text = processed_text.replace(f"<IMG{anchor_num}>", "", 1)
    else:
        # Replace all IMG_N tags with <image> tokens (original behavior)
        processed_text = IMG_ANCHOR_PATTERN.sub(DEFAULT_IMAGE_TOKEN, anchored_text)
    
    return processed_text, used_images, valid_anchors


def validate_anchored_data(anchored_text: str, ordered_images: List[str]) -> bool:
    """
    Validate that anchored text and ordered images are consistent.
    
    Args:
        anchored_text: Text containing IMG_N anchor tags
        ordered_images: List of ordered image paths
        
    Returns:
        True if valid, False otherwise
    """
    if not anchored_text:
        return len(ordered_images) == 0
    
    # Find all anchor numbers in text
    matches = IMG_ANCHOR_PATTERN.findall(anchored_text)
    if not matches:
        # No anchors in text - should have no images
        return len(ordered_images) == 0
    
    anchor_numbers = [int(match) for match in matches]
    max_anchor = max(anchor_numbers) if anchor_numbers else 0
    
    # Check that we have enough images for the highest anchor number
    if max_anchor > len(ordered_images):
        print(f"Warning: Text references <IMG{max_anchor}> but only {len(ordered_images)} images provided")
        return False
    
    # Check for anchor numbers starting from 1
    min_anchor = min(anchor_numbers) if anchor_numbers else 1
    if min_anchor < 1:
        print(f"Warning: Invalid anchor number {min_anchor} found. Anchors should start from 1")
        return False
    
    return True


def convert_legacy_to_anchored(text: str, image_paths: List[str], max_images: int = 5) -> Tuple[str, List[str]]:
    """
    Convert legacy format (separate text and image_paths) to anchored format.
    
    This is a utility function for backward compatibility.
    Places images at the beginning of the text as <IMG1>, <IMG2>, etc.
    
    Args:
        text: Original text content
        image_paths: List of image paths  
        max_images: Maximum number of images to use
        
    Returns:
        Tuple of (anchored_text, ordered_images)
    """
    if not image_paths:
        return text, []
    
    # Limit images to max_images
    limited_images = image_paths[:max_images]
    
    # Create anchors for images at the beginning of text
    image_anchors = " ".join([f"<IMG{i+1}>" for i in range(len(limited_images))])
    anchored_text = f"{image_anchors} {text}".strip()
    
    return anchored_text, limited_images


def parse_ordered_images(ordered_images_str: str) -> List[str]:
    """
    Parse ordered images from string format (JSON or single path).
    
    Args:
        ordered_images_str: String containing image paths (JSON array or single path)
        
    Returns:
        List of image paths
    """
    if not ordered_images_str or ordered_images_str.strip() == "":
        return []
    
    # Handle pandas NaN or None
    if str(ordered_images_str).lower() in ['nan', 'none', 'null']:
        return []
    
    # Try to parse as JSON first
    try:
        if isinstance(ordered_images_str, str) and ordered_images_str.strip().startswith('['):
            return json.loads(ordered_images_str)
    except (json.JSONDecodeError, ValueError):
        pass
    
    # If not JSON, treat as single path or comma-separated paths
    if isinstance(ordered_images_str, str):
        # Split by comma if multiple paths
        if ',' in ordered_images_str:
            return [path.strip() for path in ordered_images_str.split(',')]
        else:
            return [ordered_images_str.strip()]
    
    # If it's already a list, return as is
    if isinstance(ordered_images_str, list):
        return ordered_images_str
    
    return []


def debug_anchor_processing(anchored_text: str, ordered_images: List[str], sample_id: Any = None):
    """
    Debug function to print anchor processing information.
    
    Args:
        anchored_text: Text with anchors
        ordered_images: Ordered image list
        sample_id: Sample identifier for debugging
    """
    prefix = f"[Sample {sample_id}] " if sample_id is not None else ""
    
    print(f"{prefix}Anchor Processing Debug:")
    print(f"  Text: {anchored_text[:100]}..." if len(anchored_text) > 100 else f"  Text: {anchored_text}")
    print(f"  Ordered images: {ordered_images}")
    
    # Find anchors
    matches = IMG_ANCHOR_PATTERN.findall(anchored_text)
    print(f"  Found anchors: {matches}")
    
    # Process
    processed_text, used_images, anchor_positions = parse_anchored_text(anchored_text, ordered_images)
    print(f"  Processed text: {processed_text[:100]}..." if len(processed_text) > 100 else f"  Processed text: {processed_text}")
    print(f"  Used images: {used_images}")
    print(f"  Anchor positions: {anchor_positions}")
    print(f"  Valid: {validate_anchored_data(anchored_text, ordered_images)}")
    print()
