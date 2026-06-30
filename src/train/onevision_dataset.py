import os
import sys
import json
import copy
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from typing import Dict, Optional, Sequence, List, Any
import transformers
from dataclasses import dataclass
import lmdb
import pickle
import io
import gc
import re
import threading
from collections import defaultdict
import warnings

# Add the project root to the path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.anchor_utils import parse_ordered_images, parse_anchored_text, validate_anchored_data
from src.prompt_manager import get_prompt_manager

IGNORE_INDEX = -100

# Global LMDB connection manager for memory efficiency
class LMDBConnectionManager:
    """
    Thread-safe LMDB connection manager that reuses connections across dataset instances.
    This significantly reduces memory usage in multi-GPU setups.
    """
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(LMDBConnectionManager, cls).__new__(cls)
                    cls._instance._connections = {}
                    cls._instance._connection_lock = threading.Lock()
        return cls._instance
    
    def get_connection(self, lmdb_path: str):
        """Get or create LMDB connection for given path."""
        if lmdb_path not in self._connections:
            with self._connection_lock:
                if lmdb_path not in self._connections:
                    self._connections[lmdb_path] = self._open_lmdb_optimized(lmdb_path)
        return self._connections[lmdb_path]
    
    def _open_lmdb_optimized(self, lmdb_path: str):
        """Open LMDB with memory-optimized settings."""
        return lmdb.open(
            lmdb_path, 
            readonly=True, 
            lock=False, 
            readahead=False, 
            meminit=False,
            max_readers=512,  # Allow more concurrent readers
            map_size=1024**4  # 1TB map size limit
        )
    
    def close_all(self):
        """Close all LMDB connections (call at end of training)."""
        with self._connection_lock:
            for env in self._connections.values():
                env.close()
            self._connections.clear()

# Global connection manager instance
lmdb_manager = LMDBConnectionManager()

@dataclass
class DataCollatorForOnevisionDataset(object):
    """Collate examples for supervised fine-tuning with LLaVA-OneVision.
    
    Uses Pad-to-K strategy: pad all samples in a batch to have K images, 
    where K is the maximum number of images in the current batch.
    
    Memory optimizations:
    - Deferred image loading until collation time
    - Efficient batch processing
    - Memory cleanup after processing
    """
    
    processor: transformers.ProcessorMixin

    def __post_init__(self):
        """Initialize the data collator."""
        pass

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:

        
        # Extract data from instances - images are loaded lazily here
        batch_images = []
        batch_all_images = []  # For VarDPP loss
        batch_all_image_paths = []  # Keep original paths for prediction saving
        batch_summaries = []   # Reference summaries for VarDPP
        batch_full_messages = []
        batch_user_messages = []
        
        # Load images efficiently in batch

        for instance in instances:
            # Load images from paths if not already loaded
            if 'image_paths' in instance and instance['image_paths']:

                images = self._load_images_batch(
                    instance['image_paths'], 
                    instance['lmdb_path']
                )

            else:
                images = instance.get('images', [])
            
            batch_images.append(images)
            
            # Load ALL images for VarDPP (if available)
            if 'all_image_paths' in instance and instance['all_image_paths']:
                all_images = self._load_images_batch(
                    instance['all_image_paths'],
                    instance['lmdb_path']
                )
                batch_all_images.append(all_images)
                # Store the original paths for prediction saving
                batch_all_image_paths.append(instance['all_image_paths'])
            else:
                # Fallback: use filtered images if all_image_paths not available
                batch_all_images.append(images)
                # Try to extract paths from image_paths
                batch_all_image_paths.append(instance.get('image_paths', []))
            
            # Store reference summaries for VarDPP
            if 'summary' in instance:
                batch_summaries.append(instance['summary'])
            else:
                batch_summaries.append("")
            
            # Use raw messages instead of pre-templated text
            if 'messages' in instance:
                messages = instance['messages']
                batch_full_messages.append(messages)
                
                # For label creation, we need the user messages portion
                if isinstance(instance['labels'], dict):
                    batch_user_messages.append(instance['labels']['user_messages'])
                else:
                    # For validation, create user-only messages from the full messages
                    user_messages = [messages[0]]  # Just the user turn
                    batch_user_messages.append(user_messages)
            else:
                # Fallback for instances without messages structure
                batch_full_messages.append([{"role": "user", "content": instance['text']}])
                batch_user_messages.append([{"role": "user", "content": instance['text']}])
        

        # Apply Pad-to-K strategy
        padded_images, padded_messages, padded_user_messages = self._pad_to_max_images(
            batch_images, batch_full_messages, batch_user_messages
        )

        
        # Process the padded batch

        result = self._process_batch(padded_messages, padded_user_messages, padded_images)
        
        # Add VarDPP-specific data to result
        result['all_images_per_sample'] = batch_all_images  # Keep as PIL Images
        result['all_image_paths_per_sample'] = batch_all_image_paths  # Keep original paths
        result['reference_summaries'] = batch_summaries

        
        # Force garbage collection after batch processing to free memory

        del batch_images, padded_images
        gc.collect()
        
        return result
    
    def _load_images_batch(self, image_paths: List[str], lmdb_path: str) -> List[Image.Image]:
        """Load images efficiently from LMDB using shared connection."""
        if not image_paths:
            return []
        
        images = []
        lmdb_env = lmdb_manager.get_connection(lmdb_path)
        
        for image_path in image_paths:
            try:
                image = get_image_from_lmdb(lmdb_env, image_path)
                images.append(image)
            except Exception as e:
                print(f"Error loading image {image_path}: {e}")
                # Return a dummy image if loading fails
                images.append(Image.new("RGB", (224, 224), color=(128, 128, 128)))
        
        return images
    
    def _pad_to_max_images(self, batch_images, batch_messages, batch_user_messages):
        """Pad all samples to have the same number of images (K = max in batch)."""
        if not batch_images:
            return batch_images, batch_messages, batch_user_messages
        
        # Find K = maximum number of images in this batch
        max_images = max(len(images) for images in batch_images)
        
        if max_images == 0:
            # All samples are text-only, no padding needed
            return batch_images, batch_messages, batch_user_messages
        
        # print(f"Pad-to-K: Padding batch to K={max_images} images per sample")
        
        # Create a dummy image for padding
        dummy_image = Image.new("RGB", (224, 224), color=(128, 128, 128))
        
        padded_images = []
        padded_messages = []
        padded_user_messages = []
        
        for i, (images, messages, user_messages) in enumerate(zip(batch_images, batch_messages, batch_user_messages)):
            current_count = len(images)
            
            if current_count < max_images:
                # Pad images
                padding_needed = max_images - current_count
                padded_img_list = images + [dummy_image] * padding_needed
                
                # Pad messages with additional image blocks  
                padded_msg = self._add_image_blocks(messages, padding_needed)
                padded_user_msg = self._add_image_blocks(user_messages, padding_needed)
                
                # print(f"  Sample {i}: {current_count} → {max_images} images")
            else:
                padded_img_list = images
                padded_msg = messages
                padded_user_msg = user_messages
            
            padded_images.append(padded_img_list)
            padded_messages.append(padded_msg)
            padded_user_messages.append(padded_user_msg)
        
        return padded_images, padded_messages, padded_user_messages
    
    def _add_image_blocks(self, messages, num_blocks):
        """Add additional image blocks at the end of user message content."""
        if num_blocks == 0:
            return messages
        
        # Deep copy to avoid modifying original
        padded_messages = copy.deepcopy(messages)
        
        # Find user message and append image blocks at the end
        for message in padded_messages:
            if message.get('role') == 'user':
                content = message.get('content', [])
                
                # Simply append dummy image blocks at the end
                # This preserves the original anchor-based positioning
                for _ in range(num_blocks):
                    content.append({"type": "image"})
                
                message['content'] = content
                break
        
        return padded_messages
    
    def _process_batch(self, batch_messages, batch_user_messages, batch_images):
        """Process the padded batch following the reference pattern."""
        
        # Verify alignment: each sample should have same number of image blocks and images
        for i, (messages, images) in enumerate(zip(batch_messages, batch_images)):
            user_content = messages[0]['content']
            image_blocks = sum(1 for block in user_content if block.get('type') == 'image')
            if image_blocks != len(images):
                print(f"⚠️ Sample {i}: {image_blocks} image blocks vs {len(images)} images")
        
        # Apply chat template (following reference pattern)
        batch_texts = [
            self.processor.apply_chat_template(messages, add_generation_prompt=False)
            for messages in batch_messages
        ]
        batch_user_texts = [
            self.processor.apply_chat_template(messages, add_generation_prompt=True)
            for messages in batch_user_messages
        ]
        
        # Check if we have any actual images in the batch
        has_images = any(len(images) > 0 for images in batch_images)
        
        if has_images:
            # Process with processor - let it handle everything (truncation, tokenization, etc.)
            batch_processed = self.processor(
                images=batch_images,  # All samples have same image count after padding
                text=batch_texts,
                padding=True,
                return_tensors="pt"
            )
            
            user_processed = self.processor(
                images=batch_images,  # Same image structure for user-only text
                text=batch_user_texts,
                padding=True,
                return_tensors="pt"
            )
        else:
            # Text-only batch - don't pass images to processor
            batch_processed = self.processor(
                text=batch_texts,
                padding=True,
                return_tensors="pt"
            )
            
            user_processed = self.processor(
                text=batch_user_texts,
                padding=True,
                return_tensors="pt"
            )
        
        # Create labels by masking user tokens
        batch_processed['labels'] = self._create_labels(batch_processed, user_processed, len(batch_messages))
        
        # # Remove batch_num_images as it's not needed by the model and causes warnings
        # if 'batch_num_images' in batch_processed:
        #     del batch_processed['batch_num_images']
        
        # Memory cleanup
        del user_processed, batch_texts, batch_user_texts
        gc.collect()
        
        return batch_processed
    

    
    def _create_labels(self, batch_processed, user_processed, batch_size):
        """Create labels by masking user tokens and keeping assistant tokens."""
        batch_labels = []
        
        for i in range(batch_size):
            user_ids = user_processed['input_ids'][i]
            full_ids = batch_processed['input_ids'][i]
            
            # Find where user text ends
            user_length = (user_ids != self.processor.tokenizer.pad_token_id).sum().item()
            
            # Create labels: ignore user tokens, keep assistant tokens
            labels = torch.full_like(full_ids, IGNORE_INDEX, dtype=torch.long)
            
            if user_length < len(full_ids):
                labels[user_length:] = full_ids[user_length:]
                # Mask padding tokens
                labels[full_ids == self.processor.tokenizer.pad_token_id] = IGNORE_INDEX
            
            batch_labels.append(labels)
        
        return torch.stack(batch_labels)

def normalize_path(path):
    """Normalize path for LMDB key lookup - same as original dataset.py"""
    # Replace backslashes with forward slashes
    normalized = path.replace('\\', '/')
    # Remove any double slashes
    while '//' in normalized:
        normalized = normalized.replace('//', '/')
    return normalized

def open_lmdb(lmdb_path):
    """Open LMDB database for reading - now delegated to connection manager"""
    return lmdb_manager.get_connection(lmdb_path)

def get_image_from_lmdb(env, key):
    """Load raw JPG image from LMDB - no silent failures"""
    key = normalize_path(key)
    # Look up in LMDB
    with env.begin() as txn:
        value = txn.get(key.encode())
        if value is None:
            raise KeyError(f"Key '{key}' not found in LMDB.")
        
        # Load raw image bytes (JPG format)
        image_bytes = io.BytesIO(value)
        image = Image.open(image_bytes)
        return image

class OnevisionSummarizationDataset(Dataset):
    """
    Memory-optimized dataset for LLaVA-OneVision multimodal summarization.
    
    Key memory optimizations:
    1. Lazy LMDB connection using global connection manager
    2. Deferred image loading (images loaded in collator, not __getitem__)
    3. Minimal memory footprint per dataset instance
    4. Efficient path storage instead of loaded images
    """
    
    def __init__(self, data_path: str, processor, data_config: Dict[str, Any], is_training: bool = True):
        super(OnevisionSummarizationDataset, self).__init__()
        self.processor = processor
        self.data_config = data_config
        self.is_training = is_training
        
        # Initialize prompt manager
        prompts_config_path = data_config.get("prompts_config_path", "configs/prompts_config.json")
        self.prompt_manager = get_prompt_manager(prompts_config_path)
        
        # Load dataset
        if data_path.endswith('.csv'):
            self.data = pd.read_csv(data_path)
        elif data_path.endswith('.json'):
            with open(data_path, 'r') as f:
                data = json.load(f)
            if isinstance(data, list):
                self.data = pd.DataFrame(data)
            else:
                self.data = pd.DataFrame([data])
        else:
            raise ValueError(f"Unsupported file format: {data_path}")
        
        # Apply subset sampling if specified
        subset_key = "train_subset_size" if is_training else "validation_subset_size"
        subset_size = data_config.get(subset_key, 0)
        if subset_size > 0 and subset_size < len(self.data):
            print(f"Sampling {subset_size} examples from {len(self.data)} total examples")
            self.data = self.data.sample(n=subset_size, random_state=42).reset_index(drop=True)
        
        # LMDB paths for raw images - store path only, don't open connection yet
        if is_training:
            self.raw_images_lmdb_path = data_config.get("raw_images_lmdb_path", "data/Images_LMDBs/train_images.lmdb")
        else:
            lmdb_key = "raw_images_validation_lmdb_path" if "validation" in data_path else "raw_images_test_lmdb_path"
            self.raw_images_lmdb_path = data_config.get(lmdb_key, "data/Images_LMDBs/validation_images.lmdb")
        
        print(f"Will use raw image LMDB: {self.raw_images_lmdb_path} (connection managed globally)")
        
        # NO LMDB connection here - use global manager for memory efficiency
        # self.image_lmdb_env = None  # Old approach - removed for memory optimization
        
        print(f"Loaded {len(self.data)} examples for {'training' if is_training else 'validation'}")
    
    def load_image(self, image_path):
        """Load image from LMDB using shared connection manager."""
        lmdb_env = lmdb_manager.get_connection(self.raw_images_lmdb_path)
        
        try:
            return get_image_from_lmdb(lmdb_env, image_path)
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return a dummy image if loading fails
            return Image.new("RGB", (224, 224), color=(128, 128, 128))
    
    def create_conversation_messages(self, anchored_text: str, image_paths: List[str], anchor_positions: List[int], summary: str):
        """Create conversation messages with image blocks placed at anchor positions.
        
        Args:
            anchored_text: Original text with <IMG1>, <IMG2> etc. anchor tags
            image_paths: List of image paths that are referenced
            anchor_positions: List of anchor numbers (1-indexed) found in text
            summary: Summary text for assistant response
        """
        import re
        
        # Get the appropriate prompt based on whether we have images
        has_images = len(image_paths) > 0
        
        # Get the training or inference prompt
        mode = "training" if self.is_training else "inference"
        
        # Always get the base summarization prompt (without text formatting for images case)
        if has_images:
            # For images, get the base prompt template without text_content
            base_prompt = self.prompt_manager.get_prompt(has_images, mode, "")
        else:
            # For text-only, get the fully formatted prompt including the text
            base_prompt = self.prompt_manager.get_prompt(has_images, mode, anchored_text)
        
        # Create content blocks by processing the anchored text
        user_content = []
        
        if has_images:
            # Start with the summarization prompt
            user_content.append({"type": "text", "text": base_prompt})
            
            # Add a separator
            user_content.append({"type": "text", "text": "\n\nArticle:"})
            
            # Replace anchor tags with image blocks, keeping text segments
            current_text = anchored_text
            
            # Find all anchor tags and their positions
            anchor_pattern = r'<IMG(\d+)>'
            
            # Split text around anchor tags, inserting image blocks at anchor positions
            parts = re.split(anchor_pattern, current_text)
            
            for i, part in enumerate(parts):
                if i % 2 == 0:  # Text part
                    if part.strip():  # Only add non-empty text
                        user_content.append({"type": "text", "text": part})
                else:  # Anchor number part
                    anchor_num = int(part)
                    if anchor_num in anchor_positions:  # Only add if this anchor is actually referenced
                        user_content.append({"type": "image"})
            
        else:
            # For text-only, the base_prompt already contains the formatted text
            user_content = [{"type": "text", "text": base_prompt}]
        
        # Create the conversation (assistant content must be list format)
        messages = [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": [{"type": "text", "text": summary}]}
        ]
        
        return messages
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):

        
        row = self.data.iloc[idx]
        
        # Extract text content (try different column names)

        text_content = None
        for text_col in ['Anchored_Body']:
            if text_col in row and pd.notna(row[text_col]):
                text_content = str(row[text_col])
                break
        
        if text_content is None:
            raise ValueError(f"No text content found for item {idx}")

        
        # Apply input text truncation based on max_input_len from config

        max_input_len = self.data_config.get("max_input_len", 0)
        if max_input_len > 0:
            # Tokenize the input text to check length
            input_tokens = self.processor.tokenizer.encode(text_content, add_special_tokens=False)
            
            if len(input_tokens) > max_input_len:
                # print(f"Truncating input text for training sample {idx}: {len(input_tokens)} tokens -> {max_input_len} tokens")
                # Truncate at token level and decode back
                truncated_tokens = input_tokens[:max_input_len]
                text_content = self.processor.tokenizer.decode(truncated_tokens, skip_special_tokens=True)
        

        
        # Extract summary (try different column names)

        summary = None
        for summary_col in ['Summary']:
            if summary_col in row and pd.notna(row[summary_col]):
                summary = str(row[summary_col])
                break
        
        if summary is None:
            raise ValueError(f"No summary found for item {idx}")
        

        
        # Extract image paths from "Ordered_Image_Paths" column (JSON list format)

        ordered_images_str = ""
        if 'Ordered_Image_Paths' in row and pd.notna(row['Ordered_Image_Paths']):
            ordered_images_str = str(row['Ordered_Image_Paths'])
        
        # Parse ordered images from JSON string
        image_paths = parse_ordered_images(ordered_images_str) if ordered_images_str else []
        
        # Store ALL image paths for VarDPP loss computation
        all_image_paths = image_paths.copy()  # Keep unfiltered list
        
        # Parse anchored text with image paths and max_images limit
        max_images = self.data_config.get("max_images", 10)
        parsed_text, filtered_image_paths, anchor_positions = parse_anchored_text(
            text_content, image_paths, max_images
        )

        
        # DON'T load images here - defer to collator for memory efficiency
        # Store image paths and LMDB path instead
        
        # Create conversation messages using anchored text and anchor positions

        messages = self.create_conversation_messages(text_content, filtered_image_paths, anchor_positions, summary)

        
        # For training, prepare labels structure

        if self.is_training:
            # User messages for label creation (exclude assistant response)
            user_messages = [messages[0]]  # Just the user turn
            labels = {"user_messages": user_messages}
        else:
            # For validation, labels will be handled differently
            labels = summary  # Keep original labels for validation
        
        
        return {
            'image_paths': filtered_image_paths,  # Filtered paths for main model (up to max_images)
            'all_image_paths': all_image_paths,  # ALL images for VarDPP loss
            'lmdb_path': self.raw_images_lmdb_path,  # Pass LMDB path to collator
            'messages': messages,
            'labels': labels,
            'text': parsed_text,  # Clean text without anchor tags
            'summary': summary  # Reference summary for VarDPP
        }

def make_onevision_data_module(processor, data_config: Dict[str, Any]) -> Dict:
    """Make dataset and collator for LLaVA-OneVision training with memory optimizations."""

    
    # Create datasets
    train_dataset = OnevisionSummarizationDataset(
        data_path=data_config["data_path"],
        processor=processor,
        data_config=data_config,
        is_training=True
    )
    
    eval_dataset = None
    if data_config.get("validation_path"):
        eval_dataset = OnevisionSummarizationDataset(
            data_path=data_config["validation_path"],
            processor=processor,
            data_config=data_config,
            is_training=False
        )
    
    # Create data collator
    data_collator = DataCollatorForOnevisionDataset(processor=processor)
    
    return dict(
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

def cleanup_lmdb_connections():
    """Call this at the end of training to clean up LMDB connections."""
    lmdb_manager.close_all()
    print("LMDB connections cleaned up successfully")