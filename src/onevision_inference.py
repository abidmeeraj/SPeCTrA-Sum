import os
import sys
import argparse
import torch
import json
import pandas as pd
from typing import List, Dict, Any, Optional
import time
from PIL import Image
import requests
import lmdb
import pickle
import io

# Add the project root to the path
project_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, project_root)

from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration
from peft import PeftModel
from src.processor_utils import load_processor_with_clean_config
from src.config_utils import load_config
# Import enhanced model for automatic flamingo support
try:
    from src.enhanced_onevision_model import create_enhanced_model_from_config
    ENHANCED_MODEL_AVAILABLE = True
except ImportError:
    ENHANCED_MODEL_AVAILABLE = False

# Import SigLIP teacher for image selection (if available)
try:
    from src.loss.siglip_teacher import SigLIPTeacher
    SIGLIP_AVAILABLE = True
except ImportError:
    SIGLIP_AVAILABLE = False

# Default configuration path
DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                                   "configs", "image_text_config.json")

def normalize_path(path):
    """Normalize path for LMDB key lookup - same as original dataset.py"""
    # Replace backslashes with forward slashes
    normalized = path.replace('\\', '/')
    # Remove any double slashes
    while '//' in normalized:
        normalized = normalized.replace('//', '/')
    return normalized

def open_lmdb(lmdb_path):
    """Open LMDB database for reading - same as original dataset.py"""
    return lmdb.open(
        lmdb_path, readonly=True, lock=False, readahead=False, meminit=False
    )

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

def load_image_from_lmdb(image_path: str, lmdb_env) -> Image.Image:
    """Load image from LMDB database - no silent failures, raise errors"""
    # Use the same path normalization as the original dataset
    path = os.path.normpath(image_path).replace("\\", "/")
    
    # Load raw PIL image from LMDB - let errors propagate
    image = get_image_from_lmdb(lmdb_env, path)
    
    # Ensure it's RGB format for consistency
    return image.convert("RGB")

def load_image(image_path: str, lmdb_env=None) -> Image.Image:
    """Load image from LMDB, local path, or URL."""
    if lmdb_env is not None:
        # Load from LMDB database
        return load_image_from_lmdb(image_path, lmdb_env)
    elif image_path.startswith("http"):
        return Image.open(requests.get(image_path, stream=True).raw).convert("RGB")
    else:
        return Image.open(image_path).convert("RGB")

def get_salience_head(model):
    """
    Robustly get the salience head from model, handling various wrapper levels.
    
    Args:
        model: Model (may be wrapped with PEFT, eval mode, etc.)
        
    Returns:
        salience_head: The salience head module or None if not found
        
    Raises:
        AttributeError: If model structure is unexpected
    """
    # Try different levels of model wrapping
    # Level 1: Direct access (for unwrapped models)
    if hasattr(model, 'salience_head') and model.salience_head is not None:
        return model.salience_head
    
    # Level 2: PEFT wrapper - model.model (common with LoRA)
    if hasattr(model, 'model'):
        if hasattr(model.model, 'salience_head') and model.model.salience_head is not None:
            return model.model.salience_head
        
        # Level 3: Double wrapped - model.model.model
        if hasattr(model.model, 'model') and hasattr(model.model.model, 'salience_head'):
            if model.model.model.salience_head is not None:
                return model.model.model.salience_head
    
    # Level 4: base_model wrapper
    if hasattr(model, 'base_model'):
        if hasattr(model.base_model, 'salience_head') and model.base_model.salience_head is not None:
            return model.base_model.salience_head
        
        # Level 5: base_model.model
        if hasattr(model.base_model, 'model') and hasattr(model.base_model.model, 'salience_head'):
            if model.base_model.model.salience_head is not None:
                return model.base_model.model.salience_head
    
    return None

def compute_image_selections(
    model,
    images: List[Image.Image],
    image_paths: List[str],
    siglip_teacher: 'SigLIPTeacher',
    target_mu: float = 2.0
) -> Dict[str, Any]:
    """
    Compute image selection predictions using the model's salience head.
    
    Args:
        model: Model (must have salience_head if called)
        images: List of PIL Images
        image_paths: Corresponding image paths
        siglip_teacher: SigLIPTeacher instance for embeddings
        target_mu: Target number of images to select
        
    Returns:
        Dictionary with:
        - selected_images: List of selected image paths
        - image_predictions: List of dicts with path, prob, rank, selected
        
    Raises:
        RuntimeError: If salience head cannot be accessed or prediction fails
    """
    # Get salience head (with proper error handling)
    salience_head = get_salience_head(model)
    
    if salience_head is None:
        raise RuntimeError(
            "❌ Failed to access salience head! Model structure may have changed.\n"
            "   Model type: " + type(model).__name__ + "\n"
            "   Available attributes: " + str(dir(model)[:5]) + "..."
        )
    
    # Embed images using SigLIP
    with torch.no_grad():
        image_embeds = siglip_teacher.embed_images(images)
        
        # Predict salience logits
        salience_logits = salience_head(image_embeds)
        
        # Convert to probabilities
        student_probs = torch.sigmoid(salience_logits).cpu().tolist()
    
    # Create image predictions with rankings
    image_predictions = []
    for img_path, prob in zip(image_paths, student_probs):
        image_predictions.append({
            'path': img_path,
            'student_prob': round(prob, 4),
            'rank': None,  # Will be set after sorting
            'selected': None  # Will be set based on ranking
        })
    
    # Sort by probability (descending) and assign ranks
    image_predictions.sort(key=lambda x: x['student_prob'], reverse=True)
    for rank, pred in enumerate(image_predictions, start=1):
        pred['rank'] = rank
        pred['selected'] = (rank <= int(target_mu + 0.5))
    
    # Extract selected image paths
    selected_images = [
        pred['path'] for pred in image_predictions
        if pred['selected']
    ]
    
    return {
        'selected_images': selected_images,
        'image_predictions': image_predictions
    }

def create_interleaved_message(text_content: str, image_paths: List[str]) -> List[Dict[str, Any]]:
    """
    Create interleaved message blocks for LLaVA-OneVision.
    
    This function creates a message with alternating image and text blocks
    for optimal multi-image processing.
    """
    # Load prompt config
    prompts_config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "prompts_config.json")
    with open(prompts_config_path, "r") as f:
        prompts_config = json.load(f)

    if image_paths:
        # Use multimodal inference prompt
        summarization_prompt = prompts_config["summarization_prompts"]["with_images"]["inference_prompt"]
        
        # Create content blocks: prompt + article with images
        content_blocks = []
        
        # Start with the summarization prompt
        content_blocks.append({"type": "text", "text": summarization_prompt})
        
        # Add separator
        content_blocks.append({"type": "text", "text": "\n\nArticle:"})
        
        # For now, put all images at the beginning of the article text
        # TODO: Could be enhanced to interleave images at specific positions
        for _ in image_paths:
            content_blocks.append({"type": "image"})
        
        # Add the article text
        content_blocks.append({"type": "text", "text": f"\n{text_content}"})
        
        return [{"role": "user", "content": content_blocks}]
    else:
        # Use text-only inference prompt
        summarization_prompt = prompts_config["summarization_prompts"]["without_images"]["inference_prompt"]
        if "{text_content}" in summarization_prompt:
            summarization_prompt = summarization_prompt.replace("{text_content}", text_content)
        return [{"role": "user", "content": [{"type": "text", "text": summarization_prompt}]}]

def create_dummy_image():
    """Create a dummy image for padding - same as training dataset."""
    from PIL import Image
    import numpy as np
    dummy_array = np.zeros((224, 224, 3), dtype=np.uint8)
    return Image.fromarray(dummy_array)

def generate_summary_onevision(model, processor, text_content: str, image_paths: List[str], 
                              lmdb_env, max_new_tokens: int = 250, temperature: float = 0.3, 
                              do_sample: bool = True, max_images: int = 5) -> str:
    """
    Generate summary using LLaVA-OneVision with multiple images.
    Uses same padding strategy as training to ensure tensor dimension consistency.
    
    Args:
        model: LLaVA-OneVision model
        processor: LLaVA-OneVision processor
        text_content: Article text content
        image_paths: List of image file paths
        lmdb_env: LMDB environment for loading images
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        do_sample: Whether to use sampling
        max_images: Maximum images per sample (for padding consistency with training)
    
    Returns:
        Generated summary string
    """
    try:
        # Load images from LMDB
        images = [load_image(path, lmdb_env) for path in image_paths]
        original_image_count = len(images)
        
        # CRITICAL: Apply same padding strategy as training (pad-to-K)
        # This ensures tensor dimensions match what flamingo components expect
        if len(images) < max_images:
            dummy_image = create_dummy_image()
            padding_needed = max_images - len(images)
            images = images + [dummy_image] * padding_needed
            print(f"🔧 Padded {original_image_count} images to {max_images} for consistency with training")
        elif len(images) > max_images:
            images = images[:max_images]
            print(f"🔧 Truncated {original_image_count} images to {max_images}")
        
        # Create interleaved message with original image count (before padding)
        messages = create_interleaved_message(text_content, image_paths[:min(len(image_paths), max_images)])
        
        # Add padding image blocks to match padded images
        if len(images) > original_image_count:
            # Add dummy image blocks for padding
            for message in messages:
                if message.get('role') == 'user':
                    content = message.get('content', [])
                    for _ in range(len(images) - original_image_count):
                        content.append({"type": "image"})
                    message['content'] = content
        
        # Verify image/block consistency
        num_image_blocks = sum(1 for block in messages[0]["content"] if block.get("type") == "image")
        assert num_image_blocks == len(images), f"Mismatch: {num_image_blocks} image blocks vs {len(images)} images"
        
        # Apply chat template
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        
        # CRITICAL INSIGHT: The original inference used processor(images=[img1, img2, ...], text=prompt)
        # But training used processor(images=[[img1, img2, ...]], text=[prompt])
        # This format difference is the ROOT CAUSE of tensor dimension mismatches!
        
        # Process inputs using same batch structure as training
        batch_images = [images]  # Single sample batch: [[img1, img2, img3, dummy, dummy]]
        batch_texts = [prompt]   # Single sample batch: [prompt]
        
        inputs = processor(
            images=batch_images,  # List of image lists (batch structure)
            text=batch_texts,     # List of texts (batch structure) 
            return_tensors="pt"
        ).to(model.device)
        
        # Add batch_num_images for consistency with training
        inputs['batch_num_images'] = torch.tensor([len(images)], dtype=torch.long, device=model.device)
        
        # Debug: Print tensor shapes for troubleshooting
        # if original_image_count > 1:
        #     # print(f"🔍 Debug - Processing {original_image_count} images (padded to {len(images)}):")
        #     for key, tensor in inputs.items():
        #         if isinstance(tensor, torch.Tensor):
        #             print(f"  {key}: {tensor.shape}")
        #         elif key == 'batch_num_images':
        #             print(f"  {key}: {tensor}")
        
        # Generate
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                pad_token_id=processor.tokenizer.eos_token_id
            )
        
        # Decode output
        generated_text = processor.decode(output[0], skip_special_tokens=True)
        
        # Extract only the generated part (after the prompt)
        prompt_text = processor.decode(inputs["input_ids"][0], skip_special_tokens=True)
        if generated_text.startswith(prompt_text):
            summary = generated_text[len(prompt_text):].strip()
        else:
            summary = generated_text.strip()
        
        return summary
        
    except Exception as e:
        print(f"Error generating summary: {str(e)}")
        return f"Error generating summary: {str(e)}"

def inference_on_dataset_onevision(model, processor, config):
    """Run inference on dataset using LLaVA-OneVision."""
    data_config = config["data"]
    inference_config = config["inference"]
    
    # Initialize SigLIP teacher for image selection if model has salience head AND vardpp is enabled
    siglip_teacher = None
    salience_head = get_salience_head(model)
    
    # Check if VarDPP is enabled in config (respecting both lambda > 0 AND enable flag)
    loss_config = config.get("loss", {})
    vardpp_config = loss_config.get("vardpp", {})
    vardpp_lambda = loss_config.get("lambda_vardpp", 0.0)
    vardpp_enabled = vardpp_lambda > 0 and vardpp_config.get("enable", True)
    
    if salience_head is not None and vardpp_enabled:
        # Model has salience head AND VarDPP is enabled in config
        if not SIGLIP_AVAILABLE:
            raise RuntimeError(
                "❌ Model has salience head but SigLIP is not available!\n"
                "   This model was trained with VarDPP loss and requires SigLIP for image selection.\n"
                "   Please ensure src.loss.siglip_teacher is properly installed."
            )
        
        siglip_model_id = vardpp_config.get("siglip_model", "google/siglip-so400m-patch14-384")
        
        print(f"🔍 Model has salience head (VarDPP training) - initializing SigLIP for image selection...")
        print(f"   SigLIP model: {siglip_model_id}")
        
        try:
            siglip_teacher = SigLIPTeacher(
                model_id=siglip_model_id,
                device=str(model.device),
                dtype=torch.bfloat16
            )
            print("   ✅ SigLIP teacher initialized for image selection")
        except Exception as e:
            raise RuntimeError(
                f"❌ Failed to initialize SigLIP teacher: {e}\n"
                f"   Model requires SigLIP ({siglip_model_id}) for image selection.\n"
                f"   Please ensure the model is downloaded and cached correctly."
            )
    elif salience_head is not None and not vardpp_enabled:
        # Model has salience head but VarDPP is disabled in config
        if vardpp_lambda > 0:
            print(f"ℹ️  VarDPP disabled in config (enable=false, λ={vardpp_lambda})")
        else:
            print(f"ℹ️  VarDPP disabled in config (λ_vardpp=0)")
        print("   No image selection predictions will be generated")
    else:
        # Model doesn't have salience head - CasualLM training
        print("ℹ️  Model does not have salience head (trained with CasualLM)")
        print("   No image selection predictions will be generated")
    
    # Open the appropriate raw image LMDB
    data_path = data_config.get("test_path", data_config["data_path"])
    if "test" in data_path.lower():
        lmdb_path = data_config.get("raw_images_test_lmdb_path", "data/Images_LMDBs/test_images.lmdb")
    elif "validation" in data_path.lower():
        lmdb_path = data_config.get("raw_images_validation_lmdb_path", "data/Images_LMDBs/validation_images.lmdb")
    else:
        lmdb_path = data_config.get("raw_images_lmdb_path", "data/Images_LMDBs/train_images.lmdb")
    
    image_lmdb_env = open_lmdb(lmdb_path)
    print(f"Opened raw image LMDB: {lmdb_path}")
    
    # Load the dataset
    print(f"Loading dataset from: {data_path}")
    
    if data_path.endswith('.csv'):
        df = pd.read_csv(data_path)
    elif data_path.endswith('.json'):
        with open(data_path, 'r') as f:
            data = json.load(f)
        if isinstance(data, list):
            df = pd.DataFrame(data)
        else:
            df = pd.DataFrame([data])
    else:
        raise ValueError(f"Unsupported file format: {data_path}")
    
    # Apply sampling if test_subset_size is specified
    test_subset_size = data_config.get("test_subset_size", 0)
    if test_subset_size > 0 and len(df) > test_subset_size:
        print(f"Sampling {test_subset_size} examples from {len(df)} total examples")
        df = df.sample(test_subset_size, random_state=42)
    
    # Limit the number of samples if specified
    max_samples = inference_config.get("max_samples", 0)
    if max_samples > 0:
        df = df.head(max_samples)
    
    print(f"Running inference on {len(df)} samples...")
    
    results = []
    
    for idx, row in df.iterrows():
        print(f"Processing item {idx+1}/{len(df)}...")
        
        # Extract text content
        text_content = None
        for column in ['Body', 'body', 'text', 'content', 'Text', 'Content', 'Anchored_Body']:
            if column in row and pd.notna(row[column]):
                text_content = str(row[column])
                break
        
        if text_content is None:
            print(f"Warning: No text content found for item {idx}")
            continue
        
        # Extract image paths
        image_paths = []
        if 'Image_Paths' in row and pd.notna(row['Image_Paths']):
            image_paths = row['Image_Paths']
        elif 'image_paths' in row and pd.notna(row['image_paths']):
            image_paths = row['image_paths']
        elif 'Ordered_Images' in row and pd.notna(row['Ordered_Images']):
            # Handle ordered images format
            from src.anchor_utils import parse_ordered_images
            image_paths = parse_ordered_images(row['Ordered_Images'])
        
        # Parse image paths if they're in string format (JSON)
        if isinstance(image_paths, str):
            try:
                image_paths = json.loads(image_paths)
            except:
                image_paths = [image_paths] if image_paths else []
        
        # Ensure image_paths is a list and limit to max_images
        if not isinstance(image_paths, list):
            image_paths = []
        
        max_images = data_config.get("max_images", 10)
        if len(image_paths) > max_images:
            print(f"Truncating {len(image_paths)} images to {max_images}")
            image_paths = image_paths[:max_images]
        
        # Use tokenizer-based truncation consistent with training approach
        # Get the configured max_input_len (which should be in tokens, not characters)
        max_input_len = data_config.get("max_input_len", 2048)
        max_new_tokens = inference_config.get("max_new_tokens", 250)
        
        # Use the processor's tokenizer to check and truncate if needed
        # This ensures consistency with training where truncation=True is used
        try:
            # Test tokenization to check length
            test_tokens = processor.tokenizer.encode(text_content, add_special_tokens=False)
            
            # Leave room for generation tokens and conversation template overhead
            safety_margin = max_new_tokens + 200  # overhead for special tokens and template
            available_tokens = min(max_input_len, processor.tokenizer.model_max_length - safety_margin)
            
            if len(test_tokens) > available_tokens:
                print(f"Warning: Text content for item {idx} too long ({len(test_tokens)} tokens > {available_tokens} available). Truncating at token level.")
                # Truncate at token level and decode back - same approach as training
                truncated_tokens = test_tokens[:available_tokens]
                text_content = processor.tokenizer.decode(truncated_tokens, skip_special_tokens=True)
        except Exception as e:
            print(f"Warning: Could not check token length for item {idx}: {e}. Using character-based fallback.")
            # Fallback to character truncation if tokenization fails
            if len(text_content) > max_input_len:
                print(f"Warning: Text content for item {idx} too long. Truncating at character level.")
                text_content = text_content[:max_input_len]
        
        try:
            # Generate summary
            summary = generate_summary_onevision(
                model=model,
                processor=processor,
                text_content=text_content,
                image_paths=image_paths,
                lmdb_env=image_lmdb_env,
                max_new_tokens=max_new_tokens,
                temperature=inference_config.get("temperature", 0.3),
                do_sample=inference_config.get("do_sample", True),
                max_images=max_images  # Use same max_images as configured
            )
        except Exception as e:
            print(f"Error processing item {idx}: {str(e)}")
            summary = "Error generating summary."
        
        # Compute image selections if model has salience head
        selected_images = []
        image_predictions = []
        
        if siglip_teacher is not None and len(image_paths) > 0:
            # Load images for selection
            images = [load_image(path, image_lmdb_env) for path in image_paths]
            
            # Get target mu from config
            loss_config = config.get("loss", {})
            vardpp_config = loss_config.get("vardpp", {})
            target_mu = vardpp_config.get("mu", 2.0)
            
            # Compute selections (will raise exception if it fails)
            selection_result = compute_image_selections(
                model=model,
                images=images,
                image_paths=image_paths,
                siglip_teacher=siglip_teacher,
                target_mu=target_mu
            )
            
            selected_images = selection_result['selected_images']
            image_predictions = selection_result['image_predictions']
            
            if selected_images:
                print(f"   📸 Selected {len(selected_images)}/{len(image_paths)} images: {[pred['rank'] for pred in image_predictions if pred['selected']]}")
        
        # Store results
        result = {
            'id': row.get('id', row.get('Article_ID', idx)),
            'text': text_content[:500] + "..." if len(text_content) > 500 else text_content,
            'image_paths': image_paths,
            'generated_summary': summary,
        }
        
        # Add image selection predictions if available
        if selected_images:
            result['selected_images'] = selected_images
            result['num_selected_images'] = len(selected_images)
        if image_predictions:
            # Convert to JSON string for CSV compatibility
            result['image_predictions'] = json.dumps(image_predictions)
        
        # Include reference summary if available
        for summary_col in ['Summary', 'summary', 'reference', 'Reference']:
            if summary_col in row and pd.notna(row[summary_col]):
                result['reference_summary'] = row[summary_col]
                break
        
        results.append(result)
        print(f"Completed item {idx+1}/{len(df)}")
        print("-" * 80)
    
    # Save results
    output_path = inference_config.get("csv_output_path", "results/onevision_inference_results.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_path, index=False)
    print(f"Results saved to {output_path}")

def _verify_custom_components_loaded(model, config):
    """
    Verify which custom components were successfully loaded from checkpoint.
    
    Checks:
    - Flamingo components (perceiver, DVP, gated attention)
    - VarDPP components (salience head)
    - Global alignment components (decoder adapter)
    
    Args:
        model: The loaded model
        config: Full configuration dict
    """
    print("\n" + "="*80)
    print("🔍 CHECKPOINT COMPONENT VERIFICATION")
    print("="*80)
    
    flamingo_config = config.get("flamingo", {})
    loss_config = config.get("loss", {})
    
    components_found = []
    components_missing = []
    
    # ========================================
    # 1. CHECK FLAMINGO COMPONENTS
    # ========================================
    enable_flamingo = flamingo_config.get("enable_flamingo_processing", False)
    use_dvp = flamingo_config.get("use_dvp", False)
    
    # Check if model has flamingo components
    has_flamingo_processor = hasattr(model, 'flamingo_processor')
    
    if has_flamingo_processor:
        fp = model.flamingo_processor
        
        # 1. Check Perceiver Resampler
    if enable_flamingo and hasattr(fp, 'perceiver_resampler'):
        perceiver = fp.perceiver_resampler
        if hasattr(perceiver, 'perceiver') and hasattr(perceiver.perceiver, 'latents'):
            latents = perceiver.perceiver.latents
            # Check if latents have non-zero values (not freshly reinitialized)
            if latents.numel() > 0:
                latents_mean = latents.abs().mean().item()
                latents_std = latents.std().item()
                if latents_mean > 0.0001:  # Non-trivial values
                    components_found.append(
                        f"✅ flamingo_processor.perceiver_resampler.* "
                        f"(latents: {latents.shape}, mean={latents_mean:.6f}, std={latents_std:.6f})"
                    )
                else:
                    components_missing.append("⚠️  flamingo_processor.perceiver_resampler.* (values near zero)")
            else:
                components_missing.append("⚠️  flamingo_processor.perceiver_resampler.* (empty latents)")
        else:
            components_missing.append("⚠️  flamingo_processor.perceiver_resampler.* (incomplete structure)")
    elif enable_flamingo:
        components_missing.append("❌ flamingo_processor.perceiver_resampler.* (not found)")
    
    # 2. Check DVP stack / perceiver-only messaging
    gated_layers = flamingo_config.get("gated_attention_layers", [])
    if use_dvp and hasattr(fp, 'dvp') and fp.dvp is not None:
        dvp = fp.dvp
        if hasattr(dvp, 'layers') and len(dvp.layers) > 0:
            # Report stats for layers relevant to gated attention mechanism
            # Sample up to the number of gated layers, or all layers if fewer
            num_layers_to_sample = min(len(gated_layers), len(dvp.layers)) if gated_layers else min(3, len(dvp.layers))
            layer_indices = list(range(num_layers_to_sample))
            
            stats = []
            for idx in layer_indices:
                layer = dvp.layers[idx]
                if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'qkv_proj'):
                    weight = layer.self_attn.qkv_proj.weight
                    stats.append(
                        f"L{idx:02d}: mean={weight.mean().item():.2e}, std={weight.std().item():.2e}, "
                        f"abs_mean={weight.abs().mean().item():.2e}, max={weight.abs().max().item():.2e}"
                    )
            summary = " | ".join(stats) if stats else "weights unavailable"
            gated_info = f" (feeds gated_attention at decoder_layers={gated_layers})" if gated_layers else ""
            components_found.append(
                f"✅ flamingo_processor.dvp.* (layers={len(dvp.layers)}; {summary}{gated_info})"
            )
        else:
            components_missing.append("⚠️  flamingo_processor.dvp.* (no layers)")
    elif use_dvp:
        components_missing.append("❌ flamingo_processor.dvp.* (not found)")
    else:
        components_found.append("ℹ️  DVP disabled (perceiver-only mode)")
    
    # 3. Check Gated Attention
    if enable_flamingo and len(gated_layers) > 0 and hasattr(fp, 'gated_attention'):
        gated = fp.gated_attention
        if hasattr(gated, 'attn_gate') and hasattr(gated, 'ff_gate'):
            attn_gate = gated.attn_gate
            ff_gate = gated.ff_gate
            
            attn_gate_val = attn_gate.item() if attn_gate.numel() == 1 else attn_gate.mean().item()
            ff_gate_val = ff_gate.item() if ff_gate.numel() == 1 else ff_gate.mean().item()
            
            # Check attention weights
            if hasattr(gated, 'attn') and hasattr(gated.attn, 'to_q'):
                to_q_weight = gated.attn.to_q.weight
                weight_mean = to_q_weight.abs().mean().item()
                
                components_found.append(
                    f"✅ flamingo_processor.gated_attention.* "
                    f"(attn_gate={attn_gate_val:.6f}, ff_gate={ff_gate_val:.6f}, layers={gated_layers})"
                )
            else:
                components_missing.append("⚠️  flamingo_processor.gated_attention.* (incomplete attention structure)")
        else:
            components_missing.append("⚠️  flamingo_processor.gated_attention.* (gates not found)")
    elif enable_flamingo and len(gated_layers) > 0:
            components_missing.append("❌ flamingo_processor.gated_attention.* (not found)")
    elif enable_flamingo:
        components_missing.append("❌ flamingo_processor - NOT FOUND (but enabled in config!)")
    
    # ========================================
    # 2. CHECK VARDPP COMPONENTS (Image Selection)
    # ========================================
    vardpp_lambda = loss_config.get('lambda_vardpp', 0.0)
    vardpp_enabled = vardpp_lambda > 0 and loss_config.get('vardpp', {}).get('enable', True)
    
    if vardpp_enabled:
        if hasattr(model, 'salience_head') and model.salience_head is not None:
            # Check if salience head has reasonable weights (not just initialized)
            first_layer = None
            for module in model.salience_head.modules():
                if isinstance(module, torch.nn.Linear):
                    first_layer = module
                    break
            
            if first_layer is not None:
                weight_mean = first_layer.weight.abs().mean().item()
                weight_std = first_layer.weight.std().item()
                components_found.append(
                    f"✅ salience_head (VarDPP) "
                    f"(weight_mean={weight_mean:.6f}, weight_std={weight_std:.6f})"
                )
            else:
                components_missing.append("⚠️  salience_head (VarDPP) - no Linear layers found")
        else:
            components_missing.append("❌ salience_head (VarDPP) - NOT FOUND (but enabled in config!)")
    
    # ========================================
    # 3. CHECK GLOBAL ALIGNMENT COMPONENTS
    # ========================================
    global_lambda = loss_config.get('lambda_global', 0.0)
    global_config = loss_config.get('global_alignment', {})
    global_enabled = global_lambda > 0 and global_config.get('enable', True)
    
    if global_enabled:
        if hasattr(model, 'decoder_adapter') and model.decoder_adapter is not None:
            # Check decoder adapter projection weights
            if hasattr(model.decoder_adapter, 'projection'):
                first_layer = None
                for module in model.decoder_adapter.projection.modules():
                    if isinstance(module, torch.nn.Linear):
                        first_layer = module
                        break
                
                if first_layer is not None:
                    weight_mean = first_layer.weight.abs().mean().item()
                    weight_std = first_layer.weight.std().item()
                    components_found.append(
                        f"✅ decoder_adapter (L_global) "
                        f"(weight_mean={weight_mean:.6f}, weight_std={weight_std:.6f})"
                    )
                else:
                    components_missing.append("⚠️  decoder_adapter (L_global) - no Linear layers found")
            else:
                components_missing.append("⚠️  decoder_adapter (L_global) - no projection found")
        else:
            components_missing.append("❌ decoder_adapter (L_global) - NOT FOUND (but enabled in config!)")
    
    # ========================================
    # PRINT RESULTS
    # ========================================
    if components_found:
        print("\n📦 Components restored from checkpoint:")
        for comp in components_found:
            print(f"   {comp}")
    
    if components_missing:
        print("\n⚠️  Components NOT restored (or have issues):")
        for comp in components_missing:
            print(f"   {comp}")
    
    if not components_found and not components_missing:
        print("ℹ️  No custom components expected (all disabled in config)")
    
    print("="*80 + "\n")


def run_onevision_inference(config_path):
    """Main function to run inference with LLaVA-OneVision."""
    # Load configuration
    config = load_config(config_path)
    
    # Helper function to find checkpoint for inference
    def find_inference_checkpoint(training_output_dir, inference_config):
        """Find checkpoint based on inference configuration."""
        # Use custom checkpoint_dir if provided, otherwise use training output_dir
        checkpoint_dir = inference_config.get("checkpoint_dir") or training_output_dir
        selection_mode = inference_config.get("checkpoint_selection", "latest")
        
        if not os.path.exists(checkpoint_dir):
            print(f"⚠️  Checkpoint directory '{checkpoint_dir}' does not exist")
            return None
        
        if selection_mode == "latest":
            # Find the most recent checkpoint
            checkpoints = [d for d in os.listdir(checkpoint_dir) 
                          if d.startswith("checkpoint-") and os.path.isdir(os.path.join(checkpoint_dir, d))]
            if checkpoints:
                checkpoints.sort(key=lambda x: int(x.split("-")[1]))
                latest = checkpoints[-1]
                checkpoint_path = os.path.join(checkpoint_dir, latest)
                print(f"📍 Using latest checkpoint: {checkpoint_path}")
                return checkpoint_path
            
            raise FileNotFoundError(
                f"❌ No checkpoints found in '{checkpoint_dir}'. "
                "Inference requires a trained checkpoint—please run training or specify a checkpoint directory."
            )
        
        elif selection_mode == "best":
            # Look for trainer_state.json to find best checkpoint
            trainer_state_path = os.path.join(checkpoint_dir, "trainer_state.json")
            if os.path.exists(trainer_state_path):
                with open(trainer_state_path) as f:
                    trainer_state = json.load(f)
                    best_model_checkpoint = trainer_state.get("best_model_checkpoint")
                    if best_model_checkpoint and os.path.exists(best_model_checkpoint):
                        print(f"🏆 Using best checkpoint: {best_model_checkpoint}")
                        return best_model_checkpoint
            
            # FAIL if best checkpoint not found (as per user requirement)
            raise FileNotFoundError(
                f"❌ Best checkpoint not found!\n"
                f"   Checkpoint directory: {checkpoint_dir}\n"
                f"   trainer_state.json: {'found' if os.path.exists(trainer_state_path) else 'not found'}\n"
                f"   Either:\n"
                f"   1. Training hasn't completed with load_best_model_at_end=True\n"
                f"   2. Change checkpoint_selection to 'latest' or specific checkpoint name"
            )
        
        else:
            # Specific checkpoint name provided (e.g., "checkpoint-50")
            checkpoint_path = os.path.join(checkpoint_dir, selection_mode) if not os.path.isabs(selection_mode) else selection_mode
            if os.path.isdir(checkpoint_path):
                print(f"📌 Using specified checkpoint: {checkpoint_path}")
                return checkpoint_path
            
            print(f"⚠️  Checkpoint '{selection_mode}' not found in {checkpoint_dir}")
            return None
    
    # Get model path
    base_model_name = config["model"]["model_name_or_path"]
    training_output_dir = config["training"]["output_dir"]
    inference_config = config.get("inference", {})
    
    checkpoint_path = find_inference_checkpoint(training_output_dir, inference_config)
    
    model_name = base_model_name
    lora_checkpoint = None
    full_checkpoint_loaded = False

    if checkpoint_path and os.path.isdir(checkpoint_path):
        adapter_config_path = os.path.join(checkpoint_path, "adapter_config.json")
        adapter_config_default = os.path.join(checkpoint_path, "default", "adapter_config.json")
        has_lora_adapter = os.path.exists(adapter_config_path) or os.path.exists(adapter_config_default)
        has_full_weights = any(
            os.path.exists(os.path.join(checkpoint_path, fname))
            for fname in ["pytorch_model.bin", "pytorch_model.safetensors", "model.safetensors"]
        )

        if has_lora_adapter and not has_full_weights:
            lora_checkpoint = checkpoint_path
            print(f"🎯 Detected LoRA checkpoint")
        else:
            model_name = checkpoint_path
            print(f"🎯 Detected full model checkpoint")
            if has_full_weights:
                full_checkpoint_loaded = True
    else:
        raise FileNotFoundError(
            f"❌ Checkpoint path '{checkpoint_path}' is invalid or missing. "
            "Inference requires a trained checkpoint—please provide a valid checkpoint directory."
        )
    
    flamingo_config = config.get("flamingo", {})
    use_flamingo = flamingo_config.get("enable_flamingo_processing", False) and ENHANCED_MODEL_AVAILABLE
    
    # Check if custom multimodal loss is enabled (requires enhanced model for salience head, etc.)
    loss_config = config.get("loss", {})
    loss_type = loss_config.get('type', 'causal_lm')
    use_custom_loss = (loss_type == 'multimodal_summarization') and ENHANCED_MODEL_AVAILABLE
    
    # Use enhanced model if either flamingo or custom loss is enabled
    use_enhanced_model = (use_flamingo or use_custom_loss) and ENHANCED_MODEL_AVAILABLE
    
    # Load processor with clean config (always use base model for processor)
    processor = load_processor_with_clean_config(base_model_name, use_fast=False)
    
    if use_enhanced_model:
        components = []
        if use_flamingo:
            components.append("Flamingo")
        if use_custom_loss:
            components.append(f"Custom Loss ({loss_type})")
        print(f"Loading Enhanced LLaVA-OneVision model ({', '.join(components)}): {model_name}")
        if use_flamingo:
            print(f"Flamingo config - num_latents: {flamingo_config.get('num_latents', 64)}, max_images: {flamingo_config.get('max_images', config['data'].get('max_images', 5))}")
        try:
            # Use enhanced model with proper device placement
            # IMPORTANT: Use bfloat16 to match training dtype
            model = create_enhanced_model_from_config(
                config_path=config_path,
                device_map="auto",
                torch_dtype=torch.bfloat16,
                model_name_override=model_name,
                skip_reinitialization=full_checkpoint_loaded
            ).eval()
            print("✅ Enhanced model loaded successfully")
        except Exception as e:
            print(f"❌ Failed to load enhanced model: {e}")
            print("Falling back to standard LLaVA-OneVision model...")
            use_enhanced_model = False
    
    if not use_enhanced_model:
        print(f"Loading standard LLaVA-OneVision model: {model_name}")
        # Use bfloat16 to match training dtype
        model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            model_name, 
            torch_dtype=torch.bfloat16, 
            device_map="auto",
            low_cpu_mem_usage=True,
        ).eval()

    # Attach LoRA adapters if available
    if lora_checkpoint is not None:
        print(f"🔄 Loading LoRA adapters from {lora_checkpoint}")
        model = PeftModel.from_pretrained(
            model,
            lora_checkpoint,
            is_trainable=False,
        )
        model = model.eval()
        if hasattr(model, "merge_and_unload"):
            try:
                model = model.merge_and_unload()
                model = model.eval()
                print("✅ Merged LoRA adapters into base model for inference")
                
                # Verify which custom components were restored from checkpoint
                _verify_custom_components_loaded(model, config)
                
            except Exception as merge_error:
                print(f"⚠️  Could not merge LoRA adapters automatically: {merge_error}")
                print("    Proceeding with adapters active without merging.")
    
    # Set padding side
    processor.tokenizer.padding_side = "left"
    
    # Display enhanced model components status
    if use_flamingo and hasattr(model, '_flamingo_processing_enabled') and model._flamingo_processing_enabled:
        print("🎉 Flamingo components successfully integrated:")
        if hasattr(model, 'flamingo_processor'):
            print(f"   - Perceiver num_latents: {model.flamingo_processor.num_latents}")
            print(f"   - Max images: {model.flamingo_processor.max_images}")
            if hasattr(model, 'gated_attention_layers'):
                print(f"   - Gated attention layers: {sorted(list(model.gated_attention_layers))}")
            else:
                print(f"   - Gated attention layers: Not available")
        memory_stats = model.get_memory_usage()
        print(f"   - Flamingo overhead: {memory_stats.get('flamingo_overhead', 0):.2f}%")
    elif flamingo_config.get("enable_flamingo_processing", False):
        error_msg = (
            "❌ FLAMINGO PROCESSING REQUESTED BUT NOT AVAILABLE!\n"
            "   Please check:\n"
            "   1. Enhanced model import is working\n" 
            "   2. Flamingo components are properly initialized\n"
            "   3. No exceptions during model creation\n"
            "\nSet 'enable_flamingo_processing': false in config to use standard LLaVA-OneVision"
        )
        raise RuntimeError(error_msg)
    
    # Display custom loss components status
    if use_custom_loss:
        # Check VarDPP status (respecting both lambda > 0 AND enable flag)
        loss_config = config.get("loss", {})
        vardpp_config = loss_config.get("vardpp", {})
        vardpp_lambda = loss_config.get("lambda_vardpp", 0.0)
        vardpp_enable_flag = vardpp_config.get("enable", True)
        vardpp_expected = vardpp_lambda > 0 and vardpp_enable_flag
        
        if hasattr(model, 'salience_head') and model.salience_head is not None:
            print("🎉 Custom loss components successfully integrated:")
            print(f"   - Salience head: Available (for VarDPP image selection)")
        elif vardpp_expected:
            # VarDPP was expected but salience head not found
            error_msg = (
                "❌ CUSTOM LOSS WITH VARDPP REQUESTED BUT SALIENCE HEAD NOT AVAILABLE!\n"
                f"   Loss type: {loss_type}\n"
                f"   VarDPP config: enable={vardpp_enable_flag}, λ={vardpp_lambda}\n"
                "   Please check:\n"
                "   1. Enhanced model import is working\n" 
                "   2. Loss config is being passed correctly\n"
                "   3. lambda_vardpp > 0 AND vardpp.enable=true in config\n"
            )
            raise RuntimeError(error_msg)
        else:
            # VarDPP is disabled - no salience head expected
            if vardpp_lambda > 0:
                print(f"ℹ️  Custom loss mode (VarDPP disabled: enable=false, λ={vardpp_lambda})")
            else:
                print(f"ℹ️  Custom loss mode (VarDPP disabled: λ_vardpp=0)")
    
    print("Model loaded successfully!")
    print(f"Model device: {model.device}")
    
    # Run inference
    inference_on_dataset_onevision(model, processor, config)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference using LLaVA-OneVision model (with automatic flamingo support)")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH, help="Path to configuration file")
    args = parser.parse_args()
    
    # Check flamingo config status
    try:
        config = load_config(args.config)
        flamingo_config = config.get("flamingo", {})
        flamingo_enabled = flamingo_config.get("enable_flamingo_processing", False)
        
        loss_config = config.get("loss", {})
        loss_type = loss_config.get('type', 'causal_lm')
        custom_loss_enabled = (loss_type == 'multimodal_summarization')
        
        print(f"=== LLaVA OneVision Inference ===")
        print(f"Config file: {args.config}")
        print(f"Loss type: {loss_type}")
        print(f"Flamingo processing: {'enabled' if flamingo_enabled else 'disabled'}")
        if custom_loss_enabled:
            print(f"Custom loss: enabled (VarDPP image selection available)")
        if flamingo_enabled or custom_loss_enabled:
            print(f"Enhanced model available: {'yes' if ENHANCED_MODEL_AVAILABLE else 'no'}")
        print()
    except Exception as e:
        print(f"Warning: Could not read config file: {e}")
    
    run_onevision_inference(args.config)
