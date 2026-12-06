import os
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["USE_TORCH"] = "1"

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from transformers import VisionEncoderDecoderModel, ViTImageProcessor

try:
    from .tokenizer import CharacterTokenizer
except ImportError:
    from tokenizer import CharacterTokenizer


class TrOCRInferenceEngine:
    """
    High-performance inference engine for fine-tuned TrOCR ALPR models.
    Supports single-image and batched GPU inference directly on:
      - OpenCV BGR NumPy arrays (standard video frame crops)
      - PIL RGB Images
      - Image file paths (strings)
    """
    def __init__(self, model_path="model_checkpoint", device=None, use_fp16=True):
        if device is not None:
            self.device = torch.device(device) if isinstance(device, str) else device
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.tokenizer = CharacterTokenizer()
        
        if not os.path.exists(model_path):
            candidate = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), model_path)
            if os.path.exists(candidate):
                model_path = candidate
            else:
                raise FileNotFoundError(f"TrOCR checkpoint directory not found at: {model_path}")

        # Prefer local preprocessor config for 100% offline execution
        if os.path.exists(os.path.join(model_path, "preprocessor_config.json")):
            self.image_processor = ViTImageProcessor.from_pretrained(model_path)
        else:
            self.image_processor = ViTImageProcessor.from_pretrained("microsoft/trocr-small-printed")

        self.model = VisionEncoderDecoderModel.from_pretrained(model_path)

        # Enable FP16 on CUDA and Apple Silicon MPS for faster inference and lower memory bandwidth
        self.use_fp16 = bool(use_fp16 and self.device.type in ("cuda", "mps"))
        if self.use_fp16:
            self.model.half()

        self.model.to(self.device)
        self.model.eval()
        self.model.config.use_cache = True
        if hasattr(self.model, "decoder") and hasattr(self.model.decoder, "config"):
            self.model.decoder.config.use_cache = True

    def _prepare_image(self, img_input):
        if isinstance(img_input, str):
            return Image.open(img_input).convert("RGB")
        elif isinstance(img_input, np.ndarray):
            # OpenCV frames are default BGR; convert to RGB PIL Image
            if len(img_input.shape) == 3 and img_input.shape[2] == 3:
                return Image.fromarray(img_input[:, :, ::-1])
            return Image.fromarray(img_input).convert("RGB")
        elif isinstance(img_input, Image.Image):
            return img_input.convert("RGB")
        else:
            raise ValueError(f"Unsupported image type: {type(img_input)}. Expected ndarray, PIL Image, or str path.")

    def _preprocess_batch(self, image_inputs) -> torch.Tensor:
        """Keep exact ViTImageProcessor resampling parity with training while feeding device/dtype."""
        pil_images = [self._prepare_image(img) for img in image_inputs]
        pixel_values = self.image_processor(images=pil_images, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(self.device, non_blocking=(self.device.type == "cuda"))
        if self.use_fp16:
            pixel_values = pixel_values.half()
        return pixel_values

    def _decode_outputs(self, outputs, batch_size: int):
        """Vectorized GPU softmax + single CPU transfer for decoded strings and token confidences."""
        if not outputs.scores:
            return [("", 0.0, []) for _ in range(batch_size)]

        scores = torch.stack(outputs.scores, dim=1)  # (B, S, vocab)
        probs = F.softmax(scores.float(), dim=-1)
        seq = outputs.sequences[:, 1 : 1 + scores.shape[1]]  # (B, S)
        token_probs = probs.gather(-1, seq.unsqueeze(-1)).squeeze(-1)

        seq_rows = seq.tolist()
        prob_rows = token_probs.tolist()
        eos_id = self.tokenizer.eos_token_id
        skip_ids = (self.tokenizer.pad_token_id, self.tokenizer.bos_token_id)

        batch_results = []
        for b in range(batch_size):
            tokens = seq_rows[b]
            tok_probs = prob_rows[b]
            pred_text = self.tokenizer.decode(tokens)
            char_confs = []
            for tok_id, p in zip(tokens, tok_probs):
                if tok_id == eos_id:
                    break
                if tok_id not in skip_ids:
                    char_confs.append(round(p, 4))
            avg_conf = round(sum(char_confs) / len(char_confs), 4) if char_confs else 0.0
            batch_results.append((pred_text, avg_conf, char_confs))
        return batch_results

    def predict(self, image_input):
        """
        Runs single-image OCR inference.

        Args:
            image_input: OpenCV BGR ndarray, PIL Image, or file path str.

        Returns:
            predicted_string (str): Clean license plate characters (e.g. 'MH12AB1234')
            avg_confidence (float): Mean confidence across predicted characters
            char_confidences (list of float): Softmax probability per character position
        """
        return self.predict_batch([image_input])[0]

    def predict_batch(self, image_inputs):
        """
        Runs batched GPU inference across multiple plate crops in a single forward pass.
        Ideal for Stage 6/7 processing of vehicle tracks (up to 15 top-K crops).

        Args:
            image_inputs (list): List of OpenCV BGR ndarrays, PIL Images, or file paths.

        Returns:
            list of tuple: [(predicted_string, avg_confidence, char_confidences), ...]
        """
        if not image_inputs:
            return []

        pixel_values = self._preprocess_batch(image_inputs)

        with torch.inference_mode():
            outputs = self.model.generate(
                pixel_values,
                max_length=12,
                num_beams=1,
                use_cache=True,
                output_scores=True,
                return_dict_in_generate=True
            )

        return self._decode_outputs(outputs, pixel_values.shape[0])
