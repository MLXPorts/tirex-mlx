#!/usr/bin/env python
"""
Example: How to use xLSTMRunner

This shows the simplest way to load and run xLSTM models.
"""

from xlstm_metal import xLSTMRunner
from transformers import AutoTokenizer

# ============================================================================
# STEP 1: Load the model
# ============================================================================

# Option A: From local directory
runner = xLSTMRunner("xlstm_7b_model")

# Option B: From HuggingFace Hub (uncomment to use)
# runner = xLSTMRunner.from_pretrained("NX-AI/xLSTM-7b")

# ============================================================================
# STEP 2: Load tokenizer
# ============================================================================

tokenizer = AutoTokenizer.from_pretrained("xlstm_7b_model")

# ============================================================================
# STEP 3: Generate text
# ============================================================================

prompt = "The capital of France is"

# Tokenize
inputs = tokenizer(prompt, return_tensors="np")
input_ids = inputs["input_ids"][0].tolist()

# Generate
output_ids = runner.generate(
    input_ids,
    max_tokens=20,
    temperature=0.8
)

# Decode
output_text = tokenizer.decode(output_ids, skip_special_tokens=True)

print(f"Prompt: {prompt}")
print(f"Output: {output_text}")
