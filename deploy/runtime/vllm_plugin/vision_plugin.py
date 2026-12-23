def register():
    from vllm import ModelRegistry

    name = "PaddleXVisionBatchedPaddleOCRVLForConditionalGeneration"
    ModelRegistry.register_model(name, f"paddle_vision_batching:{name}")
