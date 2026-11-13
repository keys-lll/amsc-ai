"""Cloud AI has been removed. Legacy imports fail locally without any API request."""
CLOUD_MODELS = ()

def _disabled(*args, **kwargs):
    raise RuntimeError("Cloud AI removed; use the local RK3588 Qwen service")

call_cloud_api = _disabled
generate_followup_cloud = _disabled
classify_reply_cloud = _disabled
answer_open_question_cloud = _disabled
generate_environmental_cloud = _disabled
