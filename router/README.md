# Router reference implementation

Sanitized, standalone version of the production classifier + dispatcher.
Zero third-party dependencies (stdlib only); no fleet-specific imports.

- `classifier.py` — calls a small model on Lemonade/FLM (NPU) to classify
  each request into 8 classes. Fail-open; thinking-model output hardening
  (`<think>` stripping, truncated-JSON salvage, corrective retry).
- `dispatcher.py` — advisory (shadow) and enforcing modes; GPU-semaphore
  overflow gating via a pluggable interface with a stub implementation.
- `tests/` — pytest suite, no network required (HTTP is mocked).

Quick check:

```bash
cd router
python3 -m pytest tests/ -q
```

Live smoke against a running lemond (optional):

```bash
ROUTER_URL=http://127.0.0.1:13305/api/v1/chat/completions \
ROUTER_MODEL=user.<your-npu2-model> \
python3 -c "from classifier import classify_request; print(classify_request('What is 2+2?'))"
```
