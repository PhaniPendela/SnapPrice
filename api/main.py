"""SnapPrice API — Phase 6.

FastAPI app exposing POST /estimate. Loads the pipeline and SHAP
explainer once at startup so request-time is inference only (<100ms).
See PLAN.md Phase 6.
"""
