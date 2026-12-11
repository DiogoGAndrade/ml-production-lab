"""FastAPI application. No authentication: bind it to localhost."""

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from threadpoolctl import threadpool_limits

from ml_production_lab import __version__, inference
from ml_production_lab.api.schemas import (
    Batch,
    BatchResponse,
    Reading,
    SingleResponse,
)
from ml_production_lab.config import Paths
from ml_production_lab.monitoring.store import PredictionLog
from ml_production_lab.monitoring.summary import build_summary
from ml_production_lab.registry import Registry

MAX_BODY_BYTES = 2 * 1024 * 1024
NOTE = (
    "Estimate from a model trained on synthetic data. "
    "It is not a real-world probability of machine failure."
)
ERROR_KINDS = {
    "missing": "missing_value",
    "greater_than_equal": "out_of_range",
    "less_than_equal": "out_of_range",
    "finite_number": "out_of_range",
    "literal_error": "unknown_category",
    "extra_forbidden": "schema_change",
    "json_invalid": "malformed",
    "too_long": "batch_size",
    "too_short": "batch_size",
}

logger = logging.getLogger("mlpl.api")
logger.setLevel(logging.INFO)


def log_event(event: str, **fields) -> None:
    logger.info(json.dumps({"event": event, **fields}))


def describe_error(error: dict) -> dict:
    """Field, kind and message only. The offending input is never echoed."""
    location = [str(part) for part in error["loc"][1:]]
    if error["type"] == "json_invalid":
        location = []
    if error["type"] != "missing" and "input" in error and error["input"] is None:
        kind = "missing_value"
    else:
        kind = ERROR_KINDS.get(error["type"], "wrong_type")
    return {"field": ".".join(location) or "body", "kind": kind, "message": error["msg"]}


def create_app(paths: Paths | None = None) -> FastAPI:
    paths = paths or Paths.from_environment()
    registry = Registry(paths.db, paths.models)
    service = inference.ModelService(registry)
    log = PredictionLog(paths.db)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # One thread per prediction: small inputs gain nothing from OpenMP fan-out.
        with threadpool_limits(limits=1):
            try:
                log_event("model_loaded", model_id=service.current().model_id)
            except inference.ModelUnavailable as error:
                log_event("model_unavailable", reason=str(error))
            yield
            log.close()
            registry.close()

    app = FastAPI(
        title="ML Production Lab",
        description="From model development to production monitoring. " + NOTE,
        version=__version__,
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = uuid.uuid4().hex
        request.state.request_id = request_id
        request.state.log_fields = {}
        started = time.perf_counter()
        length = request.headers.get("content-length", "")
        if request.method == "POST" and not length.isdigit():
            response = JSONResponse({"request_id": request_id, "detail": "length required"}, 411)
        elif length.isdigit() and int(length) > MAX_BODY_BYTES:
            response = JSONResponse({"request_id": request_id, "detail": "body too large"}, 413)
        else:
            try:
                response = await call_next(request)
            except Exception as error:  # keep the contract: JSON with a request id
                log_event("unhandled_error", request_id=request_id, error=type(error).__name__)
                response = JSONResponse({"request_id": request_id, "detail": "internal error"}, 500)
        response.headers["X-Request-ID"] = request_id
        log_event(
            "request",
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration_ms=round(1000 * (time.perf_counter() - started), 2),
            **request.state.log_fields,
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        errors = [describe_error(item) for item in error.errors()]
        log.record_rejection(request.url.path, [item["kind"] for item in errors])
        return JSONResponse(
            {"request_id": request.state.request_id, "errors": errors[:50]}, status_code=422
        )

    @app.exception_handler(inference.ModelUnavailable)
    async def unavailable(request: Request, error: inference.ModelUnavailable):
        return JSONResponse(
            {"request_id": request.state.request_id, "detail": str(error)}, status_code=503
        )

    def predict_rows(request: Request, readings: list[Reading]):
        model = service.current()
        rows = pd.DataFrame([reading.model_dump() for reading in readings])
        probabilities = inference.score(model, rows)
        warnings = inference.range_warnings(model, rows)
        log.record(request.state.request_id, model.model_id, rows, probabilities, model.threshold)
        request.state.log_fields = {"model_id": model.model_id, "items": len(rows)}
        items = [
            {
                "risk_estimate": float(p),
                "classification": "alert" if p >= model.threshold else "no_alert",
                "warnings": notes,
            }
            for p, notes in zip(probabilities, warnings, strict=True)
        ]
        return model, items

    @app.get("/v1/health")
    def health():
        return {"status": "ok", "version": __version__}

    @app.get("/v1/ready")
    def ready():
        try:
            model = service.current()
        except inference.ModelUnavailable as error:
            return JSONResponse({"status": "not_ready", "reason": str(error)}, status_code=503)
        return {"status": "ready", "model_version": model.model_id}

    @app.get("/v1/model")
    def model_metadata():
        model = service.current()
        metadata = model.record.metadata
        return {
            "model_version": model.model_id,
            "registered_at": model.record.created_at,
            "decision_threshold": model.threshold,
            "artifact_sha256": model.record.artifact_sha256,
            "training_ranges": model.artifact["training_ranges"],
            **{k: v for k, v in metadata.items() if k != "threshold"},
            "note": NOTE,
        }

    @app.post("/v1/predictions", response_model=SingleResponse)
    def predict(reading: Reading, request: Request):
        model, items = predict_rows(request, [reading])
        return {
            "request_id": request.state.request_id,
            "model_version": model.model_id,
            "decision_threshold": model.threshold,
            "note": NOTE,
            **items[0],
        }

    @app.post("/v1/predictions/batch", response_model=BatchResponse)
    def predict_batch(batch: Batch, request: Request):
        model, items = predict_rows(request, batch.records)
        return {
            "request_id": request.state.request_id,
            "model_version": model.model_id,
            "decision_threshold": model.threshold,
            "count": len(items),
            "predictions": [{"index": i, **item} for i, item in enumerate(items)],
            "note": NOTE,
        }

    @app.get("/v1/monitoring/summary")
    def monitoring_summary(window: int = Query(2000, ge=1, le=20000)):
        model = service.current()
        return build_summary(
            log,
            model.model_id,
            model.artifact,
            baseline=model.record.metadata["validation_metrics"],
            criteria=paths.config("monitoring"),
            size=window,
        )

    return app
