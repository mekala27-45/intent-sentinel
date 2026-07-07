"""FastAPI application: health, prediction, model info, Prometheus metrics.

The model is loaded once at startup (lifespan). If no trained model is present,
the app still starts but ``/predict`` returns 503 — the deployment is observable
and fails safe rather than crash-looping.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from intent_sentinel.config import get_config, get_settings
from intent_sentinel.logging_setup import configure_logging, get_logger
from intent_sentinel.serving.predictor import Predictor, load_predictor
from intent_sentinel.serving.schemas import HealthResponse, PredictionResponse, SessionFeatures

log = get_logger(__name__)

PREDICT_REQUESTS = Counter(
    "intent_predict_requests_total", "Prediction requests by outcome.", ["outcome"]
)
PREDICT_LATENCY = Histogram(
    "intent_predict_latency_seconds", "Latency of /predict handler in seconds."
)
PURCHASE_SCORE = Histogram(
    "intent_purchase_probability",
    "Distribution of predicted purchase probabilities (production drift signal).",
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    try:
        app.state.predictor = load_predictor(get_config())
        log.info("api.model_loaded", version=app.state.predictor.version)
    except FileNotFoundError as exc:
        app.state.predictor = None
        log.warning("api.model_missing", reason=str(exc))
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="IntentSentinel",
        version="0.1.0",
        summary="Predict online purchase intent from a browsing session.",
        lifespan=lifespan,
    )

    def _predictor() -> Predictor:
        predictor: Predictor | None = getattr(app.state, "predictor", None)
        if predictor is None:
            PREDICT_REQUESTS.labels(outcome="unavailable").inc()
            raise HTTPException(status_code=503, detail="Model not loaded. Train the model first.")
        return predictor

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/docs")

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health() -> HealthResponse:
        predictor: Predictor | None = getattr(app.state, "predictor", None)
        return HealthResponse(
            status="ok",
            model_loaded=predictor is not None,
            model_version=predictor.version if predictor else None,
        )

    @app.get("/metrics", tags=["ops"])
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/model/info", tags=["ops"])
    def model_info() -> dict[str, object]:
        predictor = _predictor()
        return {
            "version": predictor.version,
            "threshold": predictor.threshold,
            "features": predictor.feature_columns,
        }

    @app.post("/predict", response_model=PredictionResponse, tags=["inference"])
    def predict(session: SessionFeatures, request: Request) -> PredictionResponse:
        predictor = _predictor()
        start = time.perf_counter()
        proba, decision = predictor.predict(session.model_dump())
        PREDICT_LATENCY.observe(time.perf_counter() - start)
        PURCHASE_SCORE.observe(proba)
        PREDICT_REQUESTS.labels(outcome="purchase" if decision else "no_purchase").inc()
        log.info(
            "api.predict",
            probability=round(proba, 4),
            will_purchase=decision,
            client=request.client.host if request.client else None,
        )
        return PredictionResponse(
            purchase_probability=proba,
            will_purchase=decision,
            threshold=predictor.threshold,
            model_version=predictor.version,
        )

    return app


app = create_app()
