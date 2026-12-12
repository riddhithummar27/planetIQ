"""FastAPI application entrypoint for PlanetIQ."""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.db.database import init_postgis_schema
from app.routers.environment import router as environment_router
from app.routers.scientific import router as scientific_router


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Verify PostGIS schema on startup; Earth Engine initializes lazily on first satellite/health request."""
    init_postgis_schema()
    yield


app = FastAPI(
    title="PlanetIQ Environmental Intelligence API",
    version="1.0.0",
    description="Satellite-powered environmental analysis using Google Earth Engine, GeoPandas, Rasterio, Random Forest, XGBoost, and PostgreSQL + PostGIS.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_origin_regex=settings.cors_origin_regex or None,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(environment_router)
app.include_router(scientific_router)
