"""FastAPI application entrypoint for PlanetIQ."""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.db.database import init_postgis_schema
from app.routers.environment import router as environment_router
from app.routers.scientific import router as scientific_router
from app.services.gee_service import initialize_gee


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Attempt PostGIS schema & GEE initialization without failing startup if user hasn't configured them yet."""
    init_postgis_schema()
    initialize_gee()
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
