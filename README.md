# PlanetIQ — AI-Powered Global Environmental Intelligence System

**Understand Our Planet. Predict Its Future. Protect Its Environment.**

## 100% Free Technology Stack
- **Frontend:** React + TypeScript + Vite + MapLibre GL JS + OpenStreetMap (OpenFreeMap / Nominatim / Overpass)
- **Satellite & Atmospheric Data:** Google Earth Engine (`Sentinel-2`, `Landsat 8/9`, `Sentinel-5P TROPOMI`)
- **Geospatial & Spectral Processing:** Python, GeoPandas, Rasterio, Shapely, NumPy (`NDVI`, `EVI`, `NDWI`, `MNDWI`, `LST`)
- **Machine Learning:** scikit-learn (`RandomForestClassifier` / `RandomForestRegressor`) & `XGBoost`
- **Backend:** FastAPI + Uvicorn
- **Spatial Database:** PostgreSQL + PostGIS (SQLAlchemy + GeoAlchemy2 + psycopg)

## Local Setup

### 1. PostgreSQL + PostGIS
Install PostgreSQL with the PostGIS extension, then create the database:
```sh
createdb planetiq
psql -d planetiq -f backend/app/db/init_db.sql
```

### 2. Google Earth Engine (Free Research / Non-Commercial Project)
1. Register a free Google Earth Engine Cloud Project.
2. Copy `backend/.env.example` to `backend/.env` and set `DATABASE_URL` and `GEE_PROJECT_ID`.
3. Authenticate your local machine:
```sh
d:\planetIQ\backend\.venv\Scripts\earthengine.exe authenticate
```

### 3. Start Backend & Frontend
```sh
# Backend (FastAPI on port 8000)
d:\planetIQ\backend\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir d:\planetIQ\backend --port 8000

# Frontend (Vite on port 5173)
npm run dev
```
