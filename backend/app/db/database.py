"""PostgreSQL + PostGIS database engine, session management, and health checks."""
from collections.abc import Generator
from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from app.config import settings


class Base(DeclarativeBase):
    """Declarative base for PostGIS ORM models."""


engine = create_engine(
    settings.sqlalchemy_database_url,
    pool_pre_ping=True,
    connect_args={"connect_timeout": 5},
    future=True,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    """Yield a SQLAlchemy session for FastAPI dependency injection."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.rollback()
        db.close()


def check_db_health() -> tuple[bool, str]:
    """Check PostgreSQL connectivity and PostGIS extension availability."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            version = conn.execute(text("SELECT PostGIS_Version()")).scalar()
            return True, f"PostgreSQL + PostGIS ({version})"
    except Exception as exc:  # noqa: BLE001
        return False, (
            f"PostgreSQL + PostGIS unavailable ({exc}). "
            "Install PostgreSQL with PostGIS, create database 'planetiq', "
            "and configure DATABASE_URL in backend/.env."
        )


_schema_initialized = False


def init_postgis_schema() -> tuple[bool, str]:
    """Enable PostGIS extension and create spatial tables once per process."""
    global _schema_initialized
    if _schema_initialized:
        return True, "PostGIS schema initialized"
    try:
        from app.db import models  # noqa: F401

        with engine.connect() as conn:
            obs_cols = {
                row[0]
                for row in conn.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name = 'observations'"
                    )
                )
            }
            loc_exists = conn.execute(text("SELECT to_regclass('public.locations')")).scalar()
        required_cols = {"tree_ratio_pct", "water_ratio_pct", "built_ratio_pct", "air_temp_c", "rainfall_mm"}
        if loc_exists and required_cols.issubset(obs_cols):
            _schema_initialized = True
            return True, "PostGIS schema initialized"

        with engine.begin() as conn:
            conn.execute(text("SET LOCAL lock_timeout = '3000ms'"))
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))
        Base.metadata.create_all(bind=engine)
        with engine.begin() as conn:
            conn.execute(text("SET LOCAL lock_timeout = '3000ms'"))
            for col in required_cols:
                if col not in obs_cols:
                    conn.execute(text(f"ALTER TABLE observations ADD COLUMN IF NOT EXISTS {col} DOUBLE PRECISION DEFAULT 0.0"))
        _schema_initialized = True
        return True, "PostGIS schema initialized"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)
