"""Application configuration for the PlanetIQ FastAPI backend."""
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or backend/.env."""

    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).resolve().parent.parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/planetiq"
    gee_project_id: str = ""
    gee_service_account_key: str = ""
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    model_dir: Path = Path(__file__).resolve().parent.parent / "models"
    nominatim_user_agent: str = "PlanetIQ-Environmental-Intelligence/1.0"
    waqi_token: str = ""
    openaq_api_key: str = ""

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins."""
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
