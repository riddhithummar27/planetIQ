-- Run this script in PostgreSQL after installing PostgreSQL + PostGIS:
--   createdb planetiq
--   psql -d planetiq -f backend/app/db/init_db.sql

CREATE EXTENSION IF NOT EXISTS postgis;
