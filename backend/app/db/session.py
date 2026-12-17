from collections.abc import Generator
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.db.base import Base


def _configure_sqlite_fk(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def create_db_engine(database_url: str) -> Engine:
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    engine = create_engine(database_url, connect_args=connect_args, future=True)
    if database_url.startswith("sqlite"):
        event.listen(engine, "connect", _configure_sqlite_fk)
    return engine


def _ensure_storage_dirs() -> None:
    settings = get_settings()
    settings.resolved_data_dir().mkdir(parents=True, exist_ok=True)
    settings.resolved_upload_dir().mkdir(parents=True, exist_ok=True)
    db_url = settings.database_url
    if db_url.startswith("sqlite:///"):
        db_path = Path(db_url.removeprefix("sqlite:///"))
        db_path.parent.mkdir(parents=True, exist_ok=True)


_engine = create_db_engine(get_settings().database_url)
SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False, expire_on_commit=False)


def get_engine() -> Engine:
    return _engine


def init_db(engine: Engine | None = None) -> None:
    # Ensure models are imported before metadata creation
    import app.models.episode  # noqa: F401

    _ensure_storage_dirs()
    target = engine or _engine
    Base.metadata.create_all(bind=target)
    if target.dialect.name == "sqlite":
        with target.begin() as conn:
            cols = {
                row[1]
                for row in conn.exec_driver_sql("PRAGMA table_info(utterances)").fetchall()
            }
            if cols and "grammar_matches" not in cols:
                conn.exec_driver_sql(
                    "ALTER TABLE utterances ADD COLUMN grammar_matches JSON NOT NULL DEFAULT '[]'"
                )


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
