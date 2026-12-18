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
    from app.services.confusables.service import seed_confusables

    _ensure_storage_dirs()
    target = engine or _engine
    Base.metadata.create_all(bind=target)
    if target.dialect.name == "sqlite":
        with target.begin() as conn:
            cue_cols = {
                row[1]
                for row in conn.exec_driver_sql("PRAGMA table_info(subtitle_cues)").fetchall()
            }
            if cue_cols:
                for col_name, col_ddl in (
                    ("cue_type", "VARCHAR(32) NOT NULL DEFAULT 'dialogue'"),
                    ("learner_text", "TEXT"),
                    ("speaker_name", "VARCHAR(128)"),
                    ("speaker_cluster", "VARCHAR(64)"),
                    ("speaker_attribution", "VARCHAR(32) NOT NULL DEFAULT 'unavailable'"),
                    ("is_offscreen", "BOOLEAN NOT NULL DEFAULT 0"),
                    ("has_continuation", "BOOLEAN NOT NULL DEFAULT 0"),
                    ("ass_metadata", "JSON"),
                ):
                    if col_name not in cue_cols:
                        conn.exec_driver_sql(
                            f"ALTER TABLE subtitle_cues ADD COLUMN {col_name} {col_ddl}"
                        )

            utt_cols = {
                row[1]
                for row in conn.exec_driver_sql("PRAGMA table_info(utterances)").fetchall()
            }
            if utt_cols:
                for col_name, col_ddl in (
                    ("grammar_matches", "JSON NOT NULL DEFAULT '[]'"),
                    ("cue_type", "VARCHAR(32) NOT NULL DEFAULT 'dialogue'"),
                    ("learner_text", "TEXT"),
                    ("speaker_name", "VARCHAR(128)"),
                    ("speaker_cluster", "VARCHAR(64)"),
                    ("speaker_attribution", "VARCHAR(32) NOT NULL DEFAULT 'unavailable'"),
                    ("is_offscreen", "BOOLEAN NOT NULL DEFAULT 0"),
                ):
                    if col_name not in utt_cols:
                        conn.exec_driver_sql(
                            f"ALTER TABLE utterances ADD COLUMN {col_name} {col_ddl}"
                        )

            ep_cols = {
                row[1]
                for row in conn.exec_driver_sql("PRAGMA table_info(episodes)").fetchall()
            }
            if ep_cols:
                if "segmentation_version" not in ep_cols:
                    conn.exec_driver_sql(
                        "ALTER TABLE episodes ADD COLUMN segmentation_version VARCHAR(32) NOT NULL DEFAULT 'seg_v1'"
                    )
                if "segmentation_hash" not in ep_cols:
                    conn.exec_driver_sql(
                        "ALTER TABLE episodes ADD COLUMN segmentation_hash VARCHAR(64)"
                    )
                if "sequence_status" not in ep_cols:
                    conn.exec_driver_sql(
                        "ALTER TABLE episodes ADD COLUMN sequence_status VARCHAR(32) NOT NULL DEFAULT 'pending'"
                    )

            settings_cols = {
                row[1]
                for row in conn.exec_driver_sql("PRAGMA table_info(user_settings)").fetchall()
            }
            if settings_cols and "auto_llm_below_level_single_token" not in settings_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE user_settings ADD COLUMN auto_llm_below_level_single_token BOOLEAN NOT NULL DEFAULT 0"
                )

    with Session(target) as seed_session:
        seed_confusables(seed_session)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
