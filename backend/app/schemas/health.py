from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    app_env: str
    llm_provider: str
    llm_model: str
    database_ok: bool
