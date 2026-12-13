from contextlib import asynccontextmanager

from fastapi import FastAPI

from .db import init_db
from .routers import documents


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="Research Intelligence Platform", version="0.1.0", lifespan=lifespan)
app.include_router(documents.router)


@app.get("/health")
def health():
    return {"status": "ok"}
