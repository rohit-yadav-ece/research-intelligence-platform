# Research Intelligence Platform

Multimodal RAG and claim verification over AI/ML research papers (arXiv).
Status: Phase 1-2 done (backend, database, upload, dedupe, versioning). Later phases are not built yet.

## Setup (Windows, Anaconda Prompt)

    cd path\to\research-intel
    conda activate researchrag
    pip install -r requirements.txt
    copy .env.example .env

## Run the tests

    python -m pytest -q

## Run the API

    uvicorn app.main:app --reload

Open http://127.0.0.1:8000/docs to try the endpoints.

## Load real papers

    python scripts/download_papers.py
    python scripts/upload_folder.py     (API must be running in another window)

## Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | /health | liveness check |
| POST | /documents | upload one or more PDFs (field name: files) |
| GET | /documents | list documents |
| GET | /documents/{id} | one document's metadata and status |
| GET | /documents/{id}/file | download the original PDF |
