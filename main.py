"""FastAPI service for offline signature verification."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from inference import SignatureEnsemble

MAX_BYTES = 8 * 1024 * 1024
MAX_REFERENCES = 12

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("loading ensemble ...")
    state["model"] = SignatureEnsemble()
    print(f"ready on {state['model'].device}")
    yield
    state.clear()


app = FastAPI(
    title="Offline Signature Verification",
    description=(
        "Bias-aware CNN-Transformer ensemble (ResNet-18 + CvT-13) for "
        "writer-independent offline signature verification across Hindi, "
        "Bengali, and English scripts."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


async def read_upload(f: UploadFile) -> bytes:
    data = await f.read()
    if not data:
        raise HTTPException(400, f"{f.filename or 'file'} is empty")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"{f.filename} exceeds the 8 MB limit")
    return data


@app.get("/health")
async def health():
    m = state.get("model")
    if m is None:
        raise HTTPException(503, "model still loading")
    return {
        "status": "ok",
        "device": m.device,
        "threshold": round(m.threshold, 4),
        "fusion_weight_resnet18": m.w,
    }


@app.post("/verify")
async def verify(
    reference: UploadFile = File(..., description="Known genuine signature"),
    query: UploadFile = File(..., description="Signature to test"),
):
    """Compare one reference signature against one questioned signature."""
    ref = await read_upload(reference)
    qry = await read_upload(query)
    try:
        return state["model"].verify([ref], qry)
    except KeyError:
        raise HTTPException(503, "model still loading")
    except Exception as exc:
        raise HTTPException(422, f"could not process images: {exc}")


@app.post("/verify-multi")
async def verify_multi(
    references: list[UploadFile] = File(..., description="1-12 genuine references"),
    query: UploadFile = File(..., description="Signature to test"),
):
    """Compare several reference signatures against one questioned signature.

    More references give a more stable score, matching the thesis trial protocol.
    """
    if not 1 <= len(references) <= MAX_REFERENCES:
        raise HTTPException(400, f"provide between 1 and {MAX_REFERENCES} references")
    refs = [await read_upload(f) for f in references]
    qry = await read_upload(query)
    try:
        return state["model"].verify(refs, qry)
    except KeyError:
        raise HTTPException(503, "model still loading")
    except Exception as exc:
        raise HTTPException(422, f"could not process images: {exc}")


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def index():
    return FileResponse("static/index.html")
