import json
import tempfile
from functools import lru_cache
import logging
from pathlib import Path

import boto3
import openai
from fastapi import FastAPI, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from langchain_text_splitters import RecursiveCharacterTextSplitter
from markitdown import MarkItDown
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger("uvicorn")
logger.setLevel(logging.DEBUG)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        extra="allow",
        env_file=".env",
        env_file_encoding="utf-8",
    )

    aws_region: str | None = "ap-southeast-1"
    aws_profile: str | None = "AIMLAccess-029930737630"


@lru_cache
def get_settings() -> Settings:
    return Settings()


app = FastAPI(title="S3 Vector Console")
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")

settings = get_settings()
session = boto3.Session(
    region_name=settings.aws_region, profile_name=settings.aws_profile
)
s3vectors = session.client("s3vectors")
bedrock = session.client("bedrock-runtime")

EMBEDDING_MODELS = {
    "amazon.titan-embed-text-v2:0": {"name": "Titan Text Embed v2", "dimensions": 1024},
    "cohere.embed-english-v3": {"name": "Cohere Embed English v3", "dimensions": 1024},
    "cohere.embed-multilingual-v3": {
        "name": "Cohere Embed Multilingual v3",
        "dimensions": 1024,
    },
}


class QueryRequest(BaseModel):
    bucket: str
    index: str
    model_id: str
    text: str
    top_k: int = 10


class ChunkRequest(BaseModel):
    text: str
    chunk_size: int = 1000
    chunk_overlap: int = 200


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.get("/api/buckets")
async def list_buckets():
    resp = s3vectors.list_vector_buckets()
    buckets = [b["vectorBucketName"] for b in resp.get("vectorBuckets", [])]
    return {"buckets": buckets}


@app.get("/api/indexes")
async def list_indexes(bucket: str):
    resp = s3vectors.list_indexes(vectorBucketName=bucket)
    indexes = [i["indexName"] for i in resp.get("indexes", [])]
    return {"indexes": indexes}


def get_embedding(model_id: str, text: str) -> list[float]:
    if model_id.startswith("openai:"):
        oai_model = model_id.removeprefix("openai:")
        resp = openai.OpenAI().embeddings.create(model=oai_model, input=text)
        return resp.data[0].embedding

    if model_id.startswith("amazon.titan"):
        body = json.dumps({"inputText": text})
        resp = bedrock.invoke_model(modelId=model_id, body=body)
        result = json.loads(resp["body"].read())
        return result["embedding"]

    if model_id.startswith("cohere."):
        body = json.dumps({"texts": [text], "input_type": "search_query"})
        resp = bedrock.invoke_model(modelId=model_id, body=body)
        result = json.loads(resp["body"].read())
        return result["embeddings"][0]

    raise ValueError(f"Unsupported model: {model_id}")


@app.post("/api/query")
async def query_vectors(req: QueryRequest):
    embedding = get_embedding(req.model_id, req.text)

    resp = s3vectors.query_vectors(
        vectorBucketName=req.bucket,
        indexName=req.index,
        queryVector={"float32": embedding},
        topK=req.top_k,
        returnMetadata=True,
    )

    results = []
    for v in resp.get("vectors", []):
        logger.info(v)
        results.append(
            {
                "key": v.get("key", ""),
                "distance": v.get("distance", 0),
                "metadata": v.get("metadata", {}),
            }
        )

    return {"results": results}


@app.post("/api/preview")
async def preview_document(file: UploadFile):
    suffix = Path(file.filename).suffix if file.filename else ""
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)
    try:
        md = MarkItDown()
        result = md.convert(str(tmp_path))
        return {"text": result.text_content}
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/chunks")
async def chunk_text(req: ChunkRequest):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=req.chunk_size,
        chunk_overlap=req.chunk_overlap,
    )
    chunks = splitter.split_text(req.text)
    return {"chunks": chunks}
