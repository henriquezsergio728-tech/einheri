from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Response
from starlette import status

from valhalla_ai.api.schemas import (
    KnowledgeCollectionCreateRequest,
    KnowledgeCollectionListResponse,
    KnowledgeCollectionResponse,
    KnowledgeIndexRequest,
    KnowledgeIndexResponse,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
    KnowledgeSearchResult,
    KnowledgeStatusResponse,
)
from valhalla_ai.knowledge.models import Collection
from valhalla_ai.knowledge.service import KnowledgeService

router = APIRouter(prefix="/v1/knowledge")


async def get_knowledge_service_dependency() -> KnowledgeService:
    raise RuntimeError("knowledge service dependency was not configured")


@router.post("/collections", response_model=KnowledgeCollectionResponse)
async def create_collection(
    body: KnowledgeCollectionCreateRequest,
    service: Annotated[KnowledgeService, Depends(get_knowledge_service_dependency)],
) -> KnowledgeCollectionResponse:
    return _collection_response(service.create_collection(body.name, body.description))


@router.get("/collections", response_model=KnowledgeCollectionListResponse)
async def collections(
    service: Annotated[KnowledgeService, Depends(get_knowledge_service_dependency)],
) -> KnowledgeCollectionListResponse:
    return KnowledgeCollectionListResponse(
        collections=[_collection_response(item) for item in service.list_collections()]
    )


@router.get("/collections/{collection}", response_model=KnowledgeCollectionResponse)
async def get_collection(
    collection: str,
    service: Annotated[KnowledgeService, Depends(get_knowledge_service_dependency)],
) -> KnowledgeCollectionResponse:
    return _collection_response(service.get_collection(collection))


@router.delete("/collections/{collection}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_collection(
    collection: str,
    service: Annotated[KnowledgeService, Depends(get_knowledge_service_dependency)],
) -> Response:
    service.delete_collection(collection)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/collections/{collection}/index", response_model=KnowledgeIndexResponse)
async def index_collection(
    collection: str,
    body: KnowledgeIndexRequest,
    service: Annotated[KnowledgeService, Depends(get_knowledge_service_dependency)],
) -> KnowledgeIndexResponse:
    return KnowledgeIndexResponse.model_validate(await service.index_path(collection, body.path))


@router.get("/collections/{collection}/status", response_model=KnowledgeStatusResponse)
async def collection_status(
    collection: str,
    service: Annotated[KnowledgeService, Depends(get_knowledge_service_dependency)],
) -> KnowledgeStatusResponse:
    return KnowledgeStatusResponse.model_validate(service.status(collection))


@router.post("/search", response_model=KnowledgeSearchResponse)
async def search(
    body: KnowledgeSearchRequest,
    service: Annotated[KnowledgeService, Depends(get_knowledge_service_dependency)],
) -> KnowledgeSearchResponse:
    collection = service.get_collection(body.collection)
    results = await service.search(
        body.collection,
        body.query,
        top_k=body.top_k,
        mode=body.mode,
    )
    return KnowledgeSearchResponse(
        collection_id=collection.collection_id,
        collection=collection.name,
        query=body.query,
        mode=body.mode,
        results=[KnowledgeSearchResult.model_validate(result.__dict__) for result in results],
    )


def _collection_response(collection: Collection) -> KnowledgeCollectionResponse:
    return KnowledgeCollectionResponse(
        collection_id=collection.collection_id,
        name=collection.name,
        description=collection.description,
        created_at=collection.created_at,
        updated_at=collection.updated_at,
    )
