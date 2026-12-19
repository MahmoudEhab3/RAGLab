import logging

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from controllers import NLPController
from models import ResponseSignal
from models.ChunkModel import ChunkModel
from models.ProjectModel import ProjectModel
from routers.schemes.nlp import PushRequest, QueryRewriteRequest, SearchRequest

logger = logging.getLogger("uvicorn.error")

nlp_router = APIRouter(
    prefix="/api/v1/nlp",
    tags=["nlp"],
)


@nlp_router.post("/index/push/{project_id}")
async def index_project(request: Request, project_id: str, push_request: PushRequest):

    project_model = await ProjectModel.create_instance(
        db_client=request.app.state.db_client
    )

    chunk_model = await ChunkModel.create_instance(
        db_client=request.app.state.db_client
    )

    project = await project_model.get_project_or_create_one(project_id=project_id)

    if project.id is None:
        raise RuntimeError(f"Project {project_id} has no database ID")

    nlp_controller = NLPController(
        vectordb_client=request.app.state.vectordb_client,
        generation_client=request.app.state.generation_client,
        embedding_client=request.app.state.embedding_client,
        template_parser=request.app.state.template_parser,
        reranking_client=request.app.state.reranking_client,
        reranking_candidate_limit=request.app.state.reranking_candidate_limit,
        query_rewriter_client=request.app.state.query_rewriter_client,
    )

    page_no = 1
    inserted_items_count = 0
    idx = 0

    while True:
        page_chunks = await chunk_model.get_poject_chunks(
            project_id=project.id,
            page_no=page_no,
        )
        if not page_chunks:
            break

        chunks_ids = list(range(idx, idx + len(page_chunks)))
        idx += len(page_chunks)

        is_inserted = nlp_controller.index_into_vector_db(
            project=project,
            chunks=page_chunks,
            do_reset=push_request.do_reset and page_no == 1,
            chunks_ids=chunks_ids,
        )

        if not is_inserted:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"signal": ResponseSignal.INSERT_INTO_VECTORDB_ERROR.value},
            )

        inserted_items_count += len(page_chunks)
        page_no += 1

    return JSONResponse(
        content={
            "signal": ResponseSignal.INSERT_INTO_VECTORDB_SUCCESS.value,
            "inserted_items_count": inserted_items_count,
        }
    )


@nlp_router.get("/index/info/{project_id}")
async def get_project_index_info(request: Request, project_id: str):

    project_model = await ProjectModel.create_instance(
        db_client=request.app.state.db_client
    )

    project = await project_model.get_project_or_create_one(project_id=project_id)

    if project.id is None:
        raise RuntimeError(f"Project {project_id} has no database ID")

    nlp_controller = NLPController(
        vectordb_client=request.app.state.vectordb_client,
        generation_client=request.app.state.generation_client,
        embedding_client=request.app.state.embedding_client,
        template_parser=request.app.state.template_parser,
        reranking_client=request.app.state.reranking_client,
        reranking_candidate_limit=request.app.state.reranking_candidate_limit,
        query_rewriter_client=request.app.state.query_rewriter_client,
    )

    collection_info = nlp_controller.get_vector_db_collection_info(project=project)
    if collection_info is None:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"signal": ResponseSignal.VECTORDB_COLLECTION_NOT_FOUND.value},
        )

    return JSONResponse(
        content={
            "signal": ResponseSignal.VECTORDB_COLLECTION_RETRIEVED.value,
            "collection_info": collection_info,
        }
    )


@nlp_router.post("/index/search/{project_id}")
async def search_index(
    request: Request, project_id: str, search_request: SearchRequest
):

    project_model = await ProjectModel.create_instance(
        db_client=request.app.state.db_client
    )

    project = await project_model.get_project_or_create_one(project_id=project_id)

    if project.id is None:
        raise RuntimeError(f"Project {project_id} has no database ID")

    nlp_controller = NLPController(
        vectordb_client=request.app.state.vectordb_client,
        generation_client=request.app.state.generation_client,
        embedding_client=request.app.state.embedding_client,
        template_parser=request.app.state.template_parser,
        reranking_client=request.app.state.reranking_client,
        reranking_candidate_limit=request.app.state.reranking_candidate_limit,
        query_rewriter_client=request.app.state.query_rewriter_client,
    )

    results = nlp_controller.search_vector_db_collection(
        project=project,
        text=search_request.text,
        limit=search_request.limit,
        search_mode=search_request.search_mode,
    )

    if not results:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": ResponseSignal.VECTORDB_SEARCH_ERROR.value},
        )

    return JSONResponse(
        content={
            "signal": ResponseSignal.VECTORDB_SEARCH_SUCCESS.value,
            "results": [result.dict() for result in results],
        }
    )


@nlp_router.post("/query/rewrite")
async def rewrite_query(request: Request, rewrite_request: QueryRewriteRequest):
    nlp_controller = NLPController(
        vectordb_client=request.app.state.vectordb_client,
        generation_client=request.app.state.generation_client,
        embedding_client=request.app.state.embedding_client,
        template_parser=request.app.state.template_parser,
        reranking_client=request.app.state.reranking_client,
        reranking_candidate_limit=request.app.state.reranking_candidate_limit,
        query_rewriter_client=request.app.state.query_rewriter_client,
    )
    rewritten_query = nlp_controller.rewrite_query(rewrite_request.text)

    return JSONResponse(
        content={
            "query": rewrite_request.text,
            "rewritten_query": rewritten_query,
        }
    )


@nlp_router.post("/index/answer/{project_id}")
async def answer_rag(request: Request, project_id: str, search_request: SearchRequest):

    project_model = await ProjectModel.create_instance(
        db_client=request.app.state.db_client
    )

    project = await project_model.get_project_or_create_one(project_id=project_id)

    if project.id is None:
        raise RuntimeError(f"Project {project_id} has no database ID")

    nlp_controller = NLPController(
        vectordb_client=request.app.state.vectordb_client,
        generation_client=request.app.state.generation_client,
        embedding_client=request.app.state.embedding_client,
        template_parser=request.app.state.template_parser,
        reranking_client=request.app.state.reranking_client,
        reranking_candidate_limit=request.app.state.reranking_candidate_limit,
        query_rewriter_client=request.app.state.query_rewriter_client,
    )

    answer, full_prompt, chat_history = nlp_controller.answer_rag_question(
        project=project,
        query=search_request.text,
        limit=search_request.limit,
        search_mode=search_request.search_mode,
    )

    if not answer:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": ResponseSignal.RAG_ANSWER_ERROR.value},
        )

    return JSONResponse(
        content={
            "signal": ResponseSignal.RAG_ANSWER_SUCCESS.value,
            "answer": answer,
            "full_prompt": full_prompt,
            "chat_history": chat_history,
        }
    )
