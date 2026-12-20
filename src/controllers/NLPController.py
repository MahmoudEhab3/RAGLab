from fastapi.encoders import jsonable_encoder

from models.db_schemes import DataChunk, Project
from stores.llm.LLMEnums import DocumentTypeEnum
from stores.vectordb.vectorDBEnums import SearchModeEnum

from .BaseController import BaseController


class NLPController(BaseController):
    def __init__(
        self,
        vectordb_client,
        generation_client,
        embedding_client,
        template_parser,
        reranking_client=None,
        reranking_candidate_limit: int = 20,
        query_rewriter_client=None,
    ):
        super().__init__()

        self.vectordb_client = vectordb_client
        self.generation_client = generation_client
        self.embedding_client = embedding_client
        self.template_parser = template_parser
        self.reranking_client = reranking_client
        self.reranking_candidate_limit = reranking_candidate_limit
        self.query_rewriter_client = query_rewriter_client

    def create_collection_name(self, project_id: str):
        return f"collection_{project_id}".strip()

    def reset_vector_db_collection(self, project: Project):
        collection_name = self.create_collection_name(project_id=project.project_id)
        return self.vectordb_client.delete_collection(collection_name=collection_name)

    def get_vector_db_collection_info(self, project: Project):
        collection_name = self.create_collection_name(project_id=project.project_id)
        collection_info = self.vectordb_client.get_collection_info(
            collection_name=collection_name
        )
        if collection_info is None:
            return None

        return jsonable_encoder(collection_info)

    def rewrite_query(
        self, query: str, history: list[tuple[str, str]] | None = None
    ) -> str:
        if self.query_rewriter_client is None:
            return query

        system_prompt = self.template_parser.get("query_rewriter", "system_prompt")
        user_prompt = self.template_parser.get(
            "query_rewriter", "user_prompt", {"query": query}
        )
        if not system_prompt or not user_prompt:
            raise RuntimeError("Query rewriter prompt templates are unavailable")

        chat_history = [
            self.query_rewriter_client.construct_prompt(
                prompt=system_prompt,
                role=self.query_rewriter_client.enums.SYSTEM.value,
            )
        ]
        for role, content in (history or [])[-2:]:
            history_role = getattr(self.query_rewriter_client.enums, role.upper()).value
            chat_history.append(
                self.query_rewriter_client.construct_prompt(
                    prompt=content,
                    role=history_role,
                )
            )
        rewritten_query = self.query_rewriter_client.generate_text(
            prompt=user_prompt, chat_history=chat_history
        )
        if not rewritten_query or not rewritten_query.strip():
            raise RuntimeError("Query rewriter returned an empty result")

        return rewritten_query.strip()

    def index_into_vector_db(
        self,
        project: Project,
        chunks: list[DataChunk],
        chunks_ids: list[int],
        do_reset: bool | None = False,
    ):

        # step1: get collection name
        collection_name = self.create_collection_name(project_id=project.project_id)

        # step2: manage items
        texts = [c.chunks for c in chunks]
        metadata = [c.chunk_metadata for c in chunks]
        vectors = [
            self.embedding_client.embed_text(
                text=text, document_type=DocumentTypeEnum.DOCUMENT.value
            )
            for text in texts
        ]
        if any(not vector for vector in vectors):
            return False

        # step3: create collection if not exists
        _ = self.vectordb_client.create_collection(
            collection_name=collection_name,
            embedding_size=self.embedding_client.embedding_size,
            do_reset=do_reset,
        )

        # step4: insert into vector db
        is_inserted = self.vectordb_client.insert_many(
            collection_name=collection_name,
            texts=texts,
            metadata=metadata,
            vectors=vectors,
            record_ids=chunks_ids,
        )

        return is_inserted

    def search_vector_db_collection(
        self,
        project: Project,
        text: str,
        limit: int = 10,
        search_mode: SearchModeEnum = SearchModeEnum.VECTOR,
        rerank: bool = False,
        rewrite: bool = False,
        history: list[tuple[str, str]] | None = None,
    ):

        query = self.rewrite_query(text, history) if rewrite else text

        # step1: get collection name
        collection_name = self.create_collection_name(project_id=project.project_id)
        retrieval_limit = limit
        if rerank and self.reranking_client is not None:
            retrieval_limit = max(limit, self.reranking_candidate_limit)

        if search_mode == SearchModeEnum.BM25:
            results = self.vectordb_client.search_by_text(
                collection_name=collection_name, text=query, limit=retrieval_limit
            )
        else:
            vector = self.embedding_client.embed_text(
                text=query, document_type=DocumentTypeEnum.QUERY.value
            )
            if not vector:
                return False

            if search_mode == SearchModeEnum.HYBRID:
                results = self.vectordb_client.search_hybrid(
                    collection_name=collection_name,
                    text=query,
                    vector=vector,
                    limit=retrieval_limit,
                )
            else:
                results = self.vectordb_client.search_by_vector(
                    collection_name=collection_name,
                    vector=vector,
                    limit=retrieval_limit,
                )

        if results is None:
            return False

        if self.reranking_client is not None and rerank and len(results) > 0:
            scores = self.reranking_client.rerank(
                query=query, documents=[result.text for result in results]
            )
            if scores is None or len(scores) != len(results):
                raise RuntimeError("Reranking provider returned invalid results")
            results = [
                type(result)(score=scores[index], text=result.text)
                for index, result in sorted(
                    enumerate(results), key=lambda item: scores[item[0]], reverse=True
                )
            ]

        results = results[:limit]
        return results

    def answer_rag_question(
        self,
        project: Project,
        query: str,
        limit: int = 10,
        search_mode: SearchModeEnum = SearchModeEnum.VECTOR,
        history: list[tuple[str, str]] | None = None,
        rewrite: bool = False,
        rerank: bool = False,
    ):

        answer, full_prompt, chat_history = None, None, None

        rewritten_query = self.rewrite_query(query, history) if rewrite else query
        retrieved_documents = self.search_vector_db_collection(
            project=project,
            text=rewritten_query,
            limit=limit,
            search_mode=search_mode,
            rerank=rerank,
        )

        if not retrieved_documents or len(retrieved_documents) == 0:
            return answer, full_prompt, chat_history

        # step2: Construct LLM prompt
        system_prompt = self.template_parser.get("rag", "system_prompt")

        documents_prompts = "\n".join(
            [
                self.template_parser.get(
                    "rag",
                    "document_prompt",
                    {
                        "doc_num": idx + 1,
                        "chunk_text": doc.text,
                    },
                )
                for idx, doc in enumerate(retrieved_documents)
            ]
        )

        footer_prompt = self.template_parser.get(
            "rag",
            "footer_prompt",
            {
                "query": rewritten_query,
            },
        )

        # step3: Construct Generation Client Prompts
        chat_history = [
            self.generation_client.construct_prompt(
                prompt=system_prompt,
                role=self.generation_client.enums.SYSTEM.value,
            )
        ]

        full_prompt = f"{documents_prompts}\n\n{footer_prompt}"

        # step4: Retrieve the Answer
        answer = self.generation_client.generate_text(
            prompt=full_prompt, chat_history=chat_history
        )

        return answer, full_prompt, chat_history
