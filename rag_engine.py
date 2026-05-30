"""
rag_engine.py — Pipeline RAG (Retrieval-Augmented Generation).

Motor principal do chatbot que:
1. Recebe a pergunta do usuário
2. Busca os documentos mais relevantes no vector store
3. Constrói o prompt contextualizado
4. Envia para a LLM (real ou simulada)
5. Retorna a resposta gerada

Suporta dois modos de operação:
- Simulado: gera respostas baseadas nos documentos recuperados sem API externa
- Real: usa OpenAI ou Anthropic para geração via LLM
"""

from langchain_chroma import Chroma
from langchain_core.documents import Document

import config


class SimulatedLLM:
    """
    LLM simulada para protótipos sem dependência de API keys externas.

    Analisa os documentos recuperados pelo RAG e compõe uma resposta
    baseada no conteúdo encontrado, usando templates e lógica de
    extração de trechos relevantes.
    """

    def generate(self, query: str, context_docs: list[Document]) -> str:
        """
        Gera uma resposta simulada baseada nos documentos de contexto.

        Args:
            query: Pergunta original do usuário.
            context_docs: Documentos recuperados do vector store.

        Returns:
            Resposta formatada baseada no contexto.
        """
        if not context_docs:
            return config.NO_CONTEXT_RESPONSE

        # Monta a resposta combinando os trechos relevantes
        response_parts: list[str] = []
        sources: list[str] = []

        response_parts.append(
            "Com base nas informações da nossa base de conhecimento, "
            "segue a resposta para sua dúvida:\n"
        )

        for i, doc in enumerate(context_docs, 1):
            content = doc.page_content.strip()
            title = doc.metadata.get("title", f"Documento {i}")

            # Extrai trechos relevantes do documento
            relevant_excerpt = self._extract_relevant_excerpt(query, content)

            if relevant_excerpt:
                response_parts.append(f"📄 **{title}:**\n{relevant_excerpt}\n")
                sources.append(title)

        if len(response_parts) == 1:
            # Nenhum trecho relevante encontrado nos docs
            return config.NO_CONTEXT_RESPONSE

        # Adiciona rodapé com fontes
        response_parts.append("---")
        response_parts.append(
            "📋 *Fontes consultadas: " + ", ".join(sources) + "*"
        )
        response_parts.append(
            "\n💡 Para mais detalhes, consulte sua apólice ou "
            "ligue para 0800 123 4567."
        )

        return "\n".join(response_parts)

    @staticmethod
    def _extract_relevant_excerpt(query: str, content: str, max_lines: int = 15) -> str:
        """
        Extrai as linhas mais relevantes do conteúdo com base na query.

        Usa uma heurística simples de sobreposição de palavras para
        encontrar as seções mais relevantes do documento.

        Args:
            query: Pergunta do usuário.
            content: Conteúdo do documento.
            max_lines: Máximo de linhas no trecho extraído.

        Returns:
            Trecho relevante do documento.
        """
        query_words = set(query.lower().split())
        # Remove stopwords comuns do português
        stopwords = {
            "o", "a", "os", "as", "um", "uma", "de", "do", "da", "dos",
            "das", "em", "no", "na", "nos", "nas", "por", "para", "com",
            "sem", "que", "se", "é", "e", "ou", "não", "como", "qual",
            "quais", "meu", "minha", "seu", "sua", "ao", "à",
        }
        query_words -= stopwords

        lines = content.split("\n")
        scored_lines: list[tuple[int, int, str]] = []

        for idx, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue

            line_words = set(stripped.lower().split()) - stopwords
            overlap = len(query_words & line_words)

            # Bonus para linhas que parecem títulos/seções
            if stripped.startswith(("Cláusula", "CAPÍTULO", "SEÇÃO", "Categoria")):
                overlap += 1

            scored_lines.append((overlap, idx, stripped))

        # Ordena por relevância e pega os melhores trechos
        scored_lines.sort(key=lambda x: x[0], reverse=True)

        if not scored_lines or scored_lines[0][0] == 0:
            # Fallback: retorna as primeiras linhas não vazias
            non_empty = [line.strip() for line in lines if line.strip()]
            return "\n".join(non_empty[:max_lines])

        # Pega as linhas com maior score e suas vizinhas para contexto
        selected_indices: set[int] = set()
        for score, idx, _ in scored_lines[:5]:
            if score > 0:
                # Inclui a linha e suas vizinhas
                for offset in range(-1, 3):
                    neighbor = idx + offset
                    if 0 <= neighbor < len(lines):
                        selected_indices.add(neighbor)

        # Ordena por posição original e monta o trecho
        sorted_indices = sorted(selected_indices)
        result_lines: list[str] = []
        prev_idx = -2

        for idx in sorted_indices:
            stripped = lines[idx].strip()
            if not stripped:
                continue
            if idx - prev_idx > 2 and result_lines:
                result_lines.append("...")
            result_lines.append(stripped)
            prev_idx = idx

            if len(result_lines) >= max_lines:
                break

        return "\n".join(result_lines)


class RAGEngine:
    """
    Motor RAG que combina busca vetorial com geração de respostas.

    Suporta três modos de LLM:
    - 'simulated': usa SimulatedLLM (sem API key)
    - 'openai': usa OpenAI GPT via langchain-openai
    - 'anthropic': usa Anthropic Claude via langchain-anthropic
    """

    def __init__(self, vector_store: Chroma) -> None:
        """
        Inicializa o motor RAG.

        Args:
            vector_store: Instância do ChromaDB populada.
        """
        self._vector_store = vector_store
        self._llm_provider = config.get_llm_provider()
        self._llm = self._initialize_llm()
        self._retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": config.TOP_K_RESULTS},
        )

    def _initialize_llm(self):
        """
        Inicializa a LLM com base no provedor detectado.

        Returns:
            Instância da LLM (real ou simulada).
        """
        match self._llm_provider:
            case "openai":
                from langchain_openai import ChatOpenAI
                print("🤖 Usando LLM: OpenAI GPT")
                return ChatOpenAI(
                    model="gpt-4o",
                    temperature=0,
                    max_tokens=1024,
                )
            case "anthropic":
                from langchain_anthropic import ChatAnthropic
                print("🤖 Usando LLM: Anthropic Claude")
                return ChatAnthropic(
                    model="claude-sonnet-4-20250514",
                    temperature=0,
                    max_tokens=1024,
                )
            case _:
                print("🤖 Usando LLM: Modo Simulado (sem API key)")
                return SimulatedLLM()

    def generate_response(self, query: str) -> str:
        """
        Pipeline RAG completo: busca contexto → gera resposta.

        Args:
            query: Pergunta do usuário.

        Returns:
            Resposta gerada com base no contexto recuperado.
        """
        # Etapa 1: Recupera documentos relevantes
        retrieved_docs = self._retriever.invoke(query)

        # Etapa 2: Filtra por relevância mínima (se usando similarity_search_with_score)
        # No modo retriever padrão, confiamos no top_k

        if not retrieved_docs:
            return config.NO_CONTEXT_RESPONSE

        # Etapa 3: Gera a resposta
        if isinstance(self._llm, SimulatedLLM):
            return self._llm.generate(query, retrieved_docs)
        else:
            return self._generate_with_real_llm(query, retrieved_docs)

    def _generate_with_real_llm(
        self, query: str, docs: list[Document]
    ) -> str:
        """
        Gera resposta usando uma LLM real (OpenAI/Anthropic).

        Constrói o prompt com o contexto recuperado e envia para a LLM.

        Args:
            query: Pergunta do usuário.
            docs: Documentos recuperados do vector store.

        Returns:
            Resposta gerada pela LLM.
        """
        from langchain_core.messages import HumanMessage, SystemMessage

        # Monta o contexto a partir dos documentos
        context_parts: list[str] = []
        for i, doc in enumerate(docs, 1):
            title = doc.metadata.get("title", f"Documento {i}")
            context_parts.append(
                f"--- DOCUMENTO {i}: {title} ---\n{doc.page_content}\n"
            )

        context = "\n".join(context_parts)

        # Constrói as mensagens
        messages = [
            SystemMessage(content=config.SYSTEM_PROMPT),
            HumanMessage(content=(
                f"CONTEXTO RECUPERADO DA BASE DE CONHECIMENTO:\n"
                f"{context}\n\n"
                f"---\n\n"
                f"PERGUNTA DO SEGURADO:\n{query}\n\n"
                f"Responda de forma clara e acolhedora, baseando-se "
                f"exclusivamente no contexto fornecido."
            )),
        ]

        # Invoca a LLM
        response = self._llm.invoke(messages)
        return response.content

    @property
    def provider_name(self) -> str:
        """Retorna o nome do provedor LLM em uso."""
        match self._llm_provider:
            case "openai":
                return "OpenAI GPT-4o"
            case "anthropic":
                return "Anthropic Claude"
            case _:
                return "Simulado (Local)"
