"""
intent_router.py — Roteamento de Intenções e Detecção de Criticidade.

Analisa a entrada do usuário e decide o fluxo de atendimento:
- FAQ_MATCH: resposta direta da base de FAQs
- RAG_QUERY: busca no vector store + geração via LLM
- HUMAN_ESCALATION: transbordo para atendente humano
- GREETING: saudação
- FAREWELL: despedida
"""

import random
import string
from enum import StrEnum, auto

import config
from knowledge_base import FAQ, find_faq_by_keywords


class IntentType(StrEnum):
    """Tipos de intenção identificados pelo roteador."""
    FAQ_MATCH = auto()
    RAG_QUERY = auto()
    HUMAN_ESCALATION = auto()
    GREETING = auto()
    FAREWELL = auto()


class IntentResult:
    """
    Resultado da análise de intenção.

    Attributes:
        intent_type: Tipo de intenção identificada.
        faq_match: FAQ correspondente (se intent_type == FAQ_MATCH).
        escalation_reason: Motivo do transbordo (se HUMAN_ESCALATION).
        protocol_number: Número de protocolo gerado (se HUMAN_ESCALATION).
    """

    __slots__ = ("intent_type", "faq_match", "escalation_reason", "protocol_number")

    def __init__(
        self,
        intent_type: IntentType,
        faq_match: FAQ | None = None,
        escalation_reason: str = "",
        protocol_number: str = "",
    ) -> None:
        self.intent_type = intent_type
        self.faq_match = faq_match
        self.escalation_reason = escalation_reason
        self.protocol_number = protocol_number


class IntentRouter:
    """
    Roteador de intenções do chatbot.

    Analisa a entrada do usuário em três etapas:
    1. Verifica saudações e despedidas
    2. Detecta criticidade/frustração (transbordo humano)
    3. Busca correspondência com FAQs
    4. Se nenhuma das anteriores, encaminha para RAG
    """

    @staticmethod
    def _normalize(text: str) -> str:
        """Remove pontuação e normaliza o texto para análise."""
        # Remove pontuação mas mantém acentos
        cleaned = text.lower().strip()
        cleaned = cleaned.translate(
            str.maketrans("", "", string.punctuation)
        )
        return cleaned

    @staticmethod
    def _generate_protocol() -> str:
        """Gera um número de protocolo fictício para transbordo."""
        prefix = "SEG"
        number = random.randint(100000, 999999)
        year = "2026"
        return f"{prefix}{year}{number}"

    @staticmethod
    def _check_keywords(text: str, keywords: list[str]) -> str | None:
        """
        Verifica se alguma keyword está presente no texto.

        Returns:
            A keyword encontrada ou None.
        """
        text_lower = text.lower()
        for keyword in keywords:
            if keyword.lower() in text_lower:
                return keyword
        return None

    def route(self, user_input: str) -> IntentResult:
        """
        Analisa a entrada do usuário e determina a intenção.

        Ordem de prioridade:
        1. Saudação/Despedida (respostas rápidas)
        2. Criticidade (transbordo tem prioridade máxima)
        3. FAQ match (resposta direta)
        4. RAG query (fallback)

        Args:
            user_input: Texto digitado pelo usuário.

        Returns:
            IntentResult com o tipo de intenção e dados associados.
        """
        normalized = self._normalize(user_input)

        # ── 1. Verificar saudações ──────────────────────
        if self._is_greeting(normalized):
            return IntentResult(intent_type=IntentType.GREETING)

        # ── 2. Verificar despedidas ─────────────────────
        if self._is_farewell(normalized):
            return IntentResult(intent_type=IntentType.FAREWELL)

        # ── 3. Detectar criticidade (transbordo) ────────
        escalation = self._detect_escalation(user_input)
        if escalation is not None:
            return escalation

        # ── 4. Buscar FAQ match ─────────────────────────
        faq = find_faq_by_keywords(user_input)
        if faq is not None:
            return IntentResult(
                intent_type=IntentType.FAQ_MATCH,
                faq_match=faq,
            )

        # ── 5. Fallback: RAG query ──────────────────────
        return IntentResult(intent_type=IntentType.RAG_QUERY)

    def _is_greeting(self, text: str) -> bool:
        """Verifica se o texto é uma saudação simples."""
        words = text.split()
        # Saudações geralmente são curtas (1-3 palavras)
        if len(words) > 5:
            return False
        return any(
            greeting in text
            for greeting in config.GREETING_KEYWORDS
        )

    def _is_farewell(self, text: str) -> bool:
        """Verifica se o texto é uma despedida."""
        words = text.split()
        if len(words) > 6:
            return False
        return any(
            farewell in text
            for farewell in config.FAREWELL_KEYWORDS
        )

    def _detect_escalation(self, text: str) -> IntentResult | None:
        """
        Detecta sinais de frustração, urgência ou complexidade
        que exigem transbordo para atendente humano.

        Returns:
            IntentResult de transbordo ou None se não detectado.
        """
        # Verifica frustração
        keyword = self._check_keywords(text, config.FRUSTRATION_KEYWORDS)
        if keyword:
            return IntentResult(
                intent_type=IntentType.HUMAN_ESCALATION,
                escalation_reason=f"Frustração detectada ('{keyword}')",
                protocol_number=self._generate_protocol(),
            )

        # Verifica urgência
        keyword = self._check_keywords(text, config.URGENCY_KEYWORDS)
        if keyword:
            return IntentResult(
                intent_type=IntentType.HUMAN_ESCALATION,
                escalation_reason=f"Situação de urgência ('{keyword}')",
                protocol_number=self._generate_protocol(),
            )

        # Verifica complexidade
        keyword = self._check_keywords(text, config.COMPLEXITY_KEYWORDS)
        if keyword:
            return IntentResult(
                intent_type=IntentType.HUMAN_ESCALATION,
                escalation_reason=f"Solicitação complexa ('{keyword}')",
                protocol_number=self._generate_protocol(),
            )

        return None
