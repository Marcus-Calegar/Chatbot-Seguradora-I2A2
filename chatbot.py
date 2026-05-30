"""
chatbot.py — Classe Principal do ChatBot de Atendimento ao Segurado.

Orquestra todos os módulos do sistema:
- Carrega a base de conhecimento e cria o vector store
- Configura o motor RAG e o roteador de intenções
- Processa mensagens do usuário de ponta a ponta
- Mantém histórico de conversação
"""

from dataclasses import dataclass, field
from datetime import datetime

import config
from embeddings import build_vector_store
from intent_router import IntentRouter, IntentType
from rag_engine import RAGEngine


@dataclass
class ConversationMessage:
    """Representa uma mensagem no histórico de conversação."""
    role: str          # "user" ou "assistant"
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))
    intent: str = ""   # Tipo de intenção detectada (para logs)


class InsuranceChatBot:
    """
    ChatBot de Atendimento ao Segurado.

    Orquestra o fluxo completo de atendimento:
    1. Recebe a mensagem do usuário
    2. Roteia a intenção (saudação, FAQ, RAG, transbordo)
    3. Gera a resposta adequada
    4. Mantém o histórico da conversa

    Attributes:
        name: Nome do bot.
        history: Histórico de mensagens da sessão.
    """

    def __init__(self) -> None:
        """Inicializa o chatbot carregando todos os módulos."""
        self.name: str = config.BOT_NAME
        self.history: list[ConversationMessage] = []

        # Inicializa componentes
        print(f"\n{'='*60}")
        print(f"  🚀 Inicializando {self.name} v{config.BOT_VERSION}")
        print(f"{'='*60}\n")

        # 1. Constrói o vector store com a base de conhecimento
        self._vector_store = build_vector_store()

        # 2. Inicializa o motor RAG
        self._rag_engine = RAGEngine(self._vector_store)

        # 3. Inicializa o roteador de intenções
        self._intent_router = IntentRouter()

        print(f"🟢 {self.name} pronto para atendimento!")
        print(f"   Provedor LLM: {self._rag_engine.provider_name}")
        print(f"{'='*60}\n")

    def process_message(self, user_input: str) -> str:
        """
        Processa uma mensagem do usuário e retorna a resposta.

        Pipeline:
        1. Registra a mensagem no histórico
        2. Roteia a intenção
        3. Gera a resposta adequada ao tipo de intenção
        4. Registra a resposta no histórico

        Args:
            user_input: Texto digitado pelo usuário.

        Returns:
            Resposta do chatbot.
        """
        # Registra mensagem do usuário
        self._add_to_history("user", user_input)

        # Roteia a intenção
        intent_result = self._intent_router.route(user_input)

        # Gera resposta com base na intenção
        match intent_result.intent_type:
            case IntentType.GREETING:
                response = config.GREETING_RESPONSE

            case IntentType.FAREWELL:
                response = config.FAREWELL_RESPONSE

            case IntentType.HUMAN_ESCALATION:
                response = config.ESCALATION_RESPONSE.format(
                    protocol=intent_result.protocol_number
                )
                # Log de transbordo
                print(
                    f"\n  ⚡ [TRANSBORDO] Motivo: {intent_result.escalation_reason} "
                    f"| Protocolo: {intent_result.protocol_number}"
                )

            case IntentType.FAQ_MATCH:
                faq = intent_result.faq_match
                response = (
                    f"📌 **{faq.category}** — {faq.intent.replace('_', ' ').title()}\n\n"
                    f"{faq.answer}"
                )

            case IntentType.RAG_QUERY:
                response = self._rag_engine.generate_response(user_input)

            case _:
                response = config.NO_CONTEXT_RESPONSE

        # Registra resposta no histórico
        self._add_to_history(
            role="assistant",
            content=response,
            intent=intent_result.intent_type.value,
        )

        return response

    def _add_to_history(
        self, role: str, content: str, intent: str = ""
    ) -> None:
        """Adiciona uma mensagem ao histórico de conversação."""
        self.history.append(
            ConversationMessage(
                role=role,
                content=content,
                intent=intent,
            )
        )

    def get_session_summary(self) -> str:
        """
        Gera um resumo da sessão de atendimento.

        Returns:
            Resumo formatado com estatísticas da sessão.
        """
        total = len(self.history)
        user_msgs = sum(1 for m in self.history if m.role == "user")
        bot_msgs = sum(1 for m in self.history if m.role == "assistant")
        escalations = sum(
            1 for m in self.history
            if m.intent == IntentType.HUMAN_ESCALATION.value
        )

        return (
            f"\n{'─'*50}\n"
            f"📊 Resumo da Sessão\n"
            f"{'─'*50}\n"
            f"  Total de mensagens: {total}\n"
            f"  Mensagens do usuário: {user_msgs}\n"
            f"  Respostas do bot: {bot_msgs}\n"
            f"  Transbordos humanos: {escalations}\n"
            f"  Provedor LLM: {self._rag_engine.provider_name}\n"
            f"{'─'*50}"
        )
