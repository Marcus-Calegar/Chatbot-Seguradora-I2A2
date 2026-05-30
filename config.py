"""
config.py — Configurações e constantes do ChatBot de Atendimento ao Segurado.

Centraliza todos os parâmetros do sistema: identidade do bot, configurações
de chunking/RAG, palavras-chave de detecção de criticidade e seleção
automática de provedor LLM.
"""

import os

# ──────────────────────────────────────────────
#  Identidade do Bot
# ──────────────────────────────────────────────
BOT_NAME: str = "SegurIA"
BOT_VERSION: str = "1.0.0"
BOT_DESCRIPTION: str = "Assistente Virtual de Atendimento ao Segurado"

# ──────────────────────────────────────────────
#  Configurações de Chunking (Text Splitting)
# ──────────────────────────────────────────────
CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 100

# ──────────────────────────────────────────────
#  Configurações de Busca / RAG
# ──────────────────────────────────────────────
TOP_K_RESULTS: int = 3
SIMILARITY_THRESHOLD: float = 0.35  # Score mínimo para considerar relevante

# ──────────────────────────────────────────────
#  Modelo de Embeddings Local
# ──────────────────────────────────────────────
EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"

# ──────────────────────────────────────────────
#  Prompt do Sistema (System Prompt)
# ──────────────────────────────────────────────
SYSTEM_PROMPT: str = """Você é o {bot_name}, um assistente virtual especializado em atendimento \
ao segurado de uma seguradora brasileira. Sua função é ajudar segurados com \
dúvidas sobre apólices, coberturas, sinistros, boletos e procedimentos.

Regras:
1. Responda SEMPRE em Português do Brasil, de forma clara e acolhedora.
2. Baseie-se EXCLUSIVAMENTE no contexto fornecido para responder.
3. Se o contexto não contiver informação suficiente, diga honestamente que \
   não possui essa informação e sugira que o segurado entre em contato \
   com a central de atendimento (0800 123 4567).
4. NUNCA invente informações sobre coberturas, valores ou prazos.
5. Seja empático e profissional.
6. Formate suas respostas de maneira organizada, usando tópicos quando apropriado.
""".format(bot_name=BOT_NAME)

# ──────────────────────────────────────────────
#  Detecção de Criticidade / Transbordo Humano
# ──────────────────────────────────────────────

# Palavras/frases que indicam frustração do cliente
FRUSTRATION_KEYWORDS: list[str] = [
    "absurdo", "vergonha", "reclamação", "reclamar", "procon",
    "advogado", "processo", "processar", "judicial", "ouvidoria",
    "denúncia", "denunciar", "péssimo", "horrível", "incompetente",
    "nunca mais", "cancelar tudo", "vou processar",
]

# Palavras/frases que indicam urgência
URGENCY_KEYWORDS: list[str] = [
    "acidente agora", "bateram no meu carro", "emergência",
    "urgente", "socorro", "roubo agora", "acabei de bater",
    "carro pegou fogo", "incêndio", "enchente agora",
]

# Palavras/frases que indicam complexidade (requer atendente)
COMPLEXITY_KEYWORDS: list[str] = [
    "cancelar apólice", "cancelar seguro", "reembolso",
    "indenização", "processo judicial", "perícia",
    "contestar", "recurso", "valor errado", "cobrança indevida",
    "alterar beneficiário", "transferir apólice",
]

# ──────────────────────────────────────────────
#  Saudações e Despedidas
# ──────────────────────────────────────────────
GREETING_KEYWORDS: list[str] = [
    "oi", "olá", "ola", "bom dia", "boa tarde", "boa noite",
    "hey", "hello", "hi", "e aí", "eae", "fala",
]

FAREWELL_KEYWORDS: list[str] = [
    "tchau", "até logo", "ate logo", "obrigado", "obrigada",
    "valeu", "brigado", "brigada", "flw", "falou",
]

# ──────────────────────────────────────────────
#  Mensagens do Sistema
# ──────────────────────────────────────────────
GREETING_RESPONSE: str = (
    f"Olá! 👋 Eu sou o {BOT_NAME}, seu assistente virtual de seguros.\n"
    "Posso ajudar com dúvidas sobre apólices, coberturas, sinistros, "
    "boletos e muito mais.\n"
    "Como posso ajudar você hoje?"
)

FAREWELL_RESPONSE: str = (
    "Foi um prazer ajudar! 😊\n"
    "Se precisar de mais alguma coisa, é só chamar.\n"
    f"A equipe {BOT_NAME} deseja um ótimo dia! 🛡️"
)

ESCALATION_RESPONSE: str = (
    "⚠️  Entendo a situação e peço desculpas por qualquer inconveniente.\n\n"
    "Sua solicitação requer atenção especializada de um dos nossos "
    "atendentes humanos. Vou direcionar você agora.\n\n"
    "📞 **Central de Atendimento:** 0800 123 4567 (24h)\n"
    "📧 **E-mail:** atendimento@seguria.com.br\n"
    "💬 **Chat ao vivo:** Disponível no app SegurIA\n\n"
    "Um atendente entrará em contato em até **15 minutos** "
    "durante o horário comercial.\n"
    "Seu protocolo de atendimento: **{protocol}**"
)

NO_CONTEXT_RESPONSE: str = (
    "Hmm, não encontrei informações específicas sobre essa questão "
    "na minha base de conhecimento. 🤔\n\n"
    "Sugiro que entre em contato com nossa central para uma "
    "resposta mais precisa:\n"
    "📞 0800 123 4567 (24h)\n"
    "📧 atendimento@seguria.com.br"
)

# ──────────────────────────────────────────────
#  Detecção Automática de Provedor LLM
# ──────────────────────────────────────────────

def get_llm_provider() -> str:
    """
    Detecta automaticamente o provedor LLM disponível
    com base nas variáveis de ambiente.

    Returns:
        'openai', 'anthropic' ou 'simulated'
    """
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "simulated"
