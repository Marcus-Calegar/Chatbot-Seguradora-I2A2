"""
knowledge_base.py — Base de Conhecimento do ChatBot de Seguros.

Contém os dados estruturados que alimentam o sistema:
- FAQs mapeadas por intenção (dataset simulado padrão Kaggle)
- Documentos fictícios de apólices para o mecanismo RAG
- Funções auxiliares para acesso aos dados
"""

from dataclasses import dataclass, field


# ══════════════════════════════════════════════
#  MODELO DE DADOS
# ══════════════════════════════════════════════

@dataclass(frozen=True, slots=True)
class FAQ:
    """Representa uma pergunta frequente com suas variações e resposta."""
    intent: str
    category: str
    questions: list[str] = field(default_factory=list)
    answer: str = ""
    keywords: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class PolicyDocument:
    """Representa um trecho de documento de apólice para indexação RAG."""
    title: str
    category: str
    content: str
    metadata: dict[str, str] = field(default_factory=dict)


# ══════════════════════════════════════════════
#  BASE DE FAQs (Dataset Simulado — Padrão Kaggle)
# ══════════════════════════════════════════════

FAQS: list[FAQ] = [
    FAQ(
        intent="acionamento_guincho",
        category="Assistência 24h",
        questions=[
            "Como acionar o guincho?",
            "Preciso de guincho, como faço?",
            "Meu carro quebrou, como chamo o reboque?",
            "Qual o número para pedir guincho?",
            "O seguro tem guincho incluso?",
        ],
        answer=(
            "Para acionar o serviço de guincho/reboque, siga os passos:\n\n"
            "1️⃣  Ligue para a Central de Assistência 24h: **0800 123 4567**\n"
            "2️⃣  Informe o número da sua apólice e CPF do titular\n"
            "3️⃣  Descreva a situação e informe sua localização exata\n"
            "4️⃣  Aguarde no local seguro — o guincho chega em até 60 minutos "
            "na área urbana\n\n"
            "📱 Você também pode solicitar pelo **App SegurIA** na seção "
            "'Assistência 24h' > 'Solicitar Guincho'.\n\n"
            "⚠️  O serviço de guincho está incluso em todas as apólices de "
            "seguro auto, com limite de **300 km** por evento."
        ),
        keywords=["guincho", "reboque", "carro quebrou", "pane", "assistência"],
    ),

    FAQ(
        intent="cobertura_perda_total",
        category="Coberturas",
        questions=[
            "O seguro cobre perda total?",
            "Meu carro deu perda total, e agora?",
            "Como funciona a indenização por perda total?",
            "Seguro cobre PT?",
            "Quando é considerado perda total?",
        ],
        answer=(
            "Sim, o seguro cobre **Perda Total** nas seguintes condições:\n\n"
            "📋 **Quando é considerado Perda Total:**\n"
            "- Quando o custo do reparo ultrapassa **75%** do valor de mercado "
            "do veículo (tabela FIPE)\n"
            "- Em caso de furto/roubo sem recuperação após **30 dias**\n\n"
            "💰 **Indenização:**\n"
            "- O valor pago é baseado na **Tabela FIPE** do mês do sinistro\n"
            "- Será descontada a **franquia** prevista na apólice (se aplicável)\n"
            "- O pagamento é realizado em até **30 dias úteis** após a "
            "aprovação da documentação\n\n"
            "📄 **Documentos necessários:**\n"
            "- Boletim de Ocorrência\n"
            "- Documento do veículo (CRLV)\n"
            "- CNH do condutor no momento do sinistro\n"
            "- Formulário de aviso de sinistro preenchido"
        ),
        keywords=[
            "perda total", "PT", "indenização", "valor veículo",
            "tabela fipe", "total loss",
        ],
    ),

    FAQ(
        intent="segunda_via_boleto",
        category="Financeiro",
        questions=[
            "Como emitir segunda via de boleto?",
            "Perdi meu boleto, como consigo outro?",
            "Segunda via de boleto do seguro",
            "Onde encontro o boleto para pagar?",
            "Boleto vencido, como gerar outro?",
        ],
        answer=(
            "Você pode emitir a **segunda via do boleto** de forma rápida:\n\n"
            "📱 **Pelo App SegurIA:**\n"
            "1. Acesse 'Minha Apólice' > 'Financeiro'\n"
            "2. Clique em 'Segunda Via de Boleto'\n"
            "3. Selecione a parcela desejada\n"
            "4. Escolha: boleto bancário, PIX ou cartão de crédito\n\n"
            "🌐 **Pelo Portal do Segurado:**\n"
            "1. Acesse www.seguria.com.br/portal\n"
            "2. Faça login com CPF e senha\n"
            "3. Menu 'Financeiro' > 'Boletos'\n\n"
            "📞 **Por telefone:** 0800 123 4567 (opção 2)\n\n"
            "⚠️  Boletos vencidos terão acréscimo de juros de **1% ao mês** "
            "e multa de **2%**. Parcelas com mais de **60 dias** de atraso "
            "podem resultar em suspensão da cobertura."
        ),
        keywords=["boleto", "segunda via", "pagamento", "parcela", "pagar"],
    ),

    FAQ(
        intent="prazo_sinistro",
        category="Sinistros",
        questions=[
            "Qual o prazo para abrir sinistro?",
            "Até quando posso avisar o sinistro?",
            "Tempo limite para comunicar acidente",
            "Prazo para reportar roubo ao seguro",
            "Em quanto tempo devo avisar a seguradora?",
        ],
        answer=(
            "Os prazos para comunicação de sinistro são:\n\n"
            "⏱️  **Prazos por tipo de evento:**\n"
            "- **Colisão/Acidente:** até **5 dias úteis** após o evento\n"
            "- **Furto/Roubo:** até **48 horas** após o registro do B.O.\n"
            "- **Incêndio/Fenômenos naturais:** até **5 dias úteis**\n"
            "- **Danos a terceiros:** até **3 dias úteis**\n\n"
            "📋 **Como comunicar:**\n"
            "1. Registre um B.O. (Boletim de Ocorrência) imediatamente\n"
            "2. Ligue para 0800 123 4567 ou abra pelo App SegurIA\n"
            "3. Tenha em mãos: número da apólice, B.O., fotos do ocorrido\n\n"
            "⚠️  **Importante:** A comunicação fora do prazo pode resultar "
            "em **redução da indenização** ou **negativa de cobertura**, "
            "conforme cláusula 8.3 das Condições Gerais."
        ),
        keywords=[
            "prazo", "sinistro", "comunicar", "avisar", "acidente",
            "tempo", "limite",
        ],
    ),

    FAQ(
        intent="cobertura_terceiros",
        category="Coberturas",
        questions=[
            "O seguro cobre danos a terceiros?",
            "Se eu bater em outro carro, o seguro paga?",
            "Como funciona a cobertura para terceiros?",
            "RCF-V, o que é?",
            "Cobertura de responsabilidade civil",
        ],
        answer=(
            "Sim! A cobertura de **Responsabilidade Civil Facultativa — "
            "Veículos (RCF-V)** protege você contra danos causados a "
            "terceiros:\n\n"
            "🛡️  **O que cobre:**\n"
            "- **Danos materiais:** reparos no veículo de terceiros, "
            "postes, muros, etc.\n"
            "- **Danos corporais:** despesas médicas e hospitalares de "
            "terceiros\n"
            "- **Danos morais:** quando aplicável por decisão judicial\n\n"
            "💰 **Limites de cobertura (conforme sua apólice):**\n"
            "- Danos materiais: até **R$ 100.000,00**\n"
            "- Danos corporais: até **R$ 200.000,00**\n"
            "- Danos morais: até **R$ 50.000,00**\n\n"
            "⚠️  **Exclusões:** A cobertura NÃO se aplica quando:\n"
            "- O condutor estiver sob efeito de álcool/drogas\n"
            "- O veículo for conduzido por menor não habilitado\n"
            "- O sinistro for intencional"
        ),
        keywords=[
            "terceiros", "RCF", "responsabilidade civil", "bater em outro",
            "danos", "outro carro",
        ],
    ),
]


# ══════════════════════════════════════════════
#  DOCUMENTOS DE APÓLICE (Trechos para RAG)
# ══════════════════════════════════════════════

POLICY_DOCUMENTS: list[PolicyDocument] = [
    PolicyDocument(
        title="Condições Gerais do Seguro de Automóvel — SegurIA Auto",
        category="Seguro Auto",
        content="""
CONDIÇÕES GERAIS DO SEGURO DE AUTOMÓVEL — SEGURIA AUTO
Versão 2025.1 — Vigência: 01/01/2025

CAPÍTULO I — DAS COBERTURAS

Cláusula 1 — Cobertura Básica (Compreensiva)
1.1. A cobertura básica compreensiva garante o pagamento de indenização por perdas 
e danos ao veículo segurado, causados por:
a) Colisão, capotagem ou tombamento;
b) Incêndio, queda de raio e explosão;
c) Furto ou roubo total do veículo;
d) Danos causados pela natureza (enchente, granizo, vendaval, terremoto);
e) Queda de objetos sobre o veículo.

1.2. O valor da indenização será calculado com base na Tabela FIPE vigente 
na data do sinistro, deduzida a franquia estipulada na apólice.

Cláusula 2 — Franquias
2.1. Franquia Obrigatória: valor fixo que o segurado deve pagar em caso de 
sinistro parcial (reparos). Não se aplica em caso de perda total, furto ou roubo.
2.2. Tipos de franquia disponíveis:
a) Franquia Reduzida: R$ 2.500,00 — menor desembolso, prêmio mais alto
b) Franquia Normal: R$ 4.200,00 — equilíbrio entre custo e desembolso
c) Franquia Majorada: R$ 6.800,00 — maior desembolso, prêmio mais baixo

Cláusula 3 — Assistência 24 Horas
3.1. Todos os segurados têm direito a assistência 24 horas que inclui:
a) Guincho/Reboque: até 300 km por evento;
b) Troca de pneus: serviço de mão de obra no local;
c) Pane seca: entrega de até 10 litros de combustível;
d) Chaveiro: abertura do veículo em caso de perda de chave;
e) Carro reserva: veículo popular por até 15 dias (quando contratado).

CAPÍTULO II — DAS EXCLUSÕES

Cláusula 4 — Riscos Excluídos
4.1. Não estão cobertos os prejuízos causados por:
a) Uso do veículo em competições, apostas ou provas de velocidade;
b) Condução por pessoa não habilitada ou com habilitação vencida;
c) Condução sob efeito de álcool ou substâncias entorpecentes;
d) Desgaste natural, deterioração, vício ou defeito do veículo;
e) Atos de guerra, terrorismo ou eventos nucleares;
f) Danos exclusivamente estéticos sem comprometimento funcional;
g) Transporte de produtos ilegais ou contrabando.

CAPÍTULO III — DO SINISTRO

Cláusula 5 — Comunicação de Sinistro
5.1. O segurado deve comunicar o sinistro à seguradora nos seguintes prazos:
a) Colisão e acidentes: até 5 dias úteis após o evento;
b) Furto e roubo: até 48 horas após o registro do Boletim de Ocorrência;
c) Incêndio e eventos naturais: até 5 dias úteis após o evento.

5.2. A comunicação deve ser feita por:
a) Central telefônica: 0800 123 4567;
b) App SegurIA: seção 'Sinistros' > 'Abrir Sinistro';
c) Portal web: www.seguria.com.br/sinistro.

Cláusula 6 — Documentação para Sinistro
6.1. O segurado deve apresentar:
a) Formulário de Aviso de Sinistro preenchido e assinado;
b) Boletim de Ocorrência (original ou cópia autenticada);
c) Cópia do CRLV do veículo;
d) Cópia da CNH do condutor no momento do sinistro;
e) Orçamentos de reparo (mínimo 3) para sinistro parcial;
f) Fotos do veículo e do local do sinistro.

Cláusula 7 — Prazo de Indenização
7.1. O pagamento da indenização será realizado em até 30 dias corridos após 
a entrega completa de toda a documentação exigida.
7.2. Em caso de perda total, o segurado deverá transferir a propriedade do 
veículo para a seguradora (salvados).

Cláusula 8 — Perda do Direito à Indenização
8.1. O segurado perde o direito à indenização se:
a) Agravar intencionalmente o risco;
b) Fizer declarações falsas sobre o sinistro;
c) Não comunicar o sinistro nos prazos estabelecidos na cláusula 5.

CAPÍTULO IV — DO PRÊMIO

Cláusula 9 — Formas de Pagamento
9.1. O prêmio pode ser pago nas seguintes modalidades:
a) À vista com desconto de 10%;
b) Parcelado em até 12x no boleto bancário;
c) Parcelado em até 12x no cartão de crédito sem juros;
d) Via PIX com desconto de 5%.

9.2. O atraso no pagamento por mais de 60 dias corridos acarreta a suspensão 
automática das coberturas. A reativação requer quitação integral dos débitos.
""",
        metadata={
            "tipo": "condições gerais",
            "produto": "auto",
            "versão": "2025.1",
        },
    ),

    PolicyDocument(
        title="Condições Gerais do Seguro de Vida — SegurIA Vida",
        category="Seguro de Vida",
        content="""
CONDIÇÕES GERAIS DO SEGURO DE VIDA — SEGURIA VIDA
Versão 2025.1 — Vigência: 01/01/2025

CAPÍTULO I — DAS COBERTURAS

Cláusula 1 — Cobertura por Morte
1.1. Em caso de falecimento do segurado, a seguradora pagará o capital segurado 
aos beneficiários indicados na proposta, no valor de até R$ 500.000,00.
1.2. A cobertura abrange morte por causas naturais e acidentais.

Cláusula 2 — Cobertura por Invalidez Permanente Total ou Parcial por Acidente (IPA)
2.1. Garante o pagamento de indenização proporcional ao grau de invalidez, 
conforme tabela da SUSEP, em caso de acidente que resulte em invalidez permanente.
2.2. Capital segurado máximo para IPA: R$ 500.000,00.

Cláusula 3 — Cobertura de Diárias por Incapacidade Temporária (DIT)
3.1. Pagamento de diária no valor de R$ 300,00 por dia de afastamento 
do trabalho por acidente, limitado a 180 dias por evento.

Cláusula 4 — Assistência Funeral
4.1. Serviço de assistência funeral para o titular e dependentes (cônjuge e 
filhos até 21 anos), no valor de até R$ 10.000,00 por evento.

CAPÍTULO II — DA CARÊNCIA

Cláusula 5 — Prazos de Carência
5.1. Os seguintes prazos de carência são aplicáveis:
a) Morte acidental: sem carência;
b) Morte natural: 24 meses a partir do início de vigência;
c) Invalidez por acidente: sem carência;
d) Suicídio: 24 meses (conforme Art. 798 do Código Civil brasileiro);
e) Doenças preexistentes não declaradas: sem cobertura.

CAPÍTULO III — DOS BENEFICIÁRIOS

Cláusula 6 — Indicação de Beneficiários
6.1. O segurado pode indicar livremente os beneficiários e suas respectivas 
participações percentuais.
6.2. Na ausência de indicação, aplica-se a ordem de vocação hereditária 
conforme o Código Civil (Art. 792).
6.3. A alteração de beneficiários pode ser feita a qualquer momento, 
mediante solicitação formal à seguradora.

Cláusula 7 — Pagamento da Indenização
7.1. O pagamento aos beneficiários é realizado em até 30 dias corridos 
após a entrega completa da documentação.
7.2. Documentação necessária:
a) Certidão de Óbito (original);
b) Documentos pessoais dos beneficiários;
c) Comprovante de conta bancária dos beneficiários;
d) Atestado médico com causa mortis (quando aplicável).

CAPÍTULO IV — DAS EXCLUSÕES

Cláusula 8 — Riscos Excluídos
8.1. Não estão cobertos:
a) Morte decorrente de atos ilícitos dolosos praticados pelo segurado;
b) Uso de drogas ilícitas (exceto em tratamento médico comprovado);
c) Prática de esportes radicais não declarados na proposta;
d) Participação em conflitos armados ou atos de terrorismo;
e) Epidemias e pandemias, salvo disposição em contrário no certificado.
""",
        metadata={
            "tipo": "condições gerais",
            "produto": "vida",
            "versão": "2025.1",
        },
    ),

    PolicyDocument(
        title="Manual do Segurado — Guia Completo SegurIA",
        category="Manual do Segurado",
        content="""
MANUAL DO SEGURADO — GUIA COMPLETO SEGURIA
Versão 2025.1

SEÇÃO 1 — COMO ACIONAR SEU SEGURO

1.1. Em caso de Acidente de Trânsito:
a) Certifique-se de que todos estão em segurança;
b) Sinalize o local com triângulo de segurança;
c) Registre fotos do local, dos veículos e dos danos;
d) Troque dados com o outro motorista (nome, telefone, placa, seguradora);
e) Registre o Boletim de Ocorrência na delegacia mais próxima ou online;
f) Ligue para a SegurIA: 0800 123 4567.

1.2. Em caso de Furto ou Roubo:
a) Registre o Boletim de Ocorrência IMEDIATAMENTE;
b) Comunique à SegurIA em até 48 horas pelo 0800 123 4567;
c) Não faça acordos com terceiros sem autorização da seguradora;
d) Entregue todas as chaves do veículo à seguradora.

1.3. Em caso de Pane Mecânica ou Elétrica:
a) Estacione em local seguro;
b) Acione a Assistência 24h pelo App ou pelo 0800 123 4567;
c) Informe sua localização exata (use o GPS do celular);
d) Aguarde no local — tempo médio de chegada: 45 minutos.

SEÇÃO 2 — DOCUMENTAÇÃO NECESSÁRIA

2.1. Para Sinistro de Colisão:
- Formulário de Aviso de Sinistro (disponível no App e no site)
- Boletim de Ocorrência
- Cópia do CRLV e CNH
- 3 orçamentos de oficinas credenciadas
- Fotos detalhadas dos danos

2.2. Para Sinistro de Furto/Roubo:
- Boletim de Ocorrência
- Todas as chaves do veículo
- Cópia do CRLV
- Nota fiscal do veículo (se disponível)
- Comprovante de instalação de rastreador (se aplicável)

2.3. Para Seguro de Vida:
- Certidão de Óbito (original)
- Documentos dos beneficiários (RG, CPF)
- Dados bancários dos beneficiários
- Laudo médico (quando aplicável)

SEÇÃO 3 — CANAIS DE ATENDIMENTO

3.1. Central Telefônica: 0800 123 4567 (24 horas, 7 dias por semana)
3.2. App SegurIA: Disponível para iOS e Android
3.3. Portal Web: www.seguria.com.br/portal
3.4. WhatsApp: (11) 91234-5678
3.5. E-mail: atendimento@seguria.com.br
3.6. Ouvidoria: 0800 765 4321 (dias úteis, 9h às 17h)

SEÇÃO 4 — REDE CREDENCIADA

4.1. Oficinas Credenciadas:
- A SegurIA possui mais de 2.000 oficinas credenciadas em todo o Brasil
- Consulte a rede credenciada pelo App ou site
- Reparo com garantia de 12 meses sobre peças e serviços

4.2. Locadoras Parceiras (Carro Reserva):
- Carro popular disponível em até 24 horas após aprovação
- Período máximo: 15 dias por sinistro
- Retirada na locadora mais próxima ou entrega no local

SEÇÃO 5 — PERGUNTAS FREQUENTES ADICIONAIS

5.1. Como faço para renovar meu seguro?
Você receberá um aviso de renovação 30 dias antes do vencimento. A renovação 
pode ser feita pelo App, site ou com seu corretor. Segurados sem sinistros 
têm direito ao bônus de até 35% de desconto na renovação.

5.2. Posso incluir um condutor adicional?
Sim. A inclusão de condutores adicionais pode ser feita a qualquer momento, 
mediante endosso na apólice. Condutores entre 18 e 25 anos podem ter 
acréscimo no prêmio de até 30%.

5.3. O que é o bônus do seguro?
O bônus é um desconto progressivo concedido ao segurado que não registra 
sinistros. A cada ano sem sinistro, o bônus aumenta em uma classe:
- Classe 0: sem desconto
- Classe 1: 10% de desconto
- Classe 2: 15% de desconto
- Classe 3: 20% de desconto
- Classe 4: 25% de desconto
- Classe 5: 30% de desconto
- Classe 6: 35% de desconto (máximo)

5.4. Meu seguro cobre enchente?
Sim, eventos da natureza como enchente, granizo, vendaval e queda de árvore 
estão inclusos na cobertura básica compreensiva. Em caso de enchente:
1. NÃO tente ligar o veículo;
2. Registre fotos e vídeos do local;
3. Acione a SegurIA imediatamente pelo 0800 123 4567;
4. Aguarde a perícia — NÃO autorize reparos por conta própria.
""",
        metadata={
            "tipo": "manual do segurado",
            "produto": "geral",
            "versão": "2025.1",
        },
    ),
]


# ══════════════════════════════════════════════
#  FUNÇÕES AUXILIARES
# ══════════════════════════════════════════════

def get_all_faq_texts() -> list[str]:
    """Retorna todas as perguntas de FAQ como uma lista plana de strings."""
    texts: list[str] = []
    for faq in FAQS:
        for question in faq.questions:
            texts.append(question)
    return texts


def get_all_documents_for_indexing() -> list[dict[str, str]]:
    """
    Retorna todos os documentos (FAQs + apólices) preparados para
    indexação no vector store.

    Returns:
        Lista de dicionários com 'content' e 'metadata'.
    """
    documents: list[dict[str, str]] = []

    # Adiciona FAQs como documentos
    for faq in FAQS:
        faq_text = (
            f"Categoria: {faq.category}\n"
            f"Intenção: {faq.intent}\n"
            f"Perguntas comuns: {'; '.join(faq.questions)}\n\n"
            f"Resposta:\n{faq.answer}"
        )
        documents.append({
            "content": faq_text,
            "title": f"FAQ — {faq.intent}",
            "category": faq.category,
            "type": "faq",
        })

    # Adiciona documentos de apólice
    for doc in POLICY_DOCUMENTS:
        documents.append({
            "content": doc.content.strip(),
            "title": doc.title,
            "category": doc.category,
            "type": "policy_document",
            **doc.metadata,
        })

    return documents


def find_faq_by_keywords(query: str) -> FAQ | None:
    """
    Busca uma FAQ por correspondência de keywords na query do usuário.

    Usa um sistema de scoring simples: conta quantas keywords da FAQ
    aparecem na query. Retorna a FAQ com maior score, ou None se
    nenhuma keyword for encontrada.

    Args:
        query: Texto da pergunta do usuário (lowercase).

    Returns:
        A FAQ com maior correspondência ou None.
    """
    query_lower = query.lower()
    best_match: FAQ | None = None
    best_score: int = 0

    for faq in FAQS:
        score = 0
        # Verifica keywords
        for kw in faq.keywords:
            if kw.lower() in query_lower:
                score += 2  # Keywords têm peso maior

        # Verifica correspondência com perguntas cadastradas
        for question in faq.questions:
            # Calcula sobreposição de palavras
            q_words = set(question.lower().split())
            input_words = set(query_lower.split())
            overlap = len(q_words & input_words)
            if overlap >= 3:
                score += overlap

        if score > best_score:
            best_score = score
            best_match = faq

    # Retorna apenas se houve correspondência mínima
    return best_match if best_score >= 2 else None
