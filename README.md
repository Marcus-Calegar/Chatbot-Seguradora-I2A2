# SegurIA — ChatBot de Atendimento ao Segurado (I2A2)

Protótipo de um assistente virtual baseado em Inteligência Artificial (IA) para atendimento em seguradoras. Este projeto foi desenvolvido utilizando a arquitetura **RAG (Retrieval-Augmented Generation)** para fornecer respostas precisas com base em documentos e apólices, minimizando alucinações comuns em Modelos de Linguagem (LLMs).

## 🚀 Funcionalidades

O chatbot possui um roteamento inteligente de intenções com três fluxos principais:

1. **Atendimento via FAQ:** Identifica dúvidas frequentes (ex: segunda via de boleto, acionar guincho) e responde de forma rápida e direta.
2. **Consultas Complexas (RAG):** Se a pergunta exigir consulta à apólice (ex: "O seguro cobre perda total?"), o bot busca os trechos relevantes nos documentos indexados (Condições Gerais, Manuais) usando Busca Vetorial e gera a resposta contextualizada.
3. **Transbordo Humano:** Detecta sentimentos de frustração, urgência ou solicitações complexas (ex: "quero processar", "acidente agora") e automaticamente direciona o usuário para um atendente humano, gerando um protocolo.

## 🛠️ Tecnologias Utilizadas

* **Python 3.14.5**
* **LangChain:** Orquestração do fluxo RAG e LLMs.
* **ChromaDB:** Banco de dados vetorial em memória para armazenamento e busca por similaridade dos documentos.
* **Sentence-Transformers:** Modelo Open-Source (`all-MiniLM-L6-v2`) rodando localmente para gerar os embeddings dos textos, sem custos com API externa.
* **LLM:** Arquitetura flexível suportando um **Modo Simulado local** (para testes imediatos sem API keys) ou integração plug-and-play com OpenAI (GPT) e Anthropic (Claude).

## 📂 Estrutura do Projeto

* `main.py` - Interface de Linha de Comando (CLI) colorida e interativa.
* `chatbot.py` - Orquestrador principal do robô e gerenciador de histórico.
* `rag_engine.py` - Motor RAG que busca contextos e interage com os LLMs.
* `intent_router.py` - Roteador de intenções (transbordo, FAQ, RAG, saudações).
* `knowledge_base.py` - Base de conhecimento estruturada (FAQs padrão Kaggle + documentos fictícios).
* `embeddings.py` - Pipeline de carregamento e vetorização do ChromaDB.
* `config.py` - Constantes, system prompts e palavras-chave do projeto.
* `requirements.txt` - Dependências do projeto.

## ⚙️ Como Executar o Projeto

1. Clone o repositório:
   ```bash
   git clone https://github.com/Marcus-Calegar/Chatbot-Seguradora-I2A2.git
   cd Chatbot-Seguradora-I2A2
   ```

2. Crie e ative um ambiente virtual:
   ```cmd
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. Instale as dependências:
   ```cmd
   pip install -r requirements.txt
   ```

4. Execute a aplicação (CLI):
   ```cmd
   python main.py
   ```

> **Dica:** O projeto rodará inicialmente no "Modo Simulado". Se quiser utilizar a OpenAI ou a Anthropic, basta configurar sua chave na variável de ambiente (ex: `set OPENAI_API_KEY=sk-sua-chave`) antes de executar o `main.py`. O sistema detectará automaticamente.
