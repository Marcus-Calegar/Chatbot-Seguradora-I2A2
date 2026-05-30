"""
main.py — Interface de Linha de Comando (CLI) do ChatBot SegurIA.

Ponto de entrada do sistema. Implementa:
- Banner de boas-vindas com cores ANSI
- Loop interativo `while True` para conversação
- Comandos especiais (sair, limpar, ajuda, histórico)
- Tratamento gracioso de KeyboardInterrupt e EOFError
- Formatação visual com emojis e indicadores
"""

import os
import sys

from chatbot import InsuranceChatBot
import config


# ══════════════════════════════════════════════
#  CORES ANSI PARA TERMINAL
# ══════════════════════════════════════════════

class Colors:
    """Códigos ANSI para formatação colorida no terminal."""
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    ITALIC = "\033[3m"

    # Cores de texto
    CYAN = "\033[36m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    RED = "\033[31m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    WHITE = "\033[97m"

    # Cores de fundo
    BG_BLUE = "\033[44m"
    BG_CYAN = "\033[46m"


# ══════════════════════════════════════════════
#  BANNER E INTERFACE
# ══════════════════════════════════════════════

BANNER = f"""
{Colors.CYAN}{Colors.BOLD}
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║   🛡️   {config.BOT_NAME} — Assistente Virtual de Seguros     ║
║                                                              ║
║   Versão {config.BOT_VERSION}  |  Powered by RAG + LLM               ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
{Colors.RESET}
{Colors.DIM}Comandos especiais:{Colors.RESET}
  {Colors.YELLOW}sair{Colors.RESET}       → Encerrar o atendimento
  {Colors.YELLOW}limpar{Colors.RESET}     → Limpar a tela
  {Colors.YELLOW}ajuda{Colors.RESET}      → Mostrar exemplos de perguntas
  {Colors.YELLOW}histórico{Colors.RESET}  → Ver resumo da sessão
"""

HELP_TEXT = f"""
{Colors.CYAN}{Colors.BOLD}💡 Exemplos de perguntas que posso responder:{Colors.RESET}

{Colors.GREEN}📋 Coberturas e Apólice:{Colors.RESET}
  • "O seguro cobre perda total?"
  • "Como funciona a cobertura para terceiros?"
  • "Meu seguro cobre enchente?"
  • "Qual o valor da franquia?"

{Colors.GREEN}🚗 Assistência e Sinistros:{Colors.RESET}
  • "Como acionar o guincho?"
  • "Qual o prazo para abrir sinistro?"
  • "Que documentos preciso para o sinistro?"

{Colors.GREEN}💰 Financeiro:{Colors.RESET}
  • "Como emitir segunda via de boleto?"
  • "Quais as formas de pagamento?"
  • "O que acontece se atrasar o boleto?"

{Colors.GREEN}📄 Informações Gerais:{Colors.RESET}
  • "Como renovar meu seguro?"
  • "O que é o bônus do seguro?"
  • "Quais são os canais de atendimento?"

{Colors.DIM}Também detecto situações de urgência e frustração para
direcionar ao atendimento humano quando necessário.{Colors.RESET}
"""


def clear_screen() -> None:
    """Limpa a tela do terminal."""
    os.system("cls" if os.name == "nt" else "clear")


def print_bot_response(response: str) -> None:
    """Formata e exibe a resposta do bot no terminal."""
    print(f"\n{Colors.CYAN}🤖 {config.BOT_NAME}:{Colors.RESET}")
    print(f"{Colors.WHITE}{response}{Colors.RESET}")
    print()


def main() -> None:
    """
    Ponto de entrada principal do chatbot.

    Inicializa o sistema, exibe o banner e entra no loop
    interativo de conversação.
    """
    # Configura encoding UTF-8 para Windows
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    try:
        # Inicializa o chatbot (carrega KB, embeddings, vector store)
        bot = InsuranceChatBot()

        # Exibe banner
        clear_screen()
        print(BANNER)
        print_bot_response(config.GREETING_RESPONSE)

    except Exception as e:
        print(f"\n{Colors.RED}❌ Erro ao inicializar o chatbot:{Colors.RESET}")
        print(f"   {e}")
        print(f"\n{Colors.YELLOW}Verifique se as dependências estão instaladas:")
        print(f"   pip install -r requirements.txt{Colors.RESET}")
        sys.exit(1)

    # ── Loop Principal de Conversação ───────────
    while True:
        try:
            # Prompt do usuário
            user_input = input(
                f"{Colors.GREEN}👤 Você: {Colors.RESET}"
            ).strip()

            # Ignora entradas vazias
            if not user_input:
                continue

            # ── Comandos Especiais ──────────────
            command = user_input.lower()

            if command in ("sair", "exit", "quit", "q"):
                print_bot_response(config.FAREWELL_RESPONSE)
                print(bot.get_session_summary())
                print(
                    f"\n{Colors.DIM}Obrigado por usar o {config.BOT_NAME}! "
                    f"Até a próxima. 👋{Colors.RESET}\n"
                )
                break

            if command in ("limpar", "clear", "cls"):
                clear_screen()
                print(BANNER)
                continue

            if command in ("ajuda", "help", "?"):
                print(HELP_TEXT)
                continue

            if command in ("histórico", "historico", "history"):
                print(bot.get_session_summary())
                continue

            # ── Processamento da Mensagem ───────
            response = bot.process_message(user_input)
            print_bot_response(response)

        except KeyboardInterrupt:
            print(
                f"\n\n{Colors.YELLOW}⚠️  Atendimento interrompido pelo "
                f"usuário.{Colors.RESET}"
            )
            print(bot.get_session_summary())
            print(
                f"\n{Colors.DIM}Use 'sair' para encerrar normalmente. "
                f"Até logo! 👋{Colors.RESET}\n"
            )
            break

        except EOFError:
            print(f"\n\n{Colors.DIM}Sessão encerrada. Até logo! 👋{Colors.RESET}\n")
            break

        except Exception as e:
            print(
                f"\n{Colors.RED}❌ Erro ao processar sua mensagem:{Colors.RESET}"
            )
            print(f"   {e}")
            print(
                f"{Colors.YELLOW}   Tente reformular sua pergunta ou digite "
                f"'ajuda'.{Colors.RESET}\n"
            )


if __name__ == "__main__":
    main()
