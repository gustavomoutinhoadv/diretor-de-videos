# Robô Diretor de Vídeos (Gemini + Google Colab + Google Drive)

[![Abrir no Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gustavomoutinhoadv/diretor-de-videos/blob/main/colab/Diretor_de_Videos_Colab.ipynb)

Robô modular em Python focado **exclusivamente na edição automática** de vídeos crus falando para a câmera (*talking-head*) para **Instagram Reels e TikTok**.

## O que o robô faz automaticamente

1. **Radar de Tendências ao vivo (`gemini-helium` + Google Search):** consulta o que está performando melhor no Instagram Reels e no TikTok (com cache automático de 7 dias no Google Drive).
2. **Transcrição palavra por palavra (`gemini-transcribe-1`):** obtém timestamps exatos de cada palavra falada em `pt-BR` (com fallback opcional para `faster-whisper` na GPU do Colab).
3. **Cérebro Diretor (`gemini-helium` com Structured Output):**
   * **Limpa erros de gravação:** se você errou uma frase e recomeçou, descarta o take ruim e mantém o take limpo; remove silêncios mortos sem picotar sílabas.
   * **Prioriza estilos produzidos** por padrão (`PREFERENCIA_EDICAO = "produzido"`), escolhendo entre:
     * `clean_editorial` — Clean Editorial / Clean OS *(padrão preferido para explicações e autoridade)*
     * `caption_news` — Caption News / Jornalístico (Dossiê)
     * `dinamico_retencao` — Dinâmico Alta Retenção (Tipografia Cinética)
     * `nativo_facetime` — Nativo / Hyper-Personal (FaceTime)
   * **Cadência frequente de movimentos:** *punch-in zooms* automáticos a cada 3–4,5s ancorados no rosto + cartões editoriais animados.
4. **Trilha Sonora Sem Direitos Autorais (`04_Trilhas`) + Auto-Ducking + SFX Sutis:**
   * Na primeira execução, o robô cria automaticamente 4 trilhas instrumentais **100% livres de direitos autorais (CC0)** em `04_Trilhas` — e você pode adicionar suas próprias músicas royalty-free lá.
   * Mixagem profissional com **sidechain auto-ducking** (a música abaixa suavemente quando você fala) e micro-efeitos sonoros (*whoosh* / *pop*) nas transições.
5. **Sincronia Labial Exata (CFR + PCM) + Correção de Olhar (`eye_contact`):**
   * Converte vídeos VFR de celular para taxa de quadros constante (CFR 30 fps) e usa áudio PCM sem atraso AAC nos cortes intermediários — eliminando dessincronia entre voz e boca mesmo após dezenas de cortes/zooms.
   * **Olhar fixo na câmera (`CORRECAO_OLHAR = "local_iris"`):** usa MediaPipe FaceLandmarker (478 pontos + íris) para centralizar suavemente as pupilas em direção à lente, suavizar o movimento lateral de leitura de teleprompter e preservar piscadas naturalmente.
6. **Auto-Auditoria (QC) + Relatório do Diretor:** verifica resolução 1080×1920, sincronia áudio/vídeo (`< 120ms`), volume LUFS, duração e *safe zones*, e salva um relatório Markdown explicando cada decisão.

---

## Como usar no Google Colab + Google Drive

1. Abra o notebook [`colab/Diretor_de_Videos_Colab.ipynb`](colab/Diretor_de_Videos_Colab.ipynb) no **Google Colab** (`Ambiente de execução → Alterar tipo de ambiente → GPU T4`).
2. Crie sua chave gratuita no [Google AI Studio](https://aistudio.google.com/apikey) e salve nos **Secrets do Colab** (ícone da chave na barra esquerda) com o nome `GEMINI_API_KEY`.
3. Execute as células em ordem — o notebook cria automaticamente estas pastas no seu Google Drive:
   * `Meu Drive/DiretorDeVideos/01_Entrada` ← **solte aqui seus vídeos crus do celular**
   * `Meu Drive/DiretorDeVideos/02_Prontos` ← **pegue aqui os vídeos 9:16 prontos + relatórios**
   * `Meu Drive/DiretorDeVideos/03_Processados` ← originais já editados são movidos para cá
   * `Meu Drive/DiretorDeVideos/04_Trilhas` ← **trilhas sem direitos autorais** (já vem com 4 trilhas CC0 prontas; solte mais `.mp3` aqui quando quiser)
   * `Meu Drive/DiretorDeVideos/cache` ← cache semanal do Radar de Tendências

---

## Uso local (opcional)

```bash
pip install -e ".[dev]"
export GEMINI_API_KEY="sua-chave-aqui"

# Editar 1 vídeo (Gemini escolhe o estilo pelas tendências)
diretor editar meu_video_cru.mp4 -o ./prontos

# Forçar um estilo específico
diretor editar meu_video_cru.mp4 -o ./prontos --estilo caption_news

# Editar uma pasta inteira em lote
diretor lote ./01_Entrada ./02_Prontos --processados ./03_Processados
```
