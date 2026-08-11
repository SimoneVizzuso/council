# Concilio di Strategi

Sistema multi-agente locale per ricerca di mercato, esplorazione di trend e scoperta di
nicchie di business ad alto potenziale. Un "Concilio di Strategi" composto da due LLM
pesanti (ospitati su un PC remoto con GPU) e un giudice SLM locale dibatte in autonomia,
cercando dati freschi sul web e iterando fino a convergere su una proposta validata.

## Come funziona

Ad ogni iterazione, [LangGraph](https://github.com/langchain-ai/langgraph) orchestra 5 nodi in sequenza:

1. **`search_node`** — raccoglie dati, competitor e trend dal web (`ddgs`) in base al topic.
2. **`strategist_a_node`** (`qwen3.6:35b`) — genera una proposta analitica/strutturata.
3. **`strategist_b_node`** (`gemma4:31b`) — genera, in modo indipendente, una proposta creativa.
4. **`synthesizer_skeptic_node`** (`gemma4:31b`, stesso modello del punto 3 per evitare uno
   swap in VRAM) — fonde le due proposte in una `unified_proposal` e attacca l'idea da
   *Advocatus Diaboli* per estrarne rischi e falle (`critique`).
5. **`slm_judge_node`** (`qwen3.5:9b`, locale) — valuta `unified_proposal` + `critique` e
   restituisce `{"score": int, "feedback": str}`.

Se `score < SCORE_THRESHOLD` e non si è ancora raggiunto `MAX_ITERATIONS`, il ciclo
riparte da `strategist_a_node`. Da quel punto in poi gli strateghi non generano una
proposta da zero: ricevono la `unified_proposal` e la `critique` del ciclo precedente
insieme al `feedback` del giudice, con l'istruzione esplicita di **rivedere** quel
documento punto per punto mantenendo lo stesso concept/posizionamento, invece di
reinventare il prodotto a ogni iterazione. Senza questo aggancio i punteggi tendono a
oscillare invece di convergere, perché il giudice finisce per valutare un pitch diverso
ogni volta. Altrimenti la sessione viene salvata su SQLite e il report esportato in
`./outputs/`.

## Architettura

| Componente | Dove gira | Endpoint | Modello |
|---|---|---|---|
| Strategist A | PC remoto (RTX 3090) | `http://localhost:11434/v1` (via tunnel SSH) | `qwen3.6:35b` |
| Strategist B / Synthesizer | PC remoto (RTX 3090) | `http://localhost:11434/v1` (via tunnel SSH) | `gemma4:31b` |
| Giudice SLM | Mac (locale) | `http://localhost:11435` (API nativa) | `qwen3.5:9b` |

Ollama carica e scarica i modelli in VRAM automaticamente (nessun vLLM, nessuna gestione
manuale di swap). Strategist A/B e il synthesizer usano l'endpoint OpenAI-compatible via
`ChatOpenAI` (`langchain-openai`). Il giudice usa invece l'**API nativa di Ollama**
(`/api/chat`) via `ChatOllama` (`langchain-ollama`): sull'endpoint OpenAI-compatible di
questa versione di Ollama, `num_ctx` viene ignorato e la context window resta bloccata a
~4096 token indipendentemente dal valore richiesto — troncando il giudice a metà
ragionamento e producendo una risposta vuota. L'API nativa rispetta `num_ctx`
correttamente e separa il ragionamento dalla risposta finale via `reasoning=False`.

## Tecnologie

- **Python 3.12**, gestito con **[uv](https://github.com/astral-sh/uv)** (mai `pip`)
- **LangGraph** — orchestrazione del grafo/ciclo multi-agente
- **LangChain OpenAI** (`ChatOpenAI`) — client per Strategist A/B e synthesizer/skeptic
- **LangChain Ollama** (`ChatOllama`) — client nativo per il giudice (rispetta `num_ctx`)
- **Pydantic Settings** — configurazione da `.env`
- **ddgs** — ricerca web (ex `duckduckgo-search`)
- **Rich** — CLI interattiva con pannelli colorati per agente
- **SQLite** — persistenza sessioni (`data/concilio.db`)
- **pytest / ruff / mypy** — quality gate (nessun test fa chiamate di rete reali)

## Checklist di avvio (ogni volta che riaccendi tutto)

1. **Tunnel SSH verso il PC remoto** (`bridge-on`) — deve essere attivo prima di lanciare
   qualsiasi cosa, altrimenti Strategist A/B/Synthesizer vanno in timeout:
   ```
   bridge-on
   ```
   Verifica che qualcosa sia in ascolto su `localhost:11434`.

2. **Ollama locale sul Mac**, sulla porta `11435` (diversa dalla `11434` del tunnel, per
   non entrare in conflitto):
   ```
   OLLAMA_HOST=127.0.0.1:11435 ollama serve
   ```
   Assicurati che il modello del giudice sia scaricato:
   ```
   OLLAMA_HOST=127.0.0.1:11435 ollama pull qwen3.5:9b
   ```

3. **Verifica connettività** (facoltativo ma consigliato, chiama tutti e tre gli endpoint):
   ```
   uv run python -m scripts.check_connection
   ```

4. **Avvia il Concilio**:
   ```
   uv run python main.py
   ```
   Ti chiede il topic, poi mostra in tempo reale i pannelli colorati di ogni agente fino
   a convergenza o `MAX_ITERATIONS`. Mentre un agente sta lavorando vedi uno spinner con
   il tempo trascorso in aggiornamento continuo (utile per capire se e' ancora al lavoro
   o sembra bloccato); una volta completato, il tempo impiegato resta fissato nel titolo
   del pannello (es. `Strategist A · Analitico (qwen3.6:35b) · 47.2s`). Output in
   `./outputs/*.json` e `*.md`, sessione in `./data/concilio.db`.

## Configurazione (`.env`)

Copia `.env.example` in `.env` e personalizza se serve:

```
OLLAMA_REMOTE_URL=http://localhost:11434/v1
OLLAMA_LOCAL_URL=http://localhost:11435/v1
MODEL_AGENT_A=qwen3.6:35b
MODEL_AGENT_B=gemma4:31b
MODEL_SLM=qwen3.5:9b
SCORE_THRESHOLD=8
MAX_ITERATIONS=5
REQUEST_TIMEOUT=120
# JUDGE_MAX_TOKENS=8192
JUDGE_NUM_CTX=16384
```

- **`REQUEST_TIMEOUT`**: alzalo (es. `600`-`800`) se un modello va in `APITimeoutError` —
  il primo caricamento di un modello in VRAM dopo uno swap può richiedere 20-60s, a cui
  si somma il tempo di generazione vero e proprio.
- **`JUDGE_MAX_TOKENS`**: opzionale, non impostata di default (nessun limite di output
  per il giudice). Mappa su `num_predict` nell'API nativa di Ollama.
- **`JUDGE_NUM_CTX`**: context window (`num_ctx`) del giudice, passata correttamente via
  API nativa (`ChatOllama`). Di default `16384`; alzala (es. `32768`) con topic/proposte
  molto lunghe.

## Struttura del progetto

```
src/
  config.py            # Settings (pydantic-settings) da .env
  state.py              # AgentState (TypedDict) condiviso dal grafo
  graph.py               # StateGraph LangGraph + ciclo condizionato
  agents/nodes.py         # I 5 nodi, factory client (OpenAI-compat + Ollama nativo)
  tools/search.py          # Ricerca web (ddgs)
  storage/db.py             # Persistenza sessioni SQLite
  storage/exporter.py        # Report .json/.md in ./outputs/
main.py                       # CLI interattiva (rich)
scripts/check_connection.py    # Verifica manuale connettività ai 3 endpoint
scripts/debug_judge.py          # Diagnostica raw HTTP verso l'endpoint del giudice
tests/                            # Suite pytest, nessuna chiamata di rete reale
```

## Metriche

Ogni run salva, per nodo e per iterazione: durata (s), lunghezza output (caratteri),
token in/out (quando il provider li espone). A livello di sessione: modelli usati,
`score_threshold`/`max_iterations` configurati, se ha convergito (`converged`) e durata
totale. Dati pensati per essere plottati/tabulati in un secondo momento (es. con pandas).

- **SQLite** (`data/concilio.db`): tabelle `sessions`, `iterations` (con lunghezza in
  caratteri di ogni proposta/critica/feedback), `node_metrics` (una riga per nodo per
  iterazione — formato "long", comodo per `GROUP BY node_name` o plot per agente).
  Esempio:
  ```sql
  SELECT node_name, iteration_number, duration_seconds, tokens_in, tokens_out
  FROM node_metrics WHERE session_id = ? ORDER BY iteration_number;
  ```
- **Report `.md`** (`outputs/*.md`): include una tabella "Metriche per nodo" leggibile.
- **Report `.json`** (`outputs/*.json`): dump completo dello state, incluso `node_metrics`.

## Comandi utili

```
uv run pytest              # test suite
uv run ruff check .        # linting
uv run ruff format .       # formatting
uv run mypy .               # type checking
```

## Troubleshooting rapido

- **`ModuleNotFoundError: No module named 'src'`** lanciando uno script in `scripts/`:
  vanno eseguiti come modulo dalla root, es. `uv run python -m scripts.check_connection`,
  non come file diretto (altrimenti `sys.path` non include la root del progetto).
- **`openai.APITimeoutError`**: quasi sempre `REQUEST_TIMEOUT` troppo basso, tunnel SSH
  caduto, o modello ancora in fase di caricamento sul PC remoto.
- **Il giudice solleva `ValueError` con risposta vuota**: il giudice ora usa l'API
  nativa di Ollama (`ChatOllama`), che rispetta `JUDGE_NUM_CTX` correttamente — non
  dovrebbe più succedere. Se capita comunque, alza `JUDGE_NUM_CTX` (es. `32768`); il
  messaggio d'errore include `finish_reason`/`done_reason` e `usage` diretti dalla
  risposta, utili per capire se e' ancora la context window.
- **`ValueError: Nessun oggetto JSON valido trovato...` / sezioni mancanti**: il
  synthesizer/skeptic e il giudice non rispondono piu' in JSON — i modelli tendono a
  scrivere virgolette non escapate dentro i campi di testo lungo (es. `"The Lore
  Engine"`), rompendo il parsing JSON. Ora entrambi i nodi usano un formato a sezioni
  delimitate (`<<<UNIFIED_PROPOSAL>>>`, `<<<CRITIQUE>>>`, `<<<SCORE>>>`,
  `<<<FEEDBACK>>>`), con un fallback tollerante a marcatori leggermente malformati
  (es. `<! SCORE>>`) che un modello piccolo puo' produrre. Se l'errore persiste, il
  modello non sta scrivendo nulla che assomigli ai marcatori richiesti.
- **`OSError: [Errno 63] File name too long`** in `finalize_node`/`export_report`: il
  nome del file `outputs/*.json`/`*.md` include uno slug del topic. Con un topic molto
  lungo (una descrizione dettagliata invece di poche parole) lo slug viene ora troncato
  automaticamente a 80 caratteri, quindi non dovrebbe più succedere.
- **`sqlite3.OperationalError: table sessions has no column named ...`**: `data/concilio.db`
  è stato creato con uno schema più vecchio (prima che venissero aggiunte le colonne di
  `sessions`/`iterations`). `get_connection()` ora migra automaticamente lo schema
  (`ALTER TABLE ... ADD COLUMN`) preservando i dati esistenti, quindi non dovrebbe più
  succedere — basta far ripartire il programma.
