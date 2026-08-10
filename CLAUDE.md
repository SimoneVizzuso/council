# GUIDA DI SVILUPPO E REGOLE DEL PROGETTO (CLAUDE CODE)

## 1. Principi Architetturali & Qualità del Codice
* **SOLID & Principio DRY (Don't Repeat Yourself)**:
  - ZERO DUPLICAZIONE: Prima di scrivere qualsiasi nuova funzione, pagina, classe o componente, analizza l'intero codebase per identificare elementi simili o riutilizzabili.
  - Se una nuova funzionalità condivide logica o interfaccia con codice esistente, NON DUPLICARE. Rifattorizza il codice esistente estraendo una classe/funzione base riutilizzabile e fai dipendere entrambi i moduli da essa.
  - Integra il codice con quello esistente senza aggiungere wrapper o codice "on top" ridondante.
* **Python Moderno, Type Safety & Tooling (`uv`)**:
  - **Package Manager**: Usa **ESCLUSIVAMENTE `uv`** per la gestione di ambienti e dipendenze (es. `uv add <package>`, `uv run <command>`). NON usare mai `pip`.
  - Utilizza Type Hints rigorosi in tutte le funzioni e metodi.
  - Usa Dataclasses o Pydantic per le strutture dati.
  - Gestisci le eccezioni in modo esplicito ed evita blocco `except Exception: pass`.
* **Design Patterns & Clean Code**:
  - Applica i design pattern standard solo dove aggiungono reale valore architetturale.
  - Mantieni funzioni brevi, focalizzate e con una sola responsabilità (SRP).
  - Preserva sempre i commenti esistenti e la documentazione del codice.

## 2. Flusso di Lavoro Vincolato (Workflow a 4 Fasi)
Prima di effettuare qualsiasi modifica o scrivere codice di produzione, esegui TASSATIVAMENTE questo processo:
1. **Fase 1: Discovery (Ricerca Preliminare)**: Cerca nel repository file, classi o funzioni correlate al task (`grep`, `find`, o lettura file).
2. **Fase 2: Piano d'Azione e Architettura**: Presenta un piano sintetico (max 3-5 righe) spiegando cosa hai trovato e come intendi procedere.
3. **Fase 3: Test-Driven Development (TDD)**: Scrivi o aggiorna prima i test (`uv run pytest`) e verifica che falliscano per le ragioni attese.
4. **Fase 4: Implementazione e Rifattorizzazione**: Scrivi il codice minimo necessario a far passare i test, rifattorizzando per garantire pulizia e principi SOLID.

## 3. Comandi di Verifica Obbligatori (Quality Gates con `uv`)
Esegui SEMPRE questi comandi tramite `uv` prima di considerare completato un task:
* Test Suite: `uv run pytest`
* Linting & Formatting: `uv run ruff check .` e `uv run ruff format .`
* Static Type Checking: `uv run mypy .`

## 4. Gestione Contesto, Token & Risposte
* Sii conciso e diretto nelle risposte testuali: elimina saluti, preamboli ed convenevoli.
* Non riscrivere interamente file di grandi dimensioni se devi apportare solo una modifica puntuale; applica patch trasparenti e pulite.
* In caso di conversazioni lunghe o perdita di focalizzazione, suggerisci l'uso del comando `/compact`.