# Local research agent with human approval

Ask a question about a folder of Markdown notes. The agent retrieves candidate lines, selects evidence, builds a brief from direct quotations, and pauses for a reviewer. Every quotation includes its file and line number.

## Try it with Python 3.12

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt pytest
    python agent.py "When can unused rail tickets be refunded?"

Inspect the draft and enter **yes** to create brief.md. Any other response declines the draft. Choose a fresh path with --out to keep earlier briefs. The default mode ranks lines by shared words and needs no model or API key.

## Select evidence with a local model

With Ollama running and the named model installed:

    python agent.py "When can unused rail tickets be refunded?" --model llama3.2:latest --folder notes --out rail.md

The LangChain search tool reads Markdown files concurrently with asyncio. LangGraph routes the six highest scoring matches to the selector. The optional model receives the question and excerpts through the loopback Ollama endpoint and can select up to three IDs. An empty selection or an unknown ID ends the run without saving. The program assembles quotes directly from the retrieved text. A reviewer decides whether they answer the question.

    search → select → verify → interrupt for review → approve or decline

The CLI reports hit count, elapsed time before review and token usage when supplied. Each run uses an in-memory checkpoint, so closing the process discards a pending review. Search only considers top-level Markdown files and truncates each line at 500 characters. Lexical matches can miss synonyms. Use trusted text notes and inspect every draft.

## Example run

Using local Llama 3.2, the rail question retrieved one matching line. The selector used 123 input tokens and 7 output tokens. The draft below took 4.52 seconds before review on the development machine. Declining it left the output path untouched.

> Unused rail tickets can be refunded within 48 hours.

Source: travel.md, line 2

## Check the workflow

    python -m pytest -q

Tests exercise approval and rejection, a missing topic and a simulated invalid model citation. The sample policies are fictional.
