# Multimodal RAG for Automotive Service Manuals

An OCR-augmented, multimodal Retrieval-Augmented Generation (RAG) system that answers technical questions about the 2013 BMW 335i Convertible (E93, N55) from an HTML service manual, grounding the LLM's answers in both the page text and the page images. Built as a term paper for the **Practical Studies Industry 4.0** course at Hochschule Hof; the full paper is in [`docs/term_paper.pdf`](docs/term_paper.pdf).

**Highlights**

- **88% vs 38% vs 12%:** on a 50-query evaluation set, OCR-augmented multimodal RAG answered more than twice as many questions correctly as text-only RAG, and seven times as many as the LLM alone.
- **OCR for retrieval, images for reasoning:** text read from diagrams and tables makes image-only pages findable; the original images go to the LLM, so OCR errors don't end up in the answer.
- **Zero-shot:** no fine-tuning and no annotated training data; any HTML-based service manual works.
- **Abstains instead of guessing:** when nothing relevant is retrieved, the system says it doesn't know rather than inventing a repair procedure.

## Results

Three systems were compared in the term paper, with the same model (GPT-4o), temperature and system prompt:

| System | Retrieval index | What the LLM sees | Correct (of 50) | Accuracy |
|---|---|---|---|---|
| **A: Multimodal RAG + OCR** | HTML text + OCR text | retrieved text + original images | **44** | **88%** |
| B: Text-only RAG | HTML text | retrieved text | 19 | 38% |
| C: LLM only | none | the question only | 6 | 12% |

**Where the difference comes from**, one example per page type (from the term paper):

| Question | A: Multimodal + OCR | B: Text-only | C: LLM only |
|---|---|---|---|
| *Tolerance for the front axle's total toe adjustment?* (value only in a table image) | **0° 14′ ± 4′** ✅ | no page found | 0.10° ± 0.20° ❌ |
| *Expected vacuum at the wastegate actuator at 3K RPM, no load?* (value in a diagram) | **10–14 inHg** ✅ | no page found | 5–10 inHg ❌ |
| *Test Plan code for fuel pressure control errors?* (plain text page) | **B1214_DI6KDR** ✅ | **B1214_DI6KDR** ✅ | STEUERN HD ❌ |

- **Image-only and mixed pages:** without OCR, the page holding the answer is never retrieved, and the LLM on its own produces plausible but wrong numbers.
- **Text-only pages:** text retrieval is enough; OCR adds nothing there, but costs nothing in accuracy.
- **Broad diagnostic questions** (*"My ignition doesn't work, what can I do?"*): both RAG systems abstain, while the LLM alone writes a confident step-by-step guide that isn't grounded in the manual.

## How it works

```mermaid
flowchart TD
    M["Service manual<br/>1,442 HTML pages, text + diagrams + tables"] --> E["ETL<br/>DOM cleaning, image extraction, Tesseract OCR"]
    E --> V[("Vector store<br/>one embedding per page<br/>HTML text + OCR text")]
    Q["Question"] --> QE["Embed question"]
    QE --> S["Cosine similarity<br/>top 5 pages, score ≥ 0.5"]
    V --> S
    S -->|no page above 0.5| X["Abstain:<br/>'Sorry, I don't know …'"]
    S -->|pages found| P["Prompt: page text + original images"]
    P --> L["GPT-4o via OpenRouter<br/>temperature 0"]
    L --> A["Grounded answer"]
```

- **OCR text is used only for retrieval.** It's embedded together with the page's HTML text, so a question about a value that only appears in a table image still finds the right page.
- **The original images are what the LLM reasons over.** Sending the images rather than the OCR text keeps OCR misreads (spacing, symbols, small labels) out of the answer.
- **One page, one chunk.** Each HTML page is a single retrieval unit, which keeps diagrams, captions and the steps that refer to them together.

## Evaluation method

- **Pages:** a stratified sample of 30 pages: 10 image-only, 10 text-only and 10 mixed.
- **Questions:** 50 queries written from those pages, in three categories: visually dependent (a value or label read from a diagram), procedural (multi-step or across sections) and factual (a direct lookup).
- **Controlled setup:** in the term paper's evaluation, all three systems used the same model, temperature and system prompt, which tells the model to say it doesn't know rather than guess.
- **Comparison script:** [`evaluation_chat.py`](evaluation_chat.py) runs all three systems on the same question and shows their answers and retrieved pages side by side.

## Why not CLIP?

Exploratory tests with CLIP gave cosine similarities below 0.30 between text queries and technical diagrams, even when the image held the answer. CLIP was trained on natural images with captions, not on schematics, torque tables or alignment charts. OCR text embeddings retrieved the same pages reliably (similarities above 0.5), so OCR became the retrieval backbone. The analysis scripts are in [`exploratory/`](exploratory/), the full discussion in the term paper.

## Limitations

- OCR struggles with dense or low-resolution diagrams and doesn't capture spatial layout, such as which cell of a table a value belongs to.
- RAG works best on specific, well-defined questions; for broad diagnostic questions it abstains rather than helping.
- Sending images makes multimodal queries more expensive in tokens than text-only retrieval.
- The evaluation covers one manual for one vehicle; generalization to other manufacturers is untested.

## Project structure

```
├── rag_chat.py                 # System A: multimodal RAG + OCR (interactive)
├── llm_chat.py                 # System C: LLM only, no retrieval
├── evaluation_chat.py          # Runs systems A, B and C on the same question
├── core/
│   ├── llm_interface.py        # OpenRouter API: chat, embeddings, image encoding
│   └── model_map.py            # Model registry
├── data/
│   └── service_manual_data.py  # HTML parser, Tesseract OCR, data loader
├── exploratory/
│   ├── test_clip.py            # CLIP cross-modal analysis
│   └── test_ocr.py             # OCR embedding analysis
├── manual/
│   ├── pages/                  # The service manual: 1,442 HTML pages
│   └── images/                 # The diagrams, tables and photos the pages link to
├── docs/
│   └── term_paper.pdf          # Term paper: method, results, discussion
└── requirements.txt
```

## Dataset

The service manual for the 2013 BMW 335i Convertible (E93, L6-3.0L Turbo, N55) comes from [Operation CHARM](https://charm.li), a free community collection of vehicle service manuals, and is included in [`manual/`](manual/) so the system runs out of the box.

## Setup

**Prerequisites**

- Python 3.11+
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) installed on your system
- An [OpenRouter](https://openrouter.ai/) API key

**Install**

```bash
git clone https://github.com/eshkurti/multimodal-rag-service-manual.git
cd multimodal-rag-service-manual

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

pip install -r requirements.txt
```

Create a file named `.env` in the project folder with your API key:

```
OPENROUTER_API_KEY=your-key-here
```

On Windows, Tesseract is found automatically in its default folder (`C:\Program Files\Tesseract-OCR`). If it's installed elsewhere, point to it with an environment variable:

```powershell
$env:TESSERACT_CMD = "D:\Tools\Tesseract-OCR\tesseract.exe"   # Windows (PowerShell)
```

```bash
export TESSERACT_CMD=/usr/bin/tesseract                       # Linux/macOS
```

## Usage

**Multimodal RAG chatbot (System A):**

```bash
python rag_chat.py
```

The first run OCRs every image and embeds every page, which takes a while; both results are cached (`manual/pages/ocr_cache.json` and `data/manual_embeddings.pkl`), so later runs start quickly. `evaluation_chat.py` keeps its own embedding caches for systems A and B. You can choose the model at startup (GPT-4o, GPT-4o mini, Gemini 2.5 Flash, Llama 4 Maverick or Claude Sonnet 4, all via OpenRouter).

**LLM only (System C):**

```bash
python llm_chat.py
```

**All three systems on one question:**

```bash
python evaluation_chat.py "What is the tolerance for the front axle total toe adjustment?"
```

**Example questions**

- Visually dependent: *What is the expected vacuum range at Waste Gate Actuator Bank at 3K RPM No Load?*
- Procedural: *What is the Test Plan code that may show errors regarding fuel pressure control?*
- Factual: *What is the maximum negative camber difference allowed between the left and right front wheels?*

## Tech stack

- **Embeddings:** `text-embedding-3-small` via OpenRouter, cosine similarity in NumPy
- **LLM:** GPT-4o (multimodal: text + images) via OpenRouter
- **OCR:** Tesseract via `pytesseract`, with a JSON cache
- **ETL:** BeautifulSoup for HTML, Pillow for images
