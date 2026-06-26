# Document Layout Analysis & Dynamic Extraction System

This document outlines the architecture, data flow, and synchronization principles of the Document Layout Analysis & Dynamic Extraction system, featuring a ReactJS frontend, a FastAPI backend orchestrator, and a constrained-decoding LLM agent.

---

## 1. UI Design (ReactJS)
The ideal interface for this system is an integrated **Workspace Dashboard** structured into two main functional columns to ensure an intuitive and streamlined user experience:

### Left Panel: Document & Pipeline Viewer
*   **Canvas Viewer (Upload & Visualization):**
    Allows users to upload PDF files or document images. The interface overlays SVG elements or Canvas rendering layers on top of the document image to draw colored bounding boxes. These bounding boxes correspond to layout classes (e.g., *Title*, *Text*, *Table*, *Formula*) detected and returned by **DocLayout-YOLO**.
*   **Pipeline Timeline:**
    A visually clean, intuitive progress stepper that translates backend processes into simple milestones for non-technical users. Each state features status-themed colors (e.g., pulsing active state, completed checkmark, inactive gray) and clear tooltips:
    
    $$\text{Queued} \rightarrow \text{Scanning Layout} \rightarrow \text{Transcribing Content} \rightarrow \text{Retrieving Fields} \rightarrow \text{Ready}$$
    
    *   **Queued:** Document is securely uploaded and waiting in the queue.
    *   **Scanning Layout:** AI detects page structure, identifying text regions, tables, and figures.
    *   **Transcribing Content:** High-accuracy OCR transcribes the text, tables, and mathematical formulas.
    *   **Retrieving Fields:** The AI assistant scans the transcript to locate and extract your requested schema fields.
    *   **Ready:** Extraction is completed successfully; structured results are displayed and ready for use.

### Right Panel: Dynamic Schema & Extraction Result
*   **Dynamic Schema Builder:**
    An interactive table allowing users to dynamically design target schemas. Users can:
    *   Add new field rows dynamically ("Add Row" button).
    *   Define custom field identifiers (`Key`).
    *   Select field data types (`Type`: `String`, `Number`, `Boolean`, `Array`).
    *   Provide description fields that serve as micro-prompts for the extraction engine.
    *   Delete rows using a trash/delete action at the end of each row.
*   **Structured Output:**
    A code editor/viewer that displays the final extracted JSON data block, which is strictly verified and formatted via the backend's constrained decoding layer.

---

## 2. Backend Orchestration Layer (FastAPI)
**FastAPI** serves as the asynchronous orchestrator (`async`/`await`), managing resource-intensive computer vision and LLM pipelines without blocking client connections.

```mermaid
graph TD
    A[Client Uploads File] --> B[Endpoint 1: /api/upload]
    B --> C[DocLayout-YOLO / PaddleOCR / UniMERNet]
    C --> D[Markdown/JSON Document with Spatial Coordinates]
    
    E[Client Submits Schema & Doc ID] --> F[Endpoint 2: /api/extract]
    F --> G[Pydantic Metaprogramming create_model]
    G --> H[Outlines / XGrammar Constrained Decoding Config]
    D --> I[DeepRead LLM Agent]
    H --> I
    I --> J[Structured JSON Output]
```

### Endpoint 1: `/api/upload` (POST)
*   **Purpose:** Ingests document files, buffers them in memory or temporary storage, and triggers the computer vision pipeline.
*   **Execution:** Runs **DocLayout-YOLO** (for layout detection), **PaddleOCR** (for general OCR), and **UniMERNet** (for formula/table transcription) to compile a structured Markdown/JSON document containing extracted text and spatial coordinates.

### Endpoint 2: `/api/extract` (POST)
*   **Purpose:** Processes the dynamic schema configuration sent from the ReactJS client and extracts data matching the schema from the specified document ID.
*   **Execution:**
    1.  Uses **Pydantic metaprogramming** (`pydantic.create_model`) to construct verification models dynamically in RAM.
    2.  Passes the generated JSON schema into a constrained decoding library (such as **Outlines** or **XGrammar**) to enforce output constraints on the **vLLM Engine**.
    3.  Spawns the **DeepRead Agent** system to perform a conversational "search-and-read" loop on the document and returns a 100% schema-compliant JSON response.

---

## 3. Real-Time Data Synchronization
To bridge the ReactJS frontend with the FastAPI backend, the system utilizes dynamic runtime schemas and token-level constraints.

### Schema Synchronization & Payload
Whenever a user adds, modifies, or deletes fields in the ReactJS UI, the component state updates an array of objects. Upon clicking "Extract", this structure is sent to the backend as a JSON payload:

```json
{
  "document_id": "doc_2026_xyz",
  "fields": [
    {
      "key": "PartnerName",
      "type": "str",
      "description": "Name of the signing partner/entity"
    },
    {
      "key": "PaymentValue",
      "type": "float",
      "description": "Total contract value or payment amount"
    }
  ]
}
```

### Runtime Model Initialization
Upon receiving the payload, FastAPI parses the `fields` array, maps type strings (e.g., `"str"`, `"float"`) to actual Python types (e.g., `str`, `float`), and constructs a validation model at runtime:

```python
from pydantic import create_model
from typing import Type, Any

# Dynamic mapping from user inputs to Python/Pydantic types
TYPE_MAPPING = {
    "str": str,
    "float": float,
    "int": int,
    "bool": bool,
    "list": list
}

fields_dict = {}
for field in payload["fields"]:
    python_type = TYPE_MAPPING.get(field["type"], str)
    # Define fields with a default value (or None) and use description as metadata
    fields_dict[field["key"]] = (python_type, ...)

# Metaprogramming: Create a Pydantic model at runtime
DynamicModel = create_model("DynamicModel", ****fields_dict)
```

### Token-Level Masking & Execution
The dynamic Pydantic model's JSON Schema is extracted and converted into a grammar constraint for the LLM. 

By applying **Logit Masking** (via Outlines or XGrammar) directly at the vLLM engine level, the model is physically constrained to generate only tokens that form valid JSON conforming to the defined schema. This prevents formatting errors, hallucinated keys, or structural deviation, ensuring the ReactJS client can parse the resulting JSON cleanly without errors.
