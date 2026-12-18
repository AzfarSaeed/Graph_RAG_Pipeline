# Build a two hop GraphRAG system with reusable Python state functions

This is a standalone copy of Flywheel with a command-line interface. Start with the offline exercise, then use local models to index and query your own documents. The examples use fictional teams. A hop is one relationship supported by a source passage.

## 1 Set up the project

Install Python 3.12 from [Python](https://www.python.org/downloads/) and unzip Flywheel.zip. On macOS open Terminal in the extracted Flywheel directory containing requirements.txt. Run every command from there.

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
~~~

Expect four passing tests. Repeat the activate command in new terminals. Tests substitute synthetic vectors, model facts and answers while exercising the real database, FAISS, loader, chunker and workflow. Their rankings demonstrate a controlled case. Measure live performance separately.

## 2 Build it yourself in this order

You can run the included files directly. To reconstruct the changes in your own branch, copy the demo folder, requirements and test first. Merge the supplied ignore rules into your .gitignore. Then work through these modules.

1. Keep document_loader.py, chunker.py and embedding_engine.py in src. These are your original readers, character splitter and Ollama embedding client.
2. Compare src/vector_store.py with your original. Its add_document accepts two optional keyword parameters. expected_hash catches a file change during processing. after_insert runs after chunk insertion, inside the same database transaction. This lets graph evidence use the actual chunk IDs and rolls back the document if saving graph evidence fails.
3. Add src/graph.py. The facts table represents a graph as rows. Subject and object are entity names, relation describes the arrow, and quote and chunk point to evidence. Indexes on both endpoints allow traversal in either direction. A foreign key deletes evidence with its chunk.
4. Add src/language.py. The extract method requests structured facts from a local chat model. The answer method sees original passages and returns a brief answer with supporting chunk IDs. The prompts contain no project names or fixed relation vocabulary. [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)
5. Add src/workflow.py. Read the state classes, then run(), then INDEX, VECTOR and HYBRID. Follow each tuple from left to right. A step receives the current state and shared services and returns a replacement state. The runner records completed steps and stops early on duplicates. Exceptions identify the failing step.
6. Add src/cli.py last. It selects a workflow, opens services, runs it, prints JSON and closes the resources. Run the tests from step 1.

## 3 Connect Ollama

Install and open [Ollama](https://ollama.com/download). If using the CLI without the app, start ollama serve in a separate terminal. Download the models once.

~~~sh
ollama pull nomic-embed-text
ollama pull qwen2.5:7b
ollama list
python -m src.embedding_engine
~~~

Check that both models appear and that the embedding demo reports 768 dimensions. The chat model needs several GB of disk and available memory. The default service is localhost. OLLAMA_BASE_URL controls where document text and questions are sent. CHAT_MODEL selects the extraction and answer model. EMBEDDING_MODEL and EMBEDDING_DIMENSIONS must agree with the stored vectors. The original embedding client uses Nomic task prefixes. Check those before switching models.

## 4 Index and inspect four files

~~~sh
python -m src.cli index demo/*.txt
python -m src.cli list
python -m src.cli facts
~~~

Expect four document records. Inspect the first 100 stored facts. Look for Project Atlas connected to Payments team and that same team connected to Maya Chen. The extractor may phrase a relationship in either direction. Check the quote and confirm that both facts use the same team name.

Each document commits separately. Repeating the command skips identical bytes. Zero extracted facts means the passage is still searchable by vector. The CLI reports and skips candidate relationships whose quote or entity names fail the source check. If a document already committed with missing facts, reindex into a fresh store after adjusting extraction.

## 5 Compare retrieval and generate an answer

~~~sh
q="Who leads the team that owns Project Atlas?"
python -m src.cli ask "$q" --vector --limit 2
python -m src.cli ask "$q" --hops 2 --limit 2
python -m src.cli ask "$q" --hops 2 --limit 2 --answer
~~~

Read hits for the initial FAISS scores, paths for candidate chains, passages for the final evidence and citations for the chunk IDs used by the answer. Match each ID to the filename and locator in passages. Without --answer, the answer field stays empty.

For Atlas, check for projects.txt and teams.txt and the answer Maya Chen. Repeat with Project Orbit and check for orbit.txt and growth.txt and Leo Shah. Try a direct ownership question and a missing fact such as the budget of Atlas. A missing fact should produce an insufficient-evidence response. Inspect all answers manually. Live extraction and rankings can vary and FAISS may retrieve both sources on its own.

For a meaningful comparison, write a list of questions and the required source passages first. Count a retrieval success only when every required source appears in the final passages. Use the same limit for both methods. Evaluate missing-evidence answers separately.

## 6 Use your own data

~~~sh
python -m src.cli --store storage/mine index "/path/to/report.pdf" "/path/to/notes.docx"
python -m src.cli --store storage/mine facts
python -m src.cli --store storage/mine ask "Your question here" --answer
~~~

Use the same --store directory on each call. The default is storage/graph. Each directory gets graph.db and graph.index. Your original rag.db requires re-ingestion from source files to extract relationships. Use a new directory after changing extraction rules, chunking or embedding models. Changed file contents count as a new document. To replace an old version, inspect list and explicitly remove the old record with ctx.store.delete_document(document_id) in Python. Deletion cascades to its facts. SQLite is authoritative. If FAISS rebuilding fails after commit, fix the disk or configuration issue and reopen the store to rebuild it.

## 7 Add a feature as a state function

Save this as experiment.py at the project root and run python experiment.py after step 4.

~~~python
from dataclasses import replace
from src.workflow import Query, Services, HYBRID, generate, run, open_services

def collect_sources(state: Query, ctx: Services) -> Query:
    sources = sorted({p["filename"] for p in state.passages})
    return replace(state, extras={**state.extras, "sources": sources})

steps = (*HYBRID, collect_sources, generate)
with open_services() as ctx:
    result = run(Query("Who leads the team that owns Project Orbit?"), ctx, steps)
    print(result.trace)
    print(result.extras["sources"])
    print(result.answer, result.citations)
~~~

Each request gets a fresh state. Keep long-lived connections and settings in Services. Frozen dataclasses prevent field reassignment, but nested containers are mutable. Copy them when updating. Use extras for optional output and typed fields for core data. State lives in memory during a run. Only documents, embeddings and facts persist.

To rerank paths, insert a function between expand and select that returns replace(state, paths=...). To check answer support, append a function after generate that reads citations and passages. To change model providers, supply a service implementing extract(text) and answer(question, passages). Keep the step signatures stable. Order matters because each step needs fields produced by earlier steps.

## 8 Understand the limits

Graph search first matches names of up to eight words in the question, falling back to entities from vector hits. It avoids revisiting nodes and ranks paths by relation-word overlap, best initial vector score and length. Selection reserves space for the highest-ranked chain that fits the passage budget, then fills remaining slots from FAISS. Limits controls hops, seeds, neighbors per node, paths kept per depth and final passages. A two-source chain needs at least two passage slots.

Name matching folds case and whitespace. Aliases can disconnect facts and identical names can merge unrelated entities. Extraction checks literal quotes and entity substrings. Citation checks reject missing or unknown IDs. Neither check proves the relationship, time frame or answer is correct. Neighbor limits and simple ranking can miss useful paths. Keep context within the chat model's configured window when increasing passage limits.

Run one process at a time per store. The inherited implementation rebuilds the full in-memory FAISS index on open and after writes. This is suitable for a small local corpus. For a larger service, keep one store owner alive, batch indexing and replace full rebuilds with incremental updates. A web interface can call the same runner. Public hosting and concurrent writes are separate implementation steps.
# Graph_RAG_Pipeline
