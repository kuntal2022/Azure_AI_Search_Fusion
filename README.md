# Azure RAG Chatbot over "Attention Is All You Need"

A learning project: a RAG chatbot over `attention.pdf` (arXiv 1706.03762), built with LangChain, LangGraph and Azure. It has routing, a judge-based retry loop, a semantic cache, short-term and long-term memory, and tracing.

## Files

| File | What it is |
|---|---|
| `langraph_x.ipynb` | **Current pipeline**: retrieval, routing, semantic cache, LangGraph graph |
| `azure_rag.ipynb` | Step-by-step experiments and **ingestion** (PDF loading, chunking, indexing), plus the DeepTeam guardrail version |
| `workflow.py` | HTML flow charts of the Azure resources, used in `azure_rag.ipynb` |
| `langraph_x.backup.ipynb` | Backup copy |
| `functions.py` | Empty for now |

## Architecture

The current graph is `builder_pg`:

```mermaid
flowchart TD
    S([START]) --> M[remember]
    M --> R[rewrite_question]
    R --> C[cache_check]
    C -- hit --> E([END])
    C -- miss --> Q[classify_query]
    Q -- Direct --> D[Direct]
    Q -- Block --> B[Block]
    Q -- NeedRag --> G[GetParentAug]
    G --> A[Generate]
    A --> J[checkCompleteNess]
    J -- Circle --> G
    J -- Done --> W[saveCache]
    W --> E
    D --> E
    B --> E
```

| Node | What it does |
|---|---|
| `remember` | Extracts a lasting fact about the user and saves it in the store |
| `rewrite_question` | Turns a follow-up into a standalone question, using the last 6 messages |
| `cache_check` | Returns a cached answer for a similar question |
| `classify_query` | Routes to `Direct`, `Block` or `NeedRag`. If the call fails, it blocks |
| `GetParentAug` | Retrieves child chunks and expands them to parent chunks |
| `Generate` | Answers from the context only, with page citations |
| `checkCompleteNess` | Judge LLM: verdict, score (1-10) and a suggestion |
| `saveCache` | Stores the answer after the judge step |
| `Direct` | Answers small talk and questions about the chat or the user, using stored facts |
| `Block` | Returns a refusal message |

**Retry loop:** retrieval runs again if the judge asks for it, the score is below 7 and fewer than 3 attempts were made. The judge's suggestions are added to the retrieval query.

The notebook also builds earlier versions of the graph (`app`, `app_in_mem`, and `app_pg` without long-term memory) as learning steps.

## Azure services

| Service | Used for |
|---|---|
| Azure OpenAI | `gpt-4.1-mini` (chat) and `text-embedding-3-small` (embeddings), API version `2024-12-01-preview` |
| Azure Document Intelligence | PDF to Markdown, page by page (`prebuilt-layout`) |
| Azure AI Search | Index `rag-child-chunks-simple` with child chunks; hybrid search and semantic ranker (`my-semantic-config`) |
| Azure Blob Storage | Container `parentstorage`: one `<parent_id>.json` per parent chunk |
| Azure Database for PostgreSQL | Flexible server: chat checkpoints and long-term memory |
| Azure Cosmos DB | Alternative memory backend (`app_cosmos`); also the parent store in the earlier experiments in `azure_rag.ipynb` |
| Application Insights | Traces of graph runs |
| Azure Managed Redis | Semantic cache |

## Ingestion

1. Document Intelligence reads the PDF. The `page` metadata is **0-based** (add 1 for display).
2. Parent chunks: 3000 characters, 300 overlap. Child chunks: 1000 characters, 150 overlap.
3. IDs are `uuid5` hashes of the content, so re-running ingestion does not create duplicates.
4. Parents are stored in Blob; children are indexed in Azure AI Search with their `parent_id`.

Ingestion is needed only once. After a kernel restart, just reconnect the clients and rebuild the graph.

## Retrieval

1. **Self-query:** the LLM extracts page and source into an OData filter.
2. **Multi-query:** the question is rewritten into several variants.
3. **Hybrid search** (BM25 + vector) with the semantic ranker.
4. **MMR** picks relevant and diverse chunks (`k=10`, `fetch_k=30`, `lambda_mult=0.7`).
5. **Parent lookup:** child chunks are expanded to their parents from Blob and wrapped in `<doc page="N">`.

## Memory

| Type | Scope | PostgreSQL | Cosmos DB |
|---|---|---|---|
| Short-term (chat history) | `thread_id` | `PostgresSaver` | `CosmosDBSaverSync` |
| Long-term (user facts) | `user_id` | `PostgresStore` | `CosmosDBStore` |

- Call `setup()` on the Postgres saver and store once; it creates the tables.
- The Postgres connection pool needs `autocommit=True` and `row_factory=dict_row`.
- Facts are saved under the namespace `("memories", user_id)`. The same text gets the same key.
- `user_id` is part of `MyState`, so send it with every call. `thread_id` goes in `config`.
- Send the question in `messages` too, otherwise the history only holds the answers.
- Send `try_cnt: 0` with every call, because checkpointed state carries over to the next question.
- PostgreSQL and Cosmos DB are separate: a fact saved in one is not visible in the other.
- `InMemorySaver` was used first; it loses everything on a kernel restart.

```python
res = app_pg.invoke(
    {"queries": q, "messages": [HumanMessage(content=q)], "user_id": "123", "try_cnt": 0},
    config={"configurable": {"thread_id": "t1"}},
)
```

**Server setup (learning only):** PostgreSQL flexible server, Burstable B1ms, public access limited to your own IP, PostgreSQL authentication. Cosmos DB for NoSQL was planned as Serverless.

## Semantic cache (Redis)

A question with a similar meaning gets the stored answer without running retrieval and generation.

**Create the Azure Managed Redis instance** (modules and clustering cannot be changed later):
- Tier Balanced B0, public network access (learning only)
- Module **RediSearch**, clustering policy **Enterprise**, eviction **NoEviction**
- Enable **Access keys authentication**; connect on port `10000` with TLS (`rediss://`)

**Settings:** `distance_threshold=0.12`, `ttl=3600` seconds, version tag `rag-v1` (change it, or run `cache.clear()`, to drop old answers).

**Threshold tuning:** label question pairs as same or different meaning, measure cosine distance, and take the highest hit rate with **zero false hits**. The pairs in the notebook are only a small demo set; use 50-100 real questions for real tuning.

**Why not `set_llm_cache`:** it matches on the whole prompt, including the context. Here only the question is matched.

## Tracing

**Application Insights** (`langchain-azure-ai`):

- Create the tracer and attach it with `app_pg.with_config({"callbacks": [tracer]})`, then call that object.
- Here another library had already set an OpenTelemetry provider, so the tracer skipped the Azure setup and nothing reached Azure. Adding `AzureMonitorTraceExporter` to the provider (cell near the top of the notebook) fixed it.
- That earlier OTLP exporter is still attached, so spans also go to its endpoint. Find out where that is before tracing real data.
- To check delivery, set the `azure.monitor` logger to `INFO` and look for `Transmission succeeded`.

**LangSmith** needs only environment variables. A `403 Forbidden` here was caused by the wrong region: an AWS-region account needs `LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com`.

Traces contain questions, retrieved context and user facts. Do not send company or customer data without permission.

## Guardrails

| Layer | What it does | Where |
|---|---|---|
| Azure AI Foundry guardrail | Content filters and jailbreak detection on the model deployment | Azure portal |
| Query router | Sends personal or unsafe questions to `Block` | `langraph_x.ipynb` |
| System prompt | Answer only from context, cite pages, refuse off-topic, no personal data | `Generate` node |
| Judge | Scores the answer and can trigger another retrieval | `checkCompleteNess` node |
| DeepTeam | Prompt injection, privacy and topic guards | `azure_rag.ipynb` (not in the current graph) |
| DeepEval faithfulness | Checks the answer against the context; planned to run offline | `azure_rag.ipynb` |

**Lesson:** the Azure input filter also scans the retrieved context. The PII "Person" filter blocked normal questions because the paper contains author names, so the PII control was removed. Add PII protection back for any customer data.

Prompt rules are a soft control. They do not guarantee anything.

## Setup

`requirements.txt`:

```text
python-dotenv
pandas
numpy
seaborn
matplotlib
openai
pydantic
langchain-core
langchain-openai
langchain-community
langchain-classic
langchain-text-splitters
langchain-chroma
langchain-docling
langchain-cohere
langchain-redis
langgraph
langgraph-checkpoint-postgres
psycopg[binary,pool]
langchain-azure-cosmosdb
langchain-azure-ai[opentelemetry]
azure-monitor-opentelemetry-exporter
langsmith
pymupdf
redis
azure-search-documents
azure-storage-blob
azure-cosmos
azure-ai-documentintelligence
deepeval
deepteam
sentry-sdk<3
```

`.env` (never commit it, never put it in a Docker image):

```text
OPENAI_API_KEY=            # Azure OpenAI key
AZURE_OPENAI_ENDPOINT=
AZURE_SEARCH_ENDPOINT=
AZURE_SEARCH_KEY=
AZURE_STORAGE_CONNECTION_STRING=
AZURE_DI_ENDPOINT=
AZURE_DI_KEY=
REDIS_HOST=                # host name only, without the port
REDIS_KEY=
POSTGRES_URL=              # postgresql://user:password@host:5432/postgres?sslmode=require
APPLICATION_INSIGHTS_CONNECTION_STRING=
LANGSMITH_TRACING=         # true or false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=
LANGSMITH_ENDPOINT=        # needed outside the default US region
COSMOS_ENDPOINT=           # Cosmos memory and experiments
COSMOS_KEY=
COHER_API_KEY=             # only for the Cohere rerank experiment
```

## Problems we hit and their fixes

| Error | Cause | Fix |
|---|---|---|
| `Unknown option 'profiles_sample_rate'` | `sentry-sdk` 3.x with DeepTeam | `pip install "sentry-sdk<3"` |
| Guards return 404 or 401 | Judge model had the wrong endpoint or key | Build the judge from the same Azure settings as the LLM |
| 400 `content_filter` | Azure filter, here the PII Person category | Read `e.body` to see which category, then adjust the guardrail |
| `'QueryType' object has no attribute 'page'` | `query_llm` was overwritten by the router | Separate names: `query_llm` and `router_llm` |
| Redis `TimeoutError` | Public network access was off | Administration > Networking > enable |
| `unknown command 'FT.INFO'` | RediSearch module not enabled | Create a new instance with RediSearch |
| `KeyError: 'user_id'` | `user_id` missing from `MyState` or from the input | Add it to both |
| `relation "checkpoints" does not exist` | `setup()` not called | `checkpointer.setup()` |
| Chat memory not working | Compiled with `cache=` or no `messages` in the input | Use `checkpointer=` and send a `HumanMessage` |
| Old wrong answer keeps returning | Served from the semantic cache | `cache.clear()` |
| No traces in Application Insights | Another tracer provider was already set | Add `AzureMonitorTraceExporter` to it |
| LangSmith `403 Forbidden` | Wrong region endpoint | Set `LANGSMITH_ENDPOINT` |
| Answer missing although indexed | Wrong variable (`p_id` mix-up) in `getParent` | Use the parent ID to read the blob |

## Known limitations and next steps

- The router still sends "personal information" to `Block`, so sharing or asking your own name can be refused.
- `ask()` ignores its `thread_id` and `user_id` arguments: it uses the global `config` and user `"123"`. Pass them through before testing memory across threads.
- The semantic cache is shared by all users. For user-specific answers, add `user_id` to the cache tag.
- `saveCache` also stores "I don't know" and error replies from the RAG path.
- The `rewrite_question` prompt can change the meaning of a question that was already complete.
- `remember` runs before the router, adds one LLM call per question, and can save facts from a message that is later blocked.
- Judge scores and suggestions accumulate within a thread.
- LangGraph topics still to add: tools and `ToolNode`, human-in-the-loop, streaming, parallel nodes, subgraphs.
- Move the notebook code into Python modules, add an API, and package it with Docker.

## Cost

Delete the Azure resources (especially Redis, AI Search and PostgreSQL) when you finish practising.
