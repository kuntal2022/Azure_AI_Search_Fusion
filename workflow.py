
"""HTML workflows for creating Azure resources. Import and call inside a notebook."""

from IPython.display import HTML, display

def show_rag_flow():
    ingestion = [
        ("PDF", "attention.pdf"),
        ("Azure Document Intelligence", "prebuilt-layout, markdown output"),
        ("Parent chunks", "3000 chars, kept in parent_store"),
        ("Child chunks", "1000 chars"),
        ("Embeddings", "text-embedding-3-small"),
        ("Azure AI Search", "index: rag-child-chunks"),
    ]
    query = [
        ("Question", "user input"),
        ("Multi-query", "1 question becomes 4"),
        ("Hybrid search", "BM25 + vector (RRF)"),
        ("MMR", "relevant and diverse chunks"),
        ("FlashRank", "rerank"),
        ("Parent lookup", "child to parent using parent_id"),
        ("Contextual compression", "keep only relevant text"),
        ("LLM answer", "gpt-4.1-mini"),
    ]

    def column(title, steps, color):
        arrow = '<div style="font-size:20px;color:#555;">&#8595;</div>'
        boxes = arrow.join(
            f'<div style="border:2px solid {color};border-radius:8px;padding:8px;width:260px;'
            f'background:#fff;color:#111;"><b>{name}</b><br><small>{note}</small></div>'
            for name, note in steps
        )
        return (
            '<div style="display:flex;flex-direction:column;align-items:center;">'
            f'<h3 style="color:{color};">{title}</h3>{boxes}</div>'
        )

    html = (
        '<div style="display:flex;gap:60px;align-items:flex-start;text-align:center;'
        'background:#f7f7f7;padding:20px;border-radius:10px;">'
        + column("1. Ingestion (once)", ingestion, "#1f77b4")
        + column("2. Query (every question)", query, "#2ca02c")
        + "</div>"
    )
    display(HTML(html))




def _show_flow(title, steps, color):
    """Render a vertical flow chart from a list of (step, note) tuples."""
    arrow = '<div style="font-size:20px;color:#555;">&#8595;</div>'
    boxes = arrow.join(
        f'<div style="border:2px solid {color};border-radius:8px;padding:8px;width:340px;'
        f'background:#fff;color:#111;"><b>{number}. {name}</b><br><small>{note}</small></div>'
        for number, (name, note) in enumerate(steps, start=1)
    )
    display(HTML(
        '<div style="display:flex;flex-direction:column;align-items:center;text-align:center;'
        'background:#f7f7f7;padding:20px;border-radius:10px;">'
        f'<h3 style="color:{color};">{title}</h3>{boxes}</div>'
    ))


def show_ai_search_flow():
    _show_flow("Azure AI Search", [
        ("Azure portal", 'Search "AI Search" and open Foundry IQ (Azure AI Search)'),
        ("Create", "Select subscription and resource group"),
        ("Service name", "Must be globally unique"),
        ("Location", "Pick a nearby region"),
        ("Pricing tier", "Free (F) for practice"),
        ("Review + create", "Wait for deployment to finish"),
        ("Copy endpoint", "Overview > Url"),
        ("Copy key", "Settings > Keys > admin key"),
        ("Update .env", "AZURE_SEARCH_ENDPOINT, AZURE_SEARCH_KEY"),
    ], "#1f77b4")


def show_blob_storage_flow():
    _show_flow("Azure Blob Storage", [
        ("Azure portal", "Storage accounts > + Create"),
        ("Basics", "Resource group, unique name (lowercase letters and numbers)"),
        ("Primary service", "Azure Blob Storage or Azure Data Lake Storage"),
        ("Performance and redundancy", "Standard, LRS"),
        ("Review + create", "Then click Go to resource"),
        ("Create container", "Data storage > Containers > parent-store"),
        ("Copy connection string", "Security + networking > Access keys"),
        ("Update .env", "AZURE_STORAGE_CONNECTION_STRING"),
    ], "#2ca02c")


def show_document_intelligence_flow():
    _show_flow("Azure Document Intelligence", [
        ("Azure portal", 'Search "Document Intelligence" > + Create'),
        ("Basics", "Resource group, region, unique name"),
        ("Pricing tier", "F0: only first 2 pages per file, S0: full document (paid)"),
        ("Review + create", "Then click Go to resource"),
        ("Copy endpoint and key", "Resource Management > Keys and Endpoint"),
        ("Update .env", "AZURE_DI_ENDPOINT, AZURE_DI_KEY"),
    ], "#9467bd")


def show_cosmos_db_flow():
    _show_flow("Azure Cosmos DB", [
        ("Azure portal", 'Search "Azure Cosmos DB" > + Create'),
        ("Choose API", "Azure Cosmos DB for NoSQL"),
        ("Basics", "Resource group, unique account name, region"),
        ("Capacity", "Provisioned throughput with Free Tier discount applied"),
        ("Review + create", "Then click Go to resource"),
        ("Create database", "Data Explorer > New Database > rag-db"),
        ("Create container", "parent-store, partition key /id"),
        ("Copy URI and key", "Settings > Keys > URI and PRIMARY KEY"),
        ("Update .env", "COSMOS_ENDPOINT, COSMOS_KEY"),
        ("Install SDK", "pip install azure-cosmos"),
    ], "#d62728")