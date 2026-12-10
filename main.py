import argparse
from dotenv import load_dotenv
from document_store import ingest_documents
from graph import build_graph

# Load env variables (ensures API keys are set before running)
load_dotenv()

def run_query(question: str):
    """Run a query through the self-healing RAG pipeline."""
    app = build_graph()
    
    print(f"\n--- Running Pipeline for: '{question}' ---\n")
    
    # Run the graph
    inputs = {
        "question": question,
        "documents": [],
        "graph_hits": [],
        "generation": "",
        "retry_count": 0
    }
    
    result = app.invoke(inputs)
    
    print("\n--- Final Answer ---\n")
    print(result.get("generation", "No generation found."))
    print("\n--------------------\n")


def main():
    parser = argparse.ArgumentParser(description="Self-Healing RAG Pipeline")
    parser.add_argument(
        "--ingest", 
        action="store_true", 
        help="Ingest documents from the data/ directory into ChromaDB"
    )
    parser.add_argument(
        "--query", 
        type=str, 
        help="Query the RAG pipeline"
    )
    
    args = parser.parse_args()
    
    if args.ingest:
        print("Starting document ingestion...")
        ingest_documents()
        
    if args.query:
        run_query(args.query)
        
    if not args.ingest and not args.query:
        parser.print_help()

if __name__ == "__main__":
    main()
