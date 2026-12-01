# DocuMind: Document Q&A with RAG (Week 1: local pipeline)

PDF -> per-page overlapping chunks -> Hugging Face embeddings -> ChromaDB -> top-k retrieval
-> distance threshold -> Groq LLM -> answer with page citations.

## Run
```bash
pip install -r requirements.txt
cp .env.example .env            # add your GROQ_API_KEY
# put PDFs in ./data
python -m src.ingest
python -m src.ask "your question"
pytest                          # chunking tests
```

## Experiments (this is the resume material)
```bash
python -m src.ingest --chunk-size 400 --overlap 80  --collection documind_400
python -m src.ingest --chunk-size 800 --overlap 150 --collection documind_800
python -m eval.run_eval --collection documind_400
python -m eval.run_eval --collection documind_800
```
