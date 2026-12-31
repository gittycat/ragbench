# RAGBench

RAGBench is a self-hosted RAG system. Upload documents, ask questions, and get
answers with citations. It includes an evaluation service, so you can change a
model or a setting and measure whether the answers improved.

This is a research project. It is not meant for production and has no user
authentication.

## Main features

- **Evaluation:** scores retrieval, faithfulness, correctness, latency and cost on
  public datasets or your own questions, and compares runs with confidence
  intervals.
- **Hybrid search:** BM25 and vector search in a single PostgreSQL database,
  followed by a reranker.
- **Local embeddings and reranking:** by default, the only calls to an outside API
  are to the LLM that writes the answers and the one that judges them.
- **Privacy controls:** evaluations that could send your documents to a third-party
  judge are refused by default. PII masking for OpenAI and Anthropic is optional.
- **Swappable models:** the LLM, embedding model, reranker and judge are set in
  `config.yml`.

It reads PDF, Word, PowerPoint, Excel, HTML, Markdown, AsciiDoc and plain text.

## Installation

You need Docker, [just](https://github.com/casey/just) and an OpenAI API key.

The embedding image is for ARM machines such as Apple Silicon Macs. On x86, first
change the `tei` image in `docker-compose.yml` to
`ghcr.io/huggingface/text-embeddings-inference:cpu-1.9`.

1. Clone the repository:

   ```bash
   git clone https://github.com/gittycat/ragbench.git
   cd ragbench
   ```

2. Create the secret files, using your own OpenAI key:

   ```bash
   echo -n "sk-..." > secrets/OPENAI_API_KEY
   touch secrets/ANTHROPIC_API_KEY   # must exist, can stay empty
   echo -n "ragbench_admin" > secrets/POSTGRES_SUPERUSER
   openssl rand -hex 24 | tr -d '\n' > secrets/POSTGRES_SUPERPASSWORD
   echo -n "ragbench_app" > secrets/RAG_SERVER_DB_USER
   openssl rand -hex 24 | tr -d '\n' > secrets/RAG_SERVER_DB_PASSWORD
   ```

3. Download the models (about 1.2 GB, once) and start:

   ```bash
   just init
   just up
   ```

4. Open http://localhost:8000 and upload a file. There are a few in
   `sample_documents/`.

`just down` stops everything and keeps your data. `just` lists the other commands.

## Documentation

- [Operator guide](docs/guide/INDEX.md): configuration, evaluations, troubleshooting
- [AWS deployment](infra/README.md)
- [Internal documentation](docs/internal/INDEX.md): architecture, APIs, development
- [Known issues](docs/suggestions.md)

## License

[MIT](LICENSE.md)
