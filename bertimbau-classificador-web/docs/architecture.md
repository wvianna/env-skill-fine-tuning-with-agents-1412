# Arquitetura

## Visão geral

Aplicação cliente-servidor composta por:

- **Frontend** Vue 3 (Vite + TypeScript + Tailwind + ECharts) em `frontend/`.
- **Backend** FastAPI em `backend/app/`, que carrega o modelo uma única vez no startup e expõe a API.
- **Motor de inferência** em `backend/app/classifier.py` (BERTimbau + adaptador LoRA via PEFT).
- **Modelo** externo ao projeto, referenciado por `MODEL_DIR`.

```mermaid
flowchart TD
    A[Usuário] --> B[Dashboard Vue 3]
    B -->|POST /api/classify| C[FastAPI]
    C --> D[Validação de entrada]
    D --> E[ProblemClassifier]
    E --> F[Tokenizer BERTimbau]
    F --> G[Modelo base + LoRA]
    G --> H[Softmax e argmax]
    H --> I[ClassifyResponse JSON]
    I --> B
```

## Backend

| Arquivo | Responsabilidade |
|---|---|
| `app/main.py` | App FastAPI, lifespan de carregamento, CORS, rotas `/api/*`, StaticFiles de `frontend/dist` |
| `app/classifier.py` | `ProblemClassifier`: `load()`, `predict()`, mapeamento canônico das classes |
| `app/schemas.py` | `ClassifyRequest`, `ClassifyResponse`, `HealthResponse`, `ModelInfoResponse` |
| `app/config.py` | `Settings` a partir de variáveis de ambiente; resolve `MODEL_DIR` relativo à raiz do projeto |
| `app/dependencies.py` | `get_classifier`: retorna 503 se o modelo não estiver carregado |

### Endpoints

- `POST /api/classify`: recebe `{"text": "..."}` e retorna `predicted_class`, `confidence`,
  `probabilities` (4 classes em ordem canônica) e `inference_time_ms` (medido em volta de
  tokenização + forward + softmax).
- `GET /api/health`: `status` (`ok`/`degraded`), `model_loaded`, `device`.
- `GET /api/model-info`: nome/base, arquitetura, número e lista de classes, estado de carregamento,
  device, `max_length`, `max_text_chars`. Não expõe caminhos absolutos nem variáveis de ambiente.

### Ciclo de vida do modelo

1. `lifespan` instancia `ProblemClassifier` e chama `load()`.
2. Carrega tokenizer do diretório do adaptador, modelo base `local_files_only=True` com
   `num_labels=4`, e o adaptador com `PeftModel.from_pretrained`.
3. Valida `model.config.num_labels == 4`; move para `cuda` se disponível, senão `cpu`; chama `eval()`.
4. Inferência em `torch.inference_mode()`, uma solicitação por vez.
5. Falha no carregamento não derruba o processo: o estado fica sem modelo e as rotas de
   classificação respondem `503`.

### Validação e erros

- Texto vazio/só espaços → `422`.
- Texto acima de `MAX_TEXT_CHARS` (default 5000) → `422`.
- Modelo não carregado → `503`.
- Erro de inferência → `500` com mensagem genérica (stack trace apenas nos logs).
- Frontend usa `AbortController` com timeout de 30 s e valida o formato da resposta.

## Frontend

| Caminho | Responsabilidade |
|---|---|
| `src/services/api.ts` | Cliente HTTP (`/api`), timeout, validação de resposta, `ApiError` |
| `src/composables/useClassification.ts` | Estado da aplicação, polling de health (10 s), fila de submissão, histórico e métricas derivadas |
| `src/views/DashboardView.vue` | Composição do dashboard |
| `src/components/HeaderBar.vue` | Cabeçalho institucional e indicadores reais |
| `src/components/InputPanel.vue` | Entrada, contadores, exemplos, botões |
| `src/components/ProcessingPipeline.vue` | Pipeline conceitual com estados aguardando/processando/concluído/erro |
| `src/components/ResultPanel.vue` | Resultado da classificação |
| `src/components/ProbabilityChart.vue` | Gráfico ECharts de barras horizontais |
| `src/components/BertimbauConcept.vue` | Diagrama conceitual do BERTimbau |
| `src/components/HistoryTable.vue` | Histórico em memória da sessão |
| `src/components/MetricsPanel.vue` | Indicadores derivados do histórico |

Cores por categoria: HARDWARE azul, SOFTWARE roxo, REDE verde, INFRAESTRUTURA laranja.

## Fluxo de dados

1. Usuário digita/seleciona exemplo e submete.
2. Frontend limpa resultado e erro anteriores, inicia o pipeline como `processing`.
3. `POST /api/classify` executa inferência real.
4. Em sucesso: resultado, gráfico, indicadores e histórico são atualizados; pipeline `done`.
5. Em falha: pipeline `error`, resultado permanece vazio e a mensagem é exibida.

## Deployment local

- Produção simples: `npm run build` e backend serve `frontend/dist` em `/` na porta 8000.
- Desenvolvimento: Vite em `0.0.0.0:5173` com proxy `/api` para `127.0.0.1:8000`.
