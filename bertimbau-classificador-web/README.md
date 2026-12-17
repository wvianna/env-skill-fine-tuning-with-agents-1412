# Laboratório de Classificação Inteligente — BERTimbau

Aplicação web para demonstrar a classificação automática de problemas técnicos em quatro
categorias (**HARDWARE**, **SOFTWARE**, **REDE**, **INFRAESTRUTURA**) usando um modelo
BERTimbau (`neuralmind/bert-base-portuguese-cased`) com adaptador LoRA treinado em
`../hpc-finetuning-bert/models/bertimbau-lora`.

Toda classificação é uma inferência real do modelo. A interface exibe categoria prevista,
probabilidades, tempo de inferência, pipeline conceitual, gráfico interativo e histórico da sessão.

Na interface é possível escolher entre o **modelo refinado (BERTimbau + LoRA)** e o **modelo
original (BERTimbau sem fine-tuning)** — este último é inferência real, mas o classificador foi
inicializado aleatoriamente, então o desempenho baixo é esperado. Para subir/parar tudo pela raiz
do repositório, use `../start-web.sh` e `../stop-web.sh`.

## Arquitetura

```mermaid
flowchart LR
    U[Usuário] --> F[Frontend Vue 3]
    F -->|POST /api/classify| B[Backend FastAPI]
    B --> C[ProblemClassifier]
    C --> T[Tokenizer BERTimbau]
    C --> M[Base BERTimbau + Adaptador LoRA]
    B -->|JSON| F
    F --> D[Dashboard: resultado, gráfico, histórico, indicadores]
```

- **Backend** (`backend/app/`):
  - `main.py`: aplicação FastAPI, CORS, rotas, serving do frontend compilado.
  - `classifier.py`: carrega tokenizer + base + adaptador uma única vez no startup; inferência em CPU/GPU.
  - `schemas.py`: modelos de entrada/saída.
  - `config.py`: configuração por variáveis de ambiente.
  - `dependencies.py`: valida se o modelo está carregado (503 caso contrário).
- **Frontend** (`frontend/`): Vue 3 + Vite + TypeScript + Tailwind CSS + ECharts + lucide-vue-next.
- **Testes** (`tests/`): pytest com inferência real nos endpoints.

## Tecnologias

- Backend: Python 3.11, FastAPI, Uvicorn, PyTorch 2.3.1, Transformers 4.42.4, PEFT 0.11.1.
- Frontend: Vue 3, Vite 5, TypeScript 5, Tailwind CSS 3, ECharts 5, lucide-vue-next.
- Testes: pytest + httpx (`TestClient`).

## Pré-requisitos

- Python 3.11 com as dependências de `backend/requirements.txt` (neste workspace, usar o venv
  `../hpc-finetuning-bert/.venv`).
- Node.js 18+ e npm 9+.
- Modelo base `neuralmind/bert-base-portuguese-cased` em cache do Hugging Face (`~/.cache/huggingface`)
  ou com internet para baixá-lo uma primeira vez.
- Adaptador LoRA em `../hpc-finetuning-bert/models/bertimbau-lora` (ou caminho em `MODEL_DIR`).

## Configuração do modelo

Copie `.env.example` para `.env` (na raiz de `bertimbau-classificador-web/`) e ajuste se necessário:

| Variável | Default | Descrição |
|---|---|---|
| `MODEL_DIR` | `../hpc-finetuning-bert/models/bertimbau-lora` | Caminho do adaptador; relativo à raiz do projeto web |
| `BASE_MODEL_NAME` | `neuralmind/bert-base-portuguese-cased` | Modelo base |
| `MAX_LENGTH` | `128` | Comprimento máximo de tokens (igual ao treino) |
| `MAX_TEXT_CHARS` | `5000` | Limite de caracteres do texto de entrada |
| `HOST` | `0.0.0.0` | Interface de escuta |
| `PORT` | `8000` | Porta |
| `CORS_ORIGINS` | `*` | Origens permitidas, separadas por vírgula |
| `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` | `1` | Defaults offline; defina `0` se precisar baixar o modelo base |

O mapeamento de classes é fixo e preserva o treinamento:
`0 = HARDWARE`, `1 = SOFTWARE`, `2 = REDE`, `3 = INFRAESTRUTURA`.

## Instalação

```bash
# Backend (dependências já compatíveis no venv existente do treino)
../hpc-finetuning-bert/.venv/bin/pip install -r backend/requirements.txt

# Frontend
cd frontend
npm install
npm run build
cd ..
```

## Inicialização

### Backend (escuta em `0.0.0.0:8000`)

```bash
./backend/run.sh
# ou explicitamente:
cd backend
../hpc-finetuning-bert/.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Se `frontend/dist` existir, o backend serve o dashboard em `http://<host>:8000/`. Documentação
interativa da API em `http://<host>:8000/docs`.

### Frontend em desenvolvimento (porta 5173, bind `0.0.0.0`, proxy `/api` → `127.0.0.1:8000`)

```bash
cd frontend
npm run dev
```

## Exemplos de utilização

```bash
curl -s http://127.0.0.1:8000/api/health
curl -s http://127.0.0.1:8000/api/model-info
curl -s -X POST http://127.0.0.1:8000/api/classify \
  -H 'Content-Type: application/json' \
  -d '{"text": "O computador não liga e não apresenta nenhum sinal de funcionamento."}'
```

Resposta de `/api/classify` (envie `"model": "base"` para o modelo original; default é `"fine-tuned"`):

```json
{
  "predicted_class": "HARDWARE",
  "confidence": 0.989,
  "probabilities": {
    "HARDWARE": 0.989,
    "SOFTWARE": 0.001,
    "REDE": 0.009,
    "INFRAESTRUTURA": 0.0004
  },
  "inference_time_ms": 202.9,
  "model": "fine-tuned"
}
```

Erros: texto vazio/espaços ou acima do limite → `422`; modelo não carregado → `503`; falha de
inferência → `500` com mensagem amigável.

## Testes

```bash
../hpc-finetuning-bert/.venv/bin/python -m pytest -q
```

## Como escutar em `0.0.0.0`

- Backend: `HOST=0.0.0.0` (default) ou `uvicorn ... --host 0.0.0.0`.
- Frontend dev: `vite.config.ts` define `server.host = '0.0.0.0'` e porta `5173`.
- Produção simples: `npm run build` em `frontend/` e depois inicie apenas o backend; ele serve
  o build estático em `/` na porta `8000`.

## Solução de problemas

- **Modelo não carregado (503)**: confira `MODEL_DIR` (deve conter `adapter_config.json` e
  `adapter_model.safetensors`) e os logs do servidor. Sem internet, garanta o cache do modelo base
  ou defina `HF_HUB_OFFLINE=0` temporariamente para baixá-lo.
- **API indisponível no dashboard**: verifique se o backend está rodando em `127.0.0.1:8000`
  (dev server faz proxy de `/api`) ou se acessou via `http://<host>:8000/` após o build.
- **Erro de CORS**: ajuste `CORS_ORIGINS` com a origem do navegador.
- **Porta ocupada**: altere `PORT` no backend e o alvo do proxy em `frontend/vite.config.ts`.

## Limitações

- Histórico e indicadores ficam apenas em memória do navegador (recarregar a página limpa a sessão).
- Pipeline e diagrama do BERTimbau são representações conceituais; a única medição real é
  `inference_time_ms` retornado pela API.
- Em ambiente sem GPU, a inferência ocorre em CPU (requisição sequencial).
