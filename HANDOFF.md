# HANDOFF — estudo de caso fine-tuning BERTimbau/LoRA (Escola de Sagres)

## Objetivo

Implementar e executar o estudo de caso em `docs/memorial.md`: classificador de
solicitações técnicas (`HARDWARE`, `SOFTWARE`, `REDE`, `INFRAESTRUTURA`) com
fine-tuning do BERTimbau via LoRA, ambiente Spack e Slurm (1 e 2 GPUs NVIDIA A2).

## Estado atual

`CONCLUÍDO` para o fluxo do memorial: ambiente instalado, treinamento 1 GPU e
2 GPUs executados, avaliação e inferência realizadas no cluster.

`CONCLUÍDO` para a interface web (`docs/memorial-web-interface.md`): aplicação
em `bertimbau-classificador-web/` (backend FastAPI + frontend Vue 3) validada
com inferência real e em navegador; serviço em execução em `0.0.0.0:8000`.
Inclui seleção entre modelo refinado (LoRA) e original, scripts `start-web.sh` /
`stop-web.sh` na raiz e documentação raiz atualizada.

## Execuções realizadas (2026-12-16)

| Job | Script | Estado | Elapsed | Resultado |
|---|---|---|---:|---|
| 27753 | `finetuning_a2.slurm` | CANCELLED | 1:10 | cancelado: retries de rede (nó sem internet) |
| 27754 | `finetuning_a2.slurm` | COMPLETED | 12 s | piloto 240 reg./5 ép.: `train_runtime=5,356 s`, `eval_f1=0,8155` |
| 27755 | `finetuning_2gpu.slurm` | COMPLETED | 13 s | piloto DDP: `train_runtime=3,320 s`, `eval_f1=0,7389` |
| 27756 | `evaluate_a2.slurm` | COMPLETED | 11 s | piloto: original F1 0,2260; LoRA F1 0,6832 |
| 27757 | `finetuning_a2.slurm` | COMPLETED | 54 s | 800 reg./15 ép., 1 GPU: `train_runtime=47,10 s`, `eval_f1=0,9917` |
| 27758 | `finetuning_2gpu.slurm` | COMPLETED | 38 s | 800 reg./15 ép., 2 GPUs: `train_runtime=24,88 s`, `eval_f1=1,0000` |
| 27759 | `evaluate_a2.slurm` | COMPLETED | 12 s | primeira avaliação do experimento final |
| 27760 | `evaluate_a2.slurm` | COMPLETED | 12 s | avaliação com `set_seed(42)` (base determinística) |
| 27761 | `finetuning_a2.slurm` | COMPLETED | 53 s | 1 GPU: `train_runtime=47,42 s`, 177,13 amostras/s, 526,23 MiB, `eval_f1=0,9917` |
| 27762 | `finetuning_2gpu.slurm` | COMPLETED | 38 s | 2 GPUs: `train_runtime=25,16 s` (1,885×), 333,92 amostras/s, 835,88 MiB/GPU, `eval_f1=1,0000` |
| 27763 | `evaluate_a2.slurm` | COMPLETED | 11 s | teste (120): original F1 0,1155; LoRA 1 GPU 0,9917; LoRA 2 GPUs 0,9833 |

Os jobs 27761/27762 foram reexecuções para registrar a memória de pico por GPU
adicionada em `src/train.py`; os adaptadores finais são os desses jobs.
Inferência (`src/predict.py`) com os 4 exemplos do memorial: classes corretas
(verificado na versão anterior ao experimento ampliado).

## Decisões e hipóteses

- Dataset sintético ampliado para 800 registros (200/classe, seed 42), gerado
  por `scripts/generate_data.py`; divisão 560/120/120.
- `src/train.py` com `--epochs 15` por padrão.
- `evaluate.py` usa `set_seed(42)` para reprodutibilidade do modelo original.
- `HIPÓTESE:` `src/train_ddp.py` incluído (citado na seção 13, ausente da árvore).
- `HIPÓTESE:` `--mem=32G`, `--cpus-per-task=8`, `--time=00:30:00`, nó
  `pedro-alvares-cabral`.
- `spack.yaml` com `python@3.11.9` + CUDA externo `12.4.1`; `spack.lock` gerado.
- `.venv` criado com Python do Spack (`python@3.11.9`) e `requirements.txt`.
- `HF_HUB_OFFLINE=1` e `TRANSFORMERS_OFFLINE=1` nos jobs (nó GPU sem internet;
  modelo pré-cacheado no login em `~/.cache/huggingface`).
- `slurm/evaluate_a2.slurm` adicionado; avalia também o adaptador DDP.
- Critério de seleção de melhor modelo por `f1` na validação; `fp16=False`.
- Relatório consolidado em `hpc-finetuning-bert/RELATORIO_COMPARATIVO.md`.
- Artigo em `hpc-finetuning-bert/article/` (LaTeX; figuras TikZ; BibTeX
  clássico; `article/main.pdf` versionado no git, 11 páginas, com matrizes de
  confusão, curva de F1 e custo/ganho de memória).

## Validações executadas

- `tests/test_data.py` (unittest, LOCAL): 2 testes OK (800 registros).
- `validate-sbatch.sh`: APROVADO COM RESSALVAS (GRES não verificável estaticamente).
- `bash -n` e `py_compile`: OK.
- Jobs 27757–27763 `COMPLETED` com exit 0:0 (`sacct`).
- Métricas em `results/metrics.json`, `results/metrics_ddp.json`,
  `results/training_metrics.json`, `results/training_metrics_ddp.json`;
  adaptadores em `models/bertimbau-lora` e `models/bertimbau-lora-ddp`.
- Compilação do artigo: `pdflatex` + `bibtex` sem erros, sem warnings e sem
  overfull; 9 referências citadas e resolvidas.

## Interface web — `bertimbau-classificador-web/` (2026-12-17)

- Backend FastAPI (`backend/app/`): modelo carregado uma vez no `lifespan`
  (`AutoTokenizer` do adaptador + base `neuralmind/bert-base-portuguese-cased`
  em cache offline + `PeftModel.from_pretrained`), `model.eval()`,
  `torch.inference_mode()`, mapeamento canônico
  `0=HARDWARE, 1=SOFTWARE, 2=REDE, 3=INFRAESTRUTURA` (igual a `src/train.py`),
  `max_length=128`. Endpoints `POST /api/classify`, `GET /api/health`,
  `GET /api/model-info`; validação 422 (vazio/longo), 503 (modelo não
  carregado), 500 amigável. Config por `.env`/variáveis (`MODEL_DIR`, `HOST`
  default `0.0.0.0`, `PORT` default `8000`, `CORS_ORIGINS`, limites).
  `backend/run.sh` inicia uvicorn em `0.0.0.0:8000`; se `frontend/dist` existir,
  serve o dashboard em `/`.
- Frontend (`frontend/`): Vue 3 + Vite 5 + TypeScript + Tailwind 3 + ECharts +
  lucide-vue-next. Cabeçalho com estado real da API/modelo/última inferência,
  entrada com contadores e 4 exemplos, pipeline conceitual (7 etapas; sem tempos
  fictícios), painel de resultado, gráfico horizontal, painel conceitual do
  BERTimbau, histórico em memória, indicadores de sessão, tratamento de erros
  com `AbortController` (30 s), acessibilidade/responsividade. Dev server em
  `0.0.0.0:5173` com proxy `/api` → `127.0.0.1:8000`.
- Dependências Python novas instaladas apenas no venv existente
  `hpc-finetuning-bert/.venv` (`fastapi`, `uvicorn`, `pytest`, `httpx`);
  frontend com `frontend/node_modules`. Nada em `hpc-finetuning-bert/` foi
  alterado.
- Documentação: `bertimbau-classificador-web/README.md`, `docs/architecture.md`,
  `docs/model-integration.md`, `docs/user-guide.md`, `.env.example`, `.gitignore`.
- Validações executadas:
  - `pytest -q` → `7 passed` (inferência real; formato, soma das probabilidades,
    argmax, exemplos, 422, 503, carga única do modelo).
  - Backend em `0.0.0.0:8000` confirmado via `ss`; `/api/health`,
    `/api/model-info` (sem caminhos locais), `/` e assets 200; `npm run build`
    limpo (`vue-tsc` + `vite`).
  - Navegador: exemplo 2 → SOFTWARE 99,85% (34,43 ms), histórico e indicadores
    atualizados, canvas do gráfico renderizado, sem overflow horizontal.
  - Exemplos do memorial (inferência real): 1 → HARDWARE 0,9893; 2 → SOFTWARE
    0,9985; 3 → REDE 0,9761; 4 → REDE 0,9543 (o modelo prediz REDE para o
    exemplo 4; mesmo resultado em `src/predict.py`, não é defeito da aplicação).
  - Tempos de inferência variaram de ~35 ms a ~4,8 s em CPU no nó `mgt1`
    compartilhado (contenção/host); a primeira chamada tende a ser mais lenta.
- Achados residuais: aviso de chunk JS > 500 kB no build (sem impacto);
  critérios de UI validados em navegador no desktop, sem teste em dispositivos
  físicos; `logging.basicConfig` no `main.py` garante log `INFO` de carga no
  uvicorn default.

### Seleção de modelo e scripts de operação (2026-12-17)

- Backend: `ProblemClassifier` carrega no startup os dois modelos (tokenizer
  único): `fine-tuned` (base + LoRA) e `base` (BERTimbau original sem
  adaptador, `local_files_only=True`), ambos com `CLASSES` posicional e
  `max_length=128`. Falha em um modelo afeta apenas aquele id.
  `POST /api/classify` aceita `model` (`"fine-tuned"` default, `"base"`;
  inválido → 422; indisponível → 503) e retorna `model`. `/api/health` mantém
  `status`/`model_loaded` (refinado) e adiciona `models_loaded`
  (`{"fine-tuned": bool, "base": bool}`). `/api/model-info` lista `models`
  (id, label, loaded) sem caminhos locais.
- Frontend: `<select id="model-select">` no `InputPanel` com "Modelo refinado
  (BERTimbau + LoRA)" (default) e "Modelo original (BERTimbau sem
  fine-tuning)", aviso de que o original tem classificador inicializado
  aleatoriamente (inferência real, desempenho baixo esperado); modelo exibido
  no `ResultPanel` e coluna "Modelo" no histórico (Refinado/Original).
- Scripts na raiz: `start-web.sh` (prepara venv/deps/node_modules/build quando
  necessário, valida adaptador, inicia uvicorn via `nohup` em `0.0.0.0:8000`,
  grava PID em `.web/web.pid` e log em `.web/web.log`, aguarda `/api/health` até
  180 s, idempotente) e `stop-web.sh` (encerra pelo PID file com TERM/KILL,
  fallback restrito ao backend deste projeto, idempotente).
- Raiz: `README.md` com seção "Interface web (BERTimbau)" e árvore atualizada;
  `.gitignore` com `.web/`, `.env` e `bertimbau-classificador-web/frontend/dist/`.
- Validações executadas:
  - `pytest -q` → `10 passed` (inclui `base`, `model` inválido, 503 por modelo
    indisponível, `models_loaded`, carga única dos dois modelos).
  - `npm run build` limpo; `./start-web.sh` com escuta `0.0.0.0:8000`
    (PID 3365440), `models_loaded` ambos `true`; idempotência verificada;
    `./stop-web.sh` encerrou e nova execução de `start-web.sh` subiu o serviço.
  - API: exemplo 1 → `fine-tuned` HARDWARE 0,9893 (258,73 ms); `base` REDE
    0,3207 (34,31 ms).
  - Navegador: seletor presente; `base` → HARDWARE 30,81% (52,23 ms), histórico
    "Original"; `fine-tuned` → HARDWARE 98,93% (250,10 ms), histórico
    "Refinado", aviso do modelo original exibido.
- Risco: sem GPU, os dois modelos ficam em memória em CPU e o startup leva mais
  tempo (~alguns segundos); o serviço agora é operado por `start-web.sh` /
  `stop-web.sh` (o `backend/run.sh` continua disponível).
- Bind da porta 8000: manter `--host 0.0.0.0` (todas as interfaces IPv4;
  verificado em 127.0.0.1, 192.168.0.10, 172.31.251.4 e 172.17.0.1). Não usar
  `::`: o `asyncio.create_server` do Python 3.11 (uvicorn com host/porta) define
  `IPV6_V6ONLY=1` e o socket fica IPv6-only, recusando IPv4.

## Pendências / riscos residuais

- Dataset sintético: F1 de teste não estima generalização.
- Execução única por configuração (uma semente); sem repetições/intervalos.
- No DDP o batch efetivo dobrou (16) e o learning rate não foi reescalado;
  F1 de teste 0,9833 vs 0,9917 (diferença de 1 exemplo).
- Medições em nó compartilhado são indicativas; sem amostragem contínua de
  `nvidia-smi` durante o treino.
- `[AFILIAÇÃO A CONFIRMAR]` no artigo; Mermaid `.mmd` não renderizado (`mmdc`
  ausente — PDF usa figuras TikZ equivalentes).

## Próxima ação

Nenhuma etapa obrigatória pendente. Serviço web em execução em
`0.0.0.0:8000` via `./start-web.sh` (PID em `.web/web.pid`, log em
`.web/web.log`); para encerrar, `./stop-web.sh`. Opcional: repetições com
múltiplas sementes, ajuste de hiperparâmetros do DDP e revisão técnica final
(`70-revisor-seguranca`).
