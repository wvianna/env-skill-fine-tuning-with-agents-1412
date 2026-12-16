# Artigo científico — fine-tuning do BERTimbau com LoRA em HPC

Projeto LaTeX do artigo derivado do estudo de caso (`../docs/memorial.md`) e dos
resultados medidos em `../results/`.

## Estrutura

```text
article/
├── main.tex
├── references.bib
├── sections/
│   ├── introduction.tex
│   ├── literature.tex
│   ├── methodology.tex
│   ├── results.tex
│   ├── discussion.tex
│   └── conclusion.tex
├── figures/
│   └── mermaid/           # fontes .mmd (não renderizadas; mmdc ausente)
├── main.pdf               # PDF compilado, versionado no git
├── build/                 # artefatos de compilação (ignorado pelo git)
└── README.md
```

## Compilação

A ferramenta disponível é TeX Live 2018 (`pdflatex`, `latexmk`, `bibtex`), sem
`biblatex`/`biber`, `pgfplots`, `cleveref`, `babel-portuges` nem `microtype`.
Por isso:

- referências com BibTeX clássico (`plain`);
- figuras em TikZ (as fontes Mermaid estão em `figures/mermaid/*.mmd`, mas
  `mmdc` não está instalado; o diagrama compilado é a versão TikZ).

Compilar a partir desta pasta:

```bash
mkdir -p build
pdflatex -interaction=nonstopmode -output-directory=build main.tex
bibtex build/main
pdflatex -interaction=nonstopmode -output-directory=build main.tex
pdflatex -interaction=nonstopmode -output-directory=build main.tex
```

O PDF compilado fica em `build/main.pdf`. Para manter o PDF versionado no git
atualizado, copie-o para `article/main.pdf` (caminho rastreado) após compilar:

```bash
cp build/main.pdf main.pdf
```

## Dados que sustentam os números

| Tabela do artigo | Fonte |
|---|---|
| Configuração | `src/train.py`, `scripts/generate_data.py` |
| Jobs Slurm | `results/slurm-2776*.out`, `sacct` |
| Desempenho 1 × 2 GPUs | `results/training_metrics.json`, `results/training_metrics_ddp.json` |
| Piloto × final | `results/slurm-27754.out`, `results/slurm-27755.out`, `results/training_metrics*.json` |
| Métricas de teste e F1 por classe | `results/metrics.json`, `results/metrics_ddp.json` |

## Pendências declaradas

- `[AFILIAÇÃO A CONFIRMAR]` no rodapé do autor.
- Figuras Mermaid não renderizadas (`mmdc` ausente); versões TikZ no PDF.
- Sem revisão por pares; números obtidos em execução única e nó compartilhado.
