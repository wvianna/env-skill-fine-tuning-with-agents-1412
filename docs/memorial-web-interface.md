
# PROMPT MASTER — LABORATÓRIO DE CLASSIFICAÇÃO INTELIGENTE COM BERTIMBAU

## 1. CONTEXTO E OBJETIVO

Desenvolver uma aplicação web moderna, interativa e didática para demonstrar a classificação automática de problemas técnicos utilizando um modelo BERTimbau previamente submetido a fine-tuning.

O modelo já está treinado e deve ser utilizado exclusivamente para realizar inferências.

A aplicação receberá como entrada uma descrição textual de um problema e deverá classificá-lo em uma das quatro categorias:

1. HARDWARE
2. SOFTWARE
3. REDE
4. INFRAESTRUTURA

O objetivo não é simplesmente construir um formulário de classificação, mas criar um verdadeiro laboratório visual de inteligência artificial, permitindo que o usuário acompanhe e compreenda o processo de classificação.

A interface deverá combinar:
- Entrada textual.
- Submissão de requisições.
- Integração real com o modelo.
- Visualização do fluxo de processamento.
- Apresentação das probabilidades.
- Identificação da classe vencedora.
- Histórico das classificações.
- Indicadores de desempenho e disponibilidade.

**Regra fundamental:** não substituir a inferência real por classificações simuladas ou regras baseadas em palavras-chave.

---

## 2. DEFINIÇÃO DAS CATEGORIAS

O sistema deverá trabalhar com quatro classes:

### HARDWARE
Problemas relacionados aos componentes físicos dos computadores e equipamentos.

Exemplos:
- Computador não liga.
- Memória RAM apresenta defeito.
- Disco rígido apresenta falhas.
- Monitor não apresenta imagem.
- Problemas na fonte de alimentação de um computador.

### SOFTWARE
Problemas relacionados aos sistemas operacionais, aplicações, programas e configurações lógicas.

Exemplos:
- Aplicativo apresenta erro durante a execução.
- Sistema operacional não inicializa corretamente.
- Programa apresenta comportamento inesperado.
- Problemas de instalação ou atualização.
- Erros de configuração de software.

### REDE
Problemas relacionados à conectividade, comunicação e serviços de rede.

Exemplos:
- Computador não consegue acessar a internet.
- Falha na resolução DNS.
- Perda de conectividade com servidores.
- Problemas de endereçamento IP.
- Falhas de comunicação entre dispositivos.

### INFRAESTRUTURA
Problemas relacionados à infraestrutura física e tecnológica do ambiente computacional.

Exemplos:
- Falha na alimentação elétrica do datacenter.
- Problemas no sistema de climatização.
- Falha em equipamentos de infraestrutura.
- Problemas no cabeamento estruturado.
- Indisponibilidade de serviços de infraestrutura.

Importante: as definições são referências conceituais. A classificação efetiva deverá ser realizada pelo modelo treinado, respeitando o mapeamento original das classes.

---

## 3. ARQUITETURA DA APLICAÇÃO

Adotar arquitetura cliente-servidor.

### Frontend
Responsável pela interface gráfica, interações e visualizações.

### Backend
Responsável por receber as requisições e disponibilizar os resultados da inferência.

### Motor de inferência
Responsável por carregar e executar o modelo BERTimbau fine-tuned.

### Fluxo geral

```mermaid
flowchart TD
    A[Usuário] --> B[Interface Web]
    B --> C[Descrição do problema]
    C --> D[API Backend]
    D --> E[Pré-processamento]
    E --> F[Tokenizer]
    F --> G[BERTimbau Fine-tuned]
    G --> H[Camada de classificação]
    H --> I[Probabilidades]
    I --> J[Interpretação do resultado]
    J --> K[Resposta JSON]
    K --> B
    B --> L[Dashboard de classificação]
```

Manter separação clara entre interface, comunicação com a API e implementação da inferência.

---

## 4. TECNOLOGIAS SUGERIDAS

### Frontend
- Vue 3.
- Vite.
- TypeScript.
- Tailwind CSS.
- ECharts ou Chart.js.
- Lucide Icons.

### Backend
- Python.
- FastAPI.
- PyTorch.
- Hugging Face Transformers.

### Visualizações
- SVG para elementos gráficos personalizados.
- Mermaid para diagramas conceituais.
- ECharts para gráficos dinâmicos.
- CSS para animações e transições.

As tecnologias são sugestões. Antes de iniciar, verificar os recursos já existentes no workspace e evitar dependências desnecessárias.

---

## 5. IDENTIDADE VISUAL

Criar uma interface com aparência de laboratório de inteligência artificial.

Características desejadas:

- Visual tecnológico e contemporâneo.
- Design profissional.
- Interface intuitiva.
- Animações suaves.
- Gráficos interativos.
- Hierarquia visual bem definida.
- Responsividade.
- Boa legibilidade.
- Identidade visual consistente.

Preferir uma composição visual de dashboard, com painéis independentes e áreas de visualização.

Não utilizar excesso de elementos decorativos.

A aplicação deverá apresentar as seguintes áreas:

1. Cabeçalho institucional.
2. Área de entrada textual.
3. Pipeline de processamento.
4. Painel de classificação.
5. Visualização de probabilidades.
6. Histórico de classificações.
7. Indicadores de desempenho.

---

## 6. CABEÇALHO

Criar um cabeçalho contendo:

**Título:**
Laboratório de Classificação Inteligente

**Subtítulo:**
Classificação automática de problemas técnicos utilizando BERTimbau.

Apresentar indicadores de estado:

- API disponível/indisponível.
- Modelo carregado/não carregado.
- Estado da última inferência.

Os indicadores deverão refletir informações reais do backend.

---

## 7. ÁREA DE ENTRADA DE DADOS

Criar um painel central para entrada da descrição do problema.

Elementos obrigatórios:

- Campo de texto multilinha.
- Placeholder com exemplo de problema técnico.
- Contador de caracteres.
- Contador de palavras.
- Botão "Classificar problema".
- Botão "Limpar".
- Botão "Carregar exemplo".

### Exemplos para demonstração

**Exemplo 1:**
"O computador não liga e não apresenta nenhum sinal de funcionamento."

**Exemplo 2:**
"O sistema operacional apresenta erro ao iniciar um determinado aplicativo."

**Exemplo 3:**
"Não consigo acessar a internet, embora o computador esteja ligado."

**Exemplo 4:**
"O servidor está desligando inesperadamente devido a problemas na alimentação elétrica."

Ao selecionar um exemplo, preencher automaticamente o campo de entrada.

O botão de classificação deverá:

- Permanecer desabilitado quando o campo estiver vazio.
- Impedir submissões duplicadas.
- Exibir animação durante o processamento.
- Enviar a descrição para a API.
- Atualizar os painéis após receber a resposta.

---

## 8. PIPELINE VISUAL DE PROCESSAMENTO

Esta é uma das partes mais importantes da aplicação.

Criar uma representação gráfica animada do processo de classificação.

Apresentar os seguintes componentes:

1. Texto de entrada.
2. Tokenização.
3. Representação vetorial / embeddings.
4. Processamento pelo BERTimbau.
5. Camada de classificação.
6. Distribuição de probabilidades.
7. Resultado final.

### Comportamento visual

Durante a inferência:

- Destacar a etapa atual.
- Animar a transição entre etapas.
- Utilizar indicadores de processamento.
- Marcar etapas concluídas.
- Apresentar o resultado final.

O pipeline deverá possuir estados:

- Aguardando.
- Em processamento.
- Concluído.
- Erro.

Importante: diferenciar etapas conceituais de processamento dos eventos efetivamente observados pelo backend. Não apresentar tempos, ativações ou estados internos fictícios como medições reais do modelo.

---

## 9. PAINEL DE RESULTADO DA CLASSIFICAÇÃO

Após a inferência, apresentar um painel de destaque.

Informações obrigatórias:

- Categoria identificada.
- Probabilidade da classe vencedora.
- Tempo de inferência.
- Descrição original submetida.
- Estado da classificação.

A categoria vencedora deverá receber destaque visual.

Utilizar uma identidade visual consistente para as quatro categorias:

- HARDWARE: azul.
- SOFTWARE: roxo.
- REDE: verde.
- INFRAESTRUTURA: laranja.

As cores deverão ser utilizadas de maneira consistente nos gráficos, indicadores e históricos.

---

## 10. VISUALIZAÇÃO DAS PROBABILIDADES

Criar um gráfico dinâmico de barras horizontais.

Apresentar simultaneamente as quatro categorias.

Exemplo meramente ilustrativo:

| Categoria | Probabilidade |
|---|---:|
| HARDWARE | 8% |
| SOFTWARE | 12% |
| REDE | 75% |
| INFRAESTRUTURA | 5% |

Os valores reais deverão ser obtidos exclusivamente da resposta da API.

### Características do gráfico

- Barras horizontais animadas.
- Valores percentuais.
- Identificação das categorias.
- Destaque da maior probabilidade.
- Atualização automática após cada classificação.
- Tooltips informativos.

Permitir visualizar facilmente a diferença entre a classe vencedora e as demais.

---

## 11. VISUALIZAÇÃO CONCEITUAL DO BERTIMBAU

Criar um painel didático para apresentar o funcionamento conceitual do modelo.

Representar visualmente:

- Entrada textual.
- Tokens.
- Embeddings.
- Transformer.
- Representação contextual.
- Camada de classificação.

Utilizar diagramas, ilustrações vetoriais e animações.

A visualização deverá ajudar o usuário a compreender que o BERT utiliza representações contextuais da linguagem, não apenas correspondência de palavras-chave.

Não afirmar que os elementos ilustrados representam ativações reais ou valores internos extraídos do modelo, salvo quando houver instrumentação específica para isso.

---

## 12. HISTÓRICO DE CLASSIFICAÇÕES

Criar uma área para apresentar as classificações realizadas durante a sessão.

Utilizar uma tabela contendo:

| Campo | Descrição |
|---|---|
| Horário | Momento da classificação |
| Problema | Texto submetido |
| Categoria | Classe prevista |
| Confiança | Probabilidade da classe vencedora |
| Tempo | Tempo de inferência |

Funcionalidades:

- Adicionar novos registros automaticamente.
- Permitir visualizar classificações anteriores.
- Limpar histórico.
- Exibir a quantidade de classificações realizadas.

O histórico poderá permanecer em memória durante a sessão. Não implementar persistência em banco de dados sem necessidade.

---

## 13. BACKEND E INTEGRAÇÃO COM O MODELO

Investigar previamente a estrutura do modelo fine-tuned existente.

Identificar:

- Arquivos de configuração.
- Arquivos de pesos.
- Tokenizer.
- Mapeamento das classes.
- Framework utilizado.
- Requisitos de execução.

Utilizar Python com FastAPI e Transformers, caso sejam compatíveis com o modelo disponível.

### Endpoint de classificação

Criar:

`POST /api/classify`

Entrada:

```json
{
  "text": "O computador não liga."
}
```

Resposta esperada:

```json
{
  "predicted_class": "HARDWARE",
  "confidence": 0.94,
  "probabilities": {
    "HARDWARE": 0.94,
    "SOFTWARE": 0.03,
    "REDE": 0.02,
    "INFRAESTRUTURA": 0.01
  },
  "inference_time_ms": 42
}
```

Os valores são ilustrativos.

A implementação deverá retornar os resultados reais da inferência.

### Requisitos técnicos

1. Carregar o modelo uma única vez durante a inicialização do backend.
2. Não carregar o modelo a cada requisição.
3. Utilizar `model.eval()`.
4. Utilizar `torch.inference_mode()`.
5. Respeitar o tokenizer e o pré-processamento empregados no treinamento.
6. Preservar o mapeamento original das classes.
7. Utilizar `id2label` e `label2id` quando disponíveis.
8. Verificar a compatibilidade entre o número de classes e a saída do modelo.
9. Tratar erros de inferência.
10. Validar entradas vazias ou inválidas.

Não alterar os pesos do modelo treinado.

Não modificar a ordem das classes.

Não confundir probabilidade prevista com acurácia do modelo.

### Endpoints adicionais

**GET /api/health**

Verificar a disponibilidade da API e do modelo.

**GET /api/model-info**

Retornar informações sobre:

- Nome do modelo.
- Arquitetura.
- Quantidade de classes.
- Classes disponíveis.
- Estado de carregamento.

Não expor informações sensíveis do ambiente.

---

## 14. TRATAMENTO DE ERROS

A aplicação deverá tratar:

- API indisponível.
- Modelo não carregado.
- Texto vazio.
- Texto excessivamente longo.
- Erro durante a inferência.
- Resposta inválida.
- Falha de comunicação.
- Tempo limite da requisição.

Apresentar mensagens claras e amigáveis.

Não apresentar resultados antigos como se fossem resultados da última submissão.

---

## 15. EXPERIÊNCIA DO USUÁRIO

Implementar:

- Animações suaves.
- Feedback visual durante o processamento.
- Atualização dinâmica dos gráficos.
- Responsividade.
- Acessibilidade.
- Contraste adequado.
- Estados visuais claros.
- Navegação intuitiva.

A interface deverá funcionar em computadores, tablets e dispositivos móveis.

---

## 16. ORGANIZAÇÃO DO PROJETO

Criar o projeto dentro de uma subpasta do workspace:

`bertimbau-classificador-web/`

Estrutura sugerida:

```text
bertimbau-classificador-web/
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── views/
│   │   ├── services/
│   │   ├── composables/
│   │   ├── assets/
│   │   └── types/
│   ├── public/
│   └── package.json
│
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── classifier.py
│   │   ├── schemas.py
│   │   ├── config.py
│   │   └── dependencies.py
│   └── requirements.txt
│
├── docs/
│   ├── architecture.md
│   ├── model-integration.md
│   └── user-guide.md
│
├── tests/
│
├── .env.example
├── .gitignore
└── README.md
```

Não copiar ou duplicar o modelo treinado sem necessidade.

Permitir configurar o caminho do modelo por variável de ambiente.

---

## 17. TESTES E VALIDAÇÃO

Criar testes para:

- Inicialização do backend.
- Carregamento do modelo.
- Tokenização.
- Inferência.
- Mapeamento das classes.
- Consistência das probabilidades.
- Comunicação entre frontend e backend.
- Tratamento de entradas inválidas.
- Indisponibilidade da API.
- Atualização dos gráficos.
- Registro do histórico.

Utilizar exemplos reais ou representativos de cada categoria.

Não presumir que uma frase necessariamente pertence a determinada categoria apenas por conter uma palavra específica.

---

## 18. CRITÉRIOS DE ACEITAÇÃO

O projeto será considerado concluído quando:

1. A aplicação apresentar interface funcional e responsiva.
2. O usuário puder inserir uma descrição textual.
3. O botão de submissão executar inferência real.
4. O modelo BERTimbau fine-tuned for utilizado.
5. A categoria prevista for apresentada.
6. As quatro probabilidades forem exibidas.
7. O pipeline visual apresentar as etapas de processamento.
8. O gráfico for atualizado dinamicamente.
9. O histórico registrar as classificações.
10. A API informar seu estado.
11. O modelo não for recarregado a cada requisição.
12. Os erros forem tratados adequadamente.
13. A documentação permitir executar o projeto localmente.

---

## 19. DIRETRIZES PARA OS AGENTES DE DESENVOLVIMENTO

Antes de implementar qualquer funcionalidade:

### Fase 1 — Reconhecimento

- Inspecionar o workspace.
- Identificar o modelo fine-tuned.
- Identificar os arquivos de configuração.
- Verificar o tokenizer.
- Identificar o mapeamento das classes.
- Identificar dependências existentes.
- Verificar os recursos computacionais disponíveis.

Não realizar varreduras indiscriminadas no workspace.

Ler somente os arquivos necessários à tarefa.

### Fase 2 — Planejamento

Apresentar:

- Arquitetura proposta.
- Fluxo de dados.
- Componentes frontend.
- Componentes backend.
- Estratégia de integração.
- Plano de testes.

Aguardar aprovação antes de alterações estruturais significativas.

### Fase 3 — Implementação

Implementar em etapas:

1. Backend e carregamento do modelo.
2. API de classificação.
3. Interface de entrada.
4. Integração frontend/backend.
5. Painel de resultados.
6. Visualizações gráficas.
7. Pipeline animado.
8. Histórico.
9. Testes.
10. Documentação.

Validar cada etapa antes de avançar.

### Fase 4 — Revisão

Executar testes.

Verificar integração.

Identificar erros.

Revisar a interface.

Verificar se todos os resultados apresentados são provenientes de inferências reais.

### Fase 5 — Entrega

Atualizar o README.md com:

- Descrição do projeto.
- Arquitetura.
- Tecnologias utilizadas.
- Pré-requisitos.
- Configuração do modelo.
- Instalação.
- Inicialização do backend.
- Inicialização do frontend.
- Exemplos de utilização.
- Solução de problemas.

Manter o `.gitignore` atualizado.

Não incluir pesos do modelo, ambientes virtuais, arquivos temporários ou credenciais no Git.

---

## 20. RESULTADO ESPERADO

Entregar uma aplicação web demonstrativa, visualmente atraente e tecnicamente correta, que permita apresentar o funcionamento de um classificador de problemas técnicos baseado em BERTimbau fine-tuned.

A experiência deverá permitir que um usuário:

1. Digite um problema técnico.
2. Submeta o texto.
3. Acompanhe visualmente o processamento.
4. Observe a classificação realizada.
5. Compare as probabilidades das quatro categorias.
6. Consulte o histórico de classificações.

O resultado deverá ter qualidade suficiente para ser utilizado em apresentações técnicas, aulas, demonstrações de inteligência artificial e atividades de ensino.

**PRINCÍPIO FUNDAMENTAL DO PROJETO:**

A aplicação deverá demonstrar inteligência artificial real, com inferência realizada pelo modelo BERTimbau fine-tuned existente. Os elementos gráficos deverão enriquecer a compreensão do processo, sem apresentar dados simulados como resultados reais.
