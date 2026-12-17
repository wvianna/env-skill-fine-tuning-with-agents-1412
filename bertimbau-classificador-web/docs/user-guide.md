# Guia do usuário

## Acesso

- Após `npm run build` e início do backend: `http://<servidor>:8000/`.
- Em desenvolvimento: `npm run dev` no frontend e acesse `http://<servidor>:5173/`.

## Tela principal

### Cabeçalho

Mostra o título e o subtítulo institucionais e três indicadores reais obtidos de `/api/health`:

- **API disponível / indisponível** — consulta periódica ao backend.
- **Modelo carregado / não carregado** — estado do motor de inferência.
- **Última inferência: Sucesso / Erro / Aguardando** — resultado da última submissão da sessão.

### Descrição do problema

1. Digite o problema no campo de texto (placeholder com exemplo).
2. Acompanhe os contadores de caracteres e palavras e o limite configurado.
3. Use **Carregar exemplo** para preencher com um dos quatro exemplos de demonstração.
4. Clique em **Classificar problema** (desabilitado se o texto estiver vazio ou acima do limite).
   Durante o processamento o botão mostra animação e novas submissões ficam bloqueadas.
5. **Limpar** apaga o texto digitado.

### Pipeline de processamento

Sete etapas conceituais: texto de entrada, tokenização, embeddings, BERTimbau, camada de
classificação, probabilidades e resultado final. Cada etapa exibe um dos estados: aguardando,
processando, concluído ou erro.

O avanço das etapas é uma representação conceitual do fluxo. Tempos ou ativações internas não
são medidos; o único valor real é o tempo de inferência retornado pela API.

### Resultado da classificação

Exibe a categoria prevista em destaque com sua cor, a probabilidade da classe vencedora, o tempo
de inferência real, a descrição original e o estado da classificação. Um resultado anterior é
sempre descartado ao iniciar uma nova submissão.

### Distribuição de probabilidades

Gráfico de barras horizontais com as quatro probabilidades reais retornadas pela API, valores
percentuais, destaque da maior barra e tooltip. A cor de cada barra corresponde à categoria.

### Como o BERTimbau classifica

Diagrama conceitual: entrada textual → tokens → embeddings → Transformer → representação
contextual → camada de classificação. Não representa ativações internas reais.

### Indicadores de desempenho

Total de classificações da sessão, tempo médio de inferência real, distribuição por categoria e
estado da última inferência — todos derivados do histórico local.

### Histórico da sessão

Tabela com horário, problema (truncado, texto completo no tooltip), categoria, confiança e tempo.
Novos registros são adicionados automaticamente. **Limpar histórico** esvazia a tabela. O histórico
fica em memória e é perdido ao recarregar a página.

## Mensagens de erro

| Situação | Comportamento |
|---|---|
| API indisponível | Indicador vermelho no cabeçalho; mensagem ao classificar |
| Modelo não carregado | Aviso no topo e erro `503` ao classificar |
| Texto vazio ou acima do limite | Validação local e `422` da API com mensagem clara |
| Erro de inferência (`500`) | Mensagem amigável sem detalhes técnicos |
| Resposta inválida | Mensagem de resposta inválida; nenhum resultado é exibido |
| Timeout (30 s) | Mensagem de tempo limite; resultado anterior não é reaproveitado |

## Acessibilidade e responsividade

- Rótulos associados aos campos, foco visível e contraste adequado.
- Regiões com `aria-live` anunciam estados e erros.
- Layout adapta-se a desktop, tablet e celular (painéis empilham em telas estreitas; tabela com
  rolagem horizontal).
