# Análise de Funções de Recompensa — AWS DeepRacer for Cloud

**Aluno:** Bruno Discacciati Vieiralves Martins  
**Instituição:** Inteli — Instituto de Tecnologia e Liderança  
**Data:** Maio de 2026  
**Vídeo da simulação:** [youtu.be/8OYVzKITCa4](https://youtu.be/8OYVzKITCa4)

***

## Contexto

Este documento descreve o processo de design, implementação e análise de duas funções de recompensa para treinamento de agentes de Reinforcement Learning no ambiente AWS DeepRacer for Cloud. O experimento foi conduzido com execução local em hardware de uso geral, o que impôs restrições computacionais relevantes — discutidas ao longo do texto.

O repositório contém dois arquivos principais:

```
variant_1_baseline.py          — Abordagem reativa: centro da pista + velocidade
variant_2_waypoint_heading.py  — Abordagem preditiva: heading para waypoint + steering suave
```

***

## 1. Funções de Recompensa

### Variante 1 — Baseline

A primeira função segue uma lógica geométrica e direta: o agente é recompensado por permanecer próximo à linha central da pista e por atingir velocidades maiores. A pista é dividida em três faixas concêntricas, cada uma associada a um peso decrescente:

| Faixa (distância do centro) | `center_reward` |
|-----------------------------|-----------------|
| ≤ 10% da largura            | 1.0             |
| ≤ 25% da largura            | 0.5             |
| ≤ 50% da largura            | 0.1             |
| > 50% da largura            | 0.001           |

O componente de velocidade é normalizado linearmente entre 1.0 m/s e 4.0 m/s. A recompensa final combina os dois termos com pesos fixos:

```
reward = 0.7 × center_reward + 0.3 × speed_reward
```

Qualquer violação de pista — `is_offtrack = True` ou roda fora do traçado — encerra o episódio com penalidade mínima de `0.001`. Essa variante serve como controle experimental: simples o suficiente para convergir com poucos episódios, e suficientemente estável para revelar o comportamento basal do agente.

### Variante 2 — Waypoint Heading com Steering Suave

A segunda função abandona a lógica puramente posicional e introduz um termo direcional: o agente passa a ser recompensado por apontar para o próximo *waypoint* da pista. A magnitude desse incentivo é calculada via cosseno do erro angular, produzindo um decaimento suave em vez de um limiar abrupto:

```python
target_heading = math.degrees(math.atan2(dy, dx))
heading_error  = abs(target_heading - heading)
heading_reward = max(0.0, math.cos(math.radians(heading_error)))
```

Além do alinhamento direcional, a função incorpora três outros termos:

- **Penalidade de steering:** ângulos de direção acima de 15° recebem peso `0.5` em vez de `1.0`, desincentivando zig-zag e oscilações.
- **Velocidade condicional:** o bônus de velocidade é multiplicado pelo `heading_reward`, de modo que acelerar fora de trajetória não produz ganho.
- **Rede de segurança posicional:** um termo residual de posição evita que o agente ignore completamente os limites da pista.

A composição final é:

```
reward = 0.40 × heading_reward
       + 0.25 × (speed_reward × heading_reward)
       + 0.20 × center_reward
       + 0.15 × steering_penalty
```

***

## 2. Justificativa das Escolhas

A Variante 1 foi construída para funcionar como variável de controle. Por depender apenas de dois sinais simples — posição relativa e velocidade escalar —, ela exige poucos episódios para começar a apresentar comportamento emergente e é facilmente interpretável para diagnóstico.

A Variante 2 foi motivada por uma limitação estrutural conhecida da abordagem baseline: um agente guiado exclusivamente pelo centro da pista tende a reagir tarde demais nas curvas, porque o sinal de posição não carrega informação sobre a geometria futura do traçado. A inclusão do *heading* em relação ao próximo waypoint corrige isso, forçando o agente a antecipar a direção correta antes de entrar na curva. A penalidade de *steering* complementa essa lógica ao combater uma tendência comum no DeepRacer: ziguezaguear ao longo da linha central para maximizar o tempo dentro das faixas de maior recompensa, desperdiçando velocidade no processo.

***

## 3. Comportamento Observado

As simulações foram executadas localmente, em notebook sem aceleração de GPU dedicada ao ambiente DeepRacer. Isso limitou severamente a taxa de processamento de frames e a frequência de atualização dos pesos da rede neural.

O comportamento observado nas gravações foi uniforme em ambas as variantes:

- O agente permaneceu em fase de exploração aleatória durante toda a janela de execução, sem sinais de convergência de política.
- O simulador registrou mais de 100 resets em aproximadamente 2 minutos de execução.
- Cada episódio seguiu o mesmo padrão: inicialização → ação aleatória com ângulo de steering elevado → saída de pista → reset imediato.

Esse resultado, embora não produza dados de desempenho comparáveis entre as variantes, é tecnicamente informativo. Ele evidencia que, sem volume suficiente de episódios completos, o otimizador não consegue estabelecer correlação estatística entre as ações do agente e os sinais de recompensa definidos nas funções. O aprendizado por reforço depende fundamentalmente de acúmulo de experiência — e esse acúmulo foi inviabilizado pela infraestrutura disponível.

***

## 4. Comparação entre as Variantes

| Critério                        | Variante 1 — Baseline          | Variante 2 — Waypoint Heading     |
|---------------------------------|--------------------------------|-----------------------------------|
| Filosofia                       | Reativa (estado atual)         | Preditiva (geometria futura)      |
| Número de variáveis de entrada  | 4                              | 9                                 |
| Acoplamento velocidade/direção  | Independente                   | Gateado pelo heading              |
| Penalidade de steering          | Não possui                     | Ativa acima de 15°                |
| Complexidade de convergência    | Baixa                          | Alta                              |
| Risco de comportamento zig-zag  | Elevado                        | Reduzido                          |
| Resultado observado             | Sem convergência (hw limitado) | Sem convergência (hw limitado)    |

A ausência de diferença observável entre as duas variantes não invalida o design da Variante 2 — ela invalida a viabilidade da execução local como método de comparação. Em condições de infraestrutura adequadas, a hipótese de que funções preditivas convergem para políticas de maior qualidade permanece sustentada pela literatura de reward shaping em RL contínuo.

***

## 5. Caminhos para Melhoria

**Infraestrutura**  
A migração para instâncias AWS com GPU dedicada (ex.: `p3.2xlarge`) ou para o servidor institucional com suporte a treinamento paralelo é o requisito mínimo para validar experimentalmente qualquer função de recompensa além da fase de exploração inicial.

**Tempo de treinamento**  
Funções com múltiplos termos acoplados, como a Variante 2, exigem janelas de treinamento significativamente maiores para convergir. Recomenda-se no mínimo 60 minutos de treino contínuo em GPU antes de qualquer análise de política.

**Treinamento progressivo**  
Em vez de expor o agente diretamente à função completa, uma estratégia de curriculum learning reduz a complexidade do espaço de busca nas fases iniciais:

1. Treinar exclusivamente com o sinal de `progress` — o agente aprende a avançar na pista.
2. Adicionar `center_reward` — o agente aprende os limites do traçado.
3. Introduzir `heading_reward` — o agente aprende a antecipar curvas.
4. Incluir `steering_penalty` — o agente refina a suavidade da trajetória.

Cada fase parte dos pesos aprendidos na anterior (clonagem de modelo), acelerando a convergência e tornando o processo de debugging de cada componente isolado e rastreável.

***

## Referências

- AWS. *DeepRacer Developer Guide*. Disponível em: [docs.aws.amazon.com/deepracer](https://docs.aws.amazon.com/deepracer/)
- AWS DeepRacer Community. *DeepRacer for Cloud*. Disponível em: [aws-deepracer-community.github.io/deepracer-for-cloud](https://aws-deepracer-community.github.io/deepracer-for-cloud/)
- Sutton, R. S.; Barto, A. G. *Reinforcement Learning: An Introduction*. 2. ed. Cambridge: MIT Press, 2018.
- Ng, A. Y. et al. *Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping*. ICML, 1999.