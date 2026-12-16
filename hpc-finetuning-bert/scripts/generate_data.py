"""Gera o conjunto sintético de solicitações técnicas em português.

Uso:
    python3 scripts/generate_data.py [--seed 42]

Produz data/train.jsonl, data/validation.jsonl e data/test.jsonl com divisão
estratificada 70%/15%/15% e verifica a integridade do resultado.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

LABELS = {0: "HARDWARE", 1: "SOFTWARE", 2: "REDE", 3: "INFRAESTRUTURA"}

SUBJECTS = {
    0: [
        "o computador", "o notebook", "o monitor", "o teclado", "o mouse",
        "a impressora", "o estabilizador", "o nobreak", "o gabinete",
        "a memória RAM", "o disco rígido", "a placa de vídeo", "o headset",
        "a webcam", "o projetor", "o scanner", "a fonte de alimentação",
        "o dock station", "o processador", "a placa-mãe",
    ],
    1: [
        "o sistema operacional", "o editor de texto", "o navegador",
        "o aplicativo de planilhas", "o pacote de escritório",
        "o software de gestão", "o antivírus", "o aplicativo institucional",
        "a atualização do sistema", "o instalador", "o driver de impressão",
        "o banco de dados", "o servidor de aplicações", "o sistema de matrícula",
        "o programa de folha de pagamento", "o gerenciador de arquivos",
        "o leitor de PDF", "o cliente de e-mail", "o ambiente de desenvolvimento",
        "a licença do programa",
    ],
    2: [
        "a conexão Wi-Fi", "a rede institucional", "o acesso à Internet",
        "o cabo de rede", "o ponto de rede", "a VPN institucional",
        "o roteador do setor", "o DNS", "o proxy", "a conexão cabeada",
        "o sinal de rede do laboratório", "o switch do andar",
        "o firewall perimetral", "o servidor de arquivos remoto",
        "o link de internet dedicado", "a rede sem fio dos visitantes",
        "o acesso remoto ao servidor", "a segmentação de rede", "o DHCP",
        "a conexão com o datacenter",
    ],
    3: [
        "o ar-condicionado", "a iluminação do laboratório", "o quadro elétrico",
        "a rede elétrica", "a tomada do rack", "o nobreak da sala",
        "a climatização do datacenter", "o sistema de refrigeração",
        "o disjuntor", "a ventilação da sala", "o gerador", "a fiação do corredor",
        "a sala de máquinas", "o circuit breaker", "a distribuição de energia",
        "o piso elevado", "a contenção de ar",
        "o sistema de detecção de incêndio", "a bomba de água",
        "o forro do laboratório",
    ],
}

SYMPTOMS = {
    0: [
        "falha ao ligar", "desligamento inesperado", "travamentos frequentes",
        "lentidão excessiva", "erro de leitura e gravação", "superaquecimento",
        "ruído anormal", "falta de resposta aos comandos", "defeito físico visível",
        "problema na inicialização", "tela preta sem sinal", "perda de conexão USB",
        "erro de setor no disco", "cheiro de queimado", "reinicialização constante",
        "falha na detecção pelo sistema", "imagem distorcida", "teclas sem resposta",
        "consumo anormal de memória", "interrupção na impressão",
        "não liga após queda de energia", "erro de POST na inicialização",
        "falha em porta HDMI", "bateria não carrega", "tela piscando",
        "perda de dados no disco", "conectores oxidados", "ventilador não gira",
        "erro de memória ECC", "teclado com teclas travadas",
    ],
    1: [
        "erro ao iniciar", "fechamento inesperado", "falha na atualização",
        "erro de licença", "tela de erro ao abrir arquivos",
        "lentidão após instalação", "incompatibilidade de versão",
        "erro de permissão", "travamento ao salvar", "necessidade de reinstalação",
        "erro de dependência", "corrupção de arquivos de configuração",
        "exceção não tratada", "falha na autenticação de usuário",
        "erro de serialização", "tela azul do sistema",
        "perda de dados não salvos", "funcionalidade indisponível",
        "erro de banco de dados", "conflito entre versões",
        "erro de validação de licença", "tela branca ao abrir",
        "falha ao exportar relatórios", "loop de login",
        "erro de atualização automática", "arquivos corrompidos após queda",
        "serviço indisponível", "erro 500 no sistema",
        "plugin incompatível", "backup não conclui",
    ],
    2: [
        "quedas constantes", "lentidão excessiva", "falha de autenticação",
        "ausência de sinal", "erro de resolução DNS", "timeout ao acessar servidores",
        "perda de pacotes", "endereço IP não atribuído", "bloqueio de acesso externo",
        "instabilidade na conexão", "variação alta de latência", "negação de conexão",
        "captura de pacotes incompleta", "porta bloqueada", "certificado inválido",
        "roteamento incorreto", "loop na rede local", "intermitência no sinal",
        "falha de enlace", "consumo excessivo de banda",
        "conexão instável após troca de switch",
        "perda de conexão com servidor interno", "DNS lento",
        "Wi-Fi sem autenticação", "latência alta em videoconferência",
        "erro de gateway", "rede indisponível no setor",
        "acesso VPN interrompido", "cabo desconectado intermitente",
        "banda saturada",
    ],
    3: [
        "parou de funcionar", "falha elétrica", "vazamento de água",
        "superaquecimento do ambiente", "oscilação de energia", "queda de energia",
        "cheiro de queimado", "falta de refrigeração", "lâmpadas apagadas",
        "ruído no quadro elétrico", "rompimento da fiação", "gotejamento no teto",
        "temperatura acima do limite", "alarme disparado", "dano na estrutura física",
        "corrosão aparente", "obstrução na tubulação", "desarme recorrente",
        "infiltração na parede", "falta de ventilação",
        "ar-condicionado com ruído alto", "temperatura elevada no rack",
        "infiltração próxima ao quadro", "lâmpada queimada no corredor",
        "chuveiro de emergência acionado", "porta corta-fogo obstruída",
        "nobreak apitando", "umidade alta na sala",
        "ventilação insuficiente", "curto-circuito na tomada",
    ],
}

TEMPLATES = [
    "{subject_cap} apresenta o seguinte problema: {symptom}.",
    "Usuário relata que {subject} está com {symptom}.",
    "Chamado aberto: {subject} com {symptom}.",
    "Registrado problema em {subject}: {symptom}.",
    "Solicitação técnica: {subject} — {symptom}.",
    "No setor, {subject} apresenta {symptom}.",
]

# 200 registros por classe: 140 treino, 30 validação, 30 teste.
N_PER_CLASS = 200
TRAIN_PER_CLASS = 140
VAL_PER_CLASS = 30


def build_dataset():
    records = []
    for label in LABELS:
        subjects = SUBJECTS[label]
        symptoms = SYMPTOMS[label]
        for i in range(N_PER_CLASS):
            subject = subjects[i % len(subjects)]
            symptom = symptoms[(i // len(subjects) + 3 * (i % len(subjects))) % len(symptoms)]
            template = TEMPLATES[i % len(TEMPLATES)]
            text = template.format(
                subject=subject,
                subject_cap=subject[0].upper() + subject[1:],
                symptom=symptom,
            )
            records.append({"text": text, "label": label})
    return records


def stratified_split(records, seed):
    rng = random.Random(seed)
    train, validation, test = [], [], []
    for label in LABELS:
        items = [r for r in records if r["label"] == label]
        rng.shuffle(items)
        train.extend(items[:TRAIN_PER_CLASS])
        validation.extend(items[TRAIN_PER_CLASS:TRAIN_PER_CLASS + VAL_PER_CLASS])
        test.extend(items[TRAIN_PER_CLASS + VAL_PER_CLASS:])
    for split in (train, validation, test):
        rng.shuffle(split)
    return train, validation, test


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def validate_splits(train, validation, test):
    texts = [r["text"] for r in train + validation + test]
    assert len(texts) == len(set(texts)), "textos duplicados no conjunto"
    for name, split in (("train", train), ("validation", validation), ("test", test)):
        counts = Counter(r["label"] for r in split)
        assert set(counts) == set(LABELS), f"{name} sem todas as classes: {counts}"
        assert len(counts) == len(LABELS) and len(set(counts.values())) == 1, (
            f"{name} não é balanceado: {counts}"
        )
    train_texts = {r["text"] for r in train}
    assert not (train_texts & {r["text"] for r in validation}), "vazamento treino/validação"
    assert not (train_texts & {r["text"] for r in test}), "vazamento treino/teste"
    assert not (
        {r["text"] for r in validation} & {r["text"] for r in test}
    ), "vazamento validação/teste"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = build_dataset()
    for label in LABELS:
        count = sum(1 for r in records if r["label"] == label)
        assert count == N_PER_CLASS, f"classe {label} com {count} registros"

    train, validation, test = stratified_split(records, args.seed)
    validate_splits(train, validation, test)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(DATA_DIR / "train.jsonl", train)
    write_jsonl(DATA_DIR / "validation.jsonl", validation)
    write_jsonl(DATA_DIR / "test.jsonl", test)

    total = len(train) + len(validation) + len(test)
    print(f"Total: {total} registros (seed={args.seed})")
    print(f"  treino:     {len(train)} ({len(train) / total:.0%})")
    print(f"  validação:  {len(validation)} ({len(validation) / total:.0%})")
    print(f"  teste:      {len(test)} ({len(test) / total:.0%})")


if __name__ == "__main__":
    main()
