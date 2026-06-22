# Prática: Controle de Acesso RFID com Deep Learning embarcado

**Disciplina:** Arquitetura de Microcontroladores e Embarcados  
**Aluno:** André Alves    
**Placa utilizada:** Raspberry Pi Pico W (RP2040)

---

## Visão geral

O objetivo dessa prática foi implementar um sistema de controle de acesso com cartões RFID que vai além da simples verificação de UID. Além de checar se o cartão está na lista de autorizados, o sistema passa cada leitura por uma rede neural LSTM compacta que analisa o padrão comportamental do cartão (horário de acesso, dia da semana e frequência) para classificar o acesso como normal, suspeito ou bloqueado.

O modelo foi treinado no PC e embarcado diretamente na Pico W, rodando inferência localmente sem nenhuma conexão externa. O horário é sincronizado via WiFi com um servidor NTP assim que a placa liga.

---

## Hardware utilizado

- Raspberry Pi Pico W (RP2040)
- Módulo RFID RC522
- Cabo USB

Não foram utilizados LCD, LEDs nem buzzer. Toda a saída do sistema foi feita pela porta serial.

---

## Conexões RC522 → Pico W

O projeto original foi feito para a Pico **2W** (RP2350) e usava os pinos GP16 a GP20 para o SPI. Como a placa disponível era a Pico W original (RP2040) e esses pinos já estavam ocupados em outras atividades, remapeei o barramento SPI0 para pinos alternativos que o RP2040 suporta:

| RC522    | Pico W  | GPIO |
|----------|---------|------|
| MISO     | Pino 6  | GP4  |
| SDA (CS) | Pino 7  | GP5  |
| SCK      | Pino 9  | GP6  |
| MOSI     | Pino 10 | GP7  |
| RST      | Pino 12 | GP9  |
| 3.3V     | Pino 36 | 3V3  |
| GND      | Pino 38 | GND  |

O RC522 opera a 3.3V e não pode ser conectado ao pino VBUS de 5V.

---

## Preparação do ambiente

### Firmware

O primeiro passo foi gravar o MicroPython na placa. Com o botão BOOTSEL pressionado, conectei o USB e a Pico apareceu como um pendrive chamado `RPI-RP2`. Baixei o firmware `.uf2` específico para a **Pico W (RP2040)** em `micropython.org/download/RPI_PICO_W` e arrastei para o pendrive. A placa reinicia automaticamente com o MicroPython instalado.

Um detalhe importante: o firmware da Pico W e da Pico 2W são arquivos diferentes e não são intercambiáveis.

### Ambiente virtual e dependências no PC

O Ubuntu bloqueou o `pip install` global por ser um ambiente gerenciado pelo sistema. Criei um ambiente virtual dentro do projeto:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install mpremote numpy
```

O `mpremote` é a ferramenta oficial do MicroPython para transferir arquivos e acessar o terminal da placa pela USB. O `numpy` foi necessário para rodar o script de treinamento do modelo.

---

## Treinamento e exportação do modelo

O modelo foi treinado localmente no PC com o script `src/model/train_and_export.py`, que usa apenas `numpy`, sem TensorFlow nem PyTorch. O pipeline completo é:

### 1. Geração do dataset sintético

Como não existia um dataset real de acessos, o script gera sequências sintéticas de 8 acessos para três classes:

- **NORMAL** -- horário comercial (8h a 18h), dias úteis, intervalo regular entre acessos
- **SUSPEITO** -- começa normal mas muda para horário noturno ou fins de semana
- **BLOQUEADO** -- múltiplos acessos em sequência com intervalo de segundos (simula ataque ou clonagem)

Foram geradas 200 sequências por classe para treino e 50 para validação.

### 2. Arquitetura

```
Entrada: janela de 8 acessos x 4 atributos
    |
LSTM(16 unidades)   <- aprende dependencia temporal
    |
LSTM(16 unidades)   <- segundo nivel de abstracao
    |
Dense(8, ReLU)
    |
Dense(3, Softmax)   -> NORMAL / SUSPEITO / BLOQUEADO
```

Os 4 atributos de cada acesso são todos normalizados entre 0 e 1:

| Atributo | Cálculo | O que representa |
|---|---|---|
| `hora / 86400` | segundos do dia dividido por 86400 | momento do acesso no dia |
| `dia / 7` | dia da semana dividido por 7 | 0=segunda, 6=domingo |
| `delta` | intervalo desde último acesso dividido por 86400 | frequência de uso |
| `uid_hash / 255` | soma dos bytes do UID % 256 dividido por 255 | identificação do cartão |

A escolha da LSTM se justifica porque ela mantém estado interno entre os timesteps. Ela consegue "lembrar" que os 7 acessos anteriores foram de manhã e detectar que o atual às 3h é anômalo, algo que um classificador estático não conseguiria.

### 3. Poda e quantização

Após o treino, os pesos com valor absoluto menor que 0.05 foram zerados (poda por magnitude), reduzindo cerca de 40% dos parâmetros ativos sem perda significativa de acurácia.

Em seguida, todos os pesos foram quantizados de `float32` para `int8` com escala simétrica por camada:

```
escala    = max(|pesos|) / 127
peso_int8 = round(peso_float32 / escala)
```

Isso reduziu a memória do modelo de aproximadamente 7KB (float32) para 1.8KB (int8), fator de 4x, importante num microcontrolador com 264KB de RAM.

### 4. Exportação para MicroPython

O script gera automaticamente o arquivo `src/model/model.py` com os pesos quantizados como listas Python puras e as funções de inferência implementadas do zero usando apenas `math`. Sem nenhuma dependência externa, o MicroPython consegue importar e rodar diretamente.

As operações LSTM (sigmoid, tanh, gates) e a Dense (ReLU, Softmax) foram todas reescritas usando apenas operações escalares em listas, pois o MicroPython não tem NumPy.

---

## Código embarcado

O código principal está em `src/main.py`.

### Como o modelo é chamado

No loop principal, a cada leitura de cartão autorizado:

```python
features = update_history(uid_hex, uid_hash)
label, conf = classify(features)
```

A função `update_history` monta a janela de 8 acessos para aquele UID específico. Se o cartão tiver menos de 8 acessos no histórico, as posições faltantes são preenchidas com padding (repetição do primeiro acesso). O resultado é sempre uma lista de formato (8, 4) que é passada diretamente para a LSTM.

A função `classify` (em `model.py`) executa a inferência completa e retorna o label da classe de maior probabilidade e a confiança em percentual.

### Sincronização de horário via NTP

Como o RP2040 não tem RTC com bateria e perde a hora ao desligar, o horário é sincronizado via WiFi toda vez que a placa liga:

```python
import ntptime
ntptime.settime()
```

O `ntptime` é um módulo embutido no MicroPython da Pico W. O servidor padrão é `pool.ntp.org`, um pool global com milhares de servidores voluntários. A consulta usa o protocolo NTP sobre UDP na porta 123, e o RTC interno da placa é atualizado com o timestamp UTC retornado. O offset de -3 horas é aplicado por software para converter para BRT.

### Fluxo de verificação

Cada leitura passa por três etapas em sequência. Se qualquer uma falhar, o acesso é negado sem chegar na próxima:

1. **UID cadastrado?** Verifica se o hex do UID está no dicionário `CARTOES` definido no código.
2. **Cooldown respeitado?** Mínimo de 30 segundos desde o último acesso do mesmo cartão, para detectar tentativas repetidas rápidas.
3. **Padrão comportamental (LSTM)?** Analisa a janela temporal dos últimos 8 acessos.

### Upload dos arquivos para a placa

```bash
mpremote cp src/hardware/rfid_rc522.py :rfid_rc522.py
mpremote cp src/model/model.py         :model.py
mpremote cp src/main.py                :main.py
```

O `:` indica caminho dentro do sistema de arquivos da placa (LittleFS gravado na flash de 2MB). Com `main.py` presente, o MicroPython o executa automaticamente a cada boot e o sistema funciona de forma completamente autônoma, sem computador conectado.

---

## Saída no terminal serial

```
============================================
  RFID + Deep Learning -- Pico W
============================================
  Hora    : 11:18:44
  Cooldown: 30s entre leituras
  Cartoes : ['Cartao 1', 'Cartao 2']
  Aguardando cartao...

[11:18:48] [LED VERDE   ] ACESSO LIBERADO   |  Cartao 2  conf=99%  T=2ms
[11:19:13] [LED VERDE   ] ACESSO LIBERADO   |  Cartao 1  conf=99%  T=1ms
[11:19:18] [LED VERMELHO] ACESSO MUITO FREQUENTE -- aguarde 25s  (Cartao 1)
[11:20:36] [LED VERMELHO] ACESSO NEGADO -- UID nao cadastrado: 50C02F41
```

---

## Dificuldades encontradas

O primeiro problema foi usar o firmware errado. O README original indicava a URL para a Pico 2W (RP2350), mas a placa disponível era a Pico W com RP2040. Os firmwares não são intercambiáveis e a placa simplesmente não inicializava corretamente com o arquivo errado.

Os pinos SPI também conflitavam com a configuração original. GP6 e GP7 são usados pelo projeto para I2C do LCD, mas na minha configuração esses mesmos pinos foram necessários para o SPI do RC522. Como não havia LCD disponível, remapeei tudo para uma configuração alternativa válida do SPI0 no RP2040.

Durante os testes iniciais, a placa travava na inicialização antes do REPL estabilizar. O diagnóstico foi feito substituindo temporariamente o `main.py` por um script que inicializava cada componente separadamente e imprimia o progresso. Isso permitiu identificar que o problema era de timing na inicialização do módulo WiFi, resolvido com um `time.sleep(2)` no início do programa.

---

## Referências

- Documentação MicroPython para RP2040: https://docs.micropython.org/en/latest/rp2/quickref.html
- Datasheet MFRC522 (NXP): https://www.nxp.com/docs/en/data-sheet/MFRC522.pdf
- Pinout oficial Raspberry Pi Pico W: https://datasheets.raspberrypi.com/picow/pico-w-datasheet.pdf
- NTP pool: https://www.ntppool.org
