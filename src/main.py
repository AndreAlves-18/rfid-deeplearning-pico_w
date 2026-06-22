from machine import Pin, SPI
import network, ntptime, time

from rfid_rc522 import MFRC522
from model      import classify

 
# WIFI_SSID  = "brisa-3188609"
# WIFI_PASS  = "boewbt8q"
WIFI_SSID  = "pingabot"
WIFI_PASS  = "pingabot"

UTC_OFFSET = -3 * 3600  # BRT = UTC-3

COOLDOWN_SEGUNDOS = 30  

CARTOES = {
    "13A2BEA6": "Cartao 1",
    "9345D524":  "Cartao 2",
}

# WiFi
def conectar_wifi():
    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    if wlan.isconnected():
        return True
    print("Conectando ao WiFi...")
    wlan.connect(WIFI_SSID, WIFI_PASS)
    for _ in range(30):
        if wlan.isconnected():
            print("WiFi OK:", wlan.ifconfig()[0])
            return True
        time.sleep(0.5)
    print("AVISO: WiFi falhou")
    return False

# NTP
def sincronizar_ntp():
    try:
        ntptime.settime()
        print("NTP sincronizado.")
    except Exception as e:
        print("NTP falhou:", e)

def hora_local():
    return time.localtime(time.time() + UTC_OFFSET)

# SPI / RFID 
spi  = SPI(0, baudrate=1_000_000, polarity=0, phase=0,
           sck=Pin(6), mosi=Pin(7), miso=Pin(4))
rfid = MFRC522(spi=spi, gpioRst=Pin(9), gpioCs=Pin(5))

# Regras diretas 
ultimo_acesso = {}  # uid_hex -> time.time() do ultimo acesso


def checar_cooldown(uid_hex):
    agora = time.time()
    if uid_hex in ultimo_acesso:
        decorrido = agora - ultimo_acesso[uid_hex]
        if decorrido < COOLDOWN_SEGUNDOS:
            return False, int(COOLDOWN_SEGUNDOS - decorrido)
    ultimo_acesso[uid_hex] = agora
    return True, 0

#Historico LSTM
history = {}
WINDOW  = 8

def update_history(uid_hex, uid_hash):
    now  = hora_local()
    hora = now[3] * 3600 + now[4] * 60 + now[5]
    dia  = now[6]
    if uid_hex not in history:
        history[uid_hex] = []
    hist = history[uid_hex]
    if hist:
        last_hora = hist[-1][0] * 86400
        delta = max(0, hora - last_hora) / 86400
    else:
        delta = 0.5
    feat = [hora / 86400, dia / 7, delta, uid_hash / 255]
    hist.append(feat)
    if len(hist) > WINDOW:
        hist.pop(0)
    while len(hist) < WINDOW:
        hist.insert(0, feat)
    return hist[-WINDOW:]

def uid_to_hex(uid_bytes):
    return "".join(f"{b:02X}" for b in uid_bytes)

STATUS = {
    "NORMAL":    "[LED VERDE   ] ACESSO LIBERADO ",
    "SUSPEITO":  "[LED AMARELO ] PADRAO ATIPICO  ",
    "BLOQUEADO": "[LED VERMELHO] ACESSO BLOQUEADO",
}

# Inicializacao 
time.sleep(2)
if conectar_wifi():
    sincronizar_ntp()

lt = hora_local()
print("=" * 44)
print("  RFID + Deep Learning — Pico W")
print("=" * 44)
print(f"  Hora   : {lt[3]:02d}:{lt[4]:02d}:{lt[5]:02d}")
print(f"  Cooldown: {COOLDOWN_SEGUNDOS}s entre leituras")
print(f"  Cartoes : {list(CARTOES.values())}")
print("  Aguardando cartao...\n")

# Loop principal
while True:
    stat, _ = rfid.request(rfid.REQIDL)
    if stat != rfid.OK:
        time.sleep_ms(100)
        continue

    stat, raw_uid = rfid.anticoll()
    if stat != rfid.OK:
        continue

    uid_hex  = uid_to_hex(raw_uid)
    uid_hash = sum(raw_uid) % 256
    lt       = hora_local()
    ts       = f"{lt[3]:02d}:{lt[4]:02d}:{lt[5]:02d}"

    #cartao autorizado?
    if uid_hex not in CARTOES:
        print(f"[{ts}] [LED VERMELHO] ACESSO NEGADO — UID nao cadastrado: {uid_hex}")
        time.sleep(2)
        continue

    nome = CARTOES[uid_hex]

    # respeitou o tempo?
    ok, faltam = checar_cooldown(uid_hex)
    if not ok:
        print(f"[{ts}] [LED VERMELHO] ACESSO MUITO FREQUENTE — aguarde {faltam}s  ({nome})")
        time.sleep(2)
        continue

    # inferencia LSTM
    t_start     = time.ticks_ms()
    features    = update_history(uid_hex, uid_hash)
    t_ms        = time.ticks_diff(time.ticks_ms(), t_start)

    print(f"[{ts}] {STATUS[label]}  |  {nome}  conf={conf}%  T={t_ms}ms")
    time.sleep(2)