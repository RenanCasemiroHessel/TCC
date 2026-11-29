import base64
import csv
import io
import os
import sys
import time
import uuid
from datetime import datetime

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, request
from PIL import Image, ImageOps, UnidentifiedImageError

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(SCRIPT_DIR), "pipeline"))

from caminhos import MODELOS
from inferencia_singleview import EnsembleSingleView

MODELOS_DIR = os.path.join(MODELOS, "modelos_r18_yolo")  # ResNet18-YOLO, 5 dobras
YOLO_PATH = os.path.join(MODELOS, "yolo11n-seg.pt")
FRONTEND_DIST = os.path.join(SCRIPT_DIR, "static", "dist")
MEDICOES_SERVIDOR = os.path.join(SCRIPT_DIR, "medicoes_servidor.csv")
MEDICOES_CLIENTE = os.path.join(SCRIPT_DIR, "medicoes_cliente.csv")


CLASSES_ANIMAL = [16, 17, 18, 19, 20]
# o YOLO às vezes rotula boi como outro animal (sobretudo de traseira), então
# outras classes não bloqueiam a estimativa: só geram um aviso
CLASSE_VACA = 19
AREA_MINIMA_PX = 1000  
# percentis 2,5 e 97,5 dos pesos da base (os 95% centrais); fora disso a tela avisa que a estimativa
# é menos precisa. Não é o intervalo completo do treino (36 a 420 kg).
FAIXA_CONFIAVEL_KG = (90.0, 248.0)
MARGEM_P80_KG = 37.6  # percentil 80 do erro da ResNet18-YOLO no teste final

# Classe mostrada na tela: posição da estimativa em relação à faixa em que o modelo erra menos.
# As antigas Leve (< 250), Médio e Pesado não serviam: a ResNet18-YOLO estimou só 2 das 1.103 fotos do
# teste final acima de 250 kg, então quase todo animal saía "Leve".
FAIXAS = [
    (0, FAIXA_CONFIAVEL_KG[0], "Abaixo de 90 kg"),
    (FAIXA_CONFIAVEL_KG[0], FAIXA_CONFIAVEL_KG[1], "Entre 90 e 248 kg"),
    (FAIXA_CONFIAVEL_KG[1], float("inf"), "Acima de 248 kg"),
]
MAX_UPLOAD_MB = 20

app = Flask(__name__, static_folder=FRONTEND_DIST, static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024  # acima disso o Flask responde 413


@app.errorhandler(413)
def arquivo_grande(_erro):
    return jsonify({"erro": f"Foto grande demais (limite de {MAX_UPLOAD_MB} MB)."}), 413

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
modelo_cache = None
yolo_cache = None


def carregar_modelo():
    global modelo_cache
    if modelo_cache is None:
        modelo_cache = EnsembleSingleView(MODELOS_DIR, device)
    return modelo_cache


def carregar_yolo():
    global yolo_cache
    if yolo_cache is None:
        from ultralytics import YOLO
        yolo_cache = YOLO(YOLO_PATH)
    return yolo_cache


def segmentar_com_classe(img_rgb):
    """(máscara HxW bool, classe COCO) do maior animal detectado, ou (None, None).

    Fica só com a maior porque o modelo estima um animal: unir as máscaras de dois
    bois somaria as áreas e alteraria as medidas relativas ao quadro.
    """
    h, w = img_rgb.shape[:2]
    # em array numpy o YOLO espera BGR
    resultado = carregar_yolo()(img_rgb[..., ::-1].copy(), conf=0.25, classes=CLASSES_ANIMAL, verbose=False)[0]
    if resultado.masks is None:
        return None, None

    maior, classe = None, None
    for m, c in zip(resultado.masks.data.cpu().numpy(), resultado.boxes.cls.cpu().numpy()):
        mascara = cv2.resize((m > 0.5).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        if maior is None or mascara.sum() > maior.sum():
            maior, classe = mascara, int(c)
    if maior is None or maior.sum() < AREA_MINIMA_PX:
        return None, None
    return maior, classe


def segmentar(img_rgb):
    return segmentar_com_classe(img_rgb)[0]


def img_to_base64(img_rgb):
    img = Image.fromarray(img_rgb)
    img.thumbnail((640, 480))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def registrar(caminho, linha):
    novo = not os.path.exists(caminho)
    with open(caminho, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linha))
        if novo:
            w.writeheader()
        w.writerow(linha)


def classificar_faixa(peso_kg):
    for baixo, alto, nome in FAIXAS:
        if baixo <= peso_kg < alto:
            return nome
    return "Indefinida"


@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    t0 = time.perf_counter()
    medicao_id = uuid.uuid4().hex[:10]
    arquivo = request.files.get("imagem")
    if arquivo is None or arquivo.filename == "":
        return jsonify({"erro": "Nenhuma imagem enviada."}), 400

    sexo = request.form.get("sexo")
    if sexo not in ("F", "M"):
        return jsonify({"erro": "Informe o sexo do animal."}), 400

    try:
        # celular costuma salvar a foto deitada com uma tag EXIF de rotação
        img_rgb = np.array(ImageOps.exif_transpose(Image.open(arquivo.stream)).convert("RGB"))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return jsonify({"erro": "Não foi possível abrir essa imagem. Envie um JPG ou PNG."}), 400
    t1 = time.perf_counter()

    mascara, classe = segmentar_com_classe(img_rgb)
    t2 = time.perf_counter()
    linha = dict(id=medicao_id, data=datetime.now().isoformat(timespec="seconds"), device=str(device),
                 bytes=request.content_length, largura=img_rgb.shape[1], altura=img_rgb.shape[0],
                 leitura_ms=round((t1 - t0) * 1000, 1), yolo_ms=round((t2 - t1) * 1000, 1))
    if mascara is None:
        registrar(MEDICOES_SERVIDOR, linha | dict(modelo_ms="", resposta_ms="", servidor_ms=round((t2 - t0) * 1000, 1), detectou=False))
        return jsonify({"erro": "Não encontramos um boi nessa foto. Tire outra com o animal inteiro e visível."}), 422

    peso_kg = carregar_modelo().prever(img_rgb, mascara, 1.0 if sexo == "M" else 0.0)["peso_kg"]
    t3 = time.perf_counter()

    segmentada = img_rgb.copy()
    segmentada[~mascara] = 0
    resposta = {
        "peso_kg": round(peso_kg, 1),
        "faixa": classificar_faixa(peso_kg),
        "margem_kg": MARGEM_P80_KG,
        "treino_min": FAIXA_CONFIAVEL_KG[0],
        "treino_max": FAIXA_CONFIAVEL_KG[1],
        "img_original": img_to_base64(img_rgb),
        "img_segmentada": img_to_base64(segmentada),
        "medicao_id": medicao_id,
        "bovino_confirmado": classe == CLASSE_VACA,
    }
    t4 = time.perf_counter()
    registrar(MEDICOES_SERVIDOR, linha | dict(modelo_ms=round((t3 - t2) * 1000, 1), resposta_ms=round((t4 - t3) * 1000, 1),
                                              servidor_ms=round((t4 - t0) * 1000, 1), detectou=True))
    return jsonify(resposta)


@app.route("/tempo", methods=["POST"])
def tempo():
    d = request.get_json(silent=True) or {}
    registrar(MEDICOES_CLIENTE, dict(id=str(d.get("id", ""))[:10], data=datetime.now().isoformat(timespec="seconds"),
                                     ida_volta_ms=d.get("ida_volta_ms"), ate_tela_ms=d.get("ate_tela_ms"),
                                     bytes_arquivo=d.get("bytes"), tipo=str(d.get("tipo", ""))[:40],
                                     navegador=str(d.get("navegador", ""))[:200]))
    return "", 204


if __name__ == "__main__":
    print(f"Dispositivo: {device}")
    print("Pré-carregando os 5 modelos ResNet18-YOLO...")
    carregar_modelo()
    print("Pré-carregando YOLO11n-seg...")
    carregar_yolo()
    # primeira passada na GPU é bem mais lenta; aquece antes de medir
    falsa = np.full((480, 640, 3), 128, np.uint8)
    falsa_mascara = np.zeros((480, 640), bool)
    falsa_mascara[100:380, 150:500] = True
    segmentar(falsa)
    carregar_modelo().prever(falsa, falsa_mascara, 0.0)
    print("\nServidor rodando em http://localhost:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
