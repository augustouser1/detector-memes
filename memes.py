"""
Pipeline de Visão Computacional para Detecção Multipropósito de Memes:
- Carrega rótulos semânticos de memes/dataset.json (e auto-rotula imagens novas)
- Extrai vetor 21D: Expressão + Pose 3D (solvePnP) + Língua (HSV) + Íris + Mão (8D)
- Classifica por Projeção Vetorial Z-score com Máscara de Modalidades
"""

import json
import math
import os
import subprocess
import sys
import wave

import cv2
import mediapipe as mp
import numpy as np

PASTA = os.path.dirname(os.path.abspath(__file__))
PASTA_MEMES = os.path.join(PASTA, "memes")
PASTA_SONS = os.path.join(PASTA, "sons")
ARQUIVO_DATASET = os.path.join(PASTA_MEMES, "dataset.json")
EXTENSOES_IMG = (".png", ".jpg", ".jpeg", ".webp")

INDICES_CANAL = {
    "rosto": [0, 1, 2, 3, 4, 5],
    "olhos": [0, 1],
    "sobrancelha": [2, 3],
    "olhos_testa": [0, 1, 2],
    "boca": [4, 5],
    "cabeca": [6, 7, 8],
    "yaw": [7],
    "roll": [8],
    "lingua": [9, 10],
    "olhar": [11, 12],
    "mao": [13, 14, 15, 16, 17, 18, 19, 20],
}
DIM_VETOR = 21

MODELO_3D_ROSTO = np.array([
    (0.0, 0.0, 0.0),          # 1: ponta do nariz
    (0.0, 330.0, -65.0),      # 152: queixo
    (-225.0, -170.0, -135.0), # 33: canto externo olho esquerdo
    (225.0, -170.0, -135.0),  # 263: canto externo olho direito
    (-150.0, 150.0, -125.0),  # 61: canto esquerdo da boca
    (150.0, 150.0, -125.0),   # 291: canto direito da boca
], dtype=np.float64)
PONTOS_PNP = [1, 152, 33, 263, 61, 291]

LABIOS_INTERNOS = [
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
    324, 318, 402, 317, 14, 87, 178, 88, 95
]

MU_PADRAO = np.array([
    0.125, 0.125, 0.38, 0.26, 0.02, 0.64,
    0.0, 0.0, 0.0,
    0.0, 0.0,
    0.0, 0.0,
    1.25, 1.85, 1.85, 1.85, 1.85, 1.30, 0.12, 0.40
], dtype=np.float64)

STD_PADRAO = np.array([
    0.030, 0.030, 0.030, 0.03, 0.03, 0.045,
    0.25, 0.25, 0.20,
    0.12, 0.35,
    0.25, 0.25,
    0.20, 0.25, 0.25, 0.25, 0.25, 0.22, 0.08, 0.15
], dtype=np.float64)


# ----------------------------------------------------------------- áudio
def _localizar_vine_boom():
    candidatos = [
        os.path.join(PASTA_SONS, "vine_boom.mp3"),
        os.path.join(PASTA_SONS, "vine-boom.mp3"),
        os.path.join(PASTA, "vine_boom.mp3"),
        os.path.join(PASTA, "vine-boom.mp3"),
    ]
    for c in candidatos:
        if os.path.isfile(c):
            return c
    if os.path.isdir(PASTA_SONS):
        for arq in sorted(os.listdir(PASTA_SONS)):
            if arq.lower().endswith(".mp3"):
                return os.path.join(PASTA_SONS, arq)
    return None


def _gerar_boom_reserva(caminho):
    taxa = 44100
    duracao = 1.2
    t = np.linspace(0, duracao, int(taxa * duracao), endpoint=False)
    freq = 40 + 90 * np.exp(-t * 12)
    fase = 2 * np.pi * np.cumsum(freq) / taxa
    som = np.sin(fase) * np.exp(-t * 3.2)
    dados = (np.tanh(som * 2.2) * 32767).astype("<i2")
    with wave.open(caminho, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(taxa)
        w.writeframes(dados.tobytes())


class Som:
    def __init__(self, silenciar=False):
        self.efeito = None
        self.caminho = None
        if silenciar:
            return
        os.makedirs(PASTA_SONS, exist_ok=True)
        self.caminho = _localizar_vine_boom()
        if not self.caminho:
            self.caminho = os.path.join(PASTA_SONS, "vine_boom_reserva.wav")
            _gerar_boom_reserva(self.caminho)
        try:
            import pygame
            pygame.mixer.pre_init(44100, -16, 2, 512)
            pygame.mixer.init()
            self.efeito = pygame.mixer.Sound(self.caminho)
            print(f"[som] Áudio carregado: {self.caminho}")
        except Exception as e:
            print(f"[som] Pygame indisponível ({e}); usando fallback do sistema.")

    def tocar(self):
        if not self.caminho:
            return
        if self.efeito is not None:
            self.efeito.stop()
            self.efeito.play()
            return
        try:
            if sys.platform == "win32":
                import winsound
                winsound.PlaySound(self.caminho, winsound.SND_FILENAME | winsound.SND_ASYNC)
            elif sys.platform == "darwin":
                subprocess.Popen(["afplay", self.caminho])
            else:
                subprocess.Popen(["paplay", self.caminho])
        except Exception:
            pass


# ----------------------------------------------------------------- extração de features 21D
def _dist(lm, i, j, w, h):
    p1, p2 = lm[i], lm[j]
    return math.hypot((p1.x - p2.x) * w, (p1.y - p2.y) * h)


def estimar_pose_cabeca(lm, w, h):
    pts_2d = np.array(
        [(lm[i].x * w, lm[i].y * h) for i in PONTOS_PNP],
        dtype=np.float64,
    )
    focal = float(w)
    cam_matrix = np.array([
        [focal, 0.0, w / 2.0],
        [0.0, focal, h / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    ok, rvec, _ = cv2.solvePnP(
        MODELO_3D_ROSTO, pts_2d, cam_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return 0.0, 0.0, 0.0

    rmat, _ = cv2.Rodrigues(rvec)
    pitch = math.degrees(math.atan2(-rmat[2, 1], rmat[2, 2]))
    if pitch > 90.0:
        pitch -= 180.0
    elif pitch < -90.0:
        pitch += 180.0
    yaw = math.degrees(math.asin(max(-1.0, min(1.0, rmat[2, 0]))))
    # Calcula roll diretamente pela linha dos olhos (33 -> 263) para evitar inversão de ±180°
    dx_olhos = (lm[263].x - lm[33].x) * w
    dy_olhos = (lm[263].y - lm[33].y) * h
    roll = math.degrees(math.atan2(dy_olhos, dx_olhos))
    return pitch, yaw, roll


def extrair_lingua_hsv(frame_bgr, lm, w, h, boca_aberta_norm):
    # Exige boca realmente aberta (>= 0.12) para não confundir sorriso com língua
    if frame_bgr is None or boca_aberta_norm < 0.08:
        return 0.0, 0.0

    pts = np.array(
        [[int(lm[i].x * w), int(lm[i].y * h)] for i in LABIOS_INTERNOS],
        dtype=np.int32,
    )
    x, y, bw, bh = cv2.boundingRect(pts)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + bw), min(h, y + bh)
    if x1 - x0 < 8 or y1 - y0 < 6:
        return 0.0, 0.0

    roi_bgr = frame_bgr[y0:y1, x0:x1]
    mascara = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(mascara, [pts - np.array([x0, y0])], 255)

    pixels_bgr = roi_bgr[mascara == 255]
    if pixels_bgr.size == 0:
        return 0.0, 0.0

    pixels_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)[mascara == 255]
    H, S, V = pixels_hsv[:, 0], pixels_hsv[:, 1], pixels_hsv[:, 2]
    B = pixels_bgr[:, 0].astype(np.int16)
    G = pixels_bgr[:, 1].astype(np.int16)
    R = pixels_bgr[:, 2].astype(np.int16)

    eh_lingua = ((H <= 16) | (H >= 160)) & (S >= 70) & (V >= 85) & ((R - G) >= 22) & ((R - B) >= 22)
    prop = float(np.mean(eh_lingua))
    ativa = 1.0 if prop >= 0.16 else 0.0
    return prop, ativa


def extrair_features_mao(hand_lm, w, h):
    lm = hand_lm.landmark
    palma = _dist(lm, 0, 9, w, h)
    if palma < 25:
        return None

    curl_pol = _dist(lm, 4, 17, w, h) / palma
    curl_ind = _dist(lm, 8, 0, w, h) / max(_dist(lm, 5, 0, w, h), 1.0)
    curl_med = _dist(lm, 12, 0, w, h) / max(_dist(lm, 9, 0, w, h), 1.0)
    curl_ane = _dist(lm, 16, 0, w, h) / max(_dist(lm, 13, 0, w, h), 1.0)
    curl_min = _dist(lm, 20, 0, w, h) / max(_dist(lm, 17, 0, w, h), 1.0)

    pinca_4_8 = _dist(lm, 4, 8, w, h) / palma
    mx = (lm[4].x + lm[8].x) * 0.5 * w
    my = (lm[4].y + lm[8].y) * 0.5 * h
    arco_ind = math.hypot(lm[6].x * w - mx, lm[6].y * h - my) / palma
    spread_ind_med = _dist(lm, 8, 12, w, h) / palma

    return [curl_pol, curl_ind, curl_med, curl_ane, curl_min, pinca_4_8, arco_ind, spread_ind_med]


def extrair_observacao(face_lm, maos_lm, w, h, frame_bgr=None):
    maos_vetores = []
    if maos_lm:
        for m in maos_lm:
            fv = extrair_features_mao(m, w, h)
            if fv is not None:
                maos_vetores.append(fv)

    vetor = MU_PADRAO.tolist()
    info = {
        "tem_rosto": False,
        "tem_mao": len(maos_vetores) > 0,
        "pitch": 0.0,
        "yaw": 0.0,
        "roll": 0.0,
        "lingua": False,
        "lingua_prop": 0.0,
        "iris_x": 0.0,
    }

    if face_lm:
        lm = face_lm.landmark
        escala_olhos = _dist(lm, 33, 263, w, h)
        if escala_olhos > 10:
            info["tem_rosto"] = True

            olho_e = _dist(lm, 159, 145, w, h) / escala_olhos
            olho_d = _dist(lm, 386, 374, w, h) / escala_olhos
            sobr_dist = _dist(lm, 107, 336, w, h) / escala_olhos
            sobr_alt_e = _dist(lm, 105, 159, w, h) / escala_olhos
            sobr_alt_d = _dist(lm, 334, 386, w, h) / escala_olhos
            sobr_alt = (sobr_alt_e + sobr_alt_d) / 2.0
            boca_ab = _dist(lm, 13, 14, w, h) / escala_olhos
            boca_larg = _dist(lm, 61, 291, w, h) / escala_olhos

            vetor[0:6] = [olho_e, olho_d, sobr_dist, sobr_alt, boca_ab, boca_larg]

            pitch, yaw, roll = estimar_pose_cabeca(lm, w, h)
            # Valores absolutos em yaw/roll permitem ativar olhando/inclinando para qualquer lado
            vetor[6:9] = [pitch / 25.0, abs(yaw) / 25.0, abs(roll) / 25.0]

            prop_l, ativa_l = extrair_lingua_hsv(frame_bgr, lm, w, h, boca_ab)
            vetor[9:11] = [prop_l, ativa_l]

            iris_x, iris_y = 0.0, 0.0
            if len(lm) > 473:
                larg_olho = _dist(lm, 33, 133, w, h)
                if larg_olho > 2:
                    cx_olho = (lm[33].x + lm[133].x) * 0.5 * w
                    cy_olho = (lm[159].y + lm[145].y) * 0.5 * h
                    iris_x = abs(((lm[468].x * w) - cx_olho) / larg_olho) * 4.0
                    iris_y = ((lm[468].y * h) - cy_olho) / larg_olho * 4.0
            vetor[11:13] = [iris_x, iris_y]

            info.update({
                "pitch": pitch,
                "yaw": yaw,
                "roll": roll,
                "lingua": ativa_l > 0.5,
                "lingua_prop": prop_l,
                "iris_x": iris_x,
            })

    if maos_vetores:
        vetor[13:21] = maos_vetores[0]

    return {
        "vetor": vetor,
        "tem_rosto": info["tem_rosto"],
        "tem_mao": info["tem_mao"],
        "maos_vetores": maos_vetores,
        "info": info,
    }


# ----------------------------------------------------------------- carregamento e auto-rotulagem
def _auto_rotular_imagem(img, fm, hd):
    """Extrai automaticamente canais e vetor 21D se o usuário adicionar uma imagem nova."""
    bgr = img[:, :, :3]
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    res_f = fm.process(rgb)
    res_h = hd.process(rgb)

    face_lm = res_f.multi_face_landmarks[0] if res_f.multi_face_landmarks else None
    obs = extrair_observacao(face_lm, res_h.multi_hand_landmarks, w, h, frame_bgr=bgr)

    canais = []
    if obs["tem_mao"] and not obs["tem_rosto"]:
        canais = ["mao"]
    elif obs["tem_rosto"]:
        canais = ["rosto"]
        if obs["info"]["lingua"]:
            canais.extend(["cabeca", "lingua"])
        elif abs(obs["info"]["roll"]) > 10.0:
            canais.append("cabeca")
        if obs["info"]["iris_x"] > 0.65:
            canais.append("olhar")
    else:
        canais = ["rosto"]

    return {
        "descricao": "Auto-rotulado na inicializacao",
        "canais": canais,
        "vetor": [round(float(x), 4) for x in obs["vetor"]],
    }


def carregar_catalogo():
    os.makedirs(PASTA_MEMES, exist_ok=True)
    arquivos = [f for f in sorted(os.listdir(PASTA_MEMES)) if f.lower().endswith(EXTENSOES_IMG)]

    ds = {"classes": {}}
    if os.path.isfile(ARQUIVO_DATASET):
        try:
            with open(ARQUIVO_DATASET, "r", encoding="utf-8") as f:
                ds = json.load(f)
        except Exception:
            ds = {"classes": {}}
    ds.setdefault("classes", {})

    catalogo = {}
    alterou_ds = False
    mp_face_mesh = mp.solutions.face_mesh
    mp_hands = mp.solutions.hands

    with mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.4) as fm, \
         mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.4) as hd:

        for arq in arquivos:
            nome = os.path.splitext(arq)[0]
            caminho = os.path.join(PASTA_MEMES, arq)
            img = cv2.imread(caminho, cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

            # Busca rótulo exato ou por palavra-chave no dataset.json
            rotulo = ds["classes"].get(nome)
            if rotulo is None:
                for chave, dados_c in ds["classes"].items():
                    if chave.lower() in nome.lower():
                        rotulo = dados_c
                        break

            if rotulo is None:
                rotulo = _auto_rotular_imagem(img, fm, hd)
                ds["classes"][nome] = rotulo
                alterou_ds = True
                origem = f"auto-rotulado -> canais={rotulo['canais']}"
            else:
                origem = f"dataset.json -> canais={rotulo['canais']}"

            catalogo[nome] = {
                "img": img,
                "canais": rotulo["canais"],
                "vetor": np.array(rotulo["vetor"], dtype=np.float64),
            }
            print(f"[catalogo] '{nome}' ({origem})")

    if alterou_ds:
        with open(ARQUIVO_DATASET, "w", encoding="utf-8") as f:
            json.dump(ds, f, indent=2, ensure_ascii=False)

    return catalogo


# ----------------------------------------------------------------- classificador por projeção vetorial
def _mascara_indices(canais):
    idxs = []
    for c in canais:
        idxs.extend(INDICES_CANAL.get(c, []))
    return sorted(set(idxs))


def _avaliar_mao_c(mv):
    """Verifica geometria do meio coração ('C') e retorna score 0..1 sem falsos positivos."""
    _, curl_ind, curl_med, curl_ane, curl_min, pinca, arco, _ = mv
    # Os 3 dedos inferiores precisam estar dobrados na palma
    if curl_med > 1.02 or curl_ane > 1.02 or curl_min > 1.02:
        return 0.0
    # Polegar e indicador precisam formar um arco aberto ('C')
    if not (0.35 <= pinca <= 1.05) or arco < 0.24 or curl_ind > 1.25:
        return 0.0

    alvo = np.array([1.05, 0.75, 0.72, 0.70, 0.65, 0.36])
    atual = np.array([curl_ind, curl_med, curl_ane, curl_min, pinca, arco])
    erro = float(np.mean(np.abs(atual - alvo)))
    return max(0.0, min(1.0, 1.0 - erro * 1.4))


def classificar_observacao(obs, catalogo, mu_neutro, limiar=0.52):
    """
    Projeta o deslocamento facial atual (x_z) sobre o vetor protótipo do meme (p_z)
    nas modalidades marcadas em dataset.json:
      - Rosto parado (x_z ~ 0) -> projecao ~ 0 -> score = 0%
      - Movimento na direção oposta -> projecao <= 0 -> score = 0%
    """
    if obs is None:
        return None, 0.0, {}

    ranking = {}
    melhor_nome = None
    melhor_score = 0.0
    x_raw = np.array(obs["vetor"], dtype=np.float64)

    for nome, dados in catalogo.items():
        canais = dados["canais"]

        # Caso especial: detector dedicado de gesto de mão (Manoel Gomes)
        if canais == ["mao"]:
            if not obs["tem_mao"]:
                ranking[nome] = 0.0
                continue
            score_mao = max((_avaliar_mao_c(mv) for mv in obs["maos_vetores"]), default=0.0)
            ranking[nome] = round(score_mao, 4)
            if score_mao > melhor_score:
                melhor_score = score_mao
                melhor_nome = nome
            continue

        if not obs["tem_rosto"]:
            ranking[nome] = 0.0
            continue

        if "lingua" in canais and not obs["info"]["lingua"]:
            ranking[nome] = 0.0
            continue

        # Trava física para expressões de olhos arregalados de frente (ex: shifu):
        # exige olhos realmente mais abertos que o neutro, boca fechada e rosto frontal
        if "rosto" in canais and (
            dados["vetor"][0] > MU_PADRAO[0] + 0.01
            and dados["vetor"][1] > MU_PADRAO[1] + 0.01
        ):
            olhos_arregalados = (
                (x_raw[0] - mu_neutro[0]) > 0.004
                and (x_raw[1] - mu_neutro[1]) > 0.003
            )
            boca_fechada = x_raw[4] < 0.05
            rosto_frontal = abs(obs["info"]["yaw"]) < 20.0
            if not (olhos_arregalados and boca_fechada and rosto_frontal):
                ranking[nome] = 0.0
                continue

        idxs = _mascara_indices(canais)
        std_sub = STD_PADRAO[idxs]

        # Vetor de deslocamento atual e do meme em unidades de desvio-padrão (Z-score)
        x_z = (x_raw[idxs] - mu_neutro[idxs]) / std_sub
        p_z = (dados["vetor"][idxs] - MU_PADRAO[idxs]) / std_sub

        norma_p = float(np.linalg.norm(p_z))
        if norma_p < 1e-4:
            ranking[nome] = 0.0
            continue

        u_hat = p_z / norma_p
        projecao = float(np.dot(x_z, u_hat))

        if projecao <= 0.35:
            score = 0.0
        else:
            # Penaliza movimentos fortes em direções não relacionadas ao meme
            ortogonal = float(np.linalg.norm(x_z - projecao * u_hat))
            razao_alvo = projecao / norma_p
            penalidade = 0.22 * (ortogonal / norma_p)
            score = max(0.0, min(1.0, razao_alvo - penalidade))

        ranking[nome] = round(score, 4)
        if score > melhor_score:
            melhor_score = score
            melhor_nome = nome

    if melhor_score >= limiar:
        return melhor_nome, melhor_score, ranking
    return None, melhor_score, ranking


class DisparadorMemes:
    def __init__(self, segura=0.25, cooldown=5.0, tolerancia=0.25):
        self.segura = segura
        self.cooldown = cooldown
        self.tolerancia = tolerancia
        self.atual = None
        self.desde = 0.0
        self.ultimo_visto = -999.0
        self.liberado = True
        self.ultimo_disparo_geral = -999.0

    def atualizar(self, meme, agora):
        presente_agora = meme is not None
        if presente_agora:
            self.ultimo_visto = agora
        elif self.atual is not None and agora - self.ultimo_visto < self.tolerancia:
            meme = self.atual

        if meme != self.atual:
            self.atual = meme
            self.desde = agora
            self.liberado = True

        if not presente_agora or meme is None or not self.liberado:
            return None
        if agora - self.desde < self.segura:
            return None
        if agora - self.ultimo_disparo_geral < self.cooldown:
            return None

        self.liberado = False
        self.ultimo_disparo_geral = agora
        return meme


# ----------------------------------------------------------------- desenho tela cheia
def desenhar_meme(frame, item, t, duracao):
    if t >= duracao:
        return

    altura_tela, largura_tela = frame.shape[:2]
    img = item["img"]
    h_img, w_img = img.shape[:2]

    inicio_fade = duracao * 0.35
    if t <= inicio_fade:
        opacidade = 1.0
    else:
        progresso = (t - inicio_fade) / (duracao - inicio_fade)
        opacidade = max(0.0, 1.0 - progresso)

    escala = max(largura_tela / float(w_img), altura_tela / float(h_img))
    novo_w = max(1, int(w_img * escala))
    novo_h = max(1, int(h_img * escala))
    redimensionada = cv2.resize(img, (novo_w, novo_h))

    x0 = (novo_w - largura_tela) // 2
    y0 = (novo_h - altura_tela) // 2
    fundo_meme = redimensionada[y0:y0 + altura_tela, x0:x0 + largura_tela]

    if fundo_meme.shape[2] == 4:
        alfa_img = (fundo_meme[:, :, 3:4].astype(np.float32) / 255.0) * opacidade
        bgr_meme = fundo_meme[:, :, :3].astype(np.float32)
    else:
        alfa_img = opacidade
        bgr_meme = fundo_meme[:, :, :3].astype(np.float32)

    frame[:] = (bgr_meme * alfa_img + frame.astype(np.float32) * (1.0 - alfa_img)).astype(np.uint8)