"""
Detector Multipropósito de Memes (Rótulos Semânticos + Pose 3D + Língua HSV + Suavização).

Uso:
  python detector_memes.py                  # roda na webcam (calibra neutro nos primeiros 1.5s)
  python detector_memes.py --log log.csv    # salva métricas e scores para grafico_memes.py
  python detector_memes.py --video v.mp4 --headless  # modo isolado para Docker

Teclas:
  q     = sair
  c     = recalibrar rosto neutro
  + / - = ajustar limiar ao vivo
"""

import argparse
import csv
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np

import memes

VERDE = (0, 255, 0)
CIANO = (255, 255, 0)
AMARELO = (0, 220, 255)
BRANCO = (255, 255, 255)
MAGENTA = (255, 0, 255)


def texto(frame, msg, pos, escala, cor, espessura=2):
    cv2.putText(frame, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), espessura + 3)
    cv2.putText(frame, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, cor, espessura)


def desenhar_malha(frame, res_rosto, res_maos, cor_caixa=CIANO):
    mp_drawing = mp.solutions.drawing_utils
    mp_face_mesh = mp.solutions.face_mesh
    mp_hands = mp.solutions.hands
    h, w = frame.shape[:2]

    if res_rosto.multi_face_landmarks:
        for face_lm in res_rosto.multi_face_landmarks:
            xs = [int(lm.x * w) for lm in face_lm.landmark]
            ys = [int(lm.y * h) for lm in face_lm.landmark]
            cv2.rectangle(frame, (max(0, min(xs)), max(0, min(ys))), (min(w, max(xs)), min(h, max(ys))), cor_caixa, 2)
            mp_drawing.draw_landmarks(
                frame, face_lm, mp_face_mesh.FACEMESH_CONTOURS, None,
                mp_drawing.DrawingSpec(color=CIANO, thickness=1, circle_radius=1),
            )
            mp_drawing.draw_landmarks(
                frame, face_lm, mp_face_mesh.FACEMESH_IRISES, None,
                mp_drawing.DrawingSpec(color=VERDE, thickness=1, circle_radius=1),
            )

    if res_maos and res_maos.multi_hand_landmarks:
        for hand_lm in res_maos.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, hand_lm, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=MAGENTA, thickness=2, circle_radius=4),
                mp_drawing.DrawingSpec(color=AMARELO, thickness=2),
            )


def suavizar_observacao(obs, historico):
    if obs is None or (not obs["tem_rosto"] and not obs["tem_mao"]):
        historico.clear()
        return obs

    historico.append(obs["vetor"])
    media_vetor = np.mean(np.array(historico, dtype=np.float64), axis=0).tolist()
    suave = dict(obs)
    suave["vetor"] = media_vetor
    return suave


def parse_args():
    p = argparse.ArgumentParser(description="Detector multipropósito de memes")
    p.add_argument("--camera", type=int, default=0, help="índice da webcam (padrão 0)")
    p.add_argument("--video", type=str, default=None, help="vídeo de entrada (em vez da webcam)")
    p.add_argument("--headless", action="store_true", help="roda sem janela gráfica (Docker)")
    p.add_argument("--limiar", type=float, default=0.52, help="confiança mínima (padrão 0.52)")
    p.add_argument("--janela", type=int, default=4, help="janela da média móvel em frames (padrão 4)")
    p.add_argument("--segura", type=float, default=0.25, help="tempo sustentando a pose (padrão 0.25s)")
    p.add_argument("--cooldown", type=float, default=2.0, help="intervalo entre disparos (padrão 2.0s)")
    p.add_argument("--duracao", type=float, default=2.2, help="duração do meme na tela (padrão 2.2s)")
    p.add_argument("--log", type=str, default=None, help="arquivo CSV de saída")
    return p.parse_args()


def main():
    args = parse_args()

    usando_arquivo = args.video is not None
    cap = cv2.VideoCapture(args.video if usando_arquivo else args.camera)
    if not cap.isOpened():
        raise SystemExit("Não consegui abrir a câmera/vídeo.")

    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0
    catalogo = memes.carregar_catalogo()
    if not catalogo:
        raise SystemExit("Coloque suas imagens na pasta memes/ e tente novamente.")

    nomes_memes = list(catalogo.keys())
    precisa_maos = any("mao" in item["canais"] for item in catalogo.values())

    arquivo_log, escritor = None, None
    if args.log:
        arquivo_log = open(args.log, "w", newline="", encoding="utf-8")
        escritor = csv.writer(arquivo_log)
        cabecalho = ["tempo_s", "pitch", "yaw", "roll", "lingua", "tem_mao", "limiar", "disparo"] + [
            f"score_{n}" for n in nomes_memes
        ]
        escritor.writerow(cabecalho)

    som = memes.Som(silenciar=args.headless)
    disparador = memes.DisparadorMemes(segura=args.segura, cooldown=args.cooldown)
    historico = deque(maxlen=max(1, args.janela))

    amostras_neutro = []
    mu_neutro = memes.MU_PADRAO.copy()
    calibrando_ate = 1.5 if usando_arquivo else (time.time() + 1.5)
    calibrado = False

    meme_atual = None
    meme_inicio = 0.0
    meme_ate = 0.0
    total_disparos = 0
    fps = 0.0
    idx_frame = 0
    t_anterior = time.time()
    t0 = time.time()

    mp_face_mesh = mp.solutions.face_mesh
    mp_hands = mp.solutions.hands

    try:
        with mp_face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5
        ) as detector_rosto, mp_hands.Hands(
            max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.6
        ) as detector_maos:

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                if not usando_arquivo:
                    frame = cv2.flip(frame, 1)

                altura, largura = frame.shape[:2]
                tempo_real = time.time()
                agora = (idx_frame / fps_video) if usando_arquivo else (tempo_real - t0)
                idx_frame += 1

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res_rosto = detector_rosto.process(rgb)
                res_maos = detector_maos.process(rgb) if precisa_maos else None

                face_lm = res_rosto.multi_face_landmarks[0] if res_rosto.multi_face_landmarks else None
                maos_lm = res_maos.multi_hand_landmarks if res_maos else None
                obs_bruta = memes.extrair_observacao(
                    face_lm, maos_lm, largura, altura, frame_bgr=frame
                )

                # Auto-calibração silenciosa do neutro nos primeiros 1.5s
                tempo_calib = agora if usando_arquivo else tempo_real
                if not calibrado and tempo_calib < calibrando_ate:
                    if obs_bruta["tem_rosto"]:
                        amostras_neutro.append(obs_bruta["vetor"])
                    if not args.headless:
                        desenhar_malha(frame, res_rosto, res_maos)
                        texto(frame, "CALIBRANDO ROSTO NEUTRO... FIQUE NORMAL", (20, 40), 0.70, AMARELO, 2)
                        cv2.imshow("Detector de memes", frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    continue
                elif not calibrado:
                    if amostras_neutro:
                        mu_neutro = np.mean(np.array(amostras_neutro, dtype=np.float64), axis=0)
                    calibrado = True
                    print("[calibracao] Neutro calibrado com sucesso.")

                obs = suavizar_observacao(obs_bruta, historico)
                melhor_nome, score, ranking = memes.classificar_observacao(
                    obs, catalogo, mu_neutro, limiar=args.limiar
                )
                disparo = disparador.atualizar(melhor_nome, agora)

                if escritor:
                    inf = obs["info"]
                    linha = (
                        [
                            f"{agora:.3f}",
                            f"{inf['pitch']:.1f}",
                            f"{inf['yaw']:.1f}",
                            f"{inf['roll']:.1f}",
                            "1" if inf["lingua"] else "0",
                            "1" if inf["tem_mao"] else "0",
                            f"{args.limiar:.2f}",
                            disparo or "",
                        ]
                        + [f"{ranking.get(n, 0.0):.4f}" for n in nomes_memes]
                    )
                    escritor.writerow(linha)

                if disparo and disparo in catalogo:
                    meme_atual = disparo
                    meme_inicio = agora
                    meme_ate = agora + args.duracao
                    total_disparos += 1
                    som.tocar()
                    if args.headless:
                        print(f"[{agora:.2f}s] Meme disparado: {disparo} ({int(score * 100)}%)")

                dt = tempo_real - t_anterior
                t_anterior = tempo_real
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else (1.0 / dt)

                if not args.headless:
                    if not (meme_atual and agora < meme_ate):
                        cor_caixa = VERDE if score >= args.limiar else CIANO
                        desenhar_malha(frame, res_rosto, res_maos, cor_caixa=cor_caixa)
                        inf = obs["info"]

                        cor_status = VERDE if score >= args.limiar else BRANCO
                        texto(frame,
                              f"Match: {melhor_nome or '--'} ({int(score * 100)}% / min {int(args.limiar * 100)}%) | Disparos: {total_disparos} | FPS: {fps:.0f}",
                              (20, 35), 0.62, cor_status, 2)

                        texto(frame,
                              f"3D -> Pitch:{inf['pitch']:+.0f} Yaw:{inf['yaw']:+.0f} Roll:{inf['roll']:+.0f} | "
                              f"Lingua:{'SIM' if inf['lingua'] else 'NAO'} | Mao:{'SIM' if inf['tem_mao'] else 'NAO'}",
                              (20, 62), 0.48, CIANO, 1)

                        resumo = " | ".join(f"{k}:{int(v * 100)}%" for k, v in ranking.items())
                        texto(frame, resumo, (20, 86), 0.48, BRANCO, 1)

                        texto(frame, "[+/-] Limiar | [C] Recalibrar | [P] Capturar vetor | [Q] Sair",
                              (20, altura - 18), 0.48, AMARELO, 1)
                    else:
                        if agora - meme_inicio < 0.12:
                            frame = cv2.convertScaleAbs(frame, alpha=1.0, beta=75)
                        memes.desenhar_meme(frame, catalogo[meme_atual], agora - meme_inicio, args.duracao)

                    cv2.imshow("Detector de memes", frame)
                    tecla = cv2.waitKey(1) & 0xFF
                    if tecla == ord("q"):
                        break
                    elif tecla == ord("c") and not usando_arquivo:
                        amostras_neutro = []
                        calibrado = False
                        calibrando_ate = time.time() + 1.5
                    elif tecla in (ord("+"), ord("=")):
                        args.limiar = min(0.95, round(args.limiar + 0.03, 2))
                    elif tecla in (ord("-"), ord("_")):
                        args.limiar = max(0.15, round(args.limiar - 0.03, 2))
                    elif tecla == ord("p"):
                        v = [round(float(x), 4) for x in obs["vetor"]]
                        inf = obs["info"]
                        print("\n=== CAPTURA DE VETOR (cole para calibrar) ===")
                        print(f"olho_e={v[0]} olho_d={v[1]} sobr_dist={v[2]} sobr_alt={v[3]} boca_ab={v[4]} boca_larg={v[5]}")
                        print(f"pitch={inf['pitch']:.1f} yaw={inf['yaw']:.1f} roll={inf['roll']:.1f} lingua_prop={v[9]} iris_x={v[11]} iris_y={v[12]}")
                        print("vetor =", v)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if arquivo_log:
            arquivo_log.close()
            print(f"[log] Dados salvos em {args.log}")
        print(f"Total de memes disparados: {total_disparos}")


if __name__ == "__main__":
    main()