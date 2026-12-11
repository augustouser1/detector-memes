"""
Plota os scores de semelhança e as métricas gravadas pelo detector_memes.py (--log).

Uso:
  python detector_memes.py --log log_memes.csv
  python grafico_memes.py log_memes.csv
"""

import argparse
import csv
import math

import matplotlib.pyplot as plt


def _float_ou_nan(valor):
    try:
        return float(valor) if valor not in (None, "") else float("nan")
    except ValueError:
        return float("nan")


def _normalizar_angulo(ang):
    """Traz ângulos próximos de ±180° (logs antigos) para a faixa [-90, 90]."""
    if math.isnan(ang):
        return ang
    if ang > 90.0:
        return ang - 180.0
    if ang < -90.0:
        return ang + 180.0
    return ang


def main():
    p = argparse.ArgumentParser(description="Plota o log do detector de memes")
    p.add_argument("entrada", nargs="?", default="log_memes.csv", help="CSV gerado com --log")
    p.add_argument("--saida", default="grafico_memes.png", help="imagem de saída")
    p.add_argument("--sem-janela", action="store_true", help="só salva a imagem, não abre janela")
    args = p.parse_args()

    tempos, limiares, disparos = [], [], []
    metricas = {
        "pitch": [],
        "yaw": [],
        "roll": [],
        "lingua": [],
        "tem_mao": [],
    }
    scores = {}

    with open(args.entrada, newline="", encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        colunas_score = [c for c in (leitor.fieldnames or []) if c.startswith("score_")]
        for col in colunas_score:
            scores[col[6:]] = []

        for linha in leitor:
            tempos.append(float(linha["tempo_s"]))
            limiares.append(float(linha["limiar"]))
            disparos.append(linha.get("disparo", ""))
            metricas["pitch"].append(_float_ou_nan(linha.get("pitch")))
            metricas["yaw"].append(_float_ou_nan(linha.get("yaw")))
            metricas["roll"].append(_normalizar_angulo(_float_ou_nan(linha.get("roll"))))
            metricas["lingua"].append(_float_ou_nan(linha.get("lingua")))
            metricas["tem_mao"].append(_float_ou_nan(linha.get("tem_mao")))
            for nome in scores:
                scores[nome].append(_float_ou_nan(linha.get(f"score_{nome}")))

    if not tempos:
        raise SystemExit("O CSV está vazio — rode detector_memes.py --log log_memes.csv primeiro.")

    print("\n--- RESUMO DAS MÉTRICAS NA GRAVAÇÃO ---")
    for k in ("pitch", "yaw", "roll"):
        validos = [v for v in metricas[k] if not math.isnan(v)]
        if validos:
            print(f"{k:<10} | mín: {min(validos):+6.1f}° | máx: {max(validos):+6.1f}°")
    for k in ("lingua", "tem_mao"):
        validos = [v for v in metricas[k] if not math.isnan(v)]
        if validos:
            pct = 100.0 * sum(1 for v in validos if v >= 0.5) / len(validos)
            print(f"{k:<10} | ativo em {pct:5.1f}% dos frames")

    print("\n--- PICOS DE SEMELHANÇA POR MEME ---")
    for nome, vals in scores.items():
        validos = [v for v in vals if not math.isnan(v)]
        if validos:
            print(f"{nome:<14} | pico: {max(validos) * 100:.1f}%")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    for nome, vals in scores.items():
        ax1.plot(tempos, vals, linewidth=1.6, label=nome)

    ax1.plot(tempos, limiares, color="black", linestyle="--", linewidth=1.2, label="limiar")

    for t, disp in zip(tempos, disparos):
        if disp:
            ax1.axvline(t, color="green", alpha=0.35, linewidth=2)
            ax1.text(t, 0.96, disp, rotation=90, va="top", ha="right", fontsize=8, color="darkgreen")

    ax1.set_ylim(-0.05, 1.05)
    ax1.set_ylabel("Semelhança (0 a 1)")
    ax1.set_title("Scores de Memes e Disparos ao Longo do Tempo")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", ncol=3, fontsize=8)

    ax2.axhline(0, color="gray", linewidth=0.8)
    ax2.plot(tempos, [v / 25.0 for v in metricas["pitch"]], label="Pitch (graus / 25)")
    ax2.plot(tempos, [v / 25.0 for v in metricas["yaw"]], label="Yaw (graus / 25)")
    ax2.plot(tempos, [v / 25.0 for v in metricas["roll"]], label="Roll (graus / 25)")
    ax2.plot(tempos, metricas["lingua"], linestyle=":", linewidth=1.3, label="Língua (0/1)")
    ax2.plot(tempos, metricas["tem_mao"], linestyle="--", linewidth=1.1, label="Mão (0/1)")

    ax2.set_xlabel("Tempo (s)")
    ax2.set_ylabel("Intensidade normalizada")
    ax2.set_title("Pose 3D e Sinais Auxiliares no Tempo")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", ncol=3, fontsize=8)

    fig.tight_layout()
    fig.savefig(args.saida, dpi=150)
    print(f"\nGráfico salvo em {args.saida}")
    if not args.sem_janela:
        plt.show()


if __name__ == "__main__":
    main()