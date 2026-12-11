
# Detector Multipropósito de Memes

Detecta rosto pela webcam ou vídeo (MediaPipe + OpenCV), extrai um vetor 21D com canais por área (olhos, sobrancelha, boca, língua em HSV e olhar), suaviza com média móvel e exibe o meme correspondente (shifu, bart, reze, speed) com áudio ao atingir o limiar. Inclui caixa do rosto com mudança de cor, HUD com FPS e contador de disparos, log em CSV e gráfico (grafico_memes.py).

Rodar localmente: pip install -r requirements.txt e python detector_memes.py (q sai, c recalibra neutro, p captura vetor, +/- ajusta limiar). Para gerar gráfico: python detector_memes.py --log log_memes.csv e python grafico_memes.py log_memes.csv.

Rodar no Docker: docker build -t detector-memes . e docker run --rm -v "$PWD:/dados" detector-memes --video /dados/teste.mp4 --headless.

Captura de vetor (p): Ao pressionar p, o sistema imprime no terminal as métricas legíveis (olho_e, olho_d, sobr_dist, sobr_alt, boca_ab, boca_larg, pitch, yaw, roll, lingua_prop, iris_x, iris_y) e o vetor 21D normalizado do frame atual. Isso permite calibrar os protótipos de memes/dataset.json e a média padrão com dados reais da sua webcam (já que imagens de desenho/anime têm proporções diferentes do rosto humano) e diagnosticar exatamente qual canal causou um falso positivo.

Reflexão: Com esse projeto eu entendi de verdade como funciona um sistema de visão computacional ao vivo usando OpenCV e MediaPipe, desde pegar os pontos do rosto na webcam até suavizar os valores para não ficar tudo tremendo e rodar o código isolado no Docker. O mais difícil foi ajustar os valores para cada meme não confundir com outro: tive que testar bastante para o sorriso não disparar juntamente com outro.

Uso de IA: Usei IA como apoio para tirar dúvidas sobre MediaPipe e OpenCV, revisar a lógica do pipeline e corrigir bugs na estimativa de pose, na calibração dos vetores, no script de gráfico e na configuração do Docker, mantendo e validando as decisões do projeto.
