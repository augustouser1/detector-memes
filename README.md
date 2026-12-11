Detector Multipropósito de Memes

Detecta rosto e mãos pela webcam ou vídeo (MediaPipe + OpenCV), extrai um vetor 21D (expressões faciais, pose 3D, língua em HSV, íris e gesto de mão), suaviza com média móvel e exibe o meme correspondente com áudio quando o score passa do limiar. Inclui HUD com FPS e contador de disparos, além de geração de log em CSV e gráfico (grafico_memes.py).

Rodar localmente: pip install -r requirements.txt e python detector_memes.py (q sai, c recalibra rosto neutro, +/- ajusta limiar). Para gerar gráfico: python detector_memes.py --log log_memes.csv e python grafico_memes.py log_memes.csv.

Rodar no Docker: docker build -t detector-memes . e docker run --rm -v "$PWD:/dados" detector-memes --video /dados/seu_video.mp4 --headless.

Reflexão: (escreva aqui em 1 parágrafo: o que você aprendeu, o que foi mais difícil no projeto e o que faria diferente com mais tempo)

Uso de IA: Usei IA como apoio para tirar dúvidas sobre MediaPipe e OpenCV, revisar a lógica do pipeline e corrigir bugs na estimativa de pose, no script de gráfico e na configuração do Docker, mantendo e validando as decisões do projeto.