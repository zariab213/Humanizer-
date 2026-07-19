import subprocess
import sys
print('Launching AI Text Humanizer...')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'], check=False)
subprocess.run([sys.executable, '-m', 'gradio', 'humanizer/app.py'])
