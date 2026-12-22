from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root=Path(__file__).resolve().parents[1]
assets=root/'outputs'/'report_assets';assets.mkdir(parents=True,exist_ok=True)
scene=Image.open(root/'outputs'/'board_color_smoke.20261027'/'color_candidates.png').convert('RGB')
scene.save(assets/'robot_board_evidence.png')

screen=Image.open(root/'outputs'/'demo_ui.speech.png').convert('RGB')
voice=screen.crop((140,1105,685,1500))
symbol=screen.crop((700,240,1320,700))
canvas=Image.new('RGB',(1320,550),'white'); draw=ImageDraw.Draw(canvas)
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',23)
draw.text((25,8),'合成语音识别预览',font=font,fill='#1a2834')
draw.text((675,8),'本地符号任务状态',font=font,fill='#1a2834')
canvas.paste(voice,(25,52));canvas.paste(symbol,(675,52))
canvas.save(assets/'voice_ui_evidence.png')
print('Generated evidence figures from existing captured images')
