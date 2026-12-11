"""Capture the actual model-free picker using an original synthetic fixture."""
import argparse
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from pixelcue.color_picker import ColorPickerWindow

root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('output',nargs='?',type=Path,default=root/'docs'/'images')
parser.add_argument('--font',type=Path,help='Optional local TTF for a fontless headless host')
args=parser.parse_args()
output=args.output
output.mkdir(parents=True,exist_ok=True)
image=Image.new('RGBA',(1200,600),'#f6f4ef')
draw=ImageDraw.Draw(image)
for box,color in [((30,30,390,570),'#336b87'),((420,30,780,570),'#d97757'),
                  ((810,30,1170,290),'#233b50'),((810,310,1170,570),'#8ca885')]:
    draw.rectangle(box,fill=color)
fixture=output/'color-picker-fixture.png'
image.save(fixture)
app=QApplication.instance() or QApplication([])
if args.font:
    font_id=QFontDatabase.addApplicationFont(str(args.font))
    families=QFontDatabase.applicationFontFamilies(font_id)
    if not families:
        raise RuntimeError('The requested demonstration font could not be loaded')
    app.setFont(QFont(families[0],10))
window=ColorPickerWindow(fixture)
try:
    window.show();app.processEvents()
    rect=window.canvas.image_rect()
    QTest.mouseClick(window.canvas,Qt.MouseButton.LeftButton,
        pos=QPoint(int(rect.left()+rect.width()*.175),int(rect.top()+rect.height()*.5)))
    app.processEvents()
    assert window.current['hex']=='#336b87'
    window.copy_value('hex')
    assert QApplication.clipboard().text()=='#336b87'
    receipt=window.sampler.result([[window.x_value.value(),window.y_value.value()]])
    receipt['qt_click_selected_hex']=window.current['hex']
    window.convert_input.setText('#336b87')
    window.convert_input_value()
    assert window.current['rgb']==[51,107,135]
    app.processEvents()
    assert window.grab().save(str(output/'color-picker.png'))
    (output/'color-picker-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
finally:
    window.close();app.processEvents()
print('Picker click, clipboard, HEX conversion and screenshot verified.')
