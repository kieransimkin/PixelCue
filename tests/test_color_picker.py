import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PIL import Image
import pytest
from PySide6.QtCore import QPoint, QRectF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from pixelcue.color_picker import ColorPickerWindow, source_coordinate


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def test_scaled_letterbox_edges_and_fractional_display_coordinates():
    rect = QRectF(10.5, 20.25, 150, 100)
    assert source_coordinate(10.5, 20.25, rect, 3000, 2000) == (0, 0)
    assert source_coordinate(160.49, 120.24, rect, 3000, 2000) == (2999, 1999)
    assert source_coordinate(160.5, 120.25, rect, 3000, 2000) is None
    assert source_coordinate(10, 25, rect, 3000, 2000) is None


def test_main_window_menu_opens_model_free_picker_and_closes_it(app):
    from pixelcue.gui import MainWindow
    window = MainWindow()
    try:
        window.color_picker_action.trigger()
        app.processEvents()
        assert window.worker is None
        assert len(window.color_picker_windows) == 1
        assert window.color_picker_windows[0].sampler is None
        assert window.color_picker_windows[0].isVisible()
    finally:
        window.close()
        app.processEvents()
    assert all(not picker.isVisible() for picker in window.color_picker_windows)


def test_real_gui_click_keyboard_copy_and_conversion(app, tmp_path):
    path = tmp_path / 'fixture.png'
    image = Image.new('RGBA', (2, 2), (255, 0, 0, 255))
    image.putpixel((1, 1), (0, 80, 255, 128))
    image.save(path)
    window = ColorPickerWindow(path)
    try:
        window.show()
        app.processEvents()
        rect = window.canvas.image_rect()
        QTest.mouseClick(window.canvas, Qt.MouseButton.LeftButton,
                         pos=QPoint(int(rect.left() + rect.width() * .75), int(rect.top() + rect.height() * .75)))
        assert window.current['rgba'] == [0, 80, 255, 128]
        QTest.keyClick(window.canvas, Qt.Key.Key_Left)
        assert window.current['hex'] == '#ff0000'
        window.copy_value('hexa')
        assert QApplication.clipboard().text() == '#ff0000ff'
        window.convert_input.setText('51,107,135')
        window.convert_input_value()
        assert window.current['hex'] == '#336b87'
        window.convert_input.setText('#abc8')
        QTest.keyClick(window.convert_input, Qt.Key.Key_Return)
        assert window.current['rgba'] == [170, 187, 204, 136]
        window.convert_input.setText('256,0,0')
        window.convert_input_value()
        assert '0 to 255' in window.status.text()
        assert window.sampler.image.getpixel((1, 1)) == (0, 80, 255, 128)
    finally:
        window.close()
    assert window.sampler is None
