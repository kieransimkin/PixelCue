"""Local, model-free image eyedropper and RGB/HEX converter."""
from __future__ import annotations

import argparse
import math
import sys

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel,
    QLineEdit, QMainWindow, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from .color_tools import ImageColorSampler, convert_color


def source_coordinate(px, py, rect, width, height):
    """Map logical display coordinates through a fitted rectangle to source pixels."""
    if rect.width() <= 0 or rect.height() <= 0 or not (
            rect.left() <= px < rect.right() and rect.top() <= py < rect.bottom()):
        return None
    return (min(width - 1, math.floor((px - rect.left()) * width / rect.width())),
            min(height - 1, math.floor((py - rect.top()) * height / rect.height())))


class ImageCanvas(QWidget):
    picked = Signal(int, int)

    def __init__(self):
        super().__init__()
        self.raster = QImage()
        self.selection = None
        self.setMinimumSize(280, 220)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Image colour picker")
        self.setToolTip("Click a pixel. Arrow keys move the selection; Shift moves ten pixels.")

    def image_rect(self):
        if self.raster.isNull():
            return QRectF()
        fitted = self.raster.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRectF((self.width() - fitted.width()) / 2,
                      (self.height() - fitted.height()) / 2, fitted.width(), fitted.height())

    def set_image(self, image):
        self.raster = QImage(image.tobytes(), image.width, image.height,
                             image.width * 4, QImage.Format.Format_RGBA8888).copy()
        self.selection = (0, 0)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#e5e7eb"))
        if self.raster.isNull():
            painter.setPen(QColor("#253347"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Open an image to pick a colour")
            return
        rect = self.image_rect()
        painter.fillRect(rect, QColor("#ffffff"))
        painter.drawImage(rect, self.raster)
        if self.selection:
            x, y = self.selection
            cx = rect.left() + (x + .5) * rect.width() / self.raster.width()
            cy = rect.top() + (y + .5) * rect.height() / self.raster.height()
            for color, radius in (("#ffffff", 7), ("#111111", 5)):
                painter.setPen(QColor(color))
                painter.drawLine(int(cx - radius), int(cy), int(cx + radius), int(cy))
                painter.drawLine(int(cx), int(cy - radius), int(cx), int(cy + radius))

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self.raster.isNull():
            return
        point = source_coordinate(event.position().x(), event.position().y(),
                                  self.image_rect(), self.raster.width(), self.raster.height())
        if point is not None:
            self.picked.emit(*point)
            self.setFocus()

    def keyPressEvent(self, event):
        directions = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0),
                      Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}
        if self.selection and event.key() in directions:
            dx, dy = directions[event.key()]
            step = 10 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
            x, y = self.selection
            self.picked.emit(max(0, min(self.raster.width() - 1, x + dx * step)),
                             max(0, min(self.raster.height() - 1, y + dy * step)))
            event.accept()
        else:
            super().keyPressEvent(event)


class ColorPickerWindow(QMainWindow):
    def __init__(self, path=None):
        super().__init__()
        self.sampler = None
        self.current = None
        self.setWindowTitle("PixelCue colour picker")
        self.resize(820, 640)
        body = QWidget()
        layout = QVBoxLayout(body)
        open_button = QPushButton("&Open image")
        open_button.clicked.connect(self.open_image)
        self.file_label = QLabel("Local files stay on this computer.")
        self.file_label.setWordWrap(True)
        top = QHBoxLayout()
        top.addWidget(open_button)
        top.addWidget(self.file_label, 1)
        layout.addLayout(top)
        self.canvas = ImageCanvas()
        self.canvas.picked.connect(self.select_pixel)
        layout.addWidget(self.canvas, 1)
        coordinates = QHBoxLayout()
        self.x_value, self.y_value = QSpinBox(), QSpinBox()
        for label, field in (("X", self.x_value), ("Y", self.y_value)):
            text = QLabel(label)
            text.setBuddy(field)
            field.setAccessibleName(f"Source pixel {label}")
            coordinates.addWidget(text)
            coordinates.addWidget(field)
        self.x_value.valueChanged.connect(self.select_coordinates)
        self.y_value.valueChanged.connect(self.select_coordinates)
        coordinates.addStretch()
        layout.addLayout(coordinates)
        self.swatch = QLabel()
        self.swatch.setMinimumHeight(30)
        self.result_label = QLabel("No colour selected")
        self.result_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.result_label.setWordWrap(True)
        layout.addWidget(self.swatch)
        layout.addWidget(self.result_label)
        copy_row = QHBoxLayout()
        for text, key in (("Copy HEX", "hex"), ("Copy HEX with alpha", "hexa"), ("Copy RGB", "css_rgb")):
            button = QPushButton(text)
            button.clicked.connect(lambda checked=False, name=key: self.copy_value(name))
            copy_row.addWidget(button)
        layout.addLayout(copy_row)
        converter = QHBoxLayout()
        self.convert_input = QLineEdit("#336b87")
        self.convert_input.setAccessibleName("HEX or RGB value to convert")
        self.convert_input.setPlaceholderText("#336b87, #abc8 or 51,107,135")
        convert_button = QPushButton("&Convert HEX / RGB")
        convert_button.clicked.connect(self.convert_input_value)
        self.convert_input.returnPressed.connect(self.convert_input_value)
        converter.addWidget(self.convert_input)
        converter.addWidget(convert_button)
        layout.addLayout(converter)
        self.status = QLabel("Pixels use zero-based coordinates after EXIF orientation and conversion to sRGB.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.setCentralWidget(body)
        if path:
            self.load_image(path)

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open image", "", "Images (*.png *.jpg *.jpeg *.webp *.tif *.tiff *.bmp *.gif);;All files (*)")
        if path:
            self.load_image(path)

    def load_image(self, path):
        try:
            sampler = ImageColorSampler(path)
        except (OSError, ValueError) as error:
            self.status.setText(f"Cannot open image: {error}")
            return False
        if self.sampler:
            self.sampler.close()
        self.sampler = sampler
        self.canvas.set_image(sampler.image)
        for field, limit in ((self.x_value, sampler.image.width), (self.y_value, sampler.image.height)):
            field.blockSignals(True)
            field.setRange(0, limit - 1)
            field.setValue(0)
            field.blockSignals(False)
        self.file_label.setText(f"{sampler.source['name']}  {sampler.image.width} × {sampler.image.height}")
        self.select_pixel(0, 0)
        return True

    def show_color(self, color):
        self.current = color
        self.result_label.setText(f"{color['hex']}   {color['css_rgb']}   alpha {color['rgba'][3]}/255   {color['hexa']}")
        self.swatch.setStyleSheet(f"background-color: {color['hex']}; border: 1px solid #555;")
        self.swatch.setAccessibleName(f"RGB swatch {color['hex']}; alpha shown separately")

    def select_pixel(self, x, y):
        if not self.sampler:
            return
        self.show_color(self.sampler.sample(x, y))
        from .cues import colors_discovered
        colors_discovered(self.sampler.source, [self.current])
        for field, value in ((self.x_value, x), (self.y_value, y)):
            field.blockSignals(True)
            field.setValue(value)
            field.blockSignals(False)
        self.canvas.selection = (x, y)
        self.canvas.update()
        notes = " ".join(self.sampler.source['notes'])
        self.status.setText(f"Pixel ({x}, {y}). {self.sampler.source['color_handling']}. Alpha is reported separately. {notes}")

    def select_coordinates(self, value):
        self.select_pixel(self.x_value.value(), self.y_value.value())

    def copy_value(self, name):
        if self.current:
            QApplication.clipboard().setText(self.current[name])

    def convert_input_value(self):
        value = self.convert_input.text().strip()
        try:
            color = convert_color(rgb=[int(part.strip()) for part in value.split(",")]) if "," in value else convert_color(hex=value)
        except ValueError as error:
            self.status.setText(str(error))
            return
        self.show_color(color)
        self.status.setText("Converted 8-bit sRGB value. The image and selected source pixel are unchanged.")

    def closeEvent(self, event):
        if self.sampler:
            self.sampler.close()
            self.sampler = None
        super().closeEvent(event)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?")
    args = parser.parse_args(argv)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("PixelCue colour picker")
    window = ColorPickerWindow(args.image)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
